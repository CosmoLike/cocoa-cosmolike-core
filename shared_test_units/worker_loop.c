// Linux preflight only. Link with -ldl, without -fopenmp: the compiled
// survey extension supplies the already loaded GNU OpenMP runtime.
#define _GNU_SOURCE

#include <dlfcn.h>
#include <errno.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>


// Give each member 150 ms of CPU work so scheduling and team startup
// are short relative to the loop, while the check stays under a second
// for two well-placed teams on an otherwise idle rank.
#define WORK_SECONDS 0.150

typedef void (*gomp_parallel_fn)(void (*)(void *), void *, unsigned, unsigned);
typedef int (*omp_int_fn)(void);

typedef struct {
  cpu_set_t mask;       // CPUs allowed to this OpenMP member
  double cpu_seconds;   // CPU time spent on the integer loop
  int team;             // actual team size seen by this member
  int error;            // errno from affinity or thread clock
} worker_result;

typedef struct {
  worker_result *workers;  // one independent result per expected member
  omp_int_fn thread_num;   // function from the loaded OpenMP runtime
  omp_int_fn team_size;    // function from the same runtime
  int capacity;            // maximum safe member index
} probe_context;


// Elapsed seconds between two readings of one clock. No side effects.
static double seconds_between(
    const struct timespec *end,    // later clock reading
    const struct timespec *start)  // earlier clock reading
{
  return (double)(end->tv_sec - start->tv_sec)
       + 1.0e-9 * (double)(end->tv_nsec - start->tv_nsec);
}


// The body each OpenMP team member runs inside probe's parallel region.
// A member writes only its own slot of context->workers: the team size
// it sees, its CPU affinity mask, and the CPU seconds of a spin loop
// that runs for at least WORK_SECONDS of thread CPU time. On a system
// error it stores errno in its slot and returns early, leaving
// cpu_seconds at zero, so probe reports that member as failed.
static void run_member(void *argument)
{
  probe_context *context = argument;
  int member = context->thread_num();
  if (member < 0 || member >= context->capacity) {
    return;
  }

  worker_result *result = &context->workers[member];
  result->team = context->team_size();
  if (sched_getaffinity(0, sizeof(result->mask), &result->mask) != 0) {
    result->error = errno;
    return;
  }

  struct timespec start;
  struct timespec now;
  if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &start) != 0) {
    result->error = errno;
    return;
  }

  // Volatile arithmetic gives every member measurable CPU work. The
  // thread clock stops advancing while a member waits for a core.
  //
  // Each pass advances a 64-bit linear congruential generator (the
  // multiplier is Knuth's MMIX constant; any odd multiplier would do,
  // the point is work the compiler cannot remove) 4096 times between
  // clock reads, so the loop spends its time computing, not calling
  // clock_gettime.
  volatile uint64_t accumulator = (uint64_t)member + 1;
  do {
    for (int step = 0; step < 4096; ++step) {
      accumulator = accumulator * UINT64_C(6364136223846793005) + 1;
    }
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &now) != 0) {
      result->error = errno;
      return;
    }
  } while (seconds_between(&now, &start) < WORK_SECONDS);
  result->cpu_seconds = seconds_between(&now, &start);
}


// Check that the already loaded GNU OpenMP runtime places one team
// member on each CPU assigned to this MPI rank.
//
// The function opens `path` with RTLD_NOLOAD (the extension must be
// loaded already, so no second OpenMP runtime can be initialized),
// resolves GOMP_parallel and the omp_* query functions from it, runs
// one parallel region of CPU-bound members, and requires: the runtime's
// team size equals `expected`, the members' affinity masks are disjoint
// and cover exactly the CPUs in rank_cpus, and every member spent at
// least WORK_SECONDS of CPU time.
//
// Returns 0 on success: `runtime` then holds the loaded OpenMP
// library's file path, and *cpu_wall the summed member CPU time divided
// by the region's wall time (near `expected` when every member had its
// own core). Returns 1 on failure, with the reason written into
// `runtime`. Side effects: only those two output buffers are written.
int probe(
    const char *path,       // path of the already loaded native extension
    int expected,           // required OpenMP team size
    const int *rank_cpus,   // logical CPU IDs assigned to this MPI rank
    int ncpus,              // number of IDs in rank_cpus
    double *cpu_wall,       // useful summed member CPU time / parallel wall
    char *runtime,          // loaded OpenMP library path or failure reason
    size_t size)            // bytes available in runtime
{
  void *handle = NULL;
  worker_result *workers = NULL;
  int status = 1;

  if (runtime == NULL || size == 0) {
    return 1;
  }
  runtime[0] = '\0';
  if (path == NULL || path[0] == '\0') {
    snprintf(runtime, size, "native extension path is empty");
    return 1;
  }
  if (rank_cpus == NULL || cpu_wall == NULL) {
    snprintf(runtime, size, "rank CPU list or ratio output is null");
    return 1;
  }
  if (expected < 1 || expected > CPU_SETSIZE) {
    snprintf(runtime, size, "expected team %d is outside 1..%d",
             expected, CPU_SETSIZE);
    return 1;
  }
  if (ncpus < expected || ncpus > CPU_SETSIZE) {
    snprintf(runtime, size, "team %d needs rank CPU count %d in %d..%d",
             expected, ncpus, expected, CPU_SETSIZE);
    return 1;
  }

  cpu_set_t rank_mask;
  CPU_ZERO(&rank_mask);
  for (int index = 0; index < ncpus; ++index) {
    int cpu = rank_cpus[index];
    if (cpu < 0 || cpu >= CPU_SETSIZE || CPU_ISSET(cpu, &rank_mask)) {
      snprintf(runtime, size, "rank CPU IDs must be unique and below %d",
               CPU_SETSIZE);
      return 1;
    }
    CPU_SET(cpu, &rank_mask);
  }

  // RTLD_NOLOAD refuses a fresh extension load, so this helper cannot
  // initialize a second OpenMP runtime or change its placement policy.
  // An unsuccessful RTLD_NOLOAD lookup can have no diagnostic.
  // Clear an older lookup's message before asking about this extension.
  (void) dlerror();
  handle = dlopen(path, RTLD_NOLOAD | RTLD_LAZY);
  if (NULL == handle) {
    const char* error = dlerror();
    snprintf(runtime, size, "native extension is not already loaded: %s",
             NULL != error ? error : "not loaded");
    goto done;
  }

  gomp_parallel_fn parallel =
      (gomp_parallel_fn)dlsym(handle, "GOMP_parallel");
  omp_int_fn thread_num =
      (omp_int_fn)dlsym(handle, "omp_get_thread_num");
  omp_int_fn team_size =
      (omp_int_fn)dlsym(handle, "omp_get_num_threads");
  omp_int_fn max_threads =
      (omp_int_fn)dlsym(handle, "omp_get_max_threads");
  if (parallel == NULL || thread_num == NULL || team_size == NULL
      || max_threads == NULL) {
    snprintf(runtime, size, "loaded extension lacks GNU OpenMP symbols");
    goto done;
  }

  Dl_info parallel_info;
  Dl_info thread_info;
  Dl_info team_info;
  Dl_info maximum_info;
  if (dladdr((void *)parallel, &parallel_info) == 0
      || dladdr((void *)thread_num, &thread_info) == 0
      || dladdr((void *)team_size, &team_info) == 0
      || dladdr((void *)max_threads, &maximum_info) == 0) {
    snprintf(runtime, size, "could not identify the loaded OpenMP runtime");
    goto done;
  }
  if (parallel_info.dli_fbase != thread_info.dli_fbase
      || parallel_info.dli_fbase != team_info.dli_fbase
      || parallel_info.dli_fbase != maximum_info.dli_fbase) {
    snprintf(runtime, size,
             "GNU OpenMP symbols resolve to different libraries");
    goto done;
  }
  int runtime_maximum = max_threads();
  if (runtime_maximum != expected) {
    snprintf(runtime, size, "runtime maximum is %d, expected %d",
             runtime_maximum, expected);
    goto done;
  }

  workers = calloc((size_t)expected, sizeof(*workers));
  if (workers == NULL) {
    snprintf(runtime, size, "could not allocate %d worker records", expected);
    goto done;
  }
  probe_context context = {
    .workers = workers,
    .thread_num = thread_num,
    .team_size = team_size,
    .capacity = expected,
  };
  struct timespec wall_start;
  struct timespec wall_end;
  if (clock_gettime(CLOCK_MONOTONIC, &wall_start) != 0) {
    snprintf(runtime, size, "parallel wall clock failed before launch");
    goto done;
  }
  // GOMP_parallel(function, data, num_threads, flags): num_threads 0
  // keeps the runtime's configured team size (checked above to equal
  // `expected`), and flags 0 asks for no special scheduling.
  parallel(run_member, &context, 0, 0);
  if (clock_gettime(CLOCK_MONOTONIC, &wall_end) != 0) {
    snprintf(runtime, size, "parallel wall clock failed after launch");
    goto done;
  }

  // Disjoint masks show that every member has its own OpenMP place.
  // Their exact union must equal the CPUs assigned to this MPI rank.
  cpu_set_t covered;
  CPU_ZERO(&covered);
  double total_cpu = 0.0;
  for (int member = 0; member < expected; ++member) {
    worker_result *result = &workers[member];
    if (result->team != expected || result->error != 0
        || result->cpu_seconds < WORK_SECONDS) {
      snprintf(runtime, size, "member %d: team %d, errno %d, CPU %.3f s",
               member, result->team, result->error, result->cpu_seconds);
      goto done;
    }
    int member_cpus = 0;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
      if (CPU_ISSET(cpu, &result->mask)) {
        if (!CPU_ISSET(cpu, &rank_mask) || CPU_ISSET(cpu, &covered)) {
          snprintf(runtime, size, "member %d has outside or shared CPU %d",
                   member, cpu);
          goto done;
        }
        CPU_SET(cpu, &covered);
        ++member_cpus;
      }
    }
    if (member_cpus == 0) {
      snprintf(runtime, size, "member %d has an empty CPU mask", member);
      goto done;
    }
    total_cpu += result->cpu_seconds;
  }
  if (!CPU_EQUAL(&covered, &rank_mask)) {
    snprintf(runtime, size, "member masks do not cover the exact rank CPUs");
    goto done;
  }

  double wall = seconds_between(&wall_end, &wall_start);
  if (wall <= 0.0) {
    snprintf(runtime, size, "parallel wall clock did not advance");
    goto done;
  }
  if (parallel_info.dli_fname == NULL) {
    snprintf(runtime, size, "loaded OpenMP runtime has no pathname");
    goto done;
  }
  int written = snprintf(runtime, size, "%s", parallel_info.dli_fname);
  if (written < 0 || (size_t)written >= size) {
    snprintf(runtime, size, "runtime pathname exceeds output buffer");
    goto done;
  }
  *cpu_wall = total_cpu / wall;
  status = 0;

done:
  free(workers);
  if (handle != NULL) {
    dlclose(handle);
  }
  return status;
}
