r"""Keep each numerical subprocess on the CPUs assigned to its MPI rank.

Several tests launch an extra Python process (a "worker") for each heavy
evaluation, so that every evaluation starts from a fresh interpreter. On
a cluster the MPI launcher gives each rank a fixed group of processor
cores, for example five. Linux starts a child on the calling thread's
CPUs. With OpenMP binding enabled, the main thread can occupy just the
first core of a larger team, so a worker launched from it would inherit
one core and run all of its OpenMP threads there, taking turns.

This module records the rank's full CPU set at import time, and
run_worker widens the launching thread back to that set around each
launch, then restores it. Every test launch goes through run_worker, so
no worker inherits a one-core set by accident. The worker's numerical
output is identical either way; only its speed and the real concurrency
of its threads (which a race check needs) depend on the inherited CPUs.

Save the rank's mask before importing any numerical libraries: the first
imported library that carries an OpenMP runtime (CosmoLike, CAMB's
camblib.so, EuclidEmulator2) starts that runtime, which may immediately
bind the importing thread to one core. shared_test_units imports this
module before any of them, and this module must therefore use only the
standard library. If a numerical library is imported first anyway,
rank_cpus detects the loaded runtime and stops with an error.

On macOS nothing pins threads and the affinity calls below do not
exist, so the module records nothing and run_worker launches plainly.

How to read this module
-----------------------
Follow rank_cpus and run_worker for the CPU masks at startup and launch.
run_rank_command forwards scripts and modules to that interpreter. For a
placement failure, follow preflight through check and run_rank to measure,
which probes the parent and child OpenMP teams. The pytest helpers group
tests by shared test setup so the same rank can reuse a model.
"""

import os
import atexit
from pathlib import Path
import re
import subprocess
import sys
from collections import Counter
import ctypes
import runpy
import argparse
import importlib
import importlib.util
import json
import math
import shlex
import socket
import tempfile

# A direct command has no package context. Import its entry point with
# the same package name used by the survey tests, before loading any model.
if "__main__" == __name__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from shared_test_units.worker_process import main

    raise SystemExit(main())


# --- CPU affinity, the mechanism everything below relies on ---
#
# Every thread on Linux carries a CPU set, also called an affinity
# mask: the list of logical CPU numbers on which the kernel may run it.
# A thread with the set {49} can only ever execute on CPU 49.
#
# os.sched_getaffinity(0) returns that set and os.sched_setaffinity(0,
# cpus) changes it. The first argument names a thread by ID; 0 means
# "the calling thread". Despite the process-sounding name, Linux keeps
# one mask per thread, so these calls read and change only the thread
# that makes them. Both calls exist only on Linux.


def rank_cpus(
    maps,  # /proc/self/maps before numerical imports
    cpus,  # CPUs visible to the launching thread
    requested,  # OMP_NUM_THREADS, possibly unset
):
    """Reject a late or undersized Linux mask before any worker can inherit it.

    Runs once, at import time. The caller reads the raw inputs (the
    maps text, the CPU set, the environment value) and passes them in,
    so this check can be exercised with plain strings and sets. Two
    conditions are fatal here because no later code can repair them:

    - An OpenMP runtime is already mapped into this process. A loaded
      runtime may already have pinned this thread. Its affinity would
      describe a single OpenMP place rather than the original MPI
      rank, and the full mask cannot safely be inferred then.
    - The requested OpenMP team is larger than the rank's CPU set. The
      worker's threads would share cores from the start, so a race
      check could never show real simultaneous execution.

    File names such as libgomp.so.1.0.0 and libgomp-<hash>.so.1 are
    both common, so the search pattern accepts both forms.

    Returns:
      frozenset of the rank's CPU numbers. A frozenset is a set that
      cannot be changed after creation, so no later code can edit the
      recorded mask by accident.

    Raises:
      RuntimeError naming the mapped runtime, or the thread request
      that exceeds the rank's CPUs.
    """
    # /proc/self/maps is a Linux text file listing every region of this
    # process's memory, one line per region; for a shared library the
    # line ends with the library's file path. Searching that text shows
    # whether an OpenMP runtime has loaded, without importing anything.
    #
    # The pattern, piece by piece ((?:...) groups without capturing):
    #   /                      the path separator before the file name
    #   lib(?:gomp|iomp5|omp)  the three runtimes: GNU libgomp,
    #                          Intel libiomp5, LLVM libomp
    #   (?:[-.][^/\s]*)?       an optional suffix starting with "-" or
    #                          ".", such as a build hash
    #   \.so                   the shared-object extension
    #   (?:\.[^/\s]+)?         an optional trailing version, ".1.0.0"
    #   \b                     a word boundary, so the name ends here
    # The outer (...) captures the file name; runtime[1] below reads
    # that capture for the error message.
    runtime = re.search(r"/(lib(?:gomp|iomp5|omp)(?:[-.][^/\s]*)?\.so(?:\.[^/\s]+)?)\b", maps)
    if runtime:
        raise RuntimeError(
            f"{runtime[1]} is already mapped. shared_test_units must be imported "
            "before CosmoLike, CAMB or EE2 to capture the MPI rank's CPU mask."
        )

    # OMP_NUM_THREADS may hold a comma-separated list, one count per
    # level of nested parallel regions; the first entry is the outer
    # team, the only one these tests use. Compare it with the CPU
    # count only when it is a plain positive number.
    first = requested.split(",")[0].strip()
    if first.isdecimal() and int(first) > 1 and int(first) > len(cpus):
        raise RuntimeError(
            f"OMP_NUM_THREADS={requested} but the rank has only CPUs {sorted(cpus)}. "
            "Check the MPI rank binding and --map-by numa:pe allocation."
        )
    return frozenset(cpus)


# --- Why the mask collapses: OpenMP places, and one worked example ---
#
# The batch scripts set OMP_PLACES=cores and OMP_PROC_BIND=close. A
# "place" is a group of CPUs an OpenMP thread may be bound to; with
# OMP_PLACES=cores each core is one place. OMP_PROC_BIND=close makes
# the runtime bind each thread to a place and pack the team onto
# consecutive places, the main thread on the first one: one core.
#
# Suppose mpirun gives this rank CPUs 49 to 53. The moment the first
# OpenMP runtime starts, the main thread's mask shrinks from
# {49,...,53} to {49}. A worker launched from that thread would then
# start on CPU 49 alone, and its own OpenMP threads would all take
# turns on that one core. With the mask saved below and restored
# around the launch, the worker starts on all of 49 to 53.

# mpirun sets affinity before Python starts. A five-core rank may own
# CPUs 49 to 53, for example. The thread count alone cannot tell us which.
#
# sys.platform is a short name for the operating system: "linux",
# "darwin" (macOS), "win32". RANK_CPUS stays None off Linux, where the
# affinity calls do not exist, and run_worker then changes nothing.
RANK_CPUS = None
if sys.platform == "linux":
    RANK_CPUS = rank_cpus(
        maps=Path("/proc/self/maps").read_text(errors="replace"),
        cpus=os.sched_getaffinity(0),
        requested=os.environ.get("OMP_NUM_THREADS", ""),
    )

# os.getpid() returns the operating-system ID of this process. It is
# recorded so run_worker can tell whether it still runs in the process
# that measured RANK_CPUS (see the fork note there).
_RANK_PID = os.getpid()


def required_omp_threads(environment=None):
    """Read the single OpenMP team size used by a rank of a numerical test.

    Arguments:
      environment = mapping of environment variables, or None for this process.

    Returns:
      The requested number of threads as a positive integer. The race
      checks separately require a team large enough to run in parallel.
    """
    if environment is None:
        environment = os.environ
    value = environment.get("OMP_NUM_THREADS")
    if not value or not value.isascii() or not value.isdecimal() or 1 > int(value):
        raise ValueError(
            f"OMP_NUM_THREADS={value!r}. Set it to one positive integer "
            "within the rank's CPU allocation before starting Python."
        )
    return int(value)


def omp_max_threads(library):
    """Read the OpenMP team limit from the library used for this calculation.

    Arguments:
      library = ctypes.CDLL handle to the loaded native interface.

    Returns:
      The C int returned by omp_get_max_threads(void). This is the upper
      limit for the next parallel region, not a count of busy cores.
    """
    import ctypes

    maximum = library.omp_get_max_threads
    maximum.argtypes = []
    maximum.restype = ctypes.c_int
    return maximum()


def _set_cpus(cpus):
    """Set and verify the calling thread's mask, including after a failed launch.

    Linux can silently intersect cpus with the current job allocation.
    Refuse a partial assignment instead of recording a misleading timing.
    """
    # sched_setaffinity asks for the given CPUs, but the kernel keeps
    # the thread inside the job's own allocation: it may grant only
    # the overlap of the two sets, without raising an error. Read the
    # mask back and stop when the grant is not exactly what was asked.
    os.sched_setaffinity(0, cpus)
    actual = os.sched_getaffinity(0)
    if actual != cpus:
        raise RuntimeError(
            f"Expected CPUs {sorted(cpus)}, got {sorted(actual)}. "
            "Check the MPI rank binding and the job allocation."
        )


def run_worker(
    args,  # command and arguments for one isolated evaluation
    **options,  # unchanged subprocess.run options, including env and timeout
):
    """Run a worker with the original rank mask and return its CompletedProcess.

    subprocess.run starts the command in args as a new process, waits
    for it to finish, and returns a CompletedProcess object carrying
    the exit code and any captured output. The **options parameter
    collects every extra keyword argument of this function into a
    dictionary, and **options in the calls below passes them on to
    subprocess.run unchanged, so callers keep the normal subprocess
    options (env, timeout, capture_output, ...).

    With check=True, a nonzero exit status raises subprocess.CalledProcessError.
    The exception carries the failed command in cmd and its exit status in
    returncode. The worker's own diagnostic explains what went wrong.

    A worker inherits its CPU limit at launch. Linux can start it in two
    steps, fork (duplicate the calling process, and with it the
    calling thread's CPU mask) and exec (replace the duplicate with
    the new program, which keeps that mask as its starting one). So a
    child launched from a one-core thread starts on one core.

    Keep the thread count, OpenMP placement policy and BLAS settings set
    by the caller. Restore only this thread in the parent, even on a
    timeout or launch error. Other OpenMP threads keep their own bindings.
    macOS has no Linux affinity API. A fork without exec also has no
    independent startup mask, so leave its restrictions in place.
    """
    # The fork guard: a fork without exec (how Python's multiprocessing
    # starts children on Linux by default) copies this module's globals
    # into a child that still runs the parent's already-started OpenMP
    # runtime, with threads bound long ago. Widening that copy's mask
    # would change nothing, so only the process that recorded _RANK_PID
    # widens; any other process, and any platform where RANK_CPUS was
    # never recorded, launches plainly.
    if RANK_CPUS is None or os.getpid() != _RANK_PID:
        return subprocess.run(args, **options)

    # A pytest plug-in could initialize OpenMP before the harness imports.
    # RANK_CPUS would then record the already-collapsed one-core mask,
    # and the rank's other CPU IDs are unknown and cannot be guessed.
    # Never guess the other CPU IDs or accept a collapsed race check:
    # during a test run, refuse a thread request larger than the
    # recorded set, because those threads would share cores and the
    # race checks would lose their real concurrency.
    child_env = options.get("env")
    if child_env is None:
        child_env = os.environ
    requested = child_env.get("OMP_NUM_THREADS", "")
    if ((child_env.get("COCOA_TEST_RUN") or os.environ.get("COCOA_TEST_RUN"))
            and requested.isdecimal()
            and int(requested) > len(RANK_CPUS)):
        raise RuntimeError(
            f"Requested {requested} OpenMP threads but the test rank started "
            f"with CPUs {sorted(RANK_CPUS)}. Check the MPI binding and load "
            "shared_test_units before native libraries."
        )

    # current = this thread's CPUs right now. When no runtime narrowed
    # them, nothing needs widening (a set and a frozenset with the same
    # members compare equal, so == works across the two types).
    current = os.sched_getaffinity(0)
    if current == RANK_CPUS:
        return subprocess.run(args, **options)

    # A mask that is neither the rank set nor contained in it means
    # RANK_CPUS no longer describes this rank (the thread was re-bound
    # after import). Widening to it would move the worker onto CPUs
    # that belong to another rank, so stop instead.
    if not current.issubset(RANK_CPUS):
        raise RuntimeError(
            f"Current CPUs {sorted(current)} are outside the initial rank mask "
            f"{sorted(RANK_CPUS)}. Check when the MPI rank was bound."
        )

    # try/finally: the finally block runs however the try block ends -
    # a normal return, a failed launch, or a timeout exception - so
    # this thread never stays widened past the launch by accident.
    try:
        _set_cpus(RANK_CPUS)
        return subprocess.run(args, **options)
    finally:
        _set_cpus(current)


# Schedule the fiducial checks and log the work done by each MPI rank.
#
# Under mpirun, every rank runs its own pytest process over the same
# collected tests. distribute_classes gives each test one owner rank and
# deselects the rest, so the ranks share the fiducial checks without
# evaluating any model twice.
#
# Tests move in groups. All methods of one test class share the model
# their class setup builds once. The printed group label retains its
# historical wording. A method whose factory sets mpi_independent_cost
# carries its own work and is assigned alone. _FIXTURE_COST gives each
# known class a fixed relative weight; the heaviest groups go first to
# the least loaded rank. The weights never depend on the run's timings, so
# every rank computes the same assignment and a consistency check can
# compare the plans across ranks.
#
# RankTimes prints per-test and per-group elapsed seconds at the end of
# each rank's run; terminal_output.py recognizes those labeled lines
# when it summarizes the step.

# Relative work per test. A class's shared setup can build a full
# model, evaluate a stencil or run several whole predictions. Cheap
# input checks count as one. These weights never depend on the run's
# timings.
_FIXTURE_COST = {
    "TestNonLimberTolerance": 5,
    "TestNonLimberEndpoint": 4,
    "TestNonLimberGG": 12,
    "TestNonLimberGGL": 12,
    "TestNonLimberLowrankGG": 12,
    "TestCacheConsistency": 12,
    "TestEmul2Advisory": 10,
    "TestEE2Modifications": 8,
    "TestHalofitVsEE2": 12,
    "TestWggScaleCut": 6,
    "TestFastptTatt": 6,
    "TestPhotozConventions": 8,
}


def class_owners(
    parents,  # shared-setup group or independent job for each selected pytest item
    size,  # MPI rank count
    weights=None,  # fixed cost per item, in collection order
):
    """Assign heavy groups first and return one owner per test in input order."""
    if weights is None:
        weights = [1] * len(parents)
    costs = Counter()
    for group, weight in zip(parents, weights, strict=True):
        costs[group] += weight

    load = [0] * size
    owners = {}
    for group, cost in costs.most_common():
        rank = min(range(size), key=load.__getitem__)
        owners[group] = rank
        load[rank] += cost

    return [owners[group] for group in parents]


def _job(item):
    """Split only methods whose factory explicitly gives them independent work."""
    cost = getattr(item.obj, "mpi_independent_cost", None)
    if cost is None:
        cost = getattr(item.cls, "mpi_independent_cost", None)
    if cost is not None:
        return item.nodeid, cost

    # Keep module functions and all methods using a shared model or
    # output file together, including their setup and restoration.
    group = item.parent.nodeid
    return group, _FIXTURE_COST.get(item.parent.name, 1)


class RankTimes:
    """Collect elapsed seconds for this rank while pytest runs its own tests."""

    def __init__(self, rank):
        """Start a fresh report for one pytest invocation."""
        self.rank = rank
        self.times = {}
        self.parents = {}

    def pytest_collection_finish(self, session):
        """Record each test's group before a setup can fail or skip a test."""
        for item in session.items:
            self.parents[item.nodeid] = item.parent

    def pytest_runtest_logreport(self, report):
        """Include setup and teardown in the work, even when a setup fails."""
        phases = self.times.setdefault(report.nodeid, Counter())
        phases[report.when] += report.duration

    def pytest_terminal_summary(self, terminalreporter):
        """Write the local totals before MPI finalization, with no barrier."""
        if not self.times:
            return
        groups = Counter()
        for nodeid, phases in self.times.items():
            groups[self.parents[nodeid]] += sum(phases.values())
            terminalreporter.write_line(
                f"MPI test rank {self.rank}  {nodeid}  "
                f"setup {phases['setup']:.3f} s  call {phases['call']:.3f} s  "
                f"teardown {phases['teardown']:.3f} s"
            )

        # Counter accumulates the test phases by parent setup. The FAST-PT sweep
        # also reports its local work before ranks wait for one another.
        for parent, seconds in groups.items():
            terminalreporter.write_line(
                f"MPI fixture rank {self.rank}  {parent.nodeid}  {seconds:.3f} s"
            )
            sweep = getattr(parent.obj, "mpi_sweep_work", None)
            if sweep is not None:
                points, work = sweep
                terminalreporter.write_line(
                    f"MPI FAST-PT rank {self.rank}  {points} comparisons  "
                    f"{work:.3f} s before gather"
                )
        terminalreporter.write_line(
            f"MPI pytest rank {self.rank}  {len(self.times)} tests  "
            f"{sum(groups.values()):.3f} s"
        )


def distribute_fastpt(config, items, comm):
    """Run standalone FAST-PT checks once and keep every rank in the sweep.

    Sweep methods distribute their own points. The single-point and
    kernel checks have no collective work and only need rank zero.
    """
    import pytest

    if comm.Get_rank() == 0:
        return
    standalone = ("TestFastptTatt", "TestFastptKernelParity")
    others = [item for item in items if item.parent.name in standalone]
    if not others:
        return
    config.hook.pytest_deselected(items=others)
    items[:] = [item for item in items if item.parent.name not in standalone]
    if not items:
        # A parity-only selection can leave all nonzero ranks idle.
        pytest.exit("No additional FAST-PT checks for this rank", returncode=0)


def distribute_classes(
    config,  # pytest configuration
    items,  # selected pytest items, modified in place
    comm,  # MPI communicator
):
    """Assign whole shared-setup groups and isolated jobs after pytest applies the selection."""
    import pytest

    groups = []
    weights = []
    for item in items:
        group, weight = _job(item)
        groups.append(group)
        weights.append(weight)

    owners = class_owners(
        parents=groups,
        size=comm.Get_size(),
        weights=weights,
    )
    # An inconsistent selection or assignment could omit a test or
    # let two ranks write the same record.
    plan = [(item.nodeid, rank) for item, rank in zip(items, owners, strict=True)]
    if any(other != plan for other in comm.allgather(plan)):
        raise pytest.UsageError("MPI ranks collected or assigned different fiducial tests.")

    rank = comm.Get_rank()
    if 0 == rank:
        counts = [owners.count(worker) for worker in range(comm.Get_size())]
        print(f"Fiducial tests per rank: {counts}", flush=True)

    if comm.Get_size() > 1 and hasattr(comm, "Barrier"):
        # Wait after pytest has flushed its summary, before mpi4py handles a
        # failing rank's exit status. Idle ranks must wait as well.
        def finish_together():
            sys.stdout.flush()
            sys.stderr.flush()
            mpi = sys.modules.get("mpi4py.MPI")
            if mpi is not None and mpi.Is_initialized() and not mpi.Is_finalized():
                comm.Barrier()
                clear_abort = getattr(mpi, "_set_abort_status", None)
                if clear_abort is not None:
                    clear_abort(0)

        atexit.register(finish_together)

    local = []
    others = []
    for item, owner in zip(items, owners, strict=True):
        if rank == owner:
            local.append(item)
        else:
            others.append(item)
    if items and not local:
        # Pytest treats an empty collection as a failure. This rank has
        # no work only because other ranks own every selected group.
        pytest.exit("No additional fiducial classes for this rank", returncode=0)
    config.hook.pytest_deselected(items=others)
    items[:] = local
    config.pluginmanager.register(RankTimes(rank=rank))


def assert_clean_array_shutdown(
    ci,  # the project extension loaded by the parent test
    calculation,  # Python statements using ci and np at module scope
):
    """Keep a notebook result alive until Python tears down the interpreter.

    Each child starts with a fresh extension. Calling another native function
    first can initialize the NumPy allocator in the code that later frees the
    array, hiding a crash. Check the exit status even if the numbers passed.
    """
    program = """
import importlib
from pathlib import Path
import sys

name, filename, order = sys.argv[1:]
path = Path(filename).resolve()
sys.path.insert(0, str(path.parent))
if order == "numpy-first":
    import numpy as np
ci = importlib.import_module(name)
if Path(ci.__file__).resolve() != path:
    raise RuntimeError(f"Loaded {ci.__file__} instead of {path}")
import numpy as np
"""
    # Distinguish an early exit from a crash after the numerical checks.
    program += calculation + "\nprint('Array checked', flush=True)\n"
    for order in ("native-first", "numpy-first"):
        child = run_worker(
            args=[
                sys.executable, "-B", "-c", program,
                ci.__name__, ci.__file__, order,
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert 0 == child.returncode and "Array checked" in child.stdout, (
            f"{ci.__name__} ({order}) exited with {child.returncode}\n"
            f"{child.stdout}{child.stderr}"
        )


# Assert that a compiled interface's log setters control C diagnostics.

def assert_compiled_log_level_setters(
    ci,  # compiled interface exposing the C logger and Python setters
    capfd,  # pytest capture of the C diagnostic stream
):
    """Info, debug, then info must filter the same C logger."""
    library = ctypes.CDLL(ci.__file__)
    emit = library.log_log
    emit.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p)
    emit.restype = None

    # Each setter changes the native threshold. A Python-only log filter could hide a
    # failure to update the compiled library.
    for setter, threshold in (
        (ci.set_log_level_info, 2),
        (ci.set_log_level_debug, 1),
        (ci.set_log_level_info, 2),
    ):
        setter()
        capfd.readouterr()
        for level in range(6):
            marker = f"cocoa-log-probe-{level}".encode()
            emit(level, b"probe.c", 1, marker)
        output = capfd.readouterr().err
        for level in range(6):
            marker = f"cocoa-log-probe-{level}"
            assert (marker in output) == (level >= threshold), output


# Capture the rank's CPU mask before a test script or a pytest plug-in loads OpenMP.
#
# The MPI launcher has already assigned this rank its cores. Run the original
# script or module in this interpreter so it keeps that exact startup mask.


def run_rank_command():
    """Forward the original arguments, import search path and exit status."""
    sys.path[0] = str(Path(__file__).resolve().parents[1])

    # Remove the wrapper name so the target sees the same argument list as a direct
    # Python launch.
    sys.argv.pop(0)
    if not sys.argv or sys.argv == ["-m"]:
        raise SystemExit("Give a Python script or -m followed by a module name")
    if "-m" == sys.argv[0]:
        sys.argv.pop(0)
        sys.path.insert(0, str(Path.cwd()))
        runpy.run_module(
            mod_name=sys.argv[0],
            run_name="__main__",
            alter_sys=True,
        )
    else:
        script = Path(sys.argv[0]).resolve()
        sys.path.insert(0, str(script.parent))
        runpy.run_path(str(script), run_name="__main__")


# Check each MPI rank's cores and the OpenMP teams of a fresh numerical worker.
#
# Run through the survey launcher before the first calculation. Linux only.
# Rank zero builds a short integer loop without linking an OpenMP library.
# The probe resolves each parallel region through the already loaded CosmoLike
# or CAMB binary. CPU/wall is the sum of CPU seconds spent inside that loop
# by its members, divided by elapsed seconds for the parallel region.


HERE = Path(__file__).resolve().parent


def build_loop(directory):
    """Compile one probe per launch and return its path for all local ranks.

    Keep the library in the run directory (or the system temporary directory
    if none was supplied). The MPI ranks can still have it mapped after the
    measurements. A shared filesystem may defer deletion until they exit.
    """
    compiler = os.environ.get("C_COMPILER") or os.environ.get("CC") or "cc"
    command = shlex.split(compiler)
    # A resume must never overwrite another launch's mapped library.
    descriptor, output = tempfile.mkstemp(
        prefix="worker_loop-",
        suffix=".so",
        dir=directory,
    )
    os.close(descriptor)
    command.extend([
        "-std=gnu11",
        "-O2",
        "-shared",
        "-fPIC",
        str(HERE / "worker_loop.c"),
        "-o",
        output,
        "-ldl",
    ])
    try:
        run_worker(args=command, check=True)
    except Exception:
        # No rank has received this path yet.
        Path(output).unlink(missing_ok=True)
        raise
    return output


def libraries(project):
    """Import both tested libraries and check the live BLAS thread count.

    Return the native library paths, including the project interface
    under project/interface, for runtime lookup and the rank-zero log.
    """
    sys.path.insert(0, str(project / "interface"))
    interface = importlib.import_module(f"cosmolike_{project.name}_interface")
    from camb.baseconfig import CAMBL
    from threadpoolctl import threadpool_info

    for pool in threadpool_info():
        if "blas" == pool["user_api"] and 1 != pool["num_threads"]:
            raise RuntimeError(
                f"{pool['filepath']} uses {pool['num_threads']} BLAS threads. "
                "Set OPENBLAS_NUM_THREADS=1 and MKL_NUM_THREADS=1 before launch."
            )
    return {"CosmoLike": interface.__file__, "CAMB": CAMBL}


def log_dependencies(paths):
    """Log the actual Linux linker resolution for the survey, CAMB and installed EE2."""
    binaries = dict(paths)
    ee2 = importlib.util.find_spec("euclidemu2")
    if ee2 is not None:
        binaries["EE2"] = ee2.origin
    else:
        print("EE2 is not installed. No EE2 dependencies to inspect.")

    # The full linker output stays in the log. Only the names of the resolved OpenMP
    # libraries enter the short summary.
    linked = []
    for name, path in binaries.items():
        result = run_worker(
            args=["ldd", path],
            capture_output=True,
            text=True,
            check=True,
        )
        print(f"ldd {name} {path}\n{result.stdout}", flush=True)
        runtimes = []
        for line in result.stdout.splitlines():
            if line.strip().startswith(("libgomp", "libomp.", "libiomp5")):
                runtimes.append(line.split()[0])
        linked.append(f"{name} {', '.join(runtimes) or 'no OpenMP dependency found'}")
    print("OpenMP libraries\t" + "\t".join(linked), flush=True)


def measure(
    helper,  # path of the private compiled probe
    paths,  # name to already loaded shared library
    threads,  # number of physical cores assigned to this MPI rank
):
    """Return the runtime path and CPU/wall ratio for each loaded binary.

    The C function refuses a wrong team size, masks outside this rank,
    shared places or incomplete coverage, even at a high CPU/wall ratio.
    """
    probe = ctypes.CDLL(helper).probe
    probe.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    probe.restype = ctypes.c_int

    # A CPU mask is a set. Sort the IDs before passing them to C so parent and worker
    # results have a common order.
    ids = sorted(RANK_CPUS)
    array = (ctypes.c_int * len(ids))(*ids)
    results = {}
    for name, path in paths.items():
        ratio = ctypes.c_double()
        runtime = ctypes.create_string_buffer(4096)
        status = probe(
            os.fsencode(path),
            threads,
            array,
            len(ids),
            ctypes.byref(ratio),
            runtime,
            len(runtime),
        )
        detail = os.fsdecode(runtime.value)
        if status:
            raise RuntimeError(f"{name} OpenMP probe failed. {detail}")
        results[name] = dict(ratio=ratio.value, runtime=detail)
    return results


def physical_cores(cpus):
    """Use sibling lists to detect two ranks on different threads of one core."""
    topology = Path("/sys/devices/system/cpu")
    cores = set()
    for cpu in cpus:
        path = topology / f"cpu{cpu}" / "topology/thread_siblings_list"
        cores.add(path.read_text().strip())
    return sorted(cores)


def validate(
    rows,  # ordered rank reports
    threads,  # number of requested cores per rank
):
    """List placement and throughput failures without rounding the comparison."""
    problems = []
    occupied = set()
    # Puma requires at least four CPUs' worth of simultaneous work for
    # five threads. Keep the same 80% threshold on smaller allocations.
    minimum = 0.8 * threads
    for rank, row in enumerate(rows):
        if "error" in row:
            problems.append(f"rank {rank}  {row['error']}")
            continue
        cores = set(row["cores"])
        if len(cores) != threads or occupied.intersection(cores):
            problems.append(f"rank {rank}  expected {threads} exclusive cores, got {sorted(cores)}")
        occupied.update(cores)
        if row["child"]["cpus"] != row["cpus"]:
            problems.append(
                f"rank {rank}  child CPUs {row['child']['cpus']} differ from rank {row['cpus']}"
            )
        for name in ("CosmoLike", "CAMB"):
            value = row["child"]["results"][name]["ratio"]
            if not math.isfinite(value) or value < minimum:
                problems.append(
                    f"rank {rank}  {name} worker CPU/wall {value:.6g}, required ≥ {minimum:g}"
                )
    return problems


def run_rank(
    args,  # parsed survey and rank layout
    helper,  # path returned by build_loop
    rank,  # local rank for the dependency log
):
    """Load both libraries in the parent before starting the measured child."""
    paths = libraries(project=args.project)
    if 0 == rank:
        log_dependencies(paths=paths)
    parent = measure(helper=helper, paths=paths, threads=args.threads)
    before = os.sched_getaffinity(0)
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--preflight",
        str(args.project),
        "--threads",
        str(args.threads),
        "--worker",
        helper,
    ]

    # Launch after the numerical imports, when OpenMP may have reduced the calling
    # thread to one core.
    child = run_worker(
        args=command,
        capture_output=True,
        text=True,
        timeout=90,
    )

    # The child needs the full rank, but the original calling thread must recover its
    # own mask even after a failed launch.
    if os.sched_getaffinity(0) != before:
        raise RuntimeError("The launching thread did not recover its OpenMP binding.")
    if child.returncode:
        raise RuntimeError(f"worker exited {child.returncode}\n{child.stdout}\n{child.stderr}")
    return dict(
        cpus=sorted(RANK_CPUS),
        cores=physical_cores(cpus=RANK_CPUS),
        parent=parent,
        child=json.loads(child.stdout.splitlines()[-1]),
    )


def check(args):
    """Run the check collectively so a failed child cannot strand its peers."""
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    hosts = comm.allgather(socket.gethostname())
    if comm.size != args.ranks or 1 != len(set(hosts)):
        raise RuntimeError(f"Expected {args.ranks} ranks on one node. Got {hosts}.")

    # Build the helper once. Broadcasting its path also lets every rank take the same
    # exit if compilation fails.
    helper = None
    if 0 == comm.rank:
        try:
            helper = build_loop(directory=args.directory)
        except Exception as error:
            print(f"FAIL  Could not compile the OpenMP probe. {error}", flush=True)
    helper = comm.bcast(helper, root=0)
    if helper is None:
        return 1
    try:
        row = run_rank(args=args, helper=helper, rank=comm.rank)
    except (Exception, SystemExit) as error:
        row = dict(error=f"{type(error).__name__} {error}")

    # Gather error descriptions as well as successes. Rank zero needs every result to
    # detect overlapping CPU assignments.
    rows = comm.gather(row, root=0)

    problems = None
    if 0 == comm.rank:
        for rank, row in enumerate(rows):
            print(f"OpenMP rank {rank}\t{json.dumps(row, sort_keys=True)}", flush=True)
        problems = validate(rows=rows, threads=args.threads)
        for reason in problems:
            print(f"FAIL  {reason}", flush=True)
        if not problems:
            print(f"OpenMP checked {comm.size} ranks × {args.threads} cores. "
                  f"CosmoLike and CAMB worker CPU/wall ≥ {0.8 * args.threads:g}.", flush=True)
    return int(bool(comm.bcast(problems, root=0)))


def preflight():
    """Check a rank group or measure its single isolated worker."""
    parser = argparse.ArgumentParser(
        prog="worker_process.py --preflight",
        description="Check the CPU allocation of each rank and numerical worker.",
    )
    parser.add_argument("project", type=Path, help="Survey folder under Cocoa/projects")
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--ranks", type=int, default=18)
    parser.add_argument("--directory", type=Path, help="Scratch directory for this run")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()

    # On systems without Linux affinity masks, report a skip before calling the
    # platform-specific probes.
    if RANK_CPUS is None:
        if "0" == os.environ.get("OMPI_COMM_WORLD_RANK", "0"):
            print("skipped: no affinity API", flush=True)
        return 0
    if args.worker:
        paths = libraries(project=args.project)
        results = measure(helper=args.worker, paths=paths, threads=args.threads)
        print(json.dumps(dict(cpus=sorted(RANK_CPUS), results=results)), flush=True)
        return 0
    return check(args=args)


def main():
    """Capture the CPU allocation once, then launch a rank or its placement test."""
    if sys.argv[1:2] == ["--preflight"]:
        sys.argv.pop(1)
        return preflight()
    if 2 > len(sys.argv) or sys.argv[1] in ("--help", "-h"):
        print("worker_process.py SCRIPT [ARGS] | -m MODULE [ARGS] | --preflight PROJECT")
        return 0 if 2 <= len(sys.argv) else 2
    return run_rank_command()
