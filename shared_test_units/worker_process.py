"""Keep each numerical subprocess on the CPUs assigned to its MPI rank.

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
"""

import os
from pathlib import Path
import re
import subprocess
import sys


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

    Why the child needs this at all: Linux creates a process in two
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
    requested = os.environ.get("OMP_NUM_THREADS", "")
    if (os.environ.get("COCOA_TEST_RUN") and requested.isdecimal()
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
