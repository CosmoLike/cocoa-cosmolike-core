"""Keep each numerical subprocess on the CPUs assigned to its MPI rank.

Linux starts a child on the calling thread's CPUs. With OpenMP binding
enabled, the main thread can occupy just the first core of a larger
team. Save the rank's mask before importing any numerical libraries.
This module must therefore use only the standard library.
"""

import os
from pathlib import Path
import re
import subprocess
import sys


def rank_cpus(
    maps,  # /proc/self/maps before numerical imports
    cpus,  # CPUs visible to the launching thread
    requested,  # OMP_NUM_THREADS, possibly unset
):
    """Reject a late or undersized Linux mask before any worker can inherit it.

    File names such as libgomp.so.1.0.0 and libgomp-<hash>.so.1 are
    both common. A loaded runtime may already have pinned this thread.
    Its affinity would describe a single OpenMP place rather than the
    original MPI rank. The full mask cannot safely be inferred then.
    """
    runtime = re.search(r"/(lib(?:gomp|iomp5|omp)(?:[-.][^/\s]*)?\.so(?:\.[^/\s]+)?)\b", maps)
    if runtime:
        raise RuntimeError(
            f"{runtime[1]} is already mapped. shared_test_units must be imported "
            "before CosmoLike, CAMB or EE2 to capture the MPI rank's CPU mask."
        )
    first = requested.split(",")[0].strip()
    if first.isdecimal() and int(first) > 1 and int(first) > len(cpus):
        raise RuntimeError(
            f"OMP_NUM_THREADS={requested} but the rank has only CPUs {sorted(cpus)}. "
            "Check the MPI rank binding and --map-by numa:pe allocation."
        )
    return frozenset(cpus)


# mpirun sets affinity before Python starts. A five-core rank may own
# CPUs 49 to 53, for example. The thread count alone cannot tell us which.
RANK_CPUS = None
if sys.platform == "linux":
    RANK_CPUS = rank_cpus(
        maps=Path("/proc/self/maps").read_text(errors="replace"),
        cpus=os.sched_getaffinity(0),
        requested=os.environ.get("OMP_NUM_THREADS", ""),
    )
_RANK_PID = os.getpid()


def _set_cpus(cpus):
    """Set and verify the calling thread's mask, including after a failed launch.

    Linux can silently intersect cpus with the current job allocation.
    Refuse a partial assignment instead of recording a misleading timing.
    """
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

    Keep the thread count, OpenMP placement policy and BLAS settings set
    by the caller. Restore only this thread in the parent, even on a
    timeout or launch error. Other OpenMP threads keep their own bindings.
    macOS has no Linux affinity API. A fork without exec also has no
    independent startup mask, so leave its restrictions in place.
    """
    if RANK_CPUS is None or os.getpid() != _RANK_PID:
        return subprocess.run(args, **options)

    # A pytest plug-in could initialize OpenMP before the harness imports.
    # Never guess the other CPU IDs or accept a collapsed race check.
    requested = os.environ.get("OMP_NUM_THREADS", "")
    if (os.environ.get("COCOA_TEST_RUN") and requested.isdecimal()
            and int(requested) > len(RANK_CPUS)):
        raise RuntimeError(
            f"Requested {requested} OpenMP threads but the test rank started "
            f"with CPUs {sorted(RANK_CPUS)}. Check the MPI binding and load "
            "shared_test_units before native libraries."
        )
    current = os.sched_getaffinity(0)
    if current == RANK_CPUS:
        return subprocess.run(args, **options)
    if not current.issubset(RANK_CPUS):
        raise RuntimeError(
            f"Current CPUs {sorted(current)} are outside the initial rank mask "
            f"{sorted(RANK_CPUS)}. Check when the MPI rank was bound."
        )

    try:
        _set_cpus(RANK_CPUS)
        return subprocess.run(args, **options)
    finally:
        _set_cpus(current)
