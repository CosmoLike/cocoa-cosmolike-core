"""Check each MPI rank's cores and the OpenMP teams of a fresh numerical worker.

Run through the survey launcher before the first calculation. Linux only.
Rank zero builds a short integer loop without linking an OpenMP library.
The probe resolves each parallel region through the already loaded CosmoLike
or CAMB binary. CPU/wall is the sum of CPU seconds spent inside that loop
by its members, divided by elapsed seconds for the parallel region.
"""

import argparse
import ctypes
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shlex
import socket
import sys
import tempfile


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from shared_test_units.worker_process import RANK_CPUS, run_worker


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
        str(args.project),
        "--threads",
        str(args.threads),
        "--worker",
        helper,
    ]
    child = run_worker(
        args=command,
        capture_output=True,
        text=True,
        timeout=90,
    )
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


def main():
    """Check a rank group or measure its single isolated worker."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="Survey folder under Cocoa/projects")
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--ranks", type=int, default=18)
    parser.add_argument("--directory", type=Path, help="Scratch directory for this run")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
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


if __name__ == "__main__":
    sys.exit(main())
