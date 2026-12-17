"""Check rank and worker CPU use while replaying the LSST Y1 EE2 boost.

From an activated Cocoa/ shell on a compute allocation run

    python external_modules/code/cosmolike_core/dev_scripts/diagnose_ee2_threads.py

Keep the parent and workers bound to the allocated cores. With --mpi,
measure the parent and the fixed child on every rank at OMP_NUM_THREADS.
The ten stored cosmologies need neither CAMB nor a new survey run.

On Linux the child inherits the CPU mask of the thread starting it.
Read that mask before importing numerical libraries. Once OpenMP starts,
the main thread alone can have a narrow mask even in a healthy team.
CPU/wall counts the CPUs used on average during the actual boost calls.
"""

import argparse
from contextlib import redirect_stdout
import ctypes
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter, process_time


def cpu_list():
    """Show the calling thread's allowed logical CPUs where the OS exposes them."""
    if not hasattr(os, "sched_getaffinity"):
        return "unavailable"
    return ",".join(str(cpu) for cpu in sorted(os.sched_getaffinity(0)))


def thread_ticks():
    """Read Linux user and system CPU ticks for this worker's live threads."""
    tasks = Path("/proc/self/task")
    if not tasks.is_dir() or not hasattr(os, "sched_getaffinity"):
        return {}
    ticks = {}
    for task in tasks.iterdir():
        try:
            text = (task / "stat").read_text()
        except (FileNotFoundError, ProcessLookupError):
            continue
        # The name in parentheses may contain spaces. After it the
        # first field is state (3), followed by utime and stime at 14, 15.
        fields = text.rsplit(")", 1)[1].split()
        ticks[int(task.name)] = int(fields[11]) + int(fields[12])
    return ticks


def active_threads(before):
    """Return a list of allowed CPU IDs per active thread, empty without Linux data.

    Compare thread_ticks() with the pre-replay counts in before. A CPU
    tick can include spin waiting. Read the masks alongside elapsed time.
    """
    masks = []
    for tid, ticks in thread_ticks().items():
        if ticks > before.get(tid, 0):
            try:
                masks.append(sorted(os.sched_getaffinity(tid)))
            except ProcessLookupError:
                continue
    return sorted(masks)


def worker(
    directory,  # folder containing ee2_predictions.npz and ee2_timing.json
    threads,  # requested OpenMP team for the boost alone
):
    """Time ten boosts and return a row with timings and thread placement.

    Arguments:
      directory = saved EE2 benchmark with parameters, redshifts and k in h/Mpc.
      threads   = requested OpenMP team size for this isolated interpreter.

    Load the Cocoa extension and set its OpenMP team. Refuse a different
    training set, invalid inputs or nonpositive or nonfinite boost arrays.
    Hash the ten redshift by wavenumber grids for comparison across workers.
    """
    inherited = cpu_list()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from shared_test_units.emulator_inputs_and_ee2 import PARAMETERS

    # The optional CLASS import prints a notice even for a pure EE2 boost.
    with redirect_stdout(io.StringIO()):
        import euclidemu2
    import numpy as np
    from threadpoolctl import threadpool_info

    binary = Path(euclidemu2.__file__).resolve()
    site = Path(os.environ["ROOTDIR"]) / ".local"
    if not binary.is_relative_to(site.resolve()):
        raise RuntimeError(f"Expected the Cocoa EE2 installation, loaded {binary}")

    # Match time_boost. Import BLAS with one thread, then change the
    # OpenMP setting on the runtime linked to EE2.
    runtime = ctypes.CDLL(str(binary))
    runtime.omp_set_num_threads(threads)
    maximum = runtime.omp_get_max_threads()
    limit = runtime.omp_get_thread_limit()
    dynamic = runtime.omp_get_dynamic()
    if threads != maximum or threads > limit or dynamic:
        raise RuntimeError(
            f"Requested {threads} EE2 threads with dynamic teams off. "
            f"Found maximum {maximum}, limit {limit}, dynamic {dynamic}. "
            "Check the OpenMP runtime linked to EE2."
        )
    blas = {p["num_threads"] for p in threadpool_info() if "blas" == p["user_api"]}
    if {1} != blas:
        raise RuntimeError(f"Expected single-threaded BLAS, found {blas}.")

    record = json.loads((directory / "ee2_timing.json").read_text())
    training = binary.parent / "euclidemu2/ee2_bindata.dat"
    training_digest = hashlib.sha256(training.read_bytes()).hexdigest()
    if training_digest != record["training_data_sha256"]:
        raise ValueError(
            f"EE2 training data differ from the saved run. Found {training_digest} in "
            f"{training}. Use training data with SHA-256 {record['training_data_sha256']}."
        )
    with np.load(directory / "ee2_predictions.npz") as saved:
        if list(PARAMETERS) != saved["parameter_names"].tolist():
            raise ValueError("Unexpected order of EE2 input parameters.")
        params = saved["parameters"]
        z = saved["redshifts"]
        k = saved["k_h_Mpc"]
    unique = len(np.unique(params, axis=0))
    if params.shape != (10, len(PARAMETERS)) or 10 != unique:
        raise ValueError(
            f"Expected ten distinct cosmologies with {len(PARAMETERS)} parameters. "
            f"Found shape {params.shape} and {unique} distinct rows in {directory}."
        )
    if record["grid"] != [len(z), len(k)]:
        raise ValueError(
            f"Expected grid {record['grid']}, found {[len(z), len(k)]}. "
            "Use the JSON and NPZ files from the same EE2 benchmark."
        )

    # The C++ constructor prints the training path once per rank to
    # stdout. Keep native errors on stderr and the rank table readable.
    saved_stdout = os.dup(1)
    try:
        with open(os.devnull, "w") as quiet:
            os.dup2(quiet.fileno(), 1)
            emulator = euclidemu2.PyEuclidEmulator()
    finally:
        os.dup2(saved_stdout, 1)
        os.close(saved_stdout)
    points = [dict(zip(PARAMETERS, row, strict=True)) for row in params]
    euclidemu2.get_boost2(points[-1], z, emulator, k)
    wall = 0.
    cpu = 0.
    digest = hashlib.sha256()
    before = thread_ticks()
    for point in points:
        start_cpu = process_time()
        start = perf_counter()
        nodes, boost = euclidemu2.get_boost2(point, z, emulator, k)
        wall += perf_counter() - start
        cpu += process_time() - start_cpu
        np.testing.assert_array_equal(nodes, k)
        values = np.asarray(boost)
        if (values.shape != (len(z), len(k)) or not np.isfinite(values).all()
                or np.any(values <= 0)):
            raise ValueError("Invalid EE2 boost.")
        digest.update(values.tobytes())

    result = dict(
        inherited=inherited,
        places=runtime.omp_get_num_places(),
        active=active_threads(before=before),
        ms=1000 * wall / len(points),
        cpu_per_wall=cpu / wall,
        boost=digest.hexdigest(),
        binary=hashlib.sha256(binary.read_bytes()).hexdigest(),
    )
    return result


def launch(
    directory,  # saved benchmark
    mode,  # role of the new Python process
    environment,  # fixed before the OpenMP runtime loads
):
    """Run mode in a fresh interpreter with environment set before imports.

    Pass directory through unchanged. Return the final JSON object after
    package notices, or raise with the child's output on a nonzero exit.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from shared_test_units.worker_process import run_worker

    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        str(directory),
        "--mode",
        mode,
    ]
    completed = run_worker(
        args=command,
        env=environment,
        stdout=subprocess.PIPE,
        text=True,
    )
    if completed.returncode:
        raise RuntimeError(f"{mode} exited with {completed.returncode}\n{completed.stdout}")
    return json.loads(completed.stdout.splitlines()[-1])


def load_parent():
    """Load the same compiled interface as the survey before starting workers."""
    tests = Path(os.environ["ROOTDIR"]) / "projects/lsst_y1/tests"
    sys.path.insert(0, str(tests))
    import cocoa_test_utils as survey
    from shared_test_units.freeze import configure_nmodels_threads

    configure_nmodels_threads(u=survey)


def child_boost(
    directory,  # saved EE2 input files
    threads,  # requested team size after loading BLAS
):
    """Return the child measurement and verify the calling thread's binding."""
    env = os.environ.copy()
    env["OMP_PROC_BIND"] = "close"
    env["OMP_NUM_THREADS"] = "1"
    env["OMP_THREAD_LIMIT"] = str(threads)
    before = cpu_list()
    result = launch(
        directory=directory,
        mode=str(threads),
        environment=env,
    )
    if before != cpu_list():
        raise RuntimeError(f"Parent CPUs changed from {before} to {cpu_list()}")
    result["threads"] = threads
    return result


def parent(directory):
    """Measure the bound parent and its independently launched workers.

    On Linux restrict this subprocess to five CPUs before importing the
    survey code. Refuse a smaller allocation before replaying five threads.
    """
    if hasattr(os, "sched_getaffinity"):
        allowed = sorted(os.sched_getaffinity(0))
        if 5 > len(allowed):
            raise RuntimeError(
                f"Allowed CPUs {allowed}. Start in a compute allocation "
                "with at least five allowed CPUs."
            )
        # Restrict only this subprocess, within the allocation it inherited.
        os.sched_setaffinity(0, allowed[:5])
    initial = cpu_list()
    load_parent()
    before_launch = cpu_list()
    rows = []
    for threads in (1, 4, 5):
        result = child_boost(directory=directory, threads=threads)
        if initial != result["inherited"]:
            raise RuntimeError(f"Expected {initial}, worker inherited {result['inherited']}")
        result["role"] = "worker"
        rows.append(result)
    own = worker(directory=directory, threads=5)
    own["role"] = "parent"
    own["inherited"] = initial
    own["threads"] = 5
    rows.append(own)

    print(json.dumps(dict(initial=initial, launcher=before_launch, rows=rows)), flush=True)


def compare(directory):
    """Replay directory through the shared launcher and print a comparison table.

    Each row uses the same executable and inputs. Refuse differences in
    the loaded binary or boost arrays between rows. A different binary
    from the original machine is reported separately.
    """
    record = json.loads((directory / "ee2_timing.json").read_text())
    env = os.environ.copy()
    env.update(
        COBAYA_NOMPI="1",
        OMP_NUM_THREADS="5",
        OMP_THREAD_LIMIT="5",
        OMP_PLACES="cores",
        OMP_DYNAMIC="FALSE",
        OPENBLAS_NUM_THREADS="1",
        OPENBLAS_DEFAULT_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    print("LSST Y1 EE2 replay, 10 cosmologies per row, BLAS 1", flush=True)
    if not hasattr(os, "sched_getaffinity"):
        print("CPU masks unavailable on this OS. Only the boost replay can be checked.")
    hashes = set()
    binaries = set()
    env["OMP_PROC_BIND"] = "close"
    report = launch(
        directory=directory,
        mode="parent",
        environment=env,
    )
    print(f"Parent binding close\tCPUs before imports {report['initial']}"
          f"\tbefore launch {report['launcher']}")
    print("\tRole\tRequest\tEntry CPUs\tPlaces\tMean ms\tCPU/wall\tActive thread masks")
    for row in report["rows"]:
        hashes.add(row["boost"])
        binaries.add(row["binary"])
        masks = row["active"] or "unavailable"
        print(f"\t{row['role']}\t{row['threads']}\t{row['inherited']:<14}\t{row['places']}"
              f"\t{row['ms']:.2f}\t{row['cpu_per_wall']:.2f}\t{masks}", flush=True)

    if 1 != len(hashes) or 1 != len(binaries):
        raise RuntimeError("The EE2 binary or boost arrays changed between replay rows.")
    print("Boost arrays identical across all rows.")
    if binaries != {record["timings"]["cocoa1"]["binary_sha256"]}:
        print("WARNING  The installed EE2 binary differs from the saved benchmark.")


def check_team(
    result,  # thread masks and number of OpenMP places after the warm-up
    cpus,  # rank-local CPUs before any numerical imports
    threads,  # requested number of active core places
):
    """Require a disjoint active thread mask per core within this Linux rank.

    MPI can run helper threads with access to the full rank. Exclude
    those from the count. The test uses placement, never a speed target.
    """
    used = set()
    masks = []
    for mask in result["active"]:
        if not cpus.issuperset(mask):
            raise RuntimeError(f"Active thread {mask} outside rank CPUs {sorted(cpus)}")
        if set(mask) != cpus:
            masks.append(tuple(mask))
    for mask in masks:
        if used.intersection(mask):
            raise RuntimeError(f"Overlapping core places {sorted(masks)}")
        used.update(mask)
    if result["places"] != threads or len(masks) != threads or used != cpus:
        raise RuntimeError(
            f"Expected {threads} active places on {sorted(cpus)}, "
            f"observed {result['places']} places and thread masks {result['active']}."
        )


def mpi_replay(directory):
    """Check the parent and worker on each rank of a single-node allocation.

    Each rank measures the saved EE2 inputs in directory twice. Gather
    errors along with successful rows so one bad binding cannot strand a
    peer. macOS checks numerical equality without certifying CPU affinity.
    """
    threads = int(os.environ.get("OMP_NUM_THREADS", "5"))
    if not 2 <= threads <= 5:
        raise ValueError("Choose OMP_NUM_THREADS between 2 and 5 for this check.")
    os.environ.update(
        COBAYA_NOMPI="1",
        OMP_NUM_THREADS=str(threads),
        OMP_THREAD_LIMIT=str(threads),
        OMP_PROC_BIND="close",
        OMP_PLACES="cores",
        OMP_DYNAMIC="FALSE",
        OPENBLAS_NUM_THREADS="1",
        OPENBLAS_DEFAULT_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    initial = cpu_list()
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    failure = None
    row = None
    try:
        load_parent()
        from shared_test_units.worker_process import RANK_CPUS

        own = worker(directory=directory, threads=threads)
        child = child_boost(
            directory=directory,
            threads=threads,
        )
        if child["boost"] != own["boost"] or child["binary"] != own["binary"]:
            raise RuntimeError("Parent and child EE2 binary or boost arrays differ.")
        if initial != child["inherited"]:
            raise RuntimeError(f"Expected {initial}, worker inherited {child['inherited']}")
        if RANK_CPUS is not None:
            for result in (own, child):
                check_team(
                    result=result,
                    cpus=RANK_CPUS,
                    threads=threads,
                )
        row = (initial, own, child)
    except Exception as error:
        failure = f"{type(error).__name__} {error}"

    results = comm.allgather((failure, row))
    used = set()
    errors = []
    if 0 == comm.rank:
        print("Rank\tCPUs\t\tParent CPU/wall\tChild CPU/wall\tChild ms")
    for rank, (failure, row) in enumerate(results):
        if failure:
            errors.append(f"Rank {rank}  {failure}")
            continue
        initial, own, child = row
        if "unavailable" != initial:
            cpus = set(initial.split(","))
            if used.intersection(cpus):
                errors.append(f"Rank {rank} shares CPUs with another rank on this node.")
            used.update(cpus)
        if 0 == comm.rank:
            print(f"{rank}\t{initial:<15}\t{own['cpu_per_wall']:.2f}\t\t"
                  f"{child['cpu_per_wall']:.2f}\t\t{child['ms']:.2f}")
    if errors:
        if 0 == comm.rank:
            print("\n".join(errors), flush=True)
        raise SystemExit(1)
    if 0 == comm.rank:
        print(f"Boost arrays agree for all {len(results)} parent and child pairs.")
        if used:
            print(f"Verified {threads} active places per team with no overlap across ranks.")
        else:
            print("CPU affinity unavailable on this OS. Placement was not verified.")


def main():
    """Use published LSST Y1 inputs unless the caller supplies a run folder."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "directory",
        nargs="?",
        type=Path,
        default=Path("projects/lsst_y1/tests/data_vector/figures/ee2_modifications"),
        help="Directory containing the saved EE2 timing and prediction files.",
    )
    parser.add_argument(
        "--mpi",
        action="store_true",
        help="Check each MPI rank and its worker on one node, using OMP_NUM_THREADS.",
    )
    parser.add_argument(
        "--mode",
        choices=("compare", "parent", "1", "2", "3", "4", "5"),
        default="compare",
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()
    if "ROOTDIR" not in os.environ:
        parser.error("Source start_cocoa.sh in Cocoa/ before running the diagnostic.")
    if args.mpi:
        mpi_replay(directory=args.directory.resolve())
    elif "compare" == args.mode:
        compare(directory=args.directory.resolve())
    elif "parent" == args.mode:
        parent(directory=args.directory)
    else:
        result = worker(directory=args.directory, threads=int(args.mode))
        print(json.dumps(result), flush=True)


if "__main__" == __name__:
    main()
