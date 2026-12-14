"""Replay the LSST Y1 EE2 boost with and without binding the launching thread.

From an activated Cocoa/ shell on a compute allocation run

    python external_modules/code/cosmolike_core/dev_scripts/diagnose_ee2_threads.py

The saved ten cosmologies need neither CAMB nor a new survey run. The
original MPI rank had five CPUs. Compare one and four threads since both
fit in that allocation. Each timing worker uses the same OpenMP settings
in both runs. Only its parent's OpenMP binding changes.

On Linux the child inherits the CPU mask of the thread starting it.
Read that mask before importing numerical libraries. Once OpenMP starts,
the main thread alone can have a narrow mask even in a healthy team.
CPU/wall counts the CPUs used on average during the actual boost calls.
"""

import argparse
import ctypes
import hashlib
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
    """Time ten boosts and print a JSON row with timings and thread placement.

    Arguments:
      directory = saved EE2 benchmark with parameters, redshifts and k in h/Mpc.
      threads = requested OpenMP team size for this isolated interpreter.

    Load the Cocoa extension and set its OpenMP team. Refuse a different
    training set, invalid inputs or nonpositive or nonfinite boost arrays.
    Hash the ten redshift by wavenumber grids for comparison across workers.
    """
    inherited = cpu_list()
    import euclidemu2
    import numpy as np
    from threadpoolctl import threadpool_info

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from shared_test_units.ee2_benchmark import PARAMETERS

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

    emulator = euclidemu2.PyEuclidEmulator()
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
    print(json.dumps(result), flush=True)


def launch(
    directory,  # saved benchmark
    mode,  # role of the new Python process
    environment,  # fixed before the OpenMP runtime loads
):
    """Run mode in a fresh interpreter with environment set before imports.

    Pass directory through unchanged. Return the final JSON object after
    package notices, or raise with the child's output on a nonzero exit.
    """
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        str(directory),
        "--mode",
        mode,
    ]
    completed = subprocess.run(
        args=command,
        env=environment,
        stdout=subprocess.PIPE,
        text=True,
    )
    if completed.returncode:
        raise RuntimeError(f"{mode} exited with {completed.returncode}\n{completed.stdout}")
    return json.loads(completed.stdout.splitlines()[-1])


def parent(directory):
    """Launch two replays of directory and print their rows and parent CPU masks.

    On Linux restrict this subprocess to five CPUs before importing the
    survey code. Refuse a smaller allocation so both trials fit.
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
    tests = Path(os.environ["ROOTDIR"]) / "projects/lsst_y1/tests"
    sys.path.insert(0, str(tests))
    import cocoa_test_utils as survey
    from shared_test_units.freeze import configure_nmodels_threads

    configure_nmodels_threads(u=survey)
    before_launch = cpu_list()
    rows = []
    for threads in (1, 4):
        env = os.environ.copy()
        env["OMP_PROC_BIND"] = "close"
        env["OMP_NUM_THREADS"] = "1"
        env["OMP_THREAD_LIMIT"] = str(threads)
        result = launch(
            directory=directory,
            mode=str(threads),
            environment=env,
        )
        result["threads"] = threads
        rows.append(result)

    print(json.dumps(dict(initial=initial, launcher=before_launch, rows=rows)), flush=True)


def compare(directory):
    """Replay directory with two parent bindings and print a comparison table.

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
    for binding in ("close", "false"):
        env["OMP_PROC_BIND"] = binding
        report = launch(
            directory=directory,
            mode="parent",
            environment=env,
        )
        print(f"Parent binding {binding}\tCPUs before imports {report['initial']}"
              f"\tbefore launch {report['launcher']}")
        print("\tRequest\tInherited CPUs\tPlaces\tMean ms\tCPU/wall\tActive thread masks")
        for row in report["rows"]:
            hashes.add(row["boost"])
            binaries.add(row["binary"])
            masks = row["active"] or "unavailable"
            print(f"\t{row['threads']}\t{row['inherited']:<14}\t{row['places']}"
                  f"\t{row['ms']:.2f}\t{row['cpu_per_wall']:.2f}\t{masks}", flush=True)
            if ("false" == binding and hasattr(os, "sched_getaffinity")
                    and row["places"] < row["threads"]):
                print("WARNING  The control has too few OpenMP core places "
                      "to establish scaling. Check the allocated CPUs.")

    if 1 != len(hashes) or 1 != len(binaries):
        raise RuntimeError("The EE2 binary or boost arrays changed between replay rows.")
    print("Boost arrays identical across all four rows.")
    if binaries != {record["timings"]["cocoa1"]["binary_sha256"]}:
        print("WARNING  The installed EE2 binary differs from the saved benchmark.")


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
        "--mode",
        choices=("compare", "parent", "1", "4"),
        default="compare",
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()
    if "ROOTDIR" not in os.environ:
        parser.error("Source start_cocoa.sh in Cocoa/ before running the diagnostic.")
    if "compare" == args.mode:
        compare(directory=args.directory.resolve())
    elif "parent" == args.mode:
        parent(directory=args.directory)
    else:
        worker(directory=args.directory, threads=int(args.mode))


if "__main__" == __name__:
    main()
