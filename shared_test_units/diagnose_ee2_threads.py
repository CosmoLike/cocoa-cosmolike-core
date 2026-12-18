"""Check CPU use while replaying a survey's EuclidEmulator2 (EE2) boost.

EE2 predicts the ratio of nonlinear to linear matter power. Replay ten
saved cosmologies with different thread counts and check that the ratio
is identical. This needs neither CAMB nor a new survey run.

From an activated Cocoa/ shell in a compute allocation, choose a project
for the published benchmark or pass a run's ee2_modifications directory.

    script=external_modules/code/cosmolike_core/shared_test_units/diagnose_ee2_threads.py
    python "$script" --project roman_real

How to read this module
-----------------------
benchmark identifies the survey and the EE2 binary used in the saved run.
compare starts a five-core parent. The parent loads the survey interface
before asking child_boost to start a fresh interpreter. worker times the
same inputs in both processes. With --mpi, mpi_replay repeats the pair on
each rank at OMP_NUM_THREADS and check_team verifies Linux placement.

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
import re
import subprocess
import sys
from time import perf_counter, process_time


def saved_binary(timings):
    """Find the Cocoa binary used by every measured thread count.

    Arguments:
      timings = EE2 timing rows keyed by benchmark label.

    Returns:
      The SHA-256 string identifying the saved Cocoa extension.

    Raises:
      ValueError if no Cocoa row identifies a binary or if the rows disagree.
    """
    # Labels include the thread count. The implementation field distinguishes
    # Cocoa from the upstream serial code, which has a different binary.
    if not isinstance(timings, dict):
        raise ValueError("Expected named timings in ee2_timing.json.")
    binaries = set()
    for label, row in timings.items():
        if not isinstance(row, dict):
            raise ValueError(f"Expected a timing record for {label!r}.")
        if "Cocoa" != row.get("implementation"):
            continue
        checksum = row.get("binary_sha256")
        if not isinstance(checksum, str) or not re.fullmatch("[0-9a-f]{64}", checksum):
            raise ValueError(f"Invalid binary_sha256 in Cocoa timing {label!r}.")
        binaries.add(checksum)
    if 1 != len(binaries):
        raise ValueError(
            f"Found {len(binaries)} Cocoa binaries in ee2_timing.json. "
            "Use a benchmark with one Cocoa binary across all thread counts."
        )
    return next(iter(binaries))


def benchmark(
    projects,  # path to Cocoa/projects
    directory,  # optional folder with saved timing and prediction files
    project,  # optional Cocoa project name from the command line
):
    """Match a benchmark to the survey interface that the parent must load.

    Arguments:
      projects  = absolute path to the Cocoa projects directory.
      directory = path to a run, or None to use the project's published files.
      project   = project name, or None to infer it from the record or path.

    Returns:
      A tuple of the benchmark directory, project name and binary SHA-256.

    Raises:
      ValueError for conflicting or missing survey or binary information.
      OSError if the benchmark or project test driver is missing.
    """
    if project is not None and not project.isidentifier():
        raise ValueError(f"Expected --project NAME, got {project!r}.")
    if directory is None:
        if not project:
            raise ValueError("Supply --project NAME or an EE2 benchmark directory.")
        directory = projects / project / "tests/data_vector/figures/ee2_modifications"

    # Read the project name before following any chains/ link to scratch space.
    directory = Path(os.path.abspath(directory))
    if projects in directory.parents:
        folder = directory.relative_to(projects).parts[0]
        if project is not None and project != folder:
            raise ValueError(f"--project {project} conflicts with {directory}.")
        project = folder

    record = json.loads((directory / "ee2_timing.json").read_text())
    if not isinstance(record, dict):
        raise ValueError(f"Expected a benchmark record in {directory}/ee2_timing.json.")
    saved = record.get("project")
    if project is None:
        project = saved
    if saved is not None and project != saved:
        raise ValueError(f"EE2 record names {saved!r}, requested project {project!r}.")
    if not isinstance(project, str) or not project.isidentifier():
        raise ValueError(f"Unknown EE2 project {project!r}. Supply --project NAME.")

    driver = projects / project / "tests/cocoa_test_utils.py"
    if not driver.is_file():
        raise FileNotFoundError(f"Missing {driver}. Check the EE2 project name.")
    checksum = saved_binary(timings=record.get("timings"))
    if not (directory / "ee2_predictions.npz").is_file():
        raise FileNotFoundError(f"Missing EE2 predictions in {directory}.")
    return directory.resolve(), project, checksum


def cpu_list():
    """Read the calling thread's CPU mask.

    Returns:
      A comma-separated string of logical CPU numbers or 'unavailable'.

    Raises:
      OSError if the operating system refuses the affinity query.
    """
    if not hasattr(os, "sched_getaffinity"):
        return "unavailable"
    return ",".join(str(cpu) for cpu in sorted(os.sched_getaffinity(0)))


def thread_ticks():
    """Read user and system CPU ticks for this process.

    Returns:
      A dictionary of thread IDs and accumulated ticks, empty without Linux data.

    Raises:
      OSError for unreadable task records. Threads may exit between reads.
    """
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
    """Identify threads that accumulated CPU time during the replay.

    Arguments:
      before = CPU tick counts by thread ID just before the timed calls.

    Returns:
      A list of CPU masks, empty without Linux data. A tick can include
      spin waiting, so read these masks alongside elapsed time.

    Raises:
      OSError if a live thread's mask cannot be read.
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

    Returns:
      A dictionary with mean milliseconds per call, CPU time divided by wall
      time, thread placement and checksums of the binary and ten boost grids.

    Raises:
      RuntimeError for an unexpected extension or thread configuration.
      ValueError for mismatched training data, inputs or invalid boost grids.
      AssertionError if EE2 returns a different wavenumber grid.
    """
    inherited = cpu_list()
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
    blas = set()
    for library in threadpool_info():
        if "blas" == library["user_api"]:
            blas.add(library["num_threads"])
    if {1} != blas:
        raise RuntimeError(f"Expected single-threaded BLAS, found {blas}.")

    record = json.loads((directory / "ee2_timing.json").read_text())
    training = binary.parent / "euclidemu2/ee2_bindata.dat"
    training_digest = hashlib.sha256(training.read_bytes()).hexdigest()
    if training_digest != record["training_data_sha256"]:
        raise ValueError(
            f"EE2 training data differ from the saved run. Found {training_digest} in "
            f"{training}. Use SHA-256 {record['training_data_sha256']}."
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
    # Warm up on the last cosmology so the first timed call has a new input.
    points = []
    for row in params:
        points.append(dict(zip(PARAMETERS, row, strict=True)))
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
        if values.shape != (len(z), len(k)):
            raise ValueError(f"Expected EE2 grid {record['grid']}, got {values.shape}.")
        if not np.isfinite(values).all() or np.any(0 >= values):
            raise ValueError("Every EE2 boost must be finite and positive.")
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
    project=None,  # only the parent imports a survey interface
):
    """Run mode in a fresh interpreter with environment set before imports.

    Arguments:
      directory   = absolute path to the EE2 files.
      mode        = 'parent' or a worker's thread count as a string.
      environment = environment variables for the new process.
      project     = survey name for the parent, None for a worker.

    Returns:
      The final JSON dictionary printed after any package notices.

    Raises:
      RuntimeError with the child output if the command failed.
    """
    from shared_test_units.worker_process import run_worker

    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        str(directory),
        "--mode",
        mode,
    ]
    if project is not None:
        command.extend(["--project", project])
    completed = run_worker(
        args=command,
        env=environment,
        stdout=subprocess.PIPE,
        text=True,
    )
    if completed.returncode:
        raise RuntimeError(
            f"{mode} exited with {completed.returncode}\n{completed.stdout}"
        )
    return json.loads(completed.stdout.splitlines()[-1])


def load_parent(project):
    """Load the survey's compiled interface before starting workers.

    Arguments:
      project = name of the survey directory under Cocoa/projects.

    Returns:
      None. The survey sets its OpenMP team after BLAS loads with one thread.

    Raises:
      ImportError if the survey or its compiled interface is unavailable.
    """
    # Importing the shared package records the rank mask. The interface
    # can bind the calling thread to a single core as soon as it loads.
    from shared_test_units.freeze import configure_nmodels_threads

    tests = Path(os.environ["ROOTDIR"]) / "projects" / project / "tests"
    sys.path.insert(0, str(tests))
    import cocoa_test_utils as survey

    configure_nmodels_threads(u=survey)


def child_boost(
    directory,  # saved EE2 input files
    threads,  # requested team size after loading BLAS
):
    """Measure a worker and verify that the launcher restores the parent's mask.

    Arguments:
      directory = absolute path to the EE2 files.
      threads   = size of the worker's OpenMP team after the BLAS import.

    Returns:
      The worker's timing and placement dictionary with its thread count.

    Raises:
      RuntimeError if the worker fails or the parent's mask changes.
    """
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


def parent(
    directory,  # saved EE2 input files
    project,  # survey whose interface loads OpenMP
):
    """Measure the bound parent and its independently launched workers.

    Arguments:
      directory = absolute path to the EE2 files.
      project   = Cocoa survey name.

    Returns:
      None. Prints one JSON report for the calling process.

    Raises:
      RuntimeError for fewer than five allowed Linux CPUs or a changed mask.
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
    load_parent(project=project)
    before_launch = cpu_list()
    rows = []
    for threads in (1, 4, 5):
        result = child_boost(directory=directory, threads=threads)
        if initial != result["inherited"]:
            raise RuntimeError(
                f"Expected {initial}, worker inherited {result['inherited']}"
            )
        result["role"] = "worker"
        rows.append(result)
    own = worker(directory=directory, threads=5)
    own["role"] = "parent"
    own["inherited"] = initial
    own["threads"] = 5
    rows.append(own)

    report = dict(
        initial=initial,
        launcher=before_launch,
        rows=rows,
    )
    print(json.dumps(report), flush=True)


def replay_environment(threads):
    """Set the same OpenMP and BLAS limits for both replay modes.

    Arguments:
      threads = number of threads for the parent EE2 calls.

    Returns:
      A copy of the environment with one BLAS thread and a fixed OpenMP team.
    """
    env = os.environ.copy()
    env.update(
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
    return env


def compare(
    directory,  # optional benchmark folder
    project,  # optional project name
):
    """Replay one benchmark and print a table of CPU use.

    Arguments:
      directory = path to the EE2 files or None for published inputs.
      project   = survey name or None to infer it from the benchmark.

    Returns:
      None. Prints timings, CPU masks and any change of binary since publication.

    Raises:
      ValueError for inconsistent benchmark inputs.
      RuntimeError for a failed launch or disagreement between replay rows.
    """
    # Check the archived benchmark before starting any timed work.
    (
        directory,
        project,
        checksum,
    ) = benchmark(
        projects=Path(os.environ["ROOTDIR"]) / "projects",
        directory=directory,
        project=project,
    )
    print(f"{project} EE2 replay, 10 cosmologies per row, BLAS 1", flush=True)
    if not hasattr(os, "sched_getaffinity"):
        print("CPU masks unavailable on this OS. Only the boost replay can be checked.")
    report = launch(
        directory=directory,
        mode="parent",
        environment=replay_environment(threads=5),
        project=project,
    )

    # A narrow launcher mask is expected after OpenMP starts. The worker
    # must enter with the whole mask the parent had before those imports.
    print(
        f"Parent binding close\tCPUs before imports {report['initial']}"
        f"\tbefore launch {report['launcher']}"
    )
    print("\tRole\tRequest\tEntry CPUs\tPlaces\tMean ms\tCPU/wall\tActive thread masks")
    hashes = set()
    binaries = set()
    for row in report["rows"]:
        hashes.add(row["boost"])
        binaries.add(row["binary"])
        masks = row["active"] or "unavailable"
        print(
            f"\t{row['role']}\t{row['threads']}\t{row['inherited']:<14}"
            f"\t{row['places']}\t{row['ms']:.2f}\t{row['cpu_per_wall']:.2f}\t{masks}",
            flush=True,
        )

    # Different builds across machines are possible. Within this replay
    # the binary and all ten grids must be byte-identical.
    if 1 != len(hashes) or 1 != len(binaries):
        raise RuntimeError("The EE2 binary or boost arrays changed between replay rows.")
    print("Boost arrays identical across all rows.")
    if binaries != {checksum}:
        print("WARNING  The installed EE2 binary differs from the saved benchmark.")


def check_team(
    result,  # thread masks and number of OpenMP places after the warm-up
    cpus,  # rank-local CPUs before any numerical imports
    threads,  # requested number of active core places
):
    """Require a disjoint active thread mask per core within this Linux rank.

    MPI can run helper threads with access to the full rank. Exclude
    those from the count. The test uses placement, never a speed target.

    Arguments:
      result  = measured OpenMP places and active thread masks.
      cpus    = set of all logical CPU IDs allocated to the rank.
      threads = requested OpenMP team size.

    Returns:
      None when one active mask covers each requested place.

    Raises:
      RuntimeError for incomplete, overlapping or out-of-rank placement.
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


def mpi_replay(
    directory,  # optional benchmark folder
    project,  # optional project name
):
    """Check the parent and worker on each rank of a single-node allocation.

    Each rank measures the saved EE2 inputs in directory twice. Gather
    errors along with successful rows so one bad binding cannot strand a
    peer. macOS checks numerical equality without certifying CPU affinity.

    Arguments:
      directory = path to the EE2 files or None for published inputs.
      project   = survey name or None to infer it from the benchmark.

    Returns:
      None. Rank zero prints the parent and worker table.

    Raises:
      ValueError for a team size outside the supported range.
      SystemExit if any rank fails or shares CPUs with another rank.
    """
    # Set the limits before importing MPI or the survey on this rank.
    threads = int(os.environ.get("OMP_NUM_THREADS", "5"))
    if not 2 <= threads <= 5:
        raise ValueError("Choose OMP_NUM_THREADS between 2 and 5 for this check.")
    os.environ.update(replay_environment(threads=threads))
    initial = cpu_list()
    from mpi4py import MPI

    # Each rank runs the same ten inputs twice, once in each process.
    comm = MPI.COMM_WORLD
    failure = None
    row = None
    try:
        (
            directory,
            project,
            checksum,
        ) = benchmark(
            projects=Path(os.environ["ROOTDIR"]) / "projects",
            directory=directory,
            project=project,
        )
        load_parent(project=project)
        from shared_test_units.worker_process import RANK_CPUS

        own = worker(directory=directory, threads=threads)
        child = child_boost(
            directory=directory,
            threads=threads,
        )
        if child["boost"] != own["boost"] or child["binary"] != own["binary"]:
            raise RuntimeError("Parent and child EE2 binary or boost arrays differ.")
        if initial != child["inherited"]:
            raise RuntimeError(
                f"Expected {initial}, worker inherited {child['inherited']}"
            )
        if RANK_CPUS is not None:
            for result in (own, child):
                check_team(
                    result=result,
                    cpus=RANK_CPUS,
                    threads=threads,
                )
        row = (
            initial,
            own,
            child,
        )
    except Exception as error:
        failure = f"{type(error).__name__} {error}"

    # All ranks must reach this exchange even when one replay fails.
    results = comm.allgather((failure, row))
    used = set()
    errors = []
    binaries = set()
    boosts = set()
    if 0 == comm.rank:
        print("Rank\tCPUs\t\tParent CPU/wall\tChild CPU/wall\tChild ms")
    for rank, (failure, row) in enumerate(results):
        if failure:
            errors.append(f"Rank {rank}  {failure}")
            continue
        (
            initial,
            own,
            child,
        ) = row
        binaries.add(own["binary"])
        boosts.add(own["boost"])
        if "unavailable" != initial:
            cpus = set(initial.split(","))
            if used.intersection(cpus):
                errors.append(f"Rank {rank} shares CPUs with another rank on this node.")
            used.update(cpus)
        if 0 == comm.rank:
            print(
                f"{rank}\t{initial:<15}\t{own['cpu_per_wall']:.2f}\t\t"
                f"{child['cpu_per_wall']:.2f}\t\t{child['ms']:.2f}"
            )

    # Every process exits with the same status. Print each error only once.
    if 1 < len(binaries) or 1 < len(boosts):
        errors.append("The EE2 binary or boost arrays differ between ranks.")
    if errors:
        if 0 == comm.rank:
            print("\n".join(errors), flush=True)
        raise SystemExit(1)
    if 0 == comm.rank:
        print(f"Boost arrays agree for all {len(results)} parent and child pairs.")
        if binaries != {checksum}:
            print("WARNING  The installed EE2 binary differs from the saved benchmark.")
        if used:
            print(f"Verified {threads} active places per team with no rank overlap.")
        else:
            print("CPU affinity unavailable on this OS. Placement was not verified.")


def main():
    """Select the survey inputs and start the requested comparison.

    Returns:
      None. The parent and workers exchange their measurements as JSON.

    Raises:
      SystemExit for missing inputs or invalid command-line options.
    """
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "directory",
        nargs="?",
        type=Path,
        help="Directory containing the saved EE2 timing and prediction files.",
    )
    parser.add_argument(
        "--project",
        help="Cocoa project name. Without a directory, use its published benchmark.",
    )
    parser.add_argument(
        "--mpi",
        action="store_true",
        help="Check each MPI rank and its worker on one node, using OMP_NUM_THREADS.",
    )
    parser.add_argument(
        "--mode",
        choices=(
            "compare",
            "parent",
            "1",
            "2",
            "3",
            "4",
            "5",
        ),
        default="compare",
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()
    if "ROOTDIR" not in os.environ:
        parser.error("Source start_cocoa.sh in Cocoa/ before running the diagnostic.")
    if args.mpi:
        mpi_replay(directory=args.directory, project=args.project)
    elif "compare" == args.mode:
        try:
            compare(directory=args.directory, project=args.project)
        except (ValueError, OSError) as error:
            parser.error(str(error))
    elif "parent" == args.mode:
        parent(directory=args.directory, project=args.project)
    else:
        result = worker(directory=args.directory, threads=int(args.mode))
        print(json.dumps(result), flush=True)


if "__main__" == __name__:
    # A direct launch must find the package without importing it until the
    # parent has selected its five CPUs.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
