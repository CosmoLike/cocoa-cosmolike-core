"""Compare EE2 implementations on the survey's actual inputs and time the boost alone.

EuclidEmulator2 (EE2) predicts the nonlinear boost: the ratio of the
nonlinear to the linear matter power spectrum. This module captures the
survey's actual EE2 inputs at one point, replays them against each
installed EE2 implementation, compares the returned boosts, and times
the boost call alone, separated from the rest of the likelihood. The
timing thread counts are sized to the rank's CPUs so a contended
machine cannot masquerade as a slow implementation. main() drives the
capture, comparison and report; redraw() rebuilds the saved figures
without recomputing.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from time import perf_counter, process_time

from .worker_process import RANK_CPUS, run_worker

import numpy as np
from .common import EE2_ORIGINAL_COMMIT, EE2_ORIGINAL_SHIM, build_original_ee2
from .projection_suites import _interface, _masked_vector_fn


PARAMETERS = {
    "Omm": "omegam",
    "As": "As",
    "Omb": "omegab",
    "ns": "ns",
    "h": "H0",
    "mnu": "mnu",
    "w": "w",
    "wa": "wa",
}


def timing_capacity(
    cpus,  # initial rank mask, or None without the Linux affinity API
    topology=Path("/sys/devices/system/cpu"),  # Linux CPU topology
    environment=None,  # explicit OpenMP settings for a topology check
):
    """Count CPU places for the benchmark without dropping siblings from the mask.

    With OMP_PLACES=cores, two hardware threads of the same core form
    one place. If sysfs is hidden, the driver still supplies the rank's
    thread limit. Each worker also checks its runtime's actual places.
    """
    if environment is None:
        environment = os.environ
    if cpus is None:
        capacity = os.cpu_count() or 1
    else:
        capacity = len(cpus)
    limit = environment.get("OMP_THREAD_LIMIT", "")
    if limit.isdecimal():
        capacity = min(capacity, int(limit))
    if cpus is not None and "cores" == environment.get("OMP_PLACES", "").lower():
        siblings = set()
        for cpu in cpus:
            path = topology / f"cpu{cpu}" / "topology/thread_siblings_list"
            try:
                siblings.add(path.read_text().strip())
            except (FileNotFoundError, PermissionError):
                return capacity
        capacity = min(capacity, len(siblings))
    return capacity


def timing_thread_counts(capacity):
    """Choose the usual EE2 thread counts without exceeding this rank's CPUs.

    Arguments:
      capacity = positive number of CPUs available to the rank.

    Returns:
      Tuple of distinct OpenMP thread counts in increasing order.

    Raises:
      ValueError when no CPU capacity was measured.
    """
    if capacity is None or 1 > capacity:
        raise ValueError(
            f"EE2 timing needs at least one available CPU; measured {capacity}."
        )
    counts = []
    for count in (1, min(4, capacity), min(8, capacity)):
        if count not in counts:
            counts.append(count)
    return tuple(counts)


def timing_tags(timings):
    """Order the original and measured Cocoa timing records by thread count.

    Arguments:
      timings = mapping of timing tags to records with omp_max_threads.

    Returns:
      Tuple of tags with original first and Cocoa counts ascending.
    """
    cocoa = []
    for tag, record in timings.items():
        if tag.startswith("cocoa"):
            cocoa.append((record["omp_max_threads"], tag))
    cocoa.sort()
    ordered = ["original"]
    for _, tag in cocoa:
        ordered.append(tag)
    return tuple(ordered)


def capture_point(
    model,  # evaluated survey model supplying live CAMB parameters
    u,  # survey test inputs and compiled interface name
    example,  # frozen shear model used by the EE2 modification check
    label,  # cocoa or original
    directory,  # temporary comparison directory
    index,  # one-based cosmology number
):
    """Keep the inputs used by get_boost2 and the just-evaluated survey prediction."""
    directory = Path(directory)
    ci = _interface(u)
    like = model.likelihood[u.EXAMPLES[example]["likelihood"]]
    if 1 == index:
        np.save(directory / f"{label}_precision.npy", ci.get_inv_cov_masked())
        # Save the actual z < 10 and h/Mpc grids for both builds.
        np.savez(
            directory / f"{label}_grid.npz",
            z=like.z_interp_2D[like.z_interp_2D < 10],
            k=10**np.linspace(-2.0589, 0.973, like.len_log10k_interp_2D),
        )
    params = [model.provider.get_param(name) for name in PARAMETERS.values()]
    params[list(PARAMETERS).index("h")] /= 100.0
    # The provider supplies total neutrino mass in eV and the physical
    # primordial amplitude A_s. EE2 takes these values directly.
    np.savez(
        directory / f"{label}_{index}.npz",
        params=params,
        vector=_masked_vector_fn(u, ci)(),
    )


def time_boost(
    module,  # EE2 binary imported by this isolated interpreter
    directory,  # replay inputs and temporary boost arrays
    tag,  # timing label identifying the implementation and OpenMP setting
    threads,  # configured OpenMP maximum; upstream is serial
    expected_site,  # directory that must contain the imported extension
    entry_cpus,  # Linux worker CPU mask captured before native imports
):
    """Measure ten changed cosmologies after warming the public production boost API."""
    from threadpoolctl import threadpool_info

    binary = Path(module.__file__).resolve()
    if not binary.is_relative_to(Path(expected_site).resolve()):
        raise RuntimeError(f"Wrong EE2 binary for {tag}: {binary}")
    installed = tag != "original"
    maximum = None
    available_places = None
    if installed:
        runtime = ctypes.CDLL(str(binary))
        get_places = getattr(runtime, "omp_get_num_places", None)
        if get_places is not None:
            available_places = get_places()
            if 0 < available_places < threads:
                raise RuntimeError(
                    f"EE2 {tag} requests {threads} threads but the bound worker "
                    f"has {available_places} OpenMP places; reduce the thread count."
                )
        runtime.omp_set_num_threads(threads)
        maximum = runtime.omp_get_max_threads()
        if (
            maximum != threads
            or runtime.omp_get_thread_limit() < threads
            or runtime.omp_get_dynamic()
        ):
            raise RuntimeError(f"Unexpected EE2 OpenMP settings for {tag}.")
    blas = sorted({p["num_threads"] for p in threadpool_info() if p["user_api"] == "blas"})
    if blas != [1]:
        raise RuntimeError(f"Expected one BLAS thread, measured {blas}.")
    directory = Path(directory)
    with np.load(directory / "inputs.npz") as saved:
        params, z, k = saved["params"], saved["z"], saved["k"]
    emulator = module.PyEuclidEmulator() if installed else None
    points = [dict(zip(PARAMETERS, row, strict=True)) for row in params]
    # Warm on the last point, then time every distinct cosmology once in order.
    module.get_boost2(points[-1], z, emulator, k)
    seconds = []
    cpu_seconds = []
    boosts = []
    for point in points:
        cpu_start = process_time()
        start = perf_counter()
        nodes, boost = module.get_boost2(point, z, emulator, k)
        seconds.append(perf_counter() - start)
        cpu_seconds.append(process_time() - cpu_start)
        np.testing.assert_array_equal(k, nodes)
        boost = np.asarray(boost)
        if (
            boost.shape != (z.size, k.size)
            or not np.isfinite(boost).all()
            or np.any(boost <= 0)
        ):
            raise ValueError(f"Invalid nonlinear boost for {point}.")
        boosts.append(boost.copy())
    np.save(directory / f"{tag}_boost.npy", boosts)
    record = {
        "implementation": "Cocoa" if installed else "upstream serial",
        "omp_max_threads": maximum,
        "blas_threads": blas,
        "entry_cpus": entry_cpus,
        "omp_available_places": available_places,
        "seconds": seconds,
        "cpu_seconds": cpu_seconds,
        "cpu_per_wall": sum(cpu_seconds) / sum(seconds),
        "mean_seconds": float(np.mean(seconds)),
        "mean_cpu_seconds": float(np.mean(cpu_seconds)),
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "binary": binary.name,
        "training_sha256": hashlib.sha256(
            (binary.parent / "euclidemu2/ee2_bindata.dat").read_bytes()
        ).hexdigest(),
    }
    (directory / f"{tag}.json").write_text(json.dumps(record, indent=2) + "\n")


def compare(u, output):
    """Build the original once, run the existing matched survey check, then time EE2."""
    output.mkdir(parents=True, exist_ok=False)
    from .freeze import configure_nmodels_threads

    configure_nmodels_threads(u=u)
    with tempfile.TemporaryDirectory(prefix="ee2_test_") as work:
        work = Path(work)
        prefix = work / "upstream"
        prefix.mkdir()
        original_site = build_original_ee2(str(prefix))
        official = Path(original_site) / "euclidemu2/ee2_bindata.dat"
        training_sha = hashlib.sha256(official.read_bytes()).hexdigest()
        checkout = Path(os.environ["ROOTDIR"]) / "external_modules/code/euclidemu2"
        trained = (checkout / "ee2_bindata.dat").read_bytes()
        if training_sha != hashlib.sha256(trained).hexdigest():
            raise ValueError("Original and modified builds have different training data.")
        for tag, reference, site in (
            ("cocoa", None, None),
            ("original", "cocoa", original_site),
        ):
            result = u._H._ee2_comparison_block(
                example="example1",
                label=tag,
                vectors_dir=str(work),
                reference_label=reference,
                original_site=site,
                save_boost_inputs=True,
            )
        with np.load(work / "cocoa_grid.npz") as grid:
            z, k = grid["z"], grid["k"]
        with np.load(work / "original_grid.npz") as grid:
            np.testing.assert_array_equal(z, grid["z"])
            np.testing.assert_array_equal(k, grid["k"])
        predictions = {}
        parameters = {}
        for tag in ("cocoa", "original"):
            vectors, cosmos = [], []
            for index in range(1, 11):
                with np.load(work / f"{tag}_{index}.npz") as one:
                    vectors.append(one["vector"])
                    cosmos.append(one["params"])
            predictions[tag] = np.array(vectors)
            parameters[tag] = np.array(cosmos)
        np.testing.assert_array_equal(parameters["cocoa"], parameters["original"])
        params = parameters["cocoa"]
        if len(np.unique(params, axis=0)) != 10:
            raise ValueError("EE2 timing requires ten distinct cosmologies.")
        precision = np.load(work / "cocoa_precision.npy")
        np.testing.assert_array_equal(np.load(work / "original_precision.npy"), precision)
        delta = predictions["cocoa"] - predictions["original"]
        distances = np.einsum("ij,ij->i", delta @ precision, delta)
        if not np.isfinite(distances).all() or np.any(distances < 0):
            raise ValueError("Invalid EE2 survey prediction distances.")
        np.savez(work / "inputs.npz", params=params, z=z, k=k)
        installed_site = Path(os.environ["ROOTDIR"]) / ".local"
        timings = {}
        reference_boost = None
        capacity = timing_capacity(cpus=RANK_CPUS)
        requested = []
        for count in timing_thread_counts(capacity):
            requested.append((f"cocoa{count}", count))
        requested.append(("original", 1))
        for tag, threads in requested:
            env = dict(os.environ)
            shared_root = str(Path(__file__).resolve().parent.parent)
            env["PYTHONPATH"] = shared_root + os.pathsep + env.get("PYTHONPATH", "")
            env.update(
                OMP_NUM_THREADS="1",
                OMP_THREAD_LIMIT=str(threads),
                OMP_DYNAMIC="FALSE",
                OPENBLAS_NUM_THREADS="1",
                OPENBLAS_DEFAULT_NUM_THREADS="1",
                VECLIB_MAXIMUM_THREADS="1",
                MKL_NUM_THREADS="1",
            )
            shim, site = "", str(installed_site)
            if "original" == tag:
                shim, site = EE2_ORIGINAL_SHIM, original_site
                env["PYTHONPATH"] = site + os.pathsep + env.get("PYTHONPATH", "")
            code = (
                "import os\n"
                "entry_cpus = (sorted(os.sched_getaffinity(0)) "
                "if hasattr(os, 'sched_getaffinity') else None)\n"
                "from shared_test_units.ee2_benchmark import time_boost\n"
                "import euclidemu2\n" + shim + "\n"
                f"time_boost(euclidemu2, {str(work)!r}, {tag!r}, "
                f"{threads}, {site!r}, entry_cpus)"
            )
            run_worker([sys.executable, "-c", code], env=env, check=True)
            timings[tag] = json.loads((work / f"{tag}.json").read_text())
            if RANK_CPUS is not None and timings[tag]["entry_cpus"] != sorted(RANK_CPUS):
                raise RuntimeError(
                    f"EE2 {tag} worker CPU mask {timings[tag]['entry_cpus']} differs "
                    f"from rank mask {sorted(RANK_CPUS)}; check worker affinity."
                )
            if timings[tag]["training_sha256"] != training_sha:
                raise ValueError(f"Training data differ for {tag}.")
            boost = np.load(work / f"{tag}_boost.npy")
            if reference_boost is None:
                reference_boost = boost
            elif "original" != tag:
                np.testing.assert_array_equal(boost, reference_boost)
            else:
                fractional = np.max(np.abs(boost / reference_boost - 1), axis=(1, 2))
    np.savez_compressed(
        output / "ee2_predictions.npz",
        parameter_names=list(PARAMETERS),
        parameters=params,
        redshifts=z,
        k_h_Mpc=k,
        cocoa_vectors=predictions["cocoa"],
        original_vectors=predictions["original"],
        precision=precision,
        delta_chi2=distances,
        printed_delta_chi2=result["dchi2_vs_reference"],
        maximum_relative_boost_difference=fractional,
    )
    report = {
        "project": Path(u.TESTS_DIR).parent.name,
        "system": platform.platform(),
        "processor": platform.machine(),
        "upstream_commit": EE2_ORIGINAL_COMMIT,
        "cocoa_commit": subprocess.check_output(
            ["git", "-C", str(Path(os.environ["ROOTDIR"]) / "external_modules/code/euclidemu2"),
             "rev-parse", "HEAD"], text=True,
        ).strip(),
        "training_data_sha256": training_sha,
        "survey": "Cosmic shear, NLA",
        "grid": [len(z), len(k)],
        "timings": timings,
        "maximum_delta_chi2": float(distances.max()),
        "maximum_relative_boost_difference": float(fractional.max()),
    }
    (output / "ee2_timing.json").write_text(json.dumps(report, indent=2) + "\n")
    redraw(output)
    printed = np.asarray(result["dchi2_vs_reference"])
    report_measurements(
        distances=distances,
        printed=printed,
        timings=timings,
        tolerance=u.CHI2_TOLERANCE,
    )
    if not np.isfinite(printed).all() or max(distances.max(), printed.max()) >= (
        u.CHI2_TOLERANCE
    ):
        raise AssertionError(f"Modified EE2 fails the survey tolerance {u.CHI2_TOLERANCE}.")


def report_measurements(
    distances,  # survey distances from the unrounded vectors
    printed,  # survey distances from the printed vectors
    timings,  # one timing record per implementation and thread count
    tolerance,  # survey's strict accuracy limit
):
    """Report one verdict per cosmology, followed by descriptive boost timings.

    Both vector representations must pass. The terminal formatter shows
    these results while the log retains the full numerical configuration.
    """
    if printed.shape != distances.shape:
        raise ValueError("The two EE2 comparisons must cover the same cosmologies.")
    passed_rows = np.isfinite(printed) & (distances < tolerance) & (printed < tolerance)
    passed = int(np.count_nonzero(passed_rows))
    maximum = np.maximum(distances, printed).max()
    print(f"EE2_REPORT accuracy\t{len(distances)}\t{passed}\t"
          f"{maximum:.8g}\t{tolerance:.8g}", flush=True)
    for index in np.flatnonzero(~passed_rows):
        print(f"FAIL EE2 cosmology {index + 1}   "
              f"vector Δχ² {distances[index]:.4g}, "
              f"printed vector Δχ² {printed[index]:.4g}", flush=True)
    upstream = timings["original"]["mean_seconds"]
    for tag in timing_tags(timings):
        measured = timings[tag]
        threads = measured["omp_max_threads"] or "serial"
        mean = measured["mean_seconds"]
        print(f"EE2_REPORT speed\t{tag}\t{threads}\t"
              f"{1000 * mean:.8g}\t{upstream / mean:.8g}", flush=True)


def redraw(directory):
    """Draw the ten survey distances and tabulate elapsed boost times from disk."""
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import MaxNLocator

    with np.load(directory / "ee2_predictions.npz") as saved:
        names = list(saved["parameter_names"])
        omega = saved["parameters"][:, names.index("Omm")]
        amplitude = 1.e9 * saved["parameters"][:, names.index("As")]
        scores = saved["delta_chi2"]
    report = json.loads((directory / "ee2_timing.json").read_text())
    project_titles = {
        "lsst_y1": "LSST Y1",
        "roman_real": "Roman real space",
        "roman_fourier": "Roman Fourier space",
        "roman_kl": "Roman KL",
        "des_y3": "DES Y3",
        "desy1xplanck": "DES Y3 × Planck PR4",
    }
    project = report.get("project", "")
    title = project_titles.get(project, project or "Survey")
    timings = report["timings"]
    serial = timings["original"]["mean_seconds"]
    lines = ["implementation\tOpenMP_threads\tmean_ms\tspeedup_vs_upstream"]
    for tag in timing_tags(timings):
        run = timings[tag]
        mean = run["mean_seconds"]
        count = run["omp_max_threads"] or "serial"
        lines.append(
            f"{run['implementation']}\t{count}\t{mean*1000:.8g}\t{serial/mean:.8g}"
        )
    (directory / "ee2_speed.tsv").write_text("\n".join(lines) + "\n")
    with matplotlib.rc_context():
        matplotlib.rcParams['mathtext.fontset'] = 'stix'
        matplotlib.rcParams['font.family'] = 'STIXGeneral'
        matplotlib.rcParams['mathtext.rm'] = 'Bitstream Vera Sans'
        matplotlib.rcParams['mathtext.it'] = 'Bitstream Vera Sans:italic'
        matplotlib.rcParams['mathtext.bf'] = 'Bitstream Vera Sans:bold'
        matplotlib.rcParams['xtick.bottom'] = True
        matplotlib.rcParams['xtick.top'] = False
        matplotlib.rcParams['ytick.right'] = False
        matplotlib.rcParams['axes.edgecolor'] = 'black'
        matplotlib.rcParams['axes.linewidth'] = '1.0'
        matplotlib.rcParams['axes.labelsize'] = 'medium'
        matplotlib.rcParams['axes.grid'] = True
        matplotlib.rcParams['grid.linewidth'] = '0.0'
        matplotlib.rcParams['grid.alpha'] = '0.18'
        matplotlib.rcParams['grid.color'] = 'lightgray'
        matplotlib.rcParams['legend.labelspacing'] = 0.77
        matplotlib.rcParams['savefig.bbox'] = 'tight'
        matplotlib.rcParams['savefig.format'] = 'pdf'
        figure, ax = plt.subplots(figsize=(7.4, 5.2), layout="constrained")
        figure.suptitle(
            f"{title}: Cocoa versus original EE2\nCosmic shear prediction distance",
            fontsize=16,
        )
        positive = scores[scores > 0]
        lower = 1.e-6
        if len(positive):
            lower = min(1.e-1, 10**np.floor(np.log10(positive.min())))
        upper = (max(lower * 10., 10**np.ceil(np.log10(positive.max())))
                 if len(positive) else lower * 10.)
        points = ax.scatter(
            omega,
            amplitude,
            c=np.maximum(scores, lower),
            cmap="cividis",
            norm=LogNorm(vmin=lower, vmax=upper, clip=True),
            edgecolors="black",
            linewidths=0.8,
            s=100,
        )
        ax.set_xlabel(r"$\Omega_\mathrm{m}$", fontsize=24)
        ax.set_ylabel(r"$10^9 A_\mathrm{s}$", fontsize=24)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.margins(.12)
        ax.tick_params(labelsize=19)
        color = figure.colorbar(points, ax=ax, pad=.035)
        color.set_label(r"Cosmic shear $\Delta\chi^2$", fontsize=21)
        color.ax.tick_params(labelsize=17)
        prefix = directory / "ee2_modifications"
        figure.savefig(prefix.with_suffix(".png"), dpi=180)
        figure.savefig(prefix.with_suffix(".pdf"))
        plt.close(figure)
    return prefix.with_suffix(".png")


def main(u, argv):
    """Run the matched original comparison, inspect its settings, or redraw its output."""
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--ee2-benchmark", type=Path, metavar="NEW_DIRECTORY")
    actions.add_argument("--redraw-ee2", type=Path, metavar="RESULT_DIRECTORY")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify inputs without building EE2.",
    )
    parser.add_argument(
        "--install",
        action="store_true",
        help="With --ee2-benchmark, copy the published files into "
             "tests/data_vector/figures/ee2_modifications/ (in a run of "
             "run_end_to_end.sh, its copy).",
    )
    args = parser.parse_args(argv)
    if args.redraw_ee2 is not None:
        print(redraw(args.redraw_ee2))
        return
    u.require_cocoa_environment()
    u.verify_frozen()
    info = u.load_frozen_info("example1", tatt=False)
    like = info["likelihood"][u.EXAMPLES["example1"]["likelihood"]]
    if len(u.NONLINEAR_COMPARISON_POINTS) != 10:
        raise ValueError("Expected ten named EE2 cosmologies.")
    print(json.dumps({
        "ordinary_likelihood": u.EXAMPLES["example1"]["likelihood"],
        "integration_accuracy": like["integration_accuracy"],
        "non_linear_emul": 1,
        "camb": info["theory"]["camb"]["extra_args"],
        "points": u.NONLINEAR_COMPARISON_POINTS,
        "upstream_commit": EE2_ORIGINAL_COMMIT,
        "boost_openmp_threads": list(timing_thread_counts(timing_capacity(cpus=RANK_CPUS))),
        "blas_threads": 1,
    }, indent=2), flush=True)
    if args.install and args.ee2_benchmark is None:
        parser.error("--install needs --ee2-benchmark")
    if not args.dry_run:
        started = perf_counter()
        try:
            compare(u, args.ee2_benchmark.resolve())
            if args.install:
                install(u, args.ee2_benchmark.resolve())
        finally:
            print(f"EE2_REPORT elapsed\t{perf_counter() - started:.2f}", flush=True)


def install(u, directory):
    """Copy the published files of a finished benchmark into the tests.

    The data-vector guide links the timing table, the timing record, the
    shear vectors and the figure of tests/data_vector/figures/
    ee2_modifications/. baseline_yamls.test_output names that folder, or
    its copy in a run of run_end_to_end.sh, so a run never writes tests/.

    Arguments:
      u         = the project's test utilities (TESTS_DIR).
      directory = the folder --ee2-benchmark wrote.

    Returns:
      nothing; prints each installed file.

    Raises:
      FileNotFoundError when the folder lacks one of the files.
    """
    import shutil

    from .baseline_yamls import test_output

    names = (
        "ee2_speed.tsv",
        "ee2_timing.json",
        "ee2_predictions.npz",
        "ee2_modifications.png",
    )
    # every file must exist before the first copy
    for name in names:
        if not (directory / name).is_file():
            raise FileNotFoundError(f"{directory / name} is missing; rerun --ee2-benchmark")
    for name in names:
        target = test_output(u.TESTS_DIR, os.path.join("data_vector", "figures",
                                                        "ee2_modifications", name))
        shutil.copyfile(directory / name, target)
        print(f"Installed {target}", flush=True)
