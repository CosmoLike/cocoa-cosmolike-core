r"""Estimate the largest optical projection arrays before running data-vector tests.

From an activated Cocoa/ folder, run this once, outside mpirun. For example,

    python external_modules/code/cosmolike_core/shared_test_units/estimate_memory.py \
        projects/desy1xplanck --ranks 1 4 10 --memory-gib 450

The rank counts are alternative numbers of simultaneous workers on one host.
Each worker owns its tables. OpenMP threads within a worker share them.
We read the project's test settings without constructing a model or starting
an MPI job. A budget overrun is a warning. Spare memory must also cover the
rest of each process, the OS, other applications and other test stages.
"""

import argparse
from contextlib import redirect_stdout
import io
import math
import os
from pathlib import Path
import runpy
import sys


GIB = 1024 ** 3


def memory_budget(
    requested,  # explicit GiB for the selected machine, or None
    environment,  # process environment including any Slurm allocation
):
    """Return a memory budget in bytes and its source, with explicit limits first."""
    if requested is not None:
        if not math.isfinite(requested) or requested <= 0:
            raise ValueError("--memory-gib must be finite and positive")
        return int(requested * GIB), "supplied budget"

    source = "available on this host at startup"
    if "SLURM_MEM_PER_NODE" in environment:
        per_node = int(environment["SLURM_MEM_PER_NODE"])
        if per_node > 0:
            return per_node * 1024 ** 2, "Slurm memory per node"
        if per_node < 0:
            raise ValueError(f"Invalid SLURM_MEM_PER_NODE={per_node}. Supply --memory-gib.")
        # --mem=0 requests all allocatable RAM. Zero gives no numeric limit.
        source = "available on this host at startup (Slurm --mem=0, limit unknown)"
    else:
        per_cpu = int(environment.get("SLURM_MEM_PER_CPU", 0))
        cpus = int(environment.get("SLURM_CPUS_ON_NODE", 0))
        if per_cpu > 0 and cpus > 0:
            return per_cpu * cpus * 1024 ** 2, "Slurm memory per CPU × CPUs on node"
        if environment.get("SLURM_JOB_ID"):
            raise ValueError("No per-node Slurm memory limit found. Supply --memory-gib.")
    try:
        import psutil
    except ImportError:
        raise ValueError("Cannot read available RAM without psutil. Supply --memory-gib.")

    return psutil.virtual_memory().available, source


def survey_trials(
    project,  # absolute project path
    run,  # optional run with saved grid and ordinary choices
):
    """Use the survey driver's ladder and any completed selections in this run."""
    from shared_test_units import survey_accuracy as survey

    driver = project / "tests/data_vector/accuracy_run.py"
    cases = runpy.run_path(str(driver))["CASES"]
    for label, case in cases.items():
        info = survey.configuration(project=project, case=case)
        likelihood, = info["likelihood"].values()
        local = None
        lcdm = None
        if run is not None:
            out = run / "tests/data_vector/survey_accuracy"
            grid = out / label.replace("2x2pt", "3x2pt") / "grid_selection.json"
            if grid.is_file():
                local = survey.grid_choice(out=out, label=label)
            if case.lcdm and (out / case.lcdm / "results.json").is_file():
                lcdm = survey.baseline_for_case(case=case, out=out)
        ladder = survey.settings(info=info, case=case, lcdm=lcdm, local=local)
        for name, trial in ladder.items():
            native = likelihood.copy()
            native.update(trial["native"])
            yield f"{label} {name}", native, case.active, info["params"]


def fourier_trial():
    """Read the Fourier scan's N-models input and raise its active caps together."""
    from shared_test_units.fourier_cap_scan import cap_setting, REFERENCE_CAP
    from shared_test_units.suites import nmodels_current_info
    import cocoa_test_utils as u

    example = u.NMODELS_EXAMPLES[0][0]
    info, _ = nmodels_current_info(u=u, example=example)
    native, = info["likelihood"].values()
    keys = (
        "lmax_nonlimber", "nonlimber_lowrank_lmax",
        "nonlimber_lowrank_gg", "nonlimber_lowrank_rank",
    )
    production = tuple(native[key] for key in keys)
    reference = cap_setting(production=production, cap=REFERENCE_CAP)
    native = dict(native)
    native.update(zip(keys, reference, strict=True))
    active = ("ss", "gs", "gg")
    return f"Fourier cap {REFERENCE_CAP}", native, active, info["params"]


def project_trials(
    project,  # project under Cocoa/projects
    run,  # optional data-vector run folder
):
    """Resolve one project's driver in this process, without importing another survey."""
    tests = project / "tests"
    scripts = tests / "data_vector"
    sys.path.insert(0, str(tests))
    sys.path.insert(0, str(project / "interface"))
    from shared_test_units import ladder_memory, survey_test_settings

    if (scripts / "accuracy_run.py").is_file():
        yield from survey_trials(project=project, run=run)
        settings = survey_test_settings.load(project=project)
        if settings.get("bias_fourier_layout"):
            yield fourier_trial()
    elif (scripts / "test_w0wa_accuracy.py").is_file():
        yield from ladder_memory.trials(project=project)
    else:
        raise ValueError(
            f"{project.name} has no supported two-point accuracy ladder. "
            "No memory estimate is available for this test suite."
        )


def dataset_dimensions(
    project,  # project whose example paths are relative to Cocoa/
    likelihood,  # resolved likelihood containing path and data_file
):
    """Read the full bin counts and reproduce init_binning_fourier when applicable."""
    from getdist import IniFile

    dataset = project.parents[1] / likelihood["path"] / likelihood["data_file"]
    if not dataset.is_file():
        raise ValueError(f"Missing {dataset}. Activate Cocoa and check the project data.")
    ini = IniFile(str(dataset))
    centers = None
    if "n_cl" in ini.params:
        count = ini.int("n_cl")
        lower = ini.int("l_min")
        upper = ini.int("l_max")
        if count < 1 or not 0 < lower < upper:
            raise ValueError(f"Invalid Fourier bins in {dataset}")
        start = math.log(lower)
        step = (math.log(upper) - start) / count
        centers = [math.exp(start + (i + 0.5) * step) for i in range(count)]
    return ini.int("lens_ntomo"), ini.int("source_ntomo"), centers


def footprint(
    arrays,  # byte counts for one native trial
):
    """Combine retained tables with one simultaneous set of temporary arrays."""
    if not arrays["scratch"]:
        raise ValueError("No optical projection arrays found for this trial")
    retained = sum(arrays["persistent"].values())
    largest = max(arrays["scratch"].values())
    return retained + largest


def inspect_trials(
    project,  # absolute project path
    run,  # optional run folder
):
    """Estimate both panel counts and keep the two scenarios separate."""
    from shared_test_units.ladder_memory import possible_lens_term
    from shared_test_units.projection_memory import estimate

    counts = {}
    rows = []
    notes = set()
    for label, native, active, params in project_trials(project=project, run=run):
        bias = possible_lens_term(parameters=params, term="B2")
        magnification = possible_lens_term(parameters=params, term="BMAG")
        key = (native["path"], native["data_file"])
        if key not in counts:
            counts[key] = dataset_dimensions(project=project, likelihood=native)
        nlens, nsource, centers = counts[key]
        row = {"label": label, "dataset": key[1]}
        for panels in (1, 2):
            arrays = estimate(
                native=native, active=active, nlens=nlens, nsource=nsource,
                nonlinear_bias=bias, panels=panels if magnification else 1,
                centers=centers,
            )
            row[panels] = footprint(arrays)
            if panels == 2:
                row["arrays"] = arrays
                notes.update(arrays["notes"])
        rows.append(row)
    if not rows:
        raise ValueError(f"No data-vector settings found for {project.name}")
    return rows, sorted(notes)


def report(
    rows,  # estimated trials, each with one- and two-panel projections
    notes,  # model-specific caveats
    ranks,  # simultaneous ranks on one machine
    budget,  # available bytes
    extra,  # optional allowance per rank, bytes
    details,  # show all settings and the largest arrays
):
    """Print the most demanding trial with every rank at that trial together."""
    peak = max(rows, key=lambda row: row[2])
    one_panel = max(row[1] for row in rows)
    arrays = peak["arrays"]
    largest = max(arrays["scratch"], key=arrays["scratch"].get)
    print(f"\tLargest projection estimate\t{peak['label']} ({peak['dataset']})")
    tied = [row["label"] for row in rows if row[2] == peak[2]]
    if len(tied) == 2:
        print(f"\tSame estimate\t{tied[1]}")
    elif len(tied) > 2:
        print(f"\tSame estimate\t{tied[1]} ({len(tied)} tied)")
    print(f"\tRetained per rank\t{sum(arrays['persistent'].values()) / GIB:.2f} GiB")
    print(f"\tLargest temporary\t{arrays['scratch'][largest] / GIB:.2f} GiB ({largest})")
    if extra:
        print(f"\tAdditional allowance\t{extra / GIB:.2f} GiB per rank")
    print("\tRanks\tOne panel (GiB)\tMax panels (GiB)\tBudget left (GiB)")
    for count in ranks:
        low = count * (one_panel + extra)
        high = count * (peak[2] + extra)
        left = budget - high
        warning = "  OVER BUDGET" if left < 0 else ""
        print(f"\t{count:5d}\t{low / GIB:15.2f}\t{high / GIB:16.2f}"
              f"\t{left / GIB:+.2f}{warning}")
    if peak[2] + extra > budget:
        print("Even one rank exceeds this budget in the largest scenario.")
    if peak[2] > peak[1]:
        print("With magnification, one split bin pads the whole table to two panels.")
    else:
        print("The largest estimate uses one lens panel.")
    print("This assumes all ranks peak together. Leave room for CAMB,")
    print("Python, FAST-PT, other tables, per-thread storage and other stages.")
    for note in notes:
        print(f"\t{note}")
    if details:
        print("\tPer rank (GiB)\tSetting")
        for row in rows:
            print(f"\t{row[2] / GIB:.3f}\t{row['label']}")
        print("\tLargest setting, by allocation (GiB)")
        for group in ("persistent", "scratch"):
            for name, size in arrays[group].items():
                print(f"\t{size / GIB:.3f}\t{group} {name}")


def main():
    """Read only the project inputs. No MPI launch, model evaluation or output file."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("project", type=Path, help="project folder under Cocoa/projects")
    parser.add_argument(
        "--ranks", nargs="+", type=int, default=[1, 2],
        help="simultaneous ranks per host to compare (default 1 and 2)",
    )
    parser.add_argument(
        "--memory-gib", type=float, help="node budget instead of Slurm or available RAM",
    )
    parser.add_argument(
        "--extra-gib-per-rank", type=float, default=0,
        help="extra GiB per rank for other allocations",
    )
    parser.add_argument(
        "--run", type=Path, help="read working YAMLs and available survey selections",
    )
    parser.add_argument(
        "--details", action="store_true", help="list trial sizes and the largest arrays",
    )
    args = parser.parse_args()
    project = args.project.resolve()
    if not (project / "tests/data_vector").is_dir():
        parser.error(f"Expected a Cocoa project with tests/data_vector. Got {project}.")
    if min(args.ranks) < 1:
        parser.error("--ranks requires positive integers")
    if not math.isfinite(args.extra_gib_per_rank) or args.extra_gib_per_rank < 0:
        parser.error("--extra-gib-per-rank requires a finite, nonnegative number")
    run = None
    if args.run:
        run = args.run.resolve()
        runs = project / "chains/data_vector_tests"
        if not (run / "yamls").is_dir() or not run.is_relative_to(runs):
            parser.error(f"--run must contain a yamls folder under {runs}")
        os.environ["COCOA_TEST_YAMLS"] = str(run / "yamls")
        os.environ["COCOA_TEST_RUN"] = str(run)
    else:
        os.environ.pop("COCOA_TEST_YAMLS", None)
        os.environ.pop("COCOA_TEST_RUN", None)
    os.environ["COBAYA_NOMPI"] = "1"
    try:
        budget, source = memory_budget(requested=args.memory_gib, environment=os.environ)
        # Some native dependencies announce optional packages during import.
        with redirect_stdout(io.StringIO()):
            rows, notes = inspect_trials(project=project, run=run)
    except (ImportError, OSError, KeyError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(f"{project.name}   {len(rows)} settings   {budget / GIB:.2f} GiB {source}")
    if run is not None:
        print(f"\tInputs\t{run.name} working YAMLs and available selections")
    else:
        print("\tInputs\tProject defaults before run-specific selections")
    report(rows=rows, notes=notes, ranks=args.ranks, budget=budget,
           extra=int(args.extra_gib_per_rank * GIB), details=args.details)
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    raise SystemExit(main())
