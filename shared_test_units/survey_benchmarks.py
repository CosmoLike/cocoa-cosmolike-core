"""Prepare run-local emulator and Fisher inputs at selected survey settings.

Only numerical controls in the run's copied YAMLs change. Saved benchmark
points, physical parameters, masks, data and prior cuts retain their bytes.
Projects without a saved joint E5 table draw one from their live example;
CAMB checks its sigma8 window before the table is handed to the comparison.
"""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import runpy
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared_test_units import survey_accuracy, survey_points
from shared_test_units.common import make_model
from shared_test_units.emulator import (
    _inside_sigma8_window,
    _matter_emulator_emul2_example,
    _matter_emulator_support,
)
from shared_test_units.survey_settings import apply_settings


# A benchmark name selects exactly the likelihood measured by its survey
# accuracy case. The example entries are the live joint probes without a
# saved joint E5 point bank.
BENCHMARKS = {
    "desy1xplanck": (
        ("benchmark.yaml", "w0wa_shear", "cosmic_shear"),
        ("6x2pt/benchmark.yaml", "w0wa_6x2pt", "combo_6x2pt"),
    ),
    "roman_fourier": (
        ("benchmark.yaml", "shear", "cosmic_shear"),
        ("3x2pt/benchmark.yaml", "w0wa_3x2pt", "combo_3x2pt"),
    ),
    "roman_kl": (
        ("benchmark.yaml", "shear", "cosmic_shear"),
        ("3x2pt/benchmark.yaml", "w0wa_3x2pt", "combo_3x2pt"),
    ),
    "des_cluster": (
        ("w0wa/benchmark.yaml", "4x2pt_N", "combo_4x2pt_N"),
    ),
    "des_y6": (),
}
LIVE = {
    "desy1xplanck": (),
    "roman_fourier": (),
    "roman_kl": (),
    "des_cluster": (
        ("EXAMPLE_EVALUATE5.yaml", "w0wa_6x2pt_N", "combo_6x2pt_N"),
    ),
    "des_y6": (
        ("EXAMPLE_EVALUATE1.yaml", "3x2pt_tatt", "combo_3x2pt"),
        ("EXAMPLE_EVALUATE6.yaml", "shear_tatt", "cosmic_shear"),
        ("EXAMPLE_EVALUATE8.yaml", "4x2pt_N", "combo_6x2ptN"),
    ),
}
E5_SEED = 40137
E5_MAX_BATCHES = 20
SIGMA8_WINDOW = (0.6, 1.0)


def cases(project):
    """Read the project's declared live examples without running its CLI.

    Arguments: project = the survey project folder.
    Returns: mapping from survey labels to Case declarations.
    Side effects: imports the local accuracy_run module.
    """
    return runpy.run_path(str(project / "tests/data_vector/accuracy_run.py"))["CASES"]


def selection(run, label):
    """Read one measured MCMC selection from the current run.

    Arguments: run = isolated run folder; label = survey accuracy case.
    Returns: selected native and CAMB controls.
    Raises: ValueError for an incomplete or mismatched result.
    Side effects: none.
    """
    path = run / "tests/data_vector/survey_accuracy" / label / "results.json"
    result = json.loads(path.read_text())
    if result["label"] != label or result["selected"] not in result["settings"]:
        raise ValueError(f"{path} has no matching selected setting")
    chosen = result["settings"][result["selected"]]
    if set(chosen) != {"native", "camb"}:
        raise ValueError(f"{path} needs native and CAMB controls")
    return chosen


def apply_one(project, run, path, label, likelihood):
    """Apply one selection while preserving all non-control YAML fields.

    Arguments:
      project = survey project folder.
      run = isolated run folder.
      path = YAML file in the run copy.
      label = survey accuracy selection supplying its controls.
      likelihood = expected likelihood class name after the project prefix.

    Returns: none.
    Raises: ValueError when the class or a physical field differs.
    Side effects: edits only the run-local YAML and appends its change log.
    """
    from cobaya.yaml import yaml_load_file

    if not path.is_file() or not path.is_relative_to(run):
        raise ValueError(f"The selected benchmark must be inside {run}: {path}")
    before = yaml_load_file(str(path))
    name = f"{project.name}.{likelihood}"
    if set(before["likelihood"]) != {name}:
        raise ValueError(f"{path} does not contain only {name}")
    chosen = selection(run=run, label=label)
    for block, values in (
        (("likelihood", name), chosen["native"]),
        (("theory", "camb", "extra_args"), chosen["camb"]),
    ):
        apply_settings(
            path=path,
            block=block,
            values=values,
            selection=f"{label} focused accuracy",
            change_log=run / "working_changes.tsv",
            write=True,
        )
    after = yaml_load_file(str(path))
    original = deepcopy(before)
    updated = deepcopy(after)
    for entry in (original, updated):
        for key in chosen["native"]:
            entry["likelihood"][name].pop(key, None)
        for key in chosen["camb"]:
            entry["theory"]["camb"]["extra_args"].pop(key, None)
    if original != updated:
        raise ValueError(f"{path} changed a physical input outside selected controls")
    for key, value in chosen["native"].items():
        if after["likelihood"][name][key] != value:
            raise ValueError(f"{path} did not set native control {key}")
    for key, value in chosen["camb"].items():
        if after["theory"]["camb"]["extra_args"][key] != value:
            raise ValueError(f"{path} did not set CAMB control {key}")
    print(f"Prepared {path} from {label} selected controls")


def prepare(project, run):
    """Apply selections to the copied benchmarks and live E5 examples.

    Arguments: project = survey folder; run = isolated run folder.
    Returns: none.
    Side effects: writes only YAMLs and the change log inside run.
    """
    reference = run / "tests/fisher_reference"
    for relative, label, likelihood in BENCHMARKS[project.name]:
        apply_one(
            project=project,
            run=run,
            path=reference / relative,
            label=label,
            likelihood=likelihood,
        )
    for relative, label, likelihood in LIVE[project.name]:
        apply_one(
            project=project,
            run=run,
            path=run / "yamls" / relative,
            label=label,
            likelihood=likelihood,
        )


def _table(path, points):
    """Save a named-column joint table, refusing changed existing rows.

    Arguments: path = run-local text file; points = 25 complete dictionaries.
    Returns: none.
    Raises: ValueError when an existing table has different bytes.
    Side effects: writes the table inside the run folder.
    """
    names = sorted(points[0])
    if len(points) != 25 or any(set(point) != set(names) for point in points):
        raise ValueError(f"{path} needs 25 complete joint points")
    lines = ["# " + " ".join(names)]
    for point in points:
        lines.append(" ".join(format(point[name], ".17g") for name in names))
    content = "\n".join(lines) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text() != content:
        raise ValueError(f"{path} already has different E5 points")
    path.write_text(content)


def e5_points(project, run, comm):
    """Screen model-specific joint draws against EMUL2 support and CAMB sigma8.

    Rank zero chooses candidates in fixed order; MPI ranks evaluate their
    assigned sigma8 checks in separate models. Numerical failures stay in
    the table so the E5 comparison can report them as failures.

    Arguments: project = survey folder; run = isolated run; comm = MPI group.
    Returns: none.
    Raises: ValueError when 25 rows per group cannot be found.
    Side effects: rank zero writes broad and focused tables in run/tests.
    """
    rank = 0 if comm is None else comm.Get_rank()
    size = 1 if comm is None else comm.Get_size()
    declared = cases(project)
    for relative, label, unused_likelihood in LIVE[project.name]:
        case = declared[label]
        info = survey_accuracy.configuration(project=project, case=case)
        source = run / "tests/data_vector/survey_accuracy" / label / "points.json"
        selected = json.loads(source.read_text())
        expected = survey_accuracy.sample(project=project, case=case, info=info)
        if selected != expected:
            raise ValueError(f"{source} changed after survey accuracy selection")
        support_info = deepcopy(info)
        name, = support_info["likelihood"]
        support_info["likelihood"][name]["use_emulator"] = 2
        unused_path, emulator_example, matched = _matter_emulator_emul2_example(
            project,
            info,
            name,
        )
        if not matched:
            raise ValueError(f"{label} has no model-matched EMUL2 example")
        reference_name = Path(selected["source"]["reference_dir"])
        if reference_name.parts[0] == "survey_fisher":
            reference = run / reference_name
        else:
            reference = project / reference_name
        if not reference.is_dir():
            raise ValueError(f"{label} has no Fisher proposal at {reference}")
        model = None
        problem = None
        try:
            trial = survey_accuracy.model_input(
                info=info,
                setting=survey_accuracy.controls(info),
            )
            model = make_model(info=trial)
        except Exception as error:
            problem = f"rank {rank}: {type(error).__name__}: {error}"
        problems = [problem] if comm is None else comm.allgather(problem)
        if any(problems):
            if model is not None:
                model.close()
            raise ValueError(f"{label}: CAMB sigma8 model failed: {problems}")
        kept = {"focused": [], "broad": []}
        seen = set()
        try:
            for batch in range(E5_MAX_BATCHES):
                if rank == 0:
                    draw_error = None
                    try:
                        if batch == 0:
                            candidates = selected
                        else:
                            focused, broad = survey_points.draw_points(
                                info=support_info,
                                reference_dir=reference,
                                count=25,
                                seed=E5_SEED + batch,
                                recenter=case.recenter,
                                bounded=project.name == "desy1xplanck",
                            )
                            candidates = {"focused": focused, "broad": broad}
                    except Exception as error:
                        draw_error = f"{type(error).__name__}: {error}"
                    offered = []
                    if draw_error is None:
                        for group in ("focused", "broad"):
                            if len(kept[group]) == 25:
                                continue
                            for point in candidates[group]:
                                signature = json.dumps(point, sort_keys=True)
                                if signature in seen:
                                    continue
                                if not survey_points._inside_test_region(point, True):
                                    continue
                                supported, unused_cuts = _matter_emulator_support(
                                    emulator_example,
                                    [point],
                                    info,
                                )
                                if not supported[0]:
                                    continue
                                offered.append((group, point, signature))
                    payload = (draw_error, offered)
                else:
                    payload = None
                draw_error, offered = payload if comm is None else comm.bcast(payload, root=0)
                if draw_error is not None:
                    raise ValueError(f"{label} E5 draw failed: {draw_error}")
                local = []
                for index in range(rank, len(offered), size):
                    group, point, signature = offered[index]
                    accepted = _inside_sigma8_window(
                        model=model,
                        point=point,
                        window=SIGMA8_WINDOW,
                    )
                    local.append((index, accepted))
                gathered = [local] if comm is None else comm.gather(local, root=0)
                if rank == 0:
                    decisions = {}
                    for part in gathered:
                        for index, accepted in part:
                            decisions[index] = accepted
                    for index, (group, point, signature) in enumerate(offered):
                        if decisions[index] and len(kept[group]) < 25:
                            kept[group].append(point)
                            seen.add(signature)
                    done = all(len(kept[group]) == 25 for group in kept)
                    print(f"E5 {label} joint rows after batch {batch}: "
                          f"focused {len(kept['focused'])}/25, "
                          f"broad {len(kept['broad'])}/25", flush=True)
                else:
                    done = None
                done = done if comm is None else comm.bcast(done, root=0)
                if done:
                    break
            else:
                raise ValueError(f"{label}: unable to obtain 25 focused and 25 broad E5 rows")
        finally:
            model.close()
        if rank == 0:
            folder = run / "tests/data_vector/e5_inputs" / label
            _table(folder / "focused.txt", kept["focused"])
            _table(folder / "broad.txt", kept["broad"])
            survey_accuracy.save(folder / "provenance.json", {
                "selection": label,
                "source": str(source.relative_to(run)),
                "seed": E5_SEED,
                "sigma8_window": SIGMA8_WINDOW,
                "focused_count": 25,
                "broad_count": 25,
                "configuration": str(relative),
                "configuration_digest": survey_accuracy.digest(info),
            })


def main():
    """Parse one run-local preparation or MPI point-screen command.

    Arguments: none; values come from the command line.
    Returns: process exit status.
    Side effects: writes only the selected run folder.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "e5-points"))
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--mpi", action="store_true")
    args = parser.parse_args()
    project = args.project.resolve()
    run = args.run.resolve()
    if not run.is_dir():
        parser.error(f"{run} is not an existing run folder")
    sys.path.insert(0, str(project / "interface"))
    if args.step == "prepare":
        if args.mpi:
            parser.error("prepare uses one process")
        prepare(project=project, run=run)
        return 0
    comm = None
    if args.mpi:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
    elif int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1")) > 1:
        parser.error("Use --mpi when launching several ranks")
    e5_points(project=project, run=run, comm=comm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
