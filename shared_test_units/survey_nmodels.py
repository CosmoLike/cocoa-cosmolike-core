"""Measure 75 joint survey points against a refined prediction.

The first 25 points are Fisher-region proposals from the survey run, the
next 25 are its broad prior draws, and the last 25 are independent broad
draws from the same live Evaluate configuration. This command evaluates
ordinary and refined predictions with the same mask and precision and
keeps every point, vector and figure in the run folder.
"""

import argparse
import json
import os
from pathlib import Path
import runpy
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared_test_units import survey_accuracy, survey_points
from shared_test_units.survey_test_settings import load as load_survey_settings


EXTRA_BROAD_SEED = 20137
FOCUSED_LIMIT = 0.2


def inputs(
    project,  # project folder containing the live Evaluate YAMLs
    label,  # key in the project's accuracy_run.CASES
    run,  # isolated test run folder
):
    """Resolve a primary example and verify its saved 50 rows.

    Repeating the deterministic draw detects a changed prior, Fisher
    proposal or Evaluate configuration before any expensive model call.

    Arguments:
      project = project folder containing tests/data_vector/accuracy_run.py.
      label   = one key of that file's CASES mapping.
      run     = directory containing tests/data_vector/survey_accuracy.

    Returns:
      (case, resolved input, points record, output folder).

    Raises:
      ValueError when the saved rows differ from the current inputs.
    Side effects: none.
    """
    cases_file = project / "tests/data_vector/accuracy_run.py"
    cases = runpy.run_path(str(cases_file))["CASES"]
    if label not in cases:
        raise ValueError(f"Unknown survey case {label!r} in {cases_file}")
    case = cases[label]
    info = survey_accuracy.configuration(project=project, case=case)
    folder = run / "tests/data_vector/survey_accuracy" / label
    path = folder / "points.json"
    saved = json.loads(path.read_text())
    expected = survey_accuracy.sample(project=project, case=case, info=info)
    if saved != expected:
        raise ValueError(f"{path} differs from the live Evaluate inputs or Fisher proposal")
    if len(saved["focused"]) != 25 or len(saved["broad"]) != 25:
        raise ValueError(f"{path} must hold 25 focused and 25 broad rows")
    return case, info, saved, folder


def proposal(project, run, selected):
    """Locate the exact Fisher proposal recorded with the selected rows.

    Arguments: project = survey folder; run = isolated run; selected = points record.
    Returns: existing Fisher reference directory.
    Raises: ValueError when the recorded reference is missing.
    Side effects: none.
    """
    relative = Path(selected["source"]["reference_dir"])
    if relative.parts[0] == "survey_fisher":
        source = run / relative
    else:
        source = project / relative
    if not source.is_dir():
        raise ValueError(f"The N-models Fisher proposal is missing: {source}")
    return source


def prepare(
    project,  # owning survey project
    label,  # primary live example
    run,  # isolated run folder
):
    """Save 75 verified joint draws before constructing a model.

    The extra broad stream uses seed 20137 so its rows are independent of
    the survey accuracy sample's seed 10137. DES x Planck uses the saved
    bounded covariance as its proposal, matching its valid Fisher region.

    Arguments:
      project = survey project folder.
      label   = key in accuracy_run.CASES.
      run     = isolated test run folder.

    Returns:
      JSON record with 25 focused and 50 broad parameter dictionaries.

    Raises:
      ValueError when rows repeat or the inputs changed.
    Side effects: writes nmodels75/points.json inside the run folder.
    """
    case, info, selected, folder = inputs(project=project, label=label, run=run)
    reference = proposal(project=project, run=run, selected=selected)
    declarations = load_survey_settings(
        project=project,
        required=("bounded_proposal",),
    )
    bounded = declarations["bounded_proposal"]
    unused_focused, extra = survey_points.draw_points(
        info=info,
        reference_dir=reference,
        count=25,
        seed=EXTRA_BROAD_SEED,
        recenter=case.recenter,
        bounded=bounded,
    )
    points = selected["focused"] + selected["broad"] + extra
    signatures = [json.dumps(point, sort_keys=True) for point in points]
    if len(signatures) != 75 or len(set(signatures)) != 75:
        raise ValueError(f"{label} has repeated or missing joint rows")
    record = {
        "case": label,
        "source": selected["source"],
        "extra_broad_seed": EXTRA_BROAD_SEED,
        "extra_broad_bounded": bounded,
        "configuration_digest": survey_accuracy.digest(info),
        "groups": ["focused"] * 25 + ["broad"] * 50,
        "points": points,
    }
    target = folder / "nmodels75" / "points.json"
    if target.exists():
        previous = json.loads(target.read_text())
        if previous != record:
            raise ValueError(f"{target} already holds different points")
    else:
        survey_accuracy.save(target, record)
    print(f"N-models {label}: 25 focused and 50 broad joint rows in {target}")
    if selected["source"]["proposal_only"]:
        print(f"  Fisher proposal only: {selected['source']['approximation_label']}")
    return record


def measure(
    project,  # owning survey project
    label,  # primary live example
    run,  # isolated run folder
    comm,  # MPI communicator distributing complete predictions
):
    """Evaluate ordinary and finer vectors and record their distances.

    Each MPI rank builds only its assigned models. Rank zero checks the
    shared mask, data and precision, computes all 75 quadratic distances,
    and writes the score record and figure into the run folder.

    Arguments:
      project = survey project folder.
      label   = key in accuracy_run.CASES.
      run     = isolated test run folder.
      comm    = MPI communicator, or None for one process.

    Returns:
      exit code 0 when all focused rows pass, otherwise 1.

    Raises:
      ValueError when the prepared rows or covariance differ.
    Side effects: rank zero writes records and a PNG inside the run folder.
    """
    rank = 0 if comm is None else comm.Get_rank()
    case, info, selected, folder = inputs(
        project=project,
        label=label,
        run=run,
    )
    record = json.loads((folder / "nmodels75/points.json").read_text())
    if record["configuration_digest"] != survey_accuracy.digest(info):
        raise ValueError(f"{label} N-models rows use another Evaluate configuration")
    if len(record["points"]) != 75:
        raise ValueError(f"{label} N-models record needs 75 rows")
    reference = proposal(project=project, run=run, selected=selected)
    declarations = load_survey_settings(
        project=project,
        required=("bounded_proposal",),
    )
    unused_focused, extra = survey_points.draw_points(
        info=info,
        reference_dir=reference,
        count=25,
        seed=EXTRA_BROAD_SEED,
        recenter=case.recenter,
        bounded=declarations["bounded_proposal"],
    )
    expected = selected["focused"] + selected["broad"] + extra
    if (record["points"] != expected or record["source"] != selected["source"]
            or record["groups"] != ["focused"] * 25 + ["broad"] * 50):
        raise ValueError(f"{label} N-models rows changed after preparation")
    ladder = survey_accuracy.settings(info=info, case=case)
    trials = {
        "ordinary": ladder["ordinary"],
        "finer": ladder["finer"],
    }
    rows, survey_identity, precision = survey_accuracy.distribute(
        comm=comm,
        project=project,
        case=case,
        info=info,
        trials=trials,
        points=record["points"],
        mode="scores",
    )
    if rank:
        return 0
    ordinary = np.stack([item["vector"] for item in rows["ordinary"]])
    finer = np.stack([item["vector"] for item in rows["finer"]])
    residual = ordinary - finer
    distances = np.einsum("ni,ij,nj->n", residual, precision, residual)
    if distances.shape != (75,) or not np.isfinite(distances).all():
        raise ValueError(f"{label} has missing or nonfinite N-models distances")
    if np.any(distances < 0):
        raise ValueError(f"{label} has a negative covariance distance")
    output = folder / "nmodels75"
    np.savez_compressed(
        file=output / "vectors.npz",
        ordinary=ordinary,
        finer=finer,
        precision=precision,
    )
    report = {
        "case": label,
        "survey": survey_identity,
        "points_digest": survey_accuracy.digest(record),
        "ordinary": trials["ordinary"],
        "finer": trials["finer"],
        "focused_limit": FOCUSED_LIMIT,
        "focused_passed": int(np.count_nonzero(distances[:25] < FOCUSED_LIMIT)),
        "broad_passed": int(np.count_nonzero(distances[25:] < FOCUSED_LIMIT)),
        "distances": distances.tolist(),
        "fisher_proposal_only": record["source"]["proposal_only"],
    }
    if declarations.get("block_diagnostics"):
        from shared_test_units.survey_block_scores import breakdown

        report["blocks"] = breakdown(
            rows=rows,
            target="finer",
            precision=precision,
            totals={"ordinary": distances},
            focused_count=len(selected["focused"]),
        )
    survey_accuracy.save(output / "scores.json", report)
    draw_figure(
        project=project, label=label, selected=selected,
        record=record, info=info, output=output, distances=distances, trials=trials,
    )
    print(f"N-models {label}: focused {report['focused_passed']}/25, "
          f"broad {report['broad_passed']}/50 below {FOCUSED_LIMIT}")
    return 0 if report["focused_passed"] == 25 else 1


def draw_figure(
    project,  # project directory
    label,  # probe name
    selected,  # proposal center, names and covariance for the focused sample
    record,  # 75 points in measurement order
    info,  # resolved Evaluate input
    output,  # run-local folder
    distances,  # 25 focused and 50 broad scores
    trials,  # ordinary and finer numerical settings
):
    """Draw the measured scores and the region used to propose focused points."""
    from shared_test_units.figures import random_models_triangle

    from shared_test_units.survey_plots import _ellipse

    columns = [selected["names"].index(name) for name in ("omegam", "As_1e9")]
    center = np.asarray(selected["center"])[columns]
    covariance = np.asarray(selected["covariance"])[np.ix_(columns, columns)]
    panel = []
    for level in (0.95, 0.68):
        curve = _ellipse(center=center, covariance=covariance, probability=level)
        panel.append([curve.tolist()])
    label = f"{project.name} {label}   25 focused and 50 broad points"
    if record["source"]["proposal_only"]:
        label += "   Proposal contours"
    random_models_triangle(
        fisher_panel=panel,
        points=record["points"],
        deltas=distances,
        fiducial=info["sampler"]["evaluate"]["override"],
        path=output / "accuracy_nmodels75.png",
        limit=FOCUSED_LIMIT,
        colorbarlabel=r"$\Delta\chi^2$",
        focused=[True] * 25 + [False] * 50,
        label=label,
        data_path=output / "accuracy_nmodels75.txt",
        data_header=[
            f"ordinary={json.dumps(trials['ordinary'], sort_keys=True)}",
            f"finer={json.dumps(trials['finer'], sort_keys=True)}",
            f"fisher_proposal_only={record['source']['proposal_only']}",
        ],
    )


def main():
    """Parse one run-local prepare or MPI measurement command.

    Arguments: none; values come from the command line.
    Returns: process exit status.
    Side effects: writes run-local records for the selected command.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "measure"))
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--mpi", action="store_true")
    args = parser.parse_args()
    project = args.project.resolve()
    run = args.run.resolve()
    if not run.is_dir():
        parser.error(f"{run} is not an existing test run")
    sys.path.insert(0, str(project / "interface"))
    if args.step == "prepare":
        if args.mpi:
            parser.error("prepare uses one process")
        prepare(project=project, label=args.label, run=run)
        return 0
    comm = None
    if args.mpi:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
    elif int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1")) > 1:
        parser.error("Use --mpi when launching several ranks")
    return measure(project=project, label=args.label, run=run, comm=comm)


if __name__ == "__main__":
    raise SystemExit(main())
