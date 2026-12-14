"""Measure complete survey models at the broad point with the largest error.

Each case uses its saved accuracy points, selected postprocessing setting,
reference, and finer reference. A trial changes one numerical control of the
postprocessing setting at a time. The complete masked prediction and its
precision come from the same survey evaluator as the accuracy scan. Costs
describe paired evaluations on the same rank and never choose a setting.
"""

from copy import deepcopy
import json
import os
from pathlib import Path

import numpy as np

from . import survey_accuracy as accuracy


def _active_key(
    group,  # native or camb controls
    key,  # control name in that group
    case,  # active data-vector blocks
):
    """Keep local controls only when their data-vector block is present."""
    if group == "camb":
        return True
    if key.startswith("integration_accuracy_"):
        block = key.removeprefix("integration_accuracy_").upper()
        return block in {name.upper() for name in case.active}
    if key.startswith("cluster_"):
        return "N" in case.active
    if key.startswith("nonlimber_") or key == "lmax_nonlimber":
        return "gg" in case.active
    return True


def build_trials(
    saved,  # stage-two result for this case
    case,  # probe combination
):
    """Raise one active control at a time from the saved postprocessing base."""
    ladder = saved["settings"]
    required = ("ordinary", "reference", "finer", saved["postprocessing"])
    for name in required:
        if name not in ladder:
            raise ValueError(f"Cost input lacks saved setting {name!r}")
    base = deepcopy(ladder[saved["postprocessing"]])
    reference = ladder["reference"]
    trials = {"postprocessing": base}
    if ladder["ordinary"] != base:
        trials = {"ordinary": deepcopy(ladder["ordinary"]), **trials}
    for group in ("native", "camb"):
        if set(reference[group]) != set(base[group]):
            raise ValueError(f"Cost controls differ between {group} base and reference")
        for key, value in reference[group].items():
            if not _active_key(group=group, key=key, case=case):
                continue
            current = base[group][key]
            if value == current:
                continue
            candidate = deepcopy(base)
            candidate[group][key] = value
            trials[f"postprocessing + {group}.{key}"] = candidate
    raised = deepcopy(base)
    for group in ("native", "camb"):
        for key, value in reference[group].items():
            if _active_key(group=group, key=key, case=case):
                raised[group][key] = value
    if raised not in trials.values() and raised != reference:
        trials["all_raised"] = raised
    trials["reference"] = deepcopy(reference)
    trials["finer"] = deepcopy(ladder["finer"])
    return trials


def _input(
    project,  # survey root
    label,  # case label in the accuracy run
    case,  # survey configuration
    out,  # run-local record root
):
    """Validate the saved score and pick its worst broad row without writing."""
    folder = out / label
    points = json.loads((folder / "points.json").read_text())
    saved = json.loads((folder / "results.json").read_text())
    focused = points["focused"]
    broad = points["broad"]
    ordinary_scores = np.asarray(saved["scores"]["ordinary"], dtype=float)
    if (len(focused) != accuracy.COUNT or len(broad) != accuracy.COUNT
            or ordinary_scores.shape != (2 * accuracy.COUNT,)
            or not np.isfinite(ordinary_scores).all()):
        raise ValueError(f"{label} needs {accuracy.COUNT} focused and broad scores")
    info = accuracy.configuration(project=project, case=case)
    ladder = saved["settings"]
    inputs = accuracy.digest([
        label, ladder, focused + broad, int(os.environ["OMP_NUM_THREADS"]),
    ])
    if saved["inputs"] != inputs:
        raise ValueError(f"{label} accuracy settings or points changed; rerun scores")
    current = accuracy.controls(info=info)
    selected = ladder[saved["selected"]]
    if (not case.tatt and case.probe != "combo_2x2pt"
            and current not in (ladder["ordinary"], selected)):
        raise ValueError(f"{label} current controls differ from saved ordinary and "
                         "selected settings; restore or rerun scores")
    from .survey_refinement import include_post

    include_post(folder=folder, result=saved)
    broad_index = int(np.argmax(ordinary_scores[accuracy.COUNT:]))
    trials = build_trials(saved=saved, case=case)
    return {
        "label": label,
        "case": case,
        "info": info,
        "saved": saved,
        "trials": trials,
        "target": broad[broad_index],
        "timing": focused[0],
        "broad_index": broad_index,
        "ordinary_score": float(ordinary_scores[accuracy.COUNT + broad_index]),
    }


def _weight(
    name,  # diagnostic configuration
    case,  # active blocks
):
    """Estimate model load from active blocks and numerical reference level."""
    level = 1
    if name == "reference":
        level = 7
    if name == "finer":
        level = 14
    if name == "all_raised":
        level = 6
    return level * len(case.active)


def _measure(
    item,  # validated case inputs
    names,  # trials owned by this MPI rank
    project,  # survey root
):
    """Evaluate a rank's baseline and trials at the same target and timing row."""
    trials = item["trials"]
    case = item["case"]
    info = item["info"]
    points = [item["target"], item["timing"]]
    results = {}
    precision = None
    identity = None
    for name in ("postprocessing", *names):
        if name in results:
            continue
        rows, check, metric = accuracy.evaluate(
            project=project,
            case=case,
            info=info,
            setting=trials[name],
            points=points,
            warmup=points[0],
            mode="cost",
        )
        if identity is not None and identity != check:
            raise ValueError(f"{item['label']} survey changed across cost trials")
        identity = check
        if precision is not None:
            np.testing.assert_array_equal(metric, precision)
        precision = metric
        results[name] = {
            "vector": rows[0]["vector"],
            "native_seconds": float(rows[1]["time"][0]),
            "camb_seconds": float(rows[1]["time"][1]),
        }
    return results, identity, precision


def _record(
    item,  # validated case inputs
    measurements,  # one result per trial, with its same-rank base cost
    identity,  # full survey mask, covariance and data identity
    precision,  # full masked inverse covariance
):
    """Score every complete vector against both independently evaluated targets."""
    label = item["label"]
    if identity != item["saved"]["survey"]:
        raise ValueError(f"{label} survey changed since accuracy scoring")
    target = measurements["reference"]["vector"]
    finer = measurements["finer"]["vector"]
    results = {}
    for name in item["trials"]:
        row = measurements[name]
        native = row["native_seconds"]
        camb = row["camb_seconds"]
        base = row["paired_base"]
        if not np.isfinite([native, camb, *base]).all() or min(native, camb, *base) < 0:
            raise ValueError(f"{label} {name} has invalid paired costs")
        results[name] = {
            "delta_chi2": accuracy.distance(
                left=row["vector"], right=target, precision=precision,
            ),
            "delta_chi2_finer": accuracy.distance(
                left=row["vector"], right=finer, precision=precision,
            ),
            "native_seconds": native,
            "camb_seconds": camb,
            "total_component_seconds": native + camb,
            "paired_base_seconds": base,
        }
    ordinary_name = "ordinary" if "ordinary" in results else "postprocessing"
    broad_row = accuracy.COUNT + item["broad_index"]
    np.testing.assert_allclose(
        results[ordinary_name]["delta_chi2_finer"],
        item["ordinary_score"],
        rtol=1.e-8,
        atol=1.e-10,
        err_msg=f"{label} ordinary prediction differs from saved broad score",
    )
    np.testing.assert_allclose(
        results["reference"]["delta_chi2_finer"],
        item["saved"]["reference_to_finer"][broad_row],
        rtol=1.e-8,
        atol=1.e-10,
        err_msg=f"{label} reference differs from saved broad score",
    )
    return {
        "label": label,
        "point": {"group": "broad", "index": item["broad_index"],
                  "ordinary_score_from_accuracy": item["ordinary_score"]},
        "survey": identity,
        "accuracy_inputs": item["saved"]["inputs"],
        "settings": item["trials"],
        "limit": accuracy.LIMIT,
        "costs_select": False,
        "representative_cost_points": 1,
        "cost_scope": "One changing point per trial; diagnostic timing only",
        "cost_description": "CosmoLike and CAMB component seconds at one focused point; "
                            "each trial and its postprocessing base share an MPI rank",
        "results": results,
    }


def plot_cost(
    folder,  # one case's run-local output directory
):
    """Draw prediction distances and paired component costs from the saved record."""
    import matplotlib.pyplot as plt

    record = json.loads((folder / "cost_diagnostic.json").read_text())
    names = list(record["results"])
    rows = np.arange(len(names))
    figure, axes = plt.subplots(
        1, 3, sharey=True, figsize=(12, max(6, 0.34 * len(names) + 2)),
        layout="constrained",
    )
    for index, name in enumerate(names):
        result = record["results"][name]
        axes[0].plot(result["delta_chi2"], index, "o", color="#0072B2")
        axes[0].plot(result["delta_chi2_finer"], index, "x", color="#D55E00")
        axes[1].plot(result["total_component_seconds"], index, "o", color="#0072B2")
        axes[1].plot(sum(result["paired_base_seconds"]), index, "|", color="0.4")
        axes[2].plot(result["native_seconds"], index, "o", color="#0072B2")
        axes[2].plot(result["paired_base_seconds"][0], index, "|", color="0.4")
    axes[0].axvline(record["limit"], linestyle="--", color="0.4")
    axes[0].set_xlabel(r"Prediction distance $\Delta\chi^2$ (o: reference, x: finer)")
    axes[1].set_xlabel("CosmoLike + CAMB component seconds")
    axes[2].set_xlabel("CosmoLike seconds")
    axes[0].set_yticks(rows, names)
    axes[0].invert_yaxis()
    for axis in axes:
        axis.grid(alpha=0.15)
    figure.savefig(folder / "accuracy_cost.png", dpi=180)
    plt.close(figure)


def run_cost(
    comm,  # MPI communicator, or None for a local run
    project,  # survey project directory
    cases,  # ordered labels and Case definitions
    out,  # RUN/tests/data_vector/survey_accuracy
):
    """Measure each case and save diagnostics only inside its run-local folder."""
    project = Path(project)
    out = Path(out)
    rank = 0 if comm is None else comm.Get_rank()
    size = 1 if comm is None else comm.Get_size()
    items = []
    for label, case in cases.items():
        items.append(_input(project=project, label=label, case=case, out=out))
    jobs = []
    weights = []
    for index, item in enumerate(items):
        for name in item["trials"]:
            if name == "postprocessing":
                continue
            jobs.append((index, name))
            weights.append(_weight(name=name, case=item["case"]))
    owners = accuracy.plan_rows(
        counts=[1] * len(jobs), size=size, weights=weights,
    )
    local = {}
    errors = []
    for index, item in enumerate(items):
        names = []
        for job, (case_index, name) in enumerate(jobs):
            if case_index == index and owners[job][0] == rank:
                names.append(name)
        if not names:
            continue
        try:
            results, identity, precision = _measure(
                item=item, names=names, project=project,
            )
            base = results.pop("postprocessing")
            for name in results:
                results[name]["paired_base"] = [
                    base["native_seconds"], base["camb_seconds"],
                ]
            local[index] = (results, base, identity, precision)
        except Exception as exc:
            errors.append(f"rank {rank}, {item['label']}: {type(exc).__name__}: {exc}")
    payload = (local, errors)
    groups = [payload] if comm is None else comm.gather(payload, root=0)
    if rank:
        return
    problems = []
    for _, rank_errors in groups:
        problems.extend(rank_errors)
    if problems:
        raise RuntimeError("Cost evaluation failed: " + "; ".join(problems))
    for index, item in enumerate(items):
        merged = {}
        identity = None
        precision = None
        for rank_results, _ in groups:
            if index not in rank_results:
                continue
            results, base, check, metric = rank_results[index]
            if identity is not None and identity != check:
                raise ValueError(
                    f"{item['label']} has different surveys across MPI ranks"
                )
            identity = check
            if precision is not None:
                np.testing.assert_array_equal(metric, precision)
            precision = metric
            if "postprocessing" not in merged:
                base["paired_base"] = [base["native_seconds"], base["camb_seconds"]]
                merged["postprocessing"] = base
            for name, row in results.items():
                if name in merged:
                    raise ValueError(f"{item['label']} has duplicate MPI trial {name}")
                merged[name] = row
        if set(merged) != set(item["trials"]):
            raise ValueError(f"{item['label']} has incomplete MPI cost trials")
        record = _record(
            item=item, measurements=merged, identity=identity, precision=precision,
        )
        folder = out / item["label"]
        accuracy.save(folder / "cost_diagnostic.json", record)
        plot_cost(folder=folder)
        print(f"      {item['label']} cost point: broad row {item['broad_index'] + 1}, "
              f"ordinary Δχ² {item['ordinary_score']:.3g}; "
              f"{len(merged)} complete models measured")
