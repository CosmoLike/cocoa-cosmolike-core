"""Summarize paired broad-point accuracy and component costs for a survey run.

The accuracy scan saves 25 focused and 25 broad joint parameter points per
probe. Its finer prediction at every point is the fixed target for Δχ²,
computed with the full masked inverse covariance. This module evaluates the
chosen MCMC and postprocessing settings again at each broad point, on the
same MPI rank, and checks those scores against the scan. A focused point
warms each model before the broad timing rows. The finer targets are read
from the run, never evaluated here.

``run_table`` writes one Markdown table and one detailed JSON record under
the run's survey_accuracy directory. Their times describe this run's
machine and must stay out of published test records.
"""

import json
import os

import numpy as np

from . import survey_accuracy as accuracy


def _read_case(
    label,  # label used by the survey's accuracy driver
    out,  # run-local survey_accuracy directory
):
    """Read complete saved points, scores and finer vectors for one probe.

    All three files belong to the same scoring fingerprint and survey
    identity. Missing rows or a mismatched cache stop the table before any
    model is built.

    Arguments:
      label = case key in the survey driver.
      out   = Path of the run-local survey_accuracy directory.

    Returns:
      Dictionary with points, scored settings and finer vectors [50, n_data].

    Raises:
      ValueError if a saved record is incomplete or disagrees with the cache.
    """
    folder = out / label
    points = json.loads((folder / "points.json").read_text())
    result = json.loads((folder / "results.json").read_text())
    focused = points["focused"]
    broad = points["broad"]
    if len(focused) != accuracy.COUNT or len(broad) != accuracy.COUNT:
        raise ValueError(
            f"{label} has {len(focused)} focused and {len(broad)} broad rows; "
            f"run the accuracy draw step for {accuracy.COUNT} rows in each bank"
        )
    fingerprint = accuracy.digest([
        label,
        result["settings"],
        focused + broad,
        int(os.environ["OMP_NUM_THREADS"]),
    ])
    if result["inputs"] != fingerprint:
        raise ValueError(f"{label} saved points, settings or threads changed; "
                         "repeat accuracy scoring")
    with np.load(folder / "reference.npz", allow_pickle=False) as saved:
        if (str(saved["inputs"]) != fingerprint
                or str(saved["survey"]) != result["survey"]):
            raise ValueError(f"{label} finer reference belongs to another "
                             "accuracy run; repeat accuracy scoring")
        finer = np.asarray(saved["finer"], dtype=np.float64).copy()
    if (finer.ndim != 2 or finer.shape[0] != 2 * accuracy.COUNT
            or not np.isfinite(finer).all()):
        raise ValueError(f"{label} finer reference has shape {finer.shape}; "
                         f"expected ({2 * accuracy.COUNT}, n_data) finite values")
    from .survey_refinement import include_post

    include_post(folder=folder, result=result)
    for role in ("selected", "postprocessing"):
        name = result[role]
        if name not in result["settings"] or name not in result["scores"]:
            raise ValueError(f"{label} {role}={name!r} lacks settings or scores; "
                             "repeat accuracy scoring")
        scores = np.asarray(result["scores"][name], dtype=np.float64)
        if scores.shape != (2 * accuracy.COUNT,) or not np.isfinite(scores).all():
            raise ValueError(f"{label} {name} has invalid saved scores; "
                             "repeat accuracy scoring")
    return {"label": label, "points": points, "result": result, "finer": finer}


def _score_pair(
    label,  # case label for diagnostics
    role,  # selected, postprocessing or LCDM baseline
    indices,  # original indices within the broad bank
    rows,  # evaluator output in the same order
    target,  # saved finer vectors for those rows [25, n_data]
    precision,  # full masked inverse covariance [n_data, n_data]
):
    """Check recomputed vectors against the saved finer target and scores.

    Arguments:
      label     = case label in error messages.
      role      = meaning of the evaluated setting.
      indices   = original broad indices of these rows.
      rows      = evaluator dictionaries containing vector and two component
                  times.
      target    = finer prediction at every broad row, shape [25, n_data].
      precision = full inverse covariance of the masked data vector.

    Returns:
      List of dictionaries in original row order with Δχ² and seconds.

    Raises:
      ValueError if a vector, score or time differs from its required form.
    """
    output = []
    for position, index in enumerate(indices):
        row = rows[position]
        vector = np.asarray(row["vector"], dtype=np.float64)
        if vector.shape != target[index].shape or not np.isfinite(vector).all():
            raise ValueError(f"{label} {role} broad row {index} has invalid vector; "
                             "repeat the paired table evaluation")
        seconds = np.asarray(row["time"], dtype=np.float64)
        if seconds.shape != (2,) or not np.isfinite(seconds).all() or min(seconds) <= 0:
            raise ValueError(f"{label} {role} broad row {index} has invalid "
                             f"component times {seconds}; repeat the paired table")
        score = accuracy.distance(
            left=vector,
            right=target[index],
            precision=precision,
        )
        output.append({
            "index": index,
            "delta_chi2": score,
            "cosmolike_seconds": float(seconds[0]),
            "camb_seconds": float(seconds[1]),
            "total_seconds": float(seconds.sum()),
        })
    return output


def _summaries(
    saved,  # complete case record
    broad,  # paired broad rows by role
):
    """Compute accuracy and paired time summaries in original point order.

    Arguments:
      saved = one _read_case result.
      broad = mapping of selected and postprocessing measured rows.

    Returns:
      JSON-compatible dictionary with median and maximum Δχ², per-row gain,
      mean component seconds and median paired cost ratios.
    """
    result = saved["result"]
    summary = {}
    for role in ("selected", "postprocessing"):
        scores = np.asarray(result["scores"][result[role]], dtype=np.float64)
        focused = scores[:accuracy.COUNT]
        broad_scores = np.asarray(
            [row["delta_chi2"] for row in broad[role]], dtype=np.float64
        )
        seconds = np.asarray([
            [row["cosmolike_seconds"], row["camb_seconds"]]
            for row in broad[role]
        ])
        summary[role] = {
            "setting": result[role],
            "focused_median_delta_chi2": float(np.median(focused)),
            "focused_max_delta_chi2": float(np.max(focused)),
            "broad_median_delta_chi2": float(np.median(broad_scores)),
            "broad_max_delta_chi2": float(np.max(broad_scores)),
            "mean_cosmolike_seconds": float(np.mean(seconds[:, 0])),
            "mean_camb_seconds": float(np.mean(seconds[:, 1])),
            "mean_total_seconds": float(np.mean(seconds.sum(axis=1))),
        }
    selected = np.asarray(
        [row["delta_chi2"] for row in broad["selected"]], dtype=np.float64
    )
    post = np.asarray(
        [row["delta_chi2"] for row in broad["postprocessing"]], dtype=np.float64
    )
    gain = selected - post
    selected_focused = np.asarray(
        result["scores"][result["selected"]][:accuracy.COUNT], dtype=np.float64
    )
    post_focused = np.asarray(
        result["scores"][result["postprocessing"]][:accuracy.COUNT],
        dtype=np.float64,
    )
    focused_gain = selected_focused - post_focused
    base_times = np.asarray([
        [row["cosmolike_seconds"], row["camb_seconds"]]
        for row in broad["selected"]
    ])
    post_times = np.asarray([
        [row["cosmolike_seconds"], row["camb_seconds"]]
        for row in broad["postprocessing"]
    ])
    if np.any(base_times <= 0):
        raise ValueError(f"{saved['label']} selected timing includes zero; "
                         "repeat the paired table evaluation")
    summary["paired"] = {
        "focused_median_gain_delta_chi2": float(np.median(focused_gain)),
        "focused_max_gain_delta_chi2": float(np.max(focused_gain)),
        "broad_median_gain_delta_chi2": float(np.median(gain)),
        "broad_max_gain_delta_chi2": float(np.max(gain)),
        "broad_points_improved": int(np.count_nonzero(gain > 0)),
        "median_cosmolike_time_ratio": float(np.median(
            post_times[:, 0] / base_times[:, 0]
        )),
        "median_camb_time_ratio": float(np.median(
            post_times[:, 1] / base_times[:, 1]
        )),
        "median_total_time_ratio": float(np.median(
            post_times.sum(axis=1) / base_times.sum(axis=1)
        )),
    }
    return summary


def _assemble_pair(
    packets,  # per-rank indices, scored rows, survey identity and precision
    saved,  # points and saved accuracy results
    aliases,  # role -> digest of its setting
    recorded,  # role -> previously scored broad values or None
):
    """Restore broad order and refuse a score or covariance mismatch.

    Arguments:
      packets  = one evaluator packet per MPI rank.
      saved    = _read_case result for the probe.
      aliases  = role-to-setting-digest mapping.
      recorded = role-to-saved-broad-score mapping.

    Returns:
      Role-to-ordered-broad-row mapping with 25 rows per role.

    Raises:
      ValueError when a rank or a live vector disagrees with saved accuracy.
    """
    first_precision = None
    for positions, _, _, metric in packets:
        if positions:
            first_precision = metric
            break
    if first_precision is None:
        raise ValueError(f"{saved['label']} has no evaluated broad rows; "
                         "repeat the paired table")
    output = {}
    for role, key in aliases.items():
        groups = []
        for positions, rows_by_key, identity, metric in packets:
            if not positions:
                continue
            if identity != saved["result"]["survey"]:
                raise ValueError(f"{saved['label']} MPI rank used another survey")
            np.testing.assert_array_equal(metric, first_precision)
            entries = []
            for entry in rows_by_key[key]:
                entries.append((entry["index"], entry))
            groups.append(entries)
        ordered = accuracy.ordered(groups=groups, count=accuracy.COUNT)
        if recorded[role] is not None:
            scores = np.asarray(recorded[role], dtype=np.float64)
            for index, row in enumerate(ordered):
                if not np.isclose(row["delta_chi2"], scores[index],
                                  rtol=1.e-8, atol=1.e-10):
                    raise ValueError(
                        f"{saved['label']} {role} broad row {index} has recomputed "
                        f"Δχ² {row['delta_chi2']:.12g}, saved "
                        f"{scores[index]:.12g}; repeat accuracy scoring"
                    )
        output[role] = ordered
    return output


def _evaluate_pair(
    comm,  # MPI communicator or None
    project,  # project root
    case,  # Case whose likelihood supplies the vector
    info,  # resolved scientific model input
    saved,  # points and finer vectors for this case
    settings,  # role -> numerical controls, in evaluation order
    recorded,  # role -> saved broad scores, or None
    offset,  # case offset in rank assignment
    evaluate_fn=None,  # full vector evaluator; injectable for pure checks
):
    """Keep every broad point's settings on one rank and gather ordered rows.

    A focused point, outside the broad bank, warms each model. Equal settings
    share one actual evaluation; their roles still receive identical rows.

    Arguments:
      project     = survey project Path.
      case        = Case used to evaluate this vector.
      info        = resolved Cobaya input for the case.
      saved       = _read_case result for this case's points and finer vectors.
      recorded    = role-to-saved-broad-score mapping; None if unscored.

      settings    = role-to-controls mapping in evaluation order.
      offset      = integer shifting point ownership across cases.
      evaluate_fn = optional callable with the survey_accuracy.evaluate interface.

      comm        = optional MPI communicator.

    Returns:
      Rank zero receives role-to-ordered-row mapping; other ranks receive None.

    Raises:
      ValueError if the live survey or scores disagree with saved accuracy.
    """
    rank = 0 if comm is None else comm.Get_rank()
    size = 1 if comm is None else comm.Get_size()
    if evaluate_fn is None:
        evaluate_fn = accuracy.evaluate
    warmup = None
    for point in saved["points"]["focused"]:
        if point not in saved["points"]["broad"]:
            warmup = point
            break
    if warmup is None:
        raise ValueError(f"{saved['label']} has no focused warm-up point "
                         "distinct from broad rows; redraw accuracy points")
    indices = []
    for index in range(accuracy.COUNT):
        if (offset + index) % size == rank:
            indices.append(index)
    unique = {}
    aliases = {}
    for role, setting in settings.items():
        key = accuracy.digest(setting)
        aliases[role] = key
        if key not in unique:
            unique[key] = (role, setting)
    local = {}
    survey_id = None
    precision = None
    for key, (role, setting) in unique.items():
        if not indices:
            continue
        rows, identity, metric = evaluate_fn(
            project=project,
            case=case,
            info=info,
            setting=setting,
            points=[saved["points"]["broad"][i] for i in indices],
            warmup=warmup,
            mode="table",
        )
        if identity != saved["result"]["survey"]:
            raise ValueError(f"{saved['label']} live survey differs from "
                             "accuracy scoring; repeat accuracy scoring")
        if survey_id is not None and identity != survey_id:
            raise ValueError(f"{saved['label']} survey changed between paired settings")
        survey_id = identity
        if precision is not None:
            np.testing.assert_array_equal(metric, precision)
        precision = metric
        local[key] = _score_pair(
            label=saved["label"],
            role=role,
            indices=indices,
            rows=rows,
            target=saved["finer"][accuracy.COUNT:],
            precision=precision,
        )
    packet = (indices, local, survey_id, precision)
    packets = [packet] if comm is None else comm.gather(packet, root=0)
    output = None
    problem = None
    if rank == 0:
        try:
            output = _assemble_pair(
                packets=packets,
                saved=saved,
                aliases=aliases,
                recorded=recorded,
            )
        except (ValueError, AssertionError) as error:
            problem = str(error)
    if comm is not None:
        problem = comm.bcast(problem, root=0)
    if problem is not None:
        raise ValueError(problem)
    return output


def _markdown(
    report,  # completed table JSON record
):
    """Render a compact, labeled table without rounding the JSON evidence.

    Arguments:
      report = completed run-local table record.

    Returns:
      Markdown text with score, paired gain and component-time columns.
    """
    lines = [
        "# Paired survey accuracy and cost",
        "",
        "Each row uses 25 broad points, with MCMC and postprocessing evaluated "
        "on the same MPI rank. A focused point warms each model. Δχ² uses "
        "the saved finer vector and the full masked inverse covariance. "
        "Times are seconds per model on this run's machine and are descriptive.",
        "",
        "| Probe | Setting | Focused Δχ² median / max | Broad Δχ² median / max "
        "| CosmoLike s | CAMB s | Total s |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, item in report["cases"].items():
        for role in ("selected", "postprocessing"):
            row = item["summary"][role]
            lines.append(
                f"| {label} | {role}: {row['setting']} | "
                f"{row['focused_median_delta_chi2']:.3g} / "
                f"{row['focused_max_delta_chi2']:.3g} | "
                f"{row['broad_median_delta_chi2']:.3g} / "
                f"{row['broad_max_delta_chi2']:.3g} | "
                f"{row['mean_cosmolike_seconds']:.3g} | "
                f"{row['mean_camb_seconds']:.3g} | "
                f"{row['mean_total_seconds']:.3g} |"
            )
    lines.extend([
        "",
        "Paired broad gain is MCMC Δχ² minus postprocessing Δχ² "
        "at each original point. A positive gain improves accuracy.",
        "",
        "| Probe | Focused median / max gain in Δχ² | "
        "Broad median / max gain in Δχ² | Improved broad points | "
        "Post / MCMC median time ratio: CosmoLike / CAMB / total |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for label, item in report["cases"].items():
        row = item["summary"]["paired"]
        lines.append(
            f"| {label} | {row['focused_median_gain_delta_chi2']:.3g} / "
            f"{row['focused_max_gain_delta_chi2']:.3g} | "
            f"{row['broad_median_gain_delta_chi2']:.3g} / "
            f"{row['broad_max_gain_delta_chi2']:.3g} | "
            f"{row['broad_points_improved']} / {accuracy.COUNT} | "
            f"{row['median_cosmolike_time_ratio']:.3g} / "
            f"{row['median_camb_time_ratio']:.3g} / "
            f"{row['median_total_time_ratio']:.3g} |"
        )
    if report["lcdm_overhead"]:
        lines.extend([
            "",
            "The LCDM overhead uses each LCDM case's own 25 broad points. "
            "Both settings use the LCDM likelihood and share the rank "
            "for each point.",
            "",
            "| w0wa probe → LCDM probe | LCDM MCMC s: CosmoLike / CAMB / total | "
            "w0wa MCMC s: CosmoLike / CAMB / total | "
            "Median paired ratio: CosmoLike / CAMB / total |",
            "| --- | ---: | ---: | ---: |",
        ])
        for label, row in report["lcdm_overhead"].items():
            baseline = row["baseline_mean_seconds"]
            adopted = row["adopted_mean_seconds"]
            ratio = row["median_paired_ratio"]
            lines.append(
                f"| {label} → {row['lcdm_label']} | "
                f"{baseline[0]:.3g} / {baseline[1]:.3g} / {baseline[2]:.3g} | "
                f"{adopted[0]:.3g} / {adopted[1]:.3g} / {adopted[2]:.3g} | "
                f"{ratio[0]:.3g} / {ratio[1]:.3g} / {ratio[2]:.3g} |"
            )
    return "\n".join(lines) + "\n"


def _overhead_summary(
    label,  # w0wa case label
    lcdm_label,  # matching fixed-dark-energy case label
    baseline_setting,  # selected LCDM setting name
    adopted_setting,  # selected w0wa setting name
    rows,  # paired LCDM broad rows under both settings
):
    """Compare the w0wa setting with the LCDM setting on LCDM points.

    The two timing columns are paired by the original LCDM point, so the
    median cost ratio retains per-point variation. Mean seconds describe
    the actual work in each component and their sum.

    Arguments:
      label            = w0wa case label.
      lcdm_label       = matching LCDM case label.
      baseline_setting = name of the LCDM selected setting.
      adopted_setting  = name of the w0wa selected setting.
      rows             = role-to-25-ordered-LCDM-broad-row mapping.

    Returns:
      JSON-compatible overhead record with row evidence and time summaries.

    Raises:
      ValueError if a timing component is missing or nonpositive.
    """
    baseline = np.asarray([
        [row["cosmolike_seconds"], row["camb_seconds"], row["total_seconds"]]
        for row in rows["baseline"]
    ])
    adopted = np.asarray([
        [row["cosmolike_seconds"], row["camb_seconds"], row["total_seconds"]]
        for row in rows["adopted"]
    ])
    if (baseline.shape != (accuracy.COUNT, 3)
            or adopted.shape != baseline.shape
            or not np.isfinite(baseline).all()
            or not np.isfinite(adopted).all()
            or np.any(baseline <= 0)
            or np.any(adopted <= 0)):
        raise ValueError(f"{lcdm_label} and {label} need {accuracy.COUNT} positive "
                         "paired LCDM timing rows; repeat the paired table")
    return {
        "lcdm_label": lcdm_label,
        "baseline_setting": baseline_setting,
        "adopted_setting": adopted_setting,
        "baseline_mean_seconds": np.mean(baseline, axis=0).tolist(),
        "adopted_mean_seconds": np.mean(adopted, axis=0).tolist(),
        "median_paired_ratio": np.median(adopted / baseline, axis=0).tolist(),
        "baseline_broad_rows": rows["baseline"],
        "adopted_broad_rows": rows["adopted"],
    }


def run_table(
    comm,  # optional MPI communicator
    project,  # owning survey project directory
    cases,  # all survey cases, including LCDM partners of w0wa cases
    out,  # run-local survey_accuracy directory
):
    """Measure paired chosen settings and write one run-local survey table.

    Run this after every requested probe has a complete accuracy score.
    The JSON retains all broad row scores and times; the Markdown table
    presents the comparison across actual case labels.

    Arguments:
      comm    = optional MPI communicator shared by all evaluations.
      project = Path of the survey project.
      cases   = ordered label-to-Case mapping from its accuracy driver.
      out     = Path of the run-local survey_accuracy directory.

    Returns:
      Rank zero returns the JSON-compatible report; other ranks return None.

    Side effects:
      Rank zero writes table1_paired.json and table1_paired.md under out.
    """
    rank = 0 if comm is None else comm.Get_rank()
    saved_cases = {}
    for label, case in cases.items():
        if case.lcdm and case.lcdm not in cases:
            raise ValueError(f"{label} needs LCDM case {case.lcdm} in this table; "
                             "pass the full survey case mapping")
        saved_cases[label] = _read_case(label=label, out=out)
    report = {
        "project": project.name,
        "points_per_bank": accuracy.COUNT,
        "openmp_threads": int(os.environ["OMP_NUM_THREADS"]),
        "costs_select": False,
        "cases": {},
        "lcdm_overhead": {},
    }
    for case_index, (label, case) in enumerate(cases.items()):
        saved = saved_cases[label]
        info = accuracy.configuration(project=project, case=case)
        result = saved["result"]
        settings = {
            "selected": result["settings"][result["selected"]],
            "postprocessing": result["settings"][result["postprocessing"]],
        }
        recorded = {}
        for role in settings:
            recorded[role] = result["scores"][result[role]][accuracy.COUNT:]
        broad = _evaluate_pair(
            comm=comm,
            project=project,
            case=case,
            info=info,
            saved=saved,
            settings=settings,
            recorded=recorded,
            offset=case_index * accuracy.COUNT,
        )
        if rank == 0:
            report["cases"][label] = {
                "probe": case.probe,
                "survey": result["survey"],
                "accuracy_inputs": result["inputs"],
                "summary": _summaries(saved=saved, broad=broad),
                "broad_rows": broad,
            }
        if not case.lcdm:
            continue
        lcdm = saved_cases[case.lcdm]
        lcdm_case = cases[case.lcdm]
        if lcdm_case.probe != case.probe:
            raise ValueError(f"{label} and {case.lcdm} use different probes; "
                             "correct the LCDM case mapping")
        lcdm_result = lcdm["result"]
        lcdm_info = accuracy.configuration(project=project, case=lcdm_case)
        lcdm_settings = {
            "baseline": lcdm_result["settings"][lcdm_result["selected"]],
            "adopted": settings["selected"],
        }
        lcdm_recorded = {
            "baseline": lcdm_result["scores"][lcdm_result["selected"]][
                accuracy.COUNT:
            ],
            "adopted": None,
        }
        lcdm_rows = _evaluate_pair(
            comm=comm,
            project=project,
            case=lcdm_case,
            info=lcdm_info,
            saved=lcdm,
            settings=lcdm_settings,
            recorded=lcdm_recorded,
            offset=(case_index + len(cases)) * accuracy.COUNT,
        )
        if rank == 0:
            report["lcdm_overhead"][label] = _overhead_summary(
                label=label,
                lcdm_label=case.lcdm,
                baseline_setting=lcdm_result["selected"],
                adopted_setting=result["selected"],
                rows=lcdm_rows,
            )
    if rank:
        return None
    accuracy.save(out / "table1_paired.json", report)
    (out / "table1_paired.md").write_text(_markdown(report=report))
    print(f"  Paired survey table    {len(report['cases'])} probes, "
          f"{len(report['lcdm_overhead'])} LCDM overhead checks")
    return report
