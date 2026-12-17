"""Score independent survey grid refinements and choose native postprocessing.

The grid check changes one control at a time at a fixed CAMB point. A separate
native scan uses the saved w0wa points, the exact survey covariance and the
selected CAMB settings to choose a broad-prior postprocessing setting.
"""

from collections import OrderedDict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .survey_projections import grid_levels


LIMIT = 0.2
COUNT = 25
GRID_NAMES = (
    "pk_z_refinement", "pk_k_refinement", "lensing_efficiency_refinement",
    "fastpt_refinement",
)


def _distance(left, right, precision):
    """Measure the full-covariance squared distance between masked vectors.

    Arguments:
      left      = one finite masked prediction.
      right     = matched prediction at the same parameter point.
      precision = inverse covariance for precisely these retained bins.

    Returns: nonnegative finite float Delta chi squared.
    Raises: ValueError for incompatible or invalid inputs.
    Side effects: none.
    """
    left_vector = np.asarray(left, dtype=float)
    right_vector = np.asarray(right, dtype=float)
    if left_vector.shape != right_vector.shape:
        raise ValueError("Matched grid predictions have different shapes")
    difference = left_vector - right_vector
    inverse = np.asarray(precision, dtype=float)
    if difference.ndim != 1 or inverse.shape != (difference.size, difference.size):
        raise ValueError("Grid vectors and inverse covariance have incompatible shapes")
    score = float(difference @ inverse @ difference)
    if not np.isfinite(score) or score < 0:
        raise ValueError(f"Invalid grid distance {score}")
    return score


def grid_scores(
    vectors,  # ordinary and grid-prefixed vectors from variants()
    precision,  # full masked inverse covariance for this survey
):
    """Score ordinary and doubled controls against x4 and x8 references.

    Each grid-prefixed key names one native or CAMB sampling control and its
    actual value. Three refinement values, x2, x4 and x8 relative to ordinary,
    are required so the x4 to x8 distance independently tests convergence.
    The optional shear ladders continue to x32 or x256 at the same point.

    Arguments:
      vectors   = mapping of copied one-point masked predictions.
      precision = two-dimensional inverse covariance for those predictions.

    Returns: JSON-compatible mapping from control to its actual values and
      covariance-weighted distances, including any extra shear comparisons.
    Raises: ValueError for missing, duplicate or invalid grid predictions.
    Side effects: none.
    """
    if "ordinary" not in vectors:
        raise ValueError("Grid scores require the ordinary prediction")
    groups = OrderedDict()
    for label, vector in vectors.items():
        if not label.startswith("grid:"):
            continue
        control, separator, number = label[5:].partition("=")
        if not separator or not control or not number:
            raise ValueError(f"Invalid grid label {label}")
        if control in GRID_NAMES:
            value = int(number)
        elif control.startswith("integration_accuracy_"):
            value = float(number)
        else:
            raise ValueError(f"Unexpected grid control {control}")
        entries = groups.setdefault(control, {})
        if value in entries:
            raise ValueError(f"Repeated {control}={value}")
        entries[value] = vector
    if not groups:
        raise ValueError("No grid-prefixed predictions were supplied")
    results = OrderedDict()
    for control, entries in groups.items():
        values = sorted(entries)
        multipliers = grid_levels(control, len(values))
        levels = [f"x{factor}" for factor in multipliers]
        expected = [values[0] * (factor // 2) for factor in multipliers]
        if (values[0] <= 0 or not np.isfinite(values).all() or
                not np.allclose(values, expected, rtol=0, atol=1.e-12)):
            raise ValueError(f"{control} requires successive doublings {levels}")
        ordinary_value = values[0] / 2
        if control in GRID_NAMES:
            ordinary_value = values[0] // 2
        settings = dict(zip(levels, values, strict=True))
        settings["ordinary"] = ordinary_value
        result = {"values": settings}
        for level in levels[1:]:
            target = entries[settings[level]]
            result[f"ordinary_to_{level}"] = _distance(
                vectors["ordinary"], target, precision,
            )
            result[f"x2_to_{level}"] = _distance(entries[values[0]], target, precision)
        for left, right in zip(levels[1:], levels[2:]):
            result[f"{left}_to_{right}"] = _distance(
                entries[settings[left]], entries[settings[right]], precision,
            )
        results[control] = result
    return results


def choose_grids(
    rows,  # 25 focused then 25 broad grid_scores dictionaries
):
    """Choose at most a doubled value for each independently stable grid.

    The same reference pair must agree at all 50 points. If x4/x8 fails,
    the extended shear check uses x16/x32 for the entire bank. Joint shear
    has a final x128/x256 pair if x16/x32 also fails.
    Ordinary or x2 must lie within the survey limit of both references
    at every focused point. Broad failures are recorded without tightening the
    MCMC choice. No timing or result from another survey enters this choice.

    Arguments:
      rows = exactly 50 per-point dictionaries from grid_scores(), in saved focused then
             broad point order.

    Returns: JSON-compatible dictionary with per-control selected values,
      per-point distances and explicit unresolved or broad failing rows.
    Raises: ValueError if point count, control coverage or values disagree.
    Side effects: reports the maxima if joint shear needs the final pair.
    """
    if len(rows) != 2 * COUNT:
        raise ValueError("Grid selection requires 25 focused and 25 broad points")
    controls = tuple(rows[0])
    if not controls:
        raise ValueError("Grid selection has no controls")
    selected = {}
    scores = {}
    unresolved = {}
    broad_failures = {}
    reference_pairs = {}
    for control in controls:
        values = rows[0][control]["values"]
        multipliers = grid_levels(control, len(values) - 1)
        levels = [f"x{factor}" for factor in multipliers]
        if set(values) != {"ordinary", *levels}:
            raise ValueError(f"Incomplete grid for {control}")
        distance_keys = []
        for level in levels[1:]:
            distance_keys.extend((f"ordinary_to_{level}", f"x2_to_{level}"))
        for left, right in zip(levels[1:], levels[2:]):
            distance_keys.append(f"{left}_to_{right}")
        gathered = {key: [] for key in distance_keys}
        for index, row in enumerate(rows):
            if tuple(row) != controls or row[control]["values"] != values:
                raise ValueError(f"Grid controls or values change at point {index}")
            for key in distance_keys:
                score = float(row[control][key])
                if not np.isfinite(score) or score < 0:
                    raise ValueError(f"Invalid {control} {key} at point {index}")
                gathered[key].append(score)
        scores[control] = gathered
        low, high = "x4", "x8"
        if "x32" in values and max(gathered["x4_to_x8"]) >= LIMIT:
            low, high = "x16", "x32"
            if "x256" in values and max(gathered["x16_to_x32"]) >= LIMIT:
                low, high = "x128", "x256"
                print(f"  {control}   max Δχ²   ×4 vs ×8 {max(gathered['x4_to_x8']):.6g}   "
                      f"×16 vs ×32 {max(gathered['x16_to_x32']):.6g}   "
                      f"×128 vs ×256 {max(gathered['x128_to_x256']):.6g} "
                      f"over all {len(rows)} points")
        reference_pairs[control] = [low, high]
        comparison = f"{low}_to_{high}"
        unstable = [i for i, score in enumerate(gathered[comparison]) if score >= LIMIT]
        if unstable:
            selected[control] = None
            unresolved[control] = {"reason": f"{comparison}_unstable", "points": unstable}
            continue
        for level in ("ordinary", "x2"):
            near = gathered[f"{level}_to_{low}"]
            far = gathered[f"{level}_to_{high}"]
            failed = [i for i in range(COUNT) if max(near[i], far[i]) >= LIMIT]
            if not failed:
                break
        if failed:
            selected[control] = None
            unresolved[control] = {"reason": "x2_fails_focused", "points": failed}
            continue
        selected[control] = values[level]
        broad = [i for i in range(COUNT, 2 * COUNT) if max(near[i], far[i]) >= LIMIT]
        if broad:
            broad_failures[control] = broad
    return {
        "selected": selected,
        "scores": scores,
        "reference_pairs": reference_pairs,
        "unresolved": unresolved,
        "broad_failures": broad_failures,
    }


def _native_floor(
    native,  # numerical controls of one candidate
    floor,  # corresponding LCDM postprocessing controls
):
    """Raise ordered native controls to the LCDM postprocessing floor.

    The non-Limber early-exit tolerances and Limber flags become stricter as
    they decrease. The low-rank engine flag selects a different algorithm and
    has no accuracy order, so the selected engine remains fixed.

    Arguments:
      native = one candidate's complete native control mapping.
      floor  = native controls from the matching LCDM postprocessing choice.

    Returns: copied mapping satisfying the LCDM numerical floor.
    Raises: ValueError if a control is missing or the engine differs.
    Side effects: none.
    """
    raised = deepcopy(native)
    for key, minimum in floor.items():
        if key not in raised:
            raise ValueError(f"Native postprocessing candidate lacks {key}")
        if key == "nonlimber_lowrank_gg":
            if raised[key] != minimum:
                raise ValueError("LCDM and w0wa require different non-Limber engines")
        elif key.startswith("nonlimber_tolerance_") or key.startswith(
            ("adopt_limber_", "cluster_adopt_limber_")
        ):
            raised[key] = min(raised[key], minimum)
        else:
            raised[key] = max(raised[key], minimum)
    for key in ("fastpt_refinement", "lensing_efficiency_refinement"):
        if not 1 <= raised[key] <= 16:
            raise ValueError(f"{key}={raised[key]} exceeds the native 1-16 limit")
    return raised


def native_post_trials(
    selected,  # complete w0wa setting chosen for MCMC
    lcdm_floor,  # native setting of matching LCDM postprocessing choice
    ladder,  # saved w0wa settings including reference and finer
    active,  # probe blocks in this data vector
):
    """Build an ordered native scan with one selected CAMB setting.

    Single local factors and grids expose which block needs work. The saved
    accuracy ladder supplies combined global rungs and independent reference
    and finer targets. The unfloored MCMC setting remains as a broad-prior
    diagnostic when the LCDM floor raises it, but it cannot be selected.
    Duplicate eligible settings keep their first, cheaper-positioned name.

    Arguments:
      selected   = saved setting with native and CAMB mappings.
      lcdm_floor = native mapping from the LCDM postprocessing selection.
      ladder     = saved complete w0wa accuracy ladder.
      active     = block names, with N denoting cluster counts.

    Returns: ordered mapping of names to complete settings, ending with
      native_reference and native_finer; every CAMB mapping is identical.
    Raises: ValueError when native controls or required targets are absent.
    Side effects: none.
    """
    from .survey_accuracy import GRID_KEYS

    camb = deepcopy(selected["camb"])
    start = _native_floor(selected["native"], lcdm_floor)
    reference = _native_floor(ladder["reference"]["native"], start)
    finer = _native_floor(ladder["finer"]["native"], reference)
    trials = OrderedDict()
    if selected["native"] != start:
        trials["selected_mcmc"] = deepcopy(selected)

    def add(name, native):
        """Add a floored candidate unless an equal setting is already queued."""
        candidate = _native_floor(native, start)
        duplicate = False
        for item in trials.values():
            if item["native"] == candidate:
                duplicate = True
                break
        if not duplicate:
            trials[name] = {"native": candidate, "camb": deepcopy(camb)}

    add("mcmc_floor", start)
    joint = deepcopy(start)
    for probe in active:
        key = "integration_accuracy_" + probe.lower()
        if key not in start:
            raise ValueError(f"Native postprocessing lacks {key}")
        raised = min(start[key] * 2, reference[key])
        single = deepcopy(start)
        single[key] = raised
        add(key, single)
        joint[key] = raised
    add("joint_integration", joint)
    grids = deepcopy(start)
    for key in GRID_KEYS:
        single = deepcopy(start)
        single[key] = min(2 * start[key], reference[key])
        add(key, single)
        grids[key] = single[key]
    add("joint_grids", grids)
    for name, setting in ladder.items():
        if name in ("ordinary", "reference", "finer"):
            continue
        add(name, setting["native"])
    if reference == finer:
        raise ValueError("Native reference and finer settings are identical")
    trials["native_reference"] = {"native": reference, "camb": deepcopy(camb)}
    trials["native_finer"] = {"native": finer, "camb": deepcopy(camb)}
    return trials


def run_native_post(
    comm,  # optional MPI communicator
    project,  # project directory containing the survey likelihood
    cases,  # label to Case mapping for this run
    out,  # current run's survey_accuracy output directory
    recompute=False,  # force fresh native reference predictions
):
    """Select w0wa native postprocessing from saved 25+25 point records.

    All candidates use the CAMB settings of the saved w0wa MCMC choice. The
    native floor includes the matching LCDM postprocessing choice. Prediction
    distances use the current survey mask and full covariance. The reference
    to finer comparison must pass before a candidate can be selected.

    Arguments:
      comm      = MPI communicator or None for serial execution.
      project   = owning project directory.
      cases     = mapping of run labels to configured Case objects.
      out       = current run's writable survey_accuracy directory.
      recompute = force both native targets to be evaluated again.

    Returns: None; only rank zero writes a native_postprocessing.json for
      each w0wa case.
    Raises: ValueError on stale inputs, unstable targets or no focused pass.
    Side effects: evaluates CAMB-backed predictions and writes run-local JSON.
    """
    from .survey_accuracy import (
        configuration,
        digest,
        distance,
        distribute_with_references,
        save,
    )

    rank = 0 if comm is None else comm.Get_rank()
    for label, case in cases.items():
        if case.lcdm is None:
            continue
        folder = out / label
        saved = json.loads((folder / "results.json").read_text())
        lcdm = json.loads((out / case.lcdm / "results.json").read_text())
        draws = json.loads((folder / "points.json").read_text())
        if len(draws["focused"]) != COUNT or len(draws["broad"]) != COUNT:
            raise ValueError(f"{label} requires 25 focused and 25 broad points")
        points = draws["focused"] + draws["broad"]
        selected = saved["settings"][saved["selected"]]
        lcdm_name = lcdm["postprocessing"]
        lcdm_floor = lcdm["settings"][lcdm_name]["native"]
        trials = native_post_trials(
            selected=selected,
            lcdm_floor=lcdm_floor,
            ladder=saved["settings"],
            active=case.active,
        )
        info = configuration(project=project, case=case)
        fingerprint = digest([saved["inputs"], lcdm["inputs"], points, trials])
        source = native_reference_source(draws=draws)
        rows, identity, precision, reference_checksum = distribute_with_references(
            comm=comm,
            project=project,
            case=case,
            info=info,
            trials=trials,
            points=points,
            folder=folder,
            label=label,
            draws=draws,
            fingerprint=fingerprint,
            survey=saved["survey"],
            recompute=recompute,
            names=("native_reference", "native_finer"),
            archive="native_post_reference.npz",
            result_name="native_postprocessing.json",
            step="w0wa_native_post",
            source=source,
        )
        if rank:
            problem = comm.bcast(None, root=0)
            if problem is not None:
                raise ValueError(problem)
            continue
        try:
            if identity != saved["survey"]:
                raise ValueError(f"{label} survey changed since its accuracy selection")
            target = rows["native_finer"]
            reference = rows["native_reference"]
            stability = []
            for left, right in zip(reference, target, strict=True):
                stability.append(distance(left=left["vector"], right=right["vector"],
                                          precision=precision))
            if max(stability) >= LIMIT:
                raise ValueError(f"{label} native reference is unstable: "
                                 f"largest Delta chi squared {max(stability):.3g}")
            scores = OrderedDict()
            for name, entries in trials.items():
                if name == "native_finer":
                    continue
                scores[name] = []
                for left, right in zip(rows[name], target, strict=True):
                    scores[name].append(distance(left=left["vector"],
                                                 right=right["vector"],
                                                 precision=precision))
            eligible = []
            for name, values in scores.items():
                if name == "selected_mcmc":
                    continue
                if max(values[:COUNT]) < LIMIT:
                    eligible.append(name)
            if not eligible:
                raise ValueError(f"{label} has no native postprocessing focused pass")
            chosen = None
            for name in eligible:
                if max(scores[name][COUNT:]) < LIMIT:
                    chosen = name
                    break
            if chosen is None:
                chosen = min(eligible, key=lambda name: np.median(scores[name][COUNT:]))
            broad_failures = []
            for index, score in enumerate(scores[chosen][COUNT:], start=COUNT):
                if score >= LIMIT:
                    broad_failures.append({"point": index, "distance": score})
            record = {
                "label": label,
                "survey": identity,
                "inputs": fingerprint,
                "reference_source": source,
                "reference_sha256": reference_checksum,
                "camb": selected["camb"],
                "requested_camb_kmax": {
                    name: setting["native"]["kmax_boltzmann"]
                    * setting["native"]["accuracyboost"]
                    for name, setting in trials.items()
                },
                "lcdm_postprocessing_floor": lcdm_floor,
                "settings": trials,
                "selected": chosen,
                "scores": scores,
                "reference_to_finer": stability,
                "broad_failures": broad_failures,
            }
            first = next(iter(trials))
            if "block_layout" in rows[first][0]:
                from .survey_block_scores import breakdown

                record["blocks"] = breakdown(
                    rows=rows,
                    target="native_finer",
                    precision=precision,
                    totals=scores,
                    focused_count=COUNT,
                )
            save(folder / "native_postprocessing.json", record)
            print(f"      {label} native postprocessing {chosen}; "
                  f"{len(broad_failures)} broad points remain above {LIMIT:g}")
        except Exception as error:
            if comm is not None:
                comm.bcast(str(error), root=0)
            raise
        if comm is not None:
            comm.bcast(None, root=0)


def native_reference_source(
    draws,  # current point sample and Fisher source record
):
    """Bind native references to their point source and scan implementation."""
    from .survey_accuracy import digest

    code = sha256(Path(__file__).read_bytes()).hexdigest()
    return digest([draws["source"], code])

def confirm_post(
    comm,  # MPI communicator or None
    project,  # survey root
    cases,  # w0wa examples with a matching fixed-dark-energy calculation
    out,  # run-local accuracy records
):
    """Check the combined CAMB and native choice against the original finer vectors.

    The native scan holds the selected CAMB controls fixed. The final setting
    must also include the CAMB controls of the complete postprocessing test.
    A previously measured combination uses its saved distances.
    """
    from . import survey_accuracy as accuracy

    rank = 0 if comm is None else comm.Get_rank()
    for label, case in cases.items():
        if not case.lcdm:
            continue
        folder = out / label
        result = json.loads((folder / "results.json").read_text())
        native = json.loads((folder / "native_postprocessing.json").read_text())
        parent = json.loads((out / case.lcdm / "results.json").read_text())
        draws = json.loads((folder / "points.json").read_text())
        points = draws["focused"] + draws["broad"]
        chosen = result["settings"][result["postprocessing"]]
        matched = native["settings"][native["selected"]]
        combined = deepcopy(chosen)
        combined["native"] = _native_floor(native=chosen["native"], floor=matched["native"])
        previous = parent["settings"][parent["postprocessing"]]
        for key, value in previous["camb"].items():
            combined["camb"][key] = max(value, combined["camb"][key])
        if native["survey"] != result["survey"]:
            raise ValueError(f"{label} has incompatible survey and grid selections")
        scores = None
        diagnostics = {}
        for name, setting in result["settings"].items():
            if combined == setting and name in result["scores"]:
                scores = result["scores"][name]
                if "blocks" in native:
                    # Its signed terms already live in the complete accuracy record.
                    diagnostics["block_setting_in_distances"] = name
                break
        if scores is None:
            info = accuracy.configuration(project=project, case=case)
            rows, identity, precision = accuracy.distribute(
                comm=comm,
                project=project,
                case=case,
                info=info,
                trials={"combined": combined},
                points=points,
                mode="scores",
            )
            if not rank:
                with np.load(folder / "reference.npz", allow_pickle=False) as saved:
                    if (identity != result["survey"] or str(saved["survey"]) != identity
                            or str(saved["inputs"]) != result["inputs"]):
                        raise ValueError(f"{label} needs a new complete reference")
                    scores = []
                    finer = saved["finer"]
                    for row, target in zip(rows["combined"], finer, strict=True):
                        scores.append(accuracy.distance(
                            left=row["vector"], right=target, precision=precision,
                        ))
                    if "block_layout" in rows["combined"][0]:
                        from .survey_block_scores import breakdown

                        rows["finer"] = [{"vector": vector} for vector in finer]
                        diagnostics["blocks"] = breakdown(
                            rows=rows,
                            target="finer",
                            precision=precision,
                            totals={"combined": scores},
                            focused_count=COUNT,
                        )
        if rank:
            continue
        if max(scores[:COUNT]) >= LIMIT:
            raise ValueError(f"{label} combined postprocessing fails the focused check")
        accuracy.save(folder / "combined_postprocessing.json", {
            "inputs": result["inputs"], "settings": combined, "scores": scores,
            **diagnostics,
        })
        print(f"      {label} combined postprocessing    largest focused Δχ² "
              f"{max(scores[:COUNT]):.3g}    broad {max(scores[COUNT:]):.3g}")
        for index, score in enumerate(scores[COUNT:], 1):
            if score >= LIMIT:
                print(f"      Warning   {label} broad point {index} has Δχ² = {score:.3g}")


def include_post(
    folder,  # saved probe records
    result,  # validated original accuracy record
):
    """Use a separately validated combined setting for reporting, preserving its source."""
    path = folder / "combined_postprocessing.json"
    if path.is_file():
        final = json.loads(path.read_text())
        if final["inputs"] != result["inputs"]:
            raise ValueError(f"{path} belongs to another accuracy run")
        result["settings"]["combined"] = final["settings"]
        result["scores"]["combined"] = final["scores"]
        result["postprocessing"] = "combined"
