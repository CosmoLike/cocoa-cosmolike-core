"""Rescore a timed broad-tail diagnosis against finer native quadrature.

Retain saved target vectors and their timings. Measure a high-controls
local-grid reference and an independently finer validation grid at the same
target and timing points. The configurations themselves, the native
baseline included, come from the saved diagnosis.

The finer validation grids (local x2 and, when the first reference does
not stabilize, local x4 of the timed reference factor) serve only as the
finer check, which reads no timing. Their target vectors come from the
project's reference store (shared_test_units.reference_store) when an
entry with the same key exists: the likelihood, the full resolved setting,
the target point and the computation identity. Otherwise they are measured
and written into the store. The timed reference itself is always measured:
its times are the unit of the cost columns of the figure. A stored grid
that has to become the timed reference is measured again with timings.
--recompute-references measures every finer grid again.
"""

import argparse
from contextlib import chdir
from copy import deepcopy
from hashlib import sha256
import json
from math import ceil
import os
from pathlib import Path
import sys

import numpy as np

from .accuracy_diagnostic import (
    TIMING_COUNT,
    _check_rank_errors,
    _check_root_error,
    _local_keys,
    _measure,
    _measure_cases,
    _read_inputs,
    _validate_points,
    diagnostic_computation_identity,
    plot_diagnostic,
)
from .common import require_timing_threads
from .freeze import configure_nmodels_threads
from . import reference_store


LOCAL = ("integration_accuracy_ss", "integration_accuracy_gs", "integration_accuracy_gg")


def _digest(path):
    """Fingerprint a file's bytes with SHA-256, for the saved receipts."""
    return sha256(path.read_bytes()).hexdigest()


def _measurement_cache_key(
    key,  # numerical configuration name
    target_only,  # whether the target was measured without changing-point costs
):
    """Give target-only and timed measurements separate cache identities."""
    if target_only:
        return f"{key}_target_only"
    return key


def _has_reference_timings(
    reference,  # target vector, controls, wall times and native times
):
    """Check whether a reference has the full changing-point timing sequence."""
    wall = reference[2]
    native = reference[3]
    return (wall is not None and native is not None and
            len(wall) == TIMING_COUNT and len(native) == TIMING_COUNT)


def _result(
    vector,  # target theory vector from one measured configuration
    metric,  # masked survey precision matrix
    reference,  # target vector from the chosen high-controls reference
    readback,  # actual numerical controls adopted by the model
    elapsed,  # enclosing CAMB plus CosmoLike wall times, one per timing point
    survey,  # CosmoLike component times from the same evaluations
):
    """Score one target and retain its exclusive timing pairs."""
    residual = vector - reference
    distance = float(residual @ metric @ residual)
    if not np.isfinite(distance) or distance < 0:
        raise ValueError(f"Invalid prediction distance {distance}")
    wall = np.asarray(elapsed, dtype=float)
    native = np.asarray(survey, dtype=float)
    count = (TIMING_COUNT,)
    if wall.shape != count or native.shape != count or not np.all(wall > native):
        raise ValueError("The enclosing wall times must exceed native component times")
    return {
        "delta_chi2": distance,
        "actual_controls": readback,
        "wall_seconds": wall.tolist(),
        "likelihood_seconds": native.tolist(),
        "mean_wall_seconds": float(wall.mean()),
        "mean_likelihood_seconds": float(native.mean()),
    }


def measure_accuracy_only(
    u,  # project interface that owns the point bank and model builder
    args,  # parsed seed, local factor, optional custom inputs and output path
):
    """Save one high-controls target vector, at any thread count, without timings."""
    factor = args.reference_only_local
    if not np.isfinite(factor) or factor < 4:
        raise ValueError("Accuracy-only local factor must be finite and at least 4")
    info, like, target, _, cases, label, hashes, _, _ = _read_inputs(
        u=u, args=args,
    )
    local_keys = _local_keys(u=u)
    high = deepcopy(cases["reference"])
    if int(high["likelihood"]["integration_accuracy"]) < 7:
        raise ValueError("Accuracy-only reference requires native level at least 7")
    high["likelihood"].update({key: float(factor) for key in local_keys})
    print(json.dumps({
        "point": label,
        "input_sha256": hashes,
        "high_controls": high,
        "omp_threads": int(u._cct.REQUIRED_OMP_THREADS),
        "blas_threads": 1,
    }, indent=2), flush=True)
    if args.dry_run:
        return
    configure_nmodels_threads(u=u)
    threads = int(u._cct.REQUIRED_OMP_THREADS)
    if threads == 1 and os.environ.get("COCOA_ACCURACY_ONLY_SINGLE_THREAD") != "1":
        raise ValueError("Single-thread reference mode was not enabled before project import")
    trial = deepcopy(info)
    trial["likelihood"][like].update(high["likelihood"])
    trial["theory"]["camb"]["extra_args"].update(high["camb"])
    with chdir(os.environ["ROOTDIR"]):
        vector, metric, readback, elapsed, survey = _measure(
            u=u, info=trial, like_name=like, target=target, timing=[],
            precision=None, threads=threads,
        )
    if elapsed or survey or not np.isfinite(vector).all() or not np.isfinite(metric).all():
        raise ValueError("Accuracy-only reference has invalid vector or timing output")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / "reference.npz", vector=vector, precision=metric)
    (out / "reference.json").write_text(json.dumps({
        "point_label": label,
        "target": target,
        "likelihood": like,
        "input_sha256": hashes,
        "computation_identity": diagnostic_computation_identity(u=u),
        "high_controls": high,
        "actual_controls": readback,
        "omp_threads": threads,
        "blas_threads": 1,
        "local_factor": factor,
        "timings_measured": False,
    }, indent=2) + "\n")
    print(f"Saved accuracy-only local×{factor:g} reference in {out}", flush=True)


def refine(
    u,  # project interface that builds the native survey model
    args,  # parsed CLI inputs, including --seed and --refine-from
):
    """Verify and rescore a saved diagnosis; resume verified reference measurements."""
    local_keys = _local_keys(u=u)
    mpi_comm = args.mpi_comm
    root = mpi_comm is None or 0 == mpi_comm.Get_rank()
    old_dir = args.refine_from.resolve()
    out = args.output.resolve()
    if old_dir == out or old_dir in out.parents:
        raise ValueError("The refined output must be separate from the original diagnosis")
    old_path = old_dir / "diagnostic.json"
    vectors_path = old_dir / "vectors.npz"
    old = json.loads(old_path.read_text())
    if old["limit"] != float(u.CHI2_TOLERANCE):
        raise ValueError("Saved tolerance differs from the current project tolerance")
    with np.load(vectors_path, allow_pickle=False) as saved:
        names = saved["names"].tolist()
        vectors = {name: value.copy() for name, value in zip(names, saved["vectors"], strict=True)}
        metric = saved["precision"].copy()
    if names != list(old["results"]) or names != list(old["case_overrides"]):
        raise ValueError("Saved vector, result, and case orders differ")
    input_args = argparse.Namespace(
        config=args.config,
        point=args.point,
        timing_points=args.timing_points,
        seed=args.seed,
        reference_overrides=args.reference_overrides,
        native_selection=args.native_selection,
    )
    info, like, target, _, cases, label, _, saved_score, native_choice = _read_inputs(
        u=u, args=input_args,
    )
    # The refinement computes from the record itself: its target, its
    # timing points, its cases and its tolerance (checked above). The
    # input-file digests (old["input_sha256"]) are receipts: a yaml
    # comment or a redrawn point table changes them without changing
    # what is measured here. The computation identity gates the code.
    identity = diagnostic_computation_identity(u=u)
    if old.get("computation_identity") != identity:
        raise ValueError(
            "The saved diagnosis has another computation identity (CosmoLike, "
            "Cobaya, CAMB, likelihood or data sources), or none; rerun the diagnosis.",
        )
    if (target != old["target"] or cases != old["case_overrides"] or
            label != old["point_label"] or like != old["likelihood"] or
            native_choice != old.get("native_scan_choice")):
        raise ValueError(
            "Saved diagnostic target, cases, native selection or likelihood "
            "differ from today's",
        )
    timing = old["timing_points"]
    _validate_points(info=info, like=like, target=target, timing=timing)
    if saved_score != old["archived_ordinary_distance"]:
        raise ValueError("Archived ordinary score changed")
    native_table = args.native_selection.resolve()
    normal_likelihood = info["likelihood"][like]
    high = deepcopy(cases["reference"])
    if abs(int(high["likelihood"]["integration_accuracy"])) < 7:
        raise ValueError("Refined cost reference requires |native integration level| ≥ 7")
    base_local = max(
        float(high["likelihood"].get(key, normal_likelihood[key])) for key in local_keys
    )
    first_factor = max(4.0, 2.0 * base_local)
    configured_anchor = getattr(u, "ACCURACY_DIAGNOSTIC_ANCHOR_LOCAL_FACTOR", None)
    if configured_anchor is not None:
        if (isinstance(configured_anchor, bool) or
                not isinstance(configured_anchor, (int, float)) or
                not np.isfinite(configured_anchor) or configured_anchor < max(4.0, base_local)):
            raise ValueError(
                "ACCURACY_DIAGNOSTIC_ANCHOR_LOCAL_FACTOR must be finite and "
                "at least 4 and every ordinary local factor"
            )
        first_factor = float(configured_anchor)
    def high_local(
        factor,  # common local multiplier for every active native integration rule
    ):
        """Copy the high controls with every local accuracy key at factor."""
        change = deepcopy(high)
        change["likelihood"].update({key: float(factor) for key in local_keys})
        return change
    configured_finer = getattr(u, "ACCURACY_DIAGNOSTIC_FINER_LOCAL_FACTOR", None)
    if configured_finer is not None:
        if (isinstance(configured_finer, bool) or
                not isinstance(configured_finer, (int, float)) or
                not np.isfinite(configured_finer) or
                not first_factor < configured_finer <= 2.0 * first_factor):
            raise ValueError(
                "ACCURACY_DIAGNOSTIC_FINER_LOCAL_FACTOR must exceed the timed "
                "reference factor by at most 2×"
            )
        configured_finer = float(configured_finer)
    external_finer = args.accuracy_only_finer is not None
    def read_accuracy_only(
        directory,  # directory containing target-only vector and provenance
        expected_factor,  # local multiplier required by this refinement stage
    ):
        """Load an externally computed target-only reference vector.

        The saved provenance must name this same diagnosis: the
        computation identity, target, likelihood, point, controls and
        local factor are compared, and a timed record is refused (a
        target-only vector must come from an untimed run). The vector
        must be finite and match the candidate shape.

        Returns:
          a measurement tuple (vector, actual controls, no timings), the
          file-digest receipt, and the saved metadata dictionary.
        """
        metadata = directory.resolve() / "reference.json"
        arrays = directory.resolve() / "reference.npz"
        saved = json.loads(metadata.read_text())
        # saved["input_sha256"] is a receipt; the computation identity
        # and the target, controls and factor are compared
        if (saved.get("computation_identity") != identity or saved["target"] != target or
                saved["likelihood"] != like or saved["point_label"] != label or
                saved["high_controls"] != high_local(expected_factor) or
                saved["local_factor"] != expected_factor or
                saved["blas_threads"] != 1 or
                saved["timings_measured"]):
            raise ValueError(f"Accuracy-only reference differs from the saved diagnosis: {directory}")
        with np.load(arrays, allow_pickle=False) as z:
            vector = z["vector"].copy()
            np.testing.assert_array_equal(z["precision"], metric)
        if vector.shape != next(iter(vectors.values())).shape or not np.isfinite(vector).all():
            raise ValueError(f"Invalid accuracy-only reference vector: {directory}")
        source = {"metadata_sha256": _digest(metadata), "vector_sha256": _digest(arrays)}
        return (vector, saved["actual_controls"], None, None), source, saved
    if external_finer:
        finer_metadata = json.loads((args.accuracy_only_finer.resolve() / "reference.json").read_text())
        second_factor = float(finer_metadata["local_factor"])
        if configured_finer is not None and second_factor != configured_finer:
            raise ValueError("Accuracy-only finer factor differs from the configured finer factor")
        if not first_factor < second_factor <= 2.0 * first_factor:
            raise ValueError("Accuracy-only finer factor must exceed the timed reference by at most 2×")
        anchor, anchor_hashes, anchor_metadata = read_accuracy_only(
            args.accuracy_only_anchor, first_factor,
        )
        external_second, finer_hashes, finer_metadata = read_accuracy_only(
            args.accuracy_only_finer, second_factor,
        )
        # accuracy only: the two grids may use different thread counts
        accuracy_only_threads = finer_metadata["omp_threads"]
    else:
        second_factor = 2.0 * first_factor
        if configured_finer is not None:
            second_factor = configured_finer
    unverified = args.unverified_reference
    third_factor = 2.0 * second_factor
    # the finer grids come from the reference store when it holds them;
    # an accuracy-only finer reference or an unverified run uses none
    use_store = not unverified and not external_finer
    baseline_name = native_choice["case_name"]
    if root:
        print(json.dumps({
            "point": label,
            "native_scan_choice": native_choice,
            "reference_start": high_local(first_factor),
            "reference_stability_check": None if unverified else high_local(second_factor),
            "accuracy_only_finer": external_finer,
            "unverified_reference": unverified,
        }, indent=2), flush=True)
    if args.dry_run:
        return

    cache_dir = out / "measurements"
    error = None
    if root:
        try:
            out.mkdir(parents=True, exist_ok=True)
            cache_dir.mkdir(exist_ok=True)
            (out / "complete.rc").unlink(missing_ok=True)
        except Exception as exc:
            error = f"Cannot prepare refinement output {out}: {type(exc).__name__}: {exc}"
    _check_root_error(mpi_comm=mpi_comm, error=error)
    error = None
    try:
        # a cached measurement is reused only for the same computation,
        # original record, vectors and native selection
        fingerprint = {
            "computation_identity": identity,
            "original_record_sha256": _digest(old_path),
            "original_vectors_sha256": _digest(vectors_path),
            "native_selection_sha256": _digest(native_table),
        }
        configure_nmodels_threads(u=u)
        # the refinement times the reference, so it runs at the timing
        # count, the count of the timed diagnosis it extends
        threads = int(u._cct.REQUIRED_OMP_THREADS)
        require_timing_threads(threads=threads)
        if old["omp_threads"] != threads or old["blas_threads"] != 1:
            raise ValueError(
                f"The diagnosis was timed with {old['omp_threads']} OpenMP and "
                f"{old['blas_threads']} BLAS threads, this run uses {threads} and 1: "
                "timings of different thread counts do not mix; repeat the diagnosis")
    except Exception as exc:
        error = f"Cannot configure refinement threads: {type(exc).__name__}: {exc}"
    _check_rank_errors(mpi_comm=mpi_comm, error=error)

    available = {}
    store = None
    error = None
    if root and use_store:
        try:
            store = reference_store.open_store(
                tests_dir=u.TESTS_DIR,
                producer=os.path.abspath(sys.argv[0]),
                recompute=args.recompute_references,
            )
        except Exception as exc:
            error = f"Cannot open the reference store: {type(exc).__name__}: {exc}"
    _check_root_error(mpi_comm=mpi_comm, error=error)
    # stored grids computed with other sources, by key digest (rank 0). A
    # finer grid has one row, so its row check is the measurement itself:
    # the grid is measured, and store_finer compares it with the stored row
    pending_checks = {}

    def lookup_finer(
        factor,  # common local multiplier of the finer grid
    ):
        """Look up the target vector of a finer grid on rank 0; share the answer.

        Returns:
          (key, entry): the store key and the stored entry, or (key, None)
          when the grid is measured in this run (also when its row check
          is pending); (None, None) on the other ranks' key and when no
          store is used.
        """
        key = None
        entry = None
        error = None
        if root and store is not None:
            try:
                trial = deepcopy(info)
                change = high_local(factor)
                trial["likelihood"][like].update(change["likelihood"])
                trial["theory"]["camb"]["extra_args"].update(change["camb"])
                key = reference_store.reference_key(
                    context=store,
                    name=f"accuracy_diagnostic/{like}/reference_local{factor:g}",
                    setting={
                        "likelihood": trial["likelihood"][like],
                        "camb": trial["theory"]["camb"]["extra_args"],
                    },
                    points=[target],
                    physics_sha256=reference_store.physics_digest(
                        info=info,
                        cocoa_root=store["cocoa_root"],
                    ),
                )
                entry = reference_store.lookup(
                    context=store,
                    key=key,
                    check=True,
                )
                print(f"Finer grid local×{factor:g}: reference store: {key['reason']}",
                      flush=True)
                if entry is not None and entry["check_pending"]:
                    pending_checks[key["key_sha256"]] = entry
                    entry = None
                if entry is not None:
                    reference_store.check_entry(
                        entry=entry,
                        precision=metric,
                        mask=reference_store.mask_from_precision(precision=metric),
                        count=1,
                    )
            except Exception as exc:
                error = f"Reference store lookup failed: {type(exc).__name__}: {exc}"
        _check_root_error(mpi_comm=mpi_comm, error=error)
        if mpi_comm is not None:
            entry = mpi_comm.bcast(entry, root=0)
        return key, entry

    def store_finer(
        key,  # lookup_finer key of the grid
        result,  # (vector, readback, wall, native) of the measured grid
    ):
        """Write a measured finer grid into the reference store (rank 0).

        A grid whose stored entry waited for its row check is compared
        with that entry first; when they agree the check is recorded and
        the stored entry stays.
        """
        if root and store is not None:
            entry = pending_checks.pop(key["key_sha256"], None)
            if entry is not None:

                def measured_row(
                    row,  # the only row of a finer grid, 0
                ):
                    """Return the measured target vector (n_data,)."""
                    return np.asarray(result[0], dtype=float)

                passed = reference_store.check_stored_row(
                    context=store,
                    key=key,
                    entry=entry,
                    precision=metric,
                    evaluate_row=measured_row,
                )
                print(f"Finer grid {key['name']}: reference store: {key['reason']}",
                      flush=True)
                if passed:
                    return
            reference_store.save(
                context=store,
                key=key,
                vectors=np.asarray(result[0], dtype=float)[None, :],
                precision=metric,
                mask=reference_store.mask_from_precision(precision=metric),
            )

    def measure_many(requested, target_only_keys=()):
        """Broadcast cache status, measure missing cases, and share verified results."""
        pending = None
        pending_target_only = set()
        complete = {}
        error = None
        if root:
            try:
                pending = {}
                for key, changes in requested.items():
                    target_only = key in target_only_keys
                    cache_key = _measurement_cache_key(
                        key=key, target_only=target_only,
                    )
                    data = cache_dir / f"{cache_key}.npz"
                    meta = cache_dir / f"{cache_key}.json"
                    if data.exists() or meta.exists():
                        if not (data.is_file() and meta.is_file()):
                            raise ValueError(f"Incomplete cached measurement {cache_key}")
                        saved_meta = json.loads(meta.read_text())
                        if (saved_meta["fingerprint"] != fingerprint or
                                saved_meta["changes"] != changes or
                                saved_meta.get("timings_measured", True) == target_only):
                            raise ValueError(
                                f"Cached measurement {cache_key} has different inputs"
                            )
                        expected_count = 0 if target_only else len(timing)
                        if (len(saved_meta["wall"]) != expected_count or
                                len(saved_meta["native"]) != expected_count):
                            raise ValueError(
                                f"Cached measurement {cache_key} has incomplete timing"
                            )
                        with np.load(data, allow_pickle=False) as saved:
                            vector = saved["vector"].copy()
                        complete[cache_key] = (
                            vector,
                            saved_meta["readback"],
                            saved_meta["wall"],
                            saved_meta["native"],
                        )
                    else:
                        pending[cache_key] = changes
                        if target_only:
                            pending_target_only.add(cache_key)
            except Exception as exc:
                error = f"Cannot read refinement cache: {type(exc).__name__}: {exc}"
        _check_root_error(mpi_comm=mpi_comm, error=error)
        if mpi_comm is not None:
            pending = mpi_comm.bcast(pending, root=0)
            pending_target_only = mpi_comm.bcast(pending_target_only, root=0)
        if pending:
            measured, actual_metric = _measure_cases(
                u=u,
                info=info,
                like=like,
                target=target,
                timing=timing,
                cases=pending,
                threads=threads,
                precision=metric,
                mpi_comm=mpi_comm,
                target_only_cases=pending_target_only,
            )
            error = None
            if root:
                try:
                    np.testing.assert_array_equal(actual_metric, metric)
                    for key, result in measured.items():
                        vector, readback, wall, native_time = result
                        data = cache_dir / f"{key}.npz"
                        meta = cache_dir / f"{key}.json"
                        temporary = data.with_suffix(".npz.tmp")
                        with temporary.open("wb") as stream:
                            np.savez_compressed(stream, vector=vector)
                        temporary.replace(data)
                        temporary = meta.with_suffix(".json.tmp")
                        temporary.write_text(json.dumps({
                            "fingerprint": fingerprint,
                            "changes": pending[key],
                            "readback": readback,
                            "wall": wall,
                            "native": native_time,
                            "timings_measured": key not in pending_target_only,
                            "mpi_ranks": 1 if mpi_comm is None else mpi_comm.Get_size(),
                        }, indent=2) + "\n")
                        temporary.replace(meta)
                        complete[key] = result
                except Exception as exc:
                    error = f"Cannot save refinement cache: {type(exc).__name__}: {exc}"
            _check_root_error(mpi_comm=mpi_comm, error=error)
        if mpi_comm is not None:
            complete = mpi_comm.bcast(complete, root=0)
        available.update(complete)

    def measure(
        key,  # cache name for this exact numerical configuration
        changes,  # numerical overrides applied to the ordinary model
        target_only=False,  # return only the stability vector, without costs
    ):
        """Return a verified cached result or collectively measure the missing case."""
        cache_key = _measurement_cache_key(key=key, target_only=target_only)
        if cache_key not in available:
            requested_target_only = (key,) if target_only else ()
            measure_many({key: changes}, target_only_keys=requested_target_only)
        return available[cache_key]

    second_key = None
    second_entry = None
    if use_store:
        second_key, second_entry = lookup_finer(second_factor)
    independent = {f"reference_local{first_factor:g}": high_local(first_factor)}
    independent_target_only = ()
    if use_store and second_entry is None:
        independent[f"reference_local{second_factor:g}"] = high_local(second_factor)
        if getattr(u, "PAIRED_COST_DIAGNOSTIC", False):
            independent_target_only = (f"reference_local{second_factor:g}",)
    measure_many(independent, target_only_keys=independent_target_only)

    first_reference = measure(
        f"reference_local{first_factor:g}", high_local(first_factor)
    )
    if unverified:
        second_reference = None
    elif external_finer:
        second_reference = external_second
    elif second_entry is not None:
        # a stored finer grid: its vector, without readback or timings
        second_reference = (second_entry["vectors"][0], None, None, None)
    else:
        second_reference = measure(
            f"reference_local{second_factor:g}",
            high_local(second_factor),
            target_only=bool(independent_target_only),
        )
        store_finer(key=second_key, result=second_reference)
    def distance(
        a,  # first masked target theory vector
        b,  # second masked target theory vector in the same data convention
    ):
        """Score the prediction distance residual^T C^-1 residual.

        A nonfinite or negative value means a broken vector or metric
        and stops the diagnosis.
        """
        residual = a - b
        value = float(residual @ metric @ residual)
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"Invalid reference or candidate distance {value}")
        return value
    first_drift = None if unverified else distance(first_reference[0], second_reference[0])
    cross_thread_drift = None
    if external_finer:
        cross_thread_drift = distance(first_reference[0], anchor[0])
        if cross_thread_drift >= 1e-8:
            raise RuntimeError(
                f"Two- versus four-thread local×{first_factor:g} vectors differ: "
                f"Δχ²={cross_thread_drift:g}"
            )
    if unverified:
        factor = first_factor
        reference = first_reference
        finer = None
        drift = None
    elif first_drift < old["limit"]:
        factor = first_factor
        reference = first_reference
        finer = second_reference
        drift = first_drift
    else:
        if external_finer:
            raise RuntimeError(
                f"Accuracy-only local×{first_factor:g}→×{second_factor:g} "
                f"reference drift {first_drift:g} exceeds {old['limit']:g}"
            )
        third_key, third_entry = lookup_finer(third_factor)
        if third_entry is not None:
            third_reference = (third_entry["vectors"][0], None, None, None)
        else:
            third_reference = measure(
                f"reference_local{third_factor:g}",
                high_local(third_factor),
                target_only=getattr(u, "PAIRED_COST_DIAGNOSTIC", False),
            )
            store_finer(key=third_key, result=third_reference)
        second_drift = distance(second_reference[0], third_reference[0])
        if second_drift >= old["limit"]:
            raise RuntimeError(
                "Broad-tail reference did not stabilize: "
                f"local {first_factor:g}→{second_factor:g} {first_drift:g}, "
                f"{second_factor:g}→{third_factor:g} {second_drift:g}"
            )
        factor = second_factor
        if not _has_reference_timings(reference=second_reference):
            # a stored grid becomes the timed reference: its times are the
            # unit of the cost columns, so it is measured with timings
            second_reference = measure(
                f"reference_local{second_factor:g}", high_local(second_factor)
            )
        reference = second_reference
        finer = third_reference
        drift = second_drift
    finer_factor = None
    if not unverified:
        finer_factor = second_factor
        if factor != first_factor:
            finer_factor = third_factor
    if root and unverified:
        print(f"Reference local×{factor:g}; independent finer-grid convergence unverified", flush=True)
    elif root:
        if external_finer:
            method = f"accuracy-only at {accuracy_only_threads} OMP"
        elif _has_reference_timings(reference=finer):
            method = f"timed at {threads} OMP"
        else:
            method = f"target-only at {threads} OMP"
        print(
            f"Reference local×{factor:g} stability Δχ²={drift:.6g}; "
            f"finer local×{finer_factor:g} {method}",
            flush=True,
        )

    if not root:
        return

    # Every saved configuration is rescored against the refined reference;
    # the saved local ×1 reference survives only as its distance
    # (reference_refinement.previous_local1_to_local4_delta_chi2).
    new_cases = {}
    new_vectors = {}
    old_results = old["results"]
    new_results = {}
    for name in names:
        if name == "reference":
            continue
        new_cases[name] = cases[name]
        new_vectors[name] = vectors[name]
        old_measurement = old_results[name]
        new_results[name] = _result(
            vectors[name], metric, reference[0],
            old_measurement["actual_controls"],
            old_measurement["wall_seconds"], old_measurement["likelihood_seconds"],
        )
    new_cases["reference"] = high_local(factor)
    new_vectors["reference"] = reference[0]
    new_results["reference"] = _result(
        reference[0], metric, reference[0], *reference[1:],
    )
    if finer is not None:
        for name, vector in new_vectors.items():
            new_results[name]["delta_chi2_finer"] = distance(vector, finer[0])
    record = deepcopy(old)
    record["refinement_mpi_ranks"] = 1 if mpi_comm is None else mpi_comm.Get_size()
    record["case_overrides"] = new_cases
    record["results"] = new_results
    record["archived_ordinary_distance_original_reference"] = record.pop("archived_ordinary_distance")
    record["reference_status"] = "unverified" if unverified else "validated"
    if unverified:
        record["reference_note"] = (
            f"high controls, level {high['likelihood']['integration_accuracy']:g}, "
            f"local ×{factor:g} (provisional)"
        )
    else:
        method = f"accuracy-only at {accuracy_only_threads} OMP" if external_finer else "check"
        record["reference_note"] = (
            f"high controls, level {high['likelihood']['integration_accuracy']:g}, "
            f"local ×{factor:g}; finer local ×{finer_factor:g} {method}"
        )
    record["reference_refinement"] = {
        "first_local_factor": first_factor,
        "second_local_factor": None if unverified else second_factor,
        "local_factor": factor,
        "finer_local_factor": finer_factor,
        "delta_chi2": drift,
        "first_to_second_delta_chi2": first_drift,
        "finer_readback": None if unverified else finer[1],
        "node_count_per_rule": ceil(8192 * factor),
        "finer_node_count_per_rule": None if unverified else ceil(8192 * finer_factor),
        "finer_omp_threads": None if unverified else accuracy_only_threads if external_finer else threads,
        "finer_timing_measured": not unverified and _has_reference_timings(
            reference=finer,
        ),
        "cross_thread_anchor_delta_chi2": cross_thread_drift,
        "previous_local1_to_local4_delta_chi2": distance(vectors["reference"], reference[0]),
        "converged": not unverified,
    }
    if external_finer:
        record["reference_refinement"]["accuracy_only_sha256"] = {
            "anchor": anchor_hashes,
            "finer": finer_hashes,
        }
    record["reprocessing_sha256"] = fingerprint
    # every reference-store entry of the finer grids, reused or written
    record["reference_store"] = [] if store is None else store["used"]
    if unverified:
        passed = []
        record["discordant_reference_verdicts"] = None
        record["provisional_below_threshold"] = [
            name for name, result in new_results.items()
            if name != "reference" and result["delta_chi2"] < record["limit"]
        ]
    else:
        passed = [name for name, result in new_results.items()
                  if name != "reference" and result["delta_chi2"] < record["limit"]
                  and result["delta_chi2_finer"] < record["limit"]]
        record["discordant_reference_verdicts"] = [
            name for name, result in new_results.items() if name != "reference" and
            ((result["delta_chi2"] < record["limit"]) !=
             (result["delta_chi2_finer"] < record["limit"]))
        ]
    record["qualified_by_wall_time"] = sorted(
        passed, key=lambda name: new_results[name]["mean_wall_seconds"]
    )
    record["qualified_by_likelihood_time"] = sorted(
        passed, key=lambda name: new_results[name]["mean_likelihood_seconds"]
    )
    temporary_vectors = out / "vectors.partial.npz"
    np.savez_compressed(
        temporary_vectors, names=list(new_cases),
        vectors=np.vstack([new_vectors[name] for name in new_cases]),
        precision=metric,
    )
    temporary_vectors.replace(out / "vectors.npz")
    if finer is not None:
        temporary_stability = out / "reference_stability.partial.npz"
        np.savez_compressed(temporary_stability, finer_vector=finer[0])
        temporary_stability.replace(out / "reference_stability.npz")
    temporary_record = out / "diagnostic.partial.json"
    temporary_record.write_text(json.dumps(record, indent=2) + "\n")
    temporary_record.replace(out / "diagnostic.json")
    plot_diagnostic(out)
    (out / "complete.rc").write_text("0\n")
    if unverified:
        print(
            f"Finished provisional local×{factor:g} reference; "
            f"baseline {baseline_name}, "
            f"distance={new_results[baseline_name]['delta_chi2']:.6g}; "
            "no independent finer-grid pass verdict",
            flush=True,
        )
    else:
        print(f"Finished reference local×{factor:g}, drift={drift:.6g}, "
              f"baseline {baseline_name}, "
              f"distances=({new_results[baseline_name]['delta_chi2']:.6g}, "
              f"{new_results[baseline_name]['delta_chi2_finer']:.6g}), "
              f"discordant={record['discordant_reference_verdicts']}", flush=True)
