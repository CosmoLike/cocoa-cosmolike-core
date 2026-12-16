"""Measure Fourier mean-vector changes as non-Limber coverage grows to 5000.

The same resolved 3x2pt model and saved point bank supply every cap. CAMB is
evaluated once at each point; native projection controls change only after
that evaluation. Scores retain the full survey precision, including signed
cross terms between galaxy clustering and galaxy–shear.
"""

import hashlib
import json
import os
from pathlib import Path
import traceback

import numpy as np
from cobaya.parameterization import Parameterization
from cobaya.prior import Prior
from cobaya.yaml import yaml_dump
from scipy.stats import chi2

from .baseline_yamls import tests_path
from .fourier_caps import CAPS, REFERENCE_CAP
from .nonlimber_bias import native_projection_controls
from .projection_suites import (
    _check_native_threads,
    _interface,
    _masked_vector_fn,
    _native_space,
)


SCAN_CAPS = CAPS + (REFERENCE_CAP,)
SCORE_NAMES = ("full", "gg", "gs", "cross")
DISTANCE_LIMIT = 0.2


def archived_focused_points(
    u,  # project test harness and archived table pin
    example,  # matched 3x2pt example key
    info,  # resolved Cobaya input
    center,  # sampled fiducial coordinates
):
    """Read the archived focused bank with its original byte-level pin.

    These two Roman banks record one 95% joint Fisher region and predate the
    later 13-inner/12-shell table schema. Their published diagnostics pin
    the complete NPZ bytes. This reader checks the stored metric and prior
    while preserving precisely those archived coordinates.
    """
    filename, expected_sha = u.NMODELS_FOCUSED_POINT_TABLES[example]
    table = Path(tests_path(u, filename))
    actual_sha = u.sha256_of(table)
    if actual_sha != expected_sha:
        raise ValueError(f"Changed archived focused input: {table}")
    prior = Prior(Parameterization(info["params"]), info_prior=info.get("prior"))
    with np.load(table, allow_pickle=False) as bank:
        required = {
            "names", "values", "center", "fisher_precision", "mahalanobis2",
            "fixed_names", "fixed_values", "seed", "probability",
            "proposal_indices", "broad_point_sha256",
        }
        if not required.issubset(bank.files):
            raise ValueError(f"{table} lacks archived focused-bank fields.")
        names = bank["names"].tolist()
        values = np.asarray(bank["values"], dtype=np.float64)
        fiducial = np.asarray(bank["center"], dtype=np.float64)
        metric = np.asarray(bank["fisher_precision"], dtype=np.float64)
        row_ids = np.asarray(bank["proposal_indices"], dtype=np.int64)
        if (
            values.shape != (25, len(names))
            or metric.shape != (len(names), len(names))
            or set(names) != set(prior.params) or set(names) != set(center)
        ):
            raise ValueError(f"{table} does not match the sampled 3x2pt coordinates.")
        np.testing.assert_array_equal(fiducial, [center[name] for name in names])
        if not np.isfinite(values).all() or not np.all(np.ptp(values, axis=0) > 0.):
            raise ValueError(f"{table} has invalid or fixed focused coordinates.")
        if not np.all(np.diff(row_ids) > 0.) or int(bank["seed"]) != 137:
            raise ValueError(f"{table} has invalid proposal order or seed.")
        if float(bank["probability"]) != 0.95:
            raise ValueError(f"{table} must describe the saved joint 95% region.")
        if str(bank["broad_point_sha256"]) != u.NMODELS_POINT_TABLES[example][1]:
            raise ValueError(f"{table} names a different broad point bank.")
        for name, value in zip(bank["fixed_names"], bank["fixed_values"], strict=True):
            if float(info["params"][str(name)]["value"]) != float(value):
                raise ValueError(f"{table} fixed coordinate {name} changed.")
        np.linalg.cholesky(metric)
        offsets = values - fiducial
        radii = np.einsum("ni,ij,nj->n", offsets, metric, offsets)
        np.testing.assert_allclose(radii, bank["mahalanobis2"], rtol=1.e-10)
        if not np.all((radii >= 0.) & (radii <= chi2.ppf(.95, len(names)))):
            raise ValueError(f"{table} has a row outside its joint 95% region.")
    points = []
    for row in values:
        point = dict(zip(names, row, strict=True))
        prior_row = np.asarray([point[name] for name in prior.params])
        if not np.isfinite(prior.logps(prior_row)).all():
            raise ValueError(f"{table} has a row outside the resolved joint prior.")
        points.append(point)
    return points, expected_sha


def cap_setting(
    production,  # native (FKEM cap, SVD cap, engine, rank) tuple
    cap,  # upper non-Limber multipole of the candidate
):
    """Vary both active projection caps while leaving the engine and rank fixed."""
    fk_cap, gg_cap, engine, rank = production
    if engine not in (0, 1):
        raise ValueError(f"Non-Limber gg engine {engine} must be FKEM 0 or SVD 1.")
    if engine:
        gg_cap = cap
    return (cap, gg_cap, engine, rank)


def apply_setting(
    ci,  # compiled project interface
    controls,  # native cap, SVD cap, engine, rank tuple
    tolerances,  # raw gg and gs early-exit tolerances
):
    """Set and read back the complete controls of one projection evaluation."""
    fk_cap, gg_cap, engine, rank = controls
    if engine:
        ci.init_lowrank_nonlimber_gg(flag=engine, nrank=rank, lmax=gg_cap)
    ci.init_nonlimber_tolerance(gg_tol=tolerances[0], gs_tol=tolerances[1])
    ci.init_lmax_nonlimber(lmax=fk_cap)
    actual = native_projection_controls(ci)
    if actual != controls:
        raise AssertionError(f"Native controls {actual} differ from {controls}.")
    if (0., 0.) == tolerances:
        np.testing.assert_array_equal(ci.get_nonlimber_tolerance(), [0., 0.])
    return actual


def score_components(
    differences,  # shape (point, candidate, full vector), candidate minus reference
    precision,  # full masked inverse covariance
    sizes,  # shear, galaxy–shear and clustering block lengths
):
    """Return full, gg, gs and signed cross distances on one survey metric."""
    differences = np.asarray(differences, dtype=np.float64)
    precision = np.asarray(precision, dtype=np.float64)
    if differences.ndim != 3 or precision.shape != (differences.shape[2],) * 2:
        raise ValueError(
            "Prediction differences and full precision have incompatible shapes."
        )
    if len(sizes) != 3 or sum(sizes) != differences.shape[2]:
        raise ValueError(f"Probe sizes {sizes} do not partition the masked vector.")
    if not np.isfinite(differences).all() or not np.isfinite(precision).all():
        raise ValueError("Predictions and precision must be finite.")
    shear_stop = sizes[0]
    gs_stop = shear_stop + sizes[1]
    if np.any(differences[:, :, :shear_stop]):
        raise AssertionError("A non-Limber cap changed cosmic shear.")
    gs = differences.copy()
    gs[:, :, gs_stop:] = 0.
    gg = differences.copy()
    gg[:, :, :gs_stop] = 0.
    full_score = np.einsum(
        "pki,ij,pkj->pk", differences, precision, differences, optimize=True
    )
    gg_score = np.einsum("pki,ij,pkj->pk", gg, precision, gg, optimize=True)
    gs_score = np.einsum("pki,ij,pkj->pk", gs, precision, gs, optimize=True)
    cross = 2. * np.einsum("pki,ij,pkj->pk", gs, precision, gg, optimize=True)
    scores = np.stack((full_score, gg_score, gs_score, cross), axis=-1)
    np.testing.assert_allclose(
        scores[:, :, 0],
        scores[:, :, 1] + scores[:, :, 2] + scores[:, :, 3],
        rtol=1.e-10,
        atol=1.e-10,
    )
    if np.min(scores[:, :, :3]) < -1.e-8:
        raise AssertionError("A covariance distance is negative beyond roundoff.")
    return scores


def summarize_scores(
    scores,  # point by setting by score-kind array
    groups,  # point labels: focused, broad or fiducial
):
    """Report each group's median and maximum score for every candidate cap."""
    summary = {}
    for group in ("focused", "broad", "fiducial"):
        selected = np.asarray(groups) == group
        if not np.any(selected):
            continue
        group_scores = scores[selected]
        summary[group] = {
            "count": int(np.sum(selected)),
            "below_limit": np.sum(group_scores[:, :, 0] < DISTANCE_LIMIT, axis=0).tolist(),
            "median": np.median(group_scores, axis=0).tolist(),
            "maximum": np.max(group_scores, axis=0).tolist(),
        }
    return summary


def scan_point(
    model,  # initialized Cobaya model
    point,  # complete saved sampled coordinates
    ci,  # compiled interface
    read_vector,  # masked Fourier vector getter
    production,  # native controls loaded by the likelihood
    raw_tolerances,  # likelihood gg and gs tolerances
    index,  # global point index, used for fixed rotation
    u,  # project test harness
):
    """Evaluate CAMB once, compute every native cap, and restore production."""
    u.evaluate_chi2(model, point)
    initial = np.asarray(read_vector(), dtype=np.float64).ravel().copy()
    vectors = np.empty((1 + len(SCAN_CAPS), len(initial)), dtype=np.float64)
    vectors[0] = initial
    readbacks = [None] * len(SCAN_CAPS)
    rotation = index % len(SCAN_CAPS)
    order = list(range(len(SCAN_CAPS)))
    order = order[rotation:] + order[:rotation]
    try:
        for position in order:
            cap = SCAN_CAPS[position]
            controls = cap_setting(production=production, cap=cap)
            readbacks[position] = apply_setting(
                ci=ci, controls=controls, tolerances=(0., 0.)
            )
            vectors[position + 1] = np.asarray(
                read_vector(), dtype=np.float64
            ).ravel()
        if not np.isfinite(vectors).all():
            raise AssertionError(f"Point {index} has a nonfinite prediction.")
    finally:
        apply_setting(ci=ci, controls=production, tolerances=raw_tolerances)
    restored = np.asarray(read_vector(), dtype=np.float64).ravel()
    np.testing.assert_array_equal(restored, initial)
    return vectors, readbacks


def run(
    u,  # project test harness
    inputs,  # checked 3x2pt model, named points and source hashes
    output_dir,  # run-owned result directory
    mpi=False,  # distribute fixed point indices over MPI ranks
    dry_run=False,  # inspect inputs without constructing a model
):
    """Execute and save the common Fourier cap study for one project."""
    if not mpi and int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1")) > 1:
        raise ValueError("Use --mpi when more than one MPI process is launched.")
    communicator = None
    rank = 0
    size = 1
    if mpi:
        from mpi4py import MPI

        communicator = MPI.COMM_WORLD
        rank = communicator.Get_rank()
        size = communicator.Get_size()
    points = inputs["points"]
    groups = inputs["groups"]
    if len(points) != len(groups) or len(points) < size:
        raise ValueError("Point and group counts must match and cover every MPI rank.")
    if not {"focused", "broad"}.issubset(set(groups)):
        raise ValueError("The Fourier study requires both focused and broad points.")
    if rank == 0:
        print(
            f"{inputs['project']}\t{len(points)} matched points\t"
            f"{len(CAPS)} candidates\treference cap {REFERENCE_CAP}",
            flush=True,
        )
        if not dry_run:
            print(f"Source hashes: {inputs['sources']}")
            print(f"Resolved CAMB: {inputs['info']['theory']['camb']['extra_args']}")
    if dry_run:
        return 0
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError(f"{output_dir} is not a result directory.")
    target = output_dir / "fourier_cap_scan.npz"
    run_folder = os.environ.get("COCOA_TEST_RUN")
    if target.exists() and (
        not run_folder or not target.resolve().is_relative_to(Path(run_folder).resolve())
    ):
        raise FileExistsError(f"{target} exists. Use a fresh output directory.")
    local = {}
    failure = None
    precision = None
    metadata = None
    try:
        with u.make_model(inputs["info"]) as model:
            ci = _interface(u)
            read_vector = _masked_vector_fn(u, ci)
            if _native_space(u, ci) != "fourier":
                raise AssertionError("The loaded survey vector is not Fourier.")
            like = model.likelihood[inputs["likelihood"]]
            production = native_projection_controls(ci)
            expected_engine = inputs["engine"]
            if production[2] != expected_engine:
                raise AssertionError(
                    f"Expected engine {expected_engine}, native engine {production[2]}."
                )
            expected = (
                int(like.lmax_nonlimber),
                int(like.nonlimber_lowrank_lmax),
                int(like.nonlimber_lowrank_gg),
                int(like.nonlimber_lowrank_rank),
            )
            if production != expected:
                raise AssertionError(f"Likelihood {expected}, native {production}.")
            if like.adopt_limber_gg or like.adopt_limber_gs:
                raise AssertionError("The cap study requires non-Limber gg and gs.")
            if set(model.parameterization.sampled_params()) != set(points[0]):
                raise AssertionError("The saved point columns differ from the model.")
            raw_tolerances = (
                float(like.nonlimber_tolerance_gg),
                float(like.nonlimber_tolerance_gs),
            )
            precision = np.asarray(ci.get_inv_cov_masked(), dtype=np.float64)
            sizes = tuple(
                int(value) for value in ci.compute_data_vector_3x2pt_fourier_sizes()
            )
            bands = np.asarray(ci.get_binning_fourier_space(), dtype=np.float64)
            if sizes != inputs["sizes"] or len(bands) != inputs["bands"]:
                raise AssertionError(
                    f"Unexpected Fourier layout: {sizes}, {len(bands)} bands."
                )
            if precision.shape != (sum(sizes), sum(sizes)):
                raise AssertionError(
                    f"Precision shape {precision.shape} disagrees with {sizes}."
                )
            if not np.isfinite(precision).all():
                raise AssertionError("The survey precision has nonfinite entries.")
            threads = int(os.environ["OMP_NUM_THREADS"])
            metadata = {
                "production": production,
                "settings": [cap_setting(production, cap) for cap in SCAN_CAPS],
                "sizes": sizes,
                "bands": bands.tolist(),
                "precision_sha256": hashlib.sha256(precision.tobytes()).hexdigest(),
                "configuration_sha256": hashlib.sha256(
                    json.dumps(inputs["info"], sort_keys=True, default=str).encode()
                ).hexdigest(),
                "raw_tolerances": raw_tolerances,
            }
            for index in range(rank, len(points), size):
                ci.set_omp_threads(n=threads)
                _check_native_threads(ci=ci, expected=threads)
                vectors, readbacks = scan_point(
                    model=model,
                    point=points[index],
                    ci=ci,
                    read_vector=read_vector,
                    production=production,
                    raw_tolerances=raw_tolerances,
                    index=index,
                    u=u,
                )
                if "native_readbacks" not in metadata:
                    metadata["native_readbacks"] = readbacks
                elif metadata["native_readbacks"] != readbacks:
                    raise AssertionError(
                        "Native control readbacks changed across points."
                    )
                if index == rank:
                    unused_results, transfers = (
                        model.theory["camb.transfers"].get_CAMB_transfers()
                    )
                    params = transfers.Params
                    applied = {
                        "AccuracyBoost": float(params.Accuracy.AccuracyBoost),
                        "k_per_logint": int(params.Transfer.k_per_logint),
                        "kmax": float(params.Transfer.kmax),
                        "nnu": float(params.N_eff),
                    }
                    requested = inputs["info"]["theory"]["camb"]["extra_args"]
                    for key in ("AccuracyBoost", "k_per_logint", "nnu"):
                        if not np.isclose(
                            applied[key], requested[key], rtol=0., atol=1.e-8
                        ):
                            raise AssertionError(
                                f"CAMB applied {key}={applied[key]}, "
                                f"requested {requested[key]}."
                            )
                    if applied["kmax"] < requested["kmax"]:
                        raise AssertionError(
                            "CAMB transfer kmax is below the pinned kmax."
                        )
                    metadata["camb_readback"] = applied
                    metadata["omp_threads"] = threads
                local[index] = vectors
                print(f"rank {rank}: point {index + 1}/{len(points)}", flush=True)
    except Exception as error:
        traceback.print_exc()
        failure = f"rank {rank}: {type(error).__name__}: {error}"
    part = (local, failure, metadata)
    gathered = communicator.gather(part, root=0) if communicator else [part]
    status = 0
    error_text = None
    if rank == 0:
        try:
            rows = {}
            for predictions, problem, actual in gathered:
                if problem is not None:
                    raise RuntimeError(problem)
                if actual != metadata:
                    raise AssertionError(
                        "MPI ranks used different model settings or precision."
                    )
                rows.update(predictions)
            if sorted(rows) != list(range(len(points))):
                raise AssertionError("MPI point partition is incomplete or duplicated.")
            vectors = np.asarray([rows[index] for index in range(len(points))])
            reference = vectors[:, -1:, :]
            differences = vectors - reference
            scores = score_components(
                differences=differences,
                precision=precision,
                sizes=metadata["sizes"],
            )
            stability = score_components(
                differences=(vectors[:, -2:-1, :] - reference),
                precision=precision,
                sizes=metadata["sizes"],
            )
            summary = summarize_scores(scores=scores, groups=groups)
            first_cap = None
            for position, cap in enumerate(CAPS, start=1):
                focused = summary["focused"]
                if focused["below_limit"][position] == focused["count"]:
                    first_cap = cap
                    break

            report = {
                "project": inputs["project"],
                "distance_limit": DISTANCE_LIMIT,
                "first_focused_cap": first_cap,
                "caps": list(SCAN_CAPS),
                "candidate_labels": ["production"] + [
                    f"cap_{cap}" for cap in SCAN_CAPS
                ],
                "settings": metadata,
                "sources": inputs["sources"],
                "score_names": SCORE_NAMES,
                "vs_5000": summary,
                "4800_vs_5000": summarize_scores(scores=stability, groups=groups),
                "coverage": (
                    "Both 4800 and 5000 cover the measured band centers. "
                    "The SVD fit grid can change with the cap. This comparison "
                    "checks coverage. Radial and rank convergence require separate tests."
                ),
            }
            output_dir.mkdir(parents=True, exist_ok=True)
            names = list(points[0])
            values = np.asarray([[point[name] for name in names] for point in points])
            pending = output_dir / ".fourier_cap_scan.pending.npz"
            np.savez_compressed(
                pending,
                names=names,
                values=values,
                groups=groups,
                caps=SCAN_CAPS,
                vectors=vectors,
                precision=precision,
                scores=scores,
                score_names=SCORE_NAMES,
                settings=json.dumps(metadata, sort_keys=True),
                sources=json.dumps(inputs["sources"], sort_keys=True),
                configuration=yaml_dump(inputs["info"]),
            )
            pending.replace(target)
            (output_dir / "fourier_cap_scan.json").write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            print("candidate\tfocused max full\tbroad max full", flush=True)
            for position, label in enumerate(report["candidate_labels"]):
                focused_max = report["vs_5000"]["focused"]["maximum"][position][0]
                broad_max = report["vs_5000"]["broad"]["maximum"][position][0]
                print(f"{label}\t{focused_max:.9g}\t{broad_max:.9g}", flush=True)
            focused_last = report["4800_vs_5000"]["focused"]["maximum"][0][0]
            broad_last = report["4800_vs_5000"]["broad"]["maximum"][0][0]
            print(
                f"4800 vs 5000 max full: focused {focused_last:.9g}, "
                f"broad {broad_last:.9g}",
                flush=True,
            )
            label = "none" if first_cap is None else str(first_cap)
            print(f"First focused cap with all Δχ² < {DISTANCE_LIMIT:g}\t{label}")
            print(f"Saved {target}", flush=True)
        except Exception as error:
            traceback.print_exc()
            status = 1
            error_text = f"{type(error).__name__}: {error}"
    if communicator:
        status, error_text = communicator.bcast((status, error_text), root=0)
    if error_text is not None:
        raise RuntimeError(error_text)
    return status
