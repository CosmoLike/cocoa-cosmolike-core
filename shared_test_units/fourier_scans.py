r"""Measure Fourier non-Limber cap effects on vectors and covariance.

How to read this module
-----------------------
Read cap_setting and scan_point before run: they raise the projection cap
at fixed model points and retain the full survey precision. score_components
splits the resulting Delta chi^2 into galaxy clustering, galaxy-shear and
signed cross terms; run checks the model settings, distributes points over
MPI ranks and writes the vector scan against the cap-5000 reference.
The second section begins at _caps and run_scan. It tests a separate
covariance metric and keeps its own source checks, derivatives and report.

The cap is the largest angular multipole receiving non-Limber treatment;
changing it tests the projection approximation without changing the
cosmology. Delta chi^2 = d^T C^-1 d weights a vector difference by the
full inverse survey covariance, including cross-observable correlations.
The project test harness supplies the model-building and prediction helpers.
A readback is a control value reported by the running native model, checked
against the requested YAML setting. A digest is a SHA-256 fingerprint of
saved inputs used to detect a changed configuration or source file.
The 4800-versus-5000 comparison checks the high-cap reference itself.
The covariance scan uses a different acceptance condition and does not
inherit a mean-vector verdict merely because the cap sequence matches.

From Cocoa/ with its test environment active, study Fourier checks with:
  S=external_modules/code/cosmolike_core/shared_test_units
  python -B "$S/worker_process.py" -m pytest -o addopts= \
    -p no:cacheprovider -q -k fourier \
    "$S/tests/test_covariance_and_fourier.py"
"""

import hashlib
import json
import os
from pathlib import Path
import traceback
from hashlib import sha256

import numpy as np
from cobaya.parameterization import Parameterization
from cobaya.prior import Prior
from cobaya.yaml import yaml_dump
from scipy.stats import chi2
from cosmolike_notebook_utils.covariance.kernels import footprint_area, limber_spectra, noise_powers

from .baseline_yamls import tests_path
from .nonlimber_bias import native_projection_controls
from .projection_suites import (
    _check_native_threads,
    _interface,
    _masked_vector_fn,
    _native_space,
)
from . import covariance_fom_and_checks as covariance_checks


# Multipoles for the two independent Fourier projection checks.

CAPS = tuple(range(800, 5000, 400))
REFERENCE_CAP = 5000


# Measure Fourier mean-vector changes as non-Limber coverage grows to 5000.
#
# The same resolved 3x2pt model and saved point bank supply every cap. CAMB is
# evaluated once at each point; native projection controls change only after
# that evaluation. Scores retain the full survey precision, including signed
# cross terms between galaxy clustering and galaxy-shear.

SCAN_CAPS = CAPS + (REFERENCE_CAP,)
SCORE_NAMES = ("full", "gg", "gs", "cross")
DISTANCE_LIMIT = 0.2


def _replay_focused_archive(
    bank,  # saved joint 95% draws and proposal indices
    prior,  # resolved Cobaya prior, including joint cuts
    center,  # parameter name to fiducial value
    amplitude_limit,  # optional upper bound on relative clustering amplitude
):
    """Reproduce the accepted proposals of a single-region Fisher draw.

    Each stored index counts all attempts, including rejected ones. Verify
    both the accepted indices and the coordinates. Different BLAS builds
    can round the triangular solve differently, so the caller always uses
    the published coordinates to evaluate the model.
    """
    from scipy.linalg import solve_triangular
    from .common import FOCUSED_REPLAY_RTOL, largest_amplitude_ratio

    names = bank["names"].tolist()
    order = [names.index(name) for name in prior.params]
    values = bank["values"]
    accepted = bank["proposal_indices"]
    rng = np.random.default_rng(int(bank["seed"]))
    origin = bank["center"]
    precision = bank["fisher_precision"]
    cutoff = chi2.ppf(float(bank["probability"]), len(names))

    # If F = L L^T, the offsets solving L^T dx = z for standard Gaussian z
    # have covariance F-^1. Draw all cosmology and nuisance parameters jointly.
    lower = np.linalg.cholesky(precision)
    # A near-zero coordinate can have a large relative error even when its
    # replay differs by much less than its marginal Fisher uncertainty.
    # Scale the same replay tolerance by that uncertainty, derived from the
    # saved metric rather than from a coordinate-independent absolute floor.
    fisher_sigma = np.linalg.norm(
        solve_triangular(lower.T, np.eye(len(names)), lower=False), axis=1
    )
    count = 0
    for index in range(int(accepted[-1]) + 1):
        normal = rng.standard_normal(len(names))
        offset = solve_triangular(lower.T, normal, lower=False)
        row = origin + offset
        if offset @ precision @ offset > cutoff:
            continue
        if not np.isfinite(prior.logps(x=row[order])).all():
            continue
        if amplitude_limit is not None:
            point = dict(zip(names, row, strict=True))
            if largest_amplitude_ratio(point, center) > amplitude_limit:
                continue

        # Missing an earlier acceptance would shift all subsequent rows.
        if count >= len(accepted) or index != accepted[count]:
            raise ValueError(f"Unexpected accepted Fisher proposal {index} at row {count}.")
        saved = values[count]
        replay_scale = np.maximum(np.abs(saved), fisher_sigma)
        # Retain the exact-zero contract: a new nonzero value cannot be
        # hidden by a Fisher-scale allowance at a stored zero coordinate.
        replay_scale[saved == 0.] = 0.
        difference = np.abs(row - saved)
        allowance = FOCUSED_REPLAY_RTOL * replay_scale
        mismatch = (
            ~np.isfinite(row) | ~np.isfinite(allowance)
            | ((row == 0.) != (saved == 0.)) | (difference > allowance)
        )
        if np.any(mismatch):
            first = int(np.flatnonzero(mismatch)[0])
            raise AssertionError(
                f"Archived Fisher proposal {index}, row {count}, {names[first]}: "
                f"difference {difference[first]:.17g} exceeds "
                f"allowance {allowance[first]:.17g}."
            )
        count += 1
    if count != len(values):
        raise ValueError(f"Reproduced {count} of {len(values)} saved Fisher draws.")


def archived_focused_points(
    u,  # project test harness and archived table pin
    example,  # matched 3x2pt example key
    info,  # resolved Cobaya input
    center,  # sampled fiducial coordinates
    replay=False,  # also reproduce accepted proposals from the saved seed
):
    """Read the archived focused bank with its original byte-level pin.

    These two Roman banks record one 95% joint Fisher region and predate the
    later 13-inner/12-shell table schema. Their published diagnostics pin
    the complete NPZ bytes. This reader checks the stored metric and prior
    while preserving precisely those archived coordinates.
    """

    # The committed table hash binds these points to the archived sample.
    filename, expected_sha = u.NMODELS_FOCUSED_POINT_TABLES[example]
    table = Path(tests_path(u, filename))
    actual_sha = u.sha256_of(table)
    if actual_sha != expected_sha:
        raise ValueError(f"Changed archived focused input: {table}")
    prior = Prior(Parameterization(info["params"]), info_prior=info.get("prior"))

    # Validate the archived array layout before converting rows to parameter maps.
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
        if (row_ids.shape != (len(values),) or row_ids[0] < 0
                or not np.all(np.diff(row_ids) > 0.) or int(bank["seed"]) != 137):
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

        if replay:
            _replay_focused_archive(
                bank=bank,
                prior=prior,
                center=center,
                amplitude_limit=getattr(u, "NMODELS_AMPLITUDE_CUT", None),
            )

    # Keep row order unchanged when rebuilding sampled parameter dictionaries.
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
    sizes,  # shear, galaxy-shear and clustering block lengths
):
    """Return full, gg, gs and signed cross distances on one survey metric."""

    # The first two axes identify points and cutoffs; the last indexes vector rows.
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

    # Split shear, galaxy-shear and clustering at the saved block boundaries.
    shear_stop = sizes[0]
    gs_stop = shear_stop + sizes[1]
    if np.any(differences[:, :, :shear_stop]):
        raise AssertionError("A non-Limber cap changed cosmic shear.")
    gs = differences.copy()
    gs[:, :, gs_stop:] = 0.
    gg = differences.copy()
    gg[:, :, :gs_stop] = 0.

    # The cross term is signed; full chi-square must equal the block decomposition.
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

    # Negative self-block scores beyond rounding indicate an invalid precision.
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
    """Compare native projection caps at one fixed cosmology.

    CAMB is evaluated once at the supplied parameter point. Only the
    native non-Limber cap changes across the trial vectors, so their
    full-covariance distances isolate that projection choice. Native
    production controls are restored before returning.

    Returns: trial vectors and checked native setting readbacks.
    """

    # Initialize the point once before cycling through cutoff controls.
    u.evaluate_chi2(model, point)
    initial = np.asarray(read_vector(), dtype=np.float64).ravel().copy()
    vectors = np.empty((1 + len(SCAN_CAPS), len(initial)), dtype=np.float64)
    vectors[0] = initial
    readbacks = [None] * len(SCAN_CAPS)

    # Rotate cutoff order by point to expose state left by an earlier cap
    # or an order dependence.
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

    # The original vector must return exactly after every cutoff trial.
    restored = np.asarray(read_vector(), dtype=np.float64).ravel()
    np.testing.assert_array_equal(restored, initial)
    return vectors, readbacks


def _prepare_mean_scan(
    u,  # project test helpers
    inputs,  # checked model and point bank
    model,  # active Cobaya model
):
    """Check the live Fourier model and collect the survey quantities to score.

    The native controls are read from the compiled likelihood. The precision
    matrix, observable block lengths and Fourier bands must describe the same
    retained data-vector rows before any prediction distance can be scored.

    Arguments:
      u      = project helpers for native interface access.
      inputs = checked survey configuration and saved point bank.
      model  = active Cobaya model for that configuration.

    Returns:
      A dictionary with the compiled interface, vector reader, native controls,
      raw tolerances, precision matrix and settings recorded with the result.

    Raises:
      AssertionError if the live model disagrees with the checked survey input.
    """
    ci = _interface(u)
    points = inputs["points"]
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
    # The precision, block lengths and Fourier bands must describe
    # the same retained rows before any Delta chi^2 is meaningful.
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
    return {
        "ci": ci,
        "read_vector": read_vector,
        "production": production,
        "raw_tolerances": raw_tolerances,
        "precision": precision,
        "metadata": metadata,
    }


def _measure_mean_rows(
    u,  # project test helpers
    inputs,  # checked model and saved point bank
    model,  # active Cobaya model
    setup,  # checked native interface, precision and metadata
    rank,  # this MPI rank
    size,  # number of MPI ranks
):
    """Evaluate this rank's points while checking applied native and CAMB controls.

    Point indices advance by the number of ranks, so each point is evaluated
    once. The first point on each rank checks CAMB's applied settings; later
    points must reproduce the same native control readbacks.

    Arguments:
      u      = project prediction helpers.
      inputs = checked survey configuration and ordered point bank.
      model  = active Cobaya model.
      setup  = result of _prepare_mean_scan, including mutable metadata.
      rank   = this process's MPI rank, starting at zero.
      size   = number of MPI ranks.

    Returns:
      Dictionary mapping global point indices to prediction arrays. The
      setup metadata gains native and CAMB readbacks.
    """
    points = inputs["points"]
    ci = setup["ci"]
    read_vector = setup["read_vector"]
    production = setup["production"]
    raw_tolerances = setup["raw_tolerances"]
    metadata = setup["metadata"]
    threads = int(os.environ["OMP_NUM_THREADS"])
    local = {}
    for index in range(rank, len(points), size):
        # Every rank checks its actual native and CAMB settings,
        # rather than trusting the requested YAML alone.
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
    return local


def _combine_mean_rows(
    gathered,  # one prediction part from each rank
    metadata,  # root rank's applied settings
    point_count,  # required number of points
):
    """Put rank results back in point order after every rank has reported.

    Each gathered part holds predictions, a failure message or None, and the
    settings read from that rank's model. Refuse missing, repeated or differently
    configured points before any score is written.

    Arguments:
      gathered    = one (predictions, failure, metadata) tuple per rank.
      metadata    = root rank's applied model settings.
      point_count = expected number of global points.

    Returns:
      Float array [point, production-or-cap, retained data-vector row].
    """
    rows = {}
    for predictions, problem, actual in gathered:
        if problem is not None:
            raise RuntimeError(problem)
        if actual != metadata:
            raise AssertionError(
                "MPI ranks used different model settings or precision."
            )
        rows.update(predictions)
    if sorted(rows) != list(range(point_count)):
        raise AssertionError("MPI point partition is incomplete or duplicated.")
    vectors = np.asarray([rows[index] for index in range(point_count)])
    return vectors


def _save_mean_scan(
    inputs,  # checked configuration and point bank
    output_dir,  # run-local result directory
    vectors,  # predictions restored to point order
    precision,  # full retained inverse covariance
    metadata,  # checked settings from the live model
):
    """Score the ordered vectors and write the scan archive and summary.

    The cap-5000 vector at each point is the common target. The neighboring
    cap-4800 comparison tests that target's own stability. The compressed
    archive is written to a temporary path and renamed only when complete.

    Arguments:
      inputs     = checked survey configuration and ordered point bank.
      output_dir = run-local result directory.
      vectors    = predictions [point, production-or-cap, retained row].
      precision  = full retained inverse covariance [row, row].
      metadata   = applied settings and survey layout from the live model.

    Returns:
      Nothing; writes the run-local archive and JSON summary and prints scores.
    """
    points = inputs["points"]
    groups = inputs["groups"]
    target = output_dir / "fourier_cap_scan.npz"
    # The last cap is the common reference. Subtraction keeps the
    # same point, survey mask and covariance for every candidate.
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
    # Write the whole compressed array first, then replace the target
    # in one filesystem step so readers never see a partial archive.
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


def run(
    u,  # project test helpers for model construction and interface access
    inputs,  # checked 3x2pt model, named points and source hashes
    output_dir,  # run-owned result directory
    mpi=False,  # distribute fixed point indices over MPI ranks
    dry_run=False,  # inspect inputs without constructing a model
):
    """Evaluate the Fourier mean-vector cap sequence at matched points.

    Each rank owns distinct saved points. Root restores point order,
    scores every cap against the cap-5000 reference with the full survey
    precision, and writes the vectors with their configuration and source
    fingerprints. A separate 4800-versus-5000 score checks whether the
    high-cap target is itself stable.

    Arguments:
      u = project test helpers for model construction and interface access.
      inputs = checked model, points, probe layout and source fingerprints.
      output_dir = run-owned destination for the vector and summary records.
      mpi = whether ranks divide the saved points.
      dry_run = validate and describe inputs without building a model.

    Returns: zero on successful completion.
    Raises: ValueError or AssertionError for mismatched settings or survey
      layout; RuntimeError if any rank's calculation fails.
    """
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

    # A pre-existing result may be replaced only inside the active run.
    # Outside that folder, overwriting could discard a published comparison.
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError(f"{output_dir} is not a result directory.")
    target = output_dir / "fourier_cap_scan.npz"
    run_folder = os.environ.get("COCOA_TEST_RUN")
    if target.exists() and (
        not run_folder or not target.resolve().is_relative_to(Path(run_folder).resolve())
    ):
        raise FileExistsError(f"{target} exists. Use a fresh output directory.")

    # Even on failure, send a result to rank zero so the other ranks can
    # complete the gather and receive the same exit status.
    local = {}
    failure = None
    precision = None
    metadata = None
    try:
        with u.make_model(inputs["info"]) as model:
            setup = _prepare_mean_scan(u=u, inputs=inputs, model=model)
            precision = setup["precision"]
            metadata = setup["metadata"]
            local = _measure_mean_rows(
                u=u, inputs=inputs, model=model, setup=setup, rank=rank, size=size,
            )
    except Exception as error:
        traceback.print_exc()
        failure = f"rank {rank}: {type(error).__name__}: {error}"

    part = (local, failure, metadata)
    gathered = communicator.gather(part, root=0) if communicator else [part]
    status = 0
    error_text = None
    if rank == 0:
        try:
            vectors = _combine_mean_rows(
                gathered=gathered, metadata=metadata, point_count=len(points),
            )
            _save_mean_scan(
                inputs=inputs, output_dir=output_dir, vectors=vectors,
                precision=precision, metadata=metadata,
            )
        except Exception as error:
            traceback.print_exc()
            status = 1
            error_text = f"{type(error).__name__}: {error}"
    if communicator:
        status, error_text = communicator.bcast((status, error_text), root=0)
    if error_text is not None:
        raise RuntimeError(error_text)
    return status


# Advisory Fourier covariance cap scan with fixed MCMC inputs and derivatives.

def _caps(
    native,  # production FKEM cutoff
    last,  # last measured integer multipole
):
    """Include the measured native cutoff and every requested study cutoff."""
    if not 2 <= native <= last or not 2 <= last <= REFERENCE_CAP:
        raise ValueError("Native non-Limber cutoff and Fourier bands must be within 2..5000")
    requested = tuple(sorted(set((*CAPS, REFERENCE_CAP, native))))
    if requested[-1] != REFERENCE_CAP or any(cap < 2 for cap in requested):
        raise ValueError("Invalid Fourier covariance cap sequence")
    return requested


def _model_controls(trial):
    """Require the linear-bias, massless Gaussian model shared by both surveys."""
    model = trial["gaussian"]
    if (model["nonlimber"] is not True or model["rsd"] is not False
            or model["ia"] != "none"):
        raise ValueError("Fourier scan requires non-Limber, zero-RSD, zero-IA Gaussian spectra")
    for key in ("A1", "A2", "B_TA", "bias2", "bias_s2"):
        if np.any(np.asarray(trial.get(key, model.get(key, 0.0))) != 0):
            raise ValueError(f"Fourier scan requires zero {key}")
    if trial["cosmology"]["mnu"] != 0:
        raise ValueError("Fourier scan requires massless neutrinos")


def _checked_inputs(
    run,  # run folder with plan and saved MCMC matrix
    settings,  # unmodified production covariance settings
    profiles,  # survey's covariance accuracy profiles
    ci,  # compiled survey interface
    survey,  # production covariance adapter
):
    """Bind the saved MCMC components to this plan, survey, and derivative archive."""
    # The saved plan fixes the survey, source files, and MCMC controls before any
    # covariance comparison.
    fixed = covariance_checks._fixed_matrix(run)
    plan = json.loads((run / "plan.json").read_text())
    if plan["space"] != "fourier" or plan.get("profiles") != profiles:
        raise ValueError("Fourier scan plan or covariance profiles changed")
    if plan["covariance_sha256"] != covariance_checks._fingerprint(settings):
        raise ValueError("Production covariance settings changed since the plan")
    project = Path(survey.__file__).resolve().parents[1]
    if plan["project"] != project.name or plan["interface"] != covariance_checks._hash(Path(ci.__file__)):
        raise ValueError("Fourier survey or native interface changed since the plan")
    trial = covariance_checks.resolve(original=settings, profile=profiles["mcmc"])
    expected = covariance_checks.controls(settings=trial)
    if plan["trials"]["mcmc"] != expected:
        raise ValueError("MCMC covariance controls changed since the plan")
    _model_controls(trial)
    for key in ("lens_file", "source_file"):
        if plan["nz"].get(key) != covariance_checks._hash(project / settings[key]):
            raise ValueError(f"Changed {key} since the covariance plan")
    arrays, receipt = _checked_matrix(
        run=run,
        fixed=fixed,
        expected=expected,
    )
    return fixed, trial, arrays, receipt


def _checked_matrix(
    run,  # run folder
    fixed,  # checked derivative archive and layout
    expected,  # resolved MCMC controls
):
    """Verify the MCMC receipt, exact archive bytes, labels, and CAMB readback."""
    # The receipt and archive bytes must agree; valid arrays built for a
    # different derivative layout are still rejected.
    path = run / "matrices/mcmc.npz"
    receipt = json.loads(path.with_suffix(".json").read_text())
    if (receipt["derivatives"] != fixed["sha256"]
            or receipt["plan"] != fixed["run"]
            or receipt["trial"] != expected
            or receipt["sha256"] != covariance_checks._hash(path)):
        raise ValueError("Outdated or damaged MCMC covariance archive")
    with np.load(path, allow_pickle=False) as archive:
        actual = json.loads(str(archive["settings_json"]))
        covariance_checks.check_camb(settings=actual)
        if covariance_checks.controls(settings=actual) != expected:
            raise ValueError("Saved MCMC covariance controls differ from the plan")
        arrays = {name: archive[name] for name in (
            "rows", "coordinate", "gaussian", "ssc", "cng", "total",
        )}
    covariance_checks.validate_matrix(matrices=arrays, layout=fixed["layout"])
    if not np.array_equal(arrays["rows"], np.asarray(fixed["layout"]["observables"])):
        raise ValueError("Saved MCMC rows differ from the derivative layout")
    if actual["space"] != "fourier":
        raise ValueError("Saved MCMC covariance is not Fourier")
    del arrays["total"], arrays["coordinate"]
    return arrays, receipt


def _field_eigenvalues(
    spectra,  # [ell,field,field] signal spectra
    noise,  # white noise by field
    active,  # measured integer-multipole selection
):
    """Measure field-level signal and observed positivity at active multipoles."""
    values = np.asarray(spectra)[active]
    if not np.isfinite(values).all() or not np.allclose(
        values,
        values.swapaxes(1, 2),
        rtol=0,
        atol=1.e-18,
    ):
        raise ValueError("Gaussian field spectra must be finite and symmetric")
    signal = np.linalg.eigvalsh(values)[:, 0]
    observed = np.linalg.eigvalsh(values + np.diag(noise))[:, 0]
    if not np.isfinite(observed).all() or np.any(observed <= 0):
        raise ValueError("Observed field spectrum is not positive definite")
    return signal, observed


def _field_summary(
    signal,  # minimum signal eigenvalue by active multipole
    observed,  # minimum signal-plus-noise eigenvalue by active multipole
    ell,  # active integer multipoles
):
    """Report the lowest field eigenvalues and their measured multipoles."""
    s = int(np.argmin(signal))
    o = int(np.argmin(observed))
    return {
        "signal_min_eigenvalue": float(signal[s]),
        "signal_min_ell": int(ell[s]),
        "observed_min_eigenvalue": float(observed[o]),
        "observed_min_ell": int(ell[o]),
    }


def _hybrid_field_summary(
    base,  # Limber signal and observed eigenvalue arrays
    high,  # corrected signal and observed eigenvalue arrays
    cap,  # inclusive corrected multipole limit
    ell,  # active integer multipoles
):
    """Select corrected field eigenvalues through cap and report their minima."""
    # Only multipoles through the cap receive corrected spectra; minima must include the
    # unchanged higher multipoles.
    selected = ell <= cap
    signal = np.where(
        selected,
        high[0],
        base[0],
    )
    observed = np.where(
        selected,
        high[1],
        base[1],
    )
    return _field_summary(
        signal=signal,
        observed=observed,
        ell=ell,
    )


def _apply_cutoff(
    hybrid,  # mutable [ell,field,field] spectrum
    high,  # fully corrected spectrum
    previous,  # last already corrected integer multipole
    applied,  # new inclusive cutoff
):
    """Extend an already corrected integer-ell prefix through applied inclusive."""
    if applied < previous:
        raise ValueError("Fourier caps must be applied in ascending order")
    hybrid[previous-1:applied-1] = high[previous-1:applied-1]
    return applied


def _gaussian(
    ci,  # compiled covariance interface
    spectra,  # hybrid spectra for all field pairs
    rows,  # measured observable triplets
    bands,  # fixed Fourier band operators
    noise,  # white noise by field
    area_sr,  # survey area in steradians
):
    """Assemble the production Fourier Gaussian block from hybrid spectra."""
    return ci.covariance.covariance_gaussian_fourier(
        spectra=np.ascontiguousarray(spectra),
        noise=np.ascontiguousarray(noise),
        pairs=np.ascontiguousarray(rows[:, 1:], dtype=np.int32),
        operators=np.ascontiguousarray(bands),
        ell_min=2,
        area_sr=area_sr,
    )


def _metrics(
    total,  # G plus the fixed MCMC SSC and cNG matrices
    fixed,  # full-rank derivatives, priors and retained-row layout
):
    """Score the total with the checked fixed derivatives and priors."""
    return covariance_checks.forecast_metrics(
        total=total,
        rows=np.asarray(fixed["layout"]["covariance_rows"], dtype=np.int64),
        derivatives=fixed["derivatives"],
        names=fixed["names"],
        gaussian_width=fixed["gaussian_width"],
    )


def _replay_difference(
    computed,  # rebuilt native-cutoff Gaussian block
    saved,  # checked MCMC Gaussian block
):
    """Return the largest field-scaled replay discrepancy or reject it."""
    if computed.shape != saved.shape:
        raise ValueError("Native FKEM replay changed Gaussian matrix shape")
    scale = np.sqrt(np.outer(np.diag(saved), np.diag(saved)))
    if np.any(scale <= 0):
        raise ValueError("Saved MCMC Gaussian diagonal is nonpositive")
    difference = float(np.max(np.abs(computed - saved) / scale))
    if not np.isfinite(difference) or difference > 5.e-13:
        raise ValueError(f"Native FKEM replay differs from saved MCMC G: {difference:.6g}")
    return difference


def _plane_correlations(metrics):
    """Return unit-independent marginalized plane correlations."""
    result = {}
    for name, values in metrics["marginal"].items():
        plane = np.asarray(values)
        result[name] = float(plane[0, 1] / np.sqrt(plane[0, 0] * plane[1, 1]))
    return result


def _engine(
    ci,  # compiled covariance interface
    trial,  # resolved MCMC profile inputs
    fixed,  # checked full-rank derivative archive
    arrays,  # saved MCMC G, SSC, cNG and measured rows
    base,  # common Limber field spectra
    bands,  # measured Fourier band operators
    noise,  # white noise by field
    area_sr,  # production footprint in steradians
    ell,  # integer multipoles from two through the final band
    active,  # measured multipole selection
    caps,  # requested inclusive cutoff sequence
    engine,  # FKEM, SVD2 or SVD16
    native,  # production FKEM cutoff
):
    """Score one projection engine across the measured cutoff sequence.

    A single high-cutoff field spectrum supplies the corrected prefix.
    Each hybrid keeps the common Limber spectrum above its cutoff, then
    forms Gaussian, super-sample and connected non-Gaussian covariance
    at the fixed measured bands. The checked derivative archive turns
    that total covariance into comparable forecast metrics.

    Returns: per-cutoff metrics and a digest of the galaxy-shear spectrum.
    """
    cutoff = int(ell[-1])
    options = {}
    if "fkem" != engine:
        # Names such as svd16 encode the number of retained modes
        # after the three letters naming the method.
        options["nonlimber_lowrank_rank"] = int(engine[3:])
    high = ci.covariance.covariance_spectra(
        ell=ell,
        a_edges=np.ascontiguousarray(trial["a_edges"]),
        nquad=trial.get("limber_nquad", trial["radial_nquad"]),
        nwindow=trial["nwindow"],
        include_ia=False,
        include_rsd=False,
        linear=False,
        nonlimber_lmax=cutoff,
        nonlimber_nchi=trial["nonlimber_nchi"],
        **options,
    )["spectra"]
    if high.shape != base.shape:
        raise ValueError(f"{engine} high-spectrum field layout changed")

    # The first nlens rows are galaxy fields. The remaining square block
    # contains only shear, which this clustering refinement must preserve.
    nlens = len(trial["lens_density_arcmin2"])
    np.testing.assert_allclose(
        high[:, nlens:, nlens:],
        base[:, nlens:, nlens:],
        rtol=2.e-13,
        atol=0,
    )

    # Keep the fingerprint of the galaxy-shear block for comparisons
    # across engines. All cutoffs draw from these two sets of eigenvalues.
    cross = np.ascontiguousarray(high[:, :nlens, nlens:])
    gs_digest = sha256(cross.tobytes()).hexdigest()
    base_eigs = _field_eigenvalues(
        spectra=base,
        noise=noise,
        active=active,
    )
    high_eigs = _field_eigenvalues(
        spectra=high,
        noise=noise,
        active=active,
    )
    active_ell = ell[active].astype(int)
    hybrid = np.array(base, copy=True)

    # Extend only the new integer-ell prefix at each cap. An unchanged
    # effective cap reuses its metrics because the hybrid is identical.
    records = {}
    previous = 1
    last_record = None
    for requested in caps:
        applied = min(requested, cutoff)
        if applied != previous:
            previous = _apply_cutoff(
                hybrid=hybrid,
                high=high,
                previous=previous,
                applied=applied,
            )
            last_record = None

        # Recompute only the Gaussian contribution when the cutoff moves.
        # Keep the noise, band operators and non-Gaussian terms fixed.
        if last_record is None:
            gaussian = _gaussian(
                ci=ci,
                spectra=hybrid,
                rows=arrays["rows"],
                bands=bands,
                noise=noise,
                area_sr=area_sr,
            )

            # At the production cutoff, compare the reconstructed Gaussian
            # matrix with the one from the survey covariance command.
            if "fkem" == engine and requested == native:
                replay = _replay_difference(
                    computed=gaussian,
                    saved=arrays["gaussian"],
                )
            else:
                replay = None

            # Add the two saved contributions before computing the forecast.
            # The first addition allocates a new matrix, leaving G unchanged.
            total = gaussian + arrays["ssc"]
            total += arrays["cng"]
            np.testing.assert_array_equal(
                total,
                total.T,
            )
            candidate = {
                "metrics": _metrics(
                    total=total,
                    fixed=fixed,
                ),
                "field_eigenvalues": _hybrid_field_summary(
                    base=base_eigs,
                    high=high_eigs,
                    cap=applied,
                    ell=active_ell,
                ),
            }
            if replay is not None:
                candidate["native_gaussian_replay_max_scaled_difference"] = replay
            last_record = candidate

        # Different requests can end at the last measured multipole. Each
        # still needs a row showing the cutoff actually used.
        records[str(requested)] = {
            "requested_cutoff": requested,
            "effective_cutoff": applied,
            "metrics": last_record["metrics"],
            "field_eigenvalues": last_record["field_eigenvalues"],
        }
        if "native_gaussian_replay_max_scaled_difference" in last_record:
            records[str(requested)]["native_gaussian_replay_max_scaled_difference"] = (
                last_record["native_gaussian_replay_max_scaled_difference"]
            )

    if "fkem" == engine and "native_gaussian_replay_max_scaled_difference" not in records[str(native)]:
        raise ValueError("Native FKEM cutoff was not replayed")
    return records, gs_digest


def _report(
    run,  # output folder
    fixed,  # checked derivative archive
    trial,  # initialized MCMC profile settings
    records,  # per-engine and per-cap numeric results
    native,  # production FKEM cutoff
    last,  # last measured integer multipole
    receipt,  # checked MCMC matrix receipt
):
    """Compare Fourier engines and cutoffs, then save checked numeric records.

    Each engine's 5000-cutoff result supplies its own convergence baseline;
    the SVD16 result at that cutoff supplies the common engine baseline.
    The table keeps the requested and effective cutoffs separate because
    requests beyond the measured multipoles only test coverage.

    Arguments:
      run     = output directory for the scan files.
      fixed   = checked derivative archive with run and sha256 fields.
      trial   = initialized MCMC profile settings.
      records = engine-to-cutoff mapping of metrics and field eigenvalues.
      native  = production FKEM cutoff.
      last    = final measured integer multipole.
      receipt = checked MCMC matrix receipt with a sha256 field.

    Returns:
      Zero after the JSON, tab-separated table and checksum receipt are saved.

    Side effects:
      Writes three fourier_covariance_scan files in run and prints a summary.
    """
    # The common SVD16 reference measures engine differences; each engine's
    # own reference measures the effect of lowering its cutoff.
    reference = records["svd16"][str(REFERENCE_CAP)]["metrics"]
    comparisons = {}
    lines = ["engine\trequested_cutoff\teffective_cutoff\t"
             "As_Om_lcdm\tw0_wa\tAs_Om_w0wa\tmax_fom_shift_own_reference\t"
             "max_fom_shift_svd16_reference\tmax_correlation_delta_own_reference\t"
             "max_correlation_delta_svd16_reference\tobserved_min_eigenvalue"]

    # Stored cutoff keys are strings. Sort by their integer value while
    # keeping the original keys in the JSON comparison mapping.
    def cutoff_number(item):
        """Return the integer cutoff encoded in one record item key."""
        return int(item[0])

    reference_correlations = _plane_correlations(reference)
    for engine in ("fkem", "svd2", "svd16"):
        own = records[engine][str(REFERENCE_CAP)]["metrics"]
        own_correlations = _plane_correlations(own)
        comparisons[engine] = {}

        ordered_records = sorted(records[engine].items(), key=cutoff_number)
        for key, row in ordered_records:
            own_shift = covariance_checks.metric_shifts(base=own, other=row["metrics"])
            reference_shift = covariance_checks.metric_shifts(base=reference, other=row["metrics"])
            correlations = _plane_correlations(row["metrics"])

            # Subtract matching plane correlations against both baselines.
            own_correlation_delta = {}
            reference_correlation_delta = {}
            for name in correlations:
                own_correlation_delta[name] = correlations[name] - own_correlations[name]
                reference_correlation_delta[name] = (
                    correlations[name] - reference_correlations[name]
                )
            comparisons[engine][key] = {
                "to_own_5000": own_shift,
                "to_svd16_5000": reference_shift,
                "plane_correlations": correlations,
                "correlation_delta_own_5000": own_correlation_delta,
                "correlation_delta_svd16_5000": reference_correlation_delta,
            }

            # Preserve the tabular column order for downstream readers.
            fom = row["metrics"]["fom"]
            columns = (
                engine,
                row["requested_cutoff"],
                row["effective_cutoff"],
                fom["As_Om_lcdm"],
                fom["w0_wa"],
                fom["As_Om_w0wa"],
                max(abs(value) for value in own_shift["fom"].values()),
                max(abs(value) for value in reference_shift["fom"].values()),
                max(abs(value) for value in own_correlation_delta.values()),
                max(abs(value) for value in reference_correlation_delta.values()),
                row["field_eigenvalues"]["observed_min_eigenvalue"],
            )
            lines.append("\t".join(str(value) for value in columns))

    # Numeric records remain unrounded in JSON. The tab-separated file
    # records the same cases in a compact form for manual inspection.
    result = {
        "advisory": True,
        "derivatives": fixed["sha256"],
        "plan": fixed["run"],
        "mcmc_matrix": receipt["sha256"],
        "profile_controls": covariance_checks.controls(settings=trial),
        "requested_reference_cutoff": REFERENCE_CAP,
        "effective_measured_cutoff": last,
        "native_fkem_cutoff": native,
        "fixed_support": "Every engine uses the same measured integer multipoles, "
                         "MCMC CAMB and Gaussian radial rule; SSC and cNG remain "
                         "the saved Limber MCMC components.",
        "coverage_limit": "Caps above the final measured multipole have identical "
                          "Gaussian blocks; their equality is a coverage check, "
                          "not radial or engine convergence.",
        "engines": {
            "fkem": "full FKEM gg and gs",
            "svd2": "rank-2 gg, FKEM gs",
            "svd16": "rank-16 gg, FKEM gs",
        },
        "scan_source_sha256": covariance_checks._hash(Path(__file__)),
        "records": records,
        "comparisons": comparisons,
    }
    json_path = run / "fourier_covariance_scan.json"
    tsv_path = run / "fourier_covariance_scan.tsv"
    receipt_path = run / "fourier_covariance_scan.receipt.json"
    json_text = json.dumps(
        result,
        indent=2,
        allow_nan=False,
    )
    json_path.write_text(json_text + "\n")
    tsv_path.write_text("\n".join(lines) + "\n")

    # The receipt binds both output files to their exact bytes so a later
    # reuse check can reject a partial or manually edited scan.
    output_receipt = {
        "json_sha256": covariance_checks._hash(json_path),
        "tsv_sha256": covariance_checks._hash(tsv_path),
    }
    receipt_path.write_text(json.dumps(output_receipt, indent=2) + "\n")

    # Compare the production cutoff with each engine's high-cutoff result,
    # and compare engines at fixed cutoff against the SVD16 reference.
    print(f"  Fourier covariance scan: {len(lines)-1} cases; requested reference 5000, "
          f"effective measured limit {last}; native FKEM {native}.", flush=True)
    print("  engine\tmax |ΔFoM| native vs 5000 (%)\t"
          "max |ΔFoM| at 5000 vs SVD16 (%)\t"
          "max |ΔFoM| 4800 vs 5000 (%)", flush=True)
    for engine in ("fkem", "svd2", "svd16"):
        native_shift = comparisons[engine][str(native)]["to_own_5000"]["fom"]
        radial_shift = comparisons[engine][str(REFERENCE_CAP)]["to_svd16_5000"]["fom"]
        coverage_shift = comparisons[engine][str(max(CAPS))]["to_own_5000"]["fom"]
        print(f"  {engine}\t{100 * max(abs(v) for v in native_shift.values()):.9g}\t"
              f"{100 * max(abs(v) for v in radial_shift.values()):.9g}\t"
              f"{100 * max(abs(v) for v in coverage_shift.values()):.9g}", flush=True)
    print("  Caps above the last measured ell are coverage checks. SSC/cNG stay at "
          "saved MCMC Limber settings; all engines share fixed Gaussian radial inputs.",
          flush=True)
    return 0


def _completed(
    run,  # output folder
    fixed,  # checked derivative archive
    trial,  # resolved MCMC settings
    receipt,  # checked MCMC matrix receipt
    caps,  # requested cutoff sequence
    native,  # production FKEM cutoff
    last,  # last measured multipole
):
    """Accept a saved scan only when inputs, outputs and coverage still match.

    Arguments:
      run     = folder holding the scan files.
      fixed   = checked derivative archive.
      trial   = resolved MCMC numerical controls.
      receipt = checked MCMC matrix receipt.
      caps    = requested integer cutoff sequence.
      native  = production FKEM cutoff.
      last    = final measured multipole.

    Returns:
      True if both data files match the receipt and every expected scan row
      is present with the current input identities; False otherwise.
    """
    # A receipt is useful only with both files it hashes.
    json_path = run / "fourier_covariance_scan.json"
    tsv_path = run / "fourier_covariance_scan.tsv"
    receipt_path = run / "fourier_covariance_scan.receipt.json"
    if not json_path.is_file() or not tsv_path.is_file() or not receipt_path.is_file():
        return False
    try:
        output_receipt = json.loads(receipt_path.read_text())
        result = json.loads(json_path.read_text())
    except (OSError, ValueError, TypeError):
        return False
    if not isinstance(output_receipt, dict) or not isinstance(result, dict):
        return False

    # Hash exact file bytes before trusting any saved scientific metadata.
    if (output_receipt.get("json_sha256") != covariance_checks._hash(json_path)
            or output_receipt.get("tsv_sha256") != covariance_checks._hash(tsv_path)):
        return False
    if (result.get("derivatives") != fixed["sha256"]
            or result.get("plan") != fixed["run"]
            or result.get("mcmc_matrix") != receipt["sha256"]
            or result.get("profile_controls") != covariance_checks.controls(settings=trial)
            or result.get("scan_source_sha256") != covariance_checks._hash(Path(__file__))
            or result.get("native_fkem_cutoff") != native
            or result.get("effective_measured_cutoff") != last):
        return False

    # Every engine must have one result and comparison for each requested cap.
    records = result.get("records")
    comparisons = result.get("comparisons")
    if not isinstance(records, dict) or not isinstance(comparisons, dict):
        return False
    engines = {"fkem", "svd2", "svd16"}
    if set(records) != engines or set(comparisons) != engines:
        return False

    expected_caps = {str(cap) for cap in caps}
    targets = {"As_Om_lcdm", "w0_wa", "As_Om_w0wa"}
    for engine in engines:
        if not isinstance(records[engine], dict) or not isinstance(comparisons[engine], dict):
            return False
        if set(records[engine]) != expected_caps or set(comparisons[engine]) != expected_caps:
            return False

        # Check the effective cutoff and the fields consumed by the report,
        # not merely the presence of a per-cap dictionary.
        for cap in caps:
            row = records[engine][str(cap)]
            if not isinstance(row, dict):
                return False
            if (row.get("requested_cutoff") != cap
                    or row.get("effective_cutoff") != min(cap, last)):
                return False
            metrics = row.get("metrics")
            fields = row.get("field_eigenvalues")
            comparison = comparisons[engine][str(cap)]
            if (not isinstance(metrics, dict) or not isinstance(fields, dict)
                    or not isinstance(comparison, dict)):
                return False
            if (not isinstance(metrics.get("fom"), dict)
                    or not isinstance(metrics.get("marginal"), dict)
                    or not isinstance(metrics.get("sigma"), dict)
                    or not metrics["sigma"]):
                return False
            if set(metrics["fom"]) != targets or set(metrics["marginal"]) != targets:
                return False
            if ("observed_min_eigenvalue" not in fields
                    or "signal_min_eigenvalue" not in fields
                    or "observed_min_ell" not in fields
                    or "signal_min_ell" not in fields):
                return False
            if ("to_own_5000" not in comparison
                    or "to_svd16_5000" not in comparison):
                return False

    # The production FKEM row records a direct Gaussian replay check; an
    # out-of-date or missing replay result cannot certify this saved scan.
    replay = records["fkem"][str(native)].get(
        "native_gaussian_replay_max_scaled_difference"
    )
    if (not isinstance(replay, (int, float)) or not np.isfinite(replay)
            or replay < 0 or replay > 5.e-13):
        return False
    try:
        lines = tsv_path.read_text().splitlines()
    except (OSError, ValueError):
        return False

    # One header plus one row per engine and cutoff, with eleven columns.
    if 1 + 3 * len(caps) != len(lines):
        return False
    return all(11 == len(line.split("\t")) for line in lines)


def run_scan(
    ci,  # compiled survey interface
    survey,  # production covariance adapter
    settings,  # unmodified production settings
    profiles,  # survey's covariance accuracy profiles
    run,  # run folder with plan, derivatives and MCMC matrix
    comm,  # mpi4py communicator or None
    threads,  # native threads on each rank
):
    """Run the covariance cap study against checked MCMC inputs.

    The two-rank route divides FKEM and SVD engines; both receive the
    same Limber baseline, measured bands, noise and derivative archive.
    Root combines their results only after all three engines agree on
    the galaxy-shear spectrum, which should use FKEM in each case.

    Arguments:
      ci = compiled covariance interface.
      survey = adapter for the production covariance settings.
      settings = pinned production settings.
      profiles = covariance accuracy profiles for this survey.
      run = folder with the checked MCMC matrix and derivative records.
      comm = optional MPI communicator.
      threads = OpenMP threads to verify on each rank.

    Returns: zero after saving or reusing the checked report.
    """
    run = Path(run)
    rank = 0 if comm is None else comm.Get_rank()
    size = 1 if comm is None else comm.Get_size()
    if size not in (1, 2):
        raise ValueError("Fourier covariance scan needs one or two MPI ranks")
    try:
        (
            fixed,
            trial,
            arrays,
            receipt,
        ) = _checked_inputs(
            run=run,
            settings=settings,
            profiles=profiles,
            ci=ci,
            survey=survey,
        )
        first = np.asarray(trial["band_first"], dtype=np.int32)
        last_band = np.asarray(trial["band_last"], dtype=np.int32)
        if (first.ndim != 1 or first.size == 0 or last_band.shape != first.shape
                or np.any(first < 2) or np.any(last_band < first)):
            raise ValueError("Invalid measured Fourier bands")
        last = int(last_band.max())
        native = min(int(trial["nonlimber_lmax"]), last)
        caps = _caps(
            native=native,
            last=last,
        )
        skip = None
        if 0 == rank:
            skip = _completed(
                run=run,
                fixed=fixed,
                trial=trial,
                receipt=receipt,
                caps=caps,
                native=native,
                last=last,
            )
        if comm is not None:
            skip = comm.bcast(skip, root=0)
        if skip:
            if rank == 0:
                print("  Reused checked Fourier covariance scan results", flush=True)
            return 0
        # Reinitialize with the checked settings and read back the native
        # thread count before producing any spectra.
        trial["cosmology"]["accuracy_record"] = {}
        ci.set_omp_threads(n=threads)
        survey.initialize(interface=ci, settings=trial)
        covariance_checks.check_camb(settings=trial)
        from .native_integration import _check_native_threads

        ci.set_omp_threads(n=threads)
        _check_native_threads(ci=ci, expected=threads)
        ell = np.arange(
            2,
            last+1,
            dtype=np.float64,
        )
        active = np.zeros(len(ell), dtype=bool)
        for low, high in zip(first, last_band):
            active[low-2:high-1] = True
        area_sr = footprint_area(
            area_deg2=trial["area_deg2"],
            mask_cl=trial.get("mask_cl"),
        )
        noise = noise_powers(
            lens_density=trial["lens_density_arcmin2"],
            source_density=trial["source_density_arcmin2"],
            sigma_component=trial["sigma_e_component"],
        )
        bands = ci.covariance.covariance_bandpower_operator(
            first=np.ascontiguousarray(first),
            last=np.ascontiguousarray(last_band),
            ell_min=2,
            nell=len(ell),
        )
        if rank == 0:
            snapshot = limber_spectra(
                interface=ci.covariance,
                ell=ell,
                a_edges=trial["a_edges"],
                nquad=trial.get("limber_nquad", trial["radial_nquad"]),
                nwindow=trial["nwindow"],
                include_ia=False,
                include_rsd=False,
                linear=False,
            )
            nlens = len(trial["lens_density_arcmin2"])
            if np.any(snapshot["windows"][1, :nlens] != 0):
                raise ValueError("Fourier scan requires zero lens magnification")
            baseline = snapshot["spectra"]
        else:
            baseline = None
        if comm is not None:
            baseline = comm.bcast(baseline, root=0)
        if baseline.shape != (len(ell), len(noise), len(noise)):
            raise ValueError("Limber spectrum field layout differs from the measured survey")
        if 2 == size:
            # Assign the more expensive SVD16 engine to one rank and the
            # two remaining engines to the other rank.
            if 0 == rank:
                engines = ("svd16",)
            else:
                engines = ("fkem", "svd2")
        else:
            engines = ("fkem", "svd2", "svd16")
        local = {}
        gs_digests = {}
        if rank == 0 and size == 2:
            del arrays["gaussian"]
        for engine in engines:
            local[engine], gs_digests[engine] = _engine(
                ci=ci,
                trial=trial,
                fixed=fixed,
                arrays=arrays,
                base=baseline,
                bands=bands,
                noise=noise,
                area_sr=area_sr,
                ell=ell,
                active=active,
                caps=caps,
                engine=engine,
                native=native,
            )
            if engine == "fkem":
                del arrays["gaussian"]
        if comm is not None:
            gathered = comm.gather((local, gs_digests), root=0)
            if rank != 0:
                return 0
            records = {}
            digests = {}
            for item, hashes in gathered:
                if set(records).intersection(item):
                    raise ValueError("Duplicate Fourier scan engine results")
                records.update(item)
                digests.update(hashes)
        else:
            records = local
            digests = gs_digests
        if set(records) != {"fkem", "svd2", "svd16"}:
            raise ValueError("Incomplete Fourier covariance engine scan")
        if len(set(digests.values())) != 1:
            # Only the galaxy-clustering density engine may differ. A
            # changed galaxy-shear spectrum would spoil a matched scan.
            raise ValueError("SVD changed galaxy-shear spectra; expected FKEM for every engine")
        return _report(
            run=run,
            fixed=fixed,
            trial=trial,
            records=records,
            native=native,
            last=last,
            receipt=receipt,
        )
    except Exception:
        if comm is not None and hasattr(comm, "Abort"):
            comm.Abort(1)
        raise
