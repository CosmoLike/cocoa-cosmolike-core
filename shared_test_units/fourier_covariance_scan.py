"""Advisory Fourier covariance cap scan with fixed MCMC inputs and derivatives."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from cosmolike_notebook_utils.covariance.gaussian import limber_spectra
from cosmolike_notebook_utils.covariance.geometry import footprint_area, noise_powers

from . import covariance_profiles
from .covariance_fom import _fingerprint, _fixed_matrix, _hash, validate_matrix
from .covariance_metrics import forecast_metrics, metric_shifts
from .fourier_caps import CAPS, REFERENCE_CAP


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
    fixed = _fixed_matrix(run)
    plan = json.loads((run / "plan.json").read_text())
    if plan["space"] != "fourier" or plan.get("profiles") != profiles:
        raise ValueError("Fourier scan plan or covariance profiles changed")
    if plan["covariance_sha256"] != _fingerprint(settings):
        raise ValueError("Production covariance settings changed since the plan")
    project = Path(survey.__file__).resolve().parents[1]
    if plan["project"] != project.name or plan["interface"] != _hash(Path(ci.__file__)):
        raise ValueError("Fourier survey or native interface changed since the plan")
    trial = covariance_profiles.resolve(original=settings, profile=profiles["mcmc"])
    expected = covariance_profiles.controls(settings=trial)
    if plan["trials"]["mcmc"] != expected:
        raise ValueError("MCMC covariance controls changed since the plan")
    _model_controls(trial)
    for key in ("lens_file", "source_file"):
        if plan["nz"].get(key) != _hash(project / settings[key]):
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
    path = run / "matrices/mcmc.npz"
    receipt = json.loads(path.with_suffix(".json").read_text())
    if (receipt["derivatives"] != fixed["sha256"]
            or receipt["plan"] != fixed["run"]
            or receipt["trial"] != expected
            or receipt["sha256"] != _hash(path)):
        raise ValueError("Stale or damaged MCMC covariance archive")
    with np.load(path, allow_pickle=False) as archive:
        actual = json.loads(str(archive["settings_json"]))
        covariance_profiles.check_camb(settings=actual)
        if covariance_profiles.controls(settings=actual) != expected:
            raise ValueError("Saved MCMC covariance controls differ from the plan")
        arrays = {name: archive[name] for name in (
            "rows", "coordinate", "gaussian", "ssc", "cng", "total",
        )}
    validate_matrix(matrices=arrays, layout=fixed["layout"])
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
    return forecast_metrics(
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
    """Evaluate one high spectrum and score each distinct measured cutoff."""
    cutoff = int(ell[-1])
    options = {} if engine == "fkem" else {"nonlimber_lowrank_rank": int(engine[3:])}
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
    nlens = len(trial["lens_density_arcmin2"])
    np.testing.assert_allclose(
        high[:, nlens:, nlens:],
        base[:, nlens:, nlens:],
        rtol=2.e-13,
        atol=0,
    )
    gs_digest = sha256(np.ascontiguousarray(high[:, :nlens, nlens:]).tobytes()).hexdigest()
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
        if last_record is None:
            gaussian = _gaussian(
                ci=ci,
                spectra=hybrid,
                rows=arrays["rows"],
                bands=bands,
                noise=noise,
                area_sr=area_sr,
            )
            if engine == "fkem" and requested == native:
                replay = _replay_difference(
                    computed=gaussian,
                    saved=arrays["gaussian"],
                )
            else:
                replay = None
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
    if engine == "fkem" and "native_gaussian_replay_max_scaled_difference" not in records[str(native)]:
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
    """Compare all engines and cutoffs and save numeric records with digests."""
    reference = records["svd16"][str(REFERENCE_CAP)]["metrics"]
    comparisons = {}
    lines = ["engine\trequested_cutoff\teffective_cutoff\t"
             "As_Om_lcdm\tw0_wa\tAs_Om_w0wa\tmax_fom_shift_own_reference\t"
             "max_fom_shift_svd16_reference\tmax_correlation_delta_own_reference\t"
             "max_correlation_delta_svd16_reference\tobserved_min_eigenvalue"]
    reference_correlations = _plane_correlations(reference)
    for engine in ("fkem", "svd2", "svd16"):
        own = records[engine][str(REFERENCE_CAP)]["metrics"]
        own_correlations = _plane_correlations(own)
        comparisons[engine] = {}
        for key, row in sorted(records[engine].items(), key=lambda item: int(item[0])):
            own_shift = metric_shifts(base=own, other=row["metrics"])
            reference_shift = metric_shifts(base=reference, other=row["metrics"])
            correlations = _plane_correlations(row["metrics"])
            own_correlation_delta = {
                name: correlations[name] - own_correlations[name] for name in correlations
            }
            reference_correlation_delta = {
                name: correlations[name] - reference_correlations[name] for name in correlations
            }
            comparisons[engine][key] = {
                "to_own_5000": own_shift,
                "to_svd16_5000": reference_shift,
                "plane_correlations": correlations,
                "correlation_delta_own_5000": own_correlation_delta,
                "correlation_delta_svd16_5000": reference_correlation_delta,
            }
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
    result = {
        "advisory": True,
        "derivatives": fixed["sha256"],
        "plan": fixed["run"],
        "mcmc_matrix": receipt["sha256"],
        "profile_controls": covariance_profiles.controls(settings=trial),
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
        "scan_source_sha256": _hash(Path(__file__)),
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
    output_receipt = {
        "json_sha256": _hash(json_path),
        "tsv_sha256": _hash(tsv_path),
    }
    receipt_path.write_text(json.dumps(output_receipt, indent=2) + "\n")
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
    """Reuse a complete scan only when both output files match their receipt."""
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
    if (output_receipt.get("json_sha256") != _hash(json_path)
            or output_receipt.get("tsv_sha256") != _hash(tsv_path)):
        return False
    if (result.get("derivatives") != fixed["sha256"]
            or result.get("plan") != fixed["run"]
            or result.get("mcmc_matrix") != receipt["sha256"]
            or result.get("profile_controls") != covariance_profiles.controls(settings=trial)
            or result.get("scan_source_sha256") != _hash(Path(__file__))
            or result.get("native_fkem_cutoff") != native
            or result.get("effective_measured_cutoff") != last):
        return False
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
    """Run the separate MPI Fourier cap study after the MCMC matrix is saved."""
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
        trial["cosmology"]["accuracy_record"] = {}
        ci.set_omp_threads(n=threads)
        survey.initialize(interface=ci, settings=trial)
        covariance_profiles.check_camb(settings=trial)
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
