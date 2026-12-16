"""Fast checks of Fourier cap selection, field positivity, and archive binding."""

import json

import numpy as np
import pytest

from shared_test_units.covariance_fom import _hash
from shared_test_units.covariance_profiles import controls
from shared_test_units.fourier_covariance_scan import (
    _apply_cutoff,
    _caps,
    _checked_matrix,
    _completed,
    _engine,
    _field_eigenvalues,
    _hybrid_field_summary,
    _plane_correlations,
    _report,
    _replay_difference,
)
from shared_test_units.fourier_caps import CAPS, REFERENCE_CAP


def test_caps_include_native_and_full_reference():
    """A native cap between scan points remains in the requested sequence."""
    caps = _caps(native=1000, last=4000)
    assert caps[0] == 800
    assert 1000 in caps
    assert caps[-2:] == (4800, 5000)
    with pytest.raises(ValueError, match="within"):
        _caps(native=1000, last=6000)


def test_inclusive_cutoff_extends_prefix_only():
    """A new cap replaces exactly the newly included integer multipoles."""
    hybrid = np.zeros((4, 1, 1))
    high = np.arange(2., 6.).reshape(
        4,
        1,
        1,
    )
    previous = _apply_cutoff(
        hybrid=hybrid,
        high=high,
        previous=1,
        applied=3,
    )
    np.testing.assert_array_equal(hybrid[:, 0, 0], [2., 3., 0., 0.])
    previous = _apply_cutoff(
        hybrid=hybrid,
        high=high,
        previous=previous,
        applied=5,
    )
    np.testing.assert_array_equal(hybrid[:, 0, 0], [2., 3., 4., 5.])
    with pytest.raises(ValueError, match="ascending"):
        _apply_cutoff(
            hybrid=hybrid,
            high=high,
            previous=5,
            applied=4,
        )


def test_observed_fields_must_be_positive_without_repair():
    """Signal may be indefinite while every observed field must be positive."""
    spectra = np.array([
        [[1., 2.], [2., 1.]],
        [[1., 0.], [0., 1.]],
    ])
    active = np.array([True, True])
    signal, observed = _field_eigenvalues(
        spectra=spectra,
        noise=np.array([2., 2.]),
        active=active,
    )
    assert signal[0] == -1.
    assert observed[0] == pytest.approx(1.)
    summary = _hybrid_field_summary(
        base=(signal, observed),
        high=(np.array([0.5, 0.5]), np.array([1.5, 1.5])),
        cap=2,
        ell=np.array([2, 3]),
    )
    assert summary["observed_min_ell"] == 2
    assert summary["observed_min_eigenvalue"] == pytest.approx(1.5)
    with pytest.raises(ValueError, match="positive definite"):
        _field_eigenvalues(
            spectra=spectra,
            noise=np.array([0., 0.]),
            active=active,
        )


def test_native_replay_uses_field_scaled_machine_precision():
    """A changed Gaussian entry beyond roundoff invalidates native replay."""
    saved = np.array([[1.e-10, 2.e-12], [2.e-12, 1.e-8]])
    assert _replay_difference(saved.copy(), saved) == 0.
    changed = saved.copy()
    changed[0, 1] += 1.e-16
    with pytest.raises(ValueError, match="Native FKEM replay"):
        _replay_difference(changed, saved)


def test_plane_correlation_records_orientation_independent_of_units():
    """The reported plane correlation removes parameter-unit scaling."""
    metrics = {"marginal": {"As_Om_lcdm": [[4., 1.], [1., 1.]]}}
    assert _plane_correlations(metrics)["As_Om_lcdm"] == pytest.approx(.5)


class _FakeCovariance:
    """Provide bounded spectra and Gaussian blocks for cutoff scoring tests."""

    def __init__(self):
        """Start with no native calls recorded."""
        self.calls = []

    def covariance_spectra(
        self,  # fake native covariance backend
        **kwargs,  # requested spectrum controls
    ):
        """Return one distinct gg spectrum and fixed gs and shear terms."""
        self.calls.append(("spectrum", kwargs["nonlimber_lmax"]))
        values = np.zeros((3, 2, 2))
        values[:, 0, 0] = [2., 3., 4.]
        values[:, 1, 1] = 1.
        return {"spectra": values}

    def covariance_gaussian_fourier(
        self,  # fake native covariance backend
        **kwargs,  # hybrid field spectrum and production geometry
    ):
        """Map the corrected gg sum to a positive Gaussian matrix."""
        values = kwargs["spectra"]
        self.calls.append(("gaussian", tuple(values[:, 0, 0])))
        return np.eye(4) * (1. + np.sum(values[:, 0, 0]))


class _FakeInterface:
    """Hold the fake covariance binding at the production attribute name."""

    def __init__(self):
        """Provide a fresh fake backend for one test."""
        self.covariance = _FakeCovariance()


def test_engine_reuses_full_spectrum_and_keeps_ssc_cng():
    """Score distinct caps once while reusing the same high spectrum."""
    ci = _FakeInterface()
    trial = {
        "a_edges": np.array([.2, 1.]),
        "radial_nquad": 96,
        "nwindow": 10,
        "nonlimber_nchi": 17,
        "lens_density_arcmin2": [1.],
    }
    base = np.zeros((3, 2, 2))
    base[:, 0, 0] = 1.
    base[:, 1, 1] = 1.
    fixed = {
        "layout": {"covariance_rows": [0, 1, 2, 3]},
        "derivatives": np.eye(4),
        "names": ["As_1e9", "omegam", "w", "w0pwa"],
        "gaussian_width": np.full(4, np.nan),
    }
    arrays = {
        "rows": np.array([[0, 1, 1], [2, 0, 1], [3, 0, 0], [3, 0, 0]]),
        "gaussian": np.eye(4) * 5.,
        "ssc": np.eye(4) * .1,
        "cng": np.eye(4) * .2,
    }
    records, digest = _engine(
        ci=ci,
        trial=trial,
        fixed=fixed,
        arrays=arrays,
        base=base,
        bands=np.ones((1, 3)),
        noise=np.array([1., 1.]),
        area_sr=1.,
        ell=np.array([2., 3., 4.]),
        active=np.array([True, True, True]),
        caps=(2, 3, 5, 6),
        engine="fkem",
        native=2,
    )
    assert len(digest) == 64
    assert records["2"]["native_gaussian_replay_max_scaled_difference"] == 0.
    assert records["5"]["effective_cutoff"] == 4
    assert records["5"]["metrics"] == records["6"]["metrics"]
    assert records["2"]["metrics"]["fom"] != records["3"]["metrics"]["fom"]
    assert ci.covariance.calls == [
        ("spectrum", 4),
        ("gaussian", (2., 1., 1.)),
        ("gaussian", (2., 3., 1.)),
        ("gaussian", (2., 3., 4.)),
    ]


def _archive_inputs(tmp_path):
    """Write a small MCMC matrix with the production receipt structure."""
    values = {key: 1 for key in (
        "accuracy_boost", "integration_accuracy", "integration_accuracy_limber",
        "limber_nquad", "radial_nquad", "halo_mass_nquad", "tree_nquad",
        "tree_npanel", "angle_nquad", "core_accuracyboost", "power_refinement",
        "ell_max", "nonlimber_lmax", "nonlimber_nchi", "mask_ell_max",
        "nwindow", "response_step",
    )}
    values.update(
        accuracy_parameters={},
        gaussian={"nonlimber": True},
        ng_ell=[2., 3.],
        space="fourier",
        cosmology={
            "CAMBAccuracyBoost": 1.,
            "k_per_logint": 20,
            "kmax": 20.,
            "accuracy_record": {
                "AccuracyBoost": 1.,
                "k_per_logint": 20,
                "kmax": 20.,
                "max_eta_k": 18000.,
                "halofit_version": "mead2020",
                "nnu": 3.046,
            },
        },
    )
    expected = controls(values)
    layout = {
        "size": 2,
        "observables": [[0, 1, 1], [3, 0, 0]],
        "coordinate": [2.],
        "covariance_rows": [0, 1],
    }
    fixed = {
        "sha256": "derivative-digest",
        "run": "plan-digest",
        "layout": layout,
    }
    matrices = tmp_path / "matrices"
    matrices.mkdir()
    path = matrices / "mcmc.npz"
    gaussian = np.array([[2., .1], [.1, 3.]])
    ssc = np.eye(2) * .1
    cng = np.eye(2) * .05
    np.savez(
        path,
        rows=np.asarray(layout["observables"]),
        coordinate=np.asarray(layout["coordinate"]),
        gaussian=gaussian,
        ssc=ssc,
        cng=cng,
        total=gaussian + ssc + cng,
        settings_json=json.dumps(values),
    )
    receipt = {
        "derivatives": fixed["sha256"],
        "plan": fixed["run"],
        "trial": expected,
        "sha256": _hash(path),
    }
    path.with_suffix(".json").write_text(json.dumps(receipt))
    return path, fixed, expected


def test_mcmc_archive_requires_matching_receipt_and_contents(tmp_path):
    """A changed archive byte invalidates the saved MCMC matrix receipt."""
    (
        path,
        fixed,
        expected,
    ) = _archive_inputs(tmp_path)
    arrays, receipt = _checked_matrix(
        run=tmp_path,
        fixed=fixed,
        expected=expected,
    )
    assert arrays["gaussian"][0, 0] == 2.
    assert receipt["sha256"] == _hash(path)
    with np.load(path, allow_pickle=False) as saved:
        contents = {key: saved[key] for key in saved.files}
    contents["gaussian"] = contents["gaussian"] * 1.01
    np.savez(path, **contents)
    with pytest.raises(ValueError, match="Stale or damaged"):
        _checked_matrix(
            run=tmp_path,
            fixed=fixed,
            expected=expected,
        )


def test_mcmc_archive_rejects_changed_controls(tmp_path):
    """A receipt with different resolved controls cannot be reused."""
    (
        path,
        fixed,
        expected,
    ) = _archive_inputs(tmp_path)
    receipt = json.loads(path.with_suffix(".json").read_text())
    receipt["trial"]["nonlimber_lmax"] = 2
    path.with_suffix(".json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="Stale or damaged"):
        _checked_matrix(
            run=tmp_path,
            fixed=fixed,
            expected=expected,
        )


def test_completed_scan_is_bound_to_matrix_and_source(tmp_path):
    """A complete output needs both saved digests and the current inputs."""
    (
        path,
        fixed,
        expected,
    ) = _archive_inputs(tmp_path)
    native = 2
    last = 3
    caps = tuple(sorted(set((*CAPS, REFERENCE_CAP, native))))
    targets = ("As_Om_lcdm", "w0_wa", "As_Om_w0wa")
    metrics = {
        "fom": {name: 1. for name in targets},
        "sigma": {"As_1e9": 1., "omegam": 1., "w": 1., "w0pwa": 1.},
        "marginal": {name: [[1., 0.], [0., 1.]] for name in targets},
    }
    records = {}
    for engine in ("fkem", "svd2", "svd16"):
        records[engine] = {}
        for cap in caps:
            records[engine][str(cap)] = {
                "requested_cutoff": cap,
                "effective_cutoff": min(cap, last),
                "metrics": metrics,
                "field_eigenvalues": {
                    "observed_min_eigenvalue": 1.,
                    "signal_min_eigenvalue": 0.5,
                    "observed_min_ell": 2,
                    "signal_min_ell": 2,
                },
            }
    records["fkem"][str(native)]["native_gaussian_replay_max_scaled_difference"] = 0.
    receipt = {"sha256": _hash(path)}
    _report(
        run=tmp_path,
        fixed=fixed,
        trial=expected,
        records=records,
        native=native,
        last=last,
        receipt=receipt,
    )
    assert _completed(
        run=tmp_path,
        fixed=fixed,
        trial=expected,
        receipt=receipt,
        caps=caps,
        native=native,
        last=last,
    )
    tsv_path = tmp_path / "fourier_covariance_scan.tsv"
    original_tsv = tsv_path.read_bytes()
    tsv_path.write_bytes(original_tsv[:-1])
    assert not _completed(
        run=tmp_path,
        fixed=fixed,
        trial=expected,
        receipt=receipt,
        caps=caps,
        native=native,
        last=last,
    )
    tsv_path.write_bytes(original_tsv)
    json_path = tmp_path / "fourier_covariance_scan.json"
    original_json = json_path.read_bytes()
    json_path.write_text("{")
    assert not _completed(
        run=tmp_path,
        fixed=fixed,
        trial=expected,
        receipt=receipt,
        caps=caps,
        native=native,
        last=last,
    )
    json_path.write_bytes(original_json)
    sidecar_path = tmp_path / "fourier_covariance_scan.receipt.json"
    original_sidecar = sidecar_path.read_bytes()
    sidecar_path.write_text("{")
    assert not _completed(
        run=tmp_path,
        fixed=fixed,
        trial=expected,
        receipt=receipt,
        caps=caps,
        native=native,
        last=last,
    )
    sidecar_path.write_bytes(original_sidecar)
    receipt["sha256"] = "stale"
    assert not _completed(
        run=tmp_path,
        fixed=fixed,
        trial=expected,
        receipt=receipt,
        caps=caps,
        native=native,
        last=last,
    )


def test_completed_scan_rejects_incomplete_record_with_matching_digest(tmp_path):
    """A self-consistent digest cannot hide a missing engine cap record."""
    (
        path,
        fixed,
        expected,
    ) = _archive_inputs(tmp_path)
    native = 2
    last = 3
    caps = tuple(sorted(set((*CAPS, REFERENCE_CAP, native))))
    targets = ("As_Om_lcdm", "w0_wa", "As_Om_w0wa")
    metrics = {
        "fom": {name: 1. for name in targets},
        "sigma": {"As_1e9": 1., "omegam": 1., "w": 1., "w0pwa": 1.},
        "marginal": {name: [[1., 0.], [0., 1.]] for name in targets},
    }
    records = {}
    for engine in ("fkem", "svd2", "svd16"):
        records[engine] = {}
        for cap in caps:
            records[engine][str(cap)] = {
                "requested_cutoff": cap,
                "effective_cutoff": min(cap, last),
                "metrics": metrics,
                "field_eigenvalues": {
                    "observed_min_eigenvalue": 1.,
                    "signal_min_eigenvalue": 0.5,
                    "observed_min_ell": 2,
                    "signal_min_ell": 2,
                },
            }
    records["fkem"][str(native)]["native_gaussian_replay_max_scaled_difference"] = 0.
    receipt = {"sha256": _hash(path)}
    _report(
        run=tmp_path,
        fixed=fixed,
        trial=expected,
        records=records,
        native=native,
        last=last,
        receipt=receipt,
    )
    json_path = tmp_path / "fourier_covariance_scan.json"
    record = json.loads(json_path.read_text())
    del record["records"]["svd16"][str(REFERENCE_CAP)]
    json_path.write_text(json.dumps(record))
    sidecar = tmp_path / "fourier_covariance_scan.receipt.json"
    hashes = json.loads(sidecar.read_text())
    hashes["json_sha256"] = _hash(json_path)
    sidecar.write_text(json.dumps(hashes))
    assert not _completed(
        run=tmp_path,
        fixed=fixed,
        trial=expected,
        receipt=receipt,
        caps=caps,
        native=native,
        last=last,
    )


def test_svd_covariance_is_explicit_and_preserves_the_fkem_default():
    """Require a supported Gaussian model before building the covariance."""
    from cosmolike_notebook_utils.covariance.forecast import gaussian_model

    key = "nonlimber_lowrank_rank"
    defaults = {"nonlimber": True, "rsd": False, "ia": "none"}
    assert key not in gaussian_model(gaussian=defaults, nsource=2)
    for rank in (0, 1, 2, 16):
        model = dict(defaults, nonlimber_lowrank_rank=rank)
        actual = gaussian_model(gaussian=model, nsource=2)
        assert actual[key] == rank
    for invalid in (-1, 17, 2.5, True):
        model = dict(defaults, nonlimber_lowrank_rank=invalid)
        with pytest.raises(ValueError, match=key):
            gaussian_model(gaussian=model, nsource=2)
    for override in ({"rsd": True}, {"nonlimber": False}):
        model = dict(defaults, nonlimber_lowrank_rank=2)
        model.update(override)
        with pytest.raises(ValueError, match=key):
            gaussian_model(gaussian=model, nsource=2)
