"""Exercise profile settings, forecast comparison and saved matrix checks together."""

import json

import numpy as np
import pytest

from cosmolike_notebook_utils.covariance.accuracy import covariance_accuracy
from shared_test_units import covariance_fom as driver
from shared_test_units import covariance_profiles as profiles
from shared_test_units.tests.test_covariance_fom import (
    COORDINATE,
    JACOBIAN,
    MIXING,
    NAMES,
    ROWS,
)


def _inputs():
    """Return three test configurations with different grids and transfer ranges."""
    base = covariance_accuracy(ell_max=1000)
    base["cosmology"] = {"halofit_version": "mead2020", "mnu": 0.0}
    base["gaussian"] = {"ia": "none", "nonlimber": True}
    specifications = {}
    for index, name in enumerate(profiles.NAMES):
        specifications[name] = {
            "lmax": 800 + index * 500,
            "lmax_nonlimber": 100 + index * 20,
            "integration_accuracy_limber": 1 + index,
            "accuracyboost": 1 + index,
            "radial_boost": 2**index,
            "AccuracyBoost": 1.05 + index * 0.5,
            "k_per_logint": 10 + index * 20,
            "effective_kmax": 10 + index * 30,
        }
    return base, specifications


def test_table1_endpoints_and_halo_trials():
    """The measured endpoints must stay pinned before adding halo refinements."""
    native = {
        "accuracyboost": 1,
        "lmax": 65000,
        "lmax_nonlimber": 225,
        "nonlimber_accuracyboost": 1,
        "kmax_boltzmann": 5,
    }
    camb = {
        "halofit_version": "mead2020",
        "nnu": 3.046,
        "standard_neutrino_neff": 3.046,
        "lens_potential_accuracy": 1,
        "AccuracyBoost": 1.05,
        "k_per_logint": 10,
        "kmax": 10,
    }
    start = profiles.table1_controls(native=native, camb=camb)
    higher_native = dict(native, accuracyboost=3, lmax=200000, lmax_nonlimber=400,
                         kmax_boltzmann=40)
    higher_camb = dict(camb, AccuracyBoost=2, k_per_logint=50, kmax=50)
    end = profiles.table1_controls(native=higher_native, camb=higher_camb)
    expected = {}
    for key in start:
        expected[key] = (start[key], end[key])
    result = profiles.table1_profiles(
        start=start,
        end=end,
        expected=expected,
        midpoint_nonlimber=313,
        detailed_error=True,
    )
    assert tuple(result) == profiles.NAMES + profiles.HALO
    assert result["midpoint"]["lmax_nonlimber"] == 313
    assert result["postprocessing"]["effective_kmax"] == 120
    assert result["halo_128"]["integration_accuracy_halo"] == 1
    assert result["halo_256"]["integration_accuracy_halo"] == 2
    assert result["halo_128"]["radial_boost"] == result["postprocessing"]["radial_boost"]
    wrong = dict(expected, kmax=(10, 40))
    with pytest.raises(ValueError, match="kmax endpoints"):
        profiles.table1_profiles(
            start=start,
            end=end,
            expected=wrong,
            midpoint_nonlimber=313,
            detailed_error=True,
        )
    with pytest.raises(ValueError, match="CAMB model"):
        profiles.table1_controls(
            native=native,
            camb=dict(camb, halofit_version="takahashi"),
        )


def test_profile_grids():
    """Changing the final cutoff must preserve the original non-Gaussian grid."""
    base, specifications = _inputs()
    for name, spec in specifications.items():
        trial = profiles.resolve(original=base, profile=spec)
        grid = trial["ng_ell"]
        n = min(len(grid), len(base["ng_ell"]))
        np.testing.assert_array_equal(grid[:n], base["ng_ell"][:n])
        assert grid[-2] < spec["lmax"] <= grid[-1], name
        assert spec["lmax_nonlimber"] - 1 == trial["nonlimber_lmax"]
        assert 4096 * spec["radial_boost"] + 1 == trial["nonlimber_nchi"]
        assert base["radial_nquad"] == trial["radial_nquad"]
        assert trial["cosmology"]["explicit_accuracy"]
        assert trial["cosmology"]["kmax"] == spec["effective_kmax"]
    assert "explicit_accuracy" not in base["cosmology"]


def test_fixed_band_grid_and_redshift_refinement():
    """A separate clustering cutoff cannot truncate the covariance bands."""
    base, specifications = _inputs()
    case = dict(
        specifications["mcmc"],
        lmax=base["ell_max"],
        nonlimber_lmax=base["nonlimber_lmax"],
        pk_z_refinement=2,
    )
    trial = profiles.resolve(original=base, profile=case)
    assert trial["nonlimber_lmax"] == base["nonlimber_lmax"]
    assert trial["cosmology"]["pk_z_refinement"] == 2
    assert "pk_z_refinement" not in base["cosmology"]
    with pytest.raises(ValueError, match="Fourier covariance grid"):
        profiles.resolve(original=base, profile=dict(case, nonlimber_lmax=50))


def test_same_path_changed_mask(tmp_path):
    """An in-place change to a scale cut invalidates the old derivative plan."""
    dataset = tmp_path / "survey.dataset"
    fields = (
        "data_file",
        "cov_file",
        "mask_file",
        "nz_source_file",
        "nz_lens_file",
    )
    lines = []
    for field in fields:
        lines.append(f"{field} = {field}.txt")
        (tmp_path / (field + ".txt")).write_text("0 1\n1 1\n")
    dataset.write_text("\n".join(lines) + "\n")
    before = driver._dataset_hashes(dataset)
    (tmp_path / "mask_file.txt").write_text("0 1\n1 0\n")
    after = driver._dataset_hashes(dataset)
    assert before["dataset"] == after["dataset"]
    assert before["mask_file"] != after["mask_file"]


def _archives(run, include_halo=False):
    """Write four-row covariances with one shared derivative archive."""
    base, specifications = _inputs()
    if include_halo:
        for level, name in enumerate(profiles.HALO, start=1):
            specifications[name] = dict(
                specifications["postprocessing"], integration_accuracy_halo=level,
            )
    matrices = run / "matrices"
    derivatives = run / "derivatives"
    matrices.mkdir()
    derivatives.mkdir()
    definitions = {}
    for name, spec in specifications.items():
        trial = profiles.resolve(original=base, profile=spec)
        definitions[name] = profiles.controls(settings=trial)
    plan = run / "plan.json"
    driver._save(plan, {"profiles": specifications, "trials": definitions})
    archive = derivatives / "fisher.npz"
    np.savez(
        file=archive,
        rows=np.arange(4),
        names=NAMES,
        derivatives=JACOBIAN,
        gaussian_width=np.full(4, np.nan),
    )
    ids = {
        "derivatives": driver._hash(archive),
        "plan": driver._hash(plan),
    }
    layout = {
        "size": 4,
        "space": "real",
        "native_rows": [0, 1, 2, 3],
        "covariance_rows": [3, 0, 2, 1],
        "observables": ROWS.tolist(),
        "coordinate": COORDINATE.tolist(),
    }
    driver._save(
        derivatives / "inputs.json",
        {"run": ids["plan"], "sha256": ids["derivatives"], "layout": layout},
    )
    for i, name in enumerate(specifications):
        actual = json.loads(json.dumps(definitions[name]))
        spec = specifications[name]
        actual["cosmology"]["accuracy_record"] = {
            "AccuracyBoost": spec["AccuracyBoost"],
            "k_per_logint": spec["k_per_logint"],
            "kmax": spec["effective_kmax"],
            "nnu": 3.046,
            "halofit_version": "mead2020",
            "max_eta_k": 18000.0,
        }
        shape = MIXING @ MIXING.T
        gaussian = 0.75 * min(1 + i, 3) * shape
        ssc = 0.125 * (1 + i) * shape
        cng = 0.125 * (1 + i) * shape
        path = matrices / (name + ".npz")
        np.savez(
            file=path,
            gaussian=gaussian,
            ssc=ssc,
            cng=cng,
            total=gaussian + ssc + cng,
            rows=ROWS,
            coordinate=COORDINATE,
            settings_json=json.dumps(actual),
        )
        receipt = dict(ids)
        receipt.update(
            trial=definitions[name],
            seconds=3.0,
            setup_s=1.0,
            matrix_s=2.0,
            sha256=driver._hash(path),
        )
        driver._save(path.with_suffix(".json"), receipt)
    return specifications


def test_advisory_report(tmp_path):
    """A large change must be reported without selecting a profile or failing."""
    specs = _archives(tmp_path)
    assert 0 == driver.compare(run=tmp_path, profiles=specs)
    record = json.loads((tmp_path / "convergence.json").read_text())
    assert record["advisory"] and "selected" not in record
    assert 3 == len(record["comparisons"])
    assert 1 < record["comparisons"]["mcmc__postprocessing"]["largest_percent"]
    assert 10000 == record["diagnostics"]["n_mocks"]
    assert 6 == len(record["diagnostics"]["swaps"])
    assert 4 == len((tmp_path / "convergence.tsv").read_text().splitlines())
    assert "postprocessing" in (tmp_path / "convergence.md").read_text()


def test_halo_report_and_placement(tmp_path):
    """Compare each pair within a ladder and build each trial only once."""
    specs = _archives(tmp_path, include_halo=True)
    for size in range(1, 6):
        jobs = []
        for rank in range(size):
            tasks = profiles.assigned_trials(profiles=specs, rank=rank, size=size)
            if rank == 0 and size > 1:
                assert tasks == ("halo_256",)
            jobs.extend(tasks)
        assert sorted(jobs) == sorted(specs)
    assert 0 == driver.compare(run=tmp_path, profiles=specs)
    result = json.loads((tmp_path / "convergence.json").read_text())
    noise = result["diagnostics"]
    assert result["advisory"] and "selected" not in result
    assert set(result["metrics"]) == set(noise["originals"]) == set(specs)
    assert noise["truth"] == "postprocessing"
    assert (noise["seed"], noise["n_mocks"]) == (137, 10000)
    assert len(noise["swaps"]) == 10
    assert len(result["comparisons"]) == 6
    for pair in ("postprocessing__halo_128", "postprocessing__halo_256",
                 "halo_128__halo_256"):
        assert result["comparisons"][pair]["largest_percent"] > 0
        assert pair in noise["original_pairs"]
    for name in profiles.HALO:
        assert f"gaussian_from_{name}" not in noise["swaps"]
        for term in ("ssc", "cng"):
            assert noise["swaps"][f"{term}_from_{name}"]["status"] == "valid"
    assert len((tmp_path / "convergence.tsv").read_text().splitlines()) == 6
    assert "halo_128 to halo_256" in (tmp_path / "convergence.md").read_text()


def test_joint_null_bins_preserve_fisher_and_paired_noise(tmp_path):
    """Insert a null bin before a count and verify every observable after it."""
    specs = _archives(tmp_path, include_halo=True)
    report = tmp_path / "convergence.json"
    inputs = tmp_path / "derivatives/inputs.json"
    record = json.loads(inputs.read_text())
    layout = record["layout"]
    layout["covariance_rows"] = list(range(4))
    driver._save(inputs, record)
    assert driver.compare(run=tmp_path, profiles=specs) == 0
    expected = json.loads(report.read_text())

    # Counts sit inside the full joint vector. The second row here
    # represents the exact zero at the end of a localized lensing block.
    valid = [0, 2, 3, 4]
    layout.update(
        size=5, valid_indices=valid, native_rows=valid,
        two_point_positions=[0, 1, 3, 4], count_positions=[2],
    )
    archive = tmp_path / "derivatives/fisher.npz"
    with np.load(archive, allow_pickle=False) as saved:
        jacobian = dict(saved)
    jacobian["rows"] = valid
    np.savez(archive, **jacobian)
    record["sha256"] = driver._hash(archive)
    driver._save(inputs, record)
    for name in specs:
        path = tmp_path / "matrices" / (name + ".npz")
        with np.load(path, allow_pickle=False) as saved:
            data = dict(saved)
        for key in ("total", "gaussian", "ssc", "cng"):
            full = np.zeros((5, 5))
            full[np.ix_(valid, valid)] = data[key]
            data[key] = full
        for key in ("valid_indices", "two_point_positions", "count_positions"):
            data[key] = layout[key]
        np.savez(path, **data)
        receipt = path.with_suffix(".json")
        metadata = json.loads(receipt.read_text())
        metadata.update(sha256=driver._hash(path), derivatives=record["sha256"])
        driver._save(receipt, metadata)

    assert driver.compare(run=tmp_path, profiles=specs) == 0
    actual = json.loads(report.read_text())
    assert actual["metrics"] == expected["metrics"]
    assert actual["diagnostics"] == expected["diagnostics"]

    # A cancellation between components must not hide a nonzero null row.
    data["ssc"][1, 1] = 1
    data["cng"][1, 1] = -1
    with pytest.raises(ValueError, match="null"):
        driver.validate_matrix(matrices=data, layout=layout)


def test_reject_changed_gaussian_with_consistent_receipt(tmp_path):
    """A halo-only trial must leave G unchanged, even if total and hashes agree."""
    specs = _archives(tmp_path, include_halo=True)
    path = tmp_path / "matrices/halo_128.npz"
    with np.load(path, allow_pickle=False) as saved:
        arrays = dict(saved)
    arrays["gaussian"] *= 1.01
    arrays["total"] = arrays["gaussian"] + arrays["ssc"] + arrays["cng"]
    np.savez(file=path, **arrays)
    receipt = json.loads(path.with_suffix(".json").read_text())
    receipt["sha256"] = driver._hash(path)
    driver._save(path.with_suffix(".json"), receipt)
    with pytest.raises(ValueError, match="fixed Gaussian"):
        driver.compare(run=tmp_path, profiles=specs)


def test_reject_mixed_controls_and_incomplete_halo_pair(tmp_path):
    """Changing angular integration or losing an endpoint confounds the comparison."""
    _archives(tmp_path, include_halo=True)
    trials = json.loads((tmp_path / "plan.json").read_text())["trials"]
    trials["halo_256"]["angle_nquad"] *= 2
    with pytest.raises(ValueError, match="angle_nquad"):
        profiles.check_halo_controls(trials=trials)
    del trials["halo_256"]
    with pytest.raises(ValueError, match="Incomplete"):
        profiles.check_halo_controls(trials=trials)


def test_stale_profile_and_camb(tmp_path):
    """Reject changed grids and CAMB drift even with an updated archive hash."""
    specs = _archives(tmp_path)
    with pytest.raises(ValueError, match="profiles differ"):
        driver.compare(run=tmp_path, profiles={})
    path = tmp_path / "matrices/mcmc.npz"
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    actual = json.loads(str(arrays["settings_json"]))
    actual["cosmology"]["accuracy_record"]["kmax"] *= 4
    arrays["settings_json"] = json.dumps(actual)
    np.savez(file=path, **arrays)
    receipt = json.loads(path.with_suffix(".json").read_text())
    receipt["sha256"] = driver._hash(path)
    driver._save(path.with_suffix(".json"), receipt)
    with pytest.raises(ValueError, match="CAMB kmax"):
        driver.compare(run=tmp_path, profiles=specs)


def test_correlated_columns_produce_a_symmetric_marginal_plane():
    """Two nearly dependent directions still have a resolved forecast.

    The last two columns are a sum and difference of the first two, with
    a small independent contribution in different rows. Compare the
    resulting marginal covariance to an independent QR factorization.
    """
    from shared_test_units.covariance_metrics import forecast_metrics

    jacobian = np.array([
        [0., 6., 6., -6.],
        [6., -1., 5.125, 7.],
        [2., -1., 1., 3.125],
        [-5., 1., -4., -6.],
        [-5., -7., -12., 2.],
        [7., 6., 13., 1.],
    ])
    result = forecast_metrics(
        total=np.eye(6),
        rows=np.arange(6),
        derivatives=jacobian,
        names=NAMES,
        gaussian_width=np.full(4, np.nan),
    )
    _, triangular = np.linalg.qr(jacobian)
    inverse = np.linalg.solve(triangular, np.eye(4))
    transform = np.array([[1., 0.], [-1., 1.]])
    dark = transform @ inverse[2:]
    actual = np.asarray(result["marginal"]["w0_wa"])
    np.testing.assert_array_equal(actual, actual.T)
    np.testing.assert_allclose(actual, dark @ dark.T, rtol=1.e-9)
