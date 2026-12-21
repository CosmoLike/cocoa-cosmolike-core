"""Check how covariance inputs become forecasts and Fourier cap decisions.

How to read this module
-----------------------

Read the CAMB checks first for the applied theory settings and redshift grids.
The diagnostics, FoM, metrics, and profiles sections then use small matrices
to check covariance comparisons and Fisher forecasts. The Fourier cap and
covariance scan sections test which angular multipoles enter a calculation;
the bounded native section checks prior-limited covariance draws. The matrix
tests use synthetic numbers so a failure isolates algebra rather than a
change in a survey likelihood. The CAMB test runs a real theory calculation.

Glossary: C is a data covariance, and its inverse weights residuals by their
noise and correlation. J is the change of each prediction with a parameter;
F = J^T C^-1 J is the Fisher matrix and estimates parameter uncertainty.
A receipt is a small record of settings and file fingerprints used to
reject out-of-date results. A SHA-256 digest is a fingerprint of exact
file bytes.
``tmp_path`` is a private directory supplied by pytest; ``capsys`` catches
printed output. ``pytest.raises(Error, match=...)`` passes only when the
enclosed call raises that error with matching message text.

From the Cocoa directory, run one example with::

  python -B external_modules/code/cosmolike_core/shared_test_units/worker_process.py \
    -m pytest -o addopts= -p no:cacheprovider -q \
    external_modules/code/cosmolike_core/shared_test_units/tests/test_covariance_and_fourier.py \
    -k completed_scan
"""

import json
import os
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from cosmolike_notebook_utils.camb_cosmology import (
    _camb_accuracy_values,
    _validate_explicit_camb_accuracy,
    get_camb_cosmology,
)
from cosmolike_notebook_utils import caches, fisher
from cosmolike_notebook_utils.covariance.kernels import angular_rule, covariance_accuracy
from cosmolike_notebook_utils.covariance.survey import (
    _check_observable_field_types,
    _survey_covariance,
    _survey_gaussian,
)
from shared_test_units import covariance_fom_and_checks as driver
from shared_test_units.covariance_fom_and_checks import (
    TRIALS,
    _hash,
    assignments,
    compare,
    controls,
    diagnostics,
    forecast_metrics,
    metric_shifts,
)
from shared_test_units.fourier_scans import (
    CAPS,
    REFERENCE_CAP,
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
    cap_setting,
    score_components,
    summarize_scores,
)
from shared_test_units.fisher import _bounded_native_covariance

# ---------------------------------------------------------------------------
# covariance camb
# ---------------------------------------------------------------------------



def _cosmology():
    """Return inputs with separate CAMB and projection accuracy controls."""
    # Pin CAMB separately from CosmoLike so a changed theory boost is visible.
    return {
        'omegam': 0.3,
        'omegab': 0.05,
        'H0': 70.0,
        'ns': 0.965,
        'As_1e9': 2.1,
        'w': -1.0,
        'w0pwa': -1.0,
        'mnu': 0.06,
        'non_linear_emul': 2,
        'AccuracyBoost': 1.0,
        'CAMBAccuracyBoost': 1.05,
        'CLAccuracyBoost': 1.0,
        'k_per_logint': 10,
        'kmax': 10.0,
        'halofit_version': 'mead2020',
        'lens_potential_accuracy': 1.0,
        'explicit_accuracy': True,
    }


def test_explicit_accuracy_receipt_comes_from_camb_results():
    """Check the CAMB settings actually used and CosmoLike's table grids.

    The returned tuple is the one passed to the compiled likelihood. The
    recorded settings must come from CAMB's result rather than merely repeat
    the request; a changed default or rescaled boost would then be visible.
    """
    receipt = {}
    arrays = get_camb_cosmology(**_cosmology(), accuracy_record=receipt)

    # The first eight entries are grids or table values; entry 8 is the
    # neutrino density and entry 9 is the cold-matter-plus-baryon spectrum.
    assert len(arrays) == 10
    assert all(isinstance(value, np.ndarray) for value in arrays[:8])
    assert isinstance(arrays[8], float)
    assert isinstance(arrays[9], np.ndarray)
    # CosmoLike uses a dense 1D distance grid for its galaxy kernels, while
    # matter power uses a coarser 2D (z, k) grid. Growth shares the distance
    # nodes only through the final power-grid redshift.
    power_z = arrays[1]
    growth_z = arrays[5]
    distance_z = arrays[6]
    # At unit CosmoLike boost: 1667 nodes before z=5, 500 through z=50.1,
    # and 125 near recombination (z=1070..1100). The break is intentional.
    assert 1667 + 500 + 125 == distance_z.size
    assert np.all(np.diff(distance_z) > 0.0)
    assert 5.0 == distance_z[1667]
    assert np.max(np.diff(distance_z[:1668])) <= 0.003
    assert distance_z[1668] - distance_z[1667] > 0.003
    np.testing.assert_array_equal(growth_z, distance_z[distance_z <= power_z[-1]])
    # The power grid has 175 intervals of 1/35 up to z=5, then 34 intervals
    # out to the emulator's z=49.99 endpoint; the shared boundary adds 1 node.
    assert 210 == power_z.size
    assert 5.0 == power_z[175]
    assert 49.99 == power_z[-1]
    np.testing.assert_allclose(np.diff(power_z[:176]), 1.0 / 35.0)
    np.testing.assert_allclose(np.diff(power_z[175:]), (49.99 - 5.0) / 34)
    for index in (2, 3, 9):
        # Each spectrum has one value for every (k, z) grid position.
        assert arrays[0].size * power_z.size == arrays[index].size
    # max_eta_k=18000 follows lens_potential_accuracy=1 in the pinned CAMB
    # controls; nnu=3.046 is Cocoa's explicit neutrino setting.
    assert set(receipt) == {
        'AccuracyBoost',
        'lAccuracyBoost',
        'k_per_logint',
        'kmax',
        'nnu',
        'halofit_version',
        'max_eta_k',
    }
    assert receipt['AccuracyBoost'] == pytest.approx(1.05)
    assert receipt['lAccuracyBoost'] == pytest.approx(1.0)
    assert receipt['k_per_logint'] == 10
    assert receipt['kmax'] == pytest.approx(10.0)
    assert receipt['nnu'] == pytest.approx(3.046)
    assert receipt['halofit_version'] == 'mead2020'
    assert receipt['max_eta_k'] == pytest.approx(18000.0)


@pytest.mark.parametrize(
    ('boost', 'k_density', 'kmax'),
    [(1.05, 10, 10.0), (1.525, 30, 45.0), (2.0, 50, 120.0)],
)
def test_three_profile_parameters_are_not_rescaled(
    boost,  # CAMB accuracy multiplier
    k_density,  # transfer samples per log interval
    kmax,  # maximum wavenumber in inverse Mpc
):
    """Reject applying the CAMB multiplier twice when resolving driver."""
    # Check all three profile controls after CAMB parameter construction and readback.
    import camb

    pars = camb.set_params(
        H0=70.0,
        ombh2=0.0245,
        omch2=0.1225,
        mnu=0.06,
        nnu=3.046,
        standard_neutrino_neff=3.046,
        halofit_version='mead2020',
        lmax=10,
        AccuracyBoost=boost,
        lens_potential_accuracy=1.0,
        k_per_logint=k_density,
        kmax=kmax,
    )
    pars.set_matter_power(
        redshifts=[0.0, 1.0],
        kmax=kmax,
        k_per_logint=k_density,
        silent=True,
    )
    expected = {
        'AccuracyBoost': boost,
        'k_per_logint': k_density,
        'kmax': kmax,
        'nnu': 3.046,
        'halofit_version': 'mead2020',
        'max_eta_k': 18000.0,
    }
    actual = _camb_accuracy_values(pars)
    _validate_explicit_camb_accuracy(actual, expected, 'parameters')
    assert actual['k_per_logint'] == k_density
    assert actual['kmax'] == kmax

    pars.Transfer.kmax = kmax + 1.0
    with pytest.raises(ValueError, match='kmax'):
        _validate_explicit_camb_accuracy(
            _camb_accuracy_values(pars), expected, 'parameters'
        )


@pytest.mark.parametrize("controls", [
    {"non_linear_emul": True},
    {"non_linear_emul": 3},
    {"explicit_accuracy": False, "camb_grid_reference_boost": 1.5},
    {"k_per_logint": 2.5},
    {"lAccuracyBoost": np.inf},
    {"pk_z_refinement": True},
    {"mnu": -1.},
    {"omegam": np.nan},
    {"H0": 0.},
    {"CLAccuracyBoost": 0.39},
    {"lens_potential_accuracy": -1.},
])
def test_invalid_camb_grids_and_nonlinear_choices(controls):
    """Bad model choices and nonpositive scaled grids stop before CAMB."""
    options = _cosmology()
    options.update(controls)
    with pytest.raises(ValueError, match=(
        "non_linear_emul|k_per_logint|lAccuracyBoost|pk_z_refinement|mnu|omegam|H0|"
        "table boost|lens_potential_accuracy"
    )):
        get_camb_cosmology(**options)


@pytest.mark.parametrize('record', [{'already': 1}, [], 1])
def test_accuracy_receipt_requires_fresh_dict(record):
    """Reject an occupied receipt before overwriting recorded settings."""
    # An occupied record could mix settings from two independent CAMB calls.
    with pytest.raises(ValueError, match='fresh empty dict'):
        get_camb_cosmology(**_cosmology(), accuracy_record=record)


# ---------------------------------------------------------------------------
# covariance diagnostics
# ---------------------------------------------------------------------------
# Check paired covariance diagnostics on small synthetic matrices.





def _inputs():
    """Build full matrices with one excluded row and four Fisher directions.

    The retained indices are deliberately out of order. Identity derivatives
    resolve all four sampled parameters without a prior, while each covariance
    term remains visible to a one-component replacement.

    Returns:
      (components, rows, derivatives, names, widths) for five full rows and
      four retained rows, in dimensionless synthetic units.
    """
    # Out-of-order retained rows expose a covariance or derivative permutation.
    identity = np.eye(5)
    components = {}
    for profile, scale in (("mcmc", 1.5), ("midpoint", 1.2),
                           ("postprocessing", 1.0)):
        gaussian = 0.8 * scale * identity
        ssc = 0.15 * scale * identity
        cng = 0.05 * scale * identity
        components[profile] = {
            "gaussian": gaussian,
            "ssc": ssc,
            "cng": cng,
            "total": gaussian + ssc + cng,
        }
    rows = np.array([4, 1, 3, 0])
    derivatives = np.eye(4)
    names = ["As_1e9", "omegam", "w", "w0pwa"]
    widths = np.full(4, np.nan)
    return components, rows, derivatives, names, widths


def test_paired_truth_and_component_swaps():
    """Check scaled chi-square, both pair directions and valid swap shifts.

    A 1.5-scaled MCMC covariance must divide every reference quadratic form
    by 1.5. Its larger PTE can only reverse a reference rejection into an
    acceptance. Repeating the seeded calculation must reproduce the record.
    """
    # With C scaled by 1.5, the same residual has chi^2 divided by 1.5.
    components, rows, derivatives, names, widths = _inputs()
    result = diagnostics(
        components=components,
        rows=rows,
        derivatives=derivatives,
        names=names,
        gaussian_width=widths,
        n_mocks=600,
        seed=19,
    )
    reference = result["originals"]["postprocessing"]["gof"]
    mcmc = result["originals"]["mcmc"]["gof"]
    assert result["degrees_of_freedom"] == 4
    assert result["expected_truth_chi2"] == {"mean": 4, "variance": 8}
    assert mcmc["chi2"]["mean"] == pytest.approx(reference["chi2"]["mean"] / 1.5)
    assert mcmc["chi2"]["variance"] == pytest.approx(
        reference["chi2"]["variance"] / 1.5**2
    )
    assert sum(reference["pte"]["histogram_counts"]) == 600
    assert set(result["original_pairs"]) == {
        "mcmc__midpoint", "mcmc__postprocessing", "midpoint__postprocessing"
    }
    for cutoff in ("0.05", "0.01"):
        truth_to_mcmc = mcmc["crossings_vs_truth"][cutoff]
        assert truth_to_mcmc["first_accept_second_reject_count"] == 0
        if "0.05" == cutoff:
            assert truth_to_mcmc["first_reject_second_accept_count"] > 0
        mcmc_to_truth = result["original_pairs"]["mcmc__postprocessing"][cutoff]
        assert mcmc_to_truth["first_reject_second_accept_count"] == 0
        assert (mcmc_to_truth["first_accept_second_reject_count"]
                == truth_to_mcmc["first_reject_second_accept_count"])
    assert len(result["swaps"]) == 6
    mixed = result["swaps"]["gaussian_from_mcmc"]
    assert mixed["status"] == "valid"
    assert mixed["shifts"]["fom"]["As_Om_lcdm"] < 0.0
    assert mixed["gof"]["chi2"]["mean"] < reference["chi2"]["mean"]
    assert json.dumps(result, allow_nan=False) == json.dumps(
        diagnostics(
            components=components,
            rows=rows,
            derivatives=derivatives,
            names=names,
            gaussian_width=widths,
            n_mocks=600,
            seed=19,
        ),
        allow_nan=False,
    )


def test_indefinite_swap_keeps_valid_endpoints():
    """Flag an indefinite replacement while retaining all original GOFs.

    The source SSC offsets its weaker Gaussian first diagonal entry, so its
    own total is positive. Replacing only that Gaussian term leaves a
    negative mixed diagonal and must never reach a Fisher inverse.
    """
    # Each endpoint is positive, but replacing only G leaves 0.2 - 0.5 < 0.
    components, rows, derivatives, names, widths = _inputs()
    identity = np.eye(5)
    negative_term = np.diag([-0.5, 0.0, 0.0, 0.0, 0.0])
    components["postprocessing"] = {
        "gaussian": identity,
        "ssc": np.zeros((5, 5)),
        "cng": negative_term,
        "total": identity + negative_term,
    }
    weaker_gaussian = np.diag([0.2, 1.0, 1.0, 1.0, 1.0])
    source_ssc = np.diag([1.0, 0.0, 0.0, 0.0, 0.0])
    components["mcmc"] = {
        "gaussian": weaker_gaussian,
        "ssc": source_ssc,
        "cng": negative_term,
        "total": weaker_gaussian + source_ssc + negative_term,
    }
    result = diagnostics(
        components=components,
        rows=rows,
        derivatives=derivatives,
        names=names,
        gaussian_width=widths,
        n_mocks=40,
        seed=7,
    )
    failed = result["swaps"]["gaussian_from_mcmc"]
    assert failed["status"] == "invalid"
    assert failed["forecast"] is None
    assert failed["gof"] is None
    assert "positive diagonal" in failed["reason"]
    assert set(result["originals"]) == {"mcmc", "midpoint", "postprocessing"}
    assert result["swaps"]["ssc_from_mcmc"]["status"] == "valid"
    json.dumps(result, allow_nan=False)


def test_mock_count_is_validated():
    """Reject a Boolean count before drawing any noise.

    Boolean values satisfy Python's integer type test but do not specify a
    meaningful number of covariance realizations.
    """
    # Python treats True as integer one, so this validates the count's meaning.
    components, rows, derivatives, names, widths = _inputs()
    with pytest.raises(ValueError, match="positive integer"):
        diagnostics(
            components=components,
            rows=rows,
            derivatives=derivatives,
            names=names,
            gaussian_width=widths,
            n_mocks=True,
        )


# ---------------------------------------------------------------------------
# covariance fom
# ---------------------------------------------------------------------------
# Check covariance convergence records without evaluating a cosmological model.
#
# A fixed four-row data-vector Jacobian and four covariance archives exercise the
# same file reader used after a survey covariance run. The test computes the full
# Fisher matrix independently, including a Gaussian prior and the likelihood's
# retained-row order. All archives live in a temporary directory.






# Four distinct rows make a changed row order visible to the Fisher calculation.
ROWS = np.array([[0, 2, 2], [1, 2, 2], [2, 0, 2], [3, 0, 0]])
# The two angular coordinates give the saved row labels their physical role.
COORDINATE = np.array([2.0, 8.0])
NAMES = np.array(["As_1e9", "omegam", "w", "w0pwa"])
JACOBIAN = np.array([
    [1.0, 0.2, 0.0, 0.1],
    [0.1, 1.1, 0.2, 0.0],
    [0.0, 0.1, 1.2, 0.3],
    [0.2, 0.0, 0.1, 1.3],
])
MIXING = np.array([
    [1.3, 0.0, 0.0, 0.0],
    [0.2, 1.2, 0.0, 0.0],
    [0.1, 0.1, 1.4, 0.0],
    [0.0, 0.2, 0.1, 1.1],
])


def _digest(path):
    """Return the SHA-256 digest used by the production file receipts.

    Arguments:
      path = path to an existing archive or plan.

    Returns:
      Lowercase hexadecimal digest of the exact file bytes.
    """
    # The receipt hashes exact archive bytes, including array metadata.
    return sha256(path.read_bytes()).hexdigest()


def _write_json(path, record):
    """Save a small receipt with the same JSON representation as the runner.

    Arguments:
      path   = destination path inside the temporary run.
      record = JSON-compatible mapping of resolved inputs.

    Returns:
      Nothing. The destination is replaced.
    """
    # A deterministic JSON encoding lets the receipt's digest be reproduced.
    path.write_text(json.dumps(record, allow_nan=False) + "\n")


def _run(
    folder,  # temporary directory holding the complete synthetic run
    factors=None,  # covariance scale by trial name
    widths=None,  # Gaussian-prior widths by derivative column
):
    """Write the four matrix archives and one fixed Fisher archive.

    Covariance scale is the only difference among trials. A diagonal prior
    is recorded in the Fisher archive so the comparison must use the saved
    width rather than a current default. Every receipt binds its matrix to
    both the plan and the derivative archive by SHA-256.

    Arguments:
      folder  = empty temporary run directory.
      factors = optional mapping from trial name to positive covariance scale.
      widths  = four prior widths; NaN means no Gaussian prior.

    Returns:
      Path to the synthetic run folder. Writes plan, derivatives, matrices,
      and all receipts beneath it.
    """

    # Trial factors change only covariance scale, leaving the plan and derivatives fixed.
    if factors is None:
        factors = {
            "default": 1.0,
            "quadrature": 1.002,
            "tables": 1.003,
            "both": 1.004,
        }
    if widths is None:
        widths = np.array([np.nan, np.nan, np.nan, 0.8])

    # Write one synthetic plan with separate derivative and matrix archives.
    run = Path(folder)
    derivative_dir = run / "derivatives"
    matrix_dir = run / "matrices"
    derivative_dir.mkdir(parents=True)
    matrix_dir.mkdir()
    plan = run / "plan.json"
    _write_json(plan, {"project": "toy", "trials": TRIALS})

    # The layout fixes both observable labels and the native row permutation.
    layout = {
        "size": 4,
        "space": "real",
        "native_rows": [0, 1, 2, 3],
        "covariance_rows": [3, 0, 2, 1],
        "observables": ROWS.tolist(),
        "coordinate": COORDINATE.tolist(),
    }

    # The Fisher archive carries derivative columns and the saved Gaussian prior widths.
    fisher = derivative_dir / "fisher.npz"
    np.savez(
        file=fisher,
        rows=np.arange(4),
        derivatives=JACOBIAN,
        names=NAMES,
        gaussian_width=widths,
    )

    # Receipts bind every archive to the exact plan and derivative bytes.
    derivative_hash = _digest(fisher)
    plan_hash = _digest(plan)
    _write_json(derivative_dir / "inputs.json", {
        "layout": layout,
        "sha256": derivative_hash,
        "run": plan_hash,
    })

    # All trials share a positive-definite base covariance before scaling.
    base = MIXING @ MIXING.T

    # Each trial changes total amplitude while retaining the same component fractions.
    for trial, controls in TRIALS.items():
        total = factors[trial] * base
        gaussian = 0.8 * total
        ssc = 0.15 * total
        cng = total - gaussian - ssc
        archive = matrix_dir / (trial + ".npz")
        settings = {
            "accuracy_boost": controls[0],
            "integration_accuracy": controls[1],
        }

        # The matrix archive stores every component under the same row ordering.
        np.savez(
            file=archive,
            rows=ROWS,
            coordinate=COORDINATE,
            gaussian=gaussian,
            ssc=ssc,
            cng=cng,
            total=total,
            settings_json=json.dumps(settings),
        )

        # The sidecar receipt binds this matrix to its plan and Fisher archive.
        _write_json(archive.with_suffix(".json"), {
            "trial": controls,
            "seconds": 1.0,
            "sha256": _digest(archive),
            "derivatives": derivative_hash,
            "plan": plan_hash,
        })

    # The caller uses this folder as a complete synthetic run.
    return run


def _rewrite_matrix(
    run,  # synthetic run root
    trial,  # matrix archive to alter
    changes,  # replacement archive fields
):
    """Replace archive fields while keeping its receipt digest current.

    This separates validation of archive content from the earlier digest
    check: a corrupt matrix cannot pass merely because its receipt matches.

    Arguments:
      run     = synthetic run root.
      trial   = one of the four saved trial names.
      changes = mapping of replacement NumPy archive fields.

    Returns:
      Nothing. Replaces one archive and its receipt.
    """
    archive = run / "matrices" / (trial + ".npz")
    with np.load(archive, allow_pickle=False) as data:
        fields = {name: data[name] for name in data.files}
    fields.update(changes)
    np.savez(file=archive, **fields)
    receipt_path = archive.with_suffix(".json")
    receipt = json.loads(receipt_path.read_text())
    receipt["sha256"] = _digest(archive)
    _write_json(receipt_path, receipt)


def test_compare_files_use_full_fisher_and_prior(tmp_path):
    """The saved forecast agrees with a direct full-Fisher inverse."""
    # A prior adds 1/width^2 to F before any parameter covariance is inverted.
    run = _run(tmp_path / "case")
    assert 0 == compare(run)
    result = json.loads((run / "convergence.json").read_text())
    assert "default" == result["selected"]
    assert set(TRIALS) == set(result["metrics"])
    active = [3, 0, 2, 1]
    for trial, metrics in result["metrics"].items():
        with np.load(run / "matrices" / (trial + ".npz")) as archive:
            covariance = archive["total"][np.ix_(active, active)]
        fisher = JACOBIAN.T @ np.linalg.solve(covariance, JACOBIAN)
        fisher[3, 3] += 1.0 / 0.8 ** 2
        parameter_covariance = np.linalg.inv(fisher)
        dark = parameter_covariance[np.ix_([2, 3], [2, 3])]
        projection = np.array([[1.0, 0.0], [-1.0, 1.0]])
        dark = projection @ dark @ projection.T
        free_amplitude = parameter_covariance[:2, :2]
        lcdm = np.linalg.inv(fisher[:2, :2])
        np.testing.assert_allclose(metrics["marginal"]["w0_wa"], dark)
        np.testing.assert_allclose(metrics["marginal"]["As_Om_w0wa"],
                                   free_amplitude)
        np.testing.assert_allclose(metrics["marginal"]["As_Om_lcdm"], lcdm)
        for index, name in enumerate(NAMES):
            np.testing.assert_allclose(metrics["sigma"][name],
                                       np.sqrt(parameter_covariance[index, index]))
        for target, plane in metrics["marginal"].items():
            expected = 1.0 / np.sqrt(np.linalg.det(plane))
            np.testing.assert_allclose(metrics["fom"][target], expected)


@pytest.mark.parametrize("field,value", [
    ("rows", ROWS[[1, 0, 2, 3]]),
    ("coordinate", COORDINATE[::-1]),
    ("settings_json", json.dumps({"accuracy_boost": 2, "integration_accuracy": 1})),
])
def test_compare_rejects_swapped_metadata(tmp_path, field, value):
    """Matching hashes cannot conceal wrong row, bin, or control labels."""
    # The same numbers in a different row order describe a different forecast.
    run = _run(tmp_path / "case")
    _rewrite_matrix(run=run, trial="default", changes={field: value})
    with pytest.raises((AssertionError, ValueError)):
        compare(run)


def test_compare_rejects_changed_prior_and_stale_digest(tmp_path):
    """A changed Fisher prior or a matrix without its receipt is rejected."""
    # Changing the prior changes F even when every covariance entry is fixed.
    run = _run(tmp_path / "case")
    archive = run / "derivatives" / "fisher.npz"
    with np.load(archive, allow_pickle=False) as data:
        fields = {name: data[name] for name in data.files}
    fields["gaussian_width"] = np.array([np.nan, np.nan, np.nan, 0.4])
    np.savez(file=archive, **fields)
    with pytest.raises(ValueError, match="Derivative archive"):
        compare(run)
    run = _run(tmp_path / "other")
    receipt = run / "matrices" / "default.json"
    record = json.loads(receipt.read_text())
    record["sha256"] = "0" * 64
    _write_json(receipt, record)
    with pytest.raises(ValueError, match="Outdated or damaged"):
        compare(run)


def test_compare_rejects_incomplete_or_mixed_output(tmp_path):
    """All four complete matrices must belong to the same derivative run."""
    # Four refinements must share one derivative plan for FoM shifts to be comparable.
    run = _run(tmp_path / "case")
    (run / "matrices" / "both.npz").unlink()
    with pytest.raises(FileNotFoundError):
        compare(run)
    run = _run(tmp_path / "other")
    receipt = run / "matrices" / "tables.json"
    record = json.loads(receipt.read_text())
    record["plan"] = "0" * 64
    _write_json(receipt, record)
    with pytest.raises(ValueError, match="Outdated or damaged"):
        compare(run)


def test_compare_rejects_bad_component_sum_and_full_matrix(tmp_path):
    """Even a cut row must belong to a physical, complete full covariance."""
    # A selected-row cut cannot excuse an unphysical full survey covariance.
    run = _run(tmp_path / "case")
    _rewrite_matrix(run=run, trial="default", changes={"ssc": np.zeros((4, 4))})
    with pytest.raises(AssertionError):
        compare(run)
    run = _run(tmp_path / "other")
    bad = np.eye(4)
    bad[0, 1] = 2.0
    bad[1, 0] = 2.0
    _rewrite_matrix(run=run, trial="default", changes={
        "gaussian": bad,
        "ssc": np.zeros((4, 4)),
        "cng": np.zeros((4, 4)),
        "total": bad,
    })
    with pytest.raises(np.linalg.LinAlgError):
        compare(run)


@pytest.mark.parametrize("size,expected", [
    (1, ("both", "tables", "quadrature", "default")),
    (2, ("both", "tables", "default", "quadrature")),
    (3, ("quadrature", "tables", "both", "default")),
    (4, ("both", "tables", "quadrature", "default")),
])
def test_assignments_cover_each_trial_once(size, expected):
    """One through four ranks each receive all four trials exactly once."""
    # Each refinement is a complete matrix calculation owned by one rank.
    schedule = assignments(size=size)
    assert expected == schedule
    assert set(TRIALS) == set(schedule)
    assert 4 == len(set(schedule))


def test_compare_requires_both_controls_and_strict_limit(tmp_path):
    """A one-control match cannot hide a failing other control or certify itself."""
    # The quadrature and table directions must both survive stricter comparisons.
    run = _run(tmp_path / "case", factors={
        "default": 1.0,
        "quadrature": 1.0,
        "tables": 1.03,
        "both": 1.0,
    })
    assert 1 == compare(run)
    result = json.loads((run / "convergence.json").read_text())
    assert result["selected"] is None
    assert result["trials"]["quadrature"]["passed"] is None
    assert result["trials"]["tables"]["passed"] is None
    assert result["trials"]["both"]["passed"] is None
    run = _run(tmp_path / "below", factors={
        "default": 1.0,
        "quadrature": 1.009,
        "tables": 1.009,
        "both": 1.009,
    })
    assert 0 == compare(run)
    run = _run(tmp_path / "above", factors={
        "default": 1.0,
        "quadrature": 1.011,
        "tables": 1.011,
        "both": 1.011,
    })
    assert 1 == compare(run)


# ---------------------------------------------------------------------------
# covariance metrics
# ---------------------------------------------------------------------------
# Tests for shared_test_units/covariance_fom_and_checks.py, the forecast algebra.
#
# What the tested code does in the pipeline
# -----------------------------------------
# forecast_metrics turns a survey covariance and the data vector's
# parameter derivatives into Fisher forecasts. The Fisher matrix is
# F = J^T C^-1 J, where J holds one derivative column per parameter and
# C is the covariance restricted to the retained (active) rows; a
# Gaussian prior on a nuisance parameter adds 1/width^2 to its diagonal.
# The inverse of F is the forecast parameter covariance, from which the
# code reports: marginalized errors (sigma), the (w0, wa) dark energy
# plane (projecting (w, w0 + wa) coordinates onto (w0, wa) when the
# example samples the sum), the (A_s, Omega_m) planes with dark energy
# marginalized and with it fixed (the LCDM target), and figures of merit
# FoM = 1/sqrt(det plane), the inverse area of each two-parameter
# contour. metric_shifts compares two such forecasts: signed relative
# changes of FoM and sigma, and the generalized eigenvalues of the two
# planes ("modes"), which detect a rotation of the contour that leaves
# its area unchanged.
#
# Why these tests exist, and how they work
# ----------------------------------------
# Every FoM ladder and covariance comparison in the projects reads these
# numbers, so the algebra is checked against the same linear algebra
# written out directly in the test, on matrices small enough to verify by
# hand. The example's active rows are deliberately out of order, so a
# wrong mask or a reordered derivative changes the result. The refusal
# tests pin the validations: a covariance that is not positive definite
# (even in rows the selection excludes), derivative directions the data
# cannot resolve, a missing CPL coordinate, malformed rows and prior
# widths, and mismatched targets in a comparison. All results must be
# JSON-serializable without NaN, because they go into committed records.
#
# A failure points at forecast_metrics or metric_shifts; the expected
# values in the tests are computed independently in the test body.






def _example():
    """Build a small correlated forecast input with one Gaussian nuisance.

    The full covariance is built as L L^T from a lower-triangular mixing
    matrix, so it is positive definite by construction. The selected rows
    [4, 1, 3, 0] are deliberately out of full-survey order: an incorrect
    mask or an accidental derivative reorder changes the result. The
    parameter set has the sampled (w, w0 + wa) dark energy coordinates
    and one nuisance with a Gaussian prior width (NaN width means no
    prior).

    Returns:
      (full covariance [5, 5], active row indices [4], derivatives
      [4 rows, 5 parameters], parameter names, Gaussian widths [5]);
      all values are dimensionless test coordinates.
    """
    # Correlating observables makes the forecast sensitive to row ordering.
    mixing = np.array([
        [2.0, 0.0, 0.0, 0.0, 0.0],
        [0.3, 1.5, 0.0, 0.0, 0.0],
        [0.1, 0.2, 1.8, 0.0, 0.0],
        [0.0, 0.2, 0.3, 1.4, 0.0],
        [0.2, 0.1, 0.0, 0.1, 1.2],
    ])
    total = mixing @ mixing.T
    rows = np.array([4, 1, 3, 0])
    derivatives = np.array([
        [1.2, 0.1, 0.2, -0.4, 0.6],
        [0.2, 1.1, 0.1, 0.3, -0.5],
        [0.1, 0.3, 1.2, 0.2, 0.4],
        [-0.1, 0.2, 0.1, 1.3, 0.2],
    ])
    names = ["As_1e9", "omegam", "w", "w0pwa", "nuisance"]
    widths = np.array([np.nan, np.nan, np.nan, np.nan, 0.7])
    return total, rows, derivatives, names, widths


def test_forecast_matches_direct_gaussian_algebra():
    """Check every reported quantity against the algebra written out here.

    The test recomputes the Fisher matrix, adds the nuisance prior,
    inverts, projects the (w, w0 + wa) block onto (w0, wa), and builds
    the LCDM plane by dropping the dark energy rows from the information
    matrix before inverting (fixing, not marginalizing). Each reported
    marginal plane, sigma and FoM must match; fixing dark energy can
    only tighten the (A_s, Omega_m) plane, so the LCDM FoM must not be
    smaller than the w0wa one; and the record must serialize to JSON
    without NaN.
    """
    # The direct inverse of J^T C^-1 J checks the reported contour independently.
    total, rows, derivatives, names, widths = _example()
    result = forecast_metrics(
        total=total,
        rows=rows,
        derivatives=derivatives,
        names=names,
        gaussian_width=widths,
    )
    active = total[np.ix_(rows, rows)]
    information = derivatives.T @ np.linalg.solve(active, derivatives)
    information[4, 4] += 1.0 / widths[4] ** 2
    expected = np.linalg.inv(information)
    dark = expected[np.ix_([2, 3], [2, 3])]
    projection = np.array([[1.0, 0.0], [-1.0, 1.0]])
    expected_dark = projection @ dark @ projection.T
    expected_amplitude = expected[np.ix_([0, 1], [0, 1])]
    expected_lcdm = np.linalg.inv(information[np.ix_([0, 1, 4], [0, 1, 4])])[:2, :2]

    np.testing.assert_allclose(result["marginal"]["w0_wa"], expected_dark)
    np.testing.assert_allclose(result["marginal"]["As_Om_w0wa"], expected_amplitude)
    np.testing.assert_allclose(result["marginal"]["As_Om_lcdm"], expected_lcdm)
    np.testing.assert_allclose(result["sigma"]["wa"], np.sqrt(expected_dark[1, 1]))
    np.testing.assert_allclose(result["sigma"]["nuisance"], np.sqrt(expected[4, 4]))
    for target, plane in result["marginal"].items():
        np.testing.assert_allclose(result["fom"][target], 1.0 / np.sqrt(np.linalg.det(plane)))
    assert result["fom"]["As_Om_lcdm"] >= result["fom"]["As_Om_w0wa"]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("dark_names", [("w0", "wa"), ("w", "wa")])
def test_direct_dark_energy_coordinates(dark_names):
    """Check the no-projection path for directly sampled CPL coordinates.

    When the example samples (w0, wa) directly, or names w0 as w, no
    coordinate change is needed: with identity inputs the dark energy
    plane must be the identity and both FoMs 1. This pins the naming
    convention so a renamed coordinate does not silently go through the
    (w, w0 + wa) projection.
    """
    # Direct (w0, wa) sampling needs no change-of-basis matrix.
    names = ["As_1e9", "omegam", dark_names[0], dark_names[1]]
    derivatives = np.eye(4)
    result = forecast_metrics(
        total=np.eye(4),
        rows=np.arange(4),
        derivatives=derivatives,
        names=names,
        gaussian_width=[np.nan] * 4,
    )
    np.testing.assert_array_equal(result["marginal"]["w0_wa"], np.eye(2))
    assert 1.0 == result["fom"]["w0_wa"]
    assert 1.0 == result["fom"]["As_Om_lcdm"]


def test_lcdm_only_target():
    """Check that a fixed-dark-energy forecast reports only the LCDM target.

    With no sampled dark energy coordinate there is no (w0, wa) plane to
    report; inventing one would quote a FoM the forecast never measured.
    Only the (A_s, Omega_m) LCDM entries may appear.
    """
    # Fixing dark energy removes its Fisher directions before inversion.
    result = forecast_metrics(
        total=np.eye(3),
        rows=np.array([2, 0]),
        derivatives=np.eye(2),
        names=["As_1e9", "omegam"],
        gaussian_width=[np.nan, np.nan],
    )
    assert list(result["fom"]) == ["As_Om_lcdm"]
    assert list(result["marginal"]) == ["As_Om_lcdm"]
    assert 1.0 == result["fom"]["As_Om_lcdm"]


def test_bad_covariance_and_fisher_directions_fail():
    """Check the covariance and derivative validations.

    A negative diagonal and a non-positive-definite off-diagonal must
    both be refused. The second even though the bad entry sits in a row
    the selection excludes, because the delivered full matrix must be a
    valid covariance before any selection. A derivative matrix with a
    zero or numerically negligible direction must be refused too: such a
    parameter is unconstrained, and inverting its Fisher matrix would
    produce huge, meaningless errors instead of an error message.
    """
    total = np.eye(3)
    total[1, 1] = -1.0
    with pytest.raises(ValueError, match="Full covariance"):
        forecast_metrics(
            total=total,
            rows=[0, 2],
            derivatives=np.eye(2),
            names=["As_1e9", "omegam"],
            gaussian_width=[np.nan, np.nan],
        )
    # A positive diagonal is insufficient: the excluded full-survey row
    # still participates in the delivered matrix's validity check.
    total = np.eye(3)
    total[0, 1] = 2.0
    total[1, 0] = 2.0
    with pytest.raises(ValueError, match="Full covariance is not positive definite"):
        forecast_metrics(
            total=total,
            rows=[0, 2],
            derivatives=np.eye(2),
            names=["As_1e9", "omegam"],
            gaussian_width=[np.nan, np.nan],
        )
    with pytest.raises(ValueError, match="cannot resolve"):
        forecast_metrics(
            total=np.eye(2),
            rows=[0, 1],
            derivatives=np.array([[1.0, 1.0], [0.0, 0.0]]),
            names=["As_1e9", "omegam"],
            gaussian_width=[np.nan, np.nan],
        )
    with pytest.raises(ValueError, match="cannot resolve"):
        forecast_metrics(
            total=np.eye(2),
            rows=[0, 1],
            derivatives=np.array([[1.0, 1.0], [0.0, 1.0e-7]]),
            names=["As_1e9", "omegam"],
            gaussian_width=[np.nan, np.nan],
        )


def test_incomplete_dark_pair_and_derivative_shape_fail():
    """Check that an incomplete CPL pair or wrong derivative shape is refused.

    Sampling w without its companion coordinate leaves the (w0, wa)
    projection undefined, and a derivative matrix whose row count does
    not match the selected covariance rows cannot form J^T C^-1 J. Both
    must raise with messages naming the problem.
    """
    # A lone dark-energy coordinate cannot define the required two-axis plane.
    with pytest.raises(ValueError, match="exactly one"):
        forecast_metrics(
            total=np.eye(3),
            rows=[0, 1, 2],
            derivatives=np.eye(3),
            names=["As_1e9", "omegam", "w"],
            gaussian_width=[np.nan] * 3,
        )
    with pytest.raises(ValueError, match="Derivative"):
        forecast_metrics(
            total=np.eye(3),
            rows=[2, 0],
            derivatives=np.eye(3, 2),
            names=["As_1e9", "omegam"],
            gaussian_width=[np.nan] * 2,
        )


@pytest.mark.parametrize("rows, widths", [
    ([0, 0], [np.nan, np.nan]),
    ([0.0, 1.0], [np.nan, np.nan]),
    ([0, 1], [0.0, np.nan]),
    ([0, 1], [np.inf, np.nan]),
])
def test_invalid_selection_and_prior_fail(rows, widths):
    """Check the malformed-input refusals for rows and prior widths.

    A duplicated row index, a float row index, a zero prior width and an
    infinite prior width each have no sensible meaning (a width of zero
    would add infinite information; NaN is the only way to say "no
    prior"). Each must raise instead of being coerced.
    """
    # Float row labels and nonpositive widths cannot define a valid Fisher solve.
    with pytest.raises(ValueError):
        forecast_metrics(
            total=np.eye(2),
            rows=rows,
            derivatives=np.eye(2),
            names=["As_1e9", "omegam"],
            gaussian_width=widths,
        )


def test_metric_shifts_and_rotated_modes():
    """Check the shift report between two forecasts, including rotated contours.

    The comparison plane is built from the reference's Cholesky factor
    with the two principal directions scaled by 2 and 0.5, so its area
    (and FoM shift arithmetic) alone would miss part of the change. The
    scalar shifts must be signed relative changes (FoM -0.5, sigma +0.1
    and -0.1), and the mode entries must be the generalized eigenvalues
    [0.5, 2.0] that expose the per-direction scaling. The record must
    serialize to JSON without NaN.
    """
    # Eigenvalue ratios detect contour rotation that area alone can miss.
    reference_plane = np.array([[2.0, 0.4], [0.4, 1.0]])
    factor = np.linalg.cholesky(reference_plane)
    comparison_plane = factor @ np.diag([2.0, 0.5]) @ factor.T
    base = {
        "fom": {"As_Om_lcdm": 2.0},
        "sigma": {"As_1e9": 1.0, "omegam": 1.0},
        "marginal": {"As_Om_lcdm": reference_plane.tolist()},
    }
    other = {
        "fom": {"As_Om_lcdm": 1.0},
        "sigma": {"As_1e9": 1.1, "omegam": 0.9},
        "marginal": {"As_Om_lcdm": comparison_plane.tolist()},
    }
    shifts = metric_shifts(base=base, other=other)
    assert -0.5 == shifts["fom"]["As_Om_lcdm"]
    np.testing.assert_allclose(shifts["sigma"]["As_1e9"], 0.1)
    np.testing.assert_allclose(shifts["sigma"]["omegam"], -0.1)
    np.testing.assert_allclose(
        shifts["modes"]["As_Om_lcdm"],
        [0.5, 2.0],
    )
    json.dumps(shifts, allow_nan=False)


def test_metric_shifts_refuse_mismatched_targets():
    """Check that two forecasts of different targets cannot be compared.

    The base reports an LCDM plane and the other a w0wa plane; a shift
    between planes of different parameters is meaningless, so
    metric_shifts must raise that the keys must match rather than
    pairing them by position.
    """
    # Different target planes have no shared axes for a meaningful shift.
    base = {
        "fom": {"As_Om_lcdm": 1.0},
        "sigma": {"As_1e9": 1.0},
        "marginal": {"As_Om_lcdm": [[1.0, 0.0], [0.0, 1.0]]},
    }
    other = {
        "fom": {"As_Om_w0wa": 1.0},
        "sigma": {"As_1e9": 1.0},
        "marginal": {"As_Om_w0wa": [[1.0, 0.0], [0.0, 1.0]]},
    }
    with pytest.raises(ValueError, match="keys must match"):
        metric_shifts(base=base, other=other)


# ---------------------------------------------------------------------------
# covariance profiles
# ---------------------------------------------------------------------------
# Exercise profile settings, forecast comparison and saved matrix checks together.





def _profile_inputs():
    """Return three test configurations with different grids and transfer ranges."""
    # Three distinct grids make mistaken profile reuse observable.
    base = covariance_accuracy(ell_max=1000)
    base["cosmology"] = {"halofit_version": "mead2020", "mnu": 0.0}
    base["gaussian"] = {"ia": "none", "nonlimber": True}
    specifications = {}
    for index, name in enumerate(driver.NAMES):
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
    # The halo ladder starts from fixed measured covariance endpoints.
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
    start = driver.table1_controls(native=native, camb=camb)
    higher_native = dict(native, accuracyboost=3, lmax=200000, lmax_nonlimber=400,
                         kmax_boltzmann=40)
    higher_camb = dict(camb, AccuracyBoost=2, k_per_logint=50, kmax=50)
    end = driver.table1_controls(native=higher_native, camb=higher_camb)
    expected = {}
    for key in start:
        expected[key] = (start[key], end[key])
    result = driver.table1_profiles(
        start=start,
        end=end,
        expected=expected,
        midpoint_nonlimber=313,
        detailed_error=True,
    )
    assert tuple(result) == driver.NAMES + driver.HALO
    assert result["midpoint"]["lmax_nonlimber"] == 313
    assert result["postprocessing"]["effective_kmax"] == 120
    assert result["halo_128"]["integration_accuracy_halo"] == 1
    assert result["halo_256"]["integration_accuracy_halo"] == 2
    assert result["halo_128"]["radial_boost"] == result["postprocessing"]["radial_boost"]
    wrong = dict(expected, kmax=(10, 40))
    with pytest.raises(ValueError, match="kmax endpoints"):
        driver.table1_profiles(
            start=start,
            end=end,
            expected=wrong,
            midpoint_nonlimber=313,
            detailed_error=True,
        )
    with pytest.raises(ValueError, match="CAMB model"):
        driver.table1_controls(
            native=native,
            camb=dict(camb, halofit_version="takahashi"),
        )


def test_profile_grids():
    """Changing the final cutoff must preserve the original non-Gaussian grid."""
    # A later ell cutoff must retain all earlier non-Gaussian sampling nodes.
    base, specifications = _profile_inputs()
    for name, spec in specifications.items():
        trial = driver.resolve(original=base, profile=spec)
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
    # Band limits and clustering limits serve different projection integrals.
    base, specifications = _profile_inputs()
    case = dict(
        specifications["mcmc"],
        lmax=base["ell_max"],
        nonlimber_lmax=base["nonlimber_lmax"],
        pk_z_refinement=2,
    )
    trial = driver.resolve(original=base, profile=case)
    assert trial["nonlimber_lmax"] == base["nonlimber_lmax"]
    assert trial["cosmology"]["pk_z_refinement"] == 2
    assert "pk_z_refinement" not in base["cosmology"]
    with pytest.raises(ValueError, match="Fourier covariance grid"):
        driver.resolve(original=base, profile=dict(case, nonlimber_lmax=50))


def test_same_path_changed_mask(tmp_path):
    """An in-place change to a scale cut invalidates the old derivative plan."""
    # The path is unchanged, so only hashing the mask contents catches drift.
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
    # Every trial uses one derivative archive to isolate covariance changes.
    base, specifications = _profile_inputs()
    if include_halo:
        for level, name in enumerate(driver.HALO, start=1):
            specifications[name] = dict(
                specifications["postprocessing"], integration_accuracy_halo=level,
            )
    matrices = run / "matrices"
    derivatives = run / "derivatives"
    matrices.mkdir()
    derivatives.mkdir()
    definitions = {}
    for name, spec in specifications.items():
        trial = driver.resolve(original=base, profile=spec)
        definitions[name] = driver.controls(settings=trial)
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
    # A large forecast shift is reported for review, not silently selected.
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
    # Each halo pair changes one integration choice around the same endpoint.
    specs = _archives(tmp_path, include_halo=True)
    for size in range(1, 6):
        jobs = []
        for rank in range(size):
            tasks = driver.assigned_trials(profiles=specs, rank=rank, size=size)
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
    for name in driver.HALO:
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
    # Halo-only refinement cannot change the Gaussian term G.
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
    # A partial ladder cannot separate halo quadrature from other controls.
    _archives(tmp_path, include_halo=True)
    trials = json.loads((tmp_path / "plan.json").read_text())["trials"]
    trials["halo_256"]["angle_nquad"] *= 2
    with pytest.raises(ValueError, match="angle_nquad"):
        driver.check_halo_controls(trials=trials)
    del trials["halo_256"]
    with pytest.raises(ValueError, match="Incomplete"):
        driver.check_halo_controls(trials=trials)


def test_stale_profile_and_camb(tmp_path):
    """Reject changed grids and CAMB drift even with an updated archive hash."""
    # Rehashing a file cannot legitimize changed physical or CAMB settings.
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
    # Near-dependent J columns test stable inversion of a thin contour.
    from shared_test_units.covariance_fom_and_checks import forecast_metrics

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


# ---------------------------------------------------------------------------
# fourier cap scan
# ---------------------------------------------------------------------------
# Check the cap ladder and the signed full-precision probe decomposition.




def test_joint_95_replay_checks_seed_coordinates_and_indices():
    """A saved row must match the proposal that produced it, even inside the prior."""
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior
    from shared_test_units.common import FOCUSED_REPLAY_RTOL
    from shared_test_units.fourier_scans import _replay_focused_archive

    # Unit precision in one dimension makes each offset equal to the normal
    # variate itself. This checks the draw independently of a matrix solver.
    parameters = Parameterization(info_params={"x": {"prior": {"min": -5, "max": 5}}})
    prior = Prior(parameterization=parameters)
    samples = np.random.default_rng(137).standard_normal((3, 1))
    bank = {
        "names": np.array(["x"]),
        "values": samples,
        "seed": 137,
        "center": np.zeros(1),
        "fisher_precision": np.eye(1),
        "proposal_indices": np.arange(3),
        "probability": 0.95,
    }

    def replay():
        """Read the same saved inputs after each single-field change."""
        _replay_focused_archive(bank=bank, prior=prior, center={"x": 0.}, amplitude_limit=None)

    replay()
    # A different BLAS can round a solve differently. Use the same relative
    # error as the other surveys.
    bank["values"] = samples * (1 + 0.5 * FOCUSED_REPLAY_RTOL)
    replay()
    bank["values"] = samples * (1 + 2 * FOCUSED_REPLAY_RTOL)
    with pytest.raises(AssertionError):
        replay()

    # The first stored coordinate nearly cancels the origin. A small
    # absolute difference is large relative to that coordinate, yet small
    # against its Fisher sigma. A larger change must still fail.
    bank["center"] = -samples[0] + 1.e-4
    bank["values"] = samples + bank["center"]
    bank["values"][0, 0] += 2.e-12
    replay()
    bank["values"][0, 0] += 2.e-11
    with pytest.raises(AssertionError):
        replay()

    # Shift the origin so the first draw lands exactly at zero. An absolute
    # tolerance would hide a small, nonzero replacement at this coordinate.
    bank["center"] = -samples[0]
    bank["values"] = samples - samples[0]
    replay()
    bank["values"][0, 0] = 1.e-15
    with pytest.raises(AssertionError):
        replay()
    bank["center"] = np.zeros(1)
    bank["values"] = samples
    bank["proposal_indices"] = np.array([0, 2, 3])
    with pytest.raises(ValueError, match="proposal"):
        replay()


def test_cap_ladder_and_engine_settings():
    # The final 5000 cap is a reference beyond the scanned 800..4800 ladder.
    assert CAPS == (800, 1200, 1600, 2000, 2400, 2800,
                    3200, 3600, 4000, 4400, 4800)
    assert REFERENCE_CAP == 5000
    assert cap_setting((225, 150, 0, 5), 4800) == (4800, 150, 0, 5)
    assert cap_setting((225, 4000, 1, 2), 4800) == (4800, 4800, 1, 2)
    assert cap_setting((225, 4000, 1, 2), 5000) == (5000, 5000, 1, 2)
    with pytest.raises(ValueError, match="engine"):
        cap_setting((225, 4000, 3, 2), 5000)


def test_signed_cross_and_full_masked_precision():
    # Shear is inert. The gs/gg covariance coupling makes the cross term
    # negative even though each component's own distance is positive.
    precision = np.array([
        [0., 0., 0., 0.],
        [0., 2., -0.5, 0.],
        [0., -0.5, 3., 0.],
        [0., 0., 0., 0.],
    ])
    differences = np.array([[[0., 1., 2., 0.]]])
    scores = score_components(differences, precision, (1, 1, 2))
    np.testing.assert_allclose(scores[0, 0], (12., 12., 2., -2.))
    groups = ["focused"]
    summary = summarize_scores(scores, groups)
    assert summary["focused"]["count"] == 1
    np.testing.assert_allclose(summary["focused"]["maximum"][0],
                               (12., 12., 2., -2.))


def test_shear_change_is_rejected():
    # This cap scan varies galaxy projection; shear should stay identical.
    precision = np.eye(3)
    differences = np.array([[[1., 0., 0.]]])
    with pytest.raises(AssertionError, match="cosmic shear"):
        score_components(differences, precision, (1, 1, 1))


def test_cap_display_keeps_results_and_hides_per_rank_details(capsys):
    """Keep diagnostic libraries and worker progress in the tee log."""
    # Worker progress is noisy, while selected cap and failures must remain visible.
    from shared_test_units.terminal_output import show_step

    show_step(
        stage=2,
        name="fourier_cap_preflight",
        ranks=6,
        lines=["ldd CosmoLike /path\n", "OpenMP rank 3\t{}\n",
               "OpenMP checked 6 ranks × 15 cores.\n"],
    )
    shown = capsys.readouterr().out.splitlines()
    assert shown[1:] == ["\tOpenMP checked 6 ranks × 15 cores."]

    lines = [
        "rank 0: point 1/75\n",
        "Resolved CAMB: {}\n",
        "cap_800\t0.03\t0.25\n",
        "First focused cap with all Δχ² < 0.2\t800\n",
        "RuntimeError: changed precision\n",
    ]
    show_step(stage=2, name="fourier_cap_scan", ranks=6, lines=lines)
    text = capsys.readouterr().out
    assert "point 1/75" not in text and "Resolved CAMB" not in text
    assert "800" in text and "0.030" in text and "0.25" in text
    assert "First focused ℓ_max with all Δχ² < 0.2\t800" in text
    assert "RuntimeError: changed precision" in text


# ---------------------------------------------------------------------------
# fourier covariance scan
# ---------------------------------------------------------------------------
# Fast checks of Fourier cap selection, field positivity, and archive binding.





def test_caps_include_native_and_full_reference():
    """A native cap between scan points remains in the requested sequence."""
    # Insert the actual MCMC cap even when it lies between scan grid points.
    caps = _caps(native=1000, last=4000)
    assert caps[0] == 800
    assert 1000 in caps
    assert caps[-2:] == (4800, 5000)
    with pytest.raises(ValueError, match="within"):
        _caps(native=1000, last=6000)


def test_inclusive_cutoff_extends_prefix_only():
    """A new cap replaces exactly the newly included integer multipoles."""
    # A cap includes its own multipole and must not replace lower bins twice.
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
    # Added noise may stabilize a signal field, but a failed observed field stops.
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
    # Covariance entries differ in scale, so replay error uses field-relative units.
    saved = np.array([[1.e-10, 2.e-12], [2.e-12, 1.e-8]])
    assert _replay_difference(saved.copy(), saved) == 0.
    changed = saved.copy()
    changed[0, 1] += 1.e-16
    with pytest.raises(ValueError, match="Native FKEM replay"):
        _replay_difference(changed, saved)


def test_plane_correlation_records_orientation_independent_of_units():
    """The reported plane correlation removes parameter-unit scaling."""
    # Dividing by both marginal widths removes parameter-unit dependence.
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
    # Only the Gaussian projection changes with cap; SSC and cNG stay fixed.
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
    # A matching receipt must name both matrix bytes and resolved controls.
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
            "halofit_version": "mead2020",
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
    # Rewriting one matrix element invalidates its saved byte fingerprint.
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
    with pytest.raises(ValueError, match="Outdated or damaged"):
        _checked_matrix(
            run=tmp_path,
            fixed=fixed,
            expected=expected,
        )


def test_mcmc_archive_rejects_changed_controls(tmp_path):
    """A receipt with different resolved controls cannot be reused."""
    # An unchanged matrix is still rejected under a different non-Limber
    # cap.
    (
        path,
        fixed,
        expected,
    ) = _archive_inputs(tmp_path)
    receipt = json.loads(path.with_suffix(".json").read_text())
    receipt["trial"]["nonlimber_lmax"] = 2
    path.with_suffix(".json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="Outdated or damaged"):
        _checked_matrix(
            run=tmp_path,
            fixed=fixed,
            expected=expected,
        )


def _completed_scan_case(tmp_path):
    """Write one complete scan and return its source and verification inputs."""
    path, fixed, expected = _archive_inputs(tmp_path)
    native = 2
    last = 3
    # Caps beyond the last multipole retain separate requested rows even though
    # they share the effective endpoint.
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
    return {
        "run": tmp_path,
        "fixed": fixed,
        "trial": expected,
        "receipt": receipt,
        "caps": caps,
        "native": native,
        "last": last,
    }


def _scan_is_complete(case):
    """Check every saved output against the same source and cap sequence."""
    return _completed(
        run=case["run"],
        fixed=case["fixed"],
        trial=case["trial"],
        receipt=case["receipt"],
        caps=case["caps"],
        native=case["native"],
        last=case["last"],
    )


def test_completed_scan_is_bound_to_matrix_and_source(tmp_path):
    """Reject damaged tables, JSON, sidecar, or a changed source covariance.

    Each output is damaged separately and restored so the next refusal has
    only one cause. The final check changes the expected source fingerprint
    while all saved outputs are intact.
    """
    case = _completed_scan_case(tmp_path)
    assert _scan_is_complete(case)
    tsv_path = tmp_path / "fourier_covariance_scan.tsv"
    json_path = tmp_path / "fourier_covariance_scan.json"
    sidecar_path = tmp_path / "fourier_covariance_scan.receipt.json"
    # A missing final byte truncates the table; one brace leaves either JSON
    # file unfinished. Each must force a rerun despite the other valid files.
    for output, damaged in (
        (tsv_path, tsv_path.read_bytes()[:-1]),
        (json_path, b"{"),
        (sidecar_path, b"{"),
    ):
        original = output.read_bytes()
        output.write_bytes(damaged)
        assert not _scan_is_complete(case)
        output.write_bytes(original)
    case["receipt"]["sha256"] = "stale"
    assert not _scan_is_complete(case)


def test_completed_scan_rejects_incomplete_record_with_matching_digest(tmp_path):
    """A self-consistent digest cannot hide a missing engine cap record."""
    case = _completed_scan_case(tmp_path)
    json_path = tmp_path / "fourier_covariance_scan.json"
    record = json.loads(json_path.read_text())
    del record["records"]["svd16"][str(REFERENCE_CAP)]
    json_path.write_text(json.dumps(record))
    sidecar = tmp_path / "fourier_covariance_scan.receipt.json"
    hashes = json.loads(sidecar.read_text())
    # Refresh the digest to distinguish missing content from an
    # out-of-date sidecar.
    hashes["json_sha256"] = _hash(json_path)
    sidecar.write_text(json.dumps(hashes))
    assert not _scan_is_complete(case)


def test_svd_covariance_is_explicit_and_preserves_the_fkem_default():
    """Require a supported Gaussian model before building the covariance."""
    # The alternate low-rank Gaussian route needs an explicit model choice.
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


# ---------------------------------------------------------------------------
# bounded native
# ---------------------------------------------------------------------------
# Check the bounded conditional metric used by new native survey draws.




def _toy_input():
    """Return a coupled amplitude and bias forecast with finite prior bounds."""
    # Coupled amplitude and bias make the hard prior affect their covariance.
    names = ["As_1e9", "toy_B1_1"]
    center = np.array([2.1, 1.4])
    lower = np.array([1.0, 0.4])
    upper = np.array([3.5, 3.0])
    precision = np.array([[9.0, -2.0], [-2.0, 4.0]])
    info = {
        "params": {
            "As_1e9": {"prior": {"min": 1.0, "max": 3.5}},
            "toy_B1_1": {"prior": {"min": 0.4, "max": 3.0}},
        },
        "prior": {},
    }
    return info, names, center, lower, upper, precision


def test_bounded_covariance_uses_bounds_and_amplitude_cut():
    """A joint hard cut must alter the covariance without changing Fisher input."""
    # Truncating the joint prior narrows the bias direction without changing F.
    info, names, center, lower, upper, precision = _toy_input()
    original_precision = precision.copy()
    uncut = _bounded_native_covariance(
        info=info, names=names, center=center, lower=lower,
        upper=upper, precision=precision, sample_power=12,
    )
    info["prior"]["amplitude_cut_toy_B1_1"] = (
        "lambda As_1e9, toy_B1_1: 0.0 if "
        "(As_1e9/2.1)*(toy_B1_1/1.4)**2 <= 1.0 else -np.inf"
    )
    cut = _bounded_native_covariance(
        info=info, names=names, center=center, lower=lower,
        upper=upper, precision=precision, sample_power=12,
    )
    np.testing.assert_array_equal(precision, original_precision)
    assert cut.shape == (2, 2)
    assert np.linalg.eigvalsh(cut)[0] > 0.0
    assert cut[1, 1] < uncut[1, 1]
    assert not np.allclose(cut, np.linalg.inv(precision), rtol=0.02)


def test_bounded_covariance_uses_saved_center_and_rejects_unknown_cut():
    """The integration must use the supplied center and refuse missing cuts."""
    # A shifted center changes the prior integral even with the same Hessian.
    info, names, center, lower, upper, precision = _toy_input()
    reference = _bounded_native_covariance(
        info=info, names=names, center=center, lower=lower,
        upper=upper, precision=precision, sample_power=12,
    )
    shifted = center.copy()
    shifted[1] = 2.7
    moved = _bounded_native_covariance(
        info=info, names=names, center=shifted, lower=lower,
        upper=upper, precision=precision, sample_power=12,
    )
    assert np.all(np.isfinite(reference))
    assert np.all(np.isfinite(moved))
    assert not np.allclose(reference, moved, rtol=0.02)
    info["prior"]["unknown_cut"] = "lambda toy_B1_1: 0.0 if toy_B1_1 < 2 else -np.inf"
    with pytest.raises(ValueError, match="cannot represent external cuts"):
        _bounded_native_covariance(
            info=info, names=names, center=center, lower=lower,
            upper=upper, precision=precision, sample_power=12,
        )


def test_combined_amplitude_cut_is_integrated_as_joint_bin_cuts():
    """The combined example prior must affect all sampled lens biases."""
    # The maximum over lens bins constrains every sampled bias coordinate.
    info, names, center, lower, upper, precision = _toy_input()
    names.append("toy_B1_2")
    center = np.append(center, 1.6)
    lower = np.append(lower, 0.4)
    upper = np.append(upper, 3.0)
    precision = np.array([
        [9.0, -2.0, -1.0],
        [-2.0, 4.0, 0.5],
        [-1.0, 0.5, 4.0],
    ])
    info["params"]["toy_B1_2"] = {"prior": {"min": 0.4, "max": 3.0}}
    uncut = _bounded_native_covariance(
        info=info, names=names, center=center, lower=lower,
        upper=upper, precision=precision, sample_power=12,
    )
    info["prior"]["amplitude_cut"] = (
        "lambda As_1e9, toy_B1_1, toy_B1_2: 0.0 if "
        "(As_1e9/2.1)*max((toy_B1_1/1.4)**2, (toy_B1_2/1.6)**2) "
        "<= 1.0 else -np.inf"
    )
    cut = _bounded_native_covariance(
        info=info, names=names, center=center, lower=lower,
        upper=upper, precision=precision, sample_power=12,
    )
    assert cut[1, 1] < uncut[1, 1]
    assert cut[2, 2] < uncut[2, 2]


# Catch row permutations, invalid covariance sums and false FoM plateaus.
#
# These unit tests exercise the forecast algebra in covariance_fom_and_checks.py
# on matrices small enough to check by hand. A
# survey covariance arrives as three components: the Gaussian part, the
# super-sample part (SSC) and the connected non-Gaussian part (cNG); their
# sum is the total matrix a forecast inverts. A figure of merit (FoM) is
# the inverse square root of the determinant of a marginalized parameter
# covariance block, so a larger FoM means a tighter forecast.
#
# The convergence check behind compare_trials evaluates the forecast at
# four settings (TRIALS): the default, a finer quadrature, denser tables,
# and both refinements together. A setting is accepted only when every
# strictly finer trial moves each FoM by less than the limit, so a flat
# step in one direction cannot certify the other direction.
#
# Run with pytest; no cosmological model is built.



def small_matrices():
    """Two observables in two angular bins, with a signed connected term."""
    # A signed cNG diagonal checks component summation without assuming positivity.
    layout = {"observables": [[0, 1, 1], [3, 0, 0]], "size": 4, "coordinate": [3., 6.]}
    gaussian = np.diag([2., 3., 4., 5.])
    ssc = np.ones((4, 4)) * 0.1
    cng = np.diag([-0.1, 0.1, 0.2, 0.1])
    return layout, {
        "rows": np.array(layout["observables"]),
        "coordinate": np.array(layout["coordinate"]),
        "gaussian": gaussian, "ssc": ssc, "cng": cng, "total": gaussian + ssc + cng,
    }


@pytest.mark.parametrize("field", ["rows", "coordinate", "total", "ssc", "cng"])
def test_corrupt_covariance(field):
    """validate_matrix must refuse each corrupted field of a saved covariance.

    One field is damaged per case: the row table and bin coordinates are
    reversed (a permutation the layout no longer matches), the total is
    made inconsistent with the sum of its parts, the SSC part is made
    asymmetric, and the cNG part receives a NaN entry.
    """
    # Check the undamaged matrix first. A later refusal must be due to
    # the one change made below.
    layout, arrays = small_matrices()
    driver.validate_matrix(matrices=arrays, layout=layout)
    if field in ("rows", "coordinate"):
        arrays[field] = arrays[field][::-1]
    elif "total" == field:
        arrays[field][0, 0] += 1.
    elif "ssc" == field:
        arrays[field][0, 1] += 1.
    else:
        arrays[field][2, 1] = np.nan
    with pytest.raises((AssertionError, ValueError)):
        driver.validate_matrix(matrices=arrays, layout=layout)


def test_indefinite_even_with_positive_diagonal():
    """An indefinite total must be refused although every diagonal is positive.

    The off-diagonal cNG entry 9 makes the total matrix indefinite, so a
    positive diagonal alone must not pass the validation: the Cholesky
    factorization inside validate_matrix has to fail.
    """
    layout, arrays = small_matrices()
    # The covariance of two bins cannot exceed the product of their
    # standard deviations. The value nine violates that bound.
    arrays["cng"][0, 1] = arrays["cng"][1, 0] = 9.
    arrays["total"] = arrays["gaussian"] + arrays["ssc"] + arrays["cng"]
    with pytest.raises((ValueError, np.linalg.LinAlgError)):
        driver.validate_matrix(matrices=arrays, layout=layout)


def _scaled_forecast(scale):
    """Build forecast metrics for a diagonal toy covariance scaled by `scale`.

    The identity derivatives make every parameter width sqrt(scale), so a
    chosen sequence of scales translates directly into FoM shifts between
    the four convergence trials.
    """
    # Identity J makes covariance scaling translate directly into FoM shifts.
    return forecast_metrics(
        total=np.eye(4) * scale,
        rows=np.arange(4),
        derivatives=np.eye(4),
        names=["As_1e9", "omegam", "w", "w0pwa"],
        gaussian_width=np.full(4, np.nan),
    )


def _scaled_trials(scales):
    """Pair each covariance scale with its trial in the prescribed order."""
    # Zip the four scales in trial order so comparisons keep their directions.
    results = {}
    for label, scale in zip(TRIALS, scales, strict=True):
        results[label] = _scaled_forecast(scale)
    return results


def test_combined_change_cannot_hide_behind_small_steps():
    """Small per-direction shifts must not pass when their combination is large.

    Each single refinement moves the FoM by less than the limit, but the
    both-refinements trial moves it past the limit, so no setting may be
    selected and the finest trial stays unscored (passed is None: nothing
    stricter exists to compare it against).
    """
    # A one-percent limit catches the combined 1.4% scale increase.
    results = _scaled_trials((1., 1.006, 1.007, 1.014))
    report = driver.compare_trials(metrics=results)
    assert report["trials"]["default"]["passed"] is False
    assert report["trials"]["both"]["passed"] is None
    assert report["selected"] is None


def test_one_flat_direction_does_not_certify_the_other():
    """Agreement along the table direction alone cannot establish convergence.

    The scales are for Default, Quadrature, Tables and Both, respectively.
    Finer quadrature changes the scale from 1 to 1.2. Denser tables alone
    leave it unchanged, so the difference from Quadrature to Both is zero.
    No later trial refines both controls beyond Quadrature. Its status
    must remain undecided even though the table comparison is flat.
    """
    # Group by which trial changes the integration rule, not by array position.
    results = _scaled_trials((1., 1.2, 1., 1.2))
    report = driver.compare_trials(metrics=results)
    assert report["selected"] is None
    assert report["trials"]["quadrature"]["max_fraction"] == pytest.approx(0.)
    assert report["trials"]["quadrature"]["passed"] is None


def test_default_meets_full_screen():
    """When every refinement barely moves the FoM, the default is selected."""
    # Even the largest scale change is below the one-percent limit.
    metrics = _scaled_trials((1., 1.001, 1.002, 1.003))
    assert driver.compare_trials(metrics=metrics)["selected"] == "default"


def test_no_qualifying_setting():
    """No trial passes when the shifts exceed the limit, and a missing
    trial is an error: the comparison needs the complete set of four."""
    results = _scaled_trials((1., 1.02, 1.03, 1.1))
    assert driver.compare_trials(metrics=results)["selected"] is None
    # An absent comparison cannot be interpreted as agreement.
    del results["both"]
    with pytest.raises(ValueError):
        driver.compare_trials(metrics=results)


def test_mask_before_solve_and_marginalize():
    """Masked rows must leave the forecast before the covariance is inverted.

    The six-row matrix correlates row 0 with the excluded row 1. Inverting
    first and masking after would let that correlation sharpen the As_1e9
    width; masking first gives exactly sigma = sqrt(1.5) and the matching
    (A_s, Omega_m) FoM, which the test requires.
    """
    # Row 1 is excluded. Its correlation with row 0 must not add information.
    matrix = np.eye(6)
    matrix[0, 1] = matrix[1, 0] = 0.8
    jacobian = np.eye(5)
    # The first measurement constrains amplitude + bias. The last
    # measurement and an independent unit-width prior constrain bias
    # with variance 1/2. Marginalizing gives amplitude variance 1 + 1/2.
    jacobian[0, 4] = 1.
    metrics = forecast_metrics(
        total=matrix,
        rows=np.array([0, 2, 3, 4, 5]),
        derivatives=jacobian,
        names=["As_1e9", "omegam", "w", "w0pwa", "bias"],
        gaussian_width=np.array([np.nan] * 4 + [1.]),
    )
    assert metrics["sigma"]["As_1e9"] == pytest.approx(np.sqrt(1.5))
    assert metrics["fom"]["As_Om_lcdm"] == pytest.approx(1 / np.sqrt(1.5))


def test_mixed_unit_covariance_symmetry_is_checked_per_block():
    """A large counts variance must not hide an asymmetric shear block."""
    from cosmolike_notebook_utils.covariance.precision import covariance_modes

    matrix = np.diag([1e4, 1e-11, 1e-11])
    matrix[1, 2] = 5e-12
    matrix[2, 1] = -5e-12
    with pytest.raises(ValueError, match="asymmetric"):
        covariance_modes(matrix)

    matrix[2, 1] = matrix[1, 2]
    assert covariance_modes(matrix)["positive_definite"]


def test_text_covariance_rejects_conflicting_triangles(tmp_path):
    """Two text triangles must agree before either is mirrored."""
    from cosmolike_notebook_utils.covariance.likelihood import (
        read_likelihood_covariance,
    )

    dataset = tmp_path / "test.dataset"
    dataset.write_text("cov_file = covariance.txt\nmask_file = mask.txt\n")
    (tmp_path / "mask.txt").write_text("0 1\n1 1\n")
    covariance = tmp_path / "covariance.txt"
    covariance.write_text("0 0 1\n1 1 2\n0 1 0.5\n1 0 0.7\n")
    with pytest.raises(ValueError, match="disagree"):
        read_likelihood_covariance(dataset)

    covariance.write_text("0 0 1\n1 1 2\n0 1 0.5\n1 0 0.5000000000001\n")
    total = read_likelihood_covariance(dataset)["total"]
    assert total[0, 1] == total[1, 0]
    np.testing.assert_allclose(total, [[1, 0.5], [0.5, 2]])


def test_whitening_rejects_bad_covariance_and_factor():
    """Triangular solves need a square covariance and a Cholesky factor."""
    from cosmolike_notebook_utils.covariance.precision import whiten_covariance

    with pytest.raises(ValueError, match="square"):
        whiten_covariance(np.ones((2, 3)), np.eye(2))
    with pytest.raises(ValueError, match="Cholesky"):
        whiten_covariance(np.eye(2), np.array([[1., 1.], [0., 1.]]))
    np.testing.assert_allclose(whiten_covariance(np.eye(2), np.eye(2)), np.eye(2))


def test_precision_expansion_identifies_the_mismatched_sample():
    """A missing observable changes the sample size, even for a valid factor."""
    from cosmolike_notebook_utils.covariance.precision import (
        precision_expansion, split_precision_expansion,
    )

    model = np.eye(3)
    short = np.eye(2)
    with pytest.raises(ValueError, match="Sample covariance has shape"):
        precision_expansion(model, short, independent_count=6)
    with pytest.raises(ValueError, match="First sample covariance has shape"):
        split_precision_expansion(model, short, model)
    with pytest.raises(ValueError, match="Second sample covariance has shape"):
        split_precision_expansion(model, model, short)


def test_forecast_coordinates_and_ia_arrays():
    """Large Fourier bands and many source bins must survive conversion."""
    from cosmolike_notebook_utils.covariance.forecast import (
        _band_centers, _ia_arrays, gaussian_model,
    )

    for dtype in (list, np.int32):
        settings = {"band_first": dtype([46341, 81000]), "band_last": dtype([46341, 100000])}
        np.testing.assert_array_equal(_band_centers(settings), [46341., 90000.])

    # Seventeen bins exceed the short-vector storage in the C++ converter.
    amplitudes = np.linspace(-1., 1., 17)
    model = gaussian_model(
        gaussian={"ia": "TATT", "A1": amplitudes, "A2": 2., "B_TA": amplitudes[::-1]},
        nsource=17,
    )
    arrays = _ia_arrays(model)
    for key in ("A1", "A2", "B_TA"):
        assert arrays[key].flags.c_contiguous and float == arrays[key].dtype
        np.testing.assert_array_equal(arrays[key], model[key])


@pytest.mark.parametrize("count", [9, 11])
def test_forecast_rejects_camb_array_count_before_native_setup(tmp_path, count):
    """The ten-element CAMB interchange must be complete before C state changes."""
    from cosmolike_notebook_utils.covariance.forecast import initialize_forecast

    class Interface:
        has_covariance = True

        def initial_setup(self):
            pytest.fail("An invalid CAMB tuple reached initial_setup")

    (tmp_path / "lens.nz").write_text("0.1 1.0\n")
    (tmp_path / "source.nz").write_text("0.5 1.0\n")
    settings = {
        "lens_file": "lens.nz", "source_file": "source.nz",
        "lens_density_arcmin2": [1.], "source_density_arcmin2": [1.],
        "sigma_e_component": [0.25], "bias": [1.],
        "cosmology": {"mnu": 0.}, "power_refinement": 1,
    }
    arrays = (np.array([0., 1.]),)*count
    with pytest.raises(ValueError, match="zip"):
        initialize_forecast(interface=Interface(), settings=settings,
                            project=tmp_path, camb_arrays=arrays)


def test_invalid_forecast_settings_stop_before_interface():
    """Malformed surveys must fail before any compiled setup changes state."""
    from cosmolike_notebook_utils.covariance import forecast, forecast_cluster

    settings = {"lens_density_arcmin2": [1.], "source_density_arcmin2": [1.]}
    for model in (None, {"nonlimber": False, "ia": "none"}):
        for module in (forecast, forecast_cluster):
            with pytest.raises(ValueError, match="gaussian"):
                module.compute_forecast(interface=None, settings=dict(settings, gaussian=model))

    settings.update(radial_nquad=96, cosmology={"mnu": 0.}, area_deg2=4000.)
    for edges in ([], [1., 1.], [2., 1.], [1., np.nan], [1., 10801.]):
        with pytest.raises(ValueError, match="theta_edges_arcmin"):
            forecast_cluster.compute_forecast(
                interface=None, settings=dict(settings, theta_edges_arcmin=edges),
            )


def test_covariance_plots_preserve_extreme_scales():
    """Normalizing two variances must not form their overflowing product."""
    import matplotlib.pyplot as plt
    from cosmolike_notebook_utils import plot_covariances as plots

    figures = plt.get_fignums()
    expected = np.array([[1., -0.5], [-0.5, 1.]])
    tiny, huge = 1.e-200*expected, 1.e200*expected
    figure, axis = plots.plot_correlation(covariance=tiny, covariance_ref=huge, show=None)
    try:
        np.testing.assert_allclose(axis.images[0].get_array(), expected)
    finally:
        plt.close(figure)
    for matrix in (tiny, huge):
        figure, axes = plots.plot_covariance_components(
            total=matrix, components={"G": matrix}, normalization="diagonal",
            percent=False, show=None,
        )
        try:
            np.testing.assert_allclose(axes["maps"][0].images[0].get_array(), expected)
        finally:
            plt.close(figure)
    with pytest.raises(ValueError, match="finite"):
        plots.plot_covariance_components(total=tiny, components={"G": huge}, show=None)
    assert figures == plt.get_fignums()


def test_element_masks_preserve_the_threshold_and_both_triangles():
    """Threshold equality is excluded and an underflow must not hide one triangle."""
    import matplotlib.pyplot as plt
    from cosmolike_notebook_utils import plot_covariances as plots

    for total, floor, masked in (
        (np.array([[3., 1.5], [1.5, 3.]]), 0.5, True),
        (np.array([[1.e300, 1.e-250], [1.e-250, 1.e-300]]), 0., False),
    ):
        figure, axes = plots.plot_covariance_components(
            total=total, components={"all": total}, normalization="element",
            denominator_floor=floor, show=None,
        )
        try:
            mask = np.ma.getmaskarray(axes["maps"][0].images[0].get_array())
            np.testing.assert_array_equal(mask, [[False, masked], [masked, False]])
        finally:
            plt.close(figure)


def test_invalid_native_inputs_raise_in_python():
    """Invalid arrays must stop before the C routines can terminate a notebook."""
    from cosmolike_notebook_utils.covariance import kernels, survey

    common = dict(interface=None, lnm_edges=kernels.halo_mass_edges(), accuracy_boost=1, mnu=0.)
    with pytest.raises(ValueError, match="scale factor"):
        kernels.halo_trispectrum(a=np.array([0.5]), k=[1.], **common)
    for wave in (np.empty((1, 0)), [[np.finfo(float).max]]):
        with pytest.raises(ValueError, match="wavenumber"):
            kernels.halo_power_response(a=[0.5], k=wave, **common)
    with pytest.raises(ValueError, match="finite"):
        survey.project_connected(
            interface=None, rows=[[0, 0, 0]], pair_window=np.array([[np.nan]], dtype=np.float32),
            projected=np.ones((4, 4, 1)), measure=[1.],
        )
    with pytest.raises(ValueError, match="sky fraction"):
        kernels.gaussian_block(
            interface=None, spectra=np.ones((1, 1, 1)), noise=[0.], fields=[0]*4,
            left=[[1.]], right=[[1.]], ell_min=2, area_sr=np.nextafter(0., 1.),
        )


def test_two_halo_logarithmic_slope_is_independent_of_batch():
    """One extreme offset pair must leave the nearby pair's rounding unchanged."""
    from cosmolike_notebook_utils.covariance.kernels import _two_halo_slope

    powers = np.array([[1.e300, np.nextafter(1.e300, np.inf)], [1.e-300, 1.e300]])
    slope = _two_halo_slope(two_halo=powers, step=1.e-5)
    assert slope[0] == _two_halo_slope(two_halo=powers[:1], step=1.e-5)[0]
    assert np.isfinite(slope).all()
    with pytest.raises(ValueError, match="two-halo"):
        _two_halo_slope(two_halo=np.array([[0., 1.]]), step=1.e-5)


# Numerical boundaries shared by the notebooks and the production checks


class _Rule:
    """Supply a fixed Gaussian rule without native project state."""

    def covariance_integration_rule(self, nquad):
        """Return Legendre nodes and weights on [-1, 1]."""
        return np.polynomial.legendre.leggauss(nquad)


def test_angular_rule_keeps_near_pi_corner_positive():
    """Forty panels retain the ordinary theta rule and a positive corner."""
    theta, measure, corner = angular_rule(256, 40, _Rule())
    nodes, weights = np.polynomial.legendre.leggauss(256)
    gaps = np.pi*2.0**(-np.arange(40))
    edges = np.append(np.pi-gaps, np.pi)
    expected_theta = np.concatenate([
        edges[j]+(edges[j+1]-edges[j])*(nodes+1.0)/2.0
        for j in range(40)
    ])
    expected_measure = np.concatenate([
        weights*(edges[j+1]-edges[j])/(2.0*np.pi)
        for j in range(40)
    ])
    np.testing.assert_array_equal(theta, expected_theta)
    np.testing.assert_array_equal(measure, expected_measure)
    assert np.all(corner > 0.0)
    assert np.isclose(np.sum(measure), 1.0)


def test_nonlimber_and_real_cutoffs_fail_before_native_calls():
    """Invalid cutoffs raise Python errors before a native interface is read."""
    settings = {"mnu": 0.0, "response_step": 1.e-4,
                "gaussian": {"rsd": False, "nonlimber": True,
                             "ia": "none"}, "nonlimber_lmax": 1}
    with pytest.raises(ValueError, match="nonlimber_lmax"):
        _survey_gaussian(settings)
    settings["gaussian"]["nonlimber"] = False
    settings.update(edges_rad=np.array([0.01, 0.02]), ell_max=1)
    with pytest.raises(ValueError, match="ell_max"):
        _survey_covariance(object(), settings, np.array([[3, 0, 0]]),
                           np.ones(2), None, "real")


def test_probe_rows_require_correct_field_types():
    """Scalar and spin rows accept only their respective field ranges."""
    valid = np.array([[0, 2, 2], [1, 3, 2], [2, 0, 2], [3, 1, 0]])
    _check_observable_field_types(valid, 2, 2)
    for row in ([[3, 2, 2]], [[2, 2, 0]], [[0, 0, 0]]):
        with pytest.raises(ValueError, match="wrong probe"):
            _check_observable_field_types(np.asarray(row), 2, 2)


def test_cache_rejects_invalid_inputs_before_build(tmp_path):
    """NaN, absent tier and key collision leave no orphan cache file."""
    calls = []
    def build():
        calls.append(True)
        return {"value": np.array([1.0])}
    for settings, tier in (({"a": float("nan")}, None),
                           ({"a": 1}, "final"),
                           ({"a/b": 1, "a": {"b": 2}}, None)):
        with pytest.raises(ValueError):
            caches.read_or_build("test", settings, build,
                                 tier=tier, folder=tmp_path)
    assert not calls
    assert not list(tmp_path.iterdir())


def test_cache_broken_link_and_nested_file_checksum(tmp_path):
    """A broken link avoids build and a nested file checksum stays checked."""
    path = tmp_path / "broken.npz"
    os.symlink(tmp_path / "missing.npz", path)
    calls = []
    with pytest.raises(FileNotFoundError):
        caches.read_or_build("broken", {"a": 1},
                             lambda: calls.append(True), folder=tmp_path)
    assert not calls
    caches.write_fisher_cache({"value": 1}, "fresh",
                               {"data_files": {"sub/nz": "old"}},
                               folder=tmp_path)
    with pytest.raises(ValueError, match="nz"):
        caches.read_fisher_cache(
            "fresh", {"data_files": {"sub/nz": "new"}},
            comparable=lambda settings: {}, folder=tmp_path,
        )


def test_fisher_shape_and_step_guards():
    """Malformed Fisher blocks and stencil steps never broadcast silently."""
    with pytest.raises(ValueError, match="square"):
        fisher.combine((np.array([1.0, 2.0]), ["a", "b"]))
    with pytest.raises(ValueError, match="Bias block"):
        fisher.fisher_bias(np.eye(2), ["a", "b"], (1.0, ["a"]))
    for step in (True, float("inf")):
        with pytest.raises(ValueError, match="step"):
            fisher.five_point([np.ones(2)]*4, step)
    with pytest.raises(ValueError, match="rtol"):
        fisher.stable_inverse(np.eye(2), 0.0)


def test_fom_avoids_determinant_underflow():
    """A finite high-curvature FoM survives tiny inverse eigenvalues."""
    assert np.isclose(fisher.get_FoM(0, 1, np.diag([1.e160, 1.e160])),
                      1.e160, rtol=1.e-12)


def test_bool_fisher_prior_is_rejected():
    """A Boolean prior cannot silently become a sigma-one Gaussian prior."""
    with pytest.raises(ValueError, match="Prior"):
        fisher.fisher_matrix(np.ones((1, 1)), ["om"],
                             precision=np.eye(1), priors={"om": True})


def test_dkit_validates_vector_before_derivkit_import():
    """Direct derivative calls reject malformed fiducials and coordinates."""
    calls = []

    def vector(param, AccuracyBoost):
        calls.append(param)
        return np.array([param[0]])

    for value in (np.array([[0.3, 0.4]]), np.array([float("nan")]),
                  np.array([float("inf")])):
        with pytest.raises(ValueError, match="finite 1D"):
            fisher.get_ddv_dkit(vector, CV=value)
    for index in (True, 1.5, -1, 2):
        with pytest.raises(ValueError, match="index"):
            fisher.get_ddv_dkit(vector, CV=np.array([0.3, 0.4]), index=index)
    assert not calls


@pytest.mark.parametrize("bounds", [[2., 3.], [np.nan, 3.], [1., np.nan]])
def test_sigma_plot_rejects_empty_retained_angle_range(capsys, bounds):
    """Clamping a requested range must not invert the plotted x-axis."""
    from cosmolike_notebook_utils.plot_datavectors_cluster import (
        plot_sigma_cluster_tomo,
    )

    theta = np.array([1.0, 2.0, 3.0])
    values = np.ones((3, 1, 1, 1))
    result = plot_sigma_cluster_tomo(
        [(theta, values)], thetashow=bounds, show=None,
    )
    assert result == 0
    assert "no retained angular range" in capsys.readouterr().out


def test_sigma_plot_omits_constructed_zero_bin():
    """The Y-transform's last angular bin never enters plotted curves."""
    pytest.importorskip("matplotlib")
    from matplotlib import pyplot as plt
    from cosmolike_notebook_utils.plot_datavectors_cluster import (
        plot_sigma_cluster_tomo,
    )

    theta = np.array([1.0, 2.0, 3.0])
    values = np.array([1.0, 2.0, 1.e-18]).reshape(3, 1, 1, 1)
    result = plot_sigma_cluster_tomo([(theta, values)], show=None)
    assert isinstance(result, tuple)
    fig, axes = result
    try:
        lines = [line for ax in np.ravel(axes) for line in ax.lines
                 if len(line.get_xdata())]
        assert lines
        assert all(np.max(line.get_xdata()) <= 2.0 for line in lines)
    finally:
        plt.close(fig)


def test_shear_gaussian_checks_edges_before_native_work():
    """Bad angular edges raise before any compiled interface is accessed."""
    from cosmolike_notebook_utils.covariance.kernels import shear_gaussian

    with pytest.raises(ValueError, match="edges_rad"):
        shear_gaussian(
            interface=object(), source=0, ell_max=10, area=1.0,
            edges_rad=[0.2, 0.1], a_edges=[0.1, 0.9], radial_nquad=64,
            nwindow=16, angle_nquad=64, mask_ell_max=10,
            noise=[1.0, 1.0],
        )


def test_hartlap_rejects_boolean_counts():
    """Boolean counts cannot be interpreted as simulation numbers."""
    with pytest.raises(ValueError, match="booleans"):
        fisher.hartlap_factor(True, 1)


def test_empty_cluster_richness_shell_has_zero_profile_response():
    """One empty richness bin on an occupied shell gives zero response."""
    from cosmolike_notebook_utils.covariance.forecast_cluster import (
        _own_profile_response,
    )

    class Interface:
        """Supply finite moments with one locally empty selected bin."""

        def covariance_integration_rule(self, nquad):
            """Return a small normalized integration rule."""
            return np.array([-0.5, 0.5]), np.array([1.0, 1.0])

        def covariance_cluster_halo_samples(self, **kwargs):
            """Return the named arguments passed to the moment reader."""
            return kwargs

        def covariance_cluster_moments(self, **kwargs):
            """Give J11=0 wherever the selected density is zero."""
            return {"density": np.array([[1.0, 0.0], [1.0, 0.0]]),
                    "J11": np.array([[[2.0], [0.0]],
                                      [[3.0], [0.0]]])}

        def covariance_project(self, left, right, weight):
            """Project the one mode without changing the zero rows."""
            return (left*weight)@right.T

    geometry = np.array([[0.5, 0.6], [1.0, 1.0],
                         [1.0, 1.0], [1.0, 1.0]])
    catalogs = {"nrichness": 2, "density": np.array([[1.0, 1.0],
                                                     [0.0, 0.0]])}
    response = _own_profile_response(
        interface=Interface(),
        settings={"cluster_lnm_bounds": [1.0, 2.0], "halo_mass_nquad": 64},
        geometry=geometry, catalogs=catalogs,
        coarse_ell=np.array([2.0]), transform=np.ones((1, 1)),
    )
    assert np.all(response[1] == 0.0)
    np.testing.assert_array_equal(response[0, 0], [2.0, 3.0])


def test_fisher_solve_rejects_nonfinite_unscaled_shift():
    """Unscaling a Cholesky solution cannot return infinity silently."""
    with pytest.raises(ValueError, match="nonfinite"):
        fisher._scaled_fisher_solve(np.array([[1.e-320]]),
                                     np.array([1.0]))


def test_table1_cold_power_compatibility():
    """Only the old full-power convention can omit the newly named option."""
    key = "skip_unused_cb_power"
    base = {key: False}
    angular = {"lAccuracyBoost": 2}
    post = {"camb": angular, "likelihood": {key: False, "accuracyboost": 3}}
    archived = {"accuracyboost": 3}
    expected = {"camb": angular, "likelihood": archived}
    assert driver._table1_comparison(base, post, archived) == expected
    assert post["likelihood"][key] is False
    assert driver._table1_comparison(base, post, {key: False}) == post

    # Neither truthiness nor silently omitted input proves that the
    # full table was actually requested at both ends of the comparison.
    for wrong in ({key: True}, {key: 0}, {}):
        with pytest.raises(ValueError, match="cold-power"):
            driver._table1_comparison(wrong, post, archived)
        with pytest.raises(ValueError, match="cold-power"):
            driver._table1_comparison(base, dict(post, likelihood=wrong), archived)
