"""Check paired covariance diagnostics on small synthetic matrices."""

import json

import numpy as np
import pytest

from shared_test_units.covariance_diagnostics import diagnostics


def _inputs():
    """Build full matrices with one excluded row and four Fisher directions.

    The retained indices are deliberately out of order. Identity derivatives
    resolve all four sampled parameters without a prior, while each covariance
    term remains visible to a one-component replacement.

    Returns:
      (components, rows, derivatives, names, widths) for five full rows and
      four retained rows, in dimensionless synthetic units.
    """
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
