"""Check the focused native selection summary from selected score arrays."""

import numpy as np

from shared_test_units.projection_suites import (
    _print_focused_native_summary,
    _print_native_broad_summary,
)


def test_focused_native_summary_shear(capsys):
    """Shear shows its controls and keeps a strict pass below its limit."""
    scores = {
        "shear_nla": (np.array([0.00148978, 0.199999]),
                      np.array([0.0017, 0.002])),
        "shear_tatt": (np.array([0.0017, 0.001]),
                       np.array([0.00148978, 0.001])),
    }
    _print_focused_native_summary(
        label="shear",
        selected_setting=(0, 2, 1, 1),
        reference_setting=(7, 2, 2, 2),
        finer_setting=(7, 4, 4, 4),
        scores=scores,
        tolerance=0.2,
    )
    output = capsys.readouterr().out
    assert "Focused native accuracy    4 checked, 4 passed, 0 failed" in output
    assert "NLA (2), TATT (2)" in output
    assert "NLA             <0.2" in output
    assert "0.0015" in output
    assert "0.0017" in output
    assert "  Selected MCMC setting\n" in output
    assert "    integration_accuracy_ss" in output
    assert "integration_accuracy_gs" not in output
    assert "integration_accuracy_gg" not in output
    assert output.count("PASS") == 2


def test_focused_native_summary_joint(capsys):
    """A joint probe prints every relevant native control and a failure count."""
    scores = {
        "3x2pt_nla": (np.array([0.01, 0.2]), np.array([0.02, 0.03])),
        "3x2pt_tatt": (np.array([0.001, 0.02]), np.array([0.02, 0.03])),
    }
    _print_focused_native_summary(
        label="3x2pt",
        selected_setting=(0, 2, 4, 2),
        reference_setting=(7, 2, 2, 2),
        finer_setting=(7, 4, 4, 4),
        scores=scores,
        tolerance=0.2,
    )
    output = capsys.readouterr().out
    assert "4 checked, 3 passed, 1 failed" in output
    assert "gs ×2" in output
    assert "gg ×4" in output
    assert output.count("FAIL") == 1
    assert output.count("PASS") == 1


def test_native_broad_summary_uses_eligible_points(capsys):
    """The chosen row counts eligible broad points and preserves strict passes."""
    distances = [
        np.array([[0.3, 0.3], [0.199999, 0.00148978]]),
        np.array([[0.4, 0.4], [0.2, 0.0017]]),
    ]
    _print_native_broad_summary(
        families={"shear_nla": {}, "shear_tatt": {}},
        distances=distances,
        chosen=1,
        selected=(0, 2, 1, 1),
        keys=(
            "integration_accuracy",
            "integration_accuracy_ss",
            "integration_accuracy_gs",
            "integration_accuracy_gg",
        ),
        tolerance=0.2,
    )
    output = capsys.readouterr().out
    assert "Selected postprocessing setting\n" in output
    assert "    integration_accuracy_ss  2\n" in output
    assert "Broad native accuracy    4 checked, 3 passed, 1 failed" in output
    assert "each eligible broad point" in output
    assert "shear_nla (2)" in output
    assert "<0.2" in output
    assert "shear_tatt (2)" in output
    assert "0.2" in output
    assert output.count("PASS") == 1
    assert output.count("FAIL") == 1
