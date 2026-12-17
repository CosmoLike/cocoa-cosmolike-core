"""Tests for the terminal summaries of the native integration selection.

What the tested code does in the pipeline
-----------------------------------------
After the native integration scan scores its settings, two printers in
shared_test_units/projection_suites.py summarize the verdicts in the
shared terminal format: _print_focused_native_summary reports, per
intrinsic-alignment family, the focused Delta chi^2 scores of the
selected setting against the reference and finer targets, with the
selected controls listed one per line; _print_native_broad_summary does
the same for the chosen postprocessing row over the eligible broad
points.

Why these tests exist, and how they work
----------------------------------------
The summaries are how a reader audits the selection, so three details
must hold exactly: the counts ("N checked, P passed, F failed") add
over families and targets; the strictness of the limit is preserved in
print (0.199999 rounds to 0.2 but passed, so it must display as <0.2,
while a true 0.2 failed and must not); and only the controls the
setting actually raises are listed (shear shows its ss factor, not the
unused gs and gg ones; the joint probe shows all three with their
multipliers). The tests feed hand-built score arrays and read the
captured output. No model runs.

A failure means a printer in projection_suites.py changed; the asserted
fragments name the line that broke.
"""

import numpy as np

from shared_test_units.projection_suites import (
    _print_focused_native_summary,
    _print_native_broad_summary,
)


def test_focused_native_summary_shear(capsys):
    """Check the passing shear summary and its strict-limit display.

    All four family-target scores pass. The score 0.199999 would print
    as 0.2 after rounding, which would look like a failure under the
    strict limit, so the display must say <0.2 for it; the small scores
    print rounded. Only the shear control the setting raises
    (integration_accuracy_ss) may appear in the selected-setting block.
    """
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
    """Check the joint-probe summary with one failing score.

    The 3x2pt setting raises the gs and gg multipliers, so both must be
    printed with their factors (gs x2, gg x4). One NLA score sits
    exactly at the 0.2 limit, which the strict rule counts as a failure:
    the summary must show 3 passed, 1 failed, with one FAIL line and one
    PASS line per family verdict.
    """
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
    """Check the broad summary of the chosen postprocessing row.

    Only the chosen candidate row (index 1) is summarized, over the
    eligible broad points of each family, and the text must say so. The
    same strict-limit display rules apply: 0.199999 passes and shows as
    <0.2, exactly 0.2 fails and shows as 0.2, giving 3 passed and 1
    failed with one PASS and one FAIL verdict. The selected controls
    print one per line with their values.
    """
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
