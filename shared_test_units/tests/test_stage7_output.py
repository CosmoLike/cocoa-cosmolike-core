"""Tests for the stage-7 terminal view of the EMUL2 versus CAMB comparison.

What the tested code does in the pipeline
-----------------------------------------
Stage 7 compares the full emulator route (EMUL2) against a separate
CAMB-only evaluation at broad and focused points and prints advisory
Delta chi^2 summaries: pass fractions at several thresholds, medians and
maxima, the matched CAMB settings both routes used, and which points
were not scored (outside the emulator support or the sigma8 window).
show_step (shared_test_units/terminal_output.py) condenses the step's
raw log lines into the table a reader sees; the producer has already
saved every raw line in the step log.

Why these tests exist, and how they work
----------------------------------------
This table is how the maintainer judges emulator accuracy, so the
display must keep every count honest: broad and focused rows must not
mix, unscored points must stay out of denominators but remain visible,
a changed matched CAMB setting must never vanish among repeated rank
output, and early failures must surface with their cause. Each test
feeds synthetic log lines copied from the producer's formats into
show_step and checks the rendered counts, the labeled table rows, and
that the input lines stay unchanged for the log file. No cosmology
calculation runs.

A failure means the stage-7 filtering rules in terminal_output.py and
the producer's line formats no longer agree; the asserts name the text
that leaked, vanished or was miscounted.
"""

import io

from shared_test_units.terminal_output import show_step


def test_nested_focused_summary_keeps_broad_and_focused_counts(capsys):
    """The terminal matches the two summaries when focused results arrive first.

    The broad comparison calls the focused comparison before printing its own
    summary. MPI messages and CAMB settings enter the log between the route
    measurements, while skipped points stay out of scored denominators.
    """
    log = io.StringIO(
        "Effective matched CAMB settings: {'halofit_version': 'mead2020', "
        "'AccuracyBoost': 1.05, 'k_per_logint': 10, 'kmax': 10, "
        "'nnu': 3.046, 'standard_neutrino_neff': 3.046}\n"
        "\033[0m...camb cosmology 2/25: evaluated\n"
        "camb cosmology 1/25: evaluated\n"
        "1/18 (0,): 2.8 s\n"
        "MPI work for camb (points, seconds) by rank: [(2, 4.1), (1, 3.9)]\n"
        "shear camb: 8.125 s; 24 new points; 1 reused.\n"
        "candidate cosmology 2/25: evaluated\n"
        "shear candidate: 7.250 s; 23 new points; 2 reused.\n"
        "Effective matched CAMB settings: {'halofit_version': 'mead2020', "
        "'AccuracyBoost': 1.05, 'k_per_logint': 10, 'kmax': 10, "
        "'nnu': 3.046, 'standard_neutrino_neff': 3.046}\n"
        "local camb: 5.000 s; 20 new points; 0 reused.\n"
        "local candidate: 4.000 s; 19 new points; 1 reused.\n"
        "18/20 pass delta_chi2 < 0.2; 0 nonfinite\n"
        "median=0.015; maximum=0.32\n"
        "delta_chi2 < 0.2: 18/20\n"
        "delta_chi2 < 1.0: 20/20\n"
        "delta_chi2 < 4.0: 20/20\n"
        "delta_chi2 >= 4: 0/20\n"
        "15/23 pass delta_chi2 < 0.2; 1 nonfinite\n"
        "1 outside emulator support, not scored: model_index [3], failed cuts {}\n"
        "1 outside the sigma8 window [0.7, 0.9] (CAMB sigma8), not scored: "
        "model_index [7]\n"
        "median=0.031; maximum=5.6\n"
        "delta_chi2 < 0.2: 15/23\n"
        "delta_chi2 < 1.0: 21/23\n"
        "delta_chi2 < 4.0: 21/23\n"
        "delta_chi2 >= 4: 1/23\n"
    )
    original_log = log.getvalue()

    show_step(
        stage=7,
        name="emulator_shear",
        ranks=18,
        lines=log,
    )
    output = capsys.readouterr().out

    assert "18 MPI ranks" in output
    assert output.count("\tEffective matched CAMB settings:\n") == 1
    assert "\t\t'halofit_version': 'mead2020'\n" in output
    assert "\t\t'AccuracyBoost': 1.05\n" in output
    assert "\t\t'k_per_logint': 10\n" in output
    assert "\t\t'kmax': 10\n" in output
    assert "\t\t'nnu': 3.046\n" in output
    assert "\t\t'standard_neutrino_neff': 3.046\n" in output
    assert "Effective matched CAMB settings: {" not in output
    assert "cosmology 1/25" not in output
    assert "cosmology 2/25" not in output
    assert "1/18 (0,)" not in output
    assert "MPI work for" not in output
    assert "43 checked, 42 passed, 1 failed" in output
    assert "25 checked" not in output
    assert "outside emulator support" in output
    assert "outside the sigma8 window" in output
    assert "8.12 s" in output or "8.13 s" in output
    assert "7.25 s" in output
    assert "1 reused" in output

    table_rows = {}
    for line in output.splitlines():
        fields = line.split("\t")
        if 6 != len(fields):
            continue
        sample = fields[1].strip()
        if sample in ("Broad prior", "Focused"):
            table_rows[sample] = tuple(field.strip() for field in fields[2:])

    assert list(table_rows) == ["Broad prior", "Focused"]
    assert ("0.03", "5.60", "15/23", "21/23") == table_rows["Broad prior"]
    assert ("0.01", "0.32", "18/20", "20/20") == table_rows["Focused"]
    assert log.getvalue() == original_log


def test_focused_only_step_with_one_rank(capsys):
    """A separate focused step reports only its own eligible points.

    One focused point exceeds the advisory 0.2 distance but remains a finite
    comparison. The displayed failure count therefore stays zero.
    """
    lines = [
        "Effective matched CAMB settings: {'halofit_version': 'mead2020'}\n",
        "local camb: 2.000 s; 5 new points; 0 reused.\n",
        "local candidate: 1.500 s; 5 new points; 0 reused.\n",
        "4/5 pass delta_chi2 < 0.2; 0 nonfinite\n",
        "median=0.02; maximum=0.31\n",
        "delta_chi2 < 0.2: 4/5\n",
        "delta_chi2 < 1.0: 5/5\n",
        "delta_chi2 < 4.0: 5/5\n",
        "delta_chi2 >= 4: 0/5\n",
    ]
    original_lines = lines.copy()

    show_step(
        stage=7,
        name="emulator_3x2pt_focused",
        ranks=1,
        lines=lines,
    )
    output = capsys.readouterr().out

    assert "1 MPI rank" in output
    assert "5 checked, 5 passed, 0 failed" in output
    assert "4/5" in output and "5/5" in output
    assert "0.02" in output and "0.31" in output
    assert "Broad prior" not in output
    assert "2.00 s" in output and "1.50 s" in output
    assert lines == original_lines


def test_distinct_matched_camb_settings_are_each_shown(capsys):
    """Check that distinct matched CAMB settings each stay visible.

    Repeated identical settings lines from many ranks collapse to one,
    but a line with a different value (AccuracyBoost 2.0) is a different
    measurement condition and must print as its own block. Collapsing it
    with the others would hide that two comparisons ran under different
    CAMB settings.
    """
    lines = [
        "Effective matched CAMB settings: {'AccuracyBoost': 1.05}\n",
        "Effective matched CAMB settings: {'AccuracyBoost': 1.05}\n",
        "Effective matched CAMB settings: {'AccuracyBoost': 2.0}\n",
    ]
    show_step(stage=7, name="emulator_shear", ranks=18, lines=lines)
    output = capsys.readouterr().out
    assert output.count("\tEffective matched CAMB settings:\n") == 2
    assert output.count("\t\t'AccuracyBoost': 1.05\n") == 1
    assert output.count("\t\t'AccuracyBoost': 2.0\n") == 1
    assert lines[0].endswith("{'AccuracyBoost': 1.05}\n")


def test_reported_sigma8_zero_rows_and_accuracy_counts(capsys):
    """Check the table when nothing was discarded and both samples scored.

    Rows reporting zero points outside the sigma8 window are pure noise
    and must disappear, while the labeled Broad prior and Focused rows
    keep their rounded medians, maxima and threshold fractions, and the
    checked count sums both samples. A display that printed the zero
    rows would suggest discards that never happened.
    """
    lines = [
        "Effective matched CAMB settings: {'halofit_version': 'mead2020'}",
        "e5_3x2pt camb: 2.8 s; 25 new points; 0 reused.",
        "e5_3x2pt candidate: 3.1 s; 25 new points; 0 reused.",
        "local camb: 2.6 s; 25 new points; 0 reused.",
        "local candidate: 2.9 s; 25 new points; 0 reused.",
        "25/25 pass delta_chi2 < 1.0; 0 nonfinite",
        "0 outside the sigma8 window [0.6, 1.0] (CAMB sigma8), not scored: model_index []",
        "0 outside the sigma8 window [0.6, 1.0] (CAMB sigma8), not scored: model_index []",
        "median=0.0798198137; maximum=0.145778432",
        "delta_chi2 < 0.2: 25/25",
        "delta_chi2 < 1.0: 25/25",
        "delta_chi2 < 4.0: 25/25",
        "delta_chi2 >= 4: 0/25",
        "15/25 pass delta_chi2 < 1.0; 0 nonfinite",
        "median=0.607791779; maximum=3.77954135",
        "delta_chi2 < 0.2: 3/25",
        "delta_chi2 < 1.0: 15/25",
        "delta_chi2 < 4.0: 25/25",
        "delta_chi2 >= 4: 0/25",
    ]
    show_step(stage=7, name="emulator_3x2pt", ranks=18, lines=lines)
    output = capsys.readouterr().out
    assert "50 checked, 50 passed, 0 failed" in output
    assert "sigma8 window" not in output
    assert "Broad prior" in output and "Focused" in output
    assert "0.08\t   0.15" in output
    assert "0.61\t   3.78" in output
    assert "3/25" in output and "15/25" in output
    assert "25/25" in output


def test_early_failure_keeps_cause_and_warning(capsys):
    """An incomplete advisory comparison still exposes its failure cause.

    The model may fail before either score summary exists. The terminal must
    show the failed point, the incomplete reference, and distinct warnings.
    """
    lines = [
        "Effective matched CAMB settings: {'halofit_version': 'mead2020'}\n",
        "camb cosmology 1/25: evaluated\n",
        "\033[0m...candidate cosmology 2/25: FAILED ValueError: prediction is nonfinite\n",
        "WARNING: one route did not finish\n",
        "WARNING: one route did not finish\n",
        "Incomplete reference: 24/25 requested rows eligible; missing indices [1].\n",
        "Focused setup FAILED RuntimeError: no valid focused rows\n",
        "No eligible finite nonnegative prediction distances.\n",
    ]

    show_step(
        stage=7,
        name="emulator_shear",
        ranks=18,
        lines=lines,
    )
    output = capsys.readouterr().out

    assert "point 2 (EMUL2)" in output
    assert "ValueError: prediction is nonfinite" in output
    assert 1 == output.count("WARNING: one route did not finish")
    assert "Incomplete reference: 24/25" in output
    assert "Focused setup FAILED" in output
    assert "No eligible finite nonnegative prediction distances" in output
    assert "0 checked" not in output


def test_negative_distance_and_mpi_abort(capsys):
    """Check that a negative distance counts as a failure, not a pass.

    Delta chi^2 is a covariance-weighted square and can never be
    negative, so a finite negative median means the comparison itself is
    broken; the display must count the point as failed and keep both the
    "no eligible distances" line and the MPI abort message, which name
    the cause and how the run died.
    """
    show_step(
        stage=7,
        name="emulator_shear",
        ranks=18,
        lines=[
            "e5_shear candidate: 2.0 s; 1 new points; 0 reused.",
            "0/1 pass delta_chi2 < 1.0; 0 nonfinite",
            "median=-2; maximum=-2",
            "delta_chi2 < 4.0: 0/1",
            "delta_chi2 >= 4: 0/1",
            "No eligible finite nonnegative prediction distances.",
            "application called MPI_Abort(MPI_COMM_WORLD, 1) - process 1",
        ],
    )
    output = capsys.readouterr().out
    assert "1 checked, 0 passed, 1 failed" in output
    assert "MPI_Abort" in output and "No eligible finite" in output
