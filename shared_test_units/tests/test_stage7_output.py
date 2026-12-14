"""The stage-7 terminal view summarizes advisory EMUL2 versus CAMB comparisons.

The producer saves every message in the step log before ``show_step`` receives
the lines. These tests feed its broad and focused summaries without running a
cosmology calculation, then check the counts and measurements a reader sees.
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
        "Effective matched CAMB settings: {'halofit_version': 'mead2020'}\n"
        "camb cosmology 2/25: evaluated\n"
        "camb cosmology 1/25: evaluated\n"
        "MPI work for camb (points, seconds) by rank: [(2, 4.1), (1, 3.9)]\n"
        "shear camb: 8.125 s; 24 new points; 1 reused.\n"
        "candidate cosmology 2/25: evaluated\n"
        "shear candidate: 7.250 s; 23 new points; 2 reused.\n"
        "Effective matched CAMB settings: {'halofit_version': 'mead2020'}\n"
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
    assert "halofit_version" not in output
    assert "cosmology 1/25" not in output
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


def test_early_failure_keeps_cause_and_warning(capsys):
    """An incomplete advisory comparison still exposes its failure cause.

    The model may fail before either score summary exists. The terminal must
    show the failed point, the incomplete reference, and distinct warnings.
    """
    lines = [
        "Effective matched CAMB settings: {'halofit_version': 'mead2020'}\n",
        "camb cosmology 1/25: evaluated\n",
        "candidate cosmology 2/25: FAILED ValueError: prediction is nonfinite\n",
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
    """A finite negative distance is invalid. Keep the MPI abort cause."""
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
