"""Tests for shared_test_units/terminal_output.py, the run-step display.

What the tested code does in the pipeline
-----------------------------------------
A project's test run writes thousands of raw log lines per step: output
from every MPI rank (the cooperating copies of the program, whose lines
interleave and repeat), pytest summaries, library notices, model setup
text. show_step(stage, name, ranks, lines) turns one step's lines into
the short report the runner prints on the terminal: a stage heading,
aligned group counts ("N checked, P passed, F failed"), the selected
settings, and every failure and warning — while routine noise (file
paths, per-rank repeats, setup notices) stays only in the log files.
scan_lines applies the same reading while a step still runs and prints
its progress. Helper report printers (fisher, nonlimber_bias,
ee2_benchmark) produce lines this display then condenses.

Why these tests exist, and how they work
----------------------------------------
The display is the maintainer's only routine view of a many-hour run,
so it must never hide a failure and never invent a pass — and it must
not drown the one important line in eighteen ranks of repetition. Each
test feeds synthetic log lines (often copied from real runs) into
show_step and asserts three things: the measured results, warnings and
failures survive; the noise is gone; and the input list is unchanged,
because the unfiltered lines still belong in the step's log file.

What a failure means
--------------------
Either a filtering rule in terminal_output.py changed, or a producer
(survey accuracy, the Fisher ladder, the EE2 benchmark, the non-Limber
bias comparison) changed its line format so the display no longer
recognizes it. The asserts name the text that leaked or went missing.
"""

import io
import time

import numpy as np

from shared_test_units import fisher
from shared_test_units.terminal_output import _terminal_lines, scan_lines, show_step


def test_openmp_preflight_reports(capsys):
    """Show each placement verdict and keep the raw worker diagnostics in the log."""
    libraries = "OpenMP libraries\tCosmoLike libgomp.so.1\tCAMB libgomp.so.1"
    details = [
        "ldd CosmoLike /project/interface.so\n",
        "\tlibgomp.so.1 => /lib/libgomp.so.1 (0x1234)\n",
        libraries + "\n",
        'OpenMP rank 0\t{"child": {"cpus": [1, 2]}}\n',
    ]
    for name, ranks, threads in (("worker_preflight", 18, 5), ("survey_preflight", 10, 9)):
        checked = f"OpenMP checked {ranks} ranks × {threads} cores."
        lines = details + [checked + "\n"]
        original = lines.copy()
        show_step(stage=0, name=name, ranks=ranks, lines=lines)
        output = capsys.readouterr().out.splitlines()
        assert "Check OpenMP placement" in output[0]
        assert f"{ranks} MPI ranks" in output[0]
        expected = ["\t" + checked]
        if name == "worker_preflight":
            expected.insert(0, "\t" + libraries)
        assert output[1:] == expected
        assert lines == original

        for message in ("skipped: no affinity API", "FAIL  rank 0 overlaps rank 1",
                        "RuntimeError: wrong number of ranks"):
            show_step(stage=0, name=name, ranks=ranks, lines=[message + "\n"])
            assert capsys.readouterr().out.splitlines()[1:] == ["\t" + message]


def test_mpi_reset_runs_before_stage_six_summary(capsys):
    """Check that ANSI reset codes from MPI ranks never hide a line.

    Every rank may print the color-reset escape code, so a line can
    arrive with eighteen of them glued to its front. The line reader must
    strip them and keep the text (here a selected setting and a FAIL
    line), drop the line that is empty after stripping, and leave the
    caller's list unchanged for the log file.
    """
    resets = "\033[0m" * 18
    lines = [
        resets + "      Selected postprocessing setting: high\n",
        resets + "\n",
        "\033[31mFAIL reference changed\033[0m\n",
    ]
    assert list(_terminal_lines(lines)) == [
        lines[0][len(resets):],
        "FAIL reference changed\n",
    ]
    show_step(stage=6, name="w0wa_cosmolike_post_shear", ranks=18, lines=lines)
    output = capsys.readouterr().out
    assert "Selected postprocessing setting: high" in output
    assert "FAIL reference changed" in output
    assert "\033[" not in output
    assert lines[2] == "\033[31mFAIL reference changed\033[0m\n"


def test_ee2_terminal_report(capsys):
    """Check the condensed display of a passing EuclidEmulator2 benchmark.

    The raw step mixes the measured EE2_REPORT lines with setup noise
    (JSON configuration, classy notices, file paths). The display must
    build the accuracy count, the Delta chi^2 verdict against its limit
    and the speed table from the report lines, must hide every setup
    line, and must leave the input list unchanged for the log.
    """
    lines = [
        "{\n",
        '  "ordinary_likelihood": "lsst_y1.cosmic_shear",\n',
        '  "bbn_predictor": "PRIMAT_Yp_DH_ErrorMC_2021.dat"\n',
        "}\n",
        "Classy could not be found in your system.\n",
        "Here are some suggestions:\n",
        "NOTICE: Even without classy you can still use EuclidEmulator2\n",
        "        full power spectra, though.\n",
        "  euclidemu2 = /tmp/ee2_test/upstream/euclidemu2.so\n",
        "  original cosmology 10/10\n",
        "/tmp/ee2_test/upstream/ee2_bindata.dat\n",
        "==== survey separator ====\n",
        "EE2_REPORT accuracy\t10\t10\t0.0032\t0.2\n",
        "EE2_REPORT speed\toriginal\tserial\t40.5\t1\n",
        "EE2_REPORT speed\tcocoa1\t1\t30.2\t1.34\n",
        "EE2_REPORT speed\tcocoa4\t4\t12.1\t3.35\n",
        "EE2_REPORT speed\tcocoa8\t8\t8.1\t5\n",
        "EE2_REPORT elapsed\t522.4\n",
    ]
    original = lines.copy()
    show_step(stage=3, name="ee2_benchmark", ranks=1, lines=lines)
    output = capsys.readouterr().out
    assert "EuclidEmulator2 comparison" in output
    assert "modified and upstream EE2" in output
    assert "10 checked, 10 passed, 0 failed" in output
    assert "Maximum Δχ² 0.0032    required Δχ² < 0.2" in output
    assert "Mean [ms]" in output and "Speed vs upstream" in output
    assert "Upstream EE2" in output and "Cocoa modified" in output
    assert "Elapsed 522.40 s" in output
    assert "boost time separately after warm-up" in output
    for hidden in ("ErrorMC", "Classy", "cosmology 10/10", "ee2_bindata.dat",
                   "separator", "/tmp/", "ordinary_likelihood"):
        assert hidden not in output
    assert lines == original


def test_ee2_failure_keeps_cause(capsys):
    """Check that an EE2 failure keeps its count, verdict and traceback.

    A failing benchmark must show the failed count (9 of 10), the
    Delta chi^2 that broke the limit, and the Python traceback that says
    where — the display may condense a passing run, but a failure needs
    its cause on the terminal.
    """
    lines = [
        "EE2_REPORT accuracy\t10\t9\t0.25\t0.2\n",
        "EE2_REPORT elapsed\t91.2\n",
        "Traceback (most recent call last):\n",
        '  File "comparison.py", line 260, in compare\n',
        "AssertionError: Modified EE2 fails the survey tolerance 0.2.\n",
    ]
    show_step(stage=3, name="ee2_benchmark", ranks=1, lines=lines)
    output = capsys.readouterr().out
    assert "10 checked, 9 passed, 1 failed" in output
    assert "Maximum Δχ² 0.25    required Δχ² < 0.2" in output
    assert "Elapsed 91.20 s" in output
    assert "Traceback (most recent call last)" in output
    assert "comparison.py" in output
    assert "AssertionError: Modified EE2 fails" in output


def test_broad_progress(capsys):
    """Check the live progress counter against disordered, repeated events.

    MPI ranks emit NATIVE_START/NATIVE_FINISH markers in whatever order
    they finish, and a marker can appear twice. The streaming reader must
    count each trial once, report the plan (25 broad points, 2 trials),
    pass a real warning through as a line, and hide the per-point chatter.
    A double-counted finish would report a run complete while a rank
    still works.
    """
    def events():
        yield "NATIVE_START 0 2\n"
        yield "NATIVE_PLAN 25 2 shear_nla shear_tatt\n"
        yield "NATIVE_START 1 2\n"
        yield "NATIVE_FINISH 1 2\n"
        yield "NATIVE_FINISH 1 2\n"
        yield "  shear_tatt: building the model at (0, 1, 1, 1) ...\n"
        time.sleep(0.04)
        yield "WARNING delayed worker\n"
        yield "NATIVE_FINISH 0 2\n"

    assert list(scan_lines(events(), interval=0.01)) == ["WARNING delayed worker\n"]
    output = capsys.readouterr().out
    assert "25 broad points" in output
    assert "1/2 trials complete (50%) · 1 in progress" in output
    assert output.count("2/2 trials complete") == 1


def test_summary_keeps_failures(capsys):
    """Check that routine install lines hide while errors and totals show.

    "Installed" and "Wrote" lines are bookkeeping and belong in the log;
    the WARNING, the ERROR with its file, and the total elapsed seconds
    must reach the terminal. The elapsed time stays in seconds (no
    minutes conversion), and the source stream keeps its full text.
    """
    lines = io.StringIO(
        "Installed /path/one.yaml\nWrote /path/file.npz\n"
        "WARNING: atypical inputs\nERROR: could not read /path/other.yaml\n"
        "Total standalone Fisher calibration: 414.000 s\n"
    )
    show_step(stage=1, name="fisher_summary_emulator_shear", ranks=18, lines=lines)
    result = capsys.readouterr().out
    assert "one.yaml" not in result and "file.npz" not in result
    assert "other.yaml" in result and "WARNING" in result
    assert "414.00 s" in result and " min " not in result
    assert "Installed" in lines.getvalue()


def test_nonlimber_summary(capsys):
    """Check the display of the non-Limber selection and stability lines.

    The producer writes "cap" for the non-Limber multipole limit; the
    display must say ℓ_max in prose (the skill's naming rule), show the
    stability comparison as "600 vs 800", round the Delta chi^2 values
    for reading, and list the selected settings one per line.
    """
    show_step(
        stage=2,
        name="nonlimber_focused",
        ranks=18,
        lines=[
            "# selected MCMC setting: lmax_nonlimber 225, nonlimber_tolerance_gg 0.001",
            "# Lambda-CDM example setting: maximum delta chi2 0.01426 over the 25 "
            "focused points against cap 800 with both exits off",
            "# reference stability: cap 600 against the reference cap 800 "
            "(both exits off): maximum delta chi2 0.0006121 over the 25 points, "
            "median 0.0001107",
        ],
    )
    result = capsys.readouterr().out
    assert "25 focused points" in result
    assert "ℓ_max 600 vs 800" in result and "cap " not in result
    assert "0.00061" in result and "0.00011" in result
    assert "225\n        nonlimber_tolerance_gg" in result


def test_fisher_forecast_and_stability(capsys):
    """Check the Fisher FoM targets, ladder table and stability display.

    _fom_targets must add the conditional LCDM figure of merit only when
    the center sits at w0 = -1, wa = 0, and otherwise explain why it is
    skipped, stating the actual w0 and wa. The ladder table shows, for
    each refinement row, the FoM change from the preceding row, and the
    selection is explained against the stricter settings; the display
    must show those percentage changes, count the skipped target
    separately, and name the selected setting.
    """
    names = ["w", "w0pwa", "As_1e9", "omegam"]
    targets, note = fisher._fom_targets(names=names, center=[-0.9, -0.9, 2.1, 0.3])
    assert len(targets) == 2 and "w₀ = -0.9, wₐ = 0" in note
    lcdm, message = fisher._fom_targets(names=names, center=[-1., -1., 2.1, 0.3])
    assert len(lcdm) == 3 and not message
    info = {label: {"pair": pair, "kept": kept} for label, pair, kept in targets}
    fisher._print_default_foms(matrix=np.eye(4), names=names, targets=info)
    controls = [(1, 0, 1, 1.05, 10), (2, 4, 1, 2, 50), (3, 5, 1, 3, 75), (4, 6, 1, 4, 100)]
    labels = ["Default", "Higher", "Highest", "Highest+1"]
    rows = []
    for index, shift in enumerate((None, 0.01, 0.014, 0.018)):
        shifts = None
        if shift is not None:
            values = {key: (",".join(pair), shift) for key, pair, _ in targets}
            shifts = {"targets": values, "note": note}
        rows.append((labels[index], controls[index], shifts, "settings.txt"))
    table, failed = fisher._fom_accuracy_table(
        stage_rows=rows,
        stage_labels={key: key for key in labels},
        tolerance=0.01,
    )
    assert not failed and "# selected Fisher setting: Higher" in table
    text = capsys.readouterr().out
    assert "2 checked, 2 passed, 0 failed, 1 skipped" in text
    assert "0.7921%" in text and "0.3945%" in text
    assert "w₀ and wₐ" in text and "Selected Higher" in text


def test_native_parts_count_once(capsys):
    """Check that a trial counts as complete only when both halves finished.

    A trial's work is split over ranks, so two NATIVE_START/FINISH pairs
    with different row counts belong to one trial, and the helper rank
    can finish before the main one. The display must not report the
    trial complete after the first pair (nor after a repeated finish),
    and must count it exactly once after the second; rank timings and
    unittest chatter stay in the log.
    """
    events = [
        "NATIVE_PLAN 25 1 3x2pt_tatt",
        "NATIVE_START 0 1 13 2",
        "NATIVE_FINISH 0 1 13 2",
        "NATIVE_FINISH 0 1 13 2",
        "NATIVE_START 0 1 0 2",
        "MPI work for native rank 1: 319.314 s before gather, 1 assignments",
        "Ran 1 test in 1342.481s",
        "ok",
        "OK",
    ]
    show_step(2, "integration_scan", 18, events)
    partial = capsys.readouterr().out
    assert "1/1 trials complete" not in partial
    assert "before gather" not in partial and "1342" not in partial
    show_step(2, "integration_scan", 18, events + ["NATIVE_FINISH 0 1 0 2"])
    assert capsys.readouterr().out.count("1/1 trials complete") == 1


def test_grid_verbosity(capsys):
    """Check the grid-scan display against eighteen ranks of repetition.

    Every rank prints the same plan and configuration lines; the display
    must state the sample ("25 broad points") once, hide the plan,
    configuration and table rows, and still keep the selected
    postprocessing setting and every [warn]/[fatal]/[critical] line.
    Pure bookkeeping steps (installs, figure writes) must print no file
    names at all.
    """
    lines = [
        "plan: fastpt on shear_tatt, broad sample, 25 points (file), settings [1,2]",
        "CAMB: halofit_version mead2020",
        "likelihood: accuracyboost 1",
    ] * 18
    lines += [
        "| (16, 1) | finer reference: the reference's own error, no limit | 0.1 |",
        "# selected postprocessing setting: fastpt_refinement 1, internal_accuracyboost 1",
        "[warn] keep this",
        "[fatal] keep this",
        "[critical] keep this",
    ]
    show_step(2, "grid_broad_fastpt_shear", 18, lines)
    text = capsys.readouterr().out
    assert text.count("25 broad points") == 1
    assert "plan:" not in text and "CAMB:" not in text and "likelihood:" not in text
    assert "finer reference" not in text
    assert text.count("keep this") == 3
    assert "fastpt_refinement" in text and "internal_accuracyboost" in text
    show_step(2, "grid_install", 1, ["installed file.txt"] * 16)
    show_step(2, "grid_plot", 1, ["figure written: file.png"])
    assert "file." not in capsys.readouterr().out


def test_bias_terminal(capsys):
    """Check the display of the non-Limber bias comparisons.

    The radial and engine comparisons print one summary per pair of
    methods; the display must keep those four comparisons, labeled by
    point category (Broad 3, Focused 29), and hide the per-point BEGIN/
    END chatter and the native cap settings. The bias comparison must
    count the 25 points, print one FAIL that names the failing focused
    point, and report the broad maximum separately.
    """
    from shared_test_units.nonlimber_bias import _print_bias_comparison, _print_radial_comparison

    _print_radial_comparison(
        indices=[3, 29], base=1, high=2,
        scores={
            "fkem_radial1__svd16_radial1": [0.01788386, 0.00243733],
            "fkem_radial2__svd16_radial2": [0.01788885, 0.00242279],
            "fkem_radial1__fkem_radial2": [0.00004893, 0.00073584],
            "svd16_radial1__svd16_radial2": [0.00004943, 0.00077170],
        },
    )
    lines = [
        "BEGIN fkem_radial1 point 29",
        "Native FKEM/SVD caps, SVD switch and rank: (250, 250, 0, 5)",
        "END fkem_radial1 point 29",
    ] + capsys.readouterr().out.splitlines()
    show_step(2, "bias_radial", 1, lines)
    text = capsys.readouterr().out
    assert "BEGIN" not in text and "caps" not in text
    assert "Broad 3" in text and "Focused 29" in text
    assert "4.89e-05" in text and "0.000772" in text
    values = np.zeros((1, 50))
    values[0, 3] = 0.4
    values[0, 29] = 0.2
    _print_bias_comparison([("fkem", "svd16", 0)], values, 0.2)
    text = capsys.readouterr().out
    assert "25 checked, 24 passed, 1 failed" in text
    assert text.count("FAIL ") == 1 and "focused point 29" in text
    assert "Broad maximum Δχ² = 0.4" in text


def test_mpi_pytest_summary(capsys):
    """Check that a pytest summary repeated by every rank counts once.

    All 18 ranks run the same tests and print the same pytest summary
    line, so the display must report the counts once, take the duration
    of the last (slowest) rank, and drop the "deselected" noise. A
    failure on any rank must surface as a WARNING with the failed count,
    never as "0 failed".
    """
    lines = ["...  [100%]2 passed, 16 deselected in 20.37s\n"] * 17
    lines.append("2 passed, 16 deselected in 22.16s\n")
    show_step(4, "nmodels", 18, lines)
    output = capsys.readouterr().out
    assert "2 checked, 2 passed, 0 failed in 22.16 s" in output
    assert "deselected" not in output and output.count("passed") == 1
    lines[-1] = "1 failed, 1 passed, 16 deselected in 22.16s\n"
    show_step(4, "nmodels", 18, lines)
    output = capsys.readouterr().out
    assert "WARNING" in output and "1 failed" in output and "0 failed" not in output


def test_stage_five_costs(capsys):
    """Check the cost-measurement display under leading ANSI reset codes.

    The paired cost lines (Delta chi^2 plus CAMB + CosmoLike and
    CosmoLike-only seconds) arrive with rank reset codes glued to their
    front and must still be recognized, labeled by stage (MCMC,
    Postprocessing) and shown with their timings; warnings and [error]
    lines pass through, the parameter dump stays in the log, and the
    input list is unchanged.
    """
    lines = [
        "Target: {many parameters}",
        "\033[0m" * 3 + "ordinary: delta chi2 = 1.01547; "
        "CAMB + CosmoLike 2.247 s, CosmoLike 0.1199 s",
        "\033[0m" * 15 + "native L0(4,1,1): delta chi2 = 0.0813264; "
        "CAMB + CosmoLike 2.273 s, CosmoLike 0.124 s",
        "\033[36mreference: delta chi2 = 0; "
        "CAMB + CosmoLike 30.85 s, CosmoLike 7.124 s\033[0m",
        "\033[0mWARNING unstable timing",
        "\033[0m[error] missing measurement",
    ]
    original_lines = lines.copy()
    show_step(5, "cost_base", 18, lines)
    output = capsys.readouterr().out
    assert "many parameters" not in output
    assert "MCMC" in output and "1.02" in output and "2.247" in output
    assert "Postprocessing" in output and "0.0813" in output and "2.273" in output
    assert "30.85" in output and "7.124" in output
    assert "WARNING" in output and "[error]" in output
    assert lines == original_lines


def test_stage_five_reference_stability(capsys):
    """Check that the reference-stability line survives a leading reset code.

    The refined-reference stability check prints one line comparing the
    x4 and x8 boosts; the display must show the comparison and its
    rounded Delta chi^2 even when a rank's reset code precedes the text.
    Losing this line would hide the only evidence that the reference
    itself is stable.
    """
    line = ("\033[0mReference local×4 stability Δχ²=3.50794e-08; "
            "finer local×8 timed at 5 OMP")
    show_step(5, "cost_refined", 18, [line])
    output = capsys.readouterr().out
    assert "×4 vs ×8" in output
    assert "3.51e-08" in output


def test_w0wa_worker_errors(capsys):
    """Check that identical tracebacks from many ranks print once.

    All 18 ranks fail the same preflight check and print the same
    traceback; the display must show that cause once, without the long
    file paths, while a warning and a traceback with a different cause
    still appear. Eighteen copies of one traceback would bury the second,
    different failure.
    """
    lines = [
        "Traceback (most recent call last):",
        '  File "/long/path/test.py", line 221, in dependencies',
        "    _validate_test_threads()",
        "ValueError: OMP_NUM_THREADS='1'",
    ] * 18
    lines.extend(["  [warn] critical issue", "RuntimeError: different cause"])
    show_step(6, "w0wa_preflight", 18, lines)
    output = capsys.readouterr().out
    assert output.count("OMP_NUM_THREADS") == 1 and "long/path" not in output
    assert "different cause" in output and "critical issue" in output


def test_w0wa_baseline_display(capsys):
    """Check the broad-baseline display for both probes.

    Broad points above 0.2 are diagnostics that guide postprocessing,
    not hard failures of the run, and the display must say so while
    still counting them (3 of 21, equality at the limit included) and
    showing the maximum against the requirement. Real warnings and FAIL
    lines pass through; the long reference file name stays in the log.
    """
    for probe, label in (("shear", "Cosmic shear"), ("3x2pt", "3×2pt")):
        show_step(
            stage=6,
            name=f"w0wa_lcdm_baseline_{probe}",
            ranks=7,
            lines=[
                f"{probe}: results.json, preflight receipt and broad reference "
                "(long-reference-file.npz) match the current computation",
                f"{probe} broad baseline: 3 of 21 above 0.2 ; maximum 0.8442814023",
                "WARNING: broad threshold reached",
                "FAIL preflight receipt changed",
            ],
        )
        output = capsys.readouterr().out
        assert label in output and "7 MPI ranks" in output
        assert "21 checked, 18 passed, 3 failed" in output
        assert "Maximum Δχ² 0.84" in output and "Required Δχ² < 0.2" in output
        assert "Broad points guide postprocessing" in output and "long-reference-file" not in output
        assert "WARNING: broad threshold reached" in output
        assert "FAIL preflight receipt changed" in output


def test_w0wa_table1_display(capsys):
    """Check the postprocessing-table display: counts, timing wording, reuse.

    The table step prints broad and focused counts, cost ratios measured
    only as a report (never Table 1 timings), and which rows were reused
    from an earlier record. The display must keep those statements and
    caveats, mark reused timings as coming from an earlier run, pass
    unfamiliar diagnostics, warnings and errors through, and hide the
    raw setting dictionaries. Dropping a caveat would present report-only
    ratios as committed timings.
    """
    for probe in ("shear", "3x2pt"):
        show_step(
            stage=6,
            name=f"w0wa_table1_{probe}",
            ranks=12,
            lines=[
                f"{probe} LCDM postprocessing floor: "
                "{'integration_accuracy_ss': 4.0, 'lmax': 50000}",
                f"{probe} Table 1 setting, likelihood keys that differ from MCMC: "
                "{'integration_accuracy_ss': 4.0, 'lmax': 200000}; "
                "CAMB AccuracyBoost 2, k_per_logint 50, kmax 50",
                "# broad: largest delta chi2 0.2, median 0.0031949, "
                "points >= 0.2: 1 of 23",
                "# focused: largest delta chi2 0.013151, median 0.000141, "
                "points >= 0.2: 0 of 19",
                "# time over the MCMC setting at the broad points (report only, "
                "3 OpenMP threads): CosmoLike 5.06 (ratio of the means), "
                "CAMB 13.2 (median of the per-point ratios), CosmoLike + CAMB "
                "13 (median of the per-point ratios)",
                "# not the timing count 5: these ratios are not Table 1 timings",
                "# rows kept from the previous record (same setting, finer reference "
                "and focused points): every focused row; their times come from that run",
                f"{probe}: 19 rows kept from the record; broad rows evaluated: [1, 4]",
                "# unfamiliar diagnostic: inspect this",
                "# WARNING: reference changed",
                "ERROR: failed to open output",
            ],
        )
        output = capsys.readouterr().out
        assert "12 MPI ranks" in output and "at least as strict as ΛCDM" in output
        assert "integration_accuracy_ss" not in output and "k_per_logint" not in output
        assert "23 checked, 22 passed, 1 failed" in output
        assert "Maximum Δχ² ≥ 0.2" in output
        assert "19 checked, 19 passed, 0 failed" in output
        assert "Median Δχ² 0.0032" in output and "Maximum Δχ² 0.013" in output
        assert "ΛCDM MCMC on broad w0wa points" in output and "5.06×" in output
        assert "not Table 1 timings" in output
        assert "19 rows reused" in output and "timings from an earlier run" in output
        assert "unfamiliar diagnostic" in output and "WARNING" in output
        assert "ERROR: failed to open output" in output


def test_w0wa_retime_titles_show_actual_ranks(capsys):
    """Check that the retiming headings state the caller's actual rank count.

    The retiming step runs its timing on one rank across settings, and
    the heading must say so with the rank count the caller supplied (9,
    or the singular "1 MPI rank"), for each retiming variant. A
    hard-coded count would misdescribe how a timing was taken.
    """
    names = ("w0wa_retime_both", "w0wa_retime_shear", "w0wa_retime_3x2pt")
    for name in names:
        show_step(stage=6, name=name, ranks=9, lines=["WARNING timing changed"])
        output = capsys.readouterr().out
        assert "9 MPI ranks" in output and "one rank across settings" in output
        assert "WARNING timing changed" in output
    show_step(stage=6, name="w0wa_retime_both", ranks=1, lines=[])
    assert "1 MPI rank" in capsys.readouterr().out


def test_ee2_report_names_each_failing_cosmology(capsys):
    """Check that every failing EE2 cosmology is named, whichever check failed.

    The benchmark compares both the full-precision and the printed
    vectors; here cosmology 2 fails the first and cosmology 9 the
    second. The report and its display must count both failures and
    print one FAIL line per failing cosmology, numbered as the input
    rows are, so the user knows which cosmology to rerun.
    """
    import numpy as np
    from shared_test_units.ee2_benchmark import report_measurements

    timings = {}
    for name, threads in (("original", None), ("cocoa1", 1), ("cocoa4", 4), ("cocoa8", 8)):
        timings[name] = {"omp_max_threads": threads, "mean_seconds": 0.001}
    full = np.zeros(10)
    printed = np.zeros(10)
    full[1] = 0.2
    printed[8] = 0.45
    report_measurements(
        distances=full,
        printed=printed,
        timings=timings,
        tolerance=0.2,
    )
    lines = capsys.readouterr().out.splitlines()
    show_step(
        stage=3,
        name="ee2_benchmark",
        ranks=1,
        lines=lines,
    )
    output = capsys.readouterr().out
    assert "10 checked, 8 passed, 2 failed" in output
    assert "FAIL EE2 cosmology 2 " in output
    assert "FAIL EE2 cosmology 9 " in output
    assert output.count("FAIL EE2 cosmology") == 2


def test_fiducial_ranks_and_warnings(capsys):
    """Check the fiducial-pytest totals across ranks with disjoint work.

    The ranks run disjoint test subsets (12, 9 and 0 tests), so the
    display must add the pytest summaries (19 checked) instead of taking
    one rank's line. A repeated scikit-learn version warning must be
    condensed to one readable sentence, and routine emulator notices,
    progress bars and documentation links stay in the log.
    """
    warning = (
        "  InconsistentVersionWarning: Trying to unpickle estimator PCA "
        "from version 1.9.0 when using version 1.6.1. This might lead to problems."
    )
    lines = [
        "Fiducial tests per rank: [12, 9, 0]",
        "ss...............                   [100%]",
        "12 passed, 178 deselected in 2.80s",
        "====================== warnings summary =======================",
        "data_vector/test_emul2.py::test_providers[EXAMPLE_EMUL2_EVALUATE1.yaml]",
        warning,
        warning,
        "  EmulatorWarning: [emulmps] Boost model covers k <= 48.64 1/Mpc, "
        "linear model k <= 100: using both on the common range.",
        "  EmulatorWarning: [emulmps] Nonlinear boost model loaded from /a/model.keras",
        "-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html",
        "7 passed, 2 skipped, 181 deselected, 32 warnings in 61.45s (0:01:01)",
    ]
    show_step(
        stage=3,
        name="fiducial_pytest",
        ranks=3,
        lines=lines,
    )
    output = capsys.readouterr().out
    assert "19 checked, 19 passed, 0 failed, 2 skipped in 61.45 s" in output
    assert output.count("PCA saved with scikit-learn 1.9.0, loaded with 1.6.1") == 1
    assert "deselected" not in output and "EXAMPLE_EMUL2" not in output
    assert "model.keras" not in output and "https://" not in output
    assert "Boost model covers" not in output and "shared range" not in output
    assert "[100%]" not in output and "warnings summary" not in output


def test_emulator_notices_stay_in_log_and_failures_show(capsys):
    """Check that emulator notices hide, while an emulator FAIL shows.

    The emulmps load notices are routine and stay in the log, but a line
    that starts with FAIL must reach the terminal even when its text
    looks like one of the hidden notices. The input list stays unchanged
    so the log keeps the notices.
    """
    lines = [
        "EmulatorWarning: [emulmps] Boost model covers k <= 48.64 1/Mpc, "
        "linear model k <= 100: using both on the common range.\n",
        "EmulatorWarning: [emulmps] Nonlinear boost model loaded from /a/model.keras\n",
        "FAIL EmulatorWarning: [emulmps] model prediction is nonfinite\n",
    ]
    original = lines.copy()
    show_step(stage=3, name="thread_checks_shear", ranks=2, lines=lines)
    output = capsys.readouterr().out
    assert "Boost model covers" not in output and "model.keras" not in output
    assert "FAIL EmulatorWarning: [emulmps] model prediction is nonfinite" in output
    assert lines == original


def test_fiducial_failure_and_incomplete_results(capsys):
    """Check that missing rank summaries never read as a passing step.

    With two ranks announced but only one pytest summary present (and a
    progress bar showing an F), the display must report the step as
    incomplete with a visible failure, never "0 failed". Once the second
    rank's summary and the failed test's lines arrive, it must show the
    combined counts, the failing test name and its assertion message.
    """
    lines = [
        "Fiducial tests per rank: [2, 1]",
        "1 passed, 2 deselected in 0.80s",
        "...........F....                    [100%]",
    ]
    show_step(
        stage=3,
        name="fiducial_pytest",
        ranks=2,
        lines=lines,
    )
    partial = capsys.readouterr().out
    assert "Incomplete fiducial" in partial
    assert "0 failed" not in partial
    assert "failure" in partial

    lines.extend([
        "E           AssertionError: missing prediction",
        "FAILED test_vectors.py::test_repeat - AssertionError: missing prediction",
        "1 failed, 1 passed, 1 deselected in 10.20s",
    ])
    show_step(
        stage=3,
        name="fiducial_pytest",
        ranks=2,
        lines=lines,
    )
    output = capsys.readouterr().out
    assert "3 checked, 2 passed, 1 failed" in output
    assert "test_repeat" in output and "missing prediction" in output
    assert "Incomplete" not in output


def test_fastpt_counts_only_root_checks(capsys):
    """Check the FAST-PT counts when only rank zero checks the references.

    Both ranks compute the same sweeps but only rank zero compares them
    with the references, so its larger pytest summary (5 passed) is the
    step's count and the helper rank's lines are noise. A failure must
    turn into a WARNING, and a run where rank zero's summary never
    arrived must read as incomplete, not as passing.
    """
    lines = [
        "MPI test rank 1  test_error_budget  setup 2 s  call 0 s  teardown 0 s",
        "MPI FAST-PT rank 1  45 comparisons  98.000 s before gather",
        "3 passed in 102.10s (0:01:42)",
        "5 passed in 103.22s (0:01:43)",
    ]
    show_step(stage=3, name="fastpt_high", ranks=2, lines=lines)
    output = capsys.readouterr().out
    assert "FAST-PT tests\t5 checked, 5 passed, 0 failed in 103.22 s" in output
    assert "rank 1" not in output and "test_error_budget" not in output

    lines[-1] = "1 failed, 4 passed in 103.22s (0:01:43)"
    show_step(stage=3, name="fastpt_high", ranks=2, lines=lines)
    output = capsys.readouterr().out
    assert "WARNING" in output and "0 failed" not in output

    show_step(stage=3, name="fastpt_default", ranks=2, lines=lines[:-1])
    output = capsys.readouterr().out
    assert "Incomplete" in output and "0 failed" not in output
