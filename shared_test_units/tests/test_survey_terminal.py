"""Check concise survey step output against Roman bias and Fisher log shapes.

The survey runner saves complete worker output with tee, then calls
``show_step`` to give a readable terminal summary. Roman Fourier and Roman KL
use the same bias preflight and comparison producers but have different
matched multipole caps and numbers of quadratic galaxy bias parameters.
These tests feed short, representative logs to the display without running
the numerical model. A failure means a setup fact or a real error was hidden,
or raw JSON, rank chatter, and traceback boilerplate reached the terminal.
"""

import json
import re

import pytest

from shared_test_units.terminal_output import show_step


@pytest.mark.parametrize(
    "case, cap, quadratic_count",
    [("roman_fourier", 225, 8), ("roman_kl", 4000, 10)],
)
@pytest.mark.parametrize("joint", [False, True])
def test_bias_check_summarizes_roman_preflight(
    capsys, case, cap, quadratic_count, joint,
):
    """Distinguish joint Fisher draws from legacy flat-prior bias additions.

    The settings record can contain large CAMB dictionaries, paths, and
    hashes. The terminal needs only enough facts to identify the checked
    projection modes; tee keeps the complete JSON for reproduction.
    """
    report = {
        "case": "2x2pt",
        "modes": {
            name: {
                "native": {
                    "lmax_nonlimber": cap,
                    "nonlimber_lowrank_lmax": cap,
                    "nonlimber_lowrank_rank": rank,
                    "nonlimber_accuracyboost": radial,
                },
                "physical_camb": {"halofit_version": "mead2020"},
            }
            for name, rank, radial in (
                ("fkem", 5, 4),
                ("svd5", 5, 4),
                ("svd16", 16, 4),
                ("fkem_radial", 5, 16),
                ("svd16_radial", 16, 16),
            )
        },
        "point_file": f"/private/tmp/{case}/points.json",
        "point_sha256": "a" * 64,
        "quadratic_names": [f"B2_{index}" for index in range(quadratic_count)],
        "quadratic_prior": [-3.0, 3.0],
        "focused_scope": "Original survey coordinates only; b2 draws use flat prior",
        "matched_gg_cap": cap,
        "matched_gs_cap": cap,
        "radial_base": 4.0,
        "radial_refined": 16.0,
    }
    if joint:
        report["focused_scope"] = "Joint Fisher including all active quadratic biases"
        report["fisher_names"] = (
            [f"cosmology_{index}" for index in range(37)]
            + report["quadratic_names"]
        )
        report["focused_count"] = 25
        report["broad_count"] = 25
    lines = json.dumps(report, indent=2).splitlines(keepends=True)
    original = lines.copy()

    show_step(stage=2, name="bias_check_2x2pt", ranks=1, lines=lines)
    output = capsys.readouterr().out

    assert "2×2pt" in output
    assert str(quadratic_count) in output and "[-3" in output
    assert str(cap) in output
    assert "4" in output and "16" in output
    for mode in ("FKEM", "SVD5", "SVD16"):
        assert mode.lower() in output.lower()
    assert "points.json" not in output
    assert "point_sha256" not in output and "a" * 64 not in output
    assert "physical_camb" not in output and "halofit_version" not in output
    if joint:
        assert "joint Fisher over" in output and "25 separate broad-prior" in output
        assert "independent b₂ draws" not in output
    else:
        assert "independent b₂ draws" in output
        assert "original survey coordinates only" in output
    assert lines == original


def test_bias_fisher_keeps_summary_and_distinct_errors(capsys):
    """Show the producer's counts and errors while leaving raw details in the log."""
    lines = [
        "MPI rank 0: derivative 1/45 in 2.5 s\n",
        "Raw Fisher matrix: [[1.0, 0.0], [0.0, 2.0]]\n",
        '  "error_estimates": [0.1, 0.2],\n',
        "WARNING: Fisher derivative step was reduced\n",
        "Traceback (most recent call last):\n",
        '  File "/long/path/survey_bias.py", line 100, in run_case\n',
        "RuntimeError: masked Fisher covariance is singular\n",
        "Joint Fisher    45 parameters    25 focused points "
        "(13 inner, 12 shell)    25 broad-prior points\n",
    ]
    original = lines.copy()
    show_step(stage=2, name="bias_fisher_3x2pt", ranks=6, lines=lines)
    output = capsys.readouterr().out
    assert "3×2pt" in output and "Draw joint Fisher points" in output
    assert "Joint Fisher    45 parameters    25 focused points" in output
    assert "(13 inner, 12 shell)    25 broad-prior points" in output
    assert "WARNING: Fisher derivative step was reduced" in output
    assert "RuntimeError: masked Fisher covariance is singular" in output
    assert "MPI rank 0: derivative" not in output and "Raw Fisher matrix" not in output
    assert "error_estimates" not in output
    assert "Traceback" not in output and "/long/path" not in output
    assert lines == original


def test_bias_fisher_missing_summary_warns_and_keeps_error(capsys):
    """An interrupted Fisher calculation cannot look complete."""
    show_step(
        stage=2,
        name="bias_fisher_2x2pt",
        ranks=6,
        lines=["ValueError: Fisher matrix is not positive definite\n"],
    )
    output = capsys.readouterr().out
    assert "Missing joint Fisher summary" in output
    assert "ValueError: Fisher matrix is not positive definite" in output


def test_bad_bias_check_json_warns_and_keeps_real_error(capsys):
    """A broken settings record must not consume the worker's exception."""
    lines = [
        '{"case": "2x2pt", "modes": {\n',
        '  "point_file": "/private/tmp/points.json"\n',
        "RuntimeError: covariance could not be loaded\n",
    ]
    show_step(stage=2, name="bias_check_2x2pt", ranks=1, lines=lines)
    output = capsys.readouterr().out
    assert re.search(r"warn", output, re.I)
    assert "RuntimeError: covariance could not be loaded" in output
    assert "points.json" not in output


def test_bias_compare_keeps_named_rows_and_focused_failure(capsys):
    """Show both samples and the authoritative failure without MPI clutter.

    The focused exception describes points that exceeded the strict 0.2
    bound. A broad maximum is diagnostic, even when it is much larger.
    The exception, rather than a rounded table cell, establishes the FAIL.
    """
    details = ", ".join(
        f"fkem_vs_svd5 point {index}: {0.26 + index / 100:.4g}"
        for index in range(25)
    )
    details = details.replace("point 0: 0.26,", "point 0: 0.9996,")
    lines = [
        "[202[2026-12-16 01:48:59.062] [info] init_ntomo_powerspectra: "
        "GGL pair L0-S0 is excluded\n",
        "2x2pt fkem_vs_svd5: focused max 0.9996; broad max 3.018e+05\n",
        "2x2pt fkem_vs_svd16: focused max 0.9996; broad max 3.018e+05\n",
        "2x2pt svd5_vs_svd16: focused max 9.223e-06; broad max 0.03884\n",
        "Traceback (most recent call last):\n",
        '  File "/long/python/site-packages/mpi4py/run.py", line 214, in main\n',
        "ValueError: 2x2pt focused projection distances exceed 0.2: "
        + details + "\n",
        "MPI_ABORT was invoked on rank 0 in communicator MPI_COMM_WORLD\n",
    ]
    original = lines.copy()
    show_step(stage=2, name="bias_compare_2x2pt", ranks=6, lines=lines)
    output = capsys.readouterr().out

    for name in ("FKEM vs SVD5", "FKEM vs SVD16", "SVD5 vs SVD16"):
        assert name in output
    assert "1.00" in output and "301,800" in output
    assert "FAIL" in output and "focused" in output and "0.2" in output
    assert "Traceback" not in output and "mpi4py" not in output
    assert "MPI_ABORT" not in output and "GGL pair" not in output
    assert len(output) < 1300
    assert lines == original


def test_bias_compare_does_not_infer_failure_from_rounded_value(capsys):
    """The display must not turn a passing full-precision score into FAIL."""
    show_step(
        stage=2,
        name="bias_compare_2x2pt",
        ranks=6,
        lines=[
            "2x2pt fkem_vs_svd5: focused max 0.19996; broad max 0.8\n",
            "2x2pt svd5_vs_svd16: focused max 0.001; broad max 0.02\n",
        ],
    )
    output = capsys.readouterr().out
    assert "FKEM vs SVD5" in output and "0.8" in output
    assert "FAIL" not in output


def test_bias_compare_keeps_unrelated_exception(capsys):
    """A non-threshold worker failure must remain visible to the operator."""
    lines = [
        "2x2pt fkem_vs_svd5: focused max 0.03; broad max 0.3\n",
        "Traceback (most recent call last):\n",
        '  File "/long/path/survey_bias.py", line 100, in run_case\n',
        "RuntimeError: masked covariance is singular\n",
    ]
    show_step(stage=2, name="bias_compare_2x2pt", ranks=6, lines=lines)
    output = capsys.readouterr().out
    assert "RuntimeError: masked covariance is singular" in output
    assert "0.03" in output


def test_fisher_hides_only_native_ggl_notices(capsys):
    """Interleaved spdlog fragments cannot mask a separate real error."""
    lines = [
        "[202[2026-12-16 01:41:26.513] [info] init_ntomo_powerspectra: "
        "GGL pair L0-S0 is excluded\n",
        "    1. Calculate the full Fisher matrix at Default accuracy\n",
        "6-12-16 01:41:26.513] [info] init_ntomo_powerspectra: "
        "GGL pair L8-S8 is excluded\n",
        "ERROR: Fisher covariance is singular\n",
        "[20[2026-12-16 01:41:45.102] [info] init_ntomo_powerspectra: "
        "GGL pair L7-S2 is excluded\n",
        "WARNING: GGL exclusion mask changed unexpectedly\n",
        "FoM convergence    1 checked, 0 passed, 1 failed\n",
    ]
    show_step(stage=1, name="fisher_summary_lcdm_3x2pt", ranks=6, lines=lines)
    output = capsys.readouterr().out
    assert "Calculate the full Fisher matrix" in output
    assert "1 checked, 0 passed, 1 failed" in output
    assert "ERROR: Fisher covariance is singular" in output
    assert "WARNING: GGL exclusion mask changed unexpectedly" in output
    assert "init_ntomo_powerspectra" not in output
    assert "GGL pair" not in output


def test_focused_counts_and_diagnostic_caps(capsys):
    """The cap diagnostic and broad points cannot turn into focused failures."""
    from shared_test_units.survey_bias import report_comparisons

    scores = {
        "fkem_vs_svd5": [0.19996] * 25 + [4.0] * 25,
        "svd2_production_caps_vs_svd2_matched": [2.5] * 50,
        "svd16_vs_svd16_radial": [0.2] + [0.0] * 49,
    }
    with pytest.raises(ValueError) as failure:
        report_comparisons(label="3x2pt", scores=scores)
    log = capsys.readouterr().out.splitlines()
    log.append(f"ValueError: {failure.value}")
    show_step(stage=2, name="bias_compare_3x2pt", ranks=6, lines=log)
    output = capsys.readouterr().out
    assert "50 checked, 49 passed, 1 failed" in output
    assert "FAIL  SVD16 radial refinement" in output
    assert "FAIL  SVD2" not in output and "FAIL  FKEM" not in output
    assert "0.19996" in output
    assert "SVD2 production vs matched caps" in output


def test_projection_reference_failure(capsys):
    """Distinguish disagreements between references from a failing candidate."""
    lines = [
        "  FAIL  integration_accuracy_ss   x4_to_x8_unstable at rows [36, 40, 48, 49]",
        "  FAIL  pk_z_refinement   x4_to_x8_unstable at rows [32, 40, 48]",
        "  FAIL  pk_k_refinement   x2_fails_focused at rows [5]",
        "Traceback (most recent call last):",
        '  File "/long/path/survey_accuracy.py", line 895, in report_projection',
        "ValueError: shear cannot certify the listed projection settings",
        "MPI_ABORT was invoked on rank 0 in communicator MPI_COMM_WORLD",
        "NOTE: invoking MPI_ABORT causes Open MPI to kill all MPI processes.",
    ]
    show_step(stage=2, name="projections_shear", ranks=6, lines=lines)
    output = capsys.readouterr().out
    assert "Cosmic shear" in output and output.count("FAIL") == 3
    assert "integration_accuracy_ss" in output and "[36, 40, 48, 49]" in output
    assert "pk_z_refinement" in output and "[32, 40, 48]" in output
    assert "×4 and ×8 references disagree" in output
    assert "×2 fails the focused check" in output
    assert "grid_selection.json" in output
    assert "Traceback" not in output and "MPI_ABORT" not in output


def test_projection_table_and_worker_diagnostics(capsys):
    """Keep measured values, mixed native warnings and worker failures."""
    lines = [
        "MPI work for projections rank 2: 4 rows in 32.09 s",
        "      Largest Δχ² vs ordinary settings          Focused    Broad",
        "      gg:SVD vs FKEM                            1e-06        3",
        "[2026-12-16 01:49:30.101] [info] init_ntomo_powerspectra: "
        "GGL pair L1-S2 is excluded WARNING: invalid mask",
        "prterun noticed that process rank 1 exited on signal 9 (Killed).",
        "RuntimeError: invalid redshift grid",
    ]
    show_step(stage=2, name="projections_3x2pt", ranks=6, lines=lines)
    output = capsys.readouterr().out
    assert "MPI work" not in output
    assert "gg:SVD vs FKEM" in output and "1e-06" in output
    assert "WARNING: invalid mask" in output
    assert "signal 9" in output and "RuntimeError: invalid redshift grid" in output


def test_survey_points_keep_the_source_probe(capsys):
    """The 2×2pt TATT draw uses the 3×2pt TATT proposal with its own priors."""
    show_step(
        stage=1, name="survey_draws", ranks=1,
        lines=[
            "  2x2pt_tatt   25 focused and 25 broad points   blocks gs, gg",
            "    Proposal uses survey_fisher/3x2pt_tatt/reference with this example's priors.",
            "  Survey inputs    1 checked, 1 passed, 0 failed",
        ],
    )
    output = capsys.readouterr().out
    assert "2×2pt with TATT" in output and "3×2pt with TATT" in output
    assert "25" in output and "gs, gg" in output and "1 checked, 1 passed" in output
    assert "survey_fisher/" not in output


def test_joint_survey_draws_show_counts_without_fisher_timings(capsys):
    """Show completed joint banks while keeping MPI derivative times in the log."""
    lines = [
        "1/45 omegam: 12.0 s\n",
        "2/45 ('lens_B1_1', 'lens_B2_1'): 7.3 s\n",
        "WARNING: one Fisher step was reduced\n",
        "  3x2pt_nla   25 joint Fisher focused and 25 broad points   blocks ss, gs, gg\n",
        "  Survey inputs    1 checked, 1 passed, 0 failed\n",
    ]
    show_step(stage=1, name="survey_draws", ranks=6, lines=lines)
    output = capsys.readouterr().out
    assert "3×2pt with NLA" in output
    assert "25" in output and "ss, gs, gg" in output
    assert "joint Fisher" in output and "1 checked, 1 passed" in output
    assert "WARNING: one Fisher step was reduced" in output
    assert "omegam: 12.0 s" not in output and "lens_B2_1" not in output


def test_joint_survey_preflight_marks_pending_without_counts(capsys):
    """A no-model preflight does not imply that its Fisher bank exists."""
    lines = [
        "  2x2pt_tatt   joint Fisher and points pending   blocks gs, gg\n",
        "  Survey inputs    1 checked, 1 passed, 0 failed\n",
        "ValueError: a separate case has an invalid Fisher mask\n",
    ]
    show_step(stage=1, name="survey_inputs", ranks=1, lines=lines)
    output = capsys.readouterr().out
    assert "2×2pt with TATT" in output and "gs, gg" in output
    assert "pending" in output and "1 checked, 1 passed" in output
    assert "ValueError: a separate case has an invalid Fisher mask" in output
    assert "25" not in output


def test_native_critical_and_cutoff_stay_visible(capsys):
    """A native critical error must survive the concise projection report."""
    show_step(stage=2, name="projections_shear", ranks=6, lines=[
        "[2026-12-16 01:49:30.101] [critical] invalid covariance",
        "  FAIL  pk_z_refinement   x16_to_x32_unstable at rows [32, 40, 48]",
    ])
    output = capsys.readouterr().out
    assert "[critical] invalid covariance" in output
    assert "Δχ² < 0.2" in output and "25–49 are broad" in output
    assert "×16 and ×32 references disagree" in output


def test_repeated_fisher_failure_and_distinct_causes(capsys):
    """Six MPI copies should print once, keeping the second distinct error."""
    message = "Fisher calibration failed: Fisher saved prediction does not reproduce its likelihood."
    lines = ["    1. Calculate the full Fisher matrix at Default accuracy\n"]
    lines.extend([message + "\n"] * 6)
    lines.extend([
        "Fisher calibration failed: input mask is empty\n",
        "MPI_ABORT was invoked on rank 2 in communicator MPI_COMM_WORLD\n",
        "Errorcode: 1\n",
        "NOTE: invoking MPI_ABORT causes Open MPI to kill all MPI processes.\n",
    ])
    show_step(stage=1, name="fisher_summary_lcdm_shear", ranks=6, lines=lines)
    output = capsys.readouterr().out
    assert "    1. Calculate" in output and "Cosmic shear" in output
    assert output.count(message) == 1 and "input mask is empty" in output
    assert "MPI_ABORT" not in output and "Errorcode:" not in output


def test_nonfinite_score_is_not_a_threshold_measurement(capsys):
    """A nonfinite focused value fails independently of the numerical bound."""
    from shared_test_units.survey_bias import report_comparisons

    scores = {"fkem_vs_svd5": [float("nan")] + [0.0] * 49}
    with pytest.raises(ValueError) as failure:
        report_comparisons(label="2x2pt", scores=scores)
    log = capsys.readouterr().out.splitlines()
    log.append(f"ValueError: {failure.value}")
    show_step(stage=2, name="bias_compare_2x2pt", ranks=6, lines=log)
    output = capsys.readouterr().out
    assert "25 checked, 24 passed, 1 failed" in output
    assert "nan" in output and "nonfinite" in output


def test_survey_replay_mismatch_deduplicates_mpi_frames(capsys):
    """All ranks see one mismatch between timing and scoring fingerprints."""
    cause = "ValueError: shear_tatt survey changed since its recorded selection"
    lines = [
        "Traceback (most recent call last):",
        '  File "survey_accuracy.py", line 1256, in distribute_with_references',
        "    check_root_phase(comm=comm, problem=problem)",
        "    raise ValueError(problem)",
        cause,
    ]
    show_step(stage=2, name="accuracy_shear_tatt", ranks=6, lines=lines * 6)
    output = capsys.readouterr().out
    assert output.count(cause) == 1
    assert "Traceback" not in output and "check_root_phase" not in output
