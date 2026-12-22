r"""Check survey accuracy from the joint prior draw to the final report.

How to read this file
---------------------
Start with the survey inputs and synthetic likelihoods. The first group
of tests follows the settings and saved references. The second checks
which data-vector rows each projection changes and how the covariance
couples different blocks. Read the joint sampling tests to see why the
same nuisance parameters must be used throughout a comparison.

pytest supplies tmp_path as an empty private directory. capsys collects
printed results. A pytest.raises block succeeds only if the tested call
rejects the input with the specified exception. A fingerprint is a hash
of the calculation inputs, used to reject out-of-date survey records.

From the activated Cocoa directory run the grid subset with

    S=external_modules/code/cosmolike_core/shared_test_units
    python -B "$S/worker_process.py" -m pytest -q -k grid_distances \
        "$S/tests/test_survey_pipeline.py"
"""

from copy import deepcopy
from hashlib import sha256
import json
import os
import unittest
from pathlib import Path
import re
import signal
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest
from cobaya.yaml import yaml_dump

from shared_test_units.common import assert_aborts
from shared_test_units.worker_process import run_worker
from shared_test_units.figures import plot_accuracy
from shared_test_units.native_integration import _native_postprocessing_choice
from shared_test_units.terminal_output import show_w0wa_accuracy_line
from shared_test_units.survey_driver import (
    Case,
    baseline_for_case,
    check_root_phase,
    checked_score_distribution,
    choose_reference,
    digest,
    distribute,
    grid_choice,
    ordered,
    plan_rows,
    previous_reference,
    publish,
    select,
    settings,
    store_reference,
    verify_thread_checks,
    COUNT,
)
from shared_test_units.survey_points_and_blocks import (
    _inside_test_region,
    draw_points,
    fisher_region,
    point_source,
)
from shared_test_units.survey_points_and_blocks import (
    choose_grids,
    grid_scores,
    native_post_trials,
    native_reference_source,
    CMB_BLOCKS,
    CLUSTER_BLOCKS,
    _refine_redshift_grid,
    block_layout,
    breakdown,
    check_blocks,
    check_block_sensitivity,
    draw_joint_points,
    projection_responses,
    variants,
)
from shared_test_units.survey_reporting import (
    _record,
    build_trials,
    _assemble_pair,
    _evaluate_pair,
    _markdown,
    _overhead_summary,
    _summaries,
)
from shared_test_units import (
    survey_driver as survey_accuracy,
    survey_points_and_blocks as survey_joint,
)
from shared_test_units.common import focused_limits
from shared_test_units.redshift_checks import _physical_covariance
from shared_test_units.survey_reporting import load
from shared_test_units.terminal_output import show_step


# Check how survey test points and accuracy settings lead to saved results.
#
# Read the sections in pipeline order: survey accuracy distributes and scores
# model evaluations; survey cost checks the expense of stricter controls;
# survey points draws cosmologies and nuisance parameters; survey refinement
# compares numerical grids; survey plots renders the saved accuracy scores.
# All model vectors here are small synthetic arrays, so the tests isolate
# bookkeeping and selection rules without running CosmoLike or CAMB.
#
# Terms used throughout this file:
#   - A focused point lies near the fiducial model in a Fisher approximation;
#     a broad point explores the prior. Both include varying nuisance values.
#   - Delta chi^2 = (candidate - reference)^T C^-1 (candidate - reference)
#     measures the prediction difference using the survey covariance C.
#   - A reference archive is a saved array file; its digest is a fingerprint
#     of the bytes used to detect changed data or settings on a later run.
#   - Provenance is the record of which points, settings, code and survey
#     inputs produced an array. A payload is the saved array data itself.
#   - tmp_path is a private temporary directory supplied by pytest. A
#     pytest.raises(ValueError, match="text") block passes only if the code
#     rejects the input with that error and matching message text.
#   - @pytest.mark.parametrize repeats one test with each listed input.
#
# From Cocoa/ after activating its test environment, study archive reuse with:
#   python -B external_modules/code/cosmolike_core/shared_test_units/worker_process.py \
#     -m pytest -o addopts= -p no:cacheprovider -q -k native_post \
#     external_modules/code/cosmolike_core/shared_test_units/tests/test_survey_pipeline.py
# Remove ``-k native_post`` to run the whole module.


# ---------------------------------------------------------------------------
# survey accuracy
# ---------------------------------------------------------------------------
# Tests for the bookkeeping of shared_test_units/survey_driver.py.
#
# What the tested code does in the pipeline
# -----------------------------------------
# survey_driver.py is the driver behind each project's accuracy run. For
# one likelihood configuration it evaluates the full data vector (every
# two-point measurement the likelihood uses, stacked into one array) at 50
# fixed test cosmologies, under a ladder of candidate numerical settings
# and under a refined reference setting. Each candidate is scored at each
# point with Delta chi^2 = delta_d^T C^-1 delta_d, the difference
# delta_d between the candidate's prediction and the reference prediction,
# weighted by the inverse data covariance C. The first 25 points are
# "focused" (drawn near the fiducial model from a Fisher matrix, the local
# Gaussian approximation to the posterior); the last 25 are "broad" (drawn
# across the full prior range). The driver then selects the settings for
# MCMC and for postprocessing, and saves every step as a record (a JSON or
# npz file) so later runs resume instead of recomputing.
#
# The evaluations run under MPI: several copies of the program, each
# called a rank, split the work and exchange results. A "gather" sends
# every rank's values to one root rank; a "broadcast" sends one value from
# the root to every rank.
#
# Why these tests exist
# ---------------------
# The model evaluations themselves are exercised by each project's
# expensive data-vector tests. What can still fail silently is the
# bookkeeping around them, and a silent bookkeeping error corrupts a
# scientific decision: scores attached to the wrong points, a selection
# that ignores the cost budget, or a reused reference that was computed
# for different inputs. Every test here isolates one such rule with small
# synthetic inputs and temporary files, so no CosmoLike or CAMB run is
# needed and the suite stays fast.
#
# The tests fall into six groups:
#
# - Work distribution: plan_rows assigns each (setting, point) evaluation
#   to a rank, expensive settings first; ordered rebuilds the original
#   point order from the gathered per-rank results and refuses gaps and
#   duplicates.
# - Collective error paths: when the root rank finds a problem, every
#   rank must learn it before the next collective call, or the program
#   deadlocks (one rank raises while the others wait forever).
#   _BroadcastComm stands in for the MPI communicator.
# - The setting ladder: settings() builds the cumulative candidate trials
#   and the two reference targets, raising only the controls of the data
#   vector blocks the probe actually uses.
# - Selection: select() applies the committed rule. The base is the first
#   candidate whose 25 focused scores are all below 0.2; a stricter
#   candidate replaces it only with a median score gain of at least 0.1
#   at an added cost under 10% of the base (or under 0.01 s), in
#   CosmoLike time and in CAMB time separately; the postprocessing
#   setting is the cheapest eligible one with every broad score below
#   0.2, else the one with the smallest broad median.
# - Run records: the w0wa ladder starts from the matching fixed-dark-
#   energy (LCDM) selection, a 2x2pt case borrows its grid scan from the
#   containing 3x2pt record, and the score run refuses to start unless
#   the saved cache-and-thread preflight receipt covers exactly the
#   current candidates, points, survey and thread count.
# - Reference reuse and publication: the refined reference vectors are
#   the most expensive product of a run, so a later run may reuse them,
#   but only when its recorded origins match (sample, settings,
#   input fingerprint, survey identity, file checksum, successful step).
#   Any mismatch means the reference is out of date and must be
#   recomputed. publish() copies the science records into the project
#   and leaves machine-specific timings and large saved arrays local.
#
# What a failure means
# --------------------
# A failure points at the named function in survey_driver.py (or
# survey_points_and_blocks.py for the native-postprocessing source). Because the
# inputs are synthetic and fixed, a failure is a logic change in the
# driver, not a numerical regression of the physics code.


def _info():
    """Build a synthetic resolved input with every control at its ordinary value.

    A "resolved input" is the dictionary Cobaya assembles from a run yaml:
    a likelihood block with the CosmoLike controls and a theory block with
    the CAMB extra arguments. This one carries the per-block integration
    accuracy key of every data vector block (ss = shear-shear, gs =
    galaxy-shear, gg = galaxy clustering, gk/ks/kk = CMB lensing crosses,
    cg/cc/cs/n = cluster blocks), all at 1.0.

    Supplying every key on purpose forces settings() to decide which
    controls to raise from the case's active block list, never from which
    keys happen to be present.

    Returns:
      The synthetic resolved input mapping.
    """
    # Changing one field of the ordinary model isolates its effect on the prediction.
    native = {
        "accuracyboost": 1.0,
        "internal_accuracyboost": 1.0,
        "integration_accuracy": 1.0,
        "kmax_boltzmann": 5.0,
        "lmax": 1000,
        "lmax_nonlimber": 225,
        "nonlimber_accuracyboost": 1,
        "nonlimber_lowrank_gg": 0,
        "nonlimber_lowrank_rank": 8,
        "nonlimber_tolerance_gg": 0.1,
        "nonlimber_tolerance_gs": 0.1,
        "adopt_limber_gg": 1,
        "adopt_limber_gs": 1,
        "cluster_adopt_limber_cg": 1,
        "cluster_adopt_limber_cc": 1,
        "pk_z_refinement": 1,
        "pk_k_refinement": 1,
        "lensing_efficiency_refinement": 1,
        "fastpt_refinement": 1,
    }
    for block in ("ss", "gs", "gg", "gk", "ks", "kk", "cg", "n", "cc", "cs"):
        native[f"integration_accuracy_{block}"] = 1.0
    return {
        "likelihood": {"survey.combo": native},
        "theory": {"camb": {"extra_args": {
            "AccuracyBoost": 1.05,
            "lAccuracyBoost": 1.0,
            "k_per_logint": 10,
            "kmax": 10,
        }}},
    }


def test_nonlinear_tolerances_are_preserved():
    """Keep declared CAMB tolerances in every trial, including the references."""
    from shared_test_units.common import nonlinear_tolerances

    case = Case(example=1, probe="combo_3x2pt", reference="reference")
    info = _info()
    ordinary = settings(info=info, case=case)["ordinary"]
    assert not nonlinear_tolerances(options=ordinary["camb"])

    requested = {"halofit_tol": 1.e-7, "HMCode_sigma_tol": 1.e-6}
    info["theory"]["camb"]["extra_args"].update(requested)
    for previous in (None, ordinary):
        trials = settings(info=info, case=case, lcdm=previous)
        for trial in trials.values():
            assert requested == nonlinear_tolerances(options=trial["camb"])
    assert not nonlinear_tolerances(options=ordinary["camb"])
    # A refined reference adds coupled solver options. Its cost trials
    # must still use the same nonlinear prescription as the ordinary case.
    from shared_test_units.survey_reporting import build_trials
    refined = Case(
        example=1,
        probe="combo_3x2pt",
        reference="reference",
        refined_camb_reference=True,
    )
    ladder = settings(info=info, case=refined)
    saved = {"settings": ladder, "postprocessing": "ordinary"}
    for trial in build_trials(saved=saved, case=refined).values():
        assert requested == nonlinear_tolerances(options=trial["camb"])



@pytest.mark.parametrize("key", ["halofit_tol", "HMCode_sigma_tol"])
def test_nonlinear_tolerance_limits(key):
    """Reject unsupported options before the first expensive survey score."""
    from shared_test_units.common import nonlinear_tolerances

    for value in (True, 0., -1., 1., np.nan, np.inf, "1e-6"):
        with pytest.raises(ValueError, match=key):
            nonlinear_tolerances(options={key: value})


@pytest.mark.parametrize("size", [1, 2, 18])
def test_plan_rows_balances_weighted_work_at_supported_rank_counts(size):
    """Check that plan_rows spreads weighted work evenly over the ranks.

    Four jobs of 50 rows each get relative costs 1, 3, 7 and 14 (a row is
    one model evaluation at one point; the weight imitates how much slower
    a refined setting runs). The plan must give every row a valid owner
    rank, keep the heaviest and lightest rank within one maximal weight of
    each other, and put the first rows of the most expensive job on
    distinct ranks, so the costly evaluations start everywhere at once.

    The test then replays the full round trip: it collects each rank's
    (index, result) pairs in a scrambled per-rank order, as a real MPI
    gather may deliver them, and checks that ordered() still restores the
    exact original row order. An uneven plan wastes wall time; a wrong
    restore attaches scores to the wrong points.

    Arguments:
      size = number of MPI ranks in the synthetic allocation; 1, 2 and 18
             cover serial, minimal-parallel and a rank count that does
             not divide the 50 rows evenly.
    """
    counts = [50, 50, 50, 50]
    weights = [1, 3, 7, 14]
    # The weights model different per-row runtimes, so balancing row counts
    # alone would leave the most expensive setting concentrated on one rank.
    plan = plan_rows(counts=counts, size=size, weights=weights)
    assert [len(owners) for owners in plan] == counts
    load = [0] * size
    for weight, owners in zip(weights, plan, strict=True):
        for owner in owners:
            assert 0 <= owner < size
            load[owner] += weight
    assert max(load) - min(load) <= max(weights)
    assert set(plan[-1][:size]) == set(range(size))
    gathered = [[] for _ in range(size)]
    expected = []
    for job, owners in enumerate(plan):
        for row, owner in enumerate(owners):
            value = (job, row)
            expected.append(value)
            gathered[owner].append((len(expected) - 1, value))
    for group in gathered:
        group.reverse()
    # MPI may gather groups in a different order from the original rows.
    # Restoring the indices is what keeps each score with its cosmology.
    assert ordered(groups=list(reversed(gathered)), count=len(expected)) == expected


def test_ordered_restores_original_rows_and_rejects_gaps_or_duplicates():
    """Check that ordered() restores point order and refuses broken gathers.

    After an MPI gather, the root rank holds one list of (original index,
    result) pairs per rank, in whatever order each rank produced them.
    ordered() must rebuild the single list in original point order, so
    that score number i always belongs to point number i.

    The test checks the restore on scrambled groups with an empty rank,
    then the three ways a gather can be broken: a missing row, the same
    row delivered twice, and a row index outside the expected range. Each
    must raise a ValueError instead of returning a quietly shifted or
    padded list, which would attach scores to the wrong cosmologies.
    """
    # A gather may arrive scrambled; the original index, not arrival order, owns each score.
    groups = [[(3, "d"), (0, "a")], [], [(2, "c"), (1, "b")]]
    assert ordered(groups=groups, count=4) == ["a", "b", "c", "d"]
    with pytest.raises(ValueError, match="Missing MPI row 1"):
        ordered(groups=[[(0, "a")], [(2, "c")]], count=3)
    with pytest.raises(ValueError, match="duplicate row 0"):
        ordered(groups=[[(0, "a")], [(0, "b")]], count=2)
    with pytest.raises(ValueError, match="Unexpected or duplicate row 3"):
        ordered(groups=[[(3, "d")]], count=3)


class _BroadcastComm:
    """A stand-in for an mpi4py communicator in a two-rank error-path test.

    A real communicator connects separate processes; the tests run in one
    process, so this class imitates only what the checked phase calls:
    Get_rank and Get_size describe a fixed two-rank world, gather returns
    the root's own value as a one-element list, and bcast hands the
    root's value to the root itself and the prepared root_problem to the
    other rank. No message is actually sent. The tests need it to execute
    both ranks' code paths of check_root_phase and
    checked_score_distribution without launching MPI.
    """

    def __init__(self, rank, root_problem=None):
        self.rank = rank
        self.root_problem = root_problem

    def Get_rank(self):
        return self.rank

    def Get_size(self):
        return 2

    def gather(self, value, root):
        if self.rank == root:
            return [value]
        return None

    def bcast(self, value, root):
        if self.rank == root:
            return value
        return self.root_problem


@pytest.mark.parametrize("rank", [0, 1])
def test_root_failure_reaches_each_rank_before_next_phase(rank):
    """Check that a root-rank failure stops every rank, not only the root.

    check_root_phase runs after a phase whose validation happens on rank
    zero only. If rank zero raised alone, the other ranks would move on
    and wait at the next collective call forever (a deadlock). The
    function therefore broadcasts the problem, and every rank must raise
    the same ValueError. The test runs the root's view (it found the
    problem itself) and the other rank's view (it learns the problem from
    the broadcast).

    Arguments:
      rank = the rank whose code path the stand-in communicator plays.
    """
    # Both fake ranks must receive the root failure before either enters another collective call.
    comm = _BroadcastComm(rank=rank, root_problem="survey identity changed")
    problem = "survey identity changed" if rank == 0 else None
    with pytest.raises(ValueError, match="survey identity changed"):
        check_root_phase(comm=comm, problem=problem)


@pytest.mark.parametrize("rank", [0, 1])
def test_distribution_error_reaches_each_rank(rank, tmp_path):
    """Check the same stop-every-rank rule inside the score distribution.

    The distribution gathers each rank's survey identity (a digest of the
    covariance, mask and data it loaded) on rank zero and requires them to
    agree: ranks that silently loaded different survey inputs would give
    scores that cannot be compared. With an empty trial list no rank
    establishes an identity, so rank zero's distribution fails; on the
    other rank the stand-in communicator delivers the same message through
    the broadcast. Both ranks must raise the ValueError instead of moving
    on to later collective work.

    Arguments:
      rank = the rank whose code path the stand-in communicator plays.
      tmp_path = a survey root path; never read, because the failure
                 arrives before any evaluation.
    """
    # A broken root packet is broadcast so workers do not wait forever in the next MPI phase.
    comm = _BroadcastComm(
        rank=rank,
        root_problem="MPI ranks used different covariance, mask or data",
    )
    with pytest.raises(ValueError, match="MPI ranks used different covariance"):
        checked_score_distribution(
            comm=comm,
            project=tmp_path,
            case=Case(1, "cosmic_shear", "reference"),
            info={},
            trials={},
            points=[{"omega": 0.3}],
        )


@pytest.mark.parametrize(
    "probe,active,inactive,reference_floor",
    [
        ("combo_3x2pt", ("ss", "gs", "gg"), ("gk", "cg"), 2),
        ("combo_6x2pt", ("ss", "gs", "gg", "gk", "ks", "kk"), ("cg",), 2),
        ("combo_6x2pt_N", ("ss", "gs", "gg", "cg", "n", "cc", "cs"),
         ("gk",), 3),
    ],
)
def test_settings_raise_only_active_integration_controls(
    probe, active, inactive, reference_floor,
):
    """Check that settings() raises only the controls of active blocks.

    Each data vector block has its own integration accuracy control
    (integration_accuracy_ss, _gs, ...). The candidate ladder must raise
    the controls of the blocks the probe actually computes: to at least 2
    in the denser_integrals trial, to the reference floor in the reference
    target, and to at least 4 in the finer target. A block the probe never
    computes must stay at 1.0 in the reference: raising it would only slow
    the most expensive evaluations without changing the data vector. The
    grid refinement control pk_z_refinement follows the same 2/4/8 ladder.

    Arguments:
      probe = probe combination whose blocks are active.
      active = block suffixes that combination computes.
      inactive = block suffixes it never computes.
      reference_floor = minimum per-block integration factor of the
                        reference target (3 when cluster counts are
                        active, else 2).
    """
    # The input carries every block key; only blocks in this probe may receive a raised factor.
    case = Case(example=1, probe=probe, reference="reference")
    trials = settings(info=_info(), case=case)
    for block in active:
        key = f"integration_accuracy_{block}"
        assert trials["denser_integrals"]["native"][key] >= 2
        assert trials["reference"]["native"][key] >= reference_floor
        assert trials["finer"]["native"][key] >= 4
    for block in inactive:
        key = f"integration_accuracy_{block}"
        assert trials["reference"]["native"][key] == 1.0
    assert trials["denser_grids"]["native"]["pk_z_refinement"] >= 2
    assert trials["reference"]["native"]["pk_z_refinement"] >= 4
    assert trials["finer"]["native"]["pk_z_refinement"] >= 8


@pytest.mark.parametrize("refined", [False, True])
def test_angular_accuracy_is_measured_before_selection(refined):
    """A broad improvement must come from a scored postprocessing trial."""
    case = Case(1, "cosmic_shear", ".", refined_camb_reference=refined)
    ladder = settings(info=_info(), case=case)
    assert ladder["ordinary"]["camb"]["lAccuracyBoost"] == 1
    assert ladder["post_ordinary"]["camb"]["lAccuracyBoost"] == 2
    assert ladder["post_ordinary"]["native"] == ladder["ordinary"]["native"]

    # Even a perfect broad-only result must not enter the MCMC timing budget.
    scores = {}
    times = {}
    for name in ladder:
        if name in ("reference", "finer"):
            continue
        scores[name] = [0.15] * COUNT + [1.] * COUNT
        if not name.startswith("post_"):
            times[name] = [[1., 1.]] * 10
    scores["post_ordinary"] = [0.] * (2 * COUNT)
    assert select(scores, times) == ("ordinary", "ordinary", "post_ordinary")

    # A stricter MCMC choice must carry through to the broad comparison.
    scores["denser_camb"] = [0.] * (2 * COUNT)
    scores["post_denser_camb"] = [0.] * (2 * COUNT)
    assert select(scores, times) == ("ordinary", "denser_camb", "post_denser_camb")
    assert ladder["post_denser_camb"]["camb"]["lAccuracyBoost"] == 3
    scores["post_denser_camb"][0] = 0.2
    with pytest.raises(ValueError, match="postprocessing"):
        select(scores, times)


@pytest.mark.parametrize("engine", (0, 1))
@pytest.mark.parametrize("probe", ("combo_3x2pt", "combo_2x2pt"))
def test_fourier_reference_covers_the_same_bands(
    engine,  # FKEM or SVD clustering
    probe,  # joint measurement or the galaxy subset
):
    """Changing the reference resolution must not change the projection model."""
    from shared_test_units.fourier_scans import REFERENCE_CAP

    info = _info()
    native, = info["likelihood"].values()
    native.update(
        nonlimber_lowrank_gg=engine,
        nonlimber_lowrank_lmax=4000 if engine else 150,
        nonlimber_lowrank_rank=2,
        adopt_limber_gg=0,
        adopt_limber_gs=0,
    )
    ordinary = settings(info=info, case=Case(2, probe, "."))
    fourier = settings(info=info, case=Case(2, probe, ".", fourier_bands=True))
    assert 5000 == REFERENCE_CAP
    for name in ordinary:
        if name not in ("reference", "finer"):
            assert fourier[name] == ordinary[name]
            continue

        # Real-space references keep their ladder. Only the Fourier
        # cutoffs change, including the separate SVD cap when active.
        expected = deepcopy(ordinary[name])
        old = expected["native"]
        assert old["lmax_nonlimber"] == (800 if "reference" == name else 1600)
        old["lmax_nonlimber"] = REFERENCE_CAP
        if engine:
            old["nonlimber_lowrank_lmax"] = REFERENCE_CAP
        assert expected == fourier[name]
    assert fourier["reference"]["camb"] != fourier["finer"]["camb"]


def test_installed_fourier_surveys_use_full_band_references(pytestconfig):
    """Check the real driver declarations, including each generated TATT copy."""
    from shared_test_units.fourier_scans import REFERENCE_CAP
    from shared_test_units.tests.test_workers_and_distribution import launch_projects

    root = Path(__file__).resolve().parents[5]
    checked = 0
    for project in launch_projects(root=root, pytestconfig=pytestconfig):
        if not (project / "tests/data_vector/accuracy_run.py").is_file():
            continue
        if not (project / "tests/survey_test_settings.py").is_file():
            continue
        layout = load(project=project, required=("bias_fourier_layout",))
        if not layout["bias_fourier_layout"]:
            continue
        for label, case in survey_accuracy.cases(project=project).items():
            if "gg" not in case.active:
                continue
            # The project chooses the layout. Use synthetic numerical inputs
            # so a core-only test needs no survey data or compiled interface.
            ladder = settings(info=_info(), case=case)
            for name in ("reference", "finer"):
                native = ladder[name]["native"]
                assert REFERENCE_CAP == native["lmax_nonlimber"], (project, label)
            checked += 1
    if checked == 0:
        pytest.skip("No installed Fourier galaxy survey was selected")


def test_reference_failure_names_every_row_and_keeps_the_strict_limit():
    """A broad reference failure blocks selection even with perfect focus scores."""
    scores = [0.] * (2 * COUNT)
    survey_accuracy._check_reference_stability(label="3x2pt", stability=scores)
    scores[25] = 1.05299
    scores[43] = 0.2
    with pytest.raises(ValueError, match=r"broad row 25.*\[25, 43\].*distances.json"):
        survey_accuracy._check_reference_stability(label="3x2pt", stability=scores)
    scores[0] = np.nan
    with pytest.raises(ValueError, match="invalid"):
        survey_accuracy._check_reference_stability(label="3x2pt", stability=scores)


def test_reference_solver_has_independent_angular_and_transfer_costs():
    """Vary the multipole limit independently of the coupled solver tolerances."""
    case = Case(1, "cosmic_shear", ".", refined_camb_reference=True)
    ladder = settings(info=_info(), case=case)
    saved = {"settings": ladder, "postprocessing": "post_ordinary"}
    costs = build_trials(saved=saved, case=case)
    solver = costs["postprocessing + camb.reference_solver"]["camb"]
    angular = costs["postprocessing + camb.lAccuracyBoost"]["camb"]
    assert angular == dict(ladder["post_ordinary"]["camb"], lAccuracyBoost=4)
    assert solver["lAccuracyBoost"] == 2
    assert solver["AccuracyBoost"] == 4
    assert solver["Accuracy.IntTolBoost"] == solver["Accuracy.neutrino_q_boost"] == 0.75
    assert solver["DoLateRadTruncation"] is False
    assert solver["k_per_logint"] == solver["kmax"] == 10

    for name, level, density in (("reference", 4, 50), ("finer", 5, 70)):
        camb = ladder[name]["camb"]
        assert camb["AccuracyBoost"] == camb["lAccuracyBoost"] == level
        assert camb["k_per_logint"] == camb["kmax"] == density
        assert camb["Accuracy.neutrino_q_boost"] * level == 3
        assert camb["Accuracy.IntTolBoost"] * level == 3
        for key in camb:
            wrong = deepcopy(saved)
            wrong["settings"][name]["camb"][key] = np.nan
            with pytest.raises(ValueError, match="CAMB"):
                build_trials(saved=wrong, case=case)


def test_reference_controls_never_reach_the_mcmc_yaml(tmp_path):
    """Reject a reference label or a copied reference disguised as an ordinary row."""
    case = Case(1, "cosmic_shear", ".", refined_camb_reference=True)
    folder = tmp_path / "tests/data_vector/survey_accuracy/shear"
    folder.mkdir(parents=True)
    ladder = settings(info=_info(), case=case)
    ladder["wrong"] = ladder["reference"]
    for key in ("reference", "finer", "post_ordinary", "wrong"):
        record = {"label": "shear", "selected": key, "settings": ladder}
        (folder / "results.json").write_text(json.dumps(record))
        with pytest.raises(ValueError, match="MCMC"):
            survey_accuracy.selection(tmp_path, "shear")


def test_masked_pair_inherits_parent_even_if_another_post_trial_fails():
    """A faster 2×2pt candidate cannot veto the selected 3×2pt comparison."""
    ladder = settings(info=_info(), case=Case(2, "combo_2x2pt", "3x2pt"))
    parent = {"selected": "ordinary", "postprocessing": "post_ordinary",
              "settings": deepcopy(ladder)}
    scores = {
        "ordinary": [0.15] * (2 * COUNT), "post_ordinary": [0.01] * (2 * COUNT),
        "denser_camb": [0.] * (2 * COUNT), "post_denser_camb": [0.2] * (2 * COUNT),
    }
    choices = survey_accuracy._subset_choices(label="2x2pt", ladder=ladder,
                                               scores=scores, parent=parent)
    assert choices == ("ordinary", "ordinary", "post_ordinary")
    parent["settings"]["post_ordinary"]["camb"]["lAccuracyBoost"] = 3
    with pytest.raises(ValueError, match="CAMB controls"):
        survey_accuracy._subset_choices(label="2x2pt", ladder=ladder,
                                         scores=scores, parent=parent)


def test_combined_setting_requires_same_mcmc_and_broad_choices(tmp_path):
    """New paired times can change the selection even at identical input points."""
    ladder = settings(info=_info(), case=Case(1, "cosmic_shear", "."))
    result = {"inputs": "same", "survey": "same", "selected": "ordinary",
              "postprocessing": "post_ordinary", "settings": ladder, "scores": {}}
    combined = {"inputs": "same", "settings": ladder["post_ordinary"], "scores": [],
                "selection": survey_joint._post_source(result=result)}
    path = tmp_path / "combined_postprocessing.json"
    path.write_text(json.dumps(combined))
    survey_joint.include_post(folder=tmp_path, result=deepcopy(result))
    result["selected"] = "denser_camb"
    with pytest.raises(ValueError, match="current choices"):
        survey_joint.include_post(folder=tmp_path, result=result)


def test_settings_apply_saved_grid_floor_without_mutating_input():
    """Check that measured grid minima enter the ladder without side effects.

    The one-at-a-time focused grid checks can find that a control needs a
    floor above its ordinary value (here integration_accuracy_gk = 2.5 and
    pk_z_refinement = 3). settings() must put those floors into a separate
    local_grids trial, keep the ordinary trial at the unmodified values,
    and leave the caller's resolved input dictionary untouched: a mutated
    input would leak raised controls into every later use of the same
    configuration.
    """
    # Copying the resolved input prevents a measured grid floor from leaking into other cases.
    info = _info()
    original = deepcopy(info)
    case = Case(example=1, probe="combo_6x2pt", reference="reference")
    trials = settings(
        info=info,
        case=case,
        local={"integration_accuracy_gk": 2.5, "pk_z_refinement": 3},
    )
    assert trials["ordinary"]["native"]["integration_accuracy_gk"] == 1.0
    assert trials["local_grids"]["native"]["integration_accuracy_gk"] == 2.5
    assert trials["local_grids"]["native"]["pk_z_refinement"] == 3
    assert info == original


def test_select_uses_first_focused_pass_and_last_affordable_gain():
    """Check the three outputs of select() on one hand-built example.

    select() returns (base, selected, postprocessing). Here "ordinary"
    fails because one focused score equals 0.20 and the limit is strict
    (Delta chi^2 < 0.2), so "local" is the first focused pass and becomes
    the base. "denser" gains at least 0.1 in median score for about 5%
    added cost, within the 10% budget, so it becomes the selected MCMC
    setting. "dense_grid" would gain more but adds 20% CAMB time. Its
    angular refinement is the first postprocessing trial that passes
    at every broad point.
    """
    scores = {
        # The first 25 entries are focused; the final 25 are broad.
        # Equality with 0.2 fails because the scientific bound is strict.
        "ordinary": [0.20] * 25 + [0.4] * 25,
        "local": [0.16] * 25 + [0.4] * 25,
        "denser": [0.04] * 25 + [0.2] * 25,
        "dense_grid": [0.02] * 25 + [0.1] * 25,
        "post_denser": [0.03] * 25 + [0.2] * 25,
        "post_dense_grid": [0.01] * 25 + [0.05] * 25,
    }
    times = {
        # Each pair is [native seconds, CAMB seconds]. The denser grid costs
        # too much CAMB time even though its native time remains affordable.
        "ordinary": [[0.9, 0.9]] * 10,
        "local": [[1.0, 1.0]] * 10,
        "denser": [[1.05, 1.05]] * 10,
        "dense_grid": [[1.09, 1.2]] * 10,
    }
    assert select(scores=scores, times=times) == ("local", "denser", "post_dense_grid")


def test_select_rejects_exact_focused_limit_and_all_failing_candidates():
    """Check that the focused limit is strict and failure is loud.

    A single focused point scoring exactly 0.2 disqualifies a candidate:
    the requirement is Delta chi^2 < 0.2 at every one of the 25 focused
    points, not at most of them and not "up to 0.2". With no candidate
    passing, select() must raise instead of returning the least bad
    setting, because an MCMC run at a failing setting would be quietly
    inaccurate where the posterior lives.
    """
    # Equality at 0.2 is a failure because the focused accuracy requirement is strictly below it.
    scores = {"ordinary": [0.01] * 24 + [0.2] + [0.01] * 25}
    with pytest.raises(ValueError, match="No setting passes all 25 focused points"):
        select(scores=scores, times={"ordinary": [[1.0, 1.0]] * 10})


def test_select_compares_paired_native_and_camb_costs_to_same_base():
    """Check that the cost budget holds in CosmoLike and CAMB time separately.

    Each timing row holds the native (CosmoLike) and CAMB seconds of the
    same changing evaluation point, for ten points, so base and candidate
    are compared on paired work. The candidate camb_slow stays cheap on the
    native side but adds about 16% CAMB time; averaging the two would hide
    that, so it must be rejected. The candidate both_fast adds a few
    percent on both sides and wins. Both budgets must pass: a saving in one
    code never pays for an overrun in the other.
    """
    # Native and CAMB seconds each have their own budget against the same base setting.
    base_times = [[0.08 + 0.01 * index, 0.2 + 0.01 * index]
                  for index in range(10)]
    camb_slow = [[native + 0.005, camb + 0.04]
                 for native, camb in base_times]
    both_fast = [[native + 0.005, camb + 0.005]
                 for native, camb in base_times]
    scores = {
        "base": [0.17] * 50,
        "camb_slow": [0.03] * 50,
        "both_fast": [0.02] * 50,
        "post_both_fast": [0.01] * 50,
    }
    times = {
        "base": base_times,
        "camb_slow": camb_slow,
        "both_fast": both_fast,
    }
    assert select(scores=scores, times=times) == ("base", "both_fast", "post_both_fast")


def test_baseline_and_grid_choice_read_matching_run_records(tmp_path):
    """Check that the ladder floors are read from the matching run records.

    Two rules are exercised with synthetic JSON records. First, a w0wa
    case starts its ladder from the setting its fixed-dark-energy (LCDM)
    twin already selected: baseline_for_case must read that selection from
    the LCDM results.json named by the case, and return None when the case
    names no LCDM run. Second, a 2x2pt case reuses the grid scan of the
    3x2pt combination that contains it: grid_choice must return the
    controls that record resolved, and must raise when the record still
    lists an unresolved control, because silently keeping a default would
    skip a refinement the scan asked for.

    Arguments:
      tmp_path = temporary directory for the synthetic run records.
    """
    out = tmp_path / "tests/data_vector/survey_accuracy"
    baseline = out / "lcdm" / "results.json"
    # The varying-dark-energy run inherits a floor from its matching LCDM
    # run, while the 2x2pt probe borrows the containing 3x2pt grid scan.
    baseline.parent.mkdir(parents=True)
    chosen = {"native": {"accuracyboost": 2},
              "camb": _info()["theory"]["camb"]["extra_args"]}
    points = {"focused": list(range(COUNT)), "broad": list(range(COUNT, 2 * COUNT))}
    (baseline.parent / "points.json").write_text(json.dumps(points))
    ladder = {"ordinary": {"native": {"accuracyboost": 1}}, "denser": chosen}
    inputs = digest(["lcdm", ladder, points["focused"] + points["broad"], 5])
    record = {"label": "lcdm", "survey": "survey", "threads": 5, "inputs": inputs,
              "selected": "denser", "settings": ladder, "scores": {"denser": [0.] * 50}}
    baseline.write_text(json.dumps(record))
    times = {"inputs": inputs, "survey": "survey", "times": {"denser": [[1., 1.]] * 10}}
    survey_accuracy.save(path=tmp_path / "paired_times/lcdm.json", value=times)
    case = Case(example=1, probe="combo_2x2pt", reference="reference", lcdm="lcdm")
    assert baseline_for_case(case=case, out=out) == chosen
    chosen["camb"]["lAccuracyBoost"] = 2.
    baseline.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="paired MCMC"):
        baseline_for_case(case=case, out=out)
    assert baseline_for_case(case=Case(1, "combo_2x2pt", "reference"),
                             out=tmp_path) is None
    grid = tmp_path / "combo_3x2pt" / "grid_selection.json"
    grid.parent.mkdir()
    grid.write_text(json.dumps({"selected": {"pk_z_refinement": 2},
                                "unresolved": {}}))
    assert grid_choice(out=tmp_path, label="combo_2x2pt") == {
        "pk_z_refinement": 2,
    }
    grid.write_text(json.dumps({"selected": {},
                                "unresolved": {"pk_z_refinement": {}}}))
    with pytest.raises(ValueError, match="Unresolved integration controls"):
        grid_choice(out=tmp_path, label="combo_2x2pt")


def test_thread_receipt_rejects_missing_or_changed_candidates(tmp_path):
    """Check that the score run only starts on a matching preflight receipt.

    Before the expensive score run, a separate preflight checks each
    candidate setting for cache and thread problems and writes a receipt:
    one JSON entry per candidate with the setting name, the survey
    identity digest, the OMP_NUM_THREADS value and a digest of the trial
    plus the first points. verify_thread_checks must accept the receipt
    only when it covers exactly the current candidates in their order, the
    same points, the same survey and the same thread count.

    The test invalidates one binding at a time: a shortened receipt, a
    reordered one, a changed point, a different survey identity, a changed
    candidate setting and a changed thread count. Each must raise, because
    a receipt from different inputs proves nothing about this run.

    Arguments:
      tmp_path = temporary directory for the receipt file.

    Side effects: sets OMP_NUM_THREADS for the duration of the test and
    restores the previous value afterwards.
    """
    previous = os.environ.get("OMP_NUM_THREADS")
    # A valid receipt binds the exact points, trial order and thread count.
    # Restore the process environment even when a refusal assertion fails.
    os.environ["OMP_NUM_THREADS"] = "2"
    try:
        points = [{"omega": 0.3}, {"omega": 0.31}]
        trials = {"ordinary": {"native": {"accuracyboost": 1}},
                  "denser": {"native": {"accuracyboost": 2}}}
        receipt = []
        for name, trial in trials.items():
            receipt.append({
                "setting": name,
                "survey": "same-mask-covariance-data",
                "threads": 2,
                "inputs": digest([trial, *points]),
            })
        path = tmp_path / "thread_checks.json"
        path.write_text(json.dumps(receipt))
        verify_thread_checks(path=path, trials=trials, points=points,
                             identity="same-mask-covariance-data")
        for stale in (receipt[:1], list(reversed(receipt))):
            path.write_text(json.dumps(stale))
            with pytest.raises(ValueError, match="does not cover|Repeat"):
                verify_thread_checks(path=path, trials=trials, points=points,
                                     identity="same-mask-covariance-data")
        path.write_text(json.dumps(receipt))
        with pytest.raises(ValueError, match="Repeat the cache and thread check"):
            verify_thread_checks(path=path, trials=trials,
                                 points=[points[0], {"omega": 0.32}],
                                 identity="same-mask-covariance-data")
        with pytest.raises(ValueError, match="Repeat the cache and thread check"):
            verify_thread_checks(path=path, trials=trials, points=points,
                                 identity="different-survey")
        altered = deepcopy(trials)
        altered["denser"]["native"]["accuracyboost"] = 3
        with pytest.raises(ValueError, match="Repeat the cache and thread check"):
            verify_thread_checks(path=path, trials=altered, points=points,
                                 identity="same-mask-covariance-data")
        os.environ["OMP_NUM_THREADS"] = "3"
        with pytest.raises(ValueError, match="Repeat the cache and thread check"):
            verify_thread_checks(path=path, trials=trials, points=points,
                                 identity="same-mask-covariance-data")
    finally:
        if previous is None:
            del os.environ["OMP_NUM_THREADS"]
        else:
            os.environ["OMP_NUM_THREADS"] = previous


@pytest.mark.parametrize("group", ["ordinary", "w0wa"])
@pytest.mark.parametrize("receipt,apply_state,reset", [
    ("fresh", None, False),
    ("matching", 1, False),
    ("changed", None, True),
    ("mixed", None, True),
    ("missing", None, True),
    ("empty", None, True),
    ("malformed", None, True),
    ("changed", 0, False),
    ("changed", 1, False),
])
def test_survey_threads_resume(tmp_path, group, receipt, apply_state, reset):
    """Check the sourced thread guard on every resume state, 18 cases in all.

    verify_survey_threads.sh runs before the numerical stages of a resumed
    survey run and decides whether the thread-dependent steps of one group
    (ordinary or w0wa) must repeat. The test sources the actual script
    through a small bash harness that supplies the step_done and error
    helpers and the PROGRESS, RUN_DATA_VECTOR_DIR and PYTHON variables the
    run scripts normally set, so the guard sees the real progress-file
    contract without running any numerical step.

    The cases are the product of the two groups with nine rows of
    (receipt, apply_state, reset):

      - fresh: the group's thread checks are not marked done, so the
        guard returns at once and the progress file keeps its text;
      - matching: both probes' thread_checks.json certify the expected 9
        threads, so nothing is reset even though an apply row is present;
      - changed, mixed, missing, empty, malformed: a receipt disagrees
        with the expected thread count, disagrees between candidates, is
        absent, is an empty list, or is unreadable JSON. With no
        apply_<group> row in the progress file the guard appends the
        reset markers (accuracy per probe, w0wa_native_post for the w0wa
        group, then block_checks, paired_times and thread_checks last)
        so those steps repeat, and exits with status 0;
      - changed with an apply_<group> row (state 0 or 1): apply may have
        written run-local YAMLs already, so a thread change is no longer
        safe. The guard must fail with status 1 and the "USE THE
        ORIGINAL LAYOUT OR A NEW RUN" message, leaving the progress file
        untouched.

    The reset cases assert the exact appended marker text, so the marker
    order (thread_checks written last, which makes an interrupted reset
    safe to repeat) is also pinned.

    Arguments:
      tmp_path = temporary directory holding the progress file and the
                 survey_accuracy receipt folders.
      group = the survey group under test, ordinary or w0wa.
      receipt = the prepared state of the two probes' receipts.
      apply_state = value of an apply_<group> progress row, or None.
      reset = whether the guard must append the reset markers.
    """
    helper = Path(__file__).resolve().parents[1] / "verify_survey_threads.sh"
    progress = tmp_path / "progress.txt"
    rows = ["survey_draws 1", "projections_a 1"]
    if receipt != "fresh":
        rows += [f"thread_checks_{group} 1", f"block_checks_{group} 1",
                 f"paired_times_{group} 1", "accuracy_a 1", "accuracy_b 1"]
        if group == "w0wa":
            rows.append("w0wa_native_post 1")
    if apply_state is not None:
        rows.append(f"apply_{group} {apply_state}")
    original = "\n".join(rows) + "\n"
    progress.write_text(original)

    for label in ("a", "b"):
        if receipt == "fresh" or (label == "b" and receipt == "missing"):
            continue
        folder = tmp_path / "survey_accuracy" / label
        folder.mkdir(parents=True)
        records = [{"setting": "ordinary", "threads": 9},
                   {"setting": "finer", "threads": 9}]
        if receipt == "changed":
            for row in records:
                row["threads"] = 15
        if label == "b":
            if receipt == "mixed":
                records[1]["threads"] = 15
            elif receipt == "empty":
                records = []
        contents = json.dumps(records)
        if label == "b" and receipt == "malformed":
            contents = "{"
        (folder / "thread_checks.json").write_text(contents)

    result = run_worker(
        ["bash", "-c", """
PROGRESS="$1"
RUN_DATA_VECTOR_DIR="$2"
PYTHON="$3"
step_done () {
  awk -v name="$1" '$1 == name { last = $2 } END { exit last != 1 }' "$PROGRESS"
}
error () { echo "$1" >&2; }
source "$4" "$5" 9 a b
""", "resume", str(progress), str(tmp_path), sys.executable, str(helper), group],
        capture_output=True, text=True, check=False,
    )

    if receipt == "changed" and apply_state is not None:
        assert result.returncode == 1
        assert "USE THE ORIGINAL LAYOUT OR A NEW RUN" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
    if reset:
        markers = ["accuracy_a 0", "accuracy_b 0"]
        if group == "w0wa":
            markers.append("w0wa_native_post 0")
        markers += [f"block_checks_{group} 0", f"paired_times_{group} 0",
                    f"thread_checks_{group} 0"]
        assert progress.read_text() == original + "\n".join(markers) + "\n"
    else:
        assert progress.read_text() == original


def test_publish_preserves_science_records_and_excludes_paired_times(tmp_path):
    """Check which files publish() copies into the project and which stay.

    A run folder under chains/ holds both the science records and the
    machine-local working files. publish() must copy the science records
    (points.json, grid_selection.json, distances.json, results.json) into
    the project's tests/data_vector tree, and must leave behind the
    timing files, the paired-time tables and the large reference.npz
    payloads: timings are specific to one machine and never justify a
    selection elsewhere, and the payloads are rebuilt or reused through
    their own checked path. The test builds a complete synthetic run,
    publishes it, and checks both lists file by file.

    Arguments:
      tmp_path = temporary directory holding the synthetic run and the
                 target project.
    """
    project = tmp_path / "project"
    run = tmp_path / "run"
    (run / "yamls").mkdir(parents=True)
    (run / "summary.txt").write_text("complete\n")
    from shared_test_units.publication_guard import snapshot_run

    source = run / "tests/data_vector/survey_accuracy/shear"
    source.mkdir(parents=True)
    snapshot_run(project=project, run=run)
    for name in ("points.json", "grid_selection.json", "distances.json",
                 "results.json"):
        (source / name).write_text(name + "\n")
    (source / "timing.json").write_text("ephemeral\n")
    (source / "reference.npz").write_bytes(b"ephemeral")
    (source / "native_post_reference.npz").write_bytes(b"ephemeral")
    (source / "table1_paired.json").write_text("ephemeral\n")
    (source / "table1_paired.md").write_text("ephemeral\n")
    # Timing records belong to this machine; science selections have their
    # own checked setting and input identities for publication.
    paired = run / "paired_times" / "shear.json"
    paired.parent.mkdir()
    paired.write_text("ephemeral\n")
    publish(project=project, run=run)
    target = project / "tests/data_vector/survey_accuracy/shear"
    for name in ("points.json", "grid_selection.json", "distances.json",
                 "results.json"):
        assert (target / name).read_text() == name + "\n"
    for name in ("timing.json", "reference.npz", "native_post_reference.npz",
                 "table1_paired.json",
                 "table1_paired.md"):
        assert not (target / name).exists()
    assert not (project / "paired_times/shear.json").exists()
    assert paired.read_text() == "ephemeral\n"


def test_publish_requires_complete_run_inputs(tmp_path):
    """Check that an incomplete run cannot be published.

    A run without its summary file and working yaml folder never finished,
    so its records must not appear in the project as if the full check had
    passed. publish() must raise a ValueError naming the missing inputs
    instead of copying whatever files exist.

    Arguments:
      tmp_path = temporary directory with no run contents.
    """
    # A summary without its working YAML copies cannot prove which settings produced the scores.
    with pytest.raises(ValueError, match="missing its summary or working inputs"):
        publish(project=tmp_path / "project", run=tmp_path / "run")


def _reference_fixture(root, label, legacy=False):
    """Write the on-disk remains of one finished accuracy run plus an empty sibling.

    The fixture imitates two run folders under chains/data_vector_tests:
    "first", a prior run whose accuracy step finished, and "second", the
    empty current run that would like to reuse the prior's reference. The
    prior holds everything the reuse checks read: points.json with the
    draws and their source, reference.npz with the reference and finer
    prediction vectors plus the provenance metadata (input fingerprint,
    survey digest, source, settings and points digests, precision
    checksum), results.json binding the settings ladder to the archive's
    SHA-256 checksum, and the summary and progress files that mark the
    step successful.

    With legacy=True the archive keeps only the two oldest metadata
    fields, imitating an archive written before the full provenance was
    recorded; the reuse checks must treat it as unverifiable.

    Arguments:
      root = temporary project root.
      label = the probe's accuracy step and output folder name.
      legacy = write the reduced, older metadata instead of the full set.

    Returns:
      (current run, prior run, draws, ladder, input fingerprint,
      survey digest).

    Side effects: writes the synthetic run records under root.
    """
    # The two folders distinguish a reused calculation from a new measurement.
    runs = root / "chains/data_vector_tests"
    prior = runs / "first"
    current = runs / "second"
    folder = prior / "tests/data_vector/survey_accuracy" / label
    folder.mkdir(parents=True)
    draws = {
        "source": {"reference_dir": "tests/fisher_reference/w0wa", "seed": 19},
        "focused": [{"omega": 0.3}],
        "broad": [{"omega": 0.4}],
    }
    ladder = {
        "ordinary": {"native": {"accuracyboost": 1}, "camb": {"kmax": 10}},
        "reference": {"native": {"accuracyboost": 3}, "camb": {"kmax": 50}},
        "finer": {"native": {"accuracyboost": 4}, "camb": {"kmax": 70}},
    }
    fingerprint = digest([label, ladder, draws["focused"] + draws["broad"], 2])
    survey = "physical-inputs-mask-precision-data"
    vectors = {
        "reference": np.array([[1.0, 2.0], [3.0, 4.0]]),
        "finer": np.array([[1.1, 2.1], [3.1, 4.1]]),
    }
    metadata = {"inputs": fingerprint, "survey": survey}
    if not legacy:
        metadata.update({
            "source": digest(draws["source"]),
            "settings": digest([ladder["reference"], ladder["finer"]]),
            "points": digest(draws["focused"] + draws["broad"]),
            "precision_sha256": "precision-from-current-anchor",
        })
    np.savez_compressed(folder / "reference.npz", **metadata, **vectors)
    (folder / "points.json").write_text(json.dumps(draws))
    record = {
        "label": label,
        "inputs": fingerprint,
        "survey": survey,
        "settings": ladder,
    }
    if not legacy:
        record["reference_source"] = digest(draws["source"])
        record["reference_sha256"] = sha256(
            (folder / "reference.npz").read_bytes()
        ).hexdigest()
    (folder / "results.json").write_text(json.dumps(record))
    (prior / "summary.txt").write_text(
        f"stage\tstep\tstatus\tseconds\n4\taccuracy_{label}\t0\t60\n"
    )
    (prior / "progress.txt").write_text(f"accuracy_{label} 0\naccuracy_{label} 1\n")
    current.mkdir()
    return current, prior, draws, ladder, fingerprint, survey


@pytest.mark.parametrize(
    "client,label",
    [
        ("des_cluster", "w0wa_6x2pt_N"),
        ("des_y6", "4x2pt_N"),
        ("roman_kl", "w0wa_3x2pt"),
        ("roman_fourier", "w0wa_3x2pt"),
        ("desy1xplanck", "w0wa_6x2pt"),
    ],
)
@pytest.mark.parametrize("legacy", [False, True])
def test_previous_reference_uses_only_signed_off_client_step(
    tmp_path, client, label, legacy,
):
    """Check that a prior reference is reused only with complete provenance.

    The refined reference vectors are the score target and the most
    expensive product of a run, so previous_reference looks for them in a
    sibling run. It may hand them over only when the sibling's step
    finished successfully and the sample, settings ladder, input
    fingerprint, survey identity and archive checksum all match the
    current run. With full metadata the fixture's prior run passes and the
    loaded pair has the stored shape; the legacy archive, which cannot
    prove its provenance, must yield None so the reference is recomputed
    rather than guessed.

    Arguments:
      tmp_path = temporary project roots.
      client = the owning project; the five clients cover the probe
               labels that use this reuse path.
      label = that project's probe label.
      legacy = whether the prior archive carries the reduced metadata.
    """
    current, prior, draws, ladder, fingerprint, survey = _reference_fixture(
        root=tmp_path / client,
        label=label,
        legacy=legacy,
    )
    # A legacy file can contain plausible vectors but cannot prove those
    # vectors belong to this sample and survey identity.
    loaded, origin = previous_reference(
        run=current,
        label=label,
        draws=draws,
        ladder=ladder,
        fingerprint=fingerprint,
        survey=survey,
    )
    if legacy:
        assert loaded is None
        assert origin is None
    else:
        assert origin == prior
        assert loaded[0]["reference"].shape == (2, 2)
        assert loaded[1] == "precision-from-current-anchor"


def test_reference_choice_resumes_locally_and_honors_forced_recompute(tmp_path):
    """Check the order of the reference sources and the recompute override.

    choose_reference tries the current run's own checked archive first
    (so an interrupted run resumes locally), then a verified sibling run.
    The test copies the prior archive into the current run and checks that
    the current copy wins; it then forces recompute=True and checks that
    every cache is bypassed; finally it damages the current copy and
    checks the fall-back to the verified prior. A wrong order would either
    recompute finished work or ignore a forced recomputation.

    Arguments:
      tmp_path = temporary run roots.

    Side effects: copies and then damages one temporary reference file.
    """
    # A checked current archive takes priority over a sibling; recompute bypasses both caches.
    label = "w0wa_shear"
    current, prior, draws, ladder, fingerprint, survey = _reference_fixture(
        root=tmp_path / "desy1xplanck",
        label=label,
    )
    prior_path = prior / "tests/data_vector/survey_accuracy" / label / "reference.npz"
    current_folder = current / "tests/data_vector/survey_accuracy" / label
    current_folder.mkdir(parents=True)
    current_path = current_folder / "reference.npz"
    current_path.write_bytes(prior_path.read_bytes())
    prior_result = prior / "tests/data_vector/survey_accuracy" / label / "results.json"
    (current_folder / "results.json").write_bytes(prior_result.read_bytes())
    # Unpacking request passes the same named inputs to each attempt; only recompute changes.
    request = {
        "run": current,
        "folder": current_folder,
        "label": label,
        "draws": draws,
        "ladder": ladder,
        "fingerprint": fingerprint,
        "survey": survey,
    }
    chosen = choose_reference(**request, recompute=False)
    assert chosen[2] == current
    assert chosen[0]["finer"].shape == (2, 2)
    assert choose_reference(**request, recompute=True) == (None, None, None)
    current_path.write_bytes(b"broken")
    assert choose_reference(**request, recompute=False)[2] == prior


def test_reused_pair_becomes_self_contained_current_reference(tmp_path):
    """Check that a reused prior pair becomes a self-contained current archive.

    When a current run adopts a prior run's reference pair, store_reference
    must rewrite it under the current run with full metadata and return the
    archive's SHA-256 checksum, so that a later resume needs only the
    current run. The test proves self-containment by deleting the prior
    payload after the store: choose_reference must still resume from the
    current archive, return the identical vectors, and report the stored
    precision digest.

    Arguments:
      tmp_path = temporary run roots.

    Side effects: writes a current reference archive and removes the prior
    payload.
    """
    # After adoption the current archive must survive deletion of the old run's array file.
    label = "4x2pt_N"
    current, prior, draws, ladder, fingerprint, survey = _reference_fixture(
        root=tmp_path / "des_y6",
        label=label,
        legacy=False,
    )
    loaded, origin = previous_reference(
        run=current,
        label=label,
        draws=draws,
        ladder=ladder,
        fingerprint=fingerprint,
        survey=survey,
    )
    assert origin == prior
    references, _ = loaded
    folder = current / "tests/data_vector/survey_accuracy" / label
    folder.mkdir(parents=True)
    path = folder / "reference.npz"
    precision = np.eye(2)
    checksum = store_reference(
        path=path,
        references=references,
        fingerprint=fingerprint,
        survey=survey,
        draws=draws,
        ladder=ladder,
        precision=precision,
    )
    assert checksum == sha256(path.read_bytes()).hexdigest()
    (prior / "tests/data_vector/survey_accuracy" / label / "reference.npz").unlink()
    (folder / "results.json").write_text(json.dumps({
        "inputs": fingerprint,
        "survey": survey,
        "settings": ladder,
        "reference_source": digest(draws["source"]),
        "reference_sha256": checksum,
    }))
    resumed, precision_digest, resumed_origin = choose_reference(
        run=current,
        folder=folder,
        label=label,
        draws=draws,
        ladder=ladder,
        fingerprint=fingerprint,
        survey=survey,
        recompute=False,
    )
    assert resumed_origin == current
    np.testing.assert_array_equal(resumed["reference"], references["reference"])
    assert precision_digest == sha256(precision.tobytes()).hexdigest()


@pytest.mark.parametrize(
    "changed",
    ["step", "progress", "source", "setting", "fingerprint", "survey",
     "checksum", "corrupt", "nonfinite", "shape", "dtype", "payload_source",
     "payload_setting", "payload_points", "payload_inputs", "payload_survey",
     "malformed_result", "missing_result_source", "missing_checksum",
     "missing_precision"],
)
def test_previous_reference_recomputes_for_invalid_prior(tmp_path, changed):
    """Check every condition that must force the reference to be recomputed.

    A prior reference that is out of date or damaged in any way must not
    supply the score target: scoring against vectors computed for other
    points, settings or survey inputs would certify the wrong accuracy.
    Each parameter value changes exactly one thing in the otherwise valid
    prior run: an unfinished or renamed step, a different draw seed, a
    changed setting, a mismatched fingerprint or survey digest, a wrong or
    missing checksum, a corrupt or truncated archive, a nonfinite value,
    a wrong shape or dtype, one altered metadata payload field, and a
    malformed or incomplete results.json. In every case previous_reference
    must return (None, None), which makes the driver recompute the
    expensive reference instead of trusting the record.

    Arguments:
      tmp_path = temporary project root.
      changed = the one condition invalidated in this run of the test.

    Side effects: alters one temporary run record.
    """
    label = "w0wa_3x2pt"
    current, prior, draws, ladder, fingerprint, survey = _reference_fixture(
        root=tmp_path / "roman_kl",
        label=label,
    )
    folder = prior / "tests/data_vector/survey_accuracy" / label
    result_path = folder / "results.json"
    result = json.loads(result_path.read_text())
    # Each branch damages one independent provenance check. Returning a
    # cache miss is safer than scoring against an unverified old vector.
    if changed == "step":
        (prior / "summary.txt").write_text("4\taccuracy_other\t0\t60\n")
    elif changed == "progress":
        (prior / "progress.txt").write_text(f"accuracy_{label} 0\n")
    elif changed == "source":
        prior_draws = deepcopy(draws)
        prior_draws["source"]["seed"] = 20
        (folder / "points.json").write_text(json.dumps(prior_draws))
    elif changed == "setting":
        result["settings"]["finer"]["native"]["accuracyboost"] = 5
        result_path.write_text(json.dumps(result))
    elif changed == "fingerprint":
        result["inputs"] = "other"
        result_path.write_text(json.dumps(result))
    elif changed == "survey":
        result["survey"] = "other"
        result_path.write_text(json.dumps(result))
    elif changed == "checksum":
        result["reference_sha256"] = "other"
        result_path.write_text(json.dumps(result))
    elif changed == "missing_checksum":
        del result["reference_sha256"]
        result_path.write_text(json.dumps(result))
    elif changed == "missing_result_source":
        del result["reference_source"]
        result_path.write_text(json.dumps(result))
    elif changed == "malformed_result":
        result_path.write_text("not json")
    elif changed == "corrupt":
        (folder / "reference.npz").write_bytes(b"not a zip")
    else:
        arrays = dict(np.load(folder / "reference.npz"))
        if changed == "nonfinite":
            arrays["finer"][0, 0] = np.nan
        elif changed == "shape":
            arrays["finer"] = arrays["finer"][:1]
        elif changed == "dtype":
            arrays["finer"] = arrays["finer"].astype(np.float32)
        elif changed == "missing_precision":
            del arrays["precision_sha256"]
        else:
            field = changed.removeprefix("payload_")
            if field == "setting":
                field = "settings"
            arrays[field] = "other"
        np.savez_compressed(folder / "reference.npz", **arrays)
        result["reference_sha256"] = sha256(
            (folder / "reference.npz").read_bytes()
        ).hexdigest()
        result_path.write_text(json.dumps(result))
    loaded, origin = previous_reference(
        run=current,
        label=label,
        draws=draws,
        ladder=ladder,
        fingerprint=fingerprint,
        survey=survey,
    )
    assert loaded is None
    assert origin is None


def _native_reference_fixture(root, label):
    """Extend _reference_fixture with a native postprocessing archive.

    The native postprocessing step compares the MCMC floor setting against
    its own refined pair (native_reference and native_finer); its archive
    and result record live beside the accuracy ones under different file
    names (native_post_reference.npz, native_postprocessing.json) and a
    different step name in the run summary. The fixture stores a complete,
    checksummed archive under the prior run and marks the
    w0wa_native_post step successful, so the reuse tests can exercise the
    same provenance rules on this second archive family.

    Arguments:
      root = temporary owning project root.
      label = active w0wa probe label.

    Returns:
      (current run, prior run, draws, trials, fingerprint, survey digest,
      reference source digest).

    Side effects: writes the synthetic native postprocessing records.
    """
    # A postprocessing result also depends on the sampler’s chosen integration rule.
    current, prior, draws, ladder, _, survey = _reference_fixture(
        root=root,
        label=label,
    )
    trials = {
        "mcmc_floor": ladder["ordinary"],
        "native_reference": ladder["reference"],
        "native_finer": ladder["finer"],
    }
    names = ("native_reference", "native_finer")
    points = draws["focused"] + draws["broad"]
    fingerprint = digest(["w0wa-inputs", "lcdm-inputs", points, trials])
    source = native_reference_source(draws=draws)
    folder = prior / "tests/data_vector/survey_accuracy" / label
    references = {
        "native_reference": np.array([[1.0, 2.0], [3.0, 4.0]]),
        "native_finer": np.array([[1.1, 2.1], [3.1, 4.1]]),
    }
    checksum = store_reference(
        path=folder / "native_post_reference.npz",
        references=references,
        fingerprint=fingerprint,
        survey=survey,
        draws=draws,
        ladder=trials,
        precision=np.eye(2),
        names=names,
        source=source,
    )
    (folder / "native_postprocessing.json").write_text(json.dumps({
        "label": label,
        "inputs": fingerprint,
        "survey": survey,
        "settings": trials,
        "reference_source": source,
        "reference_sha256": checksum,
    }))
    (prior / "summary.txt").write_text(
        "stage\tstep\tstatus\tseconds\n"
        "6\tw0wa_native_post\t0\t90\n"
    )
    (prior / "progress.txt").write_text(
        "w0wa_native_post 0\nw0wa_native_post 1\n"
    )
    return current, prior, draws, trials, fingerprint, survey, source


@pytest.mark.parametrize(
    "client,label",
    [
        ("des_cluster", "w0wa_6x2pt_N"),
        ("roman_kl", "w0wa_3x2pt"),
        ("roman_fourier", "w0wa_3x2pt"),
        ("desy1xplanck", "w0wa_6x2pt"),
    ],
)
def test_native_post_reuses_only_its_checked_archive(tmp_path, client, label):
    """Check the full reuse cycle for the native postprocessing archive.

    choose_reference is called with the native family's archive, result
    and step names and the reference source digest. The test walks the
    whole cycle: the verified prior archive is found with its precision
    digest; recompute=True bypasses it; store_reference then writes the
    adopted pair under the current run, the prior payload is deleted, and
    the resume must come from the current archive with identical vectors.
    This proves the non-default file and step names are threaded through
    every reuse check.

    Arguments:
      tmp_path = temporary project roots.
      client = owning survey project.
      label = its active w0wa probe label.

    Side effects: writes temporary run records.
    """
    current, prior, draws, trials, fingerprint, survey, source = (
        _native_reference_fixture(root=tmp_path / client, label=label)
    )
    folder = current / "tests/data_vector/survey_accuracy" / label
    # Unpacking request keeps the native archive and step names fixed across all three attempts.
    request = {
        "run": current,
        "folder": folder,
        "label": label,
        "draws": draws,
        "ladder": trials,
        "fingerprint": fingerprint,
        "survey": survey,
        "names": ("native_reference", "native_finer"),
        "archive": "native_post_reference.npz",
        "result_name": "native_postprocessing.json",
        "step": "w0wa_native_post",
        "source": source,
    }
    # The prior run is admissible only if its own native-post step, source,
    # precision and archive checksum all match this run's request.
    found, precision_digest, origin = choose_reference(**request, recompute=False)
    assert origin == prior
    assert precision_digest == sha256(np.eye(2).tobytes()).hexdigest()
    assert found["native_finer"].shape == (2, 2)
    # Explicit recomputation must bypass even an otherwise valid archive.
    assert choose_reference(**request, recompute=True) == (None, None, None)
    folder.mkdir(parents=True)
    # Copy the checked vectors into the current run, then remove the prior
    # payload. A successful resume now proves this run is self-contained.
    checksum = store_reference(
        path=folder / "native_post_reference.npz",
        references=found,
        fingerprint=fingerprint,
        survey=survey,
        draws=draws,
        ladder=trials,
        precision=np.eye(2),
        names=("native_reference", "native_finer"),
        source=source,
    )
    record = json.loads((prior / "tests/data_vector/survey_accuracy" / label
                         / "native_postprocessing.json").read_text())
    record["reference_sha256"] = checksum
    (folder / "native_postprocessing.json").write_text(json.dumps(record))
    (prior / "tests/data_vector/survey_accuracy" / label
     / "native_post_reference.npz").unlink()
    resumed, _, resumed_origin = choose_reference(**request, recompute=False)
    assert resumed_origin == current
    np.testing.assert_array_equal(resumed["native_finer"], found["native_finer"])


@pytest.mark.parametrize(
    "changed",
    ["step", "source", "checksum", "missing_checksum", "settings",
     "corrupt", "legacy_archive", "sample"],
)
def test_native_post_rejects_unverified_or_stale_sibling(tmp_path, changed):
    """Check the recompute conditions of the native postprocessing archive.

    The same rule as for the accuracy reference: a prior archive that is
    out of date, incomplete or damaged must not be reused. Each parameter
    value breaks one check of the native family: an unfinished step, a
    changed reference source, a wrong or missing checksum, a changed
    setting, a corrupt archive, an archive without its source field (the
    older layout), and a changed draw. previous_reference must return
    (None, None) in every case, so the pair is recomputed.

    Arguments:
      tmp_path = temporary project root.
      changed = the one record field invalidated in this run of the test.

    Side effects: modifies synthetic prior records.
    """
    # Each changed field invalidates exactly one check before a native reference can be reused.
    label = "w0wa_3x2pt"
    current, prior, draws, trials, fingerprint, survey, source = (
        _native_reference_fixture(root=tmp_path / "roman_kl", label=label)
    )
    prior_folder = prior / "tests/data_vector/survey_accuracy" / label
    archive = prior_folder / "native_post_reference.npz"
    result_path = prior_folder / "native_postprocessing.json"
    result = json.loads(result_path.read_text())
    if changed == "step":
        (prior / "progress.txt").write_text("w0wa_native_post 0\n")
    elif changed == "source":
        result["reference_source"] = "other"
        result_path.write_text(json.dumps(result))
    elif changed == "checksum":
        result["reference_sha256"] = "other"
        result_path.write_text(json.dumps(result))
    elif changed == "missing_checksum":
        del result["reference_sha256"]
        result_path.write_text(json.dumps(result))
    elif changed == "settings":
        result["settings"]["native_finer"]["native"]["accuracyboost"] = 5
        result_path.write_text(json.dumps(result))
    elif changed == "sample":
        changed_draws = deepcopy(draws)
        changed_draws["focused"][0]["omega"] = 0.31
        (prior_folder / "points.json").write_text(json.dumps(changed_draws))
    elif changed == "corrupt":
        archive.write_bytes(b"broken")
    else:
        arrays = dict(np.load(archive))
        del arrays["source"]
        np.savez_compressed(archive, **arrays)
        result["reference_sha256"] = sha256(archive.read_bytes()).hexdigest()
        result_path.write_text(json.dumps(result))
    found, origin = previous_reference(
        run=current,
        label=label,
        draws=draws,
        ladder=trials,
        fingerprint=fingerprint,
        survey=survey,
        names=("native_reference", "native_finer"),
        archive="native_post_reference.npz",
        result_name="native_postprocessing.json",
        step="w0wa_native_post",
        source=source,
    )
    assert found is None
    assert origin is None


# ---------------------------------------------------------------------------
# survey cost
# ---------------------------------------------------------------------------
# Tests for shared_test_units/survey_reporting.py, the cost diagnostic step.
#
# What the tested code does in the pipeline
# -----------------------------------------
# The cost step asks, at one fixed broad point: which control still
# matters above the postprocessing setting, and what does raising it
# cost? build_trials turns a saved accuracy ladder into the trial list:
# the ordinary and postprocessing settings, the postprocessing setting
# with one control raised alone per active data vector block, the same
# with every control raised (all_raised), and the reference and finer
# targets. _record scores each trial's prediction against both targets
# with Delta chi^2 = delta_d^T C^-1 delta_d and stores the paired
# timings. These costs are descriptive diagnostics: the record carries
# costs_select = False, because rule 1's committed candidate times, not
# this step, decide selections.
#
# Why these tests exist, and how they work
# ----------------------------------------
# Two silent mistakes would mislead the diagnostic. Raising a control of
# a block the probe never computes (or missing one it does) would show
# expensive trials that teach nothing, so the one-key trials must cover
# exactly the active blocks, each differing from the base in exactly its
# own key. And trials that coincide (ordinary equal to the base, or
# all_raised equal to the reference) must collapse into one model case,
# or the step would pay twice for the same evaluation. The scoring test
# pins the Delta chi^2 algebra on two-entry vectors against both targets
# with one shared precision, and that a changed survey identity blocks
# the record. No model runs.
#
# A failure points at build_trials or _record in survey_reporting.py.


def _saved():
    """Build a compact saved ladder covering every per-block control.

    The base setting holds one integration control per data vector
    block (galaxy, CMB-cross and cluster blocks) plus the global boost
    and one CAMB control; the reference raises all of them to 2, and the
    ordinary setting differs from the base only in the global boost.
    This is the smallest record on which trial construction can show
    both coverage and de-duplication.
    """
    # Each data block has its own control. A missing one would leave a gap in the scan.
    base = {
        "native": {
            "integration_accuracy_ss": 1.0,
            "integration_accuracy_gs": 1.0,
            "integration_accuracy_gg": 1.0,
            "integration_accuracy_gk": 1.0,
            "integration_accuracy_ks": 1.0,
            "integration_accuracy_kk": 1.0,
            "integration_accuracy_cg": 1.0,
            "integration_accuracy_n": 1.0,
            "integration_accuracy_cc": 1.0,
            "integration_accuracy_cs": 1.0,
            "accuracyboost": 1.0,
        },
        "camb": {"AccuracyBoost": 1.05},
    }
    reference = deepcopy(base)
    for key in reference["native"]:
        reference["native"][key] = 2.0
    reference["camb"]["AccuracyBoost"] = 2.0
    ordinary = deepcopy(base)
    ordinary["native"]["accuracyboost"] = 0.5
    return {
        "settings": {
            "ordinary": ordinary,
            "post": deepcopy(base),
            "reference": reference,
            "finer": deepcopy(reference),
        },
        "postprocessing": "post",
    }


@pytest.mark.parametrize(
    "probe,expected,excluded",
    [
        ("combo_6x2pt", {"gk", "ks", "kk"}, {"cg", "n", "cc", "cs"}),
        ("combo_6x2pt_N", {"cg", "n", "cc", "cs"}, {"gk", "ks", "kk"}),
    ],
)
def test_one_key_trials_cover_active_probe_controls(probe, expected, excluded):
    """Check that one-key trials exist exactly for the active blocks.

    For each active block of the probe there must be a trial that
    differs from the postprocessing base in that block's integration
    control and nothing else; for each inactive block there must be no
    trial, and even all_raised must leave its control at the base value.
    The two 6x2pt variants swap which blocks are active, so a coverage
    rule keyed to the wrong probe fails one of them. The CAMB control
    gets its own trial, and the ordinary setting stays a distinct case.
    """
    # One-control trials isolate the cost and prediction effect of each active observable block.
    saved = _saved()
    case = Case(example=1, probe=probe, reference=".")
    trials = build_trials(saved=saved, case=case)
    base = trials["postprocessing"]
    for block in expected:
        name = f"postprocessing + native.integration_accuracy_{block}"
        assert name in trials
        changed = trials[name]
        differences = []
        for key, value in changed["native"].items():
            if value != base["native"][key]:
                differences.append(key)
        assert differences == [f"integration_accuracy_{block}"]
    for block in excluded:
        name = f"postprocessing + native.integration_accuracy_{block}"
        assert name not in trials
        key = f"integration_accuracy_{block}"
        assert trials["all_raised"]["native"][key] == base["native"][key]
    assert "postprocessing + camb.AccuracyBoost" in trials
    assert trials["ordinary"] != base


def test_identical_baseline_and_reference_are_not_double_counted():
    """Check that coinciding settings collapse into one model case.

    When the ordinary setting equals the postprocessing base, the
    ordinary trial disappears; when raising every remaining control
    reproduces the reference, the all_raised trial disappears. Each
    duplicate kept would cost one full model evaluation to measure a
    difference known to be zero.
    """
    saved = _saved()
    # Exact duplicates cost a model evaluation but contain no new
    # information about accuracy or runtime.
    saved["settings"]["ordinary"] = deepcopy(saved["settings"]["post"])
    case = Case(example=1, probe="cosmic_shear", reference=".")
    trials = build_trials(saved=saved, case=case)
    assert "ordinary" not in trials
    assert "all_raised" in trials
    for group in ("native", "camb"):
        for key in saved["settings"]["post"][group]:
            if (key.startswith("integration_accuracy_")
                    and key != "integration_accuracy_ss"):
                saved["settings"]["post"][group][key] = 2.0
    saved["settings"]["post"]["native"]["accuracyboost"] = 2.0
    saved["settings"]["post"]["camb"]["AccuracyBoost"] = 2.0
    trials = build_trials(saved=saved, case=case)
    assert "all_raised" not in trials


def test_record_uses_same_precision_for_reference_and_finer():
    """Check the double scoring and the survey-identity guard of the record.

    With prediction [1, 0], reference [0, 0], finer [0, 1] and the
    shared precision, the ordinary trial must score 2.0 against the
    reference and 4.0 against the finer target, and the reference itself
    3.0 against finer. All three follow from delta_d^T C^-1 delta_d by
    hand. The paired base seconds pass through, costs_select stays
    False (these timings never select settings), and a measurement taken
    under another survey identity must be refused: its scores would not
    be comparable.
    """
    saved = _saved()
    case = Case(example=1, probe="cosmic_shear", reference=".")
    trials = build_trials(saved=saved, case=case)
    item = {
        "label": "shear",
        "broad_index": 4,
        "ordinary_score": 4.0,
        "saved": {
            "survey": "survey-id",
            "inputs": "score-id",
            "reference_to_finer": [3.0] * 50,
        },
        "trials": trials,
    }
    measured = {}
    # Every trial uses one precision matrix, so only the target vector
    # changes between its reference and finer distances.
    for name in trials:
        measured[name] = {
            "vector": np.array([1.0, 0.0]),
            "native_seconds": 0.2,
            "camb_seconds": 0.3,
            "paired_base": [0.1, 0.2],
        }
    measured["reference"]["vector"] = np.array([0.0, 0.0])
    measured["finer"]["vector"] = np.array([0.0, 1.0])
    precision = np.array([[2.0, 0.5], [0.5, 3.0]])
    record = _record(
        item=item,
        measurements=measured,
        identity="survey-id",
        precision=precision,
    )
    assert record["results"]["ordinary"]["delta_chi2"] == pytest.approx(2.0)
    assert record["results"]["ordinary"]["delta_chi2_finer"] == pytest.approx(4.0)
    assert record["results"]["reference"]["delta_chi2_finer"] == pytest.approx(3.0)
    assert record["results"]["ordinary"]["paired_base_seconds"] == [0.1, 0.2]
    assert record["costs_select"] is False
    with pytest.raises(ValueError, match="survey changed"):
        _record(item=item, measurements=measured, identity="other", precision=precision)


# ---------------------------------------------------------------------------
# survey points
# ---------------------------------------------------------------------------
# Tests for shared_test_units/survey_points_and_blocks.py, the joint point draws.
#
# What the tested code does in the pipeline
# -----------------------------------------
# The accuracy tests need 25 focused and 25 broad points with cosmology
# and nuisance parameters varied together. survey_points.py draws them
# from a saved Fisher reference (reference.json, fisher.txt and the
# bounded covariance of a committed forecast):
#
# - fisher_region builds the Gaussian the focused points come from. When
#   the example fixes a coordinate the forecast sampled (here w, dark
#   energy, fixed at -1 while the saved center sits at -0.8), the Gaussian
#   is conditioned on that value: the sampled coordinates' mean shifts by
#   the correlation with the fixed one, and the example's fiducial must
#   state that conditional mean exactly.
# - draw_points draws the focused points from that Gaussian and the broad
#   points from the full priors, both respecting the saved bounds and the
#   example's actual Cobaya hard cuts, with a fixed seed.
# - point_source records the provenance: whether the matrix is only an
#   approximate proposal, which nuisance parameters had to be drawn from
#   the prior alone, which were marginalized away, which coordinates were
#   conditioned or recentered.
#
# Why these tests exist, and how they work
# ----------------------------------------
# The focused sample defines the minimum MCMC accuracy, so a wrong draw
# region silently certifies settings in the wrong place. The tests write
# a small correlated Fisher fixture and check: the conditional mean and
# covariance against the hand-computed linear algebra, reproducibility at
# a fixed seed, the bounds and joint cut on both samples, the labeling of
# every approximation (borrowed proposal, recentering, marginalized
# nuisance, bounded covariance), the shared emulator box cuts, and the
# refusals (a truncated matrix, a fiducial that disagrees with the
# conditional center, a reference lacking a sampled cosmology). No
# likelihood is evaluated.
#
# A failure points at survey_points.py; the fixture docstring below gives
# the numbers the conditional algebra is checked against.


def _fixture(tmp_path, *, missing=False, malformed=False):
    """Write a small correlated Fisher reference and its Evaluate input.

    The 3 by 3 Fisher matrix couples the sampled coordinates x and y to
    the dark-energy coordinate w, and the example fixes w = -1 while the
    saved center has w = -0.8. Conditioning a Gaussian on a fixed
    coordinate shifts the mean of the others by the cross term: the
    fixture computes that conditional mean with numpy.linalg.solve and
    writes it into the Evaluate override, so the drawing code must
    reproduce exactly this algebra to accept the fiducial. A bounded
    covariance (half the inverse) is saved as the explicit alternative
    proposal.

    Arguments:
      tmp_path = pytest's temporary directory.
      missing = omit the sampled coordinate y from the reference, so it
                can only be drawn from its prior.
      malformed = save the Fisher file with one matrix row missing.

    Returns:
      (info, directory, expected conditional center, conditional
      precision of the sampled block).

    Side effects: writes reference.json, benchmark.yaml, fisher.txt and
    bounded_covariance.txt under tmp_path.
    """
    matrix = np.array([
        [100.0, 20.0, 10.0],
        [20.0, 100.0, 0.0],
        [10.0, 0.0, 50.0],
    ])
    saved_center = np.array([0.5, 0.5, -0.8])
    names = ["x", "y", "w"]
    if missing:
        names = ["x", "w"]
        matrix = matrix[np.ix_([0, 2], [0, 2])]
        saved_center = saved_center[[0, 2]]
    sampled_count = 1 if missing else 2
    sampled_matrix = matrix[:sampled_count, :sampled_count]
    # Conditioning on fixed w=-1 shifts the x,y center through their
    # Fisher cross terms; using the saved marginal center would draw the
    # wrong focused cosmologies.
    conditional_center = saved_center[:sampled_count] - np.linalg.solve(
        sampled_matrix, matrix[:sampled_count, sampled_count]
        * (-1.0 - saved_center[sampled_count])
    )
    metadata = {
        "names": names,
        "center": saved_center.tolist(),
        "lower": [0.2, 0.2, -2.0] if not missing else [0.2, -2.0],
        "upper": [0.8, 0.8, -0.01] if not missing else [0.8, -0.01],
    }
    directory = tmp_path / "reference"
    directory.mkdir()
    (directory / "reference.json").write_text(json.dumps(metadata))
    (directory / "benchmark.yaml").write_text("likelihood:\n  toy.shear: {}\n")
    bounded_covariance = 0.5 * np.linalg.inv(matrix)
    np.savetxt(
        directory / "bounded_covariance.txt",
        bounded_covariance,
        header=" ".join(names),
    )
    if malformed:
        matrix = matrix[:-1]
    np.savetxt(directory / "fisher.txt", matrix, header=" ".join(names))
    info = {
        "likelihood": {"toy.shear": {}},
        "params": {
            "x": {"prior": {"min": 0.0, "max": 1.0}},
            "y": {"prior": {"min": 0.0, "max": 1.0}},
            "w": {"value": -1.0},
        },
        "prior": {
            "joint_cut": "lambda x, y: 0.0 if x + y < 1.2 else -np.inf",
        },
        "sampler": {
            "evaluate": {
                "override": {
                    "x": float(conditional_center[0]),
                    "y": float(conditional_center[1]) if not missing else 0.5,
                    "w": -1.0,
                },
            },
        },
    }
    return info, directory, conditional_center, sampled_matrix


def test_joint_points_use_conditional_fisher_and_full_prior(tmp_path):
    """Check the conditional Gaussian, the seeded draws and both regions.

    fisher_region must return the hand-computed conditional center and
    the inverse of the sampled Fisher block. The focused draws must obey
    the saved bounds and the example's joint hard cut and repeat exactly
    at the same seed; the broad draws must obey the full priors and the
    same cut, and must actually reach beyond the saved bounds;
    otherwise they would not probe anything the focused sample misses.
    """
    info, directory, expected_center, precision = _fixture(tmp_path)
    names, center, covariance = fisher_region(info, directory)
    # The sampled covariance is the inverse of the sampled Fisher block
    # after conditioning on the fixed coordinate.
    assert names == ["x", "y"]
    np.testing.assert_array_equal(center, expected_center)
    np.testing.assert_allclose(covariance, np.linalg.inv(precision))

    focused, broad = draw_points(info, directory, count=25, seed=31)
    # The fixed seed makes the whole bank reproducible, while the two banks
    # occupy deliberately different regions of the same prior.
    assert len(focused) == len(broad) == 25
    assert focused == draw_points(info, directory, count=25, seed=31)[0]
    assert broad == draw_points(info, directory, count=25, seed=31)[1]
    for point in focused:
        assert 0.2 <= point["x"] <= 0.8
        assert 0.2 <= point["y"] <= 0.8
        assert point["x"] + point["y"] < 1.2
    for point in broad:
        assert 0.0 <= point["x"] <= 1.0
        assert 0.0 <= point["y"] <= 1.0
        assert point["x"] + point["y"] < 1.2
    assert any(point["x"] < 0.2 or point["x"] > 0.8 for point in broad)


def test_missing_nuisance_draws_from_prior_and_is_labeled(tmp_path):
    """Check the labeling when the reference lacks a sampled nuisance.

    The example samples y but the borrowed reference never did, so y can
    only be drawn from its prior. The draws must still produce complete
    points, and the source record must declare the approximation:
    proposal_only, y listed as prior-only, and w as the conditioned
    fixed coordinate. The labels are what stops a reader from mistaking
    the borrowed proposal for a genuine forecast of this example.
    """
    # A missing nuisance coordinate can be sampled from the prior only if that approximation is recorded.
    info, directory, _, _ = _fixture(tmp_path, missing=True)
    focused, broad = draw_points(info, directory, count=2)
    assert len(focused) == len(broad) == 2
    assert all(set(point) == {"x", "y"} for point in focused + broad)
    source = point_source(info, directory)
    assert source["proposal_only"]
    assert source["prior_only_parameters"] == ["y"]
    assert source["conditioned_fixed_parameters"] == ["w"]


def test_mismatched_fisher_shape_fails_before_drawing(tmp_path):
    """Check that a Fisher file with the wrong shape is refused.

    A matrix with one row missing cannot define the joint Gaussian its
    names claim; the draw must raise naming the matrix shape before any
    point is produced, instead of letting numpy broadcast or crop it
    into something that samples the wrong region.
    """
    # The matrix dimension must agree with its coordinate names before a joint Gaussian exists.
    info, directory, _, _ = _fixture(tmp_path, malformed=True)
    with pytest.raises(ValueError, match="matrix shape"):
        draw_points(info, directory, count=2)


def test_mismatched_fiducial_fails_before_drawing(tmp_path):
    """Check that a fiducial off the conditional center needs an explicit choice.

    The example's override moves x by 0.01 away from the conditional
    Fisher center, so the saved region no longer describes this
    fiducial. The plain draw must refuse, naming the coordinate. Only an
    explicit recenter=True proceeds, and the source record then labels
    the result: proposal_only, the recentered coordinate, the proposal
    center next to the saved one, and an approximation label saying this
    is not a forecast. A silent recenter would hide that the contours no
    longer mean what the forecast computed.
    """
    # Conditioning at a different fixed value shifts the Fisher center, so silent reuse is unsafe.
    info, directory, _, _ = _fixture(tmp_path)
    info["sampler"]["evaluate"]["override"]["x"] += 0.01
    with pytest.raises(ValueError, match="conditional Fisher center x"):
        draw_points(info, directory, count=2)
    source = point_source(info, directory, recenter=True)
    assert source["proposal_only"]
    assert source["recentered_parameters"] == ["x"]
    assert "not a forecast" in source["approximation_label"]
    assert source["proposal_center"][0] == info["sampler"]["evaluate"]["override"]["x"]
    assert source["saved_conditional_center"][0] != source["proposal_center"][0]
    focused, broad = draw_points(info, directory, count=2, recenter=True)
    assert len(focused) == len(broad) == 2


def test_reference_only_nuisance_is_marginalized(tmp_path):
    """Check the marginalization of a reference coordinate the example drops.

    The example no longer samples y, but the reference measured it with
    correlation to x. Dropping y means marginalizing over it, which must
    reduce the precision on x: the test checks the exact projected value
    (1/96 instead of 1/100 from the diagonal alone) and that the source
    record lists y as marginalized. Simply deleting the row and column
    would overstate the focused region's tightness.
    """
    # Dropping a sampled reference coordinate requires marginalization, not a zero-valued substitute.
    info, directory, expected_center, _ = _fixture(tmp_path)
    del info["params"]["y"]
    del info["sampler"]["evaluate"]["override"]["y"]
    info["prior"] = {}
    names, center, covariance = fisher_region(info, directory)
    assert names == ["x"]
    np.testing.assert_array_equal(center, expected_center[:1])
    np.testing.assert_allclose(covariance, [[1.0 / 96.0]])
    source = point_source(info, directory)
    assert source["proposal_only"]
    assert source["marginalized_reference_parameters"] == ["y"]


def test_missing_cosmology_is_not_a_prior_only_nuisance(tmp_path):
    """Check that a missing cosmological coordinate blocks the borrow.

    A nuisance parameter absent from the reference may fall back to its
    prior, but a sampled cosmology (here omegam) may not: a proposal
    that never measured the cosmology cannot place focused points in the
    cosmological directions at all. point_source must refuse and name
    the missing coordinate.
    """
    # A missing cosmology coordinate changes the model itself and cannot be filled as nuisance.
    info, directory, _, _ = _fixture(tmp_path)
    info["params"]["omegam"] = {"prior": {"min": 0.2, "max": 0.4}}
    info["sampler"]["evaluate"]["override"]["omegam"] = 0.3
    with pytest.raises(ValueError, match="lacks cosmological coordinates.*omegam"):
        point_source(info, directory)


def test_joint_test_region_keeps_emulator_boundaries():
    """Check the shared test-region cuts on one hand-built point.

    _inside_test_region applies the box every test point must stay in.
    With use_emulator the EMUL2 caps apply (w = -1.5 is outside); the
    CAMB region allows that w but still cuts the shared Omega_m boundary
    (0.475 is out in both modes). These cuts keep every drawn point
    inside the region the emulators and the analysis priors support.
    """
    # These exact support edges decide which joint rows the numerical comparison may evaluate.
    point = {
        "omegam": 0.3,
        "As_1e9": 2.1,
        "H0": 70.0,
        "ns": 0.96,
        "omegab": 0.05,
        "mnu": 0.06,
        "w": -1.0,
        "w0pwa": -1.0,
    }
    assert _inside_test_region(point, use_emulator=True)
    assert _inside_test_region(point, use_emulator=False)
    point["w"] = -1.5
    assert not _inside_test_region(point, use_emulator=True)
    assert _inside_test_region(point, use_emulator=False)
    point["omegam"] = 0.475
    assert not _inside_test_region(point, use_emulator=False)


def test_bounded_covariance_is_an_explicit_alternative(tmp_path):
    """Check that the bounded covariance is opt-in and recorded.

    The saved bounded covariance (here half the plain inverse) describes
    the forecast with its bounds applied. fisher_region must use it only
    when bounded=True, the source record must say so and name the file,
    and the draws must still work. Switching proposals silently would
    change every committed focused sample without a trace.
    """
    # The bounded matrix changes the proposal width and must be labeled as a different source.
    info, directory, _, _ = _fixture(tmp_path)
    _, _, unbounded = fisher_region(info, directory)
    _, _, bounded = fisher_region(info, directory, bounded=True)
    np.testing.assert_allclose(bounded, 0.5 * unbounded)
    source = point_source(info, directory, bounded=True)
    assert source["bounded"]
    assert source["proposal_matrix_path"].endswith("bounded_covariance.txt")
    focused, broad = draw_points(info, directory, count=2, bounded=True)
    assert len(focused) == len(broad) == 2


# ---------------------------------------------------------------------------
# survey refinement
# ---------------------------------------------------------------------------
# Tests for shared_test_units/survey_points_and_blocks.py, the grid decisions.
#
# What the tested code does in the pipeline
# -----------------------------------------
# The one-at-a-time grid checks raise each grid control to x2, x4 and x8
# and record the data vectors. grid_scores turns them into prediction
# distances Delta chi^2 = delta_d^T C^-1 delta_d between pairs of levels
# (ordinary against x4 and x8, x2 against x4 and x8, x4 against x8), with
# the full covariance. choose_grids then decides each control
# independently over the 50 points: a level is certified when its
# distances to both refined targets stay below the limit at every focused
# point; broad failures are listed separately (they guide postprocessing,
# not the MCMC choice); and a control whose x4-to-x8 comparison itself
# fails has an unstable reference, so no level can be certified at all.
# native_post_trials builds the fixed-CAMB trial set of the native
# postprocessing step, starting from the LCDM floor.
#
# Why these tests exist, and how they work
# ----------------------------------------
# Each decision boundary is pinned with hand-sized vectors and scores: the
# distance algebra against two independent targets, a focused pass with
# one listed broad failure, the unstable-reference refusal, and that the
# native trials keep the example's own CAMB block (the step varies native
# controls only) while applying the LCDM floor. Deterministic numbers
# make every threshold crossing explicit. No model runs.
#
# The module command in the opening docstring also selects these unittest cases.


class TestSurveyRefinement(unittest.TestCase):
    """Synthetic covariance distances expose grid selection boundaries."""

    def test_grid_scores_use_full_covariance(self):
        """Check the pairwise distances and the stored control values.

        Two controls move the vector along different axes, so a mixed-up
        key would change an exact number: the ordinary-to-x8 distance of
        pk_z_refinement is 2 * 3^2 = 18 with this precision, and the
        x4-to-x8 distance of the gk control is 3. The values entry
        stores each trial's control value (ordinary = 1), which the
        reports print next to the distances.
        """
        vectors = {
            "ordinary": np.array([0.0, 0.0]),
            "grid:pk_z_refinement=2": np.array([1.0, 0.0]),
            "grid:pk_z_refinement=4": np.array([2.0, 0.0]),
            "grid:pk_z_refinement=8": np.array([3.0, 0.0]),
            "grid:integration_accuracy_gk=2": np.array([0.0, 1.0]),
            "grid:integration_accuracy_gk=4": np.array([0.0, 2.0]),
            "grid:integration_accuracy_gk=8": np.array([0.0, 3.0]),
        }
        precision = np.array([[2.0, 0.5], [0.5, 3.0]])
        scores = grid_scores(vectors=vectors, precision=precision)
        self.assertEqual(scores["pk_z_refinement"]["ordinary_to_x8"], 18.0)
        self.assertEqual(scores["integration_accuracy_gk"]["x4_to_x8"], 3.0)
        self.assertEqual(scores["pk_z_refinement"]["values"]["ordinary"], 1.0)

    def test_choose_grids_keeps_broad_failures_separate(self):
        """Check that a broad exceedance is reported, not a veto.

        The x2 level passes at every focused point, so it is selected;
        one broad point (index 25, in the broad half of the 50 rows)
        exceeds the limit and must appear in broad_failures instead of
        blocking the selection. Broad failures inform the postprocessing
        decision, which the user makes; hiding them, or letting them veto
        the MCMC choice, would both misuse them.
        """
        score = {
            "values": {"ordinary": 1, "x2": 2, "x4": 4, "x8": 8},
            "ordinary_to_x4": 0.3,
            "ordinary_to_x8": 0.35,
            "x2_to_x4": 0.08,
            "x2_to_x8": 0.09,
            "x4_to_x8": 0.01,
        }
        rows = [{"fastpt_refinement": dict(score)} for _ in range(50)]
        rows[25]["fastpt_refinement"]["x2_to_x8"] = 0.21
        choice = choose_grids(rows=rows)
        self.assertEqual(choice["selected"]["fastpt_refinement"], 2)
        self.assertEqual(choice["broad_failures"]["fastpt_refinement"], [25])
        self.assertFalse(choice["unresolved"])

    def test_choose_grids_reports_unstable_reference(self):
        """Check that an unstable reference certifies nothing.

        When x4 and x8 disagree at a point, the refined target itself has
        not converged, so a small distance to it proves nothing. The
        control must come back unselected, with the offending point
        listed under unresolved, and the caller (grid_choice) will refuse
        to run with an unresolved control.
        """
        score = {
            "values": {"ordinary": 1, "x2": 2, "x4": 4, "x8": 8},
            "ordinary_to_x4": 0.01,
            "ordinary_to_x8": 0.01,
            "x2_to_x4": 0.01,
            "x2_to_x8": 0.01,
            "x4_to_x8": 0.01,
        }
        rows = [{"pk_k_refinement": dict(score)} for _ in range(50)]
        rows[3]["pk_k_refinement"]["x4_to_x8"] = 0.2
        choice = choose_grids(rows=rows)
        self.assertIsNone(choice["selected"]["pk_k_refinement"])
        self.assertEqual(choice["unresolved"]["pk_k_refinement"]["points"], [3])

    def test_shear_comparison_requires_distinct_grids(self):
        """Equal predictions cannot certify two requests using the same nodes."""
        key = "integration_accuracy_ss"
        score = {
            "values": {"ordinary": 1, "x2": 2, "x4": 4, "x8": 8},
            "ordinary_to_x4": 0.01,
            "ordinary_to_x8": 0.01,
            "x2_to_x4": 0.01,
            "x2_to_x8": 0.01,
            "x4_to_x8": 0.0,
        }
        rows = [{key: dict(score, nodes={"ordinary": 256, "x2": 512,
                                       "x4": 1024, "x8": 2048})} for _ in range(50)]
        # The fourth row needed 2,048 nodes even in the nominal x4 call.
        nodes = rows[3][key]["nodes"]
        nodes["x4"] = 2048
        choice = choose_grids(rows=rows)
        self.assertEqual(choice["unresolved"][key]["points"], [3])
        self.assertEqual(choice["unresolved"][key]["reason"], "same_shear_grid")
        self.assertIsNone(choice["selected"][key])

        # A zero readback marks a cutoff still unresolved at the limit.
        nodes["x4"] = 1024
        nodes["ordinary"] = 0
        choice = choose_grids(rows=rows)
        self.assertEqual(choice["unresolved"][key]["reason"], "unresolved_cutoff")
        self.assertIsNone(choice["selected"][key])

    def test_shear_fallback_uses_the_next_reference_pair(self):
        """Use the same finer pair at all points if one bank row needs it."""
        key = "integration_accuracy_ss"
        vectors = {"ordinary": np.array([1.])}
        for factor in (2, 4, 8, 16, 32):
            vectors[f"grid:{key}={factor}"] = np.array([1.])
        rows = []
        for index in range(50):
            trial = grid_scores(vectors=vectors, precision=np.eye(1))
            trial[key]["nodes"] = {
                label: max(2048 if index == 36 else 0, 256 * factor)
                for label, factor in trial[key]["values"].items()
            }
            rows.append(trial)
        choice = choose_grids(rows=rows)
        self.assertEqual(choice["reference_pairs"][key], ["x16", "x32"])
        self.assertEqual(choice["unresolved"], {})

    def test_native_trials_keep_camb_extra_args(self):
        """Check that the native post trials vary native controls only.

        The trial set must keep the example's own CAMB block in every
        trial. The step isolates the native (CosmoLike) controls, so a
        drifting CAMB setting would mix two causes. The selected MCMC
        setting stays as it is, the mcmc_floor trial applies the LCDM
        floor (gk raised to 2), and the native reference may raise
        native controls such as kmax_boltzmann from the ladder.
        """

        # The native-only trial must retain the same CAMB transfer arguments.
        native = {
            "accuracyboost": 1.0,
            "kmax_boltzmann": 10.0,
            "integration_accuracy_gk": 1.0,
            "pk_z_refinement": 1,
            "pk_k_refinement": 1,
            "lensing_efficiency_refinement": 1,
            "fastpt_refinement": 1,
        }
        selected = {"native": native, "camb": {
            "AccuracyBoost": 1, "lAccuracyBoost": 1, "kmax": 10, "k_per_logint": 10,
        }}
        reference = dict(native)
        reference.update(accuracyboost=2.0, kmax_boltzmann=40.0,
                         integration_accuracy_gk=4.0, pk_z_refinement=4)
        finer = dict(reference)
        finer["pk_z_refinement"] = 8
        ladder = {
            "ordinary": selected,
            "reference": {"native": reference, "camb": {"kmax": 50}},
            "finer": {"native": finer, "camb": {"kmax": 70}},
        }

        # Raise one native control while leaving the selected setting intact.
        floor = dict(native)
        floor["integration_accuracy_gk"] = 2.0
        trials = native_post_trials(
            selected=selected, lcdm_floor=floor, ladder=ladder, active=("gk",)
        )

        # Check named trial values before checking the shared CAMB block.
        self.assertEqual(trials["selected_mcmc"]["native"]["integration_accuracy_gk"], 1)
        self.assertEqual(trials["mcmc_floor"]["native"]["integration_accuracy_gk"], 2)
        self.assertEqual(trials["native_reference"]["native"]["kmax_boltzmann"], 40)
        for setting in trials.values():
            self.assertEqual(setting["camb"], selected["camb"])


# ---------------------------------------------------------------------------
# survey plots
# ---------------------------------------------------------------------------
# Tests for plot_accuracy in shared_test_units/figures.py.
#
# What the tested code does in the pipeline
# -----------------------------------------
# Every Cocoa likelihood configuration must show that its fast numerical
# settings are accurate enough for MCMC sampling (the chain of parameter
# draws a sampler produces). The accuracy runner scores each of 50 test
# cosmologies with Delta chi^2 = delta_d^T C^-1 delta_d, where delta_d is
# the difference between the fast prediction and a stable high-accuracy
# reference prediction at the same parameters, and C is the data
# covariance. A score below 0.2 means the numerical error is small next
# to the survey's statistical error.
#
# The runner saves its results as two JSON files in one folder:
#
# - points.json holds the 50 test cosmologies. The first 25 are "focused"
#   points, drawn close to the fiducial model from a Fisher matrix (the
#   local Gaussian approximation to the posterior); they set the minimum
#   MCMC accuracy. The last 25 are "broad" points, drawn across the whole
#   prior range; they probe the settings far from the best fit. The file
#   also stores the Fisher center and covariance, and a proposal_only
#   flag that says whether that Fisher matrix is only an approximate
#   proposal (a rough stand-in) rather than a converged forecast.
# - results.json holds, for three accuracy stages, one Delta chi^2 score
#   per point: the initial (ordinary) setting, the setting selected for
#   MCMC, and the stricter postprocessing setting.
#
# plot_accuracy(folder) reads those two files, validates them, and writes
# the three-row accuracy figure (accuracy.png and accuracy.pdf). Each row
# shows one stage: the scores against Omega_m (the matter density), the
# points in the (Omega_m, 10^9 A_s) plane (A_s is the primordial power
# amplitude), and a zoom on the Fisher contours. The plotter never calls
# CAMB or CosmoLike; it only reads the saved record. Synthetic records
# written with a fixed random seed therefore exercise exactly the same
# code path as a real run, at no computational cost.
#
# Why these tests exist, and what a failure means
# -----------------------------------------------
# - test_plot_accuracy_renders_png_and_pdf catches a renderer that stops
#   producing both figure files, or that writes an empty or corrupt file.
#   On failure, look at plot_accuracy and the figure-layout code in
#   survey_plots.py.
# - test_plot_accuracy_refuses_truncated_scores catches silent acceptance
#   of an incomplete record. A figure drawn from 49 scores would hide a
#   missing evaluation, and the reader of the figure would trust a check
#   that never ran. On failure, look at the validation in _read of
#   survey_plots.py: it must raise before any figure file is written.


def _saved_example(folder, *, proposal_only=True):
    """Write a complete synthetic accuracy record for the plotter to read.

    The record imitates what the accuracy runner saves after a real run,
    with none of its cost. A fixed random seed makes the draws the same
    on every test run: 25 focused points from a narrow Gaussian around
    the center (0.3, 2.1) in (Omega_m, 10^9 A_s), 25 broad points from a
    uniform box over the prior range, and three score lists of 50 values
    each, one list per accuracy stage. The score values are arbitrary
    positive numbers; the plotter only needs them finite, nonnegative
    and complete.

    Arguments:
      folder = temporary output directory (a pathlib.Path).
      proposal_only = mark the Fisher source as an approximate proposal,
                      which the plotter must name in the figure title.

    Side effects: writes points.json and results.json in folder.
    """
    # Keep the points and the scores in the same order so each plotted color has one
    # owner.
    rng = np.random.default_rng(8)
    focused = rng.normal([0.3, 2.1], [0.01, 0.2], size=(25, 2))
    broad = rng.uniform([0.2, 1.0], [0.475, 3.5], size=(25, 2))
    rows = []
    for value in np.vstack((focused, broad)):
        rows.append({"omegam": float(value[0]), "As_1e9": float(value[1])})
    points = {
        "source": {"proposal_only": proposal_only},
        "names": ["omegam", "As_1e9"],
        "center": [0.3, 2.1],
        "covariance": [[0.0001, 0.001], [0.001, 0.04]],
        "focused": rows[:25],
        "broad": rows[25:],
    }
    results = {
        "label": "synthetic 3x2pt",
        "scores": {
            "ordinary": np.linspace(0.01, 2.0, 50).tolist(),
            "selected_setting": np.linspace(0.005, 0.3, 50).tolist(),
            "post_setting": np.linspace(0.001, 0.1, 50).tolist(),
        },
        "selected": "selected_setting",
        "postprocessing": "post_setting",
    }
    (folder / "points.json").write_text(json.dumps(points))
    (folder / "results.json").write_text(json.dumps(results))


def test_plot_accuracy_renders_png_and_pdf(tmp_path):
    """Check that a complete saved record produces both figure files.

    The test writes a synthetic record, calls plot_accuracy, and checks
    the two returned paths. The PNG must be larger than 20 kB, which an
    empty or blank canvas is not, and the PDF must start with the %PDF
    marker that every valid PDF file carries. These are cheap proofs
    that real figures were rendered, without comparing pixels.
    """
    # The saved arrays supply both focused and broad panels without a live model evaluation.
    _saved_example(tmp_path)
    png, pdf = plot_accuracy(tmp_path)
    assert png.name == "accuracy.png"
    assert pdf.name == "accuracy.pdf"
    assert png.stat().st_size > 20000
    assert pdf.read_bytes().startswith(b"%PDF")


def test_plot_accuracy_refuses_truncated_scores(tmp_path):
    """Check that an incomplete record is rejected before any file write.

    The test removes the last score of the ordinary stage, so 49 values
    remain where 50 points were evaluated. plot_accuracy must raise a
    ValueError that names the requirement (50 finite nonnegative values)
    and must not leave a figure file behind: a figure from a truncated
    record would silently hide a missing evaluation.
    """
    # A missing final score would misalign the plotted point and distance arrays.
    _saved_example(tmp_path)
    path = tmp_path / "results.json"
    results = json.loads(path.read_text())
    results["scores"]["ordinary"].pop()
    path.write_text(json.dumps(results))
    with pytest.raises(ValueError, match="50 finite nonnegative"):
        plot_accuracy(tmp_path)
    assert not (tmp_path / "accuracy.png").exists()
    assert not (tmp_path / "accuracy.pdf").exists()


def test_figure_style_restores_callers_defaults():
    """Test figures may use house fonts without changing another figure."""
    # The plotting helper must restore global Matplotlib settings after drawing its own figure.
    import matplotlib
    from shared_test_units.plot_style import set_figure_style

    with matplotlib.rc_context({"font.family": "sans-serif", "axes.grid": False}):
        before = matplotlib.rcParams.copy()
        with matplotlib.rc_context():
            set_figure_style()
            assert matplotlib.rcParams["font.family"] == ["STIXGeneral"]
            assert matplotlib.rcParams["axes.grid"]
            assert matplotlib.rcParams["savefig.format"] == "pdf"
        assert matplotlib.rcParams.copy() == before


# Test survey block responses, joint draws, and their displayed results.
#
# Read the sections in pipeline order: survey blocks checks raw and masked
# vector layouts; survey block scores splits a full covariance distance into
# observable contributions; survey joint and joint draws builds Fisher and
# prior samples; survey projections and shear quadrature compares numerical
# controls; survey test settings loads project declarations; survey table
# recomputes broad-point comparisons; survey terminal checks printed summaries.
# The small stand-in likelihoods expose bookkeeping errors without a compiled
# CosmoLike survey or a new numerical forecast.
#
# Reading terms:
#   - A block is one observable's consecutive rows in a data vector. A mask
#     removes rows excluded by scale cuts; raw and retained indices differ.
#   - The precision matrix is inverse covariance C^-1. For prediction error
#     d, Delta chi^2 = d^T C^-1 d includes both individual block terms and
#     signed cross terms between correlated blocks.
#   - Fisher focused draws lie near a reference model in the joint metric;
#     broad draws cover the prior, including nuisance and bias parameters.
#   - tmp_path is a private temporary folder supplied by pytest; capsys
#     captures printed text and readouterr().out returns it. A
#     pytest.raises(ValueError, match="text") block checks that bad inputs
#     are rejected with the expected message. Parametrize repeats a test
#     for every case listed by its decorator.
#
# From Cocoa/ after activating its test environment, study grid distances with:
#   python -B external_modules/code/cosmolike_core/shared_test_units/worker_process.py \
#     -m pytest -o addopts= -p no:cacheprovider -q -k grid_distances \
#     external_modules/code/cosmolike_core/shared_test_units/tests/test_survey_pipeline.py
# Remove ``-k grid_distances`` to run the whole module.


# ---------------------------------------------------------------------------
# survey blocks
# ---------------------------------------------------------------------------
# Exercise native block checks with small deterministic masked vectors.
#
# The fake survey keeps a raw five-row vector with one removed row in a live
# block and one wholly removed block. These tests verify that the shared check
# sees both raw and retained layout errors without loading a compiled survey.
# The opening module guide gives the command for these unittest cases.


class FakeSurvey:
    """A small survey produces isolated block changes from trial factors.

    Its three blocks have lengths 2, 2 and 1. The first two contain
    retained rows; the last is entirely removed. A scale-cut row within the
    first block tests the difference between raw and retained indexing.

    Side effects: configure stores factor values in this instance only.
    """

    def __init__(self, leak=False, converged=False, reset_fails=False):
        """Set optional failure modes for the pure layout checks.

        Arguments:
          leak        = whether the first control also changes the second block.
          converged   = whether the first block is insensitive to its control.
          reset_fails = whether a changed trial leaves a leftover value
                        after reset.

        Returns:
          None.

        Side effects: creates local factor and state dictionaries.
        """
        self.leak = leak
        self.converged = converged
        self.reset_fails = reset_fails
        self.factors = {"ss": 1.0, "gg": 1.0, "N": 1.0}
        self.stale = False

    def read_sizes(self):
        """Return the three raw block lengths before masking.

        Arguments: none.
        Returns: a list of three positive integer row counts.
        Side effects: none.
        """
        return [2, 2, 1]

    def read_starts(self):
        """Return the first raw row of each block.

        Arguments: none.
        Returns: a list of three zero-based row indices.
        Side effects: none.
        """
        return [0, 2, 4]

    def read_wrong_starts(self):
        """Return a start that disagrees with the raw block sizes.

        Arguments: none.
        Returns: a list of three zero-based row indices.
        Side effects: none.
        """
        return [0, 1, 4]

    def read_mask(self):
        """Return a mask with two active blocks and one inactive block.

        Arguments: none.
        Returns: a list of five binary flags in raw row order.
        Side effects: none.
        """
        return [1, 0, 1, 1, 0]

    def read_invalid_mask(self):
        """Return a nonbinary scale-cut flag for a refusal test.

        Arguments: none.
        Returns: a list of five flags, including one invalid value.
        Side effects: none.
        """
        return [1, 0.5, 1, 1, 0]

    def read_short_mask(self):
        """Return too few flags for the raw block lengths.

        Arguments: none.
        Returns: a list of four binary flags.
        Side effects: none.
        """
        return [1, 0, 1, 1]

    def configure(self, factors):
        """Apply the complete set of independent quadrature factors.

        Arguments:
          factors = mapping of all three probe names to positive multipliers.

        Returns: None.
        Side effects: changes local factors and, optionally, the flag
        that makes read_vector return a leftover value.
        """
        if self.reset_fails and self.factors["ss"] > 1.0:
            self.stale = True
        self.factors = dict(factors)

    def read_vector(self):
        """Return a full masked vector responding to local controls.

        Arguments: none.
        Returns: a float array of five rows in raw block order.
        Side effects: none.
        """
        first_response = self.factors["ss"] - 1.0
        if self.converged:
            first_response = 0.0
        second_response = self.factors["gg"] - 1.0
        if self.leak:
            second_response += first_response
        if self.stale:
            first_response += 0.5
        return np.array([1.0 + first_response, 0.0, 2.0 + second_response, 3.0, 0.0])


class FakeJointLike:
    """A joint likelihood supplies pinned values for all seven factors."""

    def __init__(self):
        """Set the starting accuracy values to their ordinary levels.

        Arguments: none.
        Returns: None.
        Side effects: sets local likelihood attributes.
        """
        self.accuracyboost = 1.0
        self.integration_accuracy = 0
        for name in CLUSTER_BLOCKS:
            key = f"integration_accuracy_{name.lower()}"
            setattr(self, key, 1.0)


class FakeJointInterface:
    """A seven-block native interface exposes the joint getter signatures."""

    def __init__(self):
        """Start each block's response multiplier at one.

        Arguments: none.
        Returns: None.
        Side effects: creates local factor state.
        """
        self.factors = {}
        for name in CLUSTER_BLOCKS:
            self.factors[name] = 1.0

    def compute_data_vector_cluster_sizes(self):
        """Return one raw row for every joint observable.

        Arguments: none.
        Returns: seven positive integer lengths.
        Side effects: none.
        """
        return [1, 1, 1, 1, 1, 1, 1]

    def compute_data_vector_cluster_starts(self):
        """Return the first raw row of every joint observable.

        Arguments: none.
        Returns: seven zero-based integer starts.
        Side effects: none.
        """
        return [0, 1, 2, 3, 4, 5, 6]

    def get_mask_cluster(self):
        """Remove shear and galaxy-shear rows as in 4x2pt+N.

        Arguments: none.
        Returns: seven binary mask values.
        Side effects: none.
        """
        return [0, 0, 1, 1, 1, 1, 1]

    def init_accuracy_boost(self, accuracy_boost, integration_accuracy, **factors):
        """Receive the global controls and active local multipliers.

        Arguments:
          accuracy_boost       = native table-size factor, held at one.
          integration_accuracy = global quadrature level, held at zero.
          factors              = named multipliers supplied by check_blocks.

        Returns: None.
        Side effects: updates local factor state.
        """
        for name in CLUSTER_BLOCKS:
            key = f"integration_accuracy_{name.lower()}"
            self.factors[name] = factors[key]

    def compute_data_vector_cluster_masked(self):
        """Return a full vector with one response per retained block.

        Arguments: none.
        Returns: seven float values in raw joint order.
        Side effects: none.
        """
        result = []
        mask = self.get_mask_cluster()
        for index, name in enumerate(CLUSTER_BLOCKS):
            if 0 == mask[index]:
                result.append(0.0)
            else:
                result.append(self.factors[name])
        return result


class TestSurveyBlocks(unittest.TestCase):
    """The pure cases check layout, response isolation and reset behavior."""

    def check_fake(self, survey, **overrides):
        """Run the shared checker against one fake native survey.

        Arguments:
          survey    = a FakeSurvey instance supplying native-like functions.
          overrides = optional named arguments replacing normal inputs.

        Returns: changed retained-row counts for both active blocks.
        Raises: the same validation errors as check_block_sensitivity.
        Side effects: calls survey.configure and survey.read_vector.
        """
        arguments = {
            "block_names": ("ss", "gg", "N"),
            "expected_active": ("ss", "gg"),
            "read_sizes": survey.read_sizes,
            "read_starts": survey.read_starts,
            "read_mask": survey.read_mask,
            "configure_factors": survey.configure,
            "read_vector": survey.read_vector,
        }
        arguments.update(overrides)
        return check_block_sensitivity(**arguments)

    def test_counts_and_restore(self):
        """A local response changes one retained row per active block.

        Arguments: none.
        Returns: None.
        Side effects: configures only the fake survey.
        """
        survey = FakeSurvey()
        counts = self.check_fake(survey)
        self.assertEqual(counts, {"ss": 1, "gg": 1})
        self.assertEqual(survey.factors, {"ss": 1.0, "gg": 1.0, "N": 1.0})

    def test_nonunit_baseline(self):
        """A trial multiplies the supplied factors and restores them.

        Arguments: none.
        Returns: None.
        Side effects: configures only the fake survey.
        """
        survey = FakeSurvey()
        base = {"ss": 1.5, "gg": 1.25, "N": 2.0}
        counts = self.check_fake(survey, base_factors=base)
        self.assertEqual(counts, {"ss": 1, "gg": 1})
        self.assertEqual(survey.factors, base)

    def test_converged_block_is_reported(self):
        """A bitwise unchanged active block returns a zero count.

        Arguments: none.
        Returns: None.
        Side effects: configures only the fake survey.
        """
        survey = FakeSurvey(converged=True)
        counts = self.check_fake(survey)
        self.assertEqual(counts, {"ss": 0, "gg": 1})

    def test_cross_block_leak_fails(self):
        """A first-block control cannot alter a later block.

        Arguments: none.
        Returns: None.
        Side effects: configures only the fake survey.
        """
        survey = FakeSurvey(leak=True)
        with self.assertRaisesRegex(AssertionError, "changed a later block"):
            self.check_fake(survey)
        self.assertEqual(survey.factors["ss"], 1.0)

    def test_native_starts_must_match_sizes(self):
        """Native starts must follow the cumulative raw lengths.

        Arguments: none.
        Returns: None.
        Side effects: none.
        """
        survey = FakeSurvey()
        with self.assertRaisesRegex(AssertionError, "native starts"):
            self.check_fake(survey, read_starts=survey.read_wrong_starts)

    def test_active_mask_must_match_case(self):
        """A case definition refuses retained rows in an inactive block.

        Arguments: none.
        Returns: None.
        Side effects: none.
        """
        survey = FakeSurvey()
        with self.assertRaisesRegex(AssertionError, "inactive block gg"):
            self.check_fake(survey, expected_active=("ss",))

    def test_mask_must_match_raw_layout(self):
        """The mask must cover all raw rows and contain only binary flags.

        Arguments: none.
        Returns: None.
        Side effects: none.
        """
        survey = FakeSurvey()
        with self.assertRaisesRegex(AssertionError, "raw block total"):
            self.check_fake(survey, read_mask=survey.read_short_mask)
        with self.assertRaisesRegex(AssertionError, "only 0 and 1"):
            self.check_fake(survey, read_mask=survey.read_invalid_mask)

    def test_round_trip_detects_stale_state(self):
        """A trial must reproduce the baseline after resetting factors.

        Arguments: none.
        Returns: None.
        Side effects: configures only the fake survey.
        """
        survey = FakeSurvey(reset_fails=True)
        with self.assertRaisesRegex(AssertionError, "round trip"):
            self.check_fake(survey)

    def test_survey_definitions(self):
        """The core wrappers retain their native six and seven-block orders.

        Returns: None.
        Side effects: none.
        """
        self.assertEqual(CMB_BLOCKS, ("ss", "gs", "gg", "gk", "ks", "kk"))
        self.assertEqual(CLUSTER_BLOCKS, ("ss", "gs", "gg", "cg", "N", "cc", "cs"))

    def test_joint_wrapper_uses_native_cluster_getters(self):
        """The wrapper probes a synthetic joint mask and restores it.

        Arguments: none.
        Returns: None.
        Side effects: changes only the fake joint interface.
        """
        like = FakeJointLike()
        ci = FakeJointInterface()
        original = ci.compute_data_vector_cluster_masked()
        active = ("gg", "cg", "N", "cc", "cs")
        self.assertEqual(ci.get_mask_cluster(), [0, 0, 1, 1, 1, 1, 1])
        counts = check_blocks(
            like=like,
            ci=ci,
            read_vector=ci.compute_data_vector_cluster_masked,
            block_names=CLUSTER_BLOCKS,
            expected_active=active,
        )
        self.assertEqual(counts, {name: 1 for name in active})
        self.assertEqual(ci.compute_data_vector_cluster_masked(), original)


# ---------------------------------------------------------------------------
# survey block scores
# ---------------------------------------------------------------------------
# Check full-precision survey block distances with small masked vectors.
#
# The opening module guide gives the command for these score checks.


def _inputs():
    """Build two blocks with a gap and a negative signed cross term.

    Returns:
      rows, precision, totals for two matched points. The second setting is
      a cached reference without layout; the target is a cached finer row.
    """
    layout = {"ss": (0, 2, 1), "gg": (3, 5, 2)}
    # A negative off-diagonal precision couples shear and galaxy clustering.
    # The full distance can therefore be smaller than the diagonal sum.
    precision = np.eye(5)
    precision[0, 3] = -0.25
    precision[3, 0] = -0.25
    zero = np.zeros(5)
    first = np.array([2.0, 0.0, 0.0, 1.0, 0.0])
    second = np.array([1.0, 0.0, 0.0, -1.0, 0.0])
    rows = {
        "ordinary": [
            {"vector": first, "block_layout": layout},
            {"vector": second, "block_layout": layout},
        ],
        "reference": [{"vector": zero}, {"vector": zero}],
        "finer": [{"vector": zero}, {"vector": zero}],
    }
    totals = {
        "ordinary": [4.0, 2.5],
        "reference": [0.0, 0.0],
    }
    return rows, precision, totals


def test_signed_cross_reconstructs_full_masked_distance():
    """Preserve the signed covariance term when splitting a full distance.

    For the first row, d_ss=2 and d_gg=1. Their diagonal contributions
    are 4 and 1; the cross contribution is 2 * 2 * (-0.25) * 1 = -1.
    Losing its sign would make the reported parts disagree with the full
    Delta chi^2 of 4. The cached reference rows contain only vectors;
    the fresh ordinary row supplies the block layout.
    """
    # The signed shear-clustering term must make 4 + 1 - 1 equal the direct distance 4.
    rows, precision, totals = _inputs()
    report = breakdown(
        rows=rows,
        target="finer",
        precision=precision,
        totals=totals,
        focused_count=1,
    )
    assert report["group_sizes"] == {"focused": 1, "broad": 1}
    assert report["layout"]["ss"] == {
        "start": 0,
        "stop": 2,
        "retained_count": 1,
    }
    assert [point["group"] for point in report["points"]] == ["focused", "broad"]
    first = report["points"][0]["settings"]["ordinary"]
    assert first["diagonal"] == {"ss": 4.0, "gg": 1.0}
    assert first["cross"] == {"ss:gg": -1.0}
    assert first["total"] == 4.0
    second = report["points"][1]["settings"]["ordinary"]
    assert second["cross"] == {"ss:gg": 0.5}
    assert second["total"] == 2.5
    assert report["points"][0]["settings"]["reference"]["total"] == 0.0
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("change, message", [
    ("missing_layout", "No fresh row"),
    ("different_layout", "differs"),
    ("missing_point_layout", "no fresh block layout"),
    ("none_layout", "nonempty mapping"),
    ("overlap", "overlaps"),
    ("bad_count", "retained count"),
    ("outside", "outside active blocks"),
    ("wrong_total", "must agree"),
    ("short_vector", "vector shape"),
    ("nonfinite_precision", "square and finite"),
    ("missing_setting_total", "Totals must name"),
])
def test_refuses_inconsistent_inputs(change, message):
    """Malformed geometry and changed score identities fail before reporting."""
    # A mismatched layout or cached total would assign block contributions to the wrong rows.
    rows, precision, totals = _inputs()
    if change == "missing_layout":
        for row in rows["ordinary"]:
            del row["block_layout"]
    elif change == "different_layout":
        rows["ordinary"][1]["block_layout"] = {"ss": (0, 1, 1), "gg": (3, 5, 2)}
    elif change == "missing_point_layout":
        del rows["ordinary"][1]["block_layout"]
    elif change == "none_layout":
        rows["ordinary"][1]["block_layout"] = None
    elif change == "overlap":
        layout = {"ss": (0, 4, 1), "gg": (3, 5, 2)}
        for row in rows["ordinary"]:
            row["block_layout"] = layout
    elif change == "bad_count":
        layout = {"ss": (0, 2, 3), "gg": (3, 5, 2)}
        for row in rows["ordinary"]:
            row["block_layout"] = layout
    elif change == "outside":
        rows["ordinary"][0]["vector"][2] = 1.0
    elif change == "wrong_total":
        totals["ordinary"][0] = 2.0
    elif change == "short_vector":
        rows["ordinary"][0]["vector"] = np.ones(4)
    elif change == "nonfinite_precision":
        precision[0, 0] = np.nan
    elif change == "missing_setting_total":
        del totals["reference"]
    with pytest.raises(ValueError, match=message):
        breakdown(
            rows=rows,
            target="finer",
            precision=precision,
            totals=totals,
            focused_count=1,
        )


def test_refuses_asymmetric_cross_identity():
    """The signed 2 d_b P_bc d_c expression must reproduce the direct score."""
    # For symmetric precision, the two off-diagonal terms combine as 2 d_b P_bc d_c.
    rows, precision, totals = _inputs()
    precision[3, 0] = 0.0
    with pytest.raises(ValueError, match="asymmetric"):
        breakdown(
            rows=rows,
            target="finer",
            precision=precision,
            totals=totals,
            focused_count=1,
        )


def _cluster_projection_inputs(active):
    """Build seven native slices with one retained row per active block."""
    # Use two positions per block so a mask can drop one without removing the block.
    starts = np.arange(0, 14, 2)
    mask = np.zeros(14, dtype=int)
    for index, name in enumerate(CLUSTER_BLOCKS):
        if name in active:
            mask[starts[index]] = 1

    def read_sizes():
        return np.full(7, 2, dtype=int)

    def read_starts():
        return starts

    layout = block_layout(
        names=CLUSTER_BLOCKS,
        active=active,
        read_sizes=read_sizes,
        read_starts=read_starts,
        mask=mask,
    )
    vectors = {"ordinary": np.zeros(14)}
    for name in active:
        index = CLUSTER_BLOCKS.index(name)
        key = f"grid:integration_accuracy_{name.lower()}"
        for multiplier in (2, 4, 8):
            trial = np.zeros(14)
            if multiplier != 4:
                trial[starts[index]] = multiplier
            vectors[f"{key}={multiplier}"] = trial
        if name in ("gg", "gs", "cc", "cg"):
            vectors[f"{name}:non-Limber; matched"] = np.zeros(14)
            limber = np.zeros(14)
            limber[starts[index]] = 1
            vectors[f"{name}:Limber; matched"] = limber
    if "gg" in active:
        vectors["gg:FKEM; matched"] = np.zeros(14)
        svd = np.zeros(14)
        svd[starts[CLUSTER_BLOCKS.index("gg")]] = 1
        vectors["gg:SVD; matched"] = svd
    return vectors, layout, mask


@pytest.mark.parametrize("active", [
    ("gg", "cg", "N", "cc", "cs"),
    CLUSTER_BLOCKS,
])
def test_projected_controls_cover_active_cluster_blocks(active):
    """Every local factor and supported engine pair stays in its native slice."""
    # Each retained cluster observable needs its own changed-row response and matched engine trial.
    vectors, layout, mask = _cluster_projection_inputs(active)
    counts = projection_responses(vectors=vectors, layout=layout, mask=mask)
    for name in active:
        key = f"grid:integration_accuracy_{name.lower()}"
        assert counts[f"{key}=2"] == 1
        assert counts[f"{key}=4"] == 0
        assert counts[f"{key}=8"] == 1
    for name in ("gg", "cg", "cc"):
        assert counts[f"{name}:Limber; matched"] == 1
    assert counts["gg:SVD; matched"] == 1


@pytest.mark.parametrize("label", [
    "grid:integration_accuracy_n=2",
    "gg:SVD; matched",
])
def test_projected_controls_reject_cross_block_changes(label):
    """A local trial or an engine pair cannot alter a second active block."""
    # Changing one local factor must not move an unrelated observable through shared native state.
    vectors, layout, mask = _cluster_projection_inputs(CLUSTER_BLOCKS)
    vectors[label] = vectors[label].copy()
    vectors[label][0] = 1
    with pytest.raises(AssertionError, match="changed an earlier block"):
        projection_responses(vectors=vectors, layout=layout, mask=mask)


def test_projected_controls_reject_removed_rows():
    """A changed masked row cannot be hidden by an active block's raw slice."""
    # A scale-cut row remains in the raw vector but must stay zero during every trial.
    vectors, layout, mask = _cluster_projection_inputs(CLUSTER_BLOCKS)
    vectors["grid:integration_accuracy_ss=2"][1] = 1
    with pytest.raises(AssertionError, match="invalid masked prediction"):
        projection_responses(vectors=vectors, layout=layout, mask=mask)


def test_roundoff_across_different_probe_units():
    """A tiny normalized asymmetry near a zero cross term must not fail."""
    # The symmetry check scales by the block sizes so harmless near-zero roundoff is accepted.
    rows, precision, totals = _inputs()
    precision[0, 0] = 1.e10
    precision[3, 3] = 1.e10
    precision[0, 3] = 2.e-5
    precision[3, 0] = 1.e-5
    for i, row in enumerate(rows["ordinary"]):
        delta = row["vector"] - rows["finer"][i]["vector"]
        totals["ordinary"][i] = float(delta @ precision @ delta)
    report = breakdown(
        rows=rows,
        target="finer",
        precision=precision,
        totals=totals,
        focused_count=1,
    )
    terms = report["points"][0]["settings"]["ordinary"]
    assert terms["cross"]["ss:gg"] == pytest.approx(2.0 * (2.e-5 + 1.e-5))


@pytest.mark.parametrize("pair", ["cc:Limber", "gg:SVD", "cg:non-Limber"])
def test_missing_engine_trial_is_not_a_pass(pair):
    """Every supported engine pair must be present at a shared resolution."""
    # An absent matched engine vector cannot establish that the two projection methods agree.
    vectors, layout, mask = _cluster_projection_inputs(CLUSTER_BLOCKS)
    del vectors[pair + "; matched"]
    with pytest.raises(ValueError, match="Expected one|missing matched"):
        projection_responses(vectors=vectors, layout=layout, mask=mask)


# ---------------------------------------------------------------------------
# survey joint
# ---------------------------------------------------------------------------
# Test survey Fisher configuration and point replay without loading a likelihood.


def _model():
    """One varying lens bin plus a fixed, masked bin with nonzero b1."""
    # The fixed bias remains in the input even though the mask removes its lens bin.
    return {
        "likelihood": {
            "toy.combo_3x2pt": {
                "accuracyboost": 1.0,
                "integration_accuracy": 0,
                "nonlimber_accuracyboost": 1,
                "nonlimber_tolerance_gg": 0.002,
                "nonlimber_tolerance_gs": 0.01,
                "IA_model": 0,
            },
        },
        "sampler": {
            "evaluate": {"override": {"omegam": 0.31, "toy_B1_1": 1.4}},
        },
        "params": {
            "omegam": {"prior": {"min": 0.2, "max": 0.45}},
            "toy_B1_1": {"prior": {"min": 0.5, "max": 2.5}},
            "toy_B1_2": {"value": 1.9},
            "toy_B2_1": {"value": 0.0},
            "toy_B2_2": {"value": 0.0},
        },
        "theory": {
            "camb": {
                "extra_args": {
                    "AccuracyBoost": 1.05,
                    "lAccuracyBoost": 1.,
                    "k_per_logint": 10,
                    "kmax": 10.0,
                },
            },
        },
    }


def test_free_bias_is_an_independent_fisher_column():
    """The b1 relation sets the center and never ties b2 to b1 in the prior."""
    info = _model()
    # The published configuration pins the computed center, including
    # its last bit. Integer powers may use a platform-specific libm.
    assert -0.47680293802113793 == survey_accuracy.quadratic_bias_center(1.72716)
    assert ["toy_B2_1"] == survey_accuracy.free_bias_model(info)
    assert {"min": -3., "max": 3.} == info["params"]["toy_B2_1"]["prior"]
    assert {"value": 0.} == info["params"]["toy_B2_2"]
    untouched = deepcopy(info)
    derivative, center, cuts = survey_joint.fisher_inputs(survey_joint.refined(info))
    assert set(center) == {"omegam", "toy_B1_1", "toy_B2_1"}
    assert 0 < abs(center["toy_B2_1"]) < 3
    assert not cuts
    assert untouched == info
    likelihood, = derivative["likelihood"].values()
    assert 0 == likelihood["nonlimber_tolerance_gg"]
    assert 0 == likelihood["nonlimber_tolerance_gs"]
    with pytest.raises(ValueError, match="fixed zero"):
        survey_accuracy.free_bias_model(info)


def _reference(folder, info):
    # Read parameter order from the model before storing the Fisher coordinates.
    folder.mkdir(parents=True)
    (folder / "benchmark.yaml").write_text(yaml_dump(info))
    center = survey_joint.sampled_center(info)
    np.savez(
        folder / "fisher.npz",
        names=list(center),
        center=list(center.values()),
        lower=[0.2, 0.5],
        upper=[0.45, 2.5],
        fisher=[[10000., 65.], [65., 100.]],
    )
    survey_joint.export_reference(folder=folder, info=info)


def test_joint_replay_rejects_prior_and_reference_drift(tmp_path):
    """Only numerical settings selected after drawing may change on replay."""
    # Numerical settings may change after drawing; prior bounds and the Fisher source may not.
    case = survey_accuracy.Case(example=2, probe="combo_3x2pt", reference=".")
    folder = tmp_path / "survey_fisher/3x2pt/point_reference"
    info = _model()
    _reference(folder=folder, info=survey_joint.refined(info))
    args = dict(
        project=tmp_path,
        case=case,
        info=info,
        label="3x2pt",
        run=tmp_path,
    )
    original = survey_accuracy.sample(**args)
    assert 13 == sum(original["focused_inner"])
    assert 25 == len(original["focused"]) == len(original["broad"])
    info["likelihood"]["toy.combo_3x2pt"]["integration_accuracy"] = 1
    assert survey_accuracy.sample(**args) == original
    info["params"]["toy_B1_1"]["prior"]["min"] = 0.1
    with pytest.raises(ValueError, match="prior"):
        survey_accuracy.sample(**args)
    info["params"]["toy_B1_1"]["prior"]["min"] = 0.5
    (folder / "fisher.txt").write_text("# omegam toy_B1_1\n1 0\n0 1\n")
    with pytest.raises(ValueError, match="fisher.txt"):
        survey_accuracy.sample(**args)


def test_old_point_bank_cannot_supply_new_bias_rows(tmp_path):
    """Reject a saved point bank missing a newly freed quadratic bias.

    The old Fisher file contains only matter density and linear galaxy
    bias. Adding a sampled quadratic bias changes the dimension of every
    point; treating a missing coordinate as zero would use the wrong
    focused region for the accuracy selection.

    Arguments:
      tmp_path = pytest's private folder for the old reference record.
    """
    # Freeing quadratic bias adds a Fisher coordinate absent from the old point bank.
    info = _model()
    _reference(folder=tmp_path / "old", info=info)
    survey_accuracy.free_bias_model(info)
    with pytest.raises(ValueError, match="every sampled coordinate"):
        survey_joint.read_joint(folder=tmp_path / "old", info=info)


def test_prior_box_sets_the_focus_metric_and_replay_checks_the_covariance(tmp_path):
    """A wide Gaussian truncated to a narrow bin has nearly uniform variance."""
    info = _model()
    folder = tmp_path / "reference"
    folder.mkdir()
    # The second direction has sigma 100 before the prior [0.5, 2.5].
    np.savez(
        folder / "fisher.npz",
        names=["omegam", "toy_B1_1"],
        center=[0.31, 1.4],
        lower=[0.2, 0.5],
        upper=[0.45, 2.5],
        fisher=[[10000., 0.], [0., 0.0001]],
    )
    survey_joint.export_reference(folder=folder, info=info)
    names = ["omegam", "toy_B1_1"]
    covariance = survey_joint.read_covariance(folder=folder, names=names)
    assert covariance[1, 1] == pytest.approx(2.0**2 / 12.0, rel=0.002)
    assert not (folder / "bounded_samples.npz").exists()
    focused, broad, radii, inner = survey_joint.joint_draws(
        folder=folder,
        info=info,
        seed=10137,
    )
    assert 25 == len(focused) == len(broad)
    assert 13 == sum(inner)
    values = np.array([[point[name] for name in names] for point in focused])
    delta = values - [0.31, 1.4]
    np.testing.assert_allclose(radii, np.sum(delta * (delta @ np.linalg.inv(covariance)), axis=1))
    path = folder / "bounded_covariance.txt"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="bounded covariance"):
        survey_joint.joint_draws(folder=folder, info=info, seed=10137)


# ---------------------------------------------------------------------------
# survey joint draws
# ---------------------------------------------------------------------------
# Check complete joint Fisher draws for a synthetic free-bias survey.
#
# The focused bank must measure its 68% and 68–95% groups in the full
# cosmology, linear-bias and quadratic-bias metric. The broad bank uses the
# Cobaya prior separately. These small inputs test the draw contract without
# constructing a likelihood model.


def _joint_input():
    """Build a coupled three-parameter Fisher region and hard-cut prior.

    Returns:
      (info, names, center, precision, bounds) for a toy survey with one
      cosmology coordinate, one linear bias and one quadratic bias.
    """
    # Correlations make a cut on one parameter affect the others.
    names = ["omegam", "lens_B1_1", "lens_B2_1"]
    info = {
        "likelihood": {"toy.clustering": {}},
        "params": {
            "omegam": {"prior": {"min": 0.2, "max": 0.45}},
            "lens_B1_1": {"prior": {"min": 0.4, "max": 2.6}},
            "lens_B2_1": {"prior": {"min": -1.0, "max": 1.0}},
        },
        "prior": {
            "bias_cut": (
                "lambda lens_B1_1, lens_B2_1: "
                "0.0 if lens_B1_1 + lens_B2_1 < 2.4 else -np.inf"
            ),
        },
    }
    center = np.array([0.31, 1.4, 0.2])
    precision = np.array([
        [10000.0, -50.0, 30.0],
        [-50.0, 25.0, -18.0],
        [30.0, -18.0, 25.0],
    ])
    bounds = (
        np.array([0.25, 0.8, -0.55]),
        np.array([0.36, 2.0, 0.65]),
    )
    return info, names, center, precision, bounds


def test_joint_draws_cover_all_coordinates_and_full_fisher_shell():
    """Require complete, deterministic focused and separate broad banks."""
    info, names, center, precision, bounds = _joint_input()
    focused, broad = draw_joint_points(
        info=info, names=names, center=center, covariance=np.linalg.inv(precision),
        bounds=bounds, seed=37,
    )
    assert len(focused) == len(broad) == 25
    assert (focused, broad) == draw_joint_points(
        info=info, names=names, center=center, covariance=np.linalg.inv(precision),
        bounds=bounds, seed=37,
    )

    for bank in (focused, broad):
        for point in bank:
            assert set(point) == set(names)
            assert 0.2 < point["omegam"] < 0.45
            assert 0.4 <= point["lens_B1_1"] <= 2.6
            assert -1.0 <= point["lens_B2_1"] <= 1.0
            assert point["lens_B1_1"] + point["lens_B2_1"] < 2.4
        for name in names:
            assert len({point[name] for point in bank}) > 1

    rows = np.asarray([[point[name] for name in names] for point in focused])
    assert np.all(rows >= bounds[0])
    assert np.all(rows <= bounds[1])
    offsets = rows - center
    # einsum forms one quadratic radius per point: r_i^2 =
    # (point_i - center)^T F (point_i - center), using the full Fisher matrix.
    radius2 = np.einsum("ni,ij,nj->n", offsets, precision, offsets)
    inner_limit, outer_limit = focused_limits(dimension=len(names))
    assert np.count_nonzero(radius2 <= inner_limit) == 13
    assert np.count_nonzero((radius2 > inner_limit) & (radius2 <= outer_limit)) == 12
    assert np.all(radius2 <= outer_limit)

    focused_rows = {tuple(point[name] for name in names) for point in focused}
    broad_rows = {tuple(point[name] for name in names) for point in broad}
    assert focused_rows.isdisjoint(broad_rows)
    assert any(
        point[name] < bounds[0][column] or point[name] > bounds[1][column]
        for point in broad for column, name in enumerate(names)
    )

    changed_precision = precision.copy()
    # Altering a Fisher cross term changes the focused joint ellipsoid.
    # The broad prior bank must remain identical at the same seed.
    changed_precision[1, 2] = changed_precision[2, 1] = -10.0
    changed_focused, changed_broad = draw_joint_points(
        info=info, names=names, center=center, covariance=np.linalg.inv(changed_precision),
        bounds=bounds, seed=37,
    )
    assert changed_broad == broad
    assert changed_focused != focused


@pytest.mark.parametrize("change", [
    "missing_b2", "duplicate_name", "unknown_name", "short_center",
    "nonfinite_center", "short_covariance", "nonfinite_covariance",
    "nonsymmetric_covariance", "singular_covariance", "short_bounds",
    "nonfinite_bounds", "reversed_bounds",
])
def test_joint_draw_rejects_incomplete_or_invalid_fisher(change):
    """Refuse malformed joint inputs before any sample can be accepted."""
    # Malformed centers or covariances must fail before any accepted joint row is returned.
    info, names, center, precision, bounds = _joint_input()
    covariance = np.linalg.inv(precision)
    if change == "missing_b2":
        names = names[:2]
        center = center[:2]
        covariance = covariance[:2, :2]
        bounds = (bounds[0][:2], bounds[1][:2])
    elif change == "duplicate_name":
        names[2] = names[1]
    elif change == "unknown_name":
        names[2] = "unlisted_B2_1"
    elif change == "short_center":
        center = center[:2]
    elif change == "nonfinite_center":
        center[2] = np.nan
    elif change == "short_covariance":
        covariance = covariance[:2, :2]
    elif change == "nonfinite_covariance":
        covariance[1, 2] = np.inf
    elif change == "nonsymmetric_covariance":
        covariance[1, 2] = 0.0
    elif change == "singular_covariance":
        covariance[2] = covariance[1]
        covariance[:, 2] = covariance[:, 1]
        covariance[2, 2] = -1.0
    elif change == "short_bounds":
        bounds = (bounds[0][:2], bounds[1])
    elif change == "nonfinite_bounds":
        bounds[0][2] = np.nan
    elif change == "reversed_bounds":
        bounds[0][2] = bounds[1][2]
    with pytest.raises(ValueError):
        draw_joint_points(
            info=info, names=names, center=center, covariance=covariance,
            bounds=bounds, seed=37,
        )


# ---------------------------------------------------------------------------
# survey projections
# ---------------------------------------------------------------------------
# Tests for the projection trials of shared_test_units/survey_points_and_blocks.py.
#
# What the tested code does in the pipeline
# -----------------------------------------
# variants(like, ci, read_vector, probes) runs the one-at-a-time grid
# checks of the accuracy suite: starting from a likelihood's current
# numerical settings, it raises one control at a time (per-block
# integration factors, P(k, z) grid refinements, lensing efficiency,
# FAST-PT, the non-Limber controls), evaluates the data vector for each
# trial, and restores the starting state after every one. It also builds
# matched engine pairs for galaxy clustering (Limber versus non-Limber,
# FKEM versus the low-rank SVD engine) and for the cluster blocks.
# grid_scores then turns the trial vectors into per-control Delta chi^2
# scores against the ordinary vector.
#
# Why these tests exist, and how they work
# ----------------------------------------
# Two silent failures matter here. A control that variants() fails to
# restore would leak a raised setting into every later trial and into the
# run itself. And an engine pair built with mismatched companion settings
# would compare more than the engine. The tests therefore replace the
# survey with two deterministic stand-ins (classes below): a fake
# likelihood holding the P(k, z) grid attributes, and a fake compiled
# interface that records every native setter value in a dictionary. The
# "data vector" is simply that dictionary flattened into numbers, so any
# control left un-restored, and any unmatched pair, changes an array the
# test compares exactly. No CAMB and no compiled code run.
#
# A failure points at variants() or grid_scores() in
# survey_points_and_blocks.py. The opening guide gives the pytest command.


class FakeLike:
    """A stand-in for a CAMB-backed survey likelihood object.

    It carries exactly the attributes variants() reads and writes: the
    numerical controls a real likelihood holds, the P(k, z) sample grids
    (z_interp_2D, log10k_interp_2D) whose lengths the grid refinements
    change, use_emulator = 0 with a provider (so the CAMB guard passes),
    and a refills counter in place of the expensive table refill that
    set_cosmo_related performs in a real run. It computes nothing.
    """

    def __init__(self):
        """Set the small grids and every pinned numerical control."""

        # The fake interface starts at ordinary production controls.
        self.use_emulator = 0
        self.provider = object()
        self.accuracyboost = 1.0
        self.integration_accuracy = 0
        self.lensing_efficiency_refinement = 1
        self.fastpt_refinement = 1
        self.nonlimber_accuracyboost = 1.0
        self.lmax_nonlimber = 150
        self.nonlimber_tolerance_gg = 0.002
        self.nonlimber_tolerance_gs = 0.01
        self.adopt_limber_gg = 0
        self.adopt_limber_gs = 1

        # Keep optical and cluster projection switches as separate state.
        self.cluster_adopt_limber_cc = 0
        self.cluster_adopt_limber_cg = 0
        self.nonlimber_lowrank_gg = 0
        self.nonlimber_lowrank_rank = 5
        self.nonlimber_lowrank_lmax = 150
        self.pk_z_refinement = 1
        self.pk_k_refinement = 1
        self.include_HOD_GX = 0

        # The grid arrays let tests detect unintended reconstruction or refill.
        self.z_interp_2D = np.concatenate(
            (
                np.linspace(0.0, 5.0, 175, endpoint=False),
                np.linspace(5.0, 49.99, 35),
            )
        )
        self.log10k_interp_2D = np.array([-2.0, -1.0, 0.0])
        self.len_z_interp_2D = len(self.z_interp_2D)
        self.len_log10k_interp_2D = len(self.log10k_interp_2D)
        self.refills = 0

    def set_cosmo_related(self):
        """Count a table refill instead of performing one.

        In a real likelihood this call rebuilds the P(k, z) tables from
        the provider; the count lets a test assert how many refills a
        sequence of trials caused.
        """
        self.refills += 1


class FakeInterface:
    """A stand-in for the compiled CosmoLike interface module.

    The real interface exposes init_* setters that push numerical
    controls into the C code. This stand-in stores each setter's values
    in a plain dictionary and, through read_vector, exposes the whole
    dictionary (plus the likelihood's grid lengths) as the "data
    vector". Any control that variants() changes and fails to restore
    therefore changes the vector, which the tests compare exactly. No
    physics is imitated.
    """

    def __init__(self, like):
        """Start every native control at the fake likelihood's values.

        Arguments:
          like = FakeLike instance whose grid lengths enter the vector.
        """
        # Initialize every numerical control so a missing variant cannot inherit hidden state.
        self.like = like
        self.state = {
            "accuracy_boost": 1.0,
            "integration_accuracy": 0,
            "lensing_refinement": 1,
            "fastpt_refinement": 1,
            "nonlimber_boost": 1.0,
            "gg_tol": 0.002,
            "gs_tol": 0.01,
            "lmax_nonlimber": 150,
            "adopt_gg": 0,
            "adopt_gs": 1,
            "lowrank_flag": 0,
            "lowrank_rank": 5,
            "lowrank_lmax": 150,
            "adopt_cc": 0,
            "adopt_cg": 0,
        }
        for probe in ("ss", "gs", "gg", "gk", "ks", "kk", "cg", "n", "cc", "cs"):
            self.state[f"integration_accuracy_{probe}"] = 1.0

    def init_accuracy_boost(self, accuracy_boost, integration_accuracy, **factors):
        """Store the global boost, the quadrature level and every local factor.

        The real setter scales the native table sizes by accuracy_boost,
        sets the global quadrature level, and applies one integration
        multiplier per data vector block; here all of them land in the
        state dictionary.
        """
        self.state["accuracy_boost"] = accuracy_boost
        self.state["integration_accuracy"] = integration_accuracy
        self.state.update(factors)

    def init_accuracy_boost_cluster(self, **factors):
        """Advertise support for counts and cluster correlation factors."""
        self.state.update(factors)

    def init_accuracy_boost_cmb(self, **factors):
        """Advertise support for the three CMB lensing factors."""
        self.state.update(factors)

    def init_lensing_efficiency_refinement(self, refinement):
        """Store the lensing-efficiency grid factor (a positive integer)."""
        self.state["lensing_refinement"] = refinement

    def init_fastpt_refinement(self, refinement):
        """Store the FAST-PT output-grid factor (a positive integer)."""
        self.state["fastpt_refinement"] = refinement

    def init_nonlimber_accuracy_boost(self, nonlimber_boost):
        """Store the non-Limber radial interval factor."""
        self.state["nonlimber_boost"] = nonlimber_boost

    def init_nonlimber_tolerance(self, gg_tol, gs_tol):
        """Store both non-Limber early-exit thresholds (clustering, galaxy-shear)."""
        self.state["gg_tol"] = gg_tol
        self.state["gs_tol"] = gs_tol

    def init_lmax_nonlimber(self, lmax):
        """Store the non-Limber multipole cap (a positive integer)."""
        self.state["lmax_nonlimber"] = lmax

    def init_adopt_limber_gg(self, adopt_limber_gg):
        """Store the clustering Limber flag (zero or one)."""
        self.state["adopt_gg"] = adopt_limber_gg

    def init_adopt_limber_gs(self, adopt_limber_gs):
        """Store the galaxy-shear Limber flag (zero or one)."""
        self.state["adopt_gs"] = adopt_limber_gs

    def init_lowrank_nonlimber_gg(self, flag, nrank, lmax):
        """Store the gg engine choice (0 FKEM, 1 SVD), the SVD rank and its cap."""
        self.state["lowrank_flag"] = flag
        self.state["lowrank_rank"] = nrank
        self.state["lowrank_lmax"] = lmax

    def init_cluster_adopt_limber(self, adopt_limber_cc, adopt_limber_cg):
        """Store both cluster Limber flags (clustering cc, cluster-galaxy cg)."""
        self.state["adopt_cc"] = adopt_limber_cc
        self.state["adopt_cg"] = adopt_limber_cg

    def read_vector(self):
        """Flatten every native control and both grid lengths into one vector.

        The entries are the state dictionary's values in sorted key order
        plus the likelihood's grid lengths, so the "data vector" changes
        whenever any control or grid changes. This is what lets the tests
        prove restoration by comparing two vectors exactly.

        Returns:
          One float64 vector, one entry per control plus two grid lengths.
        """
        values = []
        for key in sorted(self.state):
            values.append(float(self.state[key]))
        values.append(float(self.like.len_z_interp_2D))
        values.append(float(self.like.len_log10k_interp_2D))
        return np.asarray(values)


class TestSurveyProjections(unittest.TestCase):
    """Drive variants() on the fake survey and check labels and restoration."""

    def test_redshift_refinement_nests_at_five(self):
        """Preserve the internal z=5 join and every original table node."""
        # Refinement must retain the redshift-five seam and every coarse node.
        original = FakeLike().z_interp_2D
        for factor in (2, 4, 8):
            with self.subTest(factor=factor):
                refined = _refine_redshift_grid(grid=original, factor=factor)
                self.assertEqual(len(refined), 209 * factor + 1)
                self.assertEqual(refined[175 * factor], 5.0)
                self.assertEqual(refined[-1], 49.99)
                np.testing.assert_array_equal(refined[::factor], original)
                np.testing.assert_array_equal(
                    refined[:175 * factor],
                    np.linspace(0.0, 5.0, 175 * factor, endpoint=False),
                )
                np.testing.assert_array_equal(
                    refined[175 * factor:],
                    np.linspace(5.0, 49.99, 34 * factor + 1),
                )

    def test_redshift_refinement_rejects_three_join(self):
        """Refuse a legacy grid whose spacing changes at z = 3."""
        legacy_grid = np.concatenate(
            (
                np.linspace(0.0, 3.0, 105, endpoint=False),
                np.linspace(3.0, 49.99, 35),
            )
        )
        with self.assertRaisesRegex(ValueError, "join at z=5"):
            _refine_redshift_grid(grid=legacy_grid, factor=2)

    def test_variants_and_restoration(self):
        """Check the trial list, the engine pairs and the full restoration.

        For a shear plus clustering probe set, variants() must produce
        the ordinary vector, one trial per raised control (with its
        labeled key), the x4 and x8 grid trials, and labeled Limber/
        non-Limber and FKEM/SVD pairs for gg. Afterwards the interface
        vector must equal the starting vector exactly, proving nothing leaked,
        and the refill count must match the number of evaluations that
        rebuilt tables. grid_scores must then report one score per grid
        control.
        """

        # Record the starting vector and redshift grid before any variant runs.
        like = FakeLike()
        ci = FakeInterface(like)
        start = ci.read_vector().copy()
        original_redshifts = like.z_interp_2D.copy()
        results = variants(like, ci, ci.read_vector, ("ss", "gg"))
        self.assertTrue(np.array_equal(results["ordinary"], start))

        # Check that local, joint and grid trials were all emitted.
        self.assertIn("integration_accuracy_ss=2", results)
        self.assertIn("joint integration factors ss=2,gg=2", results)
        self.assertIn("pk_z_refinement=2", results)
        self.assertIn("pk_k_refinement=2", results)
        self.assertIn("grid:pk_z_refinement=4", results)
        self.assertIn("grid:pk_z_refinement=8", results)
        self.assertEqual(results["grid:pk_z_refinement=4"][-2], 837.0)
        self.assertEqual(results["grid:pk_z_refinement=8"][-2], 1673.0)
        self.assertIn("grid:integration_accuracy_ss=8", results)
        self.assertIn("grid:lensing_efficiency_refinement=8", results)
        self.assertTrue(any(key.startswith("gg:Limber;") for key in results))
        self.assertTrue(any(key.startswith("gg:non-Limber;") for key in results))
        self.assertTrue(any(key.startswith("gg:FKEM;") for key in results))
        self.assertTrue(any(key.startswith("gg:SVD;") for key in results))

        # Every variant must restore the original native state.
        self.assertTrue(np.array_equal(ci.read_vector(), start))
        np.testing.assert_array_equal(like.z_interp_2D, original_redshifts)
        self.assertEqual(like.refills, 12)

        # Score grid variants only after verifying state restoration.
        precision = np.eye(start.size)
        scores = grid_scores(vectors=results, precision=precision)
        for control in (
            "integration_accuracy_ss", "integration_accuracy_gg",
            "pk_z_refinement", "pk_k_refinement",
            "lensing_efficiency_refinement", "fastpt_refinement",
        ):
            self.assertIn(control, scores)

    def test_cluster_pairs(self):
        """Check that the cluster blocks get their own pairs and controls.

        With cluster probes active, variants() must build Limber pairs
        for cluster clustering (cc) and cluster-galaxy (cg), raise the
        cluster-count control (integration_accuracy_n), and include every
        cluster block in the x8 grid trials. A cluster block skipped here
        would never have its accuracy floor measured.
        """
        like = FakeLike()
        ci = FakeInterface(like)
        results = variants(like, ci, ci.read_vector, ("gg", "cg", "N", "cc", "cs"))
        self.assertTrue(any(key.startswith("cc:Limber;") for key in results))
        self.assertTrue(any(key.startswith("cg:non-Limber;") for key in results))
        self.assertIn("integration_accuracy_n=2", results)
        for probe in ("gg", "cg", "n", "cc", "cs"):
            self.assertIn(f"grid:integration_accuracy_{probe}=8", results)

    def test_emulator_is_refused(self):
        """Check that an emulator-backed likelihood cannot run these trials.

        The grid checks are defined against a CAMB provider; a likelihood
        with use_emulator = 2 must be refused with an error naming the
        CAMB provider, because its grid controls mean different things and
        the resulting scores would be read as CAMB accuracy floors.
        """
        like = FakeLike()
        like.use_emulator = 2
        ci = FakeInterface(like)
        with self.assertRaisesRegex(ValueError, "CAMB provider"):
            variants(like, ci, ci.read_vector, ("gg",))

    def test_native_grid_limit_precedes_any_trial(self):
        """Check that an impossible trial is refused before any state changes.

        Starting from fastpt_refinement = 4, the x8 grid trial would
        exceed the native 1-16 limit of the C code. variants() must raise
        before running or changing anything: the vector is untouched and
        no refill happened. Failing mid-sequence would leave the
        interface in a half-raised state for the rest of the run.
        """
        like = FakeLike()
        like.fastpt_refinement = 4
        ci = FakeInterface(like)
        before = ci.read_vector().copy()
        with self.assertRaisesRegex(ValueError, "native 1-16 limit"):
            variants(like, ci, ci.read_vector, ("ss",))
        self.assertTrue(np.array_equal(before, ci.read_vector()))
        self.assertEqual(like.refills, 0)


# ---------------------------------------------------------------------------
# shear quadrature
# ---------------------------------------------------------------------------
# Regression checks for the additional shear and CMB-lensing references.


KEY = "integration_accuracy_ss"
KS_KEY = "integration_accuracy_ks"


def test_only_shear_gets_the_extra_reference_pair():
    """Keep ordinary trials and the shear-only option separate from joint trials."""
    # The extended shear levels do not authorize finer trials for galaxy clustering or FAST-PT.
    cases = (
        (("ss", "gg", "ks"), False, (2, 4, 8), (2, 4, 8)),
        (("ss", "gg"), True, (2, 4, 8, 16, 32), ()),
        (("ss", "gg", "ks"), True, (2, 4, 8, 16, 32, 64, 128, 256),
         (2, 4, 8, 16, 32)),
    )
    for active, extended, ss_levels, ks_levels in cases:
        like = FakeLike()
        ci = FakeInterface(like)
        start = ci.read_vector().copy()
        trials = variants(
            like=like, ci=ci, read_vector=ci.read_vector, active=active,
            extend_shear_quadrature=extended,
        )
        for control, expected in ((KEY, ss_levels), (KS_KEY, ks_levels)):
            actual = {
                int(label.rsplit("=", 1)[1])
                for label in trials if label.startswith(f"grid:{control}=")
            }
            assert actual == set(expected)
        for level in (16, 32, 64, 128, 256):
            assert f"grid:integration_accuracy_gg={level}" not in trials
            assert f"grid:fastpt_refinement={level}" not in trials
        np.testing.assert_array_equal(ci.read_vector(), start)


def test_extended_grid_distances():
    """Pin pairwise grid distances on a one-element vector.

    Each vector is its grid level and C^-1 is the identity, so the
    distance between levels a and b is (a - b)^2. Distinct values expose
    a swapped reference level that equal trial vectors would hide.
    """
    vectors = {"ordinary": np.zeros(1)}
    for level in (2, 4, 8, 16, 32):
        vectors[f"grid:{KEY}={level}"] = np.array([level])
    row = grid_scores(vectors=vectors, precision=np.eye(1))[KEY]
    # The 2-to-32 distance is (32 - 2)^2 = 900, not the 16-to-32 distance.
    assert row["x16_to_x32"] == 16**2
    assert row["ordinary_to_x16"] == 16**2
    assert row["x2_to_x32"] == 30**2
    del vectors[f"grid:{KEY}=16"]
    with pytest.raises(ValueError):
        grid_scores(vectors=vectors, precision=np.eye(1))


def test_joint_grid_distances_require_all_reference_levels():
    """Score both probes' finest pairs and refuse a missing level.

    C^-1 = I in one dimension, giving (256 - 128)^2 = 128^2 and
    (256 - 2)^2 = 254^2 for shear. The CMB lensing × shear control stops at
    level 32, so it has a separate finest reference pair.
    """
    # With identity precision, each one-row distance is the square of its level difference.
    vectors = {"ordinary": np.zeros(1)}
    for control, levels in (
        (KEY, (2, 4, 8, 16, 32, 64, 128, 256)),
        (KS_KEY, (2, 4, 8, 16, 32)),
    ):
        for level in levels:
            vectors[f"grid:{control}={level}"] = np.array([level])
    scores = grid_scores(vectors=vectors, precision=np.eye(1))
    assert scores[KEY]["x128_to_x256"] == 128**2
    assert scores[KEY]["ordinary_to_x128"] == 128**2
    assert scores[KEY]["x2_to_x256"] == 254**2
    assert scores[KS_KEY]["x16_to_x32"] == 16**2
    assert scores[KS_KEY]["ordinary_to_x32"] == 32**2

    for missing in (f"grid:{KEY}=256", f"grid:{KS_KEY}=16"):
        incomplete = dict(vectors)
        del incomplete[missing]
        with pytest.raises(ValueError):
            grid_scores(vectors=incomplete, precision=np.eye(1))


def _joint_rows():
    """Build 25 focused and 25 broad zero-distance joint probe rows."""
    # Equal predictions have zero distance for every tested control.
    vectors = {"ordinary": np.zeros(1)}
    for control, levels in (
        (KEY, (2, 4, 8, 16, 32, 64, 128, 256)),
        (KS_KEY, (2, 4, 8, 16, 32)),
    ):
        for level in levels:
            vectors[f"grid:{control}={level}"] = np.zeros(1)
    return [grid_scores(vectors=vectors, precision=np.eye(1)) for _ in range(50)]


def test_joint_reference_pairs_follow_broad_instability():
    """Use one stable pair per probe across all rows; report broad misses."""
    # One unstable broad comparison raises the reference pair for the entire 50-point bank.
    rows = _joint_rows()
    first = choose_grids(rows=rows)
    assert first["reference_pairs"][KEY] == ["x4", "x8"]
    assert first["reference_pairs"][KS_KEY] == ["x4", "x8"]

    rows[34][KEY]["x4_to_x8"] = 0.3
    second = choose_grids(rows=rows)
    assert second["reference_pairs"][KEY] == ["x16", "x32"]
    assert second["reference_pairs"][KS_KEY] == ["x4", "x8"]

    rows[34][KEY]["x16_to_x32"] = 0.3
    rows[34][KEY]["ordinary_to_x128"] = 0.3
    rows[35][KS_KEY]["x4_to_x8"] = 0.3
    rows[35][KS_KEY]["ordinary_to_x32"] = 0.3
    choice = choose_grids(rows=rows)
    assert choice["reference_pairs"][KEY] == ["x128", "x256"]
    assert choice["reference_pairs"][KS_KEY] == ["x16", "x32"]
    assert choice["selected"][KEY] == 1
    assert choice["selected"][KS_KEY] == 1
    assert choice["broad_failures"][KEY] == [34]
    assert choice["broad_failures"][KS_KEY] == [35]
    assert choice["scores"][KEY]["x16_to_x32"][34] == 0.3


def test_each_joint_refinement_stays_in_its_own_block():
    """A high-order shear trial must leave every other observable unchanged."""
    # A shear-only refinement must leave all other retained observable rows unchanged.
    layout = {"ss": (0, 1, 1), "ks": (1, 2, 1)}
    mask = np.ones(2, dtype=int)
    vectors = {"ordinary": np.zeros(2)}
    for n in (2, 4, 8, 16, 32, 64, 128, 256):
        vectors[f"grid:{KEY}={n}"] = np.array([float(n), 0.0])
        if n <= 32:
            vectors[f"grid:{KS_KEY}={n}"] = np.array([0.0, float(n)])
    counts = projection_responses(vectors=vectors, layout=layout, mask=mask)
    assert len(counts) == 13
    assert all(count == 1 for count in counts.values())
    vectors[f"grid:{KEY}=256"][1] = 0.5
    with pytest.raises(AssertionError, match="changed a later block"):
        projection_responses(vectors=vectors, layout=layout, mask=mask)


def test_joint_grid_rejects_changed_or_nonfinite_rows():
    """A common pair must not hide a malformed intermediate measurement."""
    # A common reference pair is meaningful only if every row has the same complete trial ladder.
    rows = _joint_rows()
    rows[25][KEY]["values"]["x64"] = 65.0
    with pytest.raises(ValueError, match="values change at point 25"):
        choose_grids(rows=rows)
    rows[25][KEY]["values"]["x64"] = 64.0
    rows[27][KEY]["x64_to_x128"] = np.nan
    with pytest.raises(ValueError, match="x64_to_x128 at point 27"):
        choose_grids(rows=rows)


def test_joint_selection_checks_both_reference_endpoints():
    """Require ordinary and doubled settings to pass near and far references."""
    # Passing only the nearer target could certify a level despite an unstable farther target.
    rows = _joint_rows()
    rows[34][KEY]["x4_to_x8"] = 0.3
    rows[34][KEY]["x16_to_x32"] = 0.3
    rows[35][KS_KEY]["x4_to_x8"] = 0.3

    rows[2][KEY]["ordinary_to_x128"] = 0.2
    rows[3][KS_KEY]["ordinary_to_x32"] = 0.2
    choice = choose_grids(rows=rows)
    assert choice["selected"][KEY] == 2
    assert choice["selected"][KS_KEY] == 2

    rows[4][KEY]["x2_to_x256"] = 0.2
    rows[5][KS_KEY]["x2_to_x16"] = 0.2
    refused = choose_grids(rows=rows)
    assert refused["unresolved"][KEY] == {
        "reason": "x2_fails_focused", "points": [4],
    }
    assert refused["unresolved"][KS_KEY] == {
        "reason": "x2_fails_focused", "points": [5],
    }


def test_joint_unstable_final_pairs_are_refused():
    """Reject unstable finest pairs even when ordinary vectors agree."""
    # If the finest pair differs by the limit, no cheaper level has a stable target.
    rows = _joint_rows()
    rows[34][KEY]["x4_to_x8"] = 0.3
    rows[34][KEY]["x16_to_x32"] = 0.3
    rows[35][KS_KEY]["x4_to_x8"] = 0.3
    rows[42][KEY]["x128_to_x256"] = 0.2
    rows[43][KS_KEY]["x16_to_x32"] = 0.2
    choice = choose_grids(rows=rows)
    assert choice["selected"][KEY] is None
    assert choice["selected"][KS_KEY] is None
    assert choice["unresolved"][KEY] == {
        "reason": "x128_to_x256_unstable", "points": [42],
    }
    assert choice["unresolved"][KS_KEY] == {
        "reason": "x16_to_x32_unstable", "points": [43],
    }


def test_reference_pair_is_common_to_the_whole_bank(tmp_path):
    """A bad broad row triggers a stronger comparison at all 50 points."""
    # The stronger pair selected by a broad outlier must also rescore every focused row.
    vectors = {"ordinary": np.zeros(1)}
    for level in (2, 4, 8, 16, 32):
        vectors[f"grid:{KEY}={level}"] = np.zeros(1)
    rows = [grid_scores(vectors=vectors, precision=np.eye(1)) for _ in range(50)]
    first = choose_grids(rows=rows)
    assert first["reference_pairs"][KEY] == ["x4", "x8"]

    rows[34][KEY]["x4_to_x8"] = 0.35875
    rows[34][KEY]["ordinary_to_x32"] = 9.0
    choice = choose_grids(rows=rows)
    assert choice["reference_pairs"][KEY] == ["x16", "x32"]
    assert choice["selected"][KEY] == 1
    assert choice["broad_failures"][KEY] == [34]
    assert choice["scores"][KEY]["x4_to_x8"][34] == 0.35875

    rows[2][KEY]["ordinary_to_x16"] = 0.2
    assert choose_grids(rows=rows)["selected"][KEY] == 2
    rows[3][KEY]["x2_to_x32"] = 0.2
    assert choose_grids(rows=rows)["unresolved"][KEY]["points"] == [3]
    rows[42][KEY]["x16_to_x32"] = 0.2
    refused = choose_grids(rows=rows)
    assert refused["selected"][KEY] is None
    assert refused["unresolved"][KEY]["reason"] == "x16_to_x32_unstable"
    assert refused["unresolved"][KEY]["points"] == [42]

    from shared_test_units.survey_driver import report_projection

    records = [{"grid_scores": row, "distances": {"example": 0.1}} for row in rows]
    with pytest.raises(ValueError, match="cannot certify"):
        report_projection(rows=records, folder=tmp_path, identity="example")
    saved = json.loads((tmp_path / "grid_selection.json").read_text())
    assert saved == refused
    checks = json.loads((tmp_path / "projection_checks.json").read_text())
    assert checks["scores"]["example"] == [0.1] * 50


# ---------------------------------------------------------------------------
# survey test settings
# ---------------------------------------------------------------------------
# Check explicit project test inputs without importing a compiled likelihood.


class TestSurveyTestSettings(unittest.TestCase):
    """Each project path selects its own declarations in one process."""

    def test_loads_project_path_without_module_cache(self):
        """Two project files with the same basename retain separate choices."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, value in (("first", 1), ("second", 2)):
                tests = root / name / "tests"
                tests.mkdir(parents=True)
                (tests / "survey_test_settings.py").write_text(
                    f"SETTINGS = {{'example': {value}}}\n"
                )
            self.assertEqual(load(project=root / "first")["example"], 1)
            self.assertEqual(load(project=root / "second")["example"], 2)

    def test_missing_project_declaration_fails(self):
        """A missing survey input cannot borrow another project's setting."""
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "missing"):
                load(project=Path(directory))

    def test_missing_mandatory_choice_fails(self):
        """An omitted block roster cannot silently disable block checks."""
        with tempfile.TemporaryDirectory() as directory:
            tests = Path(directory) / "tests"
            tests.mkdir()
            (tests / "survey_test_settings.py").write_text(
                "SETTINGS = {}\n"
            )
            with self.assertRaisesRegex(ValueError, "missing block_cases"):
                load(project=Path(directory), required=("block_cases",))

    def test_redshift_covariance_uses_project_declaration(self):
        """A metric label comes from the selected project's declared inputs."""
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory) / "survey"
            tests = project / "tests"
            tests.mkdir(parents=True)
            (tests / "survey_test_settings.py").write_text(
                "SETTINGS = {'redshift_physical_covariance': False}\n"
            )
            harness = SimpleNamespace(__file__=str(tests / "cocoa_test_utils.py"))
            self.assertFalse(_physical_covariance(harness=harness, project="survey"))
            with self.assertRaisesRegex(ValueError, "not another"):
                _physical_covariance(harness=harness, project="another")

    def test_lowrank_projection_cap_is_explicit(self):
        """Use the declared low-rank cap for a matched galaxy pair.

        FakeLike and FakeInterface are the deterministic survey stand-ins
        defined in the earlier projection section. The cap in the native
        state must agree with the likelihood's low-rank setting; otherwise
        the two engines would be compared at different multipole ranges.
        """
        # The explicit low-rank cap must survive variant generation without changing the likelihood.
        like = FakeLike()
        like.nonlimber_lowrank_lmax = 4000
        native = FakeInterface(like)
        native.state["lowrank_lmax"] = 4000
        results = variants(
            like=like,
            ci=native,
            read_vector=native.read_vector,
            active=("gg",),
            gg_cap_source="lowrank",
        )
        self.assertTrue(
            any(name.startswith("gg:SVD; lmax_nonlimber=4000") for name in results)
        )
        self.assertEqual(like.lmax_nonlimber, 150)


# ---------------------------------------------------------------------------
# survey table
# ---------------------------------------------------------------------------
# Tests for shared_test_units/survey_reporting.py, the paired broad-point table.
#
# What the tested code does in the pipeline
# -----------------------------------------
# After the accuracy run selects an MCMC setting and a postprocessing
# setting, the table step re-evaluates the 25 broad points under both
# settings on the same machine and builds the committed comparison table:
# per-point Delta chi^2 against the saved finer reference, paired
# CosmoLike and CAMB seconds, summary gains and a Markdown rendering. The
# recomputed scores must reconcile with the scores the selection saved;
# if they differ, the predictions changed since the selection and the
# table would describe a different code.
#
# Why these tests exist, and how they work
# ----------------------------------------
# The table is a committed record read by people, so three silent
# failures matter: a recomputed prediction inheriting a saved score it no
# longer matches, double model evaluations when the two settings are the
# same (hours wasted), and MPI packets reassembled out of order. The
# tests inject toy evaluate functions whose vectors and times are
# deterministic, so the Delta chi^2 arithmetic against the saved finer
# vectors (here zeros) is checkable by hand; no model runs.
#
# Each test's docstring names the rule it pins; a failure points at the
# matching helper in survey_reporting.py.


def _joint_score_fixture():
    """Build a saved accuracy result with two chosen settings.

    The saved record holds 25 focused and 25 broad points, the selected
    and postprocessing setting names with their scores (1.0 and 0.25 at
    every point), and a zero finer reference vector. With the identity
    precision the toy evaluators use, a prediction of amplitude a gives
    Delta chi^2 = a^2 against that reference, so the expected scores are
    exact.

    Returns:
      (saved record, settings by role, recorded broad scores by role).
    """
    # With unit precision, the score of a scalar prediction is its squared difference.
    selected = {"native": {"level": 1}, "camb": {"AccuracyBoost": 1, "lAccuracyBoost": 1}}
    post = {"native": {"level": 2}, "camb": {"AccuracyBoost": 2, "lAccuracyBoost": 3}}
    points = {
        "focused": [{"row": -1 - i} for i in range(COUNT)],
        "broad": [{"row": i} for i in range(COUNT)],
    }
    scores = {
        "ordinary": [1.0] * (2 * COUNT),
        "post": [0.25] * (2 * COUNT),
    }
    saved = {
        "label": "6x2pt",
        "points": points,
        "result": {
            "survey": "survey-id",
            "inputs": "score-id",
            "settings": {"ordinary": selected, "post": post},
            "selected": "ordinary",
            "postprocessing": "post",
            "scores": scores,
        },
        "finer": np.zeros((2 * COUNT, 2)),
    }
    settings = {"selected": selected, "postprocessing": post}
    recorded = {"selected": scores["ordinary"][COUNT:],
                "postprocessing": scores["post"][COUNT:]}
    return saved, settings, recorded


def test_paired_rows_use_separate_warmup_and_saved_finer_vectors():
    """Check the paired evaluation, the summaries and the Markdown table.

    Both settings must evaluate exactly the broad points, with the same
    focused warm-up point and in table mode; the recomputed Delta chi^2
    must reproduce the saved scores (1.0 and 0.25, from amplitudes 1 and
    0.5 against the zero reference). The summaries must report the
    median broad gain (0.75), every improved point, the focused maximum
    and the mean total seconds, and the Markdown rendering must name the
    case and both timed codes.
    """
    saved, settings, recorded = _joint_score_fixture()
    calls = []

    def evaluate_fn(project, case, info, setting, points, warmup, mode):
        """Return deterministic vectors and two component times for one level."""
        # The amplitude is 1 or 0.5 against a zero finer vector. With
        # identity precision those yield Delta chi^2 of 1 or 0.25.
        calls.append((setting["native"]["level"], points, warmup, mode))
        amplitude = 1.0 if setting["native"]["level"] == 1 else 0.5
        rows = []
        for point in points:
            rows.append({
                "vector": np.array([amplitude, 0.0]),
                "time": [0.1 * setting["native"]["level"], 0.2],
            })
        return rows, "survey-id", np.eye(2)

    rows = _evaluate_pair(
        comm=None,
        project=Path("survey"),
        case=Case(example=1, probe="combo_6x2pt", reference="."),
        info={},
        saved=saved,
        settings=settings,
        recorded=recorded,
        offset=0,
        evaluate_fn=evaluate_fn,
    )
    # Both settings use the same broad points and focused warm-up; changing
    # those inputs would make their timing and score comparison unfair.
    assert len(calls) == 2
    for _, points, warmup, mode in calls:
        assert points == saved["points"]["broad"]
        assert warmup == saved["points"]["focused"][0]
        assert mode == "table"
    assert [row["delta_chi2"] for row in rows["selected"]] == [1.0] * COUNT
    assert [row["delta_chi2"] for row in rows["postprocessing"]] == [0.25] * COUNT
    summary = _summaries(saved=saved, broad=rows)
    assert summary["paired"]["broad_median_gain_delta_chi2"] == 0.75
    assert summary["paired"]["broad_points_improved"] == COUNT
    assert summary["selected"]["focused_max_delta_chi2"] == 1.0
    assert summary["postprocessing"]["mean_total_seconds"] == pytest.approx(0.4)
    text = _markdown({
        "cases": {"6x2pt": {"summary": summary}},
        "lcdm_overhead": {},
    })
    assert "6x2pt" in text
    assert "CosmoLike" in text and "CAMB" in text
    assert "lAccuracyBoost" in text
    assert 3 == summary["postprocessing"]["lAccuracyBoost"]


def test_recomputed_score_mismatch_blocks_table():
    """Check that a score mismatch at any row blocks the table.

    The recorded selected score of broad row 7 is changed to 0.9 while
    the toy evaluator still predicts the score 1.0. The pair evaluation
    must raise, naming the row: publishing the table anyway would pair
    today's timings with scores computed by a different code state.
    """
    # One changed broad score shows the saved selection and fresh timings describe different runs.
    saved, settings, recorded = _joint_score_fixture()
    recorded["selected"][7] = 0.9

    def evaluate_fn(project, case, info, setting, points, warmup, mode):
        """Supply a complete but inconsistent selected prediction."""
        amplitude = 1.0 if setting["native"]["level"] == 1 else 0.5
        rows = []
        for point in points:
            rows.append({"vector": np.array([amplitude, 0.0]), "time": [0.1, 0.2]})
        return rows, "survey-id", np.eye(2)

    with pytest.raises(ValueError, match="selected broad row 7"):
        _evaluate_pair(
            comm=None,
            project=Path("survey"),
            case=Case(example=1, probe="combo_6x2pt", reference="."),
            info={},
            saved=saved,
            settings=settings,
            recorded=recorded,
            offset=0,
            evaluate_fn=evaluate_fn,
        )


def test_equal_settings_share_one_model_evaluation():
    """Check that identical settings are evaluated once, not twice.

    When the selected setting is also the postprocessing setting, their
    predictions are the same by construction, so the pair evaluation
    must run one model pass and reuse the rows for both roles. A second
    pass would double the cost of the table step for nothing.
    """
    # Identical numerical controls should produce one evaluation reused for both table roles.
    saved, settings, recorded = _joint_score_fixture()
    settings["postprocessing"] = settings["selected"]
    recorded["postprocessing"] = recorded["selected"]
    calls = []

    def evaluate_fn(project, case, info, setting, points, warmup, mode):
        """Count complete model evaluations while returning a valid vector."""
        calls.append(setting)
        rows = []
        for point in points:
            rows.append({"vector": np.array([1.0, 0.0]), "time": [0.1, 0.2]})
        return rows, "survey-id", np.eye(2)

    rows = _evaluate_pair(
        comm=None,
        project=Path("survey"),
        case=Case(example=1, probe="combo_6x2pt", reference="."),
        info={},
        saved=saved,
        settings=settings,
        recorded=recorded,
        offset=0,
        evaluate_fn=evaluate_fn,
    )
    assert len(calls) == 1
    assert rows["selected"] == rows["postprocessing"]


def test_lcdm_overhead_uses_its_own_paired_rows():
    """Check the LCDM overhead summary of a w0wa-adopted setting.

    The overhead question is: how much slower would the LCDM example run
    if it adopted the w0wa selection? The summary must therefore form
    per-point ratios between the paired LCDM rows (CosmoLike 2x, CAMB
    3x in this fixture) and report their medians, keeping the baseline
    rows for the record, never a cost read off the w0wa points, whose
    workload differs.
    """
    # The LCDM overhead comparison holds the cosmology fixed and changes only the adopted controls.
    baseline = []
    adopted = []
    for index in range(COUNT):
        baseline.append({
            "index": index,
            "delta_chi2": 0.1,
            "cosmolike_seconds": 1.0 + index,
            "camb_seconds": 2.0 + index,
            "total_seconds": 3.0 + 2 * index,
        })
        adopted.append({
            "index": index,
            "delta_chi2": 0.05,
            "cosmolike_seconds": 2.0 * (1.0 + index),
            "camb_seconds": 3.0 * (2.0 + index),
            "total_seconds": 2.0 * (1.0 + index) + 3.0 * (2.0 + index),
        })
    summary = _overhead_summary(
        label="w0wa_6x2pt",
        lcdm_label="6x2pt",
        baseline_setting="ordinary",
        adopted_setting="higher_multipoles",
        rows={"baseline": baseline, "adopted": adopted},
    )
    assert summary["lcdm_label"] == "6x2pt"
    assert summary["median_paired_ratio"][:2] == [2.0, 3.0]
    assert summary["baseline_broad_rows"][12]["index"] == 12


def test_mpi_packets_restore_original_order():
    """Check the reassembly of per-rank table packets.

    Two packets hold the even and odd broad rows; the assembly must
    return them in original index order under the caller's alias, and
    must raise on a duplicated row index instead of overwriting the row
    it already has. The committed table depends on row i meaning point i.
    """
    # Even and odd rank packets must reassemble by original broad-point index.
    saved, settings, recorded = _joint_score_fixture()
    first = []
    second = []
    for index in range(COUNT):
        row = {
            "index": index,
            "delta_chi2": 1.0,
            "cosmolike_seconds": 0.1,
            "camb_seconds": 0.2,
            "total_seconds": 0.3,
        }
        if index % 2:
            second.append(row)
        else:
            first.append(row)
    packets = [
        ([row["index"] for row in first], {"key": first}, "survey-id", np.eye(2)),
        ([row["index"] for row in second], {"key": second}, "survey-id", np.eye(2)),
    ]
    output = _assemble_pair(
        packets=packets,
        saved=saved,
        aliases={"selected": "key"},
        recorded={"selected": recorded["selected"]},
    )
    assert [row["index"] for row in output["selected"]] == list(range(COUNT))
    packets[1][1]["key"][0]["index"] = 0
    with pytest.raises(ValueError, match="duplicate row"):
        _assemble_pair(
            packets=packets,
            saved=saved,
            aliases={"selected": "key"},
            recorded={"selected": recorded["selected"]},
        )


# ---------------------------------------------------------------------------
# survey terminal
# ---------------------------------------------------------------------------
# Check concise survey step output against Roman bias and Fisher log shapes.
#
# The survey runner saves complete worker output with tee, then calls
# ``show_step`` to give a readable terminal summary. Roman Fourier and Roman KL
# use the same bias preflight and comparison producers but have different
# matched multipole caps and numbers of quadratic galaxy bias parameters.
# These tests feed short, representative logs to the display without running
# the numerical model. A failure means a setup fact or a real error was hidden,
# or raw JSON, rank chatter, and traceback boilerplate reached the terminal.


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
    # This synthetic record differs by Roman mode: the Fourier and
    # configuration-space checks use different multipole caps and bias counts.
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

    # capsys returns the terminal summary; the complete JSON remains in the
    # saved log, and show_step must not mutate the lines a caller may reuse.
    show_step(stage=2, name="bias_check_2x2pt", ranks=1, lines=lines)
    output = capsys.readouterr().out

    assert "2×2pt" in output
    assert str(quadratic_count) in output and "[-3" in output
    assert str(cap) in output
    assert "Radial boost 4 → 16" in output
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
    # The concise terminal output keeps the completed Fisher count and a real worker error.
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
    # An interrupted derivative run must show a missing-summary warning with its worker failure.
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
    # A malformed preflight record cannot replace the model error that followed it.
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
    # The named focused failure controls the verdict even when broad diagnostics are also printed.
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
    # The displayed rounded score is not the full-precision threshold decision.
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
    # A non-threshold exception remains visible instead of being filtered as routine rank chatter.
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
    # Native galaxy-shear notices may be suppressed while a separate error remains visible.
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
    # Broad failures and cap diagnostics cannot be counted as focused accuracy failures.
    from shared_test_units.survey_driver import report_comparisons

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
    # A disagreement between the two refined targets makes the reference unstable.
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
    # The compact display keeps measured distances and the actual worker failure.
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
    # The 2x2pt draw borrows a 3x2pt proposal but retains its own likelihood priors.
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
    # A completed joint bank reports point counts while derivative timings stay in the log.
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
    # A no-model preflight checks inputs but has not yet created any Fisher points.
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
    # A native critical error must remain visible beside the projection cutoff summary.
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
    # The same MPI traceback should print once, but a second root cause stays visible.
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
    # A NaN score is invalid data rather than a finite value above the focused limit.
    from shared_test_units.survey_driver import report_comparisons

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
    # One fingerprint mismatch is shared by all ranks and should appear once to the reader.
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


# Invalid data, exceptions on workers and progress output

@pytest.mark.parametrize("invalid", [np.nan, np.inf, -0.1])
def test_native_postprocessing_refuses_invalid_distances(invalid):
    """An invalid distance cannot pass or win the broad-point fallback."""
    with pytest.raises(ValueError, match="finite and nonnegative"):
        _native_postprocessing_choice(
            distances=[np.array([[invalid]])],
            finer_passes=np.array([True]),
            reference_stable=True,
            floor=(0, 1, 1, 1),
            tolerance=0.2,
            candidates=[(0, 1, 1, 1)],
            families=("toy",),
            seeds=(1,),
        )


def test_assert_aborts_distinguishes_programming_errors():
    """A refusal needs the right status and the right physical reason."""
    if not hasattr(os, "fork"):
        pytest.skip("assert_aborts requires fork")

    def native_refusal():
        os.write(1, b"native check: ")
        os.write(2, b"outside [0, 1]\n")
        os._exit(1)

    def value_refusal():
        raise ValueError("invalid numerical input")

    def wrong_signature():
        raise TypeError("unexpected argument")

    def signaled():
        os.write(2, b"before signal\n")
        os.kill(os.getpid(), signal.SIGKILL)

    assert_aborts(native_refusal, "native check: outside [0, 1]")
    assert_aborts(value_refusal, "invalid numerical input")
    for invalid in ("", "  ", b"invalid"):
        with pytest.raises(ValueError, match="non-empty string"):
            assert_aborts(value_refusal, invalid)
    for attempt in (native_refusal, value_refusal):
        with pytest.raises(AssertionError, match="wrong reason"):
            assert_aborts(attempt, "wrong reason")
    with pytest.raises(AssertionError, match="invalid numerical input"):
        assert_aborts(value_refusal, "ValueError")
    with pytest.raises(AssertionError, match="exited 2") as failure:
        assert_aborts(wrong_signature, "unexpected argument")
    assert "TypeError" in str(failure.value)
    for code in (None, 0):
        with pytest.raises(AssertionError, match="exited 0"):
            assert_aborts(lambda: sys.exit(code), "rejected")
    for code in (True, "message", 257):
        with pytest.raises(AssertionError, match="exited 2"):
            assert_aborts(lambda: sys.exit(code), "SystemExit")
    with pytest.raises(AssertionError, match=f"signal {signal.SIGKILL}") as failure:
        assert_aborts(signaled, "before signal")
    assert "before signal" in str(failure.value)


class _OneRankComm:
    """Exercise collective order without launching MPI."""

    def __init__(self):
        self.gathered = False
        self.broadcast = False

    def Get_rank(self):
        return 0

    def Get_size(self):
        return 1

    def gather(self, value, root):
        assert root == 0
        self.gathered = True
        return [value]

    def bcast(self, value, root):
        assert root == 0
        self.broadcast = True
        return value


def test_distribution_gathers_worker_failure_before_broadcast():
    """An evaluation error reaches the collective rather than escaping it."""
    def fail_evaluation(**unused):
        raise ValueError("bad trial")

    comm = _OneRankComm()
    with pytest.raises(ValueError, match="rank 0: ValueError: bad trial"):
        distribute(
            comm=comm,
            project=None,
            case=None,
            info=None,
            trials={"trial": {}},
            points=[{"x": 1.0}],
            mode="scores",
            evaluator=fail_evaluation,
        )
    assert comm.gathered
    assert comm.broadcast


def test_distribution_keeps_normal_result_packet():
    """An error field does not change row ordering or survey identity."""
    def evaluate_one(**unused):
        return [{"vector": [1.0]}], "same-survey", [[1.0]]

    comm = _OneRankComm()
    rows, identity, precision = distribute(
        comm=comm,
        project=None,
        case=None,
        info=None,
        trials={"trial": {}},
        points=[{"x": 1.0}],
        mode="scores",
        evaluator=evaluate_one,
    )
    assert rows == {"trial": [{"vector": [1.0]}]}
    assert identity == "same-survey"
    assert precision == [[1.0]]
    assert comm.gathered and comm.broadcast


@pytest.mark.parametrize("project", ["roman_real", "des_y3", "lsst_y1"])
def test_w0wa_terminal_hides_project_headers(project, capsys):
    """A project-specific w0wa record header stays in the step log."""
    assert show_w0wa_accuracy_line(
        name="w0wa_table1_postprocessing",
        line=f"# {project} w0wa choices",
    )
    assert capsys.readouterr().out == ""


def test_survey_fourier_bands_read_dual_space_vector():
    """Fourier cases must use the getter matching the loaded band powers."""
    from shared_test_units.survey_driver import survey

    # Distinct values let the test identify which getter was called.
    getters = dict(
        compute_data_vector_3x2pt_real_sizes=lambda: (1, 1, 1),
        compute_data_vector_masked=lambda: (1.,),
        get_mask=tuple, get_inv_cov_masked=tuple, get_dv_masked=tuple,
    )
    case = Case(example=2, probe="combo_3x2pt", reference=".", fourier_bands=True)
    with pytest.raises(ValueError, match="Fourier"):
        survey(ci=SimpleNamespace(**getters), case=case)
    interface = SimpleNamespace(
        **getters, compute_data_vector_fourier_masked=lambda: (2.,),
    )
    read, *_ = survey(ci=interface, case=case)
    assert (2.,) == read()
    extended = SimpleNamespace(
        **vars(interface),
        compute_data_vector_fourier_with_gg_cross_sizes=lambda: (1, 1, 1, 1),
        compute_data_vector_fourier_gg_cross_masked=lambda: (2., 3.),
    )
    read, *_ = survey(ci=extended, case=case)
    assert (2., 3.) == read()


@pytest.mark.parametrize("section,control,cap", [
    ("rungs", "accuracyboost=2", None),
    ("rungs", "accuracyboost=3+internal_accuracyboost=2+lmax=200000", None),
    ("nonlimber", "non-Limber 400", 400),
])
def test_w0wa_selected_single_control_rows(section, control, cap):
    """A selected rung or cap has a description for the README."""
    from shared_test_units.readme_tables_w0wa_native import selected_description

    scan = {
        "candidates": [],
        "rungs": [],
        "combined": [],
        "nonlimber": [],
        "nonlimber_combined": [],
        "three": {"accuracyboost": 3, "internal_accuracyboost": 2, "lmax": 200000},
        "post": 0,
        "post_label": control,
    }
    row = {"control": control, "integration": (0, 1, 1, 1)}
    if cap is not None:
        row["cap"] = cap
    scan[section].append(row)
    description = selected_description(scan=scan, path="scan.json")
    if cap is not None:
        assert control not in description["base"]
    elif "+" in control:
        # The two probes can choose the same controls from different
        # sections. Their descriptions must agree for a shared table row.
        scan["post_label"] = "all three + (0,1,1,1)"
        scan["post"] = 1
        scan["combined"].append({
            "control": scan["post_label"],
            "integration": row["integration"],
        })
        assert description == selected_description(scan=scan, path="scan.json")
    else:
        assert control in description["base"]
    assert cap == description["cap"]


def test_w0wa_post_groups_keep_incomplete_rules_standalone(tmp_path):
    """Only fully specified integration rules may share a CAMB prediction."""
    from shared_test_units.w0wa_scoring import post_groups, post_schedule, worker_jobs

    complete = {
        "integration_accuracy": 0,
        "integration_accuracy_ss": 1,
        "integration_accuracy_gs": 1,
        "integration_accuracy_gg": 1,
    }
    jobs = []
    for index in range(4):
        native = complete.copy()
        if index in (1, 2):
            native.pop("integration_accuracy_gg")
        if 3 == index:
            native["integration_accuracy_ss"] = 2
        jobs.append({
            "probe": "3x2pt",
            "rows": [0, 1],
            "target": tmp_path / f"rule_{index}.npz",
            "setting": {"likelihood": native, "camb": {"kmax": 10}},
        })

    assert post_groups(jobs=jobs) == [[0, 3], [1], [2]]
    indices, owners = post_schedule(
        jobs=jobs,
        weights=[1.0] * 4,
        size=1,
    )
    assert owners == [[0, 0]] * 4
    work = worker_jobs(
        jobs=[jobs[index] for index in indices],
        owners=[row_owners[0] for row_owners in owners],
        rank=0,
    )
    # Only the complete settings at indices 0 and 3 share an evaluation.
    by_target = {item["target"]: item for item in work}
    assert set(by_target) == {job["target"] for job in jobs[:3]}
    leader = by_target[jobs[0]["target"]]
    assert leader["trials"] == [(str(jobs[3]["target"]), {
        "integration_accuracy_ss": 2,
        "integration_accuracy_gs": 1,
        "integration_accuracy_gg": 1,
    })]
    for job in jobs[1:3]:
        assert "trials" not in by_target[job["target"]]


def test_readme_duplicate_results_marker_is_refused(tmp_path):
    """No table installation may leave an older copy of the same marker."""
    from shared_test_units.readme_results import install_tables

    readme = tmp_path / "README.md"
    original = "<!-- results: score -->\n| a |\n<!-- results: score -->\n| b |\n"
    readme.write_text(original)
    with pytest.raises(ValueError, match="more than once"):
        install_tables(readme=readme, texts={"score": "| new |"})
    assert original == readme.read_text()


def test_install_diagnostic_records_source_reference_hash(tmp_path):
    """The installed record identifies this run's optional reference file."""
    from shared_test_units.accuracy_and_grid import install_diagnostic

    source = tmp_path / "source"
    source.mkdir()
    target = tmp_path / "target"
    (source / "complete.rc").write_text("0\n")
    (source / "diagnostic.json").write_text("{}\n")
    (source / "vectors.npz").write_bytes(b"vectors")
    (source / "accuracy_cost.png").write_bytes(b"figure")
    reference = source / "reference_stability.npz"
    reference.write_bytes(b"current reference")
    install_diagnostic(directory=source, published=target)
    installed = json.loads((target / "diagnostic.json").read_text())
    expected = sha256(reference.read_bytes()).hexdigest()
    assert expected == installed["reference_stability_sha256"]

    reference.unlink()
    install_diagnostic(directory=source, published=target)
    installed = json.loads((target / "diagnostic.json").read_text())
    assert installed["reference_stability_sha256"] is None
    assert (target / "reference_stability.npz").is_file()


def test_saved_score_noise_bound():
    """Keep expected process noise while refusing changed accuracy scores."""
    from shared_test_units.survey_reporting import _saved_score_matches

    assert _saved_score_matches(0.050001, 0.05)
    assert _saved_score_matches(1000.00005, 1000.0)
    assert not _saved_score_matches(1.0, 0.9)
    assert not _saved_score_matches(1.e-6, 1.e-4)
    assert not _saved_score_matches(float("nan"), 0.05)
    assert not _saved_score_matches(-1.0, 1.0)


@pytest.mark.parametrize(
    "project,expected",
    [
        ("lsst_y1", "0e997c6c270f43f8b98f7307ef424c5f9b60009e6178f5ee6777fde81d289aa8"),
        ("roman_real", "16abc1980f655b826cb57db213c946c4154286844406673d938e0d18757a8c0d"),
    ],
)
def test_table1_current_setting_digests(
    project,  # survey whose committed 3x2pt settings are checked
    expected,  # digest used in the survey covariance study
):
    """Read the saved ladder without importing a different project's likelihood."""
    from shared_test_units.covariance_fom_and_checks import archived_angular
    from shared_test_units.w0wa_scoring import W0waAccuracyDriver, table1_setting

    folder = Path(__file__).resolve().parents[5] / "projects" / project
    if not folder.is_dir():
        pytest.skip(f"{project} is not installed in this checkout")
    output = folder / "tests/data_vector/w0wa_accuracy"
    record = json.loads((output / "3x2pt/results.json").read_text())
    setting, _ = table1_setting(
        probe="3x2pt",
        ladder=record["candidate_settings"].items(),
        output_root=output,
    )
    setting["camb"]["lAccuracyBoost"] = archived_angular(
        output_root=output,
        probe="3x2pt",
        table1=True,
    )
    assert expected == W0waAccuracyDriver().canonical(setting)


def test_table1_keeps_equal_integer_controls(tmp_path):
    """Keep equal numeric controls' JSON types and reject invalid boosts."""
    from shared_test_units.w0wa_scoring import table1_setting

    folder = tmp_path / "3x2pt"
    folder.mkdir()
    path = folder / "cosmolike_postprocessing.json"
    row = {"accuracyboost": 1.0, "integration_accuracy": 3.0}
    path.write_text(json.dumps({"post_controls": {"likelihood": row},
                                "post_label": "selected"}))
    high = {"likelihood": {"accuracyboost": 1, "integration_accuracy": 3,
                            "kmax_boltzmann": 40}, "camb": {}}
    setting, _ = table1_setting(probe="3x2pt", ladder=[("high", high)],
                                output_root=tmp_path)
    assert type(setting["likelihood"]["integration_accuracy"]) is int
    assert setting["likelihood"]["kmax_boltzmann"] == 40
    row["accuracyboost"] = 0
    path.write_text(json.dumps({"post_controls": {"likelihood": row},
                                "post_label": "selected"}))
    with pytest.raises(ValueError, match="finite and positive"):
        table1_setting(probe="3x2pt", ladder=[("high", high)],
                       output_root=tmp_path)
    row["accuracyboost"] = 1
    path.write_text(json.dumps({"post_controls": {"likelihood": row},
                                "post_label": "selected"}))
    high["likelihood"]["accuracyboost"] = 0
    with pytest.raises(ValueError, match="finite and positive"):
        table1_setting(probe="3x2pt", ladder=[("high", high)],
                       output_root=tmp_path)


def test_post_rung_accepts_float_round_trip():
    """Preserve the physical CAMB range across a one-ULP round trip."""
    from shared_test_units.w0wa_scoring import W0waAccuracyDriver

    accuracy_driver = W0waAccuracyDriver()

    mcmc = {"likelihood": {"kmax_boltzmann": 50, "accuracyboost": 1},
            "camb": {}}
    post = accuracy_driver.post_rung(mcmc, {"accuracyboost": 1.2})
    assert post["likelihood"]["kmax_boltzmann"] * 1.2 == pytest.approx(50)
    assert mcmc["likelihood"]["kmax_boltzmann"] == 50
    mcmc["likelihood"]["accuracyboost"] = 0
    with pytest.raises(ValueError, match="MCMC accuracyboost.*finite positive"):
        accuracy_driver.post_rung(mcmc, {"accuracyboost": 1.2})


def test_cost_table_optional_finer_camb_header(tmp_path):
    """Name the finer CAMB boost only when the record supplies that key."""
    from shared_test_units.readme_tables_w0wa_native import table_cost_search

    path = tmp_path / "diagnostic.json"
    entry = {"actual_controls": {"integration_accuracy": 3},
             "delta_chi2": 0.1, "delta_chi2_finer": 0.2,
             "mean_wall_seconds": 1.0, "mean_likelihood_seconds": 0.5}
    record = {"native_scan_choice": {"case_name": "post",
                                      "high_controls_case_name": "raised"},
              "results": {name: entry for name in ("ordinary", "post", "raised", "reference")},
              "reference_refinement": {"local_factor": 4, "finer_local_factor": 8,
                                       "finer_camb": {}}}
    path.write_text(json.dumps(record))
    assert "CAMB `lAccuracyBoost=" not in table_cost_search(lambda _: path)
    record["reference_refinement"]["finer_camb"]["lAccuracyBoost"] = 3
    path.write_text(json.dumps(record))
    assert "CAMB `lAccuracyBoost=3`" in table_cost_search(lambda _: path)


def test_count_window_refusal_names_footprints():
    """Report both survey areas when the joint SSC approximation fails."""
    from cosmolike_notebook_utils.covariance.forecast_cluster import _count_variance

    class SmallerVariance:
        def covariance_ssc_mask_variance(self, mask_cl, area_sr, distance, power):
            """Supply a finite count variance below the two-point variance."""
            return np.full(distance.shape, 0.5)

    with pytest.raises(ValueError, match="count area is .* two-point area is"):
        _count_variance(interface=SmallerVariance(), area=np.array([2.0]), area_sr=1.0,
                        variance=np.array([1.0]), distance=np.array([1.0]),
                        long_power=np.ones((1, 2)), mask_ell_max=1,
                        redshift=np.array([0.5]))


if "__main__" == __name__:
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
