"""Tests for the bookkeeping of shared_test_units/survey_accuracy.py.

What the tested code does in the pipeline
-----------------------------------------
survey_accuracy.py is the driver behind each project's accuracy run. For
one likelihood configuration it evaluates the full data vector (every
two-point measurement the likelihood uses, stacked into one array) at 50
fixed test cosmologies, under a ladder of candidate numerical settings
and under a refined reference setting. Each candidate is scored at each
point with Delta chi^2 = delta_d^T C^-1 delta_d, the difference
delta_d between the candidate's prediction and the reference prediction,
weighted by the inverse data covariance C. The first 25 points are
"focused" (drawn near the fiducial model from a Fisher matrix, the local
Gaussian approximation to the posterior); the last 25 are "broad" (drawn
across the full prior range). The driver then selects the settings for
MCMC and for postprocessing, and saves every step as a record (a JSON or
npz file) so later runs resume instead of recomputing.

The evaluations run under MPI: several copies of the program, each
called a rank, split the work and exchange results. A "gather" sends
every rank's values to one root rank; a "broadcast" sends one value from
the root to every rank.

Why these tests exist
---------------------
The model evaluations themselves are exercised by each project's
expensive data-vector tests. What can still fail silently is the
bookkeeping around them, and a silent bookkeeping error corrupts a
scientific decision: scores attached to the wrong points, a selection
that ignores the cost budget, or a reused reference that was computed
for different inputs. Every test here isolates one such rule with small
synthetic inputs and temporary files, so no CosmoLike or CAMB run is
needed and the suite stays fast.

The tests fall into six groups:

- Work distribution: plan_rows assigns each (setting, point) evaluation
  to a rank, expensive settings first; ordered rebuilds the original
  point order from the gathered per-rank results and refuses gaps and
  duplicates.
- Collective error paths: when the root rank finds a problem, every
  rank must learn it before the next collective call, or the program
  deadlocks (one rank raises while the others wait forever).
  _BroadcastComm stands in for the MPI communicator.
- The setting ladder: settings() builds the cumulative candidate trials
  and the two reference targets, raising only the controls of the data
  vector blocks the probe actually uses.
- Selection: select() applies the committed rule. The base is the first
  candidate whose 25 focused scores are all below 0.2; a stricter
  candidate replaces it only with a median score gain of at least 0.1
  at an added cost under 10% of the base (or under 0.01 s), in
  CosmoLike time and in CAMB time separately; the postprocessing
  setting is the cheapest eligible one with every broad score below
  0.2, else the one with the smallest broad median.
- Run records: the w0wa ladder starts from the matching fixed-dark-
  energy (LCDM) selection, a 2x2pt case borrows its grid scan from the
  containing 3x2pt record, and the score run refuses to start unless
  the saved cache-and-thread preflight receipt covers exactly the
  current candidates, points, survey and thread count.
- Reference reuse and publication: the refined reference vectors are
  the most expensive product of a run, so a later run may reuse them,
  but only when every piece of provenance matches (sample, settings,
  input fingerprint, survey identity, file checksum, successful step).
  Any mismatch means the reference is out of date and must be
  recomputed. publish() copies the science records into the project
  and leaves machine-specific timings and large payloads local.

What a failure means
--------------------
A failure points at the named function in survey_accuracy.py (or
survey_refinement.py for the native-postprocessing source). Because the
inputs are synthetic and fixed, a failure is a logic change in the
driver, not a numerical regression of the physics code.
"""

from copy import deepcopy
from hashlib import sha256
import json
import os

import numpy as np
import pytest

from shared_test_units.survey_accuracy import (
    Case,
    baseline_for_case,
    check_root_phase,
    checked_score_distribution,
    choose_reference,
    digest,
    grid_choice,
    ordered,
    plan_rows,
    previous_reference,
    publish,
    select,
    settings,
    store_reference,
    verify_thread_checks,
)
from shared_test_units.survey_refinement import native_reference_source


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
            "k_per_logint": 10,
            "kmax": 10,
        }}},
    }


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
    setting. "reference" would gain more but adds about 20% CAMB time, so
    it cannot be selected; it still becomes the postprocessing setting,
    because it is the first eligible candidate with every broad score
    below 0.2 ("denser" sits exactly at 0.2 on the broad points).
    """
    scores = {
        "ordinary": [0.20] * 25 + [0.4] * 25,
        "local": [0.16] * 25 + [0.4] * 25,
        "denser": [0.04] * 25 + [0.2] * 25,
        "reference": [0.02] * 25 + [0.1] * 25,
    }
    times = {
        "ordinary": [[0.9, 0.9]] * 10,
        "local": [[1.0, 1.0]] * 10,
        "denser": [[1.05, 1.05]] * 10,
        "reference": [[1.09, 1.2]] * 10,
    }
    assert select(scores=scores, times=times) == ("local", "denser", "reference")


def test_select_rejects_exact_focused_limit_and_all_failing_candidates():
    """Check that the focused limit is strict and failure is loud.

    A single focused point scoring exactly 0.2 disqualifies a candidate:
    the requirement is Delta chi^2 < 0.2 at every one of the 25 focused
    points, not at most of them and not "up to 0.2". With no candidate
    passing, select() must raise instead of returning the least bad
    setting, because an MCMC run at a failing setting would be quietly
    inaccurate where the posterior lives.
    """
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
    }
    times = {
        "base": base_times,
        "camb_slow": camb_slow,
        "both_fast": both_fast,
    }
    assert select(scores=scores, times=times) == ("base", "both_fast", "both_fast")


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
    baseline = tmp_path / "lcdm" / "results.json"
    baseline.parent.mkdir()
    baseline.write_text(json.dumps({
        "selected": "denser",
        "settings": {"ordinary": {"native": {"accuracyboost": 1}},
                     "denser": {"native": {"accuracyboost": 2}}},
    }))
    case = Case(example=1, probe="combo_2x2pt", reference="reference", lcdm="lcdm")
    assert baseline_for_case(case=case, out=tmp_path) == {
        "native": {"accuracyboost": 2},
    }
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
    source = run / "tests/data_vector/survey_accuracy/shear"
    source.mkdir(parents=True)
    for name in ("points.json", "grid_selection.json", "distances.json",
                 "results.json"):
        (source / name).write_text(name + "\n")
    (source / "timing.json").write_text("ephemeral\n")
    (source / "reference.npz").write_bytes(b"ephemeral")
    (source / "native_post_reference.npz").write_bytes(b"ephemeral")
    (source / "table1_paired.json").write_text("ephemeral\n")
    (source / "table1_paired.md").write_text("ephemeral\n")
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
    chosen = choose_reference(
        run=current,
        folder=current_folder,
        label=label,
        draws=draws,
        ladder=ladder,
        fingerprint=fingerprint,
        survey=survey,
        recompute=False,
    )
    assert chosen[2] == current
    assert chosen[0]["finer"].shape == (2, 2)
    assert choose_reference(
        run=current,
        folder=current_folder,
        label=label,
        draws=draws,
        ladder=ladder,
        fingerprint=fingerprint,
        survey=survey,
        recompute=True,
    ) == (None, None, None)
    current_path.write_bytes(b"broken")
    assert choose_reference(
        run=current,
        folder=current_folder,
        label=label,
        draws=draws,
        ladder=ladder,
        fingerprint=fingerprint,
        survey=survey,
        recompute=False,
    )[2] == prior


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
    found, precision_digest, origin = choose_reference(
        run=current,
        folder=folder,
        label=label,
        draws=draws,
        ladder=trials,
        fingerprint=fingerprint,
        survey=survey,
        recompute=False,
        names=("native_reference", "native_finer"),
        archive="native_post_reference.npz",
        result_name="native_postprocessing.json",
        step="w0wa_native_post",
        source=source,
    )
    assert origin == prior
    assert precision_digest == sha256(np.eye(2).tobytes()).hexdigest()
    assert found["native_finer"].shape == (2, 2)
    assert choose_reference(
        run=current,
        folder=folder,
        label=label,
        draws=draws,
        ladder=trials,
        fingerprint=fingerprint,
        survey=survey,
        recompute=True,
        names=("native_reference", "native_finer"),
        archive="native_post_reference.npz",
        result_name="native_postprocessing.json",
        step="w0wa_native_post",
        source=source,
    ) == (None, None, None)
    folder.mkdir(parents=True)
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
    resumed, _, resumed_origin = choose_reference(
        run=current,
        folder=folder,
        label=label,
        draws=draws,
        ladder=trials,
        fingerprint=fingerprint,
        survey=survey,
        recompute=False,
        names=("native_reference", "native_finer"),
        archive="native_post_reference.npz",
        result_name="native_postprocessing.json",
        step="w0wa_native_post",
        source=source,
    )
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
