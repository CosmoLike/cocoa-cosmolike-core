"""Check survey accuracy decisions with fixed synthetic records and no model runs.

The accuracy runner assigns complete predictions to MPI ranks, restores the
original point order, chooses numerical controls from covariance distances and
paired costs, and publishes the resulting records. These tests use small
in-memory inputs and temporary files so they need no survey interface.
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
    """Supply all optical, CMB and cluster controls at their ordinary values.

    The active block list, rather than the presence of a key, must determine
    which local integration controls each trial raises.

    Arguments: none.
    Returns: A synthetic resolved input mapping.
    Side effects: none.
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
    """Expensive predictions are spread across ranks before cheap ones.

    Arguments:
      size = Number of MPI ranks in the synthetic allocation.
    Returns: None.
    Side effects: none.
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
    """Gather order cannot change point order or conceal missing evaluations.

    Arguments: none.
    Returns: None.
    Raises: The invalid gather examples must raise ValueError.
    Side effects: none.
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
    """Carry one root result through a small collective error-path test."""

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
    """Both ranks leave a failed root phase instead of entering later work.

    Arguments:
      rank = Rank represented by the lightweight communicator.
    Returns: None.
    Raises: ValueError carrying the root's failure to either rank.
    Side effects: none.
    """
    comm = _BroadcastComm(rank=rank, root_problem="survey identity changed")
    problem = "survey identity changed" if rank == 0 else None
    with pytest.raises(ValueError, match="survey identity changed"):
        check_root_phase(comm=comm, problem=problem)


@pytest.mark.parametrize("rank", [0, 1])
def test_distribution_error_reaches_each_rank(rank, tmp_path):
    """A rank-zero gather failure is broadcast before cache staging.

    Arguments:
      rank = Rank represented by the lightweight communicator.
      tmp_path = Unused survey root for this evaluation-free trial.
    Returns: None.
    Raises: ValueError on both ranks when no trial establishes a survey.
    Side effects: none.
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
    """The local and reference floors cover each survey's actual vector blocks.

    Arguments:
      probe = Probe combination whose blocks are active.
      active = Local control suffixes required by that combination.
      inactive = Local control suffixes absent from that combination.
      reference_floor = Minimum reference integration factor.
    Returns: None.
    Side effects: none.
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
    """A measured grid minimum enters the ladder before further refinements.

    Arguments: none.
    Returns: None.
    Side effects: none.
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
    """The base and final choice follow focused scores and both cost budgets.

    Arguments: none.
    Returns: None.
    Side effects: none.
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
    """The survey's 0.2 focused limit is strict at every saved point.

    Arguments: none.
    Returns: None.
    Raises: ValueError when no candidate meets the focused requirement.
    Side effects: none.
    """
    scores = {"ordinary": [0.01] * 24 + [0.2] + [0.01] * 25}
    with pytest.raises(ValueError, match="No setting passes all 25 focused points"):
        select(scores=scores, times={"ordinary": [[1.0, 1.0]] * 10})


def test_select_compares_paired_native_and_camb_costs_to_same_base():
    """A fast native result cannot compensate for an expensive CAMB result.

    Each of the ten rows represents the same changing point for the base and
    the candidate, with separate native and CAMB durations in seconds.

    Arguments: none.
    Returns: None.
    Side effects: none.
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
    """The w0wa floor and 2x2pt grid choices come from their run records.

    Arguments:
      tmp_path = Pytest temporary directory for synthetic JSON records.
    Returns: None.
    Raises: ValueError for a saved unresolved grid.
    Side effects: Writes temporary JSON records.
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
    """The saved preflight receipt binds candidate order, points and survey.

    Arguments:
      tmp_path = Pytest temporary directory for the receipt.
    Returns: None.
    Raises: ValueError for incomplete or stale receipts.
    Side effects: Writes a temporary JSON receipt and restores OMP_NUM_THREADS.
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
    """Publication copies checked records while leaving timing artifacts local.

    Arguments:
      tmp_path = Pytest temporary directory for the run and project.
    Returns: None.
    Side effects: Writes and copies temporary files.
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
    """An incomplete run cannot publish an apparently certified result.

    Arguments:
      tmp_path = Pytest temporary directory for an incomplete run.
    Returns: None.
    Raises: ValueError for the absent summary or working YAML directory.
    Side effects: none.
    """
    with pytest.raises(ValueError, match="missing its summary or working inputs"):
        publish(project=tmp_path / "project", run=tmp_path / "run")


def _reference_fixture(root, label, legacy=False):
    """Make one complete synthetic survey run and its later sibling.

    Arguments:
      root = Temporary project root.
      label = The probe's accuracy step and output folder name.
      legacy = Whether to use the older two-field reference metadata.
    Returns: Current run, prior run, draws, ladder, input digest and survey digest.
    Side effects: Writes temporary run records.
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
    """Each client reuses only its own successful, exact sample and setting.

    Arguments:
      tmp_path = Temporary project roots.
      client = The owning project.
      label = The project's actual probe label.
      legacy = An older archive without complete metadata or sign-off.
    Returns: None.
    Side effects: Writes temporary run records.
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
    """The current checked file wins, while recompute bypasses every cache.

    Arguments:
      tmp_path = Temporary run roots.
    Returns: None.
    Side effects: Copies and damages one temporary reference file.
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
    """A prior hit is stored with current metadata for a later local resume.

    Arguments:
      tmp_path = Temporary run roots.
    Returns: None.
    Side effects: Writes a current reference and removes the prior payload.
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
    """A stale or damaged prior run cannot supply the score target.

    Arguments:
      tmp_path = Temporary project root.
      changed = One independent invalidation condition.
    Returns: None.
    Side effects: Alters one temporary run record.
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
    """Build a complete native post archive under one successful sibling run.

    Arguments:
      root = Temporary owning project root.
      label = Active w0wa probe label.
    Returns: Current run, prior run, draws, trials, fingerprint, survey and source.
    Side effects: Writes temporary native post records.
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
    """The four active clients find their exact native pair and source.

    Arguments:
      tmp_path = Temporary project roots.
      client = Owning survey project.
      label = Its active w0wa probe.
    Returns: None.
    Side effects: Writes temporary run records.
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
    """Every missing native provenance check causes a fresh computation.

    Arguments:
      tmp_path = Temporary project root.
      changed = One invalidated native record field.
    Returns: None.
    Side effects: Modifies synthetic prior records.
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
