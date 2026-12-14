"""Check survey accuracy decisions with fixed synthetic records and no model runs.

The accuracy runner assigns complete predictions to MPI ranks, restores the
original point order, chooses numerical controls from covariance distances and
paired costs, and publishes the resulting records. These tests use small
in-memory inputs and temporary files so they need no survey interface.
"""

from copy import deepcopy
import json
import os

import pytest

from shared_test_units.survey_accuracy import (
    Case,
    baseline_for_case,
    digest,
    grid_choice,
    ordered,
    plan_rows,
    publish,
    select,
    settings,
    verify_thread_checks,
)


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
    for name in ("timing.json", "reference.npz", "table1_paired.json",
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
