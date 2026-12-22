"""Check Fisher derivatives and the non-Limber settings they depend on.

How to read this module
-----------------------

Read the Fisher MPI tests for stencil assignment and reassembly, then the
prior and window tests for which parameter draws may be used. The non-Limber
joint and input tests check projection scores and whether a saved comparison
still belongs to the selected numerical settings. The sequence test checks
where that comparison runs in survey scripts. The bias and FAST-PT sections
check how independent ranks divide work and combine their results.

Glossary: a Fisher derivative measures how a predicted data vector changes
when one parameter changes. A five-point stencil uses predictions at the
center and at four nearby offsets to estimate it. Limber is an angular
projection approximation; non-Limber settings control the more exact route.
MPI ranks are cooperating processes. A receipt is a record of settings and
file fingerprints; a SHA-256 digest changes when the recorded bytes change.
``tmp_path`` is a private directory supplied by pytest. ``pytestconfig``
holds the active pytest options. ``pytest.raises(Error, match=...)`` passes
only when the enclosed code raises that error with matching message text.
``@pytest.mark.parametrize`` repeats a test for each listed input case.

From the Cocoa directory, run one example with::

  python -B external_modules/code/cosmolike_core/shared_test_units/worker_process.py \
    -m pytest -o addopts= -p no:cacheprovider -q \
    external_modules/code/cosmolike_core/shared_test_units/tests/test_fisher_and_nonlimber.py \
    -k fisher_window_workers
"""

import csv
import hashlib
import json
import os
import sys
import unittest
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from shared_test_units.tests.test_workers_and_distribution import launch_projects
from shared_test_units.worker_process import run_worker
from shared_test_units import fisher
from shared_test_units.common import check_focused_groups
from shared_test_units.emulator import _fisher_window_checks
from shared_test_units.fisher import prepare_amplitude_bias_cuts
from shared_test_units.nonlimber_bias import (
    BOUNDED_BIAS_METHOD,
    BiasStudy,
    _check_bounded_points,
    _receipt_differences,
    describe,
    seed_study,
)
from shared_test_units.nonlimber_checks import (
    DETAIL_CAPS,
    JOINT_ROWS,
    JointRefinement,
    REFERENCE_CAP,
    REFERENCE_LEVEL,
    RECORD_NAME,
    apply_joint_setting,
    block_masks,
    build_settings_joint,
    changed_blocks,
    check_record,
    check_camb_applied,
    check_camb_physics,
    check_unsplit_blocks,
    detail_pairs,
    edge_points,
    eligible_positions,
    group_statistics_joint,
    joint_inputs,
    require_current_record,
    resolve_settings,
    setting_names,
    sha256_of_file,
    split_score,
    stored_names,
    point_text,
)
from shared_test_units.nonlimber_scans import (
    BoostScan,
    LimberScan,
    RealSettingsScan,
    ReferenceConvergence,
)
from shared_test_units.suites import _fastpt_sweeps_by_rank, fastpt_sweep_suite

# ---------------------------------------------------------------------------
# fisher mpi
# ---------------------------------------------------------------------------
# Tests for the MPI distribution of the Fisher stencil evaluations.
#
# What the tested code does in the pipeline
# -----------------------------------------
# The Fisher convergence ladder recomputes selected derivative columns at
# increasingly strict settings (its stages, or rungs). Each column is a
# five-point stencil: the model at the center plus shifts of -2, -1, +1
# and +2 steps in one parameter. shared_test_units/fisher.py spreads those
# (parameter, shift) evaluations over MPI ranks (the cooperating copies of
# the program) and reassembles the derivatives:
#
# - _fisher_point_assignments gives each rank its points per stage,
#   balancing fixed per-point costs (rounded LSST Y1 times; later rungs
#   scale the last cost by 3). Two ordering rules are numerical, not
#   cosmetic. The center (None, 0) is evaluated once per stage and comes
#   first on its rank. And shifts of the spectrum parameters (A_s, n_s and
#   their aliases), which change only the primordial power spectrum, must
#   run before any background-changing shift on their rank: the growth
#   table is cached from the first model a rank builds, and starting from
#   the fiducial keeps growth-ratio roundoff out of those stencils.
# - _assemble_fisher_points turns the gathered predictions, which can
#   arrive in any order, into derivative columns.
# - _save_fisher_points validates the gathered results before anything is
#   written.
#
# Why these tests exist, and how they work
# ----------------------------------------
# The expected peak loads are frozen numbers: a changed balancing rule
# shows up as a changed makespan even when the assignment still covers
# every point. The derivative test compares the out-of-order assembly
# against the whole-column evaluation path on an analytic model, so both
# routes must produce bitwise identical columns. The refusal tests pin
# that a failed or duplicated rank result, or exact-template columns that
# no longer match the baseline's calibration providers, stop the save and
# leave no partial files. No cosmological model runs.
#
# A failure points at the named helper in fisher.py; the frozen loads and
# bitwise comparisons say exactly what changed.






def _projected_assignment_loads(assignments, stages):
    """Recompute each rank's projected load under the planner's cost model.

    An ordinary (background-changing) shift pays the full per-level cost
    and a spectrum shift the cheaper cached cost; a rank that holds
    spectrum shifts or the center also pays one full-cost fiducial
    build. Later rungs scale the last level's costs by powers of 3. The
    tests freeze the resulting peak loads.
    """
    # The center build is paid once per rank, not once per parameter shift.
    ordinary_costs = (9, 24, 98)
    spectrum_costs = (3, 6, 11)
    loads = []
    for local in assignments:
        load = 0
        for level, stage in enumerate(stages):
            if level < len(ordinary_costs):
                ordinary_cost = ordinary_costs[level]
                spectrum_cost = spectrum_costs[level]
            else:
                factor = 3 ** (level - len(ordinary_costs) + 1)
                ordinary_cost = ordinary_costs[-1] * factor
                spectrum_cost = spectrum_costs[-1] * factor
            points = local.get(stage, [])
            spectrum_count = 0
            ordinary_count = 0
            for name, _ in points:
                if name in fisher.SPECTRUM_PARAMETERS:
                    spectrum_count += 1
                elif name is not None:
                    ordinary_count += 1
            load += ordinary_count * ordinary_cost
            load += spectrum_count * spectrum_cost
            if spectrum_count or (None, 0) in points:
                load += ordinary_cost
        loads.append(load)
    return loads


@pytest.mark.parametrize("size", [1, 2, 3, 9, 18, 80])
def test_fisher_point_assignments(size):
    """Check completeness, ordering rules and frozen peak loads per rank count.

    At every stage, the union of all ranks' points must be exactly the
    center plus the four stencil shifts of each parameter: nothing
    missing, nothing doubled. On each rank the center comes first and no
    spectrum shift follows an ordinary shift (the cached growth table
    must still be the fiducial one). The frozen peak loads per rank
    count pin the balancing itself.
    """
    stages = ["higher", "highest", "top"]
    names = ["w0pwa", "H0", "omegam", "w", "As_1e9"]
    assignments = fisher._fisher_point_assignments(
        stages=stages,
        selected_names=names,
        size=size,
    )
    assert len(assignments) == size
    # The center is shared by every derivative; each parameter adds four
    # offset predictions, so each stage has exactly 1 + 4 * len(names) jobs.
    expected = [(None, 0)]
    for name in names:
        for multiple in (-2, -1, 1, 2):
            expected.append((name, multiple))
    for stage in stages:
        points = []
        for local in assignments:
            rank_points = local.get(stage, [])
            points.extend(rank_points)
            seen_ordinary = False
            for index, (name, _) in enumerate(rank_points):
                if name is None:
                    assert index == 0
                elif name in fisher.SPECTRUM_PARAMETERS:
                    assert not seen_ordinary
                else:
                    seen_ordinary = True
        assert Counter(points) == Counter(expected)
    loads = _projected_assignment_loads(assignments, stages)
    # These peak projected loads pin the load-balancing rule, including its
    # extra fiducial build and the cheaper spectrum-only shifts.
    expected_peak = {
        1: 2307,
        2: 1219,
        3: 825,
        9: 283,
        18: 152,
        80: 109,
    }
    assert max(loads) == expected_peak[size]


@pytest.mark.parametrize(
    "names, maximum_load",
    [
        (["As_1e9", "w0pwa", "w", "omegab", "H0", "omegam"], 207),
        (["ns", "As_1e9", "H0", "w", "omegam", "w0pwa", "omegab"], 211),
        (["H0", "w", "omegam"], 98),
        ([], 98),
    ],
)
def test_fisher_point_assignments_spectrum_and_center(names, maximum_load):
    """Check mixed spectrum and background columns at 18 ranks.

    Each stage must hold exactly one center evaluation across all ranks,
    and a rank holding spectrum shifts must start with one (so the
    growth table it caches is built from the fiducial background). The
    frozen maximum loads cover different column mixtures, including the
    empty selection, whose cost is one center build per stage.
    """
    # Spectrum-only shifts must precede a background change on each rank.
    stages = ["higher", "highest", "top"]
    assignments = fisher._fisher_point_assignments(
        stages=stages,
        selected_names=names,
        size=18,
    )
    for stage in stages:
        centers = 0
        for local in assignments:
            points = local.get(stage, [])
            centers += points.count((None, 0))
            first_shift = None
            has_spectrum = False
            for name, _ in points:
                if first_shift is None and name is not None:
                    first_shift = name
                if name in fisher.SPECTRUM_PARAMETERS:
                    has_spectrum = True
            if has_spectrum:
                assert first_shift in fisher.SPECTRUM_PARAMETERS
        assert centers == 1
    assert max(_projected_assignment_loads(assignments, stages)) == maximum_load


def test_fisher_point_assignments_longer_ladder():
    """Check that a ladder longer than the fixed cost table still works.

    The cost model knows three levels; a fourth rung must scale the last
    level's cost by 3 rather than fail or assume a cost of zero. Both
    ranks must still receive complete stencils at every stage, with
    equal projected loads for this symmetric selection.
    """
    # Later rungs extrapolate the last measured cost by powers of three.
    stages = ["higher", "highest", "top", "extra"]
    assignments = fisher._fisher_point_assignments(
        stages=stages,
        selected_names=["ns", "H0"],
        size=2,
    )
    expected = [(None, 0)]
    for name in ("ns", "H0"):
        for multiple in (-2, -1, 1, 2):
            expected.append((name, multiple))
    for stage in stages:
        points = []
        for local in assignments:
            points.extend(local.get(stage, []))
        assert Counter(points) == Counter(expected)
    assert _projected_assignment_loads(assignments, stages) == [1381, 1381]


def test_fisher_point_assignments_requires_rank():
    """Check that zero ranks is refused with a message naming the repair.

    An assignment over zero ranks has no meaning; failing here, with a
    message telling the user to start at least one rank, is clearer than
    a division error deep inside the balancing loop.
    """
    # No worker can own the central stencil when the rank count is zero.
    with pytest.raises(ValueError, match="rank count is 0"):
        fisher._fisher_point_assignments(
            stages=["higher"],
            selected_names=["H0"],
            size=0,
        )


def test_fisher_point_derivatives():
    """Check that MPI assembly equals the serial whole-column evaluation.

    An analytic prediction supplies the stencil vectors in scrambled
    arrival order; _assemble_fisher_points must build each derivative
    column. The same columns are then computed through the serial
    single-column path, and both the derivatives and the stored stencil
    vectors must match bitwise: the two routes evaluate the same points,
    so any difference is an assembly or ordering bug, not numerics.
    """
    from cosmolike_notebook_utils import fisher as cf

    # The analytic vector mixes products, a sine, a large-offset component,
    # and a constant. An assembly error would affect these rows differently.
    center = {"x": 0.3, "y": -1.}
    steps = {"x": 0.0075, "y": 0.025}
    bounds = {"x": (0., 1.), "y": (-2., 0.)}

    def predict(point):
        x, y = point["x"], point["y"]
        return np.array([x*x*y, np.sin(x-y), 1.e9+x*y, 0.1])

    reference = predict(center)
    # Both implementations call the same stencil. Compare them to the
    # derivatives of the analytic model as well as to each other.
    x, y = center["x"], center["y"]
    exact = {
        "x": np.array([2*x*y, np.cos(x-y), y, 0.]),
        "y": np.array([x*x, -np.cos(x-y), x, 0.]),
    }
    predictions = {(None, 0): reference}
    # Deliberately scramble arrival order; MPI completion order is not the
    # parameter or shift order used in the five-point derivative.
    for name in reversed(center):
        for multiple in (2, -1, -2, 1):
            point = dict(center)
            point[name] += multiple * steps[name]
            predictions[name, multiple] = predict(point)
    results = fisher._assemble_fisher_points(
        predictions=predictions,
        selected_names=list(center),
        absolute_steps=steps,
    )
    for name in center:
        # The serial calculation checks how the rows were assembled.
        error, columns = fisher._evaluate_fisher_column(
            job=name,
            single_step=True,
            center=center,
            absolute_steps=steps,
            bounds=bounds,
            cache=cf.ExactMeanCache(lambda point: predict(point) - reference),
            row_support={},
        )
        assert error is None
        derivative, _, stencils = columns[name]
        assert results[name][0].tobytes() == derivative.tobytes()
        assert results[name][1][0].tobytes() == stencils[0].tobytes()
        # Only the 1e9 offset loses enough digits to need a larger tolerance.
        np.testing.assert_allclose(
            actual=derivative[[0, 1, 3]],
            desired=exact[name][[0, 1, 3]],
            rtol=0.,
            atol=1.e-7,
        )
        np.testing.assert_allclose(
            actual=derivative[2],
            desired=exact[name][2],
            rtol=0.,
            atol=1.e-4,
        )


def test_fisher_points_refuse_incomplete_or_duplicate_results(tmp_path):
    """Check that incomplete or duplicated rank results block the save.

    One missing rank result and one delivered twice must each raise, and
    the output folder must stay empty: a noise estimate saved from a
    partial gather would look complete to every later reader and bias
    the ladder's convergence verdict.
    """
    # Missing or repeated shifts would bias a derivative before it is saved.
    center = ({(None, 0): np.ones(2)}, (0., [], {}), 1, 0.)
    for results, reason in (([center, None], "Incomplete"), ([center]*2, "Duplicate")):
        with pytest.raises(ValueError, match=reason):
            fisher._save_fisher_points(
                output=tmp_path,
                baseline={},
                selected_names=["x"],
                results=results,
                times=[],
            )
        assert not list(tmp_path.iterdir())


def test_fisher_points_check_exact_columns(tmp_path):
    """Check that a changed exact-column set blocks the save.

    Parameters with exact analytic templates (here the shear calibration
    LSST_M1) are never stencil columns. When the baseline's analytic
    providers no longer match the stencil results being saved, the job
    list the results were computed for is out of date, and the save must
    raise and write nothing.
    """
    # A cached exact column is valid only for the same calibration providers.
    vectors = {(None, 0): np.ones(2)}
    for multiple in (-2, -1, 1, 2):
        vectors["x", multiple] = np.full(2, multiple)
    with pytest.raises(ValueError, match="Exact Fisher columns changed"):
        fisher._save_fisher_points(
            output=tmp_path,
            baseline={"analytic_names": np.array(["LSST_M1"])},
            selected_names=["x"],
            results=[(vectors, (0., [], {}), 5, 0.)],
            times=[],
        )
    assert not list(tmp_path.iterdir())


# ---------------------------------------------------------------------------
# fisher priors
# ---------------------------------------------------------------------------
# Check how Fisher inputs represent a bounded clustering amplitude.
#
# A joint external prior limits the largest amplitude across sampled lens
# bins. With positive primordial amplitude, one hard cut per bin selects
# exactly the same points, including points on the inclusive boundary.
# The Fisher preparation step makes that representation change on its
# private input dictionary before a model is built.






JOINT_CUT = (
    "lambda As_1e9, lens_B1_1, lens_B1_2: 0.0 if "
    "(As_1e9/2.0)*max((lens_B1_1/1.0)**2, "
    "(lens_B1_2/1.5)**2) <= 8 else -np.inf"
)
SPLIT_CUT = (
    "lambda As_1e9, lens_B1_1: 0.0 if "
    "(As_1e9/2.0)*(lens_B1_1/1.0)**2 <= 8 else -np.inf"
)


def _input_with_joint_cut(
    expression=JOINT_CUT,  # maximum over the sampled lens bins
    amplitude_minimum=0.5,  # lower bound on positive As_1e9
):
    """Build a small Fisher input with two sampled linear biases.

    The unrelated likelihood value lets a test detect mutation outside
    the external-prior block.

    Arguments:
      expression        = joint external-prior lambda text.
      amplitude_minimum = lower edge of the sampled amplitude prior.

    Returns:
      Dictionary with sampled parameter priors and one external prior.
    """
    return {
        "params": {
            "As_1e9": {"prior": {"min": amplitude_minimum, "max": 4.0}},
            "lens_B1_1": {"prior": {"min": 0.4, "max": 4.0}},
            "lens_B1_2": {"prior": {"min": 0.4, "max": 4.0}},
        },
        "prior": {"amplitude_cut": expression},
        "likelihood": {"probe": {"use_emulator": 2}},
    }


def test_joint_cut_becomes_equivalent_per_bin_cuts():
    """Check tuples and accepted points on both sides of the boundary.

    The source lambda remains a maximum over bins. The Fisher copy gains
    individual cuts, whose conjunction must agree at exact equality too.

    Returns:
      Nothing; assertions check the prior dictionary and cut decisions.
    """
    info = _input_with_joint_cut()
    params = info["params"]
    likelihood = info["likelihood"]
    cuts = prepare_amplitude_bias_cuts(info=info, declared={})
    prior = info["prior"]

    assert info["params"] is params
    assert info["likelihood"] is likelihood
    assert "amplitude_cut" not in prior
    assert cuts == {
        "amplitude_cut_lens_B1_1": ("As_1e9", "lens_B1_1", 2.0, 1.0, 8.0),
        "amplitude_cut_lens_B1_2": ("As_1e9", "lens_B1_2", 2.0, 1.5, 8.0),
    }
    assert set(prior) == set(cuts)

    # Cobaya compiles each lambda rule to a callable. Compare the original
    # joint bound with the conjunction of the two per-bin bounds at and around
    # their inclusive limits.
    from cobaya.tools import get_external_function

    source_rule = get_external_function(JOINT_CUT)
    split_rules = []
    for expression in prior.values():
        split_rules.append(get_external_function(expression))
    points = [
        (2.0, 1.0, 1.5, True),
        (4.0, 2.0, 1.5, True),
        (4.0, 1.0, 3.0, True),
        (4.0, 2.01, 1.5, False),
        (4.0, 1.0, 3.01, False),
        (1.0, 2.0, 2.0, True),
    ]
    for amplitude, first_bias, second_bias, expected in points:
        source_accepts = 0.0 == source_rule(amplitude, first_bias, second_bias)
        split_accepts = all([
            0.0 == split_rules[0](amplitude, first_bias),
            0.0 == split_rules[1](amplitude, second_bias),
        ])
        assert source_accepts is expected
        assert split_accepts is expected


@pytest.mark.parametrize("minimum", [0.0, -0.1])
def test_joint_cut_requires_positive_sampled_amplitude(minimum):
    """Reject an amplitude prior that permits the algebra to change.

    Arguments:
      minimum = nonpositive lower bound of sampled As_1e9.

    Returns:
      Nothing; assertions check rejection before mutation.
    """
    # Splitting a maximum inequality assumes positive primordial amplitude.
    info = _input_with_joint_cut(amplitude_minimum=minimum)
    original = deepcopy(info)
    with pytest.raises(ValueError, match="As_1e9|amplitude"):
        prepare_amplitude_bias_cuts(info=info, declared={})
    assert info == original


def test_joint_cut_requires_all_sampled_linear_biases():
    """Refuse a maximum that omits a sampled lens bias.

    Returns:
      Nothing; assertions check rejection before mutation.
    """
    # Omitting one free lens bias would admit forbidden posterior points.
    info = _input_with_joint_cut()
    info["params"]["lens_B1_3"] = {"prior": {"min": 0.4, "max": 4.0}}
    original = deepcopy(info)
    with pytest.raises(ValueError, match="bias|B1|sampled"):
        prepare_amplitude_bias_cuts(info=info, declared={})
    assert info == original


@pytest.mark.parametrize(
    "expression",
    [
        JOINT_CUT.replace(" <= 8", " < 8"),
        JOINT_CUT.replace("max(", "min("),
        JOINT_CUT.replace("**2", "**3"),
        JOINT_CUT.replace("(lens_B1_2/1.5)**2", "(lens_B1_1/1.5)**2"),
        JOINT_CUT.replace("/2.0", "/-2.0"),
    ],
)
def test_unsupported_joint_cut_is_rejected_without_mutation(expression):
    """Refuse changed inequalities, terms, powers and nonpositive scales.

    Arguments:
      expression = unsupported joint-prior lambda text.

    Returns:
      Nothing; assertions check rejection before mutation.
    """
    # Algebraic rewriting is safe only for the recognized positive product rule.
    info = _input_with_joint_cut(expression=expression)
    original = deepcopy(info)
    with pytest.raises(ValueError):
        prepare_amplitude_bias_cuts(info=info, declared={})
    assert info == original


def test_existing_declared_cut_is_preserved():
    """Leave an already separate external prior and its declaration intact.

    Returns:
      Nothing; assertions check identity and tuple values.
    """
    # A user-declared per-bin bound is already in the Fisher-ready form.
    info = _input_with_joint_cut()
    info["prior"] = {"amplitude_cut_lens_B1_1": SPLIT_CUT}
    original = deepcopy(info)
    declared = {
        "amplitude_cut_lens_B1_1": ("As_1e9", "lens_B1_1", 2.0, 1.0, 8.0),
    }
    assert prepare_amplitude_bias_cuts(info=info, declared=declared) == declared
    assert info == original


def test_shear_prior_without_joint_cut_is_preserved():
    """Leave an unrelated shear prior untouched when no split is needed.

    Returns:
      Nothing; assertions check the source expression survives.
    """
    # A shear prior has no lens-bias maximum to distribute across bins.
    info = _input_with_joint_cut()
    info["prior"] = {"shear_prior": "lambda shear_m: 0.0 if shear_m < 0.1 else -np.inf"}
    original = deepcopy(info)
    assert prepare_amplitude_bias_cuts(info=info, declared={}) == {}
    assert info == original


def test_unrelated_prior_cannot_disappear_during_conversion():
    """Refuse an unknown prior beside a joint amplitude cut.

    Returns:
      Nothing; assertions check that an unsupported prior never vanishes.
    """
    # Unknown prior terms must remain enforced after splitting a lens bound.
    info = _input_with_joint_cut()
    info["prior"]["other_bound"] = "lambda x: 0.0 if x < 1 else -np.inf"
    original = deepcopy(info)
    with pytest.raises(ValueError, match="other_bound"):
        prepare_amplitude_bias_cuts(info=info, declared={})
    assert info == original


def test_mixed_joint_and_declared_cuts_are_rejected():
    """Refuse inputs that combine two representations of the same bound.

    Returns:
      Nothing; assertions check rejection before mutation.
    """
    # Two forms of the same hard bound could be applied twice or inconsistently.
    info = _input_with_joint_cut()
    info["prior"]["amplitude_cut_lens_B1_1"] = SPLIT_CUT
    original = deepcopy(info)
    declared = {
        "amplitude_cut_lens_B1_1": ("As_1e9", "lens_B1_1", 2.0, 1.0, 8.0),
    }
    with pytest.raises(ValueError):
        prepare_amplitude_bias_cuts(info=info, declared=declared)
    assert info == original


# ---------------------------------------------------------------------------
# fisher windows
# ---------------------------------------------------------------------------
# Test for the MPI sigma8-window checks of the Fisher contour draws.
#
# What the tested code does in the pipeline
# -----------------------------------------
# When the Fisher contour draws filter broad points through the sigma8
# window (the range of the matter fluctuation amplitude the emulators
# were trained on), each candidate point needs one CAMB-mode evaluation.
# _fisher_window_checks (shared_test_units/emulator.py) is a context
# manager that spreads those evaluations over the MPI ranks (the
# cooperating copies of the program): every rank builds one CAMB-mode
# model (the likelihood's use_emulator switched to 0 inside, and restored
# afterwards), rank zero hands in batches of points and receives one
# in-window decision per point, a point whose evaluation fails is kept
# (so the scoring run records the failure), and on exit every model is
# closed and rank zero writes a per-rank timing table
# (sigma8_times.tsv).
#
# Why this test exists, and how it works
# --------------------------------------
# The collective structure is the hard part: if one rank fails during
# setup, drawing, closing, or the final write while the others wait for
# the next batch, the run deadlocks. The test injects a failure at each
# of those four places (and runs the clean path) and checks that every
# rank ends with the same error text. In the clean case, each rank
# evaluated exactly its strided share, closed its model, and that the
# timing table counts all six evaluations. The toy model records every
# call, so the per-rank event list is exact. It runs serially under
# pytest and, for the real collective behavior, under
# mpirun -n 4 python -m mpi4py -m pytest.
#
# A failure points at _fisher_window_checks in emulator.py.






def _communicator():
    """Use the real MPI communicator only when pytest was launched under MPI.

    Keeping this import inside the function lets the ordinary single-process
    test run without mpi4py while preserving the multi-rank integration path.
    """
    # Import mpi4py only on a real multi-rank launch; serial tests need no MPI.
    if "OMPI_COMM_WORLD_SIZE" in os.environ or "PMI_SIZE" in os.environ:
        from mpi4py import MPI

        return MPI.COMM_WORLD
    return None


@pytest.mark.parametrize("fault", [None, "setup", "close", "draw", "write"])
def test_fisher_window_workers(tmp_path, fault):
    """Check the clean run and four injected failure points.

    The clean case checks the decisions for five draws (0.5 and 1.1
    outside the window, 0.6 and 1.0 inside, -1 a retained evaluation
    failure), a second short batch, the restored use_emulator value, the
    strided per-rank event lists and the timing table. Each fault case
    breaks one rank at one phase: model setup, model close, between
    batches on rank zero, or the final write, and every rank must end
    with the same error message instead of waiting forever.

    Arguments:
      tmp_path = pytest's private output folder for the timing table.
      fault    = None for the clean run, or the phase to break.
    """
    comm = _communicator()
    rank = 0 if comm is None else comm.Get_rank()
    size = 1 if comm is None else comm.Get_size()
    # The second rank owns worker faults when present; a serial run must
    # exercise the same failure paths on its only rank.
    worker = min(size - 1, 1)
    # SimpleNamespace supplies named fields like a tiny C struct. The
    # production routine needs only these fields, so no survey model starts.
    settings = SimpleNamespace(
        mpi_comm=comm,
        save_fisher_contours=True,
        use_emulator_switch=True,
        sigma8_window=(0.6, 1.0),
    )
    events = []

    class Model:
        """Return an analytic sigma8 or deliberately fail one evaluation."""
        parameterization = SimpleNamespace(derived_params=lambda: ["sigma8"])

        def logposterior(self, params_values, cached):
            """Return the supplied sigma8 as the derived value to check."""
            events.append(params_values["s8"])
            if params_values["s8"] == -1:
                raise ValueError("retain this failed evaluation")
            return SimpleNamespace(loglike=0., derived=[params_values["s8"]])

        def close(self):
            """Record that every opened model is closed, including on error."""
            events.append("closed")
            if "close" == fault and rank == worker:
                raise RuntimeError("injected close failure")

    def build(info):
        """Check that each temporary model uses CAMB mode 0, then open it."""
        assert 0 == info["likelihood"]["probe"]["use_emulator"]
        if "setup" == fault and rank == worker:
            raise RuntimeError("injected setup failure")
        events.append("opened")
        return Model()

    run = SimpleNamespace(
        rank=rank,
        output=tmp_path,
        info={"likelihood": {"probe": {"use_emulator": 2}}},
        likelihood_name="probe",
        get_model=build,
    )
    path = tmp_path / "sigma8_times.tsv"
    if "write" == fault and 0 == rank:
        path.mkdir()
    # The inclusive accepted window is [0.6, 1.0]. A value of -1 makes
    # model evaluation fail and must be retained for later investigation.
    values = [0.5, 1., 0.6, 1.1, -1.]
    problem = None
    try:
        with _fisher_window_checks(settings=settings, run=run, phase="broad") as check:
            if 0 == rank:
                decisions = check([{"s8": value} for value in values])
                if "draw" == fault:
                    raise RuntimeError("injected draw failure")
                last = check([{"s8": 0.85}])
    except (ValueError, RuntimeError) as error:
        problem = str(error)

    if comm is not None:
        # MPI allgather returns every rank's error text to every rank. Equal
        # lists show that no worker stayed blocked waiting for a peer.
        assert comm.allgather(problem) == [problem] * size
    if fault:
        message = "Cannot report" if "write" == fault else f"injected {fault} failure"
        assert message in problem
        return

    assert problem is None
    assert 2 == run.info["likelihood"]["probe"]["use_emulator"]
    # A strided slice gives rank r the r-th, (r+size)-th, ... inputs.
    assigned = values[rank::size]
    if 0 == rank:
        assigned.append(0.85)
        assert decisions == [False, True, True, False, True]
        assert last == [True]
        with path.open() as stream:
            records = list(csv.DictReader(stream, delimiter="\t"))
        assert [int(row["rank"]) for row in records] == list(range(size))
        assert 6 == sum(int(row["evaluations"]) for row in records)
    expected = ["opened", *assigned, "closed"] if assigned else []
    assert events == expected


# ---------------------------------------------------------------------------
# nonlimber joint
# ---------------------------------------------------------------------------
# Exercise the joint refinement's settings, points and scores without a model.
#
# The settings come from small read-back dictionaries, the boundary points
# from a fixed toy table and the scores from a three-block toy vector with a
# diagonal precision.






# A read-back of an MCMC setting: level 0, cap 225, radial boost 4.
MCMC = {
    "integration_accuracy": 0,
    "lmax_nonlimber": 225,
    "nonlimber_tolerance_gg": 0.001,
    "nonlimber_tolerance_gs": 0.0002,
    "nonlimber_accuracyboost": 4.0,
    "nonlimber_lowrank_gg": 0,
}


class FakeInterface:
    """A compiled interface that only reports three block sizes."""

    def sizes(self):
        """Return the block sizes 2, 3 and 1 (six entries)."""
        return [2, 3, 1]


class SettingsTest(unittest.TestCase):
    """The evaluated settings follow the read-back MCMC values."""

    def test_names_and_values(self):
        """The candidate is the read-back; the boosts are 1x and 2x the MCMC boost."""
        settings = resolve_settings(mcmc=MCMC)
        expected = ["b1_c225", "b1_c400", "b1_c500", "b1_c600", "b2_c400",
                    "b2_c600", "l7_b1_c225", "l7_b1_c400"]
        self.assertEqual(list(settings), expected)
        self.assertEqual(settings["b1_c225"], {"level": 0, "cap": 225, "gg_tol": 0.001,
                                               "gs_tol": 0.0002, "boost": 4.0})
        self.assertEqual(settings["b2_c600"]["boost"], 8.0)
        self.assertEqual(settings["l7_b1_c225"]["gg_tol"], 0.001)
        reference = settings[f"l{REFERENCE_LEVEL}_b1_c{REFERENCE_CAP}"]
        self.assertEqual(reference, {"level": REFERENCE_LEVEL, "cap": REFERENCE_CAP,
                                     "gg_tol": 0.0, "gs_tol": 0.0, "boost": 4.0})

    def test_roles_pairs_and_store(self):
        """Every role, detail pair and stored name is an evaluated setting."""
        settings = resolve_settings(mcmc=MCMC)
        names = setting_names(mcmc=MCMC)
        for name in names.values():
            self.assertIn(name, settings)
        for a, b in detail_pairs(mcmc=MCMC):
            self.assertIn(a, settings)
            self.assertIn(b, settings)
            self.assertEqual(settings[a]["level"], settings[b]["level"])
        self.assertEqual(stored_names(mcmc=MCMC), ("l7_b1_c225", "l7_b1_c400"))

    def test_cap_at_or_above_detail_caps_is_refused(self):
        """An MCMC cap that is not below every detail cap raises."""
        mcmc = dict(MCMC, lmax_nonlimber=DETAIL_CAPS[0])
        with self.assertRaises(ValueError):
            resolve_settings(mcmc=mcmc)

    def test_svd_cap_uses_its_own_selected_multipole(self):
        """The SVD path refines its own cap while FKEM retains its cap."""
        mcmc = dict(MCMC)
        mcmc["nonlimber_lowrank_gg"] = 1
        mcmc["nonlimber_lowrank_lmax"] = 180
        mcmc["adopt_limber_gg"] = 0
        mcmc["adopt_limber_gs"] = 1
        names = setting_names(mcmc=mcmc, refine_svd_cap=True)
        settings = resolve_settings(mcmc=mcmc, refine_svd_cap=True)
        self.assertEqual(names["candidate"], "b1_c180")
        self.assertEqual(settings["b1_c180"]["cap"], 180)
        self.assertEqual(settings["b1_c180"]["gs_cap"], 225)
        self.assertEqual(settings[names["reference"]]["cap"], REFERENCE_CAP)

    def test_other_projects_preserve_svd_cap(self):
        """The default ladder changes FKEM gs and leaves SVD gg at 4000."""
        mcmc = dict(MCMC)
        mcmc["nonlimber_lowrank_gg"] = 1
        mcmc["nonlimber_lowrank_lmax"] = 4000
        mcmc["adopt_limber_gg"] = 0
        mcmc["adopt_limber_gs"] = 0
        names = setting_names(mcmc=mcmc)
        settings = resolve_settings(mcmc=mcmc)
        self.assertEqual(names["candidate"], "b1_c225")
        self.assertEqual(names["reference"], "l7_b1_c400")
        self.assertNotIn("gg_cap", settings[names["candidate"]])

    def test_selected_cap_400_uses_adaptive_reference(self):
        """Y6's selected cap 400 receives a strictly higher reference."""
        mcmc = dict(MCMC)
        mcmc["lmax_nonlimber"] = 400
        mcmc["adopt_limber_gg"] = 0
        mcmc["adopt_limber_gs"] = 0
        names = setting_names(mcmc=mcmc, adaptive_caps=True)
        settings = resolve_settings(mcmc=mcmc, adaptive_caps=True)
        self.assertEqual(names["reference"], "l7_b1_c800")
        self.assertEqual(settings[names["reference"]]["cap"], 800)
        self.assertEqual(list(settings)[1:4], ["b1_c800", "b1_c900", "b1_c1000"])

    def test_svd_setter_receives_refined_cap(self):
        """Changing the SVD cap reaches its distinct native setter."""
        class Interface:
            """Record the three native setters used by this check."""

            def __init__(self):
                """Start with no setter calls."""
                self.calls = []

            def init_accuracy_boost(self, **values):
                """Record the integration level and probe multipliers."""
                self.calls.append(("accuracy", values))

            def init_nonlimber_accuracy_boost(self, **values):
                """Record the radial boost."""
                self.calls.append(("boost", values))

            def init_nonlimber_tolerance(self, **values):
                """Record both early exits."""
                self.calls.append(("tolerance", values))

            def init_lmax_nonlimber(self, **values):
                """Record the FKEM transition."""
                self.calls.append(("fkem", values))

            def init_lowrank_nonlimber_gg(self, **values):
                """Record the SVD transition and rank."""
                self.calls.append(("svd", values))

        interface = Interface()
        like = SimpleNamespace(
            accuracyboost=1.0,
            nonlimber_lowrank_gg=1,
            nonlimber_lowrank_rank=16,
        )
        setting = {
            "level": 7,
            "cap": 400,
            "gg_cap": 400,
            "gs_cap": 225,
            "gg_tol": 0.0,
            "gs_tol": 0.0,
            "boost": 2.0,
        }
        apply_joint_setting(ci=interface, like=like, setting=setting)
        self.assertEqual(interface.calls[-1], (
            "svd", {"flag": 1, "nrank": 16, "lmax": 400}
        ))

    def test_joint_bank_text_keeps_focused_and_broad_distinct(self):
        """The run receipt names both joint groups without calling them held rows."""
        inputs = {"archive": "points.json", "archive_sha256": "abc"}
        text, label = point_text(
            inputs=inputs,
            groups=["focused", "broad", "targeted"],
        )
        self.assertIn("1 focused and 1 broad", text)
        self.assertEqual(label, "1 focused + 1 broad")


class BoundaryTest(unittest.TestCase):
    """The default boundary rule picks and moves the drawn points."""

    def test_largest_drawn_omegam(self):
        """Held points are skipped, ties keep the earlier row, the edge is the prior's."""
        info = {"params": {"omegam": {"prior": {"min": 0.2, "max": 0.475}}}}
        points = [
            {"omegam": 0.40, "ns": 0.96},
            {"omegam": 0.45, "ns": 0.95},
            {"omegam": 0.46, "ns": 0.97},
            {"omegam": 0.44, "ns": 0.98},
            {"omegam": 0.45, "ns": 0.99},
        ]
        held = np.array([False, False, True, False, False])
        boundary = edge_points(info=info, points=points, held=held)
        self.assertEqual([point["omegam"] for point in boundary], [0.473, 0.474, 0.475])
        # 0-based rows 1 and 4 (both 0.45, the earlier first), then row 3 (0.44)
        self.assertEqual([point["ns"] for point in boundary], [0.95, 0.99, 1.0399])
        self.assertEqual(points[1]["omegam"], 0.45)


class ScoreTest(unittest.TestCase):
    """The split scores add up and the block check names a stray block."""

    def setUp(self):
        """Build the masks of a three-block toy vector (ss 2, gs 3, gg 1)."""
        study = JointRefinement(project="toy", probe="3x2pt", space="real",
                                sizes_getter="sizes", blocks=("ss", "gs", "gg"),
                                split=("gs", "gg"), projection={})
        self.masks = block_masks(ci=FakeInterface(), study=study, n_data=6)
        self.precision = np.diag([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        self.precision[2, 5] = self.precision[5, 2] = 0.5

    def test_split_adds_up(self):
        """With the ss entries unchanged, full = gs + gg + cross."""
        difference = np.array([0.0, 0.0, 0.1, -0.2, 0.3, 0.4])
        split = {"gs": self.masks["gs"], "gg": self.masks["gg"]}
        score = split_score(difference=difference, precision=self.precision,
                            masks=split)
        self.assertAlmostEqual(score["full"],
                               score["gs"] + score["gg"] + score["cross"], places=14)
        self.assertAlmostEqual(score["cross"], 2.0 * 0.1 * 0.5 * 0.4, places=14)

    def test_stray_block_raises(self):
        """A detail pair that changes ss is refused; gs and gg are reported."""
        a = np.zeros(6)
        b = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        results = {0: ({"x": a, "y": b}, {})}
        changed = check_unsplit_blocks(results=results, pairs=(("x", "y"),),
                                       masks=self.masks, split=("gs", "gg"))
        self.assertEqual(changed, ["gg"])
        b[0] = 1.0
        with self.assertRaises(AssertionError):
            check_unsplit_blocks(results=results, pairs=(("x", "y"),),
                                 masks=self.masks, split=("gs", "gg"))
        self.assertEqual(changed_blocks(results=results, pairs=(("x", "y"),),
                                        masks=self.masks), ["ss", "gg"])

    def test_wrong_sizes_raise(self):
        """Block sizes that do not add up to the vector length raise."""
        study = JointRefinement(project="toy", probe="3x2pt", space="real",
                                sizes_getter="sizes", blocks=("ss", "gs", "gg"),
                                split=("gs", "gg"), projection={})
        with self.assertRaises(AssertionError):
            block_masks(ci=FakeInterface(), study=study, n_data=7)


# ---------------------------------------------------------------------------
# joint inputs
# ---------------------------------------------------------------------------
# Check the joint refinement's saved-input identity and publication guard.
#
# Small resolved configurations stand in for the ordinary N-models example.
# The records contain a real temporary NumPy archive and summary text, so
# these checks run without Cobaya, CAMB or a compiled likelihood.






def _experiment(tmp_path):
    """Return independent resolved inputs, points and projection settings.

    The values represent an ordinary 3x2pt CAMB example after Stage 2 has
    selected its native cap, local multipliers and redshift grid.

    Arguments:
      tmp_path = pytest's private directory for the synthetic Cocoa root.

    Returns:
      study, inputs, points, groups, cocoa_root for joint_inputs.
    """
    # The fixed 225 cap and local grids stand in for final MCMC selections.
    cocoa_root = tmp_path / "Cocoa"
    native = {
        "integration_accuracy": 0,
        "accuracyboost": 1.0,
        "lmax_nonlimber": 225,
        "nonlimber_tolerance_gg": 0.001,
        "nonlimber_tolerance_gs": 0.0002,
        "nonlimber_accuracyboost": 4.0,
        "nonlimber_lowrank_gg": 0,
        "adopt_limber_gg": 0,
        "adopt_limber_gs": 0,
        "internal_accuracyboost": 1.0,
        "pk_z_refinement": 2,
        "integration_accuracy_gs": 1,
        "nonlimber_zmax": 1.5,
        "data_file": str(cocoa_root / "projects/toy/data/vector.txt"),
    }
    camb = {
        "halofit_version": "mead2020",
        "nnu": 3.046,
        "standard_neutrino_neff": 3.046,
        "AccuracyBoost": 1.2,
        "k_per_logint": 20,
        "kmax": 10.0,
    }
    inputs = {
        "example": "evaluate2",
        "likelihood": "toy.combo_3x2pt",
        "info": {
            "likelihood": {"toy.combo_3x2pt": native},
            "theory": {"camb": {"extra_args": camb, "stop_at_error": True}},
            "params": {"omegam": {"prior": {"min": 0.2, "max": 0.475}}},
            "prior": {"amplitude_box": "As_1e9 < 3.0"},
        },
    }
    study = JointRefinement(
        project="toy",
        probe="3x2pt",
        space="real",
        sizes_getter="sizes",
        blocks=("ss", "gs", "gg"),
        split=("gs", "gg"),
        projection={
            "nonlimber_lowrank_gg": 0,
            "adopt_limber_gg": 0,
            "adopt_limber_gs": 0,
        },
    )
    points = [
        {"omegam": 0.30, "As_1e9": 2.1},
        {"omegam": 0.42, "As_1e9": 1.9},
        {"omegam": 0.474, "As_1e9": 2.0},
    ]
    groups = ["drawn", "held", "targeted"]
    return study, inputs, points, groups, cocoa_root


def _identity(study, inputs, points, groups, cocoa_root):
    """Compute the guard identity from one synthetic numerical experiment.

    Arguments:
      study      = projection declaration.
      inputs     = resolved Cobaya-like dictionary.
      points     = ordered sampled coordinates.
      groups     = one category per point.
      cocoa_root = root replaced with the portable path marker.

    Returns:
      the joint_inputs dictionary.
    """
    # Each digest binds one part of the numerical experiment to the record.
    return joint_inputs(
        study=study,
        inputs=inputs,
        points=points,
        groups=groups,
        cocoa_root=cocoa_root,
    )


def _record(tmp_path, expected, camb, groups=("drawn", "held", "targeted")):
    """Write a minimal valid triple of joint records under tmp_path.

    Arguments:
      tmp_path = record directory.
      expected = identity of the resolved inputs.
      camb     = checked CAMB options of the ordinary example.

    Returns:
      JSON path and mutable record dictionary, for corruption cases.
    """
    # The guard needs matching metadata, array, and summary files to publish.
    base = tmp_path / RECORD_NAME
    archive = base.with_suffix(".npz")
    np.savez(archive, row1_candidate=np.array([1.0, 2.0]))
    table = base.with_suffix(".txt")
    table.write_text("# synthetic joint scores\n", encoding="utf-8")
    controls = expected["controls"]
    evaluated = resolve_settings(mcmc=controls)
    names = setting_names(mcmc=controls)
    scores = []
    for index, group in enumerate(groups, start=1):
        scores.append({
            "row": index,
            "group": group,
            "scores": {label: 0.01 for label, _, _ in JOINT_ROWS},
        })
    record = {
        "joint_quadrature_and_cap": {"scores": scores},
        "sources": {
            "joint_inputs": expected,
            "table_sha256": sha256_of_file(table),
        },
        "settings": {
            "likelihood_read_back": controls,
            "candidate": evaluated[names["candidate"]],
            "reference": evaluated[names["reference"]],
            "evaluated": evaluated,
            "camb": dict(camb, **{"N_eff applied": camb["nnu"]}),
        },
        "score_vectors": {"sha256": sha256_of_file(archive)},
    }
    json_path = base.with_suffix(".json")
    json_path.write_text(json.dumps(record), encoding="utf-8")
    return json_path, record


def test_y6_record_focused_gate_rejects_failed_or_negative_scores(tmp_path):
    """A saved focused failure cannot pass Y6's publication check."""
    study, inputs, points, groups, cocoa_root = _experiment(tmp_path)
    groups = ["broad", "focused", "targeted"]
    expected = _identity(study, inputs, points, groups, cocoa_root)
    camb = inputs["info"]["theory"]["camb"]["extra_args"]
    path, record = _record(tmp_path, expected, camb, groups=groups)
    policy = SimpleNamespace(focused_gate=True)
    check_record(output_dir=tmp_path, expected=expected, camb=camb, study=policy)
    for score, message in (
        (0.2, "focused joint score"),
        (-0.01, "negative joint"),
        (np.nan, "nonfinite joint"),
    ):
        record["joint_quadrature_and_cap"]["scores"][1]["scores"]["joint"] = score
        path.write_text(json.dumps(record), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            check_record(
                output_dir=tmp_path,
                expected=expected,
                camb=camb,
                study=policy,
            )


def test_y6_camb_controls_require_angular_and_match_actual_transfer(tmp_path):
    """The selected CAMB accuracy and effective k range are checked live."""
    study, inputs, unused_points, unused_groups, unused_root = _experiment(tmp_path)
    info = inputs["info"]
    extra = info["theory"]["camb"]["extra_args"]
    with pytest.raises(ValueError, match="lAccuracyBoost"):
        check_camb_physics(
            u=None,
            info=info,
            configuration="synthetic",
            verify_angular=True,
        )
    extra["lAccuracyBoost"] = 1.0
    requested = check_camb_physics(
        u=None,
        info=info,
        configuration="synthetic",
        verify_angular=True,
    )
    effective_kmax = max(5 * requested["AccuracyBoost"], requested["kmax"], 5.0)
    params = SimpleNamespace(
        N_eff=requested["nnu"],
        NonLinearModel=SimpleNamespace(
            halofit_version=requested["halofit_version"],
        ),
        Accuracy=SimpleNamespace(
            AccuracyBoost=requested["AccuracyBoost"],
            lAccuracyBoost=requested["lAccuracyBoost"],
        ),
        Transfer=SimpleNamespace(
            k_per_logint=requested["k_per_logint"],
            kmax=effective_kmax,
        ),
    )

    class Transfers:
        """Expose one synthetic CAMB transfer parameter object."""

        def get_CAMB_transfers(self):
            """Return the same pair that Cobaya's CAMB theory supplies."""
            return None, SimpleNamespace(Params=params)

    model = SimpleNamespace(theory={"camb.transfers": Transfers()})
    like = SimpleNamespace(kmax_boltzmann=5.0, accuracyboost=1.0)
    applied = check_camb_applied(model=model, like=like, requested=requested)
    assert applied["effective kmax applied"] == effective_kmax
    for owner, name, bad in (
        (params.Accuracy, "AccuracyBoost", 2.0),
        (params.Accuracy, "lAccuracyBoost", 2.0),
        (params.Transfer, "k_per_logint", 21),
        (params.Transfer, "kmax", effective_kmax + 1),
    ):
        original = getattr(owner, name)
        setattr(owner, name, bad)
        with pytest.raises(ValueError, match="differs from selected"):
            check_camb_applied(model=model, like=like, requested=requested)
        setattr(owner, name, original)


def test_case_specific_camb_physics_overrides_legacy_standard(tmp_path):
    """The observed Y6 case keeps its declared feedback and neutrino model."""
    unused_study, inputs, unused_points, unused_groups, unused_root = _experiment(
        tmp_path
    )
    info = inputs["info"]
    extra = info["theory"]["camb"]["extra_args"]
    requested = {
        "halofit_version": "mead2020_feedback",
        "HMCode_logT_AGN": 7.7,
        "nnu": 3.044,
        "standard_neutrino_neff": 3.044,
        "num_massive_neutrinos": 3,
        "num_nu_massless": 0,
    }
    extra.update(requested)
    extra["lAccuracyBoost"] = 1.0
    checked = check_camb_physics(
        u=None,
        info=info,
        configuration="synthetic Y6",
        verify_angular=True,
        required_physics=requested,
    )
    assert checked["HMCode_logT_AGN"] == 7.7
    assert checked["lAccuracyBoost"] == 1.0
    extra["nnu"] = 3.046
    with pytest.raises(ValueError, match="CAMB nnu"):
        check_camb_physics(
            u=None,
            info=info,
            configuration="synthetic Y6",
            verify_angular=True,
            required_physics=requested,
        )


def test_y6_record_requires_applied_camb_readbacks(tmp_path):
    """A stored Y6 result must retain the actual angular and transfer settings."""
    study, inputs, points, groups, cocoa_root = _experiment(tmp_path)
    native = inputs["info"]["likelihood"][inputs["likelihood"]]
    native["kmax_boltzmann"] = 5.0
    camb = inputs["info"]["theory"]["camb"]["extra_args"]
    camb["lAccuracyBoost"] = 1.0
    expected = _identity(study, inputs, points, groups, cocoa_root)
    path, record = _record(tmp_path, expected, camb)
    applied = record["settings"]["camb"]
    applied.update({
        "AccuracyBoost applied": camb["AccuracyBoost"],
        "lAccuracyBoost applied": camb["lAccuracyBoost"],
        "k_per_logint applied": camb["k_per_logint"],
        "effective kmax applied": 10.0,
        "halofit_version applied": camb["halofit_version"],
    })
    path.write_text(json.dumps(record), encoding="utf-8")
    policy = SimpleNamespace(verify_camb_controls=True)
    check_record(output_dir=tmp_path, expected=expected, camb=camb, study=policy)
    applied["lAccuracyBoost applied"] = 2.0
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="lAccuracyBoost applied"):
        check_record(output_dir=tmp_path, expected=expected, camb=camb, study=policy)


def test_joint_identity_tracks_final_numerical_inputs(tmp_path):
    """Reject a saved joint comparison after any input that defines it changes.

    The identity records the final non-Limber controls, CAMB settings,
    physical prior, and exact point order. Keeping their fingerprints
    separate lets a refusal identify which part no longer matches.

    Arguments:
      tmp_path = pytest's private directory for the synthetic record.
    """
    study, inputs, points, groups, cocoa_root = _experiment(tmp_path)
    baseline = _identity(study, inputs, points, groups, cocoa_root)
    camb = inputs["info"]["theory"]["camb"]["extra_args"]
    _record(tmp_path, baseline, camb)
    # The ordinary survey selection includes the real non-Limber cap of
    # 225 and the selected redshift and shear-integration refinements.
    assert baseline["controls"]["lmax_nonlimber"] == 225
    assert baseline["controls"]["pk_z_refinement"] == 2
    assert baseline["controls"]["integration_accuracy_gs"] == 1

    changes = (
        ("lmax_nonlimber", 150, "controls"),
        ("nonlimber_accuracyboost", 5.0, "controls"),
        ("internal_accuracyboost", 1.5, "controls"),
        ("pk_z_refinement", 3, "controls"),
        ("integration_accuracy_gs", 2, "controls"),
        ("nonlimber_zmax", 1.8, "controls"),
    )
    # Change one projection control at a time. Each must change both the
    # readable controls and the likelihood fingerprint used for reuse.
    for key, value, changed_field in changes:
        changed_inputs = deepcopy(inputs)
        changed_inputs["info"]["likelihood"]["toy.combo_3x2pt"][key] = value
        changed = _identity(study, changed_inputs, points, groups, cocoa_root)
        assert changed[changed_field] != baseline[changed_field], key
        assert changed["likelihood_sha256"] != baseline["likelihood_sha256"], key
        with pytest.raises(ValueError, match="joint inputs changed"):
            check_record(output_dir=tmp_path, expected=changed, camb=camb)

    # CAMB accuracy affects the theory prediction even if the likelihood
    # projection controls remain identical.
    changed_inputs = deepcopy(inputs)
    changed_inputs["info"]["theory"]["camb"]["extra_args"]["AccuracyBoost"] = 1.5
    changed = _identity(study, changed_inputs, points, groups, cocoa_root)
    assert changed["camb_sha256"] != baseline["camb_sha256"]
    with pytest.raises(ValueError, match="camb_sha256"):
        check_record(output_dir=tmp_path, expected=changed, camb=camb)

    # Changing the sampled cosmology's prior changes the physical problem,
    # even when the numerical solver settings have not changed.
    changed_inputs = deepcopy(inputs)
    changed_inputs["info"]["params"]["omegam"]["prior"]["max"] = 0.47
    changed = _identity(study, changed_inputs, points, groups, cocoa_root)
    assert changed["physics_sha256"] != baseline["physics_sha256"]
    with pytest.raises(ValueError, match="physics_sha256"):
        check_record(output_dir=tmp_path, expected=changed, camb=camb)

    # A list slice with [::-1] reverses the point order. Identical members
    # in a different order must not be matched to old score rows.
    reordered = _identity(study, inputs, points[::-1], groups[::-1], cocoa_root)
    assert reordered["points_sha256"] != baseline["points_sha256"]
    assert reordered["groups_sha256"] != baseline["groups_sha256"]
    with pytest.raises(ValueError, match="points_sha256"):
        check_record(output_dir=tmp_path, expected=reordered, camb=camb)

    # [:-1] removes the final point and group, so a partial run cannot
    # masquerade as the full stored comparison.
    shortened = _identity(study, inputs, points[:-1], groups[:-1], cocoa_root)
    assert shortened["points_sha256"] != baseline["points_sha256"]
    assert shortened["groups_sha256"] != baseline["groups_sha256"]
    with pytest.raises(ValueError, match="points_sha256"):
        check_record(output_dir=tmp_path, expected=shortened, camb=camb)


def test_joint_identity_refuses_different_projection(tmp_path):
    """A changed projection switch cannot label an ordinary joint record."""
    # A Limber switch changes the operator even at identical parameter points.
    study, inputs, points, groups, cocoa_root = _experiment(tmp_path)
    inputs["info"]["likelihood"]["toy.combo_3x2pt"]["adopt_limber_gs"] = 1
    with pytest.raises(ValueError, match="adopt_limber_gs"):
        _identity(study, inputs, points, groups, cocoa_root)


def test_record_accepts_unchanged_inputs_and_refuses_stale_counts(tmp_path):
    """A complete record passes; a different point or group count fails."""
    # Record row counts must still match the current point and group lists.
    study, inputs, points, groups, cocoa_root = _experiment(tmp_path)
    expected = _identity(study, inputs, points, groups, cocoa_root)
    camb = inputs["info"]["theory"]["camb"]["extra_args"]
    _record(tmp_path, expected, camb)
    check_record(output_dir=tmp_path, expected=expected, camb=camb)

    shorter = _identity(study, inputs, points[:-1], groups[:-1], cocoa_root)
    with pytest.raises(ValueError, match="points_sha256"):
        check_record(output_dir=tmp_path, expected=shorter, camb=camb)
    other_groups = _identity(study, inputs, points, groups[:-1], cocoa_root)
    with pytest.raises(ValueError, match="groups_sha256"):
        check_record(output_dir=tmp_path, expected=other_groups, camb=camb)


@pytest.mark.parametrize(
    ("part", "key", "value", "message"),
    (
        ("settings", "likelihood_read_back", {}, "likelihood readback"),
        ("settings", "candidate", {}, "candidate or refinement"),
        ("joint_quadrature_and_cap", "scores", [], "point groups"),
        ("settings", "evaluated", {}, "candidate or refinement"),
        ("settings", "camb", {}, "CAMB setting"),
        ("score_vectors", "sha256", "0" * 64, "score vectors changed"),
        ("sources", "table_sha256", "0" * 64, "summary table changed"),
    ),
)
def test_record_refuses_changed_readbacks_and_digests(
    tmp_path, part, key, value, message
):
    """Reject records whose reported settings or file fingerprints changed.

    A readback is the setting the calculation reports it actually used.
    A file digest fingerprints the exact input bytes, even if its name stays the same.
    """
    # Resolved settings and actual file bytes both participate in reuse checks.
    study, inputs, points, groups, cocoa_root = _experiment(tmp_path)
    expected = _identity(study, inputs, points, groups, cocoa_root)
    camb = inputs["info"]["theory"]["camb"]["extra_args"]
    path, record = _record(tmp_path, expected, camb)
    record[part][key] = value
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        check_record(output_dir=tmp_path, expected=expected, camb=camb)


def test_record_refuses_legacy_missing_and_corrupt_files(tmp_path):
    """Legacy identity, missing outputs and damaged payloads cannot publish."""
    # An old identity format cannot certify a missing or truncated archive.
    study, inputs, points, groups, cocoa_root = _experiment(tmp_path)
    expected = _identity(study, inputs, points, groups, cocoa_root)
    camb = inputs["info"]["theory"]["camb"]["extra_args"]
    path, record = _record(tmp_path, expected, camb)
    record["sources"].pop("joint_inputs")
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="predates final-setting verification"):
        check_record(output_dir=tmp_path, expected=expected, camb=camb)

    path, record = _record(tmp_path, expected, camb)
    path.with_suffix(".npz").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="score vectors changed"):
        check_record(output_dir=tmp_path, expected=expected, camb=camb)

    _record(tmp_path, expected, camb)
    path.with_suffix(".txt").unlink()
    with pytest.raises(FileNotFoundError):
        check_record(output_dir=tmp_path, expected=expected, camb=camb)

    _record(tmp_path, expected, camb)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        check_record(output_dir=tmp_path, expected=expected, camb=camb)

    _record(tmp_path, expected, camb)
    path.write_text("{truncated", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        check_record(output_dir=tmp_path, expected=expected, camb=camb)


def _publisher_project(tmp_path):
    """Create a tiny driver that verifies the guard's subprocess arguments.

    Arguments:
      tmp_path = pytest's private directory.

    Returns:
      project and run paths.
    """
    # The child driver checks the exact environment passed by publication.
    project = tmp_path / "Cocoa/projects/toy"
    driver = project / "tests/data_vector/nonlimber_joint_refinement.py"
    driver.parent.mkdir(parents=True)
    driver.write_text(
        """import os
from pathlib import Path
import sys

run = Path(os.environ['COCOA_TEST_RUN'])
assert os.environ['COCOA_TEST_YAMLS'] == str(run / 'yamls')
assert os.environ['COBAYA_NOMPI'] == '1'
assert sys.argv[1:] == [
    '--check-record', '--output-dir', str(run / 'tests/data_vector/figures')
]
if (run / 'stale').exists():
    raise SystemExit('joint inputs changed')
""",
        encoding="utf-8",
    )
    run = tmp_path / "run"
    run.mkdir()
    return project, run


def test_publish_guard_checks_progress_and_subprocess_failure(tmp_path):
    """Publication requires completion and a successful fresh input check."""
    # A progress marker alone cannot certify that the fresh input check passed.
    project, run = _publisher_project(tmp_path)
    with pytest.raises(ValueError, match="did not finish"):
        require_current_record(project=project, run=run)

    progress = run / "progress.txt"
    progress.write_text("nonlimber_joint 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="did not finish"):
        require_current_record(project=project, run=run)

    progress.write_text("nonlimber_joint 1\n", encoding="utf-8")
    require_current_record(project=project, run=run)

    (run / "stale").touch()
    with pytest.raises(ValueError, match="Cannot publish: joint inputs changed"):
        require_current_record(project=project, run=run)


def test_nonlimber_scan_rejects_publishing_recompute_options():
    """Publishing must refuse the scan-only reference rewrite flag."""
    # Publication must read a completed result, not rewrite a reference scan.
    driver = object.__new__(RealSettingsScan)
    for mode in ("--install-record", "--apply-selection"):
        with pytest.raises(SystemExit) as error:
            driver.main(argv=[mode, "unused.txt", "--recompute-references"])
        assert 2 == error.value.code


def test_nonlimber_real_record_creates_parent_and_one_point_error(tmp_path):
    """A custom record path works for one point without a sample variance."""
    # With one point, sample variance is undefined and needs a finite fallback.
    driver = object.__new__(RealSettingsScan)
    driver.TESTS_DIR = str(tmp_path / "tests")
    driver.DELTA_CHI2_LIMIT = 0.2
    record = tmp_path / "new" / "folder" / "result.txt"
    driver.write_record(
        header=["one-point check"],
        settings=[{"cap": 800, "gg_tol": 0.0, "gs_tol": 0.0}],
        in_use=None,
        deltas=np.array([[0.0]]),
        seconds=np.array([[0.01]]),
        held=np.array([False]),
        selection={"chosen": 0, "passing": [0], "eligible": [0],
                   "chosen_note": "selected"},
        reference_index=0,
        footer=[],
        record=str(record),
    )
    assert record.is_file()
    assert "10.0 +- 0.0" in record.read_text(encoding="utf-8")


def test_nonlimber_selection_validation_and_reference_presence():
    """Repeated switches, unknown banks and missing references fail early."""
    # A missing reference level would leave a convergence comparison unanchored.
    limber = object.__new__(LimberScan)
    duplicate = "adopt_limber_gs 0, adopt_limber_gs 1"
    with pytest.raises(ValueError, match="unique"):
        limber.parse_selection(duplicate)

    settings = [{"cap": 225, "gg_tol": 0.001, "gs_tol": 0.001}]
    with pytest.raises(ValueError, match="sample bank"):
        eligible_positions(
            settings=settings,
            example=settings[0],
            bank="typo",
        )
    with pytest.raises(ValueError, match="absent from the scan settings"):
        build_settings_joint(
            space="real",
            REFERENCE_PAIR=(0.0, 0.0),
            TOLERANCE_PAIRS=((0.001, 0.001),),
            LMAX_NONLIMBER_CAPS=(225,),
            REFERENCE_CAP=800,
        )


def test_nonlimber_joint_counts_points_at_limit():
    """A point exactly at the strict accuracy limit counts as failing."""
    # The acceptance rule is strict: equality to the limit still fails.
    largest, median, above, count = group_statistics_joint(
        deltas=np.array([0.1, 0.2]),
        selected=np.array([True, True]),
        DELTA_CHI2_LIMIT=0.2,
    )
    assert largest == 0.2
    assert median == pytest.approx(0.15)
    assert (above, count) == (1, 2)


def test_reference_convergence_uses_supplied_project_name():
    """The project wrapper's label reaches the reference record header."""
    # The record label identifies which survey supplied the compared levels.
    driver = ReferenceConvergence(
        scan=object(),
        project_name="survey_label",
        source_file="unused.py",
        module_doc="unused",
    )
    assert "survey_label" == driver.project_name()


def test_boost_scan_restores_production_after_failed_vector():
    """Restore the ordinary non-Limber boost after a failed trial vector.

    The compiled interface stores its current boost. If a scan's candidate
    vector is non-finite, a later ordinary prediction must not inherit that
    candidate's setting.
    """
    class Interface:
        """Record the current boost and return a finite or invalid vector."""

        boost = 1.0

        def init_nonlimber_accuracy_boost(self, *, nonlimber_boost):
            """Select the boost read by the vector function."""
            self.boost = nonlimber_boost

        def set_omp_threads(self, *, n):
            """Accept the scan's requested worker count."""
            if 1 != n:
                raise ValueError(f"test requested {n} threads; use one thread")

        def read_vector(self):
            """Return a non-finite candidate at boost 2."""
            if 2.0 == self.boost:
                return np.array([np.nan])
            return np.array([self.boost])

    class Scan:
        """Supply the no-op evaluation used by this state test."""

        def evaluate_point(self, *, model, point):
            """Preserve the interface state for the candidate scan."""
            return None

    interface = Interface()
    driver = BoostScan(
        scan=Scan(),
        project_name="toy",
        source_file="unused.py",
        module_doc="unused",
    )
    with pytest.raises(AssertionError, match="non-finite vector"):
        # Boost 2 returns NaN; the scan must refuse it and still execute its
        # cleanup path that restores production boost 1.
        driver.scan_point(
            model=None,
            ci=interface,
            read_vector=interface.read_vector,
            point={},
            boosts=[2.0],
            production=1.0,
            rotation=0,
            threads=1,
            first=False,
            stored={2.0: None},
        )
    assert 1.0 == interface.boost


# ---------------------------------------------------------------------------
# joint sequence
# ---------------------------------------------------------------------------
# Run the survey's actual Stage 2 control flow in a temporary folder.
# Substitute a recorder for run_step so no model, compiler or MPI job starts.
COCOA = Path(__file__).resolve().parents[5]
STAGE_TWO = r"""
PROJECT_DIR=$1
CORE_DIR=$2
TESTS_DIR=$PROJECT_DIR/tests
DATA_VECTOR_DIR=$TESTS_DIR/data_vector
RUN_DIR=$PWD
RUN_DATA_VECTOR_DIR=$PWD
RUN_FIGURES_DIR=$PWD
PROGRESS=$PWD/progress.txt
WORKING_LOG=$PWD/working.log
YAMLS=$PWD/yamls
RANKS=2
THREADS=3
SURVEY_THREADS=3
STOP_STAGE=2
WITH_FISHER=1
PYTHON=check_record
begin_stage() { stage=$1; [ "$stage" = 2 ]; }
step_done() { [ "$1" = nonlimber_joint ]; }
step_environment() { :; }
check_record() {
  # Simulate an out-of-date record. The runner must invalidate it
  # before dispatch.
  printf '%s\n' "$@" > "$PWD/verification"
  return 1
}
run_step() {
  printf '%s %s\n' "$stage" "$1" >> "$PWD/steps"
  if [ "$1" = nonlimber_joint ]; then
    [ "$STEP_THREADS" = "$THREADS" ] || exit 2
    [ "$2" = "$RANKS" ] || exit 3
    [ "$(cat "$PROGRESS")" = 'nonlimber_joint 0' ] || exit 4
    printf '%s\n' "$@" > "$PWD/dispatch"
  fi
}
source "$DATA_VECTOR_DIR/run_numerical_accuracy.sh"
"""


def test_joint_follows_final_mcmc_selections(
    pytestconfig,  # survey selection made by the calling runner
    tmp_path,  # each script receives its own working directory
):
    """Check the expanded step order and force the invalid-record branch.

    Reading the recorded calls includes both iterations of each grid loop
    and ignores edits to shell comments, indentation and stage titles.
    """
    selected = launch_projects(root=COCOA, pytestconfig=pytestconfig)
    checked = 0
    for project in selected:
        script = project / "tests/data_vector/nonlimber_joint_refinement.py"
        if not script.is_file():
            continue
        run = tmp_path / project.name
        (run / "logs").mkdir(parents=True)
        core = Path(__file__).resolve().parents[2]
        run_worker(
            args=["bash", "-c", STAGE_TWO, "stage-two", str(project), str(core)],
            cwd=run,
            check=True,
        )
        # The record check and the MPI calculation must use the same driver.
        verify = (run / "verification").read_text().splitlines()
        dispatch = (run / "dispatch").read_text().splitlines()
        assert verify[:3] == [str(core / "shared_test_units/worker_process.py"),
                              str(script), "--check-record"]
        assert dispatch[2:4] == [str(script), "--mpi"]

        steps = (run / "steps").read_text().splitlines()
        assert steps[-1] == "2 nonlimber_joint", project.name
        assert steps.count("2 nonlimber_joint") == 1, project.name
        if "2 nonlimber_boost_default" in steps:
            required = ["2 nonlimber_default", "2 integration_default_shear",
                        "2 integration_default_3x2pt", "2 nonlimber_boost_default"]
            for effect in ("pk_z", "pk_k", "lensing_efficiency", "fastpt"):
                for probe in ("shear", "3x2pt"):
                    required.append(f"2 grid_default_{effect}_{probe}")
            required.extend(["2 grid_install", "2 grid_plot"])
        elif "des_y6" == project.name:
            required = []
            for case in (
                "shear_tatt",
                "shear_nla",
                "3x2pt_tatt",
                "3x2pt_nla",
                "2x2pt_tatt",
                "3x2pt_tatt_pm",
                "2x2pt_nla",
                "4x2pt_N",
                "y6_shear",
                "y6_3x2pt",
                "y6_2x2pt",
                "y6_4x2pt_N",
                "sim_3x2pt",
                "sim_4x2pt_N",
                "sim_6x2pt_N",
            ):
                required.append(f"2 accuracy_{case}")
            required.append("2 apply_ordinary")
        else:
            required = ["2 accuracy_shear", "2 accuracy_3x2pt", "2 apply_ordinary"]

        # Keep repeats in the list. A second apply would make the order fail.
        actual = [step for step in steps if step in required]
        assert actual == required, project.name
        checked += 1
    if not checked:
        pytest.skip("No participating survey is selected or installed")


# ---------------------------------------------------------------------------
# bias mpi
# ---------------------------------------------------------------------------
# Tests for the MPI placement of the non-Limber bias study.
#
# What the tested code does in the pipeline
# -----------------------------------------
# BiasStudy (shared_test_units/nonlimber_bias.py) measures how the galaxy
# bias parameters respond to the choice of non-Limber engine. Its stages
# run whole jobs (one model build plus its predictions per job) and
# write archives: step_stage computes the quadratic stencils around the
# bias center (quadratic_stencils.npz), and radial_stage compares the
# FKEM and low-rank SVD engines along radial directions
# (radial_comparison.npz). Under MPI (several cooperating copies of the
# program, the ranks), each job goes to one rank and rank zero gathers
# and writes the archives.
#
# Why these tests exist, and how they work
# ----------------------------------------
# The distributed run must be indistinguishable from the serial one: the
# same ordered arrays and byte-identical JSON reports, with surplus ranks
# building no model, and a worker failure must reach rank zero as an
# error naming the rank instead of a silently incomplete archive. The
# tests subclass BiasStudy with an analytic two-bin prediction (a
# polynomial in the bias values, offset by engine mode and boost, so
# every number is checkable), a context-manager model stand-in, and a
# stand-in communicator whose ranks run sequentially in one process. No
# CosmoLike model is built.
#
# A failure points at the stage methods or the gather logic of
# nonlimber_bias.py; the serial-versus-distributed comparison shows what
# diverged.





class _Model:
    """A stand-in for the built survey model used inside one job.

    The real stage builds a model as a context manager and reads its
    projection mode and radial boost; this stand-in only stores those
    two controls and enters and leaves its context without native state,
    never suppressing an exception.
    """

    def __init__(self, mode, boost):
        """Store the controls used by the synthetic prediction."""
        self.mode = mode
        self.boost = boost

    def __enter__(self):
        """Enter the model context without native state."""
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """Leave the model context without suppressing a failure."""
        return False


class _Study(BiasStudy):
    """BiasStudy with the model replaced by an analytic two-bin prediction.

    Only the expensive pieces are overridden: configuration supplies a
    valid sampled-prior description, model_at_center builds the _Model
    stand-in, and prediction returns [sum(b_i), sum(b_i^2)] plus an
    engine-dependent offset, a polynomial whose exact values make any
    misplaced point visible. The stage methods, job placement and
    archive writing under test run unchanged from the parent class. The
    builds and calls lists record what each rank actually did, and
    fail_on_call injects a worker failure at a chosen prediction.
    """

    def __init__(self, fail_on_call=None):
        """Create five bias coordinates and record model builds and predictions."""
        super().__init__(
            likelihood="L",
            linear_names=(),
            bias_names=tuple(f"b{i}" for i in range(5)),
            dimension=5,
            amplitude=1.,
            cap=250,
            radial=1,
            fisher_integration=1,
            sizes_getter="",
        )
        object.__setattr__(self, "builds", [])
        object.__setattr__(self, "calls", [])
        object.__setattr__(self, "fail_on_call", fail_on_call)

    def configuration(self, u, mode):
        """Supply valid sampled priors for the real Fisher description check."""
        center = {name: float(index + 1) for index, name in enumerate(self.bias_names)}
        info = {
            "params": {name: {"prior": {"min": -3, "max": 7}} for name in self.bias_names},
            "prior": {},
            "likelihood": {},
        }
        if mode != "fisher":
            info["mode"] = mode
            info["likelihood"][self.likelihood] = {"nonlimber_accuracyboost": 1.}
        return info, center, None

    def model_at_center(self, u, ci, info, center):
        """Build one lightweight model and return its mean and identity precision."""
        mode = info.get("mode", "fisher")
        boost = info["likelihood"].get(self.likelihood, {}).get("nonlimber_accuracyboost", 1.)
        model = _Model(mode, boost)
        self.builds.append(mode)
        return model, self.prediction(model, ci, center), np.eye(2)

    def prediction(self, model, ci, point):
        """Return a two-bin polynomial mean, or the requested worker failure."""
        self.calls.append(dict(point))
        if len(self.calls) == self.fail_on_call:
            raise RuntimeError("injected bias prediction failure")
        values = np.array([point[name] for name in self.bias_names])
        mode_offset = {"fisher": 0., "fkem": .1, "svd16": .2}[model.mode]
        return np.array([
            values.sum() + mode_offset * model.boost,
            (values ** 2).sum() + mode_offset * model.boost ** 2,
        ])


class _Comm:
    """A stand-in for an mpi4py communicator run rank by rank in one process.

    The ranks share one parts dictionary: gather stores each rank's
    result there and hands the ordered list only to rank zero, as a real
    gather does; bcast returns the root's value. Running the nonroot
    ranks first fills the slots the root's gather then joins.
    """

    def __init__(self, rank, size, parts):
        """Keep one rank's identity and the shared result slots."""
        self.rank = rank
        self.size = size
        self.parts = parts

    def gather(self, value, root):
        """Store one rank's result and return rank order only to root."""
        assert 0 == root
        self.parts[self.rank] = value
        if 0 == self.rank:
            return [self.parts[index] for index in range(self.size)]
        return None

    def bcast(self, value, root):
        """Return root's value in the sequential success path."""
        assert 0 == root
        return value


def _distributed(stage, output, size, failed_rank=None):
    """Run one stage on every simulated rank, nonroot ranks first.

    The record file must not exist before rank zero runs, which proves
    that only the root writes; the returned workers expose what each
    rank built and called. An optional failed_rank injects a prediction
    failure on that rank's second call.
    """
    # Workers run before root so the simulated gather sees their payloads.
    parts = {}
    workers = []
    for rank in range(size):
        fail_on_call = 2 if rank == failed_rank else None
        workers.append(_Study(fail_on_call=fail_on_call))
    for rank in range(1, size):
        getattr(workers[rank], stage)(None, None, output, _Comm(rank, size, parts))
    record = "quadratic_stencils.npz" if stage == "step_stage" else "radial_comparison.npz"
    assert not (output / record).exists()
    getattr(workers[0], stage)(None, None, output, _Comm(0, size, parts))
    return workers, parts


def _assert_records_equal(serial, distributed, stem):
    """Require matching ordered array fields and byte-identical JSON reports."""
    # Ordered array keys and exact JSON bytes catch misplaced rank outputs.
    assert (serial / f"{stem}.json").read_bytes() == (distributed / f"{stem}.json").read_bytes()
    with np.load(serial / f"{stem}.npz") as expected:
        with np.load(distributed / f"{stem}.npz") as actual:
            assert expected.files == actual.files
            for name in expected.files:
                np.testing.assert_array_equal(expected[name], actual[name])


def test_bias_steps_and_radial_match_serial(tmp_path):
    """Check that both stages reproduce the serial archives exactly.

    step_stage at 8 ranks and radial_stage at 6 must each give byte- and
    array-identical archives to the serial run: jobs stay whole (one
    model build per working rank, the same center evaluated last), and
    the surplus ranks build no model at all. The radial stage reads the
    saved bias points and the earlier engine comparison, which the test
    writes from the same analytic prediction, so its inputs are
    consistent with the stand-in physics.
    """
    # Both routes use the same analytic bias response. Any difference in the
    # archives then comes from job placement or rank reassembly.
    serial = tmp_path / "serial"
    distributed = tmp_path / "distributed"
    serial.mkdir()
    distributed.mkdir()
    _Study().step_stage(None, None, serial)
    workers, parts = _distributed("step_stage", distributed, size=8)
    assert len(parts) == 8
    assert [len(worker.builds) for worker in workers] == [1] * 6 + [0] * 2
    center = {name: float(index + 1) for index, name in enumerate(_Study().bias_names)}
    assert all(worker.calls[-1] == center for worker in workers[:6])
    _assert_records_equal(serial, distributed, "quadratic_stencils")

    # The radial stage consumes the earlier bias-point bank and engine
    # comparison. Build those two inputs identically for both output folders.
    study = _Study()
    names = np.array(study.bias_names)
    coordinates = np.array([[index / 100 + j + 1 for j in range(5)] for index in range(50)])
    old = {}
    for mode in ("fkem", "svd16"):
        model = _Model(mode, 1)
        old[mode] = np.array([
            study.prediction(model, None, dict(zip(names, row, strict=True)))
            for row in coordinates
        ])
    scores = np.zeros((1, 50))
    # Give one broad and one focused point nonzero scores so the stage
    # cannot pass by silently dropping either half of the bank.
    scores[0, 0] = 2.
    scores[0, 25] = 3.
    for folder in (serial, distributed):
        np.savez(folder / "bias_points.npz", names=names, values=coordinates)
        np.savez(folder / "bias_comparison.npz", scores=scores, precision=np.eye(2), **old)
    _Study().radial_stage(None, None, serial)
    workers, parts = _distributed("radial_stage", distributed, size=6)
    assert len(parts) == 6
    assert [len(worker.builds) for worker in workers] == [1] * 4 + [0] * 2
    assert all(worker.calls[-1] == center for worker in workers[:4])
    _assert_records_equal(serial, distributed, "radial_comparison")


def test_bias_worker_failure_reaches_root(tmp_path):
    """Check that a worker's failure surfaces at the root with its rank.

    Rank 2's prediction raises mid-job. Every rank, idle ones included,
    must still reach the gather (otherwise the root would wait forever),
    and the root must raise a ValueError naming rank 2 and the cause
    while writing no archive. A stage that swallowed the failure would
    publish stencils with one job silently missing.
    """
    # Root must name the failed rank before writing an incomplete stencil file.
    parts = {}
    for rank in range(1, 8):
        worker = _Study(fail_on_call=2 if 2 == rank else None)
        worker.step_stage(None, None, tmp_path, _Comm(rank, 8, parts))
    try:
        _Study().step_stage(None, None, tmp_path, _Comm(0, 8, parts))
    except ValueError as error:
        assert "rank 2" in str(error)
        assert "injected bias prediction failure" in str(error)
    else:
        raise AssertionError("The failed bias worker was accepted")
    assert len(parts) == 8
    assert not (tmp_path / "quadratic_stencils.npz").exists()


# ---------------------------------------------------------------------------
# bounded bias
# ---------------------------------------------------------------------------
# Check prior-bounded joint draws in the legacy non-Limber bias study.
#
# The analytic archive exercises the production bounded sampler and point walk
# without constructing a survey likelihood.






@dataclass(frozen=True)
class _AnalyticStudy(BiasStudy):
    """Provide a two-coordinate study with one independently varying bias."""

    def configuration(self, u, mode):
        """Return the same complete prior and center for every test call."""
        if mode != "fisher":
            raise ValueError("The analytic study only defines Fisher inputs.")
        info = {
            "params": {
                "omegam": {"prior": {"min": 0.2, "max": 0.45}},
                "toy_B2_1": {"prior": {"min": -3., "max": 3.}},
            },
            "prior": {},
            "likelihood": {},
        }
        return info, {"omegam": 0.31, "toy_B2_1": 0.7}, {}


def _study():
    """Make the minimal declared free-bias study for the analytic archive."""
    # One free bias direction makes the bounded integral checkable by hand.
    return _AnalyticStudy(
        likelihood="toy",
        linear_names=("toy_B1_1",),
        bias_names=("toy_B2_1",),
        dimension=2,
        amplitude=2.,
        cap=225,
        radial=1,
        fisher_integration=1,
        sizes_getter="",
    )


def _archive(folder, study):
    """Write a positive definite full Fisher with finite joint prior bounds."""
    # Finite prior bounds distinguish the truncated posterior from F inverse.
    info, center, _ = study.configuration(None, "fisher")
    names = list(center)
    (folder / "fisher_config.yaml").write_text(describe(info, center))
    np.savez_compressed(
        folder / "fisher.npz",
        names=names,
        center=list(center.values()),
        lower=[0.2, -3.],
        upper=[0.45, 3.],
        fisher=[[1000., 10.], [10., 3.]],
    )


def test_point_stage_uses_bounded_joint_metric(tmp_path):
    """Draw focused bias points using covariance inside the joint prior.

    A raw inverse Fisher matrix describes an unbounded Gaussian. The actual
    bias prior clips that Gaussian, so the focused Mahalanobis radii must use
    the covariance integrated within the prior bounds. Reopening the contour
    stage must reuse a valid sample archive and rebuild one that is missing.

    Arguments:
      tmp_path = pytest's private directory for the Fisher and point files.
    """
    study = _study()
    _archive(tmp_path, study)
    study.point_stage(u=None, output=tmp_path)
    with np.load(tmp_path / "fisher.npz") as fisher:
        names = fisher["names"].tolist()
        center = fisher["center"]
        raw_covariance = np.linalg.inv(fisher["fisher"])
    with np.load(tmp_path / "bias_points.npz") as points:
        assert points["values"].shape == (50, 2)
        assert points["group"].tolist() == ["prior"] * 25 + ["focused"] * 25
        assert points["bounded_method"].item() == BOUNDED_BIAS_METHOD
        covariance = points["bounded_covariance"]
        # A nontrivial truncation must change the covariance, or the test
        # would not distinguish bounded and unbounded distances.
        assert not np.allclose(covariance, raw_covariance)
        assert _check_bounded_points(points, tmp_path, names, center)
        inner = check_focused_groups(
            radius2=points["mahalanobis2"][25:],
            dimension=2,
            label="analytic bias points",
            inner=points["focused_inner"],
        )
        # Of 25 focused points, the draw puts 13 inside the prescribed
        # inner radius: the design constant FOCUSED_INNER of common.py,
        # enforced for every seed. Both bias coordinates must still vary.
        assert sum(inner) == 13
        assert np.ptp(points["values"][25:], axis=0).min() > 0
        assert points["bounded_covariance_sha256"].item() == hashlib.sha256(
            covariance.tobytes(),
        ).hexdigest()
    archive = tmp_path / "bounded_samples.npz"
    old_time = archive.stat().st_mtime_ns - 2_000_000_000
    os.utime(archive, ns=(old_time, old_time))
    before = archive.stat().st_mtime_ns
    study.contour_stage(output=tmp_path)
    # An unchanged timestamp proves the contour stage reused the checked
    # bounded sample cloud rather than drawing a second, different one.
    assert archive.stat().st_mtime_ns == before
    assert (tmp_path / "bias_contours.json").is_file()
    archive.unlink()
    # The next contour request must reconstruct its missing sample cloud.
    with np.load(tmp_path / "bias_points.npz") as points:
        assert _check_bounded_points(points, tmp_path, names, center)
    study.contour_stage(output=tmp_path)
    assert archive.is_file()


def test_new_metric_and_provenance_are_required(tmp_path):
    """A changed radius, covariance, source hash or partial method fails."""
    # A radius or source-hash change must invalidate the saved point bank.
    study = _study()
    _archive(tmp_path, study)
    study.point_stage(u=None, output=tmp_path)
    with np.load(tmp_path / "bias_points.npz") as saved:
        original = {name: saved[name] for name in saved.files}
    with np.load(tmp_path / "fisher.npz") as fisher:
        names = fisher["names"].tolist()
        center = fisher["center"]
    for key in ("mahalanobis2", "bounded_covariance"):
        altered = dict(original)
        altered[key] = altered[key].copy()
        altered[key].flat[0] += 0.1
        np.savez_compressed(tmp_path / "altered.npz", **altered)
        with np.load(tmp_path / "altered.npz") as table:
            with pytest.raises((AssertionError, ValueError)):
                _check_bounded_points(table, tmp_path, names, center)
    altered = dict(original)
    altered["bounded_source_sha256"] = "wrong source"
    np.savez_compressed(tmp_path / "altered.npz", **altered)
    with np.load(tmp_path / "altered.npz") as table:
        with pytest.raises(ValueError, match="source changed"):
            _check_bounded_points(table, tmp_path, names, center)
    partial = dict(original)
    partial.pop("bounded_covariance")
    np.savez_compressed(tmp_path / "altered.npz", **partial)
    with np.load(tmp_path / "altered.npz") as table:
        with pytest.raises(ValueError, match="Incomplete bounded-bias provenance"):
            _check_bounded_points(table, tmp_path, names, center)
    (tmp_path / "bounded_samples.npz").write_bytes(b"mismatched archive")
    with np.load(tmp_path / "bias_points.npz") as table:
        assert _check_bounded_points(table, tmp_path, names, center)
    with pytest.raises(ValueError):
        study.contour_stage(output=tmp_path)


def test_legacy_point_record_keeps_its_validation_path(tmp_path):
    """A published record without bounded fields remains a legacy record."""
    # Legacy records lack bounded fields and must use their original validator.
    np.savez_compressed(tmp_path / "legacy.npz", names=["x"], values=[[0.]])
    with np.load(tmp_path / "legacy.npz") as table:
        assert not _check_bounded_points(table, tmp_path, ["x"], np.array([0.]))


def test_published_seed_omits_large_sampling_cloud(tmp_path):
    """The cloud remains local even when an older publication contains one."""
    # The large integration cloud stays local to the analysis workspace.
    published = tmp_path / "published"
    published.mkdir()
    (published / "fisher.npz").write_bytes(b"small input")
    (published / "fisher_config.yaml").write_text("fixed: true")
    for engine in ("fkem", "svd16_cap600", "mixed_svd16"):
        (published / f"{engine}_config.yaml").write_text("previous: true")
    (published / "bounded_samples.npz").write_bytes(b"obsolete cloud")
    target = tmp_path / "seeded"
    seed_study(output=target, published=published)
    assert sorted(path.name for path in target.iterdir()) == [
        "fisher.npz",
        "fisher_config.yaml",
    ]


def test_bias_seed_checks_fisher_before_creating_output(tmp_path):
    """The old full cold-matter input is compatible only with explicit false."""
    published = tmp_path / "published"
    published.mkdir()
    saved = "model:\n  likelihood:\n    survey:\n      accuracyboost: 2\n"
    (published / "fisher_config.yaml").write_text(saved)
    output = tmp_path / "points"
    for incompatible in ("      skip_unused_cb_power: true\n", "      lmax: 2000\n"):
        with pytest.raises(ValueError, match="--with-fisher"):
            seed_study(
                output=output,
                published=published,
                fisher_settings=saved + incompatible,
            )
        assert not output.exists()
    current = saved + "      skip_unused_cb_power: false\n"
    seed_study(
        output=output,
        published=published,
        fisher_settings=current,
    )
    assert (output / "fisher_config.yaml").read_text() == current
    assert (published / "fisher_config.yaml").read_text() == saved


def test_fresh_legacy_receipt_still_requires_bounded_redraw():
    """Matching legacy hashes cannot certify a new bounded point bank."""
    # Matching old hashes do not prove the newer bounded metric was used.
    legacy = {"grid": "same", "point_metric": "legacy_raw_fisher"}
    assert _receipt_differences(saved=legacy, today=legacy) == ["point_metric"]
    current = {"grid": "same", "point_metric": BOUNDED_BIAS_METHOD}
    assert _receipt_differences(saved=current, today=current) == []


class _RootComm:
    """Record the two rank-zero broadcasts without starting MPI workers."""

    def __init__(self):
        """Start with an empty broadcast log."""
        self.values = []

    def Get_rank(self):
        """Identify the local process as rank zero."""
        return 0

    def bcast(self, value, root):
        """Record the failure and covariance messages in their collective order."""
        assert root == 0
        self.values.append(value)
        return value


def test_bounded_sampling_failure_is_broadcast(tmp_path):
    """A failed root integration reaches peers before point drawing starts."""
    # Peers need the root error before waiting for points that will never arrive.
    study = _study()
    _archive(tmp_path, study)
    with np.load(tmp_path / "fisher.npz") as saved:
        bad = {name: saved[name] for name in saved.files}
    bad["fisher"] = np.diag([1000., -1.])
    np.savez_compressed(tmp_path / "fisher.npz", **bad)
    comm = _RootComm()
    with pytest.raises(ValueError, match="Rank 0 bounded-Fisher sampling failed"):
        study.point_stage(u=None, output=tmp_path, comm=comm)
    assert len(comm.values) == 2
    assert comm.values[0] is not None
    assert comm.values[1] is None
    assert not (tmp_path / "bias_points.npz").exists()


# ---------------------------------------------------------------------------
# fastpt distribution
# ---------------------------------------------------------------------------
# Tests for the MPI assembly of the FAST-PT comparison sweeps.
#
# What the tested code does in the pipeline
# -----------------------------------------
# The FAST-PT comparison scores the C implementation of the one-loop
# perturbation-theory integrals (cfastpt) against the Python FAST-PT
# package: for each probe case it evaluates five Delta chi^2 columns at 30
# parameter points, once at the default settings and once at raised
# ("high") CAMB and CosmoLike settings, and writes both sections into one
# committed record (fastpt_grid_comparison.json). The helpers in
# shared_test_units/suites.py split the 30 points of the three probes over
# MPI ranks (the cooperating copies of the program), reassemble the
# columns on every rank through an allgather, and build the unittest suite
# that runs the sweeps and writes the record on rank zero only.
#
# Why these tests exist, and how they work
# ----------------------------------------
# A reassembly error would attach a Delta chi^2 to the wrong point or
# column, and a record written by several ranks at once would corrupt the
# committed file. The tests replace the model with a harness whose values
# encode their own identity (one exact integer per setting, probe, column
# and point), and a stand-in communicator that returns prepared peer
# payloads, so every reconstruction can be compared number by number. No
# FAST-PT, CAMB or compiled code runs.
#
# A failure points at _fastpt_sweeps_by_rank or fastpt_sweep_suite in
# suites.py; the encoded values show exactly which number moved.






CASES = (
    ("test_probe_0", 1, "probe_0", "probe 0"),
    ("test_probe_1", 2, "probe_1", "probe 1"),
    ("test_probe_2", 3, "probe_2", "probe 2"),
)
POINTS = tuple(range(30))


def _value(probe, column, point, high):
    """Encode each setting, probe, column and point in one exact number."""
    # Decimal place ranges identify setting, probe, column, and point exactly.
    return 100000 * int(high) + 10000 * probe + 1000 * column + point


def _parts(size, high):
    """Build rank payloads from the expected probe-major point placement."""
    # Probe-major ordering lets a wrong allgather placement be detected.
    parts = []
    for rank in range(size):
        local = []
        for probe in range(len(CASES)):
            indices = []
            for point in POINTS:
                owner = (point * len(CASES) + probe) % size
                if rank == owner:
                    indices.append(point)
            if indices:
                columns = []
                for column in range(5):
                    values = [_value(probe, column, point, high) for point in indices]
                    columns.append(values)
                local.append((probe, indices, columns))
        parts.append((None, local))
    return parts


class _FastptComm:
    """A stand-in for an mpi4py communicator with prepared peer payloads.

    It plays one chosen rank among len(parts) simulated peers: allgather
    returns the prepared payloads with the calling rank's actual local
    result substituted in, which is exactly what a real allgather
    delivers. This lets one process check what every rank would
    reconstruct, without launching MPI.
    """

    def __init__(self, rank, parts):
        """Keep the rank and prepared allgather values."""
        self.rank = rank
        self.parts = parts

    def Get_rank(self):
        """Return the simulated MPI rank."""
        return self.rank

    def Get_size(self):
        """Return the simulated MPI size."""
        return len(self.parts)

    def allgather(self, value):
        """Include the rank's actual local result among the peer payloads."""
        gathered = list(self.parts)
        gathered[self.rank] = value
        return gathered


class _Harness:
    """A stand-in for a project's test harness, with model-free sweep data.

    The sweep factory asks the harness for the comparison points, the
    per-point chi^2 columns (cfastpt_vs_fastpt_chi2s), the reporting
    call and the frozen CAMB header. This stand-in answers all of them
    deterministically: the columns encode setting, probe, column and
    point in one exact integer, an optional injected failure imitates a
    broken worker, and the environment and frozen-snapshot checks are
    empty because no native code is initialized. It records every call,
    so tests can assert who computed and who reported.
    """

    FASTPT_COMPARISON_POINTS = POINTS
    FASTPT_COMPARISON_TOLERANCE = 1.0

    def __init__(self, tests_dir, comm=None, fail_example=None):
        """Set the temporary record directory and optional worker failure."""
        self.TESTS_DIR = tests_dir
        self.FASTPT_COMM = comm
        self.fail_example = fail_example
        self.calls = []
        self.reports = []

    def require_cocoa_environment(self):
        """Avoid native initialization in this synthetic test."""

    def verify_frozen(self):
        """Avoid reading a project's frozen snapshot."""

    def cfastpt_vs_fastpt_chi2s(self, example, high, mask, indices=None):
        """Return five distinguishable columns for the requested points."""
        assert "frozen" == mask
        assert indices is not None
        self.calls.append((example, high, tuple(indices)))
        if example == self.fail_example:
            raise RuntimeError("injected FAST-PT worker failure")
        probe = int(example.rsplit("_", 1)[1])
        columns = []
        for column in range(5):
            values = [_value(probe, column, point, high) for point in indices]
            columns.append(values)
        return columns

    def report_fastpt_comparison(self, number, description, *values):
        """Record the factory's five columns and return a passing score."""
        self.reports.append((number, description, values))
        return 0.

    def load_frozen_info(self, example, tatt):
        """Supply only the CAMB header fields used by the record writer."""
        assert example in {case[2] for case in CASES}
        assert not tatt
        return {
            "theory": {
                "camb": {
                    "extra_args": {
                        "halofit_version": "mead2020",
                        "nnu": 3.046,
                        "standard_neutrino_neff": 3.046,
                    },
                },
            },
        }


@contextmanager
def _setting(high, run_dir):
    """Scope both FAST-PT modes and all record output to a temporary run."""
    # Both FAST-PT modes write under one temporary project record path.
    names = (
        "COCOA_FASTPT_HIGH",
        "COCOA_FASTPT_MASK",
        "COCOA_TEST_RUN",
        "COCOA_TEST_INSTALL_RECORDS",
    )
    previous = {name: os.environ.get(name) for name in names}
    os.environ["COCOA_FASTPT_HIGH"] = "1" if high else "0"
    os.environ["COCOA_FASTPT_MASK"] = "frozen"
    os.environ["COCOA_TEST_RUN"] = str(run_dir)
    os.environ["COCOA_TEST_INSTALL_RECORDS"] = "1"
    try:
        yield
    finally:
        for name in names:
            old_value = previous[name]
            if old_value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = old_value


@pytest.mark.parametrize("size", [1, 2, 18])
def test_sweep_split_preserves_all_points_and_column_order(size, tmp_path):
    """Check that every rank reconstructs identical, complete sweeps.

    The points are dealt probe-major over the ranks; after the
    allgather, each rank must hold the same three sweeps of five columns
    with all 30 points in order, whatever slice it computed itself. The
    encoded values prove every number sits at its own (probe, column,
    point) position, and the per-rank point counts add up to the 90
    evaluations the three probes need.
    """
    # Each reconstructed sweep must retain probe, column, and point identity.
    parts = _parts(size=size, high=False)
    total_points = 0
    with _setting(high=False, run_dir=tmp_path):
        for rank in range(size):
            harness = _Harness(tests_dir=tmp_path, comm=_FastptComm(rank, parts))
            sweeps, (points, work) = _fastpt_sweeps_by_rank(
                u=harness,
                cases=CASES,
                comm=harness.FASTPT_COMM,
            )
            total_points += points
            assert 0 <= work
            assert points == sum(len(indices) for _, indices, _ in parts[rank][1])
            assert len(CASES) == len(sweeps)
            for probe, columns in enumerate(sweeps):
                assert 5 == len(columns)
                for column, values in enumerate(columns):
                    expected = [_value(probe, column, point, False) for point in POINTS]
                    assert values == expected
    assert 90 == total_points


def test_sweep_split_reports_worker_and_assembly_failures(tmp_path):
    """Check that every assembly failure carries its own clear error.

    Four broken runs in turn: the local rank's worker raises (the error
    must name rank 0 and the cause), a remote rank reports a failure
    through the gather (named with its rank), one point arrives twice,
    and one rank's contribution is missing. Each must raise distinctly;
    an assembly that papered over any of them would publish a sweep with
    silently wrong or missing points.
    """
    # A missing rank block must stop before a misaligned score table is used.
    parts = _parts(size=18, high=False)
    with _setting(high=False, run_dir=tmp_path):
        harness = _Harness(
            tests_dir=tmp_path,
            comm=_FastptComm(rank=0, parts=parts),
            fail_example="probe_0",
        )
        with pytest.raises(RuntimeError, match="rank 0: injected FAST-PT worker failure"):
            _fastpt_sweeps_by_rank(u=harness, cases=CASES, comm=harness.FASTPT_COMM)

        remote_failure = _parts(size=18, high=False)
        remote_failure[7] = ("rank 7: injected FAST-PT worker failure", [])
        harness = _Harness(tests_dir=tmp_path, comm=_FastptComm(rank=0, parts=remote_failure))
        with pytest.raises(RuntimeError, match="rank 7: injected FAST-PT worker failure"):
            _fastpt_sweeps_by_rank(u=harness, cases=CASES, comm=harness.FASTPT_COMM)

        duplicate = _parts(size=18, high=False)
        duplicate[1][1].append(duplicate[0][1][0])
        harness = _Harness(tests_dir=tmp_path, comm=_FastptComm(rank=0, parts=duplicate))
        with pytest.raises(ValueError, match="Repeated FAST-PT point"):
            _fastpt_sweeps_by_rank(u=harness, cases=CASES, comm=harness.FASTPT_COMM)

        incomplete = _parts(size=18, high=False)
        incomplete[17] = (None, [])
        harness = _Harness(tests_dir=tmp_path, comm=_FastptComm(rank=0, parts=incomplete))
        with pytest.raises(ValueError, match="Incomplete FAST-PT sweep"):
            _fastpt_sweeps_by_rank(u=harness, cases=CASES, comm=harness.FASTPT_COMM)


def _run_factory(rank, high, run_dir):
    """Call all three factory methods for one simulated rank and setting."""
    # The factory methods simulate one rank's three probe sweeps.
    parts = _parts(size=18, high=high)
    harness = _Harness(
        tests_dir=run_dir / "synthetic_project" / "tests",
        comm=_FastptComm(rank=rank, parts=parts),
    )
    sweep_type = fastpt_sweep_suite(u=harness, name="TestSyntheticFastpt", cases=CASES)
    sweep_type.setUpClass()
    for method_name, _, _, _ in CASES:
        instance = sweep_type(methodName=method_name)
        getattr(instance, method_name)()
    return harness


def test_factory_writes_only_on_rank_zero_and_keeps_both_settings(tmp_path):
    """Check record ownership and the two settings' separate sections.

    Only rank zero may report and write the committed record: a nonroot
    rank must leave no file and no reports. The default-setting run must
    fill its section and leave the raised-setting section empty; the
    high run must fill the other section without touching the first; and
    repeating the default run must leave the completed record unchanged.
    The stored per-point values are checked against the encoding, so the
    sections cannot be swapped.
    """
    record_path = tmp_path / "tests" / "data_vector" / "figures"
    record_path = record_path / "fastpt_grid_comparison.json"

    # A worker rank computes its assigned FAST-PT values but cannot write
    # the shared record; otherwise concurrent ranks could corrupt it.
    with _setting(high=False, run_dir=tmp_path):
        nonroot = _run_factory(rank=1, high=False, run_dir=tmp_path)
        assert not record_path.exists()
        assert not nonroot.reports
        root = _run_factory(rank=0, high=False, run_dir=tmp_path)
        assert 3 == len(root.reports)
        default_record = json.loads(record_path.read_text())
        default_entries = default_record["default_camb_and_cosmolike"]
        assert [None] * 3 == default_record["raised_camb_and_cosmolike"]

    # The raised CAMB/CosmoLike sweep fills a separate record section. Its
    # worker still has no permission to report or alter the default section.
    with _setting(high=True, run_dir=tmp_path):
        nonroot = _run_factory(rank=1, high=True, run_dir=tmp_path)
        assert not nonroot.reports
        assert default_record == json.loads(record_path.read_text())
        root = _run_factory(rank=0, high=True, run_dir=tmp_path)
        assert 3 == len(root.reports)
        both = json.loads(record_path.read_text())

    assert default_entries == both["default_camb_and_cosmolike"]
    for probe, section in enumerate((
        both["default_camb_and_cosmolike"],
        both["raised_camb_and_cosmolike"],
    )):
        high = 1 == probe
        for entry_index, entry in enumerate(section):
            expected = [_value(entry_index, 3, point, high) for point in POINTS]
            assert 30 == entry["number_of_points"]
            assert expected == entry["point_delta_chi2_default_grid"]

    with _setting(high=False, run_dir=tmp_path):
        _run_factory(rank=0, high=False, run_dir=tmp_path)
        assert both == json.loads(record_path.read_text())


def test_tilted_draws_follow_truncated_gaussian():
    """A thin distant box keeps the exact conditional Gaussian mean.

    A one-dimensional truncated normal has a known mean. The fixed seed and
    ten thousand draws make a missed rejection correction visible without
    tying the test to the proposal's internal parameter choices.
    """
    from scipy.stats import truncnorm
    from cosmolike_notebook_utils.fisher import _draws_inside_boxes

    fisher = np.array([[1.0]])
    mean = np.array([2.0])
    boxes = {0: (-0.2, 0.5)}
    rng = np.random.default_rng(70)
    draws = _draws_inside_boxes(
        rng=rng,
        fisher=fisher,
        indices=[0],
        mean=mean,
        boxes=boxes,
    )
    expected = truncnorm.mean(
        a=-2.2,
        b=-1.5,
        loc=2.0,
        scale=1.0,
    )
    assert len(draws) >= 10000
    assert np.all((-0.2 <= draws[:, 0]) & (draws[:, 0] <= 0.5))
    assert abs(np.mean(draws[:, 0]) - expected) < 0.015


def test_inverse_and_fisher_are_exactly_symmetric():
    """Mixed parameter units keep an accurate symmetric inverse and Fisher matrix.

    Diagonal scaling makes a covariance with many orders of magnitude in its
    entries a suitable Cholesky problem. Symmetrization removes the separate
    solve columns' round-off while keeping the quadratic form accurate.
    """
    from cosmolike_notebook_utils.fisher import (
        fisher_from_derivatives,
        invert_symmetric_positive,
    )

    base = np.array([[2.0, 0.3], [0.3, 1.0]])
    scales = np.array([1e-5, 1e4])
    covariance = scales[:, None] * base * scales[None, :]
    precision = invert_symmetric_positive(covariance)
    derivatives = np.array([[1.0, 2.0], [3.0, 4.0]])
    fisher = fisher_from_derivatives(derivatives, precision)
    assert np.array_equal(precision, precision.T)
    assert np.array_equal(fisher, fisher.T)
    residual = covariance @ precision - np.eye(2)
    unit_residual = residual / scales[:, None] * scales[None, :]
    np.testing.assert_allclose(
        actual=unit_residual,
        desired=np.zeros((2, 2)),
        atol=1e-12,
    )


def test_fisher_rejects_an_asymmetric_precision():
    """A wrong precision triangle is rejected before Fisher symmetrization.

    Averaging only the final Fisher product could conceal a covariance row
    ordering error. The input check must reject the asymmetric precision.
    """
    from cosmolike_notebook_utils.fisher import fisher_from_derivatives

    derivatives = np.eye(2)
    precision = np.array([[1.0, 0.2], [0.0, 1.0]])
    with pytest.raises(ValueError, match="asymmetric"):
        fisher_from_derivatives(derivatives, precision)


def test_tilted_draws_keep_marginal_correlations():
    """A hard cut on one observable must also shift a correlated nuisance."""
    from scipy.stats import truncnorm
    from cosmolike_notebook_utils.fisher import _draws_inside_boxes

    # Drop the middle coordinate. For the retained pair E[Y|X] = 0.7 X.
    covariance = np.array([
        [1., 0.5, 0.7],
        [0.5, 1., 0.3],
        [0.7, 0.3, 1.],
    ])
    sample = _draws_inside_boxes(
        rng=np.random.default_rng(58),
        fisher=np.linalg.inv(covariance),
        indices=[2, 0],
        mean=np.zeros(2),
        boxes={1: (1.4, 1.7)},
    )
    expected = truncnorm.mean(1.4, 1.7)
    np.testing.assert_allclose(
        actual=sample.mean(axis=0),
        desired=[0.7 * expected, expected],
        atol=0.025,
        rtol=0.,
    )


def test_notebook_fisher_rejects_bad_inputs_before_derivatives():
    """Invalid steps or absent precision fail before any model evaluation."""
    from cosmolike_notebook_utils import fisher as notebook_fisher

    with pytest.raises(ValueError, match="finite positive"):
        notebook_fisher.get_ddv(None, h=np.inf, CV=[1.0])
    with pytest.raises(ValueError, match="CV and invcov"):
        notebook_fisher.get_Fisher(None, CV=[1.0])
    with pytest.raises(ValueError, match="CV and invcov"):
        notebook_fisher.get_Fisher2(None, CV=[1.0])
    with pytest.raises(ValueError, match="index"):
        notebook_fisher.get_ddv(None, index=-1, CV=[1.0])
    with pytest.raises(ValueError, match="finite"):
        notebook_fisher.get_ddv(None, CV=[np.nan])
    asymmetric = [[1.0, 0.4], [0.0, 1.0]]
    for estimate in (notebook_fisher.get_Fisher, notebook_fisher.get_Fisher2):
        with pytest.raises(ValueError, match="asymmetric"):
            estimate(None, CV=[1.0], invcov=asymmetric)
        with pytest.raises(ValueError, match="positive sigma"):
            estimate(None, CV=[1.0], invcov=np.eye(2), priors={0: (0.0, 0.0)})
    with pytest.raises(ValueError, match="asymmetric"):
        notebook_fisher.get_stencil_noise(None, CV=[1.0], invcov=asymmetric)


def test_notebook_fisher_projection_labels_and_panels():
    """A single multi-character probe label selects one observable family."""
    from cosmolike_notebook_utils import fisher

    result = fisher.compare_information(
        np.array([[1.0], [2.0]]), ["amplitude"], ["xip", "map3"],
        covariance=np.eye(2), two_point_labels="xip", three_point_labels="map3",
    )
    np.testing.assert_array_equal(result["fisher_two_point_likelihood"], [[1.0]])
    with pytest.raises(ValueError, match="select"):
        fisher.plot_Fisher(np.eye(2), [0.0, 0.0], select=[0, 0])
    with pytest.raises(ValueError, match="at least one"):
        fisher.plot_Fisher([], [0.0])


def test_notebook_fisher_scales_extreme_parameter_units():
    """Unit-diagonal inversion keeps a well-resolved pair's FoM finite."""
    from cosmolike_notebook_utils import fisher as notebook_fisher

    matrix = np.diag([1e-20, 1e20])
    assert notebook_fisher.get_FoM(0, 1, matrix) == pytest.approx(1.0)
    assert notebook_fisher.figure_of_merit(
        matrix,
        ["amplitude", "bias"],
        ["amplitude", "bias"],
    ) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="rtol"):
        notebook_fisher.stable_inverse(np.eye(2), np.nan)


def test_notebook_information_accepts_named_probe_groups():
    """Custom row labels preserve the existing xi/Map3 information algebra."""
    from cosmolike_notebook_utils import fisher as notebook_fisher

    derivatives = np.array([[1., 0.], [0., 1.], [1., 1.]])
    covariance = np.diag([2., 3., 4.])
    legacy = notebook_fisher.compare_information(
        derivatives,
        ["a", "b"],
        ["xip", "xim", "map3"],
        covariance=covariance,
    )
    named = notebook_fisher.compare_information(
        derivatives,
        ["a", "b"],
        ["shear", "galaxy", "cluster"],
        covariance=covariance,
        two_point_labels=("shear", "galaxy"),
        three_point_labels=("cluster",),
    )
    for key in ("fisher_joint_likelihood", "fisher_two_point_likelihood",
                "fisher_conditional_three_point"):
        np.testing.assert_allclose(named[key], legacy[key])
    with pytest.raises(ValueError, match="labels"):
        notebook_fisher.compare_information(
            derivatives,
            ["a", "b"],
            ["shear", "galaxy", "cluster"],
            covariance=covariance,
        )


def test_noise_weights_keep_valid_correlated_forecasts():
    """Solving inverse columns independently may leave tiny asymmetry."""
    from cosmolike_notebook_utils import fisher

    basis, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(12, 12)))
    matrix = (basis * np.logspace(-9, 0, 12)) @ basis.T
    weights = fisher.get_fom_noise_weights(F=matrix, i=0, j=1)
    np.testing.assert_allclose(weights["R2"][:2], 1., rtol=1.e-8)
    assert np.all(np.isfinite(weights["R2"]))


def test_prior_widths_and_bias_units():
    """Prior keys select rows, and the bias solution transforms with their units."""
    from cosmolike_notebook_utils import fisher

    for prior in ({True: (0., 1.)}, {2: (0., 1.)}, {1: (0., 1.e-200)}, {0: (0., True)}):
        with pytest.raises(ValueError):
            fisher.add_gaussian_priors(F=np.eye(2), priors=prior)
    matrix = np.eye(2)
    result = fisher.add_gaussian_priors(F=matrix, priors={np.uint64(0): (0., 1.), 1: (0., 0.5)})
    np.testing.assert_array_equal(result, np.diag([2., 5.]))
    np.testing.assert_array_equal(matrix, np.eye(2))
    scales = np.array([1.e-75, 1.e75])
    normalized = np.array([[1., 0.3], [0.3, 1.]])
    shift = fisher.fisher_bias(
        normalized * scales[:, None] * scales[None, :], ["x", "y"],
        (scales * [1., 2.], ["x", "y"]),
    )
    np.testing.assert_allclose(scales * [shift["x"], shift["y"]],
                               np.linalg.solve(normalized, [1., 2.]))
    with pytest.raises(ValueError, match="unique"):
        fisher.combine((matrix, ["x", "x"]))


if "__main__" == __name__:
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
