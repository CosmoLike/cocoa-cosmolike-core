"""Tests for the MPI distribution of the Fisher stencil evaluations.

What the tested code does in the pipeline
-----------------------------------------
The Fisher convergence ladder recomputes selected derivative columns at
increasingly strict settings (its stages, or rungs). Each column is a
five-point stencil: the model at the center plus shifts of -2, -1, +1
and +2 steps in one parameter. shared_test_units/fisher.py spreads those
(parameter, shift) evaluations over MPI ranks (the cooperating copies of
the program) and reassembles the derivatives:

- _fisher_point_assignments gives each rank its points per stage,
  balancing fixed per-point costs (rounded LSST Y1 times; later rungs
  scale the last cost by 3). Two ordering rules are numerical, not
  cosmetic. The center (None, 0) is evaluated once per stage and comes
  first on its rank. And shifts of the spectrum parameters (A_s, n_s and
  their aliases), which change only the primordial power spectrum, must
  run before any background-changing shift on their rank: the growth
  table is cached from the first model a rank builds, and starting from
  the fiducial keeps growth-ratio roundoff out of those stencils.
- _assemble_fisher_points turns the gathered predictions, which can
  arrive in any order, into derivative columns.
- _save_fisher_points validates the gathered results before anything is
  written.

Why these tests exist, and how they work
----------------------------------------
The expected peak loads are frozen numbers: a changed balancing rule
shows up as a changed makespan even when the assignment still covers
every point. The derivative test compares the out-of-order assembly
against the whole-column evaluation path on an analytic model, so both
routes must produce bitwise identical columns. The refusal tests pin
that a failed or duplicated rank result, or exact-template columns that
no longer match the baseline's calibration providers, stop the save and
leave no partial files. No cosmological model runs.

A failure points at the named helper in fisher.py; the frozen loads and
bitwise comparisons say exactly what changed.
"""

from collections import Counter

import numpy as np
import pytest

from shared_test_units import fisher


def _projected_assignment_loads(assignments, stages):
    """Recompute each rank's projected load under the planner's cost model.

    An ordinary (background-changing) shift pays the full per-level cost
    and a spectrum shift the cheaper cached cost; a rank that holds
    spectrum shifts or the center also pays one full-cost fiducial
    build. Later rungs scale the last level's costs by powers of 3. The
    tests freeze the resulting peak loads.
    """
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
    center plus the four stencil shifts of each parameter — nothing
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

    center = {"x": 0.3, "y": -1.}
    steps = {"x": 0.0075, "y": 0.025}
    bounds = {"x": (0., 1.), "y": (-2., 0.)}

    def predict(point):
        x, y = point["x"], point["y"]
        return np.array([x*x*y, np.sin(x-y), 1.e9+x*y, 0.1])

    reference = predict(center)
    predictions = {(None, 0): reference}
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


def test_fisher_points_refuse_incomplete_or_duplicate_results(tmp_path):
    """Check that incomplete or duplicated rank results block the save.

    One missing rank result and one delivered twice must each raise, and
    the output folder must stay empty: a noise estimate saved from a
    partial gather would look complete to every later reader and bias
    the ladder's convergence verdict.
    """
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
