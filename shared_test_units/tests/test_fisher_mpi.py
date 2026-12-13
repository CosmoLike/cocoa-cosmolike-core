"""Work distribution and numerical order of the MPI Fisher refinements."""

from collections import Counter

import numpy as np
import pytest

from shared_test_units import fisher


def _projected_assignment_loads(assignments, stages):
    """Count fixed ordinary, cached spectrum and fiducial costs per rank."""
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
    """Cover each offset and initialize growth before local spectrum shifts."""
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
    """Balance mixed spectrum columns and keep one center at each level."""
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
    """A fourth rung retains complete stencils with a scaled fixed cost."""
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
    """Reject an empty communicator before constructing assignments."""
    with pytest.raises(ValueError, match="rank count is 0"):
        fisher._fisher_point_assignments(
            stages=["higher"],
            selected_names=["H0"],
            size=0,
        )


def test_fisher_point_derivatives():
    """Compare out-of-order vector arrivals with the whole-column path."""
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
    """A failed rank cannot leave a partial noise estimate."""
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
    """A changed calibration provider invalidates the Default job list."""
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
