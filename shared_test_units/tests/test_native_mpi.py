import copy

import numpy as np
import pytest

from shared_test_units import projection_suites


def test_native_mpi_collection():
    families = {"shear": {}, "joint": {}}
    settings = [(7, 1, 1, 1), (0, 1, 1, 1), (0, 2, 2, 2)]
    records = []
    for task in range(6):
        family = list(families)[task // len(settings)]
        setting_index = task % len(settings)
        precision = None
        if 0 == setting_index:
            precision = np.eye(2)
        records.append({
            "task": task,
            "family": family,
            "setting_index": setting_index,
            "vectors": np.full((2, 2), task),
            "seconds": float(task + 1),
            "precision": precision,
            "precision_digest": "precision",
            "grid_digests": {1: ["grid"]},
            "controls": {},
        })
    gathered = [records[::2], records[1::2]]
    result = projection_suites._collect_native_mpi_trials(
        gathered=gathered,
        families=families,
        settings=settings,
    )
    for column, family in enumerate(families):
        means, times, precision, controls = result[family]
        for row in range(len(settings)):
            task = column * len(settings) + row
            np.testing.assert_array_equal(means[row], records[task]["vectors"])
            assert times[row] == records[task]["seconds"]
        np.testing.assert_array_equal(precision, np.eye(2))
        assert {} == controls
    for invalid in ([records[:-1]], [records + [records[0]]]):
        with pytest.raises(RuntimeError, match="Incomplete|Duplicate"):
            projection_suites._collect_native_mpi_trials(
                gathered=invalid,
                families=families,
                settings=settings,
            )
    for field in ("precision_digest", "grid_digests", "controls"):
        changed = copy.deepcopy(records)
        changed[1][field] = "different"
        with pytest.raises(RuntimeError, match="precision, CAMB grids or controls differ"):
            projection_suites._collect_native_mpi_trials(
                gathered=[changed],
                families=families,
                settings=settings,
            )


def test_native_mpi_array_digest():
    array = np.arange(12, dtype=np.float64).reshape(3, 4)
    digest = projection_suites._native_array_digest(array)
    assert digest == projection_suites._native_array_digest(np.asfortranarray(array))
    assert digest != projection_suites._native_array_digest(array.reshape(4, 3))
    assert digest != projection_suites._native_array_digest(array.astype(np.float32))
    changed = array.copy()
    changed[0, 0] = np.nextafter(changed[0, 0], 1.0)
    assert digest != projection_suites._native_array_digest(changed)


def test_native_postprocessing_choice_largest():
    """No candidate passes: the smallest largest Δχ², not the smallest median."""
    candidates = [(0, 1.0, 1.0, 1.0), (0, 2.0, 1.0, 1.0), (0, 4.0, 1.0, 1.0)]
    small = np.full((3, 3), 0.01)
    # row 0 has the smallest median but the largest value 5; rows 1 and 2
    # share the largest value 0.3 and row 2 has the smaller median
    shear = np.array([[5.0, 0.01, 0.01], [0.3, 0.3, 0.3], [0.3, 0.25, 0.25]])
    choice = projection_suites._native_postprocessing_choice(
        distances=[shear, small],
        finer_passes=np.ones(3, dtype=bool),
        reference_stable=True,
        floor=(0, 1.0, 1.0, 1.0),
        tolerance=0.2,
        candidates=candidates,
        families=["shear", "joint"],
        seeds=[1, 2, 3],
    )
    order, passes, eligible, chosen, warning_lines = choice
    assert [0, 1, 2] == order and not passes.any() and eligible.all()
    assert 2 == chosen
    assert "smallest largest delta chi2" in warning_lines[0]
    # a full tie: the earlier row of the cost order
    shear[1] = shear[2]
    choice = projection_suites._native_postprocessing_choice(
        distances=[shear, small],
        finer_passes=np.ones(3, dtype=bool),
        reference_stable=True,
        floor=(0, 1.0, 1.0, 1.0),
        tolerance=0.2,
        candidates=candidates,
        families=["shear", "joint"],
        seeds=[1, 2, 3],
    )
    assert 1 == choice[3]


def _synthetic_native_part(
    task,  # family and setting position in the scan
    family,  # probe and intrinsic-alignment choice
    setting_index,  # position within the family's settings
    start,  # first point in this rank's slice
    stop,  # point after this rank's slice
    points,  # ordered seed and coordinate pairs
    cached,  # whether the finer setting was read from the store
):
    """Build one rank's trial record with identifiable vector rows."""
    point_indices = np.arange(start, stop)
    vectors = np.column_stack((np.full(stop - start, task), point_indices))
    grid_digests = {}
    if not cached:
        for point_index in point_indices:
            seed = points[point_index][0]
            grid_digests[(seed, "field", True)] = [f"grid-{family}-{seed}"]
    seconds = None
    if cached:
        seconds = float("nan")
    elif 0 == start:
        seconds = float(task + 1)
    precision = None
    if 0 == start and 0 == setting_index:
        precision = np.eye(2) * (task + 1)
    return {
        "task": task,
        "family": family,
        "setting_index": setting_index,
        "start": start,
        "stop": stop,
        "vectors": vectors,
        "seconds": seconds,
        "precision": precision,
        "precision_digest": f"precision-{family}",
        "grid_digests": grid_digests,
        "controls": {"family": family},
    }


@pytest.mark.parametrize("size", [1, 2, 18, 150])
@pytest.mark.parametrize("reuse", [0, 2, 6])
def test_weighted_trial_ownership(size, reuse):
    """Reassemble ordered point rows after balancing whole and split trials."""
    families = [
        "shear_nla", "shear_tatt",
        "2x2pt_nla", "2x2pt_tatt",
        "3x2pt_nla", "3x2pt_tatt",
    ]
    settings = [
        projection_suites.NATIVE_EXTENDED_REFERENCE,
        *projection_suites.NATIVE_EXTENDED_CANDIDATES,
        projection_suites.NATIVE_EXTENDED_FINER,
    ]
    points = [(seed, {"seed": seed}) for seed in range(1, 26)]
    cached = {name: {} for name in families[:reuse]}
    jobs = projection_suites._native_trial_jobs(
        families=families,
        settings=settings,
        size=size,
        npoints=len(points),
        stored_finer=cached,
    )
    count = len(settings)
    total = count * len(families)
    assert len(jobs) == total
    assert jobs == projection_suites._native_trial_jobs(
        families=families,
        settings=settings,
        size=size,
        npoints=len(points),
        stored_finer=cached,
    )
    batches = [[] for _ in range(size)]
    split_count = 0
    for task, job in enumerate(jobs):
        family_index, setting_index = divmod(task, count)
        family = families[family_index]
        is_cached = family in cached and setting_index == count - 1
        covered = []
        assert job
        if 1 == size or is_cached:
            assert len(job) == 1
        if len(job) > 1:
            split_count += 1
            if 18 == size and 0 == reuse:
                assert sorted(stop - start for start, stop in job.values()) == [12, 13]
        for rank, (start, stop) in job.items():
            assert 0 <= rank < size
            assert 0 <= start < stop <= len(points)
            covered.extend(range(start, stop))
            batches[rank].append(_synthetic_native_part(
                task=task,
                family=family,
                setting_index=setting_index,
                start=start,
                stop=stop,
                points=points,
                cached=is_cached,
            ))
        assert sorted(covered) == list(range(len(points)))
    if 18 == size and 0 == reuse:
        assert split_count > 0
    merged = projection_suites._merge_native_parts(
        gathered=batches,
        jobs=jobs,
        points=points,
        families=families,
        settings=settings,
        stored_finer=cached,
    )
    results = projection_suites._collect_native_mpi_trials(
        gathered=[merged],
        families=families,
        settings=settings,
    )
    for family_index, family in enumerate(families):
        values, times, precision, controls = results[family]
        assert controls == {"family": family}
        np.testing.assert_array_equal(
            precision,
            np.eye(2) * (family_index * count + 1),
        )
        for setting_index in range(count):
            task = family_index * count + setting_index
            point_indices = np.arange(len(points))
            expected = np.column_stack((np.full(len(points), task), point_indices))
            np.testing.assert_array_equal(values[setting_index], expected)
            if family in cached and setting_index == count - 1:
                assert np.isnan(times[setting_index])
            else:
                assert times[setting_index] == float(task + 1)


@pytest.mark.parametrize("npoints", [1, 10])
def test_short_native_trials_remain_whole(npoints):
    """At most ten points have one owner for every trial."""
    families = ["shear_nla", "3x2pt_tatt"]
    settings = [
        projection_suites.NATIVE_EXTENDED_REFERENCE,
        projection_suites.NATIVE_EXTENDED_FINER,
    ]
    jobs = projection_suites._native_trial_jobs(
        families=families,
        settings=settings,
        size=18,
        npoints=npoints,
    )
    assert len(jobs) == len(families) * len(settings)
    for job in jobs:
        assert len(job) == 1
        assert list(job.values()) == [(0, npoints)]


@pytest.mark.parametrize("corruption", [
    "missing", "duplicate", "task", "family", "setting_index",
    "precision_digest", "controls", "start", "stop", "grids",
    "width", "precision", "seconds",
])
def test_native_part_merge_rejects_corruption(corruption):
    """Reject incomplete or inconsistent slices before trial collection."""
    families = ["shear_nla"]
    settings = [projection_suites.NATIVE_EXTENDED_REFERENCE]
    points = [(seed, {"seed": seed}) for seed in range(1, 26)]
    jobs = [{0: (0, 13), 1: (13, 25)}]
    gathered = [
        [_synthetic_native_part(
            task=0,
            family=families[0],
            setting_index=0,
            start=0,
            stop=13,
            points=points,
            cached=False,
        )],
        [_synthetic_native_part(
            task=0,
            family=families[0],
            setting_index=0,
            start=13,
            stop=25,
            points=points,
            cached=False,
        )],
    ]
    if "missing" == corruption:
        gathered[1].clear()
    elif "duplicate" == corruption:
        gathered[1].append(copy.deepcopy(gathered[1][0]))
    else:
        record = gathered[1][0]
        if "task" == corruption:
            record["task"] = 1
        elif "family" == corruption:
            record["family"] = "3x2pt_tatt"
        elif "setting_index" == corruption:
            record["setting_index"] = 1
        elif "precision_digest" == corruption:
            record["precision_digest"] = "different"
        elif "controls" == corruption:
            record["controls"] = {"family": "different"}
        elif "start" == corruption:
            record["start"] = 12
        elif "stop" == corruption:
            record["stop"] = 24
        elif "grids" == corruption:
            del record["grid_digests"][(14, "field", True)]
        elif "width" == corruption:
            record["vectors"] = np.zeros((12, 3))
        elif "precision" == corruption:
            record["precision"] = np.eye(2)
        elif "seconds" == corruption:
            record["seconds"] = 1.0
    with pytest.raises(RuntimeError):
        projection_suites._merge_native_parts(
            gathered=gathered,
            jobs=jobs,
            points=points,
            families=families,
            settings=settings,
        )
