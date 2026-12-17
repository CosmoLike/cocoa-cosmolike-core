"""Tests for the MPI bookkeeping of the native integration scan.

What the tested code does in the pipeline
-----------------------------------------
The native integration scan (shared_test_units/projection_suites.py)
compares CosmoLike's own numerical settings on full data vectors. One
"trial" is a (family, setting) pair: a family is a probe plus its
intrinsic-alignment model (shear_nla, 3x2pt_tatt, ...), and a setting is
one tuple of numerical controls from the reference/candidates/finer
ladder. Each trial evaluates the same ordered points (changing
cosmologies).

The work runs under MPI: several copies of the program (ranks) evaluate
slices of the trials and send their records to rank zero (a "gather").
The helpers under test organize this:

- _native_trial_jobs decides which rank evaluates which point slice of
  which trial. The first ten points of a trial are its timed prefix and
  stay whole on one rank, so the recorded seconds mean one machine's
  uninterrupted work; the remaining tail of each family is split over
  ranks once, and every active setting of that family reuses the same
  split ("shared rows"), so each changing cosmology needs one CAMB
  calculation per family. A finer setting already found in the
  reference store ("cached") is read, not computed, and keeps one owner.
- _merge_native_parts reassembles the gathered slices into one complete
  record per trial.
- _collect_native_mpi_trials orders those records per family and
  setting, carrying the times and the one stored precision matrix.
- _native_postprocessing_choice picks the postprocessing candidate when
  no candidate passes the tolerance: the one with the smallest largest
  Delta chi^2, warning the user.
- _native_array_digest fingerprints a vector array for the consistency
  checks between ranks.

Why these tests exist, and how they work
----------------------------------------
A reassembly mistake would attach vectors to the wrong trial or point
and silently corrupt the setting selection; a split timed prefix would
make the committed timings meaningless; an unbalanced plan wastes a
cluster allocation. The tests build synthetic rank records whose vector
rows carry their own identity (column 0 = the trial's task number,
column 1 = the point index), so any misplacement is visible in the
merged arrays. No cosmological model is built, and the plans are checked
to be deterministic (two calls give identical jobs).

A failure points at the named helper in projection_suites.py; the
synthetic inputs rule out numerical causes.
"""

import copy

import numpy as np
import pytest

from shared_test_units import projection_suites


def test_native_mpi_collection():
    """Check that gathered trial records collect into ordered family results.

    Six synthetic records (two families, three settings) arrive split
    over two gather groups in interleaved order. The collection must
    return, per family, the vectors and seconds in setting order and the
    one precision matrix that was stored with the first setting. It must
    refuse an incomplete or duplicated record set, and any record whose
    precision digest, CAMB grid digests or controls differ from the
    others, because such records were not computed under the same
    conditions.
    """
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
    """Check what the cross-rank array fingerprint sees and ignores.

    Ranks compare array digests to prove they hold the same numbers. The
    digest must ignore the memory layout (C order versus Fortran order,
    which hold equal numbers), but must change with the shape, the dtype
    and a single value moved by one representable step — the smallest
    change a computation can produce.
    """
    array = np.arange(12, dtype=np.float64).reshape(3, 4)
    digest = projection_suites._native_array_digest(array)
    assert digest == projection_suites._native_array_digest(np.asfortranarray(array))
    assert digest != projection_suites._native_array_digest(array.reshape(4, 3))
    assert digest != projection_suites._native_array_digest(array.astype(np.float32))
    changed = array.copy()
    changed[0, 0] = np.nextafter(changed[0, 0], 1.0)
    assert digest != projection_suites._native_array_digest(changed)


def test_native_postprocessing_choice_largest():
    """Check the fallback choice when no postprocessing candidate passes.

    With every candidate above the tolerance somewhere, the choice must
    minimize the largest Delta chi^2 over all families and points — the
    worst case is what postprocessing has to survive — not the median,
    which the hand-built rows separate: row 0 has the best median but a
    5.0 outlier. A tie on the largest value falls to the smaller median,
    and a full tie to the earlier row of the fixed cost order, so the
    choice is deterministic. The warning must say which rule was used.
    """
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
    """Build one rank's slice record with self-identifying vector rows.

    Each vector row is (task number, point index), so a merged array
    shows at a glance which trial and point every row came from. The
    record imitates what a real rank sends back: grid digests only for
    computed (not cached) points, a timing only on the timed prefix
    (start 0), NaN seconds for a cached read, and the precision matrix
    only once per family.
    """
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
    """Check the whole-scan round trip: plan, evaluate, merge, collect.

    Six families times the full extended ladder (the reference, every
    candidate, the finer setting) are planned at several rank counts and
    with 0, 2 or 6 families holding a cached finer reference. The
    plan must be deterministic, give a cached trial exactly one owner,
    split trials only where ranks demand it (at 18 ranks with no cache,
    splits of 12 + 13 points appear), and cover every point of every
    trial exactly once. The synthetic parts built from the plan must then
    merge and collect into vectors whose self-identifying rows sit in
    original point order, with the prefix timings kept and NaN seconds
    marking the cached reads.

    Arguments:
      size = number of simulated MPI ranks (1, 2, 18, 150).
      reuse = number of families whose finer reference is cached.
    """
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
    """Check that a trial of at most ten points is never split.

    Ten points are the timed prefix, and a timing is meaningful only when
    one rank runs it uninterrupted. Even with 18 ranks available, each
    short trial must keep exactly one owner covering all its points;
    parallel speed never outranks a valid timing.
    """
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


@pytest.mark.parametrize("size", [1, 2, 18])
@pytest.mark.parametrize("cached_count", [0, 3, 6])
@pytest.mark.parametrize("npoints", [1, 10, 25])
def test_shared_native_row_ownership(size, cached_count, npoints):
    """Check the shared tail split that saves repeated CAMB calculations.

    Beyond the ten timed prefix points, every active setting of a family
    evaluates the same tail points, so the plan assigns each family one
    tail split that all its settings share: a rank then computes CAMB
    once per changing cosmology and reuses it across settings. The test
    checks that the shared split covers points 10..npoints exactly once,
    that short runs (npoints <= 10) have no tail at all, that a cached
    finer trial keeps the full range on one rank, and that repeated
    planning reproduces the same jobs and shared rows.

    Arguments:
      size = number of simulated MPI ranks.
      cached_count = number of families with a stored finer reference.
      npoints = number of changing cosmologies in each setting.
    """
    families = [
        "shear_nla", "shear_tatt", "2x2pt_nla",
        "2x2pt_tatt", "3x2pt_nla", "3x2pt_tatt",
    ]
    settings = [
        projection_suites.NATIVE_EXTENDED_REFERENCE,
        projection_suites.NATIVE_EXTENDED_CANDIDATES[0],
        projection_suites.NATIVE_EXTENDED_FINER,
    ]
    stored_finer = {family: {} for family in families[:cached_count]}
    shared_rows = {}
    jobs = projection_suites._native_trial_jobs(
        families=families,
        settings=settings,
        size=size,
        npoints=npoints,
        stored_finer=stored_finer,
        shared_rows=shared_rows,
    )
    repeat_rows = {}
    assert jobs == projection_suites._native_trial_jobs(
        families=families,
        settings=settings,
        size=size,
        npoints=npoints,
        stored_finer=stored_finer,
        shared_rows=repeat_rows,
    )
    assert shared_rows == repeat_rows
    if npoints <= 10:
        assert {} == shared_rows
        assert jobs == projection_suites._native_trial_jobs(
            families=families,
            settings=settings,
            size=size,
            npoints=npoints,
            stored_finer=stored_finer,
        )
        return

    assert set(shared_rows) == set(families)
    assert len(jobs) == len(families) * len(settings)
    for family_index, family in enumerate(families):
        covered = []
        for rank, (start, stop) in shared_rows[family].items():
            assert 0 <= rank < size
            assert 10 <= start < stop <= npoints
            covered.extend(range(start, stop))
        assert covered == list(range(10, npoints))
        for setting_index in range(len(settings)):
            task = family_index * len(settings) + setting_index
            assert len(jobs[task]) == 1
            rank, bounds = next(iter(jobs[task].items()))
            assert 0 <= rank < size
            if family in stored_finer and setting_index == len(settings) - 1:
                assert bounds == (0, npoints)
            else:
                assert bounds == (0, 10)


def test_shared_native_fixed_cost_plan():
    """Pin one two-rank plan exactly, so the cost weights cannot drift.

    The planner balances ranks with fixed relative cost weights (a
    cached finer reference costs almost nothing and has no tail work).
    This test freezes the complete expected output for one small case:
    which rank owns each timed prefix and the exact contiguous tail
    ranges per family. A change in the weights or the assignment rule
    shows up here as a changed plan, even if the other tests' coverage
    properties still hold.
    """
    families = ["shear_nla", "3x2pt_tatt"]
    settings = [
        projection_suites.NATIVE_EXTENDED_REFERENCE,
        projection_suites.NATIVE_EXTENDED_FINER,
    ]
    shared_rows = {}
    jobs = projection_suites._native_trial_jobs(
        families=families,
        settings=settings,
        size=2,
        npoints=25,
        stored_finer={"3x2pt_tatt": {}},
        shared_rows=shared_rows,
    )
    assert jobs == [
        {1: (0, 10)},
        {1: (0, 10)},
        {0: (0, 10)},
        {0: (0, 25)},
    ]
    assert shared_rows == {
        "shear_nla": {0: (10, 16), 1: (16, 25)},
        "3x2pt_tatt": {0: (10, 15), 1: (15, 25)},
    }


@pytest.mark.parametrize("size", [1, 2, 18])
@pytest.mark.parametrize("cached_count", [0, 3, 6])
def test_shared_native_parts_reassemble(size, cached_count):
    """Check the merge of prefix and shared-tail records into whole trials.

    Each active setting sends one prefix record plus one tail record per
    rank of its family's shared split, while a cached finer trial sends
    its complete stored array; at one rank, the same rank owns prefix and
    tail. The merge and collection must produce, for every trial, vectors
    in original point order (checked through the self-identifying rows),
    the prefix timing or NaN for cached reads, and the family's one
    precision matrix.

    Arguments:
      size = number of simulated MPI ranks.
      cached_count = number of families with a stored finer reference.
    """
    families = [
        "shear_nla", "shear_tatt", "2x2pt_nla",
        "2x2pt_tatt", "3x2pt_nla", "3x2pt_tatt",
    ]
    settings = [
        projection_suites.NATIVE_EXTENDED_REFERENCE,
        projection_suites.NATIVE_EXTENDED_CANDIDATES[0],
        projection_suites.NATIVE_EXTENDED_FINER,
    ]
    points = [(seed, {"seed": seed}) for seed in range(1, 26)]
    stored_finer = {family: {} for family in families[:cached_count]}
    shared_rows = {}
    jobs = projection_suites._native_trial_jobs(
        families=families,
        settings=settings,
        size=size,
        npoints=len(points),
        stored_finer=stored_finer,
        shared_rows=shared_rows,
    )
    gathered = [[] for _ in range(size)]
    for task, job in enumerate(jobs):
        family_index, setting_index = divmod(task, len(settings))
        family = families[family_index]
        cached = family in stored_finer and setting_index == len(settings) - 1
        for rank, (start, stop) in job.items():
            gathered[rank].append(_synthetic_native_part(
                task=task,
                family=family,
                setting_index=setting_index,
                start=start,
                stop=stop,
                points=points,
                cached=cached,
            ))
        if cached:
            continue
        for rank, (start, stop) in shared_rows[family].items():
            gathered[rank].append(_synthetic_native_part(
                task=task,
                family=family,
                setting_index=setting_index,
                start=start,
                stop=stop,
                points=points,
                cached=False,
            ))
    if 1 == size:
        assert len(gathered[0]) > len(jobs)

    merged = projection_suites._merge_native_parts(
        gathered=gathered,
        jobs=jobs,
        points=points,
        families=families,
        settings=settings,
        stored_finer=stored_finer,
        shared_rows=shared_rows,
    )
    results = projection_suites._collect_native_mpi_trials(
        gathered=[merged],
        families=families,
        settings=settings,
    )
    for family_index, family in enumerate(families):
        vectors, times, precision, controls = results[family]
        assert controls == {"family": family}
        np.testing.assert_array_equal(
            precision,
            np.eye(2) * (family_index * len(settings) + 1),
        )
        for setting_index in range(len(settings)):
            task = family_index * len(settings) + setting_index
            expected = np.column_stack((
                np.full(len(points), task),
                np.arange(len(points)),
            ))
            np.testing.assert_array_equal(vectors[setting_index], expected)
            if family in stored_finer and setting_index == len(settings) - 1:
                assert np.isnan(times[setting_index])
            else:
                assert times[setting_index] == float(task + 1)


@pytest.mark.parametrize("corruption", [
    "missing", "duplicate", "task", "family", "setting_index",
    "precision_digest", "controls", "start", "stop", "grids",
    "width", "precision", "seconds",
])
def test_native_part_merge_rejects_corruption(corruption):
    """Check that every way a slice can be wrong is caught at the merge.

    Two ranks each hold one slice of one trial; each parameter value
    breaks one field of the second slice: a missing or duplicated
    record, a wrong trial identity (task, family, setting index),
    mismatched precision or controls, shifted slice bounds, a missing
    CAMB grid digest, a wrong vector width, a precision matrix from a
    slice that must not carry one, and a timing from outside the timed
    prefix. Each must raise before collection: a merge that patched over
    any of these would hand the scan silently inconsistent vectors.
    """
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
