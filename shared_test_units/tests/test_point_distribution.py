"""Order, completeness and fixture ownership in the MPI accuracy checks."""

import numpy as np
import pytest

from shared_test_units.mpi_pytest import class_owners
from shared_test_units.projection_suites import (
    _collect_focused_native_rows,
    _native_array_digest,
)
from shared_test_units.row_evaluations import _join_row_jobs, _plan_row_jobs


@pytest.mark.parametrize("size", [1, 2, 18, 30])
def test_focused_native_order(size):
    """No 25-point row may be dropped or swapped on uneven rank counts."""
    precision = np.eye(3)
    vectors = np.arange(75.).reshape(25, 3)
    parts = []
    for rank in range(size):
        result = None
        if rank < len(vectors):
            result = (vectors[rank::size], 0.5, _native_array_digest(precision))
        parts.append((None, result))
    restored, seconds, actual = _collect_focused_native_rows(
        gathered=parts, count=len(vectors), precision=precision,
    )
    assert vectors.tobytes() == restored.tobytes()
    np.testing.assert_array_equal(actual, precision)
    assert 0.5 == seconds


def test_focused_native_failures():
    """A worker failure, missing row or different precision invalidates the trial."""
    precision = np.eye(2)
    good = (None, (np.ones((1, 2)), 1., _native_array_digest(precision)))
    for bad, error in (
        (("rank 1 failed", None), RuntimeError),
        ((None, None), ValueError),
        ((None, (np.ones((1, 2)), 1., "changed")), ValueError),
    ):
        with pytest.raises(error):
            _collect_focused_native_rows(
                gathered=[good, bad], count=2, precision=precision,
            )


def test_row_jobs():
    """Join the same numerical controls and the original timing pairs per row."""
    rows = list(range(25))
    vectors = np.arange(75.).reshape(25, 3)
    costs = np.arange(50.).reshape(25, 2)
    measured = []
    groups = []
    for rank in range(18):
        indices = rows[rank::18]
        groups.append((indices, rank))
        measured.append(dict(vectors=vectors[indices], costs=costs[indices],
                             mask=np.ones(3), precision=np.eye(3), readback="setting"))
    inputs = dict(jobs=[dict(rows=rows, target="test")], groups=[groups],
                  measured=measured)
    result, = _join_row_jobs(**inputs)
    np.testing.assert_array_equal(vectors, result["vectors"])
    np.testing.assert_array_equal(costs, result["costs"])
    measured[1]["readback"] = "changed"
    with pytest.raises(ValueError, match="readback"):
        _join_row_jobs(**inputs)


@pytest.mark.parametrize("size", [1, 2, 18])
def test_row_job_plan(size):
    """The weighted plan covers each 25-point bank on valid worker ranks.

    The six unequal costs exercise worker reuse at one and two ranks and
    weighted splitting when all 18 ranks can work at once.

    Arguments:
      size = available MPI rank count.
    """
    counts = [25] * 6
    costs = [1, 1, 1, 5, 15, 45]
    plan = _plan_row_jobs(counts=counts, costs=costs, size=size)
    assert plan == _plan_row_jobs(counts=counts, costs=costs, size=size)
    assert len(plan) == len(counts)
    used = set()
    for count, ranks in zip(counts, plan, strict=True):
        assert 1 <= len(ranks) <= min(size, count)
        assert len(ranks) == len(set(ranks))
        for rank in ranks:
            assert 0 <= rank < size
            used.add(rank)
        restored_indices = []
        for part in range(len(ranks)):
            restored_indices.extend(range(part, count, len(ranks)))
        assert sorted(restored_indices) == list(range(count))
    assert used == set(range(size))
    if 18 == size:
        assert len(plan[-1]) > len(plan[0])


def test_row_job_plan_splits_heavy_job_among_many_banks():
    """A costly reference bank gets several workers when jobs outnumber ranks.

    The final bank dominates the 20 cheap banks, so assigning one rank per
    job would leave the reference needlessly serial.
    """
    counts = [25] * 21
    costs = [1] * 20 + [1000]
    plan = _plan_row_jobs(counts=counts, costs=costs, size=18)
    assert len(plan) == len(counts)
    for ranks in plan:
        assert ranks
    assert len(plan[-1]) > 1
    assert len(plan[-1]) == len(set(plan[-1]))


def test_row_job_plan_caps_short_banks():
    """A bank never gets more worker parts than it has point rows."""
    counts = [1, 2, 25]
    costs = [1, 1, 1]
    plan = _plan_row_jobs(counts=counts, costs=costs, size=18)
    for count, ranks in zip(counts, plan, strict=True):
        assert 1 <= len(ranks) <= count


def test_row_jobs_restore_interleaved_parts():
    """The join returns complete banks in job order when parts arrive mixed.

    Distinct vectors, costs and readback labels make a cross-bank swap visible.
    """
    first_vectors = np.arange(15.).reshape(5, 3)
    second_vectors = np.arange(100., 109.).reshape(3, 3)
    first_costs = np.arange(10.).reshape(5, 2)
    second_costs = np.arange(20., 26.).reshape(3, 2)
    jobs = [
        dict(rows=list(range(5)), target="first"),
        dict(rows=list(range(3)), target="second"),
    ]
    groups = [
        [([0, 2, 4], 1), ([1, 3], 3)],
        [([0, 2], 0), ([1], 2)],
    ]
    measured = []
    for vectors, costs, indices, readback in (
        (second_vectors, second_costs, [0, 2], "second"),
        (first_vectors, first_costs, [0, 2, 4], "first"),
        (second_vectors, second_costs, [1], "second"),
        (first_vectors, first_costs, [1, 3], "first"),
    ):
        measured.append(dict(
            vectors=vectors[indices], costs=costs[indices],
            mask=np.ones(3), precision=np.eye(3), readback=readback,
        ))
    first, second = _join_row_jobs(jobs=jobs, groups=groups, measured=measured)
    np.testing.assert_array_equal(first["vectors"], first_vectors)
    np.testing.assert_array_equal(first["costs"], first_costs)
    np.testing.assert_array_equal(second["vectors"], second_vectors)
    np.testing.assert_array_equal(second["costs"], second_costs)


@pytest.mark.parametrize("indices", [[1, 2], [1], [1, -1]])
def test_row_jobs_reject_corrupt_placement(indices):
    """Repeated, missing or negative positions cannot produce a complete bank.

    Arguments:
      indices = claimed positions for the second result part.
    """
    rows = list(range(4))
    vectors = np.arange(8.).reshape(4, 2)
    costs = np.arange(8.).reshape(4, 2)
    measured = []
    for part_indices in ([0, 2], indices):
        measured.append(dict(
            vectors=vectors[part_indices], costs=costs[part_indices],
            mask=np.ones(2), precision=np.eye(2), readback="setting",
        ))
    groups = [[([0, 2], 0), (indices, 1)]]
    with pytest.raises(ValueError):
        _join_row_jobs(
            jobs=[dict(rows=rows, target="test")],
            groups=groups,
            measured=measured,
        )


def test_fixture_ownership():
    """Each fixture has one owner, even for nonadjacent methods."""
    parents = list(range(23)) + [0, 4, 0, 12]
    owners = class_owners(parents=parents, size=18)
    assert set(owners) == set(range(18))
    for index, group in enumerate(parents):
        assert owners[index] == owners[parents.index(group)]
