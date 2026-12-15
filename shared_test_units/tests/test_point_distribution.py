"""Order, completeness and group ownership in the MPI accuracy checks.

The accuracy run distributes work across MPI ranks in groups: all tests
sharing one class setup stay on one rank, and the per-point native rows
are split and reassembled. These unit tests check the assignment
arithmetic with plain lists and arrays; no cosmological model is built.
"""

import numpy as np
import pytest

from shared_test_units.mpi_pytest import class_owners
from shared_test_units.projection_suites import (
    _collect_focused_native_rows,
    _native_array_digest,
)
from shared_test_units.row_evaluations import (
    _join_row_jobs,
    _plan_row_jobs,
    evaluate_row_jobs,
)


class FakeComm:
    """Supply rank-zero collectives for a local row-placement check."""

    def __init__(self, size):
        self.size = size

    def Get_size(self):
        return self.size

    def Get_rank(self):
        return 0

    def allgather(self, value):
        return [value] + [None] * (self.size - 1)


@pytest.mark.parametrize("size", [1, 2, 18])
def test_paired_row_owners_keep_sparse_ids_and_timing_pairs(size, tmp_path):
    """Every sparse row keeps its owner and original order in both settings."""
    sparse_ids = [100 + 19 * index for index in range(25)]
    row_ids = sparse_ids[::2] + sparse_ids[1::2]
    owners = [row_id % size for row_id in row_ids]
    jobs = [
        dict(rows=row_ids, target=tmp_path / "post.npz"),
        dict(rows=row_ids, target=tmp_path / "mcmc.npz"),
    ]
    visited = {"post": [], "mcmc": []}

    def run_jobs(jobs, mpi_comm, root_only=False, owners=None):
        assert root_only
        assert mpi_comm.Get_size() == size
        if owners is None:
            owners = [0] * len(jobs)
        results = []
        for job, rank in zip(jobs, owners, strict=True):
            setting = "post" if job["target"].stem.startswith("post") else "mcmc"
            offset = 100 if "post" == setting else 200
            rows = job["rows"]
            for row_id in rows:
                visited[setting].append((row_id, rank))
            result = dict(
                vectors=np.array([[row_id + offset, -row_id] for row_id in rows]),
                costs=np.array([[row_id + offset, row_id + 1] for row_id in rows]),
                mask=np.ones(2),
                precision=np.eye(2),
                readback=setting,
            )
            np.savez_compressed(job["target"], **result)
            job["target"].with_suffix(".json").write_text("{}")
            results.append(result)
        return results

    results = evaluate_row_jobs(
        jobs=jobs,
        mpi_comm=FakeComm(size),
        run_jobs=run_jobs,
        row_owners=[owners, owners],
        root_only=True,
    )
    expected_visits = sorted(zip(row_ids, owners))
    for setting, result in zip(("post", "mcmc"), results, strict=True):
        assert sorted(visited[setting]) == expected_visits
        offset = 100 if "post" == setting else 200
        expected_vectors = np.array([[row_id + offset, -row_id] for row_id in row_ids])
        expected_costs = np.array([[row_id + offset, row_id + 1] for row_id in row_ids])
        np.testing.assert_array_equal(result["vectors"], expected_vectors)
        np.testing.assert_array_equal(result["costs"], expected_costs)
    assert visited["post"] == visited["mcmc"]
    assert {rank for _, rank in visited["post"]} == set(range(size))


@pytest.mark.parametrize(
    "row_owners,costs,match",
    [
        ([], None, "one rank list per job"),
        ([[0, 1]], [1], "no cost weights"),
        ([[0]], None, "assign one rank per timing row"),
        ([[0, -1]], None, "must be in"),
        ([[0, 2]], None, "must be in"),
        ([[0, True]], None, "must be in"),
        ([[0, 1.0]], None, "must be in"),
    ],
)
def test_paired_row_owners_reject_invalid_input(row_owners, costs, match, tmp_path):
    """Invalid owner counts and rank types fail before the runner starts."""
    def run_jobs(jobs, mpi_comm, root_only=False):
        pytest.fail("Invalid owner lists must not start an evaluation")

    jobs = [dict(rows=[3, 7], target=tmp_path / "test.npz")]
    with pytest.raises(ValueError, match=match):
        evaluate_row_jobs(
            jobs=jobs,
            mpi_comm=FakeComm(2),
            run_jobs=run_jobs,
            row_owners=row_owners,
            costs=costs,
        )


@pytest.mark.parametrize("bad_field", ["vectors", "costs"])
def test_paired_row_owners_reject_wrong_result_shape(bad_field, tmp_path):
    """A malformed split result cannot be joined into a complete bank."""
    def run_jobs(jobs, mpi_comm, root_only=False, owners=None):
        assert root_only
        assert owners == [0, 1]
        results = []
        for job in jobs:
            result = dict(
                vectors=np.ones((1, 2)),
                costs=np.ones((1, 2)),
                mask=np.ones(2),
                precision=np.eye(2),
                readback="setting",
            )
            if not results:
                result[bad_field] = np.ones((1, 3))
            results.append(result)
        return results

    jobs = [dict(rows=[3, 7], target=tmp_path / "test.npz")]
    with pytest.raises(RuntimeError, match=bad_field):
        evaluate_row_jobs(
            jobs=jobs,
            mpi_comm=FakeComm(2),
            run_jobs=run_jobs,
            row_owners=[[0, 1]],
            root_only=True,
        )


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
    """Each shared-setup group has one owner, even for nonadjacent methods."""
    parents = list(range(23)) + [0, 4, 0, 12]
    owners = class_owners(parents=parents, size=18)
    assert set(owners) == set(range(18))
    for index, group in enumerate(parents):
        assert owners[index] == owners[parents.index(group)]
