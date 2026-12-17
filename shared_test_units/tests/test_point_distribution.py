"""Tests for the row-level MPI distribution of the accuracy checks.

What the tested code does in the pipeline
-----------------------------------------
Several accuracy steps evaluate "banks" of rows — one bank is the full
set of parameter points one job evaluates, usually 25 — under MPI, the
mode where several copies of the program (ranks) share the work. The
helpers under test split each bank's rows over ranks and put the pieces
back together:

- _plan_row_jobs decides how many worker ranks each bank gets, from its
  relative cost (an expensive reference bank gets many workers, a cheap
  one few);
- evaluate_row_jobs runs the caller's job runner on the split work,
  optionally with explicit per-row owners so two paired settings time
  the same row on the same rank;
- _join_row_jobs reassembles the measured pieces into complete banks in
  original row order;
- _collect_focused_native_rows restores the focused native rows that
  ranks computed in strides;
- class_owners (mpi_pytest) keeps every test sharing one expensive class
  setup on a single rank, so the setup is built once.

Why these tests exist, and how they work
----------------------------------------
Reassembly is where silent corruption can enter: a swapped or dropped
row attaches a Delta chi^2 score or a timing to the wrong point, and the
selection built on those scores goes wrong without any error message.
The tests therefore use synthetic vectors whose values encode their own
row identity, drive the helpers with a stand-in communicator, and check
both the happy path (complete banks in order, at several rank counts)
and every refusal (invalid owner lists, malformed result shapes, failed
workers, repeated or missing row positions, mismatched precision or
readback). No cosmological model is built.

A failure points at row_evaluations.py, projection_suites.py or
mpi_pytest.py; the self-identifying values show which row moved.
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
    """A stand-in for an mpi4py communicator, answering as rank zero.

    It reports a chosen size, says it is rank zero, and returns an
    allgather where only rank zero contributed. The tests simulate the
    other ranks' evaluations themselves, so the row placement logic can
    run in one process without launching MPI.
    """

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
    """Check that explicit row owners pair two settings row by row.

    Two jobs (a postprocessing and an MCMC setting) evaluate the same
    sparse row ids with the same owner list, so each row's cost pair is
    measured on one rank. The toy runner records who visited what and
    returns vectors that encode the row id; the test checks that both
    settings visited identical (row, rank) pairs, that every rank
    worked, and that the joined vectors and costs sit in the original
    sparse order. A broken pairing would compare timings taken on
    different machines.
    """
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
    """Check that a broken owner list is refused before any evaluation.

    Each parametrized case breaks the owner input differently: the wrong
    number of lists, missing cost weights, too few owners for the rows,
    and ranks that are negative, out of range, or not plain integers
    (True and 1.0 both look like valid indices but hide type mistakes).
    The toy runner fails the test if it is ever called: validation must
    come first, because a half-started evaluation leaves partial files.
    """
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
    """Check that a wrong-shaped partial result stops the join.

    One of the two split results returns vectors (or costs) with the
    wrong width. The join must raise an error naming the bad field
    instead of broadcasting or truncating it into a bank that looks
    complete but holds misaligned numbers.
    """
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
    """Check the strided reassembly of the focused native rows.

    Each rank computed rows rank, rank + size, rank + 2 size, ...; with
    more ranks than rows, some ranks contributed nothing. The restore
    must give back the 25 rows bitwise in original order, the one timing,
    and the precision whose digest every part carried. The sizes 1, 2,
    18 and 30 cover serial, split, uneven and idle-rank cases.
    """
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
    """Check that the focused-row restore refuses damaged contributions.

    Three broken second parts in turn: a rank that reported a failure, a
    rank that contributed nothing although rows are missing, and a rank
    whose precision digest differs from the others. Each must raise;
    patching around any of them would score focused points against rows
    computed under different conditions or not at all.
    """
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
    """Check the join of one bank computed in strides by 18 ranks.

    Every part carries the same mask, precision and readback (the
    numerical controls the worker actually used); the join must restore
    vectors and cost pairs in original row order, and must refuse a part
    whose readback differs — such a part ran under other controls and its
    rows cannot be mixed into the bank.
    """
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
    """Check the structure of the weighted bank plan at several rank counts.

    Six banks with costs from 1 to 45 are planned. Each bank must get
    between one and min(size, rows) distinct, valid worker ranks whose
    strides cover every row exactly once; every rank must be used; the
    plan must be deterministic; and at 18 ranks the most expensive bank
    must get more workers than a cheap one — cost, not position, decides
    the split.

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
    """Check that a dominant bank is split even when jobs outnumber ranks.

    Twenty-one banks share 18 ranks, and the last bank costs a thousand
    times the others. A planner that simply assigned one rank per job
    would leave that reference bank serial while cheap banks finish and
    idle; the plan must give it several distinct workers.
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
    """Check that a bank never gets more workers than it has rows.

    A one-row bank can only be computed by one rank; handing it more
    workers would create empty parts that the join would then have to
    treat as missing contributions. The cap is per bank, so the 25-row
    bank may still use many ranks.
    """
    counts = [1, 2, 25]
    costs = [1, 1, 1]
    plan = _plan_row_jobs(counts=counts, costs=costs, size=18)
    for count, ranks in zip(counts, plan, strict=True):
        assert 1 <= len(ranks) <= count


def test_row_jobs_restore_interleaved_parts():
    """Check the join when two banks' parts arrive interleaved.

    The measured list mixes parts of the two banks in gather order, not
    job order. The join must sort every part back to its own bank and
    row positions; the two banks use distinct value ranges and readback
    labels, so a cross-bank swap or a misplaced row would change the
    compared arrays.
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
    """Check that corrupt claimed row positions stop the join.

    The second part claims positions that duplicate an existing row,
    leave a row missing, or are negative. Each must raise: a bank with a
    silently repeated or absent row would carry one point's prediction
    under another point's name.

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
    """Check that tests sharing one class setup land on one rank.

    Expensive pytest class fixtures (a loaded model) must be built once:
    every test whose parent group is the same, even when the group's
    members are not adjacent in the list, must get the same owner rank,
    and all 18 ranks must still receive work. Splitting a group would
    rebuild the fixture on every rank that holds a member.
    """
    parents = list(range(23)) + [0, 4, 0, 12]
    owners = class_owners(parents=parents, size=18)
    assert set(owners) == set(range(18))
    for index, group in enumerate(parents):
        assert owners[index] == owners[parents.index(group)]
