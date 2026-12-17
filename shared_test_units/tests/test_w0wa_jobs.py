"""Tests for shared_test_units/w0wa_jobs.py, the w0wa job scheduler.

What the tested code does in the pipeline
-----------------------------------------
The w0wa accuracy steps evaluate several settings at 25 points each,
with very different per-point costs (a high CAMB reference costs far
more than an ordinary setting). w0wa_jobs plans that work for MPI (the
cooperating copies of the program, called ranks):

- pooled_owners assigns every (setting, row) evaluation to a rank,
  counting the one warm-up evaluation a rank pays per setting it
  touches, so the plan minimizes the real finishing time (the makespan:
  the load of the busiest rank), not just the row counts;
- evaluate_pool hands each rank its split jobs, runs the caller's
  evaluator, and returns the measured records in original job order;
- previous_references and previous_matches reuse a reference stored by
  an earlier successful run provisionally: the payload is loaded, but it
  only counts once a freshly computed anchor (vectors, precision, mask)
  matches it exactly — otherwise it is dropped and recomputed;
- prediction defers a broad-point failure: the error is raised only when
  that point's result is actually requested, so one failed broad model
  does not kill the focused results.

Why these tests exist, and how they work
----------------------------------------
A scheduling mistake wastes a cluster allocation or, worse, attaches a
result to the wrong setting; a reference reused without the anchor check
would score candidates against numbers from a different computation.
The tests drive the scheduler with toy evaluators whose vectors identify
their job and row (value, row index), a stand-in root communicator, and
a real reference-store fixture — no cosmological model is built.

A failure points at w0wa_jobs.py (or reference_store.py for the fixture
itself); the self-identifying toy vectors show any misplaced row.
"""

from pathlib import Path

import numpy as np
import pytest

from shared_test_units import reference_store
from shared_test_units import row_evaluations
from shared_test_units import w0wa_jobs


class RootComm:
    """A stand-in for an mpi4py communicator, seen from rank zero only.

    The scheduler's root rank asks a communicator for its size and rank,
    gathers error states and broadcasts results. This class answers those
    calls for a single-process test: it reports a chosen size, always
    says it is rank zero, and returns the root's own values from
    allgather and bcast. No other rank exists, so the tests simulate the
    other ranks' work themselves where they need it.
    """

    def __init__(self, size):
        """Set the number of ranks represented by this root process."""
        self.size = size

    def Get_size(self):
        """Return the represented MPI size."""
        return self.size

    def Get_rank(self):
        """Return the root rank."""
        return 0

    def allgather(self, value):
        """Return the root's error state for the toy evaluation."""
        return [value]

    def bcast(self, value, root=0):
        """Return the root's complete result."""
        return value


def _makespan(counts, weights, owners, size):
    """Compute the makespan of a plan: the load of the busiest rank.

    A rank's load counts, for every setting it touches, its assigned
    rows plus one warm-up evaluation, each at that setting's weight —
    the same cost model the scheduler optimizes. The makespan is the
    time the whole batch takes, because the batch ends when the busiest
    rank ends.
    """
    loads = [0.0] * size
    for count, weight, row_owners in zip(counts, weights, owners, strict=True):
        assert len(row_owners) == count
        for rank in set(row_owners):
            loads[rank] += (row_owners.count(rank) + 1) * weight
    return max(loads), loads


@pytest.mark.parametrize("size", [1, 2, 18])
def test_pooled_owners_cover_rows_and_ranks(size):
    """Check that the pooled plan is complete, valid and deterministic.

    Four settings of 25 rows with realistic weights (a heavy CAMB
    reference down to an ordinary setting) are planned at 1, 2 and 18
    ranks. Every row must get exactly one valid owner, every rank must
    receive some work, and planning twice must give the same assignment,
    so the run is reproducible. An idle rank would waste allocation time
    for the whole batch.
    """
    counts = [25, 25, 25, 25]
    # High CAMB and native references for 3x2pt plus shear.
    weights = [45.0, 14.0, 8.0, 7.0]
    owners = w0wa_jobs.pooled_owners(counts=counts, weights=weights, size=size)
    assert len(owners) == len(counts)
    assert all(len(group) == count for group, count in zip(owners, counts))
    assert all(type(rank) is int and 0 <= rank < size
               for group in owners for rank in group)
    makespan, loads = _makespan(counts, weights, owners, size)
    assert all(load > 0 for load in loads)
    assert makespan == max(loads)
    assert owners == w0wa_jobs.pooled_owners(
        counts=counts,
        weights=weights,
        size=size,
    )


@pytest.mark.parametrize("size", [2, 18])
def test_pooled_makespan_vs_prior_planner(size):
    """Check that the pooled planner beats the earlier per-job planner.

    The earlier planner split each setting over ranks without counting
    the per-setting warm-up a rank pays, so spreading a heavy setting
    thinly multiplied warm-ups. On the realistic mixed-reference batch,
    the pooled plan's makespan must be strictly smaller; this is the
    measured reason the pooled planner exists.
    """
    counts = [25, 25, 25, 25]
    weights = [45.0, 14.0, 8.0, 7.0]
    prior_parts = row_evaluations._plan_row_jobs(
        counts=counts,
        costs=weights,
        size=size,
    )
    prior_owners = []
    for count, parts in zip(counts, prior_parts, strict=True):
        prior_owners.append([parts[row % len(parts)] for row in range(count)])
    prior_time, _ = _makespan(counts, weights, prior_owners, size)
    pooled = w0wa_jobs.pooled_owners(counts=counts, weights=weights, size=size)
    pooled_time, _ = _makespan(counts, weights, pooled, size)
    assert pooled_time < prior_time


def _toy_evaluate(jobs, mpi_comm, root_only=False, owners=None):
    """Evaluate split jobs with toy arrays and create their temporary files."""
    if owners is not None:
        assert len(owners) == len(jobs)
        assert all(0 <= owner < mpi_comm.Get_size() for owner in owners)
    measured = []
    for job in jobs:
        rows = job["rows"]
        vectors = np.array([[job["value"], row] for row in rows], dtype=float)
        result = {
            "vectors": vectors,
            "costs": np.array([[row, row + 1] for row in rows], dtype=float),
            "mask": np.array([1, 1], dtype=np.int8),
            "precision": np.eye(2),
            "readback": np.array([1.0, 2.0]),
        }
        target = Path(job["target"])
        np.savez_compressed(target, **result)
        target.with_suffix(".json").write_text("{}")
        measured.append(result)
    return measured


def _toy_cost(job):
    """Return the fixed relative cost carried by a toy job."""
    return job["value"]


@pytest.mark.parametrize("size", [1, 2, 18])
def test_evaluate_pool_restores_jobs_and_rows(tmp_path, size):
    """Check the evaluate_pool round trip at several rank counts.

    Three jobs with distinct costs are split, evaluated by a toy
    evaluator whose vectors carry (job value, row index), and
    reassembled. The results must come back in the original job order
    with every row in place, and each job's target file must exist. A
    reordered result would attach a measurement to the wrong setting.
    """
    jobs = [
        {"target": tmp_path / "shear.npz", "rows": list(range(25)), "value": 7},
        {"target": tmp_path / "joint.npz", "rows": list(range(25)), "value": 45},
        {"target": tmp_path / "finer.npz", "rows": list(range(25)), "value": 14},
    ]
    comm = None if size == 1 else RootComm(size)
    result = w0wa_jobs.evaluate_pool(
        jobs=jobs,
        comm=comm,
        cost=_toy_cost,
        evaluate=_toy_evaluate,
        root_only=True,
    )
    assert len(result) == len(jobs)
    for job, measured in zip(jobs, result, strict=True):
        expected = np.array([[job["value"], row] for row in job["rows"]])
        np.testing.assert_array_equal(measured["vectors"], expected)
        assert Path(job["target"]).is_file()


def _reference_fixture(tmp_path):
    """Save a real reference-store entry inside a finished sibling w0wa run.

    The fixture builds two run folders: an old run whose w0wa step is
    marked successful (summary and progress files) and which holds one
    genuine store entry (vectors, a precision with one masked row, the
    mask), and a current run whose store is empty but points at the same
    committed location. The reuse tests then ask the current run to find
    the old entry.
    """
    cocoa = tmp_path / "Cocoa"
    runs = cocoa / "projects" / "lsst_y1" / "chains" / "data_vector_tests"
    old = runs / "01-old"
    current = runs / "02-current"
    old.mkdir(parents=True)
    current.mkdir()
    (old / "summary.txt").write_text("6\tw0wa_run_shear\t0\t1\n")
    (old / "progress.txt").write_text("w0wa_run_shear 0\nw0wa_run_shear 1\n")
    producer = "projects/lsst_y1/tests/data_vector/test_w0wa_accuracy.py"
    old_context = reference_store.make_context(
        path=old / "tests" / reference_store.STORE_SUBFOLDER,
        cocoa_root=cocoa,
        sources_sha256="a" * 64,
        producer=producer,
    )
    context = reference_store.make_context(
        path=current / "tests" / reference_store.STORE_SUBFOLDER,
        committed=cocoa / "projects" / "lsst_y1" / "tests"
                  / reference_store.STORE_SUBFOLDER,
        cocoa_root=cocoa,
        sources_sha256="a" * 64,
        producer=producer,
    )
    key = reference_store.reference_key(
        context=context,
        name="w0wa/shear/high",
        setting={"accuracy": 7},
        points=[{"omega_m": 0.3}, {"omega_m": 0.31}],
        physics_sha256="b" * 64,
    )
    precision = np.diag([2.0, 0.0, 3.0])
    mask = reference_store.mask_from_precision(precision=precision)
    vectors = np.array([[1.0, 0.0, 2.0], [3.0, 0.0, 4.0]])
    reference_store.save(
        context=old_context,
        key=key,
        vectors=vectors,
        precision=precision,
        mask=mask,
    )
    return context, key, vectors, precision, mask


def test_previous_references_and_anchor(tmp_path):
    """Check that a prior-run reference stays provisional until anchored.

    previous_references loads the sibling run's stored payload but must
    not list it as used yet. previous_matches then compares it with a
    freshly computed anchor (vectors, precision, mask): an exact match
    confirms the reuse, while a changed precision must drop the entry
    (entry None, previous False, a reason naming the difference) so the
    reference is recomputed. Without the anchor step, a reference from a
    run with different survey inputs could silently become the score
    target.
    """
    context, key, vectors, precision, mask = _reference_fixture(tmp_path)
    references = {"high": {"entry": None, "key": key}}
    resolved = w0wa_jobs.previous_references(
        references=references,
        store=context,
        step="w0wa_run_shear",
        comm=None,
    )
    assert resolved["high"]["previous"] is True
    assert context["used"] == []
    np.testing.assert_array_equal(resolved["high"]["entry"]["vectors"], vectors)
    anchor = {"vectors": vectors, "precision": precision, "mask": mask}
    assert w0wa_jobs.previous_matches(reference=resolved["high"], anchor=anchor)
    changed = dict(anchor)
    changed["precision"] = precision + np.eye(3)
    assert not w0wa_jobs.previous_matches(
        reference=resolved["high"],
        anchor=changed,
    )
    assert resolved["high"]["entry"] is None
    assert resolved["high"]["previous"] is False
    assert "differs" in key["reason"]


def test_previous_references_preserves_existing_and_misses(tmp_path):
    """Check that prior-run lookup never disturbs what the current run has.

    An entry the current run already resolved must pass through
    untouched (the very same object), and an entry whose computation
    sources differ from the stored one must stay a miss instead of being
    filled from the sibling. A miss with no entry also trivially passes
    previous_matches, because there is nothing to anchor.
    """
    context, key, _, _, _ = _reference_fixture(tmp_path)
    current_entry = {"current": True}
    context["sources_sha256"] = "c" * 64
    references = {
        "current": {"entry": current_entry, "key": key},
        "missing": {"entry": None, "key": dict(key)},
    }
    resolved = w0wa_jobs.previous_references(
        references=references,
        store=context,
        step="w0wa_run_shear",
        comm=None,
    )
    assert resolved["current"]["entry"] is current_entry
    assert resolved["missing"]["entry"] is None
    assert w0wa_jobs.previous_matches(
        reference=resolved["missing"],
        anchor={},
    )
    assert context["used"] == []


def test_prediction_defers_only_selected_failure():
    """Check that a deferred broad-point failure fires only when read.

    A broad model that failed is stored as a deferred error. prediction
    must return a good record unchanged and raise the stored error only
    when the failed record is actually requested, so one broken broad
    point does not abort the focused analysis that never reads it — but
    can never be used silently either.
    """
    good = {"vectors": np.ones((2, 3))}
    deferred = {"deferred_error": "broad model failed"}
    assert w0wa_jobs.prediction(good) is good
    with pytest.raises(RuntimeError, match="broad model failed"):
        w0wa_jobs.prediction(deferred)


@pytest.mark.parametrize("size", [1, 2, 18])
def test_postprocessing_shares_only_matching_quadratures(
    tmp_path,  # pytest's private output directory
    size,  # serial, small MPI run or the full Puma allocation
):
    """Check the postprocessing path through row splitting and reassembly.

    Only the first two settings may share CAMB. Changing the transfer grid,
    the global integration level, the non-Limber limit or the probe must
    give an independent calculation. Distinct row values detect a swap.
    """
    rows = list(range(25))
    jobs = []
    for index in range(6):
        native = {
            "integration_accuracy": 1 if index == 3 else 0,
            "integration_accuracy_ss": 2 if index == 1 else 1,
            "integration_accuracy_gs": 1,
            "integration_accuracy_gg": 1,
            "lmax_nonlimber": 400 if index == 4 else 225,
        }
        jobs.append({
            "probe": "shear" if index == 5 else "3x2pt",
            "rows": rows,
            "target": tmp_path / f"candidate_{index}.npz",
            "value": index + 1,
            "setting": {
                "likelihood": native,
                "camb": {"kmax": 20 if index == 2 else 10},
            },
        })
    visits = []

    def measure(
        jobs,  # split jobs in scheduling order
        mpi_comm,  # serial or toy communicator
        root_only=False,  # results are read at rank zero
        owners=None,  # assigned rank per split job
    ):
        """Simulate all ranks with integer vectors and a shared warm-up."""
        if owners is None:
            owners = [0] * len(jobs)
        written = {}
        for rank in range(size):
            work = w0wa_jobs.worker_jobs(
                jobs=jobs,
                owners=owners,
                rank=rank,
            )
            for first in work:
                assert first.get("warmup", first["rows"][-1]) == 24
                visits.extend(first["rows"])
                group = [(first["target"], first["value"])]
                for target, rule in first.get("trials", []):
                    assert first["value"] == 1
                    assert rule["integration_accuracy_ss"] == 2
                    group.append((Path(target), 2))
                for target, value in group:
                    written[target] = (value, first["rows"])
        for job in jobs:
            assert written[job["target"]] == (job["value"], job["rows"])
        return _toy_evaluate(
            jobs=jobs,
            mpi_comm=mpi_comm,
            root_only=root_only,
            owners=owners if mpi_comm is not None else None,
        )

    comm = None if size == 1 else RootComm(size)
    result = w0wa_jobs.evaluate_pool(
        jobs=jobs,
        comm=comm,
        cost=_toy_cost,
        evaluate=measure,
        root_only=True,
        post=True,
    )
    assert sorted(visits) == sorted(5 * rows)
    for index, record in enumerate(result):
        assert np.all(record["vectors"][:, 0] == index + 1)
        np.testing.assert_array_equal(record["vectors"][:, 1], rows)


def test_postprocessing_splits_the_costly_tail():
    """Check that the heavy tail settings are split over several ranks.

    Fifty cheap settings plus seven increasingly heavy ones at 18 ranks:
    with split_heavy, each of the seven heavy settings must spread its
    25 rows over at least two ranks, and the heaviest at least as widely
    as the next one. Keeping a 38x-cost setting on one rank would make
    that rank the whole batch's finishing time.
    """
    costs = [1.0] * 50 + [3.9, 9.7, 11.3, 13.1, 14.9, 19.5, 38.0]
    owners = w0wa_jobs.pooled_owners(
        counts=[25] * len(costs),
        weights=costs,
        size=18,
        split_heavy=True,
    )
    for assignment in owners[-7:]:
        assert len(set(assignment)) >= 2
    assert len(set(owners[-1])) >= len(set(owners[-2]))
