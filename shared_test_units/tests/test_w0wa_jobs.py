"""Check pooled w0wa row placement and provisional prior-run references."""

from pathlib import Path

import numpy as np
import pytest

from shared_test_units import reference_store
from shared_test_units import row_evaluations
from shared_test_units import w0wa_jobs


class RootComm:
    """Supply the rank-zero MPI calls needed by the row scheduler."""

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
    """Count one warm-up plus each assigned row for each rank and setting."""
    loads = [0.0] * size
    for count, weight, row_owners in zip(counts, weights, owners, strict=True):
        assert len(row_owners) == count
        for rank in set(row_owners):
            loads[rank] += (row_owners.count(rank) + 1) * weight
    return max(loads), loads


@pytest.mark.parametrize("size", [1, 2, 18])
def test_pooled_owners_cover_rows_and_ranks(size):
    """Every row has an owner and the realistic work keeps all ranks busy."""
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
    """Warm-up-aware pooled placement shortens the mixed-reference batch."""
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
    """A toy evaluator receives split work and returns original job order."""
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
    """Save a genuine reference in a successful sibling w0wa run."""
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
    """A real stored payload is provisional until the fresh anchor matches."""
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
    """Current hits stay in place and a source mismatch remains a miss."""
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
    """An unused broad error is inert until its result is requested."""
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
    """An extra high-order rule must not leave one rank with all 25 rows."""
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
