"""Tests for the MPI placement of the non-Limber bias study.

What the tested code does in the pipeline
-----------------------------------------
BiasStudy (shared_test_units/nonlimber_bias.py) measures how the galaxy
bias parameters respond to the choice of non-Limber engine. Its stages
run whole jobs — one model build plus its predictions per job — and
write archives: step_stage computes the quadratic stencils around the
bias center (quadratic_stencils.npz), and radial_stage compares the
FKEM and low-rank SVD engines along radial directions
(radial_comparison.npz). Under MPI (several cooperating copies of the
program, the ranks), each job goes to one rank and rank zero gathers
and writes the archives.

Why these tests exist, and how they work
----------------------------------------
The distributed run must be indistinguishable from the serial one: the
same ordered arrays and byte-identical JSON reports, with surplus ranks
building no model, and a worker failure must reach rank zero as an
error naming the rank instead of a silently incomplete archive. The
tests subclass BiasStudy with an analytic two-bin prediction (a
polynomial in the bias values, offset by engine mode and boost, so
every number is checkable), a context-manager model stand-in, and a
stand-in communicator whose ranks run sequentially in one process. No
CosmoLike model is built.

A failure points at the stage methods or the gather logic of
nonlimber_bias.py; the serial-versus-distributed comparison shows what
diverged.
"""

import numpy as np

from shared_test_units.nonlimber_bias import BiasStudy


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
    engine-dependent offset — a polynomial whose exact values make any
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
