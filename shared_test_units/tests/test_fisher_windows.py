"""Run with pytest, or with mpirun -n 4 python -m mpi4py -m pytest."""

import csv
import os
from types import SimpleNamespace

import pytest

from shared_test_units.emulator import _fisher_window_checks


def _communicator():
    if "OMPI_COMM_WORLD_SIZE" in os.environ or "PMI_SIZE" in os.environ:
        from mpi4py import MPI

        return MPI.COMM_WORLD
    return None


@pytest.mark.parametrize("fault", [None, "setup", "close", "draw", "write"])
def test_fisher_window_workers(tmp_path, fault):
    """Short batches and broken workers must leave every rank able to finish."""
    comm = _communicator()
    rank = 0 if comm is None else comm.Get_rank()
    size = 1 if comm is None else comm.Get_size()
    worker = min(size - 1, 1)
    settings = SimpleNamespace(
        mpi_comm=comm,
        save_fisher_contours=True,
        use_emulator_switch=True,
        sigma8_window=(0.6, 1.0),
    )
    events = []

    class Model:
        parameterization = SimpleNamespace(derived_params=lambda: ["sigma8"])

        def logposterior(self, params_values, cached):
            events.append(params_values["s8"])
            if params_values["s8"] == -1:
                raise ValueError("retain this failed evaluation")
            return SimpleNamespace(loglike=0., derived=[params_values["s8"]])

        def close(self):
            events.append("closed")
            if "close" == fault and rank == worker:
                raise RuntimeError("injected close failure")

    def build(info):
        assert 0 == info["likelihood"]["probe"]["use_emulator"]
        if "setup" == fault and rank == worker:
            raise RuntimeError("injected setup failure")
        events.append("opened")
        return Model()

    run = SimpleNamespace(
        rank=rank,
        output=tmp_path,
        info={"likelihood": {"probe": {"use_emulator": 2}}},
        likelihood_name="probe",
        get_model=build,
    )
    path = tmp_path / "sigma8_times.tsv"
    if "write" == fault and 0 == rank:
        path.mkdir()
    values = [0.5, 1., 0.6, 1.1, -1.]
    problem = None
    try:
        with _fisher_window_checks(settings=settings, run=run, phase="broad") as check:
            if 0 == rank:
                decisions = check([{"s8": value} for value in values])
                if "draw" == fault:
                    raise RuntimeError("injected draw failure")
                last = check([{"s8": 0.85}])
    except (ValueError, RuntimeError) as error:
        problem = str(error)

    if comm is not None:
        assert comm.allgather(problem) == [problem] * size
    if fault:
        message = "Cannot report" if "write" == fault else f"injected {fault} failure"
        assert message in problem
        return

    assert problem is None
    assert 2 == run.info["likelihood"]["probe"]["use_emulator"]
    assigned = values[rank::size]
    if 0 == rank:
        assigned.append(0.85)
        assert decisions == [False, True, True, False, True]
        assert last == [True]
        with path.open() as stream:
            records = list(csv.DictReader(stream, delimiter="\t"))
        assert [int(row["rank"]) for row in records] == list(range(size))
        assert 6 == sum(int(row["evaluations"]) for row in records)
    expected = ["opened", *assigned, "closed"] if assigned else []
    assert events == expected
