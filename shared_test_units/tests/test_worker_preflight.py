"""Test the Linux preflight's rejection paths without a cluster allocation."""

import pytest

from shared_test_units.worker_preflight import validate
from shared_test_units.worker_process import rank_cpus


@pytest.mark.parametrize("runtime", [
    "libgomp.so.1",
    "libgomp-1234.so.1.0.0",
    "libomp.so.5",
    "libiomp5.so",
])
def test_native_runtime_before_capture(runtime):
    """An OpenMP runtime loaded before the rank mask is unsafe even with five CPUs."""
    with pytest.raises(RuntimeError, match="before CosmoLike, CAMB or EE2"):
        rank_cpus(
            maps=f"1000-2000 r-xp 0 01:01 42 /env/lib/{runtime}\n",
            cpus=range(5),
            requested="5",
        )


def test_rank_capacity():
    """A pthreads BLAS does not bind the rank. A one-CPU rank cannot host five threads."""
    maps = "1000-2000 r-xp 0 01:01 42 /env/lib/libopenblas-0.3.29-pthreads.so"
    cpus = {1, 5, 9, 13, 17}
    assert cpus == rank_cpus(maps=maps, cpus=cpus, requested="5")
    with pytest.raises(RuntimeError, match="OMP_NUM_THREADS=5"):
        rank_cpus(maps=maps, cpus={1}, requested="5")


def _row(rank):
    """Give each of 18 simulated ranks its own five physical cores."""
    cpus = list(range(rank * 5, rank * 5 + 5))
    results = {"CosmoLike": {"ratio": 4.6}, "CAMB": {"ratio": 4.0}}
    return dict(
        cpus=cpus,
        cores=[str(cpu) for cpu in cpus],
        child=dict(cpus=cpus.copy(), results=results),
    )


def test_worker_verdict():
    """Check the exact CPU/wall boundary and reject overlapping or lost CPUs."""
    rows = [_row(rank) for rank in range(18)]
    assert not validate(rows=rows, threads=5)
    rows[1]["child"]["cpus"] = [5]
    rows[2]["cores"][0] = "0"
    rows[3]["child"]["results"]["CAMB"]["ratio"] = 3.99999
    rows[4]["child"]["results"]["CosmoLike"]["ratio"] = float("nan")
    rows[5] = {"error": "worker exited"}
    errors = validate(rows=rows, threads=5)
    assert 5 == len(errors)
    for rank, message in enumerate(("child CPUs", "exclusive cores", "CAMB",
                                    "CosmoLike", "worker exited"), start=1):
        assert f"rank {rank} " in errors[rank-1]
        assert message in errors[rank-1]
