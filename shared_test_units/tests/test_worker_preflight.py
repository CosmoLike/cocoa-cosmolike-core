"""Test the OpenMP preflight's probe files and failures without a cluster."""

import os
from pathlib import Path
import shlex
import sys

import pytest

from shared_test_units.worker_preflight import validate
from shared_test_units.worker_process import rank_cpus, run_worker


CORE = Path(__file__).resolve().parents[2]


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


def test_build_loop_retains_unique_outputs_on_resume(tmp_path):
    """Separate starts keep their probe files, and a failed build leaves none."""
    # A stand-in compiler writes a different marker per launch. This checks
    # file ownership even on machines without the Linux affinity API.
    compiler = tmp_path / "compiler.py"
    compiler.write_text("""
from pathlib import Path
import sys

output = Path(sys.argv[sys.argv.index("-o") + 1])
output.write_text(sys.argv[1])
if "failed" == sys.argv[1]:
    sys.exit(2)
""")
    directory = tmp_path / "run folder"
    directory.mkdir()
    environment = dict(os.environ)
    program = """
import sys
from shared_test_units.worker_preflight import build_loop

print(build_loop(directory=sys.argv[1]))
"""

    libraries = []
    for marker in ("first", "resume", "failed"):
        environment["C_COMPILER"] = shlex.join([sys.executable, str(compiler), marker])
        child = run_worker(
            args=[sys.executable, "-c", program, str(directory)],
            cwd=CORE,
            env=environment,
            capture_output=True,
            text=True,
        )
        if "failed" == marker:
            assert 0 != child.returncode
            assert "CalledProcessError" in child.stderr
            break
        assert 0 == child.returncode, child.stderr
        library = Path(child.stdout.strip())
        assert directory == library.parent
        assert library.is_file()
        libraries.append(library)

    assert libraries[0] != libraries[1]
    assert set(libraries) == set(directory.iterdir())
    assert "first" == libraries[0].read_text()
    assert "resume" == libraries[1].read_text()
