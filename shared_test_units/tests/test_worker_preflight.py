"""Tests for shared_test_units/worker_preflight.py, the OpenMP preflight.

What the tested code does in the pipeline
-----------------------------------------
Before a long MPI run, the preflight proves that every rank really can
run its OpenMP team: rank_cpus checks that no OpenMP runtime was loaded
before the rank's CPU mask was captured (a runtime that started earlier
pinned its threads to the wrong mask) and that the mask holds enough
CPUs for the requested team; build_loop compiles a small probe library
into the run folder, one per launch, so resumed runs keep their own
probes; and validate reads the per-rank probe results (which CPUs the
child saw, which cores are exclusive, and the measured CosmoLike and
CAMB CPU-to-wall ratios) and returns one error per broken rank.

Why these tests exist, and how they work
----------------------------------------
A failed preflight condition does not crash a run — it quietly turns an
18-rank allocation into time-sliced noise, and every timing taken
afterwards lies. The tests feed synthetic /proc/self/maps lines (the
OpenMP runtimes under their real file names, and a pthreads OpenBLAS
that must not count as one), synthetic rank rows with one broken field
each, and a stand-in compiler script, so no cluster, affinity API or
real compiler is needed. The verdict test pins the exact ratio
boundary: 4.0 passes for a five-thread team and 3.99999 fails, and a
NaN ratio fails.

A failure points at rank_cpus, validate or build_loop.
"""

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
    """Check that a preloaded OpenMP runtime is refused, whatever the CPUs.

    The four file names are the GNU, versioned GNU, LLVM and Intel
    OpenMP runtimes as they appear in /proc/self/maps. If one is mapped
    before the rank mask is captured, its thread pool was created under
    the wrong mask, so rank_cpus must raise even though five CPUs are
    available — the message names the libraries that must load later.
    """
    with pytest.raises(RuntimeError, match="before CosmoLike, CAMB or EE2"):
        rank_cpus(
            maps=f"1000-2000 r-xp 0 01:01 42 /env/lib/{runtime}\n",
            cpus=range(5),
            requested="5",
        )


def test_rank_capacity():
    """Check the capacity rule and the pthreads OpenBLAS exception.

    A pthreads build of OpenBLAS maps a similar library name but owns no
    OpenMP thread pool, so it must not trigger the preload refusal: the
    five-CPU rank passes and returns its mask. The same maps on a
    one-CPU rank must be refused for a five-thread request, naming
    OMP_NUM_THREADS — five threads on one CPU would time-slice.
    """
    maps = "1000-2000 r-xp 0 01:01 42 /env/lib/libopenblas-0.3.29-pthreads.so"
    cpus = {1, 5, 9, 13, 17}
    assert cpus == rank_cpus(maps=maps, cpus=cpus, requested="5")
    with pytest.raises(RuntimeError, match="OMP_NUM_THREADS=5"):
        rank_cpus(maps=maps, cpus={1}, requested="5")


def _row(rank):
    """Build one healthy rank row: five exclusive cores and passing ratios.

    The ratios imitate the probe's measurement of CPU seconds per wall
    second; 4.6 and 4.0 both clear the five-thread boundary of 4.0, so
    a test breaks exactly the field it wants to see rejected.
    """
    cpus = list(range(rank * 5, rank * 5 + 5))
    results = {"CosmoLike": {"ratio": 4.6}, "CAMB": {"ratio": 4.0}}
    return dict(
        cpus=cpus,
        cores=[str(cpu) for cpu in cpus],
        child=dict(cpus=cpus.copy(), results=results),
    )


def test_worker_verdict():
    """Check every per-rank verdict with one broken field at a time.

    Eighteen healthy rows pass with no errors. Then five rows each break
    one condition: a child that lost its CPUs, two ranks claiming the
    same exclusive core, a CAMB ratio just under the boundary (3.99999
    against 4.0 — the comparison must be exact, not rounded), a NaN
    CosmoLike ratio, and a worker that exited. validate must return
    exactly one error per broken rank, naming the rank and the condition.
    """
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
    """Check probe-file ownership across launches and the failed-build path.

    A stand-in compiler script writes a per-launch marker instead of
    compiling, so this runs on machines without the Linux affinity API.
    Two successful launches must produce two distinct probe libraries in
    the run folder, each holding its own marker (a resumed run must not
    overwrite the first run's probe), and a failing compiler must raise
    without leaving a third file behind.
    """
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
