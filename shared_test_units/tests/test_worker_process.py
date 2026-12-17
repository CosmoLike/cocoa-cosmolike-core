"""Tests for shared_test_units/worker_process.py, the worker launcher.

What the tested code does in the pipeline
-----------------------------------------
run_worker is the suite's one way to start a child process (a worker):
test drivers use it instead of subprocess.run so that, under MPI on
Linux, every child starts with its rank's CPU set. A rank is pinned to
its CPUs through the scheduler affinity mask (the set of CPUs the
kernel may run a process on); RANK_CPUS captures that mask at import.
Code inside a worker may narrow its own mask (OpenBLAS pinning, a
one-CPU phase), and a child launched afterwards must still get the full
rank mask — then the caller's narrowed mask must be restored, or the
rest of the rank's work would run on one CPU.

Why these tests exist, and how they work
----------------------------------------
run_worker must behave exactly like subprocess.run for everything else
(environment, captured output, check=True failures, missing
executables, timeouts, nesting), so the first test checks those
semantics on every platform. The Linux-only test runs a fresh
interpreter (a string-literal program, so no package import can capture
the test runner's wider mask first), narrows the mask to one CPU, and
checks after every launch outcome — success, nonzero exit, missing
executable, timeout, a nested worker, and a fork without exec — that
the child saw the rank mask and the caller got its narrow mask back.
The program's own comments walk through those stages.

A failure points at run_worker's mask save and restore logic (or, for
the first test, at its pass-through of subprocess options).
"""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from shared_test_units.worker_process import RANK_CPUS, run_worker


CORE = Path(__file__).resolve().parents[2]


def test_subprocess_semantics(tmp_path):
    """Check that run_worker keeps subprocess.run semantics on every OS.

    The environment reaches the child, captured text output comes back,
    check=True raises CalledProcessError with the child's exit code, a
    missing executable raises FileNotFoundError, a timeout raises
    TimeoutExpired, and a worker can itself launch a worker. Test
    drivers rely on these exact behaviors when they assert on a child's
    output and return code.
    """
    environment = dict(os.environ)
    environment["COCOA_WORKER_TEST"] = "passed"
    result = run_worker(
        args=[
            sys.executable,
            "-c",
            "import os; print(os.environ['COCOA_WORKER_TEST'])",
        ],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "passed" == result.stdout.strip()

    with pytest.raises(subprocess.CalledProcessError) as failed:
        run_worker(
            args=[sys.executable, "-c", "import sys; sys.exit(7)"],
            check=True,
        )
    assert 7 == failed.value.returncode

    with pytest.raises(FileNotFoundError):
        run_worker(args=[str(tmp_path / "missing-worker")])

    with pytest.raises(subprocess.TimeoutExpired):
        run_worker(
            args=[sys.executable, "-c", "import time; time.sleep(5)"],
            timeout=0.05,
        )

    nested_code = """
import sys
from shared_test_units.worker_process import run_worker
result = run_worker(
    args=[sys.executable, "-c", "print('nested')"],
    capture_output=True,
    text=True,
    check=True,
)
print(result.stdout.strip())
"""
    nested = run_worker(
        args=[sys.executable, "-c", nested_code],
        cwd=CORE,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "nested" == nested.stdout.strip()


@pytest.mark.skipif(
    not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"),
    reason="Linux CPU affinity is unavailable",
)
def test_rank_mask_restored_across_linux_launches(tmp_path):
    """Check the Linux affinity round trip through every launch outcome.

    A fresh interpreter pins itself to two CPUs before importing the
    worker module (so RANK_CPUS captures exactly those two), then
    narrows to one CPU. Every run_worker call after that — successful,
    failing, missing, timed out, and nested — must hand the child the
    two-CPU rank mask and give the caller back its one-CPU mask. A fork
    without exec is different: it has not started a new rank, so its
    children get the narrow mask it inherited. The string-literal child
    program carries the step-by-step comments; this test only requires
    its clean exit.
    """
    if 2 > len(RANK_CPUS):
        pytest.skip("At least two allowed CPUs are needed for the affinity check")

    # The script is a fresh interpreter: no package import can capture the
    # test runner's wider mask before its two-CPU rank assignment.
    program = '''
import json
import os
import subprocess
import sys

rank = sorted(os.sched_getaffinity(0))[:2]
os.sched_setaffinity(0, rank)
os.environ["OMP_NUM_THREADS"] = "2"
from shared_test_units.worker_process import RANK_CPUS, run_worker
assert frozenset(rank) == RANK_CPUS
os.sched_setaffinity(0, {rank[0]})
one = {rank[0]}
mask_code = "import json, os; print(json.dumps(sorted(os.sched_getaffinity(0))))"
command = [sys.executable, "-c", mask_code]

fixed = run_worker(args=command, capture_output=True, text=True, check=True)
assert rank == json.loads(fixed.stdout)
assert one == os.sched_getaffinity(0)

try:
    run_worker(args=[sys.executable, "-c", "import sys; sys.exit(7)"], check=True)
except subprocess.CalledProcessError as error:
    assert 7 == error.returncode
else:
    raise AssertionError("The failed child was accepted")
assert one == os.sched_getaffinity(0)

try:
    run_worker(args=[sys.argv[1]])
except FileNotFoundError:
    pass
else:
    raise AssertionError("The missing executable was accepted")
assert one == os.sched_getaffinity(0)

try:
    run_worker(
        args=[sys.executable, "-c", "import time; time.sleep(5)"],
        timeout=0.05,
    )
except subprocess.TimeoutExpired:
    pass
else:
    raise AssertionError("The timed-out child was accepted")
assert one == os.sched_getaffinity(0)

nested_code = """
import json
import os
import sys
from shared_test_units.worker_process import run_worker
both = sorted(os.sched_getaffinity(0))
os.sched_setaffinity(0, {both[0]})
code = "import json, os; print(json.dumps(sorted(os.sched_getaffinity(0))))"
child = run_worker(
    args=[sys.executable, "-c", code],
    capture_output=True,
    text=True,
    check=True,
)
assert both == json.loads(child.stdout)
assert {both[0]} == os.sched_getaffinity(0)
print(json.dumps(both))
"""
nested = run_worker(
    args=[sys.executable, "-c", nested_code],
    capture_output=True,
    text=True,
    check=True,
)
assert rank == json.loads(nested.stdout)
assert one == os.sched_getaffinity(0)

# A fork without exec keeps the narrow mask; it has not started a new rank.
read_end, write_end = os.pipe()
fork_pid = os.fork()
if 0 == fork_pid:
    os.close(read_end)
    try:
        forked = run_worker(
            args=command,
            capture_output=True,
            text=True,
            check=True,
        )
        os.write(write_end, forked.stdout.encode())
        os._exit(0)
    except BaseException as error:
        os.write(write_end, repr(error).encode())
        os._exit(1)
os.close(write_end)
fork_output = os.read(read_end, 4096).decode()
os.close(read_end)
_, fork_status = os.waitpid(fork_pid, 0)
assert os.WIFEXITED(fork_status) and 0 == os.WEXITSTATUS(fork_status), fork_output
assert [rank[0]] == json.loads(fork_output)
assert one == os.sched_getaffinity(0)
print(json.dumps(rank))
'''
    missing = tmp_path / "missing-worker"
    completed = run_worker(
        args=[sys.executable, "-c", program, str(missing)],
        cwd=CORE,
        capture_output=True,
        text=True,
        check=False,
    )
    assert 0 == completed.returncode, completed.stdout + completed.stderr
    assert sorted(RANK_CPUS)[:2] == json.loads(completed.stdout)
