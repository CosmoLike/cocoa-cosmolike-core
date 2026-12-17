"""Tests for the OpenMP thread rules of the shared test harness.

What the tested code does in the pipeline
-----------------------------------------
The race and determinism checks only mean something at a known OpenMP
team size, so the harness enforces one: OMP_NUM_THREADS must be an
integer of at least 2 (REQUIRED_OMP_THREADS, 4, is the default a
project entry point sets when the user set nothing), it must fit inside
the MPI rank's CPU set, and every entry point that starts a race check
— harness construction, assert_omp_threads, and the own_process
decorator that reruns a test in its own interpreter — validates it
before any work. Purely serial helpers (plots, freeze, redshift
studies) must stay importable at one thread, because report-only
scripts run there.

Why these tests exist, and how they work
----------------------------------------
OMP_NUM_THREADS is read when libraries initialize, so each case runs in
a fresh Python process (run_worker) with the environment set before the
import — the suite's substitute for monkey patching. The embedded
string-literal programs construct the public harness without loading an
interface or survey data and print or raise; the outer test asserts on
the child's exit status and output. A wrongly accepted team size would
let a race test pass while exercising fewer threads than it claims.

A failure points at the thread validation in shared_test_units
(__init__/harness) or at a serial helper that grew a thread requirement.
"""

import os
from pathlib import Path
import sys
import unittest

from shared_test_units.worker_process import RANK_CPUS, run_worker

# Construct the public project object without loading an interface or data.
CONSTRUCT = """
from shared_test_units import CocoaTestHarness

def construct():
    return CocoaTestHarness(
        worker_file="tests/cocoa_test_utils.py",
        interface_module="cosmolike_example_interface",
        examples={},
        tatt_point={},
        accuracy_knobs=[],
        high_accuracy_likelihood={},
        fastpt_low_settings={},
        fastpt_high_settings={},
        fastpt_points=[],
    )
"""


class TestValidationThreads(unittest.TestCase):
    """Check the OpenMP thread count before a race test can run."""

    def run_python(
        self,
        value,    # OpenMP threads per worker, or None for the default four
        program,  # Python code to execute with this environment
    ):
        """Run program in a fresh interpreter with a chosen OMP_NUM_THREADS.

        The variable is removed from the inherited environment first, so
        value None really means "the user set nothing", and the core
        folder goes on PYTHONPATH so the child can import
        shared_test_units.
        """
        environment = dict(os.environ)
        environment.pop("OMP_NUM_THREADS", None)
        if value is not None:
            environment["OMP_NUM_THREADS"] = value
        core = Path(__file__).resolve().parents[2]
        environment["PYTHONPATH"] = str(core)
        return run_worker(
            args=[
                sys.executable,
                "-B",
                "-c",
                program,
            ],
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_default_and_override(self):
        """Check the default team, explicit overrides and the rank CPU cap.

        With no user value, the entry-point default of 4 applies; an
        explicit 2 or 6 is honored — unless it exceeds the MPI rank's
        CPU set, in which case the child must fail with a message naming
        the rank's CPUs, because a team larger than the CPU set would
        time-slice and invalidate any timing or race observation.
        """
        program = CONSTRUCT + """
import os
from shared_test_units import REQUIRED_OMP_THREADS, assert_omp_threads
# a project entry point sets the default count when the user set none
os.environ.setdefault("OMP_NUM_THREADS", REQUIRED_OMP_THREADS)
construct()
assert_omp_threads()
print(REQUIRED_OMP_THREADS)
"""
        for value, expected in [(None, "4"), ("2", "2"), ("6", "6")]:
            with self.subTest(value=value):
                result = self.run_python(value=value, program=program)
                if value is not None and RANK_CPUS is not None and int(value) > len(RANK_CPUS):
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("the rank has only CPUs", result.stderr)
                    continue
                self.assertEqual(
                    result.returncode,
                    0,
                    result.stderr,
                )
                self.assertEqual(result.stdout.strip(), expected)

    def test_invalid_count(self):
        """Check that every entry point rejects a meaningless team size.

        For each invalid value (0, 1, negative, fractional, nan, empty),
        the child calls all three entry points — harness construction,
        the direct assertion, and a test wrapped in own_process — and
        each must raise a ValueError telling the user to choose an
        integer of at least 2, before any test body runs. One thread
        cannot race with itself, so accepting 1 would make a race check
        vacuous.
        """
        program = CONSTRUCT + """
from shared_test_units import assert_omp_threads, own_process

@own_process("unused.py")
def isolated(test):
    raise AssertionError("the test body ran")

def isolated_call():
    return isolated(None)

for check in (
    construct,
    assert_omp_threads,
    isolated_call,
):
    try:
        check()
    except ValueError as error:
        assert "choose an integer >= 2" in str(error), str(error)
    else:
        raise AssertionError("the invalid worker count was accepted")
"""
        for value in [
            "0",
            "1",
            "-1",
            "2.5",
            "nan",
            "",
        ]:
            with self.subTest(value=value):
                result = self.run_python(value=value, program=program)
                self.assertEqual(
                    result.returncode,
                    0,
                    result.stderr,
                )

    def test_serial_helpers(self):
        """Check that the serial helper modules import at one thread.

        Plotting, covariance, freeze and redshift-study helpers run in
        report-only scripts where OMP_NUM_THREADS is 1. Importing them
        must not trigger the race-check validation; a stray harness
        import in one of these modules would break every serial script.
        """
        program = """
import shared_test_units.covariance
import shared_test_units.redshift_cache
import shared_test_units.redshift_figures
import shared_test_units.redshift_study
import shared_test_units.redshift
import shared_test_units.figures
import shared_test_units.freeze
import shared_test_units.suites
"""
        result = self.run_python(value="1", program=program)
        self.assertEqual(
            result.returncode,
            0,
            result.stderr,
        )


if "__main__" == __name__:
    unittest.main()
