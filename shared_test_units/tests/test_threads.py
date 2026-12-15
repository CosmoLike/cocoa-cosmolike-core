"""Check OpenMP thread selection and independent serial imports in fresh processes."""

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
        """Honor explicit teams that fit the rank and refuse oversized ones."""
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
        """Reject invalid OpenMP thread counts at each race-check entry point."""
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
        """Loading standalone plots, forecasts and redshift checks permits one thread."""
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
