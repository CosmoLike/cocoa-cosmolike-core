"""Tests for the MPI job boundaries of the stage-3 pytest suites.

What the tested code does in the pipeline
-----------------------------------------
Stage 3 runs the accuracy and baryon unittest suites under MPI (several
cooperating copies of the program, the ranks). mpi_pytest._job assigns
each collected test method a grouping key and a cost weight, and
class_owners places the groups on ranks: methods that share one
expensive class setup (a loaded model) stay together unless the split
mode deliberately partitions individual refinements, and heavier groups
are placed first so cheap tests cannot crowd them out. The suites under
test come from shared_test_units/suites.py (accuracy_suite,
baryon_accuracy_suite).

Why these tests exist, and how they work
----------------------------------------
The invariant is: whatever the rank count and split mode, every
refinement runs exactly once, each on a rank that built its own
class-level setup. The _Predictions stand-in replaces the project
harness: it writes a marker file in place of the ordinary prediction
and asserts that every later refinement on that rank reads exactly that
marker, which catches a refinement running on a rank whose setup
belongs to another example. The test then simulates every rank in one
process and compares the multiset of executed calls with the serial
run. No cosmological model is constructed.

A failure points at _job or class_owners in mpi_pytest.py, or at the
suite factories in suites.py.
"""

import os
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import unittest

import pytest

from shared_test_units.mpi_pytest import _job, class_owners
from shared_test_units.suites import accuracy_suite, baryon_accuracy_suite


class _Predictions:
    """A stand-in for the project harness that verifies setup ownership.

    The real harness computes an ordinary prediction per (example,
    alignment) pair and then refines it control by control. This
    stand-in writes the pair's name into the reference file instead of a
    vector, and every refinement asserts it reads back exactly that
    name: a refinement scheduled onto a rank that prepared a different
    example's setup fails immediately. It records every call so the
    tests can compare serial and distributed execution call by call.
    """

    ACCURACY_KNOBS = [(f"control {n}", {}, {}) for n in range(8)]

    def __init__(self):
        """Track the jobs actually invoked, including full-accuracy comparisons."""
        self.calls = []

    def require_cocoa_environment(self):
        """Synthetic predictions need no native libraries."""

    def verify_frozen(self):
        """The synthetic vectors use no input files."""

    def _run_isolated(
        self,
        function,  # name of the requested evaluation
        example,  # frozen configuration
        tatt,  # alignment choice
        reference_path,  # ordinary vector for the current rank
        high_accuracy=False,  # all controls raised
        knob=None,  # single control raised
    ):
        """Keep a stand-in for the ordinary prediction in the real scratch folder."""
        assert function == "prediction"
        path = Path(reference_path)
        key = f"{example}/{tatt}"
        if not high_accuracy and knob is None:
            assert not path.exists()
            path.write_text(key)
            return
        assert path.read_text() == key
        self.calls.append((key, knob))
        return 0.

    def baryon_accuracy_delta(
        self,
        baryon,  # feedback prescription
        knob=None,  # single refinement or all raised
    ):
        """Track both the model and its refinement."""
        self.calls.append((baryon, knob))
        return 0.


def _cases(
    predictions,  # synthetic project harness
    split,  # use the MPI selectors
):
    """Build the serial or distributed unittest roster, restoring the environment."""
    previous = os.environ.get("COCOA_MPI_CLASSES")
    os.environ["COCOA_MPI_CLASSES"] = "1" if split else "0"
    try:
        accuracy = accuracy_suite(
            u=predictions,
            name="TestAccuracy",
            checks=[
                ("test_a1", "A1", "shear", False, "NLA"),
                ("test_a2", "A2", "shear", True, "TATT"),
            ],
            knob_scan=("shear", "joint"),
        )
        return accuracy, baryon_accuracy_suite(u=predictions)
    finally:
        if previous is None:
            del os.environ["COCOA_MPI_CLASSES"]
        else:
            os.environ["COCOA_MPI_CLASSES"] = previous


def _evaluate(
    size,  # simulated ranks
    split,  # partition individual refinements
):
    """Run each assigned method with its rank's own class-level setup."""
    predictions = _Predictions()
    jobs = []
    keys = []
    weights = []
    for cls in _cases(predictions=predictions, split=split):
        parent = SimpleNamespace(name=cls.__name__, nodeid=cls.__name__)
        for name in unittest.defaultTestLoader.getTestCaseNames(cls):
            item = SimpleNamespace(
                parent=parent,
                nodeid=f"{parent.name}::{name}",
                cls=cls,
                obj=getattr(cls, name),
            )
            key, cost = _job(item)
            jobs.append((cls, name))
            keys.append(key)
            weights.append(cost)

    owners = class_owners(
        parents=keys,
        size=size,
        weights=weights,
    )
    assert len(set(owners)) == size
    for rank in range(size):
        methods = {}
        for (cls, name), owner in zip(jobs, owners, strict=True):
            if owner == rank:
                methods.setdefault(cls, []).append(name)
        for cls, names in methods.items():
            cls.setUpClass()
            try:
                for name in names:
                    instance = cls(methodName=name)
                    getattr(instance, name)()
            finally:
                cls.doClassCleanups()
    return Counter(predictions.calls)


@pytest.mark.parametrize("size", [1, 2, 18])
def test_all_refinements_once(size):
    """Check that every refinement runs exactly once at any rank count.

    The serial roster is the truth: 33 distinct calls, each once (the
    two accuracy checks and the baryon suite with eight controls each,
    plus their full-accuracy comparisons). The distributed run at 1, 2
    and 18 ranks with the split selectors must execute exactly the same
    multiset of calls — a dropped refinement would silently skip a
    control's accuracy check, and a doubled one wastes a model build.
    """
    serial = _evaluate(size=1, split=False)
    assert 33 == len(serial)
    assert set(serial.values()) == {1}
    assert _evaluate(size=size, split=True) == serial


def test_heavy_fixture_starts_first_and_stays_whole():
    """Check the placement of one expensive shared-setup group.

    Ten cheap tests compete with two heavy groups. The heavy "model"
    group must be placed first, stay whole on one rank, and the cheap
    tests fill the other rank: splitting the heavy group would rebuild
    its expensive setup, and placing cheap tests first would leave the
    heavy group to serialize the whole stage at the end.
    """
    groups = ["cheap"] * 10 + ["model", "single", "model"]
    weights = [1] * 10 + [9, 8, 9]
    owners = class_owners(
        parents=groups,
        size=2,
        weights=weights,
    )
    assert [1] * 10 + [0, 1, 0] == owners
