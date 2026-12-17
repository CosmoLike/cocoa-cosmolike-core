"""Tests for the MPI assembly of the FAST-PT comparison sweeps.

What the tested code does in the pipeline
-----------------------------------------
The FAST-PT comparison scores the C implementation of the one-loop
perturbation-theory integrals (cfastpt) against the Python FAST-PT
package: for each probe case it evaluates five Delta chi^2 columns at 30
parameter points, once at the default settings and once at raised
("high") CAMB and CosmoLike settings, and writes both sections into one
committed record (fastpt_grid_comparison.json). The helpers in
shared_test_units/suites.py split the 30 points of the three probes over
MPI ranks (the cooperating copies of the program), reassemble the
columns on every rank through an allgather, and build the unittest suite
that runs the sweeps and writes the record on rank zero only.

Why these tests exist, and how they work
----------------------------------------
A reassembly error would attach a Delta chi^2 to the wrong point or
column, and a record written by several ranks at once would corrupt the
committed file. The tests replace the model with a harness whose values
encode their own identity (one exact integer per setting, probe, column
and point), and a stand-in communicator that returns prepared peer
payloads, so every reconstruction can be compared number by number. No
FAST-PT, CAMB or compiled code runs.

A failure points at _fastpt_sweeps_by_rank or fastpt_sweep_suite in
suites.py; the encoded values show exactly which number moved.
"""

import json
import os
from contextlib import contextmanager

import pytest

from shared_test_units.suites import _fastpt_sweeps_by_rank, fastpt_sweep_suite


CASES = (
    ("test_probe_0", 1, "probe_0", "probe 0"),
    ("test_probe_1", 2, "probe_1", "probe 1"),
    ("test_probe_2", 3, "probe_2", "probe 2"),
)
POINTS = tuple(range(30))


def _value(probe, column, point, high):
    """Encode each setting, probe, column and point in one exact number."""
    return 100000 * int(high) + 10000 * probe + 1000 * column + point


def _parts(size, high):
    """Build rank payloads from the expected probe-major point placement."""
    parts = []
    for rank in range(size):
        local = []
        for probe in range(len(CASES)):
            indices = []
            for point in POINTS:
                owner = (point * len(CASES) + probe) % size
                if rank == owner:
                    indices.append(point)
            if indices:
                columns = []
                for column in range(5):
                    values = [_value(probe, column, point, high) for point in indices]
                    columns.append(values)
                local.append((probe, indices, columns))
        parts.append((None, local))
    return parts


class _Comm:
    """A stand-in for an mpi4py communicator with prepared peer payloads.

    It plays one chosen rank among len(parts) simulated peers: allgather
    returns the prepared payloads with the calling rank's actual local
    result substituted in, which is exactly what a real allgather
    delivers. This lets one process check what every rank would
    reconstruct, without launching MPI.
    """

    def __init__(self, rank, parts):
        """Keep the rank and prepared allgather values."""
        self.rank = rank
        self.parts = parts

    def Get_rank(self):
        """Return the simulated MPI rank."""
        return self.rank

    def Get_size(self):
        """Return the simulated MPI size."""
        return len(self.parts)

    def allgather(self, value):
        """Include the rank's actual local result among the peer payloads."""
        gathered = list(self.parts)
        gathered[self.rank] = value
        return gathered


class _Harness:
    """A stand-in for a project's test harness, with model-free sweep data.

    The sweep factory asks the harness for the comparison points, the
    per-point chi^2 columns (cfastpt_vs_fastpt_chi2s), the reporting
    call and the frozen CAMB header. This stand-in answers all of them
    deterministically: the columns encode setting, probe, column and
    point in one exact integer, an optional injected failure imitates a
    broken worker, and the environment and frozen-snapshot checks are
    empty because no native code is initialized. It records every call,
    so tests can assert who computed and who reported.
    """

    FASTPT_COMPARISON_POINTS = POINTS
    FASTPT_COMPARISON_TOLERANCE = 1.0

    def __init__(self, tests_dir, comm=None, fail_example=None):
        """Set the temporary record directory and optional worker failure."""
        self.TESTS_DIR = tests_dir
        self.FASTPT_COMM = comm
        self.fail_example = fail_example
        self.calls = []
        self.reports = []

    def require_cocoa_environment(self):
        """Avoid native initialization in this synthetic test."""

    def verify_frozen(self):
        """Avoid reading a project's frozen snapshot."""

    def cfastpt_vs_fastpt_chi2s(self, example, high, mask, indices=None):
        """Return five distinguishable columns for the requested points."""
        assert "frozen" == mask
        assert indices is not None
        self.calls.append((example, high, tuple(indices)))
        if example == self.fail_example:
            raise RuntimeError("injected FAST-PT worker failure")
        probe = int(example.rsplit("_", 1)[1])
        columns = []
        for column in range(5):
            values = [_value(probe, column, point, high) for point in indices]
            columns.append(values)
        return columns

    def report_fastpt_comparison(self, number, description, *values):
        """Record the factory's five columns and return a passing score."""
        self.reports.append((number, description, values))
        return 0.

    def load_frozen_info(self, example, tatt):
        """Supply only the CAMB header fields used by the record writer."""
        assert example in {case[2] for case in CASES}
        assert not tatt
        return {
            "theory": {
                "camb": {
                    "extra_args": {
                        "halofit_version": "mead2020",
                        "nnu": 3.046,
                        "standard_neutrino_neff": 3.046,
                    },
                },
            },
        }


@contextmanager
def _setting(high, run_dir):
    """Scope both FAST-PT modes and all record output to a temporary run."""
    names = (
        "COCOA_FASTPT_HIGH",
        "COCOA_FASTPT_MASK",
        "COCOA_TEST_RUN",
        "COCOA_TEST_INSTALL_RECORDS",
    )
    previous = {name: os.environ.get(name) for name in names}
    os.environ["COCOA_FASTPT_HIGH"] = "1" if high else "0"
    os.environ["COCOA_FASTPT_MASK"] = "frozen"
    os.environ["COCOA_TEST_RUN"] = str(run_dir)
    os.environ["COCOA_TEST_INSTALL_RECORDS"] = "1"
    try:
        yield
    finally:
        for name in names:
            old_value = previous[name]
            if old_value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = old_value


@pytest.mark.parametrize("size", [1, 2, 18])
def test_sweep_split_preserves_all_points_and_column_order(size, tmp_path):
    """Check that every rank reconstructs identical, complete sweeps.

    The points are dealt probe-major over the ranks; after the
    allgather, each rank must hold the same three sweeps of five columns
    with all 30 points in order, whatever slice it computed itself. The
    encoded values prove every number sits at its own (probe, column,
    point) position, and the per-rank point counts add up to the 90
    evaluations the three probes need.
    """
    parts = _parts(size=size, high=False)
    total_points = 0
    with _setting(high=False, run_dir=tmp_path):
        for rank in range(size):
            harness = _Harness(tests_dir=tmp_path, comm=_Comm(rank, parts))
            sweeps, (points, work) = _fastpt_sweeps_by_rank(
                u=harness,
                cases=CASES,
                comm=harness.FASTPT_COMM,
            )
            total_points += points
            assert 0 <= work
            assert points == sum(len(indices) for _, indices, _ in parts[rank][1])
            assert len(CASES) == len(sweeps)
            for probe, columns in enumerate(sweeps):
                assert 5 == len(columns)
                for column, values in enumerate(columns):
                    expected = [_value(probe, column, point, False) for point in POINTS]
                    assert values == expected
    assert 90 == total_points


def test_sweep_split_reports_worker_and_assembly_failures(tmp_path):
    """Check that every assembly failure carries its own clear error.

    Four broken runs in turn: the local rank's worker raises (the error
    must name rank 0 and the cause), a remote rank reports a failure
    through the gather (named with its rank), one point arrives twice,
    and one rank's contribution is missing. Each must raise distinctly;
    an assembly that papered over any of them would publish a sweep with
    silently wrong or missing points.
    """
    parts = _parts(size=18, high=False)
    with _setting(high=False, run_dir=tmp_path):
        harness = _Harness(
            tests_dir=tmp_path,
            comm=_Comm(rank=0, parts=parts),
            fail_example="probe_0",
        )
        with pytest.raises(RuntimeError, match="rank 0: injected FAST-PT worker failure"):
            _fastpt_sweeps_by_rank(u=harness, cases=CASES, comm=harness.FASTPT_COMM)

        remote_failure = _parts(size=18, high=False)
        remote_failure[7] = ("rank 7: injected FAST-PT worker failure", [])
        harness = _Harness(tests_dir=tmp_path, comm=_Comm(rank=0, parts=remote_failure))
        with pytest.raises(RuntimeError, match="rank 7: injected FAST-PT worker failure"):
            _fastpt_sweeps_by_rank(u=harness, cases=CASES, comm=harness.FASTPT_COMM)

        duplicate = _parts(size=18, high=False)
        duplicate[1][1].append(duplicate[0][1][0])
        harness = _Harness(tests_dir=tmp_path, comm=_Comm(rank=0, parts=duplicate))
        with pytest.raises(ValueError, match="Repeated FAST-PT point"):
            _fastpt_sweeps_by_rank(u=harness, cases=CASES, comm=harness.FASTPT_COMM)

        incomplete = _parts(size=18, high=False)
        incomplete[17] = (None, [])
        harness = _Harness(tests_dir=tmp_path, comm=_Comm(rank=0, parts=incomplete))
        with pytest.raises(ValueError, match="Incomplete FAST-PT sweep"):
            _fastpt_sweeps_by_rank(u=harness, cases=CASES, comm=harness.FASTPT_COMM)


def _run_factory(rank, high, run_dir):
    """Call all three factory methods for one simulated rank and setting."""
    parts = _parts(size=18, high=high)
    harness = _Harness(
        tests_dir=run_dir / "synthetic_project" / "tests",
        comm=_Comm(rank=rank, parts=parts),
    )
    sweep_type = fastpt_sweep_suite(u=harness, name="TestSyntheticFastpt", cases=CASES)
    sweep_type.setUpClass()
    for method_name, _, _, _ in CASES:
        instance = sweep_type(methodName=method_name)
        getattr(instance, method_name)()
    return harness


def test_factory_writes_only_on_rank_zero_and_keeps_both_settings(tmp_path):
    """Check record ownership and the two settings' separate sections.

    Only rank zero may report and write the committed record: a nonroot
    rank must leave no file and no reports. The default-setting run must
    fill its section and leave the raised-setting section empty; the
    high run must fill the other section without touching the first; and
    repeating the default run must leave the completed record unchanged.
    The stored per-point values are checked against the encoding, so the
    sections cannot be swapped.
    """
    record_path = tmp_path / "tests" / "data_vector" / "figures"
    record_path = record_path / "fastpt_grid_comparison.json"

    with _setting(high=False, run_dir=tmp_path):
        nonroot = _run_factory(rank=1, high=False, run_dir=tmp_path)
        assert not record_path.exists()
        assert not nonroot.reports
        root = _run_factory(rank=0, high=False, run_dir=tmp_path)
        assert 3 == len(root.reports)
        default_record = json.loads(record_path.read_text())
        default_entries = default_record["default_camb_and_cosmolike"]
        assert [None] * 3 == default_record["raised_camb_and_cosmolike"]

    with _setting(high=True, run_dir=tmp_path):
        nonroot = _run_factory(rank=1, high=True, run_dir=tmp_path)
        assert not nonroot.reports
        assert default_record == json.loads(record_path.read_text())
        root = _run_factory(rank=0, high=True, run_dir=tmp_path)
        assert 3 == len(root.reports)
        both = json.loads(record_path.read_text())

    assert default_entries == both["default_camb_and_cosmolike"]
    for probe, section in enumerate((
        both["default_camb_and_cosmolike"],
        both["raised_camb_and_cosmolike"],
    )):
        high = 1 == probe
        for entry_index, entry in enumerate(section):
            expected = [_value(entry_index, 3, point, high) for point in POINTS]
            assert 30 == entry["number_of_points"]
            assert expected == entry["point_delta_chi2_default_grid"]

    with _setting(high=False, run_dir=tmp_path):
        _run_factory(rank=0, high=False, run_dir=tmp_path)
        assert both == json.loads(record_path.read_text())
