"""Tests for the thread handling of the EuclidEmulator2 benchmark.

What the tested code does in the pipeline
-----------------------------------------
The EE2 benchmark times Cocoa's modified EuclidEmulator2 against the
upstream code at several OpenMP team sizes. A timing is honest only
when its label matches the CPUs that really ran it, so
shared_test_units/ee2_benchmark.py derives the thread series from the
rank's actual capacity: timing_capacity reads the CPU affinity mask,
the Linux core topology (two SMT siblings are one physical core when
OMP_PLACES binds to cores) and the OMP_THREAD_LIMIT; timing_thread_
counts turns that capacity into the measured series (1, 4, then the
capacity itself when it differs). report_measurements prints the
EE2_REPORT lines the terminal display condenses, and redraw rebuilds
the committed speed table and figure from saved records.

Why these tests exist, and how they work
----------------------------------------
A benchmark labeled "8 threads" that actually ran on 5 CPUs would be a
false performance claim, which the benchmarking rules forbid. The tests
check the series at every capacity, the refusals (an empty mask, a
thread limit of one), the five-thread label flowing through the report
and the terminal display, that redraw accepts both published
eight-thread records and new five-thread ones, the SMT sibling
arithmetic on a synthetic /sys topology, and the affinity diagnostic
that rejects a team whose threads share one bound CPU or sit outside
the mask. Nothing here runs the emulator.

A failure points at ee2_benchmark.py (or
dev_scripts/diagnose_ee2_threads.py for the team diagnostic).
"""

import json

import numpy as np
import pytest

from shared_test_units.ee2_benchmark import (
    redraw,
    report_measurements,
    timing_capacity,
    timing_thread_counts,
)
from shared_test_units.terminal_output import show_step


@pytest.mark.parametrize(
    ("capacity", "expected"),
    (
        (1, (1,)),
        (2, (1, 2)),
        (4, (1, 4)),
        (5, (1, 4, 5)),
        (8, (1, 4, 8)),
        (16, (1, 4, 8)),
    ),
)
def test_timing_thread_counts_fit_rank(capacity, expected):
    """Check the measured thread series at every rank capacity.

    The series is 1, then 4, then the capacity when it adds information
    (5 on a five-CPU rank; capped at 8 above that). A five-CPU rank must
    never report an eight-thread timing it cannot actually run.
    """
    assert timing_thread_counts(capacity) == expected


def test_timing_thread_counts_rejects_empty_rank():
    """Check that a zero-CPU capacity is refused with a clear message.

    An empty affinity mask means no CPU can run the timing; inventing a
    one-thread series anyway would record a measurement that never
    happened.
    """
    with pytest.raises(ValueError, match="at least one available CPU"):
        timing_thread_counts(0)


def test_no_affinity_respects_thread_limit():
    """Check that OMP_THREAD_LIMIT caps the capacity without an affinity mask.

    On a host with no affinity information, the driver's explicit
    OMP_THREAD_LIMIT=1 is the binding constraint: the capacity must be
    1, not the machine's CPU count, because OpenMP will not start a
    larger team however many CPUs exist.
    """
    assert 1 == timing_capacity(cpus=None, environment={"OMP_THREAD_LIMIT": "1"})


def test_five_cpu_report_and_terminal_display(capsys):
    """Check the five-thread label from the report to the terminal.

    The report must print a cocoa5 speed line labeled with 5 threads,
    and the condensed terminal table must show the thread count while
    hiding the internal cocoa5 key. A reader of the terminal must see
    how many threads a timing used without reading the raw report.
    """
    timings = {
        "original": {"omp_max_threads": None, "mean_seconds": 0.04},
        "cocoa1": {"omp_max_threads": 1, "mean_seconds": 0.03},
        "cocoa4": {"omp_max_threads": 4, "mean_seconds": 0.02},
        "cocoa5": {"omp_max_threads": 5, "mean_seconds": 0.01},
    }
    report_measurements(
        distances=np.zeros(10),
        printed=np.zeros(10),
        timings=timings,
        tolerance=0.2,
    )
    lines = capsys.readouterr().out.splitlines()
    assert "EE2_REPORT speed\tcocoa5\t5\t" in "\n".join(lines)
    show_step(stage=3, name="ee2_benchmark", ranks=1, lines=lines)
    output = capsys.readouterr().out
    assert "Cocoa modified" in output
    assert "      5" in output
    assert "cocoa5" not in output


@pytest.mark.parametrize("last", (5, 8))
def test_redraw_reads_five_and_eight_thread_records(tmp_path, last):
    """Check that redraw accepts both record generations.

    Committed records exist with an eight-thread top measurement, and
    new runs on smaller ranks write five. redraw must rebuild the speed
    table (one row per timing plus the header) and the figure from
    either, so refreshing a plot never requires recomputing a timing on
    hardware that matches the old record.
    """
    np.savez(
        tmp_path / "ee2_predictions.npz",
        parameter_names=["Omm", "As"],
        parameters=[[0.3, 2.1e-9], [0.31, 2.2e-9]],
        delta_chi2=[1.e-5, 2.e-5],
    )
    timings = {
        "original": {
            "implementation": "upstream serial",
            "omp_max_threads": None,
            "mean_seconds": 0.04,
        }
    }
    for count in (1, 4, last):
        timings[f"cocoa{count}"] = {
            "implementation": "Cocoa",
            "omp_max_threads": count,
            "mean_seconds": 0.03 / count,
        }
    (tmp_path / "ee2_timing.json").write_text(json.dumps({
        "project": "lsst_y1", "timings": timings,
    }))
    redraw(tmp_path)
    table = (tmp_path / "ee2_speed.tsv").read_text()
    assert f"Cocoa\t{last}\t" in table
    assert len(table.splitlines()) == 5
    assert (tmp_path / "ee2_modifications.png").is_file()


def test_cpu_siblings_share_a_core_place(tmp_path):
    """Check the physical-core arithmetic on a synthetic SMT topology.

    With simultaneous multithreading, two logical CPU ids (here n and
    n + 32) are siblings on one physical core. The synthetic /sys
    topology gives the rank ten logical CPUs on five cores; with
    OMP_PLACES=cores the capacity must be 5, so the thread series ends
    at a five-thread timing. Counting logical CPUs would claim a
    ten-thread measurement on five cores.
    """
    for index in range(5):
        for cpu in (index, index + 32):
            topology = tmp_path / f"cpu{cpu}" / "topology"
            topology.mkdir(parents=True)
            (topology / "thread_siblings_list").write_text(f"{index},{index+32}\n")

    cpus = set(range(5)) | set(range(32, 37))
    capacity = timing_capacity(
        cpus=cpus,
        topology=tmp_path,
        environment={"OMP_PLACES": "cores", "OMP_THREAD_LIMIT": "10"},
    )
    assert (1, 4, 5) == timing_thread_counts(capacity)


def test_affinity_diagnostic_rejects_missing_or_shared_places():
    """Check the team diagnostic that validates a running OpenMP team.

    A healthy two-thread team binds its threads to two distinct CPUs of
    the rank's set. The diagnostic must reject a team that reports only
    one thread, two threads bound to the same CPU (they would
    time-slice), or a thread bound outside the allowed set — each of
    which would silently invalidate the timing taken with that team.
    """
    from dev_scripts.diagnose_ee2_threads import check_team

    cpus = frozenset({49, 50})
    good = {"places": 2, "active": [[49], [50]]}
    check_team(result=good, cpus=cpus, threads=2)
    for active in ([[49]], [[49], [49], [50]], [[49], [51]]):
        with pytest.raises(RuntimeError):
            check_team(
                result={"places": 2, "active": active},
                cpus=cpus,
                threads=2,
            )
