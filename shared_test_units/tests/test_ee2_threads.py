"""Check rank-sized EE2 timing labels and records without running the emulator."""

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
    """A rank with five CPUs reports a five-thread measurement, not eight."""
    assert timing_thread_counts(capacity) == expected


def test_timing_thread_counts_rejects_empty_rank():
    """An empty affinity mask cannot support a truthful timing series."""
    with pytest.raises(ValueError, match="at least one available CPU"):
        timing_thread_counts(0)


def test_no_affinity_respects_thread_limit():
    """A host CPU count cannot increase the driver's explicit thread limit."""
    assert 1 == timing_capacity(cpus=None, environment={"OMP_THREAD_LIMIT": "1"})


def test_five_cpu_report_and_terminal_display(capsys):
    """The speed summary names the requested five-thread measurement."""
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
    """Published eight-thread records and new five-thread records redraw alike."""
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
    """A five-core rank can have ten logical CPU IDs on a machine with SMT."""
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
    """Detect a one-CPU team and two threads sharing the same bound CPU."""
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
