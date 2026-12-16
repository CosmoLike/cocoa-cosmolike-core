"""Check RAM forecasts on small, synthetic inputs without a model or MPI."""

import pytest

from shared_test_units.estimate_memory import (
    GIB,
    dataset_dimensions,
    footprint,
    memory_budget,
    report,
)
from shared_test_units.ladder_memory import possible_lens_term
from shared_test_units.projection_memory import _batch_size


def test_slurm_budget():
    """Use the allocation or explicit node budget, even on a larger host."""
    env = {"SLURM_JOB_ID": "1", "SLURM_MEM_PER_NODE": str(450 * 1024)}
    assert memory_budget(requested=None, environment=env)[0] == 450 * GIB
    assert memory_budget(requested=16, environment=env)[0] == 16 * GIB
    env.pop("SLURM_MEM_PER_NODE")
    with pytest.raises(ValueError, match="--memory-gib"):
        memory_budget(requested=None, environment=env)
    env.update(SLURM_MEM_PER_CPU="5120", SLURM_CPUS_ON_NODE="90")
    assert memory_budget(requested=None, environment=env)[0] == 450 * GIB


def test_exclusive_node_budget():
    """An explicit zero requests the full node even with an inherited CPU default."""
    env = {
        "SLURM_JOB_ID": "1",
        "SLURM_MEM_PER_NODE": "0",
        "SLURM_CPUS_ON_NODE": "90",
        "SLURM_MEM_PER_CPU": "5120",
    }
    available, source = memory_budget(requested=None, environment=env)
    assert available > 0
    assert "--mem=0" in source and "limit unknown" in source
    assert memory_budget(requested=450, environment=env)[0] == 450 * GIB


@pytest.mark.parametrize("budget", [0, -1, float("inf"), float("nan")])
def test_invalid_budget(budget):
    """A nonfinite or nonpositive value must never produce advice."""
    with pytest.raises(ValueError, match="--memory-gib"):
        memory_budget(requested=budget, environment={})


def test_lens_options():
    """A fixed zero disables its term. A free, nonzero or unknown bin can enable it."""
    params = {"A_B2_1": {"value": 0.0}, "A_BMAG_1": 0}
    assert not possible_lens_term(parameters=params, term="B2")
    assert not possible_lens_term(parameters=params, term="BMAG")
    params["A_B2_2"] = {"prior": {"min": -1, "max": 1}}
    params["A_BMAG_2"] = {"value": 0.5}
    assert possible_lens_term(parameters=params, term="B2")
    assert possible_lens_term(parameters=params, term="BMAG")
    assert possible_lens_term(parameters={}, term="BMAG")


def test_band_geometry(tmp_path):
    """Only the distinct integer neighbors of corrected bands enter a batch."""
    project = tmp_path / "projects" / "survey"
    project.mkdir(parents=True)
    dataset = project / "survey.dataset"
    like = {"path": "projects/survey", "data_file": dataset.name}
    dims = "lens_ntomo = 6\nsource_ntomo = 4\n"
    dataset.write_text(dims + "n_theta = 10\n")
    assert dataset_dimensions(project=project, likelihood=like) == (6, 4, None)
    dataset.write_text(dims + "n_cl = 2\nl_min = 2\nl_max = 32\n")
    _, _, centers = dataset_dimensions(project=project, likelihood=like)
    assert centers == pytest.approx([4.0, 16.0])
    assert _batch_size(cap=1600, centers=None) == 1600
    assert _batch_size(cap=1600, centers=centers) == 4
    assert _batch_size(cap=32, centers=[2.4, 2.8, 3.5, 31.2]) == 3


def test_report_totals(capsys):
    """Temporary arrays from sequential calls never add to each other's peak."""
    arrays = {
        "persistent": {"gg": 5 * GIB, "gs": 8 * GIB},
        "scratch": {"gg": 18 * GIB, "gs": 47 * GIB},
    }
    peak = footprint(arrays)
    assert peak == 60 * GIB
    row = {"label": "finer", "dataset": "sample", "arrays": arrays, 1: 37 * GIB, 2: peak}
    report(
        rows=[row], notes=[], ranks=[4, 10], budget=450 * GIB, extra=GIB, details=False,
    )
    text = capsys.readouterr().out
    assert "244.00" in text and "+206.00" in text
    assert "610.00" in text and "-160.00" in text
    assert text.count("OVER BUDGET") == 1
