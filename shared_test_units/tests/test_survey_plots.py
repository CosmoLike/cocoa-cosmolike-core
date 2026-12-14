"""Render the saved survey accuracy figure from synthetic point records.

The test checks the file interface, three score stages, and explicit
approximate-proposal labeling without running a cosmological model.
"""

import json

import numpy as np
import pytest

from shared_test_units.survey_plots import plot_accuracy


def _saved_example(folder, *, proposal_only=True):
    """Write 25 focused and 25 broad rows with three score settings.

    Arguments:
      folder = temporary output directory.
      proposal_only = mark the source as an approximate proposal.

    Returns:
      None.
    Side effects: writes points.json and results.json in folder.
    """
    rng = np.random.default_rng(8)
    focused = rng.normal([0.3, 2.1], [0.01, 0.2], size=(25, 2))
    broad = rng.uniform([0.2, 1.0], [0.475, 3.5], size=(25, 2))
    rows = []
    for value in np.vstack((focused, broad)):
        rows.append({"omegam": float(value[0]), "As_1e9": float(value[1])})
    points = {
        "source": {"proposal_only": proposal_only},
        "names": ["omegam", "As_1e9"],
        "center": [0.3, 2.1],
        "covariance": [[0.0001, 0.001], [0.001, 0.04]],
        "focused": rows[:25],
        "broad": rows[25:],
    }
    results = {
        "label": "synthetic 3x2pt",
        "scores": {
            "ordinary": np.linspace(0.01, 2.0, 50).tolist(),
            "selected_setting": np.linspace(0.005, 0.3, 50).tolist(),
            "post_setting": np.linspace(0.001, 0.1, 50).tolist(),
        },
        "selected": "selected_setting",
        "postprocessing": "post_setting",
    }
    (folder / "points.json").write_text(json.dumps(points))
    (folder / "results.json").write_text(json.dumps(results))


def test_plot_accuracy_renders_png_and_pdf(tmp_path):
    """A saved probe draws three stages and both parameter-plane scales."""
    _saved_example(tmp_path)
    png, pdf = plot_accuracy(tmp_path)
    assert png.name == "accuracy.png"
    assert pdf.name == "accuracy.pdf"
    assert png.stat().st_size > 20000
    assert pdf.read_bytes().startswith(b"%PDF")


def test_plot_accuracy_refuses_truncated_scores(tmp_path):
    """A missing broad score fails before either figure is written."""
    _saved_example(tmp_path)
    path = tmp_path / "results.json"
    results = json.loads(path.read_text())
    results["scores"]["ordinary"].pop()
    path.write_text(json.dumps(results))
    with pytest.raises(ValueError, match="50 finite nonnegative"):
        plot_accuracy(tmp_path)
    assert not (tmp_path / "accuracy.png").exists()
    assert not (tmp_path / "accuracy.pdf").exists()
