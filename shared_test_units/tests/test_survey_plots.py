"""Tests for plot_accuracy in shared_test_units/survey_plots.py.

What the tested code does in the pipeline
-----------------------------------------
Every Cocoa likelihood configuration must show that its fast numerical
settings are accurate enough for MCMC sampling (the chain of parameter
draws a sampler produces). The accuracy runner scores each of 50 test
cosmologies with Delta chi^2 = delta_d^T C^-1 delta_d, where delta_d is
the difference between the fast prediction and a stable high-accuracy
reference prediction at the same parameters, and C is the data
covariance. A score below 0.2 means the numerical error is small next
to the survey's statistical error.

The runner saves its results as two JSON files in one folder:

- points.json holds the 50 test cosmologies. The first 25 are "focused"
  points, drawn close to the fiducial model from a Fisher matrix (the
  local Gaussian approximation to the posterior); they set the minimum
  MCMC accuracy. The last 25 are "broad" points, drawn across the whole
  prior range; they probe the settings far from the best fit. The file
  also stores the Fisher center and covariance, and a proposal_only
  flag that says whether that Fisher matrix is only an approximate
  proposal (a rough stand-in) rather than a converged forecast.
- results.json holds, for three accuracy stages, one Delta chi^2 score
  per point: the initial (ordinary) setting, the setting selected for
  MCMC, and the stricter postprocessing setting.

plot_accuracy(folder) reads those two files, validates them, and writes
the three-row accuracy figure (accuracy.png and accuracy.pdf). Each row
shows one stage: the scores against Omega_m (the matter density), the
points in the (Omega_m, 10^9 A_s) plane (A_s is the primordial power
amplitude), and a zoom on the Fisher contours. The plotter never calls
CAMB or CosmoLike; it only reads the saved record. Synthetic records
written with a fixed random seed therefore exercise exactly the same
code path as a real run, at no computational cost.

Why these tests exist, and what a failure means
-----------------------------------------------
- test_plot_accuracy_renders_png_and_pdf catches a renderer that stops
  producing both figure files, or that writes an empty or corrupt file.
  On failure, look at plot_accuracy and the figure-layout code in
  survey_plots.py.
- test_plot_accuracy_refuses_truncated_scores catches silent acceptance
  of an incomplete record. A figure drawn from 49 scores would hide a
  missing evaluation, and the reader of the figure would trust a check
  that never ran. On failure, look at the validation in _read of
  survey_plots.py: it must raise before any figure file is written.
"""

import json

import numpy as np
import pytest

from shared_test_units.survey_plots import plot_accuracy


def _saved_example(folder, *, proposal_only=True):
    """Write a complete synthetic accuracy record for the plotter to read.

    The record imitates what the accuracy runner saves after a real run,
    with none of its cost. A fixed random seed makes the draws the same
    on every test run: 25 focused points from a narrow Gaussian around
    the center (0.3, 2.1) in (Omega_m, 10^9 A_s), 25 broad points from a
    uniform box over the prior range, and three score lists of 50 values
    each, one list per accuracy stage. The score values are arbitrary
    positive numbers; the plotter only needs them finite, nonnegative
    and complete.

    Arguments:
      folder = temporary output directory (a pathlib.Path).
      proposal_only = mark the Fisher source as an approximate proposal,
                      which the plotter must name in the figure title.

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
    """Check that a complete saved record produces both figure files.

    The test writes a synthetic record, calls plot_accuracy, and checks
    the two returned paths. The PNG must be larger than 20 kB, which an
    empty or blank canvas is not, and the PDF must start with the %PDF
    marker that every valid PDF file carries. These are cheap proofs
    that real figures were rendered, without comparing pixels.
    """
    _saved_example(tmp_path)
    png, pdf = plot_accuracy(tmp_path)
    assert png.name == "accuracy.png"
    assert pdf.name == "accuracy.pdf"
    assert png.stat().st_size > 20000
    assert pdf.read_bytes().startswith(b"%PDF")


def test_plot_accuracy_refuses_truncated_scores(tmp_path):
    """Check that an incomplete record is rejected before any file write.

    The test removes the last score of the ordinary stage, so 49 values
    remain where 50 points were evaluated. plot_accuracy must raise a
    ValueError that names the requirement (50 finite nonnegative values)
    and must not leave a figure file behind: a figure from a truncated
    record would silently hide a missing evaluation.
    """
    _saved_example(tmp_path)
    path = tmp_path / "results.json"
    results = json.loads(path.read_text())
    results["scores"]["ordinary"].pop()
    path.write_text(json.dumps(results))
    with pytest.raises(ValueError, match="50 finite nonnegative"):
        plot_accuracy(tmp_path)
    assert not (tmp_path / "accuracy.png").exists()
    assert not (tmp_path / "accuracy.pdf").exists()


def test_figure_style_restores_callers_defaults():
    """Test figures may use house fonts without changing another figure."""
    import matplotlib
    from shared_test_units.plot_style import set_figure_style

    with matplotlib.rc_context({"font.family": "sans-serif", "axes.grid": False}):
        before = matplotlib.rcParams.copy()
        with matplotlib.rc_context():
            set_figure_style()
            assert matplotlib.rcParams["font.family"] == ["STIXGeneral"]
            assert matplotlib.rcParams["axes.grid"]
            assert matplotlib.rcParams["savefig.format"] == "pdf"
        assert matplotlib.rcParams.copy() == before
