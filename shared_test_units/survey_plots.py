"""Plot one survey's saved accuracy scores and joint parameter points.

The prediction distance is the covariance-weighted squared difference
between an ordinary or refined prediction and a stable reference, denoted
Delta chi-squared. A Fisher contour is the local Gaussian approximation to
the joint parameter region near a fiducial point. Each row shows one
accuracy setting against matter density, the full parameter plane, and a
zoom around the saved Fisher contours. The file is rerunnable from a probe's
points.json and results.json alone, without a likelihood or model call.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import chi2

from .figures import DELTA_CHI2_COLOR_RANGE


# Figure style of the whole notebook: the shared plotting functions never change
# rcParams, so these lines set every font, tick and grid default.
matplotlib.rcParams['mathtext.fontset'] = 'stix'
matplotlib.rcParams['font.family'] = 'STIXGeneral'
matplotlib.rcParams['mathtext.rm'] = 'Bitstream Vera Sans'
matplotlib.rcParams['mathtext.it'] = 'Bitstream Vera Sans:italic'
matplotlib.rcParams['mathtext.bf'] = 'Bitstream Vera Sans:bold'
matplotlib.rcParams['xtick.bottom'] = True
matplotlib.rcParams['xtick.top'] = False
matplotlib.rcParams['ytick.right'] = False
matplotlib.rcParams['axes.edgecolor'] = 'black'
matplotlib.rcParams['axes.linewidth'] = '1.0'
matplotlib.rcParams['axes.labelsize'] = 'medium'
matplotlib.rcParams['axes.grid'] = True
matplotlib.rcParams['grid.linewidth'] = '0.0'
matplotlib.rcParams['grid.alpha'] = '0.18'
matplotlib.rcParams['grid.color'] = 'lightgray'
matplotlib.rcParams['legend.labelspacing'] = 0.77
matplotlib.rcParams['savefig.bbox'] = 'tight'
matplotlib.rcParams['savefig.format'] = 'pdf'


def _ellipse(
    center,  # two fiducial parameter values
    covariance,  # two by two marginal Fisher covariance
    probability,  # enclosed Gaussian probability
):
    """Build a two-coordinate Fisher probability contour.

    A circle with chi-squared radius for two dimensions becomes an ellipse
    after multiplication by the covariance's Cholesky factor.

    Arguments:
      center      = two fiducial coordinates (Omega_m, 10^9 A_s).
      covariance  = positive definite 2 by 2 marginal covariance.
      probability = enclosed Gaussian probability between zero and one.

    Returns:
      257 by 2 float64 array in the plotted parameter units.

    Raises:
      LinAlgError for a nonpositive covariance.
    Side effects: none.
    """
    root = np.linalg.cholesky(covariance)
    angle = np.linspace(0.0, 2.0 * np.pi, 257)
    unit_circle = np.array([np.cos(angle), np.sin(angle)])
    radius = np.sqrt(chi2.ppf(probability, df=2))
    return (center[:, None] + radius * root @ unit_circle).T


def _read(folder):
    """Validate the saved points and scores before creating any figure.

    The first 25 scores belong to focused Fisher points and the next 25
    to broad prior points. No score is silently omitted or rearranged.

    Arguments:
      folder = pathlib.Path to one probe's saved output directory.

    Returns:
      (points, results, coordinates, scores, ellipse_center,
      ellipse_covariance, stages), with coordinates 50 by 2, three
      nonnegative score arrays of length 50, and a 2 by 2 covariance.

    Raises:
      ValueError for a missing field, wrong shape or nonfinite number.
    Side effects: reads two JSON files; writes nothing.
    """
    points = json.loads((folder / "points.json").read_text())
    results = json.loads((folder / "results.json").read_text())
    from .survey_refinement import include_post

    include_post(folder=folder, result=results)
    focused = points.get("focused")
    broad = points.get("broad")
    if not isinstance(focused, list) or not isinstance(broad, list):
        raise ValueError(f"{folder}: points need focused and broad lists.")
    if len(focused) != 25 or len(broad) != 25:
        raise ValueError(
            f"{folder}: points have {len(focused)} focused and {len(broad)} "
            "broad rows; each set needs 25."
        )
    coordinates = []
    for point in focused + broad:
        if "omegam" not in point or "As_1e9" not in point:
            raise ValueError(
                f"{folder}: each point needs omegam and As_1e9 for the "
                "accuracy plane."
            )
        coordinates.append([point["omegam"], point["As_1e9"]])
    coordinates = np.asarray(coordinates, dtype=np.float64)
    if coordinates.shape != (50, 2) or not np.isfinite(coordinates).all():
        raise ValueError(f"{folder}: plotted point coordinates must be finite 50 by 2.")

    names = points.get("names", [])
    if "omegam" not in names or "As_1e9" not in names:
        raise ValueError(
            f"{folder}: the Fisher proposal needs omegam and As_1e9 "
            "for this plot."
        )
    center = np.asarray(points.get("center"), dtype=np.float64)
    covariance = np.asarray(points.get("covariance"), dtype=np.float64)
    dimension = len(names)
    if center.shape != (dimension,) or covariance.shape != (dimension, dimension):
        raise ValueError(
            f"{folder}: Fisher center/covariance shapes {center.shape}, "
            f"{covariance.shape} need ({dimension},), ({dimension}, {dimension})."
        )
    if not np.isfinite(center).all() or not np.isfinite(covariance).all():
        raise ValueError(f"{folder}: Fisher center and covariance must be finite.")
    columns = [names.index("omegam"), names.index("As_1e9")]
    ellipse_center = center[columns]
    ellipse_covariance = covariance[np.ix_(columns, columns)]
    if not np.allclose(ellipse_covariance, ellipse_covariance.T):
        raise ValueError(f"{folder}: Fisher plane covariance must be symmetric.")
    try:
        np.linalg.cholesky(ellipse_covariance)
    except np.linalg.LinAlgError as error:
        raise ValueError(
            f"{folder}: Fisher plane covariance must be positive definite."
        ) from error

    table = results.get("scores")
    if not isinstance(table, dict):
        raise ValueError(f"{folder}: results.scores must map settings to 50 scores.")
    selected = results.get("selected")
    postprocessing = results.get("postprocessing")
    stages = (
        ("Initial", "ordinary"),
        ("Selected", selected),
        ("Postprocessing", postprocessing),
    )
    scores = []
    for stage, key in stages:
        if key not in table:
            raise ValueError(
                f"{folder}: {stage.lower()} score key {key!r} is absent from "
                "results.scores."
            )
        values = np.asarray(table[key], dtype=np.float64)
        if values.shape != (50,) or not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError(
                f"{folder}: {stage.lower()} scores need 50 finite nonnegative "
                "values, focused first."
            )
        scores.append(values)
    if not isinstance(results.get("label"), str):
        raise ValueError(f"{folder}: results.label must name the configuration.")
    source = points.get("source")
    if not isinstance(source, dict) or not isinstance(source.get("proposal_only"), bool):
        raise ValueError(f"{folder}: points.source needs its proposal_only flag.")
    return (
        points, results, coordinates, scores,
        ellipse_center, ellipse_covariance, stages,
    )


def _legend_clear(
    figure,  # rendered Matplotlib figure
    legend,  # shared legend above the grid
    axes,  # three by three array of data axes
):
    """Refuse a shared legend that overlaps any data panel.

    The figure legend is placed above the grid; checking its rendered box
    against each axis catches a layout change that would put it on data.

    Arguments:
      figure = rendered Matplotlib figure.
      legend = figure's shared legend.
      axes   = 3 by 3 array of plot axes.

    Returns:
      None.

    Raises:
      ValueError if the legend overlaps a data axis.
    Side effects: renders figure geometry only.
    """
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    legend_box = legend.get_window_extent(renderer)
    for axis in axes.flat:
        if legend_box.overlaps(axis.get_window_extent(renderer)):
            raise ValueError("Shared accuracy legend overlaps a data panel.")


def plot_accuracy(folder):
    """Write a survey's three-stage numerical accuracy figure.

    Each stage shows 25 focused and 25 broad scores against Omega_m,
    then both sets in the full (Omega_m, 10^9 A_s) plane and in a Fisher
    zoom. Color encodes Delta chi-squared on the shared LSST scale, while
    marker shape identifies the sample. Gray ellipses show the local
    Fisher 68% and 95% regions. An approximate source is named as a
    proposal in the title, never as a model-specific forecast.

    Arguments:
      folder = pathlib.Path to one probe's output folder, containing
               points.json from survey_accuracy.sample and results.json.

    Returns:
      (PNG path, PDF path), both inside folder.

    Raises:
      ValueError when saved inputs or figure placement are invalid.
    Side effects: writes accuracy.png and accuracy.pdf inside folder.
    """
    folder = Path(folder)
    (
        points,
        results,
        coordinates,
        scores,
        ellipse_center,
        ellipse_covariance,
        stages,
    ) = _read(folder)
    contours = (
        _ellipse(ellipse_center, ellipse_covariance, 0.68),
        _ellipse(ellipse_center, ellipse_covariance, 0.95),
    )
    norm = LogNorm(*DELTA_CHI2_COLOR_RANGE)
    all_scores = np.concatenate(scores)
    positive = all_scores[all_scores > 0]
    if positive.size:
        floor = max(float(positive.min()) / 3.0, 1.e-12)
    else:
        floor = 1.e-12
    ceiling = 3.0 * max(0.2, float(all_scores.max()))
    focused = coordinates[:25]
    broad = coordinates[25:]

    figure, axes = plt.subplots(
        nrows=3,
        ncols=3,
        figsize=(15.5, 10.5),
        squeeze=False,
    )
    figure.subplots_adjust(
        left=0.08, right=0.91, bottom=0.09, top=0.84,
        hspace=0.32, wspace=0.28,
    )
    for row, (stage, key) in enumerate(stages):
        values = scores[row]
        focused_scores = values[:25]
        broad_scores = values[25:]
        score_axis, full_axis, zoom_axis = axes[row]
        for point_values, point_scores, marker in (
            (broad, broad_scores, "o"),
            (focused, focused_scores, "^"),
        ):
            plotted_scores = np.maximum(point_scores, floor)
            score_axis.scatter(
                point_values[:, 0], plotted_scores,
                c=point_scores, cmap="viridis", norm=norm,
                marker=marker, s=43, edgecolors="0.2", linewidths=0.45,
            )
            for axis in (full_axis, zoom_axis):
                colored = axis.scatter(
                    point_values[:, 0], point_values[:, 1],
                    c=point_scores, cmap="viridis", norm=norm,
                    marker=marker, s=43, edgecolors="0.2", linewidths=0.45,
                )
        score_axis.axhline(0.2, color="0.3", linestyle="--", linewidth=1.3)
        score_axis.set_yscale("log")
        score_axis.set_ylim(floor, ceiling)
        score_axis.set_ylabel(r"$\Delta\chi^2$", fontsize=18)
        display = key.replace("_", " ")
        score_axis.set_title(f"{stage} · {display}", fontsize=17, loc="left")
        for axis in (full_axis, zoom_axis):
            for contour, style in zip(contours, ("-", "--"), strict=True):
                axis.plot(
                    contour[:, 0], contour[:, 1],
                    color="0.25", linewidth=1.8, linestyle=style,
                )
            axis.set_ylabel(r"$10^9 A_s$", fontsize=18)
        x_spread = max(
            3.0 * np.sqrt(ellipse_covariance[0, 0]),
            1.1 * np.max(abs(focused[:, 0] - ellipse_center[0])),
        )
        y_spread = max(
            3.0 * np.sqrt(ellipse_covariance[1, 1]),
            1.1 * np.max(abs(focused[:, 1] - ellipse_center[1])),
        )
        zoom_axis.set_xlim(ellipse_center[0] - x_spread,
                           ellipse_center[0] + x_spread)
        zoom_axis.set_ylim(ellipse_center[1] - y_spread,
                           ellipse_center[1] + y_spread)
        full_axis.margins(0.07)
        if row == 0:
            full_axis.set_title("Full prior region", fontsize=17)
            zoom_axis.set_title("Fisher region (zoom)", fontsize=17)
        for axis in axes[row]:
            axis.tick_params(axis="both", labelsize=13)
            axis.grid(alpha=0.18)
        if row == 2:
            for axis in axes[row]:
                axis.set_xlabel(r"$\Omega_m$", fontsize=18)
    colorbar = figure.colorbar(
        colored, ax=axes[:, 1:].ravel().tolist(),
        location="right", fraction=0.025, pad=0.02, extend="both",
    )
    colorbar.set_label(r"$\Delta\chi^2$", fontsize=16)
    colorbar.ax.tick_params(labelsize=12)

    handles = [
        Line2D([], [], color="0.35", marker="^", linestyle="none",
               markersize=9, label="Focused draws"),
        Line2D([], [], color="0.35", marker="o", linestyle="none",
               markersize=9, label="Broad draws"),
        Line2D([], [], color="0.25", linewidth=1.8, linestyle="-",
               label="Fisher 68%"),
        Line2D([], [], color="0.25", linewidth=1.8, linestyle="--",
               label="Fisher 95%"),
    ]
    legend = figure.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.92),
        ncol=4, frameon=False, fontsize=14,
    )
    title = results["label"]
    if points["source"]["proposal_only"]:
        title += " — approximate Fisher proposal"
    figure.suptitle(title, fontsize=19, y=0.99)
    try:
        _legend_clear(figure, legend, axes)
        png = folder / "accuracy.png"
        pdf = folder / "accuracy.pdf"
        figure.savefig(png, dpi=180)
        figure.savefig(pdf)
    finally:
        plt.close(figure)
    return png, pdf
