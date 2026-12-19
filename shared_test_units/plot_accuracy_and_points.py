r"""Draw survey accuracy results in the sampled parameter planes.

How to read this module
-----------------------
Start with draw and draw_w0wa for saved point clouds and Fisher contours.
Then read plot_probe for a numerical-setting choice and draw_grid for
independent grid refinements. File readers and plot styling only prepare
these panels; no likelihood is evaluated here. A contour comes from the
saved Fisher covariance, while a point marker is an actually scored draw.

The project drivers select the saved records, probes and output directory.
draw and draw_w0wa show point locations, plot_probe shows postprocessing
choices, plot_parameter_space overlays the forecast contours and draw_grid
compares the independent grid refinements. No likelihood is evaluated.
"""

import json
import os
from pathlib import Path
import argparse
import sys

# A direct command has no package context. Import its entry point with
# the same package name used by the survey tests, before loading any model.
if "__main__" == __name__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from shared_test_units.plot_accuracy_and_points import fastpt_main

    raise SystemExit(fastpt_main())

from .plot_style import (
    close_created_figures,
    use_agg,
    configure_plotting,
)

use_agg()
import matplotlib.pyplot as plt

import numpy as np
from getdist import plots
from getdist.gaussian_mixtures import GaussianND
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
from matplotlib.colors import LogNorm
from scipy.stats import chi2


# Plot saved parameter banks over project Fisher regions and prior bounds.
#
# The plots compare focused, broad, held and boundary draws in triangles of
# cosmological and alignment parameters. ``probe_inputs`` reads one bank and
# its Fisher covariance; ``draw``, ``nmodels_points`` and ``triangle`` write
# the corresponding comparison figures for the project wrappers.

# The sigma8 range every broad point was drawn in (CAMB sigma8), the same
# window as SIGMA8_WINDOW in tests/cocoa_test_utils.py; the legend states it.
SIGMA8_WINDOW = (0.6, 1.0)

# The cosmological parameters of the panels and their labels; the two
# intrinsic-alignment parameters are found by name (..._A1_1, ..._A1_2).
JOINT_COSMOLOGY = (("omegam", r"\Omega_m"), ("As_1e9", r"10^9 A_s"), ("ns", r"n_s"),
             ("H0", r"H_0"), ("omegab", r"\Omega_b"), ("w", r"w_0"),
             ("w0pwa", r"w_0+w_a"))

# Okabe-Ito colors: focused points blue circles, broad points orange squares.
FOCUSED_COLOR = "#0072B2"
BROAD_COLOR = "#E69F00"
# reddish purple: the regions the prior excludes
EXCLUDED_COLOR = "#CC79A7"

def read_table(path):
    """Return (column names, rows) of a saved point table."""
    with open(path) as stream:
        names = stream.readline().removeprefix("#").split()
    rows = np.loadtxt(path, ndmin=2)
    if not names or rows.shape[0] == 0 or rows.shape[1] != len(names):
        raise ValueError(
            f"{path}: table has {rows.shape} values and {len(names)} names; "
            "expected at least one complete named row. Regenerate the bank."
        )
    return names, rows


def allowed_region(folder):
    """Return the prior's box, its allowed range and its Omega_b h^2 cap.

    The range is the parameter box of benchmark.yaml, tightened by every
    external prior of the form "lambda X: 0.0 if X <= value" or ">=";
    the Omega_b h^2 cap is the value of "omegab*(H0/100)**2 < value", or
    None. Other external priors (for example the amplitude-bias cuts,
    which involve galaxy biases not drawn here) are left out.

    Arguments:
      folder = folder of benchmark.yaml.

    Returns:
      (raw, box, omegabh2): raw = {name: [min, max]} of the uniform priors;
      box = the same ranges tightened by the one-sided external priors;
      omegabh2 = the Omega_b h^2 cap, or None.
    """
    import re

    import yaml

    with open(os.path.join(folder, "benchmark.yaml")) as stream:
        info = yaml.safe_load(stream)
    box = {}
    for name, spec in info["params"].items():
        if isinstance(spec, dict) and isinstance(spec.get("prior"), dict) \
                and "min" in spec["prior"]:
            box[name] = [float(spec["prior"]["min"]), float(spec["prior"]["max"])]
    raw = {name: list(limits) for name, limits in box.items()}
    omegabh2 = None
    # group 1 = the parameter name, group 2 = the comparison, group 3 =
    # the bound; \1 must repeat group 1, so the condition tests the
    # lambda's own argument
    one_side = re.compile(r"lambda (\w+): 0\.0 if \1 (<=|>=|<|>) ([-0-9.e]+) else")
    for text in (info.get("prior") or {}).values():
        match = one_side.search(text)
        if match and match.group(1) in box:
            value = float(match.group(3))
            if "<" in match.group(2):
                box[match.group(1)][1] = min(box[match.group(1)][1], value)
            else:
                box[match.group(1)][0] = max(box[match.group(1)][0], value)
        match = re.search(r"omegab\*\(H0/100\)\*\*2 < ([-0-9.e]+)", text)
        if match:
            omegabh2 = float(match.group(1))
    return raw, box, omegabh2


def sigma8_window_text():
    """Return the legend text of the sigma8 window of the broad draws."""
    low, high = SIGMA8_WINDOW
    return rf"${low:g} \leq \sigma_8 \leq {high:g}$"


def probe_inputs(folder, broad_table="prior_25_joint.txt", focused_npz=None):
    """Return the panel parameters, labels, Fisher Gaussian and point sets of one probe.

    With focused_npz (a focused table of the Lambda-CDM native check), the
    Fisher center, names, covariance and focused rows come from that
    table, and only the broad rows from folder/broad_table.

    Arguments:
      folder      = Fisher folder of the probe (reference.json,
                    bounded_covariance.txt, focused_25_joint.txt and the
                    broad table).
      broad_table = file name of the broad points in folder.
      focused_npz = path of a focused table, or None to read the Fisher
                    and the focused rows of folder.

    Returns:
      (params, labels, gauss, focused, broad, center, sigma): the panel
      parameters, their LaTeX labels, the getdist Gaussian, the focused
      and broad rows (n_points, n_params) in panel order, and the Fisher
      center and marginal standard deviations of the panel parameters.
    """
    # Step 1: the Fisher center, names and covariance: of the benchmark,
    # or of the focused table (the inverse of its Fisher precision).
    if focused_npz is None:
        with open(os.path.join(folder, "reference.json")) as stream:
            reference = json.load(stream)
        names = reference["names"]
        center = np.asarray(reference["center"], dtype=float)
        covariance = np.loadtxt(os.path.join(folder, "bounded_covariance.txt"))
    else:
        with np.load(focused_npz, allow_pickle=False) as table:
            names = [str(name) for name in table["names"]]
            center = np.asarray(table["center"], dtype=float)
            covariance = np.linalg.inv(
                np.asarray(table["fisher_precision"], dtype=float)
            )
            focused_values = np.asarray(table["values"], dtype=float).copy()

    # Step 2: the panel parameters, cosmology first, then the NLA pair.
    params = [name for name, _ in JOINT_COSMOLOGY if name in names]
    labels = [label for name, label in JOINT_COSMOLOGY if name in names]
    for suffix, label in (("_A1_1", "A_1^1"), ("_A1_2", "A_1^2")):
        match = [name for name in names if name.endswith(suffix)]
        if 1 == len(match):
            params.append(match[0])
            labels.append(label)
    if len(params) < 2:
        raise ValueError(
            f"{folder}: only {len(params)} panel parameters found; expected "
            "at least two. Check the Fisher names and saved point tables."
        )
    index = [names.index(p) for p in params]

    # Step 3: the Fisher region as a Gaussian in the panel parameters.
    # The block of the covariance (not of the Fisher precision) is the
    # marginal over the other parameters; the block of the precision would
    # hold them fixed. np.ix_(index, index) selects those rows and those
    # columns together.
    gauss = GaussianND(center[index], covariance[np.ix_(index, index)],
                       names=params, labels=labels)

    # Step 4: the two point sets, columns in panel order.
    if focused_npz is None:
        focused_names, focused = read_table(os.path.join(folder, "focused_25_joint.txt"))
    else:
        focused_names, focused = names, focused_values
    broad_names, broad = read_table(os.path.join(folder, broad_table))
    focused = focused[:, [focused_names.index(p) for p in params]]
    broad = broad[:, [broad_names.index(p) for p in params]]
    sigma = np.sqrt(np.diag(covariance)[index])
    return params, labels, gauss, focused, broad, center[index], sigma


@close_created_figures
def draw(shear_folder, joint_folder, output, broad_table="prior_25_joint.txt",
         focused_tables=(None, None)):
    """Draw cosmic shear (lower triangle) and 3x2pt (upper triangle) into output.

    Arguments:
      shear_folder   = Fisher folder of cosmic shear; its benchmark.yaml
                       also gives the prior box.
      joint_folder   = Fisher folder of 3x2pt.
      output         = path of the PNG.
      broad_table    = file name of the broad points in each folder.
      focused_tables = the (shear, 3x2pt) focused tables of the Lambda-CDM
                       native check, or (None, None) for the benchmark
                       folders' own tables.

    Raises:
      ValueError when the two probes have different panel parameters.

    Side effects:
      writes the PNG at output; prints its path.
    """
    lower = probe_inputs(shear_folder, broad_table, focused_tables[0])
    upper = probe_inputs(joint_folder, broad_table, focused_tables[1])
    if lower[0] != upper[0]:
        raise ValueError(f"The probes have different panel parameters: {lower[0]} {upper[0]}")
    params = lower[0]

    # Step 5: axis ranges that hold every point and both Fisher 95%
    # regions, cut at the prior box.
    # 2.5 sigma holds the 95% contours: a 2D 95% ellipse reaches
    # sqrt(5.99) = 2.45 marginal standard deviations along each axis
    limits = {}
    for k, p in enumerate(params):
        values = []
        for _, _, _, focused, broad, center, sigma in (lower, upper):
            values += [focused[:, k].min(), broad[:, k].min(), center[k] - 2.5 * sigma[k],
                       focused[:, k].max(), broad[:, k].max(), center[k] + 2.5 * sigma[k]]
        pad = 0.08 * (max(values) - min(values))
        limits[p] = (min(values) - pad, max(values) + pad)
    # no axis reaches past the prior box: no point can lie there
    raw, box, omegabh2 = allowed_region(shear_folder)
    for p in params:
        if p in raw:
            limits[p] = (max(limits[p][0], raw[p][0]), min(limits[p][1], raw[p][1]))

    # Step 6: both triangles of Fisher regions, the diagonal hidden.
    g = plots.get_subplot_plotter(width_inch=9)
    g.settings.axes_fontsize = 9
    g.settings.axes_labelsize = 12
    g.triangle_plot([lower[2]], params, filled=True, contour_colors=["gray"],
                    upper_roots=[upper[2]], upper_kwargs={"contour_colors": ["gray"]},
                    param_limits=limits)
    n = len(params)
    for i in range(n):
        g.subplots[i, i].set_visible(False)

    # Step 6b: the regions the prior excludes inside the axis ranges (which
    # stop at the parameter box), shaded in every panel: the emulator caps
    # and the Omega_b h^2 cap in the H0-Omega_b panels. Both probes share
    # these limits.
    for i in range(n):
        for j in range(n):
            ax = g.subplots[i, j]
            if i == j or ax is None:
                continue
            x, y = params[j], params[i]
            xlim, ylim = limits[x], limits[y]
            for name, (low, high), axis in ((x, xlim, "x"), (y, ylim, "y")):
                if name not in box:
                    continue
                for a, b in ((low, box[name][0]), (box[name][1], high)):
                    if b > a:
                        if "x" == axis:
                            ax.axvspan(a, b, color=EXCLUDED_COLOR, alpha=0.18,
                                       lw=0, zorder=0)
                        else:
                            ax.axhspan(a, b, color=EXCLUDED_COLOR, alpha=0.18,
                                       lw=0, zorder=0)
            if omegabh2 is not None and {x, y} == {"H0", "omegab"}:
                h0 = np.linspace(limits["H0"][0], limits["H0"][1], 200)
                cap = omegabh2 / (h0 / 100.0) ** 2
                if "H0" == x:
                    ax.fill_between(h0, cap, limits["omegab"][1],
                                    color=EXCLUDED_COLOR, alpha=0.18, lw=0, zorder=0)
                else:
                    ax.fill_betweenx(h0, cap, limits["omegab"][1],
                                     color=EXCLUDED_COLOR, alpha=0.18, lw=0, zorder=0)
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)

    # Step 7: the points; lower panel (i, j) has x = param j, y = param i,
    # upper panel (i, j) has x = param j, y = param i as well.
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            # i > j is below the diagonal: the shear points
            _, _, _, focused, broad, _, _ = lower if i > j else upper
            ax = g.subplots[i, j]
            if ax is None:
                continue
            ax.scatter(broad[:, j], broad[:, i], s=14, marker="s",
                       color=BROAD_COLOR, edgecolors="none", zorder=5)
            ax.scatter(focused[:, j], focused[:, i], s=12, marker="o",
                       color=FOCUSED_COLOR, edgecolors="none", zorder=6)

    # Step 8: getdist's own legend names its sample objects; replace it
    # by one legend above the figure, with the probe of each triangle.
    for legend in list(g.fig.legends):
        legend.remove()
    handles = [Patch(color="gray", alpha=0.6, label="Fisher 68% and 95%"),
               Line2D([], [], ls="none", marker="o", color=FOCUSED_COLOR,
                      label="focused points"),
               Line2D([], [], ls="none", marker="s", color=BROAD_COLOR,
                      label="broad points, " + sigma8_window_text()),
               Patch(color=EXCLUDED_COLOR, alpha=0.18, label="excluded by the prior")]
    legend = g.fig.legend(handles=handles, loc="lower center",
                          bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False,
                          fontsize=13)
    # the title sits just above the legend's measured top edge: draw once
    # so the legend has a size in pixels, then convert its box to figure
    # units (0 bottom, 1 top) with the inverse of transFigure
    g.fig.canvas.draw()
    top = legend.get_window_extent().transformed(g.fig.transFigure.inverted()).y1
    title = g.fig.text(0.5, top + 0.01, "lower triangle: cosmic shear;  upper triangle: 3×2pt",
                       fontsize=14, ha="center", va="bottom",
                       transform=g.fig.transFigure)

    # Step 9: the last column has no bottom panel (its diagonal cell is
    # hidden), so the panel above that cell carries the column's x label.
    # (label and tick sizes copied from a bottom-row panel, which getdist
    # sized itself)
    bottom = g.subplots[n - 1, 0]
    tick_size = bottom.xaxis.get_ticklabels()[0].get_fontsize()
    corner = g.subplots[n - 2, n - 1]
    corner.tick_params(axis="x", labelbottom=True, labelsize=tick_size)
    corner.set_xlabel(f"${upper[1][n - 1]}$",
                      fontsize=bottom.xaxis.label.get_fontsize())
    # savefig, not g.export: the legend and the title sit above the
    # panels, and bbox_extra_artists keeps them inside the saved image
    g.fig.savefig(output, dpi=150, bbox_inches="tight",
                  bbox_extra_artists=[legend, title])
    print(f"wrote {output}", flush=True)


# The panel parameters and labels: the LCDM cosmology and the NLA pair,
# found by suffix (..._A1_1, ..._A1_2).
COSMOLOGY = (("omegam", r"\Omega_m"), ("As_1e9", r"10^9 A_s"), ("ns", r"n_s"),
             ("H0", r"H_0"), ("omegab", r"\Omega_b"))

# Okabe-Ito colors with redundant markers.
HELD_COLOR = "black"


@close_created_figures
def nmodels_points(output, tests_input):
    """Draw the broad, held and focused points over the LCDM Fisher regions.

    Arguments:
      output = folder of nmodels_points.png (created when missing).

    Returns:
      nothing; writes output/nmodels_points.png.
    """
    # Step 1: the point tables.
    with np.load(tests_input("nmodels_points_example2.npz"),
                 allow_pickle=False) as table:
        names = table["names"].tolist()
        values = table["values"]
        held = table["held"].astype(bool)
        # CAMB sigma8 of every broad and held draw (the table's sigma8 step)
        outside = (table["sigma8"] < SIGMA8_WINDOW[0]) | (table["sigma8"] > SIGMA8_WINDOW[1])
    with np.load(tests_input("nmodels_focused_example2.npz"),
                 allow_pickle=False) as table:
        focused_names = table["names"].tolist()
        focused_values = table["values"]
        center_all = table["center"]
        precision = table["fisher_precision"]

    # Step 2: the panel parameters, cosmology first, then the NLA pair.
    params = [name for name, _ in COSMOLOGY if name in focused_names]
    labels = [label for name, label in COSMOLOGY if name in focused_names]
    for suffix, label in (("_A1_1", "A_1^1"), ("_A1_2", "A_1^2")):
        match = [name for name in focused_names if name.endswith(suffix)]
        if 1 == len(match):
            params.append(match[0])
            labels.append(label)

    # Step 3: the Fisher region of the focused draws, marginalized to the
    # panel parameters (the inverse precision, then its panel block; the
    # block of the precision itself would hold the other parameters
    # fixed). np.ix_(index, index) selects those rows and those columns.
    index = [focused_names.index(p) for p in params]
    covariance = np.linalg.inv(precision)[np.ix_(index, index)]
    center = center_all[index]
    gauss = GaussianND(center, covariance, names=params, labels=labels)

    # Step 4: the three point sets in panel order.
    columns = [names.index(p) for p in params]
    broad = values[~held][:, columns]
    held_points = values[held][:, columns]
    focused = focused_values[:, index]
    stray = values[outside][:, columns]

    # Step 5: axis ranges that hold every point and the Fisher 95% region,
    # cut at the prior box.
    # 2.5 sigma holds the 95% contours: a 2D 95% ellipse reaches
    # sqrt(5.99) = 2.45 marginal standard deviations along each axis
    sigma = np.sqrt(np.diag(covariance))
    raw, box, _ = allowed_region(tests_input("fisher_reference"))
    every = np.vstack((broad, held_points, focused))
    limits = {}
    for k, p in enumerate(params):
        low = min(every[:, k].min(), center[k] - 2.5 * sigma[k])
        high = max(every[:, k].max(), center[k] + 2.5 * sigma[k])
        pad = 0.08 * (high - low)
        limits[p] = (low - pad, high + pad)
        if p in raw:
            limits[p] = (max(limits[p][0], raw[p][0]), min(limits[p][1], raw[p][1]))

    # Step 6: the Fisher regions in the lower triangle, the diagonal hidden.
    g = plots.get_subplot_plotter(width_inch=7)
    g.settings.axes_fontsize = 9
    g.settings.axes_labelsize = 12
    g.triangle_plot([gauss], params, filled=True, contour_colors=["gray"],
                    param_limits=limits)
    n = len(params)
    for i in range(n):
        g.subplots[i, i].set_visible(False)

    # Step 7: the excluded regions, then the points.
    for i in range(1, n):
        for j in range(i):
            ax = g.subplots[i, j]
            x, y = params[j], params[i]
            for name, (low, high), axis in ((x, limits[x], "x"), (y, limits[y], "y")):
                if name not in box:
                    continue
                # the parts of the axis range outside the prior box, below
                # its minimum and above its maximum; a vertical band for the
                # x parameter, a horizontal one for the y parameter
                for a, b in ((low, box[name][0]), (box[name][1], high)):
                    if b > a:
                        span = ax.axvspan if "x" == axis else ax.axhspan
                        span(a, b, color=EXCLUDED_COLOR, alpha=0.18, lw=0, zorder=0)
            ax.scatter(broad[:, j], broad[:, i], s=14, marker="s",
                       color=BROAD_COLOR, edgecolors="none", zorder=5)
            ax.scatter(held_points[:, j], held_points[:, i], s=20, marker="^",
                       color=HELD_COLOR, edgecolors="none", zorder=6)
            ax.scatter(focused[:, j], focused[:, i], s=12, marker="o",
                       color=FOCUSED_COLOR, edgecolors="none", zorder=7)
            if 0 < len(stray):
                ax.scatter(stray[:, j], stray[:, i], s=40, marker="x",
                           color="black", linewidths=1.2, zorder=8)
            ax.set_xlim(limits[x])
            ax.set_ylim(limits[y])

    # Step 8: one legend in the empty upper triangle.
    for legend in list(g.fig.legends):
        legend.remove()
    handles = [Patch(color="gray", alpha=0.6, label="ΛCDM Fisher 68% and 95%"),
               Line2D([], [], ls="none", marker="o", color=FOCUSED_COLOR,
                      label="focused draws"),
               Line2D([], [], ls="none", marker="s", color=BROAD_COLOR,
                      label="broad draws, " + sigma8_window_text()),
               Line2D([], [], ls="none", marker="^", color=HELD_COLOR,
                      label="held draws, " + sigma8_window_text()),
               Patch(color=EXCLUDED_COLOR, alpha=0.18, label="excluded by the prior")]
    if 0 < len(stray):
        handles.append(Line2D([], [], ls="none", marker="x", color="black",
                              label=r"$\sigma_8$ outside the window"))
    # anchored at the top edge of the first drawn panel row (row 0 is the
    # hidden diagonal), at the right edge of the last column, so it hangs
    # into the empty upper triangle instead of sitting above the panels
    # (which would make the saved figure taller). get_position gives a
    # panel's box in figure units (0 to 1), the units of bbox_to_anchor
    # for a figure legend.
    top = g.subplots[1, 0].get_position().y1
    right = g.subplots[-1, -1].get_position().x1
    g.fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(right, top),
                 frameon=False, fontsize=11)
    os.makedirs(output, exist_ok=True)
    path = os.path.join(output, "nmodels_points.png")
    g.fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"wrote {path}", flush=True)


ALIGNMENT = (("_A1_1", "A_1^1"), ("_A1_2", "A_1^2"))

# Okabe-Ito colors with redundant markers.
FOCUSED = dict(marker="o", color="#0072B2", s=12, zorder=7)
BROAD = dict(marker="s", color="#E69F00", s=14, zorder=5)
HELD = dict(marker="^", color="black", s=20, zorder=6)
BOUNDARY = dict(marker="*", color="#D55E00", s=120, zorder=8, clip_on=False)


def panels(names, extra=()):
    """Return the panel parameters and labels found in names.

    Arguments:
      names = list of the parameter names of a point table.
      extra = tuple of further (name suffix, LaTeX label) pairs, searched
              after ALIGNMENT.

    Returns:
      (params, labels): the COSMOLOGY names present in names, then each
      suffix that matches exactly one name.
    """
    params = [n for n, _ in COSMOLOGY if n in names]
    labels = [l for n, l in COSMOLOGY if n in names]
    # the * unpacks both tuples into one: the ALIGNMENT pairs, then extra
    for suffix, label in (*ALIGNMENT, *extra):
        match = [n for n in names if n.endswith(suffix)]
        if 1 == len(match):
            params.append(match[0])
            labels.append(label)
    return params, labels


@close_created_figures
def triangle(tests_input, params, labels, center, covariance, sets, handles, output, bounds=None):
    """Draw the Fisher regions and the point sets into one triangle.

    Arguments:
      params, labels     = panel parameters and their LaTeX labels.
      center, covariance = the Fisher Gaussian in the panel parameters.
      sets               = list of (points array in panel order, scatter style).
      handles            = legend entries.
      output             = path of the PNG.
      bounds             = optional {parameter: (lower, upper)} that also cut
                           the axes (a study's own prior, for parameters the
                           benchmark lacks).

    Side effects:
      writes the PNG at output; prints its path.
    """
    if len(params) < 2 or not sets:
        raise ValueError(
            f"triangle has {len(params)} parameters and {len(sets)} point "
            "sets; expected at least two parameters and one set. Check "
            "the saved bank and panel selection."
        )
    for points, _ in sets:
        if points.ndim != 2 or points.shape[1] != len(params):
            raise ValueError(
                f"triangle point set has shape {points.shape}; expected "
                f"(rows, {len(params)}). Check the saved bank."
            )
    gauss = GaussianND(center, covariance, names=params, labels=labels)
    # 2.5 sigma holds the 95% contours: a 2D 95% ellipse reaches
    # sqrt(5.99) = 2.45 marginal standard deviations along each axis
    sigma = np.sqrt(np.diag(covariance))
    every = np.vstack([points for points, _ in sets])
    raw, box, _ = allowed_region(tests_input("fisher_reference"))
    limits = {}
    for k, p in enumerate(params):
        low = min(every[:, k].min(), center[k] - 2.5 * sigma[k])
        high = max(every[:, k].max(), center[k] + 2.5 * sigma[k])
        pad = 0.1 * (high - low)
        limits[p] = (low - pad, high + pad)
        if p in raw:
            limits[p] = (max(limits[p][0], raw[p][0]), min(limits[p][1], raw[p][1]))
        if bounds is not None and p in bounds:
            limits[p] = (max(limits[p][0], bounds[p][0]), min(limits[p][1], bounds[p][1]))

    g = plots.get_subplot_plotter(width_inch=7.5)
    g.settings.axes_fontsize = 9
    g.settings.axes_labelsize = 12
    g.triangle_plot([gauss], params, filled=True, contour_colors=["gray"],
                    param_limits=limits)
    n = len(params)
    for i in range(n):
        g.subplots[i, i].set_visible(False)
    for i in range(1, n):
        for j in range(i):
            ax = g.subplots[i, j]
            x, y = params[j], params[i]
            for name, (low, high), axis in ((x, limits[x], "x"), (y, limits[y], "y")):
                if name not in box:
                    continue
                # the parts of the axis range outside the prior box, below
                # its minimum and above its maximum; a vertical band for the
                # x parameter, a horizontal one for the y parameter
                for a, b in ((low, box[name][0]), (box[name][1], high)):
                    if b > a:
                        span = ax.axvspan if "x" == axis else ax.axhspan
                        span(a, b, color=EXCLUDED_COLOR, alpha=0.18, lw=0, zorder=0)
            for points, style in sets:
                ax.scatter(points[:, j], points[:, i], edgecolors="none", **style)
            ax.set_xlim(limits[x])
            ax.set_ylim(limits[y])
    for legend in list(g.fig.legends):
        legend.remove()
    # anchored at the top edge of the first drawn panel row (row 0 is the
    # hidden diagonal) and the right edge of the last column, so it hangs
    # into the empty upper triangle instead of making the figure taller
    top = g.subplots[1, 0].get_position().y1
    right = g.subplots[-1, -1].get_position().x1
    g.fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(right, top),
                 frameon=False, fontsize=11)
    g.fig.savefig(output, dpi=150, bbox_inches="tight")
    print(f"wrote {output}", flush=True)


def bias_points(output, tests_input, bias_folder, last_bin):
    """Draw the 50 points of the low-rank clustering study.

    Arguments:
      output = folder of nonlimber_bias_points.png.
    """
    folder = tests_input(f"data_vector/figures/{bias_folder}")
    with np.load(os.path.join(folder, "bias_points.npz"), allow_pickle=False) as table:
        names = table["names"].tolist()
        values = table["values"]
        group = table["group"]
    with np.load(os.path.join(folder, "fisher.npz"), allow_pickle=False) as fisher:
        fisher_names = [str(n) for n in fisher["names"]]
        center_all = fisher["center"]
        precision = fisher["fisher"]
        # the study's own prior box (b_2 is flat in -3 < b_2 < 3)
        bounds = {n: (lo, hi) for n, lo, hi in zip(fisher_names, fisher["lower"], fisher["upper"])}
    params, labels = panels(names, extra=(("_B2_1", "b_2^1"), (f"_B2_{last_bin}", f"b_2^{last_bin}")))
    index = [fisher_names.index(p) for p in params]
    # Marginalizing over the parameters off the panels: invert the whole
    # Fisher matrix, then keep the block of the panel parameters (the block
    # of the Fisher matrix itself would hold the others fixed). np.ix_
    # selects those rows and those columns together.
    covariance = np.linalg.inv(precision)[np.ix_(index, index)]
    columns = [names.index(p) for p in params]
    # a comparison with the group array gives a boolean row mask: the
    # broad draws are the rows of group "prior"
    sets = [(values["prior" == group][:, columns], BROAD),
            (values["focused" == group][:, columns], FOCUSED)]
    handles = [Patch(color="gray", alpha=0.6, label="study Fisher 68% and 95%"),
               Line2D([], [], ls="none", label="focused draws", **_legend(FOCUSED)),
               Line2D([], [], ls="none", label="broad draws, " + sigma8_window_text(), **_legend(BROAD)),
               Patch(color=EXCLUDED_COLOR, alpha=0.18, label="excluded by the prior")]
    triangle(tests_input, params, labels, center_all[index], covariance, sets, handles,
             os.path.join(output, "nonlimber_bias_points.png"), bounds=bounds)


def tolerance_points(output, tests_input, tests, allow_redraw):
    """Draw the N-random-models points and the three boundary points.

    Arguments:
      output = folder of nonlimber_tolerance_points.png.
    """
    with np.load(tests_input("nmodels_points_example2.npz"), allow_pickle=False) as table:
        names = table["names"].tolist()
        values = table["values"]
        held = table["held"].astype(bool)
    with np.load(tests_input("nmodels_focused_example2.npz"), allow_pickle=False) as table:
        focused_names = table["names"].tolist()
        focused_values = table["values"]
        center_all = table["center"]
        precision = table["fisher_precision"]
    source = tests_input("data_vector/figures/nonlimber_cap_reference.json")
    if os.path.isfile(source) or not allow_redraw:
        with open(source) as stream:
            record = json.load(stream)
        edge = [row["point"] for row in record["points"] if "boundary" == row["kind"]]
    else:
        # Before the first run, plot the points the joint refinement will
        # evaluate: the shared boundary rule on the broad points, with the
        # Omega_m prior of the example yaml the tests read (tests_input above
        # put cosmolike_core on the import path).
        from cobaya.yaml import yaml_load_file
        from shared_test_units.baseline_yamls import yaml_path
        from shared_test_units.nonlimber_checks import edge_points

        info = yaml_load_file(yaml_path(tests_dir=tests, relative="EXAMPLE_EVALUATE2.yaml"))
        points = [dict(zip(names, row, strict=True)) for row in values]
        edge = edge_points(info=info, points=points, held=held)
    params, labels = panels(focused_names)
    index = [focused_names.index(p) for p in params]
    # marginalized to the panel parameters, as in bias_points
    covariance = np.linalg.inv(precision)[np.ix_(index, index)]
    columns = [names.index(p) for p in params]
    # one row per boundary point, its values in panel order
    boundary = np.array([[point[p] for p in params] for point in edge])
    sets = [(values[~held][:, columns], BROAD), (values[held][:, columns], HELD),
            (focused_values[:, index], FOCUSED), (boundary, BOUNDARY)]
    handles = [Patch(color="gray", alpha=0.6, label="ΛCDM Fisher 68% and 95%"),
               Line2D([], [], ls="none", label="focused draws", **_legend(FOCUSED)),
               Line2D([], [], ls="none", label="broad draws, " + sigma8_window_text(), **_legend(BROAD)),
               Line2D([], [], ls="none", label="held draws", **_legend(HELD)),
               Line2D([], [], ls="none", label="boundary points",
                      **_legend(BOUNDARY)),
               Patch(color=EXCLUDED_COLOR, alpha=0.18, label="excluded by the prior")]
    triangle(tests_input, params, labels, center_all[index], covariance, sets, handles,
             os.path.join(output, "nonlimber_tolerance_points.png"))


def _legend(style):
    """Return the Line2D marker arguments of a scatter style."""
    return {"marker": style["marker"], "color": style["color"],
            "markersize": 11 if "*" == style["marker"] else 6}


# Draw LCDM and evolving-dark-energy prediction errors by model.
#
# Each record supplies focused and broad distances from a refined prediction,
# plus parameter coordinates. ``draw`` shows those distances and Fisher
# contours in the requested planes; ``fisher_contours`` reconstructs a plane
# from the committed forecast when the record does not store it.

def fisher_contours(
    accuracy,
    row,  # 0 for the LCDM record, 1 for the w0wa record
    tokens,  # (x name, y name) of the plane
):
    """Return the 68% and 95% Fisher ellipses of one plane from the committed summaries.

    The LCDM row reads the N-models summary fisher_reference/lcdm_forecast/
    3x2pt.json (covariance = inverse of its conditional precision; the
    same ellipses fisher_region.write_focused_contours draws in the
    Omega_m-10^9 A_s plane); the w0wa row reads the committed 3x2pt bank
    (accuracy_driver.contours: its bounded covariance and center).

    Arguments:
      accuracy = project w0wa accuracy driver.
      row    = 0 for the LCDM record, 1 for the w0wa record.
      tokens = (x name, y name) of the plane, as in --pairs.

    Returns:
      {'68': [x, y] pairs, '95': [x, y] pairs}.
    """
    from scipy.stats import chi2

    resolve_pairs, _ = accuracy.figure_helpers()
    spec = ':'.join(tokens)
    if 1 == row:
        metadata = json.loads((accuracy.REFERENCE / '3x2pt' / 'reference.json').read_text())
        plane = resolve_pairs(names=metadata['names'], spec=spec)[0]
        return accuracy.contours('3x2pt', metadata, plane)
    summary = json.loads((accuracy.TESTS / 'fisher_reference/lcdm_forecast/3x2pt.json').read_text())
    plane = resolve_pairs(names=summary['names'], spec=spec)[0]
    indices = list(plane['columns'])
    # Marginalizing over the other parameters of the summary: invert the
    # whole precision matrix first, then keep the 2x2 sub-block of the
    # plane. The sub-block of the precision, inverted, would instead give
    # the conditional covariance (the other parameters held fixed), which
    # is smaller. np.ix_(indices, indices) selects those rows and those
    # columns together.
    covariance = np.linalg.inv(np.array(summary['precision']))[np.ix_(indices, indices)]
    center = np.array(summary['center'])[indices]
    # The ellipse of probability p of a 2D Gaussian: the points x with
    # (x - c)^T C^-1 (x - c) = r^2, where r^2 = chi2.ppf(p, df=2) is the
    # chi-squared quantile with 2 degrees of freedom (2.28 at 68%, 5.99 at
    # 95%). With the Cholesky factor L (C = L L^T), x = c + r L u maps the
    # unit circle u onto that ellipse.
    root = np.linalg.cholesky(covariance)
    # 257 angles from 0 to 2 pi, both ends included, close the curve
    angle = np.linspace(0, 2 * np.pi, 257)
    circle = np.array([np.cos(angle), np.sin(angle)])
    result = {}
    for probability in ('68', '95'):
        radius = np.sqrt(chi2.ppf(float(probability) / 100, df=2))
        # center[:, None] is a (2, 1) column, added to each of the 257
        # columns of r L u (2, 257); .T gives one [x, y] row per angle
        result[probability] = (center[:, None] + radius * root @ circle).T.tolist()
    return result


@close_created_figures
def draw_w0wa(
    accuracy,
    fisher_contours,
    w0wa_path,  # results.json of the w0wa 3x2pt accuracy run
    output,  # PNG path to write
    pairs=None,  # --pairs text; None = the default planes both records carry
):
    """Draw the LCDM and w0wa records, one row each, in the --pairs planes.

    Arguments:
      accuracy  = project w0wa accuracy driver.
      fisher_contours = project contour function for a named plane.
      w0wa_path = results.json of the w0wa 3x2pt accuracy run.
      output    = PNG path to write.
      pairs     = the --pairs text, or None for the default planes.

    Returns:
      nothing; writes output.

    Raises:
      ValueError when a record has the wrong model, a score or a plotted
      coordinate is not finite, or a plane does not resolve.
    """
    _, pair_coordinates = accuracy.figure_helpers()
    # figure_helpers put cosmolike_core on the path
    from shared_test_units.figures import DELTA_CHI2_COLOR_RANGE
    records = [accuracy.lcdm_record(), json.loads(w0wa_path.read_text())]
    if records[1]['model_label'] != 'w0wa 3x2pt':
        raise ValueError('The second record must be the w0wa 3×2pt result')
    planes = accuracy.record_planes(records, pairs)
    if pairs is None:
        # the default planes, then the intrinsic-alignment plane
        planes += accuracy.record_planes(records, ':'.join(accuracy.IA_PAIR))
    if not planes:
        raise ValueError(
            f"requested planes {pairs!r} resolved to none; expected at least "
            "one plane. Check --pairs and the record parameter names."
        )
    # the scores of each row: its score panel fits its own range
    score_arrays = [[], []]
    for row, record in enumerate(records):
        focused = record['points']['focused']
        broad = record['points']['broad']
        selected = record['selected']
        focused_scores = np.asarray(record['focused_delta_chi2'][selected])
        broad_scores = np.asarray(record['broad']['selected']['delta_chi2'])
        # the LCDM record has 50 broad and held points, the w0wa record 25
        if len(focused) != 25 or len(broad) not in (25, 50):
            raise ValueError('Each model needs 25 focused and 25 or 50 broad points')
        if (25,) != focused_scores.shape or (len(broad),) != broad_scores.shape:
            raise ValueError('Each model needs one score per plotted point')
        names = list(focused[0])
        for group in (focused, broad):
            group_values = accuracy.record_point_values(group, names)
            for plane in planes:
                plane_of_record = plane['per_record'][row]
                x, y = pair_coordinates(pair=plane_of_record, values=group_values)
                if not np.isfinite(x).all() or not np.isfinite(y).all():
                    raise ValueError('The plotted parameters must be finite')
        for score in (focused_scores, broad_scores):
            if not np.isfinite(score).all() or (score < 0).any():
                raise ValueError('Prediction distances must be finite and nonnegative')
        score_arrays[row].extend((focused_scores, broad_scores))
        if 'post' in record['broad']:
            # the postprocessing squares share the score axis
            post_scores = np.asarray(record['broad']['post']['delta_chi2'])
            if (post_scores.shape != (len(broad),) or not np.isfinite(post_scores).all()
                    or (post_scores < 0).any()):
                raise ValueError(
                    f"record row {row} has invalid postprocessing scores; "
                    f"expected {len(broad)} finite nonnegative values. "
                    "Regenerate the accuracy record."
                )
            score_arrays[row].append(post_scores)

    floors, ceilings = [], []
    for arrays in score_arrays:
        row_scores = np.concatenate(arrays)
        # the range holds the scores and the 0.2 line, with a factor 3 of
        # margin; the floor 1e-12 keeps it positive on the log axis, and a
        # score below the floor is drawn at the floor (np.maximum below)
        floors.append(max(min(float(row_scores.min()), 0.2) / 3, 1.e-12))
        ceilings.append(max(float(row_scores.max()), 0.2) * 3)
    # the shared delta chi2 color scale of the accuracy figures
    norm = LogNorm(vmin=DELTA_CHI2_COLOR_RANGE[0], vmax=DELTA_CHI2_COLOR_RANGE[1])
    # one score column and one column per plane, each as wide as in the
    # two-column figure
    ncols = 1 + len(planes)
    fig, axes = plt.subplots(2, ncols, figsize=(11.25 * ncols / 2, 8.34),
                             squeeze=False, constrained_layout=True)
    for row, record in enumerate(records):
        floor = floors[row]
        focused = record['points']['focused']
        broad = record['points']['broad']
        selected = record['selected']
        names = list(focused[0])
        broad_values = accuracy.record_point_values(broad, names)
        focused_values = accuracy.record_point_values(focused, names)
        # x of the first plane: the horizontal coordinate of the score panel
        first = planes[0]['per_record'][row]
        broad_x, _ = pair_coordinates(pair=first, values=broad_values)
        focused_x, _ = pair_coordinates(pair=first, values=focused_values)
        focused_scores = np.asarray(record['focused_delta_chi2'][selected])
        broad_scores = np.asarray(record['broad']['selected']['delta_chi2'])
        axes[row, 0].scatter(
            broad_x, np.maximum(broad_scores, floor),
            c=broad_scores, norm=norm, cmap='viridis', marker='o')
        if 'post' in record['broad']:
            post_scores = np.asarray(record['broad']['post']['delta_chi2'])
            axes[row, 0].scatter(
                broad_x, np.maximum(post_scores, floor),
                c=post_scores, norm=norm, cmap='viridis', marker='s')
        axes[row, 0].scatter(
            focused_x, np.maximum(focused_scores, floor),
            c=focused_scores, norm=norm, cmap='viridis', marker='^')
        saved = accuracy.saved_record_contours(record)
        for column, plane in enumerate(planes, start=1):
            entry = plane['per_record'][row]
            for values, scores, marker in ((broad_values, broad_scores, 'o'),
                                           (focused_values, focused_scores, '^')):
                # (x, y) of every point in the plane
                x, y = pair_coordinates(pair=entry, values=values)
                colored = axes[row, column].scatter(
                    x, y, c=scores, norm=norm, cmap='viridis', marker=marker)
            # the Fisher contours: the record's own for its stored plane,
            # else computed from the committed summaries
            contour_levels = saved.get(tuple(plane['tokens']))
            if contour_levels is None:
                contour_levels = fisher_contours(row, plane['tokens'])
            for probability, style in (('68', '-'), ('95', '--')):
                contour = np.asarray(contour_levels[probability])
                if contour.ndim != 2 or contour.shape[1] != 2:
                    raise ValueError('A Fisher contour must have two coordinates')
                axes[row, column].plot(contour[:, 0], contour[:, 1], color='black',
                                       linewidth=1.8, linestyle=style)
        axes[row, 0].axhline(0.2, color='black', linestyle='--')
        axes[row, 0].set_yscale('log')
        axes[row, 0].set_ylim(floor, ceilings[row])
        axes[row, 0].set_ylabel(r'$\Delta\chi^2$', fontsize=24)
        axes[row, 0].set_title(
            r'$\Lambda$CDM 3×2pt' if row == 0 else r'$w_0w_a$CDM 3×2pt',
            fontsize=19)
        axes[row, 0].set_xlabel(planes[0]['labels'][0], fontsize=24)
        for column, plane in enumerate(planes, start=1):
            axes[row, column].set_ylabel(plane['labels'][1], fontsize=24)
            axes[row, column].set_xlabel(plane['labels'][0], fontsize=24)
        for axis in axes[row]:
            axis.tick_params(axis='both', labelsize=19)
    # every scatter shares norm and cmap, so the last one stands for all;
    # ax=axes[:, 1:] takes the room of the bar from the plane panels
    fig.colorbar(colored, ax=axes[:, 1:], label=r'$\Delta\chi^2$', extend='both')
    # One shared legend above the panels, in gray: the marker shape names the
    # point set, the color of a drawn point is its delta chi2. The
    # postprocessing squares are listed only when a record holds them.
    entries = [('o', 'broad draws (MCMC)')]
    if any('post' in record['broad'] for record in records):
        entries.append(('s', 'broad draws (postprocessing)'))
    entries.append(('^', 'focused draws (MCMC)'))
    handles = [Line2D([], [], color='gray', marker=marker, linestyle='none',
                      markersize=10, label=label)
               for marker, label in entries]
    # 'outside upper center' asks constrained_layout to keep a strip above
    # the panels for the legend
    fig.legend(handles=handles, loc='outside upper center', ncol=len(handles),
               frameon=False, fontsize=17)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


# Draw postprocessing accuracy and cost from a survey's saved records.
#
# The records group integration-grid candidates, control rungs and
# non-Limber caps. ``load`` turns those rows into ordered sections;
# ``plot_probe`` draws each section's distance and relative time, with a
# shared legend and an overlap check before saving the PNG and PDF.

# probe -> (name, color, marker); Okabe-Ito colors as in the native
# integration figure
PROBES = {
    "shear": ("cosmic shear", "#0072B2", "o"),
    "3x2pt": (r"3$\times$2pt", "#CC79A7", "D"),
}
# row groups of a record, in drawing order: (record key, legend text,
# marker, filled); None takes the probe marker
GROUPS = (("candidates", "integration grid", None, True),
          ("rungs", "controls", None, False),
          ("combined", "all three +", "h", False),
          ("nonlimber", "non-Limber cap", "s", False),
          ("nonlimber_combined", "all three + cap +", "p", False))
# the name of each row group, written once above its first row; the
# non-Limber combined rows take one name per cap
GROUP_NAMES = {"candidates": "integration grid", "rungs": "controls",
               "combined": "all three +", "nonlimber": "non-Limber",
               "nonlimber_combined": "all three + cap {cap} +"}
# a section of the figure (a pair of panels with its own row axis) starts
# at this group when the record has it; from there the named blocks are
# packed into sections of at most SECTION_ROWS rows (or the length of the
# first section, when longer)
SECTION_START = "nonlimber"
SECTION_ROWS = 45
# short tick names of the controls a rung changes
SHORT = {"accuracyboost": "boost", "internal_accuracyboost": "internal boost",
         "lmax": "lmax"}


def tick_label(row):
    """Return the x tick text of one table row of a record.

    A grid row reads "(level,ss,gs,gg)". A rung reads its changed controls
    ("boost 2", "lmax 200000"); the rung that changes accuracyboost,
    internal_accuracyboost and lmax together reads "all three". A combined
    row keeps its label ("all three + (4,1,1,1)"). A rung part
    "grid_best=<g>" or "integration=<g>" puts its grid setting after the
    controls ("all three + grid best <g>").

    Arguments:
      row = dict, one table row of a record: a grid row holds
            "integration" (level, ss, gs, gg factors); a rung holds
            "control", its "key=value" parts joined by "+".
    """
    # Keep combined control labels short while retaining the grid setting that distinguishes them.
    if "control" not in row:
        return "(" + ",".join(f"{float(value):g}" for value in row["integration"]) + ")"
    if row["control"].startswith("all three"):
        return row["control"]
    words = []
    grid = ""
    for part in row["control"].split("+"):
        key, value = part.split("=", 1)
        if "grid_best" == key:
            grid = " + grid best " + value
        elif "integration" == key:
            grid = " + " + value
        else:
            words.append(f"{SHORT.get(key, key)} {value}")
    if 3 == len(words):
        return "all three" + grid
    return ", ".join(words) + grid


def load(path):
    """Read one record and return what the figure draws.

    Arguments:
      path = Path of one cosmolike_postprocessing.json record.

    Returns:
      dict with 'largest', 'median' and 'time' (one value per row: the
      largest and the median delta chi2 and the time over the MCMC time),
      'ticks' (short tick texts: a combined row reads "+(l,ss,gs,gg)", a
      non-Limber row "cap c"), 'names' ({first row of a block: its name}),
      'groups' (one (start, stop, legend text, marker, filled) per row
      group of GROUPS the record has), 'sections' (list of (start, stop):
      the rows before SECTION_START, then the named blocks from it packed
      in order into sections of at most SECTION_ROWS rows), 'selected'
      (row index) and 'threshold'.

    Raises:
      ValueError when the MCMC integration setting is not a grid row or a
      value is not finite and positive.
    """
    record = json.loads(path.read_text())
    rows = []
    groups = []
    ticks = []
    names = {}
    sections = []
    for key, text, marker, filled in GROUPS:
        if not record.get(key):
            continue
        if SECTION_START == key:
            sections.append(len(rows))
        groups.append((len(rows), len(rows) + len(record[key]), text, marker, filled))
        for row in record[key]:
            if "nonlimber_combined" == key:
                # one name per cap, above its first row
                name = GROUP_NAMES[key].format(cap=row["cap"])
                if name not in names.values():
                    names[len(rows)] = name
            elif not ticks or len(rows) == groups[-1][0]:
                names[len(rows)] = GROUP_NAMES[key]
            if "nonlimber" == key:
                ticks.append(f"cap {row['cap']}")
            elif key in ("combined", "nonlimber_combined"):
                ticks.append("+" + tick_label({"integration": row["integration"]}))
            else:
                ticks.append(tick_label(row))
            rows.append(row)
    if not rows:
        raise ValueError(
            f"{path}: no postprocessing rows found; expected at least one "
            "candidate. Regenerate the postprocessing record."
        )
    # the first section ends at SECTION_START; the blocks after it are
    # packed into sections, a new one when the next block would not fit
    starts = [0]
    if sections:
        limit = max(SECTION_ROWS, sections[0])
        starts.append(sections[0])
        blocks = sorted(first for first in names if first >= sections[0]) + [len(rows)]
        for index in range(1, len(blocks) - 1):
            if blocks[index + 1] - starts[-1] > limit:
                starts.append(blocks[index])
    sections = list(zip(starts, starts[1:] + [len(rows)]))
    # the MCMC integration setting, one value per key of record["keys"];
    # its grid row gives the time unit of the lower panels
    mcmc = [float(record["mcmc_controls"]["likelihood"][key]) for key in record["keys"]]
    base = None
    for row in record["candidates"]:
        if [float(value) for value in row["integration"]] == mcmc:
            base = row["cosmolike_seconds"]
    if base is None:
        raise ValueError(f"{path}: no grid row has the MCMC integration setting {mcmc}")
    if not np.isfinite(base) or base <= 0:
        raise ValueError(
            f"{path}: MCMC row time is {base}; expected a positive finite "
            "time. Regenerate the postprocessing record."
        )
    largest = np.array([row["max_delta_chi2"] for row in rows])
    median = np.array([row["median_delta_chi2"] for row in rows])
    time = np.array([row["cosmolike_seconds"] for row in rows]) / base
    if not (np.isfinite(largest).all() and np.isfinite(median).all()
            and np.isfinite(time).all() and (time > 0).all()):
        raise ValueError(f"{path}: a delta chi2 or a time is not finite and positive")
    return {"ticks": ticks, "names": names, "largest": largest, "median": median,
            "time": time, "groups": groups, "sections": sections,
            "selected": record["post"], "threshold": record["threshold"]}


def log_range(values, include, margin):
    """Return a log-axis range around the values and include, times margin.

    Arguments:
      values  = float array of the plotted values.
      include = tuple of values the range must also hold (the limit line).
      margin  = factor > 1 that divides the low end and multiplies the high
                end.

    Returns:
      (low, high), both positive.
    """
    if 0 == np.size(values) or 0 == len(include):
        raise ValueError(
            "log range has no values or reference levels; expected both. "
            "Check the postprocessing record."
        )
    # the floor 1e-14 keeps the low end positive on the log axis when a
    # delta chi2 is exactly 0
    low = max(min(np.min(values), *include), 1.e-14)
    high = max(np.max(values), *include)
    return low / margin, high * margin


@close_created_figures
def plot_probe(entry, probe, output):
    """Draw the figure of one probe from load() and write it.

    One pair of panels (delta chi2 above, time below) per section of rows,
    with block names above the delta chi2 panel and the probe name to the
    right. The width is 18 in, or 0.4 in per row when that is wider.

    Arguments:
      entry  = load() of the probe's record.
      probe  = key of PROBES.
      output = path of the figure without its suffix; .png (180 dpi) and .pdf are
               written.

    Raises:
      ValueError when the legend touches a panel or a name, or two names
      touch.
    """
    title, color, marker = PROBES[probe]
    sections = entry["sections"]
    if not sections or not entry["names"]:
        raise ValueError(
            f"{probe}: no plot sections or block names; expected at least "
            "one of each. Check the postprocessing record."
        )
    longest = 0
    for start, stop in sections:
        longest = max(longest, stop - start)
    # rows: per section the two panels, then a spacer for the tick labels
    # before the next section
    ratios = []
    for index in range(len(sections)):
        ratios += [1.0, 1.0]
        if index < len(sections) - 1:
            ratios.append(1.0)
    figure = plt.figure(figsize=(max(18.0, 0.4 * longest), 4.0 * sum(ratios)))
    grid = figure.add_gridspec(len(ratios), 1, height_ratios=ratios, hspace=0.08)
    threshold = entry["threshold"]
    x = np.arange(len(entry["ticks"]))
    pairs = []
    names = []
    for index, (start, stop) in enumerate(sections):
        upper = figure.add_subplot(grid[3 * index])
        lower = figure.add_subplot(grid[3 * index + 1], sharex=upper)
        pairs.append((upper, lower))
        for ax, values in ((upper, entry["largest"]), (lower, entry["time"])):
            # the selected row: a light gray band behind the data
            if start <= entry["selected"] < stop:
                ax.axvspan(entry["selected"] - 0.45, entry["selected"] + 0.45,
                           color="0.9", linewidth=0, zorder=0)
            if ax is upper:
                # the median of each row joins its largest value by a thin
                # gray line, so each row reads as a range
                ax.vlines(x[start:stop], entry["median"][start:stop],
                          entry["largest"][start:stop], color="0.6", linewidth=1.0,
                          zorder=2)
            for first in entry["names"]:
                if start < first < stop:
                    # a thin divider before every named block after the first
                    ax.axvline(first - 0.5, color="0.5", linewidth=0.8, zorder=1)
            for group_start, group_stop, _, group_marker, filled in entry["groups"]:
                low = max(group_start, start)
                high = min(group_stop, stop)
                if low >= high:
                    continue
                face = color if filled else "white"
                shown = marker if group_marker is None else group_marker
                ax.scatter(x[low:high], values[low:high], s=90, marker=shown,
                           facecolors=face, edgecolors=color, linewidths=1.8, zorder=3)
                if ax is upper:
                    # the median: a small triangle, filled like its group
                    ax.scatter(x[low:high], entry["median"][low:high], s=45,
                               marker="v", facecolors=face, edgecolors=color,
                               linewidths=1.3, zorder=3)
            ax.set_yscale("log")
            ax.tick_params(axis="y", labelsize=19)
        upper.axhline(threshold, color="black", linestyle="--", linewidth=1.5, zorder=2)
        lower.axhline(1.0, color="0.5", linewidth=1.0, zorder=2)
        upper.set_ylim(*log_range(np.concatenate([entry["largest"][start:stop],
                                                  entry["median"][start:stop]]),
                                  (threshold,), 2.0))
        lower.set_ylim(*log_range(entry["time"][start:stop], (1.0,), 1.4))
        upper.set_xlim(start - 0.6, stop - 0.4)
        upper.set_ylabel(r"$\Delta\chi^2$", fontsize=24)
        lower.set_ylabel("time / MCMC", fontsize=24)
        upper.tick_params(axis="x", labelbottom=False)
        lower.set_xticks(x[start:stop])
        lower.set_xticklabels(entry["ticks"][start:stop], rotation=90, fontsize=19)
        # each block named once above its first row; a name that would
        # touch the one before goes one level up. Text sizes in pixels
        # (get_window_extent) exist only after the figure is drawn, hence
        # canvas.draw() before each overlap test.
        figure.canvas.draw()
        level = 0
        for first in sorted(entry["names"]):
            if not start <= first < stop:
                continue
            # get_xaxis_transform mixes coordinates: x in data units (the
            # row index), y in axis units (0 bottom, 1 top of the panel), so
            # 1.03 sits just above the panel
            name = upper.text(first - 0.4, 1.03, entry["names"][first], fontsize=20,
                              ha="left", va="bottom",
                              transform=upper.get_xaxis_transform())
            if names and names[-1][0] is upper:
                figure.canvas.draw()
                if name.get_window_extent().overlaps(names[-1][1].get_window_extent()):
                    level = 1 - level
                    name.set_y(1.03 + 0.13 * level)
                else:
                    level = 0
            names.append((upper, name))
    figure.canvas.draw()
    # the probe name to the right of each pair of panels, centred on it
    for upper, lower in pairs:
        top = upper.get_position()
        bottom = lower.get_position()
        figure.text(top.x1 + 0.012, (top.y1 + bottom.y0) / 2, title, rotation=270,
                    fontsize=24, ha="left", va="center")
    handles = []
    for _, _, text, group_marker, filled in entry["groups"]:
        handles.append(Line2D([], [], linestyle="none",
                              marker=marker if group_marker is None else group_marker,
                              markersize=11, markeredgewidth=1.8,
                              markerfacecolor=color if filled else "white",
                              markeredgecolor=color, label=text))
    # the two statistics, in neutral gray: they mark the statistic, not the group
    handles.append(Line2D([], [], linestyle="none", marker="o", markersize=11,
                          color="0.4", label="largest"))
    handles.append(Line2D([], [], linestyle="none", marker="v", markersize=8,
                          color="0.4", label="median"))
    texts = [name for _, name in names]
    # the top of the highest name in pixels, converted to figure units (0
    # bottom, 1 top of the figure) by the inverse of transFigure; the legend
    # sits just above it
    name_top = 0.0
    for text in texts:
        name_top = max(name_top, text.get_window_extent().y1)
    anchor = figure.transFigure.inverted().transform((0, name_top))[1] + 0.005
    legend = figure.legend(handles=handles, loc="lower center",
                           bbox_to_anchor=(0.5, anchor), ncol=4, frameon=False,
                           fontsize=22, handletextpad=0.3, columnspacing=1.2)
    # the legend sits above the names and the panels, and no two names
    # touch: stop when any of them do
    figure.canvas.draw()
    box = legend.get_window_extent()
    panels = []
    for pair in pairs:
        for axis in pair:
            panels.append(axis)
    for item in panels + texts:
        if box.overlaps(item.get_window_extent()):
            raise ValueError("The legend touches a panel or a block name")
    for index in range(1, len(names)):
        before = names[index - 1]
        if before[0] is names[index][0] and before[1].get_window_extent().overlaps(
                names[index][1].get_window_extent()):
            raise ValueError("Two block names touch")
    # the names of a section stay clear of the tick labels of the section
    # above it
    for index in range(1, len(pairs)):
        labels = pairs[index - 1][1].get_xticklabels()
        for upper, name in names:
            if upper is pairs[index][0]:
                for label in labels:
                    if label.get_window_extent().overlaps(name.get_window_extent()):
                        raise ValueError("A block name touches the tick labels above it")
    for suffix in (".png", ".pdf"):
        figure.savefig(str(output) + suffix, dpi=180)
    plt.close(figure)


def plot(records, output):
    """Draw one figure per probe from <records>/<probe>/cosmolike_postprocessing.json.

    Arguments:
      records = Path of the folder of <probe>/cosmolike_postprocessing.json.
      output  = Path of the folder of the figures; it is created when
                missing.

    Raises:
      ValueError when a record fails load() or a figure fails its checks.

    Side effects:
      writes output/cosmolike_postprocessing_<probe>.png and .pdf
      (plot_probe).
    """
    output.mkdir(parents=True, exist_ok=True)
    for probe in PROBES:
        entry = load(records / probe / "cosmolike_postprocessing.json")
        plot_probe(entry, probe, output / f"cosmolike_postprocessing_{probe}")


def default_records(script):
    """Read both probes from the same run, local scan or published folder."""
    run = os.environ.get("COCOA_TEST_RUN")
    if run:
        return Path(run).resolve() / "tests/data_vector/w0wa_accuracy"
    standalone = script.parents[2] / "chains/test_w0wa_accuracy"
    if all((standalone / probe / "cosmolike_postprocessing.json").is_file()
           for probe in PROBES):
        return standalone
    return script.with_name("w0wa_accuracy")


def main(script):
    """Plot both probes into the project chains folder by default."""
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Plot the CosmoLike postprocessing scan of both w0wa probes.")
    parser.add_argument("--records", type=Path, default=default_records(script),
                        help="Folder of <probe>/cosmolike_postprocessing.json")
    parser.add_argument("--output", type=Path,
                        default=script.parents[2] / "chains/plot_cosmolike_postprocessing",
                        help="Folder for the two postprocessing figures")
    args = parser.parse_args()
    plot(args.records, args.output)
    print(f"wrote {args.output}/cosmolike_postprocessing_<probe>.png and .pdf")


# Draw LCDM and evolving-dark-energy points in shared parameter planes.
#
# The plot compares focused banks with their Fisher contours and, for mapped
# coordinates such as wa = (w0 + wa) - w0, the projected prior box. ``plot``
# reads saved banks and a certified Fisher reference before opening a figure.

BLUE = "#0072B2"
ORANGE = "#E69F00"
# Axis labels of the standard names in this figure (in the form of a
# Cobaya params block, read by resolve_pairs); any other name takes the
# latex of the w0wa benchmark yaml, else the name itself.
SPACE_LABELS = {
    "omegam": {"latex": r"\Omega_m"},
    "As_1e9": {"latex": r"10^9 A_s"},
    "w": {"latex": r"w_0"},
    "wa": {"latex": r"w_a"},
}
# Panel titles and fixed axis ranges of the standard planes; another
# plane is titled by its two labels and keeps the automatic range. A
# range entry is ((x min, x max), (y min, y max)).
PANEL_TITLES = {
    ("omegam", "As_1e9"): "Matter density and primordial amplitude",
    ("w", "wa"): "Dark energy equation of state",
}
PANEL_LIMITS = {
    ("w", "wa"): ((-1.75, -0.25), (-1.8, 1.5)),
}


def _columns(path):
    """Read the 25 LCDM focused rows and the coordinates the bank fixes.

    Arguments:
      path = .npz of the LCDM focused bank (names, values and, when the
             bank fixes coordinates, fixed_names and fixed_values).

    Returns:
      (names, values, fixed): the sampled names followed by the fixed
      ones (fixed_names, for example w and w0pwa at -1), the (25, names)
      array with each fixed coordinate as a constant column, and the set
      of fixed names.
    """
    with np.load(path, allow_pickle=False) as saved:
        names = saved["names"].tolist()
        values = saved["values"].copy()
        fixed_names = []
        fixed_values = []
        if "fixed_names" in saved.files:
            fixed_names = saved["fixed_names"].tolist()
            fixed_values = saved["fixed_values"].tolist()
    if values.shape[0] != 25 or not names or len(names) != values.shape[1]:
        raise ValueError(f"Expected 25 complete named rows in {path}")
    for name, value in zip(fixed_names, fixed_values, strict=True):
        names.append(name)
        values = np.column_stack((values, np.full(len(values), float(value))))
    return names, values, set(fixed_names)


def _stored_contours(ax, path, tokens, color):
    """Draw the saved LCDM contours of the plane tokens, when the file has them.

    A contours file holds one panel per horizontal name, all against the
    vertical name As_1e9 (or its first name; fisher._matter_emulator_contours).

    Arguments:
      ax     = matplotlib axes of the panel.
      path   = Path of the LCDM contours.json.
      tokens = (x name, y name) of the plane.
      color  = line color.

    Returns:
      True when contours were drawn.
    """
    saved = json.loads(path.read_text())
    if not saved["names"]:
        raise ValueError(
            f"{path}: contour names are empty; expected at least one "
            "parameter. Regenerate the saved contours."
        )
    vertical = "As_1e9" if "As_1e9" in saved["names"] else saved["names"][0]
    if tokens[1] != vertical or tokens[0] not in saved["panels"]:
        return False
    panels = saved["panels"][tokens[0]]
    if len(panels) != 2:
        raise ValueError(f"Expected 95% and 68% contours in {path}")
    # the file lists the 95% contour first (dashed), then the 68% (solid)
    for level, lines in enumerate(panels):
        for line in lines:
            points = np.asarray(line, dtype=float)
            ax.plot(points[:, 0], points[:, 1], color=color,
                    linestyle="--" if level == 0 else "-", linewidth=1.8)
    return True


def _fisher_inputs(folder):
    """Read the certified w0wa Fisher of folder and check its center.

    The center must equal the evaluate override of folder/benchmark.yaml
    at every Fisher name.

    Returns:
      (names, center, covariance, params): the Fisher names, center,
      bounded covariance, and the params block of the benchmark yaml.
    """
    from cobaya.yaml import yaml_load_file

    reference = json.loads((folder / "reference.json").read_text())
    # a Fisher with the reported h/h2 fluctuation (mcmc_w0wa_fisher.py,
    # USABLE_QUALITIES) is usable for drawing the plotted points
    if reference["quality"] not in ("converged", "converged-with-step-fluctuation") \
            or not reference["sampling_valid"]:
        raise ValueError("Require the certified w0wa Fisher reference with a usable quality")
    names = reference["names"]
    center = np.asarray(reference["center"], dtype=float)
    covariance = np.loadtxt(folder / "bounded_covariance.txt")
    if covariance.shape != (len(names), len(names)):
        raise ValueError("Saved Fisher covariance does not match its parameter names")
    benchmark = yaml_load_file(str(folder / "benchmark.yaml"))
    override = benchmark["sampler"]["evaluate"]["override"]
    for index, name in enumerate(names):
        if override.get(name) != center[index]:
            raise ValueError(f"The w0wa Fisher center differs at {name} from "
                             f"{folder / 'benchmark.yaml'}")
    return names, center, covariance, benchmark["params"]


def _gaussian_contours(ax, center, covariance, plane, color):
    """Draw the 68% and 95% Gaussian Fisher ellipses of one plane.

    The plotted covariance is T C T^T and the center T c, with C and c
    the block of the plane's two columns and T its map (resolve_pairs).

    Arguments:
      ax         = matplotlib axes of the panel.
      center     = (n_params,) Fisher center.
      covariance = (n_params, n_params) Fisher covariance (the inverse of
                   the Fisher matrix, with its bounds).
      plane      = one plane of resolve_pairs: "columns" (the two column
                   indices) and "transform" (the 2x2 map T).
      color      = line color.
    """
    indices = list(plane["columns"])
    transform = plane["transform"]
    # Marginalizing a Gaussian over the other parameters keeps the 2x2
    # sub-block of the covariance (not of the Fisher matrix, whose
    # sub-block would hold the other parameters fixed). np.ix_ selects
    # those rows and those columns together. A linear map x' = T x then
    # turns a covariance C into T C T^T.
    projected = transform @ covariance[np.ix_(indices, indices)] @ transform.T
    # eigh (for symmetric matrices) gives the ellipse axes: projected =
    # R diag(lambda) R^T, with the eigenvectors in the columns of R and the
    # variances lambda along them
    if not np.isfinite(projected).all():
        raise ValueError("The saved Fisher covariance contains nonfinite values")
    eigenvalues, rotation = np.linalg.eigh(projected)
    if not np.isfinite(eigenvalues).all() or np.any(eigenvalues <= 0.0):
        raise ValueError("The saved Fisher covariance is not positive definite")
    mean = transform @ center[indices]
    angle = np.linspace(0.0, 2.0 * np.pi, 401)
    circle = np.vstack([np.cos(angle), np.sin(angle)])
    # The ellipse of probability p: (x - m)^T P^-1 (x - m) = r^2, with P
    # the projected covariance and r^2 = chi2.ppf(p, df=2), the chi-squared
    # quantile with 2 degrees of freedom (2.28 at 68%, 5.99 at 95%). The
    # map x = m + r R diag(sqrt(lambda)) u sends the unit circle u onto
    # it; mean[:, None] is a (2, 1) column added to each of the 401
    # columns.
    for probability, style in ((0.95, "--"), (0.68, "-")):
        radius = np.sqrt(chi2.ppf(probability, df=2))
        curve = mean[:, None] + radius * rotation @ np.diag(np.sqrt(eigenvalues)) @ circle
        ax.plot(curve[0], curve[1], color=color, linestyle=style, linewidth=1.8)


def _prior_polygon(plane, params):
    """Return the uniform prior box of the plane's two columns in the plotted plane.

    The box [lo_i, hi_i] x [lo_j, hi_j] of the two sampled columns maps to
    a parallelogram under T (for (w, wa): independent w0 and w0 + wa
    bounds). Returns None when a column has no uniform prior.

    Arguments:
      plane  = one plane of resolve_pairs, with "column_names" and
               "transform" (the 2x2 map T).
      params = the params block of the benchmark yaml.

    Returns:
      a matplotlib Polygon, or None.
    """
    corners = []
    bounds = []
    for name in plane["column_names"]:
        block = params.get(name)
        if not isinstance(block, dict):
            return None
        prior = block.get("prior")
        if not isinstance(prior, dict) or "min" not in prior or "max" not in prior:
            return None
        bounds.append((float(prior["min"]), float(prior["max"])))
    # the four corners in order around the box (0 = min, 1 = max), so the
    # polygon edges do not cross
    for first, second in ((0, 0), (0, 1), (1, 1), (1, 0)):
        column_values = np.array([bounds[0][first], bounds[1][second]])
        corners.append(plane["transform"] @ column_values)
    return Polygon(corners, closed=True, facecolor="0.5", edgecolor="0.45", alpha=0.16)


def _focused_points(folder, names):
    """Return the 25 focused rows of the w0wa bank, in the given name order.

    Arguments:
      folder = Path of the w0wa Fisher folder (focused_25_joint.txt).
      names  = list of the Fisher names; the file header must list them in
               this order.

    Returns:
      float array (25, len(names)).

    Raises:
      ValueError when the header or the shape differs.
    """
    path = folder / "focused_25_joint.txt"
    header = path.read_text().splitlines()[0].lstrip("# ").split()
    values = np.loadtxt(path, ndmin=2)
    if header != names or values.shape != (25, len(names)):
        raise ValueError("Require all 25 named rows of the matched w0wa bank")
    return values


@close_created_figures
def plot_parameter_space(tests, survey, output, fisher, pairs=None, lcdm_points=None, lcdm_contours=None):
    """Draw the LCDM and w0wa focused points and Fisher regions, one panel per plane.

    Each panel shows one --pairs plane: the saved LCDM contours (when the
    LCDM contour file has that plane), the Gaussian 68% and 95% ellipses
    of the w0wa Fisher, the LCDM points (one point when the LCDM bank
    fixes both columns), the w0wa points, and for a plane with an alias
    the uniform prior box of its two columns.

    Arguments:
      tests   = project tests directory.
      survey  = survey title.
      output        = PNG path; the focused rows are also saved next to it.
      pairs         = --pairs text "x:y,..." (resolve_pairs); None =
                      omegam:As_1e9,w:wa.
      fisher        = certified w0wa Fisher folder (reference.json,
                      bounded_covariance.txt, focused_25_joint.txt, benchmark.yaml).
      lcdm_points   = LCDM focused bank (.npz with names, values and the fixed
                      coordinates); None = tests/nmodels_focused_example2.npz.
      lcdm_contours = saved LCDM contours.json; None =
                      fisher_reference/3x2pt/lcdm_accuracy_contours.json.

    Raises:
      ValueError when an input fails its check or the legend overlaps a
      panel.

    Side effects:
      writes the figure at output and <output stem>_focused_points.npz
      beside it; prints the figure path.
    """
    from .figures import pair_coordinates, resolve_pairs
    if lcdm_points is None:
        lcdm_points = tests / "nmodels_focused_example2.npz"
    if lcdm_contours is None:
        lcdm_contours = tests / "fisher_reference" / "3x2pt" / "lcdm_accuracy_contours.json"
    fisher = Path(fisher)
    lcdm_names, lcdm_values, lcdm_fixed = _columns(lcdm_points)
    names, center, covariance, params = _fisher_inputs(fisher)
    values = _focused_points(fisher, names)
    # labels: the benchmark latex, replaced by SPACE_LABELS for the standard names
    labels_info = dict(params)
    labels_info.update(SPACE_LABELS)
    planes = resolve_pairs(names=names, spec=pairs, params_info=labels_info)
    if not planes:
        raise ValueError(
            f"requested planes {pairs!r} resolved to none for Fisher names "
            f"{names!r}; choose available names in --pairs."
        )
    for plane in planes:
        plane["column_names"] = (names[plane["columns"][0]], names[plane["columns"][1]])
    fig, axes = plt.subplots(1, len(planes), figsize=(5.5 * len(planes), 5.0),
                             squeeze=False)
    axes = axes[0]
    # the panel edges as fractions of the figure: the top 27% is left for
    # the legend and the title
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.12, top=0.73, wspace=0.18)

    prior_drawn = False
    for axis, plane in zip(axes, planes):
        tokens = tuple(plane["tokens"])
        # Independent bounds of the two columns form a parallelogram in a
        # plane with an alias (T not the identity); drawn first, under the
        # data, and kept out of the automatic axis range
        if not np.array_equal(plane["transform"], np.eye(2)):
            prior = _prior_polygon(plane, params)
            if prior is not None:
                axis.add_artist(prior)
                prior_drawn = True
        _stored_contours(axis, lcdm_contours, tokens, BLUE)
        _gaussian_contours(axis, center, covariance, plane, ORANGE)
        # The LCDM bank can omit a requested coordinate. Skip its points
        # only for a missing column; other pair errors must still surface.
        lcdm_plane = None
        can_build_lcdm = True
        for token in tokens:
            if token in lcdm_names:
                continue
            if token == "wa" and "w" in lcdm_names and "w0pwa" in lcdm_names:
                continue
            can_build_lcdm = False
        if can_build_lcdm:
            lcdm_plane = resolve_pairs(names=lcdm_names, spec=":".join(tokens))[0]
        lcdm_single = False
        if lcdm_plane is not None:
            lcdm_x, lcdm_y = pair_coordinates(pair=lcdm_plane, values=lcdm_values)
            lcdm_columns = set()
            for index in lcdm_plane["columns"]:
                lcdm_columns.add(lcdm_names[index])
            # <= between two sets tests the subset: both columns of the
            # plane are fixed by the LCDM bank
            lcdm_single = lcdm_columns <= lcdm_fixed
            if lcdm_single:
                axis.scatter([lcdm_x[0]], [lcdm_y[0]], s=45, marker="o", color=BLUE,
                             edgecolor="white", linewidth=0.3, zorder=3)
            else:
                axis.scatter(lcdm_x, lcdm_y, s=28, marker="o",
                             color=BLUE, edgecolor="white", linewidth=0.3, zorder=3)
        w0wa_x, w0wa_y = pair_coordinates(pair=plane, values=values)
        axis.scatter(w0wa_x, w0wa_y, s=30, marker="D",
                     color=ORANGE, edgecolor="white", linewidth=0.3, zorder=3)
        if lcdm_single:
            # the LCDM value of the vertical coordinate (wa = 0)
            axis.axhline(lcdm_y[0], color="0.8", linewidth=0.8)
        title = plane["labels"][0] + " and " + plane["labels"][1]
        if tokens in PANEL_TITLES:
            title = PANEL_TITLES[tokens]
        axis.set(xlabel=plane["labels"][0], ylabel=plane["labels"][1], title=title)
        if tokens in PANEL_LIMITS:
            axis.set_xlim(*PANEL_LIMITS[tokens][0])
            axis.set_ylim(*PANEL_LIMITS[tokens][1])

    handles = [
        Line2D([0], [0], marker="o", linestyle="", color=BLUE,
               label="ΛCDM focused, 25"),
        Line2D([0], [0], marker="D", linestyle="", color=ORANGE,
               label=r"$w_0w_a$ focused, 25"),
        Line2D([0], [0], color="0.3", linewidth=1.8, label="68% Fisher"),
        Line2D([0], [0], color="0.3", linewidth=1.8, linestyle="--",
               label="95% Fisher"),
    ]
    if prior_drawn:
        handles.append(Polygon([[0, 0], [1, 0], [1, 1]], facecolor="0.5", alpha=0.16,
                               label="CAMB + HMCode prior (visible portion)"))
    # bbox_to_anchor is in figure units (0 bottom, 1 top): the legend's
    # upper center sits at 94% of the height, between the title and the
    # panels; canvas.draw() below gives the pixel sizes the overlap test reads
    legend = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.94),
                        ncol=3, frameon=False, fontsize=9)
    fig.suptitle(rf"{survey} 3×2pt: ΛCDM and $w_0w_a$ parameter regions", y=0.99,
                 fontsize=14)
    fig.canvas.draw()
    for axis in axes:
        if legend.get_window_extent().overlaps(axis.get_window_extent()):
            raise ValueError("The legend overlaps a parameter panel")
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output.with_name(output.stem + "_focused_points.npz"),
                        names=np.asarray(names), values=values)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(output)


# Draw focused and broad distance errors across independent grid controls.
#
# Each saved record varies one integration grid and reports the largest
# prediction distance from a finer reference. ``draw`` overlays these records
# by probe and point bank, with the MCMC accuracy threshold on every panel.

FIGURE_NAME = "accuracy_grid_scans.png"
# the delta chi2 limit of the MCMC accuracy rule, drawn as the gray line
LIMIT = 0.2

# The panels, top to bottom: (effect, right-hand panel label)
EFFECTS = (
    ("pk_z", "$P(k,z)$: $z$ nodes"),
    ("pk_k", "$P(k,z)$: $k$ nodes"),
    ("lensing_efficiency", "lensing efficiency"),
    ("fastpt", "FAST-PT"),
)
# probe -> (label, color, line width, marker)
GRID_PROBES = {
    "shear": ("cosmic shear", "#0072B2", 2.4, "o"),
    "3x2pt": ("3x2pt", "#E69F00", 1.3, "s"),
}
# sample -> (label, line style)
BANKS = {
    "focused": ("focused points", "solid"),
    "broad": ("broad points", "dashed"),
}
# README sizes (figures skill, Section 4)
SIZES = {"label": 24, "ytick": 19, "xtick": 22, "legend": 22, "panel": 20}


def read_record(path):
    """Return the rows of one record as [(setting, role, largest delta chi2)].

    The table rows start with "| "; the third column holds
    "max / median / count". Returns None when the file is missing.

    Arguments:
      path = path of a record <effect>_<probe>_<bank>.txt.
    """
    if not os.path.isfile(path):
        return None
    rows = []
    with open(path) as handle:
        for line in handle:
            if not line.startswith("| ") or line.startswith("| setting"):
                continue
            # the text between the "|" separators, without the spaces
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if len(cells) < 3:
                raise ValueError(
                    f"{path}: grid row has {len(cells)} columns; expected "
                    "setting, role and distance. Regenerate the grid record."
                )
            largest = float(cells[2].split("/")[0])
            if not np.isfinite(largest) or largest < 0:
                raise ValueError(
                    f"{path}: largest delta chi2 is {largest}; expected a "
                    "finite nonnegative distance. Regenerate the grid record."
                )
            rows.append((cells[0], cells[1], largest))
    if not rows:
        raise ValueError(
            f"{path}: no grid rows found; expected candidate and reference "
            "rows. Regenerate the grid record."
        )
    return rows


def panel_points(rows):
    """Return (x labels, y values) of one record for its panel.

    The candidates keep their own delta chi2; the reference takes the
    finer-reference row, its distance to the finer reference.

    Arguments:
      rows = list of (setting, role, largest delta chi2) of read_record.
    """
    # Use the finer reference as the common zero point for every plotted setting.
    labels = []
    values = []
    finer = None
    for setting, role, largest in rows:
        if role.startswith("finer reference"):
            finer = largest
    for setting, role, largest in rows:
        if role.startswith("finer reference"):
            continue
        labels.append(setting)
        if "reference" == role and finer is None:
            raise ValueError(
                "grid reference row lacks a finer-reference distance; "
                "expected one. Regenerate the grid record."
            )
        values.append(finer if "reference" == role else largest)
    return labels, values


@close_created_figures
def draw_grid(args):
    """Read saved grid trials and write their comparison to the requested folder."""
    output = args.output if args.output is not None else args.input

    # Step 1: read every record that exists
    panels = []
    drawn = 0
    for effect, title in EFFECTS:
        lines = []
        for probe in GRID_PROBES:
            for bank in BANKS:
                rows = read_record(os.path.join(args.input,
                                                f"{args.prefix}{effect}_{probe}_{bank}.txt"))
                if rows is None:
                    print(f"no record {effect}_{probe}_{bank}: line left out", flush=True)
                    continue
                lines.append((probe, bank, *panel_points(rows)))
        panels.append((effect, title, lines))
        drawn += len(lines)
    if 0 == drawn:
        raise FileNotFoundError(f"{args.input} holds no record of accuracy_grid_scan.py")

    # Step 2: one shared y range over every panel, with the limit inside.
    # Zero distances sit at the lower log-axis bound. If all distances
    # are zero, the accuracy limit still supplies a finite axis range.
    positive_values = []
    for _, _, lines in panels:
        for line in lines:
            for distance in line[3]:
                if 0 < distance:
                    positive_values.append(distance)
    low = LIMIT / 3.0
    high = LIMIT * 3.0
    if positive_values:
        low = min(min(positive_values), LIMIT) / 3.0
        high = max(max(positive_values), LIMIT) * 3.0

    # Step 3: the stacked panels
    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 3.2 * len(panels)),
                             gridspec_kw={"hspace": 0.32})
    for axis, (effect, title, lines) in zip(axes, panels, strict=True):
        axis.axhline(LIMIT, color="0.5", linewidth=1.2, zorder=1)
        ticks = []
        for probe, bank, labels, values in lines:
            name, color, width, marker = GRID_PROBES[probe]
            # the line with the most settings sets the tick labels
            ticks = labels if len(labels) > len(ticks) else ticks
            x = np.arange(len(values))
            # a zero distance cannot sit on a log axis: drawn at the bottom
            y = np.maximum(np.array(values), low)
            # filled markers for the focused points, open for the broad ones
            axis.plot(x, y, color=color, linewidth=width, linestyle=BANKS[bank][1],
                      marker=marker, markersize=9, zorder=3,
                      markerfacecolor=color if "focused" == bank else "white")
        axis.set_yscale("log")
        axis.set_ylim(low, high)
        axis.set_xticks(np.arange(len(ticks)))
        axis.set_xticklabels(ticks, fontsize=SIZES["xtick"])
        axis.set_xlim(-0.4, max(len(ticks) - 0.6, 0.4))
        axis.tick_params(axis="y", labelsize=SIZES["ytick"])
        axis.yaxis.set_label_position("right")
        axis.set_ylabel(title, fontsize=SIZES["panel"], rotation=90)
    axes[-1].set_xlabel("refinement (the last entry: reference against finer reference)",
                        fontsize=SIZES["label"])
    fig.supylabel(r"largest $\Delta\chi^2$", fontsize=SIZES["label"])

    # Step 4: one legend above the top panel (outside every axis, so it
    # cannot touch a data line): bbox_to_anchor places the legend's lower
    # center at (0.5, 1.02) in the top panel's axis coordinates, where
    # (0, 0) is the lower left corner of the panel and (1, 1) the upper
    # right one
    handles = []
    for probe, (name, color, width, marker) in GRID_PROBES.items():
        for bank, (label, style) in BANKS.items():
            handles.append(plt.Line2D([], [], color=color, linewidth=width, linestyle=style,
                                      marker=marker, markersize=9,
                                      markerfacecolor=color if "focused" == bank else "white",
                                      label=f"{name}, {label}"))
    axes[0].legend(handles=handles, loc="lower center", ncol=2, frameon=False,
                   fontsize=SIZES["legend"], bbox_to_anchor=(0.5, 1.02))
    os.makedirs(output, exist_ok=True)
    path = os.path.join(output, FIGURE_NAME)
    fig.savefig(path, dpi=180, format="png")
    plt.close(fig)
    print(f"figure written: {path}", flush=True)
    return 0


PRINT_FLOOR = 5e-7
PROBE_NAMES = ("Cosmic shear", "3×2pt", "2×2pt")
CONTROL_NAMES = ("MCMC settings", "Raised settings")
PROJECT_NAMES = {
    "lsst_y1": "LSST Y1",
    "roman_real": "Roman real space",
    "roman_kl": "Roman KL",
    "roman_fourier": "Roman Fourier space",
    "des_y3": "DES Y3",
    "des_cluster": "DES Cluster optical DES Y3",
    "desy1xplanck": "DES Y3 × Planck PR4",
}
FASTPT_BLUE = "#0072B2"
FASTPT_ORANGE = "#E69F00"


def _scores(
    row,  # saved test result for one probe and numerical setting
    key,  # grid whose 30 distances are requested
):
    """Check the saved distances and place printed zeros at their upper bound."""
    scores = np.asarray(row[key], dtype=float)
    if (30,) != scores.shape:
        raise ValueError(f"{row['description']}: expected 30 distances in {key}")
    if not np.all(np.isfinite(scores)) or np.any(scores < 0):
        raise ValueError(f"{row['description']}: invalid distances in {key}")
    return np.maximum(scores, PRINT_FLOOR)


def draw_fastpt(
    record_path,  # JSON record of the two 30-point sweeps
    output_path,  # PNG file to write
):
    """Show both FAST-PT grids for three probes under both CAMB controls."""
    # Require the fixed point count before drawing comparisons from a saved FAST-PT record.
    with record_path.open() as stream:
        record = json.load(stream)
    if 30 != record["number_of_points_per_probe"]:
        raise ValueError("The FAST-PT record must contain 30 points per probe")
    groups = (
        record["default_camb_and_cosmolike"],
        record["raised_camb_and_cosmolike"],
    )
    if any(3 != len(group) for group in groups):
        raise ValueError("The FAST-PT record must contain three probes per setting")
    if [row["test_number"] for row in groups[0]] != [row["test_number"] for row in groups[1]]:
        raise ValueError("Default and raised settings must contain the same probes")
    # Align probe columns across the two control settings before drawing distances.
    probe_names = ("Cosmic shear", "6×2pt", "2×2pt") if record["project"] == "desy1xplanck" else PROBE_NAMES

    figure, axes = plt.subplots(
        nrows=2,
        ncols=3,
        figsize=(15, 7.2),
        sharex=True,
        sharey="row",
    )
    figure.subplots_adjust(left=0.12, right=0.98, bottom=0.12, top=0.78,
                           hspace=0.28, wspace=0.07)
    figure.suptitle(
        PROJECT_NAMES[record["project"]] + ": CFASTPT vs FAST-PT",
        fontsize=21,
        y=0.97,
    )
    points = np.arange(1, 31)
    for setting_index, group in enumerate(groups):
        row_scores = []
        for probe_index, row in enumerate(group):
            axis = axes[setting_index, probe_index]
            default = _scores(row, "point_delta_chi2_default_grid")
            refined = _scores(row, "point_delta_chi2_refined_grid")
            row_scores.extend(default)
            row_scores.extend(refined)
            axis.scatter(
                points - 0.16,
                default,
                s=29,
                marker="o",
                color=FASTPT_BLUE,
                edgecolor="black",
                linewidth=0.35,
                label="Default FAST-PT grid",
                zorder=3,
            )
            axis.scatter(
                points + 0.16,
                refined,
                s=28,
                marker="D",
                color=FASTPT_ORANGE,
                edgecolor="black",
                linewidth=0.35,
                label="Refined FAST-PT grid",
                zorder=3,
            )
            axis.set_yscale("log")
            axis.set_xlim(0, 31)
            axis.set_xticks((1, 10, 20, 30))
            axis.tick_params(labelsize=15)
            if 0 == setting_index:
                axis.set_title(probe_names[probe_index], fontsize=19)
            if 0 == probe_index:
                axis.set_ylabel(
                    CONTROL_NAMES[setting_index] + "\n" + r"Prediction distance $\Delta\chi^2$",
                    fontsize=17,
                )
            if 1 == setting_index:
                axis.set_xlabel("TATT comparison point", fontsize=17)
        smallest = min(row_scores)
        largest = max(row_scores)
        # Share one vertical range within each control row so probes remain comparable.
        lower = max(PRINT_FLOOR * 0.8, smallest / 1.8)
        upper = largest * 1.8
        show_target = 0.002 <= largest
        if show_target:
            upper = max(upper, 0.25)
        for axis in axes[setting_index]:
            axis.set_ylim(lower, upper)
            if show_target:
                axis.axhline(0.2, color="0.35", linestyle="--", linewidth=1.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=17,
        bbox_to_anchor=(0.5, 0.90),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, format="png")
    plt.close(figure)


def fastpt_main():
    """Read the saved comparison and write its figure."""
    configure_plotting()
    parser = argparse.ArgumentParser(
        description="Draw the saved CFASTPT and FAST-PT comparison.",
    )
    parser.add_argument("record", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    draw_fastpt(record_path=args.record, output_path=args.output)
