"""Draw prior, focused, held and boundary points with the project Fisher regions."""

import json
import os

import numpy as np
from getdist import plots
from getdist.gaussian_mixtures import GaussianND
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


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
    return names, np.loadtxt(path, ndmin=2)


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
        table = np.load(focused_npz, allow_pickle=False)
        names = [str(name) for name in table["names"]]
        center = np.asarray(table["center"], dtype=float)
        covariance = np.linalg.inv(np.asarray(table["fisher_precision"], dtype=float))

    # Step 2: the panel parameters, cosmology first, then the NLA pair.
    params = [name for name, _ in JOINT_COSMOLOGY if name in names]
    labels = [label for name, label in JOINT_COSMOLOGY if name in names]
    for suffix, label in (("_A1_1", "A_1^1"), ("_A1_2", "A_1^2")):
        match = [name for name in names if name.endswith(suffix)]
        if 1 == len(match):
            params.append(match[0])
            labels.append(label)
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
        focused_names, focused = names, np.asarray(table["values"], dtype=float)
    broad_names, broad = read_table(os.path.join(folder, broad_table))
    focused = focused[:, [focused_names.index(p) for p in params]]
    broad = broad[:, [broad_names.index(p) for p in params]]
    sigma = np.sqrt(np.diag(covariance)[index])
    return params, labels, gauss, focused, broad, center[index], sigma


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
        from shared_test_units.nonlimber_joint import edge_points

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
