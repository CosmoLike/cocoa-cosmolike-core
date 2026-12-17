"""Draw Lambda-CDM and dark energy projections over the sampled region."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
import numpy as np
from scipy.stats import chi2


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
    if values.shape[0] != 25 or len(names) != values.shape[1]:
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
    eigenvalues, rotation = np.linalg.eigh(projected)
    if np.any(eigenvalues <= 0.0):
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


def plot(tests, survey, output, fisher, pairs=None, lcdm_points=None, lcdm_contours=None):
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
        # the LCDM points in this plane: 25 rows, or one point when the
        # bank fixes both columns (w0 = -1, wa = 0); a plane the LCDM
        # names can not build (resolve_pairs raises) has no LCDM points
        lcdm_plane = None
        try:
            lcdm_plane = resolve_pairs(names=lcdm_names, spec=":".join(tokens))[0]
        except ValueError:
            lcdm_plane = None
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
