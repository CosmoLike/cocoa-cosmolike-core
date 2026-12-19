"""The shared figures of the data-vector checks.

How to read this module
-----------------------
Start with photoz_convention_figures for the four n(z) conventions on one
survey vector. Then read plot_saved_nmodels and plot_native_integration
for the saved accuracy points and numerical-setting choices. The remaining
plot_* entry points draw other independent checks from saved records;
skip pair-label parsing unless a panel is mislabeled. A plotted fractional
change is (changed - default)/default, not a covariance-weighted score.

The figures cover photo-z conventions, numerical accuracy, native integration
and cosmic-shear responses to different matter-power scales. The nonlinear
comparison plots the distances of two HMCode2020 variants from EE2.

The photo-z convention figures: every project's
tests/data_vector/generate_photoz_convention_figure.py evaluates the
frozen cosmic-shear fiducial under the four runtime photo-z settings
and plots the fractional data-vector differences against the default,
per tomographic pair and per angular bin. The settings vary two
choices in reading the tabulated n(z): which redshift a histogram row
is attached to (Z_LOW, the lower cell edge and the default, or Z_MID,
the cell center - a half-cell shift of every distribution), and how
the table is interpolated (cubic spline, the default; linear;
Steffen's monotone cubic). The core README's shared data-vector
checks section discusses the conventions in full. Each plotted curve
is (changed - default)/default: a relative change with no covariance
weighting, so its size is not a statistical significance, and it
grows without bound where the reference signal crosses zero. The
machinery is the same in every project, so it lives here; the thin
script keeps the survey data (binning, mask file, panel grid) and
calls photoz_convention_figures with it.

The N-random-models figure: the N-random-models accuracy check
(test_ax99_nmodels of every project's test_accuracy.py) evaluates N
reproducible stress points (uniform draws of the box-prior
parameters, with the project's cuts and holds; see
shared_test_units.nmodels_points) and scores each with the pushed
accuracy settings against its own default-settings vector.
random_models_triangle draws each point's delta chi2 against two
diagnostic coordinates, Omega_m and the clustering-amplitude proxy
A_s b^2, plus the plane of the two, so the reader sees where in the
sampled region the numerical error grows.

The parameter planes: every plot script takes the same --pairs text,
"x1:y1,x2:y2" (default DEFAULT_PAIRS, omegam:As_1e9,w:wa).
resolve_pairs turns it into the two columns and the 2 x 2 linear map of
each plane, so a model with other names (for example a growth-geometry
split) needs only --pairs omegam_growth:omegam_geometry,w_growth:w_geometry.

This module imports matplotlib, so the test shims never import it at
module level: the figure scripts import it after their own
OMP_NUM_THREADS line, and the N-random-models check imports it inside
its test method, after the models are evaluated.
"""

from .plot_style import close_created_figures, use_agg, configure_plotting, set_figure_style

use_agg()
import matplotlib.pyplot as plt
import os
import shutil
import tempfile
from hashlib import sha256
from .baseline_yamls import tests_path
import matplotlib
import numpy as np
from pathlib import Path
import json
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from scipy.stats import chi2


# (report tag, photoz_interpolation_type, photoz_zmid_convention); the
# first entry is the default every other setting is compared with
SETTINGS = (
    (
        "cspline/Z_LOW (default)",
        0,
        0,
    ),
    (
        "linear",
        1,
        0,
    ),
    (
        "steffen",
        2,
        0,
    ),
    (
        "Z_MID",
        0,
        1,
    ),
)

# The fixed y half-ranges of the two figures: a fractional difference
# grows without bound where the reference signal crosses zero, and a
# fixed range keeps the broad offsets readable while those spikes run
# off-panel. The figures therefore show a chosen band, not a bound on
# the whole vector: a clipped point only says the ratio lies outside
# the displayed range - a near-zero reference entry is the common
# cause, but a large change in the numerator clips the same way - and
# the panels say nothing about its covariance-weighted size. On the
# frozen fiducial the Z_MID half-cell shift produces
# percent-level offsets and the interpolant differences are
# 1e-4-level, which sets the two ranges.
ZMID_YLIM = 4.0
INTERP_YLIM = 8.0

# The parameter planes a figure shows when the user gives no --pairs
# option: the matter density with the primordial amplitude 10^9 A_s, and
# the dark-energy pair (w0, wa) of the equation of state
# w(a) = w0 + wa (1 - a). Cobaya calls w0 "w". The text form is the one
# of the --pairs option: planes separated by ",", the horizontal and the
# vertical name of one plane separated by ":".
DEFAULT_PAIRS = "omegam:As_1e9,w:wa"

# Axis labels of the shared figures for the standard Cocoa names, in the
# form of a Cobaya params block (resolve_pairs reads "latex"); the
# strings are those of the lsst_y1 yamls. A name missing here is
# labelled by the name itself.
STANDARD_LABELS = {
    "omegam": {"latex": r"\Omega_\mathrm{m}"},
    "As_1e9": {"latex": r"10^9 A_\mathrm{s}"},
}

# Names a figure may plot although no column of the table carries them.
# Each alias is a linear combination of two columns:
#   {alias: ((first column, second column),
#            (coefficient of the first, coefficient of the second))}.
# wa: the Cocoa CPL examples sample w (= w0) and w0pwa (= w0 + wa), so
# wa = w0pwa - w. An alias is used only when it is not a column itself.
# The map from the two columns to a plane that contains an alias has
# determinant +1 or -1, so a figure of merit (the inverse square root
# of the area of a parameter ellipse) is the same in both coordinates.
DERIVED_ALIASES = {
    "wa": (
        (
            "w",
            "w0pwa",
        ),
        (
            -1.0,
            1.0,
        ),
    ),
}


def _pair_token_terms(
    token,  # one name of a pair, as the user wrote it
    names,  # column names of the table or Fisher matrix
):
    """Return the columns and coefficients one plotted name is made of.

    A name that is a column is that column with coefficient 1. A name of
    DERIVED_ALIASES that is not a column is its two columns with the
    alias coefficients, when both columns exist.

    Arguments:
      token = one name of a pair.
      names = column names of the table or Fisher matrix.

    Returns:
      list of (column name, coefficient) pairs, or None when the name can
      not be built from the columns.
    """
    if token in names:
        return [(token, 1.0)]
    if token not in DERIVED_ALIASES:
        return None
    (
        columns,
        coefficients,
    ) = DERIVED_ALIASES[token]
    terms = []
    for column, coefficient in zip(columns, coefficients, strict=True):
        if column not in names:
            return None
        terms.append((column, coefficient))
    return terms


def resolve_pairs(
    names,  # column names of the table or Fisher matrix, in column order
    spec,  # pair text such as "omegam:As_1e9,w:wa"; None = DEFAULT_PAIRS
    params_info=None,  # {name: Cobaya parameter block} that supplies LaTeX labels
):
    """Turn a --pairs text into the columns and the linear map of each plane.

    Every plot script draws parameter planes. The user names them in one
    text, the same for every script: "x1:y1,x2:y2,...". Each name is a
    column of the data (a sampled parameter, for example omegam) or an
    alias of DERIVED_ALIASES (today only wa = w0pwa - w). Each plane
    is built from exactly two columns (i, j): the plotted point is
        (x, y) = T (value_i, value_j),
    with T a 2 x 2 matrix. For two plain columns T is the identity; for
    the plane (w, wa) the columns are (w, w0pwa) and T = [[1, 0], [-1, 1]].
    A Fisher ellipse maps the same way: the plotted covariance is
    T C T^T, with C the 2 x 2 covariance block of the two columns.

    The default (spec None) is DEFAULT_PAIRS, and a default plane whose
    names the columns cannot build is left out: a LCDM table, which has
    no w column, then shows the (omegam, As_1e9) plane only. A text the
    user gives must resolve completely, or the function raises.

    Arguments:
      names       = column names of the table or Fisher matrix, in column order.
      spec        = pair text, planes separated by "," and the two names of one plane
                    by ":"; None selects DEFAULT_PAIRS with missing planes left out.
      params_info = optional {name: parameter block of a Cobaya yaml}; a block with a
                    "latex" entry gives the axis label "$latex$". Without one the label
                    is the name itself.

    Returns:
      list with one dict per plane, in the order of the text:
        "tokens"    = (x name, y name) as written;
        "labels"    = (x label, y label);
        "columns"   = (i, j), indices into names of the two columns;
        "transform" = T, a 2 x 2 float64 array;
        "inverse"   = T^-1, a 2 x 2 float64 array: the column values of
                      a plotted point are T^-1 (x, y).

    Raises:
      ValueError when the text is malformed, a name of a given text is
      neither a column nor a buildable alias, or a plane does not reduce
      to exactly two columns (for example omegam:wa, which needs omegam,
      w and w0pwa).
    """
    names = list(names)
    strict = spec is not None
    if spec is None:
        spec = DEFAULT_PAIRS
    pairs = []
    for item in spec.split(","):
        tokens = item.split(":")
        if 2 != len(tokens):
            raise ValueError(
                f"--pairs item {item!r} of {spec!r}: write each plane as "
                "x:y, for example omegam:As_1e9,w:wa",
            )
        x_token = tokens[0].strip()
        y_token = tokens[1].strip()
        if "" == x_token or "" == y_token:
            raise ValueError(
                f"--pairs item {item!r} of {spec!r} has an empty name; "
                "write each plane as x:y",
            )
        x_terms = _pair_token_terms(token=x_token, names=names)
        y_terms = _pair_token_terms(token=y_token, names=names)
        if x_terms is None or y_terms is None:
            if not strict:
                continue
            missing = x_token if x_terms is None else y_token
            raise ValueError(
                f"--pairs {spec!r}: {missing!r} is not a column of the data "
                f"{names} and not an alias that its columns can build "
                f"({sorted(DERIVED_ALIASES)}); choose names the data carry",
            )
        # the two columns of the plane, in the order the names use them
        columns = []
        for column, _ in x_terms + y_terms:
            if column not in columns:
                columns.append(column)
        if 2 != len(columns):
            raise ValueError(
                f"--pairs plane {x_token}:{y_token} is built from the columns "
                f"{columns}; a plane needs exactly two columns (plot an alias "
                "with the columns it is made of, for example w:wa)",
            )
        transform = np.zeros((2, 2), dtype=np.float64)
        for column, coefficient in x_terms:
            transform[0, columns.index(column)] = coefficient
        for column, coefficient in y_terms:
            transform[1, columns.index(column)] = coefficient
        determinant = (transform[0, 0] * transform[1, 1]
                       - transform[0, 1] * transform[1, 0])
        if 0.0 == determinant:
            raise ValueError(
                f"--pairs plane {x_token}:{y_token} repeats one coordinate; "
                "choose two independent names",
            )
        # the inverse of a 2 x 2 matrix [[a, b], [c, d]] is
        # [[d, -b], [-c, a]] / (a d - b c)
        inverse = np.array(
            [
                [transform[1, 1], -transform[0, 1]],
                [-transform[1, 0], transform[0, 0]],
            ],
            dtype=np.float64,
        ) / determinant
        labels = []
        for token in (x_token, y_token):
            block = None
            if params_info is not None:
                block = params_info.get(token)
            if isinstance(block, dict) and block.get("latex"):
                labels.append("$" + block["latex"] + "$")
            else:
                labels.append(token)
        pairs.append({
            "tokens": (x_token, y_token),
            "labels": tuple(labels),
            "columns": (names.index(columns[0]), names.index(columns[1])),
            "transform": transform,
            "inverse": inverse,
        })
    return pairs


def pair_coordinates(
    pair,  # one entry of resolve_pairs
    values,  # 2D array (rows, columns) in the column order resolve_pairs saw
):
    """Return the plotted (x, y) arrays of the rows of a table.

    x = T[0,0] v_i + T[0,1] v_j and y = T[1,0] v_i + T[1,1] v_j, with
    v_i and v_j the two columns of the plane. Each product is a separate
    multiplication, so a coefficient 1 or 0 gives the column itself (or
    w0pwa - w for the wa alias) exactly, with no rounding.

    Arguments:
      pair   = one entry of resolve_pairs.
      values = 2D float array (rows, columns).

    Returns:
      (x, y), two 1D float64 arrays with one entry per row.
    """
    values = np.asarray(values, dtype=np.float64)
    (
        first,
        second,
    ) = pair["columns"]
    transform = pair["transform"]
    x = transform[0, 0] * values[:, first] + transform[0, 1] * values[:, second]
    y = transform[1, 0] * values[:, first] + transform[1, 1] * values[:, second]
    return x, y


def _datavectors(
    u,  # the project's cocoa_test_utils module
    example,  # the key of u.EXAMPLES to evaluate
):
    """Return the printed theory vector under each setting, keyed by tag.

    Builds one model per SETTINGS entry on the frozen fiducial, with
    print_datavector writing the theory vector into a temporary folder
    that is removed afterwards, also after an error.

    Arguments:
      u       = the project's cocoa_test_utils module.
      example = the key of u.EXAMPLES to evaluate.

    Returns:
      ({tag: 1D full theory vector}, masked inverse covariance).
    """
    vectors_dir = tempfile.mkdtemp(prefix="photoz_conventions_fig_")
    out = {}
    precision = None
    from .projection_suites import _interface
    ci = _interface(u)
    try:
        for (
            tag,
            interp,
            zmid,
        ) in SETTINGS:

            # Each convention starts from the same frozen cosmology. Only the
            # interpretation of the redshift table changes.
            print(f"building model ({example}, NLA, {tag}) ...",
                  flush=True)
            info = u.load_frozen_info(example, tatt=False)
            block = info["likelihood"][u.EXAMPLES[example]["likelihood"]]
            block["photoz_interpolation_type"] = interp
            block["photoz_zmid_convention"] = zmid
            path = os.path.join(vectors_dir,
                                f"dv_{interp}_{zmid}.modelvector")
            block["print_datavector"] = True
            block["print_datavector_file"] = path
            with u.make_model(info) as model:
                point = u.build_point(
                    model,
                    example,
                    tatt=False,
                )
                u.evaluate_chi2(model, point)
                out[tag] = u._load_datavector(path)
                current_precision = np.asarray(ci.get_inv_cov_masked(), dtype=float)

            # Keep a copy of the first masked precision matrix. Later model
            # initializations can replace the native array.
            if precision is None:
                precision = current_precision.copy()
            elif not np.array_equal(precision, current_precision):
                raise ValueError("Photo-z settings changed the masked covariance.")
    finally:
        shutil.rmtree(vectors_dir, ignore_errors=True)
    return out, precision


def _plot(
    curves,  # {label: per-pair curve data}
    path,  # the PNG path to write
    title,  # figure title
    grid,  # (nrows, ncols) of the panel grid
    x,  # the angular-bin or band centers
    x_label,  # the x-axis label of the bottom row
    y_label,  # the y-axis label of the first column
    real,  # True for xi_pm curves
    panel_fontsize,  # the font size of the per-panel pair label
    scale,  # factor applied to the fractions before plotting (100 for percent)
    ylim,  # limits on the displayed vertical coordinate
    label_y=0.85,  # vertical panel-label position in axes coordinates
):
    """Draw one grid of glued panels, one per source pair, and save it.

    The layout of the notebook plotters: the source pairs (i <= j)
    fill the grid row by row, panels share both axes, and the bin
    labels count from 1. A panel the pair count does not reach is
    switched off, and the panel above a switched-off one carries the
    x label of its column.

    Arguments:
      curves         = {label: per-pair curve data}; in a real-space figure each value
                       is a (dxi_plus, dxi_minus) pair of (npair, nlen) arrays, in a
                       Fourier one a single (npair, nlen) array. NaN marks masked bins.
      x              = the angular-bin or band centers.
      real           = True for xi_pm curves (solid xi_+, dashed xi_-), False for one
                       C_l curve per label.
      scale          = factor applied to the fractions before plotting (100 for
                       percent).

      grid           = (nrows, ncols) of the panel grid.
      x_label        = the x-axis label of the bottom row.
      y_label        = the y-axis label of the first column.
      panel_fontsize = the font size of the per-panel pair label.
      ylim           = None, a symmetric half-width, or (lower, upper) limits in
                       plotted units.
      label_y        = pair-label height in axes coordinates; the interpolation panels
                       use the empty lower margin.

      path           = the PNG path to write.
      title          = figure title.

    Returns:
      nothing; the PNG file is written and the figure closed.
    """
    nrows, _ = grid
    # the figure height follows the row count (the widths the
    # projects always used: 7 for two rows, 9 for three, 16 beyond)
    height = {2: 7, 3: 9}.get(nrows, 16)
    with plt.rc_context({
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "font.size": 18,
        "axes.linewidth": 1.2,
    }):
        _draw_photoz_grid(
            curves, path, title, grid, x, x_label, y_label,
            real, panel_fontsize, scale, ylim, height, label_y,
        )


def _draw_photoz_grid(curves, path, title, grid, x, x_label, y_label,
                      real, panel_fontsize, scale, ylim, height, label_y):
    """Render the shared photo-z grid under the house figure style."""
    nrows, ncols = grid
    ntomo = 1
    first = next(iter(curves.values()))
    npair = (first[0] if real else first).shape[0]
    while ntomo * (ntomo + 1) // 2 < npair:
        ntomo += 1
    pairs = []
    for first_bin in range(ntomo):
        for second_bin in range(first_bin, ntomo):
            pairs.append((first_bin, second_bin))
    fig, axes = plt.subplots(
        nrows=nrows, ncols=ncols, figsize=(20, height),
        sharex=True, sharey=True,
        gridspec_kw={"wspace": 0, "hspace": 0},
    )
    palette = ("#0072B2", "#E69F00", "#009E73", "#CC79A7")
    # axes.ravel() lists the panels row by row; panel p shows pair p.
    # Only panel 0 labels its curves, so the legend lists each once.
    for p, (i, j) in enumerate(pairs):
        ax = axes.ravel()[p]
        for q, (label, data) in enumerate(curves.items()):
            color = palette[q % len(palette)]
            if real:
                dp, dm = data
                ax.semilogx(
                    x,
                    scale * dp[p],
                    color=color,
                    lw=1.6,
                    label=rf"$\xi_+$: {label}"
                            if 0 == p else None,
                )
                ax.semilogx(
                    x,
                    scale * dm[p],
                    color=color,
                    lw=1.6,
                    ls="--",
                    label=rf"$\xi_-$: {label}"
                            if 0 == p else None,
                )
            else:
                ax.semilogx(
                    x,
                    scale * data[p],
                    color=color,
                    lw=1.6,
                    label=label if 0 == p else None,
                )
        ax.axhline(
            0.0,
            color="k",
            lw=0.5,
        )
        ax.text(
            0.08,
            label_y,
            f"$({i+1},{j+1})$",
            transform=ax.transAxes,
            fontsize=panel_fontsize,
        )
        # the bottom row carries the x labels; p + ncols >= npair
        # also catches a panel whose below-neighbor is switched off
        if p + ncols >= len(pairs):
            ax.set_xlabel(x_label, fontsize=21)
        if 0 == p % ncols:
            ax.set_ylabel(y_label, fontsize=21)
        ax.tick_params(labelsize=17)
    # a grid larger than the pair count leaves blank panels at the
    # end; switching them off removes their frames
    for ax in axes.ravel()[len(pairs):]:
        ax.axis("off")
    if ylim is not None:
        if isinstance(ylim, (tuple, list)):
            if len(ylim) != 2 or ylim[0] >= ylim[1]:
                raise ValueError("ylim requires increasing lower and upper limits")
            axes.ravel()[0].set_ylim(*ylim)
        else:
            axes.ravel()[0].set_ylim(-ylim, ylim)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=len(labels), loc="upper center",
               bbox_to_anchor=(0.5, 0.96), fontsize=17, frameon=False)
    fig.suptitle(title, fontsize=22, y=1.02)
    fig.subplots_adjust(top=0.83)
    fig.savefig(
        path,
        dpi=120,
        bbox_inches="tight",
    )
    plt.close(fig)
    print(f"wrote {os.path.basename(path)}")


def photoz_convention_figures(
    u,  # the project's cocoa_test_utils module
    out_dir,  # the folder the PNG files go into
    kind,  # "real" (xi_pm over theta) or "fourier" (C_l over the bands)
    ntomo,  # the number of source tomographic bins
    nlen,  # angular bins (real) or bands (fourier) per block
    x_min,  # the lower edge of the angular range
    x_max,  # the upper edge, same units
    mask_file,  # the scale-cut mask of the frozen contract
    grid,  # (nrows, ncols) of the panel grid; the pairs fill it row by row
    example="example1",  # the key of u.EXAMPLES to evaluate
    *,
    zmid_ylim=ZMID_YLIM,  # half-range of the Z_MID plot, in percent
    interp_ylim=INTERP_YLIM,  # interpolant half-range in units of 1e-4
):
    """Evaluate the four settings and write the two figures.

    The vector layout is assumed, not read from the data: shear
    pairs in pair-major order, xi_+ then xi_- in real space, the
    cosmic-shear block leading the vector in Fourier space, and nlen
    logarithmically binned entries per pair between x_min and x_max.
    The plotted centers are reconstructed from those logarithmic
    edges (area-weighted in real space, geometric in Fourier space),
    so the supplied bounds and counts must describe the frozen
    vector's actual binning.

    Arguments:
      u           = the project's cocoa_test_utils module.
      kind        = "real" (xi_pm over theta) or "fourier" (C_l over the bands).
      ntomo       = the number of source tomographic bins.
      nlen        = angular bins (real) or bands (fourier) per block.
      x_min       = the lower edge of the angular range (arcminutes, real space) or
                    band range (dimensionless multipoles, Fourier space).
      x_max       = the upper edge, same units.
      mask_file   = the scale-cut mask of the frozen contract (two columns, entry index
                    and 0/1; one column accepted).
      example     = the key of u.EXAMPLES to evaluate.

      grid        = (nrows, ncols) of the panel grid; the pairs fill it row by row.
      zmid_ylim   = symmetric half-range or (lower, upper) percent limits (default: 4).
      interp_ylim = symmetric half-range or (lower, upper) limits in units of 1e-4; the
                    plotted axis uses percent. Pass None for either limit to show all
                    pairs on a shared axis (default: 8).

      out_dir     = destination chosen by the survey figure script.

    Returns:
      nothing; photoz_zmid_*.png and photoz_interp_*.png are written
      into out_dir.

    Raises:
      RuntimeError if Cocoa is inactive. AssertionError if any frozen
      input differs from the file list and fingerprints in the manifest.
    """
    u.require_cocoa_environment()
    u.verify_frozen()
    dv, precision = _datavectors(u, example)

    # the mask file has two columns (entry index, 0/1); keep the
    # second
    mask = np.loadtxt(mask_file)
    mask = mask[:, 1] if 2 == mask.ndim else mask
    # The supplied survey mask may include joint-probe rows after the
    # leading cosmic-shear block. This figure evaluates shear only.
    mask = mask[:len(next(iter(dv.values())))]
    if (precision.shape != (len(mask),) * 2
            or any(len(vector) != len(mask) for vector in dv.values())):
        raise ValueError(
            f"Photo-z vector length {len(mask)}, retained {int(np.count_nonzero(mask))}, "
            f"inverse covariance {precision.shape}: inconsistent survey inputs.")
    npair = ntomo * (ntomo + 1) // 2
    # entries of one block: xi_+ or xi_- in real space, the leading
    # cosmic-shear block in Fourier space
    nblock = npair * nlen

    real = "real" == kind
    edges = np.geomspace(
        x_min,
        x_max,
        nlen + 1,
    )
    if real:
        # the area-weighted centers of the log-spaced bins,
        # (2/3)(t_max^3 - t_min^3)/(t_max^2 - t_min^2) per bin, the
        # convention of cosmolike's angular bins
        x = (
            (2.0 / 3.0) * (edges[1:]**3 - edges[:-1]**3)
            / (edges[1:]**2 - edges[:-1]**2)
        )
    else:
        # geometric band centers
        x = np.sqrt(edges[1:] * edges[:-1])

    def frac(tag):
        """One setting's fractional difference against the default.

        Real space returns the (dxi_plus, dxi_minus) pair, Fourier
        space the single C_l array, each (npair, nlen) with NaN at
        masked bins. errstate silences numpy's division warnings on
        masked entries (0 in both vectors), which np.where replaces
        by NaN anyway.
        """
        ref, cur = dv[SETTINGS[0][0]], dv[tag]
        out = []
        for s in range(2 if real else 1):
            sl = slice(s * nblock, (s + 1) * nblock)
            with np.errstate(divide="ignore", invalid="ignore"):
                d = np.where(
                    0 < mask[sl],
                    cur[sl] / ref[sl] - 1.0,
                    np.nan,
                )
            out.append(d.reshape(npair, nlen))
        return tuple(out) if real else out[0]

    # the figure files and labels of the two spaces
    project = os.path.basename(os.path.dirname(u.TESTS_DIR))
    survey = {
        "lsst_y1": "LSST Y1",
        "roman_real": "Roman real space",
        "roman_fourier": "Roman Fourier space",
        "roman_kl": "Roman KL",
        "des_y3": "DES Y3",
        "des_cluster": "DES Cluster",
        "desy1xplanck": "DES Y3 × Planck PR4",
    }.get(project, project.replace("_", " ").title())
    suffix = "dxi" if real else "dcl"
    x_label = r"$\theta$ [arcmin]" if real else r"$\ell$"
    y_unit_pct = "%"
    if real:
        y_label_pct = rf"$\Delta\xi_\pm/\xi_\pm$ [{y_unit_pct}]"
    else:
        y_label_pct = rf"$\Delta C_\ell/C_\ell$ [{y_unit_pct}]"
    panel_fontsize = 15 if real else 13

    # Keep the evaluated vectors behind the plots. The displayed ratios
    # can be clipped near signal zeroes, so the arrays are the auditable
    # record of every setting and every covariance-retained bin.
    os.makedirs(out_dir, exist_ok=True)
    with open(mask_file, "rb") as stream:
        mask_digest = sha256(stream.read()).hexdigest()
    vectors = np.stack([dv[tag] for tag, _, _ in SETTINGS])
    delta = vectors - vectors[0]
    distances = np.einsum("ij,jk,ik->i", delta, precision, delta)
    if not np.isfinite(distances).all() or np.any(distances < -1e-10):
        raise ValueError("Photo-z comparison has invalid covariance distances.")
    np.savez_compressed(
        os.path.join(out_dir, f"photoz_conventions_{suffix}.npz"),
        settings=np.asarray([tag for tag, _, _ in SETTINGS]),
        vectors=vectors,
        precision=precision,
        delta_chi2=distances,
        mask=mask,
        x=x,
        project=project,
        kind=kind,
        mask_sha256=mask_digest,
    )

    if interp_ylim is None:
        interpolation_limits = None
    elif isinstance(interp_ylim, (tuple, list)):
        interpolation_limits = tuple(value / 100.0 for value in interp_ylim)
    else:
        interpolation_limits = interp_ylim / 100.0
    _plot(
        {"sample-point redshifts": frac("Z_MID")},
        os.path.join(out_dir, f"photoz_zmid_{suffix}.png"),
        f"{survey} cosmic shear: bin-edge versus sample-point redshifts",
        grid,
        x,
        x_label,
        y_label_pct,
        real,
        panel_fontsize,
        scale=100.0,
        ylim=zmid_ylim,
    )
    _plot(
        {"Linear interpolation": frac("linear"),
         "Steffen interpolation": frac("steffen")},
        os.path.join(out_dir, f"photoz_interp_{suffix}.png"),
        f"{survey} cosmic shear: redshift interpolation versus cubic spline",
        grid,
        x,
        x_label,
        y_label_pct,
        real,
        panel_fontsize,
        scale=100.0,
        ylim=interpolation_limits,
        label_y=0.04 if isinstance(interp_ylim, (tuple, list)) else 0.12,
    )


# ---- the N-random-models figure ---------------------------------------------

# The floor of the delta chi2 axes and of the color scale: a
# logarithmic axis has no place for zero, and two settings whose chi2
# agree to 1e-6 are identical for every purpose of the 0.2 budget
NMODELS_DELTA_FLOOR = 1.0e-6

# The top of the delta chi2 color scale: the scale resolves the range
# around the 0.2 limit, and every delta above 100 is far outside the
# budget, so those points saturate at the top color instead of
# stretching the scale over decades nothing distinguishes
NMODELS_COLOR_CEILING = 100.0

# The delta chi2 color scale of the accuracy figures that color points by
# their delta chi2 against a reference: the N-models figure of the
# current-prior check (suites._nmodels_figure) and the w0wa record and
# LCDM-vs-w0wa figures of the projects. Values outside are drawn in the
# end colors, marked by the arrows at both ends of the color bar.
DELTA_CHI2_COLOR_RANGE = (1.e-3, 10.)


def random_models_amplitude(
    point,  # the drawn {parameter name: value} point
    fiducial,  # the frozen {parameter name: value} point, with the same names
):
    """Return the largest clustering-amplitude ratio of one drawn point.

    For linear, density-only galaxy clustering at fixed shape, the
    power of lens bin i is proportional to A_s b_i^2 (A_s the
    primordial amplitude, b_i the bin's linear bias), which motivates
    A_i = (A_s b_i^2) / (A_s b_i^2)_fid as a diagnostic coordinate.
    IF an entire error vector scaled by one common factor A_i at
    fixed covariance, its delta chi2 would grow by A_i^2; velocity
    terms, other probes, nonlinear shape changes and unequal per-bin
    factors break that single-factor picture. The figure plots the
    largest A_i of each point to sort the scan - it does not name the
    bin contributing the largest covariance-weighted discrepancy.

    Arguments:
      point    = the drawn {parameter name: value} point.
      fiducial = the frozen {parameter name: value} point, with the same names.

    Returns:
      the largest A_i as a float, or None when the point samples no
      linear bias (a cosmic-shear configuration) or no As_1e9.
    """
    # the harness owns the definition, so the draw's cut and the
    # figure's axis can never disagree
    from shared_test_units import largest_amplitude_ratio
    return largest_amplitude_ratio(point, fiducial)


def saved_nmodels_fisher_panel(
    path,  # contours.json of the chosen Fisher reference
    pair=None,  # "x:y" plane; None = the first plane of DEFAULT_PAIRS
):
    """Read the stored Fisher contours of one plane of a reference.

    A contours.json file (fisher._matter_emulator_contours) holds one
    panel per horizontal name, keyed by that name, all drawn against one
    vertical name: As_1e9 when the file names it, else its first name.
    The requested plane must be one of these panels.

    Arguments:
      path = contours.json from the chosen hybrid-emulator benchmark.
      pair = "x:y" text of the plane (the --pairs form); None reads the first plane of
             DEFAULT_PAIRS, (omegam, As_1e9).

    Returns:
      The saved 95% and 68% lists of (x, y) polylines, in that order.

    Raises:
      ValueError when the file has no panel for the plane.
    """
    import json

    if pair is None:
        pair = DEFAULT_PAIRS.split(",")[0]
    (
        horizontal,
        vertical,
    ) = [token.strip() for token in pair.split(":")]
    with open(path, encoding="utf-8") as stream:
        contours = json.load(stream)
    names = contours["names"]
    # the vertical name of every panel, by the rule of the writer
    # (fisher._matter_emulator_contours)
    saved_vertical = "As_1e9" if "As_1e9" in names else names[0]
    if vertical != saved_vertical or horizontal not in contours["panels"]:
        raise ValueError(
            f"{path} has no Fisher panel for the plane {horizontal}:{vertical}; "
            f"its panels are {sorted(contours['panels'])} against "
            f"{saved_vertical}. Choose one of them.",
        )
    return contours["panels"][horizontal]


def summary_ellipses(
    path,  # N-models Fisher summary json (names, center, precision)
    pair,  # (x name, y name) of the plane
):
    """Return the 95% and 68% Gaussian ellipses of one plane of a Fisher summary.

    Use the bounded covariance when stored, or the inverse of the
    conditional precision for a legacy summary. In either case,
    its 2 x 2 block of the plane, M = L L^T (Cholesky), draws each level
    as center + r L (cos t, sin t), r^2 the chi2 quantile of the level
    with two degrees of freedom.

    Returns:
      [[95% polyline], [68% polyline]] in the form of
      saved_nmodels_fisher_panel, or None when the summary lacks a name
      of the plane.
    """
    import json

    from scipy.stats import chi2

    if str(path).endswith(".npz"):
        with np.load(path, allow_pickle=False) as table:
            names = table["names"].tolist()
            full_covariance = table["bounded_covariance"]
            full_center = table["center"]
    else:
        with open(path, encoding="utf-8") as stream:
            summary = json.load(stream)
        names = summary["names"]
        full_center = np.asarray(summary["center"])
        if summary.get("metric_kind") == "prior_bounded_covariance":
            full_covariance = np.asarray(summary["bounded_covariance"])
        else:
            full_covariance = np.linalg.inv(np.asarray(summary["precision"]))

    # Index by parameter name because the order can differ between surveys.
    if any(name not in names for name in pair):
        return None
    indices = [names.index(name) for name in pair]
    covariance = full_covariance[np.ix_(indices, indices)]
    center = full_center[indices]

    # The Cholesky factor maps the unit circle onto the covariance ellipse. The radius
    # for each contour uses two degrees of freedom.
    root = np.linalg.cholesky(covariance)
    angle = np.linspace(0.0, 2.0*np.pi, 257)
    circle = np.vstack([np.cos(angle), np.sin(angle)])
    levels = []
    for probability in (0.95, 0.68):
        radius = np.sqrt(chi2.ppf(probability, 2))
        levels.append([(center + radius*(root @ circle).T).tolist()])
    return levels


def random_models_triangle(
    points,  # the drawn points
    deltas,  # the per-model delta chi2 floats, in the same order
    fiducial,  # the frozen {parameter name: value} point
    path,  # the PNG path to write, or None for the data file only
    limit,  # the delta chi2 of the dashed line
    colorbarlabel,  # the text of the color bar
    held=None,  # flags for points with selected parameters fixed at the fiducial
    label=None,  # None, or the text naming the case
    color_ceiling=NMODELS_COLOR_CEILING,  # upper delta chi-squared color limit
    data_path=None,  # file containing the selected cosmological points
    fisher_panel=None,  # Fisher contour information shown on the figure
    focused=None,  # flags for joint draws from the focused Fisher region
    color_floor=None,  # optional common lower color limit for comparable figures
    delta_limits=None,  # optional common log-axis bounds for comparable figures
    pair=None,  # "x:y" plane; None = the first plane of DEFAULT_PAIRS
    colorbar_extend="max",  # the color bar arrows: "max" or "both"
    ia_pair=None,  # (x name, y name) of the intrinsic-alignment panel, or None
    ia_labels=None,  # {name: axis label} of the two IA names
    ia_panel=None,  # 95% and 68% polylines of the IA plane, or None
    data_header=None,  # extra header lines of data_path (the settings), or None
):
    """Draw the N-random-models delta chi2 as an Omega_m - amplitude triangle.

    The figure examines how the numerical error of a point associates
    with two diagnostic coordinates. The matter density Omega_m
    raises the shear signal and pushes the matter power deeper into
    the nonlinear regime, where the relative error itself grows. The
    clustering-amplitude proxy of random_models_amplitude scales the
    linear galaxy power, so an error vector scaled by one common
    factor would grow by its square against the fixed fiducial
    covariance (the proxy's density-only limit). These are
    associations across the evaluated sample, not a causal
    decomposition of each discrepancy. The two coordinates often
    move together, so the figure is a
    triangle: the diagonal panels show delta chi2 against each
    quantity (logarithmic delta chi2, the limit as a dashed line), and
    the lower panel shows Omega_m against the amplitude ratio, which
    tells whether a failing point at low amplitude sits at high
    Omega_m. All x axes are linear. Every point is colored by its
    delta chi2 on one logarithmic scale shared by the panels and the
    color bar, and the largest deltas are drawn last, on top. A
    configuration that samples no linear bias (cosmic shear) draws the
    Omega_m panel only.

    Models flagged in `held` are drawn as black-edged diamonds. The
    legend identifies this group; the accompanying explanation lists
    the fixed parameters. With the usual hold list (Omega_m, A_s
    and the biases) the diamonds stack at Omega_m = fiducial and
    amplitude ratio 1, and the height of the stack is the error the
    other parameters cause.

    Arguments:
      points          = the drawn points, one {parameter name: value} dict per model,
                        in model order; they must include omegam.
      deltas          = the per-model delta chi2 floats, in the same order. Each must
                        be the nonnegative quadratic prediction distance (v_high -
                        v_default)^T C^-1 (v_high - v_default) the N-models check
                        computes; a signed difference of likelihood chi2 values is not
                        an acceptable input (the display would hide its sign).
      fiducial        = the frozen {parameter name: value} point.
      limit           = the delta chi2 of the dashed line (the pass limit, or the 0.2
                        band of an advisory check).
      held            = None, or one bool per model: True draws the model as a held
                        diamond.
      focused         = optional boolean per model, disjoint from held. Triangles mark
                        the focused draws. When the figure includes prior draws, their
                        distances define the color scale shared by all groups. The
                        optional table adds a numeric group column: 0 for prior, 1 for
                        held and 2 for focused.

      fisher_panel    = optional saved 95% and 68% polylines in (Omega_m, 10^9 A_s)
                        coordinates. In a clustering figure they share the upper-right
                        panel with the draws. A separate close-up shows the same saved
                        contour coordinates.
      pair            = "x:y" text of the plane (the --pairs form of resolve_pairs);
                        None = the first plane of DEFAULT_PAIRS, (omegam, As_1e9). x is
                        the horizontal coordinate of the delta chi2 panels; the Fisher
                        panel shows the whole plane.
      ia_pair         = (x name, y name) of an intrinsic-alignment plane (for example
                        the NLA amplitude and redshift slope); with a Fisher panel and
                        points that carry both names, a third column shows the points
                        in it, colored like the other panels. Otherwise no panel.
      ia_labels       = {name: axis label} of the two names; a missing label shows the
                        name.
      ia_panel        = its 95% and 68% polylines (summary_ellipses), or None for no
                        contours.

      colorbarlabel   = the text of the color bar.
      label           = None, or the text naming the case (project, example, number of
                        models, seed base), drawn above the panels.
      color_ceiling   = positive upper limit of the delta chi2 color scale. Larger
                        distances keep the top color.
      color_floor     = None, or a positive common lower color limit, so several
                        comparable figures share one scale.
      delta_limits    = None, or common logarithmic axis bounds of the delta chi2
                        panels, shared by comparable figures.
      colorbar_extend = the arrows of the color bar: "max" (values above the ceiling
                        saturate) or "both" (also below color_floor).

      path            = the PNG path to write, or None to write only data_path.
      data_path       = optional text path for the plotted coordinates and original
                        distances, in model order.
      data_header     = None, or text lines written as "#" comments at the top of
                        data_path, before the column names (the settings of the
                        calculation); np.loadtxt skips them.

    Returns:
      nothing; the PNG and optional table are written.

    Raises:
      ValueError when the points and the deltas differ in number, when
      a delta is not finite, the color ceiling is not positive and
      finite, or the points do not carry the names of the plane.
    """
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D

    if len(points) != len(deltas):
        raise ValueError(
            f"{len(points)} points but {len(deltas)} delta chi2 values: "
            "pass one delta per drawn point, in model order",
        )
    delta_values = np.array(deltas, dtype=float)
    if not np.all(np.isfinite(delta_values)):
        raise ValueError(
            f"non-finite delta chi2 among {deltas}: every model must "
            "evaluate before the figure is drawn",
        )
    if pair is None:
        pair = DEFAULT_PAIRS.split(",")[0]
    # the plane is resolved on the names of the drawn points: x must be
    # one of them (or an alias they build); the vertical name is needed
    # only by the Fisher panel
    point_names = list(points[0])
    x_name = pair.split(":")[0].strip()
    x_terms = _pair_token_terms(token=x_name, names=point_names)
    if x_terms is None:
        raise ValueError(
            f"the points do not sample {x_name} (names {point_names}): "
            "the figure needs the horizontal coordinate of the plane "
            f"{pair}; pass a pair the points carry",
        )
    plane = None
    if fisher_panel is not None:
        plane = resolve_pairs(
            names=point_names,
            spec=pair,
            params_info=STANDARD_LABELS,
        )[0]
    if not np.isfinite(color_ceiling) or 0.0 >= color_ceiling:
        raise ValueError(
            f"color_ceiling must be positive and finite, got {color_ceiling}",
        )
    # The expected input is the quadratic form of the docstring,
    # negative only by round-off. abs() and the floor are display
    # operations for the log axes; they would also silently flip a
    # genuinely negative input, so they validate nothing - the
    # deltas contract above is what rules such inputs out.
    delta_plot = np.maximum(np.abs(delta_values), NMODELS_DELTA_FLOOR)
    # horizontal coordinate of every point: the column itself, or the
    # alias combination of its columns (resolve_pairs)
    horizontal = []
    for point in points:
        value = 0.0
        for column, coefficient in x_terms:
            value = value + coefficient * point[column]
        horizontal.append(value)
    omegam = np.array(horizontal)
    amplitudes = []
    for point in points:
        amplitudes.append(random_models_amplitude(point, fiducial))
    has_amplitude = amplitudes[0] is not None
    if fisher_panel is not None and not has_amplitude:
        raise ValueError("A saved Fisher panel requires the clustering layout.")
    omegam_label = x_name
    if x_name in STANDARD_LABELS:
        omegam_label = "$" + STANDARD_LABELS[x_name]["latex"] + "$"
    amplitude_label = r"$A_\mathrm{s} b^2/(A_\mathrm{s} b^2)_\mathrm{fid}$"

    delta_low = min(float(np.min(delta_plot)), limit) / 3.0
    delta_high = max(float(np.max(delta_plot)), limit) * 3.0
    if delta_limits is not None:
        delta_low, delta_high = map(float, delta_limits)
        if not (np.isfinite(delta_low) and np.isfinite(delta_high)
                and 0 < delta_low < limit < delta_high):
            raise ValueError("delta_limits must be positive and bracket the limit")
    if held is None:
        held_mask = np.zeros(len(points), dtype=bool)
    else:
        held_mask = np.asarray(held, dtype=bool)
    focused_mask = np.zeros(len(points), dtype=bool)
    if focused is not None:
        focused_mask = np.asarray(focused, dtype=bool)
    if held_mask.shape != delta_values.shape or focused_mask.shape != delta_values.shape:
        raise ValueError("Pass one held and one focused flag per point.")
    if np.any(held_mask & focused_mask):
        raise ValueError("A point cannot belong to both the held and focused groups.")

    # Appending focused draws must preserve the colors of the original survey.
    color_sample = delta_plot
    if np.any(~focused_mask):
        color_sample = delta_plot[~focused_mask]
    color_low = min(float(np.min(color_sample)), color_ceiling / 10.0)
    if color_floor is not None:
        color_low = float(color_floor)
        if not np.isfinite(color_low) or not 0 < color_low < color_ceiling:
            raise ValueError("color_floor must be positive and below color_ceiling")
    norm = LogNorm(
        vmin=color_low,
        vmax=color_ceiling,
        clip=True,
    )
    # each kind of model, drawn in its own call: (index array, marker,
    # edge color, legend label). argsort lists a kind's models from the
    # smallest delta to the largest, so the largest land on top.
    kinds = []
    for (
        mask,
        marker,
        edge,
        kind_label,
    ) in (
        (
            ~(held_mask | focused_mask),
            "o",
            "white",
            "broad draws" if focused is not None
            else "Cosmology and nuisance parameters varied",
        ),
        (
            held_mask,
            "D",
            "black",
            "held draws",
        ),
        (
            focused_mask,
            "^",
            "black",
            "focused draws",
        ),
    ):
        indices = np.nonzero(mask)[0]
        if 0 == len(indices):
            continue
        indices = indices[np.argsort(delta_plot[indices])]
        kinds.append((
            indices,
            marker,
            edge,
            kind_label,
        ))

    def scatter_kinds(
        ax,  # Matplotlib axis receiving the points
        x_values,  # horizontal coordinates of the points
        y_values,  # vertical coordinates of the points
    ):
        """Draw every kind of model at (x, y); return the last mappable."""
        mappable = None
        for (
            indices,
            marker,
            edge,
            kind_label,
        ) in kinds:

            # Use the same indices for position and colour. The marker identifies the
            # kind of draw, while colour gives its error.
            mappable = ax.scatter(
                x_values[indices],
                y_values[indices],
                c=delta_plot[indices],
                cmap="viridis",
                norm=norm,
                s=55,
                marker=marker,
                edgecolors=edge,
                linewidths=0.6,
            )
        return mappable

    def delta_panel(
        ax,  # Matplotlib axis receiving the points
        x_values,  # horizontal coordinates of the points
    ):
        """One diagonal panel: delta chi2 against one quantity."""
        mappable = scatter_kinds(
            ax,
            x_values,
            delta_plot,
        )
        ax.set_yscale("log")
        ax.set_ylim(delta_low, delta_high)

        # The horizontal line is the same acceptance threshold used to classify the
        # points.
        ax.axhline(
            limit,
            color="0.5",
            linestyle="--",
            linewidth=1.0,
        )
        ax.grid(alpha=0.3)
        return mappable

    if not has_amplitude:
        fig, ax = plt.subplots(figsize=(5.8, 4.6))
        mappable = delta_panel(ax, omegam)
        ax.set_xlabel(omegam_label, fontsize=13)
        ax.set_ylabel(r"$\Delta\chi^2$", fontsize=13)
        # extend="max" draws the triangle that marks the saturation
        colorbar = fig.colorbar(
            mappable,
            ax=ax,
            pad=0.02,
            extend=colorbar_extend,
        )
        legend_axes = ax
        legend_place = "upper left"
        title_height = 0.98
    else:
        amplitude = np.array(amplitudes)
        spacing = {"wspace": 0.06, "hspace": 0.32}
        if fisher_panel is not None:
            spacing = {"wspace": 0.28, "hspace": 0.34}
        # the intrinsic-alignment column: with a Fisher panel and points
        # that carry both names
        show_ia = (fisher_panel is not None and ia_pair is not None
                   and all(name in point_names for name in ia_pair))
        figsize = (11.8, 9) if fisher_panel is not None else (9.5, 9)
        if show_ia:
            figsize = (16.5, 9)
        fig, axes = plt.subplots(
            nrows=2,
            ncols=3 if show_ia else 2,
            figsize=figsize,
            gridspec_kw=spacing,
        )
        # top left: delta chi2 against Omega_m, sharing the x range of
        # the plane below it
        delta_panel(axes[0][0], omegam)
        axes[0][0].set_xlabel(omegam_label, fontsize=13)
        axes[0][0].set_ylabel(r"$\Delta\chi^2$", fontsize=13)
        # bottom left: the Omega_m - amplitude plane
        mappable = scatter_kinds(
            axes[1][0],
            omegam,
            amplitude,
        )
        axes[1][0].set_xlabel(omegam_label, fontsize=13)
        axes[1][0].set_ylabel(amplitude_label, fontsize=13)
        axes[1][0].grid(alpha=0.3)
        axes[0][0].set_xlim(axes[1][0].get_xlim())
        # bottom right: delta chi2 against the amplitude; its delta
        # axis moves to the right, the left edge belonging to the row
        delta_panel(axes[1][1], amplitude)
        axes[1][1].yaxis.tick_right()
        axes[1][1].yaxis.set_label_position("right")
        axes[1][1].set_ylabel(r"$\Delta\chi^2$", fontsize=13)
        axes[1][1].set_xlabel(amplitude_label, fontsize=13)
        if fisher_panel is None:
            # The upper-right corner holds the shared color bar.
            axes[0][1].axis("off")
            colorbar_axes = fig.add_axes([
                0.60,
                0.58,
                0.03,
                0.30,
            ])
            title_height = 0.93
        else:
            # The saved contour coordinates are Omegam and 10^9 A_s. The
            # other parameter plane retains the sampled galaxy biases.
            axis = axes[0][1]
            # A full-prior axis can compress the 95% contour into a few pixels.
            # Give its saved polylines their own limits outside the data panels.
            # The right strip (zoom and color bar) sits right of the last
            # column: of the second, or of the IA column.
            strip = [0.80, 0.84, 0.16, 0.020, 0.71]
            if show_ia:
                strip = [0.855, 0.885, 0.115, 0.015, 0.79]
            contour_axis = fig.add_axes([
                strip[0],
                0.61,
                strip[2],
                0.22,
            ])
            contour_axis.set_title("Fisher contours (zoom)", fontsize=11)
            contour_axis.set_xlabel(omegam_label, fontsize=11)
            contour_axis.set_ylabel(plane["labels"][1], fontsize=11)
            contour_axis.ticklabel_format(useOffset=False)
            contour_axis.margins(0.09)
            # the vertical coordinate of the plane at every point
            point_rows = []
            for point in points:
                point_rows.append([point[name] for name in point_names])
            (
                _,
                primordial_amplitude,
            ) = pair_coordinates(pair=plane, values=point_rows)
            scatter_kinds(
                axis,
                omegam,
                primordial_amplitude,
            )
            for (
                level,
                segments,
                linestyle,
                width,
            ) in zip(
                ("95%", "68%"),
                fisher_panel,
                ("--", "-"),
                (1.4, 1.8),
                strict=True,
            ):
                visible = [segment for segment in segments if len(segment)]
                for index, segment in enumerate(visible):
                    coordinates = np.asarray(segment, dtype=float)
                    axis.plot(
                        coordinates[:, 0],
                        coordinates[:, 1],
                        color="0.25",
                        linewidth=width,
                        linestyle=linestyle,
                        label=level if 0 == index else None,
                    )
                    contour_axis.plot(
                        coordinates[:, 0],
                        coordinates[:, 1],
                        color="0.25",
                        linewidth=width,
                        linestyle=linestyle,
                    )
            axis.set_xlabel(omegam_label, fontsize=13)
            axis.set_ylabel(plane["labels"][1], fontsize=13)
            axis.legend(
                loc="lower right",
                bbox_to_anchor=(1, 1.01),
                ncol=2,
                frameon=False,
                fontsize=13,
            )
            if show_ia:
                # top right: the IA plane, the points colored as above,
                # with the Fisher contours of the summary when given
                ia_axis = axes[0][2]
                ia_values = []
                for name in ia_pair:
                    ia_values.append(np.array([point[name] for point in points]))
                scatter_kinds(ia_axis, ia_values[0], ia_values[1])
                if ia_panel is not None:
                    for segments, linestyle, width in zip(
                        ia_panel, ("--", "-"), (1.4, 1.8), strict=True,
                    ):
                        for segment in segments:
                            coordinates = np.asarray(segment, dtype=float)
                            ia_axis.plot(coordinates[:, 0], coordinates[:, 1],
                                         color="0.25", linewidth=width,
                                         linestyle=linestyle)
                labels = dict(ia_labels or {})
                ia_axis.set_xlabel(labels.get(ia_pair[0], ia_pair[0]), fontsize=13)
                ia_axis.set_ylabel(labels.get(ia_pair[1], ia_pair[1]), fontsize=13)
                ia_axis.grid(alpha=0.3)
                axes[1][2].axis("off")
            fig.subplots_adjust(
                left=0.08 if not show_ia else 0.06,
                right=strip[4],
                top=0.87,
            )
            colorbar_axes = fig.add_axes([
                strip[1],
                0.14,
                strip[3],
                0.31,
            ])
            title_height = 0.96
        colorbar = fig.colorbar(
            mappable,
            cax=colorbar_axes,
            extend=colorbar_extend,
        )
        # the legend sits in the same empty corner, under the color bar
        legend_axes = axes[0][1]
        legend_place = "lower left"
    colorbar.set_label(colorbarlabel, fontsize=12)
    if label is not None:
        fig.suptitle(
            label,
            fontsize=13,
            y=title_height,
        )
    if 1 < len(kinds):
        # The legend identifies the groups by their markers alone (gray,
        # since the color is the delta chi2)
        handles = []
        for (
            indices,
            marker,
            edge,
            kind_label,
        ) in kinds:
            handles.append(
                Line2D(
                    [],
                    [],
                    linestyle="",
                    marker=marker,
                    markersize=8,
                    markerfacecolor="0.6",
                    markeredgecolor=edge,
                    label=kind_label,
                ),
            )
        if fisher_panel is None or not has_amplitude:
            legend_axes.legend(
                handles=handles,
                loc=legend_place,
                frameon=False,
                fontsize=10,
            )
        else:
            # one row across the top, so the labels can be larger
            fig.legend(
                handles=handles,
                loc="lower left",
                bbox_to_anchor=(0.12, 0.9),
                ncol=len(handles),
                frameon=False,
                fontsize=13,
            )
    dpi = 180 if fisher_panel is not None else 110
    if path is not None:
        fig.savefig(
            path,
            dpi=dpi,
            bbox_inches="tight",
        )
        print(f"wrote {path}")
    plt.close(fig)
    if data_path is not None:
        if has_amplitude:
            values = np.column_stack((
                omegam,
                amplitudes,
                delta_values,
            ))
            header = f"{x_name} max_As_b2_ratio delta_chi2"
        else:
            values = np.column_stack((omegam, delta_values))
            header = f"{x_name} delta_chi2"
        if focused is not None:
            groups = held_mask.astype(int) + 2 * focused_mask
            values = np.column_stack((values, groups))
            header += " group"
        if data_header is not None:
            # savetxt writes every line of header after "# ", so the
            # settings stay comments for np.loadtxt
            header = "\n".join(data_header) + "\n" + header
        np.savetxt(
            fname=data_path,
            X=values,
            fmt="%.17g",
            header=header,
        )
        print(f"wrote {data_path}")


def plot_saved_nmodels(
    u,  # project paths and labels
    example,  # saved accuracy check to redraw
    output,  # destination PNG
):
    """Redraw the combined parameter-space check from its saved inputs.

    The score table holds the density, clustering-amplitude proxy, prediction
    distance and group. The point tables supply each primordial amplitude
    for the Fisher panel. The focused table also supplies the fiducial.
    """
    from pathlib import Path

    from .common import RANDOM_MODEL_SEED, focused_table_digest
    from .suites import _nmodels_figure

    target = Path(output).absolute()
    if ".png" != target.suffix.lower():
        raise ValueError("Choose a PNG output path.")
    # Resolve the combined score file itself. A run can contain the
    # 75-point result even if it has no separate broad-only score file.
    broad_scores = Path(u.EXAMPLES[example]["nmodels_broad_scores"])
    stem = f"accuracy_nmodels75_{example}_seed{RANDOM_MODEL_SEED}"
    scores_path = Path(tests_path(u, broad_scores.with_name(stem + ".txt")))
    scores = np.loadtxt(scores_path, ndmin=2)

    points = []
    held = []
    tables = (
        u.NMODELS_POINT_TABLES[example],
        u.NMODELS_FOCUSED_POINT_TABLES[example],
    )
    for index, (filename, expected_hash) in enumerate(tables):
        source = Path(tests_path(u, filename))
        # Broad tables and the original joint 95% samples pin every byte.
        # Stratified samples pin the names, coordinates and seed.
        if 0 == index or getattr(u, "NMODELS_ARCHIVED_FOCUSED", False):
            observed = u.sha256_of(source)
        else:
            observed = focused_table_digest(source)
        if observed != expected_hash:
            raise ValueError(f"Changed point table: {source}")
        with np.load(source, allow_pickle=False) as saved:
            names = saved["names"].tolist()
            for row in saved["values"]:
                points.append(dict(zip(names, row, strict=True)))
            if 0 == index:
                held.extend(saved["held"].tolist())
                broad_count = len(held)
            else:
                fiducial = dict(zip(names, saved["center"], strict=True))
    focused = np.arange(len(points)) >= broad_count
    held.extend([False] * (len(points) - broad_count))
    if (len(points), 4) != scores.shape or not np.isfinite(scores).all():
        raise ValueError(f"Expected four finite columns per point in {scores_path}")
    if np.any(scores[:, 2] < 0.0):
        raise ValueError(f"Negative prediction distance in {scores_path}")

    # The normal figure writer also emits coordinates. Compare all four
    # columns before replacing the requested image and discard the extra TXT.
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        image = Path(_nmodels_figure(
            u=u,
            example=example,
            points=points,
            deltas=scores[:, 2],
            figure_dir=directory,
            seed=RANDOM_MODEL_SEED,
            limit=u.CHI2_TOLERANCE,
            held=held,
            focused=focused,
            case=dict(u.NMODELS_EXAMPLES)[example],
            fiducial=fiducial,
        ))
        if not np.array_equal(scores, np.loadtxt(image.with_suffix(".txt"))):
            raise ValueError(f"Score coordinates or groups differ in {scores_path}")
        os.replace(image, target)
    print(f"Wrote {target}")


def plot_native_integration(
    directory,  # folder containing the measured selection table
    families,  # probe and IA labels in table column order
    n_candidates,  # expected rows, or None to read the grid from the saved table
    tolerance,  # maximum allowed squared prediction distance
    keys=("integration_accuracy", "integration_accuracy_ss", "integration_accuracy_gs", "integration_accuracy_gg"),
):
    """Draw the candidate comparison from a saved selection table.

    Two stacked panels share the candidate axis, which lists the
    candidates in the selection's order, from the fewest Gauss-Legendre
    nodes to the most: the largest Delta chi^2 over the
    eligible stress points against the reference, and the percent change in CosmoLike
    evaluation time relative to each family's measured reference. Each
    likelihood keeps one color and marker per probe, filled for NLA and
    open for TATT, with
    small horizontal offsets so equal values stay visible. The dashed line
    is the 0.2 target; the gray band marks the selected candidate. The
    legend sits above the panels, outside the data.

    Arguments:
      directory = folder holding native_integration_selection.txt.

    Returns:
      None. Writes native_integration_candidates.png (180 dpi) and .pdf
      in directory.

    Raises:
      ValueError when the table does not have one row per candidate and
      the columns _write_selection writes, or has a non-finite entry.
    """
    import os
    import numpy as np
    import matplotlib

    from matplotlib import pyplot as plt
    from matplotlib.ticker import AutoMinorLocator, MaxNLocator

    path = os.path.join(directory, "native_integration_selection.txt")
    table = np.loadtxt(fname=path, ndmin=2)
    n_families = len(families)
    # columns: settings, max Delta chi^2 per family, time per family, the summed
    # time, the pass flag and the selected flag
    n_settings = len(keys)
    n_columns = n_settings + 2 * n_families + 3
    if n_candidates is None:
        n_candidates = len(table)
    if table.shape != (n_candidates, n_columns):
        raise ValueError(
            f"{path} has shape {table.shape}, expected "
            f"({n_candidates}, {n_columns}): rerun the native "
            "integration check")
    if not np.all(np.isfinite(table)):
        raise ValueError(f"{path} has a non-finite entry: rerun the check")
    # Draw the candidates in the order the selection goes through them,
    # from the fewest Gauss-Legendre nodes to the most (the selection's
    # own sort), not in the row order of the saved table, so the x axis
    # reads from the cheapest setting to the most expensive one.
    from .projection_suites import _native_selection_order
    order = _native_selection_order(
        candidates=[tuple(row[:n_settings]) for row in table])
    table = table[order]

    timing_header = "# reference time per evaluation [s]:"
    time_label = "time change [%]"
    accuracy_label = r"largest $\Delta\chi^2$"
    reference_note = "relative to level 7"
    exclusion_note = None
    survey_label = "Survey"
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("# ") and " native integration accuracy:" in line:
                survey_label = line[2:].split(" native integration accuracy:", 1)[0]
            if n_candidates > 9 and "against the reference (" in line:
                settings = line.split("against the reference (", 1)[1].split(")", 1)[0]
                values = tuple(map(float, settings.split(",")))
                if len(values) != n_settings:
                    raise ValueError(f"{path} has {len(values)} reference values for {n_settings} keys.")
                reference_note = (
                    f"relative to L{values[0]:g} ("
                    + ",".join(f"{value:g}" for value in values[1:]) + ")"
                )
            if line.startswith("# excluded seed "):
                seed = int(line.split(":", 1)[0].split()[-1])
                exclusion_note = f"{seed} excluded from accuracy selection"
            if line.startswith(timing_header):
                fields = line[len(timing_header):].split()
                break
        else:
            raise ValueError(f"{path} has no measured reference times.")
    if fields[::2] != list(families) or len(fields) != 2 * n_families:
        raise ValueError(f"{path} has different reference timing columns.")
    reference_seconds = np.array(fields[1::2], dtype=float)
    seconds = table[:, n_settings + n_families:n_settings + 2 * n_families]
    if not np.isfinite(reference_seconds).all() or np.any(reference_seconds <= 0):
        raise ValueError(f"{path} contains an invalid reference time.")
    if np.any(seconds <= 0):
        raise ValueError(f"{path} contains an invalid candidate time.")
    time_change = 100 * (seconds / reference_seconds - 1)

    # rc_context restores matplotlib's global settings on exit, so the
    # house style below stays local to this figure
    with matplotlib.rc_context():
        set_figure_style()

        # one color, marker and size per probe; NLA filled, TATT open
        colors = {
            "shear": "#0072B2",
            "2x2pt": "#E69F00",
            "3x2pt": "#CC79A7",
            "6x2pt": "#009E73",
            "cluster_4x2pt_N": "#0072B2",
            "cluster_6x2pt_N": "#CC79A7",
        }
        markers = {
            "shear": "o",
            "2x2pt": "s",
            "3x2pt": "D",
            "6x2pt": "P",
            "cluster_4x2pt_N": "s",
            "cluster_6x2pt_N": "D",
        }
        sizes = {
            "shear": 150,
            "2x2pt": 120,
            "3x2pt": 100,
            "6x2pt": 110,
            "cluster_4x2pt_N": 120,
            "cluster_6x2pt_N": 110,
        }
        x = np.arange(n_candidates)
        offsets = np.linspace(-0.25, 0.25, n_families)
        figure, axes = plt.subplots(
            nrows=2,
            ncols=1,
            sharex=True,
            figsize=(15, 10),
            gridspec_kw={"hspace": 0.08},
        )
        figure.subplots_adjust(top=0.78)
        figure.suptitle(
            f"{survey_label}: native integration accuracy and evaluation time",
            y=0.99,
            fontsize=20,
        )
        selected = np.flatnonzero(1 == table[:, -1])
        for ax in axes:
            for column in selected:
                ax.axvspan(
                    column - 0.45,
                    column + 0.45,
                    color="0.92",
                    linewidth=0,
                    zorder=0,
                )
        for index, family in enumerate(families):
            # family = "<probe>_<model>", for example "2x2pt_tatt"
            if family.startswith("cluster_"):
                probe, model_name = family, "nla"
            else:
                probe, model_name = family.split("_", 1)
            facecolor = colors[probe]
            if "tatt" == model_name:
                facecolor = "white"
            panels = (
                (axes[0], table[:, n_settings + index]),
                (axes[1], time_change[:, index]),
            )
            for ax, values in panels:
                ax.scatter(
                    x + offsets[index],
                    values,
                    s=sizes[probe] * min(1.0, 9.0 / n_candidates),
                    marker=markers[probe],
                    facecolors=facecolor,
                    edgecolors=colors[probe],
                    linewidths=2.0,
                    zorder=3,
                    label=families[family]["label"],
                )
        axes[0].axhline(
            tolerance,
            color="black",
            linestyle="--",
            linewidth=1.5,
            zorder=2,
        )
        axes[0].set_yscale("log")
        if exclusion_note is not None:
            axes[0].text(
                0.98, 0.96, exclusion_note,
                transform=axes[0].transAxes, ha="right", va="top", fontsize=17,
            )
        axes[1].margins(y=0.10)
        axes[1].yaxis.set_major_locator(MaxNLocator(nbins=6))
        axes[1].yaxis.set_minor_locator(AutoMinorLocator(2))
        axes[1].text(
            0.02, 0.96, reference_note,
            transform=axes[1].transAxes, ha="left", va="top", fontsize=17,
        )
        axes[0].set_ylabel(accuracy_label, fontsize=20)
        axes[1].set_ylabel(time_label, fontsize=20)
        tick_labels = []
        for row in table:
            separator = "," if n_candidates > 9 else ", "
            optical = separator.join(f"{factor:g}" for factor in row[1:4])
            if n_settings > 4:
                cmb = separator.join(f"{factor:g}" for factor in row[4:n_settings])
                tick_labels.append(f"{int(row[0])}\n{optical}\n{cmb}")
            else:
                tick_labels.append(f"{int(row[0])}\n{optical}")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(tick_labels)
        if n_settings == 8:
            setting_label = (
                "global level (top); ss, gs, gg (middle); "
                "cg, n, cc, cs multipliers (bottom)"
            )
        elif n_settings == 7:
            setting_label = "global level; ss, gs, gg; gk, ks, kk multipliers (top to bottom)"
        else:
            setting_label = "global level (top line); ss, gs, gg multipliers (bottom line)"
        axes[1].set_xlabel(
            setting_label,
            fontsize=20 if n_settings > 4 else 24,
        )
        if n_settings > 4:
            tick_size = 12
        elif n_candidates > 9:
            tick_size = 15
        else:
            tick_size = 22
        axes[1].tick_params(axis="x", labelsize=tick_size)
        for ax in axes:
            ax.tick_params(axis="y", labelsize=19)
            ax.set_xlim(-0.6, n_candidates - 0.4)
        # the legend sits above the top panel, outside every axis, so it
        # cannot cover a marker or the target line
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.82),
            ncol=3,
            frameon=False,
            fontsize=22,
        )
        figure.savefig(
            os.path.join(directory, "native_integration_candidates.png"),
            dpi=180,
            format="png",
        )
        figure.savefig(
            os.path.join(directory, "native_integration_candidates.pdf"),
            format="pdf",
        )
        plt.close(figure)


def save_shear_responses(
    u,  # project test harness
    path,  # compressed output containing evaluated response curves
    samples,  # logarithmically spaced wavenumbers, before adding test coordinates
):
    """Evaluate the frozen TATT shear model in project harness u and write an NPZ.

    The samples argument sets the number of log-spaced wavenumbers in h/Mpc.
    The grid also includes the three test wavenumbers. The file at path stores
    signed responses and cumulative absolute fractions for source bins 1 and 2.
    Power-spectrum arrays have shape (N_k, 3 multipoles), and correlation
    arrays have shape (2 signs, N_k, 2 angles). Angles are in arcminutes.
    """
    import ctypes

    from shared_test_units.freeze import configure_nmodels_threads
    from threadpoolctl import threadpool_info

    u.require_cocoa_environment()
    u.verify_frozen()
    configure_nmodels_threads(u=u)
    from .projection_suites import _interface

    ci = _interface(u)

    # Insert the marked k values into the sample itself so plot markers use measured
    # responses.
    source_pair = (0, 1)
    first, second = source_pair
    test_k = np.array([0.05, 0.2, 1.0])
    k = np.unique(np.r_[np.geomspace(0.01, 10.0, samples), test_k])
    ell = np.array([3.0, 100.0, 1000.0])
    bins = [5, 13]
    info = u.load_frozen_info("example1", tatt=True)
    with u.make_model(info) as model:
        point = u.build_point(model, "example1", tatt=True)
        u.evaluate_chi2(model, point)
        camb = model.theory["camb.transfers"].get_CAMB_transfers()[1].Params
        threads = ctypes.CDLL(ci.__file__).omp_get_max_threads()
        blas = {lib["num_threads"] for lib in threadpool_info() if lib["user_api"] == "blas"}
        print(
            f"Frozen TATT shear: CAMB boost={camb.Accuracy.AccuracyBoost}, "
            f"k_per_logint={camb.Transfer.k_per_logint}, kmax={camb.Transfer.kmax}, "
            f"N_eff={camb.N_eff}, {camb.NonLinearModel.halofit_version}; "
            f"OpenMP={threads}, BLAS={sorted(blas)}",
            flush=True,
        )
        if threads != int(os.environ["OMP_NUM_THREADS"]) or blas != {1}:
            raise RuntimeError("Unexpected thread allocation for the response calculation.")

        # Evaluate both projections in this model state. The last two array indices
        # select the same tomographic pair in each projection.
        c_ee, _ = ci.dlnC_ss_dlnk_tomo_limber(k=k, l=ell)
        r_ee, _ = ci.rf_C_ss_tomo_limber(k=k, l=ell)
        xi = ci.dlnxi_dlnk_pm_tomo_limber(k=k)
        r_xi = ci.rf_xi_tomo_limber(k=k)
        theta = np.asarray(ci.get_binning_real_space()).ravel()[bins]
        np.savez_compressed(
            file=path,
            k=k,
            ell=ell,
            test_k=test_k,
            source_pair=source_pair,
            angular_indices=bins,
            theta_arcmin=theta,
            c_ee=np.asarray(c_ee)[:, :, first, second],
            r_ee=np.asarray(r_ee)[:, :, first, second],
            xi=np.array([np.asarray(x)[:, bins, first, second] for x in xi]),
            r_xi=np.array([np.asarray(x)[:, bins, first, second] for x in r_xi]),
        )


def plot_shear_responses(path):
    """Write the PNG at path using the NPZ with the same stem.

    Each signed curve is divided by its largest absolute value on the plotted
    grid. The cumulative curves use the fractions stored in the NPZ.
    """
    import matplotlib
    import matplotlib.pyplot as plt

    with plt.rc_context():
        set_figure_style()

        with np.load(path.with_suffix(".npz"), allow_pickle=False) as saved:
            k = saved["k"]
            ell = saved["ell"]
            theta = saved["theta_arcmin"]

            # Transpose the saved arrays so each row is a curve in k. For real space,
            # keep the angular bins for each sign together.
            c_ee = saved["c_ee"].T
            r_ee = saved["r_ee"].T
            xi = saved["xi"].transpose(0, 2, 1).reshape(-1, len(k))
            r_xi = saved["r_xi"].transpose(0, 2, 1).reshape(-1, len(k))
            marked = np.flatnonzero(np.isin(k, saved["test_k"])).tolist()
            pair = saved["source_pair"] + 1

        fig, axes = plt.subplots(2, 2, figsize=(10.0, 5.6), sharex=True, sharey="row")
        fig.subplots_adjust(hspace=0.12, wspace=0.12, top=0.77)
        colors = ("#0072B2", "#E69F00", "#CC79A7", "#333333")
        styles = ("-", "--", "-.", ":")
        markers = ("o", "s", "^", "D")
        titles = (r"Angular power spectrum $C_\ell^{EE}$", r"Shear correlations $\xi_\pm$")
        harmonic_labels = [rf"$\ell={v:.0f}$" for v in ell]
        real_labels = []
        for sign in ("+", "-"):
            for angle in theta:
                real_labels.append(rf"$\xi_{{{sign}}}$, {angle:.1f}′")

        # The two columns have different numbers of curves. Normalize only the local
        # response by its own peak.
        for column, local, cumulative, labels in (
            (0, c_ee, r_ee, harmonic_labels),
            (1, xi, r_xi, real_labels),
        ):
            for i, label in enumerate(labels):
                peak = np.max(np.abs(local[i]))
                if not np.isfinite(peak) or 0.0 == peak or not np.isfinite(cumulative[i]).all():
                    raise ValueError("Cannot display a zero or nonfinite shear response.")
                color = colors[i]
                style = styles[i]
                if column:
                    color = colors[i % 2]
                    style = "-" if i < 2 else "--"
                for ax, values in zip(axes[:, column], (local[i] / peak, cumulative[i])):
                    ax.plot(
                        k,
                        values,
                        color=color,
                        linestyle=style,
                        linewidth=2.4 - 0.2 * i,
                        marker=markers[i],
                        markevery=marked,
                        markersize=4,
                        label=label,
                    )
            axes[1, column].set_xscale("log")

            # The upper and lower panels use the same curve labels, so one legend
            # serves each column.
            axes[0, column].legend(
                title=titles[column],
                loc="lower center",
                bbox_to_anchor=(0.5, 1.02),
                ncol=2 if column else 3,
                frameon=False,
            )
            axes[1, column].set_xlabel(r"Wavenumber $k$ or cutoff $k_{\max}$ [$h$ Mpc$^{-1}$]")
        axes[0, 0].set_ylabel(r"$d\ln X/d\ln k$ (unit peak)")
        axes[1, 0].set_ylabel("Cumulative absolute response")
        axes[0, 0].axhline(0, color="0.7", linewidth=0.7, zorder=0)
        axes[0, 1].axhline(0, color="0.7", linewidth=0.7, zorder=0)
        fig.suptitle(
            f"Cosmic shear · source bins {pair[0]} × {pair[1]}",
            y=0.99,
        )
        fig.savefig(path, dpi=180)
        plt.close(fig)


def shear_response_main(
    u,  # project test harness
):
    """Run the project shear-response CLI with the supplied test harness u.

    --plot evaluates the model and writes the NPZ and PNG. --redraw reads
    the adjacent NPZ and writes the PNG without building a model.
    """
    from pathlib import Path
    import argparse

    parser = argparse.ArgumentParser(description="Draw the scale-cut response diagnostics.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plot", type=Path, help="evaluate and save a PNG and its inputs")
    mode.add_argument("--redraw", type=Path, help="draw the PNG from the adjacent NPZ")
    parser.add_argument("--samples", type=int, default=497,
                        help="log-spaced wavenumbers for --plot (default: 497)")
    args = parser.parse_args()
    destination = (args.plot or args.redraw).resolve()
    if ".png" != destination.suffix.lower():
        parser.error("Choose a .png figure destination.")
    if args.samples < 3:
        parser.error("--samples must be at least 3.")
    destination.parent.mkdir(parents=True, exist_ok=True)

    # Redrawing reads the adjacent .npz file and needs no new model evaluation.
    if args.plot:
        save_shear_responses(
            u=u,
            path=destination.with_suffix(".npz"),
            samples=args.samples,
        )
    plot_shear_responses(destination)


def redraw_nonlinear_comparison(directory, *, survey_label=None, joint_probe="3×2pt"):
    """Draw both HMCode2020 distances from paired cosmic-shear and 3x2pt tables.

    Each row of panels shows one probe. Each column places the same ten
    distances against one of the varied cosmological coordinates (the
    names of NONLINEAR_COMPARISON_POINTS: omegam, ns, As_1e9).
    directory = folder containing nonlinear_example1.txt and nonlinear_example2.txt.
    Both tables must use the ten shared cosmologies in their original order.
    Returns the PNG path and writes a matching PDF in the same directory.
    """
    from .common import NONLINEAR_COMPARISON_POINTS
    from matplotlib.ticker import MaxNLocator

    # the varied coordinates are the names of the shared comparison
    # points, in their order (omegam, ns, As_1e9)
    parameters = tuple(NONLINEAR_COMPARISON_POINTS[0])
    header = (*parameters, "delta_chi2_hmcode2020", "delta_chi2_hmcode2020_feedback")
    # table columns: the coordinates first, then the two distances
    coordinates_end = len(parameters)
    coordinates = []
    for point in NONLINEAR_COMPARISON_POINTS:
        coordinates.append([point[name] for name in parameters])
    expected = np.array(coordinates)
    tables = []
    for example in ("example1", "example2"):
        path = directory / f"nonlinear_{example}.txt"
        with path.open() as stream:
            names = ()
            for line in stream:
                if not line.startswith("#"):
                    break
                names = tuple(line.removeprefix("#").split())
        if tuple(names) != header:
            raise ValueError(f"{path}: expected the coordinates and both distance columns.")
        table = np.loadtxt(path, ndmin=2)
        if table.shape != (len(expected), len(header)) or not np.all(np.isfinite(table)):
            raise ValueError(
                f"{path}: expected {len(expected)} finite rows and "
                f"{len(header)} columns.",
            )
        if (not np.array_equal(table[:, :coordinates_end], expected)
                or np.any(table[:, coordinates_end:] < 0)):
            raise ValueError(f"{path}: check the fixed coordinates and nonnegative scores.")
        tables.append(table)

    with matplotlib.rc_context():
        set_figure_style()
        figure, axes = plt.subplots(
            nrows=2,
            ncols=len(parameters),
            figsize=(13, 7),
            sharex="col",
            sharey=True,
        )
        figure.subplots_adjust(
            left=.105,
            right=.91,
            bottom=.14,
            top=.82 if survey_label else .85,
            hspace=.12,
            wspace=.06,
        )
        variants = (
            ("Gravity-only HMCode2020", "#0072B2", "o", 90, "#0072B2", 1.4),
            ("HMCode2020 with feedback", "#E69F00", "s", 120, "none", 2.4),
        )
        # axis label of each coordinate; a name without a label here is
        # written as it is
        axis_labels = {
            "omegam": r"$\Omega_m$",
            "ns": r"$n_s$",
            "As_1e9": r"$10^9 A_s$",
        }
        labels = []
        for name in parameters:
            labels.append(axis_labels.get(name, name))
        for row, (probe, table) in enumerate(zip(("Cosmic shear", joint_probe), tables)):
            axes[row, -1].set_ylabel(
                ylabel=probe,
                fontsize=22,
                rotation=270,
                labelpad=28,
            )
            axes[row, -1].yaxis.set_label_position("right")
            for col, coordinate in enumerate(labels):
                axis = axes[row, col]
                for offset, variant in enumerate(variants):
                    (
                        label,
                        color,
                        marker,
                        size,
                        face,
                        edge,
                    ) = variant
                    axis.scatter(
                        x=table[:, col],
                        y=table[:, coordinates_end + offset],
                        marker=marker,
                        s=size,
                        facecolors=face,
                        edgecolors=color,
                        linewidths=edge,
                        label=label,
                    )
                axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
                axis.tick_params(axis="both", labelsize=19)
                axis.margins(x=.10, y=.10)
                if 1 == row:
                    axis.set_xlabel(coordinate, fontsize=24)
        # A shared logarithmic axis makes several decades readable when both
        # prescriptions give strictly positive distances. Zero remains visible
        # on the linear scale used otherwise.
        distances = np.concatenate([table[:, coordinates_end:] for table in tables])
        if 0 < distances.min() and 100 <= distances.max() / distances.min():
            axes[0, 0].set_yscale("log")
        else:
            axes[0, 0].set_ylim(bottom=0)
        figure.supylabel(
            r"$\Delta\chi^2$ relative to EE2",
            x=.015,
            fontsize=24,
        )
        if survey_label:
            figure.suptitle(
                f"{survey_label}: HMCode2020 versus EuclidEmulator2",
                fontsize=19,
                y=.99,
            )
        handles, names = axes[0, 0].get_legend_handles_labels()
        legend = figure.legend(
            handles=handles,
            labels=names,
            loc="upper center",
            bbox_to_anchor=(.5, .93) if survey_label else None,
            frameon=False,
            ncol=2,
            fontsize=20,
        )
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        if any(legend.get_window_extent(renderer).overlaps(ax.bbox) for ax in axes.flat):
            raise RuntimeError("The legend overlaps a panel in the nonlinear comparison.")
        prefix = directory / "hmcode2020_vs_ee2"
        figure.savefig(prefix.with_suffix(".pdf"))
        figure.savefig(prefix.with_suffix(".png"), dpi=180)
        plt.close(figure)
    return prefix.with_suffix(".png")


def plot_fourier_scale_cuts(directory):
    """Redraw the largest retained band center versus the matter-power cut.

    directory = folder containing fourier_{ss,gs_limber,gs_fkem}.npz.
    Each lmax[pair, cut] is zero or one of the survey's band centers. The
    shaded envelope spans redshift pairs; its center line gives the median.
    The high-k endpoint checks that all bands survive and stays in the NPZ.
    Returns the PNG path and writes a PDF alongside it without running models.
    """
    import json
    from pathlib import Path

    directory = Path(directory)
    panels = (
        ("ss", "Cosmic shear (Limber)"),
        ("gs_limber", "Galaxy–galaxy lensing (Limber)"),
        ("gs_fkem", "Galaxy–galaxy lensing (FKEM)"),
    )
    grids = []
    for tag, title in panels:
        path = directory / f"fourier_{tag}.npz"
        with np.load(path, allow_pickle=False) as saved:
            grid = saved["kmax"].ravel()
            ell = saved["ell"].ravel()
            pairs = saved["pairs"]
            largest = saved["lmax"]
            controls = json.loads(saved["settings_json"].item())
            # Galaxy-galaxy lensing deliberately differs in this single option.
            limber = controls.pop("adopt_limber_gs")
            if (("gs_limber" == tag and 1 != limber)
                    or ("gs_fkem" == tag and 0 != limber)):
                raise ValueError(f"{path}: the stored galaxy-lensing engine is incorrect.")
            identity = (
                controls,
                saved["native_nonlimber_zmax"].item(),
                tuple(saved["native_tolerances_gg_gs"].ravel()),
                saved["frozen_sha256"].item(),
                saved["survey_mask_sha256"].item(),
                saved["likelihood"].item(),
                saved["alpha"].item(),
            )
            if saved["probe"].item().replace(" ", "_").lower() != tag:
                raise ValueError(f"{path}: the saved probe does not match the filename.")
        if 3 > grid.size or np.any(grid <= 0) or not np.all(np.diff(grid) > 0):
            raise ValueError(f"{path}: expected increasing positive cuts and an endpoint.")
        if largest.shape != (len(pairs), grid.size) or not np.all(np.isfinite(largest)):
            raise ValueError(f"{path}: expected a finite lmax for each pair and cut.")
        if not grids:
            reference = identity
            k = grid
            bands = ell
        elif (identity != reference or not np.array_equal(k, grid)
              or not np.array_equal(bands, ell)):
            raise ValueError(f"{path}: use three archives from the same survey and run.")
        grids.append(largest)

    with matplotlib.rc_context():
        set_figure_style()
        fig, axes = plt.subplots(
            nrows=1,
            ncols=3,
            figsize=(13, 3.8),
            sharex=True,
            sharey=True,
        )
        fig.subplots_adjust(
            left=.09,
            right=.98,
            bottom=.24,
            top=.74,
            wspace=.12,
        )
        # The last cut is an isolated closure test (50 h/Mpc). Joining it
        # to the physically sampled range would imply unmeasured transitions.
        x = k[:-1]
        for axis, (_, title), largest in zip(axes, panels, grids):
            displayed = largest[:, :-1]
            axis.fill_between(
                x=x,
                y1=displayed.min(axis=0),
                y2=displayed.max(axis=0),
                step="post",
                color="0.83",
                label="Range across redshift pairs",
            )
            axis.step(
                x,
                np.median(displayed, axis=0),
                where="post",
                marker="o",
                markersize=4,
                color="#0072B2",
                linewidth=2.1,
                label="Median across pairs",
            )
            axis.set_title(title, fontsize=17)
            axis.set_xscale("log")
            axis.set_xticks(
                [.05, .1, .3, 1.],
                labels=["0.05", "0.1", "0.3", "1"],
            )
            axis.set_xlim(x[0], x[-1])
            axis.tick_params(axis="both", labelsize=15)
        # All panels share this axis. Include the largest displayed band
        # across all projections; the separate high-k check is not plotted.
        largest_band = max(values[:, :-1].max() for values in grids)
        axes[0].set_ylim(bottom=0, top=max(1.0, 1.05 * largest_band))
        axes[0].set_ylabel(r"Largest retained $\ell$", fontsize=18)
        fig.supxlabel(r"$k_{\max}$ at $z=0$ [$h$/Mpc]", fontsize=18)
        handles, labels = axes[0].get_legend_handles_labels()
        legend = fig.legend(
            handles=handles,
            labels=labels,
            loc="upper center",
            ncol=2,
            frameon=False,
            fontsize=15,
        )
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bounds = legend.get_window_extent(renderer)
        if any(bounds.overlaps(axis.title.get_window_extent(renderer)) for axis in axes):
            raise RuntimeError("The Fourier scale-cut legend overlaps a panel title.")
        prefix = directory / "fourier_scale_cuts"
        fig.savefig(prefix.with_suffix(".pdf"))
        fig.savefig(prefix.with_suffix(".png"), dpi=180)
        plt.close(fig)
    return prefix.with_suffix(".png")


# Plot the two compiled n(z) reconstructions and their bin-probability changes.
#
# One two-panel figure uses saved reader samples and integrated bin areas.
# No new spline fit or cosmology calculation is performed here.

@close_created_figures
def plot_nz_reconstruction(report_file, arrays_file, output_directory):
    """Save one two-panel figure as nz_reconstruction.png.

    Arguments:
      report_file: JSON measurement record from the project's comparison.
      arrays_file: NPZ probability audit, including dense compiled-reader
        samples around the illustrated interior histogram transition.
      output_directory: folder receiving the PNG.

    The left panel overlays both curves on the same input histogram. The
    right panel compares probability redistribution for every source/lens
    distribution. Total-area errors are tabulated in the project README.
    """
    report = json.loads(Path(report_file).read_text())
    output = Path(output_directory)
    originals = []
    akimas = {}
    for row in report["probability_audit"]["rows"]:
        identity = (row["sample"], row["tomographic_bin"])
        if row["arm"] == "original":
            originals.append(row)
        else:
            akimas[identity] = row

    # Illustrate the distribution with the largest original redistribution;
    # within it, show the largest interior density jump, not an outer cutoff.
    if not originals:
        raise ValueError(
            f"{report_file}: probability audit has no original rows; "
            "expected at least one. Regenerate the comparison record."
        )
    selected = originals[0]
    for row in originals[1:]:
        if row["bin_redistribution_pct"] > selected["bin_redistribution_pct"]:
            selected = row
    for row in originals:
        identity = (row["sample"], row["tomographic_bin"])
        if identity not in akimas:
            raise ValueError(
                f"{report_file}: no Akima audit row for {identity}; expected "
                "one for every original row. Regenerate the comparison."
            )
    sample = selected["sample"]
    tomo = selected["tomographic_bin"] - 1
    colours = ("#bd5124", "#168568")
    names = ("Original midpoint cubic", "Fixed 3× histogram + Akima")
    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(13, 4.8))
    with np.load(file=arrays_file) as data:
        edges = data[sample + "_original_edges"]
        targets = data[sample + "_original_target"]
        if targets.ndim != 2 or tomo < 0 or tomo >= targets.shape[0]:
            raise ValueError(
                f"{arrays_file}: {sample} requested bin {tomo + 1} from "
                f"target shape {targets.shape}; expected a 2D array with "
                "that bin. Regenerate the probability audit."
            )
        probabilities = targets[tomo]
        if probabilities.size < 2 or edges.size != probabilities.size + 1:
            raise ValueError(
                f"{arrays_file}: {sample} bin {tomo + 1} has "
                f"{probabilities.size} probabilities and {edges.size} edges; "
                "expected at least two cells and one more edge than cells. "
                "Regenerate the probability audit."
            )
        if not np.isfinite(probabilities).all() or np.any(probabilities < 0):
            raise ValueError(
                f"{arrays_file}: {sample} bin {tomo + 1} has invalid cell "
                "probabilities; expected finite nonnegative masses. "
                "Regenerate the probability audit."
            )
        if not np.isfinite(edges).all() or not np.all(np.diff(edges) > 0):
            raise ValueError(
                f"{arrays_file}: {sample} bin {tomo + 1} has invalid edges; "
                "expected finite, increasing edges. Regenerate the audit."
            )
        heights = probabilities / np.diff(edges)
        centres = .5 * (edges[:-1] + edges[1:])
        cell = int(np.argmax(np.abs(np.diff(heights)))) + 1
        left = max(0, cell - 2)
        right = min(probabilities.size, cell + 3)
        ax = axes[0]
        ax.stairs(values=heights, edges=edges, fill=True, color="0.6", alpha=.25,
                  label="Normalized input histogram")
        ax.stairs(values=heights, edges=edges, color="0.45", linewidth=.8)
        zoom_values = [heights[left:right]]
        for column, arm in enumerate(("original", "akima")):
            prefix = sample + "_" + arm
            z = data[prefix + "_zoom_z"]
            density = data[prefix + "_zoom_density"]
            ax.plot(z, density, color=colours[column], linewidth=2, label=names[column])
            zoom_values.append(density)
        ax.scatter(centres[left:right], heights[left:right], s=32,
                   facecolor="none", edgecolor="black", zorder=4)
        values = np.concatenate(zoom_values)
        lower = np.min(values)
        upper = np.max(values)
        margin = .08 * max(upper - lower, .01 * np.max(heights))
        ax.set_ylim(lower - margin, upper + margin)
        ax.set_xlim(edges[left], edges[right])
        ax.set_xlabel("Redshift z")
        ax.set_ylabel("Density n(z)")
        ax.set_title(f"Same histogram · {sample} bin {tomo + 1}")
        ax.legend(fontsize=9)
        ax.grid(alpha=.15)

    labels = []
    original_values = []
    akima_values = []
    for row in originals:
        identity = (row["sample"], row["tomographic_bin"])
        labels.append(row["sample"][0].upper() + str(row["tomographic_bin"]))
        original_values.append(row["bin_redistribution_pct"])
        akima_values.append(akimas[identity]["bin_redistribution_pct"])
    x = np.arange(len(labels))
    axes[1].bar(x - .19, original_values, width=.38, color=colours[0], label=names[0])
    axes[1].bar(x + .19, akima_values, width=.38, color=colours[1], label=names[1])
    axes[1].set_title("Probability redistributed among original cells")
    axes[1].set_ylabel("% of total probability")
    axes[1].set_xticks(x, labels, rotation=60, fontsize=8)
    axes[1].set_xlabel("Tomographic distribution: S = source, L = lens")
    axes[1].legend(fontsize=9)
    axes[1].grid(axis="y", alpha=.15)
    fig.suptitle(report["project"] + " · two interpretations of n(z)", fontsize=15)
    fig.text(.5, .025, "Compiled readers; zero shift, unit stretch. Hollow circles: original centres.\n"
             "Redistribution = 50 Σ|q/Σq − p|; p: input masses, q: reconstructed cell areas.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .09, 1, .93))
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "nz_reconstruction.png", dpi=180)
    plt.close(fig)


# Plot one survey's saved accuracy scores and joint parameter points.
#
# The prediction distance is the covariance-weighted squared difference
# between an ordinary or refined prediction and a stable reference, denoted
# Delta chi-squared. A Fisher contour is the local Gaussian approximation to
# the joint parameter region near a fiducial point. Each row shows one
# accuracy setting against matter density, the full parameter plane, and a
# zoom around the saved Fisher contours. The file is rerunnable from a probe's
# points.json and results.json alone, without a likelihood or model call.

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
    from .survey_points_and_blocks import include_post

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

    # The score arrays follow the saved point order. Joining the two lists preserves
    # the focused rows first.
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

    # The Fisher matrix includes nuisance parameters. Find the two plotted coordinates
    # by name in that larger space.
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

    # np.ix_ selects every row-column combination. Paired indexing alone would drop
    # the cross-covariance.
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

    # A stage name such as MCMC identifies a selected setting. Use the saved key to
    # retrieve the actual distances.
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

    # The caption distinguishes a proposal used for drawing points from a forecast of
    # this likelihood.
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
    configure_plotting()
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

    # The logarithmic axis needs a positive floor for exact matches. Leave the saved
    # scores unchanged.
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

    # A row of panels follows one setting. Reuse the point order in the distance plot
    # and both parameter planes.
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

        # Give all settings the same distance range so tightening the settings cannot
        # rescale away an outlier.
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

        # The zoom must contain both the three-sigma range and every focused point.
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

    # All panels use one colour normalization, so the same colour represents the same
    # error at every setting.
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
        title += " (approximate Fisher proposal)"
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
