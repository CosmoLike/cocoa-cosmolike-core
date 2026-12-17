"""Response-function plots shared by the EXAMPLE_EVALUATE notebooks.

Curves of a data vector's response to the matter power spectrum as a
function of wavenumber k. For one data-vector entry X (one multipole
ell or one angular bin theta of one bin pair), the Limber integral
can be rewritten as X = int I_X(k) dln k, so each logarithmic
wavenumber interval contributes I_X(k) dln k. Two kinds of curve
share this figure:

- the local response r(k) = I_X(k)/X, written d ln DV / d ln k on
  the notebooks' axis labels: the fractional contribution of the
  matter power at wavenumber k to that entry, per unit ln k. X is
  the full, uncut observable, computed once - the denominator does
  not move with any cut - and r is a contribution density of the
  data vector, not the spectral slope d ln P / d ln k of the power
  spectrum.
- the cumulative response RF(k_max) = S(k_max)/S(k_hi), with
  S(K) = int_{k<K} |I_X| dln k and [k_lo, k_hi] the finite range
  the responses are tabulated on (arXiv:2011.06469, eq. 17; the
  common factor X cancels in the ratio). RF is the fraction of the
  entry's total absolute logarithmic response contributed by
  k < k_max: it rises monotonically from 0 at k_lo to 1 at k_hi.
  A row whose response is identically zero has no such fraction;
  the harmonic workers return 0 for it instead of dividing zero by
  zero.

The notebooks compute both arrays with their own interface-bound
functions and hand the finished arrays here: this module takes no
derivative and no integral. Pure matplotlib and numpy: nothing here
touches CAMB or the compiled cosmolike interface, so every project
shares this function unchanged.
"""

import numpy as np
from matplotlib import pyplot as plt
import matplotlib.ticker as mticker

# One dash pattern per tomographic bin. A matplotlib line style is
# either the string "-" (solid) or a tuple (offset, (on, off, on,
# off, ...)) giving the dash pattern in units of the line width
# (matplotlib's default lines.scale_dashes multiplies it by the
# width): (0, (6, 2)) draws 6 widths of ink, then a 2-width gap,
# and repeats.
_LINESTYLES = [
    "-",                  # solid
    (0, (6, 2)),          # long dash
    (0, (1, 1)),          # dotted
    (0, (
        3,
        1,
        1,
        1,
    )),    # dense dash-dot
    (0, (10, 3)),         # very long dash
    (0, (
        5,
        1,
        1,
        1,
        1,
        1,
    )),             # dash-dot-dot
    (0, (
        6,
        2,
        1,
        2,
        1,
        2,
        1,
        2,
    )),       # dash-dot-dot-dot
    (0, (
        6,
        2,
        1,
        2,
        1,
        2,
        1,
        2,
        1,
        2,
    )),  # dash-dot-dot-dot-dot
]


def _luminance(rgb):
    """Return the perceived brightness of an RGB color, between 0 and 1.

    Uses the ITU-R BT.709 weights; green dominates because the eye
    is most sensitive to it. plot_response_function draws brighter,
    harder-to-see colors with thicker lines, and this is its
    brightness measure.

    Arguments:
      rgb = color as (r, g, b) or (r, g, b, a), each channel in [0, 1]; an
            alpha channel is ignored.

    Returns:
      the weighted channel sum, a float in [0, 1].
    """
    (
        r,
        g,
        b,
    ) = rgb[:3]
    return 0.2126*r + 0.7152*g + 0.0722*b


def _style_factor(ls):
    """Return the width factor compensating a dashed style's ink loss.

    A pattern with short "on" segments puts less ink on the page
    than a solid line of the same width and looks thinner than it
    is; the factor grows as the mean "on" segment shrinks.

    Arguments:
      ls = a _LINESTYLES entry: the string "-" (solid) or an (offset, dash
           pattern) tuple.

    Returns:
      a float in [1, 2]: 1 for solid, up to 2 for the shortest
      dashes, so no style gets thinner than solid or more than
      twice as thick.
    """
    if isinstance(ls, str):
        return 1.0  # solid line: no extra thickness
    _, dashes = ls
    on_lengths = dashes[0::2]   # only the "on" (ink) segments
    mean_on = sum(on_lengths) / len(on_lengths)
    # 6 is the "on" length of the long dash (0, (6, 2)): a mean "on"
    # segment of 6 widths or more counts as solid (factor 1), and one
    # of 3 or less doubles the width
    return float(np.clip(
        6.0 / mean_on,
        1.0,
        2.0,
    ))


def plot_response_function(
    k,  # wavenumbers in h/Mpc (the x axis)
    resp,  # 4D response array
    labels,  # one LaTeX legend label per plotted slice
    ylabel,  # y-axis label (LaTeX string)
    idx = None,  # position of each label's slice on the array's second axis
    normalize = True,  # normalization applied to the plotted response
    ncolors = None,  # how many colors the colormap is split into
    ntomo = 8,  # number of tomographic bins
    xtickformat = "2g",  # "2g" for two-significant-digit x tick labels
    cmap = 'berlin',  # matplotlib colormap name
    figsize = (20, 4),  # figure size in inches (width, height)
    fontsize = 16,  # one size for every text element
    show = 1,  # a true value calls plt.show() at the end
    yaxislabelsize = None,  # vertical-axis label size
    xaxislabelsize = None,  # horizontal-axis label size
    yaxisticklabelsize = None,  # vertical-axis tick label size
    xaxisticklabelsize = None,  # horizontal-axis tick label size
    legendfontsize = None,  # legend text size
):
    """Plot the response of a data vector to the matter power spectrum vs k.

    One curve per (label, tomographic bin) pair, all in one panel.
    The label picks a slice of the response array (a multipole ell,
    or an angular bin theta) and sets the color; the diagonal
    tomographic bin (i, i) sets the dash pattern. The same figure
    serves the local response r(k) (axis label d ln DV / d ln k;
    normalize=True divides each nonzero curve by its largest magnitude) and the
    cumulative response RF(k_max) (normalize=False plots the array
    as given); the module docstring defines both quantities, which
    the caller computes.

    Arguments:
      k           = wavenumbers in h/Mpc (the x axis).
      resp        = 4D response array (n_k, n_slice, n_bin, n_bin), as the
                    notebook response functions return it; only the diagonal
                    bins (i, i) are plotted. A 3D array (n_k, n_slice,
                    n_bin) plots bin i directly: the single-bin-index probes
                    (CMB lensing x shear) have no tomographic pair to take a
                    diagonal of.
      idx         = position of each label's slice on the array's second
                    axis, or None when label j is slice j.
      ntomo       = maximum number of tomographic bins drawn: the first
                    min(ntomo, n_bin); bin (i, i) takes dash pattern i, and
                    the 8 patterns repeat beyond 8 bins.

      ylabel      = y-axis label (LaTeX string).
      normalize   = divide each curve by its largest absolute value: a display-only
                    shape comparison. Peak normalization removes the
                    amplitude differences between bins and slices (the drawn
                    heights no longer compare physical contributions), takes
                    no absolute value, integrates nothing, and assumes each
                    curve's sign is preserved. An all-zero curve stays zero. It is
                    not a unit-area or probability normalization.
      xtickformat = "2g" for two-significant-digit x tick labels (0.01, 0.1,
                    1, 10), or "scalar" for matplotlib's plain number
                    formatter.

      labels      = one LaTeX legend label per plotted slice.
      ncolors     = how many colors the colormap is split into, or None for
                    one per label. Passing more than len(labels) reproduces
                    figures whose color list was built for a longer slice
                    axis.
      cmap        = matplotlib colormap name; label j takes color j of
                    ncolors evenly spaced samples of it.

      figsize     = figure size in inches (width, height).
      fontsize    = one size for every text element; the family knobs below
                    override it one by one.
      show        = a true value calls plt.show() at the end; None
                    returns the figure and axis.
      yaxislabelsize, xaxislabelsize, yaxisticklabelsize,
      xaxisticklabelsize, legendfontsize = the same size names every plotter
          of plot_datavectors takes; None falls back to fontsize
          (default: None).

    Returns:
      (fig, ax) when show is None; otherwise None after drawing.
    """
    k = np.asarray(k, dtype=float)
    resp = np.asarray(resp, dtype=float)
    if (1 != k.ndim or 0 == len(k) or not np.all(np.isfinite(k))
            or np.any(0 >= k) or np.any(0 >= np.diff(k))):
        print("Bad Input (k: use positive, finite, increasing wavenumbers)")
        return 0
    if (resp.ndim not in (3, 4) or resp.shape[0] != len(k)
            or 0 in resp.shape or not np.all(np.isfinite(resp))
            or (4 == resp.ndim and resp.shape[2] != resp.shape[3])):
        print(f"Bad Input (resp: shape {resp.shape}; match k and bin axes)")
        return 0
    if (0 == len(labels) or 1 > ntomo or xtickformat not in ("2g", "scalar")
            or (idx is not None and len(idx) != len(labels))):
        print("Bad Input (labels, ntomo, idx or xtickformat: check plot options)")
        return 0
    selections = list(range(len(labels))) if idx is None else list(idx)
    if any(not isinstance(sel, (int, np.integer)) or 0 > sel
           or sel >= resp.shape[1] for sel in selections):
        print(f"Bad Input (idx: slices must lie in 0..{resp.shape[1]-1})")
        return 0
    if ncolors is not None and ncolors < len(labels):
        print(f"Bad Input (ncolors: {ncolors}; need at least {len(labels)})")
        return 0
    # the family size knobs override the shared fontsize one by
    # one; a None keeps the shared value, so fontsize alone still
    # sizes everything at once
    if yaxislabelsize is None:
        yaxislabelsize = fontsize
    if xaxislabelsize is None:
        xaxislabelsize = fontsize
    if yaxisticklabelsize is None:
        yaxisticklabelsize = fontsize
    if xaxisticklabelsize is None:
        xaxisticklabelsize = fontsize
    if legendfontsize is None:
        legendfontsize = fontsize
    if ncolors is None:
        ncolors = len(labels)
    # a colormap called on numbers in [0, 1] returns one RGBA row per
    # number: ncolors evenly spaced colors, label j taking row j
    colors = plt.get_cmap(cmap)(np.linspace(
        0,
        1,
        ncolors,
    ))
    # never plot more bins than the array holds: the default ntomo is a
    # ceiling, and each project's bin count comes from the array itself
    ntomo = min(ntomo, resp.shape[2])
    fig, ax = plt.subplots(figsize=figsize)
    for i in range(0, ntomo):
        ls = _LINESTYLES[i % len(_LINESTYLES)]
        for j in range(0, len(labels)):
            c = colors[j]
            sel = selections[j]
            # 4D: tomographic-pair probes, diagonal (i, i);
            # 3D: single-bin-index probes, bin i directly
            y = resp[:, sel, i, i] if 4 == resp.ndim else resp[:, sel, i]
            if normalize:
                # display shape normalization only (peak 1): see the
                # normalize argument for what this does not preserve
                peak = np.max(np.abs(y))
                if peak > 0:
                    y = y / peak
            # width in points: 0.9 for a black line, growing with the
            # color's brightness and the dash factor up to
            # 0.9 + 1.2*1*2 = 3.3 for the brightest short-dash line
            lw = 0.9 + 1.2*_luminance(c)*_style_factor(ls)
            if 0 == i:
                # label only the first dash pattern, so the legend
                # shows one entry per slice instead of ntomo copies
                plt.plot(
                    k,
                    y,
                    color=c,
                    label=labels[j],
                    ls=ls,
                    linewidth=lw,
                )
            else:
                plt.plot(
                    k,
                    y,
                    color=c,
                    ls=ls,
                    linewidth=lw,
                )
    plt.xlabel("k [h/Mpc]", fontsize=xaxislabelsize)
    ax.set_xscale("log")
    if "scalar" == xtickformat:
        ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
    elif "2g" == xtickformat:
        # FuncFormatter calls the lambda with (tick value, tick
        # position); the format spec .2g prints the value with at
        # most two significant digits, and the position is unused
        ax.xaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _: f"{x:.2g}"))
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.tick_params(
        axis="x",
        which="major",
        labelsize=xaxisticklabelsize,
    )
    ax.tick_params(
        axis="y",
        which="major",
        labelsize=yaxisticklabelsize,
    )
    plt.xlim(k[0], k[-1])
    plt.ylabel(ylabel, fontsize=yaxislabelsize)
    plt.legend(fontsize=legendfontsize, frameon=False)
    if show:
        plt.show()
    if show is None:
        return fig, ax
