"""Diagnostic plots for scale cuts, physical responses and OpenMP timings.

How to read this module
-----------------------
The three public functions are independent; each one follows the comment
block that defines its quantities. Start with plot_scale_cuts, then read
plot_response_function, then plot_thread_scaling with _timing_arrays,
which checks the records first. Skip the legend-placement helpers
(_line_points, _legend_clear, _grown_limits) and the line-width helpers
(_luminance, _style_factor) on a first reading.

Three terms recur. A scale cut removes the small scales of a data vector
that the model cannot be trusted to predict. A response tells how much
the matter power at each wavenumber k contributes to one data-vector
entry. A speedup is the one-thread time divided by the time at n threads.

The figures:

- plot_scale_cuts: a per-bin scale cut (l_max of the Fourier band
  powers, theta_min in real space) against k_max at z = 0, one curve
  per bin, from the cuts the compiled interface computed;
- plot_response_function: a data vector's response to the matter power
  spectrum against k, local or cumulative, from arrays the notebook
  computed;
- plot_thread_scaling: elapsed times and speedups from supplied OpenMP
  timing records.

Nothing here takes a derivative, an integral or a timing, and nothing
touches CAMB or a compiled interface, so every project shares the module
unchanged. No function changes rcParams: fonts and styles belong to the
caller. The package imports plot_scale_cuts and plot_response_function
(cnu.plot_scale_cuts); import plot_thread_scaling from this module.
"""

import itertools
from numbers import Integral, Real

import numpy as np
from matplotlib import pyplot as plt
import matplotlib.ticker as mticker


# Per-bin scale cuts against k_max, for the EXAMPLE_EVALUATE notebooks.
#
# A scale cut removes the small scales a model cannot be trusted to
# predict. The UV-fraction cut of arXiv:2603.13031 turns one wavenumber
# k_max into a cut for every tomographic bin. Each spectrum is split
# into the part sourced by modes k <= k_max/D(z) (the infrared, or IR,
# part) and the rest (the ultraviolet, or UV, part), with D(z) the
# linear growth factor, D(0) = 1.
#
# A data point is kept while its UV fraction stays below a threshold
# alpha. k_max is therefore the z = 0 value of a cut that moves to
# larger k at higher redshift, and the x-axis label of plot_scale_cuts
# says so.
#
# The compiled interfaces compute the cuts (gg_scale_cuts_tomo for the
# Fourier C_gg band powers returns l_max per lens bin and per k_max).
# plot_scale_cuts only draws them: one curve per bin of the per-bin cut
# (l_max in Fourier space, theta_min in real space) against k_max.
#
# Conventions shared with the plot_datavectors family:
#
# - show = None returns (fig, axes); show = 1 draws the figure.
# - Malformed input prints one message that names the problem and
#   returns 0 before any figure is created.
# - Bin arguments count from 0, as the arrays do; the bin labels of the
#   legend count from 1.
# - The functions never change rcParams: fonts and usetex belong to the
#   notebook.
#
# Figure style: every bin is encoded by three cues at once, so the eye
# separates the curves even in grayscale: a color of the Okabe-Ito
# palette (colorblind safe, with no red next to green), a line width
# and a marker.
#
# The legend has no frame and is kept off the data by a check in display
# coordinates: every drawn line is sampled densely, and a legend position
# is accepted only when no sample falls inside the legend box.


# Okabe-Ito colors in the order of use. Yellow (#F0E442) is left out:
# it reads only as a thick line or a fill, and the curves of this plot
# take thin widths too. Bluish green (#009E73) is left out because the
# list holds vermillion, and the two must never sit side by side.
_BIN_COLORS = [
    "#0072B2",
    "#E69F00",
    "#CC79A7",
    "#56B4E9",
    "#D55E00",
    "black",
]

# Line widths in points, widest first; four steps stay distinguishable
# at notebook size, and their cycle (length 4) is coprime with the color
# cycle (length 6), so the (color, width) pair of a bin repeats only
# after 12 bins.
_BIN_LINEWIDTHS = [
    2.4,
    1.8,
    1.3,
    0.9,
]

# One marker per bin up to 12 bins: filled shapes that differ in
# outline, so a bin is identified even where two curves share a color.
_BIN_MARKERS = [
    "o",
    "s",
    "D",
    "^",
    "v",
    "<",
    ">",
    "p",
    "h",
    "P",
    "X",
    "*",
]

# Legend corners tried, in this order, before the y headroom grows.
_LEGEND_CORNERS = [
    "upper left",
    "lower right",
    "upper right",
    "lower left",
]

# Headroom steps for the legend, as fractions of the data's y span
# (measured in log10 for a log axis): 0 keeps the data range. The search
# stops at the first step whose legend clears the data; it ends at 20%,
# because more headroom leaves a band of white space, and a legend above
# the axes reads better than that.
_HEADROOM_STEPS = [
    0.0,
    0.1,
    0.2,
]

# Most legend columns of a legend above the axes: five entries per row
# keep the row within the width of a notebook figure.
_ABOVE_MAX_COLUMNS = 5


def _line_points(ax):
    """Returns display-coordinate samples along every drawn line of ax.

    Each line's vertices are converted to display coordinates (pixels)
    and every segment between two finite vertices is sampled at 60
    points. Sampling in display space is what makes the check exact on
    a log axis: a segment drawn straight on screen is straight there.
    Only samples inside the axes box are returned, since a line is
    clipped at the axes edges.

    Arguments:
      ax = the matplotlib axes whose lines (ax.get_lines(), the curves
           and the reference lines) are sampled.

    Returns:
      2D float array (n_points, 2) of (x, y) pixel positions.
    """
    box = ax.get_window_extent()
    # t holds 60 fractions from 0 to 1 as a column, so t*(b - a) is the
    # (60, 2) array of points between vertices a and b
    t = np.linspace(
        0.0,
        1.0,
        60,
    )[:, None]
    pieces = [np.zeros((0, 2))]
    for line in ax.get_lines():
        xdata = np.asarray(line.get_xdata(), dtype=float)
        ydata = np.asarray(line.get_ydata(), dtype=float)
        vertices = np.column_stack([xdata, ydata])
        display_xy = line.get_transform().transform(vertices)
        finite = np.all(np.isfinite(display_xy), axis=1)
        pieces.append(display_xy[finite])
        for i in range(len(display_xy) - 1):
            if finite[i] and finite[i + 1]:
                segment = display_xy[i] + t*(display_xy[i + 1] - display_xy[i])
                pieces.append(segment)
    points = np.vstack(pieces)
    inside = ((points[:, 0] >= box.x0) & (points[:, 0] <= box.x1)
              & (points[:, 1] >= box.y0) & (points[:, 1] <= box.y1))
    return points[inside]


def _legend_clear(
    fig,  # the figure (drawn once here, so the legend has its size)
    ax,  # the axes whose lines are checked
    legend,  # the matplotlib Legend to test
):
    """Tells whether a legend box holds no sample of a drawn line.

    The legend box is padded by 3% in width and 8% in height, so a
    curve that only grazes the box edge also counts as touching.

    Arguments:
      fig    = the figure (drawn once here, so the legend has its size).
      ax     = the axes whose lines are checked.
      legend = the matplotlib Legend to test.

    Returns:
      True when no line sample falls inside the padded legend box.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    box = legend.get_window_extent(renderer).expanded(1.03, 1.08)
    points = _line_points(ax)
    hit = ((points[:, 0] > box.x0) & (points[:, 0] < box.x1)
           & (points[:, 1] > box.y0) & (points[:, 1] < box.y1))
    return not np.any(hit)


def _grown_limits(
    low,  # lower limit of the displayed range
    high,  # upper limit of the displayed range
    fraction,  # the widening as a fraction of the span
    side,  # "top" widens above high, "bottom" below low
    log,  # True measures the span in log10 (a log axis)
):
    """Returns axis limits widened on one side by a fraction of the span.

    Arguments:
      low, high = the current limits (positive for a log axis).
      fraction  = the widening as a fraction of the span (0 = none).
      side      = "top" widens above high, "bottom" below low.
      log       = True measures the span in log10 (a log axis).

    Returns:
      (low, high) after the widening.
    """
    if log:
        span = np.log10(high) - np.log10(low)
        if "top" == side:
            return (low, high*10.0**(fraction*span))
        return (low/10.0**(fraction*span), high)
    span = high - low
    if "top" == side:
        return (low, high + fraction*span)
    return (low - fraction*span, high)


def plot_scale_cuts(
    kmax,  # maximum wavenumber defining the plotted scale cut
    cut,  # 2D array (n_bins, n_k) of the per-bin cuts
    ylabel,  # the y-axis label (LaTeX string), e.g. r"$\ell_{\rm max}$"
    binlabels = None,  # one legend label per bin, or None for "bin 1", "bin 2"
    yscale = "log",  # vertical-axis scale
    xscale = "linear",  # horizontal-axis scale
    ylim = None,  # (low, high) of the y axis before any legend headroom
    yref = None,  # y values of dashed reference lines, or None
    linewidth = None,  # line widths for the curves
    marker = None,  # marker symbols for the plotted curves
    markersize = 5,  # marker size in points
    legend = 1,  # 1 draws the bin legend; None draws none
    legendloc = None,  # None for the automatic placement
    legendncols = None,  # legend columns inside the axes
    legendfontsize = None,  # legend font size in points
    yaxislabelsize = 16,  # vertical-axis label size
    xaxislabelsize = 16,  # horizontal-axis label size
    yaxisticklabelsize = 13,  # vertical-axis tick label size
    xaxisticklabelsize = 13,  # horizontal-axis tick label size
    figsize = (8, 5),  # (width, height) in inches
    show = 1,  # 1 draws the figure
):
    """Draws a per-bin scale cut against k_max, one curve per bin.

    The y quantity is whatever per-bin cut the caller computed at each
    k_max: l_max of the Fourier band powers (gg_scale_cuts_tomo returns
    it as 'lmax', the center of the last band kept) or theta_min of a
    real-space correlation function.

    The x axis is k_max in h/Mpc at z = 0: each bin is cut at
    k_max/D(z), D the linear growth factor with D(0) = 1, so the drawn
    k_max is the z = 0 value of a cut that moves to larger k at higher
    redshift.

    Each bin gets a color, a line width and a marker of its own (the
    comment block above this function). The legend is placed by a check
    in display coordinates. With legendloc = None the placements are
    tried in this order:

    - the four corners on the data range;
    - the same corners after the y range grows above (or below) the
      data by the least step, at most 20% of the span, that frees an
      upper (or lower) corner;
    - a legend above the axes, in up to five columns, where it cannot
      touch a curve.

    A requested corner that touches a curve is refused with an error
    instead of being drawn over the data.

    Arguments:
      kmax              = 1D array of k_max values in h/Mpc at z = 0,
                          finite, positive and strictly ascending (n_k
                          entries).
      cut               = 2D array (n_bins, n_k): the cut of bin b at
                          kmax[k] is cut[b, k] (for example the first
                          nautos rows of the 'lmax' entry of
                          gg_scale_cuts_tomo).

      linewidth, marker = lists cycled across bins, or None for the
                          module's width and marker cycles.
      markersize        = marker size in points.

      ylabel            = the y-axis label (LaTeX string), e.g.
                          r"$\\ell_{\\rm max}$".
      yscale, xscale    = "log" or "linear" for each axis. On a log y
                          axis an entry <= 0 (gg_scale_cuts_tomo writes 0
                          when no band survives) is not drawn: that point
                          is missing from its curve.
      ylim              = (low, high) of the y axis before any legend
                          headroom, or None to fit the data with 10%
                          padding (in log10 on a log axis).
      yref              = list of y values drawn as thin gray dashed
                          reference lines without a legend entry (for
                          example the first and last band centers), or
                          None.
      yaxislabelsize, xaxislabelsize = axis-label font sizes in points;
      yaxisticklabelsize, xaxisticklabelsize = tick-number sizes.

      binlabels         = one legend label per bin, or None for "bin 1",
                          "bin 2", ... (bins count from 1 in labels).
      legend            = 1 draws the bin legend; None draws none.
      legendloc         = None for the automatic placement (corners, then
                          headroom, then above the axes); one of the four
                          corner strings ("upper left", "lower right",
                          "upper right", "lower left") to request that
                          corner, refused with a RuntimeError when it
                          touches a curve; "above" for a legend above the
                          axes.
      legendncols       = legend columns inside the axes, or None for 1
                          up to four bins and 2 above; a legend above the
                          axes takes up to five columns.
      legendfontsize    = legend font size in points, or None for
                          matplotlib's legend.fontsize rcParam.

      figsize           = (width, height) in inches.
      show              = 1 draws the figure; None returns (fig, axes),
                          axes being the one matplotlib Axes.

    Returns:
      0 on malformed input (a printed message names the problem),
      None after drawing, or (fig, axes) when show is None.

    Raises:
      RuntimeError when a requested legendloc touches a curve; the
      message names the location and the automatic alternative.
    """
    # --- validation, before any figure exists ---------------------------
    kmax = np.asarray(kmax, dtype=float)
    cut = np.asarray(cut, dtype=float)
    if 1 != kmax.ndim or 1 > len(kmax):
        print("Bad Input (kmax): need a 1D array with at least one entry")
        return 0
    if not np.all(np.isfinite(kmax)) or np.any(0 >= kmax):
        print("Bad Input (kmax): every k_max must be finite and positive")
        return 0
    if 1 < len(kmax) and np.any(0 >= np.diff(kmax)):
        print("Bad Input (kmax): the k_max values must be strictly ascending")
        return 0
    if 2 != cut.ndim or cut.shape[1] != len(kmax):
        print(
            f"Bad Input (cut): shape {cut.shape}, need (n_bins, {len(kmax)}),"
            " one row per bin and one column per k_max",
        )
        return 0
    if 0 == cut.shape[0]:
        print("Bad Input (cut): no bin rows; supply at least one bin")
        return 0
    if not np.all(np.isfinite(cut)):
        print("Bad Input (cut): every entry must be finite")
        return 0
    nbins = cut.shape[0]
    if not (binlabels is None) and len(binlabels) != nbins:
        print(f"Bad Input (binlabels): {len(binlabels)} labels for {nbins} bins")
        return 0
    if yscale not in ("log", "linear") or xscale not in ("log", "linear"):
        print("Bad Input (yscale/xscale): each must be 'log' or 'linear'")
        return 0
    ylog = ("log" == yscale)
    if ylog and not np.any(0 < cut):
        print("Bad Input (cut): a log y axis needs at least one entry > 0")
        return 0
    if not (ylim is None):
        if (2 != len(ylim) or not np.all(np.isfinite(ylim))
                or not (ylim[0] < ylim[1]) or (ylog and 0 >= ylim[0])):
            print(
                "Bad Input (ylim): need (low, high) with low < high"
                " (and low > 0 on a log axis)",
            )
            return 0
    if not (yref is None):
        yref = [float(value) for value in yref]
        if any(not np.isfinite(value) or (ylog and value <= 0) for value in yref):
            print("Bad Input (yref): values must be finite and positive on log axes")
            return 0
    if linewidth is not None and 0 == len(linewidth):
        print("Bad Input (linewidth): empty list; supply widths or None")
        return 0
    if marker is not None and 0 == len(marker):
        print("Bad Input (marker): empty list; supply markers or None")
        return 0
    legendloc_known = ((legendloc is None) or ("above" == legendloc)
                       or (legendloc in _LEGEND_CORNERS))
    if not legendloc_known:
        print(
            "Bad Input (legendloc): use None, 'above' or one of "
              + ", ".join(_LEGEND_CORNERS),
        )
        return 0

    if binlabels is None:
        binlabels = []
        for b in range(nbins):
            binlabels.append(f"bin {b + 1}")
    if legendncols is None:
        legendncols = 1 if 4 >= nbins else 2

    # itertools.cycle repeats a list forever: next(...) pulls the entry
    # of the following bin, wrapping at the end
    colorcycler = itertools.cycle(_BIN_COLORS)
    if linewidth is None:
        widthcycler = itertools.cycle(_BIN_LINEWIDTHS)
    else:
        widthcycler = itertools.cycle(linewidth)
    if marker is None:
        markercycler = itertools.cycle(_BIN_MARKERS)
    else:
        markercycler = itertools.cycle(marker)

    # --- the curves -----------------------------------------------------
    fig, ax = plt.subplots(figsize = figsize)
    drawn_values = []
    for b in range(nbins):
        values = cut[b].copy()
        if ylog:
            # a log axis cannot show 0 (no band kept): the point is left
            # out of the curve instead of being clipped to the bottom
            values[0 >= values] = np.nan
        drawn_values.append(values[np.isfinite(values)])
        ax.plot(
            kmax,
            values,
            color = next(colorcycler),
            linewidth = next(widthcycler),
            marker = next(markercycler),
            markersize = markersize,
            label = binlabels[b],
        )

    ax.set_xscale(xscale)
    ax.set_yscale(yscale)
    # the x range is the k_max grid plus a small margin on each side, so
    # the first and last markers sit inside the frame: 4% of the span on
    # a linear axis, a factor 1.08 on a log axis
    if 1 < len(kmax):
        xpad = 0.04*(kmax[-1] - kmax[0])
    else:
        xpad = 0.04*kmax[0]
    if "log" == xscale:
        ax.set_xlim(kmax[0]/1.08, kmax[-1]*1.08)
    else:
        ax.set_xlim(kmax[0] - xpad, kmax[-1] + xpad)

    # the y range: the data with 10% padding (in log10 on a log axis),
    # the reference lines included, unless the caller fixed it
    if ylim is None:
        all_values = np.concatenate(drawn_values)
        if not (yref is None):
            all_values = np.concatenate((all_values, np.array(yref)))
        low = float(np.min(all_values))
        high = float(np.max(all_values))
        if ylog:
            span = max(np.log10(high) - np.log10(low), 0.1)
            ylim = (low/10.0**(0.1*span), high*10.0**(0.1*span))
        else:
            span = max(high - low, 1e-12)
            ylim = (low - 0.1*span, high + 0.1*span)
    ax.set_ylim(ylim)

    if not (yref is None):
        for value in yref:
            ax.axhline(
                y = value,
                color = "gray",
                linestyle = "dashed",
                linewidth = 0.8,
                zorder = 0,
            )

    ax.set_xlabel(
        r"$k_{\rm max}$ at $z = 0$ [$h\,{\rm Mpc}^{-1}$]",
        fontsize = xaxislabelsize,
    )
    ax.set_ylabel(ylabel, fontsize = yaxislabelsize)
    for item in ax.get_yticklabels():
        item.set_fontsize(yaxisticklabelsize)
    for item in ax.get_xticklabels():
        item.set_fontsize(xaxisticklabelsize)

    # --- the legend, kept off the data ----------------------------------
    if not (legend is None):
        # the options every placement shares (frameless, as the house
        # style asks); the placements below add loc and the columns
        legend_options = {
            "fontsize": legendfontsize,
            "frameon": False,
            "handlelength": 2.4,
            "columnspacing": 1.0,
            "borderaxespad": 0.4,
        }
        # a legend above the axes: its lower center is pinned to the
        # top center of the axes (bbox_to_anchor in axes fractions)
        above_columns = min(nbins, _ABOVE_MAX_COLUMNS)
        if "above" == legendloc:
            ax.legend(
                loc = "lower center",
                bbox_to_anchor = (0.5, 1.0),
                ncols = above_columns,
                **legend_options,
            )
        elif not (legendloc is None):
            requested = ax.legend(
                loc = legendloc,
                ncols = legendncols,
                **legend_options,
            )
            if not _legend_clear(
                fig,
                ax,
                requested,
            ):
                plt.close(fig)
                raise RuntimeError(
                    f"plot_scale_cuts: the legend at legendloc = '{legendloc}'"
                    " touches a curve; pass legendloc = None for the"
                    " automatic placement or 'above' for a legend above"
                    " the axes",
                )
        else:
            placed = False
            base_low, base_high = ax.get_ylim()
            # step 1: the four corners on the data range; step 2: the
            # least headroom above (upper corners) or below (lower
            # corners) that clears one of them
            for fraction in _HEADROOM_STEPS:
                for corner in _LEGEND_CORNERS:
                    if corner.startswith("upper"):
                        side = "top"
                    else:
                        side = "bottom"
                    limits = _grown_limits(
                        base_low,
                        base_high,
                        fraction,
                        side,
                        ylog,
                    )
                    ax.set_ylim(limits)
                    trial = ax.legend(
                        loc = corner,
                        ncols = legendncols,
                        **legend_options,
                    )
                    if _legend_clear(
                        fig,
                        ax,
                        trial,
                    ):
                        placed = True
                        break
                    trial.remove()
                if placed:
                    break
            if not placed:
                # step 3: above the axes, where no curve is drawn
                ax.set_ylim(base_low, base_high)
                ax.legend(
                    loc = "lower center",
                    bbox_to_anchor = (0.5, 1.0),
                    ncols = above_columns,
                    **legend_options,
                )

    if not (show is None):
        fig.show(warn=False)
    else:
        return (fig, ax)


# Response-function plots shared by the EXAMPLE_EVALUATE notebooks.
#
# Curves of a data vector's response to the matter power spectrum as a
# function of wavenumber k. For one data-vector entry X (one multipole
# ell or one angular bin theta of one bin pair), the Limber integral
# can be rewritten as X = int I_X(k) dln k, so each logarithmic
# wavenumber interval contributes I_X(k) dln k.
#
# Two kinds of curve share this figure:
#
# - the local response r(k) = I_X(k)/X, written d ln DV / d ln k on
#   the notebooks' axis labels: the fractional contribution of the
#   matter power at wavenumber k to that entry, per unit ln k. X is
#   the full, uncut observable, computed once, so the denominator does
#   not move with any cut. r is a contribution density of the data
#   vector, not the spectral slope d ln P / d ln k of the power spectrum.
# - the cumulative response RF(k_max) = S(k_max)/S(k_hi), with
#   S(K) = int_{k<K} |I_X| dln k and [k_lo, k_hi] the finite range
#   the responses are tabulated on (arXiv:2011.06469, eq. 17; the
#   common factor X cancels in the ratio). RF is the fraction of the
#   entry's total absolute logarithmic response contributed by
#   k < k_max: it rises monotonically from 0 at k_lo to 1 at k_hi.
#
# A row whose response is identically zero has no cumulative fraction:
# the harmonic workers return 0 for it instead of dividing zero by zero.
#
# The notebooks compute both arrays with their own interface-bound
# functions and hand the finished arrays to plot_response_function,
# which takes no derivative and no integral.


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
    resp,  # response array (n_k, n_slice, n_bin, n_bin), or 3D
    labels,  # one LaTeX legend label per plotted slice
    ylabel,  # y-axis label (LaTeX string)
    idx = None,  # position of each label's slice on the array's second axis
    normalize = True,  # True divides each curve by its peak magnitude
    ncolors = None,  # how many colors the colormap is split into
    ntomo = 8,  # most tomographic bins drawn
    xtickformat = "2g",  # "2g" for two-significant-digit x tick labels
    cmap = 'berlin',  # matplotlib colormap name
    figsize = (20, 4),  # figure size in inches (width, height)
    fontsize = 16,  # one size for every text element
    show = 1,  # true shows, 0 closes, None returns (fig, ax)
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
    tomographic bin (i, i) sets the dash pattern.

    The same figure serves the local response r(k) (axis label
    d ln DV / d ln k; normalize=True divides each nonzero curve by its
    largest magnitude) and the cumulative response RF(k_max)
    (normalize=False plots the array as given). The comment block above
    this function defines both quantities, which the caller computes.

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
      fontsize    = one size for every text element; the size settings
                    below override it one by one.
      show        = a true value calls plt.show() at the end; 0 closes
                    the figure without showing it; None returns the
                    figure and axis.
      yaxislabelsize, xaxislabelsize, yaxisticklabelsize,
      xaxisticklabelsize, legendfontsize = the same size names every plotter
          of plot_datavectors takes; None falls back to fontsize
          (default: None).

    Returns:
      0 on malformed input (a printed message names the problem),
      (fig, ax) when show is None, otherwise None.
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
    if (0 == len(labels) or isinstance(ntomo, bool) or not isinstance(ntomo, Integral)
            or 1 > ntomo or xtickformat not in ("2g", "scalar")
            or (idx is not None and len(idx) != len(labels))):
        print("Bad Input (labels, ntomo, idx or xtickformat: check plot options)")
        return 0
    selections = list(range(len(labels))) if idx is None else list(idx)
    if any(isinstance(sel, bool) or not isinstance(sel, Integral) or 0 > sel
           or sel >= resp.shape[1] for sel in selections):
        print(f"Bad Input (idx: slices must lie in 0..{resp.shape[1]-1})")
        return 0
    if ncolors is not None and (isinstance(ncolors, bool) or not isinstance(ncolors, Integral)
                                or ncolors < len(labels)):
        print(f"Bad Input (ncolors: {ncolors}; need at least {len(labels)})")
        return 0
    # the size settings of the plot_datavectors family override the
    # shared fontsize one by one; a None keeps the shared value, so
    # fontsize alone still sizes everything at once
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
            # One legend entry per slice, independent of the number of bins.
            ax.plot(k, y, color=c, ls=ls, linewidth=lw,
                    label=labels[j] if 0 == i else None)
    ax.set_xlabel("k [h/Mpc]", fontsize=xaxislabelsize)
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
    ax.set_xlim(k[0], k[-1])
    ax.set_ylabel(ylabel, fontsize=yaxislabelsize)
    ax.legend(fontsize=legendfontsize, frameon=False)
    if show is None:
        return fig, ax
    if show:
        plt.show()
    else:
        plt.close(fig)


# Display supplied thread-scaling measurements without performing any timing.
#
# Each workload evaluates the same ten parameter points at one, four and
# eight OpenMP threads, following a separate warmup. The record field
# ``repetition`` identifies the parameter point; it does not mean repeated
# evaluation of an identical fiducial model.
#
# The baseline is that workload's median one-thread time. Dividing it by each
# elapsed time gives the displayed speedup points; dividing it by a median
# elapsed time gives the speedup summary. Each whisker spans the smallest
# and the largest of the ten values at its thread count.
#
# The caller sets the Cocoa STIX plotting style and saves the returned figure.


def _timing_arrays(records):
    """Validate complete measurements before creating a Matplotlib figure.

    Arguments:
        records = thirty dictionaries per workload containing workload, threads,
                  repetition (parameter-point index) and seconds; extra metadata
                  is retained by the caller.

    Returns:
        names = one, two or four workload labels in first appearance order.
        seconds = owned [workload, thread choice, parameter point] float64 array.

    Raises:
        ValueError for a malformed, missing or duplicated record. A
        duplicate is an error even if its value equals the existing
        record. Neither a missing parameter point nor a failed
        measurement is imputed.
    """
    if not isinstance(records, (list, tuple)) or len(records) not in (
        30,
        60,
        120,
    ):
        raise ValueError(
            "provide 30, 60 or 120 records: one, two or four complete workloads",
        )
    workload_count = len(records) // 30
    names = []
    entries = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("every timing record must be a dictionary")
        required = (
            "workload",
            "threads",
            "repetition",
            "seconds",
        )
        if any(name not in record for name in required):
            raise ValueError("timing records need workload, threads, repetition, seconds")
        workload = record["workload"]
        threads = record["threads"]
        repetition = record["repetition"]
        elapsed = record["seconds"]
        if not isinstance(workload, str) or not workload.strip():
            raise ValueError("workload must be a nonempty string")
        if (isinstance(threads, bool) or not isinstance(threads, Integral)
                or threads not in (
                    1,
                    4,
                    8,
                )):
            raise ValueError("threads must be one of the integers 1, 4, 8")
        if (isinstance(repetition, bool) or not isinstance(repetition, Integral)
                or repetition not in range(10)):
            raise ValueError("repetition is a parameter-point index from 0 through 9")
        if (isinstance(elapsed, bool) or not isinstance(elapsed, Real)
                or not np.isfinite(elapsed) or 0 >= elapsed):
            raise ValueError("seconds must be positive finite measured numbers")
        key = (
            workload,
            int(threads),
            int(repetition),
        )
        if key in entries:
            raise ValueError("duplicate workload/thread/repetition record")
        entries[key] = float(elapsed)
        if workload not in names:
            names.append(workload)
    if len(names) != workload_count:
        raise ValueError("each named workload needs exactly thirty measurements")
    seconds = np.empty((
        workload_count,
        3,
        10,
    ), dtype=np.float64)
    for workload_index, workload in enumerate(names):
        for thread_index, threads in enumerate((
            1,
            4,
            8,
        )):
            for repetition in range(10):
                key = (
                    workload,
                    threads,
                    repetition,
                )
                if key not in entries:
                    raise ValueError(
                        "each workload needs all ten parameter points at 1, 4, 8 threads",
                    )
                seconds[workload_index, thread_index, repetition] = entries[key]
    return names, seconds


def plot_thread_scaling(
    records,  # thirty dictionaries per workload
    *,
    title=None,  # optional label for the supplied measurements
    figsize=(15, 6.5),  # width and height in inches; STIX style is set by the caller
    show=None,  # None returns the figure and axes; 1 displays them
):
    """Plot complete OpenMP timing series for the named workloads.

    The left panel shows elapsed time and the right panel speedup, both
    against the OpenMP thread count n (1, 4 and 8). The figure shows
    supplied measurements only; it times nothing.

    Arguments:
        records = thirty dictionaries per workload, for one, two or four named
                  workloads. Each has workload (string), threads (integer 1,4,8),
                  repetition (parameter-point index 0 through 9), seconds (positive
                  finite). The ten parameter points must match across thread
                  counts; records contain no warmup measurements. The caller
                  retains the point coordinates and their sampling definition.
                  Distinct labels identify the workloads being compared.
        title   = optional label for the supplied measurements.
        figsize = width and height in inches; STIX style is set by the caller.
        show    = None returns (figure, axes); 1 displays the figure.

    Returns:
        With show=None, the figure and axes for elapsed time and speedup.
        With show=1, None after displaying the figure.

    Raises:
        ValueError for incomplete, duplicated or invalid records, before drawing.

    Side effects:
        Creates one figure. Measurements and saving belong to the caller.

    For each workload, T1 is the median of the ten one-thread times and
    Tn denotes the ten elapsed times at n threads; each workload uses its
    own T1, with no normalization between workloads. At each thread
    count n the figure draws:

    - ten dots, one per parameter point: the elapsed time on the left,
      the speedup T1/seconds[n, repetition] on the right;
    - a marker at the summary: median(Tn) on the left, T1/median(Tn)
      on the right, which need not equal the median of the ratios;
    - a whisker from the smallest to the largest of the ten values. On
      the speedup panel the extrema swap: the longest elapsed time gives
      the smallest speedup.

    The speedup panel also draws the line S = n of perfect linear
    scaling, a reference and not a fitted model. Small fixed horizontal
    offsets separate the workloads and the ten dots; they do not
    represent fractional thread counts or change a measured value.

    The plot cannot infer the parameter coordinates from the times: the
    timing driver must keep the matched bank of points and leave out the
    warmup. The interpretation of the spread of the ten points belongs to
    the timing guide that accompanies the records.
    """
    names, seconds = _timing_arrays(records=records)
    if title is not None and not isinstance(title, str):
        raise ValueError("title must be a string or None")
    ordered = np.sort(seconds, axis=2)
    # Exactly ten observations give the midpoint of entries 4 and 5. This
    # form avoids overflowing their sum while retaining very small times.
    medians = ordered[:, :, 4] + 0.5 * (ordered[:, :, 5] - ordered[:, :, 4])
    baseline = medians[:, 0]
    with np.errstate(
        over="ignore",
        under="ignore",
        invalid="ignore",
    ):
        speedup = baseline[:, None, None] / seconds
        median_speedup = baseline[:, None] / medians
    if (not np.all(np.isfinite(speedup)) or np.any(0 >= speedup)
            or not np.all(np.isfinite(median_speedup))):
        raise ValueError("speedup cannot be represented; check the measured time units")
    largest_time = float(np.max(seconds))
    largest_speedup = max(8.0, float(np.max(speedup)))
    upper_bounds = np.asarray([largest_time, largest_speedup]) * 1.1
    if not np.all(np.isfinite(upper_bounds)):
        raise ValueError("elapsed-time or speedup plotting range overflows")

    figure, axes = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=figsize,
        constrained_layout=True,
    )
    thread_counts = np.asarray([
        1.0,
        4.0,
        8.0,
    ])
    jitter = np.linspace(
        -0.075,
        0.075,
        10,
    )
    colors = (
        "#17629c",
        "#E69F00",
        "#CC79A7",
        "#813c8b",
    )
    markers = (
        "o",
        "s",
        "^",
        "v",
    )
    line_styles = (
        "solid",
        "dashdot",
        "dashed",
        "dotted",
    )
    workload_offsets = np.linspace(
        -0.11 * (len(names) - 1),
        0.11 * (len(names) - 1),
        len(names),
    )
    handles = []
    for workload in range(len(names)):
        centers = thread_counts + workload_offsets[workload]
        positions = centers[:, None] + jitter[None, :]
        for panel, (values, summary) in enumerate(
            (
                (seconds[workload], medians[workload]),
                (speedup[workload], median_speedup[workload]),
            ),
        ):
            axis = axes[panel]
            axis.scatter(
                positions.ravel(),
                values.ravel(),
                s=24,
                marker=markers[workload],
                color=colors[workload],
                alpha=0.65,
                edgecolors="none",
                zorder=3,
            )
            lower = np.min(values, axis=1)
            upper = np.max(values, axis=1)
            ranges = np.vstack((summary - lower, upper - summary))
            artist = axis.errorbar(
                centers,
                summary,
                yerr=ranges,
                marker=markers[workload],
                markersize=6,
                color=colors[workload],
                linestyle=line_styles[workload],
                linewidth=1.8,
                capsize=5,
                elinewidth=1.4,
                zorder=4,
                label=names[workload],
            )
            if 0 == panel:
                handles.append(artist)
    ideal, = axes[1].plot(
        thread_counts,
        thread_counts,
        color="0.25",
        linestyle="dashed",
        linewidth=1.5,
        label="Ideal linear speedup",
    )
    handles.append(ideal)
    labels = ["Elapsed time [s]", r"Speedup: median($T_1$) / $T_n$"]
    for index, axis in enumerate(axes):
        axis.set_xticks(thread_counts, labels=[
            "1",
            "4",
            "8",
        ])
        axis.set_xlim(0.55, 8.45)
        axis.set_ylim(0.0, upper_bounds[index])
        axis.set_ylabel(labels[index], fontsize=23)
        axis.tick_params(axis="both", labelsize=19)
    figure.supxlabel("OpenMP threads (BLAS threads = 1)", fontsize=23)
    figure.legend(
        handles=handles,
        loc="outside upper center",
        ncol=3,
        frameon=False,
        fontsize=18,
        title=title,
    )
    if show is not None:
        figure.show(warn=False)
        return None
    return figure, axes
