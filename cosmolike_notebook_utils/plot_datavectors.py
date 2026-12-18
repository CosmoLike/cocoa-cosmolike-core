"""Data-vector plots shared by the EXAMPLE_EVALUATE notebooks.

One function per probe, each drawing one panel per tomographic bin
(or bin pair): cosmic shear as a lower triangle
(plot_C_ss_tomo_limber in harmonic space, plot_xi for xi_plus/minus
in real space), galaxy-galaxy lensing as a full lens x source grid
(plot_C_gs_tomo_limber, plot_gammat_tomo_limber), galaxy clustering
as one row of lens-bin auto-correlations (plot_C_gg_tomo,
plot_wtheta_tomo), and one flat panel of baryonic feedback
suppression curves for bfmt parameter sweeps
(plot_baryon_suppression).

The observables, in brief: cosmic shear correlates the weak-lensing
shape distortions (the shear) of the galaxies of two source bins;
galaxy-galaxy lensing correlates the galaxy positions of a lens bin
with the tangential shear gamma_t of a source bin behind it; galaxy
clustering correlates the galaxy positions (the overdensity) of one
lens bin with themselves. C_ell is the harmonic-space angular power
spectrum at multipole ell; xi_pm(theta), gamma_t(theta) and
w(theta) are the real-space correlations at angular separation
theta in arcmin. These functions draw the arrays they are given and
compute no physics.

Conventions every panel plotter shares:

- Without a reference, each panel shows the quantity itself with its
  own y-range; with a *_ref argument it shows the fractional
  difference (value/reference - 1) on one shared linear band, and
  the panels are glued edge to edge (zero subplot spacing).
- A fractional difference compares shapes and amplitudes point by
  point, nothing more. The reference is taken as exact and the
  ratio divides by it directly: a zero of the reference makes the
  drawn point nonfinite (infinity for a nonzero numerator, NaN for
  0/0), which is not a finite residual and may simply be omitted by
  the display (the cluster helper instead replaces zero references
  by NaN before dividing). No covariance enters: a large excursion
  near a zero of the reference need not be statistically
  significant, and the visual separation of curves does not measure
  a parameter constraint - that weighing happens in the Fisher and
  likelihood machinery, which folds in the correlations between
  entries.
- rescale = 1 glues the absolute panels too: each panel is
  multiplied by its own power of ten, chosen so its maximum lands in
  [1, 10), one y-range serves the whole grid, the factor is
  annotated as alpha inside the panel, and one global y label
  replaces the per-row labels. ydecades caps how far the shared
  range extends below its ceiling.
- Glued panels put a neighbor's edge tick number on the same spot,
  so tick labels within 10% of an interior panel boundary are
  hidden (y boundaries on grids and triangles, x boundaries on the
  one-row plots).
- A (lens, source) pair dropped via cosmolike's init_ggl_exclude
  arrives as an identically zero array; its panel is drawn empty
  with an "excluded" placeholder instead of log scaling zeros.
- Bin labels inside the panels count from 1, while array indices
  count from 0: the panel labeled (1,2) draws the slice [:, 0, 1],
  and the panel labeled (1) of a one-row plot draws [:, 0, 0].

Pure matplotlib and numpy: nothing here touches CAMB or the compiled
cosmolike interface, so every project shares these functions
unchanged. Figure styling (fonts, usetex, rcParams) stays in the
notebooks; these functions only build the figures.

Reading guide: start with the seven public ``plot_*`` functions below.
Each validates its observable, chooses the panel layout and draws its
curves. ``_entry_colors`` maps parameter values to the same colors as
the colorbar; ``_line_styles`` resets line choices in every panel. The
three glued-axis helpers at the top handle shared labels and ticks.
"""

import math

import numpy as np
import matplotlib
from matplotlib import pyplot as plt


def _curve_labels_match(
    nentry,  # number of curves supplied to the plot
    param,  # parameter value per curve, if given
    legend=None,  # optional sequence of curve labels
):
    """Validate curve labels before creating a figure.

    Arguments: nentry = curve count, param and legend = optional labels.
    Returns: True on success. Otherwise print the offending count and return False.
    """
    for name, entries in (("param", param), ("legend", legend)):
        if entries is None:
            continue
        if not hasattr(entries, "__len__") or isinstance(entries, str):
            print(f"Bad Input ({name}: supply a sequence with {nentry} entries)")
            return False
        if len(entries) != nentry:
            print(f"Bad Input ({name}: {len(entries)} entries for {nentry} curves)")
            return False
    return True


def _line_styles(
    marker,  # marker sequence in curve order
    linestyle,  # line patterns, or None for solid lines
    linewidth,  # widths, or None for the probe default
    default_width=1.0,  # width in points
):
    """Return the style lists indexed by the curve number in each panel."""
    linestyles = ['solid'] if linestyle is None else linestyle
    linewidths = [default_width] if linewidth is None else linewidth
    return marker, linestyles, linewidths


def _styles_valid(marker, linestyle, linewidth):
    """Check the cycles before creating a grid of axes."""
    for name, values in (
        ('marker', marker),
        ('linestyle', linestyle),
        ('linewidth', linewidth),
    ):
        if values is not None and 0 == len(values):
            print(f"Bad Input ({name}: empty; provide at least one style)")
            return False
    return True


def _positive_minimum(values):
    """A zero has no position on a logarithmic axis."""
    positive = values[values > 0]
    if 0 == positive.size:
        return np.nan
    return np.min(positive)


def _padded_limits(minima, maxima, padding, log_axis=True):
    """Pad signed linear curves outwards and use positive bounds for log axes."""
    maximum = max(maxima)
    if log_axis:
        positive = [value for value in minima if np.isfinite(value) and 0 < value]
        if not positive or maximum <= 0:
            return None
        minimum = min(positive)
    else:
        minimum = min(minima)
    lower = padding[1]*minimum if minimum < 0 else padding[0]*minimum
    upper = padding[0]*maximum if maximum < 0 else padding[1]*maximum
    if log_axis and (lower <= 0 or upper <= lower):
        return None
    return [lower, upper]


def _entry_colors(
    nentry,  # number of curves
    param,  # optional parameter value for each curve
    cmap,  # colormap name
    bar=None,  # shared colorbar when displayed
):
    """Color each curve from its parameter value, including without a bar."""
    cm = plt.get_cmap(cmap)
    if param is None:
        return [cm(index/nentry) for index in range(nentry)]
    if bar is not None:
        return [bar.mappable.to_rgba(value) for value in param]
    norm = matplotlib.colors.Normalize(np.min(param), np.max(param))
    return [cm(norm(value)) for value in param]


def _hide_glued_edge_ticklabels(
    panels,  # axes corresponding to the observable panels
    lo,  # lower limit of the displayed range
    hi,  # upper limit of the displayed range
    axis = "y",  # "y" (default) or "x": which axis the glue direction runs along
    log = True,  # True measures the 10% fraction in log10 of the tick value
):
    """Hides tick labels near interior boundaries of a glued grid.

    Glued panels put a neighbor's edge tick label on the same spot,
    so labels within 10% of an interior boundary disappear.

    Arguments:
      panels = sequence of (axes, free_lo, free_hi): free_lo and free_hi say
               whether that panel's low / high edge sits on the outer figure
               boundary (labels there stay) instead of on a neighbor.
      lo, hi = the shared axis limits the fractions are measured in.
      axis   = "y" or "x": which axis the glue direction runs along
               (default: "y").
      log    = True measures the 10% fraction in log10 of the tick value
               (log-scaled axes); False measures it linearly.
    """
    span = (np.log10(hi) - np.log10(lo)) if log else (hi - lo)
    for (
        ax,
        free_lo,
        free_hi,
    ) in panels:
        axis_obj = ax.yaxis if "y" == axis else ax.xaxis
        for t in axis_obj.get_major_ticks():
            v = t.get_loc()
            if log:
                if 0 >= v:
                    continue
                frac = (np.log10(v) - np.log10(lo))/span
            else:
                frac = (v - lo)/span
            # the tolerance keeps ticks sitting exactly on a limit,
            # where float dust puts them a hair outside [lo, hi]
            if -1e-6 > frac or frac > 1 + 1e-6:
                continue
            if (0.1 > frac and not free_lo) or (0.9 < frac and not free_hi):
                t.label1.set_visible(False)


def _glued_supylabel(
    fig,  # Matplotlib figure containing the panels
    leftcol,  # the panels whose tick labels set the clearance
    ylabel,  # the label text
    yaxislabelsize,  # its font size in points
):
    """One global y label placed against the measured tick-label edge.

    A draw realizes the tick labels of the leftmost panels so their
    extent can be measured; supylabel anchors the rotated text's
    left edge (ha='left'), so the label's own width is measured too
    and its right edge is placed a small pad left of the tick labels.

    Arguments:
      fig            = the figure the label is drawn on.
      leftcol        = the panels whose tick labels set the clearance (the
                       leftmost column, the only one that shows y numbers on a
                       shared axis).
      ylabel         = the label text.
      yaxislabelsize = its font size in points.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    xmin = min(a.get_tightbbox(renderer).x0 for a in leftcol)
    xmin = fig.transFigure.inverted().transform((xmin, 0))[0]
    lab = fig.supylabel(ylabel, fontsize=yaxislabelsize)
    labw = lab.get_window_extent(renderer).width/fig.bbox.width
    # x positions are figure fractions: the pad is 0.004 of the figure
    # width, and 0.001 keeps the label inside the figure's left edge
    lab.set_x(max(xmin - 0.004 - labw, 0.001))


def _align_log_ticklabels(axs):
    """Left-aligns y tick labels so the "10" bases stack vertically.

    matplotlib right-aligns y tick labels, so "10^-1" (whose box is
    wider by the minus sign) pushes its "10" base left of its
    neighbors' and stacked labels zig-zag. Every label is anchored
    instead by its left edge on one common column: the tick pad
    grows to the widest label's width (plus a small gap), and the
    labels' text then runs from that column toward the axis. The
    bases align exactly, and the leftover width shows up as ragged
    space next to the axis, where it reads naturally.

    Arguments:
      axs = the panels whose y tick labels are aligned (the leftmost column of
            a glued grid, the only one showing y numbers).
    """
    for ax in axs:
        fig = ax.figure
        # a draw realizes the labels so their widths can be measured
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        labels = [
            t
            for t in ax.get_yticklabels()
            if t.get_text() and t.get_visible()
        ]
        if not labels:
            continue
        widest = max(t.get_window_extent(renderer).width for t in labels)
        # the tick pad is in points; window extents are in pixels,
        # and 72 points make an inch, so pixels * 72 / dpi converts;
        # the extra 3.5 points are the gap between the widest label
        # and its tick mark
        pad_points = widest*72.0/fig.dpi + 3.5
        ax.yaxis.set_tick_params(pad=pad_points)
        for t in ax.get_yticklabels():
            t.set_horizontalalignment('left')


def plot_C_ss_tomo_limber(
    ell,  # 1D array of multipoles, shared by every C_ss entry
    C_ss,  # list of 3D arrays (n_ell, n_bins, n_bins), one per curve
    C_ss_ref = None,  # None, or one 3D array used as the ratio reference
    param = None,  # list of parameter values
    colorbarlabel = None,  # colorbar label (LaTeX string), or None
    lmin = 30,  # minimum multipole shown
    lmax = 1500,  # maximum multipole shown
    colorbarshrink=0.3,  # scale factor for the colorbar length
    cmap = 'gist_rainbow',  # colormap for the parameter sweep
    ylim = None,  # without C_ss_ref, multipliers on each panel's min/max
    linestyle = None,  # line styles for the curves
    linewidth = None,  # line widths for the curves
    legend = None,  # one label per curve, or None
    legendloc = None,  # position of the legend
    yaxislabelsize = 16,  # vertical-axis label size
    yaxisticklabelsize = 10,  # vertical-axis tick label size
    xaxisticklabelsize = 20,  # horizontal-axis tick label size
    bintextpos = None,  # position of the bin annotation in panel coordinates
    bintextsize = 13,  # text size of the bin annotations
    figsize = (18, 18),  # figure dimensions in inches
    show = 1,  # 1 draws the figure; None returns (fig, axes)
    colorbar=1,  # None suppresses the colorbar even with param set
    wspace=0.25,  # horizontal space between neighboring panels
    hspace=0.05,  # vertical space between neighboring panels
    marker = None,  # marker symbols for the plotted curves
    markersize = 3,  # marker size for the plotted samples
    rescale = None,  # 1 multiplies each panel by its own power of ten
    alphatextpos = None,  # alpha rescale label position in panel coordinates
    ydecades = 4,  # with rescale, cap on the shared y-range in decades
    ylabel = r"$\alpha\,\ell (\ell+1) C_{\ell}^{EE}/(2 \pi)$",  # with rescale, the single global y-axis label of the glued grid
    legendfontsize = None,  # legend text size
    xaxislabelsize = 16,  # horizontal-axis label size
):
    """Triangle plot of tomographic angular power spectra.

    One panel per tomographic bin pair (i, j), lower triangle only.
    Without C_ss_ref each curve is ell(ell+1) C_ell / 2 pi on a log
    scale; with C_ss_ref each curve is the fractional difference
    C / C_ref - 1 on a linear scale.

    Arguments:
      ell                  = 1D array of multipoles, shared by every C_ss
                             entry.
      C_ss                 = list of 3D arrays (n_ell, n_bins, n_bins), one
                             per curve.
      C_ss_ref             = None, or one 3D array used as the ratio
                             reference.
      param                = list of parameter values (one per curve) coloring
                             the curves and the colorbar, or None.

      cmap                 = colormap for the parameter sweep.
      linestyle, linewidth = lists cycled across curves, or None.
      marker               = point markers drawn instead of lines: a list
                             cycled across curves, at markersize points.
      markersize           = marker size in points of the point markers.

      lmin, lmax           = x-axis range in ell.
      ylim                 = without C_ss_ref, multipliers on each panel's
                             min/max; with it, the band around 1 (drawn as
                             ylim - 1).
      yaxislabelsize       = font size in points of the y-axis label.
      yaxisticklabelsize   = font size in points of the y-axis tick numbers.
      xaxisticklabelsize   = font size in points of the x-axis tick numbers.
      rescale              = 1 multiplies each panel by its own power of ten,
                             chosen so the rescaled maximum lands in [1, 10):
                             every panel then shares one y-range, interior y
                             axes disappear and the panels are glued together,
                             with the factor alpha annotated inside each panel
                             and one global y label (the ylabel argument).
                             Ignored with C_ss_ref (already dimensionless and
                             shared). None keeps per-panel y-ranges
                             (default: None).
      alphatextpos         = axes-fraction (x, y) anchoring the left edge of
                             the alpha annotation.
      ydecades             = with rescale, cap on how many decades the shared
                             y-range extends below its ceiling. None keeps the
                             full union of the panel ranges (default: 4).
      ylabel               = with rescale, the single global y-axis label of
                             the glued grid (drawn once with fig.supylabel).
      xaxislabelsize       = font size in points of the x-axis label.

      colorbarlabel        = colorbar label (LaTeX string), or None.
      colorbarshrink       = scale factor for the colorbar length.
      legend               = one label per curve, or None.
      legendloc            = None puts the legend inside the empty upper
                             triangle; an (x, y) pair in figure fractions
                             places its lower-left corner anywhere
                             (default: None).
      colorbar             = None suppresses the colorbar even with param set.
      legendfontsize       = entry font size in points; None follows
                             matplotlib's legend.fontsize rcParam.

      bintextpos           = position of the bin annotation in panel
                             coordinates.
      bintextsize          = text size of the bin annotations.
      figsize              = figure dimensions in inches.
      show                 = 1 draws the figure; None returns (fig, axes).
      wspace               = horizontal space between neighboring panels.
      hspace               = vertical space between neighboring panels.

    Returns:
      0 on malformed input (a printed message names the problem),
      None after drawing, or (fig, axes) when show is None.
    """

    if ylim is None:
        ylim = [0.75,1.25]
    if bintextpos is None:
        bintextpos = [0.2, 0.85]
    if alphatextpos is None:
        alphatextpos = [0.05, 0.12]

    if 0 == len(C_ss):
        print("Bad Input (C_ss: at least one curve is required)")
        return 0
    if any(np.shape(curve) != np.shape(C_ss[0]) for curve in C_ss):
        print("Bad Input (C_ss: curve shapes differ; use matching bins)")
        return 0
    if not _curve_labels_match(
        nentry=len(C_ss),
        param=param,
        legend=legend,
    ):
        return 0


    # each C_ss entry is a 3D array; unpacking .shape reads its three
    # sizes (number of ell values, bins, bins) in one line
    (
        nell,
        ntomo,
        ntomo2,
    ) = C_ss[0].shape
    if ntomo != ntomo2:
        print("Bad Input (ntomo)")
        return 0
      
    if nell != len(ell):
        print("Bad Input (number of ell)")
        return 0
    if not (C_ss_ref is None):
        (
            nell2,
            ntomo3,
            ntomo4,
        ) = C_ss_ref.shape
        if ntomo3 != ntomo4 or ntomo != ntomo3 or nell != nell2:
            print(
                f"Bad Input (ntomo: {ntomo} bins, reference {ntomo3}; "
                "use matching bins)"
            )
            print(f"Nell = {nell}, Nell_REF = {nell2}")
            return 0   
        
    # rescale=1: alpha[i,j] holds the log10 of the per-panel factor;
    # multiplied in, every panel's maximum lands in [1, 10), so one
    # common y-range (yglued) serves the whole glued grid. The
    # plotted quantity is ell(ell+1) C / 2 pi, as in the panels.
    rescale = None if not (C_ss_ref is None) else rescale
    alpha = np.zeros((ntomo, ntomo))
    if not (rescale is None):
        panlo, panhi = [], []
        for i in range(ntomo):
            for j in range(i, ntomo):
                D = [ell*(ell + 1)*Cl[:,i,j]/(2*math.pi) for Cl in C_ss]
                pmax = max(np.max(np.abs(d)) for d in D)
                if 0 == pmax:
                    continue
                alpha[i,j] = -np.floor(np.log10(pmax))
                # the glued floor only counts positive minima: a curve
                # touching zero cannot set a log-axis lower limit
                lo = min(np.min(np.abs(d)) for d in D)*10.0**alpha[i,j]
                if 0 < lo:
                    panlo.append(lo)
                panhi.append(pmax*10.0**alpha[i,j])
        if not panhi:
            print("Bad Input (rescale: every panel is zero; supply a nonzero curve)")
            return 0
        yglued = [ylim[0]*np.min(panlo if panlo else panhi), ylim[1]*np.max(panhi)]
        if not (ydecades is None):
            yglued[0] = max(yglued[0], yglued[1]/10.0**ydecades)

    # sharex/sharey tie the panels' axis limits together; the glued
    # branch also zeroes wspace and hspace, the gaps between panels,
    # so neighbors touch edge to edge (see the module docstring)
    if not _styles_valid(marker, linestyle, linewidth):
        return 0

    if C_ss_ref is None and rescale is None:
        fig, axes = plt.subplots(
            nrows = ntomo,
            ncols = ntomo,
            figsize = figsize,
            sharex = True,
            sharey = False,
            squeeze = False,
            gridspec_kw = {'wspace': wspace, 'hspace': hspace},
        )
    else:
        fig, axes = plt.subplots(
            nrows = ntomo,
            ncols = ntomo,
            figsize = figsize,
            sharex = True,
            sharey = True,
            squeeze = False,
            gridspec_kw = {'wspace': 0, 'hspace': 0},
        )
    
    # Parameter values determine curve colors even when no bar is drawn.
    curvecolor = _entry_colors(len(C_ss), param, cmap)
    
    if param is not None and colorbar is not None:
        # the colorbar is not read off the plotted lines: it is drawn
        # from a ScalarMappable, a bare description of "this colormap
        # spans these values", with Normalize mapping the parameter
        # range onto the colormap's 0..1 axis; the curves use the same
        # colormap, so bar and line colors agree
        cb = fig.colorbar(
            matplotlib.cm.ScalarMappable(
                norm = matplotlib.colors.Normalize(np.min(param), np.max(param)),
                cmap = cmap,
            ),
            ax = axes.ravel().tolist(),
            orientation = 'vertical',
            aspect = 50,
            pad = -0.16,
            shrink = colorbarshrink,
        )
        if not (colorbarlabel is None):
            cb.set_label(
                label = colorbarlabel,
                size = 18,
                weight = 'bold',
                labelpad = 2,
            )
        # with a colorbar each curve takes the color the bar shows at
        # its own param value (to_rgba applies the bar's normalization
        # and colormap), so curve and bar agree for a sweep of any
        # length and for unevenly spaced values
        curvecolor = _entry_colors(len(C_ss), param, cmap, cb)

    markers, linestyles, linewidths = _line_styles(marker, linestyle, linewidth)
    
    # axes is the 2D array of panels plt.subplots returned; [j, i]
    # is row j, column i, and the upper triangle is switched off
    for i in range(ntomo):
        for j in range(ntomo):
            if i>j:                
                axes[j,i].axis('off')
            else:
                # collect each curve's extremes in this panel: without rescale
                # the per-panel y-range is [ylim[0]*min, ylim[1]*max]
                clmin = []
                clmax = []
                for Cl in C_ss:  
                    tmp = ell * (ell + 1) * Cl[:,i,j] / (2 * math.pi)
                    clmin.append(_positive_minimum(tmp))
                    clmax.append(np.max(tmp))
     
                axes[j,i].set_xlim([lmin, lmax])
                
                if C_ss_ref is None:
                    if not (rescale is None):
                        axes[j,i].set_ylim(yglued)
                        axes[j,i].set_yscale('log')
                    else:
                        limits = _padded_limits(clmin, clmax, ylim)
                        if limits is None:
                            print("Bad Input (panel values: require a positive value for log scale)")
                            plt.close(fig)
                            return 0
                        axes[j,i].set_ylim(limits)
                        axes[j,i].set_yscale('log')
                else:
                    # with a reference every curve is value/reference - 1, so ylim
                    # (multipliers around 1) is drawn as the band ylim - 1 around 0
                    tmp = np.array(ylim) - 1
                    axes[j,i].set_ylim(tmp.tolist())
                    axes[j,i].set_yscale('linear')

                axes[j,i].set_xscale('log')

                if 0 == i:
                    if C_ss_ref is None:
                        # with rescale the y label is global: one fig.supylabel
                        if rescale is None:
                            axes[j,i].set_ylabel(
                                r"$\ell (\ell+1) C_{\ell}^{EE}/(2 \pi)$",
                                fontsize=yaxislabelsize,
                            )
                    else:
                        axes[j,i].set_ylabel("frac. diff.", fontsize=yaxislabelsize)
                for item in (axes[j,i].get_yticklabels()):
                    item.set_fontsize(yaxisticklabelsize)
                for item in (axes[j,i].get_xticklabels()):
                    item.set_fontsize(xaxisticklabelsize)
                
                if j == ntomo-1:
                    axes[j,i].set_xlabel(r"$\ell$", fontsize=xaxislabelsize)
                
                # transform=transAxes puts the text in panel fractions: (0, 0)
                # is the panel's lower-left corner, (1, 1) its upper-right
                axes[j,i].text(
                    bintextpos[0],
                    bintextpos[1],
                    "$(" +  str(i+1) + "," +  str(j+1) + ")$",
                    horizontalalignment = 'center',
                    verticalalignment = 'center',
                    fontsize = bintextsize,
                    transform = axes[j,i].transAxes,
                )
                
                if not (rescale is None):
                    expo = int(alpha[i,j])
                    axes[j,i].text(
                        alphatextpos[0],
                        alphatextpos[1],
                        "$\\alpha=1$" if 0 == expo else f"$\\alpha=10^{{{expo}}}$",
                        horizontalalignment = 'left',
                        verticalalignment = 'center',
                        fontsize = bintextsize,
                        transform = axes[j,i].transAxes,
                    )

                for x, Cl in enumerate(C_ss):
                    if C_ss_ref is None:
                        # 10**alpha = 1 unless rescale is on
                        tmp = (
                            ell * (ell + 1) * Cl[:,i,j] / (2 * math.pi) * 10.0**alpha[i,j]
                        )
                    else:
                        tmp = Cl[:,i,j] / C_ss_ref[:,i,j] - 1
                    if marker is None:
                        axes[j,i].plot(
                            ell,
                            tmp,
                            color=curvecolor[x],
                            linewidth=linewidths[x % len(linewidths)],
                            linestyle=linestyles[x % len(linestyles)],
                        )
                    else:
                        axes[j,i].plot(
                            ell,
                            tmp,
                            color=curvecolor[x],
                            markerfacecolor='None',
                            marker=markers[x % len(markers)],
                            markeredgecolor=curvecolor[x],
                            linestyle='None',
                            markersize=markersize,
                        )
    
    if not (rescale is None):
        # the minus sign otherwise staggers the stacked y numbers
        _align_log_ticklabels(axes[:,0])
        _hide_glued_edge_ticklabels(
            [
                (
                    axes[j,0],
                    j == ntomo-1,
                    0 == j,
                )
                for j in range(ntomo)
            ],
            yglued[0],
            yglued[1],
        )
        _glued_supylabel(
            fig,
            axes[:,0],
            ylabel,
            yaxislabelsize,
        )

    if not (C_ss_ref is None):
        # the ratio triangle is glued too: same boundary-label
        # pruning, on the shared linear range ylim - 1
        _hide_glued_edge_ticklabels(
            [
                (
                    axes[j,0],
                    j == ntomo-1,
                    0 == j,
                )
                for j in range(ntomo)
            ],
            ylim[0]-1.0,
            ylim[1]-1.0,
            log = False,
        )

    if not (legend is None):
        # legendloc None (the default) puts the legend inside the
        # empty upper triangle; an (x, y) pair places it anywhere
        fig.legend(
            legend,
            loc=(0.6, 0.78) if legendloc is None else legendloc,
            ncols=2 if legendloc is None and 4 < len(legend) else 1,
            fontsize=legendfontsize,
            borderpad=0.1,
            handletextpad=0.4,
            handlelength=1.5,
            columnspacing=0.35,
            scatteryoffsets=[0],
            frameon=False,
        )

    # warn=False: outside a notebook, showing a figure on a
    # non-interactive backend would otherwise warn
    if not (show is None):
        fig.show(warn=False)
    else:
        return (fig, axes)

def _place_shear_labels(figure):
    """Keep the bin pair away from the peak of θξ and from the scale label.

    Arguments: figure = completed shear triangle with its final axis limits.
    Returns: None. A clear requested position stays unchanged.
    Raises: ValueError if the panel is too small for an unobscured bin label.
    """
    figure.draw_without_rendering()
    for axis in figure.axes:
        if not axis.lines or not axis.texts:
            continue
        label = axis.texts[0]
        if not label.get_text().startswith("$("):
            continue

        # Test curves in display coordinates, after the logarithmic x transform.
        paths = []
        for line in axis.lines:
            path = line.get_path().transformed(line.get_transform())
            paths.append(path)
        candidates = [label.get_position()]
        for y in (.85, .15, .65, .35, .5):
            for x in (.78, .22, .5):
                candidates.append((x, y))
        for position in candidates:
            label.set_position(position)
            box = label.get_window_extent().padded(3)
            if not axis.bbox.contains(box.x0, box.y0):
                continue
            if not axis.bbox.contains(box.x1, box.y1):
                continue
            if any(box.overlaps(text.get_window_extent()) for text in axis.texts[1:]):
                continue
            if not any(path.intersects_bbox(box, filled=False) for path in paths):
                break
        else:
            plt.close(figure)
            raise ValueError(
                f"No clear position for shear bin {label.get_text()}. "
                "Increase figsize or reduce bintextsize."
            )


def plot_xi(
    pm,  # +1 for xi_plus, -1 for xi_minus
    xi,  # list of (theta, xi_plus, xi_minus) tuples, one per curve
    xi_ref = None,  # None, or one such tuple used as the ratio reference
    param = None,  # list of parameter values
    colorbarlabel = None,  # colorbar label (LaTeX string), or None
    marker = None,  # list of matplotlib markers cycled across curves
    colorbarshrink=0.3,  # scale factor for the colorbar length
    linestyle = None,  # line styles for the curves
    linewidth = None,  # line widths for the curves
    ylim = None,  # without xi_ref, multipliers on each panel's min/max
    cmap = 'gist_rainbow',  # colormap for the parameter sweep
    legend = None,  # one label per curve, or None
    legendloc = None,  # position of the legend
    yaxislabelsize = 16,  # vertical-axis label size
    yaxisticklabelsize = 10,  # vertical-axis tick label size
    xaxisticklabelsize = 20,  # axis-label and tick-number font sizes in points
    bintextpos = None,  # two axes-fraction
    bintextsize = 15,  # text size of the bin annotations
    figsize = (18, 18),  # figure dimensions in inches
    show = 1,  # 1 draws the figure; None returns (fig, axes)
    thetashow=None,  # x-axis range in arcmin
    colorbar=1,  # None suppresses the colorbar even with param set
    wspace=0.25,  # horizontal space between neighboring panels
    hspace=0.05,  # matplotlib layout knobs
    markersize = 3,  # marker size in points, used with marker
    rescale = None,  # 1 multiplies each panel by its own power of ten
    alphatextpos = None,  # alpha rescale label position in panel coordinates
    ydecades = None,  # accepted for a uniform signature
    ylabel = None,  # with rescale, the single global y-axis label
    legendfontsize = None,  # legend text size
    xaxislabelsize = 16,  # horizontal-axis label size
):
    """Triangle plot of the real-space shear correlation functions.

    One panel per tomographic bin pair (i, j), lower triangle only.
    pm > 0 plots xi_plus, pm <= 0 plots xi_minus. Without xi_ref each
    curve is theta * xi * 10^4; with xi_ref each curve is the
    fractional difference xi / xi_ref - 1.

    Arguments:
      pm                   = +1 for xi_plus, -1 for xi_minus.
      xi                   = list of (theta, xi_plus, xi_minus) tuples, one
                             per curve, as the notebook xi wrapper returns
                             them: theta in arcmin, the xi arrays 3D (n_theta,
                             n_bins, n_bins).
      xi_ref               = None, or one such tuple used as the ratio
                             reference.
      param                = list of parameter values (one per curve) coloring
                             the curves and the colorbar, or None.

      marker               = list of matplotlib markers cycled across curves
                             (points instead of lines), or None for lines.
      linestyle, linewidth = lists cycled across curves, or None.
      cmap                 = colormap for the parameter sweep.
      markersize           = marker size in points, used with marker.

      ylim                 = without xi_ref, multipliers on each panel's
                             min/max; with it, the band around 1 (drawn as
                             ylim - 1), or one such [lo, hi] band per row (a
                             list of n_bins pairs, ylim[j] for row j): each
                             row then keeps its own y-range.
      yaxislabelsize       = font size in points of the y-axis label.
      yaxisticklabelsize   = font size in points of the y-axis tick numbers.
      xaxisticklabelsize   = font size in points of the x-axis tick numbers.
      thetashow            = x-axis range in arcmin.
      rescale              = 1 multiplies each panel by its own power of ten,
                             chosen so the rescaled maximum lands in [1, 10):
                             every panel then shares one y-range and the
                             panels are glued together, with the factor alpha
                             annotated inside each panel and one global y
                             label. Ignored with xi_ref. None keeps per-panel
                             ranges (default: None).
      alphatextpos         = axes-fraction (x, y) anchoring the left edge of
                             the alpha annotation.
      ydecades             = accepted for a uniform signature; the xi panels
                             are linear, so it has no effect here.
      ylabel               = with rescale, the single global y-axis label;
                             None picks the theta xi_pm 10^4 label with an
                             alpha prefix, following pm (default: None).
      xaxislabelsize       = font size in points of the x-axis label.

      colorbarlabel        = colorbar label (LaTeX string), or None.
      colorbarshrink       = scale factor for the colorbar length.
      legend               = one label per curve, or None.
      legendloc            = None puts the legend inside the empty upper
                             triangle; an (x, y) pair in figure fractions
                             places its lower-left corner anywhere
                             (default: None).
      colorbar             = None suppresses the colorbar even with param set.
      legendfontsize       = entry font size in points; None follows
                             matplotlib's legend.fontsize rcParam.

      bintextpos           = two axes-fraction (x, y) positions of the bin
                             label, one for xi_plus and one for xi_minus:
                             [[x_plus, y_plus], [x_minus, y_minus]].
      bintextsize          = text size of the bin annotations.
      figsize              = figure dimensions in inches.
      show                 = 1 draws the figure; None returns (fig, axes).
      wspace               = horizontal space between neighboring panels.
      hspace               = vertical space between neighboring panels.

    Returns:
      0 on malformed input (a printed message names the problem),
      None after drawing, or (fig, axes) when show is None.
    """

    if ylim is None:
        ylim = [0.88,1.12]
    if bintextpos is None:
        bintextpos = [[0.8, 0.875],[0.2,0.875]]
    if thetashow is None:
        thetashow = [3,250]
    if alphatextpos is None:
        alphatextpos = [0.05, 0.12]

    if 0 == len(xi):
        print("Bad Input (xi: at least one curve is required)")
        return 0
    if not _curve_labels_match(
        nentry=len(xi),
        param=param,
        legend=legend,
    ):
        return 0
    for theta_entry, xip_entry, xim_entry in xi:
        if np.shape(xip_entry) != np.shape(xim_entry):
            print(f"Bad Input (xi: plus shape {np.shape(xip_entry)} and minus shape "
                  f"{np.shape(xim_entry)} differ; use matching arrays)")
            return 0
        if np.shape(xip_entry) != np.shape(xi[0][1]) or len(theta_entry) != len(xi[0][0]):
            print("Bad Input (xi: shapes or theta lengths differ; match bins)")
            return 0
    if xi_ref is not None:
        theta_ref, xip_ref, xim_ref = xi_ref
        if (np.shape(xip_ref) != np.shape(xi[0][1])
                or np.shape(xim_ref) != np.shape(xi[0][2])):
            print("Bad Input (xi_ref: reference shape differs; use matching bins)")
            return 0
        if any(not np.array_equal(t, theta_ref) for t, _, _ in xi):
            print("Bad Input (theta: curve and reference grids differ; use one grid)")
            return 0

    
    # unpack the first curve's tuple to size the panels; every other
    # entry must share the same theta grid and bin count
    (
        theta,
        xip,
        xim,
    ) = xi[0]
    (
        ntheta,
        ntomo,
        ntomo2,
    ) = xip.shape

    if ntomo != ntomo2:
        print("Bad Input (ntomo)")
        return 0
            
    if ntheta != len(theta):
        print("Bad Input (theta)")
        return 0

    # with a reference, ylim may hold one band per row of panels
    rowylim = not (xi_ref is None) and 2 == np.ndim(ylim)
    if rowylim and len(ylim) != ntomo:
        print("Bad Input (ylim)")
        return 0

    # rescale=1: alpha[i,j] holds the log10 of the per-panel factor;
    # multiplied in, every panel's maximum lands in [1, 10), so one
    # common y-range (yglued) serves the whole glued grid. The
    # plotted quantity is theta xi 10^4 on a linear scale, so
    # ydecades does not apply here (kept for a uniform signature).
    rescale = None if not (xi_ref is None) else rescale
    alpha = np.zeros((ntomo, ntomo))
    if not (rescale is None):
        panlo, panhi = [], []
        for i in range(ntomo):
            for j in range(i, ntomo):
                D = [
                    theta*(xip if 0 < pm else xim)[:,i,j]*10**4
                    for (
                        theta,
                        xip,
                        xim,
                    ) in xi
                ]
                pmax = max(np.max(np.abs(d)) for d in D)
                if 0 == pmax:
                    continue
                alpha[i,j] = -np.floor(np.log10(pmax))
                panlo.append(min(np.min(d) for d in D)*10.0**alpha[i,j])
                panhi.append(pmax*10.0**alpha[i,j])
        if not panhi:
            print("Bad Input (rescale: every panel is zero; supply a nonzero curve)")
            return 0
        lower = np.min(panlo)
        yglued = [
            (ylim[1] if lower < 0 else ylim[0])*lower,
            ylim[1]*np.max(panhi),
        ]

    # sharex/sharey tie the panels' axis limits together; the glued
    # branch also zeroes wspace and hspace, the gaps between panels,
    # so neighbors touch edge to edge (see the module docstring)
    if not _styles_valid(marker, linestyle, linewidth):
        return 0

    if xi_ref is None and rescale is None:
        fig, axes = plt.subplots(
            nrows = ntomo,
            ncols = ntomo,
            figsize = figsize,
            sharex = True,
            sharey = False,
            squeeze = False,
            gridspec_kw = {'wspace': wspace, 'hspace': hspace},
        )
    else:
        fig, axes = plt.subplots(
            nrows = ntomo,
            ncols = ntomo,
            figsize = figsize,
            sharex = True,
            sharey = "row" if rowylim else True,
            squeeze = False,
            gridspec_kw = {'wspace': 0.0, 'hspace': 0.0},
        )

    # Parameter values determine curve colors even when no bar is drawn.
    curvecolor = _entry_colors(len(xi), param, cmap)

    if param is not None and colorbar is not None:
        # the colorbar is not read off the plotted lines: it is drawn
        # from a ScalarMappable, a bare description of "this colormap
        # spans these values", with Normalize mapping the parameter
        # range onto the colormap's 0..1 axis; the curves use the same
        # colormap, so bar and line colors agree
        cb = fig.colorbar(
            matplotlib.cm.ScalarMappable(
                norm = matplotlib.colors.Normalize(np.min(param), np.max(param)),
                cmap = cmap,
            ),
            ax = axes.ravel().tolist(),
            orientation = 'vertical',
            aspect = 50,
            pad = -0.16,
            shrink = colorbarshrink,
        )
        if not (colorbarlabel is None):
            cb.set_label(
                label = colorbarlabel,
                size = 20,
                weight = 'bold',
                labelpad = 2,
            )
        # with a colorbar each curve takes the color the bar shows at
        # its own param value (to_rgba applies the bar's normalization
        # and colormap), so curve and bar agree for a sweep of any
        # length and for unevenly spaced values
        curvecolor = _entry_colors(len(xi), param, cmap, cb)

    markers, linestyles, linewidths = _line_styles(marker, linestyle, linewidth)
        
    # axes is the 2D array of panels plt.subplots returned; [j, i]
    # is row j, column i, and the upper triangle is switched off
    for i in range(ntomo):
        for j in range(ntomo):
            if i>j:                
                axes[j,i].axis('off')
            else:
                # collect each curve's extremes in this panel: without rescale
                # the per-panel y-range is [ylim[0]*min, ylim[1]*max]
                ximin = []
                ximax = []
                for (
                    theta,
                    xip,
                    xim,
                ) in xi:
                    if 0 < pm:
                        ximin.append(np.min(theta*xip[:,i,j]*10**4))
                        ximax.append(np.max(theta*xip[:,i,j]*10**4))
                    else:
                        ximin.append(np.min(theta*xim[:,i,j]*10**4))
                        ximax.append(np.max(theta*xim[:,i,j]*10**4))
                        
                axes[j,i].set_xlim(thetashow)
                
                if xi_ref is None:
                    if not (rescale is None):
                        axes[j,i].set_ylim(yglued)
                    else:
                        axes[j,i].set_ylim(
                            _padded_limits(ximin, ximax, ylim, log_axis=False),
                        )
                else:
                    # with a reference every curve is value/reference - 1, so ylim
                    # (multipliers around 1) is drawn as the band ylim - 1 around 0
                    tmp = np.array(ylim[j] if rowylim else ylim) - 1
                    axes[j,i].set_ylim(tmp.tolist())
                axes[j,i].set_xscale('log')
                axes[j,i].set_yscale('linear')

                if 0 == i:
                    if xi_ref is None:
                        # with rescale the y label is global: one fig.supylabel
                        if not (rescale is None):
                            pass
                        elif 0 < pm:
                            axes[j,i].set_ylabel(
                                r"$\theta \xi_{+} \times 10^4$",
                                fontsize=yaxislabelsize,
                            )
                        else:
                            axes[j,i].set_ylabel(
                                r"$\theta \xi_{-} \times 10^4$",
                                fontsize=yaxislabelsize,
                            )
                    else:
                        if 0 < pm:
                            axes[j,i].set_ylabel(
                                r"frac. diff. ($\xi_{+})$",
                                fontsize=yaxislabelsize,
                            )
                        else:
                            axes[j,i].set_ylabel(
                                r"frac. diff. ($\xi_{-})$",
                                fontsize=yaxislabelsize,
                            )

                if j == ntomo-1:
                    axes[j,i].set_xlabel(r"$\theta$ [arcmin]", fontsize=xaxislabelsize)
                for item in (axes[j,i].get_yticklabels()):
                    item.set_fontsize(yaxisticklabelsize)
                for item in (axes[j,i].get_xticklabels()):
                    item.set_fontsize(xaxisticklabelsize)

                # transform=transAxes puts the text in panel fractions:
                # (0, 0) is the panel's lower-left corner, (1, 1) its
                # upper-right; xi_plus and xi_minus carry their own
                # positions in the nested bintextpos list
                if 0 < pm:
                    axes[j,i].text(
                        bintextpos[0][0],
                        bintextpos[0][1],
                        "$(" +  str(i+1) + "," +  str(j+1) + ")$",
                        horizontalalignment='center',
                        verticalalignment='center',
                        fontsize=bintextsize,
                        transform=axes[j,i].transAxes,
                    )
                else:
                    axes[j,i].text(
                        bintextpos[1][0],
                        bintextpos[1][1],
                        "$(" +  str(i+1) + "," +  str(j+1) + ")$",
                        horizontalalignment='center',
                        verticalalignment='center',
                        fontsize=bintextsize,
                        transform=axes[j,i].transAxes,
                    )

                if not (rescale is None):
                    expo = int(alpha[i,j])
                    axes[j,i].text(
                        alphatextpos[0],
                        alphatextpos[1],
                        "$\\alpha=1$" if 0 == expo else f"$\\alpha=10^{{{expo}}}$",
                        horizontalalignment = 'left',
                        verticalalignment = 'center',
                        fontsize = bintextsize,
                        transform = axes[j,i].transAxes,
                    )

                # 10**alpha = 1 unless rescale is on for this panel
                fac = 10.0**alpha[i,j]

                if xi_ref is None:
                    for x, (
                        theta,
                        xip,
                        xim,
                    ) in enumerate(xi):
                        if 0 < pm:
                            if marker is None:
                                axes[j,i].plot(
                                    theta,
                                    theta*xip[:,i,j]*10**4*fac,
                                    color=curvecolor[x],
                                    linewidth=linewidths[x % len(linewidths)],
                                    linestyle=linestyles[x % len(linestyles)],
                                )
                            else:
                                axes[j,i].plot(
                                    theta,
                                    theta*xip[:,i,j]*10**4*fac,
                                    color=curvecolor[x],
                                    markerfacecolor='None',
                                    marker=markers[x % len(markers)],
                                    markeredgecolor=curvecolor[x],
                                    linestyle='None',
                                    markersize=markersize,
                                )
                        else:
                            if marker is None:   
                                axes[j,i].plot(
                                    theta,
                                    theta*xim[:,i,j]*10**4*fac,
                                    color=curvecolor[x],
                                    linewidth=linewidths[x % len(linewidths)],
                                    linestyle=linestyles[x % len(linestyles)],
                                )
                            else:
                                axes[j,i].plot(
                                    theta,
                                    theta*xim[:,i,j]*10**4*fac,
                                    color=curvecolor[x],
                                    markerfacecolor='None',
                                    marker=markers[x % len(markers)],
                                    markeredgecolor=curvecolor[x],
                                    linestyle='None',
                                    markersize=markersize,
                                )
                else:
                    (
                        theta_ref,
                        xip_ref,
                        xim_ref,
                    ) = xi_ref
                    for x, (
                        theta,
                        xip,
                        xim,
                    ) in enumerate(xi):
                        if 0 < pm:
                            if marker is None:
                                axes[j,i].plot(
                                    theta,
                                    xip[:,i,j]/xip_ref[:,i,j]-1.0,
                                    color=curvecolor[x],
                                    linewidth=linewidths[x % len(linewidths)],
                                    linestyle=linestyles[x % len(linestyles)],
                                )
                            else:
                                axes[j,i].plot(
                                    theta,
                                    xip[:,i,j]/xip_ref[:,i,j]-1.0,
                                    color=curvecolor[x],
                                    markerfacecolor='None',
                                    marker=markers[x % len(markers)],
                                    markeredgecolor=curvecolor[x],
                                    linestyle='None',
                                    markersize=markersize,
                                )
                        else:
                            if marker is None:   
                                lines = axes[j,i].plot(
                                    theta,
                                    xim[:,i,j]/xim_ref[:,i,j]-1.0,
                                    color=curvecolor[x],
                                    linewidth=linewidths[x % len(linewidths)],
                                    linestyle=linestyles[x % len(linestyles)],
                                )
                            else:
                                axes[j,i].plot(
                                    theta,
                                    xim[:,i,j]/xim_ref[:,i,j]-1.0,
                                    color=curvecolor[x],
                                    markerfacecolor='None',
                                    marker=markers[x % len(markers)],
                                    markeredgecolor=curvecolor[x],
                                    linestyle='None',
                                    markersize=markersize,
                                )
    if not (rescale is None):
        _hide_glued_edge_ticklabels(
            [
                (
                    axes[j,0],
                    j == ntomo-1,
                    0 == j,
                )
                for j in range(ntomo)
            ],
            yglued[0],
            yglued[1],
            log = False,
        )
        if ylabel is None:
            ylabel = (r"$\alpha\,\theta \xi_{+} \times 10^4$" if 0 < pm
                      else r"$\alpha\,\theta \xi_{-} \times 10^4$")
        _glued_supylabel(
            fig,
            axes[:,0],
            ylabel,
            yaxislabelsize,
        )

    if not (xi_ref is None):
        # the ratio triangle is glued too: same boundary-label
        # pruning, on the shared linear range ylim - 1
        if rowylim:
            for j in range(ntomo):
                _hide_glued_edge_ticklabels(
                    [(
                        axes[j,0],
                        j == ntomo-1,
                        0 == j,
                    )],
                    ylim[j][0]-1.0,
                    ylim[j][1]-1.0,
                    log = False,
                )
        else:
            _hide_glued_edge_ticklabels(
                [
                    (
                        axes[j,0],
                        j == ntomo-1,
                        0 == j,
                    )
                    for j in range(ntomo)
                ],
                ylim[0]-1.0,
                ylim[1]-1.0,
                log = False,
            )

    if not (legend is None):
        # legendloc None (the default) puts the legend inside the
        # empty upper triangle; an (x, y) pair places it anywhere
        fig.legend(
            legend,
            loc=(0.6, 0.78) if legendloc is None else legendloc,
            ncols=2 if legendloc is None and 4 < len(legend) else 1,
            fontsize=legendfontsize,
            borderpad=0.1,
            handletextpad=0.4,
            handlelength=1.5,
            columnspacing=0.35,
            scatteryoffsets=[0],
            frameon=False,
        )
    _place_shear_labels(fig)
    if show is None:
        return (fig, axes)
    fig.show(warn=False)


def plot_C_gs_tomo_limber(
    ell,  # 1D array of multipoles, shared by every C_gs entry
    C_gs,  # list of 3D arrays (n_ell, n_lens, n_source), one per curve
    C_gs_ref = None,  # None, or one 3D array used as the ratio reference
    param = None,  # parameter values indexing the plotted curves
    colorbarlabel = None,  # text labeling the parameter colorbar
    lmin = 30,  # minimum multipole shown
    lmax = 1500,  # maximum multipole shown
    cmap = 'gist_rainbow',  # colormap for the parameter sweep
    ylim = None,  # limits on the displayed vertical coordinate
    linestyle = None,  # line styles for the curves
    linewidth = None,  # line widths for the curves
    legend = None,  # curve labels used in the legend
    legendloc = None,  # None (the default) lays the legend right above the panels
    yaxislabelsize = 16,  # vertical-axis label size
    yaxisticklabelsize = 10,  # vertical-axis tick label size
    xaxisticklabelsize = 20,  # horizontal-axis tick label size
    bintextpos = None,  # position of the bin annotation in panel coordinates
    bintextsize = 15,  # text size of the bin annotations
    figsize = (20, 12),  # figure dimensions in inches
    show = 1,  # 1 draws the figure; None returns (fig, axes)
    colorbar=1,  # None suppresses the colorbar even with param set
    colorbarshrink = 0.5,  # scale factor for the colorbar length
    marker = None,  # marker symbols for the plotted curves
    markersize = 3,  # marker size for the plotted samples
    rescale = None,  # 1 multiplies each panel by its own power of ten
    alphatextpos = None,  # alpha rescale label position in panel coordinates
    ydecades = 4,  # with rescale, cap on the shared y-range in decades
    ylabel = r"$\alpha\,|C_{\ell}^{gs}|$",  # with rescale, the single global y-axis label of the glued grid
    legendfontsize = None,  # legend text size
    xaxislabelsize = 16,  # horizontal-axis label size
):
    """Panel grid of galaxy-galaxy lensing angular power spectra.

    One panel per (lens, source) bin pair: rows are source bins,
    columns are lens bins, and the panel label reads (lens, source).
    Without C_gs_ref each curve is the magnitude |C_ell| (no
    ell(ell+1)/2 pi factor) on a log scale, the convention of
    plot_gammat_tomo_limber and the cluster plotters and what the
    default axis labels read: where magnification drives C_gs
    negative the curve stays visible, with a dip at each sign
    crossing (the sign itself is not shown). With C_gs_ref each
    curve is the fractional difference C / C_ref - 1 of the signed
    spectra.

    Arguments:
      ell                = 1D array of multipoles, shared by every C_gs entry.
      C_gs               = list of 3D arrays (n_ell, n_lens, n_source), one
                           per curve.
      C_gs_ref           = None, or one 3D array used as the ratio reference.
      param              = list of parameter values (one per curve) coloring
                           the curves and the colorbar, or None.

      cmap               = colormap for the parameter sweep.
      linestyle          = list of line styles cycled across curves, or None.
      linewidth          = list of line widths cycled across curves, or None.
      marker             = point markers drawn instead of lines: a list cycled
                           across curves, at markersize points.
      markersize         = marker size in points of the point markers.

      lmin               = minimum multipole shown.
      lmax               = maximum multipole shown.
      ylim               = without C_gs_ref, multipliers on each panel's
                           min/max; with it, the band around 1 (drawn as ylim
                           - 1).
      yaxislabelsize     = font size in points of the y-axis label.
      yaxisticklabelsize = font size in points of the y-axis tick numbers.
      xaxisticklabelsize = font size in points of the x-axis tick numbers.
      rescale            = 1 multiplies each panel by its own power of ten,
                           chosen so the rescaled maximum lands in [1, 10):
                           every panel then shares one y-range, interior y
                           axes disappear and the panels are glued together,
                           with the factor alpha annotated inside each panel
                           and the y-axis label reading alpha |C^gs|. Ignored
                           with C_gs_ref (already dimensionless and shared).
                           None keeps per-panel y-ranges (default: None).
      alphatextpos       = axes-fraction (x, y) anchoring the left edge of the
                           alpha annotation.
      ydecades           = with rescale, cap on how many decades the shared
                           y-range extends below its ceiling: deep |C| dips at
                           sign crossings otherwise drag the common floor down
                           and compress every panel. None keeps the full union
                           of the panel ranges (default: 4).
      ylabel             = with rescale, the single global y-axis label of the
                           glued grid (drawn once with fig.supylabel).
      xaxislabelsize     = font size in points of the x-axis label.

      colorbarlabel      = colorbar label (LaTeX string), or None.
      legend             = one label per curve, or None.
      legendloc          = None lays the legend right above the panels,
                           centered on them, with up to four entries per row;
                           an (x, y) pair in figure fractions places its
                           lower-left corner anywhere (default: None).
      colorbar           = None suppresses the colorbar even with param set.
      colorbarshrink     = scale factor for the colorbar length.
      legendfontsize     = entry font size in points; None follows
                           matplotlib's legend.fontsize rcParam.

      bintextpos         = position of the bin annotation in panel
                           coordinates.
      bintextsize        = text size of the bin annotations.
      figsize            = figure dimensions in inches.
      show               = 1 draws the figure; None returns (fig, axes).

    Returns:
      0 on malformed input (a printed message names the problem),
      None after drawing, or (fig, axes) when show is None.
    """

    if ylim is None:
        ylim = [0.75,1.25]
    if bintextpos is None:
        bintextpos = [0.2, 0.85]
    if alphatextpos is None:
        alphatextpos = [0.05, 0.12]

    if 0 == len(C_gs):
        print("Bad Input (C_gs: at least one curve is required)")
        return 0
    if any(np.shape(curve) != np.shape(C_gs[0]) for curve in C_gs):
        print("Bad Input (C_gs: curve shapes differ; use matching bins)")
        return 0
    if not _curve_labels_match(
        nentry=len(C_gs),
        param=param,
        legend=legend,
    ):
        return 0


    (
        nell,
        nlens,
        nsource,
    ) = C_gs[0].shape
    if nell != len(ell):
        print("Bad Input (number of ell)")
        return 0
    
    if not (C_gs_ref is None):
        (
            nell2,
            nlens2,
            nsource2,
        ) = C_gs_ref.shape
        if (nlens != nlens2) or (nell != nell2) or (nsource != nsource2):
            print("Bad Input")
            print(f"Nlens = {nlens}, Nlens_REF = {nlens2}")
            print(f"Nsource = {nsource}, Nsource_REF = {nsource2}")
            print(f"Nell = {nell}, Nell_REF = {nell2}")
            return 0   

    # rescale=1: alpha[i,j] holds the log10 of the per-panel factor;
    # multiplied in, every panel's maximum lands in [1, 10), so one
    # common y-range (yglued) serves the whole glued grid. Panels
    # zeroed by init_ggl_exclude keep alpha = 0 and are skipped.
    rescale = None if not (C_gs_ref is None) else rescale
    alpha = np.zeros((nlens, nsource))
    if not (rescale is None):
        panlo, panhi = [], []
        for i in range(nlens):
            for j in range(nsource):
                pmax = max(np.max(np.abs(Cl[:,i,j])) for Cl in C_gs)
                if 0 == pmax:
                    continue
                alpha[i,j] = -np.floor(np.log10(pmax))
                # the glued floor only counts positive minima: a curve
                # touching zero cannot set a log-axis lower limit
                lo = min(np.min(np.abs(Cl[:,i,j])) for Cl in C_gs)*10.0**alpha[i,j]
                if 0 < lo:
                    panlo.append(lo)
                panhi.append(pmax*10.0**alpha[i,j])
        if not panhi:
            print("Bad Input (rescale: every panel is zero; supply a nonzero curve)")
            return 0
        yglued = [ylim[0]*np.min(panlo if panlo else panhi), ylim[1]*np.max(panhi)]
        if not (ydecades is None):
            yglued[0] = max(yglued[0], yglued[1]/10.0**ydecades)

    # sharex/sharey tie the panels' axis limits together; the glued
    # branch also zeroes wspace and hspace, the gaps between panels,
    # so neighbors touch edge to edge (see the module docstring)
    if not _styles_valid(marker, linestyle, linewidth):
        return 0

    if C_gs_ref is None and rescale is None:
        fig, axes = plt.subplots(
            nrows = nsource,
            ncols = nlens,
            figsize = figsize,
            sharex = True,
            sharey = False,
            squeeze = False,
            gridspec_kw = {'wspace': 0.275, 'hspace': 0.135},
        )
    else:
        fig, axes = plt.subplots(
            nrows = nsource,
            ncols = nlens,
            figsize = figsize,
            sharex = True,
            sharey = True,
            squeeze = False,
            gridspec_kw = {'wspace': 0, 'hspace': 0},
        )

    # Parameter values determine curve colors even when no bar is drawn.
    curvecolor = _entry_colors(len(C_gs), param, cmap)
    
    if param is not None and colorbar is not None:
        # the colorbar is not read off the plotted lines: it is drawn
        # from a ScalarMappable, a bare description of "this colormap
        # spans these values", with Normalize mapping the parameter
        # range onto the colormap's 0..1 axis; the curves use the same
        # colormap, so bar and line colors agree
        cb = fig.colorbar(
            matplotlib.cm.ScalarMappable(
                norm = matplotlib.colors.Normalize(np.min(param), np.max(param)),
                cmap = cmap,
            ),
            ax = axes.ravel().tolist(),
            orientation = 'vertical',
            aspect = 50,
            pad = 0.03,
            shrink = colorbarshrink,
        )
        if not (colorbarlabel is None):
            cb.set_label(
                label = colorbarlabel,
                size = 20,
                weight = 'bold',
                labelpad = 2,
            )
        # with a colorbar each curve takes the color the bar shows at
        # its own param value (to_rgba applies the bar's normalization
        # and colormap), so curve and bar agree for a sweep of any
        # length and for unevenly spaced values
        curvecolor = _entry_colors(len(C_gs), param, cmap, cb)

    markers, linestyles, linewidths = _line_styles(marker, linestyle, linewidth)
    
    # axes[j,i] is the panel at row j (source bin) and column i
    # (lens bin): every (lens, source) pair gets one panel
    for i in range(nlens):
        for j in range(nsource):
            # collect each curve's extremes in this panel: without rescale
            # the per-panel y-range is [ylim[0]*min, ylim[1]*max]
            clmin = []
            clmax = []
            for Cl in C_gs:
                tmp = np.abs(Cl[:,i,j])
                clmin.append(_positive_minimum(tmp))
                clmax.append(np.max(tmp))
 
            axes[j,i].set_xlim([lmin, lmax])
            
            # (lens, source) pairs dropped via init_ggl_exclude come back as
            # identically zero: such panels get an "excluded" placeholder,
            # since zeros can be neither log scaled nor used as a ratio ref.
            # (all(...) over a generator is True only when every curve
            # in the panel is identically zero)
            excluded = all(not np.any(Cl[:,i,j]) for Cl in C_gs)
            if not (C_gs_ref is None):
                excluded = excluded or not np.any(C_gs_ref[:,i,j])

            if C_gs_ref is None:
                if not (rescale is None):
                    axes[j,i].set_ylim(yglued)
                    axes[j,i].set_yscale('log')
                elif excluded:
                    axes[j,i].set_yticks([])
                else:
                    limits = _padded_limits(clmin, clmax, ylim)
                    if limits is None:
                        print("Bad Input (panel values: require a positive value for log scale)")
                        plt.close(fig)
                        return 0
                    axes[j,i].set_ylim(limits)
                    axes[j,i].set_yscale('log')
            else:
                # with a reference every curve is value/reference - 1, so ylim
                # (multipliers around 1) is drawn as the band ylim - 1 around 0
                tmp = np.array(ylim) - 1
                axes[j,i].set_ylim(tmp.tolist())
                axes[j,i].set_yscale('linear')

            axes[j,i].set_xscale('log')

            if 0 == i:
                if C_gs_ref is None:
                    # with rescale the y label is global: one fig.supylabel
                    if rescale is None:
                        axes[j,i].set_ylabel(
                            r"$|C_{\ell}^{gs}|$",
                            fontsize=yaxislabelsize,
                        )
                else:
                    axes[j,i].set_ylabel("frac. diff.", fontsize=yaxislabelsize)
            for item in (axes[j,i].get_yticklabels()):
                item.set_fontsize(yaxisticklabelsize)
            for item in (axes[j,i].get_xticklabels()):
                item.set_fontsize(xaxisticklabelsize)
            
            if j == nsource-1:
                axes[j,i].set_xlabel(r"$\ell$", fontsize=xaxislabelsize)
            
            # transform=transAxes puts the text in panel fractions: (0, 0)
            # is the panel's lower-left corner, (1, 1) its upper-right
            axes[j,i].text(
                bintextpos[0],
                bintextpos[1],
                "$(" +  str(i+1) + "," +  str(j+1) + ")$",
                horizontalalignment = 'center',
                verticalalignment = 'center',
                fontsize = bintextsize,
                transform = axes[j,i].transAxes,
            )
            
            if excluded:
                axes[j,i].text(
                    0.5,
                    0.5,
                    "excluded",
                    horizontalalignment = 'center',
                    verticalalignment = 'center',
                    fontsize = bintextsize,
                    transform = axes[j,i].transAxes,
                )
                continue

            if not (rescale is None):
                expo = int(alpha[i,j])
                axes[j,i].text(
                    alphatextpos[0],
                    alphatextpos[1],
                    "$\\alpha=1$" if 0 == expo else f"$\\alpha=10^{{{expo}}}$",
                    horizontalalignment = 'left',
                    verticalalignment = 'center',
                    fontsize = bintextsize,
                    transform = axes[j,i].transAxes,
                )

            for x, Cl in enumerate(C_gs):
                if C_gs_ref is None:
                    # 10**alpha = 1 unless rescale is on for this panel.
                    # The magnitude is drawn (docstring): a log axis
                    # cannot show the sign, so a sign crossing appears
                    # as a dip of |C| instead of a gap in the curve.
                    tmp = np.abs(Cl[:,i,j]) * 10.0**alpha[i,j]
                else:
                    tmp = Cl[:,i,j] / C_gs_ref[:,i,j] - 1
                if marker is None:
                    axes[j,i].plot(
                        ell,
                        tmp,
                        color=curvecolor[x],
                        linewidth=linewidths[x % len(linewidths)],
                        linestyle=linestyles[x % len(linestyles)],
                    )
                else:
                    axes[j,i].plot(
                        ell,
                        tmp,
                        color=curvecolor[x],
                        markerfacecolor='None',
                        marker=markers[x % len(markers)],
                        markeredgecolor=curvecolor[x],
                        linestyle='None',
                        markersize=markersize,
                    )

    if not (rescale is None):
        # the minus sign otherwise staggers the stacked y numbers
        _align_log_ticklabels(axes[:,0])
        _hide_glued_edge_ticklabels(
            [
                (
                    axes[j,0],
                    j == nsource-1,
                    0 == j,
                )
                for j in range(nsource)
            ],
            yglued[0],
            yglued[1],
        )
        _glued_supylabel(
            fig,
            axes[:,0],
            ylabel,
            yaxislabelsize,
        )

    if not (C_gs_ref is None):
        # the ratio grid is glued too: same boundary-label pruning,
        # on the shared linear range ylim - 1
        _hide_glued_edge_ticklabels(
            [
                (
                    axes[j,0],
                    j == nsource-1,
                    0 == j,
                )
                for j in range(nsource)
            ],
            ylim[0]-1.0,
            ylim[1]-1.0,
            log = False,
        )

    if not (legend is None):
        # legendloc None (the default) lays the entries, up to four
        # per row, right above the panels, centered on their measured
        # span: np.ravel flattens the axes array into one flat list,
        # get_position returns each panel's box in figure fractions,
        # and bbox_to_anchor pins the legend's lower-center point
        if legendloc is None:
            pos = [a.get_position() for a in np.ravel(axes)]
            cx = 0.5*(min(q.x0 for q in pos) + max(q.x1 for q in pos))
            ty = max(q.y1 for q in pos)
            legendloc = "lower center"
            legendanchor = (cx, ty + 0.008)
            ncols = min(len(legend), 4)
        else:
            legendanchor = None
            ncols = 1
        fig.legend(
            legend,
            loc=legendloc,
            bbox_to_anchor=legendanchor,
            ncols=ncols,
            fontsize=legendfontsize,
            borderpad=0.1,
            handletextpad=0.4,
            handlelength=1.5,
            columnspacing=0.35,
            scatteryoffsets=[0],
            frameon=False,
        )

    if not (show is None):
        fig.show(warn=False)
    else:
        return (fig, axes)


def plot_C_gg_tomo(
    ell,  # 1D array of multipoles, shared by every C_gg entry
    C_gg,  # list of 3D arrays (n_ell, n_lens, n_lens), one per curve
    C_gg_ref = None,  # None, or one 3D array used as the ratio reference
    param = None,  # parameter values indexing the plotted curves
    colorbarlabel = None,  # text labeling the parameter colorbar
    lmin = 30,  # minimum multipole shown
    lmax = 1500,  # maximum multipole shown
    cmap = 'gist_rainbow',  # colormap for the parameter sweep
    ylim = None,  # limits on the displayed vertical coordinate
    linestyle = None,  # line styles for the curves
    linewidth = None,  # line widths for the curves
    legend = None,  # curve labels used in the legend
    legendloc = None,  # None (the default) lays the legend right above the panels
    yaxislabelsize = 16,  # vertical-axis label size
    yaxisticklabelsize = 10,  # vertical-axis tick label size
    xaxisticklabelsize = 20,  # horizontal-axis tick label size
    bintextpos = None,  # position of the bin annotation in panel coordinates
    bintextsize = 15,  # text size of the bin annotations
    figsize = (20, 12),  # figure dimensions in inches
    show = 1,  # 1 draws the figure; None returns (fig, axes)
    forcelinearyscale=False,  # use a linear vertical axis
    overwriteylabel=None,  # y-axis label replacing the default
    forcelinearxscale=False,  # use a linear horizontal axis
    marker = None,  # marker symbols for the plotted curves
    markersize=3,  # marker size for the plotted samples
    colorbar=1,  # None suppresses the colorbar even with param set
    colorbarshrink = 1.0,  # scale factor for the colorbar length
    rescale = None,  # 1 multiplies each panel by its own power of ten
    alphatextpos = None,  # alpha rescale label position in panel coordinates
    ydecades = 4,  # with rescale, cap on the shared y-range in decades
    ylabel = r"$\alpha\,C_{\ell}^{gg}$",  # with rescale, the single global y-axis label of the glued row
    legendfontsize = None,  # legend text size
    xaxislabelsize = 16,  # horizontal-axis label size
):
    """One panel per lens bin of galaxy-clustering angular spectra.

    The panels show the auto-correlation C_gg of each lens bin.
    Without C_gg_ref each curve is C_ell itself (no ell(ell+1)/2 pi
    factor) on a log scale, linear with forcelinearyscale; with
    C_gg_ref each curve is the fractional difference C / C_ref - 1.

    Arguments:
      ell                = 1D array of multipoles, shared by every C_gg entry.
      C_gg               = list of 3D arrays (n_ell, n_lens, n_lens), one per
                           curve; the panels read the diagonal.
      C_gg_ref           = None, or one 3D array used as the ratio reference.
      param              = list of parameter values (one per curve) coloring
                           the curves and the colorbar, or None.

      cmap               = colormap for the parameter sweep.
      linestyle          = list of line styles cycled across curves, or None.
      linewidth          = list of line widths cycled across curves, or None.
      marker             = point markers drawn instead of lines: a list cycled
                           across curves, at markersize points.
      markersize         = marker size in points of the point markers.

      lmin               = minimum multipole shown.
      lmax               = maximum multipole shown.
      ylim               = without C_gg_ref, multipliers on each panel's
                           min/max; with it, the band around 1 (drawn as ylim
                           - 1).
      yaxislabelsize     = font size in points of the y-axis label.
      yaxisticklabelsize = font size in points of the y-axis tick numbers.
      xaxisticklabelsize = font size in points of the x-axis tick numbers.
      forcelinearyscale, forcelinearxscale = True switches that axis to linear
          even without a reference.
      overwriteylabel    = y-axis label replacing the default.
      rescale            = 1 multiplies each panel by its own power of ten,
                           chosen so the rescaled maximum lands in [1, 10):
                           the row then shares one y-range and is glued, with
                           the factor alpha annotated inside each panel and
                           one global y label (ylabel, or overwriteylabel when
                           given). Ignored with C_gg_ref. None keeps per-panel
                           y-ranges (default: None).
      alphatextpos       = axes-fraction (x, y) anchoring the left edge of the
                           alpha annotation.
      ydecades           = with rescale, cap on how many decades the shared
                           y-range extends below its ceiling. None keeps the
                           full union of the panel ranges (default: 4).
      ylabel             = with rescale, the single global y-axis label of the
                           glued row (drawn once with fig.supylabel).
      xaxislabelsize     = font size in points of the x-axis label.

      colorbarlabel      = colorbar label (LaTeX string), or None.
      legend             = one label per curve, or None.
      legendloc          = None lays the legend right above the panels,
                           centered on them, with up to four entries per row;
                           an (x, y) pair in figure fractions places its
                           lower-left corner anywhere (default: None).
      colorbar           = None suppresses the colorbar even with param set.
      colorbarshrink     = scale factor for the colorbar length.
      legendfontsize     = entry font size in points; None follows
                           matplotlib's legend.fontsize rcParam.

      bintextpos         = position of the bin annotation in panel
                           coordinates.
      bintextsize        = text size of the bin annotations.
      figsize            = figure dimensions in inches.
      show               = 1 draws the figure; None returns (fig, axes).

    Returns:
      0 on malformed input (a printed message names the problem),
      None after drawing, or (fig, axes) when show is None.
    """

    if ylim is None:
        ylim = [0.75,1.25]
    if bintextpos is None:
        bintextpos = [0.2, 0.85]
    if alphatextpos is None:
        alphatextpos = [0.05, 0.12]

    if 0 == len(C_gg):
        print("Bad Input (C_gg: at least one curve is required)")
        return 0
    if any(np.shape(curve) != np.shape(C_gg[0]) for curve in C_gg):
        print("Bad Input (C_gg: curve shapes differ; use matching bins)")
        return 0
    if not _curve_labels_match(
        nentry=len(C_gg),
        param=param,
        legend=legend,
    ):
        return 0


    (
        nell,
        nlens1,
        nlens2,
    ) = C_gg[0].shape
    if nlens1 != nlens2:
        print("Bad Input (number of nlens1/nlens2)")
        return 0
    if nell != len(ell):
        print("Bad Input (number of ell)")
        return 0
    if not (C_gg_ref is None):
        (
            nell2,
            nlens3,
            nlens4,
        ) = C_gg_ref.shape
        if nlens3 != nlens4:
            print("Bad Input (number of nlens3/nlens4)")
            return 0
        if (nlens1 != nlens3) or (nell != nell2):
            print("Bad Input")
            print(f"Nlens  = {nlens1}, Nlens_REF = {nlens3}")
            print(f"Nell = {nell}, Nell_REF = {nell2}")
            return 0   
    
    # rescale=1: alpha[i] holds the log10 of the per-panel factor;
    # multiplied in, every panel's maximum lands in [1, 10), so one
    # common y-range (yglued) serves the whole glued row.
    rescale = None if not (C_gg_ref is None) else rescale
    alpha = np.zeros(nlens1)
    if not (rescale is None):
        panlo, panhi = [], []
        for i in range(nlens1):
            pmax = max(np.max(np.abs(Cl[:,i,i])) for Cl in C_gg)
            if 0 == pmax:
                continue
            alpha[i] = -np.floor(np.log10(pmax))
            # the glued floor only counts positive minima: a curve
            # touching zero cannot set a log-axis lower limit
            lo = min(np.min(np.abs(Cl[:,i,i])) for Cl in C_gg)*10.0**alpha[i]
            if 0 < lo:
                panlo.append(lo)
            panhi.append(pmax*10.0**alpha[i])
        if not panhi:
            print("Bad Input (rescale: every panel is zero; supply a nonzero curve)")
            return 0
        yglued = [ylim[0]*np.min(panlo if panlo else panhi), ylim[1]*np.max(panhi)]
        if not (ydecades is None) and True != forcelinearyscale:
            yglued[0] = max(yglued[0], yglued[1]/10.0**ydecades)

    # sharex/sharey tie the panels' axis limits together; the glued
    # branch also zeroes wspace and hspace, the gaps between panels,
    # so neighbors touch edge to edge (see the module docstring)
    if not _styles_valid(marker, linestyle, linewidth):
        return 0

    if C_gg_ref is None and rescale is None:
        fig, axes = plt.subplots(
            nrows = 1,
            ncols = nlens1,
            figsize = figsize,
            sharex = True,
            sharey = False,
            squeeze = False,
            gridspec_kw = {'wspace': 0.275, 'hspace': 0.135},
        )
    else:
        fig, axes = plt.subplots(
            nrows = 1,
            ncols = nlens1,
            figsize = figsize,
            sharex = True,
            sharey = True,
            squeeze = False,
            gridspec_kw = {'wspace': 0, 'hspace': 0},
        )
    axes = axes[0,:]
    
    # Parameter values determine curve colors even when no bar is drawn.
    curvecolor = _entry_colors(len(C_gg), param, cmap)
    
    if param is not None and colorbar is not None:
        # the colorbar is not read off the plotted lines: it is drawn
        # from a ScalarMappable, a bare description of "this colormap
        # spans these values", with Normalize mapping the parameter
        # range onto the colormap's 0..1 axis; the curves use the same
        # colormap, so bar and line colors agree
        cb = fig.colorbar(
            matplotlib.cm.ScalarMappable(
                norm = matplotlib.colors.Normalize(np.min(param), np.max(param)),
                cmap = cmap,
            ),
            ax = axes.ravel().tolist(),
            orientation = 'vertical',
            aspect = 50,
            pad = 0.03,
            shrink = colorbarshrink,
        )
        if not (colorbarlabel is None):
            cb.set_label(
                label = colorbarlabel,
                size = 20,
                weight = 'bold',
                labelpad = 2,
            )
        # with a colorbar each curve takes the color the bar shows at
        # its own param value (to_rgba applies the bar's normalization
        # and colormap), so curve and bar agree for a sweep of any
        # length and for unevenly spaced values
        curvecolor = _entry_colors(len(C_gg), param, cmap, cb)

    markers, linestyles, linewidths = _line_styles(marker, linestyle, linewidth)
    
    # one panel per lens bin in a single row: axes[i] is column i,
    # and the [:,i,i] slices below read the (i, i) diagonal, the
    # auto-correlation of lens bin i with itself
    for i in range(nlens1):
        # collect each curve's extremes in this panel: without rescale
        # the per-panel y-range is [ylim[0]*min, ylim[1]*max]
        clmin = []
        positive_minima = []
        clmax = []
        for Cl in C_gg:  
            tmp = Cl[:,i,i]
            clmin.append(np.min(tmp))
            if np.any(0 < tmp):
                positive_minima.append(np.min(tmp[0 < tmp]))
            clmax.append(np.max(tmp))

        axes[i].set_xlim([lmin, lmax])
        
        if C_gg_ref is None:
            if not (rescale is None):
                axes[i].set_ylim(yglued)
                axes[i].set_yscale('log')
            else:
                limits = _padded_limits(
                    clmin if forcelinearyscale else positive_minima,
                    clmax,
                    ylim,
                    log_axis=not forcelinearyscale,
                )
                if limits is None:
                    print("Bad Input (panel values: require a positive value for log scale)")
                    plt.close(fig)
                    return 0
                axes[i].set_ylim(limits)
                axes[i].set_yscale('log')
            if True == forcelinearyscale:
                axes[i].set_yscale('linear')
        else:
            # with a reference every curve is value/reference - 1, so ylim
            # (multipliers around 1) is drawn as the band ylim - 1 around 0
            tmp = np.array(ylim) - 1
            axes[i].set_ylim(tmp.tolist())
            axes[i].set_yscale('linear')

        axes[i].set_xscale('log')
        if True == forcelinearxscale:
            axes[i].set_xscale('linear')

        if 0 == i:
            if C_gg_ref is None:
                # with rescale the y label is global: one fig.supylabel
                if rescale is None:
                    axes[i].set_ylabel(r"$C_{\ell}^{gg}$",fontsize=yaxislabelsize)
                    if not (overwriteylabel is None):
                        axes[i].set_ylabel(overwriteylabel,fontsize=yaxislabelsize)
            else:
                axes[i].set_ylabel("frac. diff.",fontsize=yaxislabelsize)
                if not (overwriteylabel is None):
                    axes[i].set_ylabel(overwriteylabel,fontsize=yaxislabelsize)
        
        for item in (axes[i].get_yticklabels()):
            item.set_fontsize(yaxisticklabelsize)
        for item in (axes[i].get_xticklabels()):
            item.set_fontsize(xaxisticklabelsize)
        
        axes[i].set_xlabel(r"$\ell$", fontsize=xaxislabelsize)
        
        # transform=transAxes puts the text in panel fractions: (0, 0)
        # is the panel's lower-left corner, (1, 1) its upper-right
        axes[i].text(
            bintextpos[0],
            bintextpos[1],
            "$(" +  str(i+1) + ")$",
            horizontalalignment = 'center',
            verticalalignment = 'center',
            fontsize = bintextsize,
            transform = axes[i].transAxes,
        )
        
        if not (rescale is None):
            expo = int(alpha[i])
            axes[i].text(
                alphatextpos[0],
                alphatextpos[1],
                "$\\alpha=1$" if 0 == expo else f"$\\alpha=10^{{{expo}}}$",
                horizontalalignment = 'left',
                verticalalignment = 'center',
                fontsize = bintextsize,
                transform = axes[i].transAxes,
            )

        for x, Cl in enumerate(C_gg):
            if C_gg_ref is None:
                # 10**alpha = 1 unless rescale is on for this panel
                tmp = Cl[:,i,i] * 10.0**alpha[i]
            else:
                tmp = Cl[:,i,i] / C_gg_ref[:,i,i] - 1
            
            if marker is None:
                axes[i].plot(
                    ell,
                    tmp,
                    color=curvecolor[x],
                    linewidth=linewidths[x % len(linewidths)],
                    linestyle=linestyles[x % len(linestyles)],
                )
            else:
                axes[i].plot(
                    ell,
                    tmp,
                    color=curvecolor[x],
                    markerfacecolor='None',
                    marker=markers[x % len(markers)],
                    markeredgecolor=curvecolor[x],
                    linestyle='None',
                    markersize=markersize,
                )
    
    if not (rescale is None):
        if True != forcelinearyscale:
            # the minus sign otherwise staggers the stacked y numbers
            _align_log_ticklabels([axes[0]])
        # the row is glued horizontally, so the clash is between the
        # x tick labels at interior panel boundaries
        _hide_glued_edge_ticklabels(
            [
                (
                    axes[i],
                    0 == i,
                    i == nlens1-1,
                )
                for i in range(nlens1)
            ],
            lmin,
            lmax,
            axis = "x",
            log = (True != forcelinearxscale),
        )
        _glued_supylabel(
            fig,
            [axes[0]],
            ylabel if overwriteylabel is None else overwriteylabel,
            yaxislabelsize,
        )

    if not (C_gg_ref is None):
        # the ratio row is glued too: prune the x tick labels at
        # interior panel boundaries
        _hide_glued_edge_ticklabels(
            [
                (
                    axes[i],
                    0 == i,
                    i == nlens1-1,
                )
                for i in range(nlens1)
            ],
            lmin,
            lmax,
            axis = "x",
            log = (True != forcelinearxscale),
        )

    if not (legend is None):
        # legendloc None (the default) lays the entries, up to four
        # per row, right above the panels, centered on their measured
        # span: np.ravel flattens the axes array into one flat list,
        # get_position returns each panel's box in figure fractions,
        # and bbox_to_anchor pins the legend's lower-center point
        if legendloc is None:
            pos = [a.get_position() for a in np.ravel(axes)]
            cx = 0.5*(min(q.x0 for q in pos) + max(q.x1 for q in pos))
            ty = max(q.y1 for q in pos)
            legendloc = "lower center"
            legendanchor = (cx, ty + 0.008)
            ncols = min(len(legend), 4)
        else:
            legendanchor = None
            ncols = 1
        fig.legend(
            legend,
            loc=legendloc,
            bbox_to_anchor=legendanchor,
            ncols=ncols,
            fontsize=legendfontsize,
            borderpad=0.1,
            handletextpad=0.4,
            handlelength=1.5,
            columnspacing=0.35,
            scatteryoffsets=[0],
            frameon=False,
        )

    if not (show is None):
        fig.show(warn=False)
    else:
        return (fig, axes)


def plot_gammat_tomo_limber(
    theta_gammat,  # angular separations of the tangential shear samples
    gammat_ref = None,  # None, or one (theta, gammat) pair used as the ratio reference
    param = None,  # parameter values indexing the plotted curves
    colorbarlabel = None,  # text labeling the parameter colorbar
    marker = None,  # list of matplotlib markers cycled across curves
    linestyle = None,  # line styles for the curves
    linewidth = None,  # line widths for the curves
    ylim = None,  # limits on the displayed vertical coordinate
    cmap = 'gist_rainbow',  # colormap for the parameter sweep
    legend = None,  # curve labels used in the legend
    legendloc = None,  # None (the default) lays the legend right above the panels
    yaxislabelsize = 16,  # vertical-axis label size
    yaxisticklabelsize = 10,  # vertical-axis tick label size
    xaxisticklabelsize = 20,  # horizontal-axis tick label size
    bintextpos = None,  # position of the bin annotation in panel coordinates
    bintextsize = 15,  # text size of the bin annotations
    figsize = (12, 12),  # figure dimensions in inches
    show = 1,  # 1 draws the figure; None returns (fig, axes)
    colorbar=1,  # None suppresses the colorbar even with param set
    colorbarshrink = 0.5,  # scale factor for the colorbar length
    markersize = 3,  # marker size for the plotted samples
    thetashow = None,  # x-axis range in arcmin
    rescale = None,  # 1 multiplies each panel by its own power of ten
    alphatextpos = None,  # alpha rescale label position in panel coordinates
    ydecades = 4,  # with rescale, cap on the shared y-range in decades
    ylabel = r"$\alpha\,|\gamma_{t}(\theta)|$",  # with rescale, the single global y-axis label of the glued grid
    legendfontsize = None,  # legend text size
    xaxislabelsize = 16,  # horizontal-axis label size
):
    """Panel grid of the real-space tangential shear gamma_t(theta).

    One panel per (lens, source) bin pair: rows are source bins,
    columns are lens bins, and the panel label reads (lens, source).
    Without gammat_ref each curve is |gamma_t| on a log scale; with
    gammat_ref each curve is the fractional difference
    gamma_t / ref - 1.

    Arguments:
      theta_gammat       = list of (theta, gammat) pairs, one per curve: theta
                           in arcmin, gammat a 3D array (n_theta, n_lens,
                           n_source).
      gammat_ref         = None, or one (theta, gammat) pair used as the ratio
                           reference.
      param              = list of parameter values (one per curve) coloring
                           the curves and the colorbar, or None.

      marker             = list of matplotlib markers cycled across curves
                           (points instead of lines), or None for lines.
      linestyle          = list of line styles cycled across curves, or None.
      linewidth          = list of line widths cycled across curves, or None.
      cmap               = colormap for the parameter sweep.
      markersize         = marker size in points of the point markers.

      ylim               = without gammat_ref, multipliers on each panel's
                           min/max; with it, the band around 1 (drawn as ylim
                           - 1), or one [lo, hi] band per row (a list of
                           n_source pairs, ylim[j] for source row j): each row
                           then keeps its own y-range.
      yaxislabelsize     = font size in points of the y-axis label.
      yaxisticklabelsize = font size in points of the y-axis tick numbers.
      xaxisticklabelsize = font size in points of the x-axis tick numbers.
      thetashow          = x-axis range in arcmin; None spans the theta arrays
                           themselves (default: None).
      rescale            = 1 multiplies each panel by its own power of ten,
                           chosen so the rescaled maximum lands in [1, 10):
                           every panel then shares one y-range, interior y
                           axes disappear and the panels are glued together,
                           with the factor alpha annotated inside each panel
                           and the y-axis label reading alpha |gamma_t|.
                           Ignored with gammat_ref (already dimensionless and
                           shared). None keeps per-panel y-ranges
                           (default: None).
      alphatextpos       = axes-fraction (x, y) anchoring the left edge of the
                           alpha annotation.
      ydecades           = with rescale, cap on how many decades the shared
                           y-range extends below its ceiling: deep |gamma_t|
                           dips at sign crossings otherwise drag the common
                           floor down and compress every panel. None keeps the
                           full union of panel ranges (default: 4).
      ylabel             = with rescale, the single global y-axis label of the
                           glued grid (drawn once with fig.supylabel).
      xaxislabelsize     = font size in points of the x-axis label.

      colorbarlabel      = colorbar label (LaTeX string), or None.
      legend             = one label per curve, or None.
      legendloc          = None lays the legend right above the panels,
                           centered on them, with up to four entries per row;
                           an (x, y) pair in figure fractions places its
                           lower-left corner anywhere (default: None).
      colorbar           = None suppresses the colorbar even with param set.
      colorbarshrink     = scale factor for the colorbar length.
      legendfontsize     = entry font size in points; None follows
                           matplotlib's legend.fontsize rcParam.

      bintextpos         = position of the bin annotation in panel
                           coordinates.
      bintextsize        = text size of the bin annotations.
      figsize            = figure dimensions in inches.
      show               = 1 draws the figure; None returns (fig, axes).

    Returns:
      0 on malformed input (a printed message names the problem),
      None after drawing, or (fig, axes) when show is None.
    """

    if ylim is None:
        ylim = [0.75,1.25]
    if bintextpos is None:
        bintextpos = [0.2, 0.85]
    if alphatextpos is None:
        alphatextpos = [0.05, 0.12]

    if 0 == len(theta_gammat):
        print("Bad Input (theta_gammat: at least one curve is required)")
        return 0
    if any(np.shape(values) != np.shape(theta_gammat[0][1])
           or len(grid) != len(theta_gammat[0][0]) for grid, values in theta_gammat):
        print("Bad Input (theta_gammat: shapes or theta lengths differ; match bins)")
        return 0
    if gammat_ref is not None and any(
            not np.array_equal(grid, gammat_ref[0]) for grid, _ in theta_gammat):
        print("Bad Input (theta: curve and reference grids differ; use one grid)")
        return 0
    if not _curve_labels_match(
        nentry=len(theta_gammat),
        param=param,
        legend=legend,
    ):
        return 0


    (theta, gammat) = theta_gammat[0]
    (
        ntheta,
        nlens,
        nsource,
    ) = gammat.shape

    if ntheta != len(theta):
        print("Bad Input (theta)")
        print(f"theta has {len(theta)} samples; expected {ntheta}; use matching grids")
        return 0

    if thetashow is None:
        thetashow = [np.min(theta), np.max(theta)]

    if not (gammat_ref is None):
        (theta1, gammat2) = gammat_ref
        (
            ntheta2,
            nlens2,
            nsource2,
        ) = gammat2.shape
        if (nlens != nlens2) or (ntheta != ntheta2) or (nsource != nsource2):
            print("Bad Input")
            print(f"Nlens = {nlens}, Nlens_REF = {nlens2}")
            print(f"Nsource = {nsource}, Nsource_REF = {nsource2}")
            print(f"Ntheta = {ntheta}, Ntheta_REF = {ntheta2}")
            return 0   

    # with a reference, ylim may hold one band per row of panels
    rowylim = not (gammat_ref is None) and 2 == np.ndim(ylim)
    if rowylim and len(ylim) != nsource:
        print("Bad Input (ylim)")
        return 0
        
    # rescale=1: alpha[i,j] holds the log10 of the per-panel factor;
    # multiplied in, every panel's maximum lands in [1, 10), so one
    # common y-range (yglued) serves the whole glued grid. Panels
    # zeroed by init_ggl_exclude keep alpha = 0 and are skipped.
    rescale = None if not (gammat_ref is None) else rescale
    alpha = np.zeros((nlens, nsource))
    if not (rescale is None):
        panlo, panhi = [], []
        for i in range(nlens):
            for j in range(nsource):
                pmax = max(np.max(np.abs(g[:,i,j])) for (t, g) in theta_gammat)
                if 0 == pmax:
                    continue
                alpha[i,j] = -np.floor(np.log10(pmax))
                # the glued floor only counts positive minima: a curve
                # touching zero cannot set a log-axis lower limit
                lo = (
                    min(np.min(np.abs(g[:,i,j])) for (t, g) in theta_gammat)
                        *10.0**alpha[i,j]
                )
                if 0 < lo:
                    panlo.append(lo)
                panhi.append(pmax*10.0**alpha[i,j])
        if not panhi:
            print("Bad Input (rescale: every panel is zero; supply a nonzero curve)")
            return 0
        yglued = [ylim[0]*np.min(panlo if panlo else panhi), ylim[1]*np.max(panhi)]
        if not (ydecades is None):
            yglued[0] = max(yglued[0], yglued[1]/10.0**ydecades)

    # sharex/sharey tie the panels' axis limits together; the glued
    # branch also zeroes wspace and hspace, the gaps between panels,
    # so neighbors touch edge to edge (see the module docstring)
    if not _styles_valid(marker, linestyle, linewidth):
        return 0

    if gammat_ref is None and rescale is None:
        fig, axes = plt.subplots(
            nrows = nsource,
            ncols = nlens,
            figsize = figsize,
            sharex = True,
            sharey = False,
            squeeze = False,
            gridspec_kw = {'wspace': 0.25, 'hspace': 0.05},
        )
    else:
        fig, axes = plt.subplots(
            nrows = nsource,
            ncols = nlens,
            figsize = figsize,
            sharex = True,
            sharey = "row" if rowylim else True,
            squeeze = False,
            gridspec_kw = {'wspace': 0, 'hspace': 0},
        )
    
    # Parameter values determine curve colors even when no bar is drawn.
    curvecolor = _entry_colors(len(theta_gammat), param, cmap)
    
    if param is not None and colorbar is not None:
        # the colorbar is not read off the plotted lines: it is drawn
        # from a ScalarMappable, a bare description of "this colormap
        # spans these values", with Normalize mapping the parameter
        # range onto the colormap's 0..1 axis; the curves use the same
        # colormap, so bar and line colors agree
        cb = fig.colorbar(
            matplotlib.cm.ScalarMappable(
                norm = matplotlib.colors.Normalize(np.min(param), np.max(param)),
                cmap = cmap,
            ),
            ax = axes.ravel().tolist(),
            orientation = 'vertical',
            aspect = 50,
            pad = 0.03,
            shrink = colorbarshrink,
        )
        if not (colorbarlabel is None):
            cb.set_label(
                label = colorbarlabel,
                size = 20,
                weight = 'bold',
                labelpad = 2,
            )
        # with a colorbar each curve takes the color the bar shows at
        # its own param value (to_rgba applies the bar's normalization
        # and colormap), so curve and bar agree for a sweep of any
        # length and for unevenly spaced values
        curvecolor = _entry_colors(len(theta_gammat), param, cmap, cb)

    markers, linestyles, linewidths = _line_styles(marker, linestyle, linewidth)

    # axes[j,i] is the panel at row j (source bin) and column i
    # (lens bin): every (lens, source) pair gets one panel
    for i in range(nlens):
        for j in range(nsource):
            # collect each curve's extremes in this panel: without rescale
            # the per-panel y-range is [ylim[0]*min, ylim[1]*max]
            ximin = []
            ximax = []
            for (theta, gammat) in theta_gammat:  
                ximin.append(_positive_minimum(np.abs(gammat[:,i,j])))
                ximax.append(np.max(np.abs(gammat[:,i,j])))
 
            axes[j,i].set_xlim(thetashow)
            
            # (lens, source) pairs dropped via init_ggl_exclude come back as
            # identically zero: such panels get an "excluded" placeholder,
            # since zeros can be neither log scaled nor used as a ratio ref.
            # (all(...) over a generator is True only when every curve
            # in the panel is identically zero)
            excluded = all(not np.any(g[:,i,j]) for (t, g) in theta_gammat)
            if not (gammat_ref is None):
                excluded = excluded or not np.any(gammat_ref[1][:,i,j])

            if gammat_ref is None:
                if not (rescale is None):
                    axes[j,i].set_ylim(yglued)
                    axes[j,i].set_yscale('log')
                elif excluded:
                    axes[j,i].set_yticks([])
                else:
                    limits = _padded_limits(ximin, ximax, ylim)
                    if limits is None:
                        print("Bad Input (panel values: require a positive value for log scale)")
                        plt.close(fig)
                        return 0
                    axes[j,i].set_ylim(limits)
                    axes[j,i].set_yscale('log')
            else:
                # with a reference every curve is value/reference - 1, so ylim
                # (multipliers around 1) is drawn as the band ylim - 1 around 0
                tmp = np.array(ylim[j] if rowylim else ylim) - 1
                axes[j,i].set_ylim(tmp.tolist())
                axes[j,i].set_yscale('linear')
                
            axes[j,i].set_xscale('log')
            
            if 0 == i:
                if gammat_ref is None:
                    # with rescale the y label is global: one fig.supylabel
                    if rescale is None:
                        axes[j,i].set_ylabel(
                            r"$|\gamma_{t}(\theta)|$",
                            fontsize=yaxislabelsize,
                        )
                else:
                    axes[j,i].set_ylabel("frac. diff.", fontsize=yaxislabelsize)
            for item in (axes[j,i].get_yticklabels()):
                item.set_fontsize(yaxisticklabelsize)
            for item in (axes[j,i].get_xticklabels()):
                item.set_fontsize(xaxisticklabelsize)
            
            if j == nsource-1:
                axes[j,i].set_xlabel(r"$\theta$ [arcmin]", fontsize=xaxislabelsize)
            
            # transform=transAxes puts the text in panel fractions: (0, 0)
            # is the panel's lower-left corner, (1, 1) its upper-right
            axes[j,i].text(
                bintextpos[0],
                bintextpos[1],
                "$(" +  str(i+1) + "," +  str(j+1) + ")$",
                horizontalalignment = 'center',
                verticalalignment = 'center',
                fontsize = bintextsize,
                transform = axes[j,i].transAxes,
            )

            if excluded:
                axes[j,i].text(
                    0.5,
                    0.5,
                    "excluded",
                    horizontalalignment = 'center',
                    verticalalignment = 'center',
                    fontsize = bintextsize,
                    transform = axes[j,i].transAxes,
                )
                continue

            if not (rescale is None):
                expo = int(alpha[i,j])
                axes[j,i].text(
                    alphatextpos[0],
                    alphatextpos[1],
                    "$\\alpha=1$" if 0 == expo else f"$\\alpha=10^{{{expo}}}$",
                    horizontalalignment = 'left',
                    verticalalignment = 'center',
                    fontsize = bintextsize,
                    transform = axes[j,i].transAxes,
                )

            for x, (theta, gammat) in enumerate(theta_gammat):
                if gammat_ref is None:
                    # 10**alpha = 1 unless rescale is on for this panel
                    tmp = np.abs(gammat[:,i,j]) * 10.0**alpha[i,j]
                else:
                    (theta1, gammat2) = gammat_ref
                    tmp = gammat[:,i,j]/gammat2[:,i,j] - 1
                
                if marker is None:
                    axes[j,i].plot(
                        theta,
                        tmp,
                        color=curvecolor[x],
                        linewidth=linewidths[x % len(linewidths)],
                        linestyle=linestyles[x % len(linestyles)],
                    )
                else:
                    axes[j,i].plot(
                        theta,
                        tmp,
                        color=curvecolor[x],
                        markerfacecolor='None',
                        marker=markers[x % len(markers)],
                        markeredgecolor=curvecolor[x],
                        linestyle='None',
                        markersize=markersize,
                    )
    
    if not (rescale is None):
        # the minus sign otherwise staggers the stacked y numbers
        _align_log_ticklabels(axes[:,0])
        _hide_glued_edge_ticklabels(
            [
                (
                    axes[j,0],
                    j == nsource-1,
                    0 == j,
                )
                for j in range(nsource)
            ],
            yglued[0],
            yglued[1],
        )
        _glued_supylabel(
            fig,
            axes[:,0],
            ylabel,
            yaxislabelsize,
        )

    if not (gammat_ref is None):
        # the ratio grid is glued too: same boundary-label pruning,
        # on the shared linear range ylim - 1
        if rowylim:
            for j in range(nsource):
                _hide_glued_edge_ticklabels(
                    [(
                        axes[j,0],
                        j == nsource-1,
                        0 == j,
                    )],
                    ylim[j][0]-1.0,
                    ylim[j][1]-1.0,
                    log = False,
                )
        else:
            _hide_glued_edge_ticklabels(
                [
                    (
                        axes[j,0],
                        j == nsource-1,
                        0 == j,
                    )
                    for j in range(nsource)
                ],
                ylim[0]-1.0,
                ylim[1]-1.0,
                log = False,
            )

    if not (legend is None):
        # legendloc None (the default) lays the entries, up to four
        # per row, right above the panels, centered on their measured
        # span: np.ravel flattens the axes array into one flat list,
        # get_position returns each panel's box in figure fractions,
        # and bbox_to_anchor pins the legend's lower-center point
        if legendloc is None:
            pos = [a.get_position() for a in np.ravel(axes)]
            cx = 0.5*(min(q.x0 for q in pos) + max(q.x1 for q in pos))
            ty = max(q.y1 for q in pos)
            legendloc = "lower center"
            legendanchor = (cx, ty + 0.008)
            ncols = min(len(legend), 4)
        else:
            legendanchor = None
            ncols = 1
        fig.legend(
            legend,
            loc=legendloc,
            bbox_to_anchor=legendanchor,
            ncols=ncols,
            fontsize=legendfontsize,
            borderpad=0.1,
            handletextpad=0.4,
            handlelength=1.5,
            columnspacing=0.35,
            scatteryoffsets=[0],
            frameon=False,
        )

    if not (show is None):
        fig.show(warn=False)
    else:
        return (fig, axes)


def plot_wtheta_tomo(
    theta_wtheta,  # angular separations of the clustering samples
    theta_wtheta_ref = None,  # optional reference (theta, wtheta) pair
    param = None,  # parameter values indexing the plotted curves
    colorbarlabel = None,  # text labeling the parameter colorbar
    marker = None,  # list of matplotlib markers cycled across curves
    linestyle = None,  # line styles for the curves
    linewidth = None,  # line widths for the curves
    ylim = None,  # limits on the displayed vertical coordinate
    cmap = 'gist_rainbow',  # colormap for the parameter sweep
    legend = None,  # curve labels used in the legend
    legendloc = None,  # None (the default) lays the legend right above the panels
    yaxislabelsize = 16,  # vertical-axis label size
    yaxisticklabelsize = 10,  # vertical-axis tick label size
    xaxisticklabelsize = 20,  # horizontal-axis tick label size
    bintextpos = None,  # position of the bin annotation in panel coordinates
    bintextsize = 15,  # text size of the bin annotations
    figsize = (12, 12),  # figure dimensions in inches
    show = 1,  # 1 draws the figure; None returns (fig, axes)
    colorbar=1,  # None suppresses the colorbar even with param set
    colorbarshrink = 1.0,  # scale factor for the colorbar length
    markersize = 3,  # marker size for the plotted samples
    thetashow = None,  # x-axis range in arcmin
    rescale = None,  # 1 multiplies each panel by its own power of ten
    alphatextpos = None,  # alpha rescale label position in panel coordinates
    ydecades = 4,  # with rescale, cap on the shared y-range in decades
    ylabel = r"$\alpha\,|w(\theta)|$",  # global y label with rescale
    legendfontsize = None,  # legend text size
    xaxislabelsize = 16,  # horizontal-axis label size
):
    """One panel per lens bin of the clustering correlation w(theta).

    Without theta_wtheta_ref each curve is |w(theta)| on a log scale;
    with it each curve is the fractional difference w / ref - 1.

    Arguments:
      theta_wtheta       = list of (theta, wtheta) pairs, one per curve: theta
                           in arcmin, wtheta a 3D array (n_theta, n_lens,
                           n_lens); the panels read the diagonal.
      theta_wtheta_ref   = None, or one (theta, wtheta) pair used as the ratio
                           reference.
      param              = list of parameter values (one per curve) coloring
                           the curves and the colorbar, or None.

      marker             = list of matplotlib markers cycled across curves
                           (points instead of lines), or None for lines.
      linestyle          = list of line styles cycled across curves, or None.
      linewidth          = list of line widths cycled across curves, or None.
      cmap               = colormap for the parameter sweep.
      markersize         = marker size in points of the point markers.

      ylim               = without theta_wtheta_ref, multipliers on each
                           panel's min/max; with it, the band around 1 (drawn
                           as ylim - 1).
      yaxislabelsize     = font size in points of the y-axis label.
      yaxisticklabelsize = font size in points of the y-axis tick numbers.
      xaxisticklabelsize = font size in points of the x-axis tick numbers.
      thetashow          = x-axis range in arcmin; None spans the theta arrays
                           themselves (default: None).
      rescale            = 1 multiplies each panel by its own power of ten,
                           chosen so the rescaled maximum lands in [1, 10):
                           the row then shares one y-range and is glued, with
                           the factor alpha annotated inside each panel and
                           one global y label (the ylabel argument). Ignored
                           with theta_wtheta_ref. None keeps per-panel
                           y-ranges (default: None).
      alphatextpos       = axes-fraction (x, y) anchoring the left edge of the
                           alpha annotation.
      ydecades           = with rescale, cap on how many decades the shared
                           y-range extends below its ceiling. None keeps the
                           full union of the panel ranges (default: 4).
      ylabel             = with rescale, the single global y-axis label of the
                           glued row (drawn once with fig.supylabel).
      xaxislabelsize     = font size in points of the x-axis label.

      colorbarlabel      = colorbar label (LaTeX string), or None.
      legend             = one label per curve, or None.
      legendloc          = None lays the legend right above the panels,
                           centered on them, with up to four entries per row;
                           an (x, y) pair in figure fractions places its
                           lower-left corner anywhere (default: None).
      colorbar           = None suppresses the colorbar even with param set.
      colorbarshrink     = scale factor for the colorbar length.
      legendfontsize     = entry font size in points; None follows
                           matplotlib's legend.fontsize rcParam.

      bintextpos         = position of the bin annotation in panel
                           coordinates.
      bintextsize        = text size of the bin annotations.
      figsize            = figure dimensions in inches.
      show               = 1 draws the figure; None returns (fig, axes).

    Returns:
      0 on malformed input (a printed message names the problem),
      None after drawing, or (fig, axes) when show is None.
    """

    if ylim is None:
        ylim = [0.75,1.25]
    if bintextpos is None:
        bintextpos = [0.2, 0.85]
    if alphatextpos is None:
        alphatextpos = [0.05, 0.12]

    if 0 == len(theta_wtheta):
        print("Bad Input (theta_wtheta: at least one curve is required)")
        return 0
    if any(np.shape(values) != np.shape(theta_wtheta[0][1])
           or len(grid) != len(theta_wtheta[0][0]) for grid, values in theta_wtheta):
        print("Bad Input (theta_wtheta: shapes or theta lengths differ; match bins)")
        return 0
    if theta_wtheta_ref is not None and any(
            not np.array_equal(grid, theta_wtheta_ref[0]) for grid, _ in theta_wtheta):
        print("Bad Input (theta: curve and reference grids differ; use one grid)")
        return 0
    if not _curve_labels_match(
        nentry=len(theta_wtheta),
        param=param,
        legend=legend,
    ):
        return 0


    (theta, wtheta) = theta_wtheta[0]
    (
        ntheta,
        nlens1,
        nlens2,
    ) = wtheta.shape
    if nlens1 != nlens2:
        print("Bad Input (number of nlens1/nlens2)")
        return 0

    if ntheta != len(theta):
        print("Bad Input (theta)")
        print(f"theta has {len(theta)} samples; expected {ntheta}; use matching grids")
        return 0

    if thetashow is None:
        thetashow = [np.min(theta), np.max(theta)]

    if not (theta_wtheta_ref is None):
        (theta1, wtheta2) = theta_wtheta_ref
        (
            ntheta2,
            nlens3,
            nlens4,
        ) = wtheta2.shape
        if nlens3 != nlens4:
            print("Bad Input (number of nlens3/nlens4)")
            return 0
        if (nlens1 != nlens3) or (ntheta != ntheta2):
            print("Bad Input")
            print(f"Nlens = {nlens1}, Nlens_REF = {nlens3}")
            print(f"Ntheta = {ntheta}, Ntheta_REF = {ntheta2}")
            return 0   
        
    # rescale=1: alpha[i] holds the log10 of the per-panel factor;
    # multiplied in, every panel's maximum lands in [1, 10), so one
    # common y-range (yglued) serves the whole glued row.
    rescale = None if not (theta_wtheta_ref is None) else rescale
    alpha = np.zeros(nlens1)
    if not (rescale is None):
        panlo, panhi = [], []
        for i in range(nlens1):
            pmax = max(np.max(np.abs(w[:,i,i])) for (t, w) in theta_wtheta)
            if 0 == pmax:
                continue
            alpha[i] = -np.floor(np.log10(pmax))
            # the glued floor only counts positive minima: a curve
            # touching zero cannot set a log-axis lower limit
            lo = min(np.min(np.abs(w[:,i,i])) for (t, w) in theta_wtheta)*10.0**alpha[i]
            if 0 < lo:
                panlo.append(lo)
            panhi.append(pmax*10.0**alpha[i])
        if not panhi:
            print("Bad Input (rescale: every panel is zero; supply a nonzero curve)")
            return 0
        yglued = [ylim[0]*np.min(panlo if panlo else panhi), ylim[1]*np.max(panhi)]
        if not (ydecades is None):
            yglued[0] = max(yglued[0], yglued[1]/10.0**ydecades)

    # sharex/sharey tie the panels' axis limits together; the glued
    # branch also zeroes wspace and hspace, the gaps between panels,
    # so neighbors touch edge to edge (see the module docstring)
    if not _styles_valid(marker, linestyle, linewidth):
        return 0

    if theta_wtheta_ref is None and rescale is None:
        fig, axes = plt.subplots(
            nrows = 1,
            ncols = nlens1,
            figsize = figsize,
            sharex = True,
            sharey = False,
            squeeze = False,
            gridspec_kw = {'wspace': 0.25, 'hspace': 0.05},
        )
    else:
        fig, axes = plt.subplots(
            nrows = 1,
            ncols = nlens1,
            figsize = figsize,
            sharex = True,
            sharey = True,
            squeeze = False,
            gridspec_kw = {'wspace': 0, 'hspace': 0},
        )
    axes = axes[0,:]
    
    # Parameter values determine curve colors even when no bar is drawn.
    curvecolor = _entry_colors(len(theta_wtheta), param, cmap)
    
    if param is not None and colorbar is not None:
        # the colorbar is not read off the plotted lines: it is drawn
        # from a ScalarMappable, a bare description of "this colormap
        # spans these values", with Normalize mapping the parameter
        # range onto the colormap's 0..1 axis; the curves use the same
        # colormap, so bar and line colors agree
        cb = fig.colorbar(
            matplotlib.cm.ScalarMappable(
                norm = matplotlib.colors.Normalize(np.min(param), np.max(param)),
                cmap = cmap,
            ),
            ax = axes.ravel().tolist(),
            orientation = 'vertical',
            aspect = 50,
            pad = 0.03,
            shrink = colorbarshrink,
        )
        if not (colorbarlabel is None):
            cb.set_label(
                label = colorbarlabel,
                size = 20,
                weight = 'bold',
                labelpad = 2,
            )
        # with a colorbar each curve takes the color the bar shows at
        # its own param value (to_rgba applies the bar's normalization
        # and colormap), so curve and bar agree for a sweep of any
        # length and for unevenly spaced values
        curvecolor = _entry_colors(len(theta_wtheta), param, cmap, cb)

    markers, linestyles, linewidths = _line_styles(marker, linestyle, linewidth)

    # one panel per lens bin in a single row: axes[i] is column i,
    # and the [:,i,i] slices below read the (i, i) diagonal, the
    # auto-correlation of lens bin i with itself
    for i in range(nlens1):
        # collect each curve's extremes in this panel: without rescale
        # the per-panel y-range is [ylim[0]*min, ylim[1]*max]
        ximin = []
        ximax = []
        for (theta, wtheta) in theta_wtheta:  
            ximin.append(_positive_minimum(np.abs(wtheta[:,i,i])))
            ximax.append(np.max(np.abs(wtheta[:,i,i])))

        axes[i].set_xlim(thetashow)
        
        if theta_wtheta_ref is None:
            if not (rescale is None):
                axes[i].set_ylim(yglued)
                axes[i].set_yscale('log')
            else:
                limits = _padded_limits(ximin, ximax, ylim)
                if limits is None:
                    print("Bad Input (panel values: require a positive value for log scale)")
                    plt.close(fig)
                    return 0
                axes[i].set_ylim(limits)
                axes[i].set_yscale('log')
        else:
            # with a reference every curve is value/reference - 1, so ylim
            # (multipliers around 1) is drawn as the band ylim - 1 around 0
            tmp = np.array(ylim) - 1
            axes[i].set_ylim(tmp.tolist())
            axes[i].set_yscale('linear')

        axes[i].set_xscale('log')

        if 0 == i:
            if theta_wtheta_ref is None:
                # with rescale the y label is global: one fig.supylabel
                if rescale is None:
                    axes[i].set_ylabel(r"$|w(\theta)|$", fontsize=yaxislabelsize)
            else:
                axes[i].set_ylabel("frac. diff.", fontsize=yaxislabelsize)
        for item in (axes[i].get_yticklabels()):
            item.set_fontsize(yaxisticklabelsize)
        for item in (axes[i].get_xticklabels()):
            item.set_fontsize(xaxisticklabelsize)

        axes[i].set_xlabel(r"$\theta$ [arcmin]", fontsize=xaxislabelsize)
        
        # transform=transAxes puts the text in panel fractions: (0, 0)
        # is the panel's lower-left corner, (1, 1) its upper-right
        axes[i].text(
            bintextpos[0],
            bintextpos[1],
            "$(" +  str(i+1) + ")$",
            horizontalalignment = 'center',
            verticalalignment = 'center',
            fontsize = bintextsize,
            transform = axes[i].transAxes,
        )

        if not (rescale is None):
            expo = int(alpha[i])
            axes[i].text(
                alphatextpos[0],
                alphatextpos[1],
                "$\\alpha=1$" if 0 == expo else f"$\\alpha=10^{{{expo}}}$",
                horizontalalignment = 'left',
                verticalalignment = 'center',
                fontsize = bintextsize,
                transform = axes[i].transAxes,
            )

        for x, (theta, wtheta) in enumerate(theta_wtheta):
            if theta_wtheta_ref is None:
                # 10**alpha = 1 unless rescale is on for this panel
                tmp = np.abs(wtheta[:,i,i]) * 10.0**alpha[i]
            else:
                (theta1, wtheta2) = theta_wtheta_ref
                tmp = wtheta[:,i,i]/wtheta2[:,i,i] - 1
            
            if marker is None:
                axes[i].plot(
                    theta,
                    tmp,
                    color=curvecolor[x],
                    linewidth=linewidths[x % len(linewidths)],
                    linestyle=linestyles[x % len(linestyles)],
                )
            else:
                axes[i].plot(
                    theta,
                    tmp,
                    color=curvecolor[x],
                    markerfacecolor='None',
                    marker=markers[x % len(markers)],
                    markeredgecolor=curvecolor[x],
                    linestyle='None',
                    markersize=markersize,
                )
    
    if not (rescale is None):
        # the minus sign otherwise staggers the stacked y numbers
        _align_log_ticklabels([axes[0]])
        # the row is glued horizontally, so the clash is between the
        # x tick labels at interior panel boundaries
        _hide_glued_edge_ticklabels(
            [
                (
                    axes[i],
                    0 == i,
                    i == nlens1-1,
                )
                for i in range(nlens1)
            ],
            thetashow[0],
            thetashow[1],
            axis = "x",
        )
        _glued_supylabel(
            fig,
            [axes[0]],
            ylabel,
            yaxislabelsize,
        )

    if not (theta_wtheta_ref is None):
        # the ratio row is glued too: prune the x tick labels at
        # interior panel boundaries
        _hide_glued_edge_ticklabels(
            [
                (
                    axes[i],
                    0 == i,
                    i == nlens1-1,
                )
                for i in range(nlens1)
            ],
            thetashow[0],
            thetashow[1],
            axis = "x",
        )

    if not (legend is None):
        # legendloc None (the default) lays the entries, up to four
        # per row, right above the panels, centered on their measured
        # span: np.ravel flattens the axes array into one flat list,
        # get_position returns each panel's box in figure fractions,
        # and bbox_to_anchor pins the legend's lower-center point
        if legendloc is None:
            pos = [a.get_position() for a in np.ravel(axes)]
            cx = 0.5*(min(q.x0 for q in pos) + max(q.x1 for q in pos))
            ty = max(q.y1 for q in pos)
            legendloc = "lower center"
            legendanchor = (cx, ty + 0.008)
            ncols = min(len(legend), 4)
        else:
            legendanchor = None
            ncols = 1
        fig.legend(
            legend,
            loc=legendloc,
            bbox_to_anchor=legendanchor,
            ncols=ncols,
            fontsize=legendfontsize,
            borderpad=0.1,
            handletextpad=0.4,
            handlelength=1.5,
            columnspacing=0.35,
            scatteryoffsets=[0],
            frameon=False,
        )
    if not (show is None):
        fig.show(warn=False)
    else:
        return (fig, axes)


def plot_baryon_suppression(
    log10k,  # 1D array, log10 of k (the block's own unit, 1/Mpc)
    sup,  # list of 2D arrays (n_z, n_k), one per parameter value
    param = None,  # list of parameter values
    colorbarlabel = None,  # colorbar label, or None
    zlabels = None,  # one label per redshift slice for the linestyle legend
    cmap = 'gist_rainbow',  # colormap for the parameter sweep
    ylim = None,  # explicit (lo, hi), or None for matplotlib's choice
    linewidth = None,  # list cycled across curves, or None
    legendloc = None,  # position of the legend
    title = None,  # panel title (e.g. "method: vary parameter"), or None
    titlesize = 16,  # panel title text size
    yaxislabelsize = 16,  # vertical-axis label size
    yaxisticklabelsize = 14,  # vertical-axis tick label size
    xaxisticklabelsize = 14,  # horizontal-axis tick label size
    xaxislabelsize = 16,  # horizontal-axis label size
    legendfontsize = None,  # legend text size
    figsize = (10, 6),  # layout knobs as in plot_C_ss_tomo_limber
    show = 1,  # 1 draws the figure; None returns (fig, ax)
    colorbar = 1,  # None suppresses the colorbar even with param set
    colorbarshrink = 1.0,  # scale factor for the colorbar length
):
    """One panel of baryonic feedback suppression curves S(k).

    Made for parameter sweeps of the bfmt theory block: each entry of
    sup is one curve set (one parameter value), colored by param, and
    each of its rows is one redshift slice, drawn with its own
    linestyle (solid, dashed, dashdot, dotted, cycling).

    Arguments:
      log10k             = 1D array, log10 of k (the block's own unit, 1/Mpc).
      sup                = list of 2D arrays (n_z, n_k), one per parameter
                           value.
      param              = list of parameter values (one per curve) coloring
                           the curves and the colorbar, or None.

      cmap               = colormap for the parameter sweep.
      linewidth          = list cycled across curves, or None.

      ylim               = explicit (lo, hi), or None for matplotlib's choice.
      yaxislabelsize     = font size in points of the y-axis label.
      yaxisticklabelsize = font size in points of the y-axis tick numbers.
      xaxisticklabelsize = font size in points of the x-axis tick numbers.
      xaxislabelsize     = font size in points of the x-axis label.

      colorbarlabel      = colorbar label, or None.
      zlabels            = one label per redshift slice for the linestyle
                           legend, or None for no legend.
      legendloc          = places the linestyle legend; None picks
                           matplotlib's best corner.
      legendfontsize     = sizes the legend entries in points.
      colorbar           = None suppresses the colorbar even with param set.
      colorbarshrink     = scale factor for the colorbar length.

      title              = panel title (e.g. "method: vary parameter"), or
                           None.
      titlesize          = panel title text size.
      figsize            = figure dimensions in inches.
      show               = 1 draws the figure; None returns (fig, ax).

    Returns:
      0 on malformed input (a printed message names the problem),
      None after drawing, or (fig, ax) when show is None.
    """

    if 0 == len(sup):
        print("Bad Input (sup: at least one curve is required)")
        return 0
    if any(np.shape(curve) != np.shape(sup[0]) for curve in sup):
        print("Bad Input (sup: curve shapes differ; use matching redshifts and k bins)")
        return 0
    if not _curve_labels_match(
        nentry=len(sup),
        param=param,
    ):
        return 0


    # sup arrives as a python list whose entries may themselves be
    # nested lists; np.asarray converts the first entry to a numpy
    # array so .shape can be read, and the (rows, columns) tuple
    # unpacks into the number of redshift slices and of k points
    nz, nk = np.asarray(sup[0]).shape
    # validate before building anything: a size mismatch caught here
    # names the problem, instead of surfacing later as a matplotlib
    # broadcast error deep inside ax.plot
    if nk != len(log10k):
        print("Bad Input (number of k)")
        return 0
    if not (zlabels is None) and len(zlabels) != nz:
        print("Bad Input (number of zlabels)")
        return 0

    # plt.subplots builds one figure and one drawing area (the axes)
    # in a single call and returns them as a pair
    if not _styles_valid(None, None, linewidth):
        return 0

    fig, ax = plt.subplots(figsize = figsize)
    # Parameter values determine curve colors even when no bar is drawn.
    curvecolor = _entry_colors(len(sup), param, cmap)

    if param is not None and colorbar is not None:
        # the colorbar is not read off the plotted lines: it is drawn
        # from a ScalarMappable, a bare description of "this colormap
        # spans these values", with Normalize mapping the parameter
        # range onto the colormap's 0..1 axis; the curves use the same
        # colormap, so bar and line colors agree
        cb = fig.colorbar(
            matplotlib.cm.ScalarMappable(
                norm = matplotlib.colors.Normalize(np.min(param), np.max(param)),
                cmap = cmap,
            ),
            ax = ax,
            orientation = 'vertical',
            aspect = 30,   # bar length over bar width: larger = thinner
            pad = 0.02,    # gap to the panel, as a fraction of the axes
            shrink = colorbarshrink,
        )
        if not (colorbarlabel is None):
            cb.set_label(
                label = colorbarlabel,
                size = 18,
                weight = 'bold',
                labelpad = 2,
            )
        # with a colorbar each curve takes the color the bar shows at
        # its own param value (to_rgba applies the bar's normalization
        # and colormap), so curve and bar agree for a sweep of any
        # length and for unevenly spaced values
        curvecolor = _entry_colors(len(sup), param, cmap, cb)

    _, _, linewidths = _line_styles(None, None, linewidth, default_width=1.5)

    # np.power works elementwise: one call turns the whole log10 grid
    # back into k values, no loop needed
    k = np.power(10.0, log10k)
    # one linestyle per redshift slice; iz % len(zstyles) is the
    # remainder of the division, so a fifth slice wraps around and
    # reuses the solid style
    zstyles = [
        'solid',
        'dashed',
        'dashdot',
        'dotted',
    ]
    # enumerate yields (position, entry) pairs, so x counts the
    # curves and curvecolor[x] is the color of curve x
    for x, S in enumerate(sup):
        S = np.asarray(S)
        lw = linewidths[x % len(linewidths)]
        for iz in range(nz):
            # S[iz] is row iz of the 2D array: this parameter value's
            # suppression at one redshift, over all k
            ax.plot(
                k,
                S[iz],
                color = curvecolor[x],
                linewidth = lw,
                linestyle = zstyles[iz % len(zstyles)],
            )

    # feedback acts over decades in k, so the x axis is logarithmic;
    # S is of order one, so the y axis stays linear
    ax.set_xscale('log')
    ax.set_xlim([k[0], k[-1]])
    if not (ylim is None):
        # set_ylim accepts any two-element sequence; list(...) turns
        # the (lo, hi) tuple into one
        ax.set_ylim(list(ylim))
    ax.set_xlabel(r"$k$ [1/Mpc]", fontsize = xaxislabelsize)
    ax.set_ylabel(r"$S(k) = P_{\rm feedback}/P_{\rm DM}$", fontsize = yaxislabelsize)
    # the tick numbers are matplotlib Text objects, one per tick;
    # each is resized on its own
    for item in ax.get_yticklabels():
        item.set_fontsize(yaxisticklabelsize)
    for item in ax.get_xticklabels():
        item.set_fontsize(xaxisticklabelsize)
    if not (title is None):
        ax.set_title(title, fontsize = titlesize)

    if not (zlabels is None):
        # the legend must key the linestyles, not the plotted lines:
        # every curve of one redshift shares a style but has its own
        # color. Line2D([], []) is a line with no data points: it
        # never draws inside the panel and exists only as a black
        # legend key for one style (a "proxy handle" in matplotlib
        # terms). The comprehension builds one such key per redshift
        # slice, in slice order.
        handles = [
            matplotlib.lines.Line2D(
                [],
                [],
                color = 'black',
                linestyle = zstyles[iz % len(zstyles)],
            )
            for iz in range(nz)
        ]
        # ax.legend pairs handles with labels position by position;
        # the conditional expression falls back to matplotlib's
        # 'best' corner search when no location was passed
        ax.legend(
            handles,
            zlabels,
            loc = 'best' if legendloc is None else legendloc,
            fontsize = legendfontsize,
            frameon = False,
        )

    # warn=False: outside a notebook, showing a figure on a
    # non-interactive backend would otherwise warn
    if not (show is None):
        fig.show(warn=False)
    else:
        return (fig, ax)
