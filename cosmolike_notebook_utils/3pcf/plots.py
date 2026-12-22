"""Plot supplied three-point arrays without changing their scientific model.

Map3 is the aperture third moment <M_ap^3>. An aperture mass M_ap(R) is a
weighted average of the projected density over a circle of radius R, with
a filter whose integral is zero. Gamma contains the four complex natural
shear correlations Gamma_0..Gamma_3 of a galaxy triangle. IA means
intrinsic alignment: galaxy shapes aligned by the local tidal field.

Neither a signed IA component nor an imaginary Gamma that vanishes is an
excluded measurement. Exclusion is an explicit flag. No input is changed,
interpolated, reordered or saved by these functions.

Reference comparisons have four named meanings: pointwise percent,
difference divided by a supplied standard deviation, percent of one fixed
reference scale per panel, or an absolute difference in the original units.
Pointwise percent is undefined at a zero reference. Such points stay masked
and are counted in a diagnostic; absolute and sigma modes retain them.

How to read this module
-----------------------
Start with plot_Map3. It and plot_ia_components, plot_natural_components
and plot_code_comparison pass panel arrays to _line_panels. That helper
validates grids with _frames, transforms comparisons with _residual and
draws one observable per panel. plot_Gamma instead validates a two-side
complex grid with _gamma_map and draws a color map. The private _triplets,
_range and _styles helpers supply panel names, signed limits and styles.

Three functions stand apart. plot_parameter_errors draws parameter errors
rather than data-vector samples. plot_ia_operator_placement splits one IA
aperture moment by physical operator and by galaxy placement.
check_figure_labels refuses a label or legend that touches a plotted line,
error bar or filled patch; _touches_box, _error_bars and _touches_error_bar
test that geometry in display pixels.

A panel is one axes of the figure grid. A curve bank is the array
values[curve, panel, coordinate] that _frames builds from the supplied
(coordinate, values) pairs. Skip the label-placement loop at the end of
_line_panels on a first reading.
"""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib import colors
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter, StrMethodFormatter
from matplotlib.collections import LineCollection
from matplotlib.path import Path
from matplotlib.transforms import Bbox

from ..plot_datavectors import _hide_glued_edge_ticklabels


def _frames(
    curves,  # predictions to compare on the same coordinate grid
    name,  # name of the curve set in validation messages
    complex_values=False,  # complex components before real or imaginary selection
):
    """Validate (coordinate, [panel,coordinate]) pairs before drawing.

    Coordinates must agree exactly across curves: interpolating a reference
    would add a numerical operation to a plot advertised as a comparison.
    """
    if not isinstance(curves, (list, tuple)) or not curves:
        raise ValueError(f"{name} needs a nonempty list of (coordinate, values)")
    grid = None
    arrays = []
    for entry in curves:
        if not isinstance(entry, (list, tuple)) or 2 != len(entry):
            raise ValueError(f"{name} entries must contain coordinate and values")
        coordinate = np.asarray(entry[0], dtype=float)
        values = np.asarray(entry[1])
        if (1 != coordinate.ndim or 0 == coordinate.size
                or not np.all(np.isfinite(coordinate))
                or np.any(0 >= np.diff(coordinate))):
            raise ValueError("coordinate must be finite, increasing and nonempty")
        if (2 != values.ndim or values.shape[1] != coordinate.size
                or 0 == values.shape[0] or not np.all(np.isfinite(values))):
            raise ValueError("values must be finite [panel,coordinate] arrays")
        if not complex_values and np.iscomplexobj(values):
            raise ValueError("these values must be real; select a Gamma component")
        if grid is None:
            grid = coordinate
        elif not np.array_equal(grid, coordinate):
            raise ValueError("all coordinate grids must match exactly")
        if arrays and values.shape != arrays[0].shape:
            raise ValueError("all curve arrays must have the same shape")
        arrays.append(values)
    # grid[coordinate] is the shared horizontal axis. Stacking the curves
    # gives the curve bank values[curve, panel, coordinate].
    return grid, np.asarray(arrays)


def _triplets(
    values,  # ordered zero-based source-bin triplets
    count,  # number of curves or panels to label
):
    """Keep ordered zero-based source labels; print their one-based labels."""
    triples = np.asarray(values)
    if (triples.shape != (count, 3) or triples.dtype.kind not in "iu"
            or np.any(0 > triples)):
        raise ValueError("triplets must contain nonnegative integers [panel,3]")
    # Print one-based labels, so (0,2,3) reads "(1,3,4)". The supplied order
    # is kept: with IA, exchanging two sources can change a prediction.
    labels = []
    for (
        first,
        second,
        third,
    ) in triples:
        labels.append(f"({first+1},{second+1},{third+1})")
    return labels


def _residual(
    values,  # observable values to compare
    reference,  # prediction used as the reference curve
    mode,  # convention for the reported residual
    sigma,  # uncertainty used to express residuals in standard deviations
    reference_scale,  # scale used for residuals relative to the reference
):
    """Transform a curve bank [curve,panel,x] while retaining signed values."""
    # reference[panel, x] gains a leading axis ([None, :, :]), so one
    # reference serves every curve. Each branch returns (residual bank, axis
    # notation, units tag); the tag "original" means the residual keeps the
    # units of the plotted quantity.
    difference = values - reference[None, :, :]
    if not np.all(np.isfinite(difference)):
        raise ValueError("subtraction overflowed; use consistent physical units")
    if "absolute" == mode:
        return (
            difference,
            r"$\Delta$",
            "original",
        )
    if "sigma" == mode:
        errors = np.asarray(sigma, dtype=float)
        if (errors.shape != reference.shape or np.any(0 >= errors)
                or not np.all(np.isfinite(errors))):
            raise ValueError("sigma needs finite positive values [panel,coordinate]")
        with np.errstate(over="ignore", invalid="ignore"):
            answer = difference / errors[None, :, :]
        if not np.all(np.isfinite(answer)):
            raise ValueError("sigma residual overflowed; check the error units")
        return (
            answer,
            r"$\Delta/\sigma$",
            "sigma",
        )
    if "scaled" == mode:
        # scale[panel] is s_ref: the peak |reference| of each panel by
        # default, or the supplied value (a scalar serves every panel).
        if reference_scale is None:
            scale = np.max(np.abs(reference), axis=1)
        else:
            scale = np.asarray(reference_scale, dtype=float)
            if 0 == scale.ndim:
                scale = np.full(reference.shape[0], float(scale))
        if (scale.shape != (reference.shape[0],) or np.any(0 >= scale)
                or not np.all(np.isfinite(scale))):
            raise ValueError(
                "scaled residual needs positive reference_scale per panel; "
                "a zero reference has no automatic scale",
            )
        with np.errstate(over="ignore", invalid="ignore"):
            answer = 100.0 * difference / scale[None, :, None]
        if not np.all(np.isfinite(answer)):
            raise ValueError("scaled residual overflowed; check reference_scale units")
        return (
            answer,
            r"$100\Delta/s_{\rm ref}$ [%]",
            "scaled",
        )
    if "percent" != mode:
        raise ValueError("residual must be percent, sigma, scaled or absolute")
    answer = np.full(difference.shape, np.nan)
    # No division is evaluated where the reference is exactly zero. A NaN
    # is a display mask, not a replacement physical prediction.
    np.divide(
        difference,
        reference[None, :, :],
        out=answer,
        where=0 != reference[None, :, :],
    )
    answer *= 100.0
    if np.any(~np.isfinite(answer) & (0 != reference[None, :, :])):
        raise ValueError("percent residual overflowed; use scaled or absolute mode")
    undefined = int(np.count_nonzero(0 == reference))
    if undefined:
        print(
            f"Percent residual undefined at {undefined} reference entries; "
            "use absolute or sigma mode to display those differences.",
        )
    return (
        answer,
        r"$100(f/f_{\rm ref}-1)$ [%]",
        "percent",
    )


def _range(values):
    """Fit a signed linear band with zero and ten-percent padding."""
    finite = np.asarray(values)[np.isfinite(values)]
    if 0 == finite.size:
        return -1.0, 1.0
    lower = min(0.0, float(np.min(finite)))
    upper = max(0.0, float(np.max(finite)))
    span = upper - lower
    if 0 == span:
        # The whole panel is exactly zero. This is an axis convention only.
        return -1.0, 1.0
    return lower - 0.1 * span, upper + 0.1 * span


def _styles(
    count,  # number of curves or panels to label
    param,  # parameter values indexing the plotted curves
    cmap,  # colormap for the parameter sweep
    legend,  # curve labels used in the legend
    marker,  # marker symbols for the plotted curves
    linestyle,  # line styles for the curves
    linewidth,  # line widths for the curves
):
    """Share curve colors with the parameter colorbar, without pale endpoints."""
    if legend is not None and len(legend) != count:
        raise ValueError("legend needs one label per curve")
    if param is None:
        # Colorblind-safe palette, cycled when no sweep parameter sets the
        # colors.
        category_colors = (
            "#0072B2",
            "#E69F00",
            "#CC79A7",
            "#56B4E9",
            "#D55E00",
            "black",
        )
        palette = []
        for index in range(count):
            palette.append(category_colors[index % len(category_colors)])
        mapping = None
    else:
        parameters = np.asarray(param, dtype=float)
        if parameters.shape != (count,) or not np.all(np.isfinite(parameters)):
            raise ValueError("param needs one finite value per curve")
        low = float(np.min(parameters))
        high = float(np.max(parameters))
        # Equal sweep values get a unit-wide color range, so the
        # normalization never divides by zero.
        if low == high:
            low -= 0.5
            high += 0.5
        # Keep only the 0.12 to 0.8 part of the colormap: its extreme ends
        # can be too pale or too dark to tell apart. The colorbar uses the
        # same restricted map, so it matches the curves.
        source = plt.get_cmap(cmap)
        sampled = source(np.linspace(
            0.12,
            0.8,
            256,
        ))
        readable = colors.LinearSegmentedColormap.from_list("threepcf", sampled)
        mapping = ScalarMappable(norm=colors.Normalize(low, high), cmap=readable)
        palette = mapping.to_rgba(parameters)
    # Redundant encoding: color, line width, marker and line style all
    # change from one curve to the next, so curves stay distinct without
    # color.
    settings = []
    for index in range(count):
        line = {
            "color": palette[index],
            "linewidth": (
                2.4,
                1.8,
                1.3,
                1.3,
            )[index % 4],
            "marker": (
                "o",
                "s",
                "D",
                "^",
            )[index % 4],
            "linestyle": [
                "solid",
                "dashed",
                "dashdot",
                "dashed",
            ][index % 4],
            "label": None if legend is None else legend[index],
        }
        # A user sequence replaces the default of that property and is
        # cycled when it is shorter than the number of curves.
        for name, sequence in (
            ("marker", marker),
            ("linestyle", linestyle),
            ("linewidth", linewidth),
        ):
            if sequence is not None:
                if (not isinstance(sequence, (
                    list,
                    tuple,
                    np.ndarray,
                ))
                        or not len(sequence)):
                    raise ValueError(f"{name} must be a nonempty sequence")
                line[name] = sequence[index % len(sequence)]
        settings.append(line)
        # Validate style choices without creating a figure. A misspelled
        # linestyle must not leave a half-constructed notebook plot behind.
        Line2D(
            [],
            [],
            **line,
        )
    return settings, mapping


def _line_panels(
    curves,  # predictions to compare on the same coordinate grid
    reference,  # prediction used as the reference curve
    labels,  # label printed in each panel
    coordinate_label,  # label of the coordinate on the horizontal axis
    quantity_label,  # label of the measured quantity
    param,  # parameter values indexing the plotted curves
    colorbarlabel,  # text labeling the parameter colorbar
    sigma,  # uncertainty used to express residuals in standard deviations
    residual,  # convention for displaying differences from the reference
    reference_scale,  # scale used for residuals relative to the reference
    legend,  # curve labels used in the legend
    marker,  # marker symbols for the plotted curves
    linestyle,  # line styles for the curves
    linewidth,  # line widths for the curves
    ylim,  # limits on the displayed vertical coordinate
    rescale,  # enable the per-panel power-of-ten scaling
    excluded,  # panels or tomographic combinations omitted from the plot
    ncols,  # number of columns of panels
    figsize,  # figure dimensions in inches
    show,  # display the finished figure
    xscale,  # horizontal-axis scale
    cmap,  # colormap for the parameter sweep
    data=None,  # measured data points and their uncertainties
    legendloc=None,  # position of the legend
    legendfontsize=13,  # legend text size
    xaxislabelsize=17,  # horizontal-axis label size
    yaxislabelsize=17,  # vertical-axis label size
    xaxisticklabelsize=13,  # horizontal-axis tick label size
    yaxisticklabelsize=13,  # vertical-axis tick label size
    bintextpos=(0.06, 0.86),  # position of the bin annotation in panel coordinates
    bintextsize=16,  # text size of the bin annotations
    markersize=4,  # marker size for the plotted samples
    colorbar=1,  # colorbar identifying the parameter values
    colorbarshrink=0.75,  # scale factor for the colorbar length
):
    """Draw checked real arrays using the shared data-vector panel conventions.

    _frames makes values[curve, panel, coordinate]. A reference transforms
    that bank before plotting; excluded panels remain labeled but contribute
    neither a line nor a shared row limit. The axes array has [row, column]
    order, with panel = row * ncols + column.

    Arguments:
      curves            = nonempty (coordinate, values[panel, coordinate]) list.
      reference         = optional matching pair for residual comparisons.
      labels            = one printed name per panel.
      coordinate_label  = horizontal label including coordinate units.
      quantity_label    = vertical label including observable units.
      param             = optional finite sweep value per curve.
      colorbarlabel     = optional label for the sweep colorbar.
      sigma             = errors[panel, coordinate] for data or sigma residuals.
      residual          = percent, sigma, scaled, or absolute convention.
      reference_scale   = optional positive scale per panel for scaled mode.
      legend            = optional name per curve.
      marker            = optional marker sequence cycled over curves.
      linestyle         = optional line-style sequence cycled over curves.
      linewidth         = optional line-width sequence cycled over curves.
      ylim              = optional increasing limits, global or per row.
      rescale           = 1 for an annotated power-of-ten scale, else None.
      excluded          = optional Boolean flag per panel.
      ncols             = positive number of panel columns.
      figsize           = optional figure dimensions in inches.
      show              = display toggle; None returns the figure and axes.
      xscale            = linear or log coordinate scale.
      cmap              = colormap for a parameter sweep.
      data              = optional observed (coordinate, values) pair.
      legendloc         = optional Matplotlib figure-legend location.
      legendfontsize    = legend text size in points.
      xaxislabelsize    = horizontal-axis label size in points.
      yaxislabelsize    = vertical-axis label size in points.
      xaxisticklabelsize = horizontal tick-label size in points.
      yaxisticklabelsize = vertical tick-label size in points.
      bintextpos        = two axes fractions or None for titles above panels.
      bintextsize       = panel-name size in points.
      markersize        = plotted marker size in points.
      colorbar          = whether to draw a parameter-sweep colorbar.
      colorbarshrink    = fraction of the available colorbar length.

    Returns:
      (figure, axes[nrow,ncol]) when show is None; otherwise None.

    Raises:
      ValueError or TypeError for inconsistent arrays or invalid layout options.

    Side effects:
      Creates a Matplotlib figure and displays it when show is not None.
    """
    # values[curve, panel, coordinate]: count curves drawn in each of the
    # panels.
    coordinate, values = _frames(curves=curves, name="curves")
    (
        count,
        panels,
        _,
    ) = values.shape
    if len(labels) != panels:
        raise ValueError("one panel label is required for each value row")
    if xscale not in ("linear", "log"):
        raise ValueError("xscale must be linear or log")
    if "log" == xscale and np.any(0 >= coordinate):
        raise ValueError("a logarithmic coordinate must be strictly positive")
    if isinstance(ncols, (bool, np.bool_)) or int(ncols) != ncols or 1 > ncols:
        raise ValueError("ncols must be a positive integer")
    # Never more columns than panels; nrows rounds panels / ncols up.
    ncols = min(int(ncols), panels)
    nrows = (panels + ncols - 1) // ncols
    if excluded is None:
        excluded = np.zeros(panels, dtype=bool)
    else:
        excluded = np.asarray(excluded)
        if excluded.shape != (panels,) or "b" != excluded.dtype.kind:
            raise ValueError("excluded must be a Boolean flag per panel")
    if bintextpos is not None:
        position = np.asarray(bintextpos, dtype=float)
        if (position.shape != (2,) or not np.all(np.isfinite(position))
                or np.any(0 > position) or np.any(1 < position)):
            raise ValueError("bintextpos must be None or two fractions in [0,1]")
    settings, mapping = _styles(
        count=count,
        param=param,
        cmap=cmap,
        legend=legend,
        marker=marker,
        linestyle=linestyle,
        linewidth=linewidth,
    )
    # Optional observed points: observed and uncertainty are
    # [panel, coordinate] arrays, drawn as error bars on an absolute plot.
    observed = None
    uncertainty = None
    if data is not None:
        observed_grid, observed_bank = _frames(curves=[data], name="data")
        if (not np.array_equal(observed_grid, coordinate)
                or observed_bank.shape[1:] != values.shape[1:]):
            raise ValueError("data must use exactly the curve grid and panel shape")
        observed = observed_bank[0]
        uncertainty = np.asarray(sigma, dtype=float)
        if (uncertainty.shape != observed.shape or np.any(0 > uncertainty)
                or not np.all(np.isfinite(uncertainty))):
            raise ValueError("data need finite nonnegative sigma [panel,coordinate]")
        if reference is not None:
            raise ValueError("data error bars belong to an absolute-value plot")
    # ordinate is the vertical-axis label. scaled[panel] is the display
    # factor alpha of each panel; 1 means unscaled.
    ordinate = quantity_label
    scaled = np.ones(panels)
    if reference is not None:
        reference_grid, reference_bank = _frames(curves=[reference], name="reference")
        if (not np.array_equal(reference_grid, coordinate)
                or reference_bank.shape[1:] != values.shape[1:]):
            raise ValueError("reference must use the exact curve grid and shape")
        # Excluded panels have no displayed residual, so their zero
        # references need no automatic comparison scale.
        if "scaled" == residual and reference_scale is None and np.any(excluded):
            reference_scale = np.max(np.abs(reference_bank[0]), axis=1)
            reference_scale[excluded] = 1.0
        (
            values,
            notation,
            units,
        ) = _residual(
            values=values,
            reference=reference_bank[0],
            mode=residual,
            sigma=sigma,
            reference_scale=reference_scale,
        )
        ordinate = notation if "original" != units else notation + " " + quantity_label
    elif rescale is not None:
        if 1 != rescale:
            raise ValueError("rescale is None or 1 for an annotated power-of-ten scale")
        # alpha = 10^-floor(log10(peak)) puts each panel's peak |value| in
        # [1, 10). An all-zero panel keeps alpha = 1.
        peaks = np.max(np.abs(values), axis=(0, 2))
        nonzero = 0 < peaks
        scaled[nonzero] = 10.0 ** (-np.floor(np.log10(peaks[nonzero])))
        values = values * scaled[None, :, None]
        if observed is not None:
            observed = observed * scaled[:, None]
            uncertainty = uncertainty * scaled[:, None]
        ordinate = r"$\alpha$ " + quantity_label
    bounds = None
    if ylim is not None:
        bounds = np.asarray(ylim, dtype=float)
        # One pair serves every row: bounds becomes [nrows, 2].
        if bounds.shape == (2,):
            bounds = np.tile(bounds, (nrows, 1))
        if (bounds.shape != (nrows, 2) or not np.all(np.isfinite(bounds))
                or np.any(bounds[:, 1] <= bounds[:, 0])):
            raise ValueError("ylim is one increasing pair or one pair per panel row")
    # Default size: 4.2 x 3.2 inches per panel, plus 0.6 inch for the
    # shared labels.
    if figsize is None:
        figsize = (4.2 * ncols, 3.2 * nrows + 0.6)
    # axes[row, column]; squeeze=False keeps the 2D array even for one
    # panel. A row shares its y axis only for residuals or rescaled values.
    figure, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=figsize,
        squeeze=False,
        sharex=True,
        sharey="row" if reference is not None or 1 == rescale else False,
        constrained_layout=True,
    )
    # Any failure after this point closes the figure, so a notebook keeps no
    # half-drawn plot.
    try:
        active = []
        annotations = []
        for panel, axis in enumerate(axes.flat):
            # Grid cells after the last panel stay hidden.
            if panel >= panels:
                axis.set_visible(False)
                continue
            active.append(axis)
            axis.set_xscale(xscale)
            if bintextpos is None:
                axis.set_title(
                    label=labels[panel],
                    fontsize=bintextsize,
                    pad=5,
                )
            else:
                annotation = axis.text(
                    x=bintextpos[0],
                    y=bintextpos[1],
                    s=labels[panel],
                    transform=axis.transAxes,
                    fontsize=bintextsize,
                )
                # Kept for the placement check after layout.
                annotations.append((panel, axis, annotation, labels[panel]))
            # A small aperture bank is clearer at its actual radii than with
            # several crowded logarithmic minor labels such as 2x10^1,3x10^1.
            if "log" == xscale and 6 >= coordinate.size:
                axis.xaxis.set_major_locator(FixedLocator(coordinate))
                axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
                axis.xaxis.set_minor_formatter(NullFormatter())
            axis.tick_params(axis="x", labelsize=xaxisticklabelsize)
            axis.tick_params(axis="y", labelsize=yaxisticklabelsize)
            # An excluded panel keeps its label and an "excluded" note but
            # draws no curve.
            if excluded[panel]:
                axis.text(
                    0.5,
                    0.45,
                    "excluded",
                    ha="center",
                    transform=axis.transAxes,
                )
                continue
            for curve in range(count):
                axis.plot(
                    coordinate,
                    values[curve, panel],
                    markersize=markersize,
                    **settings[curve],
                )
            axis.axhline(
                y=0.0,
                color="0.5",
                linewidth=0.6,
            )
            if observed is not None:
                axis.errorbar(
                    coordinate,
                    observed[panel],
                    yerr=uncertainty[panel],
                    fmt="o",
                    color="black",
                    markersize=markersize,
                    capsize=2,
                    label="Data",
                    zorder=5,
                )
            # Name the factor alpha that multiplied this panel: beside the
            # title, or in the lower-left corner of the panel.
            if reference is None and 1 == rescale and 1 != scaled[panel]:
                exponent = int(np.rint(np.log10(scaled[panel])))
                factor = rf"$\alpha=10^{{{exponent}}}$"
                if bintextpos is None:
                    axis.set_title(
                        label=labels[panel] + "  " + factor,
                        fontsize=bintextsize,
                        pad=5,
                    )
                else:
                    axis.text(
                        0.06,
                        0.06,
                        factor,
                        transform=axis.transAxes,
                        fontsize=max(10, bintextsize-3),
                    )
            # Every point of this panel is a masked zero-reference ratio.
            if not np.any(np.isfinite(values[:, panel])):
                axis.text(
                    0.5,
                    0.45,
                    "undefined reference ratio",
                    ha="center",
                    transform=axis.transAxes,
                    fontsize=10,
                )
        # Some Matplotlib versions merge logarithmic error-bar collection
        # coordinates into the automatic data limits. All curves and data use
        # this one declared coordinate grid, so set its bounds explicitly.
        # On a log axis the 3 percent margin is measured in ln(coordinate).
        if 1 < coordinate.size:
            limits = np.array([coordinate[0], coordinate[-1]])
            if "log" == xscale:
                limits = np.log(limits)
            margin = 0.03 * (limits[1] - limits[0])
            limits = limits + np.array([-margin, margin])
            if "log" == xscale:
                limits = np.exp(limits)
            axes[0, 0].set_xlim(limits)
        # Residuals and rescaled panels share one band per row. Absolute
        # unscaled panels retain their own physical amplitude range. A row
        # range covers every visible curve value and error-bar end.
        shared = reference is not None or 1 == rescale
        for row in range(nrows):
            selection = slice(row * ncols, min((row + 1) * ncols, panels))
            visible = ~excluded[selection]
            displayed_row = values[:, selection][:, visible].ravel()
            if observed is not None:
                row_observed = observed[selection][visible]
                row_uncertainty = uncertainty[selection][visible]
                displayed_row = np.concatenate(
                    (
                        displayed_row,
                        (row_observed - row_uncertainty).ravel(),
                        (row_observed + row_uncertainty).ravel(),
                    ),
                )
            row_range = _range(values=displayed_row)
            if bounds is not None:
                row_range = bounds[row]
            for column in range(ncols):
                panel = row * ncols + column
                if panel >= panels:
                    continue
                if excluded[panel]:
                    continue
                limits = row_range
                if not shared and bounds is None:
                    displayed = values[:, panel].ravel()
                    if observed is not None:
                        displayed = np.concatenate(
                            (
                                displayed,
                                observed[panel] - uncertainty[panel],
                                observed[panel] + uncertainty[panel],
                            ),
                        )
                    limits = _range(values=displayed)
                axes[row, column].set_ylim(limits)
        # One shared figure legend (above the grid by default), from the
        # first panel with labeled artists. A bad legendloc closes the
        # figure, then raises.
        if legend is not None or data is not None:
            for axis in active:
                handles, names = axis.get_legend_handles_labels()
                if handles:
                    location = "outside upper center" if legendloc is None else legendloc
                    try:
                        figure.legend(
                            handles=handles,
                            labels=names,
                            loc=location,
                            ncol=len(handles),
                            frameon=False,
                            fontsize=legendfontsize,
                        )
                    except (ValueError, TypeError):
                        plt.close(figure)
                        raise
                    break
        # colorbar = None, 0 or False suppresses the sweep colorbar.
        if mapping is not None and colorbar not in (
            None,
            0,
            False,
        ):
            bar = figure.colorbar(
                mapping,
                ax=active,
                shrink=colorbarshrink,
                pad=0.02,
            )
            if colorbarlabel is not None:
                bar.set_label(colorbarlabel, fontsize=15)
        figure.supxlabel(coordinate_label, fontsize=xaxislabelsize)
        figure.supylabel(ordinate, fontsize=yaxislabelsize)
        # Panels of a shared band are glued together with a near-zero gap.
        if shared and 1 < coordinate.size:
            figure.get_layout_engine().set(wspace=0.02, hspace=0.02)
        # Place each in-panel bin label clear of the data. Draw once so the
        # text boxes have their final pixel positions, then try the requested
        # position and three corners in turn. The lower-left corner comes
        # last, and only when the alpha factor is not there. When every
        # position collides, the label moves above the panel as its title.
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        for panel, axis, annotation, panel_label in annotations:
            error_bars = _error_bars(axis)
            initial_position = annotation.get_position()
            candidates = [
                initial_position,
                (0.06, 0.86),
                (0.80, 0.86),
                (0.80, 0.06),
            ]
            if not (reference is None and 1 == rescale
                    and 1 != scaled[panel]):
                candidates.append((0.06, 0.06))
            # dict.fromkeys keeps the candidates in order and drops a repeat
            # (the requested position can equal a corner). The else branch
            # of this for loop runs only when no position was clear.
            for position in dict.fromkeys(candidates):
                annotation.set_position(position)
                box = annotation.get_window_extent(renderer=renderer)
                collision = False
                for line in axis.lines:
                    width = line.get_linewidth()
                    marker = line.get_marker()
                    if marker not in (None, "None", "", " "):
                        width = max(width, line.get_markersize())
                    # Clearance in pixels: 2 plus half the line width or
                    # marker size, from points to pixels (points * dpi / 72).
                    padding = 2.0 + width * figure.dpi / 144.0
                    if _touches_box(line=line, box=box, radius=padding):
                        collision = True
                        break
                if not collision:
                    collision = _touches_error_bar(error_bars, box)
                if not collision:
                    for other in axis.texts:
                        if other is annotation or not other.get_visible():
                            continue
                        other_box = other.get_window_extent(renderer=renderer)
                        if box.padded(2.0).overlaps(other_box):
                            collision = True
                            break
                if not collision:
                    break
            else:
                annotation.remove()
                axis.set_title(panel_label, fontsize=bintextsize, pad=5)
        # In a glued row only the first column keeps y tick labels. Each
        # visible entry is (axes, is first column, is last panel of the row);
        # the helper hides x tick labels that would collide at a shared edge.
        if shared and 1 < coordinate.size:
            for row in range(nrows):
                visible = []
                for column in range(ncols):
                    panel = row * ncols + column
                    if panel < panels:
                        if 0 < column:
                            axes[row, column].tick_params(axis="y", labelleft=False)
                        visible.append(
                            (
                                axes[row, column],
                                0 == column,
                                panel == min((row+1)*ncols, panels)-1,
                            ),
                        )
                _hide_glued_edge_ticklabels(
                    panels=visible,
                    lo=axes[row, 0].get_xlim()[0],
                    hi=axes[row, 0].get_xlim()[1],
                    axis="x",
                    log="log" == xscale,
                )
        if show is not None:
            plt.show()
            return None
        return figure, axes
    except Exception:
        plt.close(figure)
        raise


def plot_Map3(
    map3,  # list of (R, values), with R[nR] in arcmin and values[ntriplet,nR]
    map3_ref=None,  # optional same-form reference on exactly the same R grid
    param=None,  # parameter values indexing the plotted curves
    colorbarlabel=None,  # text labeling the parameter colorbar
    *,
    triplets,  # integer[ntriplet,3] zero-based labels; order is preserved
    sigma=None,  # matching standard deviations, for residual="sigma" or data bars
    data=None,  # optional (R, observed values), requiring sigma, in absolute mode
    residual="percent",  # percent, sigma, scaled or absolute; used only with a reference
    reference_scale=None,  # scalar or [ntriplet] positive scale for scaled residuals
    legend=None,  # one label per curve
    marker=None,  # marker symbols for the plotted curves
    linestyle=None,  # line styles for the curves
    linewidth=None,  # line widths for the curves
    ylim=None,  # optional (lower,upper)
    rescale=None,  # 1 annotates a power-of-ten factor per absolute panel
    excluded=None,  # optional Boolean[ntriplet]; zeros alone never mean excluded
    ncols=5,  # number of columns of panels
    figsize=None,  # figure dimensions in inches
    show=1,  # display the finished figure
    cmap="viridis",  # colormap for the parameter sweep
    legendloc=None,  # position of the legend
    legendfontsize=13,  # legend text size
    xaxislabelsize=17,  # horizontal-axis label size
    yaxislabelsize=17,  # vertical-axis label size
    xaxisticklabelsize=13,  # horizontal-axis tick label size
    yaxisticklabelsize=13,  # vertical-axis tick label size
    bintextpos=(0.06, 0.86),  # None places the labels above the axes instead
    bintextsize=16,  # text size of the bin annotations
    markersize=4,  # marker size for the plotted samples
    colorbar=1,  # colorbar identifying the parameter values
    colorbarshrink=0.75,  # scale factor for the colorbar length
):
    """Plot equal-radius aperture skewness, one panel per ordered source triplet.

    Arguments:
      map3            = list of (R, values), with R[nR] in arcmin and
                        values[ntriplet,nR]. R is the common radius of all three
                        apertures, not a triangle-side cut.
      map3_ref        = optional same-form reference on exactly the same R grid.
      param           = one sweep value per curve.
      triplets        = integer[ntriplet,3] zero-based labels; order is preserved.
      sigma           = matching standard deviations, for residual="sigma" or data
                        bars.
      data            = optional (R, observed values), requiring sigma, in absolute
                        mode.
      excluded        = optional Boolean[ntriplet]; zeros alone never mean excluded.

      residual        = percent, sigma, scaled or absolute; used only with a
                        reference.
      reference_scale = scalar or [ntriplet] positive scale for scaled residuals; None
                        uses max(abs(reference)) in each panel, refusing a zero panel.

      marker, linestyle, linewidth = cycled sequences.
      cmap            = colormap for the parameter sweep.
      markersize      = marker size in points.

      ylim            = optional (lower,upper), or one pair per panel row, in
                        displayed units.
      rescale         = 1 annotates a power-of-ten factor per absolute panel; None
                        disables.
      xaxislabelsize, yaxislabelsize = shared axis-label sizes in points.
      xaxisticklabelsize, yaxisticklabelsize = tick-label sizes in points.

      colorbarlabel   = text labeling the parameter colorbar.
      legend          = one label per curve.
      legendloc       = shared legend location.
      legendfontsize  = shared legend font size.
      colorbar        = toggles the colorbar identifying the parameter values.
      colorbarshrink  = scale factor for the colorbar length.

      ncols           = number of columns of panels.
      figsize         = figure dimensions in inches.
      show            = display the finished figure.
      bintextpos      = panel-label position in axes fractions; None places the labels
                        above the axes instead.
      bintextsize     = text size of the bin annotations.

    Returns:
      0 with a named diagnostic for invalid input, None after display, or
      (figure, axes[nrows,ncols]) when show=None. Inputs are never modified.

    Percent is 100*(value/reference-1). A zero denominator is masked, never
    replaced by a floor. Absolute or sigma residuals retain those points.
    Diagonal error bars do not show cross correlations or a Fisher constraint.
    """
    try:
        # Validate here only to count the panels for the triplet labels;
        # _line_panels validates the same curves again before drawing.
        _, values = _frames(curves=map3, name="map3")
        labels = _triplets(values=triplets, count=values.shape[1])
        return _line_panels(
            curves=map3,
            reference=map3_ref,
            labels=labels,
            coordinate_label=r"$R$ [arcmin]",
            quantity_label=r"$\langle M_{\rm ap}^3\rangle$",
            param=param,
            colorbarlabel=colorbarlabel,
            sigma=sigma,
            residual=residual,
            reference_scale=reference_scale,
            legend=legend,
            marker=marker,
            linestyle=linestyle,
            linewidth=linewidth,
            ylim=ylim,
            rescale=rescale,
            excluded=excluded,
            ncols=ncols,
            figsize=figsize,
            show=show,
            xscale="log",
            cmap=cmap,
            data=data,
            legendloc=legendloc,
            legendfontsize=legendfontsize,
            xaxislabelsize=xaxislabelsize,
            yaxislabelsize=yaxislabelsize,
            xaxisticklabelsize=xaxisticklabelsize,
            yaxisticklabelsize=yaxisticklabelsize,
            bintextpos=bintextpos,
            bintextsize=bintextsize,
            markersize=markersize,
            colorbar=colorbar,
            colorbarshrink=colorbarshrink,
        )
    except (ValueError, TypeError) as error:
        print(f"Bad Input (Map3): {error}")
        return 0


def plot_ia_components(
    components,  # list of (x, values), values[ncomponent,nx], in supplied units
    components_ref=None,  # optional same-form reference on the exact same grid
    param=None,  # parameter values indexing the plotted curves
    colorbarlabel=None,  # text labeling the parameter colorbar
    *,
    component_labels,  # exact operator/field labels, one per row; no inferred sum
    coordinate_label,  # label of the coordinate on the horizontal axis
    quantity_label,  # label of the measured quantity
    sigma=None,  # uncertainty used to express residuals in standard deviations
    residual="percent",  # convention for displaying differences from the reference
    reference_scale=None,  # scale used for residuals relative to the reference
    legend=None,  # curve labels used in the legend
    marker=None,  # marker symbols for the plotted curves
    linestyle=None,  # line styles for the curves
    linewidth=None,  # line widths for the curves
    ylim=None,  # limits on the displayed vertical coordinate
    rescale=None,  # enable the per-panel power-of-ten scaling
    ncols=3,  # number of columns of panels
    figsize=None,  # figure dimensions in inches
    show=1,  # display the finished figure
    xscale="log",  # horizontal-axis scale
    cmap="viridis",  # colormap for the parameter sweep
    legendloc=None,  # position of the legend
    legendfontsize=13,  # legend text size
    xaxislabelsize=17,  # horizontal-axis label size
    yaxislabelsize=17,  # vertical-axis label size
    xaxisticklabelsize=13,  # horizontal-axis tick label size
    yaxisticklabelsize=13,  # vertical-axis tick label size
    bintextpos=(0.06, 0.86),  # position of the bin annotation in panel coordinates
    bintextsize=16,  # text size of the bin annotations
    markersize=4,  # marker size for the plotted samples
    colorbar=1,  # colorbar identifying the parameter values
    colorbarshrink=0.75,  # scale factor for the colorbar length
):
    """Show named signed IA contributions without adding or flipping any term.

    Arguments:
      components         = list of (x, values), values[ncomponent,nx], in supplied
                           units.
      components_ref     = optional same-form reference on the exact same grid.
      param              = one sweep value per curve, or None.
      component_labels   = exact operator/field labels, one per row; no inferred sum.

      sigma              = uncertainty used to express residuals in standard
                           deviations, as in plot_Map3.
      residual           = convention for displaying differences from the reference:
                           percent, sigma, scaled or absolute, as in plot_Map3.
      reference_scale    = scale used for scaled residuals relative to the reference,
                           as in plot_Map3.

      marker             = marker symbols cycled across the curves.
      linestyle          = line styles cycled across the curves.
      linewidth          = line widths cycled across the curves.
      cmap               = colormap for the parameter sweep.
      markersize         = marker size in points.

      coordinate_label   = label of the coordinate on the horizontal axis, including
                           the supplied units.
      quantity_label     = label of the measured quantity, including the supplied
                           units.
      ylim               = limits on the displayed vertical coordinate.
      rescale            = 1 annotates a per-panel power-of-ten factor; None
                           disables.
      xscale             = horizontal-axis scale.
      xaxislabelsize     = font size in points of the x-axis label.
      yaxislabelsize     = font size in points of the y-axis label.
      xaxisticklabelsize = font size in points of the x-axis tick numbers.
      yaxisticklabelsize = font size in points of the y-axis tick numbers.

      colorbarlabel      = text labeling the parameter colorbar.
      legend             = curve labels used in the legend.
      legendloc          = shared legend location.
      legendfontsize     = shared legend font size.
      colorbar           = toggles the colorbar identifying the parameter values.
      colorbarshrink     = scale factor for the colorbar length.

      ncols              = number of columns of panels.
      figsize            = figure dimensions in inches.
      show               = display the finished figure.
      bintextpos         = panel-label position in axes fractions; None places the
                           labels above the axes instead.
      bintextsize        = text size of the bin annotations.

    Returns:
      0 with a named diagnostic for invalid input, None after display, or
      (figure, axes) when show=None. Inputs are never modified.

    A component can cross zero or vanish exactly. Linear signed axes retain
    both cases. Operator coefficients and ordered field placements are
    different decompositions; summing overlapping contributions here would
    double count physics, so no Total curve is manufactured by the plotter.
    """
    try:
        return _line_panels(
            curves=components,
            reference=components_ref,
            labels=component_labels,
            coordinate_label=coordinate_label,
            quantity_label=quantity_label,
            param=param,
            colorbarlabel=colorbarlabel,
            sigma=sigma,
            residual=residual,
            reference_scale=reference_scale,
            legend=legend,
            marker=marker,
            linestyle=linestyle,
            linewidth=linewidth,
            ylim=ylim,
            rescale=rescale,
            excluded=None,
            ncols=ncols,
            figsize=figsize,
            show=show,
            xscale=xscale,
            cmap=cmap,
            legendloc=legendloc,
            legendfontsize=legendfontsize,
            xaxislabelsize=xaxislabelsize,
            yaxislabelsize=yaxislabelsize,
            xaxisticklabelsize=xaxisticklabelsize,
            yaxisticklabelsize=yaxisticklabelsize,
            bintextpos=bintextpos,
            bintextsize=bintextsize,
            markersize=markersize,
            colorbar=colorbar,
            colorbarshrink=colorbarshrink,
        )
    except (ValueError, TypeError) as error:
        print(f"Bad Input (IA components): {error}")
        return 0


def plot_natural_components(
    gamma,  # list of (x, complex[4,nx]) arrays on one declared triangle slice
    gamma_ref=None,  # optional matching reference; no phase conversion occurs here
    param=None,  # parameter values indexing the plotted curves
    colorbarlabel=None,  # text labeling the parameter colorbar
    *,
    coordinate_label,  # horizontal coordinate with units, e.g. phi[rad]
    slice_label,  # fixed side lengths/ratio and source triplet, shown in the legend
    projection,  # explicit shear-rotation convention, shown beside slice_label
    sigma=None,  # optional[8,nx], real rows0..3 then imaginary rows0..3
    residual="absolute",  # convention for displaying differences from the reference
    reference_scale=None,  # scale used for residuals relative to the reference
    legend=None,  # curve labels used in the legend
    marker=None,  # marker symbols for the plotted curves
    linestyle=None,  # line styles for the curves
    linewidth=None,  # line widths for the curves
    ylim=None,  # limits on the displayed vertical coordinate
    rescale=None,  # enable the per-panel power-of-ten scaling
    figsize=None,  # figure dimensions in inches
    show=1,  # display the finished figure
    xscale="linear",  # horizontal-axis scale
    cmap="viridis",  # colormap for the parameter sweep
    legendloc=None,  # position of the legend
    legendfontsize=13,  # legend text size
    xaxislabelsize=17,  # horizontal-axis label size
    yaxislabelsize=17,  # vertical-axis label size
    xaxisticklabelsize=13,  # horizontal-axis tick label size
    yaxisticklabelsize=13,  # vertical-axis tick label size
    bintextpos=(0.06, 0.86),  # position of the bin annotation in panel coordinates
    bintextsize=16,  # text size of the bin annotations
    markersize=4,  # marker size for the plotted samples
    colorbar=1,  # colorbar identifying the parameter values
    colorbarshrink=0.75,  # scale factor for the colorbar length
):
    """Show real and imaginary parts of all four Gamma components on one slice.

    Arguments:
      gamma              = list of (x, complex[4,nx]) arrays on one declared triangle
                           slice.
      gamma_ref          = optional matching reference; no phase conversion occurs
                           here.
      param              = one sweep value per curve, or None.

      sigma              = optional[8,nx], real rows0..3 then imaginary rows0..3.
      residual           = convention for displaying differences from the reference:
                           percent, sigma, scaled or absolute, as in plot_Map3.
      reference_scale    = scale used for scaled residuals relative to the reference,
                           as in plot_Map3.

      marker             = marker symbols cycled across the curves.
      linestyle          = line styles cycled across the curves.
      linewidth          = line widths cycled across the curves.
      cmap               = colormap for the parameter sweep.
      markersize         = marker size in points.

      coordinate_label   = horizontal coordinate with units, e.g. phi[rad].
      ylim               = limits on the displayed vertical coordinate.
      rescale            = 1 annotates a per-panel power-of-ten factor; None
                           disables.
      xscale             = horizontal-axis scale.
      xaxislabelsize     = font size in points of the x-axis label.
      yaxislabelsize     = font size in points of the y-axis label.
      xaxisticklabelsize = font size in points of the x-axis tick numbers.
      yaxisticklabelsize = font size in points of the y-axis tick numbers.

      colorbarlabel      = text labeling the parameter colorbar.
      slice_label        = fixed side lengths/ratio and source triplet, shown in the
                           legend.
      projection         = explicit shear-rotation convention, shown beside
                           slice_label.
      legend             = curve labels used in the legend.
      legendloc          = shared legend location.
      legendfontsize     = shared legend font size.
      colorbar           = toggles the colorbar identifying the parameter values.
      colorbarshrink     = scale factor for the colorbar length.

      figsize            = figure dimensions in inches.
      show               = display the finished figure.
      bintextpos         = panel-label position in axes fractions; None places the
                           labels above the axes instead.
      bintextsize        = text size of the bin annotations.

    Returns:
      0 with a named diagnostic for invalid input, None after display, or
      (figure, axes[2,4]) when show=None. Inputs are never modified.

    Conjugation and component ordering belong to the caller's physical
    convention. Imaginary zeros are valid signals, not excluded panels.
    The default absolute residual remains defined at those zeros.
    """
    figure = None
    try:
        coordinate, values = _frames(
            curves=gamma,
            name="gamma",
            complex_values=True,
        )
        if 4 != values.shape[1] or not slice_label or not projection:
            raise ValueError("four components, slice_label and projection are required")
        # Stack real parts over imaginary parts: complex[4, nx] becomes
        # real[8, nx], drawn as two rows of four panels (Re Gamma_0..3 on top).
        curves = []
        for curve in values:
            curves.append((coordinate, np.concatenate((curve.real, curve.imag), axis=0)))
        reference = None
        if gamma_ref is not None:
            ref_grid, ref_values = _frames(
                curves=[gamma_ref],
                name="gamma_ref",
                complex_values=True,
            )
            reference = (
                ref_grid,
                np.concatenate(
                    (ref_values[0].real, ref_values[0].imag),
                    axis=0,
                ),
            )
        labels = []
        for part in (r"\operatorname{Re}", r"\operatorname{Im}"):
            for component in range(4):
                labels.append(rf"${part}\Gamma_{component}$")
        # show=None returns the figure, so the slice label can be added below.
        result = _line_panels(
            curves=curves,
            reference=reference,
            labels=labels,
            coordinate_label=coordinate_label,
            quantity_label=r"$\Gamma$",
            param=param,
            colorbarlabel=colorbarlabel,
            sigma=sigma,
            residual=residual,
            reference_scale=reference_scale,
            legend=legend,
            marker=marker,
            linestyle=linestyle,
            linewidth=linewidth,
            ylim=ylim,
            rescale=rescale,
            excluded=None,
            ncols=4,
            figsize=figsize,
            show=None,
            xscale=xscale,
            cmap=cmap,
            legendloc=legendloc,
            legendfontsize=legendfontsize,
            xaxislabelsize=xaxislabelsize,
            yaxislabelsize=yaxislabelsize,
            xaxisticklabelsize=xaxisticklabelsize,
            yaxisticklabelsize=yaxisticklabelsize,
            bintextpos=bintextpos,
            bintextsize=bintextsize,
            markersize=markersize,
            colorbar=colorbar,
            colorbarshrink=colorbarshrink,
        )
        figure, axes = result
        # This label carries scientific information absent from the arrays;
        # it is not an automatic title such as "natural components".
        figure.supxlabel(
            coordinate_label + "\n" + slice_label + "; " + projection,
            fontsize=xaxislabelsize,
        )
        if show is not None:
            plt.show()
            return None
        return figure, axes
    except (ValueError, TypeError) as error:
        if figure is not None:
            plt.close(figure)
        print(f"Bad Input (natural components): {error}")
        return 0


def plot_Gamma(
    gamma,  # two angle coordinates and the complex shear values
    gamma_ref=None,  # optional matching tuple; reference comparison uses residual
    param=None,  # accepted for shared plotting signatures
    colorbarlabel=None,  # optional explicit colorbar label including normalization
    *,
    triplets,  # zero-based integer[ntriplet,3] source labels
    opening_angle_deg,  # triangle opening angles in degrees
    projection,  # shear projection defining the component
    component=0,  # index of the natural shear component
    part="real",  # real or imaginary part to plot
    residual="percent",  # percent, sigma, scaled or absolute as in plot_Map3
    reference_scale=None,  # optional positive scalar or [ntriplet] for scaled residual
    sigma=None,  # optional positive[ntriplet,ntheta1,ntheta2] for sigma residual
    limits=None,  # optional increasing color bounds; must include every finite value
    ncols=4,  # number of columns of panels
    figsize=None,  # figure dimensions in inches
    show=1,  # display the finished figure
    cmap="RdBu_r",  # colormap for the signed shear map
    xaxislabelsize=17,  # horizontal-axis label size
    yaxislabelsize=17,  # vertical-axis label size
    xaxisticklabelsize=13,  # horizontal-axis tick label size
    yaxisticklabelsize=13,  # vertical-axis tick label size
    bintextpos=(0.06, 0.88),  # position of the bin annotation in panel coordinates
    bintextsize=16,  # text size of the bin annotations
    colorbar=1,  # toggle for the map-value colorbar
    colorbarshrink=0.85,  # scale factor for the colorbar length
):
    """Draw one Gamma component over its two triangle sides at a fixed angle.

    Arguments:
      gamma              = (theta1,theta2,values), positive arcmin axes and complex
                           values [ntriplet,4,ntheta1,ntheta2]. Neither side nor
                           source order is changed.
      gamma_ref          = optional matching tuple; reference comparison uses
                           residual.
      param              = accepted for shared plotting signatures; must be None (map
                           colors encode signal, so a parameter sweep needs separate
                           calls).
      triplets           = zero-based integer[ntriplet,3] source labels.

      opening_angle_deg  = the declared opening angle, in degrees.
      projection         = the declared shear-rotation convention.
      component          = natural component index 0..3.
      part               = the real or imaginary part to plot: "real" or "imag".

      residual           = percent, sigma, scaled or absolute as in plot_Map3.
      reference_scale    = optional positive scalar or [ntriplet] for scaled residual.
      sigma              = optional positive[ntriplet,ntheta1,ntheta2] for sigma
                           residual.

      colorbarlabel      = optional explicit colorbar label including normalization.
      limits             = optional increasing color bounds; must include every finite
                           value.
      cmap               = colormap of the signed map.
      colorbar           = colorbar toggle, as in plot_Map3.
      colorbarshrink     = scale factor for the colorbar length.

      xaxislabelsize     = font size in points of the x-axis label.
      yaxislabelsize     = font size in points of the y-axis label.
      xaxisticklabelsize = font size in points of the x-axis tick numbers.
      yaxisticklabelsize = font size in points of the y-axis tick numbers.

      ncols              = number of columns of panels.
      figsize            = figure dimensions in inches.
      show               = display the finished figure.
      bintextpos         = panel-label position in axes fractions; None places the
                           labels above the axes instead.
      bintextsize        = text size of the bin annotations.

    Returns:
      0 with a named diagnostic for invalid input, None after display, or
      (figure, axes) when show=None. Inputs are never modified.

    This is the two-side diagnostic used for ReGamma0 in Figures 1 and 2 of
    the TATT three-point study (arXiv:2601.09133); TATT is the tidal
    alignment and tidal torquing model. It draws supplied calculations; it
    does not reproduce that paper's physical inputs.

    Gray cells mark an undefined percent ratio, and the colorbar states
    their count. No percentile clipping is applied.
    """
    try:
        if param is not None or part not in ("real", "imag"):
            raise ValueError("param must be None and part must be real or imag")
        if (isinstance(component, bool) or not isinstance(component, (int, np.integer))
                or not 0 <= component <= 3):
            raise ValueError("component must be an integer 0..3")
        if bintextpos is not None:
            position = np.asarray(bintextpos, dtype=float)
            if (position.shape != (2,) or not np.all(np.isfinite(position))
                    or np.any(0 > position) or np.any(1 < position)):
                raise ValueError("bintextpos must be None or two fractions in [0,1]")
        if (not np.isfinite(opening_angle_deg) or not 0 < opening_angle_deg < 180
                or not projection):
            raise ValueError("declare 0<opening_angle_deg<180 and projection")
        (
            first,
            second,
            values,
        ) = _gamma_map(gamma=gamma)
        labels = _triplets(values=triplets, count=values.shape[0])
        # selected[ntriplet, ntheta1, ntheta2]: the chosen part of one
        # natural component, one map per source triplet.
        selected = values[:, int(component)].real
        symbol = rf"$\operatorname{{Re}}\Gamma_{component}$"
        if "imag" == part:
            selected = values[:, int(component)].imag
            symbol = rf"$\operatorname{{Im}}\Gamma_{component}$"
        if gamma_ref is not None:
            (
                ref_first,
                ref_second,
                ref_values,
            ) = _gamma_map(gamma=gamma_ref)
            if (not np.array_equal(first, ref_first)
                    or not np.array_equal(second, ref_second)
                    or values.shape != ref_values.shape):
                raise ValueError("reference needs identical side grids and array shape")
            baseline = ref_values[:, int(component)].real
            if "imag" == part:
                baseline = ref_values[:, int(component)].imag
            errors = None
            if sigma is not None:
                errors = np.asarray(sigma)
                if errors.shape != selected.shape:
                    raise ValueError("sigma needs exactly [ntriplet,ntheta1,ntheta2]")
                errors = errors.reshape(selected.shape[0], -1)
            # _residual works on [curve, panel, x] banks: the two side axes
            # are flattened into x, then the map shape is restored.
            (
                transformed,
                notation,
                units,
            ) = _residual(
                values=selected.reshape(
                    1,
                    selected.shape[0],
                    -1,
                ),
                reference=baseline.reshape(baseline.shape[0], -1),
                mode=residual,
                sigma=errors,
                reference_scale=reference_scale,
            )
            selected = transformed[0].reshape(selected.shape)
            symbol = notation if "original" != units else notation + " " + symbol
        if isinstance(ncols, (bool, np.bool_)) or int(ncols) != ncols or 1 > ncols:
            raise ValueError("ncols must be a positive integer")
        ncols = min(int(ncols), len(labels))
        nrows = (len(labels) + ncols - 1) // ncols
        # Default color limits are symmetric, +-max|value|, so zero sits at
        # the center of the diverging colormap. Supplied limits must contain
        # every finite value: no cell is clipped.
        finite = selected[np.isfinite(selected)]
        if limits is None:
            maximum = 1.0 if 0 == finite.size else float(np.max(np.abs(finite)))
            if 0 == maximum:
                maximum = 1.0
            limits = (-maximum, maximum)
        else:
            limits = np.asarray(limits, dtype=float)
            if (limits.shape != (2,) or not np.all(np.isfinite(limits))
                    or limits[1] <= limits[0]):
                raise ValueError("limits must be a finite increasing pair")
            if finite.size and (np.min(finite) < limits[0] or np.max(finite) > limits[1]):
                raise ValueError("limits would clip values; include the complete range")
        if figsize is None:
            figsize = (4 * ncols + 0.7, 3.6 * nrows)
        # A copy of the colormap draws undefined (NaN) cells gray without
        # changing the registered colormap.
        palette = plt.get_cmap(cmap).copy()
        palette.set_bad("0.55")
        figure, axes = plt.subplots(
            nrows=nrows,
            ncols=ncols,
            figsize=figsize,
            squeeze=False,
            sharex=True,
            sharey=True,
            constrained_layout=True,
        )
        active = []
        for panel, axis in enumerate(axes.flat):
            if panel >= len(labels):
                axis.set_visible(False)
                continue
            active.append(axis)
            # pcolormesh expects [y,x]; this transpose preserves the public
            # [theta1,theta2] axes and does not exchange their source labels.
            image = axis.pcolormesh(
                first,
                second,
                selected[panel].T,
                shading="nearest",
                cmap=palette,
                vmin=limits[0],
                vmax=limits[1],
                rasterized=True,
            )
            axis.set_xscale("log")
            axis.set_yscale("log")
            # A two-decade map needs an intermediate labeled radius; the
            # default decade-only ticks can show just one value here.
            for direction, side in ((axis.xaxis, first), (axis.yaxis, second)):
                if 2 > np.log10(side[-1] / side[0]):
                    direction.set_major_locator(LogLocator(subs=(1.0, 3.0)))
                    direction.set_major_formatter(
                        FuncFormatter(lambda value, _: f"{value:g}"),
                    )
            if bintextpos is None:
                axis.set_title(labels[panel], fontsize=bintextsize, pad=5)
            else:
                axis.text(
                    x=position[0],
                    y=position[1],
                    s=labels[panel],
                    transform=axis.transAxes,
                    fontsize=bintextsize,
                )
            axis.tick_params(axis="x", labelsize=xaxisticklabelsize)
            axis.tick_params(axis="y", labelsize=yaxisticklabelsize)
        label = symbol if colorbarlabel is None else colorbarlabel
        undefined = int(np.count_nonzero(~np.isfinite(selected)))
        if undefined:
            label += f"; gray: {undefined} undefined cells"
        if colorbar not in (
            None,
            0,
            False,
        ):
            bar = figure.colorbar(
                image,
                ax=active,
                shrink=colorbarshrink,
                pad=0.02,
            )
            bar.set_label(label, fontsize=15)
        figure.supxlabel(
            r"$\theta_1$ [arcmin]" + "\n"
                         + rf"$\phi={opening_angle_deg:g}^\circ$; " + projection,
            fontsize=xaxislabelsize,
        )
        figure.supylabel(r"$\theta_2$ [arcmin]", fontsize=yaxislabelsize)
        if show is not None:
            plt.show()
            return None
        return figure, axes
    except (ValueError, TypeError) as error:
        # figure exists only when the error came after plt.subplots.
        if "figure" in locals():
            plt.close(figure)
        print(f"Bad Input (Gamma map): {error}")
        return 0


def _gamma_map(gamma):
    """Validate a rectangular two-side Gamma grid without changing its order.

    Returns:
      (theta1[ntheta1], theta2[ntheta2], values[ntriplet,4,ntheta1,ntheta2]),
      with the side grids in arcmin and values complex.
    """
    if not isinstance(gamma, (list, tuple)) or 3 != len(gamma):
        raise ValueError("gamma needs (theta1,theta2,values)")
    first = np.asarray(gamma[0], dtype=float)
    second = np.asarray(gamma[1], dtype=float)
    for axis in (first, second):
        if (1 != axis.ndim or 2 > axis.size or not np.all(np.isfinite(axis))
                or np.any(0 >= axis) or np.any(0 >= np.diff(axis))):
            raise ValueError(
                "both side grids need at least two positive increasing nodes",
            )
    values = np.asarray(gamma[2])
    if (4 != values.ndim or 0 == values.shape[0]
            or values.shape[1:] != (
                4,
                first.size,
                second.size,
            )
            or not np.all(np.isfinite(values))):
        raise ValueError("Gamma must be finite [ntriplet,4,ntheta1,ntheta2]")
    return (
        first,
        second,
        values,
    )


def plot_code_comparison(
    x,  # common increasing[nx] coordinates with declared units
    reference,  # prediction used as the reference curve
    ported,  # prediction from the native port
    labels=None,  # one physical component label per row, or numbered series
    *,
    coordinate_label,  # label of the coordinate on the horizontal axis
    quantity_label,  # label of the measured quantity
    residual="scaled",  # scaled(default), absolute, sigma or pointwise percent
    reference_scale=None,  # positive scalar/[nseries] for scaled mode
    sigma=None,  # positive[nseries,nx] errors for sigma mode
    legend=("C port",),  # curve labels used in the legend
    ncols=3,  # number of columns of panels
    figsize=None,  # figure dimensions in inches
    show=1,  # display the finished figure
    xscale="linear",  # horizontal-axis scale
    **plot_options,  # additional named display controls accepted by plot_ia_components
):
    """Show a source-versus-port residual without computing either prediction.

    Arguments:
      x                = common increasing[nx] coordinates with declared units.
      reference, ported = real[nseries,nx] arrays, the source and the ported
          predictions; complete arrays belong in the comparison record even if
          these plotted rows are only slices.
      labels           = one physical component label per row, or numbered series.
      sigma            = positive[nseries,nx] errors for sigma mode.

      residual         = scaled, absolute, sigma or pointwise percent
                         (default: scaled).
      reference_scale  = positive scalar/[nseries] for scaled mode; None uses each
                         reference row's peak absolute value and refuses all-zero
                         rows.

      coordinate_label = label of the coordinate on the horizontal axis, including
                         the supplied units.
      quantity_label   = label of the measured quantity, including the supplied
                         units.
      legend           = curve labels used in the legend.
      xscale           = horizontal-axis scale.

      ncols            = number of columns of panels.
      figsize          = figure dimensions in inches.
      show             = display the finished figure.
      plot_options     = additional named display controls accepted by
                         plot_ia_components.

    Returns:
      0 with a named diagnostic for invalid input, None after display, or
      (figure, axes) when show=None. No array is changed or saved.

    Scaled residuals are percent of a fixed reference amplitude, not a
    pointwise percent difference or statistical significance. For exactly
    zero reference rows choose absolute mode or supply a physical scale.
    """
    # Without labels the rows are named Series 1, Series 2, ...; the
    # reference sets their count. plot_options pass through unchanged.
    if labels is None:
        shape = np.shape(reference)
        if 2 != len(shape):
            print("Bad Input (code comparison): reference must have two axes")
            return 0
        labels = [f"Series {index+1}" for index in range(shape[0])]
    return plot_ia_components(
        components=[(x, ported)],
        components_ref=(x, reference),
        component_labels=labels,
        coordinate_label=coordinate_label,
        quantity_label=quantity_label,
        residual=residual,
        reference_scale=reference_scale,
        sigma=sigma,
        legend=legend,
        ncols=ncols,
        figsize=figsize,
        show=show,
        xscale=xscale,
        **plot_options,
    )


def plot_parameter_errors(
    names,  # unique ordered parameter identifiers; the plot never sorts them
    errors,  # list of finite positive[nparameter] marginalized sigma arrays
    errors_ref=None,  # optional finite positive[nparameter] reference errors
    legend=None,  # one calculation label per error array, or numbered curves
    labels=None,  # optional mathematical display labels matching names
    *,
    figsize=None,  # figure dimensions in inches
    show=1,  # display the finished figure
):
    """Compare supplied marginalized parameter errors or their reference ratios.

    Arguments:
      names         = unique ordered parameter identifiers; the plot never sorts them.
      errors        = list of finite positive[nparameter] marginalized sigma arrays.
      errors_ref    = optional finite positive[nparameter] reference errors; ratios
                      below1 mean smaller marginalized errors for that parameter.
      legend        = one calculation label per error array, or numbered curves.
      labels        = optional mathematical display labels matching names.
      figsize, show = inches and display/return control.

    Returns:
      0 with a named diagnostic for invalid input, None after display, or
      (figure, axis) when show=None. No Fisher inversion is performed.

    Raises:
      ValueError when the finished legend overlaps the axes or leaves the figure.

    Without a reference, one axis mixes parameter units and is useful only
    when the supplied errors have an agreed common unit or normalization.
    Ratios compare the same parameter and prior definition. Conditional
    errors 1/sqrt(F_aa) must not be labeled marginalized errors here.

    Lines join categorical positions only to identify a calculation; they
    do not interpolate between different physical parameters. Colors, marker
    shapes and widths distinguish calculations. An outside legend is checked
    against the whole axes rectangle after layout, which also excludes all
    clipped data and reference lines from its bounding rectangle.
    """
    figure = None
    try:
        if (not isinstance(names, (list, tuple)) or not names
                or len(set(names)) != len(names)):
            raise ValueError("names must be a nonempty sequence of unique identifiers")
        values = np.asarray(errors, dtype=float)
        if (2 != values.ndim or 0 == values.shape[0]
                or values.shape[1] != len(names) or np.any(0 >= values)
                or not np.all(np.isfinite(values))):
            raise ValueError("errors must be positive finite [calculation,parameter]")
        labels = names if labels is None else labels
        if len(labels) != len(names):
            raise ValueError("labels must match the parameter count")
        ylabel = r"Marginalized $\sigma(p)$ [declared units]"
        if errors_ref is not None:
            baseline = np.asarray(errors_ref, dtype=float)
            if (baseline.shape != (len(names),) or np.any(0 >= baseline)
                    or not np.all(np.isfinite(baseline))):
                raise ValueError("errors_ref must be positive finite [parameter]")
            with np.errstate(over="ignore"):
                values = values / baseline[None, :]
            if not np.all(np.isfinite(values)):
                raise ValueError("parameter error ratios must be finite")
            ylabel = r"$\sigma(p)/\sigma_{\rm ref}(p)$"
        if legend is None:
            legend = [f"Calculation {index+1}" for index in range(len(values))]
        if len(legend) != len(values):
            raise ValueError("legend needs one label per calculation")
        if figsize is None:
            figsize = (max(7.0, 0.7 * len(names)), 4.8)
        figure, axis = plt.subplots(figsize=figsize, constrained_layout=True)
        # One categorical position per parameter. The calculations sit side
        # by side within a 0.7-wide slot around it, so markers do not overlap.
        locations = np.arange(len(names))
        width = 0.7 / len(values)
        colors = (
            "#0072B2",
            "#E69F00",
            "#CC79A7",
            "#56B4E9",
            "#D55E00",
            "#000000",
        )
        markers = (
            "o",
            "s",
            "D",
            "^",
            "v",
            "P",
        )
        widths = (
            2.4,
            1.8,
            1.3,
            0.9,
        )
        for index, row in enumerate(values):
            shifted = locations + (index - (len(values)-1)/2) * width
            axis.plot(
                shifted,
                row,
                markersize=6,
                marker=markers[index % 6],
                linewidth=widths[index % 4],
                color=colors[index % 6],
                label=legend[index],
            )
        if errors_ref is not None:
            axis.axhline(
                y=1.0,
                color="0.4",
                linestyle="dashed",
                linewidth=1,
            )
        axis.set_xticks(
            locations,
            labels=labels,
            rotation=35,
            ha="right",
        )
        axis.set_ylabel(ylabel, fontsize=17)
        axis.tick_params(axis="both", labelsize=14)
        displayed = values.ravel()
        if errors_ref is not None:
            displayed = np.concatenate((displayed, np.array([1.0])))
        axis.set_ylim(_range(values=displayed))
        # Add the legend, then draw once so the legend and the axes have
        # their final pixel boxes.
        key = figure.legend(
            loc="outside upper center",
            ncol=min(len(values), 2),
            frameon=False,
            fontsize=13,
        )
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        key_box = key.get_window_extent(renderer=renderer).padded(2.0)
        axes_box = axis.get_tightbbox(renderer=renderer)
    except (ValueError, TypeError) as error:
        if figure is not None:
            plt.close(fig=figure)
        print(f"Bad Input (parameter errors): {error}")
        return 0

    # These layout checks sit outside the try block: they raise ValueError
    # to the caller instead of printing a Bad Input message.
    if key_box.overlaps(axes_box):
        plt.close(fig=figure)
        raise ValueError("Outside legend overlaps the parameter axes.")
    if (key_box.x0 < figure.bbox.x0 or key_box.x1 > figure.bbox.x1
            or key_box.y0 < figure.bbox.y0
            or key_box.y1 > figure.bbox.y1):
        plt.close(fig=figure)
        raise ValueError("Increase figsize to contain the outside legend.")
    if show is not None:
        plt.show()
        return None
    return figure, axis


def _touches_box(
    line,  # visible Matplotlib Line2D artist
    box,  # text bounding box in display pixels
    radius,  # extra clearance in pixels, including marker/line thickness
):
    """Check the actually drawn line/markers within a rectangular clip region.

    The text rectangle expands by the supplied display-space radius.
    Clipping then removes invisible parts of that rectangle before the
    path is tested. A marker-only series contributes vertices, not segments.

    Arguments:
      line   = visible Matplotlib Line2D artist.
      box    = text bounding box in display pixels.
      radius = extra clearance in pixels, including marker/line thickness.

    Returns:
      True when a drawn path or marker intersects the expanded visible box.

    Raises:
      ValueError for custom clipping or marker subsampling not checked here.
    """
    # Keep only the part of the padded box inside the line's clip rectangle:
    # a line segment outside the axes is not drawn.
    target = box.padded(radius)
    if line.get_clip_on():
        if line.get_clip_path() is not None:
            raise ValueError("This label check supports rectangular line clipping only.")
        clip = line.get_clip_box()
        if clip is not None:
            target = Bbox.intersection(target, clip)
            if target is None:
                return False
    # The line's vertices in display pixels. A visible line style tests the
    # connecting segments; a visible marker tests each vertex.
    path = line.get_path().transformed(line.get_transform())
    if line.get_linestyle() not in (
        None,
        "None",
        "",
        " ",
    ):
        if path.intersects_bbox(target, filled=False):
            return True
    if line.get_marker() not in (
        None,
        "None",
        "",
        " ",
    ):
        if line.get_markevery() is not None:
            raise ValueError("This label check requires markers at every supplied point.")
        for point in path.vertices:
            if np.all(np.isfinite(point)) and target.contains(*point):
                return True
    return False


def _error_bars(axis):
    """Collect visible error-bar segments in display pixels after layout.

    Returns:
      list of (path, clip box or None) pairs, one per error-bar segment.

    Raises:
      ValueError for a visible collection that is not a LineCollection.
    """
    # Matplotlib draws error bars as a LineCollection. Any other visible
    # collection is refused rather than left unchecked.
    paths = []
    for collection in axis.collections:
        if not collection.get_visible() or 0.0 == collection.get_alpha():
            continue
        if not isinstance(collection, LineCollection):
            raise ValueError("This label check supports error-bar line collections only.")
        clip = collection.get_clip_box() if collection.get_clip_on() else None
        for segment in collection.get_segments():
            if 2 <= len(segment):
                path = Path(collection.get_transform().transform(segment))
                paths.append((path, clip))
    return paths


def _touches_error_bar(
    paths,  # error bars in display coordinates
    box,  # label bounds in pixels
):
    """Return True when a visible error-bar segment touches a label box.

    The box is padded by 2 pixels and cut to each bar's clip rectangle: an
    error bar hidden outside the panel cannot obscure its label.
    """
    for path, clip in paths:
        target = box.padded(2.0)
        if clip is not None:
            target = Bbox.intersection(target, clip)
        if target is not None and path.intersects_bbox(target, filled=False):
            return True
    return False


def check_figure_labels(figure):
    """Refuse annotation or legend placement that touches a plotted line.

    The figure is drawn once, then every visible text and legend box is
    tested in display pixels. The check covers connected or marker-only
    lines, error-bar line collections, filled patches, rectangular line
    clipping and markers at every point. Other collection types fail
    rather than go unchecked. Hidden artists are ignored. Tick labels are
    not checked, and no artist is moved.

    Arguments:
      figure = Matplotlib figure with line plots and optional annotations.

    Returns:
      None after drawing and checking the final layout.

    Raises:
      ValueError naming a label that intersects a line, error bar, or filled
      patch, or a legend that extends beyond the figure. The caller can move
      the annotation, change its layout, or increase the available figure size.
    """
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    # labels: the boxes to check (figure texts and legends, then each visible
    # axes' texts, title, axis labels and legend). lines, filled_paths and
    # segment_paths: the marks those boxes must clear.
    labels = list(figure.texts) + list(figure.legends)
    lines = []
    filled_paths = []
    segment_paths = []
    for axis in figure.axes:
        if not axis.get_visible():
            continue
        labels.extend(axis.texts)
        labels.extend([
            axis.title,
            axis.xaxis.label,
            axis.yaxis.label,
        ])
        legend = axis.get_legend()
        if legend is not None:
            labels.append(legend)
        for line in axis.lines:
            if line.get_visible() and 0.0 != line.get_alpha():
                lines.append(line)
        segment_paths.extend(_error_bars(axis))
        for patch in axis.patches:
            if patch.get_visible() and 0.0 != patch.get_alpha():
                filled_paths.append((
                    patch.get_path().transformed(patch.get_transform()),
                    axis.bbox if patch.get_clip_on() else None,
                ))
    for label in labels:
        if not label.get_visible():
            continue
        # An empty title or axis label occupies no space.
        if hasattr(label, "get_text") and not label.get_text():
            continue
        box = label.get_window_extent(renderer=renderer)
        for line in lines:
            # The geometric path contains line segments, while markers have
            # a finite size in points. Expand the text box by that radius
            # and a two-pixel gap before checking the full transformed path.
            # The radius is in points; points * dpi / 72 are pixels.
            radius = line.get_linewidth() / 2.0
            if line.get_marker() not in (
                None,
                "None",
                "",
                " ",
            ):
                radius = max(radius, line.get_markersize() / 2.0)
            padding = 2.0 + radius * figure.dpi / 72.0
            if _touches_box(
                line=line,
                box=box,
                radius=padding,
            ):
                name = label.get_text() if hasattr(label, "get_text") else "legend"
                raise ValueError(f"Move {name}: its label touches a plotted line.")
        if _touches_error_bar(segment_paths, box):
            name = label.get_text() if hasattr(label, "get_text") else "legend"
            raise ValueError(f"Move {name}: its label touches an error bar.")
        for path, clip in filled_paths:
            target = box.padded(2.0)
            if clip is not None:
                target = Bbox.intersection(target, clip)
            if target is not None and path.intersects_bbox(target, filled=True):
                name = label.get_text() if hasattr(label, "get_text") else "legend"
                raise ValueError(f"Move {name}: its label touches a filled patch.")
    # A figure legend placed outside the axes must still fit in the figure.
    for legend in figure.legends:
        box = legend.get_window_extent(renderer=renderer)
        if (box.x0 < figure.bbox.x0 or box.x1 > figure.bbox.x1
                or box.y0 < figure.bbox.y0 or box.y1 > figure.bbox.y1):
            raise ValueError("Increase figure size to contain the shared legend.")


def plot_ia_operator_placement(
    radius,  # increasing equal-aperture radii [nrow], in arcminutes
    values,  # signed moments [5,8,nrow]
    title="",  # optional source-triple/assumption label above both panels
    show=1,  # display by default; None returns figure/axes
):
    """Compare operator and galaxy-placement contributions at one source triple.

    Arguments:
      radius = increasing equal-aperture radii [nrow], in arcminutes.
      values = signed moments [5,8,nrow]; operator order is gravity, linear
               alignment, density weighting, tidal torque, velocity shear.
               Placement order is GGG, GGI, GIG, IGG, GII, IIG, IGI, III.
      title  = optional source-triple/assumption label above both panels.
      show   = display by default; None returns figure/axes without displaying.

    Returns:
      (figure, axes[2]) when show is None, None after display, or 0 after
      printing one input error.

    Raises:
      ValueError if the selected figure size cannot fit a legend below the axes.

    Side effects:
      Creates a Matplotlib figure; no rcParams or physical state is changed.
    """
    try:
        angles = np.asarray(radius, dtype=float)
        components = np.asarray(values, dtype=float)
        if (1 != angles.ndim or 2 > angles.size or np.any(0.0 >= angles)
                or np.any(0.0 >= np.diff(angles)) or not np.all(np.isfinite(angles))
                or components.shape != (
                    5,
                    8,
                    angles.size,
                )
                or not np.all(np.isfinite(components))
                or np.any(0.0 == components[0, 0])):
            raise ValueError(
                "Supply increasing radii and finite [5,8,nrow] terms with nonzero GGG."
            )
    except (ValueError, TypeError) as error:
        print(f"Bad Input (IA operator placement): {error}")
        return 0

    # operator 0 (gravity) with placement 0 (GGG): the normalizing moment
    gravity = components[0, 0]
    # sum over the eight galaxy placements for each operator, in units
    # of the gravity-only GGG moment
    # numpy warnings are silenced here because every result is tested for
    # finite values right below. operator_curves is [5, nrow].
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        operator_curves = np.sum(components, axis=1) / gravity[None, :]
        # Keep the density-weighting and tidal-torque terms (operators 2
        # and 3) per placement: residual is [8, nrow].
        residual = np.sum(components[2:4], axis=0) / gravity[None, :]
        # The four IA operators summed; gravity (operator 0) is left out.
        operator_total = np.sum(operator_curves[1:], axis=0)
        placement_curves = (
            np.sum(residual[1:4], axis=0),
            np.sum(residual[4:7], axis=0),
            residual[7],
        )
    if (not np.all(np.isfinite(operator_curves))
            or not np.all(np.isfinite(residual))
            or not np.all(np.isfinite(operator_total))
            or not np.all(np.isfinite(placement_curves))):
        print("Bad Input (IA operator placement): normalized terms must be finite.")
        return 0

    figure, axes = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(10.0, 5.2),
    )
    colors = (
        "#0072B2",
        "#E69F00",
        "#CC79A7",
        "#56B4E9",
    )
    styles = (
        "-",
        "--",
        "-.",
        "--",
    )
    markers = (
        "o",
        "s",
        "^",
        "D",
    )
    widths = (
        2.4,
        1.8,
        1.3,
        1.3,
    )
    labels = (
        "Linear alignment",
        "Density weighting",
        "Tidal torque",
        "Velocity shear",
    )
    for index in range(4):
        axes[0].plot(
            angles,
            operator_curves[index + 1],
            color=colors[index],
            linestyle=styles[index],
            marker=markers[index],
            linewidth=widths[index],
            label=labels[index],
        )
    axes[0].plot(
        angles,
        operator_total,
        color="black",
        linewidth=2.2,
        label="Total IA",
    )
    # Placement curves group one, two and three intrinsic galaxies in
    # GGI/GIG/IGG, GII/IIG/IGI and III, respectively.
    labels = (
        "GGI + GIG + IGG",
        "GII + IIG + IGI",
        "III",
    )
    for index, curve in enumerate(placement_curves):
        axes[1].plot(
            angles,
            curve,
            color=colors[index],
            linestyle=styles[index],
            marker=markers[index],
            linewidth=widths[index],
            label=labels[index],
        )
    for axis in axes:
        axis.set_xscale("log")
        # A short list names the supplied radii exactly. Longer logarithmic
        # spans label decades only, so minor tick text cannot collide.
        if 6 >= angles.size:
            axis.xaxis.set_major_locator(FixedLocator(angles))
        axis.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        axis.xaxis.set_minor_formatter(NullFormatter())
        axis.axhline(
            y=0.0,
            color="gray",
            linewidth=0.8,
        )
        axis.set_xlabel(r"Aperture radius $\theta$ [arcmin]")
        axis.set_ylabel(r"Signed contribution / $\langle M_{\rm ap}^3\rangle_{GGG}$")
        axis.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.18),
            frameon=False,
            fontsize=9,
        )
    axes[0].set_title("Physical operators, including linear IA")
    axes[1].set_title("Higher-order TATT, excluding velocity shear")
    figure.suptitle(title)
    figure.subplots_adjust(
        bottom=0.32,
        top=0.85,
        wspace=0.32,
    )
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    # Each legend must fit in the figure and clear both panels and their
    # x-axis labels.
    for axis in axes:
        bounds = axis.get_legend().get_window_extent(renderer=renderer)
        if (bounds.x0 < figure.bbox.x0 or bounds.x1 > figure.bbox.x1
                or bounds.y0 < figure.bbox.y0 or bounds.y1 > figure.bbox.y1):
            plt.close(figure)
            raise ValueError("An IA legend leaves the fixed 10 x 5.2 inch figure; "
                             "reset rcParams font-family, legend and subplot overrides.")
        # Disjoint rectangles guarantee clearance for every curve, even
        # between plotted samples. The legends have their own lower band.
        for panel in axes:
            if bounds.overlaps(panel.get_window_extent(renderer=renderer)):
                plt.close(figure)
                raise ValueError("An IA legend overlaps the data in the fixed 10 x 5.2 "
                                 "inch figure; reset rcParams font-family, legend and "
                                 "subplot overrides.")
            if bounds.overlaps(panel.xaxis.label.get_window_extent(renderer=renderer)):
                plt.close(figure)
                raise ValueError(
                    "An IA legend overlaps an axis label. Reduce rcParams "
                    "axes.labelsize and xtick.labelsize."
                )
    if show is not None:
        plt.show()
        return None
    return figure, axes
