"""Compare parameter responses and plot Fisher accuracy checks.

Two groups of functions share this module. Both work on supplied arrays
only: they calculate no physical prediction, add no priors and write no
files. Here xi means the two-point shear correlations xi_+ and xi_-, and
Map3 the aperture third moment <M_ap^3>.

- Derivative templates. A template is the response Delta_p * dmu/dp of
  every data-vector row to a step Delta_p of one parameter p, where mu is
  the mean prediction. compare_templates fits one template with another
  using the full covariance; plot_derivative_templates draws the result.
- Fisher accuracy checks. A Fisher forecast uses finite-difference
  derivatives, and its figure of merit (FoM) summarizes the constraint on
  two parameters. plot_noise_contributions, plot_accuracy_screen,
  plot_full_checks and plot_xi_preflight show saved checks of the
  numerical settings behind those derivatives.

Diagonal errors keep each plotted point attached to its observable and angle.
Fits use the full covariance, including correlations between observables.

How to read this module
-----------------------
Start with compare_templates. It divides every row by its error sqrt(C_ii),
factors the correlation matrix and fits the target with the mimic twice:
on the xi rows and on all rows. plot_derivative_templates draws those
arrays. The four accuracy plotters are independent of the fit;
plot_accuracy_screen and plot_full_checks share _ratio_panel. Every plotter
ends in _finish, which places one legend outside the axes and checks it.
"""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib import ticker


def compare_templates(
    target,  # target derivative template
    mimic,  # template used to approximate the target
    covariance,  # symmetric positive definite [nrow,nrow] covariance
    two_point,  # boolean [nrow], True for xi and False for Map3
):
    """Fit one supplied parameter response with another, for xi and jointly.

    Arguments:
      target, mimic = finite [nrow] responses Delta_p * dmu/dp, in the observable
                      units of each row. The caller declares Delta_p; neither a
                      finite-difference step nor a prior width is inferred.
      covariance    = symmetric positive definite [nrow,nrow] covariance.
      two_point     = boolean [nrow], True for xi and False for Map3.

    Returns:
      Dictionary with three entries:
        templates = [2,nrow] target and mimic divided by sqrt(C_ii).
        two_point = fit on the xi rows only; its residual extends the xi
                    coefficient to the Map3 rows without refitting.
        joint     = fit on all rows.

      Each fit dictionary holds the coefficient, the signed template cosine,
      its square reproduced_fraction, target_norm2 and residual[nrow] in the
      plotted units. The residual norms use the full covariance:
      residual_joint_norm2 equals residual_two_point_norm2 (the xi rows)
      plus residual_conditional_norm2 (the Map3 rows conditional on xi).

    Raises:
      ValueError for inconsistent inputs or a zero response in either fitted
      selection; LinAlgError for nonpositive covariance. Inputs remain unchanged.

    Interpretation:
      Other parameters are fixed. The cosine is a derivative overlap,
      not a correlation after marginalizing other parameters and priors.
    """
    # responses[2, nrow]: row 0 is the target, row 1 the mimic. second[nrow]
    # is True on the xi rows (second order, two-point) and False on the
    # Map3 rows (third order).
    responses = np.asarray([target, mimic], dtype=float)
    matrix = np.asarray(covariance, dtype=float)
    second = np.asarray(two_point)
    if (2 != responses.ndim or 2 > responses.shape[1]
            or not np.all(np.isfinite(responses))):
        raise ValueError("Supply two finite response vectors with at least two rows.")
    nrow = responses.shape[1]
    if (matrix.shape != (nrow, nrow) or not np.all(np.isfinite(matrix))
            or np.any(0.0 >= np.diag(matrix))):
        raise ValueError("Supply a finite covariance with positive row variances.")
    if (second.shape != (nrow,) or "b" != second.dtype.kind
            or not np.any(second) or np.all(second)):
        raise ValueError("Supply a boolean row selection containing xi and Map3.")

    # Removing observable units before factorization avoids comparing
    # tiny Map3 variances with much larger xi variances in a symmetry test.
    error = np.sqrt(np.diag(matrix))
    correlation = matrix / error[:, None] / error[None, :]
    if not np.allclose(
        correlation,
        correlation.T,
        rtol=1.e-12,
        atol=1.e-14,
    ):
        raise ValueError("Covariance is not symmetric in row-error units.")
    # templates[2, nrow]: the responses in units of each row's error.
    templates = responses / error[None, :]
    # Cholesky writes correlation = L L^T with L lower triangular; L is
    # used below to measure norms in whitened (unit-variance) units.
    # Whitening a vector t means solving L w = t. Then w.w equals
    # t^T correlation^-1 t, so plain dot products become weighted ones.
    factor = np.linalg.cholesky(correlation)
    # second is a boolean row mask; np.ix_ turns two masks into a
    # row/column mesh, so block22 is the xi-xi correlation block and
    # block23 the xi-Map3 block.
    block22 = correlation[np.ix_(second, second)]
    block23 = correlation[np.ix_(second, ~second)]
    # Partition correlation as [C22, B; B^T, C33], with xi first.
    # Solving with the xi factor gives L22^-1 B, so conditional becomes
    # C33 - B^T C22^-1 B, the Map3 correlation after conditioning on xi,
    # without forming an explicit inverse.
    factor22 = np.linalg.cholesky(block22)
    whitened23 = np.linalg.solve(factor22, block23)
    conditional = correlation[np.ix_(~second, ~second)]
    conditional = conditional - whitened23.T @ whitened23
    factor_conditional = np.linalg.cholesky(conditional)
    # Two fits: the xi rows with the xi factor, then every row with the
    # full factor.
    result = {"templates": templates.copy()}
    for (
        name,
        selected,
        selected_factor,
    ) in (
        (
            "two_point",
            second,
            factor22,
        ),
        (
            "joint",
            np.ones(nrow, dtype=bool),
            factor,
        ),
    ):
        # whitened[nselected, 2]: column 0 the target, column 1 the mimic.
        whitened = np.linalg.solve(selected_factor, templates[:, selected].T)
        target_norm2 = float(whitened[:, 0] @ whitened[:, 0])
        mimic_norm2 = float(whitened[:, 1] @ whitened[:, 1])
        if 0.0 >= target_norm2 or 0.0 >= mimic_norm2:
            raise ValueError(f"The {name} selection has a zero parameter response.")
        # c = <t,m> / <m,m> in the whitened metric minimizes
        # (t - c m)^T C^-1 (t - c m). The squared cosine is the fraction of
        # the target norm that c m reproduces.
        overlap = float(whitened[:, 0] @ whitened[:, 1])
        coefficient = overlap / mimic_norm2
        cosine = overlap / np.sqrt(target_norm2) / np.sqrt(mimic_norm2)
        # The residual covers every row, also for the xi fit: its Map3 rows
        # show what the xi coefficient fails to reproduce. residual2 is the
        # whitened xi part; norm2 = norm2_second + norm2_third below.
        residual = templates[0] - coefficient * templates[1]
        residual2 = np.linalg.solve(factor22, residual[second])
        # Subtract the Map3 fluctuation predicted by the correlated xi
        # residual before weighting with its conditional covariance.
        residual3 = residual[~second] - whitened23.T @ residual2
        residual3 = np.linalg.solve(factor_conditional, residual3)
        residual_joint = np.linalg.solve(factor, residual)
        norm2 = float(residual_joint @ residual_joint)
        norm2_second = float(residual2 @ residual2)
        norm2_third = float(residual3 @ residual3)
        result[name] = {
            "coefficient": coefficient,
            "cosine": cosine,
            "reproduced_fraction": cosine**2,
            "target_norm2": target_norm2,
            "residual": residual,
            "residual_joint_norm2": norm2,
            "residual_two_point_norm2": norm2_second,
            "residual_conditional_norm2": norm2_third,
        }
    return result


def plot_derivative_templates(
    panels,  # sequence of dictionaries with coordinate[n]
    parameter_labels,  # two display labels including parameter scales
    *,
    figsize=(12, 6),  # width/height in inches
    show=1,  # None returns (fig, axes); otherwise show the figure
    legendfontsize=11,  # legend text size
):
    """Draw scaled derivatives above the residuals of xi and joint fits.

    No curve is renormalized to its peak. Each row shares a linear y range.
    Titles and legends stay outside data rectangles.

    Arguments:
      panels           = sequence of dictionaries with coordinate[n],
                         templates[2,n], residuals[2,n], title and
                         coordinate_label. Rows of templates are target/mimic;
                         rows of residuals are xi-fit/joint-fit. All vertical
                         quantities already contain their declared row errors.
      parameter_labels = two display labels including parameter scales.
      figsize          = width/height in inches.
      legendfontsize   = outside legend size.
      show             = None returns (fig, axes); otherwise show the figure.

    Returns:
      0 for bad input, None after showing, or (fig, axes).

    Raises:
      ValueError when the outside legend leaves the figure or overlaps an
      axes or a title.

    Side effects:
      Creates a Matplotlib figure. No files are written, no rcParams are
      changed, and no cosmology is calculated.
    """
    try:
        if not panels or 2 != len(parameter_labels):
            raise ValueError("supply panels and two parameter labels")
        checked = []
        for panel in panels:
            coordinate = np.asarray(panel["coordinate"], dtype=float)
            templates = np.asarray(panel["templates"], dtype=float)
            residuals = np.asarray(panel["residuals"], dtype=float)
            if (1 != coordinate.ndim or 2 > coordinate.size
                    or not np.all(np.isfinite(coordinate))
                    or np.any(0.0 >= coordinate)
                    or np.any(0.0 >= np.diff(coordinate))
                    or templates.shape != (2, coordinate.size)
                    or residuals.shape != templates.shape
                    or not np.all(np.isfinite(templates))
                    or not np.all(np.isfinite(residuals))):
                raise ValueError("use increasing positive angles and finite [2,n] curves")
            checked.append((
                coordinate,
                templates,
                residuals,
            ))
            # Read the two text entries so a missing key fails here, before
            # a figure exists.
            str(panel["title"])
            str(panel["coordinate_label"])
    except (
        KeyError,
        TypeError,
        ValueError,
    ) as error:
        print(f"Bad Input (derivative templates): {error}")
        return 0

    # Row 0: the two scaled templates. Row 1: the residuals of the xi fit
    # and of the joint fit. One column per panel dictionary.
    fig, axes = plt.subplots(
        nrows=2,
        ncols=len(panels),
        figsize=figsize,
        sharey="row",
        squeeze=False,
    )
    fig.subplots_adjust(
        left=0.09,
        right=0.99,
        bottom=0.12,
        top=0.87,
        hspace=0.12,
        wspace=0.08,
    )
    # (color, line width, marker, line style) of the two curves of each
    # row: four distinct encodings in all. The legend takes its four
    # entries from the first column only.
    handles = []
    row_styles = (
        (("#0072B2", 2.4, "o", "solid"),
         ("#E69F00", 1.8, "s", "dashed")),
        (("#CC79A7", 1.3, "D", "solid"),
         ("#56B4E9", 0.9, "^", "dashed")),
    )
    for column, (panel, values) in enumerate(zip(panels, checked)):
        (
            coordinate,
            templates,
            residuals,
        ) = values
        for row, curves in enumerate((templates, residuals)):
            axis = axes[row, column]
            for index, (
                color,
                width,
                marker,
                style,
            ) in enumerate(row_styles[row]):
                line, = axis.plot(
                    coordinate,
                    curves[index],
                    color=color,
                    linewidth=width,
                    marker=marker,
                    linestyle=style,
                    markersize=4,
                )
                if 0 == column:
                    handles.append(line)
            axis.axhline(
                y=0.0,
                color="0.6",
                linewidth=0.7,
                zorder=0,
            )
            axis.set_xscale("log")
            if 5 >= coordinate.size:
                # Sparse aperture radii read directly as 7,14,25,40 arcmin;
                # logarithmic minor labels would crowd the small panels.
                axis.set_xticks(coordinate, labels=[f"{value:g}" for value in coordinate])
                axis.xaxis.set_minor_locator(ticker.NullLocator())
            axis.tick_params(axis="both", labelsize=11)
            axis.grid(False)
        axes[0, column].set_title(panel["title"], fontsize=12)
        # Only the bottom row carries x tick labels and the coordinate label.
        axes[0, column].tick_params(which="both", labelbottom=False)
        axes[1, column].set_xlabel(panel["coordinate_label"], fontsize=13)
    # Each item of checked is (coordinate, templates, residuals), so
    # item[row + 1] holds the curves of that row. One range covers every
    # panel of the row; sharey="row" applies it to the whole row. None
    # (an all-zero row) keeps the Matplotlib default range.
    for row in (0, 1):
        values = np.concatenate([item[row + 1].ravel() for item in checked])
        limits = _range(values=values)
        if limits is not None:
            axes[row, 0].set_ylim(*limits)
    axes[0, 0].set_ylabel(r"$\Delta_p\,(\partial\mu_i/\partial p)/\sigma_i$",
                          fontsize=14)
    axes[1, 0].set_ylabel(r"$r_i/\sigma_i$", fontsize=14)
    labels = list(parameter_labels) + ["Residual: fit xi", "Residual: fit jointly"]
    return _finish(
        fig=fig,
        axes=axes,
        handles=handles,
        labels=labels,
        legendfontsize=legendfontsize,
        show=show,
    )


def _finish(
    fig,  # Matplotlib figure containing the panels
    axes,  # Matplotlib axes used for the panels
    handles,  # Matplotlib artists used in the legend
    labels,  # text labels associated with the plotted curves
    legendfontsize,  # legend text size
    show,  # display the finished figure
):
    """Place a shared legend outside all data rectangles and verify clearance.

    Disjoint display-coordinate rectangles are a stronger check than sampling
    the plotted lines: no curve inside an axis can intersect this legend.
    Labels below categorical axes have their own reserved bottom margin.

    Arguments:
      fig            = Matplotlib figure containing the panels.
      axes           = axes array whose data and titles stay clear of the legend.
      handles        = artists shown in the shared legend.
      labels         = text labels paired with those artists.
      legendfontsize = legend text size in points.
      show           = display toggle; None returns the figure and axes.

    Returns:
      (fig, axes) when show is None; otherwise None after display.

    Raises:
      ValueError after closing a figure whose legend overlaps data, a title,
      or the figure boundary.
    """
    # A figure without legend handles (plot_xi_preflight) skips the legend
    # and its checks.
    if handles:
        legend = fig.legend(
            handles=handles,
            labels=labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.0),
            ncol=len(handles),
            frameon=False,
            fontsize=legendfontsize,
        )
        # Draw once so the legend and every axes have their final pixel
        # boxes.
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bounds = legend.get_window_extent(renderer=renderer)
        if (bounds.x0 < fig.bbox.x0 or bounds.x1 > fig.bbox.x1
                or bounds.y0 < fig.bbox.y0 or bounds.y1 > fig.bbox.y1):
            plt.close(fig)
            raise ValueError("The outside legend leaves the figure; enlarge figsize.")
        # .flat walks a 1D or 2D array of axes in row order.
        for axis in np.asarray(axes, dtype=object).flat:
            if bounds.overlaps(axis.get_tightbbox(renderer=renderer)):
                plt.close(fig)
                raise ValueError(
                    "The outside legend overlaps an axis or title; enlarge figsize."
                )
    if show is not None:
        plt.show()
        return None
    return fig, axes


def _range(values):
    """Keep zero and pad the observed linear range without an invented floor.

    Returns:
      (lower, upper), padded by 8 percent of the span below and 10 percent
      above, or None when every finite value is zero.
    """
    finite = values[np.isfinite(values)]
    lower = min(0.0, float(np.min(finite)))
    upper = max(0.0, float(np.max(finite)))
    width = upper - lower
    if 0.0 == width:
        # Matplotlib chooses a nonsingular display range around exact zero.
        # No nonzero scientific datum or error threshold is inserted.
        return None
    return lower - 0.08 * width, upper + 0.10 * width


def plot_noise_contributions(
    contributions,  # nonnegative R_squared * variance * noise arrays [npar]
    names,  # display labels [npar], in the same order; no sorting is inferred
    selected,  # boolean [npar]; these columns are measured at new settings
    *,
    figsize=(10, 3.8),  # figure size in inches
    show=1,  # display the finished figure
    legendfontsize=12,  # shared outside legend size
    xaxisticklabelsize=11,  # horizontal-axis tick label size
    yaxisticklabelsize=11,  # vertical-axis tick label size
    yaxislabelsize=13,  # font size of the percentage-share axis label
):
    """Show each parameter's measured share of the baseline noise estimate.

    Each contribution is a dimensionless product R_k^2 a_k sigma_k^2 for
    parameter column k, as in the terms array of fisher.predict_fom_noise.
    The sum must be positive to define a percentage. An omitted column's small
    baseline share is not a bound on its unknown noise in another run.

    Arguments:
      contributions  = nonnegative R_squared * variance * noise arrays [npar].
      names          = display labels [npar], in the same order; no sorting is
                       inferred.
      selected       = boolean [npar]; these columns are measured at new
                       settings.
      figsize        = figure size in inches.
      show           = None returns the figure.
      legendfontsize = shared outside legend size.
      xaxisticklabelsize, yaxisticklabelsize = tick font sizes.
      yaxislabelsize = font size of the percentage-share axis label.

    Returns:
      0 for bad input, None after showing, or (fig, axes) for show=None.

    Raises:
      ValueError when the outside legend leaves the figure or overlaps the
      axes.
    """
    try:
        values = np.asarray(contributions, dtype=float)
        keep = np.asarray(selected)
        if (1 != values.ndim or 0 == values.size or len(names) != values.size
                or keep.shape != values.shape or "b" != keep.dtype.kind
                or not np.all(np.isfinite(values)) or np.any(0.0 > values)):
            raise ValueError("finite nonnegative contributions and matching labels/mask")
        total = float(np.sum(values))
        if not np.isfinite(total) or 0.0 >= total:
            raise ValueError("a positive finite total is needed for percentage shares")
        percentages = 100.0 * (values / total)
    except (TypeError, ValueError) as error:
        print(f"Bad Input (noise contributions): {error}")
        return 0
    fig, axis = plt.subplots(figsize=figsize)
    fig.subplots_adjust(
        left=0.10,
        right=0.98,
        bottom=0.28,
        top=0.80,
    )
    # Selected columns are solid blue bars, baseline-only columns hatched
    # orange ones: the hatch tells the two groups apart without color.
    positions = np.arange(values.size)
    handles = []
    labels = []
    for (
        mask,
        color,
        hatch,
        label,
    ) in (
        (
            keep,
            "#0072B2",
            None,
            "Selected for new settings",
        ),
        (
            ~keep,
            "#E69F00",
            "///",
            "Measured only at the baseline",
        ),
    ):
        if np.any(mask):
            bars = axis.bar(
                x=positions[mask],
                height=percentages[mask],
                width=0.72,
                color=color,
                edgecolor="black",
                linewidth=0.6,
                hatch=hatch,
            )
            handles.append(bars)
            labels.append(label)
    axis.set_xticks(
        ticks=positions,
        labels=names,
        rotation=45,
        ha="right",
    )
    axis.set_ylabel("Share of baseline noise estimate [%]", fontsize=yaxislabelsize)
    axis.tick_params(axis="x", labelsize=xaxisticklabelsize)
    axis.tick_params(axis="y", labelsize=yaxisticklabelsize)
    axis.set_ylim(0.0, 1.10 * float(np.max(percentages)))
    return _finish(
        fig=fig,
        axes=np.asarray([axis]),
        handles=handles,
        labels=labels,
        legendfontsize=legendfontsize,
        show=show,
    )


def _ratio_panel(
    ratios,  # ratios of the tested derivatives or information
    labels,  # text labels associated with the plotted curves
    legend,  # curve labels used in the legend
    figsize,  # figure dimensions in inches
    show,  # display the finished figure
    legendfontsize,  # legend text size
):
    """Draw two differently interpreted ratios on the same percent scale.

    Arguments:
      ratios         = [2,ncase] positive ratios; NaN marks an unavailable
                       entry and leaves a gap.
      labels         = case labels [ncase].
      legend         = two legend entries, one per ratio row.
      figsize        = figure size in inches.
      show           = None returns the figure.
      legendfontsize = font size of the shared outside legend.

    Returns:
      0 for bad input, None after showing, or (fig, axes) for show=None.
    """
    try:
        values = np.asarray(ratios, dtype=float)
        if (2 != values.ndim or 2 != values.shape[0] or 0 == values.shape[1]
                or len(labels) != values.shape[1] or 2 != len(legend)
                or np.any(np.isinf(values))
                or np.any(0.0 >= values[np.isfinite(values)])
                or not np.any(np.isfinite(values))):
            raise ValueError(
                "two positive ratio rows, matching labels; NaN means unavailable",
            )
        # Display 100 (R - 1), the percent change from the baseline; zero
        # means agreement. NaN entries stay NaN and leave gaps.
        with np.errstate(over="ignore", invalid="ignore"):
            differences = 100.0 * (values - 1.0)
        if np.any(np.isinf(differences)):
            raise ValueError("percentage conversion overflowed")
    except (TypeError, ValueError) as error:
        print(f"Bad Input (FoM ratios): {error}")
        return 0
    fig, axis = plt.subplots(figsize=figsize)
    fig.subplots_adjust(
        left=0.10,
        right=0.98,
        bottom=0.30,
        top=0.80,
    )
    positions = np.arange(values.shape[1])
    handles = []
    for index, (
        color,
        marker,
        width,
        style,
    ) in enumerate(
        (
            (
                "#0072B2",
                "o",
                2.4,
                "solid",
            ),
            (
                "#E69F00",
                "s",
                1.8,
                "dashed",
            ),
        ),
    ):
        line, = axis.plot(
            positions,
            differences[index],
            color=color,
            marker=marker,
            linewidth=width,
            linestyle=style,
            markersize=5,
        )
        handles.append(line)
    axis.axhline(
        y=0.0,
        color="0.45",
        linewidth=0.8,
        zorder=0,
    )
    axis.set_xticks(
        ticks=positions,
        labels=labels,
        rotation=40,
        ha="right",
    )
    axis.set_ylabel("FoM change from baseline [%]", fontsize=13)
    axis.tick_params(axis="both", labelsize=11)
    limits = _range(values=differences)
    if limits is not None:
        axis.set_ylim(*limits)
    return _finish(
        fig=fig,
        axes=np.asarray([axis]),
        handles=handles,
        labels=legend,
        legendfontsize=legendfontsize,
        show=show,
    )


def plot_accuracy_screen(
    ratios,  # ratios of the tested derivatives or information
    labels,  # numerical-setting labels [ncase]
    *,
    figsize=(11, 4),  # figure size in inches
    show=1,  # display the finished figure
    legendfontsize=11,  # font size of the shared outside legend
):
    """Compare a diagonal-noise expectation with selected derivative changes.

    Arguments:
      ratios         = [2,ncase]: shared noise prediction divided by the
                       baseline prediction; then actual selected-column
                       replacement FoM/base.
      labels         = numerical-setting labels [ncase].
      figsize        = figure size in inches.
      show           = None returns the figure.
      legendfontsize = font size of the shared outside legend.

    NaN marks unavailable or rank-unresolved entries and creates a gap. Neither
    row is a full candidate Fisher recalculation. Ratios display as 100*(r-1).

    Returns:
      0 for bad input, None after showing, or (fig, axes) for show=None.

    Raises:
      ValueError when the outside legend leaves the figure or overlaps the
      axes.
    """
    return _ratio_panel(
        ratios=ratios,
        labels=labels,
        legend=("Diagonal-noise expectation", "Selected derivative replacement"),
        figsize=figsize,
        show=show,
        legendfontsize=legendfontsize,
    )


def plot_full_checks(
    ratios,  # [2,ncase]: full h and h/2 FoMs divided by one fixed baseline
    labels,  # baseline/candidate display labels [ncase]
    *,
    figsize=(9, 4),  # figure size in inches
    show=1,  # display the finished figure
    legendfontsize=12,  # shared outside legend font size
):
    """Display full recalculations at both finite-difference step lengths.

    Arguments:
      ratios         = [2,ncase]: full h and h/2 FoMs divided by one fixed
                       baseline.
      labels         = baseline/candidate display labels [ncase].
      figsize        = figure size in inches.
      show           = None returns the figure.
      legendfontsize = shared outside legend font size.

    The caller supplies only completed calculations. NaN denotes an unresolved
    Fisher matrix; missing files are reported by the loader, not drawn as zero.

    Returns:
      0 for bad input, None after showing, or (fig, axes) for show=None.

    Raises:
      ValueError when the outside legend leaves the figure or overlaps the
      axes.
    """
    return _ratio_panel(
        ratios=ratios,
        labels=labels,
        legend=("All derivatives at h", "All at h/2"),
        figsize=figsize,
        show=show,
        legendfontsize=legendfontsize,
    )


def plot_xi_preflight(
    distances,  # nonnegative Delta_xi^T C_xi^-1 Delta_xi [ncase]
    labels,  # [ncase] labels naming N_ell, N_theta and ell_max
    *,
    figsize=(11, 4),  # figure size in inches
    show=1,  # display the finished figure
):
    """Show saved covariance-weighted distances of fiducial xi vectors.

    Arguments:
      distances = nonnegative Delta_xi^T C_xi^-1 Delta_xi [ncase].
      labels    = [ncase] labels naming N_ell, N_theta and ell_max.
      figsize   = figure size in inches.
      show      = None returns the figure.

    Exact zero distances are omitted from the logarithmic axis and reported;
    no display floor is substituted. The finest vector is a numerical
    reference, not an observed data vector or an exact physical solution.

    Returns:
      0 for bad input, None after showing, or (fig, axes) for show=None.
    """
    try:
        values = np.asarray(distances, dtype=float)
        if (1 != values.ndim or 0 == values.size or len(labels) != values.size
                or not np.all(np.isfinite(values)) or np.any(0.0 > values)):
            raise ValueError("finite nonnegative distances and matching case labels")
        positive = 0.0 < values
        if not np.any(positive):
            raise ValueError(
                "all distances are exactly zero; a logarithmic plot is undefined",
            )
    except (TypeError, ValueError) as error:
        print(f"Bad Input (xi preflight): {error}")
        return 0
    zeros = int(np.count_nonzero(~positive))
    if zeros:
        print(f"The log plot omits {zeros} exact-zero reference/identical cases.")
    # Keep the positions and labels of the positive distances only. The
    # positions keep the original case index, so an omitted case has no
    # tick and no marker.
    positions = np.arange(values.size)[positive]
    kept_labels = []
    for index in positions:
        kept_labels.append(labels[index])
    fig, axis = plt.subplots(figsize=figsize)
    fig.subplots_adjust(
        left=0.10,
        right=0.98,
        bottom=0.31,
        top=0.96,
    )
    axis.plot(
        positions,
        values[positive],
        color="#0072B2",
        marker="o",
        linewidth=2.4,
        linestyle="solid",
        markersize=5,
    )
    axis.set_yscale("log")
    axis.set_xticks(
        ticks=positions,
        labels=kept_labels,
        rotation=40,
        ha="right",
    )
    axis.set_xlabel(
        r"Quadrature settings: $N_\ell$ / $N_\theta$ / $\ell_{\max}$",
        fontsize=13,
    )
    axis.set_ylabel(r"$\Delta\xi^{\mathsf{T}} C_\xi^{-1}\Delta\xi$", fontsize=14)
    axis.tick_params(axis="both", labelsize=11)
    return _finish(
        fig=fig,
        axes=np.asarray([axis]),
        handles=[],
        labels=[],
        legendfontsize=12,
        show=show,
    )
