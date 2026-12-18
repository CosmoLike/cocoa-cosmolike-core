"""Covariance figures shared by survey notebooks.

The split-triangle comparison follows the visual idea of Friedrich et al.
(2021), Fig. 6, arXiv:2012.08568. Component maps and their distributions
follow Barreira, Krause & Schmidt (2018), Fig. 1, arXiv:1807.04266.
The functions plot the supplied calculation, not those papers' data.

Only NumPy and Matplotlib are used. Labels, ordering and survey choices
belong to the caller. No covariance is rescaled, repaired, clipped or
saved here, and nothing is altered to make a figure look positive: the
only masking (undefined element ratios) is display-only.

Fonts and global Matplotlib settings stay in the notebook. show=1 draws
the figure (any value other than None does); show=None returns (figure,
axes) for further annotation/saving. Invalid input raises ValueError
before a figure is created, where the plot_datavectors functions print
"Bad Input" and return 0.
"""

import numpy as np
from matplotlib import pyplot as plt


# Distinct colors and line patterns identify covariance terms without red
# and green appearing together.
_CURVE_COLORS = ("#0072B2", "#E69F00", "#CC79A7", "#56B4E9", "black")


def _matrix(
    values,  # square array-like matrix; signed entries are kept
    name,  # label used in the error messages
):
    """Check the matrix before creating a figure; preserve signed entries.

    Arguments:
        values = square array-like matrix; signed entries are kept.
        name   = label used in the error messages.

    Returns:
        the matrix as a float ndarray, never modified (the input object
        itself when it already is one).

    Raises:
        ValueError when it is empty, not square, not finite, or not
        symmetric.
    """
    matrix = np.asarray(a=values, dtype=float)
    if 2 != matrix.ndim or matrix.shape[0] != matrix.shape[1] or 0 == len(matrix):
        raise ValueError(f"{name} must be a nonempty square matrix")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain finite values")
    # Symmetric to 1e-12 of the largest absolute entry: far above float64
    # rounding (2.2e-16) and far below the asymmetry of a misordered matrix.
    scale = np.max(np.abs(matrix))
    if np.max(np.abs(matrix-matrix.T)) > 1.e-12*scale:
        raise ValueError(f"{name} must be symmetric; check the matrix ordering")
    return matrix


def _blocks(
    size,  # matrix dimension ndata
    block_sizes,  # None, or positive integer counts in matrix order that sum to size
    block_labels,  # one label per count; None when block_sizes is None
):
    """Resolve contiguous matrix groups; labels sit at group centers.

    Arguments:
        size         = matrix dimension ndata.
        block_sizes  = None, or positive integer counts in matrix order that
                       sum to size.
        block_labels = one label per count; None when block_sizes is None.

    Returns:
        (edges, centers, labels) in image coordinates, or (None, None,
        None) without groups.

    Raises:
        ValueError on inconsistent groups.
    """
    if block_sizes is None:
        if block_labels is not None:
            raise ValueError("block_labels requires block_sizes")
        return (
            None,
            None,
            None,
        )
    counts = np.asarray(a=block_sizes)
    # dtype.kind "i" or "u" means signed or unsigned integers: float counts
    # are refused rather than rounded.
    if 1 != counts.ndim or counts.dtype.kind not in "iu" or np.any(0 >= counts):
        raise ValueError("block_sizes must contain positive integer counts")
    if np.sum(counts) != size:
        raise ValueError("block_sizes must sum to the covariance dimension")
    if block_labels is None or len(block_labels) != len(counts):
        raise ValueError("provide one block label for each block size")
    # imshow centers pixel i on coordinate i, so a group boundary sits half
    # a pixel after the group's last index.
    edges = np.concatenate((np.array([0]), np.cumsum(counts)))-0.5
    centers = (edges[1:]+edges[:-1])/2.0
    return (
        edges,
        centers,
        block_labels,
    )


def _decorate(
    axis,  # Matplotlib axes holding the matrix image
    blocks,  # (edges, centers, labels) from _blocks
):
    """Mark estimator/tomographic boundaries without altering matrix order.

    Arguments:
        axis   = Matplotlib axes holding the matrix image.
        blocks = (edges, centers, labels) from _blocks; with edges None both
                 axes are labeled by data-vector index instead.
    """
    (
        edges,
        centers,
        labels,
    ) = blocks
    if edges is None:
        axis.set_xlabel(xlabel="Data-vector index")
        axis.set_ylabel(ylabel="Data-vector index")
        return
    for boundary in edges[1:-1]:
        axis.axvline(
            x=boundary,
            color="0.25",
            linewidth=0.6,
        )
        axis.axhline(
            y=boundary,
            color="0.25",
            linewidth=0.6,
        )
    axis.set_xticks(
        ticks=centers,
        labels=labels,
        rotation=45,
        ha="right",
    )
    axis.set_yticks(ticks=centers, labels=labels)


def _finish(
    figure,  # Matplotlib figure containing the panels
    axes,  # Matplotlib axes used for the panels
    show,  # None returns (figure, axes)
):
    """Keep the same display/return convention as the data-vector plotters.

    Arguments:
        figure, axes = the figure and the axes object(s) handed back.
        show         = None returns (figure, axes); any other value, 0 and
                       False included, calls plt.show() and returns None.
    """
    if show is not None:
        plt.show()
        return None
    return figure, axes


def plot_trispectrum_terms(
    k_hmpc,  # positive increasing [nk] wavenumbers in h/Mpc
    components,  # ordered mapping of labels to finite [nk] arrays
    redshift,  # finite nonnegative redshift shared by these arrays
    linthresh=1.0,  # linear region of the symmetric logarithmic scale
    figsize=(9, 6),  # figure size in inches
    show=1,  # 1 to display; None to return the figure and axis
):
    """Show signed halo contributions to the matter trispectrum diagonal.

    Arguments:
        k_hmpc     = positive increasing [nk] wavenumbers in h/Mpc.
        components = ordered mapping of labels to finite [nk] arrays, each
                     containing one contribution to T(k,k) in (Mpc/h)^9. Supply
                     disjoint terms, e.g. 1h, combined 2h, 3h and 4h; their sum
                     is drawn as Total. Do not also supply the total.
        redshift   = finite nonnegative redshift shared by these arrays.
        linthresh  = positive threshold in (Mpc/h)^9 for the y axis: linear
                     between -linthresh and +linthresh, logarithmic outside.
        figsize    = figure size in inches.
        show       = 1 to display; None to return the figure and axis.

    Returns:
        None after drawing, or (figure, axis) when show is None. Invalid
        inputs raise ValueError before creating a figure. Inputs are
        neither modified nor saved.

    The supplied terms are averaged over the relative wavevector angle,
    before survey projection. They exclude super-sample covariance
    (SSC). A signed logarithmic scale keeps negative terms and zero
    crossings visible; no absolute value, clipping or normalization is
    applied to make the terms look positive.
    """
    wave = np.asarray(a=k_hmpc, dtype=float)
    if 1 != wave.ndim or 0 == len(wave) or not np.all(np.isfinite(wave)):
        raise ValueError("k_hmpc must be nonempty, finite and 1D")
    if np.any(0 >= wave) or np.any(0 >= np.diff(wave)):
        raise ValueError("k_hmpc must be positive and increasing")
    if isinstance(redshift, (bool, np.bool_)) or not np.isfinite(redshift) or 0 > redshift:
        raise ValueError("redshift must be finite and nonnegative")
    if isinstance(linthresh, (bool, np.bool_)) or not np.isfinite(linthresh) or 0 >= linthresh:
        raise ValueError("linthresh must be finite and positive")
    if not components:
        raise ValueError("components must contain at least one named halo term")

    # Check every term before drawing. Adding the disjoint contributions
    # reconstructs the matter trispectrum of the connected non-Gaussian
    # (cNG) term, not the full Gaussian+SSC+cNG covariance.
    curves = {}
    total = np.zeros_like(a=wave)
    for name, values in components.items():
        term = np.asarray(a=values, dtype=float)
        if term.shape != wave.shape or not np.all(np.isfinite(term)):
            raise ValueError(f"{name} must be finite with shape {wave.shape}")
        curves[name] = term
        total += term

    figure, axis = plt.subplots(figsize=figsize, constrained_layout=True)
    # Set the scales before plotting so margins are measured in log space,
    # rather than adding a large linear margin to a many-decade range.
    axis.set_xscale(value="log")
    axis.set_yscale(value="symlog", linthresh=linthresh)
    styles = [
        "solid",
        "dashed",
        "dashdot",
        "dotted",
    ]
    for index, (name, term) in enumerate(curves.items()):
        # Matplotlib takes plotting coordinates as positional x,y arguments.
        axis.plot(
            wave,
            term,
            label=name,
            color=_CURVE_COLORS[index % len(_CURVE_COLORS)],
            linewidth=1.8,
            linestyle=styles[index % len(styles)],
        )
    axis.plot(
        wave,
        total,
        label="Total",
        color="black",
        linewidth=2.0,
    )
    axis.set_xlabel(xlabel=r"$k\;[h/\mathrm{Mpc}]$", fontsize=17)
    axis.set_ylabel(ylabel=r"$\overline{T}(k,k)\;[(\mathrm{Mpc}/h)^9]$",
                    fontsize=17)
    axis.set_title(label=f"Matter trispectrum diagonal, z = {redshift:g}")
    axis.tick_params(axis="both", labelsize=14)
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(
        handles=handles,
        labels=labels,
        loc="outside upper center",
        ncol=len(curves)+1,
        frameon=False,
    )
    return _finish(
        figure=figure,
        axes=axis,
        show=show,
    )


def _covariance_scale(diagonal):
    """Form geometric means without multiplying two variances first."""
    std = np.sqrt(diagonal)
    scale = std[:, None]*std[None, :]
    # Equal variances have their own exact scale. Squaring a rounded
    # square root would move a ratio sitting on the masking threshold.
    np.copyto(scale, diagonal, where=diagonal[:, None] == diagonal[None, :])
    return scale


def _normalize_matrix(
    matrix,  # covariance or one contribution
    scale,  # geometric means of the variances
):
    """Divide once so opposite triangles round alike even for mixed units."""
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = matrix/scale
    if not np.all(np.isfinite(scaled)):
        raise ValueError("covariance normalization gives nonfinite entries")
    return scaled


def plot_correlation(
    covariance,  # covariance matrix to display
    covariance_ref=None,  # reference covariance on the same data-vector rows
    block_sizes=None,  # number of data entries in each observable block
    block_labels=None,  # observable names in data-vector block order
    labels=("Calculation", "Reference"),  # two display names, calculation then reference
    cmap="RdBu_r",  # diverging colormap of the correlation image
    figsize=(7, 6),  # figure dimensions in inches
    show=1,  # display the finished figure
):
    """Plot correlations, optionally comparing two matrix triangles.

    Arguments:
        covariance, covariance_ref = symmetric [ndata,ndata] matrices. Every
            diagonal must be positive. The calculation fills the lower matrix
            triangle (row > column) and the diagonal; the optional reference
            fills the upper one (row < column).
        block_sizes, block_labels = contiguous group counts and labels, or both
            None for index axes. Their order is never sorted.
        labels              = two display names, calculation then reference.
        cmap, figsize, show = Matplotlib colormap, inches, display control.

    Returns:
        None after drawing, or (figure, axis) when show is None. Invalid
        input raises ValueError before a figure is created.

    Each matrix uses its own diagonal: R_ij=C_ij/sqrt(C_ii C_jj).
    The image puts index 0 at the bottom left (origin="lower"), so the
    calculation's row>column triangle appears visually above-left of
    the diagonal and the reference's below-right.

    Negative correlations are physical and remain visible. Values outside
    [-1,1] expand the scale instead of being clipped; such values violate
    the covariance Cauchy-Schwarz bound. Neither matrix is altered to
    make the figure look positive definite, and a well-behaved picture
    alone does not establish positive definiteness: inspect the
    eigenvalues too.
    """
    values = _matrix(values=covariance, name="covariance")
    blocks = _blocks(
        size=len(values),
        block_sizes=block_sizes,
        block_labels=block_labels,
    )
    if 2 != len(labels):
        raise ValueError("labels needs calculation and reference names")
    diagonal = np.diag(v=values)
    if np.any(0 >= diagonal):
        raise ValueError("correlation normalization needs positive diagonal variances")
    result = _normalize_matrix(matrix=values, scale=_covariance_scale(diagonal))
    if covariance_ref is not None:
        reference = _matrix(values=covariance_ref, name="covariance_ref")
        if reference.shape != values.shape or np.any(0 >= np.diag(reference)):
            raise ValueError("reference needs matching shape and positive diagonal")
        ref_diagonal = np.diag(v=reference)
        ref_correlation = _normalize_matrix(matrix=reference, scale=_covariance_scale(ref_diagonal))
        upper = np.triu_indices(n=len(values), k=1)
        result[upper] = ref_correlation[upper]

    limit = max(1.0, float(np.max(np.abs(result))))
    figure, axis = plt.subplots(figsize=figsize, constrained_layout=True)
    try:
        artist = axis.imshow(
            X=result,
            origin="lower",
            cmap=cmap,
            vmin=-limit,
            vmax=limit,
            interpolation="nearest",
        )
        _decorate(axis=axis, blocks=blocks)
        title = labels[0]
        if covariance_ref is not None:
            title = f"Upper left: {labels[0]}   |   Lower right: {labels[1]}"
        axis.set_title(label=title)
        figure.colorbar(
            mappable=artist,
            ax=axis,
            label=r"$C_{ij}/\sqrt{C_{ii}C_{jj}}$",
        )
        return _finish(
            figure=figure,
            axes=axis,
            show=show,
        )
    except Exception:
        plt.close(figure)
        raise


def plot_covariance_components(
    total,  # finite symmetric [ndata,ndata] matrix with positive diagonal
    components,  # ordered mapping of display name to component matrix
    block_sizes=None,  # number of data entries in each observable block
    block_labels=None,  # observable names in data-vector block order
    normalization="diagonal",  # 'diagonal' gives component_ij/sqrt(total_ii total_jj)
    denominator_floor=1.e-12,  # relative floor that masks element ratios
    bins=50,  # histogram bin count
    percent=False,  # express the component as a percentage
    figsize=None,  # inches or None to size by component count
    show=1,  # 1 to display, None to return figure and map/histogram axes
):
    """Compare covariance components with maps and a shared histogram.

    Arguments:
        total             = finite symmetric [ndata,ndata] matrix with positive
                            diagonal.
        components        = ordered mapping of display name to component
                            matrix, finite and symmetric with the shape of
                            total; entries may be negative.
        block_sizes, block_labels = groups as in plot_correlation.

        normalization     = 'diagonal' gives component_ij/sqrt(total_ii
                            total_jj); 'element' gives component_ij/total_ij,
                            as in Fig. 1 of Barreira, Krause & Schmidt (2018).
        denominator_floor = for element ratios, mask abs(total_ij) <= this
                            fraction of sqrt(total_ii total_jj). Must be
                            nonnegative.
        bins              = histogram bin count.
        percent           = multiply ratios by 100.

        figsize           = inches or None to size by component count.
        show              = 1 to display, None to return figure and
                            map/histogram axes.

    Returns:
        None after drawing, or (figure, axes dict) when show is None, with
        keys maps (list of map axes) and histogram. Invalid input raises
        ValueError before a figure is created.

    A component may be signed. Maps share a diverging scale and the
    histogram retains those signs. Undefined element ratios are grey and
    excluded from the histogram, with their counts stated in each title.

    That masking is display-only: no matrix is altered to make a ratio
    or the figure look positive. Element ratios can be large when total
    entries nearly cancel; they do not measure the effect on
    cosmological parameter constraints.
    """
    values = _matrix(values=total, name="total")
    if np.any(0 >= np.diag(values)):
        raise ValueError("total needs positive diagonal variances")
    if normalization not in ("diagonal", "element"):
        raise ValueError("normalization must be 'diagonal' or 'element'")
    if isinstance(denominator_floor, (bool, np.bool_)) or not np.isfinite(denominator_floor) or 0 > denominator_floor:
        raise ValueError("denominator_floor must be finite and nonnegative")
    if not components:
        raise ValueError("components must contain at least one named matrix")
    if isinstance(bins, bool) or not isinstance(bins, (int, np.integer)) or 1 > bins:
        raise ValueError("bins must be a positive integer")
    blocks = _blocks(
        size=len(values),
        block_sizes=block_sizes,
        block_labels=block_labels,
    )
    diagonal = np.diag(v=values)
    scale = _covariance_scale(diagonal)
    valid = np.ones(shape=values.shape, dtype=bool)
    if "element" == normalization:
        with np.errstate(over="ignore"):
            valid = np.abs(values) > denominator_floor*scale
    if not np.any(valid):
        raise ValueError("no ratios survive denominator_floor; inspect total")
    ratios = {}
    limit = 0.0
    for name, component in components.items():
        matrix = _matrix(values=component, name=name)
        if matrix.shape != values.shape:
            raise ValueError(f"{name} does not match the total covariance shape")
        if "diagonal" == normalization:
            ratio = _normalize_matrix(matrix=matrix, scale=scale)
        else:
            # Mask only the deliberately excluded elements. An overflow in
            # a retained entry should be reported, not hidden from the plot.
            ratio = np.full(values.shape, np.nan)
            with np.errstate(over="ignore"):
                np.divide(matrix, values, out=ratio, where=valid)
        if percent:
            with np.errstate(over="ignore"):
                ratio *= 100.0
        if not np.all(np.isfinite(ratio[valid])):
            raise ValueError(f"{name} ratios are not finite at the requested scale")
        ratios[name] = np.ma.masked_invalid(a=ratio)
        limit = max(limit, float(np.max(np.abs(ratio[valid]))))
    # When every defined ratio is zero, a unit range keeps the color scale
    # usable.
    if 0 == limit:
        limit = 1.0
    if figsize is None:
        figsize = (5*len(components), 8)

    edges = np.linspace(-1., 1., num=bins+1)*limit
    figure = plt.figure(figsize=figsize, constrained_layout=True)
    try:
        grid = figure.add_gridspec(
            nrows=2,
            ncols=len(components),
            height_ratios=[1.0, 0.55],
        )
        histogram = figure.add_subplot(grid[1, :])
        panels = []
        # set_bad acts on a private copy, never on the registered RdBu_r that
        # other figures use; masked (undefined) ratios draw light grey.
        colormap = plt.get_cmap(name="RdBu_r").copy()
        colormap.set_bad(color="0.8")
        masked_count = int(np.count_nonzero(~valid))
        for index, (name, ratio) in enumerate(ratios.items()):
            axis = figure.add_subplot(grid[0, index])
            artist = axis.imshow(
                X=ratio,
                origin="lower",
                cmap=colormap,
                vmin=-limit,
                vmax=limit,
                interpolation="nearest",
            )
            _decorate(axis=axis, blocks=blocks)
            axis.set_title(label=f"{name} ({masked_count} masked)")
            panels.append(axis)
            histogram.hist(
                x=ratio.compressed(),
                bins=edges,
                histtype="step",
                linewidth=1.5,
                color=_CURVE_COLORS[index % len(_CURVE_COLORS)],
                label=name,
            )
        label = r"$C^{\rm component}_{ij}/\sqrt{C^{\rm total}_{ii}C^{\rm total}_{jj}}$"
        if "element" == normalization:
            label = r"$C^{\rm component}_{ij}/C^{\rm total}_{ij}$"
        if percent:
            label = "100 × "+label+" [%]"
        figure.colorbar(
            mappable=artist,
            ax=panels,
            label=label,
            shrink=0.8,
        )
        histogram.set_xlabel(xlabel=label)
        histogram.set_ylabel(ylabel="Matrix entries")
        histogram.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=len(components),
            frameon=False,
        )
        return _finish(
            figure=figure,
            axes={"maps": panels, "histogram": histogram},
            show=show,
        )
    except Exception:
        plt.close(figure)
        raise


def plot_covariance_diagonal(
    theta_arcmin,  # angular coordinates in arcminutes
    covariances,  # ordered mapping of name to [ndata,ndata] covariance
    panel_labels,  # estimator/tomographic labels
    covariance_ref=None,  # optional matching reference matrix
    figsize=None,  # figure dimensions in inches
    show=1,  # display the finished figure
    coordinate_label=r"$\theta$ [arcmin]",  # horizontal axis label, including the supplied units
):
    """Plot standard deviations or their fractional changes by estimator.

    Arguments:
        theta_arcmin     = positive increasing [ntheta] bin centers: angular
                           separations in arcmin, or multipole centers for
                           Fourier plots (with a multipole coordinate_label).
                           The values only place the curves on the horizontal
                           axis; no unit conversion occurs.
        coordinate_label = horizontal axis label, including the supplied units.
        covariances      = ordered mapping of name to [ndata,ndata] covariance.
        panel_labels     = estimator/tomographic labels;
                           ndata=ntheta*len(labels), ordered panel by panel:
                           entries p*ntheta to (p+1)*ntheta-1 belong to panel
                           p.
        covariance_ref   = optional matching reference matrix. If supplied,
                           plot 100*(sqrt(diag(C)/diag(C_ref))-1), in percent,
                           rather than standard deviation.
        figsize, show    = inches (None for automatic size), display control.

    Returns:
        None after drawing, or (figure, axes [npanel]) when show is None.
        Invalid input raises ValueError before a figure is created. A
        matrix with a non-positive diagonal entry is refused, never
        clipped or made positive: its standard deviation is undefined, so
        use plot_covariance_components, which keeps signs, for it.

    Diagonal standard deviations ignore the correlations between
    data-vector entries. As with the element ratios of
    plot_covariance_components, smaller plotted diagonals alone do not
    establish a smaller marginalized parameter error or a larger figure
    of merit (FoM): those weigh the full inverse covariance against the
    data-vector derivatives (the Fisher product).

    The effect of the ignored correlations depends on the response
    direction. At fixed diagonals, positive correlation weakens what a
    common-mode response (all entries move together) measures and
    sharpens what a difference-mode response (entries move apart)
    measures.
    """
    theta = np.asarray(a=theta_arcmin, dtype=float)
    if 1 != theta.ndim or 0 == len(theta) or not np.all(np.isfinite(theta)):
        raise ValueError("theta_arcmin must be nonempty, finite and 1D")
    if np.any(0 >= theta) or np.any(0 >= np.diff(theta)):
        raise ValueError("theta_arcmin must be positive and increasing")
    if not panel_labels or not covariances:
        raise ValueError("provide panel labels and at least one covariance")
    size = len(theta)*len(panel_labels)
    diagonals = {}
    for name, matrix in covariances.items():
        values = _matrix(values=matrix, name=name)
        if values.shape != (size, size) or np.any(0 >= np.diag(values)):
            raise ValueError(f"{name} needs matching shape and positive diagonal")
        diagonals[name] = np.sqrt(np.diag(values)).reshape(
            (len(panel_labels), len(theta)),
        )
    if covariance_ref is not None:
        reference = _matrix(values=covariance_ref, name="covariance_ref")
        if reference.shape != (size, size) or np.any(0 >= np.diag(reference)):
            raise ValueError("reference needs matching shape and positive diagonal")
        baseline = np.sqrt(np.diag(reference)).reshape(
            (len(panel_labels), len(theta))
        )
        for name in diagonals:
            diagonals[name] = 100.0*(diagonals[name]/baseline-1.0)
    if figsize is None:
        figsize = (5*len(panel_labels), 4)
    figure, axes = plt.subplots(
        nrows=1,
        ncols=len(panel_labels),
        figsize=figsize,
        squeeze=False,
        constrained_layout=True,
    )
    panels = axes[0]
    for index, label in enumerate(panel_labels):
        axis = panels[index]
        styles = [
            "solid",
            "dashed",
            "dashdot",
            "dotted",
        ]
        for curve, (name, diagonal) in enumerate(diagonals.items()):
            # Plot coordinates use Matplotlib's positional x,y convention.
            # Distinct dashes keep nearly coincident curves visible, such
            # as one covariance at two accuracy boosts.
            axis.plot(
                theta,
                diagonal[index],
                label=name,
                color=_CURVE_COLORS[curve % len(_CURVE_COLORS)],
                linestyle=styles[curve % len(styles)],
                linewidth=1.6,
            )
        axis.set_xscale(value="log")
        axis.set_title(label=label)
        axis.set_xlabel(xlabel=coordinate_label)
        if covariance_ref is None:
            axis.set_yscale(value="log")
            axis.set_ylabel(ylabel=r"$\sqrt{C_{ii}}$")
        else:
            axis.axhline(
                y=0,
                color="0.4",
                linewidth=0.7,
            )
            axis.set_ylabel(ylabel=r"$100(\sigma_i/\sigma_i^{\rm ref}-1)$ [%]")
    handles, labels = panels[0].get_legend_handles_labels()
    figure.legend(
        handles=handles,
        labels=labels,
        loc="outside upper center",
        ncol=len(covariances),
        frameon=False,
    )
    return _finish(
        figure=figure,
        axes=panels,
        show=show,
    )
