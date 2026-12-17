"""Plot signed aperture IA contributions without evaluating a physical model.

The first panel groups terms by the physical alignment operator. The second
groups higher-order TATT by the number of intrinsic galaxies, excluding the
velocity-shear extension. Dividing by the same gravity-only moment makes the
curves dimensionless; it does not remove any covariance or parameter.

Read plot_ia_operator_placement from its input checks to the two sums:
the left panel groups five physical operators, while the right panel
groups the higher-order terms by intrinsic-galaxy placement. The final
stage draws both signed groups on logarithmic radius axes.
"""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, StrMethodFormatter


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
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        operator_curves = np.sum(components, axis=1) / gravity[None, :]
        # Keep the density-weighting and tidal-torque terms per placement.
        residual = np.sum(components[2:4], axis=0) / gravity[None, :]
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
    for axis in axes:
        bounds = axis.get_legend().get_window_extent(renderer=renderer)
        if (bounds.x0 < figure.bbox.x0 or bounds.x1 > figure.bbox.x1
                or bounds.y0 < figure.bbox.y0 or bounds.y1 > figure.bbox.y1):
            plt.close(figure)
            raise ValueError("An IA legend leaves the figure; enlarge the layout.")
        # Disjoint rectangles guarantee clearance for every curve, even
        # between plotted samples. The legends have their own lower band.
        for panel in axes:
            if bounds.overlaps(panel.get_window_extent(renderer=renderer)):
                plt.close(figure)
                raise ValueError("An IA legend overlaps the data; enlarge the layout.")
            if bounds.overlaps(panel.xaxis.label.get_window_extent(renderer=renderer)):
                plt.close(figure)
                raise ValueError(
                    "An IA legend overlaps an axis label. Enlarge the layout."
                )
    if show is not None:
        plt.show()
        return None
    return figure, axes
