r"""Illustrate natural-cubic and 3-, 5-, 7-point Akima histogram curves.

The same normalized uniform histogram is reconstructed in four columns.
The lower row zooms onto one edge. An odd preparation factor keeps each
original bin centre among the repeated subcell centres. Larger factors
narrow the transition between neighbouring plateaus. This illustration
uses a synthetic histogram. Before saving, the script checks the curves
and their slopes against GSL and verifies the lookup subdivision.

How to read this module
-----------------------
check_gsl_akima compares the interpolated values and slopes with native GSL.
curve_metrics measures the area and extrema of each reconstruction. main
builds the histogram, checks the curves, and draws the full and edge views.

Run in Cocoa's Python environment:
    scripts=external_modules/code/cosmolike_core/shared_test_units
    python "$scripts/plot_nz_akima_preparation.py" \
        --output-directory projects/lsst_y1/chains/akima_illustration

The output directory receives PNG/PDF figures and a JSON area/check record.
"""
import argparse
import ctypes
import json
import os
import sys
from pathlib import Path

if "__main__" == __name__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared_test_units.plot_style import configure_plotting
from matplotlib.legend_handler import HandlerTuple
from matplotlib.text import Text
import numpy as np
from scipy.interpolate import Akima1DInterpolator, CubicHermiteSpline, CubicSpline


def check_gsl_akima(
    knots,  # knot positions in original bin widths
    values,  # density samples on those knots
    query,  # positions for evaluating the interpolation
    curve,  # interpolating curve compared with GSL
):
    """Check the plotted Akima values and slopes against native GSL.

    The virtual environment has Python packages, while the Conda environment
    supplies GSL. Search both prefixes before loading the native library.

    Arguments:
      knots  = spline knot coordinates in original bin widths, 1D array.
      values = normalized density at each knot, 1D array.
      query  = evaluation coordinates in original bin widths, 1D array.
      curve  = SciPy Akima interpolator evaluated at those coordinates.

    Returns:
      Dictionary with the loaded library path and maximum absolute value
      and derivative differences from GSL.

    Raises:
      OSError when GSL is absent from all active environment prefixes.
      MemoryError when GSL cannot allocate a spline.
      RuntimeError when GSL rejects the spline samples.
      AssertionError when SciPy and GSL disagree beyond the stated tolerance.
    """
    filename = 'libgsl.dylib'
    if 'darwin' != sys.platform:
        filename = 'libgsl.so'
    prefixes = [sys.prefix]
    conda_prefix = os.environ.get('CONDA_PREFIX')
    if conda_prefix:
        prefixes.append(conda_prefix)
    prefixes.append(sys.base_prefix)
    library = None
    for prefix in prefixes:
        candidate = Path(prefix) / 'lib' / filename
        if candidate.is_file():
            library = candidate
            break
    if library is None:
        raise OSError(
            f'GSL library {filename} is absent from {prefixes}. '
            'Activate Cocoa and check its Conda GSL installation.'
        )
    # CDLL loads the shared library into the process; its attributes are
    # the library's C functions, callable from Python.
    gsl = ctypes.CDLL(str(library))
    # ctypes assumes every C argument and return value is an int unless
    # told otherwise, so each GSL signature is declared (argtypes and
    # restype) before the first call: pointers and doubles must not be
    # truncated to int.
    pointer = ctypes.POINTER(ctypes.c_double)
    gsl.gsl_spline_alloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    gsl.gsl_spline_alloc.restype = ctypes.c_void_p
    gsl.gsl_spline_init.argtypes = [
        ctypes.c_void_p,
        pointer,
        pointer,
        ctypes.c_size_t,
    ]
    gsl.gsl_spline_init.restype = ctypes.c_int
    gsl.gsl_spline_eval.argtypes = [
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.c_void_p,
    ]
    gsl.gsl_spline_eval.restype = ctypes.c_double
    gsl.gsl_spline_eval_deriv.argtypes = gsl.gsl_spline_eval.argtypes
    gsl.gsl_spline_eval_deriv.restype = ctypes.c_double
    gsl.gsl_spline_free.argtypes = [ctypes.c_void_p]
    gsl.gsl_spline_free.restype = None
    # in_dll reads a global variable exported by the library: the GSL
    # interpolation-type descriptor that selects the Akima method.
    kind = ctypes.c_void_p.in_dll(gsl, 'gsl_interp_akima')
    spline = gsl.gsl_spline_alloc(kind, knots.size)
    if not spline:
        raise MemoryError('GSL could not allocate the illustrative Akima spline.')
    native_values = np.empty_like(query)
    native_slopes = np.empty_like(query)
    # GSL allocated the spline, so Python's garbage collector does not
    # know it: the finally clause frees it even when the initialization
    # or a comparison below fails.
    try:
        # .ctypes.data_as reinterprets the numpy buffer as a C double*
        # without copying: knots and values must stay alive and
        # contiguous while GSL reads them.
        status = gsl.gsl_spline_init(
            spline,
            knots.ctypes.data_as(pointer),
            values.ctypes.data_as(pointer),
            knots.size,
        )
        if 0 != status:
            raise RuntimeError(f'GSL Akima initialization returned status {status}.')
        # the trailing None is GSL's optional accelerator cache; a plain
        # lookup on each call is fine at illustration sizes
        for index, coordinate in enumerate(query):
            native_values[index] = gsl.gsl_spline_eval(
                spline,
                coordinate,
                None,
            )
            native_slopes[index] = gsl.gsl_spline_eval_deriv(
                spline,
                coordinate,
                None,
            )
    finally:
        gsl.gsl_spline_free(spline)
    np.testing.assert_allclose(
        actual=curve(query),
        desired=native_values,
        rtol=2.e-13,
        atol=2.e-14,
    )
    np.testing.assert_allclose(
        actual=curve(query, nu=1),
        desired=native_slopes,
        rtol=2.e-13,
        atol=2.e-14,
    )
    return {
        'library': str(library),
        'max_value_difference': float(np.max(np.abs(curve(query)-native_values))),
        'max_derivative_difference': float(
            np.max(
                np.abs(curve(query, nu=1)-native_slopes),
            ),
        ),
    }


def curve_metrics(
    curve,  # reconstructed probability density
    edges,  # cell boundaries in original bin widths
    heights,  # input histogram densities
):
    """Measure exact spline areas and extrema inside the histogram support.

    Polynomial integration gives each cell's probability without sampling
    error. Include derivative roots to find interior extrema of each segment.

    Arguments:
      curve   = piecewise cubic reconstruction of normalized density.
      edges   = original histogram cell boundaries, 1D array.
      heights = original density per cell, 1D array.

    Returns:
      Dictionary of extrema, total probability, cell probabilities, and
      largest cell probability change. Probabilities are dimensionless.
    """
    roots = curve.derivative().roots(extrapolate=False)
    roots = roots[np.isfinite(roots)]
    candidates = np.concatenate((
        edges,
        curve.x,
        roots,
    ))
    inside = (candidates >= edges[0]) & (candidates <= edges[-1])
    extrema = curve(candidates[inside])
    probabilities = []
    for left, right in zip(edges[:-1], edges[1:]):
        probabilities.append(curve.integrate(a=left, b=right))
    probabilities = np.asarray(probabilities)
    expected = heights * np.diff(edges)
    return {
        'minimum_density': float(np.min(extrema)),
        'maximum_density': float(np.max(extrema)),
        'total_probability': float(np.sum(probabilities)),
        'original_bin_probabilities': expected.tolist(),
        'spline_bin_probabilities': probabilities.tolist(),
        'max_original_bin_probability_change': float(
            np.max(
                np.abs(probabilities-expected),
            ),
        ),
    }


def check_label_clearance(
    fig,   # completed comparison figure
    axes,  # two-row array of panel axes
):
    """Reject labels that touch a curve, reference, marker, or neighbour.

    Check entire line segments in display coordinates, where the size of
    each label is known. An arrow may point to a curve. Its text must stay
    clear of that curve.

    Arguments:
      fig  = Matplotlib figure with its final layout.
      axes = two-row array of full-range and edge-view axes.

    Returns:
      None when every annotation and legend clears the drawn data.

    Raises:
      RuntimeError with the panel and label if any clearance fails.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for row in range(axes.shape[0]):
        for column in range(axes.shape[1]):
            ax = axes[row, column]
            for legend in fig.legends:
                bounds = legend.get_window_extent(renderer=renderer)
                if bounds.overlaps(ax.get_tightbbox(renderer)):
                    raise RuntimeError('Move the shared legend above the panels.')

            # The vertical edge reference has just two endpoints. A check
            # of the endpoints alone misses a label crossing its middle.
            paths = []
            for artist in list(ax.lines) + list(ax.patches):
                transform = artist.get_transform()
                paths.append(transform.transform_path(artist.get_path()))
            labels = [text for text in ax.texts if text.get_text()]
            for label in labels:
                # Text measures the words alone, excluding the arrow.
                bounds = Text.get_window_extent(label, renderer=renderer)
                label_name = repr(label.get_text())
                padded = bounds.padded(3.)
                for path in paths:
                    if path.intersects_bbox(padded, filled=False):
                        raise RuntimeError(
                            f'Panel ({row}, {column}) {label_name} touches a line.'
                        )
                for points in ax.collections:
                    # Scatter marker areas are in square points.
                    radius = .5 * np.sqrt(max(points.get_sizes()))
                    box = padded.padded(renderer.points_to_pixels(radius))
                    centres = ax.transData.transform(points.get_offsets())
                    if box.count_contains(centres):
                        raise RuntimeError(
                            f'Panel ({row}, {column}) {label_name} touches a marker.'
                        )

            # The bin-edge label takes more space than an ordinary number.
            tick_labels = ax.get_xticklabels()
            for index in range(1, len(tick_labels)):
                previous = tick_labels[index - 1].get_window_extent(renderer=renderer)
                current = tick_labels[index].get_window_extent(renderer=renderer)
                if previous.overlaps(current):
                    raise RuntimeError(
                        f'Panel ({row}, {column}) x tick labels '
                        f'{tick_labels[index - 1].get_text()!r} and '
                        f'{tick_labels[index].get_text()!r} overlap. Change tick spacing.'
                    )


def main():
    """Draw matched full-range and edge panels, then save their checks.

    The command writes PNG and PDF figures and a JSON numerical record in
    the requested output directory. SciPy-to-GSL and lookup comparisons
    must pass before any figure is saved.

    Returns:
      None. The numerical record is also printed to standard output.

    Raises:
      AssertionError when interpolation or subdivision changes the curves.
      OSError when the native GSL library is unavailable.
    """
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        '--output-directory',
        type=Path,
        required=True,
    )
    arguments = parser.parse_args()
    output = arguments.output_directory
    configure_plotting()
    import matplotlib.pyplot as plt

    # The toy histogram has unit-width cells, a central peak and zero-height
    # end cells. Its coordinate is measured in original bin widths.
    # Normalize the cell masses before comparing any smooth reconstruction.
    edges = np.arange(8.)
    heights = np.array([
        0.,
        .3,
        1.,
        3.,
        1.,
        .1,
        0.,
    ])
    heights /= np.sum(heights * np.diff(edges))
    midpoints = .5 * (edges[:-1] + edges[1:])
    knots = []
    values = []
    curves = []
    # np.repeat makes factor equal-height subcells from each original cell.
    # Odd factors retain the original centre as one of their subcell centres.
    # Repeat each endpoint once outside the support so the fit can be queried
    # over the complete histogram without extrapolating a polynomial.
    for factor in (
        1,
        3,
        5,
        7,
    ):
        repeated = np.repeat(heights, repeats=factor)
        centres = (np.arange(repeated.size + 2) - .5) / factor
        padded = np.concatenate((
            repeated[:1],
            repeated,
            repeated[-1:],
        ))
        knots.append(centres)
        values.append(padded)
        curves.append(CubicSpline(
            x=centres,
            y=padded,
            bc_type='natural',
        ))
    coordinate = np.linspace(
        0.,
        7.,
        7001,
    )
    native_checks = {}
    subdivision_checks = {}
    # Column zero retains the midpoint natural cubic. Columns one to three
    # replace the preliminary curves with Akima, then subdivide the same
    # polynomials for uniform lookup. enumerate supplies (column, factor).
    for index, factor in enumerate((
        3,
        5,
        7,
    ), start=1):
        akima = Akima1DInterpolator(x=knots[index], y=values[index])
        # Each lookup interval lies inside one Akima polynomial. Preserving
        # values and slopes reproduces that polynomial after subdivision.
        refine = int(np.ceil(5 / factor))
        fine_knots = np.linspace(
            knots[index][0],
            knots[index][-1],
            refine * (knots[index].size - 1) + 1,
        )
        final_akima = CubicHermiteSpline(
            x=fine_knots,
            y=akima(fine_knots),
            dydx=akima(fine_knots, nu=1),
        )
        np.testing.assert_allclose(
            actual=final_akima(coordinate),
            desired=akima(coordinate),
            atol=2.e-14,
            rtol=2.e-13,
        )
        np.testing.assert_allclose(
            actual=final_akima(midpoints),
            desired=heights,
            atol=2.e-14,
            rtol=2.e-13,
        )
        native_checks[str(factor)] = check_gsl_akima(
            knots=knots[index],
            values=values[index],
            query=coordinate,
            curve=akima,
        )
        subdivision_checks[str(factor)] = float(
            np.max(
                np.abs(final_akima(coordinate) - akima(coordinate)),
            ),
        )
        curves[index] = final_akima
    titles = [
        'Natural cubic through original centres',
        '3× zero order → Akima',
        '5× zero order → Akima',
        '7× zero order → Akima',
    ]
    colours = [
        '#0072B2',
        '#E69F00',
        '#CC79A7',
        '#56B4E9',
    ]
    line_widths = [
        2.4,
        1.8,
        1.3,
        .9,
    ]
    markers = [
        'o',
        's',
        'D',
        '^',
    ]
    # Each column represents one reconstruction; rows differ only in their
    # displayed coordinate range. All columns share each row's vertical scale
    # so different smoothing widths can be compared without axis rescaling.
    fig, axes = plt.subplots(
        2,
        4,
        figsize=(24, 10),
        sharey='row',
    )
    for column, curve in enumerate(curves):
        for row in range(2):
            ax = axes[row, column]
            # Draw fill and outline separately so the bin edges stay sharp.
            ax.stairs(
                values=heights,
                edges=edges,
                color='0.28',
                linewidth=1.6,
                fill=True,
                alpha=.13,
                label='Original histogram',
            )
            ax.stairs(
                values=heights,
                edges=edges,
                color='0.28',
                linewidth=1.5,
            )

            # A coloured knot inside a black circle marks a retained centre.
            ax.plot(
                coordinate,
                curve(coordinate),
                color=colours[column],
                linewidth=line_widths[column],
                label='Smooth reconstruction',
            )
            ax.scatter(
                knots[column][1:-1],
                values[column][1:-1],
                color=colours[column],
                s=26,
                marker=markers[column],
                zorder=5,
                label='Points defining the spline',
            )
            ax.scatter(
                midpoints,
                heights,
                s=78,
                facecolors='none',
                edgecolors='black',
                linewidths=1.2,
                zorder=6,
                label='Original bin centres',
            )
            ax.axhline(
                0.,
                color='0.55',
                linewidth=.8,
            )
            ax.tick_params(axis='x', labelsize=22)
            ax.tick_params(axis='y', labelsize=19)

        # Leave room below zero for the natural cubic's negative tail.
        axes[0, column].set_title(titles[column], fontsize=22)
        axes[0, column].set_xlim(0., 7.)
        axes[0, column].set_ylim(-.025, .62)

        # This illustrative edge at coordinate 3 is chosen in advance, unlike
        # the automatic survey close-up. The window includes both neighbouring
        # cell centres (2.5 and 3.5) with a small margin beyond each centre.
        axes[1, column].set_xlim(2.45, 3.55)
        axes[1, column].set_ylim(.12, .64)
        axes[1, column].axvline(
            3.,
            color='0.4',
            linestyle=':',
            linewidth=1,
        )

        # Keep the two centres and the edge aligned in every close-up.
        # The arrows mark the inner knots, too close for extra tick labels.
        positions = [
            2.5,
            3.,
            3.5,
        ]
        labels = [
            '2½',
            '3\n(bin edge)',
            '3½',
        ]
        axes[1, column].set_xticks(positions, labels=labels)

    # Mark the plateau and transition in the three Akima columns.
    for column, factor in enumerate((
        3,
        5,
        7,
    ), start=1):
        ax = axes[1, column]
        colour = colours[column]
        ax.annotate(
            'Plateau',
            xy=(2.68, heights[2]),
            xytext=(2.49, .28),
            color='black',
            fontsize=22,
            arrowprops={'arrowstyle': '->', 'color': colour},
        )
        # The closest subcell centres bracket the edge at +/-1/(2*factor).
        # Akima connects the two plateaus between them, a width of 1/factor.
        half_width = .5 / factor
        ax.annotate(
            '',
            xy=(3. - half_width, .575),
            xytext=(3. + half_width, .575),
            arrowprops={'arrowstyle': '<->', 'color': colour},
        )
        ax.text(
            2.5,
            .584,
            f'Width = 1/{factor} bin',
            ha='left',
            color='black',
            fontsize=22,
        )

    # Use the actual lines and markers from all four panels in one key.
    handles = []
    for ax in axes[0]:
        artists, names = ax.get_legend_handles_labels()
        handles.append(artists)
    (
        histogram,
        lines,
        knots_drawn,
        centres_drawn,
    ) = zip(*handles, strict=True)
    fig.legend(
        handles=[
            histogram[0],
            lines,
            knots_drawn,
            centres_drawn[0],
        ],
        labels=names,
        handler_map={tuple: HandlerTuple(ndivide=None, pad=.15)},
        handlelength=3.,
        loc='upper center',
        ncols=4,
        fontsize=22,
        frameon=False,
    )

    # Measure label clearance only after the final axes positions are known.
    fig.supxlabel('Coordinate / original bin width', fontsize=24)
    fig.supylabel(
        'Normalized density',
        fontsize=24,
        x=.006,
    )
    fig.tight_layout(rect=(
        .015,
        0,
        1,
        .92,
    ))
    check_label_clearance(fig=fig, axes=axes)
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output / 'histogram_original_cubic_vs_three_five_seven_akima.png',
        dpi=180,
    )
    fig.savefig(output / 'histogram_original_cubic_vs_three_five_seven_akima.pdf')
    plt.close(fig)
    metrics = {}
    for title, curve in zip(titles, curves):
        metrics[title] = curve_metrics(
            curve=curve,
            edges=edges,
            heights=heights,
        )
    metrics['gsl_akima_checks'] = native_checks
    metrics['lookup_subdivision_max_value_change'] = subdivision_checks
    path = output / 'histogram_three_five_seven_checks.json'
    path.write_text(json.dumps(metrics, indent=2) + '\n')
    print(json.dumps(metrics, indent=2))


if '__main__' == __name__:
    main()
