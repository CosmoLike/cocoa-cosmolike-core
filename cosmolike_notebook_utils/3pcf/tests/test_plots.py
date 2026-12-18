"""Check that a displayed comparison preserves its physical array meaning.

Small algebraic arrays test plotting operations only. They are not survey
predictions. A test draws a figure, reads the plotted arrays or the layout
back and closes it, or checks that a refused input leaves no figure open.
No file is written.

The separate render_examples.py draws every figure family from pinned
public Y3 arrays, the saved original IA reference and an analytic shear
reference, for a visual check. It writes its figures into the des_3pcf
project, not into Cosmolike Core.

Run these tests from the cosmolike_core folder with
python -m pytest --import-mode=importlib and the path of this file.
"""

import os
# One thread for BLAS, OpenMP and numexpr. These keys must be set before
# numpy and matplotlib load: the libraries read them once, at start-up.
for name in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_NUM_THREADS",
):
    os.environ[name] = "1"
# A cap of four stops a library that ignores the keys above from starting
# a larger thread pool.
os.environ["OMP_THREAD_LIMIT"] = "4"

import importlib
from pathlib import Path
import sys

import matplotlib
# Agg renders off screen; no display is needed.
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pytest


# repository root of cosmolike_core: with it on sys.path, the
# cosmolike_notebook_utils imports resolve without installing anything
CORE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CORE))
plots = importlib.import_module("cosmolike_notebook_utils.3pcf")


def test_map3_percent_zero_and_ownership(capsys):
    """An exact reference zero stays undefined; negative values retain signs."""
    radius = np.array([
        7.0,
        14.0,
        25.0,
    ])
    baseline = np.array([[
        2.0,
        0.0,
        -4.0,
    ]])
    values = np.array([[
        3.0,
        1.0,
        -2.0,
    ]])
    before = values.copy()
    figure, axes = plots.plot_Map3(
        map3=[(radius, values)],
        map3_ref=(radius, baseline),
        triplets=np.array([[
            0,
            2,
            3,
        ]]),
        show=None,
    )
    # Percent residuals 100 (f/r - 1): 50 at f/r = 3/2, undefined at r = 0,
    # -50 at f/r = -2/-4. The triplet (0,2,3) prints as "(1,3,4)".
    plotted = axes[0, 0].lines[0].get_ydata()
    np.testing.assert_allclose(plotted[[0, 2]], [50.0, -50.0])
    assert np.isnan(plotted[1])
    assert "undefined at 1" in capsys.readouterr().out
    np.testing.assert_array_equal(values, before)
    assert "(1,3,4)" == axes[0, 0].texts[0].get_text()
    plt.close(figure)


def test_sigma_residual_uses_given_errors():
    """A plotted sigma means the supplied diagonal error, not a fitted scale."""
    radius = np.array([7.0, 14.0])
    figure, axes = plots.plot_Map3(
        map3=[(radius, np.array([[3.0, -1.0]]))],
        map3_ref=(radius, np.array([[1.0, 0.0]])),
        triplets=np.array([[
            1,
            0,
            0,
        ]]),
        sigma=np.array([[2.0, 0.5]]),
        residual="sigma",
        show=None,
    )
    # (3 - 1) / 2 = 1 and (-1 - 0) / 0.5 = -2.
    np.testing.assert_allclose(axes[0, 0].lines[0].get_ydata(), [[1.0, -2.0]][0])
    plt.close(figure)


def test_zero_component_is_not_excluded():
    """A genuine zero IA contribution remains a visible zero curve."""
    coordinate = np.array([
        0.0,
        1.0,
        2.0,
    ])
    figure, axes = plots.plot_ia_components(
        components=[(coordinate, np.zeros((1, 3)))],
        component_labels=["zero operator"],
        coordinate_label="sample",
        quantity_label="signal",
        xscale="linear",
        show=None,
    )
    assert not any("excluded" == text.get_text() for text in axes[0, 0].texts)
    np.testing.assert_array_equal(axes[0, 0].lines[0].get_ydata(), 0)
    plt.close(figure)


def test_gamma_map_axis_order_and_mask():
    """A rectangular grid must not swap its two Fourier/source legs."""
    first = np.array([1.0, 2.0])
    second = np.array([
        3.0,
        5.0,
        9.0,
    ])
    values = np.zeros((
        1,
        4,
        2,
        3,
    ), dtype=complex)
    # values[triplet, component, theta1, theta2] on 2 x 3 sides: a swapped
    # axis changes the shape, not only the order. Re Gamma_0 holds -2..3,
    # with one exact zero.
    values[0, 0] = np.arange(6).reshape(2, 3) - 2
    original = values.copy()
    figure, axes = plots.plot_Gamma(
        gamma=(
            first,
            second,
            values,
        ),
        triplets=np.array([[
            0,
            1,
            2,
        ]]),
        opening_angle_deg=60,
        projection="centroid TATT",
        show=None,
    )
    # pcolormesh stores [theta2, theta1], the transpose of the public array.
    np.testing.assert_array_equal(
        axes[0, 0].collections[0].get_array(),
        values[0, 0].real.T,
    )
    np.testing.assert_array_equal(values, original)
    plt.close(figure)
    figure, axes = plots.plot_Gamma(
        gamma=(
            first,
            second,
            values,
        ),
        gamma_ref=(
            first,
            second,
            original,
        ),
        triplets=np.array([[
            0,
            1,
            2,
        ]]),
        opening_angle_deg=60,
        projection="centroid TATT",
        residual="percent",
        show=None,
    )
    # The reference equals the values, so its one zero entry gives the
    # only masked percent ratio.
    displayed = axes[0, 0].collections[0].get_array()
    assert 1 == np.ma.count_masked(displayed)
    plt.close(figure)


def test_natural_real_imaginary_order():
    """The first row contains ReGamma0..3 and the second ImGamma0..3."""
    phi = np.array([0.5, 1.0])
    # values[4, 2]: real parts 0..7 and imaginary parts 10..17, so a swap of
    # rows or of real and imaginary parts shows.
    values = np.arange(8).reshape(4, 2) + 1j * (10 + np.arange(8).reshape(4, 2))
    figure, axes = plots.plot_natural_components(
        gamma=[(phi, values)],
        coordinate_label="phi [rad]",
        slice_label="equal sides; source(1,1,1)",
        projection="centroid",
        show=None,
    )
    for component in range(4):
        np.testing.assert_array_equal(
            axes[0, component].lines[0].get_ydata(),
            values[component].real,
        )
        np.testing.assert_array_equal(
            axes[1, component].lines[0].get_ydata(),
            values[component].imag,
        )
    plt.close(figure)


@pytest.mark.parametrize("change", [
    "grid",
    "scale",
    "style",
])
def test_invalid_comparison_does_not_create_figure(change):
    """Malformed requests must not leave a partially displayed comparison."""
    coordinate = np.array([1.0, 2.0])
    reference = (coordinate, np.ones((1, 2)))
    arguments = {
        "components": [(coordinate, np.ones((1, 2)))],
        "components_ref": reference,
        "component_labels": ["term"],
        "coordinate_label": "x",
        "quantity_label": "value",
        "show": None,
    }
    # Each case breaks one input: a shifted reference grid, a zero scale or
    # an unknown line style.
    if "grid" == change:
        arguments["components_ref"] = (coordinate + 0.1, np.ones((1, 2)))
    elif "scale" == change:
        arguments["residual"] = "scaled"
        arguments["reference_scale"] = 0.0
    else:
        arguments["linestyle"] = ["invalid-style"]
    before = plt.get_fignums()
    assert 0 == plots.plot_ia_components(**arguments)
    assert plt.get_fignums() == before


def test_parameter_error_ratios_and_reference_line():
    """Small ratios must not cause the reference ratio1 to leave the axes."""
    figure, axis = plots.plot_parameter_errors(
        names=["a1", "a2"],
        errors=[np.array([0.3, 0.6])],
        errors_ref=np.array([1.0, 2.0]),
        legend=["joint"],
        show=None,
    )
    # Both ratios are 0.3 (0.3/1 and 0.6/2); the y range must still reach
    # the reference ratio 1.
    np.testing.assert_allclose(axis.lines[0].get_ydata(), [0.3, 0.3])
    assert axis.get_ylim()[0] <= 1 <= axis.get_ylim()[1]
    plt.close(figure)


def test_parameter_error_layout_failure_raises_value_error():
    """A legend outside a small figure must fail after closing that figure."""
    before = plt.get_fignums()
    with pytest.raises(ValueError, match="(?i)outside legend"):
        plots.plot_parameter_errors(
            names=["a", "b", "c"],
            errors=[[0.5, 0.8, 1.2]],
            legend=["sample"],
            figsize=(1, 1),
            show=None,
        )
    assert plt.get_fignums() == before


def test_invalid_ia_operator_placement_stops_before_drawing(capsys):
    """A malformed operator array reports its shape before any figure exists."""
    before = plt.get_fignums()
    result = plots.plot_ia_operator_placement(
        radius=[1.0, 2.0],
        values=np.zeros((4, 8, 2)),
        show=None,
    )
    assert 0 == result
    assert "Bad Input (IA operator placement)" in capsys.readouterr().out
    assert plt.get_fignums() == before


def test_ia_operator_overflow_stops_before_drawing(capsys):
    """Finite moments can produce infinite ratios when gravity is tiny."""
    moments = np.zeros((5, 8, 2))
    # 1e300 / 1e-300 overflows to infinity, although both moments are finite.
    moments[0, 0] = 1.e-300
    moments[1, 1] = 1.e300
    before = plt.get_fignums()
    result = plots.plot_ia_operator_placement(
        radius=[1.0, 2.0],
        values=moments,
        show=None,
    )
    assert 0 == result
    assert "normalized terms must be finite" in capsys.readouterr().out
    assert plt.get_fignums() == before


# With the Agg backend plt.show() only warns; the filter silences that.
@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive:UserWarning")
def test_ia_operator_placement_display_default():
    """The display default follows the other shared three-point plotters."""
    moments = np.zeros((5, 8, 2))
    moments[0, 0] = 1.0
    before = set(plt.get_fignums())
    result = plots.plot_ia_operator_placement(
        radius=[1.0, 2.0],
        values=moments,
    )
    assert result is None
    created = set(plt.get_fignums()) - before
    assert 1 == len(created)
    plt.close(next(iter(created)))


def test_rescaled_error_bars_and_shared_tick_labels():
    """Shared bands include observed errors, even above the model's amplitude."""
    radius = np.array([7.0, 14.0])
    values = np.array([[1.e-8, 0.5e-8], [2.e-8, 1.e-8]])
    errors = np.full_like(values, 1.e-7)
    figure, axes = plots.plot_Map3(
        map3=[(radius, values)],
        triplets=np.array([[
            0,
            0,
            0,
        ], [
            0,
            0,
            1,
        ]]),
        data=(radius, values),
        sigma=errors,
        rescale=1,
        ncols=2,
        bintextsize=21,
        legendfontsize=18,
        markersize=6,
        show=None,
    )
    # After the 10^8 rescaling the moments are at most 2, but the error bars
    # reach 2 + 10: the shared band must include them. The x range is the
    # radius grid with a 3 percent log margin, so it starts just below 7.
    assert 11 < axes[0, 0].get_ylim()[1]
    assert 6 < axes[0, 0].get_xlim()[0] < 7
    assert axes[0, 0].get_shared_y_axes().joined(axes[0, 0], axes[0, 1])
    assert not axes[0, 1].get_yticklabels()
    assert 21 == axes[0, 0].texts[0].get_fontsize()
    plt.close(figure)


@pytest.mark.parametrize("mode", ["sigma", "scaled"])
def test_residual_overflow_refused_before_drawing(
    mode,  # residual convention expected to reject overflowing values
    capsys,  # captured standard output and errors
):
    """Finite inputs can overflow a ratio; do not draw an infinite ordinate."""
    coordinate = np.array([1.0, 2.0])
    before = plt.get_fignums()
    # A difference of 1e300 divided by 1e-200 overflows in both modes.
    result = plots.plot_ia_components(
        components=[(coordinate, np.full((1, 2), 1.e300))],
        components_ref=(coordinate, np.ones((1, 2))),
        component_labels=["term"],
        coordinate_label="x",
        quantity_label="value",
        residual=mode,
        sigma=np.full((1, 2), 1.e-200),
        reference_scale=1.e-200,
        show=None,
    )
    assert 0 == result
    assert "overflowed" in capsys.readouterr().out
    assert plt.get_fignums() == before


def test_panel_titles_do_not_cover_comparison_curves():
    """A component label can sit above the axes instead of hiding an extremum."""
    coordinate = np.array([1.0, 2.0])
    figure, axes = plots.plot_code_comparison(
        x=coordinate,
        reference=np.ones((1, 2)),
        ported=np.array([[1.0, 2.0]]),
        labels=["ReGamma0"],
        coordinate_label="x",
        quantity_label="Gamma",
        bintextpos=None,
        show=None,
    )
    assert "ReGamma0" == axes[0, 0].get_title()
    assert not axes[0, 0].texts
    # Scaled residual 100 (f - r) / max|r|: 0 and 100.
    np.testing.assert_array_equal(axes[0, 0].lines[0].get_ydata(), [0.0, 100.0])
    plt.close(figure)


def test_gamma_title_position_and_invalid_position(capsys):
    """A title position works and invalid positions leave no open figure."""
    sides = np.array([1.0, 2.0])
    values = np.ones((1, 4, 2, 2), dtype=complex)
    options = {
        "gamma": (sides, sides, values),
        "triplets": np.array([[0, 0, 0]]),
        "opening_angle_deg": 60,
        "projection": "centroid",
        "show": None,
    }
    figure, axes = plots.plot_Gamma(bintextpos=None, **options)
    assert "(1,1,1)" == axes[0, 0].get_title()
    plt.close(figure)
    before = plt.get_fignums()
    assert 0 == plots.plot_Gamma(bintextpos=(1.5, 0.5), **options)
    assert "bintextpos" in capsys.readouterr().out
    assert before == plt.get_fignums()


def test_excluded_panel_does_not_set_shared_residual_range():
    """A masked extreme cannot squash the visible shared residual band."""
    radius = np.array([1.0, 2.0, 3.0])
    values = np.array([[2.0, 2.0, 2.0], [1.e9, 1.e9, 1.e9]])
    # The excluded panel has a zero reference and huge values: it must need
    # no scale and must not widen the band. The visible panel shows 100.
    baseline = np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    figure, axes = plots.plot_Map3(
        map3=[(radius, values)],
        map3_ref=(radius, baseline),
        residual="scaled",
        excluded=np.array([False, True]),
        triplets=np.array([[0, 0, 0], [0, 0, 1]]),
        ncols=2,
        show=None,
    )
    assert axes[0, 0].get_ylim()[1] < 200
    assert not axes[0, 1].lines
    plt.close(figure)


@pytest.mark.parametrize("bad_option", ["bintextpos", "legendloc"])
def test_invalid_panel_layout_closes_figure(bad_option, capsys):
    """A bad panel label or legend location leaves no notebook figure open."""
    radius = np.array([1.0, 2.0])
    arguments = {
        "map3": [(radius, np.array([[1.0, 2.0]]))],
        "triplets": np.array([[0, 0, 0]]),
        "legend": ["sample"],
        "show": None,
    }
    if "bintextpos" == bad_option:
        arguments[bad_option] = (2.0, 0.5)
    else:
        arguments[bad_option] = "no such legend location"
    before = plt.get_fignums()
    assert 0 == plots.plot_Map3(**arguments)
    assert "Bad Input (Map3)" in capsys.readouterr().out
    assert before == plt.get_fignums()


def test_multidecade_ia_radius_labels_decades_only():
    """A broad radius bank does not label every logarithmic minor tick."""
    radius = np.geomspace(0.3, 300.0, 16)
    values = np.zeros((5, 8, radius.size))
    values[0, 0] = 1.0
    figure, axes = plots.plot_ia_operator_placement(
        radius=radius,
        values=values,
        show=None,
    )
    figure.canvas.draw()
    for axis in axes:
        assert not any(label.get_text() for label in axis.get_xminorticklabels())
    plt.close(figure)


def test_label_check_sees_error_bars_and_filled_patches():
    """Labels must clear collections and fills as well as ordinary lines."""
    for kind in ("error bar", "filled patch"):
        figure, axis = plt.subplots()
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        # Each label sits on the mark: the bar spans y = 0.3 +- 0.4 and the
        # band spans y = 0.4 to 0.6.
        if "error bar" == kind:
            axis.errorbar([0.5], [0.3], yerr=[0.4], fmt="none")
            axis.text(0.5, 0.6, "label")
        else:
            axis.axhspan(0.4, 0.6)
            axis.text(0.5, 0.5, "label")
        with pytest.raises(ValueError, match=kind):
            plots.check_figure_labels(figure=figure)
        plt.close(figure)


def test_requested_bin_label_position_is_preserved():
    """A clear user position stays where the caller placed the panel name."""
    coordinate = np.array([1.0, 2.0, 4.0])
    figure, axes = plots.plot_Map3(
        map3=[(coordinate, np.array([[1.0, 1.0, 1.0]]))],
        triplets=np.array([[0, 0, 0]]),
        bintextpos=(0.45, 0.45),
        show=None,
    )
    assert (0.45, 0.45) == axes[0, 0].texts[0].get_position()
    plt.close(figure)


def test_derivative_template_legend_distinguishes_four_quantities():
    """Templates and fitted residuals need four independently encoded entries."""
    module = importlib.import_module("cosmolike_notebook_utils.3pcf.derivative_templates")
    # With an identity covariance every row error is 1, so the templates
    # equal the supplied responses.
    covariance = np.eye(4)
    comparison = module.compare_templates(
        target=np.array([1.0, 2.0, 0.5, 1.0]),
        mimic=np.array([1.0, 1.0, 1.0, 0.5]),
        covariance=covariance,
        two_point=np.array([True, True, False, False]),
    )
    np.testing.assert_allclose(comparison["templates"][0], [1.0, 2.0, 0.5, 1.0])
    panel = {
        "coordinate": np.array([7.0, 14.0, 25.0]),
        "templates": np.array([[1.0, 2.0, 3.0], [0.5, 1.0, 1.5]]),
        "residuals": np.array([[0.2, 0.1, 0.3], [0.1, 0.2, 0.1]]),
        "title": "Map3",
        "coordinate_label": "radius [arcmin]",
    }
    figure, axes = module.plot_derivative_templates(
        panels=[panel],
        parameter_labels=["target", "mimic"],
        show=None,
    )
    lines = figure.legends[0].get_lines()
    assert 4 == len(lines)
    assert 4 == len({(line.get_color(), line.get_marker()) for line in lines})
    np.testing.assert_allclose(axes[0, 0].lines[0].get_ydata(), panel["templates"][0])
    plt.close(figure)


def test_merged_fisher_accuracy_plot_helpers():
    """All four saved-array diagnostics retain their interpretation and units."""
    module = importlib.import_module("cosmolike_notebook_utils.3pcf.derivative_templates")
    figure, axes = module.plot_noise_contributions(
        contributions=[3.0, 1.0],
        names=["a", "b"],
        selected=np.array([True, False]),
        show=None,
    )
    # Shares of the sum 3 + 1: 75 and 25 percent.
    heights = [patch.get_height() for patch in axes[0].patches]
    np.testing.assert_allclose(heights, [75.0, 25.0])
    plt.close(figure)
    ratios = np.array([[1.0, 1.1], [1.0, 0.9]])
    for function in (module.plot_accuracy_screen, module.plot_full_checks):
        figure, axes = function(ratios=ratios, labels=["base", "trial"], show=None)
        # The first ratio row as 100 (R - 1): 0 and 10 percent.
        np.testing.assert_allclose(axes[0].lines[0].get_ydata(), [0.0, 10.0])
        plt.close(figure)
    figure, axes = module.plot_xi_preflight(
        distances=[0.0, 1.0],
        labels=["exact", "trial"],
        show=None,
    )
    # The exact-zero distance is left off the log axis: one point remains.
    np.testing.assert_allclose(axes[0].lines[0].get_ydata(), [1.0])
    plt.close(figure)


def test_label_check_ignores_clipped_collection_and_patch():
    """Off-axis marks must not collide with text after axis clipping."""
    for kind in ("error bar", "filled patch"):
        figure, axis = plt.subplots()
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, 1.0)
        # The mark and the text both sit above the axes (y > 1), where the
        # mark is clipped away.
        if "error bar" == kind:
            axis.errorbar([0.5], [1.5], yerr=[0.1], fmt="none")
        else:
            axis.axhspan(1.4, 1.6)
        axis.text(0.5, 1.5, "outside")
        plots.check_figure_labels(figure=figure)
        plt.close(figure)


def test_bin_label_clears_alpha_annotation():
    """An explicit low corner does not let the bin name cover the scale factor."""
    coordinate = np.array([1.0, 2.0, 4.0])
    figure, axes = plots.plot_Map3(
        map3=[(coordinate, np.array([[1.e-9, 2.e-9, 3.e-9]]))],
        triplets=np.array([[0, 0, 0]]),
        bintextpos=(0.06, 0.06),
        rescale=1,
        show=None,
    )
    # The requested lower-left corner holds the alpha factor, so the bin
    # label must move or become the panel title.
    axis = axes[0, 0]
    scale = [text for text in axis.texts if "alpha" in text.get_text()]
    assert 1 == len(scale)
    label = [text for text in axis.texts if "(1,1,1)" == text.get_text()]
    assert not label or (0.06, 0.06) != label[0].get_position()
    plt.close(figure)


def test_bin_label_moves_clear_of_error_bars():
    """A clear model curve can still have an observed error bar over its label."""
    # The data, 0.3 +- 0.7, cover the requested label position; the model
    # curve at 0.1 does not.
    k = np.array([1., 2., 4.])
    y = np.full((1, 3), 0.1)
    figure, axes = plots.plot_Map3(
        map3=[(k, y)], triplets=np.zeros((1, 3), dtype=int),
        data=(k, np.full_like(y, 0.3)), sigma=np.full_like(y, 0.7),
        bintextpos=(0.45, 0.73), show=None,
    )
    try:
        assert (0.45, 0.73) != axes[0, 0].texts[0].get_position()
        plots.check_figure_labels(figure=figure)
    finally:
        plt.close(figure)
