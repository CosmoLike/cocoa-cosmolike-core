"""Check that a displayed comparison preserves its physical array meaning.

Small algebraic arrays test plotting operations only. They are not survey
predictions. The separate render_examples.py uses pinned public Y3 arrays,
the saved original IA reference and an analytic shear reference for visual QA.
"""

import os
for name in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_NUM_THREADS",
):
    os.environ[name] = "1"
os.environ["OMP_THREAD_LIMIT"] = "4"

import importlib
from pathlib import Path
import sys

import matplotlib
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
    displayed = axes[0, 0].collections[0].get_array()
    assert 1 == np.ma.count_masked(displayed)
    plt.close(figure)


def test_natural_real_imaginary_order():
    """The first row contains ReGamma0..3 and the second ImGamma0..3."""
    phi = np.array([0.5, 1.0])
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
        if "error bar" == kind:
            axis.errorbar([0.5], [0.3], yerr=[0.4], fmt="none")
            axis.text(0.5, 0.6, "label")
        else:
            axis.axhspan(0.4, 0.6)
            axis.text(0.5, 0.5, "label")
        with pytest.raises(ValueError, match=kind):
            plots.check_figure_labels(figure=figure)
        plt.close(figure)
