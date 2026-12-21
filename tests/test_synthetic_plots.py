"""Exercise the survey plot adapters against the installed notebook helpers."""

from pathlib import Path
import runpy

import numpy as np
import pytest

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")
from matplotlib import pyplot as plt

# These examples live in the checkout and can run from an unrelated folder.
plots = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/_plots.py"))


def test_masked_correlation_drops_null_rows_and_preserves_block_order():
    # The terminal localized shear measurement has zero variance. Keeping
    # that row during normalization would make the correlation undefined.
    data = dict(
        mask=np.array([True, False, True]),
        covariance=np.array([[4., 0., -1.], [0., 0., 0.], [-1., 0., 1.]]),
        probe=np.array(["Y_cs", "Y_cs", "N"]),
    )
    _, fig = next(plots["matrix_figures"](data, "Cluster lensing"))
    try:
        ax = fig.axes[0]
        np.testing.assert_allclose(ax.images[0].get_array(), [[1., -.5], [-.5, 1.]])
        assert [t.get_text() for t in ax.get_yticklabels()] == [r"$Y_{cs}$", "$N$"]
    finally:
        plt.close(fig)


def test_catalog_bins_follow_the_angles_before_scale_cuts():
    # Native IDs 4 and 5 refer to source bins 0 and 1. The angular rows
    # arrive in reverse order. Even the cut angle belongs to the model curve.
    data = dict(
        probe=np.array(["xi_plus", "xi_plus"]), bins=np.array([[4, 5], [4, 5]]),
        field_type=np.array(["galaxy"] * 4 + ["source"] * 2),
        field_redshift_bin=np.array([0, 1, 2, 3, 0, 1]),
        theta_arcmin=np.array([10., 5.]), signal=np.array([0.3, -0.5]),
        mask=np.array([True, False]),
    )
    scale, values, measured = plots["_pack"](
        data, "xi_plus", "theta_arcmin", (2, 2), symmetric=True,
    )
    np.testing.assert_array_equal(scale, [5., 10.])
    np.testing.assert_array_equal(values[:, 0, 1], [-0.5, 0.3])
    np.testing.assert_array_equal(values[:, 1, 0], values[:, 0, 1])
    assert measured[0, 1] and not measured[0, 0]


def test_one_cosmology_uses_the_notebook_panels_and_local_lens_ids():
    # The two lenses have catalog IDs 2 and 3. Only the first has
    # retained bands, but both have a full model in the archive.
    data = dict(
        probe=np.array(["gg"] * 6),
        bins=np.repeat([[2, 2], [3, 3]], 3, axis=0),
        field_type=np.array(["source", "source", "galaxy", "galaxy"]),
        field_redshift_bin=np.array([0, 1, 0, 1]),
        lens_nz=np.zeros((3, 3)), source_nz=np.zeros((3, 3)),
        ell=np.tile([50., 300., 2500.], 2),
        signal=np.array([3., 2., 1., 9., 6., 3.]) * 1.e-6,
        mask=np.array([True, True, False, False, False, False]),
    )
    name, fig = next(plots["optical_figures"](data))
    try:
        assert name == "clustering"
        assert len(fig.axes) == 2 and not fig.legends
        assert fig.axes[0].get_shared_y_axes().joined(*fig.axes)
        for ax in fig.axes:
            line, = ax.lines
            assert mpl.colors.to_hex(line.get_color()) == "#0072b2"
            assert line.get_marker() == "None"
            np.testing.assert_array_equal(line.get_xdata(), data["ell"][:3])
            # The per-panel scale factor preserves the shape of each spectrum.
            np.testing.assert_allclose(line.get_ydata()/line.get_ydata()[-1], [3., 2., 1.])
    finally:
        plt.close(fig)


def test_aperture_forecast_uses_retained_radii_and_marginal_errors():
    data = dict(
        theta_arcmin=np.array([7., 14., 25., 40.]),
        mask=np.array([False, True, True, True]),
        bins=np.zeros((4, 3), dtype=int),
        signal=np.array([8., 4., 2., 1.]) * 1.e-9,
        covariance=np.diag(np.array([4., 3., 2., 1.])**2 * 1.e-20),
    )
    fig = plots["aperture_figure"](data)
    try:
        ax = fig.axes[0]
        np.testing.assert_array_equal(ax.lines[0].get_xdata(), [14., 25., 40.])
        bars = np.asarray(ax.collections[0].get_segments())
        half_widths = (bars[:, 1, 1] - bars[:, 0, 1]) / 2
        np.testing.assert_allclose(half_widths, [3.e-10, 2.e-10, 1.e-10], atol=0)
        assert "Forecast" in fig.legends[0].get_texts()[-1].get_text()
    finally:
        plt.close(fig)
