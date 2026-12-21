"""Analytic Smail redshift distributions with Gaussian photometric errors."""

import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import brentq
from scipy.special import ndtr


def smail_tomographic_nz(
    z_grid,
    z0,
    alpha,
    sigma_z0,
    bin_edges=None,
    n_equal_bins=None,
):
    """Return normalized true-redshift distributions selected in photo-z.

    The parent density is proportional to z**2 exp(-(z/z0)**alpha).
    Photometric redshift at true z has a Gaussian distribution with
    mean z and standard deviation sigma_z0 * (1 + z).

    Supply either explicitly increasing photometric-redshift bin_edges,
    or n_equal_bins to divide the catalog selected by 0 <= photo-z <=
    z_grid[-1] into equal expected counts after photo-z scattering.
    The redshift grid must span the true-redshift population of interest.
    Each resulting column is normalized over the supplied grid.

    Returns a C-contiguous float64 (N_z, N_bin+1) array with redshift in
    the first column, suitable for set_lens_sample and set_source_sample.
    The number density of the catalog and the per-bin n(z) shape are
    independent inputs to the core.
    """
    z = np.asarray(z_grid, dtype=np.float64)
    if (z.ndim != 1 or z.size < 2 or not np.all(np.isfinite(z))
            or z[0] < 0 or np.any(np.diff(z) <= 0)):
        raise ValueError("z_grid must be finite, nonnegative and strictly increasing")
    for name, value in (("z0", z0), ("alpha", alpha), ("sigma_z0", sigma_z0)):
        if not np.isscalar(value) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a finite positive scalar")
    if (bin_edges is None) == (n_equal_bins is None):
        raise ValueError("Supply exactly one of bin_edges and n_equal_bins")
    parent = z**2 * np.exp(-((z/z0)**alpha))
    area = trapezoid(parent, z)
    if not np.isfinite(area) or area <= 0:
        raise ValueError("The supplied grid does not resolve the parent distribution")
    parent /= area
    sigma = sigma_z0 * (1 + z)

    def window(lo, hi):
        left = (lo - z)/sigma
        right = (hi - z)/sigma
        # For positive arguments, use the lower tail of the reflected
        # Gaussian to avoid subtracting two CDFs rounded to unity.
        return np.where(left > 0, ndtr(-left)-ndtr(-right), ndtr(right)-ndtr(left))

    if bin_edges is None:
        if (isinstance(n_equal_bins, (bool, np.bool_))
                or not isinstance(n_equal_bins, (int, np.integer))
                or n_equal_bins < 1):
            raise ValueError("n_equal_bins must be a positive integer")
        last = z[-1]
        selected = trapezoid(parent * window(0.0, last), z)
        edges = [0.0]
        for fraction in np.arange(1, n_equal_bins)/n_equal_bins:
            target = fraction * selected

            def residual(edge):
                return trapezoid(parent * window(0.0, edge), z) - target

            edges.append(brentq(residual, 0.0, last))
        edges.append(last)
        bin_edges = edges

    edges = np.asarray(bin_edges, dtype=np.float64)
    if (edges.ndim != 1 or edges.size < 2 or not np.all(np.isfinite(edges))
            or np.any(np.diff(edges) <= 0)):
        raise ValueError("bin_edges must contain finite strictly increasing edges")
    table = np.empty((z.size, edges.size), dtype=np.float64)
    table[:, 0] = z
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:]), start=1):
        values = np.maximum(parent * window(lo, hi), 0.0)
        area = trapezoid(values, z)
        if not np.isfinite(area) or area <= 0:
            raise ValueError(f"Photo-z bin {i-1} has no resolved density")
        values /= area
        if np.count_nonzero(values > 1e-8*values.max()) < 2:
            raise ValueError(f"Photo-z bin {i-1} needs a finer redshift grid")
        table[:, i] = values
    return table
