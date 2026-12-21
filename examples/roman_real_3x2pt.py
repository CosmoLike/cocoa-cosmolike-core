"""Roman-like real-space 3x2pt with a covariance computed from the same sky.

The prediction contains xi-plus, xi-minus, tangential shear and angular
galaxy clustering. A fixed physical length translates into a different
minimum angle for every lens bin.
"""

import numpy as np

from _common import run_example
from _roman import forecast, lens_distances, measurements, roman_sample


def compute(threads=4):
    """Transform the spectra into 15 annuli from 2.5 to 250 arcmin."""
    nz = roman_sample(z0=0.181, alpha=0.740, scatter=0.059)

    # These three (lens, source) pairs place most sources in front of
    # their lenses. The Roman real-space layout omits them entirely.
    excluded = [(6, 0), (7, 0), (7, 1)]
    edges = np.geomspace(2.5, 250., 16)
    result, tables = forecast(
        threads, nz, "real", excluded, theta_edges_arcmin=edges,
    )
    data = measurements(result, nz, ["xi_plus", "xi_minus", "gamma_t", "w"])

    # Each prediction is an average over an annulus. For the mask alone,
    # represent the annulus by its area-weighted angle, integral(theta^2
    # dtheta) / integral(theta dtheta), in the small-angle approximation.
    centers = (2. / 3.) * np.diff(edges**3) / np.diff(edges**2)
    theta = np.tile(centers, len(result["rows"]))

    # Keep every shear-shear angle. For galaxy probes only, the first
    # index of the pair gives the lens bin. R = D_A * theta is a proper
    # separation in Mpc/h when theta is in radians.
    distance = lens_distances(nz, tables)
    galaxy = np.isin(data["probe"], ["gamma_t", "w"])
    lens = data["bins"][galaxy, 0]
    keep = np.ones(theta.size, dtype=bool)
    keep[galaxy] = distance[lens] * np.deg2rad(theta[galaxy] / 60.) > 1.5
    return dict(**data, mask=keep, theta_arcmin=theta, theta_edges_arcmin=edges,
                lens_distance_mpc_h=distance)


if __name__ == "__main__":
    run_example(compute, __doc__)
