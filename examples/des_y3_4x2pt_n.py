"""Synthetic DES Y6-like 4x2pt + N cluster analysis.

Combine galaxy clustering of three matched lens bins, cluster-galaxy and
cluster-cluster correlations, localized cluster lensing and richness counts.
The mean uses the native des_cluster likelihood physics and accuracy, with
analytic redshift distributions. An independent halo covariance calculation
provides Gaussian, super-sample and connected non-Gaussian contributions in
the same observable layout, using its supported massless-neutrino model
with abundance-weighted cluster kernels, zero magnification and no
scale-dependent selection correction. See _clusters.py for the model limits.
"""

from _common import run_example
from _clusters import joint_forecast


def compute(threads=4):
    """Calculate CL+GC with the four two-point functions and counts."""
    return joint_forecast(threads, n_probes=4)


if __name__ == "__main__":
    run_example(compute, __doc__)
