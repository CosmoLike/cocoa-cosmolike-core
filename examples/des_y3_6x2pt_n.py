"""Synthetic DES Y3-like 6x2pt + N cluster analysis.

Add cosmic shear and galaxy-galaxy lensing to the 4x2pt + N combination.
Generate all catalog distributions and the complete joint mean and
Gaussian, super-sample and connected non-Gaussian covariance in memory.
The model uses linear biases, massless neutrinos, zero IA and magnification,
with no environmental selection correction. The cNG term uses the biased
matter trispectrum and the count-spectrum cross covariance uses SSC only.
See _clusters.py for the shared physics, scale cuts and data layout.
"""

from _common import run_example
from _clusters import joint_forecast


def compute(threads=4):
    """Keep the full measurement, including count-shear correlations."""
    # All probes share the same density fluctuations. Building one joint
    # covariance preserves their cross terms when we add the optical data.
    return joint_forecast(threads)


if __name__ == "__main__":
    run_example(compute, __doc__)
