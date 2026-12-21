"""Synthetic DES Y3-like 4x2pt + N cluster analysis.

Combine galaxy clustering, cluster-galaxy and cluster-cluster correlations,
localized cluster lensing and counts by richness and redshift over 4143
square degrees. The joint prediction includes Gaussian, super-sample
and connected non-Gaussian covariance using the CosmoLike halo model.
All redshift samples and selection functions are generated analytically.
The model uses linear biases, massless neutrinos, zero IA and magnification,
with no environmental selection correction. The cNG term uses the biased
matter trispectrum and the count-spectrum cross covariance uses SSC only.
See _clusters.py for the input model, angular cuts and full data layout.
"""

import numpy as np

from _common import run_example
from _clusters import MATCHED_LENS, joint_forecast


def compute(threads=4):
    """Select four two-point functions and counts from a single joint model."""
    data = joint_forecast(threads)
    probe = data["probe"]
    lens = data["bins"][:, 0]

    # Retain cluster-galaxy, cluster-cluster and localized cluster-shear
    # correlations, plus counts. Galaxy clustering uses just the three
    # lens bins matched to the three cluster redshift intervals.
    selected = np.isin(probe, ["w_cg", "w_cc", "Y_cs", "N"])
    selected |= (probe == "w_gg") & np.isin(lens, MATCHED_LENS)

    # This selects observables. We still have all their angular scales,
    # and the mask records the scale cuts chosen for this example.
    for key in ("signal", "mask", "probe", "theta_arcmin", "bins"):
        data[key] = data[key][selected]
    for key in ("covariance", "gaussian", "ssc", "cng"):
        data[key] = data[key][np.ix_(selected, selected)]
    return data


if __name__ == "__main__":
    run_example(compute, __doc__)
