"""LSST Y1-like real-space 3x2pt with separate lens and source samples."""

import numpy as np
from cosmolike_core.analytic_nz import smail_tomographic_nz

from _common import run_example
from _optical import three_probes


def survey_inputs():
    """Generate both catalogs and set the five-bin example parameter point."""
    # The first column contains cell centers. Both distributions have
    # equal-width true-z cells and distinct photometric scatter.
    z = np.arange(0.0025, 3.5, 0.005)
    lens = smail_tomographic_nz(
        z, z0=0.26, alpha=0.94, sigma_z0=0.03, bin_edges=np.linspace(0.2, 1.2, 6),
    )
    sources = smail_tomographic_nz(
        z, z0=0.13, alpha=0.78, sigma_z0=0.05, n_equal_bins=5,
    )
    return dict(
        name="Synthetic LSST Y1", area=12300., sigma_e=0.26,
        lens=lens, sources=sources, lens_density=18., source_density=10.,
        bias=np.array([1.72716, 1.65168, 1.61423, 1.92886, 2.11633]),
        A1=np.array([0.606102, -1.51541]), zmax=3.5, lmax=65000, cov_radial=1,
        dz_lens=np.array([0.00457604, 0.000309875, 0.00855907, -0.00316269, -0.0146753]),
        dz_source=np.array([0.0414632, 0.00147332, 0.0237035, -0.0773436, -0.0000867127]),
        calibration=np.array([0.0191832, -0.0431752, -0.034961, -0.0158096, -0.0158096]),
    )


def compute(threads=4):
    """Build the 1,560 entries, then apply the LSST Y1 M1 angular cuts."""
    edges = np.geomspace(2.5, 900., 27)
    data, _ = three_probes(threads, survey_inputs(), theta_edges=edges)
    # Each pair has 26 angles, ordered from small to large. The M1
    # mask drops whole foreground source pairs as well as small angles.
    probe = data["probe"]
    lens, source = data["bins"].T
    angles = np.arange(len(probe)) % 26
    first = np.array([16, 15, 15, 14, 14])[lens]
    behind = source >= np.array([0, 1, 1, 2, 3])[lens]
    data["mask"] = (
        (probe == "xi_plus") | ((probe == "xi_minus") & (angles >= 5))
        | ((probe == "w") & (angles >= first))
        | ((probe == "gamma_t") & behind & (angles >= first))
    )
    return data


if __name__ == "__main__":
    run_example(compute, __doc__)
