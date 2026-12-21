"""Roman-like Fourier 3x2pt with a covariance computed from the same sky.

Follow a shear, galaxy-shear or galaxy-clustering spectrum from a smooth
redshift distribution to the bandpowers that survive a multipole cut.
"""

import numpy as np

from _common import run_example
from _roman import forecast, measurements, roman_sample


def compute(threads=4):
    """Compute EE, galaxy-E and galaxy-galaxy spectra in 15 bands."""
    nz = roman_sample(z0=0.144, alpha=0.682, scatter=0.02)

    # A foreground source has little lensing signal from a distant lens.
    # Omit these nine (lens, source) pairs as in the Roman Fourier project.
    excluded = [(4, 0), (5, 0), (6, 0), (6, 1), (6, 2),
                (7, 0), (7, 1), (7, 2), (7, 3)]

    # Rounding the shared edges once avoids gaps and double counting.
    # For example, the last band includes ell=4000. Each integer multipole
    # contributes with weight 2*ell+1, its number of independent modes.
    edges = np.rint(np.geomspace(30, 4001, 16)).astype(np.int32)
    result, _ = forecast(
        threads, nz, "fourier", excluded,
        band_first=edges[:-1], band_last=edges[1:] - 1,
    )

    # One EE spectrum supplies both real-space shear correlations, so
    # the second label (the xi-minus slot) has no rows in Fourier space.
    data = measurements(result, nz, ["EE", "", "gE", "gg"])
    ell = np.tile(result["coordinate"], len(result["rows"]))

    # The geometric center labels the band for this scale cut. Keep all
    # shear bandpowers and discard small-scale galaxy modes above ell=2000.
    keep = (data["probe"] == "EE") | (ell < 2000)
    return dict(**data, mask=keep, ell=ell, band_edges=edges)


if __name__ == "__main__":
    run_example(compute, __doc__)
