"""Direct nonlinear density projections for Gaussian covariance checks.

The oracle integrates the geometric-mean unequal-time model without an
SVD or FFTLog. The compiled core supplies P_delta(k, a), so the reference
uses the same physical power input as the covariance calculation.
"""

import ctypes

import numpy as np
from scipy.special import spherical_jn


def direct_nonlinear_gg(
    snapshot,  # spectrum snapshot with radial geometry and field windows
    library,  # initialized compiled interface opened with ctypes
    multipoles,  # requested integer ell values, shape [nell]
    nk,  # number of logarithmic wavenumber samples
    nlens,  # number of leading lens fields in the snapshot
    kmin=0.001,  # first wavenumber in H0/c
    kmax=3000.0,  # last wavenumber in H0/c
):
    """Integrate every lens pair over distance and logarithmic wavenumber.

    Arguments:
        snapshot: covariance_spectra result with geometry [4, nradial]
            and windows [3, nfield, nradial]. Distances are in c/H0;
            row 3 of geometry holds the radial integration weights.
        library: ctypes handle of the initialized compiled interface.
        multipoles: integer angular multipoles, shape [nell].
        nk: logarithmic k-grid point count.
        nlens: number of leading lens fields in the snapshot.
        kmin, kmax: first and last k in H0/c units.

    Returns:
        Nonlinear density C_ell, shape [nell, nlens, nlens], including
        signed linear galaxy windows, in the native spectrum units.
    Side effects:
        Reads the initialized core power table; does not change core state.
    """
    geometry = snapshot["geometry"]
    lens_windows = snapshot["windows"][0, :nlens]
    active = np.any(lens_windows != 0.0, axis=0)
    scale_factor = geometry[0, active]
    distance = geometry[1, active]
    radial_weight = geometry[3, active]
    lens_windows = lens_windows[:, active]

    wave = np.geomspace(
        start=kmin,
        stop=kmax,
        num=nk,
    )
    power = np.empty((len(scale_factor), nk))
    pointer = ctypes.POINTER(ctypes.c_double)
    library.Pdelta_at_a.argtypes = [
        ctypes.c_double,
        pointer,
        ctypes.c_int,
        pointer,
    ]
    library.Pdelta_at_a.restype = None
    for row, value in enumerate(scale_factor):
        library.Pdelta_at_a(
            float(value),
            wave.ctypes.data_as(pointer),
            nk,
            power[row].ctypes.data_as(pointer),
        )

    # Each transfer integrates W_i(chi) sqrt(P_delta(k,chi)) j_l(k chi).
    # Forming its outer product keeps all cross-bin terms and their signs.
    weighted_windows = (lens_windows*radial_weight).T
    k_weight = (2.0/np.pi)*np.log(wave[1]/wave[0])*wave**3
    k_weight[[0, -1]] *= 0.5
    result = np.empty((
        len(multipoles),
        nlens,
        nlens,
    ))
    for index, ell in enumerate(multipoles):
        bessel = spherical_jn(int(ell), wave[:, None]*distance[None, :])
        transfer = (bessel*np.sqrt(power.T)) @ weighted_windows
        result[index] = transfer.T @ (k_weight[:, None]*transfer)
    return result


def gg_relative_error(
    left,  # first [nell, nlens, nlens] spectrum array
    right,  # second [nell, nlens, nlens] spectrum array
    diagonal,  # positive reference auto spectra, shape [nell, nlens]
):
    """Return the largest pair error in units of sqrt(C_ii C_jj).

    Arguments:
        left, right: matching [nell, nlens, nlens] spectra.
        diagonal: positive [nell, nlens] reference auto spectra.

    Returns:
        One dimensionless maximum over all multipoles and lens pairs.
    """
    scale = np.sqrt(diagonal[:, :, None]*diagonal[:, None, :])
    return float(np.max(np.abs(left-right)/scale))
