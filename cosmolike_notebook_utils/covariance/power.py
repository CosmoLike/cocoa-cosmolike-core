"""Prepare dense power tables once, before the covariance C calculations.

The four-halo trispectrum subtracts large, nearly equal terms, so a small
interpolation error in P(k,z) can be amplified. refine_power_tables inserts
extra log-k samples into the CAMB tables with a cubic spline of ln P, so
the C kernels keep their fast linear lookups, on a finer grid. Every
covariance component receives the same dense tables.
"""

import numpy as np
from scipy.interpolate import CubicSpline


def refine_power_tables(
    tables,  # CAMB arrays in the set_cosmology interchange format
    refinement=8,  # refinement multiplier of the power table
):
    """Insert log-k samples into all three power tables without moving z nodes.

    Arguments:
        tables     = CAMB arrays in the set_cosmology interchange format, with
                     at least log10k_2D, z_2D, lnP_linear, lnP_nonlinear and
                     lnP_linear_cb. log10k_2D[ik] = log10(k / (h/Mpc)) is
                     uniform; z_2D is dimensionless redshift; each flattened
                     lnP array holds ln(P(k,z) / (Mpc/h)^3) with redshift
                     varying fastest, followed by wavenumber: lnP[iz + nz*ik].
        refinement = positive integer number of intervals replacing each
                     original interval. Eight turns 1,500 k nodes into 11,993.
    Returns:
        A new dictionary with the dense log10k_2D grid and dense linear,
        nonlinear and cb lnP arrays, flattened in the same order. Other
        inputs are shared unchanged. A factor of one returns a shallow copy
        without inspecting the tables. The supplied dictionary and arrays
        are never modified.
    Raises:
        ValueError for a refinement that is not a positive integer, a
        log10k_2D that is not finite, increasing and uniform, or an lnP
        array without nz*nk finite values.

    Small interpolation errors in P can be amplified when the four-halo
    trispectrum subtracts large terms. At each fixed redshift, a natural
    cubic spline of ln(P) against log10(k) provides the inserted samples.
    Natural means that the spline's second derivative vanishes at each end.
    This preparation adds no new CAMB information or extrapolation range.
    It also leaves the table units above unchanged: the conversion from
    h/Mpc and (Mpc/h)^3 to the core length unit c/H0 happens in the core
    table readers when the tables are installed, never here.

    The C kernels still use their ordinary fast linear lookups. All
    covariance components receive the same dense tables, rather than
    preparing a separate interpolation inside the four-halo calculation.
    Original samples are assigned explicitly to retain their exact values
    when the global boost divides each interval again.
    """
    # --- 1. THE REFINEMENT FACTOR: A POSITIVE INTEGER ---

    # A bool passes isinstance(int), so it is rejected explicitly:
    # refinement=True silently meaning one would hide a user mistake.
    if (isinstance(refinement, (bool, np.bool_))
            or not isinstance(refinement, (int, np.integer))
            or 1 > refinement):
        raise ValueError("power refinement must be a positive integer")

    # dict(tables) copies the mapping only; the arrays inside stay shared.
    # Entries are replaced below, never written into, so the caller's
    # dictionary and arrays keep their values.
    result = dict(tables)
    if 1 == refinement:
        return result

    # --- 2. THE INPUT k GRID: FINITE, INCREASING AND UNIFORM ---

    log10k = np.asarray(tables["log10k_2D"], dtype=float)
    if (1 != log10k.ndim or 2 > log10k.size
            or not np.all(np.isfinite(log10k))):
        raise ValueError("log10k_2D needs at least two finite samples")

    # Equal steps in log10(k) let every interval split into the same number
    # of equal parts, so each original node is also a dense node.
    steps = np.diff(log10k)
    if 0 >= steps[0] or not np.allclose(
        steps,
        steps[0],
        rtol=1.e-10,
        atol=0.0,
    ):
        raise ValueError("log10k_2D must be increasing and uniform")
    nz = len(tables["z_2D"])
    nk = len(log10k)

    # --- 3. THE DENSE log10(k) GRID ---

    # Subdivide intervals, not the number of points: both endpoints count
    # only once. Copy the original anchors to avoid rounding them anew.
    # dense[::refinement] addresses every refinement-th entry, starting at
    # the first: exactly the positions of the original nodes.
    dense = np.linspace(
        log10k[0],
        log10k[-1],
        refinement*(nk-1)+1,
    )
    dense[::refinement] = log10k
    result["log10k_2D"] = dense

    # --- 4. ONE SPLINE ALONG k PER REDSHIFT, FOR EACH POWER TABLE ---

    # Each redshift row describes P(k) at one time. Splining along k only
    # leaves the original time sampling and the growth inputs unchanged.
    for name in (
        "lnP_linear",
        "lnP_nonlinear",
        "lnP_linear_cb",
    ):
        values = np.asarray(tables[name], dtype=float)
        if values.shape != (nz*nk,) or not np.all(np.isfinite(values)):
            raise ValueError(f"{name} must contain nz*nk finite log powers")

        # The flat array has redshift varying fastest. order="F" fills the
        # [nz,nk] table column by column, so values[iz,ik] = flat[iz+nz*ik]:
        # one row per redshift, one column per wavenumber.
        values = values.reshape((nz, nk), order="F")

        # axis=1 fits every redshift row against log10(k) in one call; the
        # result is [nz,len(dense)].
        spline = CubicSpline(
            x=log10k,
            y=values,
            axis=1,
            bc_type="natural",
        )
        refined = spline(dense)

        # Write the input back on the original-node columns so those values
        # stay exact instead of carrying the spline's evaluation rounding.
        refined[:, ::refinement] = values

        # ravel(order="F") flattens column by column: redshift fastest again,
        # the same layout as the input arrays.
        result[name] = refined.ravel(order="F")
    return result
