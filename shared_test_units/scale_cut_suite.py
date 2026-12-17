"""Shared scalar and array scale-cut diagnostic checks."""

import numpy as np

# the probed grid: three wavenumbers (cutoffs, for the response
# functions) and four multipoles, two of them on the low-l branch
# (l <= 20); RTOL = the agreement required between the scalar and
# array overloads, which run the same batch engines (rounding only)
KK = np.array([
    0.05,
    0.2,
    1.0,
])       # wavenumbers in (Mpc/h)^-1
ELL = np.array([
    3.0,
    10.0,
    100.0,
    1000.0,
])  # two multipoles on the low-l branch (l <= 20), which must stay finite
RTOL = 1e-10


def test_dlnC_ss_dlnk(shear_state):
    """dlnC_ss/dlnk is finite, and its scalar and array overloads agree.

    Arguments:
      shear_state = the compiled interface at the fiducial (fixture).
    """
    ci = shear_state
    # array overload: EE, BB of shape (n_k, n_ell, n_source, n_source);
    # [1, 2, 0, 1] = k = 0.2, l = 100, source bins (0, 1), the entry the
    # scalar call below computes
    (EE, BB) = ci.dlnC_ss_dlnk_tomo_limber(k=KK, l=ELL)
    EE, BB = np.asarray(EE), np.asarray(BB)
    assert np.isfinite(EE).all() and np.isfinite(BB).all()
    (ee, bb) = ci.dlnC_ss_dlnk_tomo_limber(
        k=float(KK[1]),
        l=float(ELL[2]),
        ni=0,
        nj=1,
    )
    assert np.isclose(
        ee,
        EE[1, 2, 0, 1],
        rtol=RTOL,
    )
    assert np.isclose(
        bb,
        BB[1, 2, 0, 1],
        rtol=RTOL,
    )


def test_rf_C_ss(shear_state):
    """rf_C_ss is a finite fraction in [0, 1] that grows with the cutoff.

    Arguments:
      shear_state = the compiled interface at the fiducial (fixture).
    """
    ci = shear_state
    (EE, tmp) = ci.rf_C_ss_tomo_limber(k=KK, l=ELL)
    EE = np.asarray(EE)
    assert np.isfinite(EE).all()
    # a normalized cumulative fraction, monotone in the cutoff; the
    # slack (1e-6 below 0, 1% above 1) absorbs quadrature error
    assert (-1e-6 < EE).all() and (EE < 1.0 + 1e-2).all()
    # filled = the entries the array overload computes (bin pairs with
    # i <= j; the others stay 0); EE[-1] (largest cutoff) must not lie
    # below EE[0] (smallest cutoff) on them
    filled = 1e-12 < np.abs(EE[-1])
    assert (EE[-1][filled] >= EE[0][filled] - 1e-6).all()
    (ee, bb) = ci.rf_C_ss_tomo_limber(
        k=float(KK[1]),
        l=float(ELL[0]),
        ni=0,
        nj=1,
    )  # l = 3: a point on the low-l branch (l <= 20)
    assert np.isclose(
        ee,
        EE[1, 0, 0, 1],
        rtol=RTOL,
    )


def test_dlnxi_dlnk(shear_state):
    """dlnxi_pm/dlnk is finite, and its two overloads agree.

    Arguments:
      shear_state = the compiled interface at the fiducial (fixture).
    """
    ci = shear_state
    (XP, XM) = ci.dlnxi_dlnk_pm_tomo_limber(k=KK)
    XP, XM = np.asarray(XP), np.asarray(XM)
    assert np.isfinite(XP).all() and np.isfinite(XM).all()
    (xp, xm) = ci.dlnxi_dlnk_pm_tomo_limber(k=float(KK[1]))
    assert np.allclose(
        np.asarray(xp),
        XP[1],
        rtol=RTOL,
    )
    assert np.allclose(
        np.asarray(xm),
        XM[1],
        rtol=RTOL,
    )


def build_rf_xi_test(check_xm_bounds):
    """Bind the xi-minus response bound used by this survey."""
    def test_rf_xi(shear_state):
        """rf_xi (xi+ and xi-) is finite, within [0, 1], and its two overloads agree.

        Arguments:
          shear_state = the compiled interface at the fiducial (fixture).
        """
        ci = shear_state
        # XP, XM of shape (n_k, n_theta, n_source, n_source); [0, 5, 0, 1]
        # = k = 0.05, angular bin 5, source bins (0, 1)
        (XP, XM) = ci.rf_xi_tomo_limber(k=KK[:2])
        XP, XM = np.asarray(XP), np.asarray(XM)
        assert np.isfinite(XP).all() and np.isfinite(XM).all()
        assert (-1e-6 < XP).all() and (XP < 1.0 + 1e-2).all()
        if check_xm_bounds:
            assert (-1e-6 < XM).all() and (XM < 1.0 + 1e-2).all()
        (xp, xm) = ci.rf_xi_tomo_limber(
            k=float(KK[0]),
            nt=5,
            ni=0,
            nj=1,
        )
        assert np.isclose(
            xp,
            XP[0, 5, 0, 1],
            rtol=RTOL,
        )
        assert np.isclose(
            xm,
            XM[0, 5, 0, 1],
            rtol=RTOL,
        )


    return test_rf_xi
