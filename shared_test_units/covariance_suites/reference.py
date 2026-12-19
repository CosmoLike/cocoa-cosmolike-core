"""Independent calculations for checking the compiled covariance components.

These tests use the same physical inputs as the survey. Separate quadrature
and algebra isolate the effect of the numerical method in each component."""

from itertools import combinations, permutations
import math

import numpy as np
from scipy.special import eval_jacobi, eval_legendre


# Independent Gaussian covariance algebra for supplied angular spectra.
#
# This module never imports a compiled project interface. It implements the
# Gaussian four-point identity of Krause & Eifler (2017), arXiv:1601.05779,
# Appendix A: for Gaussian fields the Wick pairings give
#
#     Cov(C_AB, C_CD) = [S_AC S_BD + S_AD S_BC]/((2 ell+1) fsky)
#
# at each multipole, with S = C + N, where white noise N enters only the
# auto spectra. gaussian_cov.c computes the same quantity. Signal spectra
# and projection operators are supplied inputs: these checks do not
# certify a cosmological spectrum or an angular kernel.
#
# Noise powers use densities per steradian and ellipticity variance per
# component. Array positions on the last axis are consecutive integer
# multipoles. NumPy's widest float is used where available; on Apple arm64
# it is still float64. Separate mpmath tests check extreme noise domination.


def harmonic_covariance(
    signal,  # symmetric [nfield, nfield, nell] angular signal spectra
    noise,  # [nfield] nonnegative white-noise powers for independent fields
    pairs,  # [npair, 2] integer field IDs, including cross-bin pairs
    ell_min,  # nonnegative first integer multipole
    fsky,  # survey area / (4 pi)
    include_nn,  # whether to retain the product of two noise powers
):
    """Compute the covariance of every supplied pair against every other pair.

    Arguments:
        signal     = symmetric [nfield, nfield, nell] angular signal spectra.
        noise      = [nfield] nonnegative white-noise powers for independent
                     fields.
        pairs      = [npair, 2] integer field IDs, including cross-bin pairs.
        ell_min    = nonnegative first integer multipole.
        fsky       = survey area / (4 pi), strictly positive and at most one.
        include_nn = whether to retain the product of two noise powers.

    Returns:
        float64 [npair, npair, nell] harmonic covariance. Each final-axis
        entry is one ell, not a band average. No input is modified.

    Raises:
        ValueError for a signal or pairs array of the wrong shape, fsky
        outside (0, 1], a negative ell_min, an empty ell grid, a pair index
        outside the field matrix, nonfinite input or a negative noise power.
    """
    signal = np.asarray(signal, dtype=np.longdouble)
    noise = np.asarray(noise, dtype=np.longdouble)
    pairs = np.asarray(pairs, dtype=int)
    nfield = noise.size
    if 3 != signal.ndim or signal.shape[:2] != (nfield, nfield):
        raise ValueError("signal must have shape [len(noise), len(noise), nell]")
    if (not np.isfinite(fsky) or not 0.0 < fsky <= 1.0
            or isinstance(ell_min, (bool, np.bool_))
            or not isinstance(ell_min, (int, np.integer))
            or 0 > ell_min or 1 > signal.shape[2]):
        raise ValueError("require 0 < fsky <= 1 and a nonempty integer ell grid")
    if 2 != pairs.ndim or 2 != pairs.shape[1]:
        raise ValueError("pairs must have shape [npair, 2]")
    if np.any(0 > pairs) or np.any(pairs >= nfield):
        raise ValueError("pairs contain an index outside the supplied field matrix")
    if not np.all(np.isfinite(signal)) or not np.all(np.isfinite(noise)):
        raise ValueError("signal and noise must be finite")
    if np.any(0.0 > noise):
        raise ValueError("independent-field noise powers must be nonnegative")

    # Broadcasting adds the same diagonal noise matrix at every ell.
    # Its two field axes stay separate from the final multipole axis.
    noise_matrix = np.diag(noise)
    total = signal + noise_matrix[:, :, np.newaxis]
    ell = np.arange(signal.shape[2], dtype=np.longdouble) + ell_min
    modes = (2*ell + 1)*fsky
    result = np.empty((
        len(pairs),
        len(pairs),
        len(ell),
    ), dtype=float)

    # Wick pairings (ac)(bd) + (ad)(bc) of the total spectra, over the
    # (2 ell+1) fsky modes of each multipole.
    for left, (field_a, field_b) in enumerate(pairs):
        for right, (field_c, field_d) in enumerate(pairs):
            moment = total[field_a, field_c]*total[field_b, field_d]
            moment += total[field_a, field_d]*total[field_b, field_c]
            if not include_nn:
                noise_direct = (noise_matrix[field_a, field_c]
                                *noise_matrix[field_b, field_d])
                noise_exchanged = (noise_matrix[field_a, field_d]
                                   *noise_matrix[field_b, field_c])
                noise_moment = noise_direct + noise_exchanged
                moment -= noise_moment
            result[left, right] = moment/modes
    return result


def project_block(
    kernel_left,  # [nleft, nell] normalized projection weights
    kernel_right,  # [nright, nell] normalized projection weights
    harmonic,  # [nell] harmonic covariance at the same integer nodes
):
    """Project one diagonal harmonic covariance with two supplied operators.

    Arguments:
        kernel_left  = [nleft, nell] normalized projection weights.
        kernel_right = [nright, nell] normalized projection weights.
        harmonic     = [nell] harmonic covariance at the same integer nodes.

    Returns:
        float64 [nleft, nright] projected covariance, without modifying inputs.
        The contraction uses NumPy's independent reduction, with extra
        precision only on platforms where longdouble is wider than float64.
    """
    left = np.asarray(kernel_left, dtype=np.longdouble)
    right = np.asarray(kernel_right, dtype=np.longdouble)
    power = np.asarray(harmonic, dtype=np.longdouble)
    # i and j label observable rows; l labels the shared multipole axis.
    result = np.einsum(
        "il,l,jl->ij",
        left,
        power,
        right,
        optimize=False,
    )
    return np.asarray(result, dtype=float)


def spherical_annulus_kernel(
    edges_rad,  # strictly increasing 1D angular edges in [0, pi]
    ell_max,  # highest integer multipole
):
    """Integrate scalar Legendre kernels over spherical angular bins.

    Arguments:
        edges_rad = strictly increasing 1D angular edges in [0, pi].
        ell_max   = highest integer multipole, at least one.

    Returns:
        float64 [len(edges_rad)-1, ell_max+1], including the monopole.
        Each row is the solid-angle average of (2 ell+1) P_ell/(4 pi).

    The three-term polynomial recurrence and its exact antiderivative
    avoid copying the C data-vector kernels or using a flat-sky Bessel
    approximation. Including the monopole here permits an analytic
    completeness check; a data-vector operator may explicitly remove it.
    Each entry divides a difference of the antiderivative at the two edges
    by the cosine width; both differences cancel in a narrow bin, so this
    form suits broad bins.

    Raises:
        ValueError for edges that are not strictly increasing, 1D and
        inside [0, pi], or for ell_max < 1.
    """
    edges = np.asarray(edges_rad, dtype=np.longdouble)
    if (1 != edges.ndim or 2 > len(edges)
            or not np.all(np.isfinite(edges))
            or np.any(0 >= np.diff(edges))):
        raise ValueError("edges_rad must be a strictly increasing 1D array")
    if 0 > edges[0] or edges[-1] > np.pi or 1 > ell_max:
        raise ValueError("require 0 <= angular edges <= pi and ell_max >= 1")
    cosine = np.cos(edges)
    polynomials = np.empty((ell_max+2, len(edges)), dtype=np.longdouble)
    polynomials[0] = 1
    polynomials[1] = cosine
    for ell in range(1, ell_max+1):
        polynomials[ell+1] = ((2*ell+1)*cosine*polynomials[ell]
                              - ell*polynomials[ell-1])/(ell+1)

    delta_cosine = cosine[:-1] - cosine[1:]
    kernels = np.empty((len(edges)-1, ell_max+1), dtype=np.longdouble)
    kernels[:, 0] = 1/(4*np.longdouble(np.pi))
    for ell in range(1, ell_max+1):
        primitive = polynomials[ell+1] - polynomials[ell-1]
        kernels[:, ell] = (primitive[:-1] - primitive[1:])/(4*np.pi*delta_cosine)
    return np.asarray(kernels, dtype=float)


# Independent angular operators for unit-normalized observed fields.
#
# An angular operator maps an angular power spectrum to a correlation
# function averaged over one angular bin: xi(bin) = sum_ell K_ell C_ell.
# For unit-normalized observed fields, K_ell is the small Wigner rotation
# matrix d^ell_{m m'}(theta) times (2 ell+1)/(4 pi), averaged over the bin:
# d^ell_22 for xi+, d^ell_2,-2 for xi-, d^ell_20 for gamma_t and
# d^ell_00 = P_ell for w. gaussian_cov.c builds the same kernels with its
# own Jacobi recurrence.
#
# SciPy evaluates the Jacobi polynomials at independently generated Gaussian
# nodes. The C recurrence is not imported. Low-degree factorial Wigner sums
# provide a separate check of the spin convention and the Jacobi identities.


def angular_operator(
    edges,  # [nbin+1] increasing bin edges in radians
    multipoles,  # [nell] integer degrees ell
    nquad,  # Gauss-Legendre nodes per bin
):
    """Area-average w, gamma_t and xi+/xi- kernels; rows are +, -, gt, w.

    Arguments:
        edges      = [nbin+1] increasing bin edges in radians.
        multipoles = [nell] integer degrees ell.
        nquad      = Gauss-Legendre nodes per bin.
    Returns: float64 [4, nbin, nell], including (2 ell+1)/(4 pi). Rows are
        xi+ (d^ell_22), xi- (d^ell_2,-2), gamma_t (d^ell_20) and w (P_ell);
        the spin-2 rows are zero for ell < 2.
    Each bin average uses sin(theta) dtheta / [cos(theta_low)-cos(theta_high)].
    It is numerical quadrature, not an exact endpoint formula: refine
    nquad for wide bins and high ell.
    """
    nodes, weights = np.polynomial.legendre.leggauss(nquad)
    result = np.zeros((
        4,
        len(edges)-1,
        len(multipoles),
    ))
    # zip pairs each lower edge with the next one; enumerate adds the bin
    # index as row.
    for row, (lower, upper) in enumerate(zip(edges[:-1], edges[1:])):
        theta = (lower+upper)/2+(upper-lower)*nodes/2
        # cos(lower)-cos(upper) as a product of sines, without cancellation
        # in a narrow bin.
        width = 2*np.sin((lower+upper)/2)*np.sin((upper-lower)/2)
        measure = weights*(upper-lower)/2*np.sin(theta)/width
        cosine = np.cos(theta)
        sine_half = np.sin(theta/2)
        cosine_half = np.cos(theta/2)
        for index, ell in enumerate(multipoles):
            normalization = (2*ell+1)/(4*np.pi)
            result[3, row, index] = normalization*np.dot(
                measure,
                eval_legendre(ell, cosine),
            )
            if 2 > ell:
                continue
            # Small Wigner d^ell_22, d^ell_2,-2 and d^ell_20 in Jacobi form,
            # with half-angle powers and polynomials P^(a,b)_{ell-2}.
            plus = cosine_half**4*eval_jacobi(
                ell-2,
                0,
                4,
                cosine,
            )
            minus = sine_half**4*eval_jacobi(
                ell-2,
                4,
                0,
                cosine,
            )
            tangential = sine_half**2*cosine_half**2
            tangential *= np.sqrt((ell+2)*(ell+1)/(ell*(ell-1)))
            tangential *= eval_jacobi(
                ell-2,
                2,
                2,
                cosine,
            )
            result[0, row, index] = normalization*np.dot(measure, plus)
            result[1, row, index] = normalization*np.dot(measure, minus)
            result[2, row, index] = normalization*np.dot(measure, tangential)
    return result


def wigner_factorial(
    ell,  # angular multipole
    first,  # first Wigner spin index
    second,  # second Wigner spin index
    theta,  # angular separation in radians
):
    """Return the small Wigner d^ell_{first,second}(theta) from its factorial sum.

    Factorials are exact Python integers; every other operation is mpmath,
    at the working precision set by the caller (60 digits in
    high_precision_bin). The even index differences used here remove
    the sign ambiguity between the two common rotation conventions.
    The alternating terms grow quickly with ell and cancel, so this
    explicit sum serves low-degree checks only.

    Arguments: ell = integer degree; first, second = integer orders, each
        of magnitude at most ell; theta = angle in radians.
    Returns: mpmath real number.
    """
    import mpmath as mp

    factorial = math.factorial
    normalization = mp.sqrt(
        factorial(ell+first)*factorial(ell-first)
        *factorial(ell+second)*factorial(ell-second),
    )
    cosine = mp.cos(theta/2)
    sine = mp.sin(theta/2)
    total = mp.mpf(0)
    for index in range(max(0, second-first), min(ell+second, ell-first)+1):
        denominator = (factorial(ell+second-index)*factorial(index)
                       *factorial(first-second+index)*factorial(ell-first-index))
        term = (-1)**(first-second+index)*normalization/denominator
        term *= cosine**(2*ell+second-first-2*index)
        term *= sine**(first-second+2*index)
        total += term
    return total


def high_precision_bin(
    lower,  # lower angular-bin edge
    upper,  # upper angular-bin edge
    ell,  # angular multipole
    first,  # first Wigner spin index
    second,  # second Wigner spin index
):
    """Integrate the factorial rotation matrix at 60 digits for one bin.

    Arguments: lower, upper = bin edges in radians; ell, first, second as
        in wigner_factorial.
    Returns: float, (2 ell+1)/(4 pi) times the average of
        d^ell_{first,second} with weight sin(theta) dtheta /
        [cos(lower)-cos(upper)]: one angular_operator entry, computed
        without SciPy or the C recurrence.
    """
    import mpmath as mp

    with mp.workdps(60):
        lower = mp.mpf(float(lower))
        upper = mp.mpf(float(upper))
        width = 2*mp.sin((upper+lower)/2)*mp.sin((upper-lower)/2)

        def integrand(theta):
            """Integrate the spin-weighted Wigner factor at this angle."""
            return mp.sin(theta)*wigner_factorial(
                ell=ell,
                first=first,
                second=second,
                theta=theta,
            )

        integral = mp.quad(integrand, [lower, upper])
        return float((2*ell+1)*integral/(4*mp.pi*width))


# Direct spherical-cap geometry, independent of the harmonic mask expansion.
#
# gaussian_cov.c computes the ordered pair area of the survey footprint in each
# angular bin from the raw mask power spectrum C_L, normalized so that
# C_0=area^2/(4*pi), and the bin-averaged Legendre operator. This module
# computes the same area for a spherical-cap footprint from spherical
# geometry alone, with no mask harmonics, in 60-digit mpmath arithmetic.
# The ordered pair area is in sr^2: multiplied by two number densities per
# steradian, it gives the expected number of unclustered pairs.


def cap_pair_area(
    area_sr,  # cap solid angle in steradians, 0 < area_sr < 2*pi
    lower,  # lower angular-bin edge
    upper,  # upper angular-bin edge
):
    """Return the ordered pair area of a spherical cap in one separation bin.

    Two copies of the cap, of angular radius R, have centers theta apart.
    Their overlap is two spherical sectors minus two spherical triangles.
    Take the right spherical triangle formed by one center, the midpoint
    between the centers and one crossing point of the two cap edges.
    Napier's rules give sin(C/2)=sin(theta/2)/sin(R), with C/2 the angle
    at the crossing point, and cos(A)=cot(R)*tan(theta/2), with A the
    angle at the center. Girard's triangle area then gives
    overlap=2*pi-2*C-4*cos(R)*A. The code evaluates
    overlap=area-2*C+4*cos(R)*(pi/2-A), with C/2 and pi/2-A as arcsines
    that vanish at theta=0, so it starts from the cap area without
    cancellation. Around one point, the partners at separation theta fill
    a ring of measure 2*pi*sin(theta) dtheta, and integrating the
    ring-averaged pair indicator over the cap gives overlap(theta). The
    ordered pair area is therefore the bin integral of
    2*pi*sin(theta)*overlap(theta). gaussian_cov.c evaluates the same bin
    integral in harmonic form, with overlap(theta) replaced by
    sum_L (2L+1) C_L P_L(cos(theta)).

    Arguments:
        area_sr      = cap solid angle in steradians, 0 < area_sr < 2*pi.
        lower, upper = bin edges in radians, 0 <= lower < upper < 2*R.
    Returns:
        float, the ordered pair area in sr^2, from a 60-digit quadrature.
    Raises:
        ValueError for a cap of a hemisphere or more, or a bin not wholly
        inside 0 <= theta < 2*R. The formula here does not extrapolate
        beyond the supported case.
    """
    import mpmath as mp

    with mp.workdps(60):
        area = mp.mpf(float(area_sr))
        lower = mp.mpf(float(lower))
        upper = mp.mpf(float(upper))
        if not 0 < area < 2*mp.pi:
            raise ValueError("direct cap reference requires 0 < area < 2*pi")
        cosine_radius = 1-area/(2*mp.pi)
        radius = mp.acos(cosine_radius)
        sine_radius = mp.sin(radius)
        if not 0 <= lower < upper < 2*radius:
            raise ValueError("require 0 <= theta_low < theta_high < 2*cap_radius")

        def integrand(theta):
            """Return 2*pi*sin(theta) times the cap overlap at separation theta."""
            first_angle = mp.asin(mp.sin(theta/2)/sine_radius)
            second_angle = mp.asin(cosine_radius*mp.tan(theta/2)/sine_radius)
            overlap = area-4*first_angle+4*cosine_radius*second_angle
            return 2*mp.pi*mp.sin(theta)*overlap

        return float(mp.quad(integrand, [lower, upper]))


# Independent mask and SSC response algebra, using NumPy and supplied inputs.
#
# Super-sample covariance (SSC) comes from density modes longer than the
# survey: the survey-averaged background delta_b(chi) shifts every measured
# spectrum together. The functions check the SSC steps of nongaussian_cov.c and the
# projection that reuses gaussian_project_cov:
#
#     cap_mask            raw mask spectrum C_L of a spherical cap
#     mask_variance       shell weight s_b(chi), the sigma2 arguments below
#     shell_response      response Phi_i(chi) of each spectrum row to delta_b
#     project_limber      Cov_ij = int dchi s_b Phi_i Phi_j
#     project_correlated  the same with a general inter-shell covariance
#
# No compiled project interface is imported. The long-mode Limber covariance
# is Takada & Hu (2013), arXiv:1302.6994, Eq. 54. A supplied general radial
# kernel permits correlations between shells; constructing that kernel with
# non-Limber density/tidal responses remains a separate physics calculation.


def cap_mask(
    area_sr,  # unmasked survey solid angle in steradians
    ell_max,  # maximum multipole for the covariance
):
    """Return raw spherical-cap C_L, with C_0=area_sr^2/(4*pi).

    Arguments: area_sr in (0,4*pi], ell_max >= 0; other values raise
        ValueError.
    Returns: float64 [ell_max+1]; no C_0 or mask-variance normalization.
    The raw spectrum is C_L = sum_M |w_LM|^2/(2L+1) of the 0/1 footprint.
    All M!=0 vanish when the cap is centered on the polar axis, and
    w_L0 = 2*pi*sqrt((2L+1)/(4*pi))*J_L, with J_L the integral of P_L over
    cos(theta) from cos(R) to 1. The Legendre recurrence gives J_L in
    closed form, so C_L = pi*J_L^2.
    """
    if not 0 < area_sr <= 4*np.pi or 0 > ell_max:
        raise ValueError("require a positive sky area <= 4*pi and ell_max >= 0")
    edge = 1-area_sr/(2*np.pi)
    polynomial = np.empty(ell_max+2)
    polynomial[0] = 1.0
    polynomial[1] = edge
    for ell in range(1, ell_max+1):
        polynomial[ell+1] = ((2*ell+1)*edge*polynomial[ell]
                             -ell*polynomial[ell-1])/(ell+1)
    integral = np.empty(ell_max+1)
    integral[0] = area_sr/(2*np.pi)
    for ell in range(1, ell_max+1):
        integral[ell] = (polynomial[ell-1]-polynomial[ell+1])/(2*ell+1)
    return np.pi*integral**2


def mask_variance(
    mask_cl,  # angular power spectrum of the survey mask
    area_sr,  # unmasked survey solid angle in steradians
    distance,  # comoving distances of the radial nodes
    power,  # matter power sampled at the mask multipoles
):
    """Return the Limber background strength in units of length.

    The shell weight s_b = sum_L (2L+1) C_L P((L+1/2)/f_K)/(area_sr*f_K)^2
    is the coefficient of the Dirac delta in the long-mode Limber
    covariance <delta_b(chi) delta_b(chi')> = s_b(chi) delta_D(chi-chi').
    The delta carries inverse length, so s_b is not the dimensionless
    variance of a finite shell.

    Arguments: raw mask_cl [nmask] with C_0=area_sr^2/(4*pi), area_sr in
        steradians, distance [nnode] = f_K, and power [nnode,nmask] in
        length^3, at k=(L+1/2)/distance.
    Returns: [nnode] s_b, without a radial quadrature weight.
    """
    ell = np.arange(len(mask_cl))
    weights = (2*ell+1)*mask_cl/area_sr**2
    # einsum "pl,l->p": for every radial node p, sum
    # power[p,l]*weights[l] over the multipole index l
    return np.einsum(
        "pl,l->p",
        power,
        weights,
    )/distance**2


def shell_response(
    distance,  # comoving distances of the radial nodes
    signal,  # angular signal spectra
    pair_window,  # radial window of the paired observables
    mean_window,  # radial window of the mean observable
    response_power,  # response of the matter power to the background mode
):
    """Differentiate the projected, survey-mean-normalized spectrum.

    Phi_AB(chi) is defined by delta C_AB = int dchi Phi_AB delta_b(chi):

        Phi_AB = W_A W_B (dP/d delta_b)/f_K^2 - (U_A+U_B) C_AB.

    The first term is the change of the projected matter clustering. The
    second comes from the estimator's division by its catalog means, with
    delta nbar_A/nbar_A = int dchi U_A delta_b; U_A=0 for a field without
    a mean normalization.

    Arguments: distance [nnode] = f_K; signal [nrow] = C_AB of each row;
        pair_window W_A*W_B, mean_window U_A+U_B, and response_power
        dP/d(delta_b), each [nrow,nnode]. Units respectively length, 1,
        length^-2, length^-1, length^3.
    Returns: Phi [nrow,nnode], in inverse length, without radial weights.
    """
    local = pair_window*response_power/distance**2
    return local-mean_window*signal[:, None]


def project_limber(
    response,  # matter or projected response to the background mode
    radial_weights,  # weights of the radial integration nodes
    sigma2,  # variance of the background mode
):
    """Integrate Phi_i Phi_j dchi s_b, the long-mode Limber SSC covariance.

    Arguments: response [nrow,nnode] in inverse length, radial_weights
        (dchi) and sigma2 (s_b) [nnode], both in length.
    Returns: dimensionless covariance [nrow,nrow]. Signed Phi is allowed.
    The contraction is NumPy's einsum, written independently of the C
    projection loop.
    """
    # einsum "ip,p,p,jp->ij": C[i,j] = sum over radial node p of
    # response[i,p]*radial_weights[p]*sigma2[p]*response[j,p]
    return np.einsum(
        "ip,p,p,jp->ij",
        response,
        radial_weights,
        sigma2,
        response,
        optimize=False,
    )


def project_correlated(
    response,  # matter or projected response to the background mode
    radial_weights,  # weights of the radial integration nodes
    background,  # covariance of the background modes across radial shells
):
    """Project a general dimensionless inter-shell covariance K(chi,chi').

    The result is sum_pq Phi_ip dchi_p K_pq dchi_q Phi_jq, with
    K_pq = <delta_b(chi_p) delta_b(chi_q)>.

    Arguments: response [nrow,nnode], radial_weights [nnode], background
        [nnode,nnode]. K includes no radial quadrature weights.
    Returns: covariance [nrow,nrow], using two radial integrals.
    For Limber K_pp = s_b(p)/dchi_p, the discrete form of
    s_b delta_D(chi-chi'), which removes one integration and gives
    project_limber.
    """
    weighted = response*radial_weights
    return weighted @ background @ weighted.T


# Independent NumPy Limber integration of supplied radial windows.
#
# spectra_cov.c computes the Limber cross spectra of all lens and source
# fields on one common radial rule,
#
#     C_AB(ell) = int dchi W_A W_B P((ell+1/2)/f_K, a)/f_K^2,
#
# with the spin, magnification and RSD factors applied to the windows.
# This module never imports a project interface. The saved CAMB tables are
# the shared physical inputs; the power interpolation and field-matrix
# contraction below are independent of the C covariance implementation.
# The windows and quadrature nodes are supplied explicitly, so agreement
# tests their use, not the core's redshift-distribution or IA physics.


def lensing_efficiency(
    distance,  # foreground distance in an arbitrary length unit
    source_distance,  # [nnode] distances in the same unit, all >= distance
    source_density,  # normalized n(z) at these quadrature nodes
    redshift_weights,  # positive dz integration weights
):
    """Directly sum the lensing geometry against supplied source samples.

    g(chi) = sum over nodes of dz n(z) (1 - chi/chi'), the flat-space
    lensing efficiency, without the 1.5 Omega_m f_K/a prefactor of the
    lensing window. spectra_cov.c accumulates g = A - chi*B from two
    cumulative integrals; this direct sum does not use that decomposition.

    Arguments:
        distance         = foreground distance in an arbitrary length unit.
        source_distance  = [nnode] distances in the same unit, all >=
                           distance.
        source_density   = normalized n(z) at these quadrature nodes.
        redshift_weights = positive dz integration weights.
    Returns: dimensionless g.
    """
    return np.sum(redshift_weights*source_density*(1-distance/source_distance))


def power_at_nodes(
    archive,  # saved matter power and geometry arrays
    ell,  # [nell] multipoles
    geometry,  # [4,nnode], rows a, chi, f_K, dchi in c/H0 units
    linear,  # True selects the linear total-matter table
):
    """Interpolate the supplied CAMB table at each Limber wavenumber.

    The Limber wavenumber is k=(ell+1/2)/f_K. ln P is interpolated
    bilinearly in (z, log10 k); outside the table the edge rectangle
    extrapolates linearly in both variables.

    Arguments:
        archive  = mapping of the CAMB input arrays archived by survey_and_cli.create_inputs:
                   log10k_2D (k in h/Mpc), z_2D, and lnP_linear, lnP_nonlinear
                   (ln P with P in (Mpc/h)^3).
        ell      = [nell] multipoles.
        geometry = [4,nnode], rows a, chi, f_K, dchi in c/H0 units.
        linear   = True selects the linear total-matter table, False the
                   nonlinear one.
    Returns:
        [nell,nnode] P in (c/H0)^3; edge brackets give power-law k tails.
    """
    log10k = archive["log10k_2D"]
    redshift = archive["z_2D"]
    key = "lnP_nonlinear"
    if linear:
        key = "lnP_linear"
    # The saved input is flattened in Fortran order: consecutive z samples
    # at one k. Reshape before selecting the interpolation rectangles.
    logpower = archive[key].reshape((len(redshift), len(log10k)), order="F")
    distance_unit = 2997.92458  # c/H0 in Mpc/h
    query_z = 1.0/geometry[0]-1.0
    query_k = np.log10((ell[:, None]+0.5)/geometry[2]/distance_unit)
    iz = np.searchsorted(redshift, query_z)-1
    ik = np.searchsorted(log10k, query_k)-1
    iz = np.clip(
        iz,
        0,
        len(redshift)-2,
    )
    ik = np.clip(
        ik,
        0,
        len(log10k)-2,
    )
    fraction_z = (query_z-redshift[iz])/(redshift[iz+1]-redshift[iz])
    fraction_k = (query_k-log10k[ik])/(log10k[ik+1]-log10k[ik])
    low = (1-fraction_z)*logpower[iz, ik]+fraction_z*logpower[iz+1, ik]
    high = (1-fraction_z)*logpower[iz, ik+1]+fraction_z*logpower[iz+1, ik+1]
    result = np.exp((1-fraction_k)*low+fraction_k*high)
    return result/distance_unit**3


def limber_matrix(
    ell,  # [nell] multipoles >= 1
    geometry,  # [4,nnode], a, chi, f_K, dchi in the supplied length unit
    windows,  # radial projection windows
    nlens,  # number of lens fields, which precede the source fields
    power,  # [nell,nnode] matter power in the cube of that length unit
    rsd=None,  # optional [nell,nlens,nnode] additional lens window
    distance_unit=1.0,  # conversion used for the comoving distance coordinates
):
    """Integrate every field pair without pair exclusions or positivity cuts.

    Arguments:
        ell           = [nell] multipoles >= 1.
        geometry      = [4,nnode], a, chi, f_K, dchi in the supplied length
                        unit; only f_K and dchi enter the integral.
        windows       = [3,nfield,nnode], density, lensing, signed intrinsic
                        terms, in inverse length.
        nlens         = number of lens fields, which precede the source
                        fields.
        power         = [nell,nnode] matter power in the cube of that length
                        unit.
        rsd           = optional [nell,nlens,nnode] additional lens window.
        distance_unit = ratio of desired to supplied distance representation:
                        multiply f_K,dchi by it, divide windows by it,
                        multiply P by its cube. The output must be invariant
                        under this conversion.
    Returns:
        [nell,nfield,nfield] dimensionless symmetric signal spectra.
    """
    nfield = windows.shape[1]
    nnode = windows.shape[2]
    fields = np.zeros((
        len(ell),
        nfield,
        nnode,
    ))
    # Core C_ell conventions, as in spectra_cov.c: a lens field is density
    # plus ell(ell+1)/(ell+1/2)^2 times its magnification window; a source
    # field is lensing plus signed IA, times the spin-2 factor
    # sqrt[(ell-1) ell (ell+1) (ell+2)]/(ell+1/2)^2.
    magnification = ell*(ell+1)/(ell+0.5)**2
    shear = np.sqrt((ell-1)*ell*(ell+1)*(ell+2))/(ell+0.5)**2
    fields[:, :nlens] = windows[0, :nlens]
    fields[:, :nlens] += magnification[:, None, None]*windows[1, :nlens]
    fields[:, nlens:] = shear[:, None, None]*(windows[1, nlens:]
                                             +windows[2, nlens:])
    if rsd is not None:
        fields[:, :nlens] += rsd

    fields /= distance_unit
    measure = geometry[3]*distance_unit/(geometry[2]*distance_unit)**2
    dimensional_power = power*distance_unit**3
    # e labels ell, f/g label fields, and p labels radial nodes. NumPy
    # contracts all field pairs independently of the C triangular loop.
    return np.einsum(
        "efp,egp,ep,p->efg",
        fields,
        fields,
        dimensional_power,
        measure,
        optimize=False,
    )


# Independent contractions of supplied halo abundances and profiles.
#
# nongaussian_cov.c builds the halo-model mass moments of the cold dark matter
# plus baryon (cb) field. A moment I<beta><mu> has mu profile legs and
# beta (0 or 1) powers of the linear halo bias b:
#
#     I<beta><mu>(k_1..k_mu) = int dlnM (dn/dlnM) b^beta (M/rho_cb)^mu
#                              u(k_1|M) ... u(k_mu|M).
#
# I11 is dimensionless; the pair moments I02, I12, I13 and I04 carry
# length^3, length^3, length^6 and length^9.
#
# The physical inputs are explicit arrays; this module never imports a
# compiled interface. Tests can share physical samples with C while using
# different integration and pair-assembly algorithms. This checks their
# contraction, not the calibration or internal sampling of the halo readers.


def moments(
    mass,  # halo masses at the integration nodes
    dlnmass,  # spacing of the logarithmic mass grid
    number_density,  # halo abundance per logarithmic mass interval
    bias,  # linear bias of the halo population
    profile,  # [na,nk,nmass] normalized NFW Fourier profiles u(k|M)
    profile_min,  # [na,nk] profile at the lower mass cutoff
    rho_cb,  # cb mean density in mass / length^3
):
    """Return I11 and all-pairs I02/I12/I13/I04 from sampled physical inputs.

    Arguments:
        mass, dlnmass        = [nmass] mass abscissae and dlnM quadrature
                               weights.
        number_density, bias = [na,nmass] dn/dlnM in length^-3 and linear cb
                               halo bias.
        profile              = [na,nk,nmass] normalized NFW Fourier profiles
                               u(k|M).
        profile_min          = [na,nk] profile at the lower mass cutoff.
        rho_cb               = cb mean density in mass / length^3, in the
                               mass unit of the mass argument.
    Returns: I11 [na,nk] and five moments [5,na,npair], with i-major pairs.
        A pair (K,Q) takes the profile k indices i <= j, so
        npair = nk*(nk+1)/2. The rows are I02(K,Q), I12(K,Q), I13(K,Q,Q),
        I13(K,K,Q) and I04(K,K,Q,Q), the role order of nongaussian_cov.h.
    Only I11 receives the missing low-mass completion on the supplied rule:
    the remainder 1 - sum (dn/dlnM) dlnM b M/rho_cb of the bias
    normalization takes the profile at the cutoff, so I11(k=0)=1.
    nongaussian_cov.c applies the same completion when its mass panels use
    ordinary finite quadrature; the Wynn-extrapolated I11 tail of its
    default panels is outside this oracle.
    """
    volume = mass/rho_cb
    count = number_density*dlnmass
    # a labels scale factors, k wavenumbers and m mass nodes:
    # I11[a,k] = sum over m of count*bias*(M/rho_cb)*u(k|M).
    one = np.einsum(
        "am,am,m,akm->ak",
        count,
        bias,
        volume,
        profile,
    )
    # Over all masses count*bias*M/rho_cb sums to one; the unresolved mass
    # below the cutoff carries the remainder, with the cutoff profile.
    missing = 1-np.sum(count*bias*volume, axis=1)
    one += missing[:, None]*profile_min
    pair_rows = []
    for first in range(profile.shape[1]):
        for second in range(first, profile.shape[1]):
            left = profile[:, first]
            right = profile[:, second]
            product = left*right
            # Rows I02(K,Q), I12(K,Q), I13(K,Q,Q), I13(K,K,Q), I04(K,K,Q,Q),
            # with u(K|M) = left and u(Q|M) = right.
            pair_rows.append(
                np.array(
                    [
                        np.sum(count*volume**2*product, axis=1),
                        np.sum(count*bias*volume**2*product, axis=1),
                        np.sum(count*bias*volume**3*product*right, axis=1),
                        np.sum(count*bias*volume**3*product*left, axis=1),
                        np.sum(count*volume**4*product**2, axis=1),
                    ],
                ),
            )
    return one, np.stack(pair_rows, axis=-1)


# Independent tree-level cNG kernels and explicit Wick-contraction sums.
#
# The connected non-Gaussian (cNG) covariance needs the tree-level
# perturbation-theory power spectrum, bispectrum and trispectrum, averaged
# over the in-plane angle theta between two wavevectors with weight
# dtheta/pi (a planar average, not a 3D solid-angle one). The density
# kernels F_n and velocity kernels G_n follow the Einstein-de Sitter (EdS)
# recursion of Bernardeau et al. (2002), astro-ph/0112551,
# Eqs. 43-44; the four-point tree diagrams are Takada & Hu (2013),
# arXiv:1302.6994, Section III. No compiled project is imported.
# The direct reference enumerates diagrams and six permutations rather than
# using the reduced, cancellation-free angular formula of nongaussian_cov.c.
# reduced_averages is a NumPy form of that reduced formula; it is checked
# against the explicit diagrams, since agreement with C alone would not be
# an independent physics validation.


def alpha(
    first,  # first wavevector
    second,  # second wavevector
):
    """Return the EdS mode coupling alpha(q1,q2) = (q1+q2).q1/|q1|^2.

    Both arguments are wavevectors; the first must not vanish.
    """
    return np.dot(first+second, first)/np.dot(first, first)


def beta(
    first,  # first wavevector
    second,  # second wavevector
):
    """Return the symmetric EdS beta(q1,q2) = |q1+q2|^2 q1.q2/(2|q1|^2|q2|^2).

    Neither wavevector may vanish.
    """
    total = first+second
    return (np.dot(total, total)*np.dot(first, second)
            /(2*np.dot(first, first)*np.dot(second, second)))


def second_order(
    first,  # first wavevector
    second,  # second wavevector
    velocity=False,  # use the velocity-divergence perturbation kernel
    symmetric=True,  # symmetrize over the input momenta
):
    """Return F2 (density) or G2 (velocity) from the n=2 recursion.

    Arguments: two nonzero wavevectors; velocity selects G; symmetric
        averages the two input orders. Recursion uses unsymmetrized kernels.
    Returns: dimensionless scalar; no power spectrum is included.
    """
    coupling = alpha(first, second)
    if symmetric:
        coupling = 0.5*(coupling+alpha(second, first))
    # At n=2 the recursion denominator (2n+3)(n-1) is 7; F2 weights alpha
    # and beta by 2n+1=5 and 2, G2 by 3 and 2n=4.
    if velocity:
        return (3*coupling+4*beta(first, second))/7
    return (5*coupling+2*beta(first, second))/7


def third_order(vectors):
    """Symmetrize the full n=3 recursion over all six permutations.

    Arguments: three nonzero wavevectors, shape [3,dimension].
    Returns: symmetrized F3. An exactly opposite inner pair has zero
        contribution. For one order of the pair, the simple alpha/beta
        pole times an unsymmetrized F2/G2, which vanishes only linearly
        as the pair sum tends to zero, has a finite limit. The two orders,
        both present in the permutation average, add up to symmetrized
        F2/G2 that vanish quadratically, so their combined limit is zero.
        Both orders are omitted before any denominator is evaluated; no
        NaN is repaired.
    """
    total = 0.0
    # permutations yields the six orderings of the three vector indices.
    for order in permutations(range(3)):
        (
            first,
            second,
            third,
        ) = vectors[list(order)]
        right = second+third
        left = first+second
        value = 0.0
        # n=3 recursion with denominator (2n+3)(n-1) = 18 and 2n+1 = 7:
        # the m=1 term pairs G1(first)=1 with F2/G2(second, third), the
        # m=2 term pairs G2(first, second) with F1=G1=1 of third.
        if 0.0 != np.dot(right, right):
            f2 = second_order(
                first=second,
                second=third,
                symmetric=False,
            )
            g2 = second_order(
                first=second,
                second=third,
                velocity=True,
                symmetric=False,
            )
            value += 7*alpha(first, right)*f2+2*beta(first, right)*g2
        if 0.0 != np.dot(left, left):
            g2 = second_order(
                first=first,
                second=second,
                velocity=True,
                symmetric=False,
            )
            value += g2*(7*alpha(left, third)+2*beta(left, third))
        total += value/18
    return total/6


def tree_bispectrum(
    vectors,  # wavevectors entering the tree-level spectrum
    power,  # linear power spectrum evaluated at the Fourier momenta
):
    """Sum the three tree-level bispectrum contractions for a closed triangle.

    Arguments: three wavevectors summing to zero; scalar callable power(k).
    Returns: B, with units of power squared.
    """
    result = 0.0
    for first, second in combinations(range(3), 2):
        pk = power(np.linalg.norm(vectors[first]))
        pq = power(np.linalg.norm(vectors[second]))
        result += 2*second_order(first=vectors[first], second=vectors[second])*pk*pq
    return result


def tree_trispectrum(
    vectors,  # wavevectors entering the tree-level spectrum
    power,  # linear power spectrum evaluated at the Fourier momenta
):
    """Enumerate the 4 third-order and 12 second-order Wick contractions.

    Arguments: four wavevectors summing to zero, scalar callable power(k).
    Returns: connected T, excluding the zero-internal-momentum channels
        whose finite survey-window limit belongs to SSC. Multiplicities
        are 3!=6 for a delta3 leg and 2*2=4 for two delta2 legs.
    """
    pk = np.empty(4)
    for index in range(4):
        pk[index] = power(np.linalg.norm(vectors[index]))
    result = 0.0
    for nonlinear in range(4):
        linear = []
        for index in range(4):
            if index != nonlinear:
                linear.append(index)
        result += 6*third_order(vectors=vectors[linear])*np.prod(pk[linear])

    # Two-delta2 diagrams: legs first and second are second order. Each
    # connects to one linear leg (left or right, in both assignments), and
    # the internal line carries first+left.
    for first, second in combinations(range(4), 2):
        linear = []
        for index in range(4):
            if index != first and index != second:
                linear.append(index)
        for left, right in permutations(linear):
            internal = vectors[first]+vectors[left]
            norm = np.linalg.norm(internal)
            if 0.0 == norm:
                continue  # this exact zero-momentum channel belongs to SSC
            f_left = second_order(first=-vectors[left], second=internal)
            f_right = second_order(first=-vectors[right], second=-internal)
            result += 4*f_left*f_right*pk[left]*pk[right]*power(norm)
    return result


def angle_rule(
    nquad,  # quadrature nodes per integration panel
    npanel,  # 1 gives one panel over (0,pi)
):
    """Return GL angles in (0,pi), with panels halving toward pi.

    GL is Gauss-Legendre. The panel edges are 0, pi/2, 3pi/4, ...,
    pi - pi/2^(npanel-1) and pi, so the last two panels have equal width;
    npanel=1 gives one panel over (0,pi).
    Arguments: positive nquad nodes per panel and npanel panels.
    Returns: theta, normalized dtheta/pi weights, and 1+cos(theta).
    The last quantity uses 2*sin((pi-theta)/2)^2 to retain accuracy in
    the squeezed corner where adding 1 to a cosine loses precision.
    """
    nodes, weights = np.polynomial.legendre.leggauss(nquad)
    gaps = np.pi*2.0**(-np.arange(npanel))
    edges = np.append(np.pi-gaps, np.pi)
    theta = []
    measure = []
    corner = []
    for lower, upper in zip(edges[:-1], edges[1:]):
        width = upper-lower
        values = lower+width*(nodes+1)/2
        theta.extend(values)
        measure.extend(weights*width/(2*np.pi))
        corner.extend(2*np.sin((np.pi-values)/2)**2)
    return (
        np.array(theta),
        np.array(measure),
        np.array(corner),
    )


def paired_f3_average(
    paired_k,  # magnitude of the opposite wavevector pair
    other_k,  # magnitude of the remaining wavevector
):
    """Return the closed planar average of F3(k,-k,q); the order of K,Q matters.

    paired_k is K, the magnitude of the opposite pair (k,-k); other_k is
    Q. The average uses dtheta/pi in the plane. The two branches, for
    (Q/K)^2 <= 1 and > 1, meet at -4/63 when K=Q.
    """
    ratio2 = (other_k/paired_k)**2
    if 1 >= ratio2:
        return -ratio2*(9-ratio2)/126
    return -(21*ratio2-12+7/ratio2)/252


def reduced_averages(
    first_k,  # first wavenumber magnitude
    second_k,  # second wavenumber magnitude
    power,  # linear power for the angular average
    nquad=64,  # quadrature nodes per integration panel
    npanel=12,  # number of integration panels
):
    """Reduced planar P/B/T averages for comparison with explicit diagrams.

    Arguments: positive K,Q (first_k, second_k); scalar/vector callable
        power(k); GL rule sizes nquad and npanel, as in angle_rule.
    Returns: [<P(|k+q|)>, <B(k,q,-k-q)>, <T(k,-k,q,-q)>], averaged with
        dtheta/pi, in length^3, length^6 and length^9.
    This reduced algebra is checked against the explicit diagrams above.
    Agreement with C alone would not be an independent physics validation.
    """
    (
        theta,
        weights,
        corner,
    ) = angle_rule(nquad=nquad, npanel=npanel)
    pk = power(first_k)
    pq = power(second_k)
    # mu = cos(theta). s2 = |k+q|^2 = (K-Q)^2 + 2KQ(1+cos(theta)) avoids
    # subtracting nearly equal squares in the corner near theta=pi.
    mu = corner-1
    s2 = (first_k-second_k)**2+2*first_k*second_k*corner
    first_projection = (second_k-first_k)+first_k*corner
    second_projection = (first_k-second_k)+second_k*corner
    difference = (second_k-first_k)*(second_k+first_k)*(pq-pk)
    # bracket = F2(k,-k-q) P(K) + F2(q,-k-q) P(Q), with the two terms that
    # share the internal momentum k+q combined before evaluation.
    bracket = -(pk+pq)/28-mu*(first_k*pq/second_k+second_k*pk/first_k)/2
    bracket += ((2/7)*(first_projection**2*pq+second_projection**2*pk)
                -difference/4)/s2
    ps = power(np.sqrt(s2))
    average_p = np.dot(weights, ps)
    average_b = 12*pk*pq/7+2*np.dot(weights, ps*bracket)
    average_t = 12*paired_f3_average(paired_k=first_k, other_k=second_k)*pk**2*pq
    average_t += 12*paired_f3_average(paired_k=second_k, other_k=first_k)*pq**2*pk
    average_t += 8*np.dot(weights, ps*bracket**2)
    return np.array([
        average_p,
        average_b,
        average_t,
    ])


def direct_averages(
    first_k,  # first wavenumber magnitude
    second_k,  # second wavenumber magnitude
    power,  # linear power for the angular average
    nquad=96,  # quadrature nodes per integration panel
):
    """Integrate the explicit triangle and Wick sums on one single-panel GL rule.

    The rule is one Gauss-Legendre panel over (0,pi), without the graded
    panels of reduced_averages. This slower reference is intended for
    moderate k ratios, away from the very narrow high-k corner. Refinement
    is checked rather than assumed.

    Arguments: positive K,Q (first_k, second_k); scalar callable power(k);
        nquad nodes.
    Returns: [<P(|k+q|)>, <B(k,q,-k-q)>, <T(k,-k,q,-q)>], the same rows as
        reduced_averages.
    """
    (
        theta,
        weights,
        unused,
    ) = angle_rule(nquad=nquad, npanel=1)
    first = np.array([first_k, 0.0])
    result = np.zeros(3)
    for angle, weight in zip(theta, weights):
        second = second_k*np.array([np.cos(angle), np.sin(angle)])
        result[0] += weight*power(np.linalg.norm(first+second))
        result[1] += weight*tree_bispectrum(
            vectors=np.array([
                first,
                second,
                -first-second,
            ]),
            power=power,
        )
        result[2] += weight*tree_trispectrum(
            vectors=np.array([
                first,
                -first,
                second,
                -second,
            ]),
            power=power,
        )
    return result


# Independent set-partition check of the halo trispectrum contributions.
#
# The connected non-Gaussian (cNG) covariance needs the halo-model
# trispectrum T(K,-K,Q,-Q). Its four density legs are grouped into one to
# four halos: 1h, 2h(1+3), 2h(2+2), 3h and 4h. Different halos are linked
# by tree-level perturbation theory: P between two halos, the tree
# bispectrum among three and the tree trispectrum among four.
#
# This reference starts with four labelled density legs and enumerates their
# halo partitions. It uses the explicit tree diagrams above,
# not the five reduced expressions implemented by the production assembler
# in nongaussian_cov.c.


def partition_terms(
    first_k,  # first wavenumber magnitude
    second_k,  # second wavenumber magnitude
    power,  # scalar callable P(k), in length^3
    count,  # [nmass] halos per unit volume in each mass sample
    volume,  # [nmass] M/rho of each sample, in length^3
    bias,  # [nmass] linear halo bias
    profile_k,  # halo profiles evaluated at the first wavenumber
    profile_q,  # halo profiles evaluated at the second wavenumber
    nquad=128,  # Gauss-Legendre nodes over (0,pi)
):
    """Average explicit halo partitions for a discrete mass population.

    At each in-plane angle theta between K and Q the legs are (K,-K,Q,-Q).
    Every labelled partition of the legs into halos is summed, and the sum
    is averaged over theta with the dtheta/pi weights of
    angle_rule on one panel, which suits moderate
    wavenumbers. A partition with exactly zero internal momentum is the
    long-mode channel that belongs to the super-sample covariance (SSC);
    it is omitted, as in the tree diagrams above.

    Arguments:
        first_k, second_k    = wavenumbers K and Q, positive, in 1/length.
        power                = scalar callable P(k), in length^3.
        count                = [nmass] halos per unit volume in each mass
                               sample, the dn/dlnM dlnM of that node, in
                               length^-3.
        volume               = [nmass] M/rho of each sample, in length^3.
        bias                 = [nmass] linear halo bias.
        profile_k, profile_q = [nmass] Fourier profiles u(K|M), u(Q|M).
        nquad                = Gauss-Legendre nodes over (0,pi).
    Returns: float64 [5], the 1h, 2h(1+3), 2h(2+2), 3h and 4h terms in
        length^9, in the term order of nongaussian_cov.c.
    Discrete mass samples make the moment definition exact for this test;
    they do not specify a cosmological mass-function calibration.
    """
    profiles = np.array([
        profile_k,
        profile_k,
        profile_q,
        profile_q,
    ])

    def moment(
        legs,  # which Fourier legs enter the halo moment
        biased,  # include halo bias in the mass weighting
    ):
        """Integrate one halo's labelled legs over the supplied population."""
        integrand = count*volume**len(legs)
        if biased:
            integrand = integrand*bias
        for leg in legs:
            integrand = integrand*profiles[leg]
        return np.sum(integrand)

    (
        theta,
        weights,
        unused,
    ) = angle_rule(nquad=nquad, npanel=1)
    result = np.zeros(5)
    for angle, weight in zip(theta, weights):
        first = np.array([first_k, 0.0])
        second = second_k*np.array([np.cos(angle), np.sin(angle)])
        legs = np.array([
            first,
            -first,
            second,
            -second,
        ])
        terms = np.zeros(5)
        # 1h: all four legs in one halo, with no bias factor.
        terms[0] = moment(legs=[
            0,
            1,
            2,
            3,
        ], biased=False)
        # 2h(1+3): one isolated leg and the other three in a second halo,
        # linked by P at the isolated leg's wavenumber.
        for isolated in range(4):
            triple = []
            for index in range(4):
                if index != isolated:
                    triple.append(index)
            terms[1] += (power(np.linalg.norm(legs[isolated]))
                         *moment(legs=[isolated], biased=True)
                         *moment(legs=triple, biased=True))
        # 2h(2+2): fix leg 0 in the first pair, giving exactly the three
        # unlabelled partitions {01|23}, {02|13}, {03|12}, without double
        # counting. {01|23} has zero internal momentum: the SSC channel.
        for partner in (
            1,
            2,
            3,
        ):
            left = [0, partner]
            right = []
            for index in range(4):
                if index not in left:
                    right.append(index)
            internal = legs[0]+legs[partner]
            norm = np.linalg.norm(internal)
            if 0.0 != norm:
                terms[2] += (power(norm)*moment(legs=left, biased=True)
                             *moment(legs=right, biased=True))
        # 3h: combinations gives the six unordered leg pairs. A pair shares
        # one halo and each remaining leg has its own; the tree bispectrum
        # of (pair sum, single, single) links them. A zero pair sum is the
        # SSC channel again.
        for pair in combinations(range(4), 2):
            singles = []
            for index in range(4):
                if index not in pair:
                    singles.append(index)
            internal = legs[pair[0]]+legs[pair[1]]
            if 0.0 == np.dot(internal, internal):
                continue
            triangle = np.array([
                internal,
                legs[singles[0]],
                legs[singles[1]],
            ])
            terms[3] += (moment(legs=pair, biased=True)
                         *moment(legs=[singles[0]], biased=True)
                         *moment(legs=[singles[1]], biased=True)
                         *tree_bispectrum(vectors=triangle, power=power))
        # 4h: one leg per halo, linked by the tree trispectrum.
        product = 1.0
        for leg in range(4):
            product *= moment(legs=[leg], biased=True)
        terms[4] = product*tree_trispectrum(vectors=legs, power=power)
        result += weight*terms
    return result
