"""Survey geometry and integration inputs shared by covariance notebooks.

noise_powers turns catalog densities into shot and shape noise, cap_mask
gives the angular power of an idealized circular footprint, and
angular_rule builds the angle quadrature for the tree-level terms of the
halo trispectrum.

The survey mask W is a map on the sky, 1 inside the footprint and 0
outside (a binary mask). Its raw angular power spectrum C_L (the spectrum
of W itself, not normalized by the area or by f_sky, the fraction of the
sky the survey covers) sets the super-sample covariance (SSC, the
covariance from density modes larger than the survey) and the number of
galaxy pairs per angular bin in the noise term. The mask functions:

  load_mask_cl           read a mask spectrum from a two-column text file;
  mask_area              the area of a binary mask from its C_0;
  footprint_area         the one area every covariance term uses: the
                         stated area_deg2, or the mask's own area;
  footprint_mask         the mask spectrum SSC and the pair areas use: the
                         survey's own, or a cap of the same area;
  correlation_pair_area  the noise pair areas from a mask correlation
                         measured per angular bin.

Angles are radians, solid angles are steradians, and number densities are
per square arcminute at the input boundary. The C routines use densities
per steradian. None of these helpers selects a survey's numerical accuracy.
"""

import numpy as np


def noise_powers(
    lens_density,  # 1D number densities per square arcminute
    source_density,  # 1D effective shape densities in the same units
    sigma_component,  # 1D rms ellipticity of one shear component
):
    """Return independent-catalog white noise, with lenses before sources.

    Arguments:
        lens_density: 1D number densities per square arcminute.
        source_density: 1D effective shape densities in the same units.
        sigma_component: 1D rms ellipticity of one shear component, not the
            two-component total, for each source bin.

    Returns:
        float64 vector [nlens+nsource] of N_g=1/n_g followed by
        N_s=sigma_component^2/n_s, in steradians (n per steradian).
        Catalog overlap in redshift does not imply shared objects. These
        powers assume disjoint object catalogs and uniform noise per bin.

    Raises:
        ValueError unless both densities are nonempty 1D arrays,
        sigma_component matches source_density, and every value is finite
        and positive.
    """
    lens = np.asarray(a=lens_density, dtype=float)
    source = np.asarray(a=source_density, dtype=float)
    dispersion = np.asarray(a=sigma_component, dtype=float)

    # Each source bin pairs its density with its own dispersion. A zero or
    # negative input would give an infinite or negative noise power.
    if 1 != lens.ndim or 1 != source.ndim or dispersion.shape != source.shape:
        raise ValueError("supply 1D densities and one dispersion per source bin")
    if 0 == len(lens) or 0 == len(source):
        raise ValueError("at least one lens and one source density are required")
    for values in (
        lens,
        source,
        dispersion,
    ):
        if not np.all(np.isfinite(values)) or np.any(0 >= values):
            raise ValueError("densities and component dispersions must be positive")

    # One steradian holds (180*60/pi)^2 square arcminutes, so a density per
    # arcmin^2 times this factor is the density per steradian the C code uses.
    # Lens noise fills the first nlens entries and source noise the rest.
    arcmin2_per_sr = (180.0*60.0/np.pi)**2
    result = np.empty(shape=len(lens)+len(source), dtype=float)
    result[:len(lens)] = 1.0/(lens*arcmin2_per_sr)
    result[len(lens):] = dispersion**2/(source*arcmin2_per_sr)
    return result


def cap_mask(
    area_sr,  # cap area in (0,4*pi], measured in steradians
    ell_max,  # last mask multipole, including L=0 and L=1
):
    """Return the raw angular mask power of a circular spherical cap.

    Arguments:
        area_sr: cap area in (0,4*pi], measured in steradians.
        ell_max: last mask multipole, including L=0 and L=1.

    Returns:
        float64 [ell_max+1] C_L in sr^2, with C_0=area_sr^2/(4*pi).

    Raises:
        ValueError for an area that is not finite and inside (0,4*pi], or
        for a negative or non-integer ell_max.

    A cap centered on the pole has only m=0 spherical-harmonic
    coefficients. Integrating P_L over its polar extent gives those
    coefficients analytically: with x_c = 1-area_sr/(2*pi), the cosine of
    the cap radius, the integral of P_L from x_c to 1 is
    (P_{L-1}(x_c)-P_{L+1}(x_c))/(2L+1) for L >= 1, and C_L is pi times
    its square. Rotating the cap changes its coefficients but not C_L.
    This is a chosen idealized footprint, not a reconstruction of a real
    survey mask. It follows the raw-mask convention used by nongaussian_cov.c and
    gaussian_cov.c.
    """
    if not np.isfinite(area_sr) or not 0 < area_sr <= 4*np.pi:
        raise ValueError("area_sr must be finite and inside (0,4*pi]")
    if not isinstance(ell_max, (int, np.integer)) or 0 > ell_max:
        raise ValueError("ell_max must be a nonnegative integer")

    # boundary is x_c, the cosine of the cap radius. P_0=1 and P_1(x)=x
    # start the recurrence; degrees run to ell_max+1 because the integral
    # for L=ell_max needs P_{L+1}.
    boundary = 1.0-area_sr/(2.0*np.pi)
    polynomial = np.empty(shape=ell_max+2, dtype=float)
    polynomial[0] = 1.0
    polynomial[1] = boundary

    # Successive Legendre values share one boundary angle. The recurrence
    # builds all degrees in linear time without constructing polynomials.
    for ell in range(1, ell_max+1):
        polynomial[ell+1] = (
            (2*ell+1)*boundary*polynomial[ell]-ell*polynomial[ell-1]
        )/(ell+1)

    integral = np.empty(shape=ell_max+1, dtype=float)
    integral[0] = area_sr/(2.0*np.pi)
    for ell in range(1, ell_max+1):
        integral[ell] = (polynomial[ell-1]-polynomial[ell+1])/(2*ell+1)
    return np.pi*integral**2


def load_mask_cl(filename):
    """Read a raw mask power spectrum in the CosmoCov c_footprint_file format.

    Arguments:
        filename: text file with two columns, the multipole L = 0, 1, 2, ...
            (contiguous, starting at zero) and the raw mask power
            C_L = sum_M |W_LM|^2/(2L+1), as healpy.anafast returns for the
            mask map. W_LM are the spherical-harmonic coefficients of the
            mask W. Not divided by C_0, the area or f_sky.

    Returns:
        float64 [nrow] C_L in sr^2, index L (nrow = rows of the file).

    Raises:
        ValueError when the file does not have two columns, its multipoles
        are not 0, 1, 2, ..., or the spectrum fails mask_area.
    """
    table = np.loadtxt(filename, ndmin=2)
    if 2 != table.shape[1]:
        raise ValueError(f"{filename}: expected two columns, L and C_L")
    if not np.array_equal(table[:, 0], np.arange(len(table))):
        raise ValueError(f"{filename}: multipoles must be 0, 1, 2, ... in order")
    # Check the spectrum here too: notebook callers may use this reader
    # without subsequently calling either forecast driver.
    mask_area(mask_cl=table[:, 1])
    return np.ascontiguousarray(table[:, 1])


def mask_area(mask_cl):
    """Return the footprint area in steradians of a raw binary-mask spectrum.

    The monopole coefficient is W_00 = integral of W Y_00 over the sky,
    with Y_00 = 1/sqrt(4 pi). A binary mask is 1 on the footprint, so
    W_00 = area/sqrt(4 pi), C_0 = |W_00|^2 = area^2/(4 pi) and
    area = sqrt(4 pi C_0). Example: the full sky (area 4 pi sr) has
    C_0 = 4 pi, the largest value accepted. For a weighted mask (values
    between 0 and 1) this instead measures the integral of the weights,
    which is not the geometric area this covariance model requires. The
    caller must know that the mask is binary; an angular power spectrum
    alone cannot show it.

    Arguments:
        mask_cl: 1D raw mask power C_L in sr^2, index L (load_mask_cl).

    Returns:
        float, the area sqrt(4 pi C_0) in steradians.

    Raises:
        ValueError for an empty, nonfinite or negative spectrum, or a C_0
        outside (0, 4 pi].
    """
    mask_cl = np.asarray(mask_cl, dtype=float)
    if (1 != mask_cl.ndim or 0 == len(mask_cl)
            or not np.all(np.isfinite(mask_cl)) or np.any(0.0 > mask_cl)
            or not 0.0 < mask_cl[0] <= 4.0*np.pi):
        raise ValueError(
            "mask_cl needs finite nonnegative raw power and "
            "0 < C_0 <= 4*pi for a binary sky mask",
        )
    return float(np.sqrt(4.0*np.pi*mask_cl[0]))


def footprint_area(
    area_deg2,  # survey area in deg^2
    mask_cl=None,  # optional raw mask spectrum (load_mask_cl)
):
    """Return the footprint area in steradians used by every covariance term.

    Arguments:
        area_deg2: survey area in deg^2.
        mask_cl: optional raw mask spectrum (load_mask_cl).

    Returns:
        area_deg2 in sr without a mask spectrum; with one, the mask's own
        area sqrt(4 pi C_0), so f_sky, SSC and the pair areas share one
        footprint exactly.

    Raises:
        ValueError when area_deg2 is not positive or exceeds the full sky,
        or when the mask area differs from area_deg2 by more than 0.1%:
        the stated area and the mask must describe one footprint.
    """
    # One degree is pi/180 radians, so one deg^2 is (pi/180)^2 sr; the full
    # sky, 4 pi sr, is about 41253 deg^2.
    area_sr = area_deg2*(np.pi/180.0)**2
    if not np.isfinite(area_sr) or not 0.0 < area_sr <= 4.0*np.pi:
        raise ValueError("area_deg2 must be positive and no larger than full sky")
    if mask_cl is None:
        return area_sr
    # masked/area_sr - 1 is the relative difference of the two areas; above
    # 0.1% (1.e-3) they are taken to describe different footprints. Within
    # it, the mask's own area is returned, so every term uses that value.
    masked = mask_area(np.asarray(mask_cl, dtype=float))
    if not np.isfinite(masked) or 1.e-3 < abs(masked/area_sr-1.0):
        raise ValueError(
            f"area_deg2 = {area_deg2} but the mask spectrum gives "
            f"{masked/(np.pi/180.0)**2} deg^2",
        )
    return masked


def footprint_mask(
    area_sr,  # footprint area in steradians
    ell_max,  # last mask multipole kept
    mask_cl=None,  # optional raw spectrum of the survey mask (load_mask_cl)
):
    """Return the raw footprint spectrum used by SSC and the noise pair areas.

    Arguments:
        area_sr: footprint area in steradians.
        ell_max: last mask multipole kept.
        mask_cl: optional raw spectrum of the survey mask (load_mask_cl).
            None gives the spherical cap of area area_sr (cap_mask).

    Returns:
        float64 [ell_max+1] C_L in sr^2. A supplied spectrum shorter than
        ell_max+1 is padded with zeros: the mask is taken as band limited.

    Raises:
        ValueError when mask_cl has negative or nonfinite entries, extends
        beyond ell_max (raise mask_ell_max instead of truncating it), or
        its area sqrt(4 pi C_0) is not area_sr.
    """
    if mask_cl is None:
        return cap_mask(area_sr=area_sr, ell_max=ell_max)
    if not np.isfinite(area_sr) or not 0.0 < area_sr <= 4.0*np.pi:
        raise ValueError("area_sr must be finite and inside (0,4*pi]")
    if not isinstance(ell_max, (int, np.integer)) or 0 > ell_max:
        raise ValueError("ell_max must be a nonnegative integer")
    mask_cl = np.asarray(mask_cl, dtype=float)
    if (1 != mask_cl.ndim or 0 == len(mask_cl)
            or not np.all(np.isfinite(mask_cl)) or np.any(0.0 > mask_cl)):
        raise ValueError("mask_cl must be a nonempty, finite, nonnegative 1D spectrum")
    if len(mask_cl) > ell_max+1:
        raise ValueError(
            f"mask_cl reaches L = {len(mask_cl)-1} > mask_ell_max = "
            f"{ell_max}; raise mask_ell_max",
        )
    # The forecast drivers pass area_sr = footprint_area(...), which is the
    # mask's own area when a mask is given, so the two agree to round-off;
    # the 1e-8 tolerance only catches an area_sr from another footprint.
    if 1.e-8 < abs(mask_area(mask_cl)/area_sr-1.0):
        raise ValueError("mask_cl area sqrt(4 pi C_0) differs from area_sr")
    result = np.zeros(ell_max+1)
    result[:len(mask_cl)] = mask_cl
    return result


def correlation_pair_area(
    area_sr,  # footprint area in steradians
    edges_rad,  # [nbin+1] increasing angular bin edges in radians
    correlation,  # [nbin] w_W per bin, finite and positive
):
    """Return ordered-pair areas from a measured mask correlation per bin.

    The noise term of a real-space Gaussian covariance divides by the
    number of galaxy pairs in each angular bin. The number of ordered pairs
    is n_1 n_2 A_pair, with n_1, n_2 the two densities per steradian and
    A_pair the pair area (the exact pair count of the shape-noise term of
    Troxel et al. 2018, arXiv:1804.10663):

      A_pair = area_sr * 2 pi (cos theta_low - cos theta_high) * w_W.

    2 pi (cos theta_low - cos theta_high) is the solid angle of the ring
    between the bin edges around one galaxy. w_W is the bin-averaged
    angular correlation of the survey mask: the fraction of those ring
    pairs that stay inside the footprint (1 for a footprint without edges;
    below 1 near the survey borders and holes). A mask power spectrum gives
    w_W through the compiled covariance_mask_pair_area; this function
    instead takes w_W measured in configuration space (for example from
    source pair counts against an unmasked expectation, as in the DES Y6
    w_mask of CosmoCov), which also captures masked regions smaller than
    the pixels of a mask map. A mask-only input does not include the
    source-clustering factor (1 + w_g, w_g the angular correlation of the
    source galaxies) of the same pair count. If measured galaxy pairs
    include it, the input is the full pair-availability factor; the code
    does not multiply by source clustering again.

    Example: area_sr = 0.1, one bin from 10 to 20 arcmin
    (2.909e-3 to 5.818e-3 rad) and w_W = 0.95 give a ring of
    2 pi (cos 2.909e-3 - cos 5.818e-3) = 7.975e-5 sr and
    A_pair = 0.1 x 7.975e-5 x 0.95 = 7.58e-6 sr^2.

    Arguments:
        area_sr: footprint area in steradians.
        edges_rad: [nbin+1] increasing angular bin edges in radians.
        correlation: [nbin] w_W per bin, finite and positive.

    Returns:
        float64 [nbin] pair areas in sr^2, the input of the Gaussian noise
        term (covariance_gaussian_real's pair_area_sr2).

    Raises:
        ValueError for an area outside (0, 4 pi], for a correlation that
        does not match the bins or is not finite and positive, or for
        edges that do not increase or leave [0, pi].
    """
    edges = np.asarray(edges_rad, dtype=float)
    correlation = np.asarray(correlation, dtype=float)
    if not np.isfinite(area_sr) or not 0.0 < area_sr <= 4.0*np.pi:
        raise ValueError("area_sr must be finite and inside (0,4*pi]")
    if (1 != edges.ndim or 2 > len(edges)
            or not np.all(np.isfinite(edges))
            or np.any(0.0 >= np.diff(edges))
            or 0.0 > edges[0] or edges[-1] > np.pi):
        raise ValueError("edges_rad must be finite increasing edges in [0,pi]")
    if (correlation.shape != (len(edges)-1,)
            or not np.all(np.isfinite(correlation)) or np.any(0.0 >= correlation)):
        raise ValueError(
            "mask_pair_correlation needs one finite positive w_W per angular bin",
        )
    # cos(a)-cos(b) = 2 sin((a+b)/2) sin((b-a)/2), without the cancellation
    # of the direct difference in arcminute bins: there both cosines are
    # close to 1 and subtracting them loses most digits.
    # low, high = the lower and upper edge of every bin ([nbin] each).
    low, high = edges[:-1], edges[1:]
    ring = 2.0*np.pi*2.0*np.sin(0.5*(low+high))*np.sin(0.5*(high-low))
    return area_sr*ring*correlation


def angular_rule(
    nquad,  # supported GSL Gauss-Legendre size: 64
    npanel,  # number of panels, between 1 and 40
    interface,  # project binding exposing covariance_integration_rule
):
    """Build a planar dtheta/pi rule resolving nearly opposite wavevectors.

    Arguments:
        nquad: supported GSL Gauss-Legendre size: 64, 96, 128, 256, 512,
            1024, 2048, 4096 or 8192. GSL stores the rules through 1024
            and generates the three larger ones at allocation.
        npanel: number of panels, between 1 and 40.
        interface: project binding exposing covariance_integration_rule.

    Returns:
        theta, weight, corner: 1D float64 arrays, each length nquad*npanel.
        theta is in radians. Weights sum to one; corner=1+cos(theta) is
        evaluated without subtracting nearly equal numbers near theta=pi.

    Raises:
        ValueError for an unsupported nquad, npanel outside 1..40, or a
        node that rounds to theta=pi.

    When K approximately equals Q, the internal wavenumber |K+Q| changes
    rapidly near theta=pi. Panel edges are pi-pi/2^j for j=0..npanel-1,
    then pi: widths halve toward that endpoint, and the last two panels
    share the finest width pi/2^(npanel-1). At the cap of 40 panels this
    width, about 6e-12 rad, still spans about 1e4 rounding steps of pi.
    The last panel reaches pi, but Gaussian nodes never touch the singular
    endpoint. Callers refine both counts rather than treating them as a
    universal production setting.
    """
    if not isinstance(nquad, (int, np.integer)) or nquad not in (
        64,
        96,
        128,
        256,
        512,
        1024,
        2048,
        4096,
        8192,
    ):
        raise ValueError(
            "nquad must be a supported stored/generated rule of at least 64 nodes",
        )
    if not isinstance(npanel, (int, np.integer)) or not 1 <= npanel <= 40:
        raise ValueError("npanel must be an integer between 1 and 40")

    # The GSL rule lives on [-1,1], with weights summing to two.
    nodes, weights = interface.covariance_integration_rule(nquad=nquad)

    # gaps[j] = pi/2^j for j=0..npanel-1, so pi-gaps gives the lower edges
    # 0, pi/2, 3pi/4, ...; np.append closes the last panel at theta=pi.
    gaps = np.pi*2.0**(-np.arange(npanel))
    edges = np.append(arr=np.pi-gaps, values=np.pi)
    theta = np.empty(shape=nquad*npanel, dtype=float)
    measure = np.empty_like(prototype=theta)
    corner = np.empty_like(prototype=theta)

    # Map the same Gaussian rule onto each panel. Keep the angle and its
    # positive measure together so every tree diagram uses identical nodes.
    for panel in range(npanel):
        lower = edges[panel]
        width = edges[panel+1]-lower
        # rows addresses this panel's nquad consecutive output entries.
        rows = slice(panel*nquad, (panel+1)*nquad)

        # Affine map from [-1,1] onto [lower, lower+width]. The weights
        # scale by width/2, and the extra 1/pi turns dtheta into dtheta/pi.
        theta[rows] = lower+width*(nodes+1.0)/2.0
        measure[rows] = weights*width/(2.0*np.pi)

        # 1+cos(theta) = 2 sin^2((pi-theta)/2). Near theta=pi, adding 1 to a
        # cosine close to -1 would cancel most digits; the sine form carries
        # only the rounding error of the small angle pi-theta.
        corner[rows] = 2.0*np.sin((np.pi-theta[rows])/2.0)**2

    # A node that rounds to pi gives corner=0, so |K+Q| would vanish for
    # K=Q and P(|K+Q|) would be read at k=0, outside every power table.
    if np.any(0.0 >= corner):
        raise ValueError("angular nodes round to pi; reduce npanel or nquad")
    return (
        theta,
        measure,
        corner,
    )
