"""DES Y3-like optical and CMB-lensing 6x2pt data vector and Gaussian covariance.

The optical probes are xi+, xi-, galaxy-galaxy lensing and galaxy
clustering in real space. Galaxy-CMB convergence and shear-CMB convergence
are also in real space. CMB convergence auto-power is measured in Fourier
bands. All catalog redshift distributions and CMB reconstruction noise
are synthetic. The tomographic bin counts, angular binning and scale
cuts match the DES Y3 × Planck PR4 baseline. The number densities are
rounded DES Y3 values. The CMB pixel window and bandpower response
are synthetic approximations with the project's multipole support.

The mean follows the numerical model of desy1xplanck EXAMPLE_MCMC4:
HMCode-2020 matter power, NLA with power-law redshift evolution,
perturbative galaxy bias and magnification, FKEM for clustering and
Limber for the other probes.
The synthetic fiducial uses zero point-mass and calibration offsets.
The Gaussian covariance assumes a common footprint (f_sky approximation).
The optical covariance uses analytic white pair noise. The CMB map has
colored reconstruction noise and its two cross probes use a filtered
map. The example omits connected non-Gaussian and super-sample covariance.
The native CMB auto projection integrates matter fluctuations to z=40
and adds a closed form for the rest, up to the last-scattering surface.
The MCMC angular mean uses the native LMAX=75000 tables. The covariance
uses integer multipoles from 2 through 100000 and independent CMB factors
(2, 2, 4). The synthetic CMB noise uses no measured map or covariance.
The scale-cut covariance is the matrix intended for inversion.
"""

import numpy as np

import cosmolike_core as cl
from cosmolike_core import covariance as cov
from cosmolike_core.analytic_nz import smail_tomographic_nz
from cosmolike_notebook_utils.covariance.kernels import (
    correlation_pair_area,
    observed_spectra,
)

from _common import (
    MCMC_COSMOLOGY, Y3_LENS_DENSITY, Y3_SIGMA_E, Y3_SOURCE_DENSITY,
    install_cosmology, install_mcmc_cosmology, run_example,
)


raw = cl.raw
NLENS, NSOURCE = 6, 4
AREA_DEG2 = 4143.0
LENS_BIAS = np.array([1.5, 1.6, 1.7, 1.8, 2.0, 2.2])
THETA_EDGES_ARCMIN = np.geomspace(0.25, 250.0, 31)
SIGNAL_LMAX = 75_000
COVARIANCE_ELL_MAX = 100_000
COVARIANCE_NQUAD = 96
MAGNIFICATION_BIAS = np.array([0.43, 0.30, 1.75, 1.94, 1.56, 2.96])
IA_A1 = np.array([0.7, -1.7])
CMB_CROSS_ELL_MIN, CMB_CROSS_ELL_MAX = 8, 2048
CMB_ELL_MIN, CMB_ELL_MAX = 2, 2500
CMB_NSIDE = 1024
CMB_BAND_FIRST = np.array([8, 41, 85, 130, 175, 220, 265, 310, 355])
CMB_BAND_LAST = np.array([40, 84, 129, 174, 219, 264, 309, 354, 400])
CMB_FWHM_ARCMIN = 7.0
CMB_FIELD = NLENS + NSOURCE


def redshift_distributions():
    """Generate true-redshift densities from analytic photometric samples."""
    z = np.linspace(0.005, 3.5, 700)
    lens_nz = smail_tomographic_nz(
        z, z0=0.38, alpha=1.5, sigma_z0=0.025,
        bin_edges=[0.20, 0.40, 0.55, 0.70, 0.85, 0.95, 1.05],
    )
    source_nz = smail_tomographic_nz(
        z, z0=0.49, alpha=1.5, sigma_z0=0.055, n_equal_bins=NSOURCE,
    )
    return lens_nz, source_nz


def initialize_model(threads, lens_nz, source_nz):
    """Install the project's MCMC model on the analytic galaxy samples."""
    cl.initialize(n_threads=threads, accuracy_boost=1., integration_accuracy=0)
    raw.init_ntable_lmax(SIGNAL_LMAX)
    raw.init_survey_parameters(
        surveyname="DES_Y3_analytic", area=AREA_DEG2,
        sigma_e=float(np.sqrt(np.mean(Y3_SIGMA_E**2))),
    )
    raw.init_probes_cmb(possible_probes="6x2pt")
    raw.init_cosmo_runmode(is_linear=False)
    raw.init_binning(ntheta_bins=30, theta_min_arcmin=0.25, theta_max_arcmin=250.)
    raw.init_adopt_limber_gs(1)
    raw.init_adopt_limber_gg(0)
    raw.init_lmax_nonlimber(150)
    raw.init_nonlimber_zmax(4.)
    raw.init_nonlimber_tolerance(gg_tol=0.002, gs_tol=0.01)
    raw.init_accuracy_boost_cmb(
        integration_accuracy_gk=1., integration_accuracy_ks=1.,
        integration_accuracy_kk=1.,
    )

    # The analytic samples supply densities at z_mid, unlike the
    # project's histograms in Z_LOW. Use its cubic spline interpolation.
    raw.init_photoz_conventions(interpolation_type=0, zmid_convention=1)
    raw.init_lens_sample_size(NLENS)
    raw.set_lens_sample(lens_nz)
    raw.init_source_sample_size(NSOURCE)
    raw.set_source_sample(source_nz)
    raw.init_ntomo_powerspectra()

    raw.init_IA(ia_model=0, ia_redshift_evolution=3, ia_code=0)
    raw.init_bias(bias_model=[0, 0, 0, 1, 0])
    install_mcmc_cosmology(threads, cosmology=MCMC_COSMOLOGY, kmax=10.)
    # A1 is the amplitude at the IA pivot and eta is its redshift slope.
    raw.set_nuisance_ia(A1=IA_A1, A2=np.zeros(2), B_TA=np.zeros(1))
    zero = np.zeros(NLENS)
    raw.set_nuisance_bias(
        B1=LENS_BIAS, B2=zero, B_MAG=MAGNIFICATION_BIAS,
        B3nl=zero, BK=zero,
    )
    # The analytic catalogs define our fiducial calibration and redshift
    # distributions, and the example sets these nuisance shifts to zero.
    raw.set_nuisance_clustering_photoz(bias=zero, stretch=np.ones(NLENS))
    raw.set_nuisance_shear_photoz(bias=np.zeros(NSOURCE))
    raw.set_nuisance_shear_calib(M=np.zeros(NSOURCE))


def optical_spectra(ell):
    """Return every optical field pair, including unmeasured lens crosses."""
    # The measured vector contains lens autos only. Wick contractions
    # nonetheless require all lens crosses. Evaluate those with the native
    # FKEM/Limber hybrid, which includes magnification and RSD.
    raw.init_gg_cross_pairs([x for i in range(NLENS) for j in range(i+1, NLENS)
                             for x in (i, j)])
    gg = raw.C_gg_cross_tomo(ell)
    gs = raw.C_gs_tomo_limber(ell)
    ss, _ = raw.C_ss_tomo_limber(ell)
    # Native ss fills only the upper triangle. Mirror its off-diagonal
    # entries to obtain the symmetric field matrix.
    ss = ss + ss.transpose(0, 2, 1)
    i = np.arange(NSOURCE)
    ss[:, i, i] *= 0.5
    spectra = np.empty((len(ell), CMB_FIELD, CMB_FIELD))
    spectra[:, :NLENS, :NLENS] = gg
    spectra[:, :NLENS, NLENS:] = gs
    spectra[:, NLENS:, :NLENS] = gs.transpose(0, 2, 1)
    spectra[:, NLENS:, NLENS:] = ss
    # NLA has no BB signal. White B-mode shape noise is handled by the
    # native Gaussian covariance's real-space pair-noise terms.
    return observed_spectra(spectra, ell, nlens=NLENS)


def cmb_spectra(ell):
    """Read the native CMB convergence spectra (no map filters yet)."""
    gk = raw.C_gk_tomo_limber(ell)
    ks = raw.C_ks_tomo_limber(ell)
    kk = np.asarray(raw.C_kk_limber(ell)).reshape(-1)
    # Same conversion as observed_spectra, on the single shear leg of ks.
    source_factor = np.sqrt((ell-1)*(ell+2)/(ell*(ell+1)))
    return gk, ks*source_factor[:, None], kk


def joint_spectra(ell, optical):
    """Pack the CMB and optical spectra into a single symmetric field matrix."""
    gk, ks, kk = cmb_spectra(ell)
    spectra = np.empty((len(ell), CMB_FIELD+1, CMB_FIELD+1))
    spectra[:, :CMB_FIELD, :CMB_FIELD] = optical
    spectra[:, :NLENS, CMB_FIELD] = gk
    spectra[:, CMB_FIELD, :NLENS] = gk
    spectra[:, NLENS:CMB_FIELD, CMB_FIELD] = ks
    spectra[:, CMB_FIELD, NLENS:CMB_FIELD] = ks
    spectra[:, CMB_FIELD, CMB_FIELD] = kk
    return spectra


def cmb_reconstruction_noise(ell):
    """Illustrative convergence noise power, dimensionless C_ell units."""
    # A broad minimum on intermediate scales and rising noise at high ell.
    # This analytic curve stands in for a reconstructed map's N_ell^kk.
    return 1.5e-7 * ((ell/100.0)**(-0.25) + (ell/750.0)**2)


# Each row below is one observable and two field IDs. The order matches
# the native optical kernels, followed by the three CMB observables.
NAMES = np.array(["xi_plus", "xi_minus", "gamma_t", "w_theta", "gk", "ks", "kk"])


def measured_pairs():
    """Keep all three sets of cross-correlations with the optical survey."""
    # Field IDs first count lens bins, then source bins, then kappa.
    optical = cov.observable_rows(nlens=NLENS, nsource=NSOURCE)
    gk = [(4, lens, CMB_FIELD) for lens in range(NLENS)]
    ks = [(5, CMB_FIELD, NLENS + source) for source in range(NSOURCE)]
    kk = [(6, CMB_FIELD, CMB_FIELD)]
    return optical, np.vstack((optical, gk, ks, kk)).astype(np.int32)


def scale_cuts(rows, band_centers):
    """Assign a physical scale and a pair of catalog bins to each entry."""
    theta = np.asarray(raw.get_binning_real_space()).reshape(-1)
    # The zero-based first retained angular bin per lens bin reproduces
    # DESY3xPlanckR4_6x2pt_Maglim_baseline_archive.mask exactly.
    # A first bin of 30 removes the entire lens bin.
    galaxy_cuts = {
        "gamma_t": [20, 19, 17, 16, 30, 30],
        "w_theta": [21, 20, 18, 18, 30, 30],
        "gk":      [20, 19, 18, 17, 30, 30],
    }
    minimum = []
    for kind, first, _ in rows[:-1]:  # the last row, kk, is in Fourier space
        name = NAMES[kind]
        if name in galaxy_cuts:
            minimum.append(galaxy_cuts[name][first])
        elif name == "ks":
            minimum.append(18)
        else:
            minimum.append(10)
    angular_mask = np.arange(len(theta))[None, :] >= np.asarray(minimum)[:, None]

    # Repeat each pair for all its scales. Record local bin numbers and
    # use -1 for kappa, which has no tomographic bin. NaN in a coordinate
    # means the measurement lives in the other space.
    nband = len(band_centers)
    angular_rows = np.repeat(rows[:-1], len(theta), axis=0)
    entries = np.vstack((angular_rows, np.repeat(rows[-1:], nband, axis=0)))
    local_id = np.r_[np.arange(NLENS), np.arange(NSOURCE), -1]
    return dict(
        probe=NAMES[entries[:, 0]], bins=local_id[entries[:, 1:]],
        mask=np.r_[angular_mask.ravel(), np.ones(nband, dtype=bool)],
        theta_arcmin=np.r_[np.tile(theta, len(minimum)), np.full(nband, np.nan)],
        ell=np.r_[np.full(angular_mask.size, np.nan), band_centers],
    )


def cmb_windows(cmb_ell):
    """Set up the synthetic measurement response for the CMB probes."""
    # Approximate the HEALPix pixel window by a Gaussian with the same
    # small-angle second moment as a square pixel of area 4pi/(12 Nside^2).
    pixel_area = 4*np.pi / (12*CMB_NSIDE**2)
    pixel_sigma = np.sqrt(pixel_area/12)
    pixel_window = np.exp(-0.5*cmb_ell*(cmb_ell+1)*pixel_sigma**2)

    # Synthetic mode-weighted bands have the exact PR4 band boundaries.
    # They use no measured primary-CMB corrections or band offsets.
    bands = raw.covariance_bandpower_operator(
        first=CMB_BAND_FIRST, last=CMB_BAND_LAST,
        ell_min=CMB_ELL_MIN, nell=len(cmb_ell),
    )
    offsets = np.zeros(len(CMB_BAND_FIRST))
    beam_sigma = np.deg2rad(CMB_FWHM_ARCMIN/60)/np.sqrt(8*np.log(2))
    cross_filter = pixel_window * np.exp(-0.5*cmb_ell*(cmb_ell+1)*beam_sigma**2)
    cross_filter *= (cmb_ell >= CMB_CROSS_ELL_MIN) & (cmb_ell <= CMB_CROSS_ELL_MAX)

    return pixel_window, cross_filter, bands, offsets


def cmb_operators(operators, cross_filter):
    """Apply the single-map filter once to each angular cross-correlation."""
    gk_operator = operators[3] * cross_filter
    ks_operator = operators[2] * cross_filter
    return gk_operator, ks_operator


def signal_prediction(rows, bands, offsets, cmb_ell, pixel_window):
    """Evaluate the native configuration's unmasked six-probe mean."""
    raw.init_cmb_cross_correlation(
        lmin=CMB_CROSS_ELL_MIN, lmax=CMB_CROSS_ELL_MAX, fwhm=CMB_FWHM_ARCMIN,
        pixel_window=np.r_[np.ones(CMB_ELL_MIN), pixel_window],
    )
    # Native real-space calls use the MCMC Legendre sums, interpolation
    # tables and gg's per-bin non-Limber early-exit tolerance.
    xi_plus, xi_minus = raw.xi_pm_tomo()
    gamma_t = raw.w_gammat_tomo()
    w_theta = raw.w_gg_tomo()
    gk = np.asarray(raw.w_gk_tomo())
    ks = np.asarray(raw.w_ks_tomo())
    kk = np.asarray(raw.C_kk_limber_table(cmb_ell)).reshape(-1)
    # Match Cocoa: accumulate in increasing ell before subtracting each
    # band offset, which is zero for these synthetic bands.
    kk = np.add.accumulate(bands*kk, axis=1)[:, -1] - offsets

    signals = []
    for kind, first, second in rows:
        if kind < 2:
            signals.append((xi_plus, xi_minus)[kind][:, first-NLENS, second-NLENS])
        elif kind == 2:
            signals.append(gamma_t[:, first, second-NLENS])
        elif kind == 3:
            signals.append(w_theta[:, first, second])
        elif kind == 4:
            signals.append(gk[:, first])
        elif kind == 5:
            signals.append(ks[:, second-NLENS])
        else:
            signals.append(kk)
    return np.concatenate(signals)


def joint_covariance(rows, kernels, optical_cov, full_spectra, cmb_ell, noise, cmb_noise):
    """Complete the optical covariance with every CMB cross-block."""
    # All remaining blocks have at least one CMB observable. Only its
    # finite multipole range contributes. Include colored and optical white
    # noise in the spectra used for both Wick contractions. No CMB noise
    # is present in the optical-only block.
    total = full_spectra.copy()
    for field in range(CMB_FIELD):
        total[:, field, field] += noise[field]
    total[:, CMB_FIELD, CMB_FIELD] += cmb_noise

    # Each real-space block spans 30 angles. Only kk uses nine bands.
    sizes = [len(op) for op in kernels]
    offsets = np.r_[0, np.cumsum(sizes)]
    cmb_start = np.flatnonzero(rows[:, 0] == 4)[0]
    covariance = np.empty((offsets[-1], offsets[-1]))
    optical_end = offsets[cmb_start]
    covariance[:optical_end, :optical_end] = optical_cov

    modes = (2*cmb_ell+1) * cov.footprint_area(AREA_DEG2)/(4*np.pi)
    for right in range(cmb_start, len(rows)):
        _, c, d = rows[right]
        right_slice = slice(offsets[right], offsets[right+1])
        for left in range(right+1):
            _, a, b = rows[left]
            left_slice = slice(offsets[left], offsets[left+1])
            # Cov(C_AB,C_CD) = ((C_AC+N_AC)(C_BD+N_BD)
            #                  + (C_AD+N_AD)(C_BC+N_BC))/N_modes.
            wick = (total[:, a, c]*total[:, b, d] + total[:, a, d]*total[:, b, c])/modes
            block = (kernels[left]*wick) @ kernels[right].T
            if left == right:
                block = (block + block.T)/2
            covariance[left_slice, right_slice] = block
            covariance[right_slice, left_slice] = block.T

    return covariance


def compute(threads=4):
    """Project the mean and covariance with the same filters and bins."""
    lens_nz, source_nz = redshift_distributions()
    initialize_model(threads, lens_nz, source_nz)

    # 1. Measurement operators. The optical covariance integrates to a
    # higher multipole than the MCMC mean. CMB cross-correlations are
    # limited to ell=8..2048, while the auto-band operator spans 2..2500.
    ell = np.arange(2, COVARIANCE_ELL_MAX+1, dtype=float)
    cmb_range = (ell >= CMB_ELL_MIN) & (ell <= CMB_ELL_MAX)
    cmb_ell = ell[cmb_range]
    theta_edges = np.deg2rad(THETA_EDGES_ARCMIN/60)
    operators = np.ascontiguousarray(raw.covariance_realspace_operator(
        edges_rad=theta_edges, ell_max=COVARIANCE_ELL_MAX, nquad=COVARIANCE_NQUAD,
    )[:, :, 2:])
    pixel_window, cross_filter, bands, offsets = cmb_windows(cmb_ell)
    gk, ks = cmb_operators(operators[:, :, cmb_range], cross_filter)
    optical_rows, rows = measured_pairs()

    # 2. Compute the mean with the MCMC integration accuracy settings.
    signal = signal_prediction(rows, bands, offsets, cmb_ell, pixel_window)

    # 3. Covariance spectra. The covariance retains its independent
    # multipole range, angular quadrature and CMB integration controls.
    # Preserve the covariance's higher-resolution P(k,z) tables at the
    # same cosmological parameter point.
    install_cosmology(threads, power_refinement=8, cosmology=MCMC_COSMOLOGY)
    raw.init_accuracy_boost_cmb(
        integration_accuracy_gk=2., integration_accuracy_ks=2.,
        integration_accuracy_kk=4.,
    )
    optical = optical_spectra(ell)
    full_spectra = joint_spectra(cmb_ell, optical[cmb_range])

    area_sr = cov.footprint_area(AREA_DEG2)
    noise = cov.noise_powers(
        lens_density=Y3_LENS_DENSITY, source_density=Y3_SOURCE_DENSITY,
        sigma_component=Y3_SIGMA_E,
    )
    # Assume uniform pair availability across the common footprint.
    pair_area = correlation_pair_area(area_sr, theta_edges, np.ones(len(theta_edges)-1))

    # 4. Project the covariance with the same measurement windows.
    # The native optical calculation includes the white pair-noise tail
    # for both E and B. The CMB-containing blocks use the overlap of the
    # corresponding measurement windows on ell=2..2500.
    optical_cov = raw.covariance_gaussian_real(
        spectra=optical, noise=noise, rows=optical_rows, operators=operators,
        ell_min=2, area_sr=area_sr, pair_area_sr2=pair_area,
    )
    overlap = (*operators[:, :, cmb_range], gk, ks, bands)
    kernels = [overlap[kind] for kind in rows[:, 0]]
    cmb_noise = cmb_reconstruction_noise(cmb_ell)
    covariance = joint_covariance(
        rows, kernels, optical_cov, full_spectra, cmb_ell, noise, cmb_noise,
    )
    # Label each band by its nominal mode-weighted multipole.
    band_centers = []
    for first, last in zip(CMB_BAND_FIRST, CMB_BAND_LAST):
        band_ell = np.arange(first, last+1)
        band_centers.append(np.average(band_ell, weights=2*band_ell+1))
    band_centers = np.asarray(band_centers)
    return {
        "signal": signal,
        "covariance": covariance,
        **scale_cuts(rows, band_centers),
        "theta_edges_arcmin": THETA_EDGES_ARCMIN,
        "cmb_ell": cmb_ell,
        "cmb_noise": cmb_noise,
        "cmb_field_spectra": full_spectra,
        "cmb_band_first": CMB_BAND_FIRST,
        "cmb_band_last": CMB_BAND_LAST,
        "cmb_pixel_window": pixel_window,
        "cmb_cross_filter": cross_filter,
        "cmb_band_operator": bands,
        "cmb_band_offset": offsets,
        "lens_nz": lens_nz,
        "source_nz": source_nz,
        "lens_density_arcmin2": Y3_LENS_DENSITY,
        "source_density_arcmin2": Y3_SOURCE_DENSITY,
        "sigma_e_component": Y3_SIGMA_E,
        "area_deg2": AREA_DEG2,
        "linear_galaxy_bias": LENS_BIAS,
        "magnification_bias": MAGNIFICATION_BIAS,
        "ia_a1": IA_A1,
        "signal_lmax": SIGNAL_LMAX,
        "covariance_lmax": COVARIANCE_ELL_MAX,
        "cosmology_parameter": np.array(list(MCMC_COSMOLOGY)),
        "cosmology_value": np.array(list(MCMC_COSMOLOGY.values())),
    }


if __name__ == "__main__":
    run_example(compute, __doc__)
