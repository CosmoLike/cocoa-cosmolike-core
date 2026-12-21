"""DES Y3-like optical and CMB-lensing 6x2pt data vector and Gaussian covariance.

The optical probes are xi+, xi-, galaxy-galaxy lensing and galaxy
clustering in real space. Galaxy-CMB convergence and shear-CMB convergence
are also in real space. CMB convergence auto-power is measured in Fourier
bands. All catalog redshift distributions and CMB reconstruction noise
are synthetic. The geometry, number densities, redshift bin counts and
angular cuts are illustrative of a DES Y3 and Planck-like joint analysis.

The model uses nonlinear matter power from CAMB, linear galaxy bias,
NLA intrinsic alignments and the Limber approximation for all probes.
It uses a common footprint with the Gaussian f_sky covariance approximation.
The optical covariance uses analytic white pair noise. The CMB map has
colored reconstruction noise and its two cross probes use a filtered
map. The example omits connected non-Gaussian and super-sample covariance.
The native CMB auto projection integrates matter fluctuations out to z=40.
Optical signal sums stop at ell=100000. The CMB filter makes the smallest
uncut real-space bins nearly redundant. The scale-cut covariance is the
matrix intended for inversion.
"""

import numpy as np

import cosmolike_core as cl
from cosmolike_core import covariance as cov
from cosmolike_core.analytic_nz import smail_tomographic_nz
from cosmolike_notebook_utils.covariance.kernels import (
    correlation_pair_area,
    limber_spectra,
    observed_spectra,
)

from _common import (
    Y3_LENS_DENSITY, Y3_SIGMA_E, Y3_SOURCE_DENSITY, run_example, setup_optical,
)


raw = cl.raw
NLENS, NSOURCE = 6, 4
AREA_DEG2 = 4143.0
LENS_BIAS = np.array([1.5, 1.6, 1.7, 1.8, 2.0, 2.2])
THETA_EDGES_ARCMIN = np.geomspace(0.25, 250.0, 31)
ELL_MAX = 100_000
CMB_ELL_MIN, CMB_ELL_MAX = 8, 2048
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


def optical_spectra(ell):
    """Return every optical field pair, including unmeasured lens crosses."""
    # Individual C_gg wrappers return autos only. The common radial
    # quadrature supplies the lens cross spectra required by Wick's theorem.
    snapshot = limber_spectra(
        interface=raw, ell=ell, a_edges=1/(1+np.array([
            3.5, 2.0, 1.5, 1.0, 0.7, 0.4, 0.2, 1e-5,
        ])),
        nquad=96, nwindow=16385, include_ia=True, include_rsd=False,
        linear=False,
    )
    return observed_spectra(snapshot["spectra"], ell, nlens=NLENS)


def cmb_spectra(ell, optical):
    """Extend the optical spectra with the lens and shear crosses with kappa."""
    # These are the native CMB convergence spectra, with the source plane
    # at z=1090 and the native kk matter integral extending to z=40.
    raw.init_probes_cmb(possible_probes="6x2pt")
    raw.init_accuracy_boost_cmb(
        integration_accuracy_gk=2.0, integration_accuracy_ks=2.0,
        integration_accuracy_kk=4.0,
    )
    gk = raw.C_gk_tomo_limber(ell)
    ks = raw.C_ks_tomo_limber(ell)
    kk = np.asarray(raw.C_kk_limber(ell)).reshape(-1)

    # Use the same convention as observed_spectra on each optical shear leg.
    source_factor = np.sqrt((ell-1)*(ell+2)/(ell*(ell+1)))
    ks = ks * source_factor[:, None]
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
    theta = np.sqrt(THETA_EDGES_ARCMIN[:-1] * THETA_EDGES_ARCMIN[1:])
    # A fixed length subtends a larger angle at lower redshift. These
    # rounded minimum angles in arcmin reproduce the DES Y3 x Planck cuts.
    # Infinite thresholds exclude every angle in the last two MagLim bins.
    galaxy_cuts = {
        "gamma_t": [25., 20., 13., 10., np.inf, np.inf],
        "w_theta": [32., 25., 16., 16., np.inf, np.inf],
        "gk":      [25., 20., 16., 13., np.inf, np.inf],
    }
    minimum = []
    for kind, first, _ in rows[:-1]:  # the last row, kk, is in Fourier space
        name = NAMES[kind]
        if name in galaxy_cuts:
            minimum.append(galaxy_cuts[name][first])
        elif name == "ks":
            minimum.append(16.)
        else:
            minimum.append(2.5)  # both shear correlations
    angular_mask = theta[None, :] >= np.asarray(minimum)[:, None]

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


def cmb_operators(operators, cmb_range, cmb_ell):
    """Smooth the cross-correlations and bin the convergence auto-power."""
    # A Gaussian beam and multipole range apply only to the two CMB cross
    # probes. Their operators represent the filter for one kappa field.
    beam_sigma = np.deg2rad(CMB_FWHM_ARCMIN/60)/np.sqrt(8*np.log(2))
    beam = np.exp(-0.5*cmb_ell*(cmb_ell+1)*beam_sigma**2)
    gk_operator = operators[3][:, cmb_range] * beam
    ks_operator = operators[2][:, cmb_range] * beam

    # Use nine synthetic, noise-debiased kappa bands over ell=8..400.
    # No map-level transfer matrix or measured bandpower offsets are needed.
    band_edges = np.rint(np.geomspace(CMB_ELL_MIN, 401, 10)).astype(np.int32)
    band_first, band_last = band_edges[:-1], band_edges[1:]-1
    bands = raw.covariance_bandpower_operator(
        first=band_first, last=band_last, ell_min=CMB_ELL_MIN, nell=len(cmb_ell),
    )
    return gk_operator, ks_operator, bands, band_first, band_last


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
    setup_optical(
        threads, "DES_Y3_analytic", AREA_DEG2, Y3_SIGMA_E,
        lens_nz, source_nz, LENS_BIAS,
    )

    # 1. Signal spectra on consecutive integer multipoles.
    # Each field index holds a lens bin, E-mode source bin or CMB kappa.
    ell = np.arange(2, ELL_MAX+1, dtype=float)
    cmb_range = (ell >= CMB_ELL_MIN) & (ell <= CMB_ELL_MAX)
    cmb_ell = ell[cmb_range]
    optical = optical_spectra(ell)
    full_spectra = cmb_spectra(cmb_ell, optical[cmb_range])

    # 2. Measurement operators and noise.
    # A real-space operator contains the angular-bin average of the full-sky
    # spin kernel and its (2ell+1)/(4pi) weight. A bandpower operator averages
    # C_ell with weights proportional to 2ell+1.
    theta_edges = np.deg2rad(THETA_EDGES_ARCMIN/60)
    operators = np.ascontiguousarray(raw.covariance_realspace_operator(
        edges_rad=theta_edges, ell_max=ELL_MAX, nquad=96,
    )[:, :, 2:])
    area_sr = cov.footprint_area(AREA_DEG2)
    noise = cov.noise_powers(
        lens_density=Y3_LENS_DENSITY, source_density=Y3_SOURCE_DENSITY,
        sigma_component=Y3_SIGMA_E,
    )
    # Assume uniform pair availability across the common footprint.
    pair_area = correlation_pair_area(area_sr, theta_edges, np.ones(len(theta_edges)-1))

    gk, ks, bands, band_first, band_last = cmb_operators(operators, cmb_range, cmb_ell)
    optical_rows, rows = measured_pairs()

    # 3. Project each field pair into angular bins or bandpowers. The
    # signal has no noise bias. The same kernels act on both axes of C.
    all_kernels = (*operators, gk, ks, bands)
    signals = []
    for kind, first, second in rows:
        spectra = optical if kind < 4 else full_spectra
        signals.append(all_kernels[kind] @ spectra[:, first, second])

    # 4. The native optical calculation includes the white pair-noise tail
    # for both shear E and B. Only multipoles in the CMB map contribute to
    # the remaining blocks, so slice the optical kernels once for each spin.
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
    return {
        "signal": np.concatenate(signals),
        "covariance": covariance,
        **scale_cuts(rows, bands @ cmb_ell),
        "theta_edges_arcmin": THETA_EDGES_ARCMIN,
        "cmb_ell": cmb_ell,
        "cmb_noise": cmb_noise,
        "cmb_field_spectra": full_spectra,
        "cmb_band_first": band_first,
        "cmb_band_last": band_last,
        "lens_nz": lens_nz,
        "source_nz": source_nz,
        "lens_density_arcmin2": Y3_LENS_DENSITY,
        "source_density_arcmin2": Y3_SOURCE_DENSITY,
        "sigma_e_component": Y3_SIGMA_E,
        "area_deg2": AREA_DEG2,
        "linear_galaxy_bias": LENS_BIAS,
    }


if __name__ == "__main__":
    run_example(compute, __doc__)
