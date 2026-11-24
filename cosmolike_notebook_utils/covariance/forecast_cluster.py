"""Assemble a real-space cluster 6x2pt+N forecast under a limited halo model.

All measured families and every Gaussian/SSC cross block are retained.
The connected non-Gaussian (cNG) term treats galaxies and clusters as
linearly biased tracers of the matter trispectrum. The count-two-point
cross covariance contains SSC only. Thus the output is a complete matrix
under this approximation, not a complete discrete-halo covariance:
selected-cluster one-halo cNG and non-SSC count-spectrum terms are
omitted. These limits are returned with the result and must accompany
any exported forecast.

The Gaussian spectra are Limber, or, with the gaussian model's nonlimber
(and rsd) switch, the hybrid of Fang et al. (arXiv:1911.11947) below
nonlimber_lmax for every pair with a galaxy or cluster leg: nonlinear
Limber plus exact minus Limber separable linear spectra, with the Kaiser
redshift-space term of each density field. SSC and cNG stay Limber.

SSC additionally includes the abundance response of the selected halo's
own lensing profile, at fixed selection and profile. Catalog normalization
is subtracted once using the full projected signal. The same long-mode
shells correlate counts and all two-point functions.

See Krause & Eifler (2017), Appendix A, arXiv:1601.05779;
Takada & Hu (2013), corrected Eq. 44, arXiv:1302.6994; and the DES
covariance and localization conventions in arXiv:2503.13631, Sec. II.4.
The linearly biased cluster cNG is the approximation implemented in the
public DES lighthouse covariance, not a claim that all its terms are exact.
"""

import json
import time

import numpy as np

from .accuracy import non_gaussian_multipoles
from .counts_cluster import count_statistics
from .forecast import _json_array
from .gaussian import observed_spectra, limber_spectra
from .geometry import (cap_mask, correlation_pair_area, footprint_area, footprint_mask,
                       noise_powers)
from .survey import compress_operators, project_connected, _matter_covariance_tables
from .survey_cluster import observable_layout, selected_windows, all_pairs_spectra
from .transform_cluster import localize_covariance


def _own_profile_response(interface, settings, geometry, catalogs, coarse_ell,
                          transform):
    """Project J11/n for the selected halo's fixed-profile abundance response.

    J11 integrates dn*S*b*(M/rho)*u. Divide by the reference selected
    abundance n, holding that denominator fixed here. The response of the
    observed catalog denominator is a separate angular subtraction in
    compute_forecast. Including it here as well would count it twice.

    Arguments:
        interface = initialized fixed-selection, massless cluster model.
        settings = resolved mapping; reads cluster_lnm_bounds [2] in
            ln(M/[Msun/h]) and halo_mass_nquad, the Gauss-Legendre node
            count per mass panel.
        geometry = [4,nstate] a,chi,f_K,dchi in the core length unit c/H0.
        catalogs = selected_windows result on these same states.
        coarse_ell = [nk] angular modes; transform = [nbin,nk] compressed
            tangential-shear operators, with their source-leg factor.
    Returns:
        [nrichness,nbin,nstate] angularly transformed J11/n in (c/H0)^3.
        It contains no cluster radial window or observed-mean subtraction.
        Shells without selected clusters keep zero response.
    Raises:
        ValueError if the mass rule gives a nonpositive selected abundance
        for a richness bin on a shell where some catalog density is positive.
    """
    lower, upper = settings['cluster_lnm_bounds']
    # Two equal mass panels resolve the selected interval with twice the
    # nodes of one panel. Each reuses the precomputed GSL rule of the
    # integration level (64 nodes at least): covariance_integration_rule
    # accepts only precomputed sizes, and 2*nquad need not be one of them.
    node, measure = interface.covariance_integration_rule(
        nquad=settings['halo_mass_nquad'],
    )

    # The rule's nodes x lie on [-1,1]. A panel of center c and half-width h
    # maps x to c+h*x and a weight w to h*w; each panel spans half the
    # interval, so h is a quarter of upper-lower. centers[:, None] is a [2,1]
    # column and node a [nquad] row, so their sum is a [2,nquad] table, and
    # ravel lists the first panel's nodes, then the second's. np.tile repeats
    # the scaled weights twice, in the same order.
    midpoint = 0.5*(lower+upper)
    half_width = 0.25*(upper-lower)
    centers = np.array([0.5*(lower+midpoint), 0.5*(midpoint+upper)])
    lnm = (centers[:, None]+half_width*node).ravel()
    dlnm = np.tile(half_width*measure, reps=2)

    # response is [richness,state,k]. active holds the indices of the radial
    # states where some catalog has positive density: np.any over axis 0,
    # the catalog axis of density [ncount,nstate], leaves one flag per
    # state, and np.flatnonzero returns the positions of the True flags.
    nstate = geometry.shape[1]
    nrichness = catalogs['nrichness']
    response = np.zeros((nrichness, nstate, len(coarse_ell)))
    active = np.flatnonzero(np.any(catalogs['density'] > 0.0, axis=0))

    # Selected clusters occupy only part of the radial range; elsewhere
    # their windows vanish, so only active shells need the mass integral.
    # Process 16 active shells together: C gets many independent mass sums,
    # while high boosts do not allocate profiles for every shell at once.
    # Batch size affects storage, not quadrature or floating-point sum order.
    for start in range(0, len(active), 16):
        states = active[start:start+16]
        # Limber wavenumber k=(ell+1/2)/f_K for every coarse ell on each shell
        # of the batch: [1,nk] divided by [nbatch,1] (f_K is geometry row 2)
        # broadcasts to a [nbatch,nk] table.
        wave = (coarse_ell[None, :]+0.5)/geometry[2, states, None]
        samples = interface.covariance_cluster_halo_samples(
            a=np.ascontiguousarray(geometry[0, states]),
            k=np.ascontiguousarray(wave), lnm=lnm, dlnm=dlnm,
        )
        # **samples passes the weight, bias and profile arrays of that dict
        # as keyword arguments of the same names.
        moments = interface.covariance_cluster_moments(**samples)
        number = moments['density']
        if np.any(number <= 0.0):
            raise ValueError(
                "selected mass rule has an empty bin; check cluster_lnm_bounds"
            )

        # J11 is [state,richness,k] and number [state,richness]; the added
        # None axis divides every k of a profile by its own abundance n.
        # transpose(1, 0, 2) reorders to [richness,state,k], as in response.
        own = moments['J11']/number[:, :, None]
        response[:, states] = own.transpose(1, 0, 2)

    # All richness bins share the same angular operator and k samples.
    # One C contraction integrates every (richness,state) profile row.
    right = np.ascontiguousarray(response.reshape(nrichness*nstate, -1))
    projected = interface.covariance_project(
        left=transform, right=right, weight=np.ones(len(coarse_ell)),
    )
    # projected is [nbin,nrichness*nstate]; reshape splits its columns back
    # into [nbin,nrichness,nstate], and transpose puts richness first.
    return projected.reshape(len(transform), nrichness, nstate).transpose(1, 0, 2)


def _count_area(table, geometry, density, area_sr):
    """Survey solid angle of the cluster counts at each radial state.

    A volume-limited cluster sample loses the parts of the footprint too
    shallow to detect clusters at z, so the counts see an area Omega(z)
    smaller than the two-point footprint. The likelihood takes this
    Omega(z) from set_cluster_area (cosmo2D_cluster.c, cluster_counts_fill);
    this is the same linear interpolation of the same (z, deg^2) table.

    Arguments:
        table = [n,2] float, z strictly increasing and the area in deg^2,
            nonnegative and at most the full sky.
        geometry = [4,nstate] a,chi,f_K,dchi of the forecast states.
        density = [ncount,nstate] selected abundance of every count bin.
        area_sr = two-point footprint area in steradians.
    Returns:
        [nstate] Omega(z) in steradians. States where no count bin has
        clusters keep area_sr: their count shells vanish anyway.
    Raises:
        ValueError for a malformed table, or one that does not cover the
        redshift of every state where some count bin has clusters (the
        likelihood stops there as well).
    """
    deg2_to_sr = (np.pi/180.0)**2
    table = np.asarray(table, dtype=float)
    if (table.ndim != 2 or table.shape[0] < 2 or table.shape[1] != 2
            or not np.all(np.isfinite(table))
            or np.any(np.diff(table[:, 0]) <= 0.0)
            or np.any(table[:, 1] < 0.0)
            or np.any(table[:, 1]*deg2_to_sr > 4.0*np.pi)):
        raise ValueError("cluster_area_table must be [n,2] with n >= 2, z strictly "
                         "increasing and 0 <= area <= full sky in deg^2")
    z = 1.0/geometry[0]-1.0
    active = np.any(density > 0.0, axis=0)
    if np.any(active & ((z < table[0, 0]) | (z > table[-1, 0]))):
        raise ValueError("cluster_area_table must cover the redshift of every "
                         "state where a count bin has clusters")
    area = np.full(z.shape, float(area_sr))
    area[active] = np.interp(z[active], table[:, 0], table[:, 1])*deg2_to_sr
    return area


def _count_variance(interface, area, area_sr, variance, distance, long_power,
                    mask_ell_max):
    """Long-mode variance seen by the counts of each shell, sigma_b^2(chi).

    The count-count SSC of a shell correlates two counts over the same
    footprint Omega(z), so its sigma_b^2 is that of a cap of area Omega(z),
    not of the two-point footprint. Shells that keep area_sr reuse the
    two-point variance; equal areas share one C call.

    Arguments:
        interface = compiled project with covariance_ssc_mask_variance.
        area = [nstate] count footprint (_count_area), in sr.
        area_sr = two-point footprint area in steradians.
        variance = [nstate] sigma_b^2 of the two-point footprint, in c/H0.
        distance = [nstate] f_K in c/H0.
        long_power = [nstate,mask_ell_max+1] linear power of the long modes.
        mask_ell_max = last multipole of the footprint spectrum.
    Returns:
        [nstate] sigma_b^2 of the count footprint, in c/H0; zero where the
        count footprint is empty.
    """
    result = np.array(variance, dtype=float)
    for value in np.unique(area):
        if value == area_sr:
            continue
        nodes = np.flatnonzero(area == value)
        if value == 0.0:
            result[nodes] = 0.0
            continue
        result[nodes] = interface.covariance_ssc_mask_variance(
            mask_cl=cap_mask(area_sr=value, ell_max=mask_ell_max), area_sr=value,
            distance=np.ascontiguousarray(distance[nodes]),
            power=np.ascontiguousarray(long_power[nodes]),
        )
    return result


def compute_forecast(interface, settings, progress=None, backend=None):
    """Return the joint angular forecast with separate G, SSC and cNG.

    Arguments:
        interface = caller's initialized galaxy/source/cluster interface.
            Use massless neutrinos, linear galaxy bias, zero IA, RSD and
            magnification, lognormal richness selection, selection_model=0
            and abundance-weighted cluster windows (kernel_mode=1).
        settings = resolved galaxy forecast configuration plus cg_lens_bin
            [ncluster_z], cluster_lnm_bounds [2] in ln(M/[Msun/h]), and
            cluster_ytransform bool. The latter applies the mean model's
            exact Y operator to every cluster-lensing row and both
            covariance axes. The optional gaussian mapping
            (forecast.gaussian_model) selects the Gaussian spectra:
            nonlimber adds, below nonlimber_lmax, the exact-minus-Limber
            separable linear correction to every pair with a galaxy or
            cluster leg (covariance_cluster_nonlimber), and rsd its Kaiser
            term; ia must be none. Without the mapping the spectra are
            Limber. SSC and cNG always use the Limber model. Numerical
            controls come from the common covariance accuracy boost.
            The optional mask_cl (geometry.load_mask_cl) is the raw power
            spectrum of the survey mask, used by SSC and the noise pair
            areas instead of a spherical cap; its area sqrt(4 pi C_0)
            must match area_deg2 to 0.1% and replaces it. The optional
            mask_pair_correlation [nbin] is a measured mask correlation
            w_W per angular bin; it replaces the noise pair areas
            (geometry.correlation_pair_area), while SSC keeps the mask.
            The optional cluster_area_table [n,2] (z, deg^2) is the survey
            area of the cluster counts as a function of redshift, the
            table the likelihood passes to set_cluster_area. With it the
            mean counts, their Poisson noise and their SSC response use
            Omega(z) on every shell, and count-count SSC uses the
            long-mode variance of a cap of area Omega(z). Count-two-point
            SSC keeps the variance of the two-point footprint, and the
            two-point blocks (cluster ones included) keep area_deg2.
            Without the table the counts use area_deg2 at every z.
        progress = optional callable receiving stage and elapsed seconds.
        backend = None uses notebook wrappers; interface.covariance selects
            the direct production bindings to the same C calculations.
    Returns:
        Dict with owned, dimensionless gaussian, ssc, cng and total
        [ndata,ndata]; signal [nrow,nbin] two-point means; mean_counts
        [ncount]; joint_signal [ndata], the means in data-vector order;
        the observable_layout entries (rows and positions); valid_indices;
        geometry [4,nstate]; coarse_ell; pair_area_sr2 [nbin]; coordinate
        [nbin], geometric-mean bin centers in arcmin, and coordinate_label;
        settings, the resolved configuration; and stages_s in seconds.
        ndata=nrow*nbin+ncount. With cluster_ytransform, the matrices,
        signal and joint_signal are localized. G includes count Poisson
        noise. cNG has zero count rows under the stated approximation.
        valid_indices excludes only the known zero last Y bin of each
        cluster-lensing row, not the project's physical scale cuts.
    Raises:
        ValueError for nonzero mnu, invalid cluster_lnm_bounds, a
        non-boolean cluster_ytransform, a Y operator that does not match
        the angular bins, nonzero galaxy magnification windows, or a
        Gaussian model with intrinsic alignment. The helpers raise for an
        invalid layout, geometry or empty selected bin.

    The call resets the interface's core table resolution and quadrature
    level through init_accuracy_boost(core_accuracyboost,
    integration_accuracy), which also invalidates cached core tables. It
    writes no file and corrects no eigenvalue. Cosmology and catalog
    initialization stay with the caller.
    """
    # --- 0. Resolved settings, model limits and input checks ---

    # resolved is a shallow copy of settings plus derived values in the
    # units the C code reads (sr, rad); it is returned and saved with the
    # result. (pi/180)^2 converts deg^2 to sr.
    resolved = dict(settings)
    resolved['mnu'] = settings['cosmology']['mnu']
    # With a mask spectrum (settings mask_cl) the area is the mask's own.
    resolved['area_sr'] = footprint_area(area_deg2=settings['area_deg2'],
                                         mask_cl=settings.get('mask_cl'))
    # pi radians = 180 degrees = 10800 arcminutes.
    resolved['edges_rad'] = np.asarray(settings['theta_edges_arcmin'])*np.pi/10800.0
    resolved['space'] = 'real'

    # The Gaussian spectra model: Limber, or the non-Limber hybrid below
    # nonlimber_lmax, with or without the Kaiser term (forecast.gaussian_model).
    # Settings without a gaussian entry use Limber spectra without IA.
    model = settings.get('gaussian', {'nonlimber': False, 'ia': 'none'})
    if model['ia'] != 'none':
        raise ValueError("cluster forecast Gaussian spectra support ia=none only")
    nonlimber = bool(model['nonlimber'])
    rsd = bool(model.get('rsd', False))

    # The approximation's limits travel with the result, so every saved
    # forecast states which terms it omits (see the module docstring).
    resolved['cluster_cng_model'] = 'linear tracer biases times matter trispectrum'
    resolved['count_cross_model'] = 'SSC only'
    resolved['omitted_terms'] = [
        'selected-cluster one-halo cNG corrections',
        'non-SSC count-spectrum cross covariance',
    ]
    if settings.get('cluster_area_table') is None:
        resolved['count_area_model'] = 'constant area_deg2'
    else:
        resolved['count_area_model'] = (
            'cluster_area_table Omega(z) for counts and count-count SSC; '
            'count-two-point SSC with the two-point footprint variance')
    if not nonlimber:
        resolved['omitted_terms'].append('all-pairs non-Limber corrections')
    if not rsd:
        resolved['omitted_terms'].append('redshift-space distortions')
    resolved['omitted_terms'].append(
        'tidal, nonlinear-bias and environmental-selection responses')

    # The halo-model tables are built for massless neutrinos, where the
    # CDM-plus-baryon density rho_cb equals the total matter density rho_m.
    if resolved['mnu'] != 0.0:
        raise ValueError("cluster halo forecast requires mnu=0")

    # Counts and selected profiles also read shared core tables. Refine
    # those tables with the global boost, retaining the independent core
    # quadrature level selected by integration_accuracy.
    interface.init_accuracy_boost(
        accuracy_boost=settings['core_accuracyboost'],
        integration_accuracy=settings['integration_accuracy'],
    )

    # Selected mass interval in ln(M/[Msun/h]): two finite values, lower first.
    mass_bounds = np.asarray(settings['cluster_lnm_bounds'], dtype=float)
    if (mass_bounds.shape != (2,) or not np.all(np.isfinite(mass_bounds))
            or mass_bounds[1] <= mass_bounds[0]):
        raise ValueError("cluster_lnm_bounds needs two increasing finite log masses")

    # The halo tables use only the table nodes through the first one at or
    # above ell_max (non_gaussian_multipoles), not the whole boosted grid.
    coarse_ell = non_gaussian_multipoles(samples=settings['ng_ell'],
                                        ell_max=settings['ell_max'])

    # The Y operator localizes the cluster-lensing rows, so it must act on
    # the same angular bins as this forecast. np.bool_ is listed because a
    # numpy boolean is not an instance of Python's bool.
    if not isinstance(settings['cluster_ytransform'], (bool, np.bool_)):
        raise ValueError("cluster_ytransform must be True or False")
    operator = None
    if settings['cluster_ytransform']:
        operator = np.ascontiguousarray(interface.get_cluster_ytransform_matrix())
        nbin = len(resolved['edges_rad'])-1
        if operator.shape != (nbin, nbin):
            raise ValueError(
                "Y operator shape differs from bins; initialize matching binning"
            )

    # Everything above used the notebook interface. The direct bindings
    # share its compiled core state, so the calculation may switch to them.
    if backend is not None:
        interface = backend
    started = time.perf_counter()
    stages = {}

    # checkpoint is a closure: it reads started and progress and writes into
    # stages, all variables of this call, so each stage passes only its name
    # and its own start time.
    def checkpoint(name, since):
        """Record a completed stage and report time since the forecast began.

        Stage times describe this ordinary run; they are not benchmarks.
        """
        stages[name] = time.perf_counter()-since
        if progress is not None:
            progress(name, time.perf_counter()-started)

    # --- 1. One radial rule for every catalog and every internal spectrum ---
    # The covariance of AB and CD needs AC, BD, AD and BC, even when those
    # spectra are excluded from the measured vector. Keep all field pairs.
    ell = np.arange(2, settings['ell_max']+1, dtype=float)
    snapshot = limber_spectra(
        interface=interface,
        ell=ell, a_edges=settings['a_edges'], nquad=settings['radial_nquad'],
        nwindow=settings['nwindow'], include_ia=False, include_rsd=False,
        linear=False,
    )

    # snapshot holds geometry [4,nstate] (a, chi, f_K and dchi, lengths in
    # c/H0) and base windows [3,nfield,nstate] whose rows are density,
    # lensing and NLA; the galaxy fields come first, then the sources.
    geometry = snapshot['geometry']
    base = snapshot['windows']
    nlens = snapshot['nlens']
    nsource = base.shape[1]-nlens
    # For galaxy fields, base row 1 holds the magnification window. The SSC
    # and cNG windows below use only the density row of a galaxy field, so a
    # nonzero magnification would be dropped there without notice.
    if np.any(base[1, :nlens] != 0.0):
        raise ValueError("cluster forecast requires zero galaxy magnification")

    # Selected cluster catalogs on the same radial states. Their ncount
    # fields sit between the galaxies and the sources in the joint order.
    catalogs = selected_windows(interface=interface, geometry=geometry)
    ncount = len(catalogs['number_per_sr'])
    layout = observable_layout(
        nlens=nlens, nsource=nsource, ncluster_z=catalogs['ncluster_z'],
        nrichness=catalogs['nrichness'], cg_lens_bin=settings['cg_lens_bin'],
        nbin=len(resolved['edges_rad'])-1,
        excluded_gammat=settings['excluded_gammat'],
    )
    rows = layout['rows']

    # Spectra of every field pair, clusters included. observed_spectra treats
    # the first nlens+ncount fields as scalars and applies the spin-2 shear
    # factor to the source legs only.
    spectra = all_pairs_spectra(interface=interface, ell=ell, snapshot=snapshot,
                                catalogs=catalogs)
    signal = observed_spectra(spectra=spectra, ell=ell, nlens=nlens+ncount)
    ordinary_noise = noise_powers(
        lens_density=settings['lens_density_arcmin2'],
        source_density=settings['source_density_arcmin2'],
        sigma_component=settings['sigma_e_component'],
    )
    # Exclusive cluster catalogs add Poisson shot noise 1/nbar_i (nbar_i
    # per steradian), placed between galaxy and source noise in field order.
    noise = np.concatenate((ordinary_noise[:nlens], 1.0/catalogs['number_per_sr'],
                             ordinary_noise[nlens:]))
    checkpoint('all_pairs_limber_spectra', started)

    # Non-Limber: below nonlimber_lmax every pair with a galaxy or cluster
    # leg receives exact minus Limber separable linear spectra (FFTLog),
    # with the Kaiser term of each density field when rsd is set: the
    # hybrid of Fang et al. (arXiv:1911.11947) that the likelihood uses for
    # w_gg, w_cc and w_cg. C builds the same windows on the same radial
    # rule as the Limber snapshot above. ell runs over 2..ell_max, so the
    # correction's cutoff-1 rows (ell = 2..cutoff) are its first rows.
    # Shear-shear stays Limber.
    correction = None
    if nonlimber:
        tick = time.perf_counter()
        cutoff = min(int(settings['nonlimber_lmax']), int(settings['ell_max']))
        low = interface.covariance_cluster_nonlimber(
            a_edges=np.ascontiguousarray(settings['a_edges'], dtype=float),
            nquad=settings['radial_nquad'], nwindow=settings['nwindow'],
            include_rsd=rsd, nonlimber_lmax=cutoff,
            nonlimber_nchi=settings['nonlimber_nchi'],
        )
        correction = observed_spectra(spectra=low['correction'], ell=low['ell'],
                                      nlens=nlens+ncount)
        checkpoint('all_pairs_nonlimber_correction', tick)

    # --- 2. Bin-averaged full-sky angular transforms and Gaussian covariance ---
    # Pure white noise is integrated analytically through mask pair areas.
    # Signal terms retain every integer multipole from 2 through ell_max;
    # the operators start at ell=0, so their ell=0 and ell=1 entries are
    # dropped to match the spectra.
    tick = time.perf_counter()
    kernels = interface.covariance_realspace_operator(
        edges_rad=resolved['edges_rad'], ell_max=settings['ell_max'],
        nquad=settings['angle_nquad'],
    )[:, :, 2:]
    # The [:, :, 2:] slice is a strided view into the full operator; the C
    # bindings read a dense copy in C order.
    kernels = np.ascontiguousarray(kernels)
    nbin = kernels.shape[1]

    # The footprint is a spherical cap of area area_sr, or the survey mask
    # when settings mask_cl gives its raw spectrum. Its own
    # operator runs to mask_ell_max, a cutoff separate from the signal's.
    mask = footprint_mask(area_sr=resolved['area_sr'],
                          ell_max=settings['mask_ell_max'],
                          mask_cl=settings.get('mask_cl'))
    mask_operator = interface.covariance_realspace_operator(
        edges_rad=resolved['edges_rad'], ell_max=settings['mask_ell_max'],
        nquad=settings['angle_nquad'],
    )
    # Pair areas use the spin-0 bin kernel, probe 3 (w(theta)).
    pair_area = interface.covariance_mask_pair_area(
        mask_cl=mask, area_sr=resolved['area_sr'], edges_rad=resolved['edges_rad'],
        scalar_kernel=np.ascontiguousarray(mask_operator[3]),
    )
    # A measured mask correlation per bin (mask_pair_correlation) replaces
    # the pair areas of the mask spectrum; SSC keeps the mask.
    if settings.get('mask_pair_correlation') is not None:
        pair_area = correlation_pair_area(
            area_sr=resolved['area_sr'], edges_rad=resolved['edges_rad'],
            correlation=settings['mask_pair_correlation'],
        )

    def project_means(observed):
        """Project every row's observed spectrum with its probe's bin kernel.

        Arguments:
            observed = [nell,nfield,nfield] spectra in the observed convention.
        Returns:
            [nrow,nbin] means, rows in layout order (0 xi+, 1 xi-, 2 gamma_t,
            3 w kernels).
        """
        values = np.empty((len(rows), nbin))
        for probe in range(4):
            selected = np.flatnonzero(rows[:, 0] == probe)
            fields = rows[selected, 1:]
            # fields is [nselected,2], the (A,B) IDs of each selected row.
            # Indexing observed[:, A, B] with the two ID arrays picks one
            # spectrum per row, [nell,nselected]; .T makes it
            # [nselected,nell], one row per mean.
            data = np.ascontiguousarray(observed[:, fields[:, 0], fields[:, 1]].T)
            values[selected] = interface.covariance_project(
                left=data, right=kernels[probe], weight=np.ones(len(ell)),
            )
        return values

    # The SSC observed-number subtraction below uses the Limber means, as
    # survey.realspace_covariance does: the Gaussian model must not change
    # SSC. The Gaussian blocks and the returned means use the hybrid
    # spectra when the non-Limber correction is on (added in place to the
    # first rows, ell = 2..cutoff).
    ssc_means = project_means(signal)
    means = ssc_means
    if correction is not None:
        signal[:len(correction)] += correction
        means = project_means(signal)

    # Gaussian blocks of all two-point rows in one C call; the pair areas
    # supply the pure-noise term on each bin, as in gaussian.realspace_block.
    gaussian = interface.covariance_gaussian_real(
        spectra=signal, noise=noise, rows=rows, operators=kernels,
        ell_min=2, area_sr=resolved['area_sr'], pair_area_sr2=pair_area,
    )
    # Release the large all-pairs spectra and the mask operator before the
    # halo-table stage; no later stage reads them.
    del spectra, signal, snapshot, mask_operator, correction
    checkpoint('gaussian_and_mean', tick)

    # --- 3. Shared matter cNG and SSC, plus the selected own-profile response ---
    # The expensive matter calculation is independent of catalog labels.
    # Reuse the exact galaxy/shear pipeline, then attach cluster windows.
    tick = time.perf_counter()
    compressed = compress_operators(operators=kernels, ell=ell, coarse_ell=coarse_ell)

    def report_matter(completed, total):
        """Report the common halo-table progress in whole-forecast seconds."""
        if progress is not None:
            progress(f'Matter shell {completed}/{total}', time.perf_counter()-started)

    # compressed is [4,nbin,ncoarse]; the reshape stacks the four probes into
    # one [4*nbin,ncoarse] operator, so all probes share one matter pass.
    matter = _matter_covariance_tables(
        interface=interface, settings=resolved, geometry=geometry,
        coarse_ell=coarse_ell, transform=compressed.reshape(4*nbin, -1),
        mask_nell=len(mask), progress=report_matter,
    )
    # Only cluster-lensing rows carry the own-profile term, so it needs the
    # gamma_t operators (probe 2) alone.
    own = _own_profile_response(
        interface=interface, settings=resolved, geometry=geometry, catalogs=catalogs,
        coarse_ell=coarse_ell, transform=np.ascontiguousarray(compressed[2]),
    )
    checkpoint('shared_halo_tables', tick)

    # --- 4. Normalize measured catalogs and correlate all responses together ---
    # A long fluctuation changes both the local spectrum and the observed
    # number used to normalize a density contrast. Subtract the latter as
    # (U_A+U_B)*C_AB, where C_AB is the full angular mean and U is the
    # biased window of a density leg (f_K^2 B/nbar for clusters), zero for
    # a shear leg. Counts are absolute numbers and receive no such
    # subtraction.
    tick = time.perf_counter()
    # Geometry rows 2 and 3: f_K and the radial quadrature weight dchi, in c/H0.
    distance = geometry[2]
    dchi = geometry[3]
    nstate = len(distance)

    # Joint windows [nfield,nstate] in field order galaxies, clusters,
    # sources: galaxy density, cluster window times its bias, source lensing.
    # mean_window is a copy with the source legs zeroed, since U=0 for shear.
    windows = np.concatenate((base[0, :nlens], catalogs['window']*catalogs['bias'],
                               base[1, nlens:]))
    mean_window = windows.copy()
    mean_window[nlens+ncount:] = 0.0

    # pair[r] = W_A*W_B on every shell for row r, [nrow,nstate]. Indexing the
    # [probe,nbin,nstate] responses with rows[:, 0] gives each row the
    # response of its own probe, [nrow,nbin,nstate]. The Limber measure is
    # dchi*W_A*W_B/f_K^2; dchi enters later as the projection weight.
    pair = windows[rows[:, 1]]*windows[rows[:, 2]]
    projected_response = matter['response'].reshape(4, nbin, nstate)
    shell = pair[:, None, :]*projected_response[rows[:, 0]]/distance**2

    # Cluster-lensing rows also respond through the selected halo's own
    # profile, J11/n, weighted by the unbiased window q_c: the one-halo
    # term carries no large-scale bias. Base windows omit cluster fields,
    # so source field second sits in base column second-ncount, and
    # category % nrichness is the richness bin of the profile.
    for row, (probe, first, second) in enumerate(rows):
        if probe == 2 and nlens <= first < nlens+ncount:
            category = first-nlens
            source = second-ncount
            local_window = catalogs['window'][category]*base[1, source]/distance**2
            shell[row] += local_window*own[category % catalogs['nrichness']]

    # The observed-number subtraction (U_A+U_B)*C_AB described above, with
    # the Limber means. The window sum is [nrow,nstate] and ssc_means
    # [nrow,nbin]; the None axes broadcast their product to
    # [nrow,nbin,nstate], the shape of shell.
    shell -= ((mean_window[rows[:, 1]]+mean_window[rows[:, 2]])[:, None, :]
              *ssc_means[:, :, None])
    # One row per two-point entry, bins fastest within each measured row:
    # the order of two_point_positions.
    shell = np.ascontiguousarray(shell.reshape(len(rows)*nbin, nstate))

    # Long-mode variance per radial shell seen through the cap mask,
    # sigma_b^2(chi) in c/H0. Counts use the same shells and variance, so
    # counts and two-point functions respond to one set of long modes.
    variance = interface.covariance_ssc_mask_variance(
        mask_cl=mask, area_sr=resolved['area_sr'],
        distance=np.ascontiguousarray(distance), power=matter['long_power'],
    )
    # Count footprint Omega(z) on every shell: the two-point area unless
    # cluster_area_table is set. count_statistics multiplies by one area,
    # so the density and its response carry Omega(z)/area_sr instead:
    # area_sr*f_K^2*(Omega/area_sr)*n = Omega*f_K^2*n on each shell.
    count_area = np.full(nstate, resolved['area_sr'])
    if settings.get('cluster_area_table') is not None:
        count_area = _count_area(
            table=settings['cluster_area_table'], geometry=geometry,
            density=catalogs['density'], area_sr=resolved['area_sr'],
        )
    scale = count_area/resolved['area_sr']
    counts = count_statistics(
        interface=interface, distance=distance, dchi=dchi,
        density=catalogs['density']*scale, derivative=catalogs['derivative']*scale,
        area_sr=resolved['area_sr'], background_variance=variance,
    )

    # Two-point and count responses stacked into one [ndata,nstate] table in
    # data-vector order. SSC is then one projection: entry (i,j) is the sum
    # over shells of R_i*dchi*sigma_b^2*R_j.
    two_point = layout['two_point_positions']
    count_positions = layout['count_positions']
    ndata = len(two_point)+len(count_positions)
    response = np.empty((ndata, nstate))
    response[two_point] = shell
    response[count_positions] = counts['shell_response']
    ssc = interface.covariance_project(
        left=response, right=response, weight=dchi*variance,
    )
    # Entries (i,j) and (j,i) multiply in different orders and can differ by
    # roundoff. np.triu keeps the upper triangle with the diagonal; adding
    # the transpose of the strict upper triangle (k=1) fills the lower one,
    # so the matrix is exactly symmetric.
    ssc = np.triu(ssc)+np.triu(ssc, k=1).T

    # With an area table, two counts of one shell share the footprint
    # Omega(z), so their SSC uses the long-mode variance of that footprint.
    # The count-two-point blocks above keep the two-point variance.
    if np.any(count_area != resolved['area_sr']):
        count_variance = _count_variance(
            interface=interface, area=count_area, area_sr=resolved['area_sr'],
            variance=variance, distance=distance,
            long_power=matter['long_power'],
            mask_ell_max=settings['mask_ell_max'],
        )
        count_ssc = interface.covariance_project(
            left=counts['shell_response'], right=counts['shell_response'],
            weight=np.ascontiguousarray(dchi*count_variance),
        )
        count_ssc = np.triu(count_ssc)+np.triu(count_ssc, k=1).T
        ssc[np.ix_(count_positions, count_positions)] = count_ssc

    # In the biased-tracer cNG approximation the matter trispectrum has
    # one linear bias per density leg. Keep every crossed radial window.
    # Count rows stay zero here: their non-SSC cross terms with two-point
    # functions are omitted by this stated approximation (settings
    # count_cross_model and omitted_terms), not shown to vanish.
    connected = project_connected(
        interface=interface, rows=rows, pair_window=pair,
        projected=matter['projected'], measure=dchi/(resolved['area_sr']*distance**6),
    )

    # np.ix_(p, p) addresses the sub-block at rows p and columns p, so each
    # piece lands at its data-vector positions. Under the stated
    # approximation G has no count/two-point block and cNG no count rows;
    # those entries stay zero.
    joint_gaussian = np.zeros((ndata, ndata))
    joint_gaussian[np.ix_(two_point, two_point)] = gaussian
    joint_gaussian[np.ix_(count_positions, count_positions)] = counts['poisson']
    joint_cng = np.zeros((ndata, ndata))
    joint_cng[np.ix_(two_point, two_point)] = connected
    components = {
        'gaussian': joint_gaussian,
        'ssc': ssc,
        'cng': joint_cng,
    }

    # Means in the same data-vector order; means.ravel() lists bins fastest
    # within each row, matching two_point_positions.
    joint_signal = np.empty(ndata)
    joint_signal[two_point] = means.ravel()
    joint_signal[count_positions] = counts['mean']
    checkpoint('joint_ssc_and_connected', tick)

    # --- 5. Apply the same localization as the mean before scale selection ---
    # Y needs neighboring unmasked angular bins. Its final bin is exactly
    # zero by definition. Keep that null row in the returned full layout;
    # report its complement for positivity checks without clipping modes.
    tick = time.perf_counter()
    valid = np.arange(ndata)
    if settings['cluster_ytransform']:
        # positions is [ncluster_lensing_row,nbin]: the data-vector indices
        # of every cluster-lensing row, one bin per column.
        positions = layout['cluster_lensing_positions']
        for name, matrix in components.items():
            transformed = localize_covariance(
                interface=interface, covariance=matrix, indices=positions,
                operator=operator,
            )
            # A*C*A^T is symmetric. Its two multiplication orders can
            # differ by roundoff across the diagonal; retain one computed
            # triangle, as in the ordinary SSC/cNG assembly. This neither
            # changes a diagonal variance nor repairs a negative mode.
            components[name] = np.triu(transformed)+np.triu(transformed, k=1).T
        # Localize the means as y=T*x: with these operands covariance_project
        # returns sum_j x[row,j]*T[i,j] at [row,i].
        localized_mean = interface.covariance_project(
            left=np.ascontiguousarray(joint_signal[positions]), right=operator,
            weight=np.ones(nbin),
        )
        joint_signal[positions] = localized_mean
        # The per-row means are read back from the localized vector, so the
        # returned signal matches the matrices. positions[:, -1] is the last
        # Y bin of each cluster-lensing row, the exact null, removed only
        # from valid_indices.
        means = joint_signal[two_point].reshape(len(rows), nbin)
        valid = np.delete(arr=valid, obj=positions[:, -1])
    components['total'] = components['gaussian']+components['ssc']+components['cng']
    checkpoint('localization', tick)
    checkpoint('total', started)

    # The returned mapping: the components plus the layout entries, means,
    # geometry and resolved settings. coordinate is each bin's geometric
    # center sqrt(lower*upper) in arcmin, from the lower edges edges[:-1]
    # and the upper edges edges[1:].
    edges = settings['theta_edges_arcmin']
    components.update(layout)
    components.update({
        'signal': means,
        'mean_counts': counts['mean'],
        'joint_signal': joint_signal,
        'valid_indices': valid,
        'geometry': geometry,
        'coarse_ell': coarse_ell,
        'pair_area_sr2': pair_area,
        'coordinate': np.sqrt(edges[:-1]*edges[1:]),
        'coordinate_label': r'$\theta\;[\mathrm{arcmin}]$',
        'settings': resolved,
        'stages_s': stages,
    })
    return components


def save_forecast(result, filename):
    """Save joint arrays, row positions and explicit model limits together.

    Arguments:
        result = compute_forecast output, including its resolved settings.
        filename = destination .npz path outside the likelihood data folder.
    Returns:
        Nothing. Replaces the named file if present. Numerical arrays,
        including count positions and Y null-mode selection, load without
        pickle. settings_json and stages_json are JSON text scalars.
        Archive the initialization's CAMB tables separately for exact reuse.
    Raises:
        ValueError if a result array holds Python objects, which would need
        pickle to load.
    """
    # Arrays and strings are archived under their result names. The other
    # entries, the settings and stage-time dicts, are written as JSON text
    # below. Object arrays are refused: numpy.load would need pickle.
    arrays = {}
    for name, value in result.items():
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject:
                raise ValueError(f"{name} contains Python objects; save numerical arrays")
            arrays[name] = value
        elif isinstance(value, str):
            arrays[name] = value

    # default=_json_array converts numpy values json cannot encode itself;
    # allow_nan=False makes a NaN or infinity raise instead of writing
    # nonstandard JSON. **arrays passes each entry as a keyword argument,
    # so its key becomes the array name inside the .npz file.
    arrays['settings_json'] = json.dumps(
        result['settings'], default=_json_array, allow_nan=False,
    )
    arrays['stages_json'] = json.dumps(result['stages_s'], allow_nan=False)
    np.savez(file=filename, **arrays)
