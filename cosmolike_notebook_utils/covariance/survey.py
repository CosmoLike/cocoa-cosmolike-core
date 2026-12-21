"""Real-space and Fourier 3x2pt covariances under an explicit Limber halo model.

How to read this module
-----------------------

The module assembles the G, SSC and cNG matrices of one galaxy and shear
survey. Start at realspace_covariance and fourier_covariance, the two
entry points. Both call _survey_covariance, which works in five numbered
steps; read each helper when that function reaches it.

  observable_rows            the (probe,A,B) rows of the 3x2pt vector
  realspace_covariance       covariance of angular bins
  fourier_covariance         covariance of E-mode bandpowers
  _survey_covariance         the assembly: spectra, operators, G and mean
                             signals, shared matter tables, SSC and cNG
  compress_operators         angular operators on the coarse ell grid
  _matter_covariance_tables  trispectrum and response at each radial shell
  project_connected          radial cNG sum over every pair of rows
  has_oneloop_bias           whether bias2 or bias_s2 is nonzero
  _survey_gaussian           check the Gaussian model and quadrature keys
  _fourier_bands             check the integer band edges

The Gaussian (G), super-sample (SSC) and connected non-Gaussian (cNG)
terms follow the decomposition in Krause & Eifler (2017), Appendix A,
arXiv:1601.05779. SSC uses the isotropic halo response of Takada & Hu
(2013), corrected Eq. 44 and Appendix A, arXiv:1302.6994; it is not a
calibrated nonlinear tidal response.

The mask (the map that is 1 inside the survey footprint and 0 outside)
enters through its angular power spectrum: a spherical cap of the survey
area, or the survey's own mask spectrum (settings mask_cl, read by
kernels.load_mask_cl). Long and short modes in SSC/cNG use Limber. The
Gaussian galaxy-galaxy and galaxy-shear spectra can include non-Limber
radial mode coupling.

All cross-bin blocks are retained. The survey assembly requires massless
neutrinos and zero magnification. Gaussian IA, lens RSD and the one-loop
galaxy bias (settings bias2 and bias_s2) are selectable. SSC/cNG always
use linear bias, zero IA and Limber spectra, including the mean signal of
the SSC survey-mean subtraction.

The result is a forecast, not a replacement for a project's supplied
matrix. Numerical refinement and Fisher convergence remain separate
checks.
"""

import time
from collections.abc import Mapping

import numpy as np

from .kernels import (
    _mass_grid, _two_halo_slope, angular_rule, correlation_pair_area, footprint_mask,
    limber_spectra,
    log_multipole_grid, non_gaussian_multipoles, _scale_source_legs,
)


def _mirror_upper(matrix):
    """Copy the upper covariance triangle onto the lower one in place.

    The two projection orders can differ by rounding. Work on disjoint
    rectangles plus one small diagonal block at a time, preserving the
    diagonal and avoiding full-size triangular copies.
    """
    for start in range(0, len(matrix), 256):
        end = min(start+256, len(matrix))
        matrix[end:, start:end] = matrix[start:end, end:].T
        row, col = np.triu_indices(end-start, k=1)
        matrix[start+col, start+row] = matrix[start+row, start+col]


def _survey_gaussian(
    settings,  # resolved survey forecast
    mass_order='halo_mass_nquad',  # quadrature key required by the assembler
):
    """Check resolved integration orders and the complete survey model."""
    for key in ("integration_accuracy_limber", "integration_accuracy_halo"):
        if key in settings and ("limber_nquad" not in settings
                                or mass_order not in settings):
            raise ValueError(
                f"{key} is unresolved; run covariance_accuracy before "
                "assembling the survey",
            )

    model = settings.get("gaussian", {
        "nonlimber": False,
        "ia": "none",
        "rsd": False,
    })
    if not isinstance(model, Mapping):
        raise ValueError("gaussian must be a mapping with nonlimber, rsd and ia")
    missing = {"rsd", "nonlimber", "ia"} - model.keys()
    if missing:
        raise ValueError(f"gaussian is missing {sorted(missing)}. "
                         "Supply nonlimber, rsd and ia or omit gaussian.")
    for key in ("rsd", "nonlimber"):
        if not isinstance(model[key], (bool, np.bool_)):
            raise ValueError(
                f"gaussian.{key} is {model[key]!r}; expected True or False: "
                "correct the Gaussian model",
            )
    if model["ia"] not in ("none", "NLA", "TATT"):
        raise ValueError(
            f"gaussian.ia is {model['ia']!r}; expected none, NLA or TATT: "
            "correct the Gaussian model",
        )

    cutoff = settings.get("nonlimber_lmax")
    if (model["nonlimber"]
            and (isinstance(cutoff, (bool, np.bool_))
                 or not isinstance(cutoff, (int, np.integer))
                 or 2 > cutoff)):
        raise ValueError("gaussian.nonlimber needs nonlimber_lmax>=2")

    rank = model.get("nonlimber_lowrank_rank", 0)
    if isinstance(rank, bool) or not isinstance(rank, (int, np.integer)) or not 0 <= rank <= 16:
        raise ValueError("gaussian.nonlimber_lowrank_rank must be an integer from 0 to 16")
    return model


def _fourier_bands(settings):
    """Check integer bounds before passing bands to the 32-bit interface."""
    first_band = np.asarray(settings["band_first"])
    last_band = np.asarray(settings["band_last"])
    if (1 != first_band.ndim or 0 == len(first_band)
            or last_band.shape != first_band.shape
            or first_band.dtype.kind not in "iu"
            or last_band.dtype.kind not in "iu"
            or np.any(2 > first_band)
            or np.any(last_band > np.iinfo(np.int32).max)
            or np.any(last_band < first_band)):
        raise ValueError(
            "band_first/band_last must be matching integer arrays with "
            "2 <= first <= last; correct the Fourier bands",
        )
    return first_band, last_band


def has_oneloop_bias(settings):
    """Return whether the settings request one-loop galaxy bias.

    Arguments:
        settings = resolved mapping; its optional bias2 and bias_s2 hold one
                   quadratic and one tidal bias per lens bin.

    Returns:
        True when any entry of bias2 or bias_s2 is nonzero. Absent keys
        mean zero: the linear-bias model.
    """
    for name in ("bias2", "bias_s2"):
        values = np.asarray(settings.get(name, 0.0), dtype=float)
        if np.any(0.0 != values):
            return True
    return False


def observable_rows(
    nlens,  # number of lens redshift bins
    nsource,  # number of source redshift bins
    excluded_gammat=(),  # zero-based (lens,source) pairs absent from the measured vector
):
    """Return (probe,A,B) rows in Cocoa's xi+,xi-,gamma_t,w order.

    Field IDs put lenses before sources. Exclusions select measured
    gamma_t rows only; internal crossed spectra keep every field pair.
    Each returned row contains all angular bins consecutively.

    Arguments:
        nlens, nsource  = positive counts of lens/source redshift bins.
        excluded_gammat = zero-based (lens,source) pairs absent from the
                          measured vector. These do not exclude internal field
                          spectra.

    Returns:
        int32 [nobservable,3] array, columns (probe,A,B). Probe IDs are
        0 xi+, 1 xi-, 2 gamma_t and 3 w(theta).
    """
    if 1 > nlens or 1 > nsource:
        raise ValueError("the 3x2pt layout requires lens and source bins")

    # An out-of-range pair would match no row and be ignored silently, so
    # it is rejected instead.
    excluded = set()
    for lens, source in excluded_gammat:
        if not 0 <= lens < nlens or not 0 <= source < nsource:
            raise ValueError("excluded gamma_t pair is outside the bin range")
        excluded.add((lens, source))

    # Cosmic shear, xi+ then xi-: each unordered source pair once, with
    # first <= second. Source field IDs follow the nlens lens IDs.
    rows = []
    for probe in (0, 1):
        for first in range(nsource):
            for second in range(first, nsource):
                rows.append((
                    probe,
                    nlens+first,
                    nlens+second,
                ))

    # Galaxy-galaxy lensing: every measured (lens, source) pair.
    for lens in range(nlens):
        for source in range(nsource):
            if (lens, source) not in excluded:
                rows.append((
                    2,
                    lens,
                    nlens+source,
                ))

    # Clustering: the auto-correlation of each lens bin only.
    for lens in range(nlens):
        rows.append((
            3,
            lens,
            lens,
        ))
    return np.array(rows, dtype=np.int32)


def compress_operators(
    operators,  # float [4,ntheta,nell] bin-averaged angular kernels
    ell,  # increasing [nell] integer multipoles, beginning at two
    coarse_ell,  # [ncoarse] samples uniform in ln(ell+1/2), covering ell
    source_factor=None,  # optional [nell] transfer per source leg
):
    """Project linear interpolation weights instead of a dense trispectrum.

    If T(l,l') is interpolated linearly in x=ln(l+1/2) from its samples
    T_ij on coarse_ell, T(l,l') = sum_ij h_i(x) T_ij h_j(x'). Then
    K T K^T equals B T B^T, where B_i=sum_l K_l h_i(x_l). The two nonzero
    h values are the ordinary lower/upper linear weights.

    This works because interpolation and projection are both linear sums:
    their order can be exchanged. No oscillatory theta kernel is sampled
    sparsely: every integer multipole contributes to B.

    operators is [4,ntheta,nell] and contains the observed spin kernels.
    By default each source leg receives (l-1)(l+2)/(l+1/2)^2: the core
    Limber shear factor sqrt[(l-1)l(l+1)(l+2)]/(l+1/2)^2 times the spin
    conversion of observed_spectra, matching the real-space mean and G.
    The coarse trispectrum stays signed. Accuracy depends on refining
    coarse_ell; this algebra does not claim that a particular grid suffices.

    Arguments:
        operators     = float [4,ntheta,nell] bin-averaged angular kernels.
        ell           = increasing [nell] integer multipoles, beginning at two.
        coarse_ell    = [ncoarse] samples uniform in ln(ell+1/2), covering ell.
        source_factor = optional [nell] transfer per source leg. The default
                        reproduces Cocoa's real-space transformation. Fourier
                        callers supply
                        sqrt[(ell-1)ell(ell+1)(ell+2)]/(ell+1/2)^2, matching the
                        C spectra directly without an angular-kernel conversion.

    Returns:
        float [4,ntheta,ncoarse] compressed operators. Multipoles, kernels
        and these operators are dimensionless.
    """
    ell = np.asarray(ell, dtype=float)
    operators = np.asarray(operators, dtype=float)
    if (1 != ell.ndim or 0 == ell.size or not np.all(np.isfinite(ell))
            or np.any(np.diff(ell) <= 0)):
        raise ValueError("ell must be a nonempty increasing finite vector")
    if (3 != operators.ndim or 4 != operators.shape[0]
            or operators.shape[2] != len(ell)
            or not np.all(np.isfinite(operators))):
        raise ValueError("operators must be finite [4,bin,ell] arrays")
    # Work in x=ln(ell+1/2) for both grids. coarse_ell is uniform there, so
    # one division by step locates any integer multipole among its nodes.
    grid, step = log_multipole_grid(samples=coarse_ell)
    query = np.log(np.asarray(ell)+0.5)
    if query[0] < grid[0] or query[-1] > grid[-1]:
        raise ValueError("the coarse grid must cover every integer multipole")
    # left is each multipole's coarse interval and fraction its position
    # inside it. A multipole on the last node stays in the last interval
    # (fraction near one), so left+1 is always a valid node.
    position = (query-grid[0])/step
    left = np.minimum(position.astype(np.intp), len(grid)-2)
    fraction = position-left

    # The real-space source-leg transfer is the default; Fourier callers
    # replace it with their own per-leg factor.
    spin = (ell-1.0)*(ell+2.0)/(ell+0.5)**2
    if source_factor is not None:
        spin = np.asarray(source_factor, dtype=float)
        if spin.shape != np.shape(ell) or not np.all(np.isfinite(spin)):
            raise ValueError("source_factor must be finite and match ell")
    result = np.empty((
        4,
        operators.shape[1],
        len(grid),
    ))

    # A source leg carries one shear factor; galaxy density carries none,
    # so xi+, xi-, gamma_t and w have 2, 2, 1 and 0 source legs.
    # Accumulate both interpolation endpoints with their signed kernels.
    # np.bincount(index, weights=...) adds each multipole's weight into the
    # coarse node named by its index: a scatter-add over multipoles.
    for probe, source_legs in enumerate((
        2,
        2,
        1,
        0,
    )):
        for angular_bin, kernel in enumerate(operators[probe]):
            values = kernel*spin**source_legs
            lower = np.bincount(
                left,
                weights=values*(1.0-fraction),
                minlength=len(grid),
            )
            upper = np.bincount(
                left+1,
                weights=values*fraction,
                minlength=len(grid),
            )
            result[probe, angular_bin] = lower+upper
    return result


def project_connected(
    interface,  # compiled project exposing covariance_project_connected
    rows,  # int [nobservable,3] from observable_rows
    pair_window,  # float [nobservable,nradial], each W_A W_B, in (c/H0)^-2
    projected,  # float [4*ntheta,4*ntheta,nradial], in (c/H0)^9
    measure,  # float [nradial], dchi/(area*f_K^6), in (c/H0)^-5
):
    """Integrate all tomographic pairs after the shared angular transform.

    projected is [4*ntheta,4*ntheta,nradial], the angularly transformed
    matter trispectrum. Each covariance block weights it by W_A W_B W_C
    W_D dchi/(area*f_K^6).

    The C contraction integrates all bin-pair combinations for one pair of
    angular bins together, including crossed lens families. The wrapper
    distributes complete angular blocks over one thread team, retaining
    each radial sum's order. Symmetric entries are copied from one
    computation.

    Arguments:
        interface   = compiled project exposing covariance_project_connected.
        rows        = int [nobservable,3] from observable_rows.
        pair_window = float [nobservable,nradial], each W_A W_B, in (c/H0)^-2;
                      this already includes the linear lens biases.
        projected   = float [4*ntheta,4*ntheta,nradial], in (c/H0)^9.
        measure     = float [nradial], dchi/(area*f_K^6), in (c/H0)^-5.

    Returns:
        Dimensionless symmetric [nobservable*ntheta,nobservable*ntheta]
        cNG covariance, retaining the supplied signed contributions.
    """
    indices = np.asarray(rows)
    if (2 != indices.ndim or 3 != indices.shape[1]
            or not np.issubdtype(indices.dtype, np.integer)):
        raise ValueError("rows must be an integer [nobservable,3] array")
    probes = indices[:, 0]
    if np.any(0 > probes) or np.any(3 < probes):
        raise ValueError("row probe IDs must lie in 0..3")
    pair_window = np.ascontiguousarray(pair_window, dtype=float)
    projected = np.ascontiguousarray(projected, dtype=float)
    measure = np.asarray(measure, dtype=float)
    if (0 == len(probes) or 1 != measure.ndim or 0 == measure.size
            or pair_window.shape != (len(probes), measure.size)
            or 3 != projected.ndim or projected.shape[0] < 4 or projected.shape[0] % 4
            or projected.shape != (projected.shape[0], projected.shape[0], measure.size)):
        raise ValueError("Check the observable, four-probe angular and radial dimensions")
    for array in (pair_window, projected, measure):
        if not np.all(np.isfinite(array)):
            raise ValueError("Connected projection inputs must be finite")
    return interface.covariance_project_connected(
        probes=np.ascontiguousarray(probes, dtype=np.int32),
        pair_window=pair_window,
        projected=projected,
        measure=np.ascontiguousarray(measure),
    )


def _tree_ratio_geometry(coarse_ell, corner):
    """Return dimensionless log momenta and F2 kernels for each separation.

    Arguments:
      coarse_ell = multipoles uniform in ln(ell+1/2).
      corner = the shared positive 1+cos(theta) angular nodes.

    Returns:
      log10s[d,n] = log10(|K+Q|/K) and the tuple (r, A, A+B), where
      r[d] = Q/K for mode separation d, A = F2(k+q,-q) and B = F2(k+q,-k).
      On a uniform ln k grid, Q/K = exp((j-i)*step) depends only on
      separation j-i. Every shell uses the same tabulated ratio in both
      F2 and paired F3. At large Q/K, F3's negative ratio-squared term
      cancels a positive ratio-squared tree term; recomputing Q/K with
      different rounding would spoil that infrared cancellation.
    """
    _, step = log_multipole_grid(samples=coarse_ell)
    ratio = np.exp(step*np.arange(len(coarse_ell)))
    r = ratio[:, None]
    diff = r-1.0
    mu = corner-1.0
    # Express the projections and s^2 in units of the smaller mode.
    s2 = diff**2+2.0*r*corner
    projection_q = diff+corner
    projection_k = r*corner-diff
    square_diff = diff*(r+1.0)
    # Near Q=K and theta=pi, s^2 is small and separate large F2 terms
    # nearly cancel. Form A+B analytically, then C uses
    # G=A*(P_Q-P_K)+(A+B)*P_K; the small power difference is multiplied
    # before the sum, avoiding a subtraction of two large products.
    coeff_a = (-1.0/28.0-0.5*mu/r
               + ((2.0/7.0)*projection_q**2-0.25*square_diff)/s2)
    coeff_sum = (-1.0/14.0-0.5*mu*(r+1.0/r)
                 + (2.0/7.0)*(projection_q**2+projection_k**2)/s2)
    np.sqrt(s2, out=s2)
    np.log10(s2, out=s2)
    return s2, (ratio, coeff_a, coeff_sum)


def _matter_covariance_tables(
    interface,  # initialized project exposing covariance halo components
    settings,  # resolved halo integration controls and mnu
    geometry,  # float [4,nstate], rows a, chi, f_K, dchi; lengths in c/H0
    coarse_ell,  # positive float [nk] samples of the angular modes
    transform,  # float [ntransform,nk] compressed measurement operators
    mask,  # mask power from L = 0 through mask_ell_max
    keep_long_power=False,  # a distinct count footprint needs a second projection
    progress=None,  # optional callable receiving completed and total shells
):
    """Project shared matter trispectra and responses before catalog weights.

    A foreground shell has one matter trispectrum regardless of which
    galaxies, clusters or sources observe it. Contract its two multipole
    axes with the supplied angular/band operators here; catalog windows
    are applied afterwards. Reusing these tables avoids repeating the
    costly halo and perturbation-theory integrals for each observable pair.

    Arguments:
        interface  = initialized project exposing covariance halo components.
        settings   = resolved halo_mass_nquad, lnm_edges, tree_nquad,
                     tree_npanel and response_step integration controls; mnu
                     must be zero for this combined matter prescription.
        geometry   = float [4,nstate], rows a, chi, f_K, dchi; lengths in c/H0.
        coarse_ell = positive float [nk] samples of the angular modes.
        transform  = float [ntransform,nk] compressed measurement operators,
                     including the intended source-leg transfer factors.
        mask       = raw mask power starting at multipole zero.
        keep_long_power = retain all long modes for a second footprint.
        progress   = optional callable receiving completed and total shells.

    Returns:
        Dict with projected [ntransform,ntransform,nstate] trispectra in
        (c/H0)^9; response [ntransform,nstate] in (c/H0)^3; and
        variance [nstate] of the background in c/H0. long_power is
        [nstate,len(mask)] in (c/H0)^3 if requested and None otherwise. No
        file, catalog normalization or matrix-positivity repair is applied.
    """
    if 0.0 != settings["mnu"]:
        raise ValueError("matter covariance tables require mnu=0")
    if (isinstance(settings["response_step"], (bool, np.bool_))
            or not np.isfinite(settings["response_step"]) or 0 >= settings["response_step"]):
        raise ValueError("response_step must be finite and positive")
    # Output tables, filled one radial shell (node) at a time below.
    nnode = geometry.shape[1]
    projected = np.empty((
        len(transform),
        len(transform),
        nnode,
    ))
    response = np.empty((len(transform), nnode))
    mask_nell = len(mask)
    variance = np.empty(nnode)
    long_power = np.empty((nnode, mask_nell)) if keep_long_power else None

    # The tree terms depend on the angle only through 1+cos(theta), which
    # angular_rule returns as corner; the angles themselves go unused.
    (
        unused,
        angle_weight,
        corner,
    ) = angular_rule(
        nquad=settings["tree_nquad"],
        npanel=settings["tree_npanel"],
        interface=interface,
    )
    # (first, second) list the K<=Q pairs of the upper triangle row by row,
    # the pair order of the C halo moments.
    first, second = np.triu_indices(n=len(coarse_ell))
    # K,Q both scale as 1/f_K along a Limber shell. Build the angular
    # geometry once in multipole units, then rescale at each radial node.
    # |K+Q|^2 = (K-Q)^2+2KQ(1+cos theta) keeps precision when K and Q are
    # nearly opposite; corner holds 1+cos theta from angular_rule.
    modes = coarse_ell+0.5
    # The common grid is uniform in ln(ell+1/2). The internal
    # wavenumber divided by K therefore depends on j-i and angle only.
    # The full-grid reader remains available to notebook interfaces.
    ratio_reader = getattr(interface, "covariance_tree_averages_ratio", None)
    # The production batch interface consumes compact mode axes. Older
    # interfaces and the owning notebook backend retain the per-shell
    # ratio or absolute-log paths.
    ratio_batch_reader = getattr(interface, "covariance_tree_averages_ratio_batch", None)
    tree_options = {}
    if ratio_reader is None:
        tree_average = interface.covariance_tree_averages_logk
        left, right = modes[first], modes[second]
        log_magnitude = 2*left[:, None]*right[:, None]*corner
        log_magnitude += (left[:, None]-right[:, None])**2
        np.sqrt(log_magnitude, out=log_magnitude)
        np.log10(log_magnitude, out=log_magnitude)
    else:
        tree_average = ratio_reader
        log_magnitude, ratio_geometry = _tree_ratio_geometry(
            coarse_ell=coarse_ell, corner=corner,
        )
        tree_options["ratio_geometry"] = ratio_geometry
    # covariance_project(left, right, weight) returns left*diag(weight)*right^T;
    # unit weights reduce it to the plain contraction left*right^T.
    unit_weight = np.ones(len(coarse_ell))
    step = settings["response_step"]
    with np.errstate(over="ignore", under="ignore"):
        shift = np.exp([-step, step])
    if not np.all(np.isfinite(shift)) or 0 >= shift[0]:
        raise ValueError("response_step gives invalid wavenumber offsets")

    # diagonal holds the positions of the K=Q pairs in (first, second); the
    # response reads the halo moments there. mask_modes is L+1/2 for each
    # footprint multipole L, giving the Limber wavenumber (L+1/2)/f_K.
    diagonal = np.flatnonzero(first == second)
    mask_modes = np.arange(mask_nell)+0.5

    # Halos at different distances have independent mass integrals. A
    # small group of shells shares the mass rule and gives OpenMP enough
    # independent (a,k) rows to occupy eight workers. Only eight shells
    # are held at once, rather than the entire refined radial grid.
    # This grouping changes scheduling only, never the integration nodes.
    lnm_edges = _mass_grid(settings["lnm_edges"])
    batch_size = 8
    for begin in range(
        0,
        nnode,
        batch_size,
    ):
        end = min(begin+batch_size, nnode)
        scale_factor = geometry[0, begin:end].copy()
        # Only the variance survives the batch for a common footprint.
        # Each power row uses its own scale factor, including in the
        # partial last batch.
        if keep_long_power:
            power = long_power[begin:end]
        else:
            power = np.empty((end-begin, mask_nell))
        # wave[row, i] = (ell_i+1/2)/f_K for shell begin+row: the None axes
        # broadcast the [nk] modes against the batch's distances, [nbatch,nk].
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            wave = modes[None, :]/geometry[2, begin:end, None]
            shifted_k = wave[:, :, None]*shift
        if np.any(shifted_k <= 0) or not np.all(np.isfinite(shifted_k)):
            raise ValueError("Shifted halo wavenumbers must be positive and finite")
        single, moments = interface.covariance_halo_moments(
            a=scale_factor,
            k=wave,
            lnm_edges=lnm_edges,
            nquad=settings["halo_mass_nquad"],
        )

        # The logarithmic slope of I11^2 P needs two displaced k values.
        # Keep all of them on their parent shell's row so the mass function,
        # bias and concentration are evaluated once per shell. Pair moments
        # belong to the central k grid above; they are not used here.
        # shifted_k is [nbatch,nk,2]: k*exp(-step) and k*exp(+step) on the
        # last axis. reshape(end-begin, -1) lays each shell's 2*nk values in
        # one row for the C call; the result is folded back to that shape.
        shifted_single, unused = interface.covariance_halo_moments(
            a=scale_factor,
            k=shifted_k.reshape(end-begin, -1),
            lnm_edges=lnm_edges,
            nquad=settings["halo_mass_nquad"],
            pair_moments=False,
        )
        shifted_single = shifted_single.reshape(shifted_k.shape)

        # The relative geometry is shared by the batch, but the linear
        # spectrum and its redshift-interpolated table are distinct for
        # every shell. Preserve the original physical-k power reader.
        if ratio_reader is not None and ratio_batch_reader is not None:
            linear_batch = np.stack([
                interface.covariance_power(a=a, k=k, linear=True)
                for a, k in zip(scale_factor, wave)
            ])
            angular_batch = ratio_batch_reader(
                a=scale_factor,
                k=np.ascontiguousarray(wave),
                pk=linear_batch,
                corner=corner,
                weight=angle_weight,
                log10s=log_magnitude,
                shift=0.0,
                **tree_options,
            )
        else:
            linear_batch = angular_batch = None

        # A fixed multipole samples k=(ell+1/2)/f_K. Its tree terms are
        # ready in angular_batch when the production reader supports it.
        # Every subsequent halo and radial projection retains its original
        # one-shell ordering.
        for row, node in enumerate(range(begin, end)):
            a = scale_factor[row]
            distance = geometry[2, node]
            k = wave[row]

            # Tree-level terms couple the two external wavevectors through
            # P(|K+Q|). Reuse the common relative-angle geometry from above,
            # changing only its physical length scale at this distance.
            if linear_batch is None:
                linear = interface.covariance_power(a=a, k=k, linear=True)
            else:
                linear = linear_batch[row]
            # pk is [2,npair]: P(K) and P(Q) for every upper-triangle pair.
            pk = np.array([linear[first], linear[second]])
            if angular_batch is None:
                # Ratio rows recover the scale from the first physical k.
                # Adding -log10(f_K) again would apply the distance twice.
                angular = tree_average(
                    k=np.array([k[first], k[second]]),
                    pk=pk,
                    corner=corner,
                    weight=angle_weight,
                    a=a,
                    log10s=log_magnitude,
                    shift=-np.log10(distance) if ratio_reader is None else 0.0,
                    **tree_options,
                )
            else:
                angular = angular_batch[row]
            terms = interface.covariance_halo_trispectrum(
                pk=pk,
                i11=np.array([single[row, first], single[row, second]]),
                moments=np.ascontiguousarray(moments[:, row]),
                tree=angular,
            )

            # Both axes use the same matter field, so T(K,Q)=T(Q,K).
            # Expand the triangular table, then contract one axis at a time.
            trispectrum = np.empty((len(k), len(k)))
            total = np.sum(terms, axis=0)
            trispectrum[first, second] = total
            trispectrum[second, first] = total
            half = interface.covariance_project(
                left=transform,
                right=trispectrum,
                weight=unit_weight,
            )
            projected[:, :, node] = interface.covariance_project(
                left=half,
                right=transform,
                weight=unit_weight,
            )

            # Centered difference: d ln(I11^2 P)/d ln k is the log ratio of
            # the samples at k*exp(+step) and k*exp(-step), divided by their
            # logarithmic separation of twice the step.
            shifted_power = interface.covariance_power(
                a=a,
                k=shifted_k[row],
                linear=True,
            )
            two_halo = shifted_single[row]**2*shifted_power
            slope = _two_halo_slope(two_halo=two_halo, step=settings["response_step"])

            # The halo model predicts the fractional response to background
            # density. Transfer that fraction to the chosen nonlinear power;
            # this defines the stated SSC approximation, not a tidal response.
            #
            # Input rows: P_lin, P_target, I11, I02(k,k) and I12(k,k) (moment
            # roles 0 and 1 on the K=Q diagonal), then the slope of the
            # two-halo power P_2h=I11^2 P_lin. Takada & Hu corrected Eq. 44
            # sets the coefficients 47/21 and 1/3:
            #   68/21-(1/3)dln(k^3 P_2h)/dlnk = 47/21-(1/3)dlnP_2h/dlnk.
            target = interface.covariance_power(
                a=a,
                k=k,
                linear=False,
            )
            dimensional = interface.covariance_halo_response(
                inputs=np.array(
                    [
                        linear,
                        target,
                        single[row],
                        moments[0, row, diagonal],
                        moments[1, row, diagonal],
                        slope,
                    ],
                ),
                growth_coefficient=47.0/21.0,
                dilation_coefficient=1.0/3.0,
                fractional=True,
            )[1]
            response[:, node] = interface.covariance_project(
                left=transform,
                right=np.ascontiguousarray(dimensional[None, :], dtype=float),
                weight=unit_weight,
            )[:, 0]

            # The footprint weights much longer wavelengths than the measured
            # angular bins. Its background variance uses linear matter power.
            power[row] = interface.covariance_power(
                a=a,
                k=mask_modes/distance,
                linear=True,
            )
            # Report every 32nd shell, which keeps the progress output short.
            if progress is not None and 0 == node % 32:
                progress(node+1, nnode)
        variance[begin:end] = interface.covariance_ssc_mask_variance(
            mask_cl=mask,
            area_sr=settings["area_sr"],
            distance=np.ascontiguousarray(geometry[2, begin:end]),
            power=power,
        )
    return {
        "variance": variance,
        "projected": projected,
        "response": response,
        "long_power": long_power,
    }


def realspace_covariance(
    interface,  # initialized project interface
    settings,  # resolved survey/integration mapping
    rows,  # int32 [nobservable,3], (probe,A,B) from observable_rows
    noise,  # float64 [nfield], independent observed white-noise powers
    progress=None,  # optional callable taking (stage, elapsed_seconds)
):
    """Compute angular-bin G, SSC, cNG and total covariances.

    Arguments:
        interface = initialized project interface.
        settings  = resolved survey/integration mapping, documented in
                    _survey_covariance; edges_rad contains common angular edges.
        rows      = int32 [nobservable,3], (probe,A,B) from observable_rows.
        noise     = float64 [nfield], independent observed white-noise powers.
        progress  = optional callable taking (stage, elapsed_seconds).

    Returns:
        Owned component/total matrices with angular bins inside each row,
        mean signals, geometry and stage times; see _survey_covariance.
        No files or likelihood covariance are changed.
    """
    return _survey_covariance(
        interface=interface,
        settings=settings,
        rows=rows,
        noise=noise,
        progress=progress,
        space="real",
    )


def fourier_covariance(
    interface,  # initialized project interface
    settings,  # resolved survey and numerical covariance settings
    rows,  # int32 [nobservable,3], (type,A,B)
    noise,  # float64 [nfield], independent observed white-noise powers
    progress=None,  # optional callable taking (stage, elapsed_seconds)
):
    """Compute E-mode bandpower G, SSC, cNG and total covariances.

    The supplied mean spectra use the core Fourier shear normalization.
    The extra factor that matches Cocoa's real-space transform is absent;
    the same Fourier normalization enters G, SSC and cNG, once per leg.

    The same matter trispectrum and background response used in angular
    space are averaged over integer multipoles in each band. Each weight
    is proportional to 2*ell+1, the number of harmonic modes. White noise
    belongs to the finite band sum; no angular pair-area term is added.

    Arguments:
        interface = initialized project interface.
        settings  = common resolved mapping plus int32 band_first and band_last
                    arrays with inclusive integer band endpoints >= 2. Bands may
                    overlap. Their endpoints are scientific choices, held fixed
                    under interpolation and quadrature refinements.
        rows      = int32 [nobservable,3], (type,A,B). Type 0 is shear E-E, 2
                    galaxy-E and 3 galaxy-galaxy. Do not include xi- rows: an
                    E-mode spectrum supplies both real-space shear correlations.
        noise     = float64 [nfield], independent observed white-noise powers.
        progress  = optional callable taking (stage, elapsed_seconds).

    Returns:
        The same dict as realspace_covariance, with bands innermost.
        pair_area_sr2 is an empty array because it has no Fourier role.
        No files or likelihood covariance are changed.
    """
    return _survey_covariance(
        interface=interface,
        settings=settings,
        rows=rows,
        noise=noise,
        progress=progress,
        space="fourier",
    )


def _check_observable_field_types(rows, nlens, nsource):
    """Reject probe rows whose field legs have the wrong spin type.

    Arguments:
      rows = integer [nrow,3] probe and ordered field IDs.
      nlens = number of leading lens fields.
      nsource = number of following shear fields.

    Returns:
      Nothing; raises ValueError for an incompatible probe/field row.
    """
    source = (rows[:, 1:] >= nlens)
    probes = rows[:, 0]
    shear = (0 == probes) | (1 == probes)
    gammat = 2 == probes
    galaxy = 3 == probes
    bad = ((shear & ~np.all(source, axis=1))
           | (gammat & (source[:, 0] | ~source[:, 1]))
           | (galaxy & np.any(source, axis=1))
           | np.any(rows[:, 1:] >= nlens+nsource, axis=1))
    if np.any(bad):
        raise ValueError(
            "observable rows assign lens or source fields to the wrong probe"
        )


def _survey_covariance(
    interface,  # project interface with cosmology and catalogs initialized
    settings,  # resolved integration and physical choices
    rows,  # int32 [nobservable,3] from observable_rows(...)
    noise,  # float [nlens+nsource] white powers from noise_powers(...)
    progress,  # optional callable receiving a stage name and elapsed seconds
    space,  # "real" for spin angular bins, "fourier" for integer bands
):
    """Compute separate G, SSC and cNG matrices and return elapsed stages.

    Arguments:
        interface = project interface with cosmology and catalogs initialized.
        settings  = resolved integration and physical choices: ell_max,
                    mask_ell_max = signal and footprint multipole cutoffs;
                    ng_ell = supplied samples uniform in ln(ell+1/2); a_edges,
                    radial_nquad = scale-factor panels and GL nodes/panel;
                    limber_nquad = Gaussian radial nodes per panel when
                    supplied, otherwise radial_nquad;
                    nwindow = uniform-a samples for cumulative lensing
                    efficiencies; angle_nquad = GL nodes within each observed
                    angular bin; lnm_edges, halo_mass_nquad = ln(M/[Msun/h])
                    panels and GL rule; tree_nquad, tree_npanel =
                    relative-wavevector angular rule; response_step = centered
                    finite-difference step in ln(k); area_sr, edges_rad = common
                    footprint area and angular-bin edges; mnu = initialized
                    neutrino mass in eV, which must be zero; gaussian = optional
                    model resolved by forecast.gaussian_model; without it the
                    Gaussian spectra are zero-IA Limber; nonlimber_lmax,
                    nonlimber_nchi = non-Limber cutoff and log-distance samples,
                    read only when gaussian nonlimber is true;
                    gaussian.nonlimber_lowrank_rank=1..16 replaces gg with
                    nonlinear SVD through that cutoff, while zero or absent
                    keeps FKEM; bias2, bias_s2 =
                    optional per-lens-bin quadratic and tidal biases (default
                    zero); nonzero values add their one-loop terms to the
                    Gaussian spectra and the returned signal, never to SSC/cNG;
                    band_first, band_last = Fourier bands, see
                    fourier_covariance.
        rows      = int32 [nobservable,3] from observable_rows(...).
        noise     = float [nlens+nsource] white powers from noise_powers(...).
        progress  = optional callable receiving a stage name and elapsed
                    seconds.
        space     = "real" for spin angular bins, "fourier" for integer bands.

    Returns:
        dict with these entries, where ndata=nobservable*nbin and
        distances have units c/H0:
          - gaussian, ssc, cng and total: [ndata,ndata] dimensionless
            matrices;
          - signal [nobservable,nbin]: the measured mean from the Gaussian
            spectra, including IA, one-loop bias, non-Limber and (real
            space) TATT B-mode terms when selected;
          - ssc_normalization_signal [nobservable,nbin]: the zero-IA
            Limber mean that the SSC survey-mean subtraction uses;
          - rows; coarse_ell; the radial geometry [4,nradial]
            (a,chi,f_K,dchi); pair_area_sr2 [nbin]; and stages_s, the
            elapsed times.
        The function writes no files and repairs no modes.

    Returned arrays order observables first, then angular bins or bands.
    Times include Python preparation, core workspaces and cold table builds;
    CAMB/initialization, diagnostic eigenproblems and file writing are outside
    this function. No shared table is recomputed inside a tomographic block.

    Raises:
        ValueError for any of these inputs:
          - nonzero mnu, or a response_step that is not finite and
            positive;
          - malformed rows or bands, or xi- rows in Fourier space;
          - nonzero lens magnification, or noise or field IDs that do not
            match the initialized fields;
          - a supplied settings['gaussian'] mapping that omits its rsd,
            nonlimber or ia entry; the message lists the missing keys.
    """
    # The halo matter model is defined only for mnu=0, and the centered
    # response derivative needs a positive step.
    if 0.0 != settings["mnu"]:
        raise ValueError("the full halo matter model currently requires mnu=0")
    if (isinstance(settings["response_step"], (bool, np.bool_))
            or not np.isfinite(settings["response_step"]) or 0 >= settings["response_step"]):
        raise ValueError("response_step must be finite and positive")
    model = _survey_gaussian(settings)
    # Rows are integer (probe,A,B) triplets. Fourier space has no xi- row:
    # one E-mode spectrum already supplies both real-space shear correlations.
    noise = np.asarray(noise, dtype=float)
    if 1 != noise.ndim or 0 == noise.size or np.any(noise < 0) or not np.all(np.isfinite(noise)):
        raise ValueError("Noise must be a nonempty finite vector of nonnegative powers")
    noise = np.ascontiguousarray(noise)
    if "real" == space:
        edges_rad = np.asarray(settings["edges_rad"], dtype=float)
        if (1 != edges_rad.ndim or edges_rad.size < 2 or not np.all(np.isfinite(edges_rad))
                or np.any(np.diff(edges_rad) <= 0) or edges_rad[0] < 0 or edges_rad[-1] > np.pi):
            raise ValueError("edges_rad must increase within [0, pi]")
        edges_rad = np.ascontiguousarray(edges_rad)
    rows = np.asarray(rows)
    if 2 != rows.ndim or 0 == len(rows) or 3 != rows.shape[1] or rows.dtype.kind not in "iu":
        raise ValueError("rows must contain integer (probe,A,B) triplets")
    if "fourier" == space and np.any(1 == rows[:, 0]):
        raise ValueError("Fourier rows must omit xi-: retain E-E only once")
    if np.any(0 > rows) or np.any(3 < rows[:, 0]):
        raise ValueError("field IDs must be nonnegative and probe IDs in 0..3")

    rank = model.get("nonlimber_lowrank_rank", 0)
    if 0 < rank:
        if not model.get("nonlimber", False):
            raise ValueError("gaussian.nonlimber_lowrank_rank requires gaussian.nonlimber=true")
        if model.get("rsd", False) or has_oneloop_bias(settings):
            raise ValueError("gaussian.nonlimber_lowrank_rank requires rsd=false and zero one-loop bias")
        if 2 > settings["nonlimber_lmax"]:
            raise ValueError("gaussian.nonlimber_lowrank_rank requires nonlimber_lmax>=2")

    # Stage timing. checkpoint is a closure: it reads started, stages and
    # progress from this function, stores one stage's own duration, and
    # reports the time elapsed since assembly began.
    started = time.perf_counter()
    stages = {}

    def checkpoint(
        name,  # covariance stage reported to the progress callback
        since,  # start time of this covariance stage
    ):
        """Record a completed stage and report time since assembly began."""
        stages[name] = time.perf_counter()-since
        if progress is not None:
            progress(name, time.perf_counter()-started)

    # --- 1. Common radial windows and all crossed angular spectra ---

    # Gaussian Wick products need field pairs that never appear as measured
    # observables. Building one complete snapshot keeps these correlations
    # consistent across every covariance block.
    ell_max = settings["ell_max"]
    if "fourier" == space:
        # Unlike a real-space transform, a measured band ends at a fixed
        # multipole. Refinement must not change which modes it measures.
        first_band, last_band = _fourier_bands(settings)
        ell_max = int(np.max(last_band))

    if 2 > ell_max:
        raise ValueError("ell_max must be at least 2")

    # Two multipole grids: the coarse non-Gaussian nodes through the first
    # one at or above ell_max, and every integer multipole 2..ell_max for
    # the Gaussian and mean-signal sums.
    coarse_ell = non_gaussian_multipoles(samples=settings["ng_ell"], ell_max=ell_max)
    ell = np.arange(
        2,
        ell_max+1,
        dtype=float,
    )

    # Zero-IA Limber spectra of every field pair, with the radial geometry
    # [4,nradial] and the base windows [3,nfield,nradial]: density, lensing
    # (magnification for lens fields) and signed NLA.
    snapshot = limber_spectra(
        interface=interface,
        ell=ell,
        a_edges=settings["a_edges"],
        nquad=settings["radial_nquad"],
        nwindow=settings["nwindow"],
        include_ia=False,
        include_rsd=False,
        linear=False,
    )
    geometry = snapshot["geometry"]
    base = snapshot["windows"]
    nlens = snapshot["nlens"]
    _check_observable_field_types(rows, nlens, base.shape[1]-nlens)

    # SSC and cNG below give each lens field its density window only, so a
    # nonzero lens magnification window is rejected. Noise and row field
    # IDs must address the fields the interface was initialized with.
    if np.any(0.0 != base[1, :nlens]):
        raise ValueError("this separable survey assembly needs zero magnification")
    if len(noise) != base.shape[1]:
        raise ValueError("noise count must match the initialized field count")
    if np.any(rows[:, 1:] >= base.shape[1]):
        raise ValueError("an observable field ID exceeds the initialized count")

    # SSC/cNG use this zero-IA Limber snapshot: its windows and, for the
    # SSC survey-mean subtraction, its spectra. Gaussian spectra below are
    # a separate snapshot; changing their IA or radial-mode treatment must
    # not alter the SSC mean-subtraction signal.
    lensing_spectra = snapshot["spectra"]

    # Settings without a gaussian entry use zero-IA Limber Gaussian spectra,
    # without redshift-space distortions.
    rsd = model["rsd"]
    # One-loop galaxy bias in the Gaussian spectra: on when any lens bin has
    # a nonzero quadratic or tidal bias (initialize_forecast installed them
    # in the core). The C code adds the Limber one-loop terms to every
    # spectrum with a lens field; the SSC snapshot above keeps linear bias.
    oneloop = has_oneloop_bias(settings)
    gaussian_nquad = settings.get("limber_nquad", settings["radial_nquad"])
    if ("none" != model["ia"] or rsd or oneloop
            or gaussian_nquad != settings["radial_nquad"]):
        snapshot = limber_spectra(
            interface=interface,
            ell=ell,
            a_edges=settings["a_edges"],
            nquad=gaussian_nquad,
            nwindow=settings["nwindow"],
            include_ia="none" != model["ia"],
            include_rsd=rsd,
            linear=False,
            include_oneloop=oneloop,
        )
    # Only a common Limber calculation aliases the two cubes. Keep
    # that shared storage, saving the low multipoles before replacing
    # them in the Gaussian signal. SSC always uses the Limber values.
    signal = snapshot["spectra"]
    common = signal is lensing_spectra
    limber_low = None
    if model["nonlimber"]:
        # Recompute multipoles through the cutoff with the non-Limber
        # correction (exact minus Limber, linear power) on galaxy-galaxy
        # and galaxy-shear pairs; shear-shear and higher ell stay Limber.
        # The correction stays linear, so one-loop terms enter through
        # their Limber projection only. The keyword is passed only when
        # requested, as in limber_spectra.
        cutoff = min(settings["nonlimber_lmax"], ell_max)
        selected = ell <= cutoff
        options = {}
        if oneloop:
            options["include_oneloop"] = True
        if 0 < rank:
            options["nonlimber_lowrank_rank"] = rank
        low = interface.covariance_spectra(
            ell=ell[selected],
            a_edges=np.ascontiguousarray(settings["a_edges"], dtype=float),
            nquad=gaussian_nquad,
            nwindow=settings["nwindow"],
            include_ia="none" != model["ia"],
            include_rsd=rsd,
            linear=False,
            nonlimber_lmax=cutoff,
            nonlimber_nchi=settings["nonlimber_nchi"],
            **options,
        )
        if common:
            limber_low = signal[selected]
        signal[selected] = low["spectra"]
        del low

    # limber_spectra builds owned C-order cubes. Convert each distinct
    # array once. The Fourier band powers use the unscaled spectra.
    b_signal = snapshot.get("b_spectra")
    source_factor = None
    if "real" == space:
        _scale_source_legs(signal, ell=ell, nlens=nlens)
        if not common:
            _scale_source_legs(lensing_spectra, ell=ell, nlens=nlens)
        if limber_low is not None:
            _scale_source_legs(limber_low, ell=ell[:len(limber_low)], nlens=nlens)
        if b_signal is not None:
            _scale_source_legs(b_signal, ell=ell, nlens=nlens)
    else:
        source_factor = np.sqrt((ell-1)*ell*(ell+1)*(ell+2))/(ell+0.5)**2
    del snapshot
    checkpoint("all_pairs_gaussian_spectra", started)

    # --- 2. Measurement operators and the common survey footprint ---

    # Real-space white noise extends above any finite ell cutoff, so its
    # pair-count term is analytic. A Fourier band instead includes exactly
    # the modes between its endpoints; its noise uses that finite sum.
    tick = time.perf_counter()
    # mask = the raw mask power C_L, L = 0..mask_ell_max, in sr^2: the
    # survey's own mask spectrum when mask_cl is given (zero-padded to
    # mask_ell_max), else the spectrum of a spherical cap of area area_sr.
    # SSC and the real-space noise pair areas below both read it.
    mask = footprint_mask(
        area_sr=settings["area_sr"],
        ell_max=settings["mask_ell_max"],
        mask_cl=settings.get("mask_cl"),
    )
    # Fourier space keeps this empty array: it has no pair-area term.
    pair_area = np.empty(0)
    if "real" == space:
        # Bin-averaged spin kernels [4,nbin,ell_max+1] for xi+, xi-, gamma_t
        # and w, with columns ell = 0..ell_max.
        operators = interface.covariance_realspace_operator(
            edges_rad=edges_rad,
            ell_max=ell_max,
            nquad=settings["angle_nquad"],
        )

        # pair_area [nbin] in sr^2: per angular bin, the number of galaxy
        # pairs the footprint holds divided by the product of the two
        # densities; the shape and shot noise of the Gaussian term divide by
        # it. Two sources, one per branch:
        if settings.get("mask_pair_correlation") is None:
            # From the mask spectrum: the same kernels up to the mask
            # cutoff mask_ell_max; the scalar w kernel, slot 3, weights the
            # raw mask power in the pair-area integral.
            mask_operator = interface.covariance_realspace_operator(
                edges_rad=edges_rad,
                ell_max=settings["mask_ell_max"],
                nquad=settings["angle_nquad"],
            )
            pair_area = interface.covariance_mask_pair_area(
                edges_rad=edges_rad,
                mask_cl=mask,
                area_sr=settings["area_sr"],
                scalar_kernel=np.ascontiguousarray(mask_operator[3]),
            )
            del mask_operator
        else:
            # From the measured mask correlation w_W per bin (one number
            # per angular bin, measured from pair counts), used directly.
            # A mask spectrum from a pixelized map may not resolve holes
            # smaller than its pixels (masked bright stars, for example),
            # so the pair areas are not reconstructed from it here.
            pair_area = correlation_pair_area(
                area_sr=settings["area_sr"],
                edges_rad=edges_rad,
                correlation=settings["mask_pair_correlation"],
            )

        # Dropping columns ell=0 and 1 aligns the kernels with ell = 2..ell_max.
        kernels = np.ascontiguousarray(operators[:, :, 2:])
        del operators
    else:
        bands = interface.covariance_bandpower_operator(
            first=np.ascontiguousarray(first_band, dtype=np.int32),
            last=np.ascontiguousarray(last_band, dtype=np.int32),
            ell_min=2,
            nell=len(ell),
        )
        # All Fourier fields use the same band average. Keep four operator
        # slots so the common SSC/cNG projection can attach two, one or no
        # shear transfer factors to E-E, galaxy-E and galaxy density. Slot 1,
        # the real-space xi- position, stays unused in Fourier space.
        # bands[None, :, :] adds a leading axis; np.repeat copies the band
        # operator into each slot, giving [4,nband,nell].
        kernels = np.repeat(
            bands[None, :, :],
            repeats=4,
            axis=0,
        )

    # nbin counts angular bins or bands per observable row; the data vector
    # holds nbin consecutive entries for each row.
    nbin = kernels.shape[1]
    ndata = len(rows)*nbin
    checkpoint("angular_and_mask_geometry", tick)

    # --- 3. Gaussian covariance and the observable mean signals ---

    # A block covariance needs crossed spectra, including lens cross bins
    # absent from the data vector. The snapshot retains that full matrix.
    tick = time.perf_counter()
    if "real" == space:
        gaussian = interface.covariance_gaussian_real(
            spectra=signal,
            noise=noise,
            rows=np.ascontiguousarray(rows, dtype=np.int32),
            operators=kernels,
            ell_min=2,
            area_sr=settings["area_sr"],
            pair_area_sr2=pair_area,
            b_spectra=(
                None if b_signal is None else np.ascontiguousarray(b_signal)
            ),
        )
    else:
        # Every Fourier observable uses the same band operator, so each row
        # contributes only its field pair (A,B).
        gaussian = interface.covariance_gaussian_fourier(
            spectra=signal,
            noise=noise,
            pairs=np.ascontiguousarray(rows[:, 1:], dtype=np.int32),
            operators=bands,
            ell_min=2,
            area_sr=settings["area_sr"],
        )
    checkpoint("gaussian_blocks", tick)

    # The SSC mean subtraction uses the full projected signal of each
    # measured observable, rather than its local radial integrand. The
    # reported mean signal instead projects the Gaussian spectra.
    tick = time.perf_counter()
    observable_signal = np.empty((len(rows), nbin))
    gaussian_signal = np.empty_like(observable_signal)

    # Rows of one probe share one angular kernel, so each probe takes one
    # projection call. selected holds the positions of that probe's rows,
    # and fields their (A,B) pairs as [nrow,2].
    for probe in range(4):
        selected = np.flatnonzero(rows[:, 0] == probe)
        if 0 == len(selected):
            continue
        fields = rows[selected, 1:]
        # Paired index arrays pick C_AB(ell) for each selected (A,B) row;
        # the transpose gives [nrow,nell] for the projection.
        first, second = fields.T
        # Integer indexing copies the selected spectra, so the adjustments
        # below cannot modify the full cube or a later probe's projection.
        power = np.ascontiguousarray(signal[:, first, second].T)
        include_b = b_signal is not None and "real" == space and probe in (0, 1)
        if include_b:
            sign = 1.0 if 0 == probe else -1.0
            power += sign*b_signal[:, first, second].T
        gaussian_signal[selected] = interface.covariance_project(
            left=power,
            right=kernels[probe],
            weight=np.ones(len(ell)),
        )
        if common and limber_low is None and not include_b:
            observable_signal[selected] = gaussian_signal[selected]
        else:
            if not common or include_b:
                power = np.ascontiguousarray(lensing_spectra[:, first, second].T)
            if limber_low is not None:
                power[:, :len(limber_low)] = limber_low[:, first, second].T
            observable_signal[selected] = interface.covariance_project(
                left=power,
                right=kernels[probe],
                weight=np.ones(len(ell)),
            )
        del power
    del signal, lensing_spectra, b_signal, limber_low
    checkpoint("observable_signal", tick)

    # --- 4. Shared matter trispectrum and response at each radial shell ---

    # The matter calculation is independent of the observed catalog pair.
    # Project its angular dependence once per shell; catalog windows enter
    # only in the final radial sums. This avoids repeating expensive halo
    # integrations for thousands of observable pairs.
    tick = time.perf_counter()
    compressed = compress_operators(
        operators=kernels,
        ell=ell,
        coarse_ell=coarse_ell,
        source_factor=source_factor,
    )
    # Rows are probe-major with angular bins inside: the 4*nbin axis order
    # that project_connected expects.
    del kernels
    transform = compressed.reshape(4*nbin, -1)

    # A closure over progress and started: each completed shell count is
    # reported as a stage with the survey's total elapsed time.
    def report_matter(
        completed,  # number of covariance terms already evaluated
        total,  # total number of covariance terms requested
    ):
        """Translate shared-table progress into the survey's elapsed time."""
        if progress is not None:
            progress(f"Matter shell {completed}/{total}", time.perf_counter()-started)

    matter = _matter_covariance_tables(
        interface=interface,
        settings=settings,
        geometry=geometry,
        coarse_ell=coarse_ell,
        transform=transform,
        mask=mask,
        progress=report_matter,
    )
    projected = matter["projected"]
    response = matter["response"]
    nnode = geometry.shape[1]
    checkpoint("shared_halo_response_and_trispectrum", tick)

    # --- 5. Catalog weights, survey-mean response, and all radial blocks ---

    # Lenses contribute b*n and sources contribute lensing efficiency.
    # Normalizing galaxy density by its observed survey mean subtracts
    # (U_A+U_B)*C_AB from its response to a background density fluctuation.
    # A lens U equals its window b*n, the radial weight of its mean count.
    # Shear has no galaxy-count normalization, so its U is zero.
    tick = time.perf_counter()
    # windows [nfield,nradial]: density rows for lenses, lensing rows for
    # sources. Indexing it with rows[:, 1] and rows[:, 2] gives each row's
    # W_A and W_B, so pair_window and pair_mean are [nobservable,nradial].
    windows = np.concatenate((base[0, :nlens], base[1, nlens:]))
    pair_window = windows[rows[:, 1]]*windows[rows[:, 2]]
    mean = np.zeros_like(windows)
    mean[:nlens] = base[0, :nlens]
    pair_mean = mean[rows[:, 1]]+mean[rows[:, 2]]

    # shell [ndata,nnode], bins inside observables, at each radial node:
    # Phi_AB = W_A W_B (dP/d delta_b)/f_K^2 - (U_A+U_B) C_AB.
    response = response.reshape(
        4,
        nbin,
        nnode,
    )
    # response[rows[:, 0]] keeps each observable's probe sign and shape,
    # [nobservable,nbin,nnode]. Pair windows weight the halo response;
    # U_A+U_B subtracts the galaxy-count normalization of the mean.
    # Neither factor is replaced by its absolute value.
    shell = pair_window[:, None, :]*response[rows[:, 0]]/geometry[2]**2
    shell -= pair_mean[:, None, :]*observable_signal[:, :, None]
    shell = shell.reshape(ndata, nnode)

    # sigma_b^2 at each node: the footprint's long-mode background variance
    # from linear power. Its unit is length, because it multiplies a radial
    # delta.
    variance = matter["variance"]

    # Shared responses on both sides with positive radial weights
    # dchi*sigma_b^2 form a weighted outer product. Keeping every cross-bin
    # entry preserves that positive semidefinite SSC construction before
    # the separate cNG term is added.
    ssc = interface.covariance_project(
        left=shell,
        right=shell,
        weight=geometry[3]*variance,
    )
    # The projection rounds the (i,j) and (j,i) sums separately; copying
    # the upper triangle onto the lower one makes ssc exactly symmetric.
    _mirror_upper(ssc)
    cng = project_connected(
        interface=interface,
        rows=rows,
        pair_window=pair_window,
        projected=projected,
        measure=geometry[3]/(geometry[2]**6*settings["area_sr"]),
    )
    checkpoint("ssc_and_connected_projection", tick)
    total = gaussian+ssc
    total += cng
    checkpoint("total", started)
    return {
        "gaussian": gaussian,
        "ssc": ssc,
        "cng": cng,
        "total": total,
        "rows": rows,
        "geometry": geometry,
        "coarse_ell": coarse_ell,
        "pair_area_sr2": pair_area,
        "signal": gaussian_signal,
        "ssc_normalization_signal": observable_signal,
        "stages_s": stages,
    }
