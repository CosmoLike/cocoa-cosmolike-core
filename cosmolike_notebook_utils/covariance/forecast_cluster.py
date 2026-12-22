"""Assemble a real-space cluster 6x2pt+N forecast under a limited halo model.

How to read this module
-----------------------

The module computes the joint covariance of six two-point families and
the cluster counts N. Start at compute_forecast: its numbered steps build
the spectra of every field pair, the Gaussian blocks, the shared matter
tables, the SSC and cNG of all rows and counts, and the Y localization.
Read the helpers in the order the steps call them.

  compute_forecast        the joint forecast, in steps 0 to 5
  _joint_limber           step 1: geometry, windows, catalogs, spectra
  selected_windows        cluster densities and normalized windows
  all_pairs_spectra       every cluster cross spectrum
  observable_layout       measured rows and the positions of the counts
  _own_profile_response   step 3: SSC response of the selected halo's
                          own lensing profile
  _count_quadrature       steps 3 and 4: the count integrals on the
                          radial shells
  _count_area             count footprint Omega(z) from the area table
  count_statistics        mean counts, Poisson noise and count SSC
  _count_variance         step 4: long-mode variance of the count
                          footprint
  localize_covariance     step 5: apply the Y operator to every
                          cluster-lensing row
  save_forecast           write arrays, positions and model limits
  count_matter_cross      non-SSC count-matter cross covariance, a
                          separate tool; compute_forecast does not call it

In the file, the public helpers sit in three sections (counts,
localization and catalog geometry), each opened by a comment that defines
its terms. The private helpers, compute_forecast and save_forecast follow.

All measured families and every Gaussian/SSC cross block are retained.
The connected non-Gaussian (cNG) term treats galaxies and clusters as
linearly biased tracers of the matter trispectrum. The count-two-point
cross covariance contains SSC only.

The output is therefore a complete matrix under this approximation, not
a complete discrete-halo covariance: selected-cluster one-halo cNG and
non-SSC count-spectrum terms are omitted. These limits are returned with
the result and must accompany any exported forecast.

The Gaussian spectra are Limber, or, with the gaussian model's nonlimber
(and rsd) switch, the hybrid of Fang et al. (arXiv:1911.11947) below
nonlimber_lmax for every pair with a galaxy or cluster leg: nonlinear
Limber plus exact minus Limber separable linear spectra, with the Kaiser
redshift-space term of each density field. SSC and cNG stay Limber.

The model assumes linear galaxy bias and massless neutrinos, with no
intrinsic alignment (IA) and no galaxy magnification. compute_forecast
raises for one-loop bias, nonzero mnu, a Gaussian ia other than none, or
nonzero magnification windows. Lens redshift-space distortions (RSD)
enter only through the non-Limber spectra, so rsd requires nonlimber.

SSC additionally includes the abundance response of the selected halo's
own lensing profile, at fixed selection and profile. Catalog normalization
is subtracted once using the full projected signal. The same long-mode
shells correlate counts and all two-point functions.

See Krause & Eifler (2017), Appendix A, arXiv:1601.05779;
Takada & Hu (2013), corrected Eq. 44, arXiv:1302.6994; and the DES
covariance and localization conventions in arXiv:2503.13631, Sec. II.4.
The linearly biased cluster cNG is the approximation implemented in the
public DES lighthouse covariance, not a claim that all its terms are exact."""

import json
import time

import numpy as np

from .forecast import _json_array, _theta_edges
from .kernels import (
    cap_mask, correlation_pair_area, footprint_area, footprint_mask,
    limber_spectra, noise_powers, non_gaussian_multipoles, observed_spectra,
    _scale_source_legs,
)
from .survey import (
    _matter_covariance_tables, _mirror_upper, _survey_gaussian, compress_operators,
    has_oneloop_bias, observable_rows, project_connected,
)


# Compute cluster count means, Poisson/SSC terms and count-matter cross covariance.
#
# The count bins are exclusive observed categories: an object is assigned to
# one richness/redshift bin. Their true-redshift or true-mass distributions
# may overlap. Conditional Poisson sampling then gives diagonal count noise,
# while the common large-scale density field correlates the bins through SSC.
#
# The caller supplies the selected abundance and its response, including any
# environment-dependent selection. This module does not choose that physical
# model. Count-two-point SSC uses the same shell responses as the two-point
# covariance.
#
# The separate non-SSC count-two-point term is computed by
# count_matter_cross, for projected matter and linearly biased galaxy
# partners only; an SSC cross block alone is not a complete joint cluster
# covariance.


def count_matter_cross(
    interface,  # compiled project with covariance_project
    distance,  # comoving distances of the radial nodes
    dchi,  # comoving thickness of each radial shell
    pair_window,  # finite float [observable,state], W_A*W_B, L^-2
    transfer,  # finite float [observable,k]
    linear_power,  # linear matter power evaluated on the nodes
    i11,  # linear-bias weighted halo profile moment
    moments,  # output of covariance_cluster_moments on those same k samples
):
    """Project the non-SSC cross covariance of counts and matter spectra.

    Schaan, Takada & Spergel (2014), arXiv:1406.3330, Eq. 35 gives
    integral dchi W_A W_B/f_K^2 [J02_i(k,k)+2 P_lin(k) I11(k) J11_i(k)].
    The first term places both matter points in the counted halo. The
    second correlates that halo with a different halo; either
    power-spectrum leg may belong to the counted halo, giving the factor
    two.

    The survey area in the absolute count cancels the inverse area of
    this local covariance. The SSC term, computed separately, does depend
    on the survey footprint.

    Arguments:
        interface         = compiled project with covariance_project.
        distance, dchi    = positive float [state], f_K and radial weights, L.
        pair_window       = finite float [observable,state], W_A*W_B, L^-2. These
                            are projected matter fields with fixed ensemble-mean
                            normalization. Constant linear galaxy-bias factors can
                            be included; discrete cluster legs and shared-object
                            catalog noise require additional terms and are not
                            covered. Observed-catalog-mean corrections are not
                            supplied here.
        transfer          = finite float [observable,k], product of source-leg spin
                            factors in the intended harmonic convention (ones for
                            scalars).
        linear_power, i11 = finite float [state,k], nonnegative P_lin in L^3 and the
                            dimensionless biased one-profile moment of all halos,
                            not only the selected ones. Each column follows one
                            angular multipole, with k=(ell+1/2)/f_K per state.
        moments           = output of covariance_cluster_moments on those same k
                            samples. Its selected weights must include the count
                            catalog's radial selection exactly once. J11
                            [state,count,k] is dimensionless; J02
                            [state,count,k*(k+1)/2] has units L^3.

    Returns:
        Dict of owned, dimensionless one_halo, two_halo and total arrays,
        each [count,observable,multipole]. total is only the non-SSC
        count-spectrum cross block. It is neither a full joint covariance
        nor a count-count covariance. Angular or bandpower operators can
        be applied to its final axis afterwards.

    Raises:
        ValueError for incompatible shapes, nonpositive distance or dchi,
        negative linear power or nonfinite inputs.
    """
    # --- 1. INPUTS AS FLOAT ARRAYS ---

    # moments is the covariance_cluster_moments mapping; only its J11 and
    # J02 tables enter this cross term.
    distance = np.asarray(a=distance, dtype=float)
    dchi = np.asarray(a=dchi, dtype=float)
    window = np.asarray(a=pair_window, dtype=float)
    transfer = np.asarray(a=transfer, dtype=float)
    power = np.asarray(a=linear_power, dtype=float)
    full_i11 = np.asarray(a=i11, dtype=float)
    j11 = np.asarray(a=moments['J11'], dtype=float)
    j02 = np.asarray(a=moments['J02'], dtype=float)

    # --- 2. SHAPE AND VALUE CHECKS ---

    # distance fixes the radial state axis and linear_power the k axis.
    if 1 != distance.ndim or 0 == distance.size:
        raise ValueError("distance must be nonempty [state]")
    if (dchi.shape != distance.shape or np.any(0.0 >= distance)
            or np.any(0.0 >= dchi)):
        raise ValueError("distance and dchi must be positive matching vectors")
    nstate = distance.size
    if 2 != power.ndim or power.shape[0] != nstate or 0 == power.shape[1]:
        raise ValueError("linear_power must have shape [state,k], with k nonempty")
    nk = power.shape[1]
    if full_i11.shape != power.shape or np.any(0.0 > power):
        raise ValueError("i11 must match nonnegative linear_power[state,k]")

    # pair_window fixes the observable axis; transfer needs one row of
    # spin factors per observable, sampled on the same k columns.
    if (2 != window.ndim or 0 == window.shape[0] or window.shape[1] != nstate
            or transfer.shape != (window.shape[0], nk)):
        raise ValueError("need pair_window[observable,state], transfer[observable,k]")

    # J11 fixes the count axis. J02 stores one value per unordered (K,Q)
    # pair, nk*(nk+1)/2 of them, in the np.triu_indices order used below.
    if (3 != j11.ndim or j11.shape[0] != nstate
            or 0 == j11.shape[1] or j11.shape[2] != nk):
        raise ValueError("moments['J11'] must have shape [state,count,k]")
    ncount = j11.shape[1]
    if j02.shape != (
        nstate,
        ncount,
        nk*(nk+1)//2,
    ):
        raise ValueError("moments['J02'] must match [state,count,k*(k+1)/2]")

    # Signed windows, transfers and moments are allowed; only nonfinite
    # entries are rejected here.
    for values in (
        distance,
        dchi,
        window,
        transfer,
        power,
        full_i11,
        j11,
        j02,
    ):
        if not np.all(np.isfinite(values)):
            raise ValueError("count-spectrum inputs and selected moments must be finite")

    # --- 3. ONE-HALO AND TWO-HALO KERNELS AT EACH RADIAL STATE ---

    # The moment table keeps the triangular (K,Q) pairs. A single power
    # spectrum uses opposite vectors of the same magnitude, hence K=Q.
    # flatnonzero gives the positions of the nk diagonal pairs (K,K) on the
    # pair axis; np.take keeps only those, so one_halo is [state,count,k].
    first, second = np.triu_indices(n=nk)
    diagonal = np.flatnonzero(first == second)
    one_halo = np.take(
        a=j02,
        indices=diagonal,
        axis=-1,
    )
    # power[:, None, :] inserts a length-one count axis, [state,1,k], which
    # broadcasts against j11 [state,count,k]; two_halo has the same shape.
    two_halo = 2.0*power[:, None, :]*full_i11[:, None, :]*j11
    # Limber radial measure dchi/f_K^2, shared by both terms.
    measure = np.ascontiguousarray(dchi/distance**2)
    right = np.ascontiguousarray(window)
    result = {}

    # --- 4. RADIAL PROJECTION, ONE C CALL PER TERM ---

    # All angular samples use the same radial rule. Arrange count/mode as
    # independent C output rows, so the existing SIMDe/OpenMP contraction
    # integrates them together rather than starting a Python loop per pair.
    for name, kernel in (('one_halo', one_halo), ('two_halo', two_halo)):
        # transpose(1, 2, 0) moves the state axis last, [count,k,state];
        # the reshape makes each (count, k) pair one left row of the C call.
        left = np.ascontiguousarray(kernel.transpose(
            1,
            2,
            0,
        ))
        left = left.reshape(ncount*nk, nstate)
        # projected[row, observable] = sum over states of left*right*measure.
        projected = interface.covariance_project(
            left=left,
            right=right,
            weight=measure,
        )
        # Split the rows back into [count,k,observable], then swap the last
        # two axes to [count,observable,k]. The transfer belongs to the
        # measured observable and multipole, not to radial state or
        # selected count, so it broadcasts over the count axis here.
        projected = projected.reshape(
            ncount,
            nk,
            len(window),
        )
        result[name] = np.ascontiguousarray(projected.transpose(
            0,
            2,
            1,
        )*transfer)
    result['total'] = result['one_halo']+result['two_halo']
    return result


def count_statistics(
    interface,  # compiled covariance interface
    distance,  # positive float [nnode] transverse distances f_K, in L
    dchi,  # positive float [nnode] quadrature weights, in the same L
    density,  # nonnegative float [ncount,nnode] selected abundance, L^-3
    derivative,  # finite float of the same shape, dn_i/d(delta_b), L^-3
    area_sr,  # survey solid angle in steradians, inside (0,4*pi]
    background_variance,  # nonnegative float [nnode] sigma_b^2, in L
    two_point_response=None,  # optional finite float [ndata,nnode]
):
    """Integrate supplied count-shell quantities and their shared-mode SSC.

    For a bin i, S_i=Omega*f_K^2*n_i and Phi_i=Omega*f_K^2*dn_i/d(delta_b).
    Mean counts are integral S_i dchi. SSC is the weighted outer product
    integral Phi_i Phi_j sigma_b^2 dchi. All count and two-point responses
    must describe the same background overdensity, mask and radial nodes.

    Arguments:
        interface           = compiled project with covariance_counts_shell and
                              covariance_project. It is supplied by the notebook,
                              not imported.
        distance            = positive float [nnode] transverse distances f_K, in L.
        dchi                = positive float [nnode] quadrature weights, in the same
                              L.
        density             = nonnegative float [ncount,nnode] selected abundance,
                              L^-3.
        derivative          = finite float of the same shape, dn_i/d(delta_b), L^-3.
        area_sr             = survey solid angle in steradians, inside (0,4*pi].
        background_variance = nonnegative float [nnode] sigma_b^2, in L. This is the
                              long-mode Limber strength, not a dimensionless
                              finite-shell variance. Recompute it when the mask
                              changes.
        two_point_response  = optional finite float [ndata,nnode], in L^-1, after
                              the intended angular/bandpower transform and
                              catalog-mean subtraction. None requests no
                              count-two-point SSC block.

    Returns:
        Dict with mean [ncount] expected counts; poisson, ssc, total
        [ncount,ncount] in squared counts; cross_ssc [ncount,ndata] (zero
        columns if not requested); and shell_density, shell_response
        [ncount,nnode], in L^-1. total covers only the count-count
        Poisson+SSC model. No array is repaired to enforce positive
        eigenvalues. No files are written.

    Raises:
        ValueError for incompatible shapes or nonphysical integration inputs.
        Shared-object or weighted count catalogs require a different Poisson
        model and are outside this function's exclusive-bin contract.
    """
    # --- 1. RADIAL INPUTS ---

    # The production bindings accept only C-contiguous float64 arrays and
    # never convert them, so every radial input takes that layout first.
    distance = np.ascontiguousarray(distance, dtype=float)
    dchi = np.ascontiguousarray(dchi, dtype=float)
    variance = np.ascontiguousarray(background_variance, dtype=float)
    density = np.ascontiguousarray(density, dtype=float)
    derivative = np.ascontiguousarray(derivative, dtype=float)

    # distance fixes the radial node axis. covariance_counts_shell checks
    # the [ncount,nnode] density and derivative shapes itself.
    if 1 != distance.ndim or 0 == distance.size:
        raise ValueError("distance must be a nonempty 1D array")
    for name, values in (("dchi", dchi), ("background_variance", variance)):
        if values.shape != distance.shape or not np.all(np.isfinite(values)):
            raise ValueError(f"{name} must be finite and match distance.shape")
    if np.any(0.0 >= dchi) or np.any(0.0 > variance):
        raise ValueError("dchi must be positive and background_variance nonnegative")

    # --- 2. OPTIONAL COUNT-TWO-POINT RESPONSES ---

    # Check the optional cross responses before requesting any integration.
    # Signed responses are physical: an observed-mean subtraction can make
    # a two-point response negative even when its power spectrum is positive.
    other = None
    if two_point_response is not None:
        other = np.ascontiguousarray(two_point_response, dtype=float)
        if (2 != other.ndim or 0 == other.shape[0]
                or other.shape[1] != distance.size
                or not np.all(np.isfinite(other))):
            raise ValueError("two_point_response must be finite [ndata,nnode]")

    # --- 3. SHELL QUANTITIES, MEAN COUNTS AND POISSON NOISE ---

    # S_i = Omega f_K^2 n_i and Phi_i = Omega f_K^2 dn_i/d(delta_b), both
    # [ncount,nnode] in L^-1 and not yet multiplied by dchi.
    shells = interface.covariance_counts_shell(
        distance=distance,
        density=density,
        derivative=derivative,
        area_sr=area_sr,
    )
    shell = shells["shell_density"]
    response = shells["shell_response"]

    # Each shell supplies expected objects per unit distance, dN_i/dchi,
    # not a normalized galaxy window. Integrating against a row of ones
    # counts all of them. The C contraction owns the ordered sums and
    # OpenMP work for every bin.
    unity = np.ones(shape=(1, distance.size), dtype=float)
    mean = interface.covariance_project(
        left=shell,
        right=unity,
        weight=dchi,
    )
    mean = mean[:, 0]
    poisson = np.diag(mean)

    # --- 4. SUPER-SAMPLE COVARIANCE OF THE COUNTS ---

    # Each shell adds its nonnegative weight dchi*sigma_b^2 times the outer
    # product of one response vector with itself, so count SSC is positive
    # semidefinite. Every cross-bin term is retained, including bins whose
    # true-redshift distributions overlap despite distinct labels.
    weight = np.ascontiguousarray(dchi*variance)
    ssc = interface.covariance_project(
        left=response,
        right=response,
        weight=weight,
    )
    _mirror_upper(ssc)

    # --- 5. COUNT-TWO-POINT SSC CROSS BLOCK ---

    # Counts occupy the left index. Copy its transpose when inserting this
    # block on the opposite side of a joint matrix; do not recompute it
    # using a different selection, radial grid or background normalization.
    cross_ssc = np.empty(shape=(len(mean), 0), dtype=float)
    if other is not None:
        cross_ssc = interface.covariance_project(
            left=response,
            right=other,
            weight=weight,
        )

    return {
        "mean": mean,
        "poisson": poisson,
        "ssc": ssc,
        "total": poisson+ssc,
        "cross_ssc": cross_ssc,
        "shell_density": shell,
        "shell_response": response,
    }


# Propagate the cluster-lensing localization through a joint covariance.
#
# Tangential shear depends on mass inside the measured radius. The Y
# statistic of Park, Rozo & Krause (2021), arXiv:2004.07504, is
# Y(R)=Sigma(R)-Sigma(R_max): a linear combination of angular bins that
# removes that interior contribution.
#
# If y=T*x, its covariance is T*C*T^t. A joint analysis must also
# transform the cross covariances with counts, galaxy clustering and
# other lensing bins. Transforming only the shear diagonal blocks would
# describe inconsistent observables.
#
# The Y identity is written for the physical surface density Sigma, in
# mass per area, but this module never sees Sigma itself: x is the
# project's vector of dimensionless angular tangential-shear bin means,
# and y=T*x is its angular Y representation. T only combines the
# supplied angular bins, so y keeps the representation and units of x.
#
# No critical-surface-density factor and no conversion from angle to
# physical radius is applied here; where needed, those conversions
# belong to the project's mean prediction.
#
# The caller supplies the angular matrix from the project's existing mean
# prediction and the cluster-lensing positions in the full vector. This
# module chooses no finite-difference rule, selection factor or scale cut.


def localize_covariance(
    interface,  # compiled project exposing covariance_project
    covariance,  # finite square float [ndata,ndata] matrix
    indices,  # integer [nrow,ntheta] positions in the joint vector
    operator,  # finite float [ntheta,ntheta] angular matrix (the Y operator)
):
    """Apply one angular localization to every supplied cluster-lensing row.

    Write the joint transformation as A: it equals the identity on counts
    and other probes, and equals operator (T below) on each selected
    angular row.
    This routine computes A*C*A^t without allocating the large, mostly
    zero A matrix. Each multiplication uses the existing SIMDe/OpenMP
    projection, batching all selected rows into the same call.

    Arguments:
        interface  = compiled project exposing covariance_project.
        covariance = finite square float [ndata,ndata] matrix. It may be any
                     component or their sum; signed entries are allowed.
        indices    = integer [nrow,ntheta] positions in the joint vector.
                     Each row gives one cluster/source/richness combination
                     in increasing angular-bin order. All positions must be
                     distinct. Count entries may lie between the two-point
                     blocks.
        operator   = finite float [ntheta,ntheta] angular matrix, e.g. the
                     project's get_cluster_ytransform_matrix() for the same
                     angular bins.

    Returns:
        Owned [ndata,ndata] transformed covariance. Other-other entries
        are unchanged; selected-other and selected-selected blocks receive
        the transformation on one and two sides respectively. The input
        arrays and interface state are unchanged.

    Raises:
        ValueError for incompatible shapes, repeated/out-of-range indices,
        noninteger indices or nonfinite numerical inputs.

    The final Y row is exactly zero in the project's convention, because
    it measures Sigma(R_max)-Sigma(R_max). Its zero covariance mode is
    retained. Apply the likelihood's scale selection only after
    transforming the full unmasked matrix; do not clip modes or drop input
    angles here.
    """
    # --- 1. INPUT CHECKS ---

    matrix = np.asarray(a=covariance, dtype=float)
    positions = np.asarray(a=indices)
    transform = np.asarray(a=operator, dtype=float)
    if 2 != matrix.ndim or 0 == matrix.shape[0]:
        raise ValueError("covariance must be a nonempty square matrix")
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("covariance must be square")

    # indices holds one row per cluster-lensing combination and one column
    # per angular bin; dtype.kind "iu" admits signed or unsigned integers.
    if 2 != positions.ndim or 0 in positions.shape:
        raise ValueError("indices must be nonempty [nrow,ntheta]")
    if positions.dtype.kind not in "iu":
        raise ValueError("indices must contain integer joint-vector positions")
    ndata = matrix.shape[0]
    nrow, ntheta = positions.shape
    if transform.shape != (ntheta, ntheta):
        raise ValueError("operator must match [ntheta,ntheta] from indices")

    # Positions must be in range and distinct: fancy-index assignment keeps
    # only the last write to a repeated position, so a reused position
    # would silently lose one transformed row.
    if np.any(0 > positions) or np.any(positions >= ndata):
        raise ValueError("indices must be inside the supplied covariance")
    if np.unique(ar=positions).size != positions.size:
        raise ValueError("indices must not reuse a joint-vector position")
    if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(transform)):
        raise ValueError("covariance and operator must be finite")

    # --- 2. LEFT MULTIPLICATION: A*C CHANGES THE SELECTED ROWS ---

    # Only ntheta terms contribute to one transformed value.
    # covariance_project sums along the last axis of both inputs, so put
    # the angular axis last: one C batch then sums it for every
    # (cluster row, other observable) pair. Every C worker owns complete
    # output sums; the result does not depend on the number of workers.
    #
    # matrix[positions] picks whole rows, [nrow,ntheta,ndata]; the transpose
    # and reshape give [nrow*ndata,ntheta]. Unit weights leave the plain
    # sum over the angular index j.
    left = np.ascontiguousarray(transform)
    weight = np.ones(shape=ntheta, dtype=float)
    right = np.ascontiguousarray(matrix[positions].transpose(
        0,
        2,
        1,
    ))
    right = right.reshape(nrow*ndata, ntheta)
    projected = interface.covariance_project(
        left=left,
        right=right,
        weight=weight,
    )
    result = matrix.copy()
    # projected[i, row*ndata+other] = sum_j T[i,j] C[positions[row,j], other];
    # reorder it to [row, i, other] to overwrite the selected rows.
    result[positions] = projected.reshape(
        ntheta,
        nrow,
        ndata,
    ).transpose(
        1,
        0,
        2,
    )

    # --- 3. RIGHT MULTIPLICATION: (A*C)*A^t CHANGES THE SELECTED COLUMNS ---

    # The first multiplication changed all selected rows, including their
    # count cross blocks. The second must read that intermediate result:
    # selected-selected blocks need T on both sides. The columns for
    # unselected observables keep their one-sided transformation.
    # result[:, positions] takes every row and the selected columns,
    # [ndata,nrow,ntheta]; its angular axis is already last.
    right = np.ascontiguousarray(result[:, positions])
    right = right.reshape(ndata*nrow, ntheta)
    projected = interface.covariance_project(
        left=left,
        right=right,
        weight=weight,
    )
    # projected[i, other*nrow+row] = sum_j T[i,j] (A*C)[other, positions[row,j]];
    # its transpose, reshaped to [other, row, i], fills the selected columns.
    result[:, positions] = projected.T.reshape(
        ndata,
        nrow,
        ntheta,
    )
    return result


# Prepare the catalog geometry of a cluster 6x2pt plus counts forecast.
#
# Clusters have two distinct normalizations. A count adds every selected
# object, whereas a cluster density contrast divides by the selected
# catalog's mean number per steradian. These helpers obtain both from the
# same radial samples. The six two-point families are shear-shear,
# galaxy-shear, galaxy-galaxy, cluster-galaxy, cluster-cluster and
# cluster-shear. Counts are inserted between cluster-galaxy and
# cluster-cluster, as in the joint DES likelihood.
#
# The initialized model must have massless neutrinos, lognormal richness
# selection, no environmental selection correction and no cluster
# magnification. All-pairs spectra follow the hybrid DES mean model:
# linearly biased nonlinear matter for cluster clustering and cluster-galaxy;
# cluster lensing also contains the selected halo's own mass profile.
# These preparation helpers alone do not return a covariance matrix.


def observable_layout(
    nlens,  # number of lens redshift bins
    nsource,  # number of source redshift bins
    ncluster_z,  # number of cluster redshift bins
    nrichness,  # number of cluster richness bins
    cg_lens_bin,  # integer [ncluster_z]
    nbin,  # positive integer number of angular bins per two-point row
    excluded_gammat=(),  # measured galaxy-source exclusions, as in survey.observable_rows
):
    """Describe all measured rows and the insertion positions of counts.

    Internal fields put galaxies first, then clusters, then sources. The
    cluster category index is redshift*nrichness+richness; its field ID
    adds nlens. Different richness categories at the same redshift have
    measured cross clustering; cross-redshift cluster spectra remain
    internal Gaussian inputs even when absent from the measured vector.

    Arguments:
        nlens, nsource, ncluster_z, nrichness = positive integer bin counts.
        cg_lens_bin     = integer [ncluster_z], the galaxy bin paired with
                          each cluster redshift bin in its nrichness
                          cluster-galaxy rows, between zero and nlens-1.
        nbin            = positive integer number of angular bins per
                          two-point row.
        excluded_gammat = measured galaxy-source exclusions, as in
                          survey.observable_rows; these do not cut internal
                          spectra.

    Returns:
        Dict with rows int32 [nrow,3] (probe,field_A,field_B),
        two_point_positions int [nrow*nbin], count_positions int [ncount],
        and cluster_lensing_positions int [ncluster_z*nsource*nrichness,nbin],
        whose rows run over cluster redshift, then source, then richness.

        Positions refer to the full vector, including the
        ncount=ncluster_z*nrichness counts. Probe codes are 0 xi+, 1 xi-,
        2 tangential shear and 3 clustering.

    Raises:
        ValueError for invalid dimensions or galaxy-bin assignments.
    """
    # --- 1. INPUT CHECKS ---

    for name, value in (
        ("nlens", nlens),
        ("nsource", nsource),
        ("ncluster_z", ncluster_z),
        ("nrichness", nrichness),
        ("nbin", nbin),
    ):
        if (isinstance(value, bool) or not isinstance(value, (int, np.integer))
                or 1 > value):
            raise ValueError(f"{name}={value} must be a positive integer")

    # dtype.kind "iu" accepts signed or unsigned integers only, so a float
    # bin index such as 1.0 is rejected rather than silently truncated.
    matched = np.asarray(cg_lens_bin)
    if (matched.shape != (ncluster_z,) or matched.dtype.kind not in "iu"
            or np.any(0 > matched) or np.any(matched >= nlens)):
        raise ValueError(
            "cg_lens_bin needs one valid integer galaxy bin per cluster z bin",
        )

    # --- 2. GALAXY/SHEAR ROWS, THEN CLUSTER-GALAXY ROWS ---

    # observable_rows numbers galaxies 0..nlens-1 and sources from nlens.
    ncount = ncluster_z*nrichness
    rows = observable_rows(
        nlens=nlens,
        nsource=nsource,
        excluded_gammat=excluded_gammat,
    )

    # Inserting cluster fields shifts every source ID. It does not change
    # the galaxy/shear measurement order or remove crossed Gaussian inputs.
    # rows[:, 1:] is a view of the two field columns, not a copy, so the
    # masked += shifts the source IDs inside rows itself. tolist() then
    # turns the array into a Python list that can grow by append.
    fields = rows[:, 1:]
    fields[fields >= nlens] += ncount
    rows = rows.tolist()
    for redshift, galaxy in enumerate(matched):
        for richness in range(nrichness):
            cluster = nlens+redshift*nrichness+richness
            rows.append([
                3,
                cluster,
                int(galaxy),
            ])
    # Counts follow the cluster-galaxy rows, as in the joint DES order
    # ss, gs, gg, cg, N (counts), cc, cs.
    insertion = len(rows)*nbin

    # --- 3. CLUSTER-CLUSTER ROWS: ONE REDSHIFT BIN, ALL RICHNESS PAIRS ---

    # Measured cluster clustering never crosses redshift bins; within one
    # bin, each unordered richness pair (first <= second) appears once.
    for redshift in range(ncluster_z):
        for first in range(nrichness):
            for second in range(first, nrichness):
                cluster_first = nlens+redshift*nrichness+first
                cluster_second = nlens+redshift*nrichness+second
                rows.append([
                    3,
                    cluster_first,
                    cluster_second,
                ])

    # --- 4. CLUSTER-SHEAR ROWS: REDSHIFT, THEN SOURCE, THEN RICHNESS ---

    # Source field IDs start after the galaxies and all ncount clusters.
    lensing_start = len(rows)
    for redshift in range(ncluster_z):
        for source in range(nsource):
            for richness in range(nrichness):
                cluster = nlens+redshift*nrichness+richness
                rows.append([
                    2,
                    cluster,
                    nlens+ncount+source,
                ])

    # --- 5. POSITIONS IN THE FULL VECTOR, COUNTS INCLUDED ---

    # two_point numbers the angular bins of all two-point rows in order.
    # Bins at or after the insertion point move up by ncount, which leaves
    # positions insertion..insertion+ncount-1 free for the counts.
    rows = np.array(rows, dtype=np.int32)
    two_point = np.arange(len(rows)*nbin)
    two_point[two_point >= insertion] += ncount
    # Each cluster-shear row owns nbin consecutive positions; reshape(-1,
    # nbin) gives one row of positions per (cluster z, source, richness).
    lensing = two_point[lensing_start*nbin:].reshape(-1, nbin)
    return {
        "rows": rows,
        "two_point_positions": two_point,
        "count_positions": np.arange(insertion, insertion+ncount),
        "cluster_lensing_positions": lensing,
    }


def selected_windows(
    interface,  # initialized cluster project exposing phi_cluster
    geometry,  # float [4,nstate] (a,chi,f_K,dchi), lengths in c/H0
):
    """Return absolute cluster densities and normalized projected windows.

    At each distance chi, n_i=phi_i(z)*n_richness(a) is the number per
    comoving volume assigned to observed category i. Its integral over
    f_K^2 dchi is nbar_i per steradian; f_K is the transverse comoving
    distance, equal to chi only without spatial curvature.

    The density-contrast window is q_i=f_K^2 n_i/nbar_i, so integral
    q_i dchi=1. The fixed-selection abundance response is B_i=n_i*b_i.
    Counts retain B_i itself; the observed-mean response of a density
    contrast uses f_K^2 B_i/nbar_i.

    Arguments:
        interface = initialized cluster project exposing phi_cluster,
                    ncl_richness, bcl_richness and covariance_project.
        geometry  = float [4,nstate] (a,chi,f_K,dchi), lengths in c/H0.

    Returns:
        Dict with density, derivative [ncount,nstate] in (c/H0)^-3;
        window [ncount,nstate] in (c/H0)^-1; dimensionless bias of the same
        shape; number_per_sr [ncount] in sr^-1; and ncluster_z, nrichness
        integers. Category order is redshift then richness. No model
        setting changes; the C readers may build their cached tables.

    Raises:
        ValueError for nonfinite/invalid geometry, a nonfinite or negative
        selected abundance, a nonfinite response or an empty selected bin.
    """
    # --- 1. RADIAL GEOMETRY: ROWS a, chi, f_K, dchi ---

    geometry = np.asarray(geometry, dtype=float)
    if (2 != geometry.ndim or 4 != geometry.shape[0]
            or 0 == geometry.shape[1] or not np.all(np.isfinite(geometry))
            or np.any(0.0 >= geometry[0]) or np.any(1.0 <= geometry[0])
            or np.any(0.0 >= geometry[2:])):
        raise ValueError("geometry needs finite [4,nstate], 0<a<1 and positive f_K,dchi")

    # --- 2. SELECTION FUNCTIONS AT THE RADIAL NODES ---

    # Each reader returns [nstate,ncategory]; .T puts the category axis
    # first. phi is the redshift assignment [ncluster_z,nstate]; abundance
    # and bias are the richness-selected n and b, [nrichness,nstate].
    a = np.ascontiguousarray(geometry[0])
    phi = np.asarray(interface.phi_cluster(z=1.0/a-1.0)).T
    abundance = np.asarray(interface.ncl_richness(a=a)).T
    bias = np.asarray(interface.bcl_richness(a=a)).T
    ncluster_z = len(phi)
    nrichness = len(abundance)

    # --- 3. ABSOLUTE DENSITY AND ITS RESPONSE PER OBSERVED CATEGORY ---

    # Radial assignment and richness selection enter once, before any
    # catalog normalization. Multiplying two normalized q windows would
    # instead compute a two-point projection, not an absolute count.
    # phi[:, None, :]*abundance[None, :, :] broadcasts to
    # [ncluster_z,nrichness,nstate]; reshape(-1, len(a)) merges the first
    # two axes, so row redshift*nrichness+richness is one category.
    density = phi[:, None, :]*abundance[None, :, :]
    derivative = density*bias[None, :, :]
    density = np.ascontiguousarray(density.reshape(-1, len(a)))
    derivative = np.ascontiguousarray(derivative.reshape(-1, len(a)))
    if (not np.all(np.isfinite(density)) or np.any(0.0 > density)
            or not np.all(np.isfinite(derivative))):
        raise ValueError(
            "selected abundance must be finite/nonnegative, response finite"
        )

    # --- 4. NUMBER PER STERADIAN AND THE NORMALIZED WINDOW ---

    # nbar_i = integral n_i f_K^2 dchi. A single row of ones turns the
    # projection into a weighted sum over nodes, and [:, 0] drops that
    # length-one axis. An empty catalog would divide by zero below.
    unity = np.ones(shape=(1, len(a)))
    per_sr = interface.covariance_project(
        left=density,
        right=unity,
        weight=geometry[2]**2*geometry[3],
    )[:, 0]
    if np.any(0.0 >= per_sr):
        raise ValueError(
            "a selected catalog is empty: check its bins and radial coverage",
        )
    # q_i = f_K^2 n_i/nbar_i, so each window integrates to one over dchi.
    window = density*geometry[2]**2/per_sr[:, None]

    # np.tile repeats the [nrichness,nstate] bias block once per redshift
    # bin, matching the category order redshift*nrichness+richness.
    return {
        "density": density,
        "derivative": derivative,
        "window": np.ascontiguousarray(window),
        # With a single redshift bin, tile can keep the column order of
        # the transpose. The covariance interface reads contiguous rows.
        "bias": np.ascontiguousarray(np.tile(bias, (ncluster_z, 1))),
        "number_per_sr": per_sr,
        "ncluster_z": ncluster_z,
        "nrichness": nrichness,
    }


def all_pairs_spectra(
    interface,  # initialized cluster project exposing covariance_power
    ell,  # float [nell] multipoles >= 2
    snapshot,  # covariance_limber_spectra output on these exact multipoles
    catalogs,  # selected_windows output on the snapshot's radial geometry
):
    """Add every cluster cross spectrum to a galaxy/shear Limber snapshot.

    The hybrid model uses b_c b_g P_nonlinear and b_c b_c' P_nonlinear
    for cluster-galaxy and cluster-cluster spectra. Cluster-shear also
    includes the cluster's own selected NFW profile, P_cm^1h. The C
    projection attaches one harmonic shear factor per source leg.
    No white noise or real-space convention conversion is added here.

    Arguments:
        interface = initialized cluster project exposing covariance_power,
                    pcm_1h_richness and covariance_cluster_spectra.
        ell       = float [nell] multipoles >= 2, the values used to construct
                    snapshot.
        snapshot  = covariance_limber_spectra output on these exact
                    multipoles.
        catalogs  = selected_windows output on the snapshot's radial geometry.

    Returns:
        Owned float [nell,nfield,nfield] dimensionless angular spectra,
        with nfield=nlens+ncount+nsource. Field order is galaxy, cluster
        (redshift then richness), source. All cross-redshift and
        cross-richness spectra are retained.
    """
    # --- 1. RADIAL GEOMETRY AND THE GALAXY/SOURCE WINDOWS ---

    # The four geometry rows are a, chi, f_K and dchi; this projection
    # needs a, f_K and dchi.
    geometry = snapshot['geometry']
    (
        a,
        unused,
        distance,
        dchi,
    ) = geometry
    nlens = snapshot['nlens']
    # windows is [3,nfield,nnode], roles density, lensing/magnification, NLA.
    # Galaxies take their density row and sources their lensing row, so
    # base_window is [nbase,nnode] in the snapshot's field order.
    base = snapshot['windows']
    base_window = np.concatenate((base[0, :nlens], base[1, nlens:]))
    nbase = len(base_window)
    ncount = len(catalogs['window'])
    nrichness = catalogs['nrichness']
    # richness[c] is the richness index of cluster category c: the sequence
    # 0..nrichness-1, repeated once per cluster redshift bin.
    richness = np.tile(np.arange(nrichness, dtype=np.int32),
                        catalogs['ncluster_z'])

    # --- 2. OUTPUT LAYOUT AND THE GALAXY/SHEAR BLOCK ---

    # Clusters sit between galaxies and sources in the output field order,
    # so snapshot fields land at 0..nlens-1 and from nlens+ncount on.
    # np.empty is safe: the base-base block here and the three cluster
    # blocks below cover every entry. With an index vector p,
    # result[:, p[:, None], p] is the whole [nell,len(p),len(p)] sub-block
    # (rows p, columns p), not its diagonal.
    result = np.empty((
        len(ell),
        nbase+ncount,
        nbase+ncount,
    ))
    base_positions = np.concatenate(
        (
            np.arange(nlens),
            np.arange(nlens+ncount, nbase+ncount),
        ),
    )
    cluster_positions = np.arange(nlens, nlens+ncount)
    result[:, base_positions[:, None], base_positions] = snapshot['spectra']

    # The production entry fills only cluster blocks in the already owned
    # result. Keep the tiled Python route for interfaces built without it.
    production = getattr(interface, "covariance_cluster_all_pairs", None)
    if production is not None:
        production(
            ell=np.ascontiguousarray(ell, dtype=float),
            a=np.ascontiguousarray(a, dtype=float),
            distance=np.ascontiguousarray(distance, dtype=float),
            dchi=np.ascontiguousarray(dchi, dtype=float),
            base=base_window,
            # Keep the original objects so the C++ binding can detect
            # a masked array before NumPy has discarded its mask.
            window=catalogs['window'],
            bias=catalogs['bias'],
            richness=richness,
            nlens=nlens,
            result=result,
        )
        return result

    # --- 3. CLUSTER SPECTRA, ONE BATCH OF MULTIPOLES AT A TIME ---

    # Only the projection needs the full k-by-distance table. Feed it
    # 1024 multipoles at a time so a large accuracy boost does not retain
    # all profile samples at once. This block size changes memory use,
    # not integration nodes, sum order or the physical approximation.
    for start in range(
        0,
        len(ell),
        1024,
    ):
        modes = np.ascontiguousarray(ell[start:start+1024], dtype=float)
        # The C projection reads the nonlinear matter power as
        # [nmode,nnode] and the selected profiles as [nrichness,nmode,nnode].
        power = np.empty((len(modes), len(a)))
        profile = np.empty((
            nrichness,
            len(modes),
            len(a),
        ))
        for node, scale in enumerate(a):
            # Limber: each multipole samples k=(ell+1/2)/f_K on this shell.
            wave = np.ascontiguousarray((modes+0.5)/distance[node])
            power[:, node] = interface.covariance_power(
                a=scale,
                k=wave,
                linear=False,
            )
            # pcm_1h_richness returns [k,1,nrichness]; store [nrichness,k].
            own = interface.pcm_1h_richness(k=wave, a=np.array([scale]))
            profile[:, :, node] = np.asarray(own)[:, 0, :].T

        # projected holds cluster_base [nmode,ncount,nbase] and
        # cluster_cluster [nmode,ncount,ncount] for this batch.
        projected = interface.covariance_cluster_spectra(
            ell=modes,
            distance=np.ascontiguousarray(distance),
            dchi=np.ascontiguousarray(dchi),
            base=base_window,
            window=catalogs['window'],
            bias=catalogs['bias'],
            power=power,
            profile=profile,
            richness=richness,
            nlens=nlens,
        )

        # block is a view of this batch's multipoles, so writing into it
        # fills result. The base-cluster block is the transpose of the
        # cluster-base block on its last two axes.
        block = result[start:start+len(modes)]
        block[:, cluster_positions[:, None], base_positions] = projected['cluster_base']
        block[:, base_positions[:, None], cluster_positions] = (
            projected['cluster_base'].transpose(
                0,
                2,
                1,
            )
        )
        block[:, cluster_positions[:, None], cluster_positions] = (
            projected['cluster_cluster']
        )
    return result


def _own_profile_response(
    interface,  # initialized fixed-selection, massless cluster model
    settings,  # resolved mapping
    geometry,  # [4,nstate] a,chi,f_K,dchi in the core length unit c/H0
    catalogs,  # selected_windows result on these same states
    coarse_ell,  # [nk] angular modes
    transform,  # angular transform matrix for the selected observable
):
    """Project J11/n for the selected halo's fixed-profile abundance response.

    J11 integrates dn*S*b*(M/rho)*u. Divide by the reference selected
    abundance n, holding that denominator fixed here. The response of the
    observed catalog denominator is a separate angular subtraction in
    compute_forecast. Including it here as well would count it twice.

    Arguments:
        interface  = initialized fixed-selection, massless cluster model.
        settings   = resolved mapping; reads cluster_lnm_bounds [2] in ln(M/[Msun/h])
                     and halo_mass_nquad, the Gauss-Legendre node count per mass
                     panel.
        geometry   = [4,nstate] a,chi,f_K,dchi in the core length unit c/H0.
        catalogs   = selected_windows result on these same states.
        coarse_ell = [nk] angular modes.
        transform  = [nbin,nk] compressed tangential-shear operators, with their
                     source-leg factor.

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
    # nodes of one panel. Each reuses the GSL rule of the integration
    # level (64 nodes at least, stored or generated by GSL):
    # covariance_integration_rule accepts only the supported ladder
    # sizes, and 2*nquad need not be one of them.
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
    response = np.zeros((
        nrichness,
        nstate,
        len(coarse_ell),
    ))
    active = np.flatnonzero(np.any(0.0 < catalogs['density'], axis=0))

    # Selected clusters occupy only part of the radial range; elsewhere
    # their windows vanish, so only active shells need the mass integral.
    # Process 16 active shells together: C gets many independent mass sums,
    # while high boosts do not allocate profiles for every shell at once.
    # Batch size affects storage, not quadrature or floating-point sum order.
    for start in range(
        0,
        len(active),
        16,
    ):
        states = active[start:start+16]
        # Limber wavenumber k=(ell+1/2)/f_K for every coarse ell on each shell
        # of the batch: [1,nk] divided by [nbatch,1] (f_K is geometry row 2)
        # broadcasts to a [nbatch,nk] table.
        wave = (coarse_ell[None, :]+0.5)/geometry[2, states, None]
        samples = interface.covariance_cluster_halo_samples(
            a=np.ascontiguousarray(geometry[0, states]),
            k=np.ascontiguousarray(wave),
            lnm=lnm,
            dlnm=dlnm,
        )
        # **samples passes the weight, bias and profile arrays of that dict
        # as keyword arguments of the same names.
        moments = interface.covariance_cluster_moments(**samples)
        number = moments['density']
        if (not np.all(np.isfinite(number))
                or not np.all(np.isfinite(moments['J11']))
                or np.any(number < 0.0)):
            raise ValueError("selected mass rule returned invalid moments")
        if np.any((0.0 == number) & np.any(0.0 != moments['J11'], axis=2)):
            raise ValueError("empty selection has a nonzero profile response")

        # An empty richness bin at one shell has no profile response there.
        # Positive bins keep the same elementwise division as before.
        own = np.divide(
            moments['J11'], number[:, :, None],
            out=np.zeros_like(moments['J11']),
            where=0.0 < number[:, :, None],
        )
        response[:, states] = own.transpose(
            1,
            0,
            2,
        )

    # All richness bins share the same angular operator and k samples.
    # One C contraction integrates every (richness,state) profile row.
    right = np.ascontiguousarray(response.reshape(nrichness*nstate, -1))
    projected = interface.covariance_project(
        left=transform,
        right=right,
        weight=np.ones(len(coarse_ell)),
    )
    # projected is [nbin,nrichness*nstate]; reshape splits its columns back
    # into [nbin,nrichness,nstate], and transpose puts richness first.
    return projected.reshape(
        len(transform),
        nrichness,
        nstate,
    ).transpose(
        1,
        0,
        2,
    )


def _count_area(
    table,  # [n,2] float cluster_area_table, columns z and deg^2
    geometry,  # radial integration geometry of the forecast
    density,  # [ncount,nstate] selected abundance of every count bin
    area_sr,  # two-point footprint area in steradians
):
    """Return the survey solid angle of the cluster counts at each radial state.

    A radial state is one node of the forecast's line-of-sight grid (one
    redshift shell). A volume-limited cluster sample loses the parts of
    the footprint too shallow to detect clusters at z, so the counts see an
    area Omega(z) smaller than the two-point footprint.

    The likelihood takes this Omega(z) from set_cluster_area
    (cosmo2D_cluster.c, cluster_counts_fill); this is the same linear
    interpolation of the same (z, deg^2) table.

    Example: the table [[0.2, 5000], [0.6, 4000]] gives Omega = 4500 deg^2
    (1.371 sr) at z = 0.4.

    Arguments:
        table    = [n,2] float, z strictly increasing and the area in deg^2,
                   nonnegative and at most the full sky.
        geometry = [4,nstate] a, chi, f_K, dchi of the forecast states: the scale
                   factor, the comoving distance, the comoving angular distance and
                   the shell width, the last three in c/H0.
        density  = [ncount,nstate] selected abundance of every count bin.
        area_sr  = two-point footprint area in steradians.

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
    if (2 != table.ndim or 2 > table.shape[0] or 2 != table.shape[1]
            or not np.all(np.isfinite(table))
            or np.any(0.0 >= np.diff(table[:, 0]))
            or np.any(0.0 > table[:, 1])
            or np.any(table[:, 1]*deg2_to_sr > 4.0*np.pi)):
        raise ValueError(
            "cluster_area_table must be [n,2] with n >= 2, z strictly "
            "increasing and 0 <= area <= full sky in deg^2",
        )
    # z = 1/a - 1 per state; active[s] is True when at least one count bin
    # has clusters on state s (np.any over the count-bin axis 0).
    z = 1.0/geometry[0]-1.0
    active = np.any(0.0 < density, axis=0)
    if np.any(active & ((z < table[0, 0]) | (z > table[-1, 0]))):
        raise ValueError(
            "cluster_area_table must cover the redshift of every "
            "state where a count bin has clusters",
        )
    # np.interp is piecewise-linear interpolation of the table at each z.
    area = np.full(z.shape, float(area_sr))
    area[active] = np.interp(
        z[active],
        table[:, 0],
        table[:, 1],
    )*deg2_to_sr
    return area


def _count_variance(
    interface,  # compiled project with covariance_ssc_mask_variance
    area,  # [nstate] count footprint (_count_area), in sr
    area_sr,  # two-point footprint area in steradians
    variance,  # [nstate] sigma_b^2 of the two-point footprint, in c/H0
    distance,  # [nstate] f_K in c/H0
    long_power,  # [nstate,mask_ell_max+1] linear power of the long modes
    mask_ell_max,  # last multipole of the footprint spectrum
    redshift=None,  # optional shell coordinates for the failure message
):
    """Return the long-mode variance seen by the counts of each shell, sigma_b^2(chi).

    sigma_b^2 is the variance of the mean matter density contrast inside
    the footprint, from modes larger than the survey; the super-sample
    covariance (SSC) is proportional to it.

    The count-count SSC of a shell correlates two counts over the same
    footprint Omega(z), so its sigma_b^2 is that of a cap of area
    Omega(z), not of the two-point footprint. Shells that keep area_sr
    reuse the two-point variance; equal areas share one C call.

    The Cauchy bound is the condition that two random variables X and Y
    satisfy Cov(X, Y)^2 <= Var(X) Var(Y). The model takes the
    count/two-point cross variance equal to the two-point variance V_2pt,
    so it requires V_2pt^2 <= V_count V_2pt, that is V_count >= V_2pt.

    Arguments:
        interface    = compiled project with covariance_ssc_mask_variance.
        area         = [nstate] count footprint (_count_area), in sr.
        area_sr      = two-point footprint area in steradians.
        variance     = [nstate] sigma_b^2 of the two-point footprint, in c/H0.
        distance     = [nstate] f_K in c/H0.
        long_power   = [nstate,mask_ell_max+1] linear power of the long modes.
        mask_ell_max = last multipole of the footprint spectrum.
        redshift     = optional [nstate] shell redshifts, for diagnostics.

    Returns:
        [nstate] sigma_b^2 of the count footprint, in c/H0; zero where the
        count footprint is empty.

    Raises:
        ValueError if the assumed cross variance (the two-point variance)
        exceeds the Cauchy bound of the two auto variances. Different
        footprints then need a measured or modeled mask cross-spectrum.
    """
    # np.unique(area) lists each distinct area once (sorted), and
    # np.flatnonzero(area == value) gives the states that carry it, so each
    # distinct area costs one C call for all its states.
    result = np.array(variance, dtype=float)
    for value in np.unique(area):
        if value == area_sr:
            continue
        nodes = np.flatnonzero(area == value)
        if 0.0 == value:
            result[nodes] = 0.0
            continue
        result[nodes] = interface.covariance_ssc_mask_variance(
            mask_cl=cap_mask(area_sr=value, ell_max=mask_ell_max),
            area_sr=value,
            distance=np.ascontiguousarray(distance[nodes]),
            power=np.ascontiguousarray(long_power[nodes]),
        )

    # With V_cross = V_2pt the two-window determinant is
    # V_2pt*(V_count - V_2pt). Report the worst shell across all areas.
    # An empty count shell has no cross response. Do not clip a variance.
    distinct = (0.0 < area) & (area != area_sr)
    failed = np.flatnonzero(distinct & (result < variance * (1.0 - 1.e-12)))
    if failed.size:
        ratio = result[failed] / variance[failed]
        worst = failed[np.argmin(ratio)]
        location = f"shell {worst} (zero-based)"
        if redshift is not None:
            location += f", z={redshift[worst]:.8g}"
        raise ValueError(
            "count/two-point SSC window approximation violates the Cauchy bound "
            f"in {failed.size}/{np.count_nonzero(distinct)} distinct-area shells. "
            f"Worst {location}: V_count={result[worst]:.9g}, "
            f"V_cross=V_2pt={variance[worst]:.9g}, "
            f"V_count/V_2pt={np.min(ratio):.8g}. "
            f"The count area is {area[worst]*(180.0/np.pi)**2:.1f} deg^2 and the "
            f"two-point area is {area_sr*(180.0/np.pi)**2:.1f} deg^2 on that shell. "
            "This code has no input for the cross-spectrum of two masks. "
            "Resolve the two footprints before using a joint covariance."
        )
    return result


def _count_quadrature(
    interface,  # initialized project bindings
    resolved,  # survey configuration with footprint in steradians
    geometry,  # radial nodes and weights for this component
    catalogs,  # selected density and abundance response at those nodes
    variance,  # long-mode variance, zero for a Poisson-only projection
):
    """Integrate the selected counts and return the area of each shell."""
    # Count footprint Omega(z) on every shell: the two-point area unless
    # cluster_area_table is set. count_statistics multiplies by one area,
    # so the density and its response carry Omega(z)/area_sr instead:
    # area_sr*f_K^2*(Omega/area_sr)*n = Omega*f_K^2*n on each shell.
    distance = geometry[2]
    dchi = geometry[3]
    count_area = np.full(len(distance), resolved['area_sr'])
    if resolved.get('cluster_area_table') is not None:
        count_area = _count_area(
            table=resolved['cluster_area_table'],
            geometry=geometry,
            density=catalogs['density'],
            area_sr=resolved['area_sr'],
        )
    scale = count_area/resolved['area_sr']
    counts = count_statistics(
        interface=interface,
        distance=distance,
        dchi=dchi,
        density=catalogs['density']*scale,
        derivative=catalogs['derivative']*scale,
        area_sr=resolved['area_sr'],
        background_variance=variance,
    )

    return counts, count_area


def _joint_limber(
    interface,  # initialized project bindings
    ell,  # all signal multipoles
    settings,  # radial panels and window resolution
    nquad,  # one common rule for all galaxy, cluster and source fields
    selected_windows_fn=None,  # supplied cluster window reader, or shared default
):
    """Return geometry, windows, selected catalogs and all observed spectra."""
    snapshot = limber_spectra(
        interface=interface,
        ell=ell,
        a_edges=settings['a_edges'],
        nquad=nquad,
        nwindow=settings['nwindow'],
        include_ia=False,
        include_rsd=False,
        linear=False,
    )
    geometry = snapshot['geometry']
    base = snapshot['windows']
    nlens = snapshot['nlens']
    if np.any(0.0 != base[1, :nlens]):
        raise ValueError("cluster forecast requires zero galaxy magnification")
    reader = selected_windows if selected_windows_fn is None else selected_windows_fn
    catalogs = reader(interface=interface, geometry=geometry)
    spectra = all_pairs_spectra(
        interface=interface,
        ell=ell,
        snapshot=snapshot,
        catalogs=catalogs,
    )
    # The cluster projection owns the new cube. The separate snapshot
    # remains untouched for the galaxy and source windows.
    _scale_source_legs(spectra, ell=ell, nlens=nlens+len(catalogs['number_per_sr']))
    return geometry, base, nlens, catalogs, spectra


def compute_forecast(
    interface,  # caller's initialized galaxy/source/cluster interface
    settings,  # resolved survey and numerical covariance settings
    progress=None,  # optional callable receiving stage and elapsed seconds
    backend=None,  # None uses notebook wrappers
    selected_windows_fn=None,  # supplied cluster window reader, or shared default
):
    """Return the joint angular forecast with separate G, SSC and cNG.

    Arguments:
        interface = caller's initialized galaxy/source/cluster interface. Use massless
                    neutrinos, linear galaxy bias, zero galaxy magnification,
                    lognormal richness selection, selection_model=0 and
                    abundance-weighted cluster windows (kernel_mode=1). The
                    forecast has no IA (gaussian ia must be none); lens RSD
                    enters only through the non-Limber spectra (see settings).
        settings  = resolved galaxy forecast configuration plus cg_lens_bin
                    [ncluster_z], cluster_lnm_bounds [2] in ln(M/[Msun/h]), and
                    cluster_ytransform bool. The latter applies the mean model's exact
                    Y operator to every cluster-lensing row and both covariance axes.
                    The optional gaussian mapping (forecast.gaussian_model) selects
                    the Gaussian spectra: nonlimber adds, below nonlimber_lmax, the
                    exact-minus-Limber separable linear correction to every pair with
                    a galaxy or cluster leg (covariance_cluster_nonlimber), and rsd
                    its Kaiser term (rsd requires nonlimber); ia must be none.
                    Without the mapping the spectra are Limber. SSC and cNG
                    always use the Limber model. Numerical controls include
                    optional independent Gaussian and halo quadratures.
                    Gaussian spectra, the low-multipole correction
                    and Poisson counts share limber_nquad. SSC and cNG use
                    radial_nquad, including the SSC normalization. The
                    optional cluster_area_table [n,2] (z, deg^2) is the survey area of
                    the cluster counts as a function of redshift, the table the
                    likelihood passes to set_cluster_area. With it the mean counts,
                    their Poisson noise and their SSC response use Omega(z) on every
                    shell, and count-count SSC uses the long-mode variance of a cap of
                    area Omega(z). Count-two-point SSC keeps the variance of the
                    two-point footprint, and the two-point blocks (cluster ones
                    included) keep area_deg2. Without the table the counts use
                    area_deg2 at every z. Optional mask_cl is the raw binary-mask
                    power spectrum for SSC and noise pair areas. Its monopole sets the
                    common area and must agree with area_deg2 to 0.1%. A supplied
                    mask_pair_correlation replaces only real-space noise pair areas.
                    Count areas differing from the two-point area still use caps: no
                    cross-spectrum of distinct masks is supplied.
        progress  = optional callable receiving stage and elapsed seconds.
        backend   = None uses notebook wrappers; interface.covariance selects the
                    direct production bindings to the same C calculations.
        selected_windows_fn = optional reader called with interface and geometry
                    on both radial grids; None uses selected_windows.

    Returns:
        Dict with these owned entries, where ndata=nrow*nbin+ncount:
          - gaussian, ssc, cng and total: dimensionless [ndata,ndata];
          - signal [nrow,nbin], the two-point means; mean_counts [ncount];
            joint_signal [ndata], the means in data-vector order;
          - the observable_layout entries (rows and positions) and
            valid_indices;
          - geometry [4,nstate], coarse_ell and pair_area_sr2 [nbin];
          - coordinate [nbin], geometric-mean bin centers in arcmin, and
            coordinate_label;
          - settings, the resolved configuration, and stages_s in seconds.

        With cluster_ytransform, the matrices, signal and joint_signal are
        localized. G includes count Poisson noise. cNG has zero count rows
        under the stated approximation. valid_indices excludes only the
        known zero last Y bin of each cluster-lensing row, not the
        project's physical scale cuts.

    Raises:
        ValueError for any of these inputs:
          - nonzero mnu or invalid cluster_lnm_bounds;
          - a non-boolean cluster_ytransform, or a Y operator that does
            not match the angular bins;
          - nonzero galaxy magnification windows, or nonzero bias2 or
            bias_s2;
          - a Gaussian model with intrinsic alignment, with rsd but not
            nonlimber, or with a nonzero nonlimber_lowrank_rank.

        The helpers raise for an invalid layout, geometry or empty
        selected bin.

    The call resets the interface's core table resolution and quadrature
    level through init_accuracy_boost(core_accuracyboost,
    integration_accuracy), which also invalidates cached core tables. It
    writes no file and corrects no eigenvalue. Cosmology and catalog
    initialization stay with the caller.
    """
    # --- 0. Resolved settings, model limits and input checks ---

    model = _survey_gaussian(settings, mass_order="halo_mass_nquad")
    if 0 != model.get("nonlimber_lowrank_rank", 0):
        raise ValueError("Joint cluster covariance requires FKEM for galaxy clustering")
    gaussian_order = settings.get("limber_nquad", settings["radial_nquad"])
    separate_rules = gaussian_order != settings["radial_nquad"]

    # resolved is a shallow copy of settings plus derived values in the
    # units the C code reads (sr, rad); it is returned and saved with the
    # result. (pi/180)^2 converts deg^2 to sr.
    resolved = dict(settings)
    resolved['mnu'] = settings['cosmology']['mnu']
    resolved['area_sr'] = footprint_area(
        area_deg2=settings['area_deg2'],
        mask_cl=settings.get('mask_cl'),
    )
    # pi radians = 180 degrees = 10800 arcminutes.
    edges = _theta_edges(settings['theta_edges_arcmin'])
    resolved['edges_rad'] = edges*np.pi/10800.0
    resolved['space'] = 'real'

    # The Gaussian spectra model: Limber, or the non-Limber hybrid below
    # nonlimber_lmax, with or without the Kaiser term (forecast.gaussian_model).
    # Settings without a gaussian entry use Limber spectra without IA.
    if 'none' != model['ia']:
        raise ValueError("cluster forecast Gaussian spectra support ia=none only")
    nonlimber = model['nonlimber']
    rsd = model['rsd']
    if 2 > settings['ell_max']:
        raise ValueError("ell_max must be at least 2")
    if nonlimber and 2 > settings['nonlimber_lmax']:
        raise ValueError("nonlimber_lmax must be at least 2")
    if has_oneloop_bias(settings):
        raise ValueError(
            "joint cluster covariance requires zero bias2 and bias_s2; "
            "set one-loop galaxy bias to zero",
        )
    # the cluster forecast's Limber spectra carry no RSD: its Kaiser term
    # enters only through the exact projection, so rsd alone would be dropped
    if rsd and not nonlimber:
        raise ValueError(
            "cluster forecast: gaussian.rsd needs "
            "gaussian.nonlimber, because the Kaiser term enters "
            "through the exact projection",
        )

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
        resolved['omitted_terms'].append(
            'cross-spectrum of distinct count and two-point masks; '
            'different count areas use spherical caps',
        )
    if not nonlimber:
        resolved['omitted_terms'].append('all-pairs non-Limber corrections')
    if not rsd:
        resolved['omitted_terms'].append('redshift-space distortions')
    resolved['omitted_terms'].append(
        'tidal, nonlinear-bias and environmental-selection responses',
    )

    # The halo-model tables are built for massless neutrinos, where the
    # CDM-plus-baryon density rho_cb equals the total matter density rho_m.
    if 0.0 != resolved['mnu']:
        raise ValueError("cluster halo forecast requires mnu=0")

    # Selected mass interval in ln(M/[Msun/h]): two finite values, lower first.
    mass_bounds = np.asarray(settings['cluster_lnm_bounds'], dtype=float)
    if (mass_bounds.shape != (2,) or not np.all(np.isfinite(mass_bounds))
            or mass_bounds[1] <= mass_bounds[0]):
        raise ValueError("cluster_lnm_bounds needs two increasing finite log masses")

    # The halo tables use only the table nodes through the first one at or
    # above ell_max (non_gaussian_multipoles), not the whole boosted grid.
    coarse_ell = non_gaussian_multipoles(
        samples=settings['ng_ell'],
        ell_max=settings['ell_max'],
    )

    # The Y operator localizes the cluster-lensing rows, so it must act on
    # the same angular bins as this forecast. np.bool_ is listed because a
    # numpy boolean is not an instance of Python's bool.
    if not isinstance(settings['cluster_ytransform'], (bool, np.bool_)):
        raise ValueError("cluster_ytransform must be True or False")
    operator = None
    if settings['cluster_ytransform']:
        operator = np.ascontiguousarray(
            interface.get_cluster_ytransform_matrix(), dtype=float,
        )
        nbin = len(resolved['edges_rad'])-1
        if operator.shape != (nbin, nbin):
            raise ValueError(
                "Y operator shape differs from bins; initialize matching binning",
            )

    # All caller inputs have now passed before changing the core table state.
    interface.init_accuracy_boost(
        accuracy_boost=settings['core_accuracyboost'],
        integration_accuracy=settings['integration_accuracy'],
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
    def checkpoint(
        name,  # covariance stage reported to the progress callback
        since,  # start time of this covariance stage
    ):
        """Record a completed stage and report time since the forecast began.

        Stage times describe this ordinary run; they are not benchmarks.
        """
        stages[name] = time.perf_counter()-since
        if progress is not None:
            progress(name, time.perf_counter()-started)

    # --- 1. One radial rule for every catalog and every internal spectrum ---
    # The covariance of AB and CD needs AC, BD, AD and BC, even when those
    # spectra are excluded from the measured vector. Keep all field pairs.
    ell = np.arange(
        2,
        settings['ell_max']+1,
        dtype=float,
    )
    geometry, base, nlens, catalogs, signal = _joint_limber(
        interface=interface, ell=ell, settings=settings, nquad=gaussian_order,
        selected_windows_fn=selected_windows_fn,
    )
    nsource = base.shape[1]-nlens
    ncount = len(catalogs['number_per_sr'])
    layout = observable_layout(
        nlens=nlens,
        nsource=nsource,
        ncluster_z=catalogs['ncluster_z'],
        nrichness=catalogs['nrichness'],
        cg_lens_bin=settings['cg_lens_bin'],
        nbin=len(resolved['edges_rad'])-1,
        excluded_gammat=settings['excluded_gammat'],
    )
    rows = layout['rows']

    ordinary_noise = noise_powers(
        lens_density=settings['lens_density_arcmin2'],
        source_density=settings['source_density_arcmin2'],
        sigma_component=settings['sigma_e_component'],
    )
    # Exclusive cluster catalogs add Poisson shot noise 1/nbar_i (nbar_i
    # per steradian), placed between galaxy and source noise in field order.
    noise = np.concatenate(
        (
            ordinary_noise[:nlens],
            1.0/catalogs['number_per_sr'],
            ordinary_noise[nlens:],
        ),
    )
    checkpoint('all_pairs_limber_spectra', started)

    # Non-Limber: below nonlimber_lmax every pair with a galaxy or cluster
    # leg receives exact minus Limber separable linear spectra (FFTLog),
    # with the Kaiser term of each density field when rsd is set: the
    # hybrid of Fang et al. (arXiv:1911.11947) that the likelihood uses for
    # w_gg, w_cc and w_cg.
    #
    # C builds the same windows on the same radial rule as the Limber
    # snapshot above. ell runs over 2..ell_max, so the correction's
    # cutoff-1 rows (ell = 2..cutoff) are its first rows. Shear-shear stays
    # Limber.
    correction = None
    if nonlimber:
        tick = time.perf_counter()
        cutoff = min(int(settings['nonlimber_lmax']), int(settings['ell_max']))
        low = interface.covariance_cluster_nonlimber(
            a_edges=np.ascontiguousarray(settings['a_edges'], dtype=float),
            nquad=gaussian_order,
            nwindow=settings['nwindow'],
            include_rsd=rsd,
            nonlimber_lmax=cutoff,
            nonlimber_nchi=settings['nonlimber_nchi'],
        )
        correction = observed_spectra(
            spectra=low['correction'],
            ell=low['ell'],
            nlens=nlens+ncount,
        )
        checkpoint('all_pairs_nonlimber_correction', tick)

    # --- 2. Bin-averaged full-sky angular transforms and Gaussian covariance ---
    # Pure white noise is integrated analytically through mask pair areas.
    # Signal terms retain every integer multipole from 2 through ell_max;
    # the operators start at ell=0, so their ell=0 and ell=1 entries are
    # dropped to match the spectra.
    tick = time.perf_counter()
    kernels = interface.covariance_realspace_operator(
        edges_rad=resolved['edges_rad'],
        ell_max=settings['ell_max'],
        nquad=settings['angle_nquad'],
    )[:, :, 2:]
    # The [:, :, 2:] slice is a strided view into the full operator; the C
    # bindings read a dense copy in C order.
    kernels = np.ascontiguousarray(kernels)
    nbin = kernels.shape[1]

    # mask = the raw mask power C_L, L = 0..mask_ell_max, in sr^2: the
    # supplied mask_cl, or a cap of area area_sr. Its operator cutoff,
    # mask_ell_max, is independent of the cosmological signal cutoff.
    # pair_area [nbin] in sr^2 = the noise pair areas of the angular bins,
    # from that spectrum or from a measured mask correlation.
    mask = footprint_mask(
        area_sr=resolved['area_sr'],
        ell_max=settings['mask_ell_max'],
        mask_cl=settings.get('mask_cl'),
    )
    if settings.get('mask_pair_correlation') is None:
        mask_operator = interface.covariance_realspace_operator(
            edges_rad=resolved['edges_rad'],
            ell_max=settings['mask_ell_max'],
            nquad=settings['angle_nquad'],
        )
        # Pair areas use the spin-0 bin kernel, probe 3 (w(theta)).
        pair_area = interface.covariance_mask_pair_area(
            mask_cl=mask,
            area_sr=resolved['area_sr'],
            edges_rad=resolved['edges_rad'],
            scalar_kernel=np.ascontiguousarray(mask_operator[3]),
        )
        del mask_operator
    else:
        # The measured mask correlation w_W per bin gives the pair areas
        # directly, and the spectrum-based calculation above is not run.
        # A mask spectrum truncated at mask_ell_max need not resolve holes
        # smaller than its resolution, and its reconstructed areas may not
        # be positive in every bin.
        pair_area = correlation_pair_area(
            area_sr=resolved['area_sr'],
            edges_rad=resolved['edges_rad'],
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
                left=data,
                right=kernels[probe],
                weight=np.ones(len(ell)),
            )
        return values

    # The SSC observed-number subtraction below uses the Limber means, as
    # survey.realspace_covariance does: the Gaussian model must not change
    # SSC. The Gaussian blocks and the returned means use the hybrid
    # spectra when the non-Limber correction is on (added in place to the
    # first rows, ell = 2..cutoff).
    if not separate_rules:
        ssc_means = project_means(signal)
    if correction is not None:
        signal[:len(correction)] += correction
    if separate_rules or correction is not None:
        means = project_means(signal)
    else:
        means = ssc_means

    # Gaussian blocks of all two-point rows in one C call; the pair areas
    # supply the pure-noise term on each bin, as in kernels.realspace_block.
    gaussian = interface.covariance_gaussian_real(
        spectra=signal,
        noise=noise,
        rows=rows,
        operators=kernels,
        ell_min=2,
        area_sr=resolved['area_sr'],
        pair_area_sr2=pair_area,
    )
    # Release the large all-pairs spectra before the halo-table stage; no
    # later stage reads them.
    del signal, correction
    checkpoint('gaussian_and_mean', tick)

    # --- 3. Shared matter cNG and SSC, plus the selected own-profile response ---
    # The expensive matter calculation is independent of catalog labels.
    # Reuse the exact galaxy/shear pipeline, then attach cluster windows.
    tick = time.perf_counter()
    if separate_rules:
        # Count shot noise belongs to the Gaussian block. Its selection and
        # mean use the same radial rule as the cluster angular shot noise.
        gaussian_counts, _ = _count_quadrature(
            interface=interface, resolved=resolved, geometry=geometry,
            catalogs=catalogs, variance=np.zeros_like(geometry[2]),
        )
        # SSC needs the Limber mean on its own shells for the catalog
        # normalization. Rebuild every selected window on those shells.
        geometry, base, _, catalogs, halo_signal = _joint_limber(
            interface=interface, ell=ell, settings=settings,
            nquad=settings["radial_nquad"],
            selected_windows_fn=selected_windows_fn,
        )
        ssc_means = project_means(halo_signal)
        del halo_signal

    compressed = compress_operators(
        operators=kernels,
        ell=ell,
        coarse_ell=coarse_ell,
    )

    del kernels

    def report_matter(
        completed,  # number of covariance terms already evaluated
        total,  # total number of covariance terms requested
    ):
        """Report the common halo-table progress in whole-forecast seconds."""
        if progress is not None:
            progress(f'Matter shell {completed}/{total}', time.perf_counter()-started)

    # compressed is [4,nbin,ncoarse]; the reshape stacks the four probes into
    # one [4*nbin,ncoarse] operator, so all probes share one matter pass.
    matter = _matter_covariance_tables(
        interface=interface,
        settings=resolved,
        geometry=geometry,
        coarse_ell=coarse_ell,
        transform=compressed.reshape(4*nbin, -1),
        mask=mask,
        keep_long_power=resolved.get('cluster_area_table') is not None,
        progress=report_matter,
    )
    # Only cluster-lensing rows carry the own-profile term, so it needs the
    # gamma_t operators (probe 2) alone.
    own = _own_profile_response(
        interface=interface,
        settings=resolved,
        geometry=geometry,
        catalogs=catalogs,
        coarse_ell=coarse_ell,
        transform=np.ascontiguousarray(compressed[2]),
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
    windows = np.concatenate(
        (
            base[0, :nlens],
            catalogs['window']*catalogs['bias'],
            base[1, nlens:],
        ),
    )
    mean_window = windows.copy()
    mean_window[nlens+ncount:] = 0.0

    # pair[r] = W_A*W_B on every shell for row r, [nrow,nstate]. Indexing the
    # [probe,nbin,nstate] responses with rows[:, 0] gives each row the
    # response of its own probe, [nrow,nbin,nstate]. The Limber measure is
    # dchi*W_A*W_B/f_K^2; dchi enters later as the projection weight.
    pair = windows[rows[:, 1]]*windows[rows[:, 2]]
    projected_response = matter['response'].reshape(
        4,
        nbin,
        nstate,
    )
    shell = pair[:, None, :]*projected_response[rows[:, 0]]/distance**2

    # Cluster-lensing rows also respond through the selected halo's own
    # profile, J11/n, weighted by the unbiased window q_c: the one-halo
    # term carries no large-scale bias. Base windows omit cluster fields,
    # so source field second sits in base column second-ncount, and
    # category % nrichness is the richness bin of the profile.
    for row, (
        probe,
        first,
        second,
    ) in enumerate(rows):
        if 2 == probe and nlens <= first < nlens+ncount:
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

    # Long-mode variance per radial shell through the two-point mask,
    # sigma_b^2(chi) in c/H0. The joint projection uses this variance for
    # count/two-point crosses; count-count SSC is replaced below if its
    # area differs. The area table alone cannot give a mask cross-spectrum.
    variance = matter['variance']
    counts, count_area = _count_quadrature(
        interface=interface, resolved=resolved, geometry=geometry,
        catalogs=catalogs, variance=variance,
    )
    if not separate_rules:
        gaussian_counts = counts

    # Two-point and count responses stacked into one [ndata,nstate] table in
    # data-vector order. SSC is then one projection: entry (i,j) is the sum
    # over shells of R_i*dchi*sigma_b^2*R_j.
    two_point = layout['two_point_positions']
    count_positions = layout['count_positions']
    ndata = len(two_point)+len(count_positions)
    response = np.empty((ndata, nstate))
    response[two_point] = shell
    del shell
    response[count_positions] = counts['shell_response']
    ssc = interface.covariance_project(
        left=response,
        right=response,
        weight=dchi*variance,
    )
    del response
    _mirror_upper(ssc)

    # With an area table, two counts of one shell share the footprint
    # Omega(z), so their SSC uses the long-mode variance of that footprint.
    # The count-two-point blocks above keep the two-point variance.
    if np.any(count_area != resolved['area_sr']):
        count_variance = _count_variance(
            interface=interface,
            area=count_area,
            area_sr=resolved['area_sr'],
            variance=variance,
            distance=distance,
            long_power=matter['long_power'],
            mask_ell_max=settings['mask_ell_max'],
            redshift=1.0 / geometry[0] - 1.0,
        )
        count_ssc = interface.covariance_project(
            left=counts['shell_response'],
            right=counts['shell_response'],
            weight=np.ascontiguousarray(dchi*count_variance),
        )
        _mirror_upper(count_ssc)
        ssc[np.ix_(count_positions, count_positions)] = count_ssc

    # In the biased-tracer cNG approximation the matter trispectrum has
    # one linear bias per density leg. Keep every crossed radial window.
    # Count rows stay zero here: their non-SSC cross terms with two-point
    # functions are omitted by this stated approximation (settings
    # count_cross_model and omitted_terms), not shown to vanish.
    connected = project_connected(
        interface=interface,
        rows=rows,
        pair_window=pair,
        projected=matter['projected'],
        measure=dchi/(resolved['area_sr']*distance**6),
    )

    # np.ix_(p, p) addresses the sub-block at rows p and columns p, so each
    # piece lands at its data-vector positions. Under the stated
    # approximation G has no count/two-point block and cNG no count rows;
    # those entries stay zero.
    joint_gaussian = np.zeros((ndata, ndata))
    joint_gaussian[np.ix_(two_point, two_point)] = gaussian
    joint_gaussian[np.ix_(count_positions, count_positions)] = gaussian_counts['poisson']
    del gaussian
    joint_cng = np.zeros((ndata, ndata))
    joint_cng[np.ix_(two_point, two_point)] = connected
    del connected
    components = {
        'gaussian': joint_gaussian,
        'ssc': ssc,
        'cng': joint_cng,
    }

    # Means in the same data-vector order; means.ravel() lists bins fastest
    # within each row, matching two_point_positions.
    joint_signal = np.empty(ndata)
    joint_signal[two_point] = means.ravel()
    joint_signal[count_positions] = gaussian_counts['mean']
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
                interface=interface,
                covariance=matrix,
                indices=positions,
                operator=operator,
            )
            # A*C*A^T is symmetric. Its two multiplication orders can
            # differ by roundoff across the diagonal; retain one computed
            # triangle, as in the ordinary SSC/cNG assembly. This neither
            # changes a diagonal variance nor repairs a negative mode.
            _mirror_upper(transformed)
            components[name] = transformed
        # Localize the means as y=T*x: with these operands covariance_project
        # returns sum_j x[row,j]*T[i,j] at [row,i].
        localized_mean = interface.covariance_project(
            left=np.ascontiguousarray(joint_signal[positions]),
            right=operator,
            weight=np.ones(nbin),
        )
        joint_signal[positions] = localized_mean
        # The per-row means are read back from the localized vector, so the
        # returned signal matches the matrices. positions[:, -1] is the last
        # Y bin of each cluster-lensing row, the exact null, removed only
        # from valid_indices.
        means = joint_signal[two_point].reshape(len(rows), nbin)
        valid = np.delete(arr=valid, obj=positions[:, -1])
    components['total'] = components['gaussian']+components['ssc']
    components['total'] += components['cng']
    checkpoint('localization', tick)
    checkpoint('total', started)

    # The returned mapping: the components plus the layout entries, means,
    # geometry and resolved settings. coordinate is each bin's geometric
    # center sqrt(lower*upper) in arcmin, from the lower edges edges[:-1]
    # and the upper edges edges[1:].
    components.update(layout)
    components.update(
        {
            'signal': means,
            'mean_counts': gaussian_counts['mean'],
            'joint_signal': joint_signal,
            'valid_indices': valid,
            'geometry': geometry,
            'coarse_ell': coarse_ell,
            'pair_area_sr2': pair_area,
            'coordinate': np.sqrt(edges[:-1]*edges[1:]),
            'coordinate_label': r'$\theta\;[\mathrm{arcmin}]$',
            'settings': resolved,
            'stages_s': stages,
        },
    )
    return components


def save_forecast(
    result,  # compute_forecast output, including its resolved settings
    filename,  # destination .npz path outside the likelihood data folder
):
    """Save joint arrays, row positions and explicit model limits together.

    Arguments:
        result   = compute_forecast output, including its resolved settings.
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
        result['settings'],
        default=_json_array,
        allow_nan=False,
    )
    arrays['stages_json'] = json.dumps(result['stages_s'], allow_nan=False)
    np.savez(file=filename, **arrays)
