"""Fisher forecasting helpers shared by the EXAMPLE_EVALUATE notebooks.

How to read this module
-----------------------
The module computes Fisher forecasts: five-point derivatives of a theory
data vector, the Fisher matrix built from them, the figure of merit
(FoM) of a parameter pair, the numerical noise of the derivatives, and
plots of the forecast contours.

Start with the five-point stencil, get_ddv, get_Fisher and get_FoM.
Read the noise functions when judging the accuracy of a derivative, and
the dictionary-based section when a project gives its parameters by
name. The map below follows the file order.

Derivatives of the data vector:
  FIVE_POINT_OFFSETS, FIVE_POINT_WEIGHTS
                      the five-point stencil every derivative uses
  nonlimber_derivative_mode
                      set galaxy early-exit tolerances to zero during
                      derivative evaluation, then restore the supplied
                      production bases even if evaluation raises
  get_ddv             five-point finite-difference derivative of dv
  get_ddv_dkit        the same derivative via the derivkit package

Fisher matrix and figure of merit:
  add_gaussian_priors add 1/sigma^2 to the diagonal for Gaussian
                      priors
  fisher_from_derivatives
                      F = D^T C^-1 D from an already computed
                      derivative matrix D
  get_Fisher          the same contraction from a derivative function
  get_Fisher2         the same, with derivkit derivatives
  get_FoM             figure of merit of one parameter pair

Numerical noise of the derivatives:
  get_stencil_noise   numerical noise of one evaluation along one
                      parameter, measured from the five stencil points
                      (fourth difference), the spurious Fisher prior a
                      it implies, and the five-point derivative from the
                      same evaluations
  get_fom_noise_weights
                      R_j^2, sigma_j^2 and the lever of every column of
                      F: how strongly the noise of column j reaches the
                      FoM of one pair
  predict_fom_noise   change of the FoM of one pair from diagonal
                      additions a_j to F, to first order and exactly

Plots:
  plot_Fisher         getdist triangle plot of Fisher contours,
                      optionally against MCMC chains
  plot_Fisher_amplitude_cut
                      the amplitude-bias prior box with the region
                      A_s b_i^2/(A_s b_i^2)_fid > cut shaded and the
                      Fisher 1 and 2 sigma contours about the fiducial
  plot_Fisher_prior_walls
                      Fisher 1 and 2 sigma contours against the walls of
                      a flat prior (boxes and linear walls such as
                      w0 + wa), the excluded region shaded

Dictionary-based forecasts (parameters by name; their section comment
introduces them):
  symmetric_matrix    check and symmetrize a covariance-like matrix
  ExactMeanCache      reuse a prediction only for identical parameters
  shear_calibration_derivatives
                      exact derivatives with respect to the shear
                      calibrations m_i, with no new prediction
  differentiate       five-point derivatives at the steps h and h/2
  hartlap_factor      debias the inverse of a simulated covariance
  fisher_matrix       F from derivatives and a covariance or precision
  resolved_fisher     check that F constrains every parameter direction
  parameter_covariance
                      F^-1 once every direction is constrained
  figure_of_merit     get_FoM of a pair given by name
  retained_stencil_noise
                      get_stencil_noise on saved stencil vectors
  make_offset_predictor
                      adapt a dictionary prediction to get_stencil_noise
  compare_information a base probe group against its joint extension
  marginalized_errors errors and rank statuses of compare_information

The stencil and the Fisher algebra the project drivers share:
  five_point          the five-point derivative from four evaluated
                      vectors (FIVE_POINT_OFFSETS, FIVE_POINT_WEIGHTS)
  fisher_bias         linear parameter shifts from fitting one model to
                      another model's data vector
  combine             sum of the Fisher matrices of independent datasets
                      on their shared parameter names
  marginalized_sigma  marginalized 1-sigma errors sqrt((F^-1)_pp)
  stable_inverse      pseudo-inverse of a Fisher matrix that may be
                      singular: scaled to unit diagonal, directions
                      below rtol of the largest eigenvalue dropped

The private helpers (names that start with _) sit just before their
first caller: _scaled_fisher_solve and _fisher_covariance before get_FoM,
and the contour and panel helpers before plot_Fisher_amplitude_cut.

A Fisher matrix forecasts parameter uncertainties from the derivatives
of the theory data vector. Near the fiducial parameter vector p0, expand
the predicted data vector mu to first order, mu(p0 + dp) ~ mu0 + D dp,
with D the (n_data, n_params) matrix whose column p is the derivative of
mu with respect to parameter p.

For a Gaussian data likelihood L with a covariance C that is held fixed
(no parameter dependence of C), the quadratic part of the change of
-2 ln L about the fiducial is then dp^T F dp with

    F = D^T C^-1 D,

the Fisher matrix. It measures how strongly parameter changes move the
predictions relative to their correlated measurement uncertainty. Entry
F_ij carries the reciprocal units of parameter i times parameter j.

The forecast is local (first order about the fiducial), differentiates
no covariance, and knows nothing of flat prior walls; within it, the
inverse F^-1 is the forecast parameter covariance. Two different errors
follow for one parameter p:
  - 1/sqrt(F_pp) is the error with every other parameter held fixed;
  - sqrt((F^-1)_pp), from the diagonal of the inverse, is the
    marginalized error after every other parameter (nuisances included)
    is free to move. The second is what an analysis quotes.

The matrix and plotting calculations use numpy/getdist. Data-vector
evaluation needs a project's compiled cosmolike interface, and
nonlimber_derivative_mode temporarily changes that interface's galaxy
projection tolerances, restoring the production bases on exit.

These dependencies arrive as explicit arguments, never by replacing a
function at run time (a monkey patch):
  - get_ddv, get_ddv_dkit and get_Fisher2 take the notebook's
    data-vector function as their first argument (`dv`, called as
    dv(param=<1D parameter array>, AccuracyBoost=<float>) and returning
    the theory vector);
  - get_Fisher takes a derivative function built from it (`ddv`).

This module therefore never imports a cosmolike interface, and every
project shares it. Each project binds its own dv, fiducial values,
priors, and covariance in thin wrappers
(interface/cosmolike_<project>_notebook_wrappers.py).
"""

from contextlib import contextmanager
from types import MappingProxyType
import itertools

import numpy as np

# The five-point stencil, the one definition every derivative of this
# package (get_ddv, get_stencil_noise, differentiate, five_point) and of
# the projects uses. With m(p) the data vector as a function of one
# parameter p and d the step,
#
#   dm/dp = sum_k FIVE_POINT_WEIGHTS[k] m(p + FIVE_POINT_OFFSETS[k] d)/d
#         = [-m(p + 2d) + 8 m(p + d) - 8 m(p - d) + m(p - 2d)]/(12 d),
#
# which is exact for a vector up to quartic in p (its error is of order
# d^4, against d^2 for the central difference [m(p + d) - m(p - d)]/(2d)).
# The center point has weight zero and is never evaluated.
#
# Example: m(p) = p^3 at p = 1 with d = 0.1 gives
#   [-(1.2)^3 + 8 (1.1)^3 - 8 (0.9)^3 + (0.8)^3]/1.2
#   = [-1.728 + 10.648 - 5.832 + 0.512]/1.2 = 3.6/1.2 = 3,
# the exact derivative 3 p^2 = 3.
FIVE_POINT_OFFSETS = (
    2.0,
    1.0,
    -1.0,
    -2.0,
)
FIVE_POINT_WEIGHTS = (
    -1.0/12.0,
    8.0/12.0,
    -8.0/12.0,
    1.0/12.0,
)


@contextmanager
def nonlimber_derivative_mode(
    interface,  # the caller's compiled interface
    production_gg,  # production non-Limber stopping tolerance for clustering
    production_gs,  # production non-Limber stopping tolerance for galaxy shear
):
    """Disable real-space non-Limber early exits during derivatives.

    The real-space galaxy projections can stop their non-Limber calculation
    when it agrees with Limber within a tolerance. The stopping multipole is
    an integer that can change between nearby parameter values. Its jump can
    enter a finite difference as false information.

    Zero tolerances keep the non-Limber calculation through the configured
    multipole cap at every stencil point, including when the global accuracy
    boost changes. The cluster-clustering and cluster-galaxy projections
    read the same base gg tolerance directly (0.002 with the default
    settings), so the zero tolerance fixes their multipole range across the
    stencil too.

    Arguments:
      interface = the caller's compiled interface, providing
                  init_nonlimber_tolerance(gg_tol=..., gs_tol=...).
      production_gg, production_gs = finite, nonnegative base tolerances configured
          in the likelihood or notebook. Do not pass get_nonlimber_tolerance(): that
          getter returns the effective values after division by the accuracy factor.

    Returns:
      a context manager for a with block; it yields no value.

    Side effects:
      Sets both base tolerances to zero on entry and restores the supplied
      production bases in finally, including when the evaluation raises.
      It does not restore the accuracy boost or change the multipole cap.
      Fourier galaxy spectra do not use this early exit.

    Raises:
      ValueError before mutation if either production tolerance is invalid.
      This context must not contain initial_setup(), which resets C state,
      or another explicit call that changes the non-Limber tolerances.
    """
    production_gg = float(production_gg)
    production_gs = float(production_gs)
    if not np.isfinite(production_gg) or 0.0 > production_gg:
        raise ValueError(
            f"production_gg = {production_gg}; pass the finite, nonnegative "
            "base tolerance from the likelihood configuration",
        )
    if not np.isfinite(production_gs) or 0.0 > production_gs:
        raise ValueError(
            f"production_gs = {production_gs}; pass the finite, nonnegative "
            "base tolerance from the likelihood configuration",
        )
    interface.init_nonlimber_tolerance(gg_tol=0.0, gs_tol=0.0)
    try:
        yield
    finally:
        interface.init_nonlimber_tolerance(
            gg_tol=production_gg, gs_tol=production_gs)


def get_ddv(
    dv,  # the data-vector function
    index=0,  # position of the varied parameter in the CV layout
    h=0.02,  # relative derivative step (absolute when the fiducial is 0)
    CV=None,  # fiducial parameter vector (required; None raises)
    AccuracyBoost=1.0,  # forwarded to every dv evaluation
):
    """Differentiate the data vector along one parameter (5-point rule).

    Four evaluations at +-h and +-2h around the fiducial are combined
    with the standard five-point-stencil weights (the center point has
    weight zero, so it is never evaluated).

    The step is relative (p0 * (1 + s)) so one h suits parameters of
    any magnitude; a parameter whose fiducial is zero at the 1e-12
    absolute tolerance (|p0| <= 1e-12) takes absolute steps instead.

    One test, np.isclose(p0, 0.0, atol=1e-12), selects both the steps
    and the final divisor (h for absolute steps, h * p0 for relative
    ones), so every fiducial gets a consistent five-point derivative: a
    tiny nonzero fiducial below the tolerance is differentiated with
    absolute steps, exactly as a fiducial at 0.0 is.

    Arguments:
      dv            = the data-vector function, called as dv(param=<1D array>,
                      AccuracyBoost=AccuracyBoost).
      index         = position of the differentiated parameter inside CV.
      h             = relative step size (0.02 = two percent); the absolute step
                      when |p0| <= 1e-12. Must be finite and positive.
      CV            = 1D array of fiducial parameter values (required; the None
                      default is a placeholder). Never modified: each evaluation
                      works on a copy.
      AccuracyBoost = forwarded to every dv evaluation.

    Returns:
      1D array: d(data vector)/d(parameter) at the fiducial.
    """
    if CV is None:
        raise ValueError("get_ddv needs a fiducial parameter vector CV.")
    if isinstance(h, (bool, np.bool_)) or not np.isscalar(h) or not np.isfinite(h) or 0.0 >= h:
        raise ValueError(
            f"get_ddv step h is {h!r}; expected a finite positive scalar: "
            "choose a positive derivative step",
        )
    fiducial = np.asarray(CV, dtype=np.float64)
    if 1 != fiducial.ndim or not np.all(np.isfinite(fiducial)):
        raise ValueError("get_ddv CV must be a finite 1D parameter vector.")
    if (isinstance(index, (bool, np.bool_))
            or not isinstance(index, (int, np.integer))
            or not 0 <= index < len(fiducial)):
        raise ValueError("get_ddv index must be an integer in 0..len(CV)-1.")
    # the five-point-stencil weights (-1, 8, -8, 1)/12 paired with
    # the steps (2h, h, -h, -2h) (FIVE_POINT_WEIGHTS, FIVE_POINT_OFFSETS);
    # zip walks the two arrays in step, handing one (step, weight) pair
    # per loop turn
    coeffs = np.array(FIVE_POINT_WEIGHTS, dtype=np.float64)
    steps  = np.array(FIVE_POINT_OFFSETS, dtype=np.float64)*h
    p0 = float(fiducial[index])
    absolute_step = np.isclose(
        p0,
        0.0,
        atol=1e-12,
    )
    result = None
    for s, c in zip(steps, coeffs):
        # copy=True: p is an independent copy, so writing p[index]
        # below cannot touch the caller's CV array
        p = np.array(
            CV,
            dtype = np.float64,
            copy=True,
        )
        # ternary a if cond else b: absolute step when the fiducial
        # is (numerically) zero, relative step otherwise
        p[index] = p0 + s if absolute_step else p0 * (1.0 + s)
        vec = dv(param=p, AccuracyBoost=AccuracyBoost)
        # accumulate c * vec; the first turn initializes result
        result = c*vec if result is None else result + c*vec
    # divide by the step scale: h for absolute steps, h * p0 for
    # relative ones. absolute_step is the same test the loop used to
    # pick the steps, so divisor and steps always describe one and
    # the same stencil.
    return result / (h if absolute_step else h * p0)


def get_ddv_dkit(
    dv,  # the data-vector function (see get_ddv)
    index=0,  # position of the varied parameter in the CV layout
    CV=None,  # fiducial parameter vector (required; None raises)
    AccuracyBoost=1.0,  # forwarded to every dv evaluation
    min_samples=7,  # derivkit: minimum number of fitted points
    fallback_mode="poly_at_floor",  # derivkit: strategy when the fit is rejected
):
    """Differentiate the data vector along one parameter with derivkit.

    derivkit fits a polynomial of degree equal to the derivative order
    (a straight line for a first derivative) through adaptively chosen
    sample points and differentiates the fit.

    The center sample cancels from the fitted slope when sample points
    are symmetric. The inverse-distance weights are squared by the line
    fit, so pairs at different distances contribute nearly equally to
    the slope despite their very different steps. For a fiducial above
    1e-3 in magnitude, samples are about 1% to 5% away. Near zero,
    derivkit instead uses absolute steps near 1e-6 to 4e-5. Numerical
    differences at those steps can add false Fisher information. Use
    get_ddv with a tested absolute step for such a parameter.

    Arguments:
      dv            = the data-vector function (see get_ddv).
      index         = position of the differentiated parameter inside CV.
      CV            = 1D array of fiducial parameter values (required; the None
                      default is a placeholder). Never modified.
      AccuracyBoost = forwarded to every dv evaluation.
      min_samples   = minimum number of sample points for the fit.
      fallback_mode = derivkit's strategy when the fit rejects the samples (see the
                      derivkit documentation).

    Returns:
      1D array: d(data vector)/d(parameter) at the fiducial.
    """
    if CV is None:
        raise ValueError("get_ddv_dkit needs a fiducial parameter vector CV.")
    fiducial = np.asarray(CV, dtype=np.float64)
    if 1 != fiducial.ndim or not np.all(np.isfinite(fiducial)):
        raise ValueError("get_ddv_dkit CV must be a finite 1D parameter vector.")
    if (isinstance(index, (bool, np.bool_))
            or not isinstance(index, (int, np.integer))
            or not 0 <= index < len(fiducial)):
        raise ValueError("get_ddv_dkit index must be an integer in 0..len(CV)-1.")
    # imported here, not at module top: derivkit is optional and only
    # this function and get_Fisher2 need it
    from derivkit import adaptive_fit

    p0 = float(CV[index])
    # func is a one-argument closure over CV and dv: derivkit varies
    # x, and func rebuilds the full parameter array around it
    def func(x):
        """Return the data vector with parameter `index` of CV set to x."""
        p = np.array(
            CV,
            dtype = np.float64,
            copy=True,
        )
        p[index] = x
        return dv(param=p, AccuracyBoost=AccuracyBoost)
    dk = adaptive_fit.AdaptiveFitDerivative(function=func, central_value=p0)
    return dk.compute(
        diagnostics=False,
        min_samples=min_samples,
        fallback_mode=fallback_mode,
    )


def _prior_precisions(priors, nparams):
    """Check the Gaussian priors and return their rows and inverse variances.

    Check before evaluating derivatives. The diagonal update uses the same
    conversion when it adds each prior to the finished Fisher matrix.
    """
    if not hasattr(priors, "items"):
        raise ValueError("Gaussian priors must map indices to (mean, sigma).")
    idxs = []
    precisions = []
    for index, prior in priors.items():
        if (isinstance(index, bool) or not isinstance(index, (int, np.integer))
                or not 0 <= index < nparams):
            raise ValueError(f"Prior index {index!r} must be an integer Fisher row.")
        try:
            prior_values = np.asarray(prior, dtype=float)
        except (TypeError, ValueError):
            raise ValueError(f"Prior at index {index} needs finite (mean, positive sigma).") from None
        if prior_values.shape != (2,) or not np.all(np.isfinite(prior_values)) or 0 >= prior_values[1]:
            raise ValueError(f"Prior at index {index} needs finite (mean, positive sigma).")
        if any(isinstance(value, (bool, np.bool_)) for value in prior):
            raise ValueError("Prior means and widths must be numbers, not flags.")
        with np.errstate(over="ignore", under="ignore"):
            precision = (1.0/prior_values[1])**2
        if not np.isfinite(precision) or 0 == precision:
            raise ValueError(f"Prior precision at index {index} is outside the float range.")
        idxs.append(int(index))
        precisions.append(precision)
    return idxs, precisions


def add_gaussian_priors(
    F,  # Fisher matrix (2D square array), not modified
    priors,  # {parameter index: (mean, sigma)}
):
    """Add Gaussian priors to a Fisher matrix.

    A Gaussian prior of width sigma on parameter i adds 1/sigma^2 to
    F[i, i] and nothing else.

    Arguments:
      F      = Fisher matrix (2D square array), not modified.
      priors = {parameter index: (mean, sigma)}; only sigma enters a Fisher matrix
               (the mean shifts no curvature).

    Returns:
      a copy of the Fisher matrix with the priors added; the input
      matrix is not modified.
    """
    Fp = symmetric_matrix(F, name="Fisher matrix")
    idxs, precisions = _prior_precisions(priors, len(Fp))
    # Add the prior curvature to the selected diagonal entries only.
    with np.errstate(over="ignore"):
        np.add.at(Fp, (idxs, idxs), precisions)
    if not np.all(np.isfinite(np.diag(Fp))):
        raise ValueError("Adding the priors overflowed the Fisher diagonal.")
    return Fp


def fisher_from_derivatives(
    D,  # matrix of observable derivatives with respect to parameters
    invcov,  # inverse covariance of the measured data vector
):
    """Return the Fisher matrix F = D^T C^-1 D of a derivative matrix.

    Use it whenever the derivatives are already computed: every Fisher
    assembly of this module (get_Fisher, get_Fisher2 and the precision
    branch of fisher_matrix) contracts them here, in one order, so that
    they agree to the last bit.

    Arguments:
      D      = 2D (n_data, n_params) array, D[a, p] = d mu_a / d p, with mu_a entry
               a of the model data vector and p a parameter.
      invcov = 2D (n_data, n_data) inverse covariance C^-1 of the data vector (the
               precision matrix).

    Returns:
      the (n_params, n_params) Fisher matrix, in the reciprocal units of
      the parameter pairs (F_pq in 1/(units of p x units of q)).
    """
    # @ is numpy matrix multiplication: D^T (C^-1 D), with C^-1 D formed
    # first (n_data x n_params), so the large matrix multiplies a thin one.
    checked_invcov = symmetric_matrix(
        invcov,
        name="fisher_from_derivatives invcov",
    )
    fisher = D.T @ (checked_invcov @ D)
    return 0.5 * (fisher + fisher.T)


def _check_fisher_inputs(CV, invcov, priors, caller):
    """Reject malformed Fisher inputs before evaluating any derivatives."""
    if CV is None or invcov is None:
        raise ValueError(f"{caller} needs CV and invcov before derivatives.")
    fiducial = np.asarray(CV, dtype=np.float64)
    if 1 != fiducial.ndim or 0 == len(fiducial) or not np.all(np.isfinite(fiducial)):
        raise ValueError(f"{caller} CV must be a nonempty finite 1D vector.")
    symmetric_matrix(invcov, name=f"{caller} invcov")
    if priors is not None:
        _prior_precisions(priors, len(fiducial))


def get_Fisher(
    ddv,  # derivative function, called once per parameter (see get_ddv)
    CV=None,  # fiducial parameter vector (required; None raises)
    h=0.02,  # relative derivative step (absolute when the fiducial is 0)
    AccuracyBoost=3.1,  # forwarded to every data-vector evaluation
    priors=None,  # {index: (mean, sigma)} Gaussian priors; None adds none
    invcov=None,  # inverse covariance, shape (n_data, n_data); required
):
    """Assemble F = D^T C^-1 D from a derivative function.

    The module docstring derives the expression: the local Gaussian
    forecast with a fixed data covariance, valid to first order
    about the fiducial CV. For marginalized errors invert the full
    returned matrix; the diagonal of F itself gives fixed-parameter
    errors only.

    Arguments:
      ddv           = derivative function, called as ddv(index=p, h=h, CV=CV,
                      AccuracyBoost=AccuracyBoost) for every parameter p (the
                      project wrappers pass their own get_ddv, which calls this
                      module's get_ddv with the project's dv).
      CV            = 1D array of fiducial parameter values (required); its length
                      sets the number of columns of D.
      h             = relative step forwarded to ddv.
      AccuracyBoost = forwarded to ddv (derivatives want accurate vectors:
                      differences amplify numerical noise).
      priors        = None, or {index: (mean, sigma)} Gaussian priors added on the
                      diagonal.
      invcov        = inverse covariance of the data vector, a 2D (n_data, n_data)
                      array matching the length of the vectors ddv returns
                      (required).

    Returns:
      the Fisher matrix (n_params x n_params array).
    """
    _check_fisher_inputs(CV, invcov, priors, "get_Fisher")
    # D[a, p] = d mu_a / d p, shape (n_data, n_params). The
    # comprehension evaluates ddv once per parameter (four
    # data-vector evaluations per call with get_ddv); np.column_stack
    # glues the returned 1D arrays side by side as the columns of D
    D = np.column_stack(
        [
            ddv(
                index=p,
                h=h,
                CV=CV,
                AccuracyBoost=AccuracyBoost,
            )
            for p in list(range(len(CV)))
        ],
    ).astype(np.float64)
    # fisher_from_derivatives contracts F = D^T (C^-1 D). The inverse
    # covariance weights coherent changes of the predictions: two
    # parameters with nearly parallel derivative columns move the data
    # the same way, so the data constrain their combination rather than
    # each one. The degeneracy shows up as nearly dependent columns of
    # D, as a small eigenvalue of F, and as large entries of F^-1.
    #
    # How correlations between data entries change the information
    # depends on the direction of the response. At fixed per-entry
    # variances, positive correlation weakens what a common-mode response
    # (all entries moving together) measures and sharpens what a
    # difference-mode response (entries moving apart) measures. Visual
    # curve separation in the data-vector plots measures none of this.
    F = fisher_from_derivatives(D, invcov)
    if priors is not None:
        F = add_gaussian_priors(F=F, priors=priors)
    return F


def get_Fisher2(
    dv,  # the data-vector function (see get_ddv)
    CV=None,  # fiducial parameter vector (required; None raises)
    AccuracyBoost=3.0,  # forwarded to every data-vector evaluation
    priors=None,  # {index: (mean, sigma)} Gaussian priors; None adds none
    invcov=None,  # inverse covariance, shape (n_data, n_data); required
    min_samples=7,  # derivkit: minimum fitted points (get_ddv_dkit)
    fallback_mode="poly_at_floor",  # derivkit: rejected-fit strategy (get_ddv_dkit)
):
    """Assemble F = D^T C^-1 D with derivkit derivatives.

    Arguments:
      dv            = the data-vector function (see get_ddv); the derivkit
                      derivative is built from it per parameter.
      CV            = 1D array of fiducial parameter values (required).
      AccuracyBoost = forwarded to every dv evaluation.
      priors        = None, or {index: (mean, sigma)} Gaussian priors.
      invcov        = inverse covariance of the data vector, a 2D (n_data, n_data)
                      array (required).
      min_samples, fallback_mode = forwarded to get_ddv_dkit.

    Returns:
      the Fisher matrix (n_params x n_params array).
    """
    _check_fisher_inputs(CV, invcov, priors, "get_Fisher2")
    # one derivkit derivative per parameter, glued as the columns of
    # D as in get_Fisher
    D = np.column_stack(
        [
            get_ddv_dkit(
                dv,
                index=p,
                CV=CV,
                AccuracyBoost=AccuracyBoost,
                min_samples=min_samples,
                fallback_mode=fallback_mode,
            )
            for p in list(range(len(CV)))
        ],
    ).astype(np.float64)
    F = fisher_from_derivatives(D, invcov)
    if priors is not None:
        F = add_gaussian_priors(F=F, priors=priors)
    return F


def _scaled_fisher_solve(
    fisher,  # symmetric positive-definite information matrix
    right,  # vector or matrix of right-hand sides
    name="Fisher matrix",  # input name in validation errors
):
    """Solve a positive Fisher system in unit-diagonal coordinates.

    Scaling both sides prevents parameter units from setting the numerical
    precision of covariance and bias calculations.

    Arguments:
      fisher = square positive-definite information matrix.
      right  = vector or matrix of right-hand sides with matching rows.

    Returns:
      solution with the same shape as right.

    Raises:
      ValueError when the matrix or right-hand side is invalid.
    """
    matrix = symmetric_matrix(fisher, name=name)
    values = np.asarray(right, dtype=float)
    if values.ndim not in (1, 2) or values.shape[0] != len(matrix) or not np.all(np.isfinite(values)):
        raise ValueError("Fisher right-hand side must be finite and match matrix rows.")
    diagonal = np.diag(matrix)
    if np.any(0 >= diagonal):
        raise ValueError(f"{name} is not positive definite.")
    scales = np.sqrt(diagonal)
    normalized = matrix / scales[:, None] / scales[None, :]
    try:
        factor = np.linalg.cholesky(normalized)
    except np.linalg.LinAlgError as error:
        raise ValueError(f"{name} is not positive definite.") from error
    from scipy.linalg import cho_solve
    scaled_right = values / scales if 1 == values.ndim else values / scales[:, None]
    solution = cho_solve((factor, True), scaled_right)
    # The rescaled solution may fit even when the physical shift overflows.
    # Give callers the same clear failure for either a vector or a matrix.
    with np.errstate(over="ignore", invalid="ignore"):
        answer = solution / scales if 1 == values.ndim else solution / scales[:, None]
    if not np.all(np.isfinite(answer)):
        raise ValueError("Fisher solve produced nonfinite parameter shifts.")
    return answer


def _fisher_covariance(fisher):
    """The inverse is symmetric, but solving its columns separately introduces roundoff."""
    return invert_symmetric_positive(matrix=fisher, name="Fisher matrix")


def invert_symmetric_positive(
    matrix,  # symmetric positive-definite matrix to invert
    name="covariance",  # description used in an invalid-input error
):
    """Invert a positive matrix after scaling its diagonal to unity.

    Covariance entries can use very different physical units. The scaled
    Cholesky solve limits round-off, and averaging the two inverse triangles
    removes the small asymmetry introduced by independent column solves.

    Arguments:
      matrix = finite symmetric positive-definite 2D square matrix.
      name   = matrix description included in a validation error.

    Returns:
      A symmetric inverse with the same shape as matrix.

    Raises:
      ValueError if matrix is malformed or is not positive definite.
    """
    checked = symmetric_matrix(matrix, name=name)
    inverse = _scaled_fisher_solve(
        fisher=checked,
        right=np.eye(len(checked)),
        name=name,
    )
    return 0.5 * (inverse + inverse.T)


def get_FoM(
    i,  # index of the first forecast parameter
    j,  # index of the second forecast parameter
    F,  # Fisher matrix
):
    """Compute the figure of merit of the parameter pair (i, j).

    FoM = 1/sqrt(det C_ij), with C_ij the 2x2 block of the parameter
    covariance (the inverse of the full Fisher matrix) for parameters i
    and j: a larger FoM means a smaller error ellipse.

    Inverting the full matrix first marginalizes every other parameter
    of F (cosmology and nuisances alike), so the block is the
    marginalized pair covariance, not the inverse of the pair's 2x2
    Fisher block. The forecast requires a nonsingular, positive-definite
    Fisher matrix.

    The FoM is proportional to the inverse area of the pair's error
    ellipse, with the probability-contour constant (the delta chi2 of a
    chosen confidence level) left out. It carries the reciprocal units
    of parameter i times parameter j: values compare only between
    forecasts of the same two parameters in the same normalization with
    a stated nuisance set.

    Arguments:
      i, j = the two parameter indices.
      F    = Fisher matrix.

    Returns:
      the figure of merit as a float. A returned value always comes
      from a positive-definite covariance block: the eigenvalue
      check raises before anything else is computed.

    Raises:
      ValueError when the full Fisher matrix is not positive definite
      (any eigenvalue <= 0): its inverse is then no covariance, even when
      the selected 2x2 block of that inverse happens to look valid.

      ValueError when the marginalized 2x2 block is not positive
      definite (any eigenvalue <= 0): such a block bounds no error
      ellipse, so no figure of merit exists for it. The test is on the
      eigenvalues, not on the determinant: a block with two negative
      eigenvalues also has det C_ij > 0, so a positive determinant
      alone does not establish a positive-definite block.
    """
    # 0.5 * (F + F^T) symmetrizes away numerical asymmetry before
    # inverting; np.ix_([i, j], [i, j]) selects the 2x2 block with
    # rows and columns (i, j)
    symmetric = symmetric_matrix(F, name="Fisher matrix")
    if (any(isinstance(k, bool) or not isinstance(k, (int, np.integer)) for k in (i, j))
            or i == j or not 0 <= i < len(symmetric)
            or not 0 <= j < len(symmetric)):
        raise ValueError(
            f"get_FoM indices ({i}, {j}) need two distinct parameters in "
            f"0..{len(symmetric)-1}; correct the selected pair",
        )
    C = _fisher_covariance(symmetric)
    # np.ix_ builds the row/column index mesh, so this keeps the 2x2 block
    # with rows i, j and columns i, j: the pair's marginal covariance
    C = C[np.ix_([i, j], [i, j])]
    eigenvalues = np.linalg.eigvalsh(C)
    if np.any(0 >= eigenvalues):
        raise ValueError(
            "get_FoM: the marginalized covariance block of parameters "
            f"({i}, {j}) has eigenvalues {eigenvalues}; a figure of merit "
            "needs a positive-definite block (both eigenvalues > 0). The "
            "Fisher matrix is singular or indefinite: check its "
            "derivatives, priors and parameter list",
        )
    # Log eigenvalues retain a finite FoM when the determinant itself
    # underflows below the smallest representable float.
    return float(np.exp(-0.5*np.sum(np.log(eigenvalues))))


def get_stencil_noise(
    dv,  # the data-vector function
    index=0,  # position of the parameter inside CV, 0 <= index < len(CV)
    h=0.02,  # relative step
    CV=None,  # 1D array of fiducial parameter values
    AccuracyBoost=1.0,  # forwarded to every dv evaluation
    invcov=None,  # inverse covariance (n_data, n_data) of the data vector
):
    """Measure the numerical noise of one derivative column from its stencil.

    A computed data vector is the smooth model plus a small numerical
    error (integration grids, distance grids, CAMB tolerances) that
    changes irregularly from one parameter value to the next. A finite
    difference divides that error by the step.

    The Fisher matrix F = D^T C^-1 D built from noisy columns exceeds the
    true one on its diagonal, on average, if these errors have zero mean:
    noise looks like information. This function estimates the irregular
    error along the parameter p = CV[index] from the five equally spaced
    points

        p0 + k eps,   k = -2, -1, 0, 1, 2,

    with the step convention of get_ddv (eps = h p0 for a relative
    step, eps = h when |p0| <= 1e-12), and it also returns the
    five-point derivative from the same evaluations: a caller that
    wants both pays five evaluations, not nine.

    The estimate (the Fisher note of the lssty1xdesi project,
    projects/lssty1xdesi/notes/fisher_machinery, section "Derivative
    accuracy") takes three steps. Below, m(k) is short for the data
    vector m(p0 + k eps), n(k) for its numerical error, and <...> for
    the average over that error.

      1. The fourth difference
             Delta4 m = m(-2) - 4 m(-1) + 6 m(0) - 4 m(1) + m(2)
         removes the terms through cubic order: expanding each point in
         a Taylor series, every derivative below the fourth cancels, so a
         smooth vector leaves eps^4 m''''(p0) + O(eps^6).

         Its size depends on the model's fourth derivative; a
         few-percent step alone does not make it negligible. A step-size
         comparison is needed before interpreting the fourth difference
         as numerical jitter. Noise that is independent from point to
         point, with a common size, passes with 1 + 16 + 36 + 16 + 1 = 70
         times the variance of one point.

      2. Whitening (transforming a vector so its errors become unit and
         uncorrelated; its squared length is then a chi^2) gives the
         noise of one evaluation in the data's own error bars,
             sigma = sqrt(Delta4 m^T C^-1 Delta4 m / 70),
         in sqrt(chi^2) units.

      3. The noise the stencil leaves in the derivative column,
             e = (n(-2) - 8 n(-1) + 8 n(1) - n(2))/(12 eps),
         adds on average e^T C^-1 e to F[index, index]. Its four
         independent errors add through the squared weights
         1 + 64 + 64 + 1 = 130, so
             a = <e^T C^-1 e> = (130/144) (sigma/eps)^2.

         If errors in different derivative columns are also
         uncorrelated, the average addition is diagonal. In that
         approximation each addition has the same Fisher information as
         a Gaussian prior of width a^-1/2 on p, although the data carry
         no such prior. predict_fom_noise propagates these additions to a
         figure of merit.

    What the estimate does not see: an error that varies smoothly across
    the five points, or that is odd about p0, cancels in Delta4 m but can
    still bias the derivative.

    Correlations between neighbouring errors change the factors 70 and
    130 above; correlations between columns can give off-diagonal Fisher
    additions. Small sigma means little estimated jitter under these
    assumptions, not a bound on every numerical error.

    Arguments:
      dv            = the data-vector function, called as dv(param=<1D array>,
                      AccuracyBoost=AccuracyBoost); it must return a finite 1D array
                      of length n_data (the size of invcov).
      index         = position of the parameter inside CV, 0 <= index < len(CV).
      h             = relative step (0.02 = two percent); the absolute step when
                      |p0| <= 1e-12. Finite and > 0.
      CV            = 1D array of fiducial parameter values (required; the None
                      default is a placeholder). Never modified: each evaluation
                      works on a copy.
      AccuracyBoost = forwarded to every dv evaluation.
      invcov        = inverse covariance of the data vector, a 2D (n_data, n_data)
                      array (required); it sets the units of sigma. A masked inverse
                      covariance whose masked rows and columns are zero (positive
                      semi-definite) is accepted.

    Returns:
      dict with
        "sigma" = float >= 0, the whitened noise of one evaluation, in
                  sqrt(chi^2) units;
        "eps"   = float > 0, the step in the parameter's own units:
                  h |p0| for a relative step, h for an absolute one;
        "a"     = float >= 0, (130/144) (sigma/eps)^2, the average
                  spurious addition to F[index, index], in one over the
                  parameter's unit squared (the units of F_pp);
        "ddv"   = 1D array (n_data,), the five-point derivative
                  d(data vector)/d(parameter) from the four off-center
                  evaluations, computed with get_ddv's steps, weights
                  and accumulation order, so for the same dv it equals
                  get_ddv's result bit for bit.
      The call evaluates dv five times: the four points of get_ddv,
      then the center (which the derivative does not use; only the
      fourth difference reads it).

    Raises:
      ValueError when CV or invcov is missing or malformed, when index
      is not an integer inside CV, when h is not finite and positive,
      when a dv result is not a finite 1D array of length n_data, or
      when Delta4 m^T C^-1 Delta4 m is negative (invcov is not positive
      semi-definite).
    """
    if CV is None:
        raise ValueError(
            "get_stencil_noise: CV is None; pass the 1D array of fiducial "
            "parameter values",
        )
    fiducial = np.asarray(CV, dtype=np.float64)
    if 1 != fiducial.ndim:
        raise ValueError(
            f"get_stencil_noise: CV has shape {fiducial.shape}; it must be "
            "a 1D array of fiducial parameter values",
        )
    if not np.all(np.isfinite(fiducial)):
        raise ValueError(
            f"get_stencil_noise: CV = {fiducial} has a nonfinite entry; "
            "every fiducial value must be finite",
        )
    if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)):
        raise ValueError(
            f"get_stencil_noise: index = {index!r} is not an integer; pass "
            "the position of the parameter inside CV",
        )
    if 0 > index or index >= len(fiducial):
        raise ValueError(
            f"get_stencil_noise: index = {index} is outside CV, which has "
            f"{len(fiducial)} entries; pass 0 <= index < {len(fiducial)}",
        )
    if isinstance(h, (bool, np.bool_)) or not isinstance(h, (
        int,
        float,
        np.integer,
        np.floating,
    )):
        raise ValueError(
            f"get_stencil_noise: h = {h!r} is not a number; pass the "
            "relative step as a float (0.02 = two percent)",
        )
    if not np.isfinite(h) or 0.0 >= h:
        raise ValueError(
            f"get_stencil_noise: h = {h}; the step must be finite and > 0 "
            "(0.02 = a two-percent relative step)",
        )
    if invcov is None:
        raise ValueError(
            "get_stencil_noise: invcov is None; pass the inverse covariance "
            "of the data vector, which sets the units of the noise",
        )
    inverse_covariance = np.asarray(invcov, dtype=np.float64)
    if (2 != inverse_covariance.ndim
            or inverse_covariance.shape[0] != inverse_covariance.shape[1]):
        raise ValueError(
            f"get_stencil_noise: invcov has shape {inverse_covariance.shape}; "
            "it must be a square (n_data, n_data) matrix",
        )
    if not np.all(np.isfinite(inverse_covariance)):
        raise ValueError(
            "get_stencil_noise: invcov has a nonfinite entry; pass a finite "
            "inverse covariance",
        )
    symmetric_matrix(inverse_covariance, name="get_stencil_noise invcov")
    n_data = inverse_covariance.shape[0]

    def evaluate(param):
        """Call dv at one point and check its result (shape, finiteness)."""
        vector = np.asarray(dv(param=param, AccuracyBoost=AccuracyBoost),
                            dtype=np.float64)
        if 1 != vector.ndim or vector.shape[0] != n_data:
            raise ValueError(
                f"get_stencil_noise: dv returned shape {vector.shape} at "
                f"param[{index}] = {param[index]}, but invcov is "
                f"({n_data}, {n_data}); dv must return the 1D data vector "
                "that invcov describes",
            )
        if not np.all(np.isfinite(vector)):
            raise ValueError(
                f"get_stencil_noise: dv returned a nonfinite entry at "
                f"param[{index}] = {param[index]}; the data vector must be "
                "finite at every stencil point",
            )
        return vector
    # the four off-center points of get_ddv, in its order and with its
    # arithmetic (the same steps, the same weights, the same
    # accumulation), so the derivative below equals get_ddv's bit for
    # bit: steps (2h, h, -h, -2h), derivative weights (-1, 8, -8, 1)/12.
    # The fourth difference takes the same four vectors with the weights
    # (1, -4, -4, 1); the center enters it alone, with weight 6.
    coeffs = np.array(FIVE_POINT_WEIGHTS, dtype=np.float64)
    steps  = np.array(FIVE_POINT_OFFSETS, dtype=np.float64)*h
    fourth_weights = np.array([
        1.0,
        -4.0,
        -4.0,
        1.0,
    ], dtype=np.float64)
    p0 = float(fiducial[index])
    absolute_step = np.isclose(
        p0,
        0.0,
        atol=1e-12,
    )
    derivative = None
    fourth_difference = None
    # zip walks the three arrays in step, handing one triple (step,
    # derivative weight, fourth-difference weight) per loop turn
    for (
        s,
        c,
        c4,
    ) in zip(
        steps,
        coeffs,
        fourth_weights,
    ):
        p = np.array(
            fiducial,
            dtype=np.float64,
            copy=True,
        )
        p[index] = p0 + s if absolute_step else p0 * (1.0 + s)
        vec = evaluate(param=p)
        derivative = c*vec if derivative is None else derivative + c*vec
        if fourth_difference is None:
            fourth_difference = c4*vec
        else:
            fourth_difference = fourth_difference + c4*vec
    center = evaluate(param=np.array(
        fiducial,
        dtype=np.float64,
        copy=True,
    ))
    fourth_difference = fourth_difference + 6.0*center
    derivative = derivative / (h if absolute_step else h * p0)
    # Delta4 m^T C^-1 Delta4 m: the squared whitened length of the
    # fourth difference, a chi^2. It is >= 0 for any positive
    # semi-definite invcov, so a negative value means invcov is not one
    weighted = inverse_covariance @ fourth_difference
    chi2_fourth = float(fourth_difference @ weighted)
    if 0.0 > chi2_fourth:
        raise ValueError(
            f"get_stencil_noise: Delta4 m^T invcov Delta4 m = {chi2_fourth} "
            "< 0; invcov is not positive semi-definite. Pass the inverse "
            "covariance of the data vector",
        )
    # 70 = 1 + 16 + 36 + 16 + 1, the sum of the squared fourth-difference
    # weights: independent noise of variance sigma^2 per point gives the
    # fourth difference the variance 70 sigma^2
    sigma = np.sqrt(chi2_fourth/70.0)
    # the step in the parameter's own units; the stencil above moves by
    # h p0, which is negative for a negative fiducial, so the magnitude
    # is taken
    eps = h if absolute_step else h*abs(p0)
    # 130/144 = (1 + 64 + 64 + 1)/12^2, the sum of the squared five-point
    # weights (-1, 8, -8, 1)/12: the average e^T C^-1 e of the derivative
    # noise is (130/144) (sigma/eps)^2
    spurious_prior = (130.0/144.0)*(sigma/eps)**2
    return {
        "sigma": float(sigma),
        "eps": float(eps),
        "a": float(spurious_prior),
        "ddv": derivative,
    }


def get_fom_noise_weights(
    F,  # Fisher matrix, a 2D (n, n) array, priors included
    i,  # index of the first forecast parameter
    j,  # index of the second forecast parameter
    eps=None,  # None, or the (n,) column steps ("eps" of get_stencil_noise)
):
    """Weigh every column of F by how strongly its noise reaches FoM(i, j).

    Write w = (p_i, p_j) for the pair, C_w = (F^-1)_ww for its 2x2
    marginalized covariance (the block get_FoM reads,
    FoM = det(C_w)^-1/2) and sigma_k^2 = (F^-1)_kk for the
    marginalized variance of parameter k. For every column k,

        R_k^2 = (F^-1)_{k,w} C_w^-1 (F^-1)_{w,k} / sigma_k^2,

    with (F^-1)_{w,k} the two entries of column k of F^-1 in the
    pair's rows. R_k^2 is the squared multiple correlation of p_k with
    the pair: the share of p_k's forecast variance that a linear fit to
    (p_i, p_j) explains. It is 1 for p_i and p_j themselves, 0 for a
    parameter uncorrelated with the pair, and between 0 and 1 otherwise.

    To first order, an addition a_k to F_kk changes ln FoM(i, j) by
    R_k^2 a_k sigma_k^2 / 2 (predict_fom_noise): a column's noise
    reaches the figure of merit only through the column's correlation
    with the pair.

    With a_k = (130/144) (sigma_hat_k/eps_k)^2 from get_stencil_noise
    (sigma_hat_k the measured noise of one evaluation, not to be
    confused with the forecast error sigma_k), the change from column k
    is (130/288) sigma_hat_k^2 W_k, with the dimensionless lever

        W_k = R_k^2 sigma_k^2 / eps_k^2 = R_k^2 (sigma_k/eps_k)^2.

    The lever needs F and the steps only, so it ranks sensitivity before
    any noise is measured. Start with the largest levers, but the actual
    contribution also contains sigma_hat_k^2: a column with one hundredth
    of another's lever and twenty times its jitter contributes four times
    as much.

    Keeping 99 percent of the summed levers therefore does not bound the
    omitted noise. Check omitted columns or establish a bound on their
    jitter before treating a partial sum as a convergence test.

    F is symmetrized as get_FoM symmetrizes it, 0.5 (F + F^T), and
    must be positive definite, so that the forecast covariance F^-1
    exists.

    Arguments:
      F    = Fisher matrix, a 2D (n, n) array, priors included.
      i, j = the indices of the pair, two distinct integers in [0, n).
      eps  = None, or a 1D array (n,) with the step of every column in the
             parameters' own units (the "eps" of get_stencil_noise: h |p0_k|, or h
             when |p0_k| <= 1e-12); finite and > 0.

    Returns:
      dict with
        "R2"     = 1D array (n,), R_k^2, dimensionless;
        "sigma2" = 1D array (n,), sigma_k^2 = (F^-1)_kk, in the unit of
                   p_k squared;
        "lever"  = 1D array (n,), W_k, dimensionless, or None when eps
                   is None.

    Raises:
      ValueError when F is not a finite square matrix, when F is not
      positive definite, when i or j is not an integer in [0, n) or
      i == j, or when eps has the wrong shape or an entry that is not
      finite and positive.
    """
    fisher = np.asarray(F, dtype=np.float64)
    if 2 != fisher.ndim or fisher.shape[0] != fisher.shape[1]:
        raise ValueError(
            f"get_fom_noise_weights: F has shape {fisher.shape}; it must be "
            "a square (n, n) Fisher matrix",
        )
    if not np.all(np.isfinite(fisher)):
        raise ValueError(
            "get_fom_noise_weights: F has a nonfinite entry; check its "
            "derivatives and priors",
        )
    n_params = fisher.shape[0]
    for name, value in (("i", i), ("j", j)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError(
                f"get_fom_noise_weights: {name} = {value!r} is not an "
                "integer; pass a parameter index",
            )
        if 0 > value or value >= n_params:
            raise ValueError(
                f"get_fom_noise_weights: {name} = {value} is outside F, "
                f"which has {n_params} parameters; pass 0 <= {name} < "
                f"{n_params}",
            )
    if i == j:
        raise ValueError(
            f"get_fom_noise_weights: i = j = {i}; a figure of merit needs "
            "two different parameters",
        )
    steps = None
    if eps is not None:
        steps = np.asarray(eps, dtype=np.float64)
        if steps.shape != (n_params,):
            raise ValueError(
                f"get_fom_noise_weights: eps has shape {steps.shape}, but F "
                f"has {n_params} parameters; pass one step per column",
            )
        if not np.all(np.isfinite(steps)) or np.any(0.0 >= steps):
            raise ValueError(
                f"get_fom_noise_weights: eps = {steps}; every step must be "
                "finite and > 0 (the 'eps' of get_stencil_noise)",
            )
    covariance = _fisher_covariance(fisher)
    # np.diag of a 2D array returns a read-only view of its diagonal;
    # the copy is an independent array
    sigma2 = np.diag(covariance).copy()
    pair = [i, j]
    # np.ix_(pair, pair) keeps rows i, j and columns i, j: the pair's
    # 2x2 marginal covariance block
    pair_covariance = covariance[np.ix_(pair, pair)]
    pair_information = _fisher_covariance(pair_covariance)
    # cross[:, k] = (F^-1)_{w,k}, the pair's rows of column k of F^-1:
    # shape (2, n). The product with pair_information is (2, n) as well,
    # and the sum over axis 0 of the elementwise product gives, column
    # by column, the quadratic form (F^-1)_{k,w} C_w^-1 (F^-1)_{w,k}
    cross = covariance[pair, :]
    quadratic = np.sum(cross * (pair_information @ cross), axis=0)
    R2 = quadratic / sigma2
    lever = None
    if steps is not None:
        lever = R2 * sigma2 / steps**2
    return {
        "R2": R2,
        "sigma2": sigma2,
        "lever": lever,
    }


def predict_fom_noise(
    F,  # Fisher matrix, a 2D (n, n) array, priors included
    i,  # index of the first forecast parameter
    j,  # index of the second forecast parameter
    a,  # 1D (n,) array of diagonal additions to F
):
    """Predict the change of FoM(i, j) from diagonal additions a to F.

    The noise of derivative column k adds, on average, a_k to F_kk and
    nothing elsewhere (get_stencil_noise), so the average noisy Fisher
    matrix is F + diag(a). Two predictions follow of what that does to
    the figure of merit of get_FoM, FoM = det(C_w)^-1/2 with
    C_w = (F^-1)_ww the pair's marginalized covariance.

      - First order:
            dlnFoM = 1/2 sum_k R_k^2 a_k sigma_k^2,
        with R_k^2 and sigma_k^2 from get_fom_noise_weights. It follows
        from delta(F^-1) = -F^-1 diag(a) F^-1 and
        delta ln det C_w = tr(C_w^-1 delta C_w).

        Each term a_k sigma_k^2 is the squared ratio of the marginalized
        error sigma_k to the spurious prior width a_k^-1/2 (how
        informative the fake prior is against what the data leave after
        marginalization), and R_k^2 passes it to the pair.

      - Exact:
            ratio = FoM(F + diag(a)) / FoM(F),
        the same diagonal addition without the expansion. Once the terms
        are of order one the first order overshoots and only the ratio
        holds.

        To compare an accuracy setting with a reference setting, divide
        the setting's ratio by the reference's own ratio: the reference
        is not noise free.

    Both keep only the average addition. The zero-mean parts of the noise
    (with d_k the noise-free column k and e_k its noise: the cross terms
    2 d_k^T C^-1 e_k and the off-diagonal gains e_k^T C^-1 e_l) move one
    computed forecast by a random amount that is not predicted here. The
    estimate is a convergence diagnostic, not a correction.

    Within the diagonal-addition approximation, sum_k R_k^2 a_k sigma_k^2
    (= 2 dlnFoM) below 1e-2 predicts a logarithmic FoM shift below 0.005.
    This is not a half-percent bound on one computed forecast.

    Unmeasured columns, correlated errors and errors that vary smoothly
    with the parameters remain outside that statement. FoM evaluated at
    the average Fisher matrix also need not equal the average FoM of
    noisy matrices.

    Arguments:
      F    = Fisher matrix, a 2D (n, n) array, priors included. One matrix at normal
             accuracy can supply weights for several settings; this assumes its
             marginalized covariance is already a useful local reference. Strongly
             changing degeneracies require a further matrix comparison, not reuse of
             inaccurate weights.
      i, j = the indices of the pair (as in get_FoM).
      a    = 1D array (n,) of the diagonal additions, in one over the unit of p_k
             squared (the "a" of get_stencil_noise for each measured column), with
             zeros for the columns whose noise was not measured; finite and >= 0.
             These zeros omit unknown contributions rather than establishing that
             they vanish.

    Returns:
      dict with
        "dlnFoM" = float, the first-order change of ln FoM(i, j);
        "terms"  = 1D array (n,), R_k^2 a_k sigma_k^2 per column,
                   dimensionless (dlnFoM = sum(terms)/2);
        "ratio"  = float, FoM(F + diag(a)) / FoM(F);
        "R2", "sigma2" = the arrays of get_fom_noise_weights.

    Raises:
      ValueError from get_fom_noise_weights (a malformed F, i or j),
      when a has the wrong shape or an entry that is negative or not
      finite, and from get_FoM.
    """
    # get_fom_noise_weights validates F, i and j before computing
    weights = get_fom_noise_weights(
        F=F,
        i=i,
        j=j,
    )
    n_params = len(weights["R2"])
    additions = np.asarray(a, dtype=np.float64)
    if additions.shape != (n_params,):
        raise ValueError(
            f"predict_fom_noise: a has shape {additions.shape}, but F has "
            f"{n_params} parameters; pass one addition per column, 0 for "
            "the columns whose noise was not measured",
        )
    if not np.all(np.isfinite(additions)):
        raise ValueError(
            f"predict_fom_noise: a = {additions} has a nonfinite entry; "
            "every addition must be finite",
        )
    if np.any(0.0 > additions):
        raise ValueError(
            f"predict_fom_noise: a = {additions} has a negative entry; an "
            "average noise addition e^T C^-1 e is >= 0",
        )
    terms = weights["R2"] * additions * weights["sigma2"]
    dlnFoM = 0.5 * float(np.sum(terms))
    fisher = np.asarray(F, dtype=np.float64)
    # get_FoM symmetrizes each matrix itself; np.diag of a 1D array
    # builds the diagonal matrix diag(a)
    fom = get_FoM(
        i,
        j,
        fisher,
    )
    fom_noisy = get_FoM(
        i,
        j,
        fisher + np.diag(additions),
    )
    return {
        "dlnFoM": dlnFoM,
        "terms": terms,
        "ratio": fom_noisy / fom,
        "R2": weights["R2"],
        "sigma2": weights["sigma2"],
    }


def _draws_inside_boxes(
    rng,  # NumPy random generator
    fisher,  # full information matrix, before marginalizing
    indices,  # full coordinates retained for the plot
    mean,  # fiducial values in the retained coordinates
    boxes,  # retained column -> (lower, upper)
    wanted=10000,  # minimum number of independent samples
):
    """Draw independent Fisher Gaussian samples inside every selected box.

    A positive diagonal precision centered on each box midpoint guides draws
    toward thin intersections. Rejection with the exact density ratio removes
    the guide, so every retained draw has the original truncated distribution.
    """
    covariance = _fisher_covariance(fisher)[np.ix_(indices, indices)]
    first = rng.multivariate_normal(mean, covariance, size=40000)
    inside = np.ones(len(first), dtype=bool)
    for column, (low, high) in boxes.items():
        inside &= (low <= first[:, column]) & (first[:, column] <= high)
    if wanted <= np.count_nonzero(inside):
        return first[inside]

    tilted = []
    for column, (low, high) in boxes.items():
        sigma = np.sqrt(covariance[column, column])
        if (sigma > 0.5 * (high - low)
                or mean[column] - 2.0 * sigma < low
                or mean[column] + 2.0 * sigma > high):
            tilted.append(column)
    if not tilted:
        tilted = list(boxes)
    widths = np.array([boxes[j][1] - boxes[j][0] for j in tilted])
    midpoints = np.array([0.5 * sum(boxes[j]) for j in tilted])
    offsets = mean[tilted] - midpoints
    block = covariance[np.ix_(tilted, tilted)]
    # The zero tilt has log gain zero. For a nonzero tilt, the
    # determinant and mean shift give the change in normalization.
    # The last factor in the rejection bound is exp(k * alpha^2 / 8)
    # because a draw is at most half a box width from each midpoint.
    best_gain = 0.0
    best_alpha = 0.0
    for alpha in (1.0, np.sqrt(2.0), 2.0):
        extra = alpha**2 / widths**2
        roots = np.sqrt(extra)
        normalized = np.eye(len(tilted)) + roots[:, None] * block * roots[None, :]
        sign, log_det = np.linalg.slogdet(normalized)
        if sign <= 0:
            raise ValueError("plot_Fisher tilt covariance is not positive definite")
        shifted = np.linalg.solve(block + np.diag(1.0 / extra), offsets)
        gain = (-0.125 * alpha**2 * len(tilted) + 0.5 * log_det
                + 0.5 * offsets @ shifted)
        if gain > best_gain:
            best_gain = gain
            best_alpha = alpha
    extra = best_alpha**2 / widths**2
    # Add the guide in the full space, then marginalize. Solving for
    # the displacement avoids subtracting two large, nearly equal means.
    proposal = np.array(fisher, dtype=float, copy=True)
    right = np.zeros(len(fisher))
    for item, column in enumerate(tilted):
        full_index = indices[column]
        proposal[full_index, full_index] += extra[item]
        right[full_index] = extra[item] * (midpoints[item] - mean[column])
    proposal_mean = mean + _scaled_fisher_solve(proposal, right)[indices]
    proposal_covariance = _fisher_covariance(proposal)[np.ix_(indices, indices)]
    factor = np.linalg.cholesky(proposal_covariance)
    max_log = 0.125 * np.sum(extra * widths**2)
    kept = []
    count = 0
    for _ in range(2000):
        draws = proposal_mean + rng.normal(size=(40000, len(indices))) @ factor.T
        inside = np.ones(len(draws), dtype=bool)
        for column, (low, high) in boxes.items():
            inside &= (low <= draws[:, column]) & (draws[:, column] <= high)
        draws = draws[inside]
        if not len(draws):
            continue
        distances = draws[:, tilted] - midpoints
        log_weights = 0.5 * np.sum(extra * distances**2, axis=1) - max_log
        accepted = draws[rng.random(len(draws)) <= np.exp(log_weights)]
        kept.append(accepted)
        count += len(accepted)
        if wanted <= count:
            return np.concatenate(kept)[:wanted]
    raise ValueError(
        f"plot_Fisher accepted only {count} of {wanted} required draws. "
        "Check the fiducial point and its prior bounds."
    )


def plot_Fisher(
    F,  # Fisher matrix, or a list of them
    mu,  # fiducial vector (the Gaussian mean), full length
    F2=None,  # second Fisher matrix (or list), drawn after F; or None
    root=None,  # getdist chain root to overlay, or None
    select=None,  # parameter indices to show; None = all
    labels=None,  # LaTeX labels; None uses the names
    names=None,  # getdist names; None uses p0, p1, ...
    filled=True,  # True fills the 2D contours
    flat_priors=None,  # {position in select: (min, max)}; None = no truncation
    chain_names=None,  # legend labels, one per drawn set, or None
    rng=None,  # numpy random Generator for the sample clouds
):
    """Draw a getdist triangle plot of Fisher contours, optionally vs MCMC.

    Each Fisher matrix is turned into a cloud of samples from the
    Gaussian it defines (mean mu, covariance F^-1), truncated to the
    flat-prior boxes, and handed to getdist, which draws the familiar
    triangle of 1D and 2D marginals. An MCMC chain loaded from root
    joins the same figure, so forecast and chain overlay directly.

    The truncation clips the drawn samples in the selected coordinates
    only, after the covariance sub-block has already marginalized the
    dropped parameters. A flat prior on a parameter that was
    marginalized out cannot be imposed afterwards by cutting the shown
    coordinates, and the clipped cloud illustrates a truncated Gaussian,
    not a recomputed posterior.

    The wall plotters below (plot_Fisher_amplitude_cut,
    plot_Fisher_prior_walls) make the complementary choice: untruncated
    Gaussian contours next to shaded walls.

    Arguments:
      F           = one full-size Fisher matrix or a list of them (one contour set
                    each); each is inverted before select cuts its covariance down.
      mu          = 1D array of fiducial parameter values (the Gaussian mean), full
                    length; select cuts it down.
      F2          = a second matrix or list, sampled as F and drawn after it with
                    the next styles of the cycle.
      root        = getdist chain root to load and overlay, or None.

      select      = list of parameter indices to show, or None for all.
      labels      = full-length list of LaTeX parameter labels; None uses
                    the names.
      names       = full-length list of parameter names (getdist ids);
                    None uses p0, p1, ...
      flat_priors = {position in select: (min, max)} truncation boxes, or None for
                    no truncation. The keys count the selected parameters (the
                    columns of the sample array), not the full parameter list: they
                    agree with full indices only when select[j] == j for every key
                    j, as with select None.

      filled      = True fills the 2D contours.
      chain_names = legend labels, one per drawn set, or None.

      rng         = numpy random Generator for the sample clouds; None creates a
                    fresh seeded one (reproducible, but then repeated calls reuse
                    identical sample noise).

    Returns:
      the getdist subplot plotter holding the figure. The figure is
      drawn on getdist's matplotlib figure; nothing calls plt.show()
      and nothing is saved.
    """
    from getdist import plots
    from getdist.mcsamples import MCSamples, loadMCSamples
    if rng is None:
        rng = np.random.default_rng(0)
    if flat_priors is None:
        flat_priors = {}
    if select is None:
        select = list(range(len(mu)))
    idx = list(select)
    full_size = len(mu)
    if names is None:
        names = [f"p{k}" for k in range(len(mu))]
    if labels is None:
        labels = list(names)
    if (len(names) != len(mu) or len(labels) != len(mu)
            or not idx or any(
                isinstance(k, (bool, np.bool_))
                or not isinstance(k, (int, np.integer))
                or not 0 <= k < len(mu) for k in idx
            ) or len(set(idx)) != len(idx)):
        raise ValueError(
            "plot_Fisher names, labels or select do not match mu; provide "
            "one name and label per fiducial parameter and valid indices",
        )
    for position, bounds in flat_priors.items():
        if (isinstance(position, (bool, np.bool_)) or not isinstance(position, (int, np.integer))
                or not 0 <= position < len(idx)
                or len(bounds) != 2
                or not np.all(np.isfinite(bounds))
                or bounds[0] >= bounds[1]):
            raise ValueError(
                f"plot_Fisher prior at {position!r} has bounds {bounds!r}; "
                "expected a selected index and finite increasing bounds: "
                "correct flat_priors",
            )
    # cut the mean and the label lists down to the selected
    # parameters; the comprehensions keep the order of idx
    mu = np.asarray(mu, float)[idx]
    names  = [names[k]  for k in idx]
    labels = [labels[k] for k in idx]
    # accept one matrix or a list of them: a bare matrix is wrapped
    # into a one-element list so the loop below covers both cases
    F = F if isinstance(F, (list, tuple)) else [F]
    if not F:
        raise ValueError("plot_Fisher needs at least one Fisher matrix in F.")
    if F2 is not None:
        second = F2 if isinstance(F2, (list, tuple)) else [F2]
        F = list(F) + list(second)
    ranges = {names[j]: [lo, hi] for j, (lo, hi) in flat_priors.items()}
    samples = []
    for Fi in F:
        Fi = symmetric_matrix(Fi, name="plot_Fisher Fisher matrix")
        if Fi.shape[0] != full_size:
            raise ValueError("plot_Fisher Fisher dimension must match full mu")
        y = _draws_inside_boxes(
            rng=rng,
            fisher=Fi,
            indices=idx,
            mean=mu,
            boxes=flat_priors,
        )
        samples.append(MCSamples(
            samples=y,
            names=names,
            ranges=ranges,
            labels=labels,
        ))
    # ignore_rows 0.0 removes no burn-in: the chain at root is used as
    # stored
    if root:
        samples.append(loadMCSamples(root,settings={'ignore_rows': u'0.0'}))

    g = plots.get_subplot_plotter(width_inch=10.5)
    g.settings.axis_tick_x_rotation=65
    g.settings.lw_contour=1.0
    g.settings.legend_rect_border = False
    g.settings.figure_legend_frame = False
    g.settings.axes_fontsize = 16.0
    g.settings.legend_fontsize = 16.5
    g.settings.alpha_filled_add = 0.85
    g.settings.lab_fontsize=15.5
    g.legend_labels=False
    # itertools.cycle repeats each style list forever: every drawn
    # set pulls the next color/dash/width, wrapping at the end
    cc  = itertools.cycle(
        [
            "cornflowerblue",
            "darkorange",
            "mediumpurple",
            "dimgray",
            "darkcyan",
            "black",
        ],
    )
    lsc = itertools.cycle([
        "solid",
        "dashed",
        "dotted",
        "dashdot",
    ])
    lwc = itertools.cycle([1.2, 1.5])

    line_args = []
    contour_cols = []
    contour_ls = []
    contour_lws = []

    for _ in samples:
        c  = next(cc)
        ls = next(lsc)
        lw = next(lwc)
        line_args.append({
            'lw': lw,
            'ls': ls,
            'color': c,
        })
        contour_cols.append(c)
        contour_ls.append(ls)
        contour_lws.append(lw)

    g.triangle_plot(
        samples,
        params=names,
        filled=filled,
        line_args=line_args,
        contour_colors=contour_cols,
        contour_ls=contour_ls,
        contour_lws=contour_lws,
        legend_labels=chain_names,
    )
    return g


def _gaussian_contour(
    center,  # 1D array of the two means
    cov2,  # 2x2 covariance matrix (= L L^T, Cholesky factor L)
    delta_chi2,  # the contour level (2.30 for 68.3%, 6.18 for 95.4%)
    n_points=240,  # points along the contour
):
    """Return the (x, y) points of one contour of a 2D Gaussian.

    The contour of the Gaussian with mean `center` and covariance `cov2`
    where (p - center)^T cov2^-1 (p - center) = delta_chi2. With
    cov2 = L L^T (Cholesky), a point at angle t is
    center + sqrt(delta_chi2) L (cos t, sin t).

    Arguments:
      center     = 1D array of the two means.
      cov2       = 2x2 covariance matrix.
      delta_chi2 = the contour level (2.30 for 68.3%, 6.18 for 95.4%).
      n_points   = points along the contour.

    Returns:
      (x, y), two 1D arrays of length n_points.
    """
    chol = np.linalg.cholesky(cov2)
    angle = np.linspace(
        0.0,
        2.0*np.pi,
        n_points,
    )
    circle = np.sqrt(delta_chi2)*np.vstack([np.cos(angle), np.sin(angle)])
    contour = chol @ circle
    return center[0] + contour[0], center[1] + contour[1]


def _forecast_styles():
    """Use the same curve colors and widths for both prior comparisons."""
    # Okabe-Ito (colorblind safe, never red with green), each forecast
    # also told apart by its line width
    colors = [
        "#0072B2",
        "#E69F00",
        "#CC79A7",
        "#56B4E9",
        "#D55E00",
    ]
    widths = [
        2.4,
        1.8,
        1.3,
        0.9,
        0.7,
    ]
    return colors, widths


def _check_bounds(
    name,  # parameter to display
    bounds,  # axis limits or prior endpoints
):
    """Check one prior box or displayed parameter interval."""
    values = np.asarray(bounds, dtype=float)
    if values.shape != (2,) or not np.all(np.isfinite(values)) or values[0] >= values[1]:
        raise ValueError(f"{name!r} needs two finite increasing bounds.")


def _forecast_panels(
    F,  # one or more Fisher matrices
    names,  # parameter order in each matrix
    fiducial,  # centers keyed by parameter
    shown,  # display order
    ranges,  # limits of each axis
    chain_names,  # optional label per forecast
):
    """Match each forecast by parameter name before opening the figure."""
    matrices = list(F) if isinstance(F, (list, tuple)) else [F]
    if not matrices or 0 == len(shown) or len(shown) != len(set(shown)):
        raise ValueError("Supply Fisher matrices and distinct parameters to display.")
    if 0 < len(names) and isinstance(names[0], (list, tuple)):
        name_lists = [list(n) for n in names]
    else:
        name_lists = [list(names) for _ in matrices]
    if len(name_lists) != len(matrices):
        raise ValueError("Pass one parameter list for all matrices or one per matrix.")
    if chain_names is None:
        chain_names = [f"Fisher {k + 1}" for k in range(len(matrices))]
    if len(chain_names) != len(matrices):
        raise ValueError("chain_names must have one label per Fisher matrix.")
    for name in shown:
        if name not in fiducial or name not in ranges or not np.isfinite(fiducial[name]):
            raise ValueError(f"{name!r} needs a finite fiducial value and axis range.")
        _check_bounds(name, ranges[name])

    # Select rows only after inversion so omitted parameters are marginalized.
    covariances = []
    for matrix, parameters in zip(matrices, name_lists):
        if len(parameters) != len(matrix) or len(set(parameters)) != len(parameters):
            raise ValueError("Supply one distinct name per Fisher row.")
        rows = [parameters.index(name) for name in shown]
        covariance = _fisher_covariance(matrix)
        covariances.append(covariance[np.ix_(rows, rows)])
    return covariances, np.array([fiducial[name] for name in shown]), chain_names


def plot_Fisher_amplitude_cut(
    F,  # one Fisher matrix or a list of them (one contour set each)
    names,  # the parameter names of the rows of F: one list for every matrix
    fiducial,  # {name: value} of the amplitude and the biases
    amplitude,  # the name of the amplitude parameter (As_1e9)
    biases,  # the names of the linear-bias parameters to show
    boxes,  # parameter bounds used for the amplitude cut
    labels=None,  # {name: LaTeX label without $}, or None to show the names
    cut=8.0,  # the largest allowed amplitude ratio A_i
    chain_names=None,  # legend labels, one per matrix, or None
    figsize=None,  # (width, height) in inches, or None for 1.9-inch panels
    show=None,  # 1 draws the figure; None returns (fig, axes)
):
    """Draw the amplitude-bias prior box, an amplitude cut and Fisher contours.

    The linear galaxy power of lens bin i scales as A_s b_i^2, with A_s
    the primordial amplitude and b_i the linear bias of the bin. The full
    prediction adds nonlinear, RSD (redshift-space distortion) and
    magnification terms that do not follow this scaling; the ratio below
    uses the linear scaling as a proxy.

    A prior box that lets A_s and b_i range freely reaches amplitude
    ratios A_i = (A_s/A_s,fid)(b_i/b_i,fid)^2 far above 1, where a fixed
    relative numerical error of the data vector costs a large delta chi2
    against the fiducial covariance. A cut A_i <= cut removes that corner
    of the box.

    This triangle is an overlap diagnostic for such a cut: it shades the
    excluded region gray and draws each Fisher forecast's 1 and 2 sigma
    contours about the fiducial (68.3% and 95.4% of a two-dimensional
    Gaussian, delta chi2 = 2.30 and 6.18).

    The contours come from the local Gaussian approximation the Fisher
    matrix defines (module docstring). A cut far outside the 2 sigma
    contours overlaps little of each forecast Gaussian, which within that
    approximation marks the removed corner as prior volume the data
    already disfavor.

    The Gaussian keeps nonzero probability beyond any contour, and the
    figure says nothing about the true likelihood far from the fiducial,
    where the local approximation itself degrades.

    The panels form a lower triangle over [amplitude] + biases:
      - an amplitude - b_i panel shades bin i's own cut;
      - a b_i - b_j panel shades the region either bin excludes at the
        fiducial amplitude;
      - a diagonal panel shades the part of the box excluded with the
        other parameters at the fiducial, and draws each forecast's
        marginal Gaussian (peak 1).

    Each Fisher matrix is inverted once; the contours of a pair use the
    2x2 block of that covariance, which marginalizes every other
    parameter of the matrix (cosmology and nuisances alike). The Fisher
    contours ignore the flat priors; the axes show the boxes.

    Arguments:
      F           = one Fisher matrix or a list of them (one contour set each).
      names       = the parameter names of the rows of F: one list for every matrix,
                    or a list of lists, one per matrix.
      fiducial    = {name: value} of the amplitude and the biases (the contour
                    centers).

      amplitude   = the name of the amplitude parameter (As_1e9).
      biases      = the names of the linear-bias parameters to show.
      boxes       = {name: (min, max)} flat-prior boxes of the amplitude and the
                    biases; they set the axis ranges.
      cut         = the largest allowed amplitude ratio A_i.

      labels      = {name: LaTeX label without $}, or None to show the names.
      chain_names = legend labels, one per matrix, or None.

      figsize     = (width, height) in inches, or None for 1.9-inch panels.
      show        = 1 draws the figure; None returns (fig, axes).

    Returns:
      None when show is 1; (fig, axes) when show is None, axes the
      (n, n) array of panels, n = 1 + len(biases).

    Raises:
      ValueError when F and names differ in number, when a shown
      parameter is missing from a matrix's names, from fiducial or from
      boxes, or when cut is not positive.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    shown = [amplitude] + list(biases)
    if not np.isfinite(cut) or not 0 < cut:
        raise ValueError(f"cut = {cut}: the amplitude cut must be positive")
    if labels is None:
        labels = {}
    covariances, center, chain_names = _forecast_panels(
        F=F,
        names=names,
        fiducial=fiducial,
        shown=shown,
        ranges=boxes,
        chain_names=chain_names,
    )
    if np.any(0 == center):
        raise ValueError("Shown fiducial amplitudes and biases must be nonzero.")

    def ratio(
        amplitude_value,  # sampled primordial amplitude
        bias_name,  # name of the lens-bias parameter
        bias_value,  # sampled value of the lens bias
    ):
        """A_i = (A_s/A_s,fid)(b_i/b_i,fid)^2 (arrays welcome)."""
        return ((amplitude_value/fiducial[amplitude])
                *(bias_value/fiducial[bias_name])**2)

    def axis_label(name):
        """Return the TeX axis label of a parameter, or the bare name."""
        if name in labels:
            return f"${labels[name]}$"
        return name
    colors, widths = _forecast_styles()
    gray = ListedColormap(["white", "0.80"])
    n = len(shown)
    if figsize is None:
        figsize = (1.9*n + 0.6, 1.9*n)
    fig, axes = plt.subplots(
        nrows=n,
        ncols=n,
        figsize=figsize,
        squeeze=False,
        gridspec_kw={"wspace": 0.06, "hspace": 0.06},
    )
    for row in range(n):
        for col in range(n):
            ax = axes[row][col]
            if col > row:
                ax.axis("off")
                continue
            x_name = shown[col]
            y_name = shown[row]
            x_grid = np.linspace(
                boxes[x_name][0],
                boxes[x_name][1],
                300,
            )
            if col == row:
                # the box, with the part excluded at the fiducial of the
                # others shaded, and each forecast's marginal Gaussian
                if x_name == amplitude:
                    excluded = np.zeros(x_grid.shape, dtype=bool)
                    for bias_name in biases:
                        excluded |= ratio(
                            x_grid,
                            bias_name,
                            fiducial[bias_name],
                        ) > cut
                else:
                    excluded = ratio(
                        fiducial[amplitude],
                        x_name,
                        x_grid,
                    ) > cut
                ax.fill_between(
                    x_grid,
                    0.0,
                    1.1,
                    where=excluded,
                    color="0.80",
                    step="mid",
                )
                for k in range(len(covariances)):
                    sigma = np.sqrt(covariances[k][col, col])
                    gauss = np.exp(-0.5*((x_grid - center[col])/sigma)**2)
                    ax.plot(
                        x_grid,
                        gauss,
                        color=colors[k % len(colors)],
                        lw=widths[k % len(widths)],
                    )
                ax.set_ylim(0.0, 1.1)
                ax.set_yticks([])
            else:
                y_grid = np.linspace(
                    boxes[y_name][0],
                    boxes[y_name][1],
                    300,
                )
                x_mesh, y_mesh = np.meshgrid(x_grid, y_grid)
                if x_name == amplitude:
                    excluded = ratio(
                        x_mesh,
                        y_name,
                        y_mesh,
                    ) > cut
                else:
                    excluded = ((ratio(
                        fiducial[amplitude],
                        x_name,
                        x_mesh,
                    )
                                 > cut)
                                | (ratio(
                                    fiducial[amplitude],
                                    y_name,
                                    y_mesh,
                                )
                                   > cut))
                ax.pcolormesh(
                    x_mesh,
                    y_mesh,
                    excluded.astype(float),
                    cmap=gray,
                    vmin=0.0,
                    vmax=1.0,
                    shading="auto",
                )
                if np.any(excluded) and not np.all(excluded):
                    ax.contour(
                        x_mesh,
                        y_mesh,
                        excluded.astype(float),
                        levels=[0.5],
                        colors="k",
                        linewidths=0.7,
                    )
                pair = [col, row]
                for k in range(len(covariances)):
                    # the pair's 2x2 block: rows and columns col, row
                    cov2 = covariances[k][np.ix_(pair, pair)]
                    for level, style in ((2.30, "-"), (6.18, "--")):
                        x_line, y_line = _gaussian_contour(
                            center[pair],
                            cov2,
                            level,
                        )
                        ax.plot(
                            x_line,
                            y_line,
                            color=colors[k % len(colors)],
                            linestyle=style,
                            lw=widths[k % len(widths)],
                        )
                ax.plot(
                    center[col],
                    center[row],
                    marker="*",
                    color="k",
                    ms=9,
                    mec="white",
                    mew=0.5,
                )
                ax.set_ylim(boxes[y_name])
            ax.set_xlim(boxes[x_name])
            ax.tick_params(labelsize=8)
            # axis labels on the outer edges of the triangle only
            if row == n - 1:
                ax.set_xlabel(axis_label(x_name), fontsize=13)
            else:
                ax.tick_params(labelbottom=False)
            if 0 == col and 0 < row:
                ax.set_ylabel(axis_label(y_name), fontsize=13)
            elif 0 < col and col != row:
                ax.tick_params(labelleft=False)

    handles = []
    for k in range(len(covariances)):
        handles.append(
            Line2D(
                [],
                [],
                color=colors[k % len(colors)],
                lw=widths[k % len(widths)],
                label=chain_names[k],
            ),
        )
    handles.append(
        Line2D(
            [],
            [],
            color="0.3",
            lw=1.3,
            linestyle="-",
            label=r"$1\sigma$ (68.3%)",
        ),
    )
    handles.append(
        Line2D(
            [],
            [],
            color="0.3",
            lw=1.3,
            linestyle="--",
            label=r"$2\sigma$ (95.4%)",
        ),
    )
    handles.append(
        Patch(
            facecolor="0.80",
            edgecolor="k",
            lw=0.7,
            label=(r"excluded: $A_\mathrm{s} b_i^2/"
                   r"(A_\mathrm{s} b_i^2)_\mathrm{fid} > "
                   f"{cut:g}$"),
        ),
    )
    handles.append(
        Line2D(
            [],
            [],
            linestyle="",
            marker="*",
            color="k",
            ms=9,
            label="fiducial",
        ),
    )
    # the empty upper-right triangle holds the legend
    fig.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.93, 0.93),
        frameon=False,
        fontsize=11,
    )
    if isinstance(show, (int, np.integer)) and not isinstance(show, bool) and 1 == show:
        plt.show()
        return None
    return fig, axes


def plot_Fisher_prior_walls(
    F,  # one Fisher matrix or a list of them (one contour set each)
    names,  # the parameter names of the rows of F: one list for every matrix
    fiducial,  # {name: value} of the shown parameters (the contour centers)
    params,  # the names of the parameters to show
    ranges,  # {name: (min, max)} axis ranges of the shown parameters
    boxes=None,  # {name: (min, max)} flat-prior boxes of shown parameters, or None
    walls=None,  # list of linear walls
    labels=None,  # {name: LaTeX label without $}, or None to show the names
    chain_names=None,  # legend labels, one per matrix, or None
    figsize=None,  # (width, height) in inches, or None for 2.3-inch panels
    show=None,  # 1 draws the figure; None returns (fig, axes)
):
    """Draw Fisher contours against the walls of a prior.

    A flat prior is a set of walls: the box of each parameter and, for
    combinations, linear walls such as lo <= w0 + wa <= hi. A wall can
    only move an inference if the data allow points near it.

    This triangle is an overlap diagnostic: it shades the region the
    walls exclude and draws each Fisher forecast's 1 and 2 sigma contours
    about the fiducial (68.3% and 95.4% of a two-dimensional Gaussian,
    delta chi2 = 2.30 and 6.18), every other parameter of the matrix
    marginalized.

    The contours come from the local Gaussian approximation the Fisher
    matrix defines (module docstring): a wall far outside the 2 sigma
    contours overlaps little of each forecast Gaussian, and within that
    approximation it removes only prior volume the data disfavor. The
    Gaussian keeps nonzero probability beyond any contour, and the figure
    says nothing about the true likelihood far from the fiducial.

    The panels form a lower triangle over params: a two-parameter panel
    shades the points outside either parameter's box or outside a wall
    that involves only those two parameters; a diagonal panel shades the
    part of the axis outside the box and draws each forecast's marginal
    Gaussian (peak 1).

    Arguments:
      F           = one Fisher matrix or a list of them (one contour set each).
      names       = the parameter names of the rows of F: one list for every matrix,
                    or a list of lists, one per matrix.
      fiducial    = {name: value} of the shown parameters (the contour centers).

      params      = the names of the parameters to show.
      ranges      = {name: (min, max)} axis ranges of the shown parameters; wider
                    than the boxes, so the walls show.
      boxes       = {name: (min, max)} flat-prior boxes of shown parameters, or
                    None; a parameter without a box has no wall of its own.
      walls       = list of linear walls ({name: coefficient}, lo, hi): the prior
                    keeps lo <= sum coefficient*value <= hi (None for an open side);
                    a wall shades only panels whose two parameters are exactly its
                    names.

      labels      = {name: LaTeX label without $}, or None to show the names.
      chain_names = legend labels, one per matrix, or None.

      figsize     = (width, height) in inches, or None for 2.3-inch panels.
      show        = 1 draws the figure; None returns (fig, axes).

    Returns:
      None when show is 1; (fig, axes) when show is None, axes the
      (n, n) array of panels, n = len(params).

    Raises:
      ValueError when F and names differ in number, when a shown
      parameter is missing from a matrix's names, from fiducial or from
      ranges, or when a wall names a parameter that is not shown.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    if boxes is None:
        boxes = {}
    if walls is None:
        walls = []
    if labels is None:
        labels = {}
    covariances, center, chain_names = _forecast_panels(
        F=F,
        names=names,
        fiducial=fiducial,
        shown=params,
        ranges=ranges,
        chain_names=chain_names,
    )
    for name in params:
        if name in boxes:
            _check_bounds(name, boxes[name])
    for (
        coefficients,
        low,
        high,
    ) in walls:
        if low is not None and not np.isfinite(low):
            raise ValueError("Wall lower bound must be finite or None.")
        if high is not None and not np.isfinite(high):
            raise ValueError("Wall upper bound must be finite or None.")
        if low is not None and high is not None and low > high:
            raise ValueError("Wall lower bound must not exceed upper bound.")
        for name in coefficients:
            if name not in params:
                raise ValueError(
                    f"the wall on {sorted(coefficients)} names {name!r}, "
                    f"which is not shown (params {params})",
                )

    def outside_box(
        name,  # name of the bounded parameter
        values,  # sampled coordinates of that parameter
    ):
        """True where a value of `name` falls outside its box."""
        if name not in boxes:
            return np.zeros(np.shape(values), dtype=bool)
        low, high = boxes[name]
        return (values < low) | (values > high)

    def axis_label(name):
        """Return the TeX axis label of a parameter, or the bare name."""
        if name in labels:
            return f"${labels[name]}$"
        return name
    colors, widths = _forecast_styles()
    gray = ListedColormap(["white", "0.80"])
    n = len(params)
    if figsize is None:
        figsize = (2.3*n + 0.8, 2.3*n)
    fig, axes = plt.subplots(
        nrows=n,
        ncols=n,
        figsize=figsize,
        squeeze=False,
        gridspec_kw={"wspace": 0.06, "hspace": 0.06},
    )
    for row in range(n):
        for col in range(n):
            ax = axes[row][col]
            if col > row:
                ax.axis("off")
                continue
            x_name = params[col]
            y_name = params[row]
            x_grid = np.linspace(
                ranges[x_name][0],
                ranges[x_name][1],
                400,
            )
            if col == row:
                excluded = outside_box(x_name, x_grid)
                ax.fill_between(
                    x_grid,
                    0.0,
                    1.1,
                    where=excluded,
                    color="0.80",
                    step="mid",
                )
                for k in range(len(covariances)):
                    sigma = np.sqrt(covariances[k][col, col])
                    gauss = np.exp(-0.5*((x_grid - center[col])/sigma)**2)
                    ax.plot(
                        x_grid,
                        gauss,
                        color=colors[k % len(colors)],
                        lw=widths[k % len(widths)],
                    )
                ax.set_ylim(0.0, 1.1)
                ax.set_yticks([])
            else:
                y_grid = np.linspace(
                    ranges[y_name][0],
                    ranges[y_name][1],
                    400,
                )
                x_mesh, y_mesh = np.meshgrid(x_grid, y_grid)
                excluded = outside_box(x_name, x_mesh) | outside_box(y_name, y_mesh)
                for (
                    coefficients,
                    low,
                    high,
                ) in walls:
                    if set(coefficients) != {x_name, y_name}:
                        continue
                    combination = (coefficients[x_name]*x_mesh
                                   + coefficients[y_name]*y_mesh)
                    if low is not None:
                        excluded |= combination < low
                    if high is not None:
                        excluded |= combination > high
                ax.pcolormesh(
                    x_mesh,
                    y_mesh,
                    excluded.astype(float),
                    cmap=gray,
                    vmin=0.0,
                    vmax=1.0,
                    shading="auto",
                )
                if np.any(excluded) and not np.all(excluded):
                    ax.contour(
                        x_mesh,
                        y_mesh,
                        excluded.astype(float),
                        levels=[0.5],
                        colors="k",
                        linewidths=0.7,
                    )
                pair = [col, row]
                for k in range(len(covariances)):
                    # the pair's 2x2 block: rows and columns col, row
                    cov2 = covariances[k][np.ix_(pair, pair)]
                    for level, style in ((2.30, "-"), (6.18, "--")):
                        x_line, y_line = _gaussian_contour(
                            center[pair],
                            cov2,
                            level,
                        )
                        ax.plot(
                            x_line,
                            y_line,
                            color=colors[k % len(colors)],
                            linestyle=style,
                            lw=widths[k % len(widths)],
                        )
                ax.plot(
                    center[col],
                    center[row],
                    marker="*",
                    color="k",
                    ms=9,
                    mec="white",
                    mew=0.5,
                )
                ax.set_ylim(ranges[y_name])
            ax.set_xlim(ranges[x_name])
            ax.tick_params(labelsize=8)
            if row == n - 1:
                ax.set_xlabel(axis_label(x_name), fontsize=13)
            else:
                ax.tick_params(labelbottom=False)
            if 0 == col and 0 < row:
                ax.set_ylabel(axis_label(y_name), fontsize=13)
            elif 0 < col and col != row:
                ax.tick_params(labelleft=False)

    handles = []
    for k in range(len(covariances)):
        handles.append(
            Line2D(
                [],
                [],
                color=colors[k % len(colors)],
                lw=widths[k % len(widths)],
                label=chain_names[k],
            ),
        )
    handles.append(
        Line2D(
            [],
            [],
            color="0.3",
            lw=1.3,
            linestyle="-",
            label=r"$1\sigma$ (68.3%)",
        ),
    )
    handles.append(
        Line2D(
            [],
            [],
            color="0.3",
            lw=1.3,
            linestyle="--",
            label=r"$2\sigma$ (95.4%)",
        ),
    )
    handles.append(
        Patch(
            facecolor="0.80",
            edgecolor="k",
            lw=0.7,
            label="excluded by the prior",
        ),
    )
    handles.append(
        Line2D(
            [],
            [],
            linestyle="",
            marker="*",
            color="k",
            ms=9,
            label="fiducial",
        ),
    )
    fig.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.93, 0.93),
        frameon=False,
        fontsize=11,
    )
    if isinstance(show, (int, np.integer)) and not isinstance(show, bool) and 1 == show:
        plt.show()
        return None
    return fig, axes


# Dictionary-based forecasts and retained numerical stencils.
# These functions accept arrays/callables and do not import survey code.


def symmetric_matrix(
    values,  # finite square numerical array
    name,  # quantity named in failure messages
    positive=False,  # require a Cholesky factorization when True
):
    """Check a covariance-like matrix before a statistical contraction.

    Symmetry is tested entry by entry in dimensionless coordinates: the
    difference A_ij - A_ji is divided by sqrt(|A_ii A_jj|), the scale of
    its own rows and columns. A single tolerance from the largest entry
    would let a block of much smaller entries (another observable's units,
    a parameter with other units) differ by a large fraction of itself.

    Rows whose diagonal is zero (null directions) are compared against the
    largest entry instead. Averaging the two triangles then removes
    accepted floating-point asymmetry only.

    Arguments:
      values   = finite square numerical array.
      name     = quantity named in failure messages.
      positive = require a Cholesky factorization when True.

    Returns:
      owned symmetric float64 matrix, with the input's units.

    Raises:
      ValueError when shape, finiteness, symmetry or positivity fails.
    """
    matrix = np.array(
        values,
        dtype=np.float64,
        copy=True,
    )
    if 2 != matrix.ndim or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{name} must be square; received {matrix.shape}.")
    if 0 == matrix.shape[0] or not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain finite values and at least one row.")
    # the scale of entry (i, j): sqrt(|A_ii A_jj|), or the largest entry
    # where a diagonal is zero. np.outer(d, d)[i, j] = d_i d_j. The
    # tolerance, 64 machine epsilons (about 1.4e-14), admits the round-off
    # of assembling the matrix; np.where divides by 1 where the scale is
    # zero (an all-zero matrix), so no division by zero occurs.
    diagonal = np.sqrt(np.abs(np.diag(matrix)))
    scale = np.outer(diagonal, diagonal)
    scale[0.0 == scale] = np.max(np.abs(matrix))
    tolerance = 64.0 * np.finfo(np.float64).eps
    if np.max(np.abs(matrix - matrix.T) / np.where(
        0.0 < scale,
        scale,
        1.0,
    )) > tolerance:
        raise ValueError(f"{name} is asymmetric; check its row ordering.")
    matrix = 0.5 * (matrix + matrix.T)
    if positive:
        try:
            np.linalg.cholesky(matrix)
        except np.linalg.LinAlgError as error:
            raise ValueError(
                f"{name} is not positive definite; inspect its eigenmodes."
            ) from error
    return matrix


class ExactMeanCache:
    """Reuse predictions only for identical parameter dictionaries.

    Every parameter, including nuisance parameters, is part of the key.
    JointPrediction also supplies a cache_token for its mutable numerical
    controls. Changing those controls discards old predictions before a
    parameter lookup. Other callables must remain fixed, or their caller
    must explicitly clear this cache when their hidden inputs change.

    Arguments:
      predict = callable taking one dictionary and returning a 1D vector.

    Side effects:
      Stores owned, read-only predictions until this object is released.
    """

    def __init__(self, predict):
        """Keep the prediction callable and an initially empty table.

        Arguments:
          predict = deterministic callable for one fixed model and row order.

        Returns:
          nothing; initializes this instance without evaluating the model.
        """
        self.predict = predict
        self._values = {}
        self._state = None

    @property
    def values(self):
        """Expose retained entries for inspection without allowing replacement."""
        return MappingProxyType(self._values)

    def clear(self):
        """Forget predictions after changing hidden inputs of a custom callable."""
        self._values.clear()
        self._state = None

    def __call__(self, parameters):
        """Return an owned prediction for precisely these parameter values.

        Hexadecimal float strings preserve every binary floating-point
        bit relevant to a finite-difference step. No numerical tolerance
        participates in deciding whether a stored calculation can be used.

        Arguments:
          parameters = dictionary of finite scalar parameter values.

        Returns:
          read-only 1D float64 prediction with the callable's units.

        Raises:
          ValueError for nonfinite parameters or a malformed prediction.
        """
        state = (id(self.predict),)
        if hasattr(self.predict, "cache_token"):
            state += (self.predict.cache_token(),)
        if state != self._state:
            self.clear()
            self._state = state
        entries = []
        for name in sorted(parameters):
            value = float(parameters[name])
            if not np.isfinite(value):
                raise ValueError(f"Parameter {name}={value} must be finite.")
            entries.append((name, value.hex()))
        key = tuple(entries)
        if key not in self._values:
            result = self.predict(dict(parameters))
            value = np.array(
                result,
                dtype=np.float64,
                copy=True,
            )
            if 1 != value.ndim or not np.all(np.isfinite(value)):
                raise ValueError("Mean prediction must be a finite 1D array.")
            # A bytes-backed array cannot be made writeable by a notebook.
            self._values[key] = np.frombuffer(value.tobytes(), dtype=np.float64)
        return self._values[key]


def shear_calibration_derivatives(
    vector,  # the shear data vector at the fiducial point
    calibration,  # the fiducial m_i, in source-bin order (length nsource)
    nangular,  # angular bins per pair
    real_space=True,  # True for a xi+ block followed by a xi- block
):
    """Differentiate the ordinary cosmic-shear vector without new predictions.

    m_i is the multiplicative shear calibration of source bin i: the
    measured shear is (1 + m_i) times the true one. The model of a shear
    pair (i, j), xi_ij at every angle (or C_ij at every multipole), is
    therefore multiplied by (1 + m_i)(1 + m_j). Write v_ij for that
    calibrated model. Differentiating with respect to m_i removes one
    factor:

        dv_ij/dm_i = (1 + m_j) xi_ij = v_ij/(1 + m_i).

    For an auto-pair (j = i) both factors are (1 + m_i), so the derivative
    is 2 v_ii/(1 + m_i). The derivatives are thus exact and need no new
    evaluation of the model. This holds for xi+, xi- and the EE band
    powers. It does not hold for additive templates (terms added to the
    vector that do not carry the (1 + m) factors, such as baryonic
    principal-component modes) or for other probes in the vector.

    Example: two source bins, m = (0.01, -0.02), and the xi+ entry
    v_01 = 1.0e-5 of pair (0, 1). Then dv_01/dm_0 = 1.0e-5/1.01 and
    dv_01/dm_1 = 1.0e-5/0.98; the auto-pair entry v_00 = 2.0e-5 gives
    dv_00/dm_0 = 2 x 2.0e-5/1.01.

    Arguments:
      vector      = the shear data vector at the fiducial point, with the
                    calibration already applied and the mask applied (masked rows
                    set to zero), in cosmolike's own row order with the shear rows
                    first. Rows after the shear block must be zero, and no additive
                    template may be included.
      calibration = the fiducial m_i, in source-bin order (length nsource).
      nangular    = angular bins per pair (ntheta in real space, the number of band
                    powers ncl in Fourier space).
      real_space  = True for a xi+ block followed by a xi- block, False for one EE
                    block.

    Returns:
      [ndata, nsource] array: column i holds dv/dm_i. Masked rows stay zero,
      because each derivative is proportional to the vector entry.

    Raises:
      ValueError for nonfinite input, a factor 1 + m_i equal to zero, an
      angular-bin count that is not a positive integer, or a vector that is
      shorter than the shear block or has nonzero rows after it.

    Row layout: within each block (xi+, xi-, or EE) the pairs follow the
    order of cosmolike's Z1/Z2 index tables, (0,0), (0,1), ..., (0,n-1),
    (1,1), (1,2), ..., and the angular bins of one pair are consecutive
    rows (the angular index varies fastest).
    """
    vector = np.asarray(vector, dtype=float)
    calibration = np.asarray(calibration, dtype=float)
    if (1 != vector.ndim or 1 != calibration.ndim or not len(calibration)
            or not np.all(np.isfinite(vector))
            or not np.all(np.isfinite(calibration))
            or np.any(0.0 == 1.0 + calibration)):
        raise ValueError("Shear derivatives need finite vectors and nonzero 1+m.")
    if isinstance(nangular, bool) or int(nangular) != nangular or 1 > nangular:
        raise ValueError("The angular-bin count must be a positive integer.")
    nangular = int(nangular)
    # pairs = every (i, j) with j >= i, i outer and j inner: the two "for"
    # clauses of the comprehension nest like two C loops, giving
    # (0,0), (0,1), ..., (1,1), ... for nsource = len(calibration) bins.
    # block = the rows of one xi sign (or of EE); nsign = the number of
    # such blocks.
    pairs = [
        (i, j)
        for i in range(len(calibration))
        for j in range(i, len(calibration))
    ]
    block = len(pairs) * nangular
    nsign = 2 if real_space else 1
    if len(vector) < nsign * block or np.any(0.0 != vector[nsign * block:]):
        raise ValueError(
            "Exact shear derivatives require the ordinary shear-only layout.",
        )
    derivatives = np.zeros((len(vector), len(calibration)))
    # enumerate(pairs) yields (position, (i, j)); "pair, (first, second)"
    # unpacks it into the pair's position and its two source bins.
    for sign in range(nsign):
        for pair, (first, second) in enumerate(pairs):
            start = sign * block + pair * nangular
            rows = slice(start, start + nangular)
            # Adding both legs also gives the factor two for an auto-pair.
            derivatives[rows, first] += vector[rows] / (1.0 + calibration[first])
            derivatives[rows, second] += vector[rows] / (1.0 + calibration[second])
    return derivatives


def differentiate(
    predict,  # mean callable, normally ExactMeanCache
    parameters,  # all reference parameter values
    steps,  # ordered dictionary of positive absolute parameter steps
    bounds=None,  # optional dictionary mapping names to [minimum, maximum]
):
    """Differentiate every selected parameter with a fourth-order stencil.

    Four displaced means give [-f(2h)+8f(h)-8f(-h)+f(-2h)]/(12h), the
    module's one five-point stencil (FIVE_POINT_OFFSETS, five_point).
    Repeating at h/2 exposes step sensitivity without treating agreement
    as proof that the underlying integration has converged. Bounds are
    checked before any model evaluation; no one-sided replacement is made.

    Arguments:
      predict    = mean callable, normally ExactMeanCache.
      parameters = all reference parameter values.
      steps      = ordered dictionary of positive absolute parameter steps.
      bounds     = optional dictionary mapping names to [minimum, maximum].

    Returns:
      names, reference mean, derivatives at h, derivatives at h/2;
      derivative arrays have shape [ndata, nparameter].

    Raises:
      ValueError for invalid steps, bounds, names or changing vector size.
    """
    if not steps:
        raise ValueError("At least one differentiated parameter is required.")
    if bounds is None:
        bounds = {}
    names = list(steps)
    for name in names:
        if name not in parameters:
            raise ValueError(f"Step {name} has no reference parameter value.")
        step = float(steps[name])
        value = float(parameters[name])
        if not np.isfinite(step) or 0.0 >= step or not np.isfinite(value):
            raise ValueError(f"{name} requires a finite value and positive step.")
        # Both stencils use this union of coordinates. Comparing adjacent
        # values detects an h/2 point rounded to the fiducial or to an h
        # point, even when the original +/-h displacement was distinct.
        previous = None
        for offset in (
            -2.0,
            -1.0,
            -0.5,
            0.0,
            0.5,
            1.0,
            2.0,
        ):
            coordinate = value + offset * step
            if not np.isfinite(coordinate):
                raise ValueError(f"The stencil for {name} leaves finite values.")
            if previous is not None and coordinate <= previous:
                raise ValueError(
                    f"Step {step} for {name} collapses the h or h/2 "
                    "stencil at float resolution.",
                )
            previous = coordinate
        if name in bounds:
            lower, upper = bounds[name]
            if value - 2.0 * step < lower or value + 2.0 * step > upper:
                raise ValueError(f"{name}'s stencil leaves its supplied bounds.")
    reference = np.array(
        predict(dict(parameters)),
        dtype=np.float64,
        copy=True,
    )
    if 1 != reference.ndim or not np.all(np.isfinite(reference)):
        raise ValueError("Reference prediction must be finite and one-dimensional.")
    derivatives = np.empty((reference.size, len(names)), dtype=np.float64)
    refined = np.empty_like(derivatives)
    for column, name in enumerate(names):
        for refinement in range(2):
            step = float(steps[name]) / (2.0 ** refinement)
            displaced = []
            # The points of the shared stencil, in FIVE_POINT_OFFSETS order
            # (+2h, +h, -h, -2h), identical for both step choices.
            for offset in FIVE_POINT_OFFSETS:
                point = dict(parameters)
                point[name] = float(parameters[name]) + offset * step
                value = np.asarray(predict(point), dtype=np.float64)
                if value.shape != reference.shape or not np.all(np.isfinite(value)):
                    raise ValueError(f"Prediction shape/values changed at {name}.")
                displaced.append(value)
            derivative = five_point(displaced, step)
            if 0 == refinement:
                derivatives[:, column] = derivative
            else:
                refined[:, column] = derivative
    return (
        names,
        reference,
        derivatives,
        refined,
    )


def hartlap_factor(
    simulations,  # number N_s of simulations behind the covariance
    size,  # number n_d of data rows of the inverted (sub)matrix
):
    """Return the Hartlap factor that debiases an inverted sample covariance.

    A covariance S estimated from N_s independent simulations is noisy,
    and its inverse is biased high: on average S^-1 = C^-1 / alpha with
    alpha = (N_s - n_d - 2)/(N_s - 1) for n_d data rows (Hartlap, Simon
    and Schneider, arXiv:astro-ph/0608064). alpha S^-1 is therefore an
    unbiased estimate of the true precision C^-1. The factor depends on
    n_d, so a vector with more rows loses more information.

    Example: N_s = 796 simulations give alpha = 394/795 = 0.496 for 400
    rows and 314/795 = 0.395 for 480 rows.

    Arguments:
      simulations = number N_s of simulations behind the covariance.
      size        = number n_d of data rows of the inverted (sub)matrix.

    Returns:
      alpha, a float in (0, 1].

    Raises:
      ValueError if N_s <= n_d + 2, where no unbiased inverse exists.
    """
    if isinstance(simulations, (bool, np.bool_)) or isinstance(size, (bool, np.bool_)):
        raise ValueError("Hartlap counts must be integers, not booleans")
    count = int(simulations)
    rows = int(size)
    if count != simulations or rows != size or 1 > rows or 0 >= count - rows - 2:
        raise ValueError(
            f"The Hartlap factor needs integer N_s > n_d + 2; got "
            f"N_s={simulations}, n_d={size}.",
        )
    return (count - rows - 2.0) / (count - 1.0)


def fisher_matrix(
    derivatives,  # finite [ndata,nparameter] array in names order
    names,  # unique parameter names matching derivative columns
    covariance=None,  # optional positive definite [ndata,ndata] matrix
    precision=None,  # optional positive definite inverse-covariance matrix
    priors=None,  # optional dictionary of Gaussian standard deviations
    simulations=None,  # optional number of simulations behind the covariance
):
    """Calculate fixed-covariance Fisher information and Gaussian priors.

    With J the derivative matrix and C = L L^T (Cholesky), the whitened
    derivatives Z = L^-1 J give F = Z^T Z. This avoids explicitly
    inverting a covariance. A supplied precision is contracted directly,
    which also permits precision-matrix expansion. Exactly one of
    covariance and precision is required.

    When the covariance is a sample covariance of `simulations`
    realizations, the data part is multiplied by hartlap_factor before
    the priors are added; priors carry no covariance noise and are never
    scaled.

    Arguments:
      derivatives = finite [ndata,nparameter] array in names order.
      names       = unique parameter names matching derivative columns.
      covariance  = optional positive definite [ndata,ndata] matrix.
      precision   = optional positive definite inverse-covariance matrix.
      priors      = optional dictionary of Gaussian standard deviations.
      simulations = optional number of simulations behind the covariance; None
                    leaves the Fisher matrix unscaled (default: None).

    Returns:
      [nparameter,nparameter] Fisher matrix; it may be singular.

    Raises:
      ValueError for inconsistent arrays, priors or matrix choices, and for
      simulations given with a precision (its estimator has its own bias).
    """
    from scipy.linalg import solve_triangular

    jacobian = np.asarray(derivatives, dtype=np.float64)
    if (2 != jacobian.ndim or jacobian.shape[1] != len(names)
            or not np.all(np.isfinite(jacobian)) or len(set(names)) != len(names)):
        raise ValueError("Derivative columns must match unique parameter names.")
    if (covariance is None) == (precision is None):
        raise ValueError("Supply exactly one covariance or precision matrix.")
    if covariance is not None:
        matrix = symmetric_matrix(
            covariance,
            name="Covariance",
            positive=True,
        )
        if matrix.shape[0] != jacobian.shape[0]:
            raise ValueError("Covariance rows do not match derivative rows.")
        factor = np.linalg.cholesky(matrix)
        whitened = solve_triangular(
            factor,
            jacobian,
            lower=True,
        )
        fisher = whitened.T @ whitened
    else:
        matrix = symmetric_matrix(
            precision,
            name="Precision",
            positive=True,
        )
        if matrix.shape[0] != jacobian.shape[0]:
            raise ValueError("Precision rows do not match derivative rows.")
        fisher = fisher_from_derivatives(jacobian, matrix)
    if simulations is not None:
        if precision is not None:
            raise ValueError(
                "simulations debias a sample covariance, not a supplied precision.",
            )
        fisher = hartlap_factor(simulations=simulations, size=jacobian.shape[0]) * fisher
    if priors is not None:
        # {name: sigma} becomes add_gaussian_priors' {index: (mean, sigma)};
        # the mean adds no curvature, so 0.0 stands in for it.
        indexed = {}
        for name, width in priors.items():
            if (name not in names or isinstance(width, (bool, np.bool_))
                    or not np.isscalar(width) or not np.isfinite(width)
                    or 0.0 >= width):
                raise ValueError(f"Prior {name} requires a known name and sigma>0.")
            indexed[names.index(name)] = (0.0, float(width))
        if indexed:
            fisher = add_gaussian_priors(F=fisher, priors=indexed)
    return 0.5 * (fisher + fisher.T)


def resolved_fisher(
    fisher,  # square information matrix in names order
    names,  # parameter labels for a useful failure message
):
    """Check that a Fisher matrix constrains every parameter direction.

    Use it before inverting a Fisher matrix whose parameters might carry no
    information: parameters with zero derivatives, such as an IA redshift
    slope at zero IA amplitude, need removal or an explicitly justified
    prior, and a pseudoinverse would hide that absence of information.

    Arguments:
      fisher = square information matrix in names order.
      names  = parameter labels for a useful failure message.

    Returns:
      (matrix, normalized, scales): the symmetrized Fisher matrix, the
      same matrix scaled to unit diagonal, normalized_ij =
      F_ij/sqrt(F_ii F_jj), and the scales sqrt(F_ii).

    Raises:
      ValueError if the matrix fails symmetric_matrix, has a diagonal
      entry <= 0 (a parameter with no information), or has a numerically
      unresolved eigenmode.
    """
    matrix = symmetric_matrix(fisher, name="Fisher matrix")
    if matrix.shape[0] != len(names):
        raise ValueError("Fisher dimensions do not match parameter names.")
    diagonal = np.diag(matrix)
    if np.any(0.0 >= diagonal):
        raise ValueError(f"Unconstrained Fisher direction among {names}.")
    # Diagonal scaling makes the rank test independent of parameter units.
    # The test: the smallest eigenvalue of the unit-diagonal matrix must
    # exceed 128 n machine epsilons (n = the number of parameters; about
    # 2.8e-13 for n = 10) times the largest. Below that, the direction is
    # not distinguishable from zero information at double precision.
    scales = np.sqrt(diagonal)
    normalized = matrix / scales[:, None] / scales[None, :]
    eigenvalues = np.linalg.eigvalsh(normalized)
    limit = 128.0 * matrix.shape[0] * np.finfo(np.float64).eps
    if eigenvalues[0] <= limit * eigenvalues[-1]:
        raise ValueError(
            f"Fisher matrix cannot resolve all of {names}; "
            "remove a null parameter or specify a physical prior.",
        )
    return (
        matrix,
        normalized,
        scales,
    )


def parameter_covariance(
    fisher,  # square information matrix in names order
    names,  # parameter labels for a useful failure message
):
    """Invert parameter information only when every direction is constrained.

    The check is resolved_fisher's; the inverse is solved on the matrix
    scaled to unit diagonal, so parameter units do not set the round-off.

    Arguments:
      fisher = square information matrix in names order.
      names  = parameter labels for a useful failure message.

    Returns:
      marginalized parameter covariance, with squared parameter units.

    Raises:
      ValueError if the matrix has a numerically unresolved eigenmode.
    """
    (
        matrix,
        normalized,
        scales,
    ) = resolved_fisher(fisher=fisher, names=names)
    identity = np.eye(matrix.shape[0])
    inverse_normalized = np.linalg.solve(normalized, identity)
    return inverse_normalized / scales[:, None] / scales[None, :]


def figure_of_merit(
    fisher,  # information matrix in names order
    names,  # unique parameter labels
    pair,  # two distinct names, for example ['w0','wa']
):
    """Return the inverse area scale for a marginalized parameter pair.

    The convention is FoM=1/sqrt(det(C_pair)); no contour-probability
    multiplier is included. Marginalizing first retains the effect of
    every other fitted parameter and its specified prior. After the
    resolved_fisher check, the value is get_FoM's, the module's one
    figure of merit.

    Arguments:
      fisher = information matrix in names order.
      names  = unique parameter labels.
      pair   = two distinct names, for example ['w0','wa'].

    Returns:
      positive scalar in inverse product-parameter units.

    Raises:
      ValueError for an unknown/repeated pair or unresolved Fisher matrix.
    """
    if 2 != len(pair) or pair[0] == pair[1]:
        raise ValueError("The FoM requires two distinct parameter names.")
    indices = []
    for name in pair:
        if name not in names:
            raise ValueError(f"FoM parameter {name} is absent from {names}.")
        indices.append(names.index(name))
    # resolved_fisher also returns the unit-diagonal matrix and its scales;
    # get_FoM needs only the checked, symmetrized Fisher matrix
    (
        matrix,
        _,
        _,
    ) = resolved_fisher(fisher=fisher, names=names)
    return get_FoM(
        i=indices[0],
        j=indices[1],
        F=matrix,
    )


def retained_stencil_noise(
    stencil_values,  # finite [nparameter,5,ndata] vectors in the order [-2,-1,0,1,2]
    steps,  # positive absolute parameter steps, shape [nparameter]
    invcov,  # precision matrix for these same data rows, shape [ndata,ndata]
):
    """Score saved five-point columns without evaluating a physical model.

    Pass the h archive with h, or the h/2 archive with h/2. The two archives
    share several physical points, so their inferred noise is correlated;
    they are separate diagnostics, not independent observations to average.

    Arguments:
      stencil_values = finite [nparameter,5,ndata] vectors in the order
                       [-2,-1,0,1,2]; every center must be identical.
      steps          = positive absolute parameter steps, shape [nparameter].
      invcov         = precision matrix for these same data rows, shape
                       [ndata,ndata].

    Returns:
      dictionary with the sigma, eps and a arrays [nparameter] and the
      ddv columns [ndata,nparameter] of get_stencil_noise. These
      derivatives use get_stencil_noise's accumulation order, which can
      differ in round-off from differentiate, so keep the saved baseline
      Fisher matrix rather than one rebuilt from these columns.

    Raises:
      ValueError for malformed arrays, inconsistent centers or collapsed
      offset coordinates. get_stencil_noise validates the precision input.
    """
    values = np.asarray(stencil_values, dtype=np.float64)
    if (3 != values.ndim or 0 == values.shape[0] or 5 != values.shape[1]
            or 0 == values.shape[2] or not np.all(np.isfinite(values))):
        raise ValueError("Saved stencils must be finite [nparameter,5,ndata] arrays.")
    nparameter = values.shape[0]
    ndata = values.shape[2]
    absolute_steps = np.asarray(steps, dtype=np.float64)
    if (absolute_steps.shape != (nparameter,)
            or not np.all(np.isfinite(absolute_steps))
            or np.any(0.0 >= absolute_steps)):
        raise ValueError("Saved stencils require one positive absolute step per column.")
    precision = np.asarray(invcov, dtype=np.float64)
    if precision.shape != (ndata, ndata):
        raise ValueError("The precision matrix must describe the saved stencil rows.")
    for column in range(nparameter):
        if not np.array_equal(
            a1=values[column, 2].view(dtype=np.uint64),
            a2=values[0, 2].view(dtype=np.uint64),
        ):
            raise ValueError("Saved stencil centers must have identical float64 values.")
    result = {
        "sigma": np.empty(shape=nparameter, dtype=np.float64),
        "eps": np.empty(shape=nparameter, dtype=np.float64),
        "a": np.empty(shape=nparameter, dtype=np.float64),
        "ddv": np.empty(shape=(ndata, nparameter), dtype=np.float64),
    }
    center = np.zeros(shape=nparameter, dtype=np.float64)
    multiples = np.asarray([
        -2.0,
        -1.0,
        0.0,
        1.0,
        2.0,
    ])
    for column in range(nparameter):
        coordinates = multiples * absolute_steps[column]
        if not np.all(np.isfinite(coordinates)):
            raise ValueError("The absolute step produces nonfinite stencil offsets.")
        if np.any(0.0 >= np.diff(coordinates)):
            raise ValueError("The absolute step collapses stencil offsets.")
        rows = {}
        for row in range(5):
            rows[float(coordinates[row]).hex()] = row

        def lookup(
            param,  # sampled parameter vector at the stencil point
            AccuracyBoost=1.0,  # numerical accuracy multiplier for the prediction
        ):
            """Read the current saved column at an exact requested offset.

            The shared call completes synchronously before the outer loop
            advances to another column. There is no retained callable or
            physical-model fallback for an unrecognized point.
            """
            if 1.0 != AccuracyBoost:
                raise ValueError("A retained stencil cannot change accuracy.")
            offsets = np.asarray(param, dtype=np.float64)
            if offsets.shape != (nparameter,) or not np.all(np.isfinite(offsets)):
                raise ValueError("Retained lookup requires finite parameter offsets.")
            for index in range(nparameter):
                if index != column and 0.0 != offsets[index]:
                    raise ValueError("Retained lookup received a different column.")
            key = float(offsets[column]).hex()
            if key not in rows:
                raise ValueError("Retained lookup received an unsaved stencil offset.")
            return values[column, rows[key]].copy()

        measured = get_stencil_noise(
            dv=lookup,
            index=column,
            h=float(absolute_steps[column]),
            CV=center,
            AccuracyBoost=1.0,
            invcov=precision,
        )
        for name in (
            "sigma",
            "eps",
            "a",
        ):
            result[name][column] = measured[name]
        result["ddv"][:, column] = measured["ddv"]
    return result


def make_offset_predictor(
    predict,  # callable taking one physical parameter dictionary
    reference,  # finite scalar physical parameter dictionary, copied here
    names,  # distinct differentiated parameter names in Fisher-column order
):
    """Adapt absolute offsets to a configured dictionary-based prediction.

    Call get_stencil_noise with CV=zeros(len(names)) and h equal to the
    absolute YAML step. Then a negative or zero physical fiducial uses
    exactly reference[name]+offset, as differentiate does. Other
    parameters retain their reference values, including a signed-zero center.

    Arguments:
      predict   = callable taking one physical parameter dictionary. Supply
                  ExactMeanCache when centers and repeated points should reuse their
                  vectors. Accuracy settings belong to this callable.
      reference = finite scalar physical parameter dictionary, copied here.
      names     = distinct differentiated parameter names in Fisher-column order.

    Returns:
      dv(param, AccuracyBoost=1.0), compatible with get_stencil_noise.
      Construction evaluates no mean. Each call invokes predict once.

    Raises:
      ValueError for malformed names/offsets or AccuracyBoost other than one.
      Construct another configured predictor to examine another accuracy.
    """
    if not callable(predict):
        raise ValueError("The physical prediction must be callable.")
    if isinstance(names, str):
        raise ValueError("Parameter names must be a sequence, not one string.")
    ordered_names = tuple(names)
    if not ordered_names or len(set(ordered_names)) != len(ordered_names):
        raise ValueError("Differentiated parameter names must be nonempty and distinct.")
    physical_reference = dict(reference)
    for name, value in physical_reference.items():
        if not np.isfinite(float(value)):
            raise ValueError(f"Reference parameter {name} must be finite.")
    for name in ordered_names:
        if not isinstance(name, str) or name not in physical_reference:
            raise ValueError(f"Missing differentiated reference parameter: {name}")

    def evaluate(
        param,  # sampled parameter vector at the offset point
        AccuracyBoost=1.0,  # numerical accuracy multiplier for the prediction
    ):
        """Apply physical offsets without multiplying by the fiducial value."""
        if 1.0 != AccuracyBoost:
            raise ValueError(
                "Configure candidate accuracy in predict, not AccuracyBoost.",
            )
        offsets = np.asarray(param, dtype=np.float64)
        if (offsets.shape != (len(ordered_names),)
                or not np.all(np.isfinite(offsets))):
            raise ValueError("Provide one finite absolute offset per parameter name.")
        point = dict(physical_reference)
        for index, name in enumerate(ordered_names):
            if 0.0 == offsets[index]:
                continue
            reference_value = float(physical_reference[name])
            coordinate = reference_value + float(offsets[index])
            if not np.isfinite(coordinate):
                raise ValueError(f"The offset for {name} leaves finite values.")
            if coordinate == reference_value:
                raise ValueError(f"The offset for {name} is below float resolution.")
            point[name] = coordinate
        return predict(point)

    return evaluate


def compare_information(
    derivatives,  # finite [nrow,nparameter] mean derivatives
    names,  # unique labels in derivative-column order
    kind,  # [nrow] labels assigned to the two probe groups
    covariance=None,  # joint observable covariance
    precision=None,  # inverse covariance used for the information
    priors=None,  # optional Gaussian standard deviations by parameter name
    simulations=None,  # optional number of simulations behind the covariance
    two_point_labels=("xip", "xim"),  # kind labels of the first probe group
    three_point_labels=("map3",),  # kind labels of the added probe group
):
    """Compare a base probe group and its joint extension.

    Let D2 and D3 contain derivatives of xi (the shear two-point
    functions xi+ and xi-) and Map3 (the third moment of the aperture
    mass), and C22, C23, C32, C33 the blocks of their joint covariance.

    With C23 retained, the new three-point covariance is
    S=C33-C32 C22^-1 C23 and its new derivatives are E=D3-C32 C22^-1 D2.
    Then the likelihood information is F_joint=F_2+E.T S^-1 E, with F_2
    the Fisher matrix of xi alone. This equality holds before adding
    priors.

    With `simulations`, each vector's information is debiased by its own
    Hartlap factor: alpha(n) for the joint rows and alpha(n_2) for the
    two-point rows. The joint vector has more rows, so its factor is
    smaller; without it the joint-to-two-point gain is biased high.

    The new three-point information is then the difference of the two
    debiased matrices, so F_joint=F_2+F_conditional still holds exactly.
    That difference estimates the true new information without bias, but
    unlike E.T S^-1 E it is not positive semidefinite: in a direction where
    Map3 adds little it can come out slightly negative, within the noise of
    the sample covariance.

    The returned conditional derivatives and covariance stay unscaled and
    give the raw E.T S^-1 E.

    Arguments:
      derivatives = finite [nrow,nparameter] mean derivatives.
      names       = unique labels in derivative-column order.
      kind        = [nrow] labels assigned to the two probe groups.
      covariance, precision = exactly one positive definite full matrix. A supplied
          precision defines an effective covariance by inversion; its upper block is
          not the marginal two-point precision.
      priors      = optional Gaussian standard deviations by parameter name.
      simulations = optional number of simulations behind the covariance; None
                    leaves every matrix unscaled (default: None).
      two_point_labels, three_point_labels = kind labels for the base and added
                    groups. Defaults preserve the xi+/xi-/Map3 comparison.

    Returns:
      dictionary of likelihood, prior and posterior Fisher matrices, plus
      conditional derivatives/covariance (never scaled), original row
      indices and the two Hartlap factors (1.0 without simulations).

    Raises:
      ValueError for inconsistent rows, invalid priors or nonpositive
      matrices, and for simulations given with a precision.
    """
    from scipy.linalg import solve_triangular
    jacobian = np.asarray(derivatives, dtype=np.float64)
    kinds = np.asarray(kind)
    first_labels = ((two_point_labels,) if isinstance(two_point_labels, str)
                    else tuple(two_point_labels))
    added_labels = ((three_point_labels,) if isinstance(three_point_labels, str)
                    else tuple(three_point_labels))
    if (not first_labels or not added_labels
            or len(set(first_labels + added_labels)) != len(first_labels + added_labels)):
        raise ValueError(
            "probe labels are empty or overlap; supply distinct nonempty "
            "two_point_labels and three_point_labels",
        )
    if (1 != kinds.ndim or 2 != jacobian.ndim
            or kinds.size != jacobian.shape[0]
            or np.any(~np.isin(kinds, first_labels + added_labels))):
        raise ValueError(
            f"kind has shape {kinds.shape}; expected one of "
            f"{first_labels + added_labels} per derivative row: fix the labels",
        )
    second = np.flatnonzero(np.isin(kinds, first_labels))
    third = np.flatnonzero(np.isin(kinds, added_labels))
    if 0 == second.size or 0 == third.size:
        raise ValueError("Information comparison requires both xi and Map3 rows.")
    joint = fisher_matrix(
        derivatives=jacobian,
        names=names,
        covariance=covariance,
        precision=precision,
        simulations=simulations,
    )
    if covariance is not None:
        matrix = symmetric_matrix(
            values=covariance,
            name="Covariance",
            positive=True,
        )
    else:
        # PME (precision-matrix expansion) supplies a precision, not a
        # corrected covariance estimate.
        # Inverting it here defines only the Gaussian model used for this
        # decomposition; it makes no claim of unbiased covariance estimation.
        inverse = symmetric_matrix(
            values=precision,
            name="Precision",
            positive=True,
        )
        factor = np.linalg.cholesky(inverse)
        inverse_factor = solve_triangular(
            factor,
            np.eye(kinds.size),
            lower=True,
        )
        matrix = inverse_factor.T @ inverse_factor
    # np.ix_ builds a row/column index mesh: matrix[np.ix_(a, b)] is the
    # block with rows a and columns b. Index 2 means the xi rows and
    # index 3 the Map3 rows of the covariance.
    block22 = matrix[np.ix_(second, second)]
    block23 = matrix[np.ix_(second, third)]
    block33 = matrix[np.ix_(third, third)]
    factor22 = np.linalg.cholesky(block22)
    whitened23 = solve_triangular(
        factor22,
        block23,
        lower=True,
    )
    whitened_d2 = solve_triangular(
        factor22,
        jacobian[second],
        lower=True,
    )
    conditional_covariance = block33 - whitened23.T @ whitened23
    conditional_covariance = 0.5*(conditional_covariance + conditional_covariance.T)
    conditional_derivatives = jacobian[third] - whitened23.T @ whitened_d2
    conditional = fisher_matrix(
        derivatives=conditional_derivatives,
        names=names,
        covariance=conditional_covariance,
    )
    two_point = whitened_d2.T @ whitened_d2
    hartlap_joint = 1.0
    hartlap_two_point = 1.0
    if simulations is not None:
        # joint already carries alpha(n) from fisher_matrix above.
        hartlap_joint = hartlap_factor(simulations=simulations, size=kinds.size)
        hartlap_two_point = hartlap_factor(simulations=simulations, size=second.size)
        two_point = hartlap_two_point * two_point
        conditional = joint - two_point
        conditional = 0.5 * (conditional + conditional.T)
    # A prior belongs to parameters, not to either data block. Form it once
    # and add that same matrix once to each posterior being compared.
    prior = fisher_matrix(
        derivatives=np.zeros((1, len(names))),
        names=names,
        covariance=np.ones((1, 1)),
        priors=priors,
    )
    return {
        "fisher_joint_likelihood": joint,
        "fisher_two_point_likelihood": two_point,
        "fisher_conditional_three_point": conditional,
        "fisher_prior": prior,
        "fisher_joint": joint + prior,
        "fisher_two_point": two_point + prior,
        "conditional_covariance": conditional_covariance,
        "conditional_derivatives": conditional_derivatives,
        "two_point_indices": second,
        "three_point_indices": third,
        "hartlap_joint": hartlap_joint,
        "hartlap_two_point": hartlap_two_point,
    }

def marginalized_errors(
    comparison,  # dictionary returned by compare_information
    names,  # the same parameter-column labels
):
    """Return resolvable errors and explicit rank diagnostics for each probe.

    A zero derivative or nearly unconstrained parameter combination cannot
    be repaired by a pseudoinverse. The joint experiment may resolve a
    direction which xi alone cannot; the two statuses are therefore separate.

    Arguments:
      comparison = dictionary returned by compare_information.
      names      = the same parameter-column labels.

    Returns:
      arrays dictionary containing only resolved parameter covariances and
      sigmas, and a separate dictionary of human-readable rank statuses.
    """
    arrays = {}
    statuses = {}
    for probe in ("two_point", "joint"):
        try:
            covariance = parameter_covariance(
                fisher=comparison[f"fisher_{probe}"],
                names=names,
            )
            arrays[f"parameter_covariance_{probe}"] = covariance
            arrays[f"sigma_{probe}"] = np.sqrt(np.diag(covariance))
            statuses[probe] = "resolved"
        except ValueError as error:
            statuses[probe] = str(error)
    if "sigma_two_point" in arrays and "sigma_joint" in arrays:
        arrays["sigma_ratio_two_point_over_joint"] = (
            arrays["sigma_two_point"] / arrays["sigma_joint"]
        )
    return arrays, statuses


# ---------------------------------------------------------------------------
# The five-point stencil and the Fisher algebra of a forecast
# ---------------------------------------------------------------------------

def five_point(
    vectors,  # the vectors at p + FIVE_POINT_OFFSETS[k]*step
    step,  # the step d, in the units of the parameter
):
    """Combine the four stencil vectors into a five-point derivative.

    The result is sum_k FIVE_POINT_WEIGHTS[k] vectors[k]/step (see the
    constants above).

    Arguments:
      vectors = the vectors at p + FIVE_POINT_OFFSETS[k]*step, in that order: four
                1D arrays of one length.
      step    = the step d, in the units of the parameter.

    Returns:
      1D float64 array: dm/dp at p.

    Raises:
      ValueError when four vectors are not given or the step is not positive.
    """
    if len(vectors) != len(FIVE_POINT_OFFSETS):
        raise ValueError(
            f"five_point needs {len(FIVE_POINT_OFFSETS)} "
            f"vectors (offsets {FIVE_POINT_OFFSETS}); got "
            f"{len(vectors)}",
        )
    if (isinstance(step, (bool, np.bool_)) or not np.isscalar(step)
            or not np.isfinite(step) or not 0.0 < step):
        raise ValueError(f"five_point: step must be finite and positive; got {step}")

    arrays = [np.asarray(vector, dtype=np.float64) for vector in vectors]
    if (any(1 != array.ndim for array in arrays)
            or len({array.shape for array in arrays}) != 1
            or not all(np.all(np.isfinite(array)) for array in arrays)):
        raise ValueError("five_point needs equal finite one-dimensional vectors")
    total = np.zeros_like(arrays[0])
    for k in range(len(FIVE_POINT_WEIGHTS)):
        total += FIVE_POINT_WEIGHTS[k]*arrays[k]

    return total/step


def fisher_bias(
    F,  # Fisher matrix over names (one block, or the sum from combine)
    names,  # its parameter names
    *shifts,  # (projected bias vector, parameter names) per independent block
):
    """Return the parameter shifts from fitting a model to another model's vector.

    Fitting the reference model to data drawn from an alternative model (a
    different non-Limber engine, Limber instead of non-Limber) moves the best
    fit.

    Write m_ref for the data vector of the fitted (reference) model at
    the fiducial point, m_alt for the alternative model's vector there, D for
    the derivative matrix of m_ref (column p = dm_ref/dp) and C for the data
    covariance. To linear order in the vector difference
    delta = m_alt - m_ref, the move of the best fit is

        delta_p = F^-1 B,   B = D^T C^-1 delta

    (Huterer et al. 2006, astro-ph/0506030; Amara & Refregier 2008,
    arXiv:0710.5171), with F = D^T C^-1 D the Fisher matrix of the fitted
    model. B, the bias vector, projects delta onto each parameter's
    derivative, weighted by the inverse covariance.

    The nuisance parameters are part of F, so they can move to fit part of
    delta, and the shift of each cosmological parameter is the marginalized
    one. Gaussian priors centered on the fiducial enter F but not B. The
    linear order holds while delta_p stays well inside the 1-sigma errors.
    A larger shift signals that the alternative is excluded, with a size
    that is only indicative.

    Arguments:
      F       = Fisher matrix over names (one block, or the sum from combine).
      names   = its parameter names.
      *shifts = any number of (B, block_names) pairs, passed one after the other
                (the * collects all remaining arguments into a tuple), as a
                project's bias-vector builder returns them (for example
                ModelFisher.bias_vector of the lssty1xdesi wrappers). B is a 1D
                array over block_names. With a block-diagonal covariance
                (independent datasets), the blocks' B vectors add, as their Fisher
                matrices do (combine).

    Returns:
      {name: delta_p} over names, in the units of each parameter.
    """
    if len(names) != len(set(names)):
        raise ValueError("Fisher parameter names must be unique.")
    # The row of each name in F.
    matrix = np.asarray(F, dtype=float)
    if matrix.shape != (len(names), len(names)):
        raise ValueError("Fisher matrix must match parameter names")
    symmetric_matrix(matrix, name="Fisher matrix")
    index = {}
    for k in range(len(names)):
        index[names[k]] = k
    # Add each block's numerator into the rows of its parameters.
    B = np.zeros(len(names))
    for b, block_names in shifts:
        if len(block_names) != len(set(block_names)):
            raise ValueError("Bias block parameter names must be unique.")
        values = np.asarray(b, dtype=float)
        if (values.ndim != 1 or values.shape != (len(block_names),)
                or not np.all(np.isfinite(values))):
            raise ValueError("Bias block must be a finite vector matching names")
        rows = []
        for name in block_names:
            rows.append(index[name])
        B[rows] += values
    # Solve with the symmetric part of F, which removes round-off asymmetry.
    shift = _scaled_fisher_solve(F, B)

    out = {}
    for k in range(len(names)):
        out[names[k]] = float(shift[k])
    return out


def combine(*blocks):
    """Sum the Fisher matrices of independent datasets on their shared names.

    With a block-diagonal covariance the joint Fisher matrix is the sum of the
    separate ones. A parameter that several blocks vary (cosmology) collects
    every block's information. A parameter that only one block varies (its
    nuisances) keeps that block's rows. A Gaussian prior belongs in exactly one
    block, or it is counted twice.

    Example: blocks (F_a, ["w0", "b_a"]) and (F_b, ["w0", "b_b"]) give
    names ["w0", "b_a", "b_b"]; the w0-w0 entry is the sum of both blocks'
    w0-w0 entries, and b_a and b_b share no entry (zero cross terms).

    Arguments:
      *blocks = any number of (F, names) pairs, passed one after the other (the *
                collects them into a tuple); F is the square Fisher matrix of one
                dataset in the order of its names.

    Returns:
      (F, names): the joint matrix over the union of the names, in order of
      first appearance.
    """
    names = []
    for F, block_names in blocks:
        matrix = np.asarray(F, dtype=float)
        if matrix.shape != (len(block_names), len(block_names)):
            raise ValueError("Fisher block must be square and match its names")
        symmetric_matrix(matrix, name="Fisher block")
        if len(block_names) != len(set(block_names)):
            raise ValueError("Fisher block parameter names must be unique.")
        for name in block_names:
            if name not in names:
                names.append(name)

    index = {}
    for k in range(len(names)):
        index[names[k]] = k

    total = np.zeros((len(names), len(names)))
    for F, block_names in blocks:
        where = []
        for name in block_names:
            where.append(index[name])
        # np.ix_(where, where) selects the sub-matrix of those rows and
        # columns, so the block adds into its own parameters' entries.
        total[np.ix_(where, where)] += F

    return total, names


def marginalized_sigma(
    F,  # Fisher matrix over names
    names,  # its parameter names
    keep,  # the names whose errors are returned
):
    """Return the 1-sigma errors of the parameters keep, marginalized over the rest.

    The error of parameter p is sqrt((F^-1)_pp), the square root of the
    diagonal entry of the inverse. F must be positive definite: the solve
    raises ValueError otherwise, and a nearly singular F gives errors
    dominated by round-off (stable_inverse handles that case).

    Arguments:
      F     = Fisher matrix over names.
      names = its parameter names.
      keep  = the names whose errors are returned.

    Returns:
      {name: sigma} over keep, in the units of each parameter.
    """
    if len(names) != len(set(names)) or np.shape(F) != (len(names), len(names)):
        raise ValueError("Fisher names must be unique and match matrix rows")
    # The inverse of the symmetric part of F, which removes round-off asymmetry.
    cov = _fisher_covariance(F)

    out = {}
    for name in keep:
        k = names.index(name)
        out[name] = float(np.sqrt(cov[k, k]))
    return out


def stable_inverse(
    F,  # 2D symmetric array, the Fisher matrix (nonnegative diagonal)
    rtol,  # the relative eigenvalue cut, e.g. 1e-12
):
    """Return the pseudo-inverse of a symmetric Fisher matrix that may be singular.

    Use it instead of np.linalg.inv whenever a parameter set can leave a
    direction with no information at all (for example, flat-prior
    parameters whose data were all cut). Such a direction has eigenvalue
    zero, which round-off turns into a tiny number of order 1e-16 times the
    largest eigenvalue; np.linalg.inv divides by it and so amplifies
    round-off along that direction by about 1e16.

    Here F is scaled to unit diagonal (so the parameter units do not
    matter), diagonalized, and the directions whose eigenvalue is below
    rtol times the largest are dropped. The inverse on the remaining
    directions is the pseudo-inverse: it inverts F where F carries
    information and returns zero along the dropped directions.

    A parameter with no information at all (a zero row and column, F_ii =
    0) cannot be scaled to unit diagonal; it keeps unit scale, so its zero
    eigenvalue is dropped like any other null direction and the
    constrained parameters are inverted as usual. The diagonal of the
    pseudo-inverse is not a parameter variance when that parameter has a
    nonzero entry in a dropped direction (`null`). Such a parameter is
    unconstrained even if its diagonal entry is small. Check `null` before
    quoting an error; parameter_covariance refuses this case.

    Arguments:
      F    = 2D symmetric array, the Fisher matrix (nonnegative diagonal).
      rtol = the relative eigenvalue cut, e.g. 1e-12.

    Returns:
      (F_inv, null): F_inv the pseudo-inverse in the original units; null
      holds the dropped directions as columns, in the scaled basis (zero
      entries mark the parameters they leave alone).
    """
    F = symmetric_matrix(F, name="Fisher matrix")
    if (isinstance(rtol, (bool, np.bool_)) or not np.isscalar(rtol)
            or not np.isfinite(rtol) or not 0.0 < rtol < 1.0):
        raise ValueError(
            f"stable_inverse rtol is {rtol!r}; expected a finite number in "
            "(0, 1): choose a positive relative eigenvalue cutoff",
        )
    # scale to unit diagonal: s_i = 1/sqrt(F_ii); a parameter with F_ii = 0
    # keeps s_i = 1 (its row and column are zero, so it is a null direction)
    diagonal = np.diag(F)
    if not np.all(np.isfinite(diagonal)) or np.any(0.0 > diagonal):
        raise ValueError(
            "stable_inverse: the Fisher diagonal must be finite "
            "and nonnegative.",
        )
    if not np.any(0.0 < diagonal):
        raise ValueError("stable_inverse: every parameter has zero information.")
    s = np.ones_like(diagonal)
    s[0.0 < diagonal] = 1.0/np.sqrt(diagonal[0.0 < diagonal])
    # eigenvalues w (ascending) and eigenvectors V (columns) of the scaled
    # matrix A = S F S, S = diag(s): s[:, None] is s as a column and
    # s[None, :] as a row, so F*s[:, None]*s[None, :] has entries
    # s_i F_ij s_j
    w, V = np.linalg.eigh(F*s[:, None]*s[None, :])
    # a Fisher matrix has no negative eigenvalue; one beyond round-off (more
    # negative than -rtol times the largest) means F is not a Fisher
    # matrix, and dropping it as a null direction would hide that
    if w.min() < -rtol*w.max():
        raise ValueError(
            "stable_inverse: the Fisher matrix has a negative "
            f"eigenvalue ({w.min():.3e} in the unit-diagonal "
            "scaling), so it is not positive semidefinite.",
        )
    # keep the directions above the cut, invert on them, undo the scaling.
    # With V_k, w_k the kept eigenvectors and eigenvalues, the pseudo-inverse
    # of A is V_k diag(1/w_k) V_k^T; since F = S^-1 A S^-1, the matching
    # inverse of F is S V_k diag(1/w_k) V_k^T S. keep is a boolean mask, and ~keep its
    # negation, which selects the dropped columns.
    keep = w > rtol*w.max()
    F_inv = (s[:, None]*V[:, keep]) @ np.diag(1.0/w[keep]) @ (V[:, keep].T*s[None, :])
    return F_inv, V[:, ~keep]
