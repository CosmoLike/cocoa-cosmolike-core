"""Measure how a covariance changes local parameter forecasts.

A data-vector derivative matrix has one row per retained observable and one
column per sampled parameter. With a fixed observable covariance C, its
Fisher information is J.T C^-1 J plus Gaussian-prior precision. Inverting
that information marginalizes all the other sampled parameters, including
nuisance parameters. The two-parameter Figure of Merit (FoM) is the inverse
square root of the determinant of the marginalized parameter covariance.

The two public functions consume arrays already produced by the survey and
Fisher drivers. They evaluate no physical model and write no files.
"""

import numpy as np
from scipy.linalg import solve_triangular

from cosmolike_notebook_utils import fisher as fisher_helpers


def _positive_covariance(matrix, label):
    """Check a covariance in unit-diagonal coordinates without repairing it.

    Scaling by its standard deviations makes the positive-definiteness test
    independent of observable units. The caller's matrix is not changed.

    Arguments:
      matrix = square covariance array, in the units of its coordinates.
      label  = name of the matrix for a failure message.

    Returns:
      owned float64 square array in its original units.

    Raises:
      ValueError for nonfinite, asymmetric or non-positive input.
    """
    values = np.asarray(matrix, dtype=np.float64)
    if 2 != values.ndim or 0 == values.shape[0] or values.shape[0] != values.shape[1]:
        raise ValueError(f"{label} must be a nonempty square matrix; got {values.shape}.")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{label} must be finite.")
    if not np.array_equal(values, values.T):
        raise ValueError(f"{label} must be exactly symmetric; check row ordering.")
    diagonal = np.diag(values)
    if np.any(0.0 >= diagonal):
        raise ValueError(f"{label} must have a positive diagonal.")
    standard_deviation = np.sqrt(diagonal)
    correlation_scale = np.outer(standard_deviation, standard_deviation)
    correlation = values / correlation_scale
    if not np.all(np.isfinite(correlation)):
        raise ValueError(f"{label} cannot be scaled to a finite correlation matrix.")
    try:
        np.linalg.cholesky(correlation)
    except np.linalg.LinAlgError as error:
        raise ValueError(f"{label} is not positive definite.") from error
    return np.array(values, copy=True)


def _parameter_covariance(
    fisher,  # full information including the Gaussian prior precision
    names,  # column labels in derivative order
):
    """Compute the marginalized covariance as a symmetric matrix product.

    With D the diagonal matrix of Fisher scales, write F = D L L^T D.
    Solving L Y = D^-1 gives F^-1 = Y^T Y. Each covariance of a parameter
    pair is then a single inner product. Solving separately for the two
    entries can give different roundoff errors for correlated parameters.

    Arguments:
      fisher = square information matrix in the original parameter units.
      names  = ordered parameter names.
    Returns:
      Parameter covariance in the same order.
    Raises:
      ValueError for asymmetric or unresolved Fisher information.
    """
    _, normalized, scales = fisher_helpers.resolved_fisher(
        fisher=fisher,
        names=names,
    )
    lower = np.linalg.cholesky(normalized)
    factor = solve_triangular(
        a=lower,
        b=np.diag(1.0 / scales),
        lower=True,
    )
    return factor.T @ factor


def _plane(parameter_covariance, first, second, label):
    """Extract and check the covariance of two marginalized parameters.

    A positive 2D plane has a positive determinant and supports a finite
    ellipse area. The scaled rank test also rejects a numerically unresolved
    ellipse instead of reporting a misleadingly large FoM.

    Arguments:
      parameter_covariance = full covariance of sampled parameters.
      first, second        = distinct integer parameter-column indices.
      label                = output target name.

    Returns:
      (2 by 2 float64 array, positive Python float FoM).

    Raises:
      ValueError for a non-positive or unresolved plane.
    """
    plane = parameter_covariance[np.ix_([first, second], [first, second])]
    plane, _, _ = fisher_helpers.resolved_fisher(
        fisher=plane,
        names=(label + ":0", label + ":1"),
    )
    sign, log_determinant = np.linalg.slogdet(plane)
    if 0.0 >= sign:
        raise ValueError(f"{label} marginalized covariance has no positive area.")
    figure_of_merit = float(np.exp(-0.5 * log_determinant))
    if not np.isfinite(figure_of_merit) or 0.0 >= figure_of_merit:
        raise ValueError(f"{label} Figure of Merit must be finite and positive.")
    return plane, figure_of_merit


def forecast_metrics(
    total,  # full survey covariance [nfull,nfull]
    rows,  # ordered full-survey indices of the active data-vector rows
    derivatives,  # mean derivatives [nactive,nparameter] in rows/names order
    names,  # parameter names in derivative-column order
    gaussian_width,  # Gaussian-prior widths in names order; NaN means no prior
):
    """Forecast marginalized errors and FoMs from one full covariance.

    The full covariance and its active principal submatrix must both pass a
    correlation-matrix Cholesky test. The shared Fisher helper solves against
    the active covariance and adds the same Gaussian priors as fisher.npz.
    The LCDM (As, Omega_m) forecast fixes both dark-energy coordinates by
    removing their Fisher rows and columns before inversion. A stored pair
    (w, w0pwa) maps to (w0, wa) by w0=w and wa=w0pwa-w.

    Arguments:
      total          = finite, exactly symmetric, positive definite full
                       covariance [nfull,nfull], in observable squared units.
      rows           = distinct integer indices [nactive] into the full row
                       order.
      derivatives    = finite Jacobian [nactive,nparameter], with rows in the
                       exact order supplied by rows and columns in names
                       order.
      names          = distinct nonempty strings; As_1e9 and omegam are
                       required.
      gaussian_width = [nparameter] Gaussian standard deviations in the
                       corresponding parameter units; NaN marks no Gaussian
                       prior.

    Returns:
      JSON-safe dict with positive FoMs, positive marginalized sigma by
      parameter name, and 2 by 2 marginal covariance for each FoM target.
      A matrix without dark-energy parameters has only As_Om_lcdm. When
      (w,w0pwa) is sampled, sigma also includes derived w0 and wa.

    Raises:
      ValueError for inconsistent dimensions, row order, invalid matrices,
      priors, missing target coordinates, or unresolved Fisher directions.
    """
    covariance = _positive_covariance(matrix=total, label="Full covariance")
    selected_rows = np.asarray(rows)
    if 1 != selected_rows.ndim or 0 == selected_rows.size:
        raise ValueError("Active rows must be a nonempty one-dimensional integer array.")
    if selected_rows.dtype.kind not in ("i", "u"):
        raise ValueError("Active rows must contain integers, not converted floats or bools.")
    if np.any(0 > selected_rows) or np.any(selected_rows >= covariance.shape[0]):
        raise ValueError("Active rows must index the full covariance.")
    if np.unique(selected_rows).size != selected_rows.size:
        raise ValueError("Active rows must be distinct and in derivative order.")
    ordered_names = list(names)
    if (not ordered_names or any(not isinstance(name, str) or not name for name in ordered_names)
            or len(set(ordered_names)) != len(ordered_names)):
        raise ValueError("Parameter names must be nonempty, distinct strings.")
    if "As_1e9" not in ordered_names or "omegam" not in ordered_names:
        raise ValueError("Parameter names must contain As_1e9 and omegam.")
    jacobian = np.asarray(derivatives, dtype=np.float64)
    expected_shape = (selected_rows.size, len(ordered_names))
    if jacobian.shape != expected_shape or not np.all(np.isfinite(jacobian)):
        raise ValueError(
            f"Derivatives must be finite with shape {expected_shape} in active row order; "
            f"got {jacobian.shape}."
        )
    widths = np.asarray(gaussian_width, dtype=np.float64)
    if widths.shape != (len(ordered_names),):
        raise ValueError("Gaussian prior widths must have one entry per parameter name.")
    priors = {}
    for index, name in enumerate(ordered_names):
        width = float(widths[index])
        if np.isnan(width):
            continue
        if not np.isfinite(width) or 0.0 >= width:
            raise ValueError(f"Gaussian prior width for {name} must be positive or NaN.")
        priors[name] = width

    dark_candidates = (("w0", "wa"), ("w", "wa"), ("w", "w0pwa"))
    dark_pair = None
    for candidate in dark_candidates:
        if candidate[0] in ordered_names and candidate[1] in ordered_names:
            dark_pair = candidate
            break
    dark_names = {"w0", "w", "wa", "w0pwa"}.intersection(ordered_names)
    if dark_names and (dark_pair is None or dark_names != set(dark_pair)):
        raise ValueError(
            f"Dark-energy names {sorted(dark_names)} must form exactly one "
            "(w0,wa), (w,wa), or (w,w0pwa) pair."
        )

    active_covariance = covariance[np.ix_(selected_rows, selected_rows)]
    _positive_covariance(matrix=active_covariance, label="Active covariance")
    information = fisher_helpers.fisher_matrix(
        derivatives=jacobian,
        names=ordered_names,
        covariance=active_covariance,
        priors=priors,
    )
    parameter_covariance = _parameter_covariance(
        fisher=information,
        names=ordered_names,
    )
    diagonal = np.diag(parameter_covariance)
    if np.any(0.0 >= diagonal) or not np.all(np.isfinite(diagonal)):
        raise ValueError("Marginalized parameter errors must be finite and positive.")
    sigma = {}
    for index, name in enumerate(ordered_names):
        sigma[name] = float(np.sqrt(diagonal[index]))

    amplitude_index = ordered_names.index("As_1e9")
    matter_index = ordered_names.index("omegam")
    fom = {}
    marginal = {}
    if dark_pair is not None:
        first_index = ordered_names.index(dark_pair[0])
        second_index = ordered_names.index(dark_pair[1])
        dark_plane, dark_fom = _plane(
            parameter_covariance=parameter_covariance,
            first=first_index,
            second=second_index,
            label="w0_wa",
        )
        if "w0pwa" == dark_pair[1]:
            projection = np.array([[1.0, 0.0], [-1.0, 1.0]])
            dark_plane = projection @ dark_plane @ projection.T
            dark_plane, dark_fom = _plane(
                parameter_covariance=dark_plane,
                first=0,
                second=1,
                label="w0_wa",
            )
            sigma["w0"] = sigma["w"]
            sigma["wa"] = float(np.sqrt(dark_plane[1, 1]))
        marginal["w0_wa"] = dark_plane.tolist()
        fom["w0_wa"] = dark_fom
        amplitude_plane, amplitude_fom = _plane(
            parameter_covariance=parameter_covariance,
            first=amplitude_index,
            second=matter_index,
            label="As_Om_w0wa",
        )
        marginal["As_Om_w0wa"] = amplitude_plane.tolist()
        fom["As_Om_w0wa"] = amplitude_fom
        kept = []
        for index, name in enumerate(ordered_names):
            if name not in dark_pair:
                kept.append(index)
        fixed_names = [ordered_names[index] for index in kept]
        fixed_information = information[np.ix_(kept, kept)]
        fixed_covariance = _parameter_covariance(
            fisher=fixed_information,
            names=fixed_names,
        )
        amplitude_index = fixed_names.index("As_1e9")
        matter_index = fixed_names.index("omegam")
        lcdm_plane, lcdm_fom = _plane(
            parameter_covariance=fixed_covariance,
            first=amplitude_index,
            second=matter_index,
            label="As_Om_lcdm",
        )
    else:
        lcdm_plane, lcdm_fom = _plane(
            parameter_covariance=parameter_covariance,
            first=amplitude_index,
            second=matter_index,
            label="As_Om_lcdm",
        )
    marginal["As_Om_lcdm"] = lcdm_plane.tolist()
    fom["As_Om_lcdm"] = lcdm_fom
    return {"fom": fom, "sigma": sigma, "marginal": marginal}


def metric_shifts(
    base,  # forecast_metrics output for the reference covariance
    other,  # forecast_metrics output for a comparison covariance
):
    """Compare another forecast with a fixed reference forecast.

    Scalar shifts are signed fractions, other/base - 1. For each target,
    the generalized covariance eigenvalues solve S_other v = lambda S_base v;
    they measure variance changes along common parameter directions, even
    when ellipse axes rotate. A 2 by 2 triangular solve suffices.

    Arguments:
      base, other = JSON-safe forecast_metrics dictionaries with matching
                    FoM, sigma, and marginal target keys.

    Returns:
      JSON-safe dict containing fractional fom and sigma shifts and sorted
      two-element generalized variance-ratio lists under modes.

    Raises:
      ValueError for mismatched keys, invalid scalars, or non-positive
      marginal planes.
    """
    result = {"fom": {}, "sigma": {}, "modes": {}}
    for section in ("fom", "sigma"):
        if section not in base or section not in other:
            raise ValueError(f"Both forecasts need a {section} section.")
        if set(base[section]) != set(other[section]):
            raise ValueError(f"Forecast {section} keys must match.")
        for name, reference_value in base[section].items():
            reference = float(reference_value)
            comparison = float(other[section][name])
            if (not np.isfinite(reference) or not np.isfinite(comparison)
                    or 0.0 >= reference or 0.0 >= comparison):
                raise ValueError(f"Forecast {section}.{name} must be finite and positive.")
            shift = comparison / reference - 1.0
            if not np.isfinite(shift):
                raise ValueError(f"Forecast {section}.{name} shift is not finite.")
            result[section][name] = float(shift)
    if "marginal" not in base or "marginal" not in other:
        raise ValueError("Both forecasts need marginal covariance planes.")
    if set(base["marginal"]) != set(other["marginal"]):
        raise ValueError("Forecast marginal target keys must match.")
    if set(base["marginal"]) != set(base["fom"]):
        raise ValueError("Marginal covariance targets must match FoM targets.")
    for target in base["marginal"]:
        reference_plane = _positive_covariance(
            matrix=base["marginal"][target],
            label=f"Reference {target} plane",
        )
        comparison_plane = _positive_covariance(
            matrix=other["marginal"][target],
            label=f"Comparison {target} plane",
        )
        if reference_plane.shape != (2, 2) or comparison_plane.shape != (2, 2):
            raise ValueError(f"{target} marginal covariances must be 2 by 2.")
        factor = np.linalg.cholesky(reference_plane)
        left_whitened = np.linalg.solve(factor, comparison_plane)
        whitened = np.linalg.solve(factor, left_whitened.T).T
        eigenvalues = np.linalg.eigvalsh(0.5 * (whitened + whitened.T))
        if not np.all(np.isfinite(eigenvalues)) or np.any(0.0 >= eigenvalues):
            raise ValueError(f"{target} generalized variance ratios must be positive.")
        result["modes"][target] = eigenvalues.tolist()
    return result
