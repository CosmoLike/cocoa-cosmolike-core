"""Turn survey covariance matrices into comparable parameter forecasts.

How to read this module
-----------------------

Read ``forecast_metrics`` and ``metric_shifts`` first for the Fisher algebra.
``inputs`` then fixes the cosmology and derivative stencil shared by every
covariance choice. The profile helpers build a numerical accuracy ladder;
``diagnostics`` compares its matrices with paired noise draws. ``main``
checks the resulting archives, and the final section tests direct density
projections. The same derivative matrix and active data-vector rows are used
throughout so a reported change comes from covariance, not a changed model.

Glossary: C is the observable covariance; J contains one prediction
derivative per sampled parameter; F = J^T C^-1 J plus prior precision is
Fisher information. The inverse of F estimates parameter covariance after
other parameters are marginalized. FoM (figure of merit) is inverse contour
area for a parameter pair. A profile is one set of numerical controls.
A receipt records settings and SHA-256 fingerprints of file bytes to reject
matrices computed from different inputs.

With Cocoa's Python environment active, from Cocoa run a focused example::

  cd external_modules/code/cosmolike_core
  python -m pytest -q shared_test_units/tests/test_covariance_and_fourier.py -k forecast
"""

import ast
from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
import json
import math
import argparse
import importlib
from time import perf_counter
import ctypes

import numpy as np
from scipy.linalg import solve_triangular
from cosmolike_notebook_utils import fisher as fisher_helpers, covariance as cov
from threadpoolctl import threadpool_limits
from cosmolike_notebook_utils.covariance.forecast import save_forecast
from scipy.stats import chi2
from scipy.special import spherical_jn

from .survey_reporting import load as load_survey_settings


# Measure how a covariance changes local parameter forecasts.
#
# A data-vector derivative matrix has one row per retained observable and one
# column per sampled parameter. With a fixed observable covariance C, its
# Fisher information is J.T C^-1 J plus Gaussian-prior precision. Inverting
# that information marginalizes all the other sampled parameters, including
# nuisance parameters. The two-parameter Figure of Merit (FoM) is the inverse
# square root of the determinant of the marginalized parameter covariance.
#
# The two public functions consume arrays already produced by the survey and
# Fisher drivers. They evaluate no physical model and write no files.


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
    # Reject a nonphysical covariance before its inverse can distort a forecast.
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
    # A NaN width means an uninformative prior; finite widths contribute
    # inverse variance to the matching Fisher diagonal.
    priors = {}
    for index, name in enumerate(ordered_names):
        width = float(widths[index])
        if np.isnan(width):
            continue
        if not np.isfinite(width) or 0.0 >= width:
            raise ValueError(f"Gaussian prior width for {name} must be positive or NaN.")
        priors[name] = width

    # Survey examples use one of three coordinate pairs for dark energy.
    # A partial or mixed pair would give an ambiguous contour transformation.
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

    # The derivatives contain only retained observables, so select the same
    # principal submatrix of C in the supplied row order before forming F.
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
            # The stored second coordinate is w0+wa. Apply wa=(w0+wa)-w0
            # to both covariance axes before reporting the (w0, wa) ellipse.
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
        # Fixing dark energy for the LCDM target removes its directions
        # before inversion; marginalizing them would give a wider contour.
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

    # Require matching target names before dividing scalar forecasts; missing targets
    # would make shifts incomparable.
    result = {"fom": {}, "sigma": {}, "modes": {}}
    for section in ("fom", "sigma"):
        if section not in base or section not in other:
            raise ValueError(f"Both forecasts need a {section} section.")
        if set(base[section]) != set(other[section]):
            raise ValueError(f"Forecast {section} keys must match.")

        # A signed ratio is meaningful only when both forecast values are finite and
        # positive.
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

    # The marginalized covariance planes must name exactly the same two-parameter FoM
    # targets.
    if "marginal" not in base or "marginal" not in other:
        raise ValueError("Both forecasts need marginal covariance planes.")
    if set(base["marginal"]) != set(other["marginal"]):
        raise ValueError("Forecast marginal target keys must match.")
    if set(base["marginal"]) != set(base["fom"]):
        raise ValueError("Marginal covariance targets must match FoM targets.")

    # Whiten each comparison plane with the reference Cholesky factor to measure
    # coordinate-independent variance ratios.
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

        # The generalized eigenvalues are positive variance ratios even when the ellipse
        # axes rotate.
        factor = np.linalg.cholesky(reference_plane)
        left_whitened = np.linalg.solve(factor, comparison_plane)
        whitened = np.linalg.solve(factor, left_whitened.T).T
        eigenvalues = np.linalg.eigvalsh(0.5 * (whitened + whitened.T))
        if not np.all(np.isfinite(eigenvalues)) or np.any(0.0 >= eigenvalues):
            raise ValueError(f"{target} generalized variance ratios must be positive.")
        result["modes"][target] = eigenvalues.tolist()
    return result


# Build fixed CPL derivative inputs for five survey covariance checks.
#
# Each survey's Evaluate configuration supplies its sampled cosmology and
# nuisance point. A five-point Fisher stencil differentiates the model vector
# there once; covariance refinements reuse those columns. The project declares
# the Evaluate example and likelihood whose rows match its covariance.
#
# The hard galaxy-amplitude prior is a maximum over lens bins. For positive
# primordial amplitude, that maximum is equivalent to one cut per lens bin.
# The shared Fisher driver needs those separate cuts to account for the
# bounded prior without assigning it false Gaussian curvature.


def _highest_controls(
    project,  # project folder whose check_fom_convergence.py owns the ladder
):
    """Read the project's declared second joint Fisher ladder rung.

    The FoM script is the owning source of its Highest controls. Reading the
    literal assignment avoids importing the script, whose top level loads a
    compiled interface and may import another project's same-named module.

    Arguments:
      project = project folder with tests/check_fom_convergence.py.

    Returns:
      (native controls, CAMB controls), copied dictionaries from rung 2.

    Raises:
      ValueError if the ladder is absent, nonliteral or incomplete.
    """
    # Read the declared joint rung so the comparison uses the survey's actual controls.
    source = Path(project) / "tests" / "check_fom_convergence.py"
    syntax = ast.parse(source.read_text(), filename=str(source))
    ladder = None
    for statement in syntax.body:
        if not isinstance(statement, ast.Assign):
            continue
        for target in statement.targets:
            if isinstance(target, ast.Name) and target.id == "JOINT_LADDER":
                ladder = ast.literal_eval(statement.value)
    if not isinstance(ladder, list) or len(ladder) < 2:
        raise ValueError(f"{source} must declare at least two literal joint rungs.")
    native_controls, camb_controls = ladder[1]
    if (not isinstance(native_controls, dict) or not isinstance(camb_controls, dict)
            or set(native_controls) != {
                "accuracyboost", "integration_accuracy", "nonlimber_accuracyboost"
            } or set(camb_controls) != {"AccuracyBoost", "k_per_logint"}):
        raise ValueError(f"{source} second joint rung must declare all Highest controls.")
    return dict(native_controls), dict(camb_controls)


def inputs(
    project,  # project folder, one of CASES
):
    """Return the resolved Highest Fisher inputs and their fixed center.

    survey_accuracy.configuration resolves the Evaluate YAML together with
    the target likelihood class. The second joint rung of that project's
    check_fom_convergence.py supplies Highest: global native boost three,
    integration level two, non-Limber radial multiplier 32, and CAMB boost
    three with 75 transfer samples per log interval. Both early-exit
    tolerances are zero throughout the stencils.

    Arguments:
      project = Path of a survey project with a derivative_case declaration.

    Returns:
      (model_input, center, steps): a resolved Cobaya input without sampler,
      sampled fiducial {name: float}, and absolute finite-difference step
      overrides {name: float}. An empty steps dict selects the shared
      Fisher one-step rule. No model is initialized and no file is written.

    Raises:
      ValueError if the survey, center, route, priors or accuracy controls
      differ from the declared fixed-covariance forecast.
    """
    from cobaya.parameterization import Parameterization

    from .fisher import declared_amplitude_bias_cuts, separate_amplitude_cuts
    from .survey_driver import Case, configuration

    project = Path(project)
    declarations = load_survey_settings(
        project=project,
        required=("derivative_case",),
    )
    example, probe = declarations["derivative_case"]
    case = Case(example=example, probe=probe, reference="3x2pt")
    model_input = deepcopy(configuration(project=project, case=case))
    center = model_input.pop("sampler")["evaluate"]["override"]
    center = {name: float(value) for name, value in center.items()}
    model_input.pop("output", None)
    sampled = set(Parameterization(model_input["params"]).sampled_params())
    if set(center) != sampled or not np.all(np.isfinite(list(center.values()))):
        raise ValueError(f"{project.name} Evaluate center must name every sampled parameter.")
    if center.get("w") != -1.0 or center.get("w0pwa") != -1.0:
        raise ValueError(f"{project.name} derivatives require w=w0pwa=-1.")
    if model_input["params"]["mnu"]["value"] != 0.06:
        raise ValueError(f"{project.name} derivatives require mnu=0.06 eV.")
    name, = model_input["likelihood"]
    if name != f"{project.name}.{probe}":
        raise ValueError(f"Expected {project.name}.{probe}; got {name}.")
    options = model_input["likelihood"][name]
    if options["use_emulator"] != 0 or options["non_linear_emul"] != 2:
        raise ValueError("Covariance derivatives require the CAMB + HMCode2020 route.")
    if options["IA_model"] != 0:
        raise ValueError("Covariance derivatives require the NLA likelihood.")
    camb = model_input["theory"]["camb"]["extra_args"]
    if (camb["halofit_version"] != "mead2020" or camb["nnu"] != 3.046
            or camb["standard_neutrino_neff"] != 3.046):
        raise ValueError("Covariance derivatives require HMCode2020 and N_eff=3.046.")

    priors = model_input.get("prior", {})
    if set(priors) != {"emulator_omegabh2_cap", "amplitude_cut"}:
        raise ValueError(f"Unexpected external prior names: {sorted(priors)}.")
    if model_input["params"]["As_1e9"]["prior"]["min"] <= 0.0:
        raise ValueError("Separate amplitude cuts require As_1e9 > 0 throughout its prior.")
    cuts = separate_amplitude_cuts(expression=priors["amplitude_cut"])
    del priors["emulator_omegabh2_cap"]
    del priors["amplitude_cut"]
    priors.update(cuts)
    # The shared Fisher helper validates that the declared cuts match the
    # model's complete external-prior set before any stencil evaluation.
    if set(declared_amplitude_bias_cuts(priors)) != set(cuts):
        raise ValueError("Separated amplitude cuts do not match the Fisher declarations.")

    native_controls, camb_controls = _highest_controls(project=project)
    ordinary_boost = float(options["accuracyboost"])
    ordinary_integration = abs(int(options["integration_accuracy"]))
    ordinary_radial = float(options["nonlimber_accuracyboost"])
    ordinary_camb = float(camb["AccuracyBoost"])
    ordinary_transfer = int(camb["k_per_logint"])
    options.update(native_controls)
    camb.update(camb_controls)
    options["nonlimber_tolerance_gg"] = 0.0
    options["nonlimber_tolerance_gs"] = 0.0
    if (options["accuracyboost"] < ordinary_boost
            or options["integration_accuracy"] < ordinary_integration
            or options["nonlimber_accuracyboost"] < ordinary_radial
            or camb["AccuracyBoost"] < ordinary_camb
            or camb["k_per_logint"] < ordinary_transfer):
        raise ValueError("Highest settings must refine the ordinary survey calculation.")
    steps = {}
    return model_input, center, steps


def instantiate(
    settings,  # resolved Cobaya input from inputs(project)
    center,  # sampled fiducial values, from the same inputs call
    precision_reader,  # zero-argument native precision reader for this probe
    native,  # compiled survey interface module
):
    """Build one model and read its matched precision, mask and vector.

    A direct model evaluation installs the native likelihood state. The
    cluster likelihood reads its joint precision, mask and vector;
    other likelihoods read the optical 3x2pt state. Native early exits
    must remain zero, so finite-difference stencils use a fixed multipole
    range. The caller closes the returned model after the derivative run.

    Arguments:
      settings         = Cobaya input returned by inputs, with one
                         likelihood.
      center           = complete sampled parameter dictionary for that
                         input.
      precision_reader = zero-argument callable returning the current masked
                         precision in native full-row order.
      native           = compiled cosmolike_<project>_interface module.

    Returns:
      (model, likelihood, precision, mask, readback), matching the LSST
      Fisher instantiate contract. Precision is [n,n], mask/vector [n],
      and readback records controls actually adopted by the model and
      SHA-256 fingerprints of the native data-vector rows.

    Raises:
      ValueError for a nonfinite center, mismatched native dimensions,
      different runtime controls, or nonzero early-exit tolerances.
      On failure the model is closed before the error propagates.
    """
    # Close a partially initialized model if any precision or mask readback fails.
    from .common import make_model

    if not callable(precision_reader):
        raise ValueError("The precision reader must be callable.")
    name, = settings["likelihood"]
    project_name = name.split(".", 1)[0]
    model = make_model(settings)
    try:
        likelihood = model.likelihood[name]
        for option, expected in settings["likelihood"][name].items():
            if option in ("params", "type", "stop_at_error", "version"):
                continue
            if getattr(likelihood, option) != expected:
                raise ValueError(f"Instantiated likelihood differs at {option}.")
        posterior = model.logposterior(params_values=center, cached=False)
        if not np.isfinite(posterior.logpost):
            raise ValueError("The Fisher fiducial log posterior is nonfinite.")
        early_exit = tuple(native.get_nonlimber_tolerance())
        if early_exit != (0.0, 0.0):
            raise ValueError(f"Native derivative early exits must be zero; got {early_exit}.")
        # Copy native buffers before another call can replace their backing storage.
        cluster = bool(getattr(likelihood, "has_clusters", False))
        if cluster:
            mask = np.asarray(native.get_mask_cluster()).copy()
            vector = np.asarray(native.compute_data_vector_cluster_masked()).copy()
        else:
            mask = np.asarray(native.get_mask()).copy()
            vector = np.asarray(native.compute_data_vector_masked()).copy()
        precision = np.asarray(precision_reader(), dtype=np.float64).copy()
        if (mask.ndim != 1 or vector.shape != mask.shape
                or precision.shape != (mask.size, mask.size)
                or not np.isfinite(precision).all() or not np.isfinite(vector).all()
                or not np.all(np.isin(mask, (0, 1)))):
            raise ValueError(
                f"{project_name} Fisher precision, mask and vector must share "
                "the native full-row layout."
            )
        # Fingerprints tie the report to the exact precision and active rows read here.
        likelihood_readback = {}
        for option in settings["likelihood"][name]:
            if option not in ("params", "type", "stop_at_error", "version"):
                likelihood_readback[option] = getattr(likelihood, option)
        readback = {
            "likelihood": likelihood_readback,
            "camb": dict(settings["theory"]["camb"]["extra_args"]),
            "native_early_exit": list(early_exit),
            "precision_shape": list(precision.shape),
            "precision_sha256": sha256(precision.tobytes()).hexdigest(),
            "mask_sha256": sha256(mask.tobytes()).hexdigest(),
            "vector_sha256": sha256(vector.tobytes()).hexdigest(),
            "native_layout": "cluster" if cluster else "optical_3x2pt",
            "requested_openmp": int(os.environ["OMP_NUM_THREADS"]),
        }
        return model, likelihood, precision, mask, readback
    except Exception:
        model.close()
        raise


# Project-boundary checks for the shared galaxy/shear covariance forecast.
#
# Each project supplies its compiled interface and thin survey adapter. These
# checks exercise the real catalog files with a small measured subset: one
# cosmology is initialized once, and the checks then compare repeated
# assemblies of that fixed initialized forecast - the notebook call against
# the production call, and one against eight OpenMP threads - plus component
# sums, matrix properties, dimensions and saved metadata. They do not vary
# cosmology or nuisance parameters, so they say nothing about cache behavior
# under parameter changes, and nothing about integration convergence.
# Independent component references live in the LSST covariance tests.


def check_project_forecast(interface, survey, expected_sizes, directory):
    """Check a project's inputs, two measurement spaces and saved metadata.

    Arguments:
        interface      = compiled project module with covariance bindings.
        survey         = project adapter with configuration, initialize and
                         compute.
        expected_sizes = (real, Fourier) full measured vector lengths.
        directory      = temporary output directory supplied by the calling
                         test.
    Returns:
        Nothing; assertions report a violated contract to pytest.
    Side effects:
        Runs CAMB once, replaces this process's cosmology/nuisance state,
        exercises one and eight OpenMP threads and writes temporary archives.
        No likelihood matrix, mask or reference snapshot is read or changed.
    """
    settings = survey.configuration(accuracy_boost=1)
    # The shared halo-mass panels (halo_mass_edges) cover the whole sigma(M) table
    # of the C code, from 1e-40 to 1e17 Msun/h; edges are ln(M/[Msun/h]).
    assert settings["lnm_edges"][0] == np.log(1.e-40)
    assert settings["lnm_edges"][-1] == np.log(1.e17)
    nlens = len(settings["lens_density_arcmin2"])
    nsource = len(settings["source_density_arcmin2"])
    full_rows = cov.observable_rows(
        nlens=nlens, nsource=nsource,
        excluded_gammat=settings["excluded_gammat"],
    )
    assert len(full_rows)*(len(settings["theta_edges_arcmin"])-1) == expected_sizes[0]
    # Fourier space has no xi- rows (probe ID 1): shear has one E-mode spectrum per pair.
    nfourier = np.count_nonzero(full_rows[:, 0] != 1)
    assert nfourier*len(settings["band_first"]) == expected_sizes[1]
    assert len(settings["sigma_e_component"]) == nsource

    # Scientific bins must stay fixed when only numerical accuracy changes.
    # Otherwise a comparison would mix numerical error with a new observable.
    refined = survey.configuration(accuracy_boost=2)
    assert settings["power_refinement"] == 8
    assert refined["power_refinement"] == 16
    for key in ("band_first", "band_last", "theta_edges_arcmin", "lnm_edges"):
        np.testing.assert_array_equal(settings[key], refined[key])
    # Table refinement must leave the GSL rule fixed. Only the independent
    # integration level advances radial, mass and angular quadrature.
    integrated = survey.configuration(integration_accuracy=1)
    for key in ("radial_nquad", "angle_nquad", "halo_mass_nquad", "tree_nquad"):
        assert refined[key] == settings[key]
        assert settings[key] == 96
        assert integrated[key] == 128
    assert len(refined["ng_ell"]) > len(settings["ng_ell"])

    # Use each real redshift distribution and the project's noise inputs,
    # while reducing the multipole range, the quadrature and the measured bins
    # (two angular bins, two bands) for this assembly check. These settings
    # are deliberately not an inference-accuracy prescription.
    settings.update({
        "ell_max": 160,
        "ng_ell": np.geomspace(2.5, 160.5, 12)-0.5,
        "mask_ell_max": 128,
        "radial_nquad": 64,
        "angle_nquad": 64,
        "nwindow": 1025,
        "halo_mass_nquad": 64,
        "tree_nquad": 64,
        "tree_npanel": 16,
        "response_step": 0.005,
        "theta_edges_arcmin": np.array([15.0, 45.0, 120.0]),
        "band_first": np.array([20, 60], dtype=np.int32),
        "band_last": np.array([59, 160], dtype=np.int32),
    })
    # Select one retained row of shear (probe 0), galaxy-galaxy lensing (2) and
    # clustering (3), the probes of both spaces; three rows of two bins give the
    # 6 x 6 matrices below. A project's measured-pair cuts can exclude the first
    # lens paired with the first source, as in Roman KL.
    selected_rows = []
    for probe in (0, 2, 3):
        candidates = full_rows[full_rows[:, 0] == probe]
        selected_rows.append(candidates[0])
    rows = np.ascontiguousarray(selected_rows, dtype=np.int32)

    # Serial BLAS prevents matrix diagnostics from nesting another thread
    # team inside the explicitly controlled CosmoLike OpenMP calculation.
    with threadpool_limits(limits=1, user_api="blas"):
        survey.initialize(interface=interface, settings=settings)
        for space in ("real", "fourier"):
            previous = None
            for threads in (1, 8):
                interface.set_omp_threads(n=threads)
                result = survey.compute(
                    interface=interface, settings=settings,
                    space=space, rows=rows,
                )
                # The CLI bypasses Armadillo, but it must use the same C
                # calculation and return identical physical axes and values.
                production = survey.compute(
                    interface=interface, settings=settings, space=space,
                    rows=rows, backend=interface.covariance,
                )
                for name in ("gaussian", "ssc", "cng", "total", "signal"):
                    np.testing.assert_array_equal(production[name], result[name])
                for component in ("gaussian", "ssc", "cng", "total"):
                    matrix = result[component]
                    assert matrix.shape == (6, 6)
                    assert np.all(np.isfinite(matrix))
                    np.testing.assert_array_equal(matrix, matrix.T)
                    # The uint64 view reads each float64 as its raw 64-bit pattern:
                    # one and eight OpenMP threads must agree bit for bit.
                    if previous is not None:
                        np.testing.assert_array_equal(
                            matrix.view(np.uint64),
                            previous[component].view(np.uint64),
                        )
                np.testing.assert_allclose(
                    result["total"],
                    result["gaussian"]+result["ssc"]+result["cng"],
                    rtol=2.e-15, atol=0.0,
                )
                assert cov.covariance_modes(result["total"])["positive_definite"]
                previous = result

            filename = directory/f"{space}.npz"
            save_forecast(result=result, filename=filename)
            with np.load(file=filename, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["total"], result["total"])
                np.testing.assert_array_equal(saved["rows"], rows)
                metadata = json.loads(str(saved["settings_json"]))
                assert metadata["space"] == space
                assert metadata["lens_file"] == settings["lens_file"]
                assert metadata["source_file"] == settings["source_file"]
                assert metadata["area_deg2"] == settings["area_deg2"]
                np.testing.assert_array_equal(metadata["ng_ell"], settings["ng_ell"])


# Compare survey accuracy profiles with fixed derivatives and shared noise.
#
# The survey supplies the endpoint choices. This module resolves their
# numerical grids and writes advisory comparisons. Production covariance
# defaults and the likelihood's covariance file stay untouched.


NAMES = ("mcmc", "midpoint", "postprocessing")
HALO = ("halo_128", "halo_256")


def archived_angular(output_root, probe, *, table1):
    """Read the angular level that entered a pinned covariance source.

    Older Table 1 records used all CAMB controls from the high candidate.
    When the scan measures separate postprocessing levels, use its saved
    choice for Table 1. A pin on the high candidate still uses high.
    """
    path = output_root / probe / "results.json"
    record = json.loads(path.read_text())
    if table1 and "post_candidate_settings" in record:
        return record["post_controls"]["camb"]["lAccuracyBoost"]
    return record["candidate_settings"]["high"]["camb"]["lAccuracyBoost"]


def table1_selection(
    accuracy,  # project's w0wa accuracy driver
    table1_setting,  # project's Table 1 selection function
    output_root,  # data_vector/w0wa_accuracy folder
    probe,  # likelihood probe, such as 3x2pt
    info=None,  # checked Cobaya input, or None to read it here
    likelihood=None,  # checked likelihood name, paired with info
):
    """Reconstruct a Table 1 postprocessing setting from its project driver.

    Arguments:
      accuracy       = the project's w0wa accuracy driver.
      table1_setting = its Table 1 selection function.
      output_root    = data_vector/w0wa_accuracy folder.
      probe          = likelihood probe, such as 3x2pt.
      info           = checked Cobaya input, or None to read it here.
      likelihood     = checked likelihood name, paired with info.

    Returns:
      (info, likelihood name, postprocessing setting, row label, canonical SHA-256).
    Raises:
      ValueError if exactly one checked input is supplied.
    """
    # Resolve the postprocessing rung from the same probe configuration used by the scan.
    if (info is None) != (likelihood is None):
        raise ValueError("Provide both the checked input and likelihood name")
    if info is None:
        info, likelihood = accuracy.configuration(probe=probe)
    ladder, _ = accuracy.candidates(
        info=info,
        like=likelihood,
        probe=probe,
    )
    post, label = table1_setting(
        probe=probe,
        ladder=ladder,
        output_root=output_root,
    )
    post["camb"]["lAccuracyBoost"] = archived_angular(
        output_root=output_root, probe=probe, table1=True,
    )
    # The archived high row determines which options were recorded.
    # Keep the full setting for the calculation and shorten only the
    # copy that is compared with the historical Table 1 record.
    archive = json.loads((output_root / probe / "results.json").read_text())
    recorded = archive["candidate_settings"]["high"]["likelihood"]
    comparison = _table1_comparison(
        baseline=info["likelihood"][likelihood],
        post=post,
        recorded=recorded,
    )
    return info, likelihood, post, label, accuracy.canonical(comparison)


def _table1_comparison(baseline, post, recorded):
    """Reproduce the recorded cold-matter convention without changing the run.

    Arguments:
      baseline = current MCMC likelihood settings.
      post = postprocessing settings, including CAMB and the likelihood.
      recorded = likelihood settings of the archived high row.

    Returns:
      The full setting for current records. A record from before the
      cold-power switch always included that power table. Only an explicit
      False at both endpoints can reproduce that convention.
    """
    key = "skip_unused_cb_power"
    if key in recorded:
        return post
    if baseline.get(key) is not False or post["likelihood"].get(key) is not False:
        raise ValueError("The archived Table 1 requires the full cold-power table")
    native = dict(post["likelihood"])
    del native[key]
    return {**post, "likelihood": native}


def table1_controls(
    native,  # resolved likelihood settings at one endpoint
    camb,  # resolved CAMB extra arguments at the same endpoint
    error_message="Verify the 3x2pt CAMB model, neutrino and lensing settings",
):
    """Read covariance controls from a checked CAMB 3x2pt configuration.

    Arguments:
      native        = resolved likelihood settings at this endpoint.
      camb          = resolved CAMB extra arguments at this endpoint.
      error_message = project wording for a CAMB settings mismatch.

    Returns:
      The eight numerical controls shared with the covariance calculation.
    Raises:
      ValueError if the model, neutrino or lensing choices differ.
    """
    # Hold CAMB physics fixed while extracting the numerical controls for Table 1.
    if ("mead2020" != camb["halofit_version"]
            or 3.046 != camb["nnu"]
            or 3.046 != camb["standard_neutrino_neff"]
            or 1 != camb["lens_potential_accuracy"]):
        raise ValueError(error_message)
    return {
        "accuracyboost": native["accuracyboost"],
        "lmax": native["lmax"],
        "lmax_nonlimber": native["lmax_nonlimber"],
        "nonlimber_accuracyboost": native["nonlimber_accuracyboost"],
        "kmax_boltzmann": native["kmax_boltzmann"],
        "AccuracyBoost": camb["AccuracyBoost"],
        "k_per_logint": camb["k_per_logint"],
        "kmax": camb["kmax"],
    }


def table1_profiles(
    start,  # controls of the MCMC endpoint
    end,  # controls of the postprocessing endpoint
    expected,  # pinned (MCMC, postprocessing) value per control
    midpoint_nonlimber,  # survey's inclusive midpoint cutoff
    detailed_error,  # whether the mismatch message includes observed values
):
    """Assemble three covariance profiles and two halo refinements.

    The likelihood's exclusive non-Limber cap is carried as a control;
    the caller supplies the survey's covariance midpoint convention.
    The halo refinements reuse the postprocessing row exactly.

    Arguments:
      start              = MCMC endpoint controls.
      end                = postprocessing endpoint controls.
      expected           = pinned (MCMC, postprocessing) pair per control.
      midpoint_nonlimber = survey's inclusive midpoint cutoff.
      detailed_error     = whether a mismatch names observed values.

    Returns:
      Five controls in reporting order.
    Raises:
      ValueError if either endpoint differs from its pinned pair.
    """
    middle = {}
    for key, pair in expected.items():
        values = start[key], end[key]
        if values != pair:
            if detailed_error:
                raise ValueError(f"3x2pt {key} endpoints {values} differ from {pair}")
            raise ValueError(f"3x2pt {key} endpoints differ from {pair}")
        middle[key] = (start[key] + end[key]) / 2
    middle["lmax_nonlimber"] = midpoint_nonlimber

    result = {
        "mcmc": start,
        "midpoint": middle,
        "postprocessing": end,
    }
    for level, row in enumerate(result.values(), start=1):
        row["integration_accuracy_limber"] = level
        row["lmax"] = int(row["lmax"])
        row["k_per_logint"] = int(row["k_per_logint"])
        requested = row["kmax_boltzmann"] * row["accuracyboost"]
        row["effective_kmax"] = max(row["kmax"], requested)
        # The native radial factor is rounded up to a power of two.
        factor = row["accuracyboost"] * row["nonlimber_accuracyboost"]
        radial = 1
        while radial < factor:
            radial *= 2
        row["radial_boost"] = radial
    result["halo_128"] = dict(end, integration_accuracy_halo=1)
    result["halo_256"] = dict(end, integration_accuracy_halo=2)
    return result


def trial_names(records):
    """Order the three profiles and any additional halo trials.

    Arguments:
      records = mapping keyed by trial name.
    Returns:
      Tuple of three or five names in reporting order.
    Raises:
      ValueError if a profile is missing, the halo pair is incomplete
      or a name is unknown.
    """
    if set(records) == set(NAMES):
        return NAMES
    if set(records) == set(NAMES + HALO):
        return NAMES + HALO
    raise ValueError(f"Incomplete covariance profile set: {list(records)}")


def comparison_pairs(records):
    """Share the Postprocessing row between the two comparisons.

    Arguments:
      records = mapping keyed by the names accepted by trial_names.
    Returns:
      List of (source, target) pairs, three per ladder.
    Raises:
      ValueError for an incomplete or unknown trial set.
    """
    pairs = [
        ("mcmc", "midpoint"),
        ("mcmc", "postprocessing"),
        ("midpoint", "postprocessing"),
    ]
    if trial_names(records) == NAMES + HALO:
        pairs.extend([
            ("postprocessing", "halo_128"),
            ("halo_128", "halo_256"),
            ("postprocessing", "halo_256"),
        ])
    return pairs


def check_halo_controls(trials):
    """Check that the additional trials vary only halo integration.

    Arguments:
      trials = resolved controls for all three or five matrices.
    Returns:
      None. The three-profile comparison has no separate halo trials.
    Raises:
      ValueError for an incomplete trial set, incorrect quadrature orders
      or a change outside the halo nodes, tree panels and level metadata.
    """
    # Only halo quadrature may change across these trials; other changes confound the test.
    if trial_names(trials) == NAMES:
        return
    baseline = trials["postprocessing"]
    for level, name in enumerate(("postprocessing", *HALO)):
        trial = trials[name]
        nodes = (96, 128, 256)[level]
        expected = dict(baseline)
        expected.update(
            integration_accuracy_halo=level,
            halo_mass_nquad=nodes,
            radial_nquad=nodes,
            tree_nquad=nodes,
            tree_npanel=20 + level,
        )
        if level:
            expected["accuracy_parameters"] = dict(
                baseline["accuracy_parameters"], integration_accuracy_halo=level,
            )
        if trial != expected:
            wrong = [key for key in expected if trial.get(key) != expected[key]]
            raise ValueError(f"{name} does not isolate halo quadrature: {wrong}")


def assigned_trials(
    profiles,  # numerical inputs by trial name
    rank,  # zero-based MPI rank
    size,  # number of ranks in this matrix step
):
    """Give the most expensive halo integral its own rank when possible.

    Arguments:
      profiles = three profiles, optionally with the two halo trials.
      rank     = rank index from zero through size minus one.
      size     = number of ranks, at most the number of trials.
    Returns:
      Tuple of matrix names this rank builds in sequence.
    Raises:
      ValueError for invalid ranks or an incomplete trial set.
    """
    names = trial_names(profiles)
    if not 0 <= rank < size <= len(names):
        raise ValueError("Use at most one rank per covariance profile")
    schedule = tuple(reversed(names))
    if size > 1 and names == NAMES + HALO:
        if rank == 0:
            return schedule[:1]
        # Rank zero owns the first job. Cycle the rest over ranks 1 to size-1.
        workers = size - 1
        return schedule[rank::workers]
    return schedule[rank::size]


def _measured_endpoint(
    native,  # resolved likelihood options after applying this case's overrides
    camb,  # matching CAMB extra arguments
    measured,  # data-vector diagnostic's recorded numerical controls
    fourier,  # fixed covariance cutoffs and distance factor, or None in real space
):
    """Check the recorded calculation against its recipe and return the shared controls."""
    # A measured endpoint must retain the CAMB route and the declared physics.
    if (camb["halofit_version"] != "mead2020" or camb["nnu"] != 3.046
            or camb["standard_neutrino_neff"] != 3.046
            or camb["lens_potential_accuracy"] != 1):
        raise ValueError("Verify the CAMB nonlinear, neutrino and lensing settings")
    if native["non_linear_emul"] != 2 or native["use_emulator"] != 0:
        raise ValueError("The covariance comparison requires the CAMB route")

    expected = dict(native)
    expected.update(
        AccuracyBoost=camb["AccuracyBoost"],
        k_per_logint=camb["k_per_logint"],
        requested_kmax=camb["kmax"],
        effective_kmax=max(camb["kmax"], native["kmax_boltzmann"] * native["accuracyboost"]),
    )
    required = (
        "accuracyboost", "integration_accuracy", "kmax_boltzmann",
        "nonlimber_accuracyboost", "lmax_nonlimber", "AccuracyBoost",
        "k_per_logint", "requested_kmax", "effective_kmax",
    )
    for key in required:
        if key not in measured:
            raise ValueError(f"Missing measured control {key}")
    for key, value in measured.items():
        if expected.get(key) != value:
            raise ValueError(f"Measured {key}={value} differs from the input {expected.get(key)}")

    return {
        "accuracyboost": native["accuracyboost"],
        "pk_z_refinement": native["pk_z_refinement"],
        "lmax": native["lmax"] if fourier is None else fourier[0],
        "lmax_nonlimber": native["lmax_nonlimber"],
        "nonlimber_accuracyboost": native["nonlimber_accuracyboost"],
        "kmax_boltzmann": native["kmax_boltzmann"],
        "AccuracyBoost": camb["AccuracyBoost"],
        "k_per_logint": camb["k_per_logint"],
        "kmax": camb["kmax"],
    }


def measured_profiles(
    project,  # survey root, with its own tests/ and covariance/ folders
    example,  # index of the matching MCMC YAML
    likelihood,  # expected likelihood class, without the survey prefix
    dataset,  # measurement descriptor of that likelihood
    post_case,  # tested native selection combined with raised controls
    pk_z_refinement,  # additional refinement of the native power redshift grid
    fourier,  # (ell_max, inclusive non-Limber cutoff, distance factor) or None
):
    """Read the survey's MCMC baseline and its combined accuracy measurement.

    Verify the recorded inputs for each endpoint. Reuse the same transfer
    range and table controls without importing the likelihood's individual
    quadrature rules. One shared positive rule covers all Gaussian pairs.
    Fourier band edges and the covariance's all-pairs correction range stay
    fixed even when the likelihood uses separate projection methods.

    Return the five controls in reporting order. An out-of-date or
    mismatched measurement stops the run before any derivatives are
    evaluated.
    """
    from cobaya.input import update_info
    from cobaya.yaml import yaml_load_file
    from .baseline_yamls import yaml_path

    source = yaml_path(
        tests_dir=project / "tests",
        relative=f"mcmc/EXAMPLE_MCMC{example}.yaml",
    )
    info = update_info(yaml_load_file(source))
    name, = info["likelihood"]
    record = project / "tests/data_vector/figures/accuracy_diagnostic/diagnostic.json"
    diagnostic = json.loads(record.read_text())
    if name != f"{project.name}.{likelihood}" or diagnostic["likelihood"] != name:
        raise ValueError(f"Check the likelihood in {source} and {record}")
    if diagnostic["native_scan_choice"]["high_controls_case_name"] != post_case:
        raise ValueError(f"The combined accuracy case changed in {record}")

    native = info["likelihood"][name]
    camb = info["theory"]["camb"]["extra_args"]
    recorded = diagnostic["ordinary_configuration"]["likelihood"][name]
    for config in (native, recorded):
        if config["data_file"] != dataset or config["pk_z_refinement"] != pk_z_refinement:
            raise ValueError(f"Check the dataset and power grid for {name}")

    start = _measured_endpoint(
        native=native, camb=camb, fourier=fourier,
        measured=diagnostic["results"]["ordinary"]["actual_controls"],
    )
    changes = diagnostic["case_overrides"][post_case]
    end = _measured_endpoint(
        native=dict(native, **changes["likelihood"]),
        camb=dict(camb, **changes["camb"]),
        fourier=fourier,
        measured=diagnostic["results"][post_case]["actual_controls"],
    )

    return endpoint_profiles(
        start=start,
        end=end,
        pk_z_refinement=pk_z_refinement,
        fourier=fourier,
    )


def endpoint_profiles(
    start,  # ordinary numerical controls
    end,  # postprocessing controls from the same physical model
    pk_z_refinement,  # integer power grid multiplier at the midpoint
    fourier=None,  # fixed Fourier integration limits, if applicable
):
    """Construct the common three numerical trials and two halo refinements.

    Arguments:
      start, end = numerical inputs for the two endpoint calculations.
      pk_z_refinement = midpoint redshift grid multiplier.
      fourier = optional fixed projection limits for a Fourier survey.
    Returns: five trial dictionaries in display order.
    Raises: ValueError for different controls at the two endpoints.
    """
    if set(start) != set(end):
        raise ValueError("Provide the same numerical controls at both endpoints.")
    middle = {}
    for key in start:
        middle[key] = (start[key] + end[key]) / 2
    # The core table multiplier and multipole cutoffs take whole numbers.
    for key in ("accuracyboost", "lmax", "lmax_nonlimber", "k_per_logint"):
        middle[key] = math.ceil(middle[key])
    middle["pk_z_refinement"] = pk_z_refinement

    result = {"mcmc": start, "midpoint": middle, "postprocessing": end}
    for level, row in enumerate(result.values(), start=1):
        row["integration_accuracy_limber"] = level
        requested = row["kmax_boltzmann"] * row["accuracyboost"]
        row["effective_kmax"] = max(row["kmax"], requested)
        if fourier is None:
            factor = row["accuracyboost"] * row["nonlimber_accuracyboost"]
            radial = 1
            while radial < factor:
                radial *= 2
            row["radial_boost"] = radial
        else:
            row["nonlimber_lmax"] = fourier[1]
            row["radial_boost"] = fourier[2]

    result["halo_128"] = dict(end, integration_accuracy_halo=1)
    result["halo_256"] = dict(end, integration_accuracy_halo=2)
    return result


def _anchored_grid(
    original,  # production multipoles, including both ends
    cutoff,  # final signal cutoff in this profile
):
    """Retain production nodes through the cutoff or append complete log cells.

    Arguments:
      original = one-dimensional array uniform in log(ell + 1/2).
      cutoff   = final signal multipole to cover.
    Returns:
      Multipoles through the first node at or above the cutoff.
    """
    from cosmolike_notebook_utils.covariance.kernels import non_gaussian_multipoles

    grid = original
    if cutoff > original[-1]:
        step = np.log((original[-1] + 0.5) / (original[0] + 0.5)) / (len(original) - 1)
        extra = int(np.ceil(np.log((cutoff + 0.5) / (original[-1] + 0.5)) / step))
        appended = (original[-1] + 0.5) * np.exp(step * np.arange(1, extra + 1)) - 0.5
        grid = np.concatenate((original, appended))
    return non_gaussian_multipoles(samples=grid, ell_max=cutoff)


def resolve(
    original,  # production configuration returned by the survey
    profile,  # numerical settings of one data-vector profile
):
    """Resolve one covariance without multiplying the data-vector cutoffs twice.

    Arguments:
      original = survey configuration with production geometry and noise.
      profile  = requested controls including the combined CAMB range.
    Returns:
      A new settings dictionary. Only the CAMB and numerical controls vary.
    """
    # Keep the survey Fourier grid fixed when applying covariance-only refinements.
    from cosmolike_notebook_utils.covariance.kernels import covariance_accuracy

    parameters = dict(original["accuracy_parameters"])
    if "integration_accuracy_halo" in profile:
        parameters["integration_accuracy_halo"] = profile["integration_accuracy_halo"]
    if "nonlimber_lmax" in profile:
        if (profile["nonlimber_lmax"] != original["nonlimber_lmax"]
                or profile["lmax"] != original["ell_max"]
                or profile["radial_boost"] != parameters["nonlimber_accuracyboost"]):
            raise ValueError("The Fourier covariance grid differs from the declared survey grid")
    parameters.update(
        integration_accuracy_limber=profile["integration_accuracy_limber"],
        core_accuracyboost=profile["accuracyboost"],
        nonlimber_accuracyboost=profile["radial_boost"],
        ell_max=profile["lmax"],
        nonlimber_lmax=profile.get("nonlimber_lmax", profile["lmax_nonlimber"] - 1),
    )
    trial = dict(original)
    trial.update(covariance_accuracy(accuracy_boost=1, **parameters))
    trial["ng_ell"] = _anchored_grid(
        original=original["ng_ell"],
        cutoff=trial["ell_max"],
    )
    cosmology = dict(original["cosmology"])
    cosmology.update(
        AccuracyBoost=1.0,
        explicit_accuracy=True,
        CLAccuracyBoost=profile["accuracyboost"],
        CAMBAccuracyBoost=profile["AccuracyBoost"],
        k_per_logint=profile["k_per_logint"],
        kmax=profile["effective_kmax"],
        lens_potential_accuracy=1.0,
    )
    if "pk_z_refinement" in profile:
        cosmology["pk_z_refinement"] = profile["pk_z_refinement"]
    if "lAccuracyBoost" in profile:
        cosmology["lAccuracyBoost"] = profile["lAccuracyBoost"]
    trial["cosmology"] = cosmology
    return trial


def controls(settings):
    """Collect the resolved inputs that must agree in the plan and saved matrix.

    Arguments:
      settings = resolved covariance configuration, live or archived.
    Returns:
      JSON-compatible numerical controls without the per-call CAMB receipt.
    """

    # Keep the resolved numerical controls together so a saved matrix can be tied to its
    # plan.
    fields = (
        "accuracy_boost",
        "accuracy_parameters",
        "integration_accuracy",
        "integration_accuracy_limber",
        "limber_nquad",
        "radial_nquad",
        "halo_mass_nquad",
        "tree_nquad",
        "tree_npanel",
        "angle_nquad",
        "core_accuracyboost",
        "power_refinement",

        # The remaining fields fix multipole limits and output-response behavior.
        "ell_max",
        "nonlimber_lmax",
        "nonlimber_nchi",
        "mask_ell_max",
        "nwindow",
        "response_step",
        "gaussian",
    )

    # Copy only the listed controls; the archived record must not inherit unrelated
    # settings.
    record = {}
    for key in fields:
        record[key] = settings[key]

    # The shared integration level supplies the halo value when no separate halo level is set.
    record["integration_accuracy_halo"] = settings.get(
        "integration_accuracy_halo", settings["integration_accuracy"]
    )

    # Convert array and cosmology values to stable, serializable receipt fields.
    record["ng_ell"] = np.asarray(settings["ng_ell"]).tolist()
    record["cosmology"] = dict(settings["cosmology"])
    record["cosmology"].pop("accuracy_record", None)
    return record


def check_camb(settings):
    """Check the transfer range, sampling, lensing and physical model CAMB used.

    Arguments:
      settings = initialized profile, including the actual CAMB readback.
    Raises:
      ValueError if any required readback is missing or inconsistent.
    """
    cosmology = settings["cosmology"]
    actual = cosmology.get("accuracy_record", {})
    expected = {
        "AccuracyBoost": cosmology["CAMBAccuracyBoost"],
        "k_per_logint": cosmology["k_per_logint"],
        "kmax": cosmology["kmax"],
        "max_eta_k": 18000.0,
        "halofit_version": cosmology["halofit_version"],
    }
    if "lAccuracyBoost" in cosmology:
        expected["lAccuracyBoost"] = cosmology["lAccuracyBoost"]
    for key, value in expected.items():
        if actual.get(key) != value:
            raise ValueError(f"CAMB {key} is {actual.get(key)}, expected {value}")
    if not np.isclose(actual.get("nnu", np.nan), 3.046, rtol=0, atol=1.e-12):
        raise ValueError(f"CAMB N_eff is {actual.get('nnu')}, expected 3.046")


def report(
    run,  # directory of this calculation
    metrics,  # Fisher metrics for each covariance
    components,  # full matrices, indexed by profile then term
    timing,  # initialization and construction time by profile
    fixed,  # checked derivative archive
):
    """Write forecast differences and paired fixed-truth diagnostics.

    Arguments:
      run        = run directory.
      metrics    = FoMs, standard deviations and marginalized planes.
      components = G, SSC, cNG and total matrices for each profile.
      timing     = per-profile elapsed times in seconds.
      fixed      = derivative columns, priors, parameter and row ordering.
    Returns:
      Zero for valid inputs. Accuracy differences are advisory.
    Side effects:
      Write convergence.json, convergence.tsv and convergence.md and print a table.
    """

    # The same saved derivative columns and covariance components underlie every profile
    # comparison.
    names = trial_names(metrics)
    comparisons = {}

    # Record signed forecast changes and the largest absolute FoM shift for each profile
    # pair.
    for source, target in comparison_pairs(metrics):
        shifts = metric_shifts(base=metrics[source], other=metrics[target])
        shifts["largest_percent"] = -1.0
        for target_name, change in shifts["fom"].items():
            percent = abs(100 * change)
            if percent > shifts["largest_percent"]:
                shifts["largest_target"] = target_name
                shifts["largest_percent"] = percent
        comparisons[source + "__" + target] = shifts

    # Paired fixed-truth noise separates goodness-of-fit changes from derivative
    # changes.
    noise = diagnostics(
        components=components,
        rows=np.array(fixed["layout"]["covariance_rows"]),
        derivatives=fixed["derivatives"],
        names=fixed["names"],
        gaussian_width=fixed["gaussian_width"],
    )
    result = {
        "advisory": True,
        "derivatives": fixed["sha256"],
        "metrics": metrics,
        "comparisons": comparisons,
        "timing": timing,
        "diagnostics": noise,
    }

    # Compare matrix construction times with the same Postprocessing reference.
    relative_time = {}
    for name in names:
        elapsed = timing[name]["matrix_s"]
        if not np.isfinite(elapsed) or elapsed <= 0:
            raise ValueError(f"Invalid construction time for {name}: {elapsed}")
        relative_time[name] = timing["postprocessing"]["matrix_s"] / elapsed
    result["postprocessing_time_over_profile_time"] = relative_time

    # Save the complete machine-readable result before formatting the human tables.
    text = json.dumps(result, indent=2, allow_nan=False)
    (run / "convergence.json").write_text(text + "\n")
    targets = list(metrics["postprocessing"]["fom"])
    headings = [
        "profile",
        *targets,
        "setup_s",
        "matrix_s",
        "post_time/profile_time",
        "mean_chi2",
        "PTE<0.05",
        "PTE<0.01",
    ]

    # Use one row per profile with the same targets, times and PTE rejection fractions.
    table = [headings]
    print("  Advisory comparison    fixed derivatives and paired Gaussian noise")
    for name in names:
        score = noise["originals"][name]["gof"]
        row = [name]
        for target in targets:
            row.append(metrics[name]["fom"][target])
        row.extend([
            timing[name]["setup_s"],
            timing[name]["matrix_s"],
            relative_time[name],
            score["chi2"]["mean"],
            score["rejection_fraction"]["0.05"],
            score["rejection_fraction"]["0.01"],
        ])
        table.append(row)

    # Write tab-separated and Markdown versions from the same table rows.
    tsv = []
    markdown = [
        "# Covariance accuracy",
        "",
        "These test times include concurrent work when MPI ranks run together.",
        "The paired noise uses the Postprocessing covariance at fixed truth.",
        "",
    ]
    for index, row in enumerate(table):
        tsv.append("\t".join(map(str, row)))
        cells = []
        for value in row:
            cells.append(value if isinstance(value, str) else f"{value:.6g}")
        print("  " + "\t".join(cells))
        markdown.append("| " + " | ".join(cells) + " |")
        if 0 == index:
            markdown.append("| " + " | ".join(["---"] * len(cells)) + " |")

    # Signed percentages preserve which profile raises or lowers each FoM.
    markdown.extend(["", "## Signed FoM changes", ""])
    for pair, shift in comparisons.items():
        source, target = pair.split("__")
        if target == "halo_128":
            label = "Halo quadrature at fixed Postprocessing settings (96, 128, 256)"
            markdown.extend(["## " + label, ""])
            print("  " + label)
        values = []
        for label, fraction in shift["fom"].items():
            values.append(f"{label} {100 * fraction:+.4g}%")
        line = f"{source} to {target}   " + "   ".join(values)
        markdown.extend([line, ""])
        print(f"  {line}   largest |change| {shift['largest_percent']:.4g}%"
              f" ({shift['largest_target']})")

    # Unavailable component swaps remain explicit rather than appearing as passing
    # comparisons.
    for name, swap in noise["swaps"].items():
        if "invalid" == swap["status"]:
            print(f"  Unavailable component comparison {name}    {swap['reason']}")
            markdown.append(f"- {name} unavailable because {swap['reason']}")
    (run / "convergence.tsv").write_text("\n".join(tsv) + "\n")
    (run / "convergence.md").write_text("\n".join(markdown) + "\n")
    return 0


# Compare covariance choices with paired fixed-truth Gaussian residuals.
#
# Postprocessing is the fixed observable covariance used to draw noise around
# one unchanged model prediction. Each candidate inverse covariance evaluates
# the same residuals, with no parameter fitting or degrees-of-freedom
# subtraction. Its chi-square survival probability is the probability to
# exceed that statistic under a chi-square law with one degree of freedom per
# retained observable. Replacing one saved component in the Postprocessing
# total identifies cancellations without inverting an isolated component.
#
# The public function reads in-memory matrices and writes no files.


_TERMS = ("total", "gaussian", "ssc", "cng")
_SWAP_TERMS = ("gaussian", "ssc", "cng")
# These are observed-PTE decision levels, not covariance-accuracy tolerances.
_DECISION_LEVELS = (0.05, 0.01)
# The endpoints resolve both decision tails and the central PTE distribution.
_HISTOGRAM_EDGES = (0.0, 0.01, 0.05, 0.10, 0.20, 0.40, 0.60,
                    0.80, 0.90, 0.95, 0.99, 1.0)
_QUANTILES = (0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99)
# A batch bounds the triangular-solve workspace for 959 retained rows.
_MOCK_BATCH = 256


def _crossings(first_pte, second_pte):
    """Count paired decisions in both directions at each PTE cutoff.

    Both arrays refer to the same Gaussian residuals. A decision changes
    only when their rejection flags differ for a particular residual.

    Arguments:
      first_pte  = first candidate's PTE values [n_mocks].
      second_pte = second candidate's PTE values [n_mocks].

    Returns:
      JSON-safe mapping by cutoff, with directional counts and fractions.
    """
    result = {}
    n_mocks = first_pte.size
    for cutoff in _DECISION_LEVELS:
        first_reject = first_pte < cutoff
        second_reject = second_pte < cutoff
        first_only = int(np.count_nonzero(first_reject & ~second_reject))
        second_only = int(np.count_nonzero(~first_reject & second_reject))
        result[f"{cutoff:.2f}"] = {
            "first_reject_second_accept_count": first_only,
            "first_reject_second_accept_fraction": first_only / n_mocks,
            "first_accept_second_reject_count": second_only,
            "first_accept_second_reject_fraction": second_only / n_mocks,
        }
    return result


def _mock_statistics(candidate, truth_factor, n_mocks, seed, reference):
    """Measure chi-square and PTE on reproducible paired noise batches.

    Every call restarts the same generator and uses the same batch sizes, so
    one mock index denotes one residual across all candidates. The reference
    quadratic form is the squared length of its standard-normal draw.

    Arguments:
      candidate    = positive definite retained covariance [n_rows,n_rows].
      truth_factor = lower Cholesky factor of retained Postprocessing truth.
      n_mocks      = positive number of noise realizations.
      seed         = nonnegative generator seed.
      reference    = whether candidate is exactly the truth covariance.

    Returns:
      (JSON-safe statistic mapping, PTE array [n_mocks]). No file is written.
    """

    # Every candidate restarts the same generator so mock index i denotes the same
    # underlying noise draw.
    n_rows = truth_factor.shape[0]
    candidate_factor = None
    if not reference:
        candidate_factor = np.linalg.cholesky(candidate)
    generator = np.random.default_rng(seed)
    chi_square = np.empty(n_mocks, dtype=np.float64)

    # Bound each batch to avoid retaining all mock vectors in memory at once.
    for start in range(0, n_mocks, _MOCK_BATCH):
        stop = min(start + _MOCK_BATCH, n_mocks)
        standard_noise = generator.standard_normal((n_rows, stop - start))

        # The truth covariance needs no triangular solve: its standard-normal draw is
        # already whitened.
        if reference:
            whitened = standard_noise
        else:
            residual = truth_factor @ standard_noise
            whitened = solve_triangular(
                candidate_factor,
                residual,
                lower=True,
                check_finite=False,
            )
        chi_square[start:stop] = np.sum(whitened * whitened, axis=0)
    if not np.all(np.isfinite(chi_square)):
        raise ValueError(
            "Mock chi-square values must be finite; check covariance conditioning."
        )

    # Convert quadratic distances to PTEs using the retained number of rows as chi-
    # square degrees of freedom.
    pte = chi2.sf(chi_square, df=n_rows)
    histogram, edges = np.histogram(pte, bins=_HISTOGRAM_EDGES)
    quantiles = np.quantile(pte, q=_QUANTILES)

    # Use fixed quantile and decision levels so candidates are compared on identical
    # summaries.
    quantile_record = {}
    for level, value in zip(_QUANTILES, quantiles):
        quantile_record[f"{level:.2f}"] = float(value)
    rejection_fraction = {}
    for cutoff in _DECISION_LEVELS:
        rejection_fraction[f"{cutoff:.2f}"] = float(np.mean(pte < cutoff))
    record = {
        "chi2": {
            "mean": float(np.mean(chi_square)),
            "variance": float(np.var(chi_square)),
        },
        "pte": {
            "mean": float(np.mean(pte)),
            "variance": float(np.var(pte)),
            "quantiles": quantile_record,
            "histogram_edges": edges.tolist(),
            "histogram_counts": histogram.tolist(),
        },
        "rejection_fraction": rejection_fraction,
    }
    return record, pte


def diagnostics(
    components,
    rows,
    derivatives,
    names,
    gaussian_width,
    n_mocks=10000,
    seed=137,
):
    """Evaluate the original covariances and one-component replacements.

    The full input matrices have already passed the survey driver's row,
    component-sum and positivity checks. This function checks retained
    positivity before each inverse solve. An indefinite mixed total is
    recorded as invalid, while all valid endpoints remain available.
    Forecasts for mixed totals reuse the shared Fisher calculation, and
    their signed shifts use the Postprocessing forecast as reference.

    Arguments:
      components     = three standard profiles and optional halo trials. Each
                       maps total, gaussian, ssc and cng to full covariance
                       matrices [n_full,n_full], in observable squared units.
      rows           = retained full-matrix indices [n_rows] in the same
                       order as the derivative rows.
      derivatives    = model Jacobian [n_rows,n_parameter].
      names          = parameter names [n_parameter] in column order.
      gaussian_width = prior standard deviations [n_parameter]; NaN means
                       no Gaussian prior.
      n_mocks        = positive number of paired Gaussian draws
                       (default: 10000).
      seed           = nonnegative integer random seed (default: 137).

    Returns:
      JSON-safe mapping with original goodness-of-fit statistics, pairwise
      decision changes, and swap records. A valid swap has forecast,
      shifts and goodness-of-fit; an invalid one has a reason and nulls.
      All PTE statistics use n_rows degrees of freedom.

    Raises:
      ValueError for malformed inputs, invalid original totals or a failed
      Fisher forecast. No input is changed and no file is written.
    """
    if (isinstance(n_mocks, (bool, np.bool_))
            or not isinstance(n_mocks, (int, np.integer))):
        raise ValueError(f"n_mocks must be a positive integer; got {n_mocks!r}.")
    if 1 > n_mocks:
        raise ValueError(f"n_mocks must be a positive integer; got {n_mocks!r}.")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be a nonnegative integer; got {seed!r}.")
    if 0 > seed:
        raise ValueError(f"seed must be a nonnegative integer; got {seed!r}.")
    if not hasattr(components, "keys"):
        raise ValueError("Components must be a mapping of covariance profiles.")
    profiles = trial_names(components)
    for profile in profiles:
        terms = components[profile]
        if not hasattr(terms, "keys") or set(terms) != set(_TERMS):
            raise ValueError(f"{profile} must contain exactly {_TERMS} covariance terms.")
    for profile in HALO:
        if profile in components and not np.array_equal(
            components[profile]["gaussian"], components["postprocessing"]["gaussian"]
        ):
            raise ValueError(f"{profile} changed the fixed Gaussian covariance")

    # Draw all residuals from one postprocessing covariance. Reusing their
    # seed across candidates makes changes attributable to the candidate C.
    reference_total = components["postprocessing"]["total"]
    reference_forecast = forecast_metrics(
        total=reference_total,
        rows=rows,
        derivatives=derivatives,
        names=names,
        gaussian_width=gaussian_width,
    )
    retained_rows = np.asarray(rows)
    reference_active = np.asarray(reference_total)[np.ix_(retained_rows, retained_rows)]
    truth_factor = np.linalg.cholesky(reference_active)
    result = {
        "truth": "postprocessing",
        "n_mocks": int(n_mocks),
        "seed": int(seed),
        "degrees_of_freedom": int(retained_rows.size),
        "expected_truth_chi2": {
            "mean": int(retained_rows.size),
            "variance": int(2 * retained_rows.size),
        },
        "originals": {},
        "original_pairs": {},
        "swaps": {},
    }
    # First score each unmodified covariance against the same residuals.
    original_pte = {}
    for profile in profiles:
        full = _positive_covariance(
            matrix=components[profile]["total"],
            label=f"{profile} full covariance",
        )
        if full.shape != np.asarray(reference_total).shape:
            raise ValueError(
                f"{profile} total has shape {full.shape}; all totals must match "
                f"Postprocessing shape {np.asarray(reference_total).shape}."
            )
        active = full[np.ix_(retained_rows, retained_rows)]
        active = _positive_covariance(
            matrix=active,
            label=f"{profile} retained covariance",
        )
        gof, pte = _mock_statistics(
            candidate=active,
            truth_factor=truth_factor,
            n_mocks=n_mocks,
            seed=seed,
            reference="postprocessing" == profile,
        )
        result["originals"][profile] = {"gof": gof}
        original_pte[profile] = pte

    truth_pte = original_pte["postprocessing"]
    for profile in profiles:
        gof = result["originals"][profile]["gof"]
        gof["crossings_vs_truth"] = _crossings(
            first_pte=truth_pte,
            second_pte=original_pte[profile],
        )
    for first, second in comparison_pairs(components):
        result["original_pairs"][f"{first}__{second}"] = _crossings(
            first_pte=original_pte[first],
            second_pte=original_pte[second],
        )

    # Replace one component at a time in the postprocessing total. Inverting
    # an isolated SSC or cNG term would not describe a physical full C.
    reference_full = np.asarray(reference_total, dtype=np.float64)
    for source in profiles:
        if source == "postprocessing":
            continue
        for term in _SWAP_TERMS:
            if source in HALO and term == "gaussian":
                continue
            label = f"{term}_from_{source}"
            source_term = np.asarray(components[source][term], dtype=np.float64)
            reference_term = np.asarray(components["postprocessing"][term],
                                        dtype=np.float64)
            if (source_term.shape != reference_full.shape
                    or reference_term.shape != reference_full.shape):
                raise ValueError(
                    f"{label} component shapes must match total shape "
                    f"{reference_full.shape}; got {source_term.shape} and "
                    f"{reference_term.shape}."
                )
            mixed = reference_full - reference_term + source_term
            try:
                mixed = _positive_covariance(
                    matrix=mixed,
                    label=f"{label} full covariance",
                )
                active = mixed[np.ix_(retained_rows, retained_rows)]
                active = _positive_covariance(
                    matrix=active,
                    label=f"{label} retained covariance",
                )
            except ValueError as error:
                # Two valid endpoints can produce an indefinite mixed matrix.
                # Keep that refusal in the report without losing other swaps.
                result["swaps"][label] = {
                    "component": term,
                    "source": source,
                    "status": "invalid",
                    "reason": str(error),
                    "forecast": None,
                    "shifts": None,
                    "gof": None,
                }
                continue
            forecast = forecast_metrics(
                total=mixed,
                rows=rows,
                derivatives=derivatives,
                names=names,
                gaussian_width=gaussian_width,
            )
            shifts = metric_shifts(base=reference_forecast, other=forecast)
            gof, pte = _mock_statistics(
                candidate=active,
                truth_factor=truth_factor,
                n_mocks=n_mocks,
                seed=seed,
                reference=False,
            )
            gof["crossings_vs_truth"] = _crossings(
                first_pte=truth_pte,
                second_pte=pte,
            )
            result["swaps"][label] = {
                "component": term,
                "source": source,
                "status": "valid",
                "forecast": forecast,
                "shifts": shifts,
                "gof": gof,
            }
    return result


# Measure covariance sensitivity with one fixed set of data-vector derivatives.
#
# Each candidate covariance gives parameter widths and figures of merit
# with one fixed set of data-vector derivatives. A survey can supply three
# profiles with optional halo quadrature trials. Other surveys use the four-trial
# screen for convergence in quadrature and interpolation. Both paths
# reject inconsistent components, layouts and nonpositive total matrices.
#
# main() runs the comparison for one project and writes its records into
# the project's covariance test output folder.


# The two single-control trials separate quadrature error from interpolation.
TRIALS = {"default": (1, 0), "quadrature": (1, 1), "tables": (2, 0), "both": (2, 1)}
LIMIT = 0.01


def _encode(item):
    """Convert numerical arrays, scalars and paths to JSON values. Reject other types."""
    if isinstance(item, np.ndarray):
        return item.tolist()
    if isinstance(item, np.generic):
        return item.item()
    if isinstance(item, Path):
        return str(item)
    raise TypeError(f"Cannot record {type(item)}")


def _save(
    path,  # JSON record inside this run
    record,  # numerical inputs or results
):
    """Write the numerical record as JSON. Refuse unsupported or nonfinite values."""
    text = json.dumps(record, indent=2, default=_encode, allow_nan=False)
    path.write_text(text + "\n")


def _fingerprint(settings):
    """Return a stable digest of resolved settings, rejecting nonfinite values."""
    text = json.dumps(settings, sort_keys=True, default=_encode, allow_nan=False)
    return sha256(text.encode()).hexdigest()


def _hash(path):
    """Return the SHA-256 digest of the complete file at path."""
    digest = sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _dataset_hashes(dataset):
    """Follow the same relative file names as the data-vector likelihood.

    Arguments:
      dataset = resolved path to the survey's .dataset file.
    Returns:
      Content hashes of the dataset, scale cuts and Fisher inputs.
    """
    from getdist import IniFile

    ini = IniFile(str(dataset))
    hashes = {"dataset": _hash(dataset)}
    for key in (
        "mask_file",
        "data_file",
        "cov_file",
        "nz_lens_file",
        "nz_source_file",
    ):
        hashes[key] = _hash(Path(ini.relativeFileName(key)))
    for key in ("nz_lens_modes_file", "nz_source_modes_file", "cluster_area_file"):
        if ini.params.get(key):
            hashes[key] = _hash(Path(ini.relativeFileName(key)))
    if "nz_cluster_file" in ini.params:
        # A joint mask can inherit its catalog and bin definitions through DEFAULT.
        hashes["nz_cluster_file"] = _hash(Path(ini.relativeFileName("nz_cluster_file")))
        hashes["resolved_dataset"] = _fingerprint(ini.params)
    return hashes


def _covariance_settings(
    original,  # resolved production settings
    trial,  # fixed key in TRIALS
):
    """Resolve one numerical trial from the original production controls.

    The input contains the unboosted settings. Apply the requested boost
    once and replace the quadrature level. Return a new settings dictionary
    without changing the cosmology, survey geometry or Gaussian model."""
    from cosmolike_notebook_utils.covariance.kernels import covariance_accuracy

    boost, level = TRIALS[trial]
    parameters = dict(original["accuracy_parameters"])
    parameters["integration_accuracy"] = level
    result = dict(original)
    result.update(covariance_accuracy(accuracy_boost=boost, **parameters))
    return result


def _rows(
    lenses,  # lens-bin count
    sources,  # source-bin count
    ggl,  # ordered list of observed lens-source pairs
    space,  # real or fourier
):
    """Construct probe and field IDs independently of the covariance generator."""
    rows = []
    for signal in ((0, 1) if space == "real" else (0,)):
        for i in range(sources):
            for j in range(i, sources):
                rows.append((signal, lenses + i, lenses + j))
    for i, j in ggl:
        rows.append((2, i, j + lenses))
    for i in range(lenses):
        rows.append((3, i, i))
    return np.array(rows, dtype=np.int32)


def _layout(
    ci,  # initialized likelihood extension
    like,  # survey likelihood
    space,  # native measurement space
    settings,  # resolved covariance inputs
):
    """Map the likelihood mask to covariance indices by observable and bin."""
    if "cluster_ytransform" in settings:
        return _cluster_layout(ci=ci, like=like, settings=settings)
    nlens = like.lens_ntomo
    nsource = like.source_ntomo
    pairs = np.asarray(ci.get_gs_redshift_bins())
    if (pairs.ndim != 2 or pairs.shape[1] != 2 or not np.isfinite(pairs).all()
            or not np.array_equal(pairs, pairs.astype(int))):
        raise ValueError("Invalid native galaxy–shear bin order")
    native = _rows(lenses=nlens, sources=nsource, ggl=pairs.astype(int), space=space)
    n_l = len(settings["lens_density_arcmin2"])
    n_s = len(settings["source_density_arcmin2"])
    excluded = set(map(tuple, settings["excluded_gammat"]))
    included = []
    for lens in range(n_l):
        for source in range(n_s):
            if (lens, source) not in excluded:
                included.append((lens, source))
    measured = _rows(lenses=n_l, sources=n_s, ggl=included, space=space)
    if space == "real":
        count = int(like.ntheta)
        if getattr(like, "has_clusters", False):
            # A simulated optical subset can use the joint data vector
            # and its precision. Reject any active cluster row below.
            sizes = ci.compute_data_vector_cluster_sizes()
        else:
            sizes = ci.compute_data_vector_3x2pt_real_sizes()
        native_edges = np.geomspace(like.theta_min_arcmin, like.theta_max_arcmin, count + 1)
        edges = np.array(settings["theta_edges_arcmin"])
        np.testing.assert_allclose(native_edges[:len(edges)], edges, rtol=1.e-10, atol=0)
        bins = len(edges) - 1
        centers = np.sqrt(edges[:-1] * edges[1:])
    else:
        sizes = ci.compute_data_vector_3x2pt_fourier_sizes()
        count = len(ci.get_binning_fourier_space())
        bins = len(settings["band_first"])
        centers = np.sqrt(settings["band_first"] * settings["band_last"])
        if count != bins:
            raise ValueError("Fourier covariance and likelihood have different band counts")
        low = getattr(like, "l_min", getattr(like, "lmin", None))
        high = getattr(like, "l_max", getattr(like, "lmax", None))
        bounds = np.geomspace(low, high, count + 1)
        np.testing.assert_allclose(ci.get_binning_fourier_space(),
                                   np.sqrt(bounds[:-1] * bounds[1:]), rtol=1.e-10)
        rounded = np.rint(np.geomspace(low, high + 1, count + 1)).astype(int)
        np.testing.assert_array_equal(settings["band_first"], rounded[:-1])
        np.testing.assert_array_equal(settings["band_last"], rounded[1:] - 1)
    lengths = []
    for signals in ((0, 1), (2,), (3,)):
        lengths.append(int(np.isin(native[:, 0], signals).sum()) * count)
    if list(sizes[:3]) != lengths:
        raise ValueError(f"Likelihood block sizes {sizes} disagree with layout {lengths}")
    if getattr(like, "has_clusters", False):
        mask = np.asarray(ci.get_mask_cluster())
    else:
        mask = np.asarray(ci.get_mask())
    if (mask.ndim != 1 or len(mask) != sum(sizes) or not np.isin(mask, [0, 1]).all()
            or np.any(mask[sum(lengths):])):
        raise ValueError("The covariance lacks an active data-vector block")
    lookup = {}
    for i, (probe, first, second) in enumerate(measured):
        # Source IDs in each survey start after that survey's lens bins.
        key = (probe, first - n_l if probe < 2 else first,
               second - n_l if probe < 3 else second)
        lookup[key] = i
    mapping = []
    for row in np.flatnonzero(mask):
        observable, angular = divmod(int(row), count)
        probe, first, second = native[observable]
        key = (probe, first - nlens if probe < 2 else first,
               second - nlens if probe < 3 else second)
        if key not in lookup or angular >= bins:
            raise ValueError(f"Retained row {row} ({key}, bin {angular}) lacks a covariance")
        mapping.append(lookup[key] * bins + angular)
    if not mapping or len(set(mapping)) != len(mapping):
        raise ValueError("The retained covariance indices must be distinct and nonempty")
    return {
        "native_rows": np.flatnonzero(mask).tolist(),
        "covariance_rows": list(map(int, mapping)),
        "observables": measured.tolist(),
        "coordinate": centers.tolist(),
        "size": int(len(measured) * bins),
        "space": space,
    }


def _check_cluster_order(
    table,  # covariance probe and field indices, before angular bin expansion
    bins,  # angular bins per correlation
    nlens,  # lens samples
    nsource,  # source samples
    ncluster,  # cluster redshift samples
    nrichness,  # richness bins per cluster redshift
    pairs,  # native ordered GS, CG and CS redshift pairs
    sizes,  # lengths of the seven native blocks
    starts,  # full-vector position of the first entry of each block
):
    """Check bin identities before interpreting the cluster mask by position.

    Arguments: table and dimensions describe the covariance. Pairs, sizes
      and starts come independently from the likelihood.
    Returns: None when each retained index has the same meaning on both sides.
    Raises: AssertionError for a mismatched order or block boundary.
    """
    ncount = ncluster * nrichness
    source_start = nlens + ncount
    rows = table["rows"]
    # A galaxy and a cluster can both be the first leg of tangential shear.
    # The second leg distinguishes cluster-galaxy from cluster-cluster rows.
    gs = rows[(2 == rows[:, 0]) & (rows[:, 1] < nlens), 1:].copy()
    gs[:, 1] -= source_start
    cg = rows[(3 == rows[:, 0]) & (rows[:, 1] >= nlens) & (rows[:, 2] < nlens), 1:]
    cs = rows[(2 == rows[:, 0]) & (rows[:, 1] >= nlens), 1:]
    np.testing.assert_array_equal(pairs["gs"], gs, err_msg="Galaxy-source pair order")
    for block, entries in (("cg", cg), ("cs", cs)):
        # The native redshift order expands into consecutive richness bins.
        expanded = np.repeat(pairs[block], nrichness, axis=0)
        expanded[:, 0] = nlens + expanded[:, 0] * nrichness
        expanded[:, 0] += np.tile(np.arange(nrichness), len(pairs[block]))
        if "cs" == block:
            expanded[:, 1] += source_start
        np.testing.assert_array_equal(entries, expanded, err_msg=f"{block} pair order")

    expected = np.array([
        nsource * (nsource + 1) * bins,
        len(gs) * bins,
        nlens * bins,
        len(cg) * bins,
        ncount,
        ncluster * nrichness * (nrichness + 1) // 2 * bins,
        len(cs) * bins,
    ])
    np.testing.assert_array_equal(sizes, expected)
    np.testing.assert_array_equal(starts, np.cumsum(np.r_[0, expected[:-1]]))


def _cluster_layout(
    ci,  # cluster wrapper
    like,  # joint likelihood
    settings,  # survey settings with count and lensing definitions
):
    """Match count and correlation positions to the native cluster mask.

    Compare the native starts and sizes with the survey ordering. Return
    full-vector positions and positions after removal of the last localized
    lensing bins. Reject a retained null row or a changed count ordering."""
    # Match cluster rows to the likelihood binning before building the masked layout.
    from cosmolike_notebook_utils.covariance.forecast_cluster import observable_layout

    bins = like.ntheta
    edges = np.geomspace(like.theta_min_arcmin, like.theta_max_arcmin, bins + 1)
    np.testing.assert_allclose(settings["theta_edges_arcmin"], edges, rtol=1.e-12)
    np.testing.assert_array_equal(settings["cg_lens_bin"], like.cg_lens_bins)
    np.testing.assert_array_equal(settings["cluster_richness_edges"], like.richness_edges)
    table = observable_layout(
        nlens=like.lens_ntomo,
        nsource=like.source_ntomo,
        ncluster_z=like.cluster_ntomo,
        nrichness=len(like.richness_edges) - 1,
        cg_lens_bin=like.cg_lens_bins,
        nbin=bins,
        excluded_gammat=settings["excluded_gammat"],
    )
    sizes = np.asarray(ci.compute_data_vector_cluster_sizes(), dtype=int)
    starts = np.asarray(ci.compute_data_vector_cluster_starts(), dtype=int)
    mask = np.asarray(ci.get_mask_cluster())
    _check_cluster_order(
        table=table,
        bins=bins,
        nlens=len(settings["lens_density_arcmin2"]),
        nsource=len(settings["source_density_arcmin2"]),
        ncluster=len(settings["cluster_redshift_edges"]) - 1,
        nrichness=len(settings["cluster_richness_edges"]) - 1,
        pairs={
            "gs": ci.get_gs_redshift_bins(),
            "cg": ci.get_cg_redshift_bins(),
            "cs": ci.get_cs_redshift_bins(),
        },
        sizes=sizes,
        starts=starts,
    )
    if not np.isin(mask, [0, 1]).all() or mask.size != sum(sizes):
        raise ValueError("Cluster mask and native blocks disagree")
    counts = np.arange(starts[4], starts[4] + sizes[4])
    np.testing.assert_array_equal(counts, table["count_positions"])
    valid = np.arange(len(mask))
    if settings["cluster_ytransform"]:
        nulls = table["cluster_lensing_positions"][:, -1]
        if mask[nulls].any():
            raise ValueError("Scale cuts retain a structurally null cluster-lensing row")
        valid = np.delete(valid, nulls)
    selected = np.flatnonzero(mask)
    return {
        "native_rows": selected.tolist(),
        "covariance_rows": np.searchsorted(valid, selected).tolist(),
        "valid_indices": valid.tolist(),
        "count_positions": counts.tolist(),
        "two_point_positions": table["two_point_positions"].tolist(),
        "observables": table["rows"].tolist(),
        "coordinate": np.sqrt(edges[:-1] * edges[1:]).tolist(),
        "size": len(mask),
        "space": "real",
    }


def validate_matrix(
    matrices,  # raw G, SSC, cNG, total, row labels and coordinates
    layout,  # native observable identities and bins
):
    """Reject changed labels, incomplete sums and nonphysical total covariances."""

    # Row identities and coordinates must match before matrix values can be compared.
    n = layout["size"]
    np.testing.assert_array_equal(matrices["rows"], layout["observables"])
    np.testing.assert_allclose(matrices["coordinate"], layout["coordinate"], rtol=1.e-12, atol=0)

    # Every component must cover the same finite, symmetric observable square.
    for component in ("gaussian", "ssc", "cng", "total"):
        values = matrices[component]
        if values.shape != (n, n) or not np.isfinite(values).all():
            raise ValueError(f"{component} must be a finite {n} by {n} matrix")
        if not np.array_equal(values, values.T):
            raise ValueError(f"Asymmetric {component} matrix")

    # The reported total must equal the sum of its three physical components.
    total = matrices["total"]
    expected = matrices["gaussian"] + matrices["ssc"] + matrices["cng"]
    np.testing.assert_allclose(total, expected, rtol=1.e-12, atol=0)

    # Cluster-lensing null rows stay zero; only native retained rows enter the
    # factorization.
    if "valid_indices" in layout:
        for name in ("valid_indices", "two_point_positions", "count_positions"):
            np.testing.assert_array_equal(matrices[name], layout[name])
        valid = np.asarray(layout["valid_indices"])
        nulls = np.setdiff1d(np.arange(n), valid)
        for component in ("gaussian", "ssc", "cng", "total"):
            if np.any(matrices[component][nulls] != 0):
                raise ValueError(f"Nonzero {component} in a cluster-lensing null row")
        np.testing.assert_array_equal(valid[layout["covariance_rows"]], layout["native_rows"])
        total = total[np.ix_(valid, valid)]

    # Positive variance and a Cholesky factor certify the retained covariance is usable.
    if np.any(np.diag(total) <= 0):
        raise ValueError("Nonpositive total covariance variance")
    scale = np.sqrt(np.diag(total))
    np.linalg.cholesky(total / np.outer(scale, scale))
    return total


def compare_trials(metrics):
    """Check all componentwise refinements relative to the candidate under test."""
    # Compare settings only when neither numerical control gets looser.
    if set(metrics) != set(TRIALS):
        raise ValueError("The covariance comparison needs the complete set of trials")
    report = {}
    selected = None
    for label, (boost, level) in TRIALS.items():
        comparisons = {}
        for other, (b, q) in TRIALS.items():
            if label == other or b < boost or q < level:
                continue
            comparisons[other] = metric_shifts(base=metrics[label], other=metrics[other])
        shifts = []
        for other in comparisons.values():
            shifts.extend(abs(v) for v in other["fom"].values())
        largest = max(shifts) if shifts else None
        tests_both = any(TRIALS[other][0] > boost and TRIALS[other][1] > level
                         for other in comparisons)
        passed = tests_both and largest is not None and np.isfinite(largest) and largest < LIMIT
        if passed and selected is None:
            selected = label
        report[label] = {"settings": TRIALS[label], "comparisons": comparisons,
                         "max_fraction": largest, "passed": bool(passed) if tests_both else None}
    return {"limit": LIMIT, "selected": selected, "trials": report, "metrics": metrics}


def assignments(size):
    """On four workers run one matrix each. On two, pair opposite costs."""
    if not 1 <= size <= 4:
        raise ValueError("Use one to four MPI ranks for the four covariance matrices")
    if size == 2:
        return ("both", "tables", "default", "quadrature")
    if size == 3:
        return ("quadrature", "tables", "both", "default")
    return ("both", "tables", "quadrature", "default")


def _resolve(project):
    """Load the compiled survey and the production covariance configuration.

    Return the interface, survey adapter, resolved physical and numerical
    settings, and CLI options. Refuse a data-vector-only build or an
    unsupported mass or nonlinear prescription before any expensive work."""
    # Load the project adapter and compiled interface from one survey declaration.
    from cosmolike_notebook_utils.covariance.command_line import load_run_configuration

    declarations = load_survey_settings(project=project, required=("covariance",))
    covariance = declarations["covariance"]
    adapter = covariance["adapter"]
    source_name = covariance["source"]
    joint = covariance["joint"]
    module = importlib.import_module(adapter)
    ci = importlib.import_module(f"cosmolike_{project.name}_interface")
    if not getattr(ci, "has_covariance", False):
        raise RuntimeError("Rebuild the project with covariance support before running these tests")
    source = project / source_name
    settings, options = load_run_configuration(filename=source, survey=module, joint=joint)
    prescription = covariance.get("halofit_version", "mead2020")
    cosmology = settings["cosmology"]
    if 0 != cosmology["mnu"] or prescription != cosmology["halofit_version"]:
        raise ValueError(
            f"{source} has mnu={cosmology['mnu']} and "
            f"halofit_version={cosmology['halofit_version']}. "
            f"Use mnu=0 and {prescription} for this covariance."
        )
    if (settings["accuracy_boost"], settings["integration_accuracy"]) != TRIALS["default"]:
        raise ValueError("The first trial must reproduce the production covariance defaults")
    if options["camb_path"] is not None:
        import sys

        sys.path.insert(0, str(Path(options["camb_path"]).resolve()))
    return ci, module, settings, options


def _survey_derivatives(
    project,  # survey folder
    recipe,  # experiment declared by the project
):
    """Use the complete sampling model of a named fixed-LambdaCDM survey case.

    Arguments:
      project = project root containing the data-vector driver.
      recipe = covariance declaration naming the survey and angular accuracy.
    Returns: model inputs, sampled center and derivative step overrides.
    Raises: ValueError for a change in the model, prior or sampled coordinates.
    """
    from .survey_driver import cases, configuration
    from .survey_points_and_blocks import fisher_inputs

    case = cases(project=project)[recipe["survey_case"]]
    info = configuration(project=project, case=case)
    model, center, cuts = fisher_inputs(info=info)
    name, = model["likelihood"]
    native = model["likelihood"][name]
    params = model["params"]
    if (cuts or len(center) != recipe["parameters"]
            or -1.0 != params["w"].get("value") or 0.0 != params["wa"].get("value")
            or 0.06 != params["mnu"].get("value")):
        raise ValueError(
            f"Check the {name} simulation. Expected {recipe['parameters']} "
            "sampled parameters, fixed ΛCDM and mnu=0.06 eV without external cuts."
        )
    for key, value in recipe["mean_options"].items():
        if value != native.get(key):
            raise ValueError(
                f"{name} uses {key}={native.get(key)!r}. "
                f"Restore the simulation setting {value!r}."
            )
    # Resolve the descriptor's default before comparing native options with
    # the requested ones. A null override tells the likelihood to do the same.
    if "data_vector_file" in native and native["data_vector_file"] is None:
        from getdist import IniFile

        dataset = Path(native["path"]) / native["data_file"]
        native["data_vector_file"] = IniFile(str(dataset)).relativeFileName("data_file")
    # The likelihood can already use a stricter integration level than the
    # Fisher ladder. Never lower any of the simulation's numerical controls.
    native_high, camb_high = _highest_controls(project=project)
    for key, value in native_high.items():
        native[key] = max(value, abs(native[key]))
    camb = model["theory"]["camb"]["extra_args"]
    camb_high["lAccuracyBoost"] = recipe["angular_boost"]
    for key, value in camb_high.items():
        camb[key] = max(value, camb[key])
    return model, center, {}


def _derivative_inputs(project):
    """Return the Highest model, its sampled center and stencil steps.

    Use the survey's data-vector test ladder at the LambdaCDM center. A
    declared fixed-LambdaCDM simulation retains its fixed dark energy. The
    other forecasts vary both dark-energy coordinates. Abort on a
    changed physics prescription or an active non-Limber early exit."""
    # Matched derivatives must use the Fisher stencil and disable non-Limber early exits.
    declarations = load_survey_settings(project=project, required=("covariance",))
    covariance = declarations["covariance"]
    if "survey_case" in covariance:
        return _survey_derivatives(project=project, recipe=covariance)
    matched_derivatives = covariance["matched_derivatives"]
    if not matched_derivatives:
        return inputs(project)
    import mcmc_w0wa_fisher as matched
    from check_fom_convergence import JOINT_LADDER

    _, info, center, _ = matched.configuration(probe="3x2pt")
    stages = dict(matched.stage_configurations(info=info, ladder=JOINT_LADDER))
    model = stages["confirmation_accuracy"]
    key, = model["likelihood"]
    native = model["likelihood"][key]
    camb = model["theory"]["camb"]["extra_args"]
    if (native["nonlimber_tolerance_gg"] != 0 or native["nonlimber_tolerance_gs"] != 0
            or camb["nnu"] != 3.046 or camb["standard_neutrino_neff"] != 3.046
            or camb["halofit_version"] != "mead2020"):
        raise ValueError("Fisher inputs changed the neutrino, nonlinear or early-exit settings")
    return model, center, info.get("fisher_steps", matched.DEFAULT_STEPS)


def _derivatives(
    project,  # survey folder
    run,  # this run's scratch folder
    ci,  # compiled interface
    settings,  # covariance field and bin definitions
    space,  # real or Fourier
    comm,  # MPI communicator for the derivative evaluations
):
    """Evaluate the full Jacobian once and bind its rows to this run.

    The MPI ranks share the finite differences. Rank zero writes the
    retained-row by parameter array in fisher.npz and records the layout
    and input hashes. A column, scale cut or runtime setting that disagrees
    with the requested model fails this step. Close the model on failure."""

    # Resolve the production derivative inputs and the precision reader before opening
    # the model.
    declarations = load_survey_settings(project=project, required=("covariance",))
    covariance = declarations["covariance"]
    matched_derivatives = covariance["matched_derivatives"]
    cluster_precision = covariance["cluster_precision"]
    if matched_derivatives:
        import mcmc_w0wa_fisher as matched
    from .fisher import compute_matter_emulator_fisher, declared_amplitude_bias_cuts

    rank = 0 if comm is None else comm.Get_rank()
    model_input, center, steps = _derivative_inputs(project)
    directory = run / "derivatives"
    precision_reader = (ci.get_inv_cov_masked_cluster if cluster_precision
                        else ci.get_inv_cov_masked)
    if matched_derivatives:
        model, like, precision, mask, readback = matched.instantiate(
            settings=model_input, center=center,
            precision_reader=precision_reader, native=ci,
        )
    else:
        model, like, precision, mask, readback = instantiate(
            settings=model_input, center=center,
            precision_reader=precision_reader, native=ci,
        )

    # Close the model on every exit, including a failed native-thread or CAMB-control
    # check.
    try:
        from .projection_suites import _check_native_threads

        _check_native_threads(ci=ci, expected=int(os.environ["OMP_NUM_THREADS"]))

        # Confirm CAMB applied the requested boost, transfer sampling, neutrino and
        # nonlinear controls.
        _, transfer = model.theory["camb.transfers"].get_CAMB_transfers()
        requested = model_input["theory"]["camb"]["extra_args"]
        actual = transfer.Params
        if "survey_case" in covariance:
            from .survey_driver import _check_camb, cases

            case = cases(project=project)[covariance["survey_case"]]
            _check_camb(
                params=actual,
                like=like,
                camb=requested,
                name=covariance["survey_case"],
                physics=case.camb_physics,
            )
        elif (actual.Accuracy.AccuracyBoost != requested["AccuracyBoost"]
              or actual.Transfer.k_per_logint != requested["k_per_logint"]
              or actual.Transfer.kmax < requested["kmax"]
              or abs(actual.N_eff - 3.046) > 1.e-12
              or actual.NonLinearModel.halofit_version != "mead2020"):
            raise ValueError("The derivative model did not apply its CAMB controls")

        # The active rows in the mask must coincide with the nonzero diagonal of the
        # precision matrix.
        layout = _layout(ci=ci, like=like, space=space, settings=settings)
        active = np.flatnonzero(mask)
        np.testing.assert_array_equal(active, np.flatnonzero(np.diag(precision) > 0))
        if rank == 0:
            print(f"  Highest accuracy    {len(center)} parameters, {len(active)} retained rows",
                  flush=True)

        # Compute one full Jacobian; later covariance trials reuse these identical
        # derivatives.
        compute_matter_emulator_fisher(
            model=model,
            likelihood=like,
            center=center,
            precision=precision,
            params=model.info()["params"],
            parameters=list(center) if "survey_case" in covariance else None,
            output=directory,
            steps=steps,
            amplitude_bias_cuts=declared_amplitude_bias_cuts(model_input.get("prior")),
            mpi_comm=comm,
            sample=False,
            single_step=True,
        )

        # Early non-Limber exits must stay disabled throughout every finite-difference
        # evaluation.
        if tuple(ci.get_nonlimber_tolerance()) != (0., 0.):
            raise ValueError("Early exit changed during the derivative stencils")
    finally:
        model.close()

    # Rank zero binds the saved Jacobian to the native row order and fingerprints its
    # inputs.
    if rank == 0:
        archive = directory / "fisher.npz"
        with np.load(archive, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["rows"], layout["native_rows"])
            if set(data["names"]) != set(center):
                raise ValueError("Missing parameter in the full derivative matrix")
            if not np.isfinite(data["derivatives"]).all():
                raise ValueError("Nonfinite derivative")
        _save(directory / "inputs.json", {
            "layout": layout, "center": center, "readback": readback,
            "sha256": _hash(archive), "run": _hash(run / "plan.json"),
        })


def _check_inputs(
    project,  # project root
    run,  # current run
    settings,  # production settings
    space,  # native space
    profiles=None,  # survey-specific accuracy comparison
):
    """Record or verify the derivative and covariance definitions in plan.json.

    Resolve the requested grids without evaluating a covariance. A changed
    input, including the native library or a redshift file, invalidates
    an interrupted run before any matrices can be reused."""
    model, center, steps = _derivative_inputs(project)
    name, = model["likelihood"]
    native = model["likelihood"][name]
    camb = model["theory"]["camb"]["extra_args"]
    predictions = {}
    if profiles is None:
        for trial in TRIALS:
            resolved = _covariance_settings(original=settings, trial=trial)
            predictions[trial] = {}
            for key in (
                "accuracy_boost",
                "integration_accuracy",
                "ell_max",
                "nonlimber_lmax",
                "nonlimber_nchi",
                "radial_nquad",
                "angle_nquad",
                "halo_mass_nquad",
                "tree_nquad",
            ):
                predictions[trial][key] = resolved[key]
    else:
        for label in trial_names(profiles):
            profile = profiles[label]
            resolved = resolve(original=settings, profile=profile)
            predictions[label] = controls(settings=resolved)
        check_halo_controls(trials=predictions)
    plan = {
        "project": project.name, "space": space, "center": center, "steps": steps,
        "highest": [native["accuracyboost"], native["integration_accuracy"],
                    native["nonlimber_accuracyboost"], camb["AccuracyBoost"],
                    camb["k_per_logint"]],
        "derivative_mnu": model["params"]["mnu"]["value"],
        "covariance_cosmology": settings["cosmology"],
        "covariance_nnu": 3.046, "covariance_standard_neutrino_neff": 3.046,
        "covariance_neutrino_source": "cosmolike_notebook_utils/camb_cosmology.py",
        "covariance_gaussian": settings["gaussian"], "trials": predictions,
    }
    if center.get("w", -1.) != -1. or center.get("w0pwa", -1.) != -1. or center.get("wa", 0.) != 0.:
        raise ValueError("The fixed ΛCDM target needs a Fisher center at w0=-1, wa=0")
    declarations = load_survey_settings(project=project, required=("covariance",))
    expected_highest = declarations["covariance"]["highest"]
    if expected_highest is not None and plan["highest"] != list(expected_highest):
        raise ValueError(
            f"Highest {plan['highest']} differs from declared {expected_highest}"
        )
    # Record physical inputs and file contents as well as the numerical
    # settings. A resumed comparison must never mix survey definitions.
    if profiles is not None:
        plan["profiles"] = profiles
        dataset = project.parents[1] / native["path"] / native["data_file"]
        plan["data_vector_inputs"] = _dataset_hashes(dataset)
        # A simulated vector can select a different mask from the same
        # descriptor. Hash the actual override, too, before saving the plan.
        if native.get("mask_file"):
            mask = project.parents[1] / native["mask_file"]
            plan["data_vector_inputs"]["mask_override"] = _hash(mask)
    plan["model_sha256"] = _fingerprint(model)
    plan["covariance_sha256"] = _fingerprint(settings)
    plan["nz"] = {}
    for key in ("lens_file", "source_file", "cluster_file"):
        if key in settings:
            plan["nz"][key] = _hash(project / settings[key])
    plan["interface"] = _hash(Path(importlib.import_module(
        f"cosmolike_{project.name}_interface").__file__))
    run.mkdir(parents=True, exist_ok=True)
    plan_file = run / "plan.json"
    if plan_file.exists():
        if _fingerprint(json.loads(plan_file.read_text())) != _fingerprint(plan):
            raise ValueError("Run inputs changed. Start a new covariance run.")
    else:
        _save(plan_file, plan)
    print(f"  {project.name}    {len(center)} derivatives at Highest {plan['highest']}")
    print(f"  Covariance inputs    {len(predictions)} checked, {len(predictions)} passed, 0 failed")
    if profiles is not None:
        angular = "lAccuracyBoost" in predictions["mcmc"]["cosmology"]
        column = "\tlAccuracyBoost" if angular else ""
        print("  Profile\tLimber\tHalo\tCore\tell_max\tNL last ell\tNL samples"
              f"\tCAMB boost{column}\tk_per_logint\tkmax")
        for label, values in predictions.items():
            cosmology = values["cosmology"]
            level = f"\t{cosmology['lAccuracyBoost']}" if angular else ""
            print(f"  {label}\t{values['limber_nquad']}\t{values['halo_mass_nquad']}"
                  f"\t{values['core_accuracyboost']}\t{values['ell_max']}"
                  f"\t{values['nonlimber_lmax']}\t{values['nonlimber_nchi']}"
                  f"\t{cosmology['CAMBAccuracyBoost']}{level}"
                  f"\t{cosmology['k_per_logint']}"
                  f"\t{cosmology['kmax']}")


def _fixed_matrix(run):
    """Load one run's derivative array, parameter order and prior widths.

    Check the saved digest and the retained-row indices. Refuse a changed
    archive or plan instead of mixing derivatives from different runs."""
    directory = run / "derivatives"
    inputs = json.loads((directory / "inputs.json").read_text())
    archive = directory / "fisher.npz"
    if inputs["run"] != _hash(run / "plan.json") or inputs["sha256"] != _hash(archive):
        raise ValueError("Derivative archive and current run inputs disagree")
    with np.load(archive, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["rows"], inputs["layout"]["native_rows"])
        inputs["derivatives"] = saved["derivatives"]
        inputs["names"] = saved["names"].tolist()
        inputs["gaussian_width"] = saved["gaussian_width"]
    return inputs


def _matrices(
    ci,  # compiled interface
    survey,  # project production adapter
    run,  # run folder
    settings,  # unchanged production input
    options,  # measurement space and threads
    comm,  # optional communicator
    profiles=None,  # requested endpoint and midpoint inputs
):
    """Assign whole production matrices to MPI ranks and save their components.

    Each calculation uses one OpenMP team. The array shape is the square
    of the full survey length. Each receipt binds the matrix to the input
    plan and the derivative archive. A missing or damaged matrix is rebuilt
    when this step resumes. Invalid totals fail before a receipt is written."""

    # Joint cluster forecasts use their own saved matrix layout; other surveys use the
    # standard writer.
    joint = "cluster_ytransform" in settings
    if joint:
        from cosmolike_notebook_utils.covariance.forecast_cluster import save_forecast
    else:
        from cosmolike_notebook_utils.covariance.forecast import save_forecast

    # Assign whole matrices across MPI ranks, with each matrix using the configured
    # OpenMP team.
    rank = 0 if comm is None else comm.Get_rank()
    size = 1 if comm is None else comm.Get_size()
    fixed = _fixed_matrix(run)
    folder = run / "matrices"
    folder.mkdir(exist_ok=True)
    if profiles is None:
        assigned = assignments(size)[rank::size]
    else:
        assigned = assigned_trials(
            profiles=profiles, rank=rank, size=size,
        )
    for name in assigned:
        target = folder / (name + ".npz")
        receipt = target.with_suffix(".json")
        if profiles is None:
            trial = _covariance_settings(original=settings, trial=name)
            definition = list(TRIALS[name])
        else:
            trial = resolve(original=settings, profile=profiles[name])
            definition = controls(settings=trial)

        # A receipt is reusable only when the derivative, plan, trial controls and file
        # bytes all match.
        if receipt.exists() and target.exists():
            previous = json.loads(receipt.read_text())
            if (previous["derivatives"] == fixed["sha256"]
                    and previous["plan"] == fixed["run"]
                    and previous["trial"] == definition
                    and previous["sha256"] == _hash(target)):
                continue

        # Initialize the native interface with this trial before timing the matrix
        # calculation.
        start = perf_counter()
        if profiles is not None:
            trial["cosmology"]["accuracy_record"] = {}
        ci.set_omp_threads(n=options["threads"])
        survey.initialize(interface=ci, settings=trial)
        if profiles is not None:
            check_camb(settings=trial)
        ci.set_omp_threads(n=options["threads"])
        if profiles is not None:
            from .native_integration import _check_native_threads

            _check_native_threads(ci=ci, expected=options["threads"])

        # The joint cluster route has no space argument; the other route selects real or
        # Fourier space.
        arguments = {} if joint else {"space": options["space"]}
        initialized = perf_counter()
        result = survey.compute(
            interface=ci,
            settings=trial,
            backend=ci.covariance,
            **arguments,
        )
        finished = perf_counter()
        seconds = finished - start

        # Validate the full matrix before writing its archive and matching receipt.
        validate_matrix(matrices=result, layout=fixed["layout"])
        save_forecast(result=result, filename=target)
        _save(receipt, {
            "trial": definition, "seconds": seconds, "rank": rank,
            "setup_s": initialized - start, "matrix_s": finished - initialized,
            "threads": options["threads"], "sha256": _hash(target),
            "derivatives": fixed["sha256"], "plan": fixed["run"],
        })
        print(f"  {name}    covariance complete in {seconds:.2f} s", flush=True)


def compare(
    run,  # folder containing the derivative archive and full covariances
    profiles=None,  # survey-specific comparison instead of the global screen
):
    """Compute all FoMs from the saved matrices and the same Jacobian.

    Write the numerical comparisons, parameter errors and variance ratios
    under the run folder. Profile differences are advisory. The global
    screen returns zero only when the two-control check passes.
    Reject mixed archives, invalid measurement labels or singular matrices."""

    fixed = _fixed_matrix(run)
    metrics = {}
    seconds = {}
    components = {}
    timing = {}
    definitions = TRIALS
    if profiles is not None:
        plan = json.loads((run / "plan.json").read_text())
        if plan.get("profiles") != profiles:
            raise ValueError("Saved covariance profiles differ from the survey inputs")
        definitions = plan["trials"]
        if set(definitions) != set(profiles):
            raise ValueError("Incomplete covariance profile set")
        check_halo_controls(trials=definitions)
    for name, pair in definitions.items():
        path = run / "matrices" / (name + ".npz")
        receipt = json.loads(path.with_suffix(".json").read_text())
        expected = list(pair) if profiles is None else pair
        if (receipt["derivatives"] != fixed["sha256"] or receipt["plan"] != fixed["run"]
                or receipt["trial"] != expected or receipt["sha256"] != _hash(path)):
            raise ValueError(f"Outdated or damaged covariance archive for {name}")
        seconds[name] = receipt["seconds"]
        with np.load(path, allow_pickle=False) as saved:
            actual = json.loads(str(saved["settings_json"]))
            if profiles is not None:
                check_camb(settings=actual)
                if controls(settings=actual) != expected:
                    raise ValueError(f"Unexpected covariance profile in {path}")
                timing[name] = {
                    "setup_s": receipt["setup_s"],
                    "matrix_s": receipt["matrix_s"],
                }
            elif (actual["accuracy_boost"], actual["integration_accuracy"]) != pair:
                raise ValueError(f"Unexpected covariance controls in {path}")
            arrays = {key: saved[key] for key in (
                "rows", "coordinate", "gaussian", "ssc", "cng", "total",
            )}
            if "valid_indices" in fixed["layout"]:
                for field in ("valid_indices", "two_point_positions", "count_positions"):
                    arrays[field] = saved[field]
        total = validate_matrix(matrices=arrays, layout=fixed["layout"])
        if profiles is not None:
            # The joint likelihood indexes the compact matrix after removing
            # structural Y nulls. Use those same axes for each component swap.
            components[name] = {"total": total}
            for term in ("gaussian", "ssc", "cng"):
                values = arrays[term]
                if "valid_indices" in fixed["layout"]:
                    valid = fixed["layout"]["valid_indices"]
                    values = values[np.ix_(valid, valid)]
                components[name][term] = values
        metrics[name] = forecast_metrics(
            total=total,
            rows=np.array(fixed["layout"]["covariance_rows"]),
            derivatives=fixed["derivatives"],
            names=fixed["names"],
            gaussian_width=fixed["gaussian_width"],
        )
    if profiles is not None:
        return report(
            run=run,
            metrics=metrics,
            components=components,
            timing=timing,
            fixed=fixed,
        )
    result = compare_trials(metrics)
    result["seconds"] = seconds
    result["derivatives"] = fixed["sha256"]
    _save(run / "convergence.json", result)
    targets = list(metrics["default"]["fom"])
    lines = ["\t".join(["accuracy_boost", "integration_accuracy", *targets,
                        "largest_change_percent", "seconds"])]
    print("  Compare each FoM with all tested stricter settings.")
    print("  Only Default has a stricter trial in both controls.")
    print("  Boost   Level    " + "  ".join(f"{target:>15}" for target in targets)
          + "   Max |ΔFoM|    Time")
    for label, (boost, level) in TRIALS.items():
        largest = result["trials"][label]["max_fraction"]
        change = "–" if largest is None else f"{100 * largest:.4g}%"
        values = [metrics[label]["fom"][key] for key in targets]
        print(f"  {boost:5}   {level:5}    " + "  ".join(f"{v:15.6g}" for v in values)
              + f"   {change:>10}  {seconds[label]:.2f} s")
        lines.append("\t".join(map(str, [
            boost, level, *values, "" if largest is None else 100 * largest, seconds[label],
        ])))
    (run / "convergence.tsv").write_text("\n".join(lines) + "\n")
    table = ["| " + " | ".join(lines[0].split("\t")) + " |",
             "|" + " ---: |" * len(lines[0].split("\t"))]
    for line in lines[1:]:
        table.append("| " + " | ".join(line.split("\t")) + " |")
    (run / "convergence.md").write_text("\n".join(table) + "\n")
    if result["selected"] is None:
        print("  FAIL  Default missed the 1% limit. Higher settings need further refinement.")
        return 1
    boost, level = TRIALS[result["selected"]]
    print(f"  First setting below 1%    accuracy_boost={boost}, integration_accuracy={level}")
    print("  The remaining rows diagnose individual changes.")
    return 0


def main(
    project,  # path to the project
    profiles=None,  # optional survey profiles and independent halo trials
):
    """Run one covariance step for the supplied project folder.

    Parse the step, run path and MPI mode from the command line. The two
    numerical steps require a checked plan. The comparison reads saved
    arrays only. An unsupported invocation or invalid result fails the run."""

    # Choose a single numerical stage; MPI is valid only where ranks share work.
    parser = argparse.ArgumentParser(
        description=(
            "Check a survey covariance at several numerical settings. "
            "Use a single set of derivatives to measure the changes in "
            "parameter constraints and in the fit to simulated data."
        ),
    )
    parser.add_argument(
        "step", choices=("check", "derivatives", "matrices", "fourier_caps", "compare"),
    )
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--mpi", action="store_true")
    args = parser.parse_args()
    comm = None
    if args.mpi:
        if args.step not in ("derivatives", "matrices", "fourier_caps"):
            parser.error("--mpi is for derivatives, matrices and fourier_caps")
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
    elif int(os.environ.get("OMPI_COMM_WORLD_SIZE", 1)) > 1:
        parser.error("Use --mpi for a multi-rank step")
    run = args.run.resolve()

    # Comparison reads the saved archives, while all other stages resolve the live
    # project interface.
    if args.step == "compare":
        return compare(run=run, profiles=profiles)
    ci, survey, settings, options = _resolve(project)
    fourier_profiles = profiles is not None and options["space"] == "fourier"
    if fourier_profiles and not getattr(ci, "has_covariance_svd", False):
        raise RuntimeError(
            f"Rebuild {project.name} with the covariance SVD bindings before running the scan"
        )

    # The Fourier cap scan needs survey profiles and a compiled SVD binding.
    if args.step == "fourier_caps" and not fourier_profiles:
        parser.error("fourier_caps needs a Fourier covariance profile suite")

    # The settings check writes the plan that every numerical stage must consume.
    if args.step != "check" and not (run / "plan.json").is_file():
        raise ValueError("Run the settings check before the numerical steps")
    if comm is None or comm.Get_rank() == 0:
        _check_inputs(
            project=project,
            run=run,
            settings=settings,
            space=options["space"],
            profiles=profiles,
        )

    # Finish validation before launching distributed numerical work.
    if args.step == "check":
        return 0
    if comm is not None:
        comm.Barrier()
    if args.step == "fourier_caps":
        from .fourier_scans import run_scan

        return run_scan(
            ci=ci, survey=survey, settings=settings, profiles=profiles,
            run=run, comm=comm, threads=options["threads"],
        )

    # A verified derivative archive can be reused for profile scans; otherwise build it
    # once.
    if args.step == "derivatives":
        if profiles is not None and (run / "derivatives/inputs.json").is_file():
            _fixed_matrix(run)
            if comm is None or 0 == comm.Get_rank():
                print("  Reused the verified derivative archive")
            return 0
        _derivatives(project=project, run=run, ci=ci, settings=settings,
                     space=options["space"], comm=comm)
    else:
        _matrices(
            ci=ci,
            survey=survey,
            run=run,
            settings=settings,
            options=options,
            comm=comm,
            profiles=profiles,
        )
    return 0


# Direct nonlinear density projections for Gaussian covariance checks.
#
# The oracle integrates the geometric-mean unequal-time model without an
# SVD or FFTLog. The compiled core supplies P_delta(k, a), so the reference
# uses the same physical power input as the covariance calculation.


def direct_nonlinear_gg(
    snapshot,  # spectrum snapshot with radial geometry and field windows
    library,  # initialized compiled interface opened with ctypes
    multipoles,  # requested integer ell values, shape [nell]
    nk,  # number of logarithmic wavenumber samples
    nlens,  # number of leading lens fields in the snapshot
    kmin=0.001,  # first wavenumber in H0/c
    kmax=3000.0,  # last wavenumber in H0/c
):
    """Integrate every lens pair over distance and logarithmic wavenumber.

    Arguments:
        snapshot: covariance_spectra result with geometry [4, nradial]
            and windows [3, nfield, nradial]. Distances are in c/H0;
            row 3 of geometry holds the radial integration weights.
        library: ctypes handle of the initialized compiled interface.
        multipoles: integer angular multipoles, shape [nell].
        nk: logarithmic k-grid point count.
        nlens: number of leading lens fields in the snapshot.
        kmin, kmax: first and last k in H0/c units.

    Returns:
        Nonlinear density C_ell, shape [nell, nlens, nlens], including
        signed linear galaxy windows, in the native spectrum units.
    Side effects:
        Reads the initialized core power table; does not change core state.
    """
    geometry = snapshot["geometry"]
    lens_windows = snapshot["windows"][0, :nlens]
    active = np.any(lens_windows != 0.0, axis=0)
    scale_factor = geometry[0, active]
    distance = geometry[1, active]
    radial_weight = geometry[3, active]
    lens_windows = lens_windows[:, active]

    wave = np.geomspace(
        start=kmin,
        stop=kmax,
        num=nk,
    )
    power = np.empty((len(scale_factor), nk))
    pointer = ctypes.POINTER(ctypes.c_double)
    library.Pdelta_at_a.argtypes = [
        ctypes.c_double,
        pointer,
        ctypes.c_int,
        pointer,
    ]
    library.Pdelta_at_a.restype = None
    for row, value in enumerate(scale_factor):
        library.Pdelta_at_a(
            float(value),
            wave.ctypes.data_as(pointer),
            nk,
            power[row].ctypes.data_as(pointer),
        )

    # Each transfer integrates W_i(chi) sqrt(P_delta(k,chi)) j_l(k chi).
    # Forming its outer product keeps all cross-bin terms and their signs.
    weighted_windows = (lens_windows*radial_weight).T
    k_weight = (2.0/np.pi)*np.log(wave[1]/wave[0])*wave**3
    k_weight[[0, -1]] *= 0.5
    result = np.empty((
        len(multipoles),
        nlens,
        nlens,
    ))
    for index, ell in enumerate(multipoles):
        bessel = spherical_jn(int(ell), wave[:, None]*distance[None, :])
        transfer = (bessel*np.sqrt(power.T)) @ weighted_windows
        result[index] = transfer.T @ (k_weight[:, None]*transfer)
    return result


def gg_relative_error(
    left,  # first [nell, nlens, nlens] spectrum array
    right,  # second [nell, nlens, nlens] spectrum array
    diagonal,  # positive reference auto spectra, shape [nell, nlens]
):
    """Return the largest pair error in units of sqrt(C_ii C_jj).

    Arguments:
        left, right: matching [nell, nlens, nlens] spectra.
        diagonal: positive [nell, nlens] reference auto spectra.

    Returns:
        One dimensionless maximum over all multipoles and lens pairs.
    """
    scale = np.sqrt(diagonal[:, :, None]*diagonal[:, None, :])
    return float(np.max(np.abs(left-right)/scale))
