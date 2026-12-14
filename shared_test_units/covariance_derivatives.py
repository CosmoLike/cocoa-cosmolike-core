"""Build fixed CPL derivative inputs for five survey covariance checks.

Each survey's Evaluate configuration supplies its sampled cosmology and
nuisance point. A five-point Fisher stencil differentiates the model vector
there once; covariance refinements reuse those columns. This adapter selects
the optical likelihood in the four galaxy surveys and the joint cluster
likelihood for des_cluster, whose covariance has the cluster row layout.

The hard galaxy-amplitude prior is a maximum over lens bins. For positive
primordial amplitude, that maximum is equivalent to one cut per lens bin.
The shared Fisher driver needs those separate cuts to account for the
bounded prior without assigning it false Gaussian curvature.
"""

import ast
from copy import deepcopy
from hashlib import sha256
import math
import os
from pathlib import Path
import re

import numpy as np


# Each case samples both CPL coordinates. The cluster covariance includes
# counts and cluster correlations, so it uses its joint 6x2pt+N example.
CASES = {
    "desy1xplanck": (4, "combo_3x2pt"),
    "roman_fourier": (3, "combo_3x2pt"),
    "roman_kl": (3, "combo_3x2pt"),
    "des_cluster": (5, "combo_6x2pt_N"),
    "des_y6": (3, "combo_3x2pt"),
}


def _separate_amplitude_cuts(
    expression,  # one max-over-bins external prior from an Evaluate YAML
):
    """Express a galaxy-amplitude maximum as equivalent per-bin cuts.

    The source expression is parsed and rebuilt before any replacement.
    With As_1e9 positive throughout the analysis prior, ``a*max(q_i)<=L``
    and every ``a*q_i<=L`` select the same points. Separate declarations
    let the Fisher helper read the cut boundary without adding curvature.

    Arguments:
      expression = lambda text from the amplitude_cut prior of one survey.

    Returns:
      dictionary {amplitude_cut_<bias>: equivalent lambda text}.

    Raises:
      ValueError when the expression is not the expected positive-amplitude
      maximum with distinct galaxy-bias names and positive constants.
    """
    pattern = (
        r"lambda As_1e9, (?P<names>[A-Za-z_][A-Za-z_0-9]*"
        r"(?:, [A-Za-z_][A-Za-z_0-9]*)*): 0\.0 if "
        r"\(As_1e9/(?P<amplitude>[0-9.eE+-]+)\)\*max\("
        r"(?P<terms>.+)\) <= (?P<limit>[0-9.eE+-]+) else -np\.inf"
    )
    match = re.fullmatch(pattern, expression)
    if match is None:
        raise ValueError("The amplitude_cut prior has an unsupported expression.")
    bias_names = match["names"].split(", ")
    terms = re.findall(
        r"\(([A-Za-z_][A-Za-z_0-9]*)/([0-9.eE+-]+)\)\*\*2",
        match["terms"],
    )
    rebuilt_terms = []
    for name, reference in terms:
        rebuilt_terms.append(f"({name}/{reference})**2")
    if (len(bias_names) != len(set(bias_names)) or len(terms) != len(bias_names)
            or bias_names != [name for name, _ in terms]
            or match["terms"] != ", ".join(rebuilt_terms)):
        raise ValueError("The amplitude_cut prior must name each sampled bias once.")
    amplitude = float(match["amplitude"])
    limit = float(match["limit"])
    if (not math.isfinite(amplitude) or not math.isfinite(limit)
            or amplitude <= 0.0 or limit <= 0.0):
        raise ValueError("The amplitude_cut reference and limit must be positive.")
    for _, reference in terms:
        if not math.isfinite(float(reference)) or float(reference) <= 0.0:
            raise ValueError("Each amplitude_cut bias reference must be positive.")
    rebuilt = (
        f"lambda As_1e9, {', '.join(bias_names)}: 0.0 if "
        f"(As_1e9/{match['amplitude']})*max({', '.join(rebuilt_terms)}) "
        f"<= {match['limit']} else -np.inf"
    )
    if ast.dump(ast.parse(expression)) != ast.dump(ast.parse(rebuilt)):
        raise ValueError("The amplitude_cut prior changed during interpretation.")
    cuts = {}
    for bias_name, reference in terms:
        cut_name = f"amplitude_cut_{bias_name}"
        cuts[cut_name] = (
            f"lambda As_1e9, {bias_name}: 0.0 if "
            f"(As_1e9/{match['amplitude']})*({bias_name}/{reference})**2 "
            f"<= {match['limit']} else -np.inf"
        )
    return cuts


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
      project = Path of desy1xplanck, roman_fourier, roman_kl,
          des_cluster, or des_y6 under Cocoa/projects.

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

    from .fisher import declared_amplitude_bias_cuts
    from .survey_accuracy import Case, configuration

    project = Path(project)
    if project.name not in CASES:
        raise ValueError(f"No covariance derivative adapter for {project.name}.")
    example, probe = CASES[project.name]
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
    cuts = _separate_amplitude_cuts(expression=priors["amplitude_cut"])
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
    cluster survey reads its joint 2812-row precision, mask and vector;
    every other survey reads the optical 3x2pt state. Native early exits
    must remain zero, so finite-difference stencils use a fixed multipole
    range. The caller closes the returned model after the derivative run.

    Arguments:
      settings = Cobaya input returned by inputs, with one likelihood.
      center = complete sampled parameter dictionary for that input.
      precision_reader = zero-argument callable returning the current
          masked precision in native full-row order.
      native = compiled cosmolike_<project>_interface module.

    Returns:
      (model, likelihood, precision, mask, readback), matching the LSST
      Fisher instantiate contract. Precision is [n,n], mask/vector [n],
      and readback records the resolved controls and native row hashes.

    Raises:
      ValueError for a nonfinite center, mismatched native dimensions,
      different runtime controls, or nonzero early-exit tolerances.
      On failure the model is closed before the error propagates.
    """
    from .common import make_model

    if not callable(precision_reader):
        raise ValueError("The precision reader must be callable.")
    name, = settings["likelihood"]
    project_name = name.split(".", 1)[0]
    if project_name not in CASES:
        raise ValueError(f"No covariance derivative adapter for {project_name}.")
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
        cluster = "des_cluster" == project_name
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
