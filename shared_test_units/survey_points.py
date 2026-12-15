"""Draw joint survey test points from a saved Fisher forecast.

A Fisher matrix is the local curvature of a likelihood near a fiducial
parameter point. Its inverse approximates the joint covariance of cosmology
and survey nuisance parameters. The focused points occupy its joint 68% and
68–95% regions; broad points come from the actual Cobaya prior. Both sets
obey the external hard cuts and the parameter region used by the numerical
accuracy tests. This module reads saved forecasts and never evaluates a model.
"""

import json
from pathlib import Path

import numpy as np
from cobaya.parameterization import Parameterization
from cobaya.prior import Prior
from cobaya.yaml import yaml_load_file

from .common import FOCUSED_INNER, FOCUSED_SHELL, draw_focused_rows


# A missing cosmological column changes the model; prior-only completion is
# confined to survey nuisance parameters whose Fisher response is unavailable.
COSMOLOGY_NAMES = {
    "As_1e9", "As", "logA", "ns", "H0", "omegab", "omegam", "w", "wa",
    "w0", "w0pwa", "sigma8", "S8", "mnu",
}
# The per-row draw budget catches a prior or support region too narrow for
# practical test sampling without hiding the failure in a model run.
MAX_BROAD_PROPOSALS = 100000


def _sample_setup(info, reference_dir, recenter=False, bounded=False):
    """Check the saved forecast against one fully resolved Evaluate example.

    A fixed Fisher coordinate is conditioned at its configured value. The
    resulting precision is the sampled block of the full precision, and its
    center shifts if a fixed value differs from the saved forecast center.
    Every sampled coordinate must have a saved Fisher column so nuisance
    correlations cannot disappear silently.

    Arguments:
      info          = resolved Cobaya Evaluate input, retaining
                      sampler.evaluate.override.
      reference_dir = directory with reference.json and fisher.txt or
                      fisher_fine.txt.
      recenter      = allow an explicitly labeled shift of the saved Fisher
                      curvature to the Evaluate fiducial, without recalculating
                      it.
      bounded       = use the saved bounded covariance as the joint proposal,
                      with its inverse as the conditional precision.

    Returns:
      (prior, names, center, precision, bounds, missing, source), with names
      in Fisher order, center and bounds as length-n
      arrays, precision as an n by n array, and source as a metadata dict.

    Raises:
      ValueError if coordinates, center, matrix, or inputs are inconsistent.
    Side effects: none.
    """
    reference_dir = Path(reference_dir)
    metadata_path = reference_dir / "reference.json"
    metadata = json.loads(metadata_path.read_text())
    fisher_path = reference_dir / "fisher_fine.txt"
    if not fisher_path.is_file():
        fisher_path = reference_dir / "fisher.txt"
    if not fisher_path.is_file():
        raise ValueError(
            f"{reference_dir} has no saved Fisher matrix; provide a matching "
            "reference directory with fisher.txt or fisher_fine.txt."
        )
    matrix_path = reference_dir / "bounded_covariance.txt" if bounded else fisher_path
    if not matrix_path.is_file():
        raise ValueError(
            f"{matrix_path} is missing; bounded=True needs the saved "
            "bounded covariance of this Fisher reference."
        )

    fisher_names = list(metadata["names"])
    dimension = len(fisher_names)
    if dimension == 0 or len(set(fisher_names)) != dimension:
        raise ValueError(f"{metadata_path}: Fisher names must be unique and nonempty.")
    saved_center = np.asarray(metadata["center"], dtype=np.float64)
    saved_lower = np.asarray(
        [float("-inf") if value is None else value for value in metadata["lower"]],
        dtype=np.float64,
    )
    saved_upper = np.asarray(
        [float("inf") if value is None else value for value in metadata["upper"]],
        dtype=np.float64,
    )
    if any(array.shape != (dimension,) for array in
           (saved_center, saved_lower, saved_upper)):
        raise ValueError(f"{metadata_path}: center and bounds need {dimension} values.")
    if not np.isfinite(saved_center).all() or np.any(saved_lower >= saved_upper):
        raise ValueError(f"{metadata_path}: center or Fisher bounds are invalid.")

    with matrix_path.open() as stream:
        header = stream.readline().strip().removeprefix("# ").split()
    if header != fisher_names:
        raise ValueError(
            f"{matrix_path}: matrix header names differ from reference.json; "
            "use the matching saved reference matrix."
        )
    matrix = np.atleast_2d(np.loadtxt(matrix_path))
    if matrix.shape != (dimension, dimension) or not np.isfinite(matrix).all():
        raise ValueError(
            f"{matrix_path}: matrix shape {matrix.shape} must be "
            f"({dimension}, {dimension}) with finite entries."
        )
    if not np.allclose(matrix, matrix.T, rtol=1.e-10, atol=1.e-10):
        raise ValueError(f"{matrix_path}: reference matrix must be symmetric.")
    if bounded:
        try:
            np.linalg.cholesky(matrix)
            matrix = np.linalg.inv(matrix)
        except np.linalg.LinAlgError as error:
            raise ValueError(
                f"{matrix_path}: bounded covariance must be positive "
                "definite before conditioning."
            ) from error
        matrix = 0.5 * (matrix + matrix.T)

    benchmark = yaml_load_file(str(reference_dir / "benchmark.yaml"))
    reference_likelihood = list(benchmark.get("likelihood", {}))
    example_likelihood = list(info.get("likelihood", {}))
    if len(reference_likelihood) != 1 or len(example_likelihood) != 1:
        raise ValueError(
            "A saved Fisher proposal and Evaluate example each need exactly "
            "one likelihood; select a single survey configuration."
        )

    override = info.get("sampler", {}).get("evaluate", {}).get("override")
    if not isinstance(override, dict):
        raise ValueError(
            "The resolved Evaluate info needs sampler.evaluate.override "
            "to verify the exact Fisher fiducial."
        )
    prior = Prior(
        parameterization=Parameterization(info_params=info["params"]),
        info_prior=info.get("prior"),
    )
    sampled = list(prior.params)
    missing = sorted(set(sampled) - set(fisher_names))
    missing_cosmology = sorted(set(missing) & COSMOLOGY_NAMES)
    if missing_cosmology:
        raise ValueError(
            f"{reference_dir}: Fisher matrix lacks cosmological coordinates "
            f"{missing_cosmology}; use a reference for the same cosmology."
        )
    sample_columns = []
    fixed_columns = []
    fixed_values = []
    marginalized_columns = []
    for column, name in enumerate(fisher_names):
        if name in sampled:
            sample_columns.append(column)
            continue
        specification = info["params"].get(name)
        if isinstance(specification, dict):
            value = specification.get("value")
        else:
            value = specification
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            fixed_columns.append(column)
            fixed_values.append(float(value))
        elif name not in COSMOLOGY_NAMES:
            marginalized_columns.append(column)
        else:
            raise ValueError(
                f"{reference_dir}: reference cosmological coordinate {name} is "
                "neither sampled nor fixed; use a reference for this cosmology."
            )
    names = [fisher_names[column] for column in sample_columns]
    if not names:
        raise ValueError(
            f"{reference_dir}: no Fisher coordinates match the sampled model; "
            "select a related saved reference."
        )
    remaining = sample_columns + marginalized_columns
    remaining_precision = matrix[np.ix_(remaining, remaining)]
    remaining_center = saved_center[remaining].copy()
    if fixed_columns:
        displacement = np.asarray(fixed_values) - saved_center[fixed_columns]
        coupling = matrix[np.ix_(remaining, fixed_columns)]
        remaining_center -= np.linalg.solve(
            remaining_precision, coupling @ displacement
        )
    sample_count = len(sample_columns)
    center = remaining_center[:sample_count]
    precision = remaining_precision[:sample_count, :sample_count].copy()
    if marginalized_columns:
        sample_to_extra = remaining_precision[:sample_count, sample_count:]
        extra_to_sample = remaining_precision[sample_count:, :sample_count]
        extra_precision = remaining_precision[sample_count:, sample_count:]
        precision -= sample_to_extra @ np.linalg.solve(
            extra_precision, extra_to_sample
        )
    saved_proposal_center = center.copy()
    recentered_parameters = []
    for column, name in enumerate(names):
        expected = override.get(name)
        if expected is None:
            raise ValueError(
                f"The Evaluate override lacks sampled Fisher coordinate {name}; "
                "retain its complete fiducial overrides."
            )
        if float(expected) != center[column]:
            if not recenter:
                raise ValueError(
                    f"{reference_dir}: conditional Fisher center {name}="
                    f"{center[column]} differs from Evaluate fiducial {expected}; "
                    "use a matching reference or request a recentered "
                    "proposal explicitly."
                )
            recentered_parameters.append(name)
            center[column] = float(expected)
    for column, value in zip(fixed_columns, fixed_values, strict=True):
        name = fisher_names[column]
        if name in override and float(override[name]) != value:
            raise ValueError(
                f"{reference_dir}: fixed {name}={value} differs from its "
                f"Evaluate override {override[name]}; fix the example."
            )
    try:
        np.linalg.cholesky(precision)
    except np.linalg.LinAlgError as error:
        raise ValueError(
            f"{fisher_path}: sampled Fisher precision is not positive definite; "
            "use a resolved matching reference."
        ) from error
    bounds = (saved_lower[sample_columns], saved_upper[sample_columns])
    proposal_only = (
        reference_likelihood != example_likelihood
        or bool(missing)
        or bool(marginalized_columns)
        or bool(recentered_parameters)
    )
    if recentered_parameters:
        approximation_label = (
            "recentered Fisher curvature proposal; not a forecast of this example"
        )
    elif proposal_only:
        approximation_label = (
            "borrowed or prior-completed Fisher proposal; "
            "not a forecast of this example"
        )
    else:
        approximation_label = ""
    source = {
        "reference_dir": str(reference_dir.resolve()),
        "fisher_matrix_path": str(fisher_path.resolve()),
        "proposal_matrix_path": str(matrix_path.resolve()),
        "bounded": bounded,
        "reference_likelihood": reference_likelihood[0],
        "example_likelihood": example_likelihood[0],
        "proposal_only": proposal_only,
        "approximation_label": approximation_label,
        "reference_names": fisher_names,
        "reference_center": saved_center.tolist(),
        "fisher_names": names,
        "saved_conditional_center": saved_proposal_center.tolist(),
        "proposal_center": center.tolist(),
        "recentered_parameters": recentered_parameters,
        "prior_only_parameters": missing,
        "marginalized_reference_parameters": [
            fisher_names[column] for column in marginalized_columns
        ],
        "conditioned_fixed_parameters": [
            fisher_names[column] for column in fixed_columns
        ],
    }
    return prior, names, center, precision, bounds, missing, source


def fisher_region(info, reference_dir, *, recenter=False, bounded=False):
    """Return the conditional Fisher region for plotting the sampled model.

    The full saved precision is conditioned on coordinates fixed by the
    example. Inverting its sampled block gives the covariance for contours
    in the same parameter order as the focused and broad dictionaries.

    Arguments:
      info          = fully resolved Evaluate input with its fiducial override.
      reference_dir = directory of the saved Fisher reference.
      recenter      = explicitly shift its covariance proposal to the example
                      fiducial when saved centers differ.
      bounded       = use the saved bounded covariance for contours.

    Returns:
      (names, center, covariance): names is a list, center is length n,
      and covariance is n by n, in the sampled parameter units.

    Raises:
      ValueError for a mismatched or unresolved reference.
    Side effects: none.
    """
    _, names, center, precision, _, _, _ = _sample_setup(
        info, reference_dir, recenter=recenter, bounded=bounded
    )
    covariance = np.linalg.inv(precision)
    return names, center, covariance


def point_source(info, reference_dir, *, recenter=False, bounded=False):
    """Describe a saved Fisher proposal's relation to the example.

    The caller prints this information with figures and saved points so a
    borrowed Fisher matrix cannot be mistaken for a forecast of the example.

    Arguments:
      info          = fully resolved Evaluate input with its fiducial override.
      reference_dir = directory of the saved Fisher reference.
      recenter      = explicitly allow a shifted covariance proposal.
      bounded       = use the saved bounded covariance as proposal.

    Returns:
      dict with absolute source directory, both likelihood names, a
      proposal_only flag, and prior-only, marginalized, and fixed names.

    Raises:
      ValueError for a mismatched or unresolved reference.
    Side effects: none.
    """
    return _sample_setup(
        info, reference_dir, recenter=recenter, bounded=bounded
    )[-1]


def _inside_test_region(point, use_emulator):
    """Check a joint point against the numerical tests' cosmology region.

    The project prior handles survey cuts. This additional common region
    keeps the draw inside the range used for CAMB and hybrid emulator tests.

    Arguments:
      point        = sampled and fixed cosmological coordinates as a dictionary.
      use_emulator = whether the example uses the tighter hybrid route.

    Returns:
      bool: whether all present coordinates lie in the test region.
    Side effects: none.
    """
    if "omegam" in point and not 0.2 < point["omegam"] < 0.475:
        return False
    if "As_1e9" in point and not 1.0 < point["As_1e9"] <= 3.5:
        return False
    if "H0" in point and not point["H0"] < 85.0:
        return False
    if "ns" in point and not 0.89 <= point["ns"] <= 1.04:
        return False
    if "omegab" in point and "H0" in point:
        if not point["omegab"] * (point["H0"] / 100.0)**2 < 0.035:
            return False
    if "mnu" in point and point["mnu"] != 0.06:
        return False
    if "w" in point:
        if use_emulator:
            if not -1.35 <= point["w"] <= -0.01:
                return False
        elif not -2.0 < point["w"] <= -0.01:
            return False
    if "w0pwa" in point:
        if use_emulator:
            if not -3.0 <= point["w0pwa"] <= -0.7:
                return False
        elif not -3.0 <= point["w0pwa"] < -0.4:
            return False
    return True


def draw_points(
    info, reference_dir, *, count=25, seed=10137, recenter=False, bounded=False
):
    """Draw focused Fisher points and broad prior points jointly.

    The focused bank uses the saved projected Fisher precision and keeps 13
    points inside its joint 68% region and 12 in the outer 95% shell. A
    smaller count selects proportionate rows of that same fixed-seed bank.
    Coordinates missing from the Fisher proposal are drawn from their
    Cobaya priors with each focused point. Broad rows draw all sampled
    coordinates together from Cobaya's prior.
    Every candidate is checked against external hard cuts and the test
    region; a rejected candidate is replaced by the next seeded proposal.

    Arguments:
      info          = resolved Cobaya Evaluate input retaining
                      sampler.evaluate.override.
      reference_dir = matching saved Fisher reference directory.
      count         = number of rows per set, integer from 1 through 25.
      seed          = integer seed of both independent random streams.
      recenter      = explicitly shift a borrowed Fisher curvature to the
                      Evaluate fiducial; report point_source's approximation
                      label.
      bounded       = use the saved bounded covariance as the joint Gaussian
                      proposal rather than the inverse unbounded Fisher matrix.

    Returns:
      (focused, broad), two lists of count dictionaries of sampled Cobaya
      parameter values, with every sampled coordinate included.

    Raises:
      ValueError for a mismatched reference or exhausted draw budget.
    Side effects: none.
    """
    if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= 25:
        raise ValueError(f"count={count!r} must be an integer from 1 through 25.")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError(f"seed={seed!r} must be an integer.")
    prior, names, center, precision, bounds, missing, _ = _sample_setup(
        info, reference_dir, recenter=recenter, bounded=bounded
    )
    likelihoods = list(info.get("likelihood", {}).values())
    use_emulator = any(
        isinstance(options, dict) and options.get("use_emulator") == 2
        for options in likelihoods
    )
    fixed = {}
    for name, specification in info["params"].items():
        if isinstance(specification, dict):
            value = specification.get("value")
        else:
            value = specification
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            fixed[name] = float(value)
    prior_names = list(prior.params)
    focused_points = {}
    missing_generator = np.random.default_rng([seed, 2])

    def check_prior_row(point):
        """Accept a joint row inside the Cobaya prior and test region."""
        if not _inside_test_region(fixed | point, use_emulator):
            return "test_region"
        prior_row = np.asarray([point[name] for name in prior_names])
        log_priors = prior.logps(x=prior_row)
        if not np.isfinite(log_priors).all():
            return "prior"
        if np.any(np.asarray(log_priors[1:]) != 0.0):
            raise ValueError(
                "An external prior has a finite nonzero weight; joint point "
                "drawing requires external hard cuts only."
            )
        return ""

    def check_focused_row(row):
        """Accept a focused row within saved bounds and the actual prior."""
        if np.any(row < bounds[0]) or np.any(row > bounds[1]):
            return "bounds"
        if missing:
            prior_row = prior.sample(
                ignore_external=True, random_state=missing_generator
            )[0]
            point = dict(zip(prior_names, map(float, prior_row), strict=True))
        else:
            point = {}
        for name, value in zip(names, row, strict=True):
            point[name] = float(value)
        reason = check_prior_row(point)
        if reason == "":
            focused_points[row.tobytes()] = point
        return reason

    root = np.linalg.cholesky(precision)
    proposal = {
        "kind": "gaussian",
        "center": center,
        "root": root,
        "root_of": "precision",
    }
    focused_draw = draw_focused_rows(
        proposal=proposal,
        check_row=check_focused_row,
        seed=seed,
    )
    inner_needed = round(count * FOCUSED_INNER / (FOCUSED_INNER + FOCUSED_SHELL))
    shell_needed = count - inner_needed
    inner_selected = 0
    shell_selected = 0
    focused = []
    for row, is_inner in zip(
        focused_draw["rows"], focused_draw["inner"], strict=True
    ):
        if is_inner:
            if inner_selected == inner_needed:
                continue
            inner_selected += 1
        else:
            if shell_selected == shell_needed:
                continue
            shell_selected += 1
        focused.append(focused_points[row.tobytes()])

    broad = []
    for index in range(count):
        generator = np.random.default_rng([seed, 1, index])
        for _ in range(MAX_BROAD_PROPOSALS):
            row = prior.sample(ignore_external=True, random_state=generator)[0]
            point = dict(zip(prior_names, map(float, row), strict=True))
            if check_prior_row(point) == "":
                broad.append(point)
                break
        else:
            raise ValueError(
                f"Broad prior seed {index} exhausted {MAX_BROAD_PROPOSALS} "
                "proposals; "
                "check the project prior and Fisher bounds."
            )
    return focused, broad
