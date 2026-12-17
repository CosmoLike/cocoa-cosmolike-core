"""Draw complete focused and independent broad banks for a survey likelihood.

Each forecast uses its own probe and priors. Every sampled parameter must
have a column in the joint precision, including every varying quadratic
bias. The broad bank draws independently from the full Cobaya prior.
"""

import numpy as np
from cobaya.parameterization import Parameterization
from cobaya.prior import Prior

from .common import FOCUSED_INNER, FOCUSED_SHELL, draw_focused_rows
from .survey_points import MAX_BROAD_PROPOSALS, _inside_test_region


# A weakly constrained shear forecast can need millions of joint normal
# proposals to fill its outer shell after the cosmology bounds are applied.
MAX_SURVEY_PROPOSALS = 100_000_000


def _draw_controls(
    count,  # points per bank
    seed,  # common seed for separate random streams
):
    """Require supported deterministic row counts and independent stream seeds."""
    if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= 25:
        raise ValueError(f"count={count!r} must be an integer from 1 through 25.")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError(f"seed={seed!r} must be an integer.")


def _draw_setup(info):
    """Build the actual Cobaya prior and fixed coordinates for draw checks."""
    prior = Prior(
        parameterization=Parameterization(info_params=info["params"]),
        info_prior=info.get("prior"),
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
    return prior, prior_names, fixed, use_emulator


def _check_prior_row(
    point,  # sampled coordinate dictionary
    prior,  # actual Cobaya prior
    prior_names,  # ordered coordinates
    fixed,  # fixed values used by the external cuts
    use_emulator,  # apply the tighter dark-energy range
):
    """Accept only joint rows inside the Cobaya prior and test region."""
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


def draw_broad_points(
    *,
    info,  # resolved model
    seed=10137,  # base seed for independent prior streams
    count=25,  # number of rows
):
    """Draw an independent Cobaya-prior bank with the numerical test cuts.

    Arguments:
      info  = resolved Cobaya input with sampled priors and external hard cuts.
      seed  = integer seed; broad row i uses stream [seed, 1, i].
      count = number of prior rows, integer from 1 through 25.

    Returns:
      List of count sampled-parameter dictionaries.

    Raises:
      ValueError for unsupported controls, non-hard external weights, or an
      exhausted row budget.
    Side effects: none.
    """
    _draw_controls(count=count, seed=seed)
    prior, prior_names, fixed, use_emulator = _draw_setup(info=info)
    broad = []
    for index in range(count):
        generator = np.random.default_rng([seed, 1, index])
        for _ in range(MAX_BROAD_PROPOSALS):
            row = prior.sample(ignore_external=True, random_state=generator)[0]
            point = dict(zip(prior_names, map(float, row), strict=True))
            reason = _check_prior_row(
                point=point,
                prior=prior,
                prior_names=prior_names,
                fixed=fixed,
                use_emulator=use_emulator,
            )
            if reason == "":
                broad.append(point)
                break
        else:
            raise ValueError(
                f"Broad prior seed {index} exhausted {MAX_BROAD_PROPOSALS} "
                "proposals; check the project prior and numerical test region."
            )
    return broad


def draw_joint_points(
    *,
    info,  # resolved model
    names,  # all sampled coordinates in Fisher order
    center,  # fiducial values
    precision,  # full Fisher matrix
    bounds,  # lower and upper limits, in Fisher order
    seed=10137,  # base seed for independent streams
    count=25,  # rows in each bank
):
    """Draw the joint Fisher bank and a separate broad-prior bank.

    Every sampled parameter has a Fisher coordinate, including active
    quadratic bias. The focused bank has 13 rows in the joint 68% region
    and 12 in the outer 95% shell at count=25. Smaller counts select
    proportionate rows of that same fixed-seed bank. Each candidate must
    satisfy Fisher bounds, Cobaya priors, external hard cuts and the common
    numerical test region.

    Arguments:
      info      = resolved Cobaya input with sampled priors and hard cuts.
      names     = ordered list of every sampled parameter name.
      center    = finite floating array [n] in the order of names.
      precision = finite symmetric positive-definite floating array [n, n].
      bounds    = (lower, upper) float arrays [n] with lower < upper.
      seed      = integer seed for independent focused and broad streams.
      count     = number of rows per bank, integer from 1 through 25.

    Returns:
      (focused, broad), each a list of count sampled-parameter dictionaries.

    Raises:
      ValueError for incomplete or invalid Fisher inputs, unsupported controls,
      non-hard external weights, or an exhausted draw budget.
    Side effects: none.
    """
    _draw_controls(count=count, seed=seed)
    if (not isinstance(names, list) or not names
            or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != len(names)):
        raise ValueError(
            f"Fisher names {names!r} must be a nonempty list of unique strings; "
            "supply every sampled parameter once."
        )
    dimension = len(names)
    if (not isinstance(center, np.ndarray) or center.shape != (dimension,)
            or not np.issubdtype(center.dtype, np.floating)
            or not np.isfinite(center).all()):
        raise ValueError(
            f"Fisher center must be a finite float array of shape ({dimension},); "
            "supply the sampled center in Fisher order."
        )
    if (not isinstance(precision, np.ndarray)
            or precision.shape != (dimension, dimension)
            or not np.issubdtype(precision.dtype, np.floating)
            or not np.isfinite(precision).all()):
        raise ValueError(
            f"Fisher precision must be a finite float array of shape "
            f"({dimension}, {dimension}); supply the full joint matrix."
        )
    if not np.allclose(precision, precision.T, rtol=1.e-10, atol=1.e-10):
        raise ValueError(
            "Fisher precision is asymmetric; supply a symmetric full joint matrix."
        )
    try:
        root = np.linalg.cholesky(precision)
    except np.linalg.LinAlgError as error:
        raise ValueError(
            "Fisher precision is not positive definite; supply the full "
            "joint Fisher matrix."
        ) from error
    if (not isinstance(bounds, tuple) or len(bounds) != 2
            or any(not isinstance(bound, np.ndarray)
                   or bound.shape != (dimension,)
                   or not np.issubdtype(bound.dtype, np.floating)
                   or np.isnan(bound).any() for bound in bounds)):
        raise ValueError(
            f"Fisher bounds must be two float arrays of shape ({dimension},) "
            "without NaN; supply lower and upper bounds in Fisher order."
        )
    lower, upper = bounds
    if np.any(lower >= upper):
        raise ValueError(
            "Fisher lower bounds must be below upper bounds in every dimension; "
            "correct the saved bounds."
        )
    prior, prior_names, fixed, use_emulator = _draw_setup(info=info)
    missing = sorted(set(prior_names) - set(names))
    extra = sorted(set(names) - set(prior_names))
    if missing or extra:
        raise ValueError(
            f"Joint Fisher names differ from sampled parameters: missing {missing}, "
            f"extra {extra}; compute the Fisher matrix for every varying parameter."
        )
    focused_points = {}

    def check_focused_row(row):
        """Check the remaining joint cuts after the coordinate bounds."""
        point = {}
        for name, value in zip(names, row, strict=True):
            point[name] = float(value)
        reason = _check_prior_row(
            point=point,
            prior=prior,
            prior_names=prior_names,
            fixed=fixed,
            use_emulator=use_emulator,
        )
        if reason == "":
            focused_points[row.tobytes()] = point
        return reason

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
        max_proposals=MAX_SURVEY_PROPOSALS,
        bounds=bounds,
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

    broad = draw_broad_points(info=info, seed=seed, count=count)
    return focused, broad
