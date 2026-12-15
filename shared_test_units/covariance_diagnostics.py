"""Compare covariance choices with paired fixed-truth Gaussian residuals.

Postprocessing is the fixed observable covariance used to draw noise around
one unchanged model prediction. Each candidate inverse covariance evaluates
the same residuals, with no parameter fitting or degrees-of-freedom
subtraction. Its chi-square survival probability is the probability to
exceed that statistic under a chi-square law with one degree of freedom per
retained observable. Replacing one saved component in the Postprocessing
total identifies cancellations without inverting an isolated component.

The public function reads in-memory matrices and writes no files.
"""

import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import chi2

from .covariance_metrics import _positive_covariance, forecast_metrics, metric_shifts
from .covariance_profiles import HALO, comparison_pairs, trial_names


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
    n_rows = truth_factor.shape[0]
    candidate_factor = None
    if not reference:
        candidate_factor = np.linalg.cholesky(candidate)
    generator = np.random.default_rng(seed)
    chi_square = np.empty(n_mocks, dtype=np.float64)
    for start in range(0, n_mocks, _MOCK_BATCH):
        stop = min(start + _MOCK_BATCH, n_mocks)
        standard_noise = generator.standard_normal((n_rows, stop - start))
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
    pte = chi2.sf(chi_square, df=n_rows)
    histogram, edges = np.histogram(pte, bins=_HISTOGRAM_EDGES)
    quantiles = np.quantile(pte, q=_QUANTILES)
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
