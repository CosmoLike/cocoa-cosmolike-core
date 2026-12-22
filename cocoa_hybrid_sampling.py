"""Hybrid-emulator minimization, profile and Nautilus runs for one project.

In a hybrid example, trained emulators supply the matter power spectra and
CosmoLike computes the survey projections. The default input is a project's
evaluate YAML, with the initial point in sampler.evaluate.override. The
MCMC configuration option can also load a joint model and find a point from
its Cobaya references. Every mode evaluates its initial point first.

Physical-theory Nautilus examples call the same run() with hybrid=False.
They read EXAMPLE_NAUTILUS<n>.yaml and keep its theory and likelihood
choices. The hybrid default still enforces use_emulator: 2 and the
networks' fixed neutrino mass. Both choices use the same Nautilus sampler,
prior accounting, MPI pool and GetDist output.

The score every mode works with is -2 log posterior: the chi2-like quantity
-2 (log prior + log likelihood). Smaller is better, and differences in it
are the units of the chi2 comparisons used across these projects.

MODES

minimize   Search for the smallest -2 log posterior with emcee, an ensemble
           sampler: a set of points called walkers moves through parameter
           space, and each proposed move is built from the positions of
           other walkers, so steps automatically follow the lengths and
           directions of the cloud (no hand-tuned step size). Two move
           types are mixed: a differential-evolution (DE) move steps along
           the difference of two other walkers (80%), and a DE snooker move
           uses three other walkers to build the step (20%), which handles
           long, curved degeneracies better.

           The search is annealed. Sampling the posterior raised to the
           power 1/T (temperature T < 1) concentrates the walkers near the
           highest-posterior region; the smaller T is, the more the
           ensemble behaves like a hill climber. Each stage of the ladder
           T = 1.0, 0.25, 0.1, 0.005, 0.001 restarts the walkers around
           the best point found so far, with a proposal cloud of
           covariance (parameter covariance)*T/3, and keeps the best point
           ever seen: wide, warm stages can still cross between nearby
           basins, and cold stages polish the minimum.

profile    Fix one sampled parameter at each value of a grid and rerun the
           same annealed search over the remaining parameters. The curve
           of minimized scores against the fixed value is a profile of the
           posterior; priors are included, so it is not a pure likelihood
           profile. The grid is centered on a saved minimization result
           (--minfile), which this mode requires and verifies.

nautilus   Nested sampling with the Nautilus package: a set of live points
           shrinks from the full prior toward high likelihood, estimating
           the Bayesian evidence and weighted posterior samples; neural
           networks learn the likelihood boundary to propose new points.
           Cobaya's independent one-parameter priors are sampled directly
           by Nautilus; any external (joint) prior factor enters the
           likelihood exactly once instead.

OPTIONS (all modes)

--input    Cobaya YAML to read. The default depends on the launcher.
--root     Folder whose chains/ subfolder receives every output file
           (default: the project folder).
--outroot  Basename of the output files (default: EXAMPLE_EMUL2_<MODE><n>).
           An existing Nautilus prefix requires --resume.
--check    Evaluate one starting point, print the sampled-parameter
           order and both scores, then stop without sampling. The point is
           the sampler.evaluate.override block of the YAML (or of
           --fiducial) when one exists; the MCMC configurations have none,
           so for them --check draws the starting point from each sampled
           parameter's Cobaya reference distribution with a fixed seed
           (42), retrying until the posterior is finite. That draw checks
           the pipeline end to end, but it is a seeded random point, not
           a fiducial model.
--seed     Random seed for the walker draws and for Nautilus (default 42).

OPTIONS (minimize and profile)

--nstw     emcee steps per walker in each temperature stage (default 200).
--fiducial
           Optional evaluate YAML for the initial point.
--cov      Text file with a sampled-parameter covariance; its header must
           list the parameter names in the printed sampled order. Without
           it, the prior covariance is used. The covariance shapes the
           starting walker clouds and the profile grid width: its standard
           deviations are a search scale, not posterior error bars.

OPTIONS (profile)

--profile  Exact sampled parameter name to fix (default ns).
--factor   Half-width of the profile grid, in units of the parameter's
           proposal standard deviation (default 1).
--numpts   Number of grid points before the saved minimum's own value is
           merged in (default 11).
--minfile  JSON record written by the matching minimization run; required
           outside --check.

OPTIONS (nautilus)

--nlive    Live points (default 1000). --neff is the target effective
           posterior sample count (default 15000). --maxfeval caps the
           total likelihood calls (default 5000000), including earlier calls on resume.
           --flive is the stopping fraction of evidence in the live set
           (default 0.01). --nnetworks is the number of boundary networks
           (default 4).
--split-threshold
           Set the volume criterion for splitting a proposal bound
           (default 100 for new runs).
--parallel-sampler / --no-parallel-sampler
           Under MPI, enable or disable reuse of workers for proposal work.
           New runs train networks and draw proposals on the coordinator
           by default. These options control how Nautilus proposes points
           while keeping the likelihood and priors fixed. A resume inherits
           each option from the run record unless it is supplied again.
--resume   Continue an unfinished checkpoint at the same output prefix.
           The input, sampled order, seed, MPI ranks, OpenMP threads,
           --nlive, --flive and --nnetworks must match the run record.
           --neff, --maxfeval and the proposal options may change.

RUNNING

Serial:    python EXAMPLE_EMUL2_MINIMIZE1.py --check
MPI:       mpirun -n 4 python EXAMPLE_EMUL2_MINIMIZE1.py
Nautilus records use <root>/chains/<outroot>.yaml; minimization and profile
records use .json. These accompany the mode's own files
(.txt table, .<name>.txt profile rows, or Nautilus chain files).

MPI ranks own their Cobaya models and native library state. Likelihood
tasks exchange parameter arrays and scores. Optional sampler maps also
exchange training arrays, network weights and proposal bounds. Projects
call this driver from the numbered example scripts.
"""

import argparse
from contextlib import nullcontext
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import yaml

# Set before importing numerical libraries or Cobaya on every MPI rank, since
# they read these variables when they load or first initialize. One BLAS thread
# per rank leaves the cores to the MPI ranks and CosmoLike's OpenMP threads; an
# empty CUDA_VISIBLE_DEVICES keeps the emulators on the CPU; COBAYA_NOMPI makes
# each rank's Cobaya act as one process, because every rank owns its own model.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["BLIS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["COBAYA_NOMPI"] = "1"

import numpy as np

# Each MPI process installs its own model before entering the worker loop.
_MODEL = None


def _mpi_world():
    """Return rank and world size without initializing MPI for serial use."""
    # SLURM_NTASKS describes the allocation. Plain Python in an eight-task
    # batch script can still be the only process. Use the step or MPI world
    # size, checking all hints before accepting a singleton.
    size_keys = (
        "OMPI_COMM_WORLD_SIZE",
        "PMI_SIZE",
        "PMIX_SIZE",
        "MV2_COMM_WORLD_SIZE",
        "SLURM_STEP_NUM_TASKS",
    )
    advertised_size = None
    for key in size_keys:
        if key in os.environ:
            advertised_size = int(os.environ[key])
            if 1 < advertised_size:
                break

    # Some MPI launchers supply a rank without a size. In that case even
    # rank zero must ask MPI, or it could start an independent sampler.
    # A zero rank in an explicitly one-task step needs no MPI runtime.
    rank_keys = (
        "OMPI_COMM_WORLD_RANK",
        "PMI_RANK",
        "PMIX_RANK",
        "MV2_COMM_WORLD_RANK",
    )
    mpi_rank_seen = False
    nonzero_rank = 0 < int(os.environ.get("SLURM_PROCID", "0"))
    for key in rank_keys:
        if key in os.environ:
            mpi_rank_seen = True
            if 0 < int(os.environ[key]):
                nonzero_rank = True
    if not nonzero_rank:
        if 1 == advertised_size or (advertised_size is None and not mpi_rank_seen):
            return 0, 1

    from mpi4py import MPI
    world = MPI.COMM_WORLD
    size = world.Get_size()
    if (advertised_size is not None and 1 < advertised_size
            and advertised_size != size):
        raise RuntimeError(
            f"MPI launcher advertises {advertised_size} ranks, but "
            f"mpi4py sees {size}; use a matching MPI installation"
        )
    if nonzero_rank and 1 == size:
        raise RuntimeError(
            "The launcher reports a nonzero rank but mpi4py sees one process. "
            "Use a matching MPI installation."
        )
    return world.Get_rank(), size


def _assert_prefix_unused(
    prefix,    # output path without extension
    suffixes,  # files that belong to this output prefix
):
    for suffix in suffixes:
        existing = Path(str(prefix)+suffix)
        if existing.exists():
            raise FileExistsError(
                f"{existing} already exists; select a new --outroot"
            )


def _collection_labels(model, collection):
    """Map Cobaya's component labels to their output column names."""
    from cobaya.conventions import (
        OutPar,
        get_chi2_label,
        get_chi2_name,
        get_minuslogpior_name,
        get_minuslogprior_label,
    )

    labels = collection._cached_labels.copy()
    labels[OutPar.minuslogprior] = r"-\log\pi"
    labels[OutPar.chi2] = r"\chi^2"
    for prior_name in model.prior:
        column = get_minuslogpior_name(prior_name)
        labels[column] = get_minuslogprior_label(prior_name)
    for likelihood_name in model.likelihood:
        column = get_chi2_name(likelihood_name)
        labels[column] = get_chi2_label(likelihood_name)
    return labels


def evaluate(model, values):
    """Return log prior and log likelihood for one ordered sampled point.

    Arguments:
        model  = the Cobaya model of this process.
        values = the full sampled point [n_sampled], ordered exactly as
                 model.parameterization.sampled_params() lists the names.
    Returns:
        (log prior, log likelihood), floats. A point outside the prior
        returns (-inf, -inf) without calling the likelihood.
    Raises:
        ValueError on non-finite inputs or an invalid model score.
    """
    values = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("sampled parameters must be finite")
    point = dict(zip(model.parameterization.sampled_params(), values, strict=True))
    prior = float(model.logprior(params_values=point))
    if prior == -np.inf:
        return prior, -np.inf
    # Hybrid background emulators need the derived-parameter store enabled.
    likelihood, _ = model.loglike(
        params_values=point, cached=False, return_derived=True)
    if not np.isfinite(prior) or np.isnan(likelihood) or likelihood == np.inf:
        raise ValueError("the hybrid model returned an invalid score")
    return prior, float(likelihood)


def log_probability(values, fixed, fixed_value, temperature):
    """Evaluate the tempered posterior, restoring a fixed profile coordinate.

    Arguments:
      values      = sampled point; the reduced point [n_sampled - 1] with the profile
                    coordinate removed when fixed >= 0, or the full ordered point
                    [n_sampled] when fixed = -1.
      fixed       = index of the profiled coordinate in the full point, or -1.
      fixed_value = value re-inserted at index `fixed` when fixed >= 0, rebuilding the
                    full ordered point.
      temperature = divisor of the log posterior; 1 is the true posterior.

    Returns:
      float (log prior + log likelihood)/temperature. A point outside the
      prior returns -inf, which emcee treats as zero probability.
    """
    if fixed >= 0:
        values = np.insert(values, fixed, fixed_value)
    prior, likelihood = evaluate(model=_MODEL, values=values)
    return (prior+likelihood)/temperature


def nested_likelihood(values, cobaya_output=False):
    """Exclude the independent prior already represented by Nautilus.

    Arguments:
      values        = full sampled point [n_sampled] in the model's order.
      cobaya_output = True also returns the prior, likelihood and derived values as
                      Nautilus blobs, so the weighted rows can be written without
                      reevaluation.

    Returns:
      float log likelihood plus any external prior factor: Cobaya's full
      log prior minus its independent one-parameter part, which Nautilus
      samples. A point outside the prior returns -inf. With cobaya_output,
      a tuple (score, *log priors, *log likelihoods, *derived) instead.
    """
    if cobaya_output:
        result = _MODEL.logposterior(values, cached=False, return_derived=True)
        if result.logpost == -np.inf:
            nmissing = len(_MODEL.likelihood) + len(_MODEL.parameterization.derived_params())
            return (-np.inf, *result.logpriors, *([np.nan] * nmissing))
        if not np.isfinite(result.logprior) or np.isnan(result.loglike) or result.loglike == np.inf:
            raise ValueError("the hybrid model returned an invalid score")
        score = result.loglike + sum(result.logpriors[1:])
        return (score, *result.logpriors, *result.loglikes, *result.derived)

    result = _MODEL.logposterior(values, cached=False, return_derived=True)
    if result.logpost == -np.inf:
        return -np.inf
    if not np.isfinite(result.logprior) or not np.isfinite(result.loglike):
        raise ValueError("the hybrid model returned an invalid score")
    return result.loglike + sum(result.logpriors[1:])


def minimize(start, covariance, steps, pool, rng, fixed=-1):
    """Minimize -2 log posterior by annealed emcee sampling.

    Each temperature stage draws walkers around the best point so far with
    covariance covariance*temperature/3, samples the posterior raised to
    1/temperature and keeps the best point ever seen. Dividing by 3 keeps
    the starting cloud well inside the region the stage should refine,
    while the tempered posterior still lets walkers climb outward. A
    profile search starts its ladder at 0.3 rather than 1.0 because the
    outer minimization already located the basin; the remaining stages
    only need to re-polish after one coordinate moved. These ladders, the
    /3 width and the 80/20 mixture of differential-evolution (DE) and DE
    snooker moves are those of Cocoa's
    projects/example/EXAMPLE_PROFILE1.py.

    Arguments:
        start      = full sampled point [n_sampled], in the model's sampled order.
        covariance = [n_sampled, n_sampled] covariance in that order; the fixed row and
                     column are removed before walkers are drawn.
        steps      = emcee steps per walker in each temperature stage (--nstw).
        pool       = schwimmbad MPIPool on the master rank, or None for a serial run.
        rng        = numpy Generator that draws the starting walkers.
        fixed      = index of the parameter held at start[fixed], or -1 for none.
    Returns:
        (best point [n_sampled] including any fixed value, its -2 log posterior)
    """
    import emcee

    fixed_value = 0.0
    center = np.array(start, dtype=float)
    if fixed >= 0:
        fixed_value = center[fixed]
        center = np.delete(center, fixed)
        covariance = np.delete(np.delete(covariance, fixed, axis=0), fixed, axis=1)
    dimension = len(center)
    if dimension == 0:
        return np.array(start, dtype=float), -2*sum(evaluate(_MODEL, start))
    # emcee's snooker move splits the walkers into four groups and draws one
    # walker from each of the other three, so even a one-parameter profile needs
    # several; eight leave two per group. The usual 3*dimension remains for
    # large models.
    walkers = max(8, 3*dimension)
    # Pool size counts only the workers. Keep the established ensemble
    # size and random draw order for a given number of MPI ranks.
    if pool is not None:
        walkers = max(walkers, pool.size+1)
    best = center.copy()
    best_score = log_probability(best, fixed, fixed_value, 1.0)
    temperatures = (1.0, 0.25, 0.1, 0.005, 0.001)
    if fixed >= 0:
        temperatures = (0.3, 0.1, 0.005, 0.001)
    for temperature in temperatures:
        initial = rng.multivariate_normal(
            mean=best, cov=covariance*temperature/3.0, size=walkers)
        # Draw within the prior so an invalid starting ensemble fails clearly.
        # Retry only rejected walkers; every accepted score is reused by emcee.
        initial_scores = np.full(walkers, -np.inf)
        probability = partial(
            log_probability,
            fixed=fixed,
            fixed_value=fixed_value,
            temperature=1.0,
        )
        if pool is None:
            initial_scores[:] = list(map(probability, initial))
        else:
            initial_scores[:] = pool.map(probability, initial)
        # Resample failed walkers in their original order so a second
        # rejection cannot change which random draw the next walker gets.
        for row in range(walkers):
            for attempt in range(1000):
                if np.isfinite(initial_scores[row]):
                    break
                if attempt == 999:
                    raise ValueError(
                        "cannot initialize walkers; reduce the proposal covariance"
                    )
                initial[row] = rng.multivariate_normal(
                    mean=best, cov=covariance*temperature/3.0,
                )
                initial_scores[row] = probability(initial[row])
        sampler = emcee.EnsembleSampler(
            nwalkers=walkers, ndim=dimension, log_prob_fn=log_probability,
            args=(fixed, fixed_value, temperature), pool=pool,
            moves=[(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)])
        # skip_initial_state_check drops emcee's test that the starting
        # walkers are linearly independent: a cold stage draws nearly
        # identical walkers, which that test would reject even though the DE
        # moves re-spread the ensemble in practice. Skipping means no
        # independence check runs at all; the finite-score loop above only
        # guarantees finite starting scores, a different property.
        state = emcee.State(initial, log_prob=initial_scores/temperature)
        sampler.run_mcmc(initial_state=state, nsteps=steps,
                         skip_initial_state_check=True)
        # emcee stores (log prior + log likelihood)/temperature; multiplying by
        # the temperature restores the log posterior, so all stages share one scale.
        scores = sampler.get_log_prob(flat=True)*temperature
        if not np.any(np.isfinite(scores)):
            raise ValueError("all sampled posterior scores are non-finite")
        index = int(np.nanargmax(scores))
        if scores[index] > best_score:
            best = sampler.get_chain(flat=True)[index].copy()
            best_score = float(scores[index])
        print(f"temperature={temperature:g}, -2 log posterior={-2*best_score:.8g}",
              flush=True)
    if fixed >= 0:
        best = np.insert(best, fixed, fixed_value)
    return best, -2*best_score


def parser_for(
    mode,                    # minimize, profile or nautilus
    project,                 # survey project directory
    example,                 # case number used in the default paths
    hybrid=True,             # use the EMUL2 theory route
    mcmc_config=False,       # take the hybrid model from its MCMC YAML
    fiducial_example=None,   # evaluate YAML number supplying the initial point
    parents=(),              # optional parser supplying the project's --case option
):
    """Use the same public command options in every survey project."""
    parser = argparse.ArgumentParser(description=__doc__, parents=parents)
    input_name = f"EXAMPLE_EMUL2_EVALUATE{example}.yaml"
    output_name = f"EXAMPLE_EMUL2_{mode.upper()}{example}"
    if not hybrid:
        input_name = f"EXAMPLE_NAUTILUS{example}.yaml"
        output_name = f"EXAMPLE_NAUTILUS{example}"
    fiducial_path = None
    if mcmc_config:
        input_name = f"mcmc/EXAMPLE_EMUL2_MCMC{example}.yaml"
        if fiducial_example is not None:
            fiducial_path = project/f"EXAMPLE_EVALUATE{fiducial_example}.yaml"
    if mcmc_config or mode in ("minimize", "profile"):
        parser.add_argument("--fiducial", type=Path,
                            default=fiducial_path,
                            help="evaluate YAML for the initial point, if supplied")
    parser.add_argument("--input", type=Path,
                        default=project/input_name)
    parser.add_argument("--root", type=Path, default=project)
    parser.add_argument("--outroot", default=output_name)
    parser.add_argument("--check", action="store_true",
                        help="evaluate the starting point (the evaluate override if the YAML has one, else a seeded reference draw) and print parameter order; no sampling")
    parser.add_argument("--seed", type=int, default=42)
    if mode in ("minimize", "profile"):
        parser.add_argument("--nstw", type=int, default=200)
        parser.add_argument("--cov", type=Path,
                            help="sampled-parameter covariance with ordered names in its header")
    if mode == "profile":
        parser.add_argument("--profile", metavar="NAME", default="ns",
                            help="exact sampled parameter name (default: %(default)s)")
        parser.add_argument("--factor", type=float, default=1.0)
        parser.add_argument("--numpts", type=int, default=11)
        parser.add_argument("--minfile", type=Path, required=False,
                            help="JSON record written by the matching minimization example")
    if mode == "nautilus":
        parser.add_argument("--nlive", type=int, default=1000)
        parser.add_argument("--maxfeval", type=int, default=5_000_000,
                            help="total likelihood evaluation cap (default: %(default)s)")
        parser.add_argument(
            "--neff", type=int, default=15000,
            help="minimum effective posterior sample count (default %(default)s)",
        )
        parser.add_argument("--flive", type=float, default=0.01)
        parser.add_argument("--nnetworks", type=int, default=4)
        parser.add_argument(
            "--split-threshold", type=float,
            help="bound-splitting volume criterion (new runs use 100, resume inherits)",
        )
        parser.add_argument(
            "--parallel-sampler", action=argparse.BooleanOptionalAction,
            help="reuse MPI workers for proposal work (new runs off, resume inherits)",
        )
        parser.add_argument("--resume", action="store_true",
                            help="continue this prefix's unfinished Nautilus checkpoint")
    return parser


def load_model(filename, hybrid=True, fiducial=None, mcmc_config=False,
               profile=None, resolve_start=True):
    """Load a Cobaya configuration on CPU without writing its outputs.

    Refuses (ValueError) a hybrid likelihood without use_emulator: 2,
    a CAMB theory or CAMB matter source, an mnu other than the fixed
    0.06 eV the emulator networks assume, and a
    sampler.evaluate.override block that misses a sampled parameter.

    Arguments:
        filename    = Path of the project's Cobaya YAML.
        hybrid      = enforce emulator restrictions when True; False retains the
                      physical theory specified by the YAML without these restrictions.
        fiducial    = optional path to a separate evaluate YAML for the starting point.
        mcmc_config = allow joint likelihoods and obtain a reference point from Cobaya
                      when the MCMC input has no explicit evaluate override.
        profile     = optional exact sampled name to validate before evaluating a
                      point.
    Returns:
        (Cobaya model, sampled parameter names in sampled order,
         start point [n_sampled] from sampler.evaluate.override,
         SHA-256 hex digest of the YAML bytes, which ties a profile to the
         minimization it starts from)
    """
    from cobaya.model import get_model
    from cobaya.yaml import yaml_load_file

    info = yaml_load_file(str(filename))
    point_info = info if fiducial is None else yaml_load_file(str(fiducial))
    point = point_info.get("sampler", {}).get("evaluate", {}).get("override", {})
    use_reference = mcmc_config and fiducial is None and "mcmc" in info.get("sampler", {})
    info.pop("sampler", None)
    info.pop("output", None)
    if hybrid:
        theories = info.get("theory", {})
        camb_names = ("camb", "camb.camb", "cobaya.theories.camb.camb.camb")
        for name, options in theories.items():
            theory_class = (options or {}).get("class")
            if name in camb_names or theory_class in camb_names:
                raise ValueError("EMUL2 needs emulator theory providers in place of CAMB")
            is_matter = name == "emulmps" or theory_class == "emulmps"
            if theory_class is not None:
                is_matter = is_matter or str(theory_class).endswith(".emulmps")
            if is_matter:
                matter_args = (options or {}).get("extra_args") or {}
                lin_source = str(matter_args.get("lin_source", "emul")).lower()
                boost_source = str(matter_args.get("boost_source", "emul")).lower()
                if lin_source == "camb" or boost_source == "camb":
                    raise ValueError(
                        "EMUL2 requires emulmps lin_source and boost_source "
                        "to be 'emul'"
                    )
        likelihoods = list(info["likelihood"].values())
        if mcmc_config:
            likelihoods = [options for options in likelihoods
                           if options is not None and "use_emulator" in options]
            if not likelihoods:
                raise ValueError("the MCMC configuration needs a hybrid survey likelihood")
        for options in likelihoods:
            if not isinstance(options, dict) or options.get("use_emulator") != 2:
                raise ValueError("hybrid examples require use_emulator: 2 in every likelihood")
            options["print_datavector"] = False
        mass = (info.get("params") or {}).get("mnu")
        if isinstance(mass, dict):
            mass = mass.get("value")
        if isinstance(mass, bool):
            raise ValueError("these hybrid networks require fixed mnu=0.06 eV")
        try:
            numeric_mass = float(mass)
        except (TypeError, ValueError):
            numeric_mass = np.nan
        if not np.isfinite(numeric_mass) or abs(numeric_mass-0.06) > 1e-12:
            raise ValueError("these hybrid networks require fixed mnu=0.06 eV")
        if "emulbaosn" in theories:
            baosn = theories["emulbaosn"] or {}
            theories["emulbaosn"] = baosn
            extra_args = baosn.get("extra_args") or {}
            baosn["extra_args"] = extra_args
            extra_args["device"] = "cpu"
    model = get_model(info)
    names = list(model.parameterization.sampled_params())
    start = None
    try:
        # Cobaya can add parameters through component defaults. Check its final
        # sampled list before get_valid_point evaluates the model on each rank.
        if profile is not None and profile not in names:
            allowed_names = ", ".join(names)
            raise ValueError(
                f"--profile {profile!r} is not a sampled parameter name. "
                f"Choose one of: {allowed_names}."
            )
        # Workers validate the name and construct the model, then wait for
        # evaluations; only the coordinator needs a reference start.
        if use_reference and resolve_start:
            # Cobaya divides max_tries by the sampled dimension when finding
            # a finite posterior. Allow 50 reference points to be evaluated.
            start, _ = model.get_valid_point(
                max_tries=50*len(names), random_state=np.random.default_rng(42))
        elif not use_reference:
            missing = [name for name in names if name not in point]
            if missing:
                raise ValueError(f"sampler.evaluate.override must specify {missing}")
            start = np.array([point[name] for name in names], dtype=float)
    except Exception:
        model.close()
        raise
    fingerprint = hashlib.sha256(filename.read_bytes()).hexdigest()
    return model, names, start, fingerprint


def _plain_nautilus_rows(model, points, log_weight, log_like):
    """Append the full posterior score to weighted Nautilus samples.

    Nautilus already sampled the independent prior. Its saved log_like
    contains the ordinary likelihood plus any external prior, so adding
    the independent prior once recovers Cobaya's full log posterior.
    Zero-weight rows with undefined scores carry no posterior mass and
    cannot enter a finite GetDist table.
    """
    rows = []
    for values, raw_weight, likelihood in zip(
            points, log_weight, log_like, strict=True):
        weight = float(np.exp(raw_weight))
        if not np.isfinite(weight):
            raise ValueError("Nautilus returned a non-finite sample weight")
        internal = float(model.prior.logps_internal(values))
        score = -2.0*(internal + likelihood)
        if (not np.all(np.isfinite(values)) or not np.isfinite(likelihood)
                or not np.isfinite(internal) or not np.isfinite(score)):
            if weight == 0.0:
                continue
            raise ValueError("positive-weight Nautilus sample has invalid score")
        rows.append(np.concatenate(([weight, -likelihood], values, [score])))
    return np.asarray(rows, dtype=float).reshape(-1, points.shape[1]+3)


def run_nautilus(model, pool, args, prefix, names, cobaya_output=False, resume=False):
    """Sample with each exact independent prior and save weighted GetDist rows.

    Arguments:
        model         = Cobaya model; its prior.pdf gives the one-parameter priors.
        pool          = schwimmbad MPIPool on the master rank, or None.
        args          = parsed stopping options and resolved sampler settings.
        prefix        = output path without extension.
        names         = sampled parameter names in sampled order.
        cobaya_output = record weighted rows and model settings for Cobaya post.
        resume        = restore an existing compatible Nautilus checkpoint.
    Returns:
        dict for the YAML run record: converged, log_evidence, evaluations,
        posterior_samples and effective_samples.
    Side effects:
        Writes <prefix>_checkpoint.hdf5. When posterior samples exist, also
        writes <prefix>.1.txt (weight, -log likelihood including any external
        prior factor, sampled parameters, then derived chi2 = -2 log posterior)
        and <prefix>.paramnames.
    """
    # Plain chains derive chi2 from the posterior. Reserve the column
    # before Nautilus creates a checkpoint or evaluates any samples.
    if not cobaya_output and "chi2" in names:
        raise ValueError("sampled parameter chi2 conflicts with chain score")

    from nautilus import Prior, Sampler

    class LineStatusSampler(Sampler):
        """Keep flushed progress available in an MPI log during sampling."""

        def print_status(self, status='', header=False, end='\n'):
            """Preserve the Nautilus row and send it as a complete line."""
            super().print_status(status=status, header=header, end='\n')

    prior = Prior()
    for name, distribution in zip(names, model.prior.pdf, strict=True):
        prior.add_parameter(key=name, dist=distribution)
    # Nautilus finishes each map before it switches between network training,
    # proposal draws and likelihood evaluations. These maps can share workers.
    sampler_pool = pool if args.parallel_sampler else None
    likelihood = partial(nested_likelihood, cobaya_output=True) if cobaya_output else nested_likelihood
    sampler = LineStatusSampler(
        prior=prior, likelihood=likelihood, pass_dict=False,
        pool=(pool, sampler_pool), n_live=args.nlive, n_networks=args.nnetworks,
        split_threshold=args.split_threshold,
        filepath=str(prefix)+"_checkpoint.hdf5", resume=resume, seed=args.seed)
    converged = sampler.run(
        f_live=args.flive, n_eff=args.neff, n_like_max=args.maxfeval,
        verbose=True, discard_exploration=True)
    chain = Path(str(prefix)+".1.txt")
    parameter_names = Path(str(prefix)+".paramnames")
    effective_samples = float(sampler.n_eff)
    if not np.isfinite(effective_samples) or effective_samples <= 0:
        print(f"Nautilus effective sample size is {effective_samples:g}. "
              "A posterior chain requires a finite positive value. "
              "The checkpoint is saved.", flush=True)
        if resume:
            # The old weights describe an earlier checkpoint. Keep the
            # native samples, but do not present those weights as current.
            chain.unlink(missing_ok=True)
            parameter_names.unlink(missing_ok=True)
            if cobaya_output:
                Path(str(prefix)+".updated.yaml").unlink(missing_ok=True)
                Path(str(prefix)+".updated.dill").unlink(missing_ok=True)
        return {"converged": False, "log_evidence": None,
                "evaluations": int(sampler.n_like), "posterior_samples": 0,
                "effective_samples": 0.0}
    # Resuming reweights every retained sample. Replace the whole derived
    # chain after writing it, so old and new weights are never appended.
    temporary_chain = chain.with_suffix(".txt.tmp")
    temporary_chain.unlink(missing_ok=True)
    if cobaya_output:
        from cobaya.collection import SampleCollection
        from cobaya.output import get_output

        points, log_weight, _, blobs = sampler.posterior(return_blobs=True)
        weights = np.exp(log_weight)
        npoints = int(np.count_nonzero(weights))
        nprior = len(model.prior)
        nscore = nprior + len(model.likelihood)
        with get_output(prefix=str(prefix)) as output:
            output.check_and_dump_info(None, model.info(), check_compatible=False)
            collection = SampleCollection(model, output, name="1", sample_type="nested",
                                          file_name=str(temporary_chain))
            for values, weight, blob in zip(points, weights, blobs, strict=True):
                if weight > 0:
                    scores = list(blob)
                    collection.add(values, logpriors=scores[:nprior], loglikes=scores[nprior:nscore],
                                   derived=scores[nscore:], weight=weight)
            collection.out_update()
            columns = collection.columns[2:]
            labels = _collection_labels(model=model, collection=collection)
    else:
        points, log_weight, log_like = sampler.posterior()
        plain_rows = _plain_nautilus_rows(
            model, points, log_weight, log_like)
        npoints = len(plain_rows)
        np.savetxt(temporary_chain, plain_rows,
                   header="weight neg_log_likelihood "
                          +" ".join(names)+" chi2")
        columns = names + ["chi2"]
        labels = model.parameterization.labels().copy()
        labels["chi2"] = r"\chi^2_{\rm post}"
    temporary_names = parameter_names.with_suffix(".paramnames.tmp")
    with temporary_names.open("w") as output:
        for name in columns:
            label = labels.get(name, name)
            derived = "*" if name not in names else ""
            output.write(f"{name}{derived} {label}\n")
    temporary_chain.replace(chain)
    temporary_names.replace(parameter_names)
    return {"converged": bool(converged), "log_evidence": float(sampler.log_z),
            "evaluations": int(sampler.n_like), "posterior_samples": npoints,
            "effective_samples": effective_samples}


def _run_nautilus_record(model, pool, args, prefix, record, hybrid, mcmc_config):
    """Keep a run record beside its checkpoint and verify it before resuming.

    Arguments:
        model, pool, args, prefix = the arguments passed to run_nautilus.
        record              = output metadata, including input fingerprints and sampled
                              order.
        hybrid, mcmc_config = the launcher choices affecting the model and rows.
    Returns:
        None. The run's final status goes in record and on disk.
    Side effects:
        Locks the output prefix for the sampler, writes its YAML record, and
        lets run_nautilus save the checkpoint and weighted posterior. Resolves
        args.split_threshold and args.parallel_sampler against the run record.
    """
    from cobaya.output import FileLock

    record_path = Path(str(prefix)+".yaml")
    checkpoint = Path(str(prefix)+"_checkpoint.hdf5")
    record["hybrid"] = hybrid
    record["mcmc_config"] = mcmc_config
    record["nlive"] = args.nlive
    record["flive"] = args.flive
    record["nnetworks"] = args.nnetworks
    record["neff"] = args.neff
    record["maxfeval"] = args.maxfeval
    temporary_record = record_path.with_suffix(".yaml.tmp")
    with FileLock(filename=str(record_path)):
        saved = {}
        if args.resume:
            if not record_path.is_file() or not checkpoint.is_file():
                raise FileNotFoundError(
                    f"--resume requires both {record_path} and {checkpoint}"
                )
            saved = yaml.safe_load(record_path.read_text())
            if not isinstance(saved, dict) or saved.get("converged") is True:
                raise ValueError(
                    f"{record_path} must describe an unfinished Nautilus run"
                )
            # Nautilus restores its RNG and trained bounds, but it builds
            # the live-point and batch settings from the new invocation.
            fixed_keys = (
                "input_sha256",
                "fiducial_sha256",
                "parameters",
                "mode",
                "seed",
                "mpi_ranks",
                "omp_threads",
                "hybrid",
                "mcmc_config",
                "nlive",
                "flive",
                "nnetworks",
            )
            for key in fixed_keys:
                previous = saved.get(key)
                requested = record.get(key)
                if previous != requested:
                    raise ValueError(
                        f"Cannot resume {prefix}: {key} was {previous!r}, "
                        f"requested {requested!r}. Use the original setting or a new prefix."
                    )
        else:
            suffixes = (
                ".json",
                ".yaml",
                "_checkpoint.hdf5",
                ".1.txt",
                ".paramnames",
                ".updated.yaml",
                ".updated.dill",
            )
            _assert_prefix_unused(prefix=prefix, suffixes=suffixes)
        # The proposal settings can change at a restart. The likelihood and
        # priors remain pinned by the checks above so the saved points keep
        # their meaning. Inherit old settings when a resume leaves them out.
        previous_settings = {
            "split_threshold": saved.get("split_threshold", 100.0),
            "parallel_sampler": saved.get("parallel_sampler", False),
        }
        previous_threshold = previous_settings["split_threshold"]
        if (type(previous_threshold) not in (int, float)
                or not np.isfinite(previous_threshold) or previous_threshold <= 0):
            raise ValueError(
                f"{record_path} records split_threshold={previous_threshold!r}. "
                "Restore the run YAML with its finite positive threshold."
            )
        if type(previous_settings["parallel_sampler"]) is not bool:
            raise ValueError(
                f"{record_path} records parallel_sampler="
                f"{previous_settings['parallel_sampler']!r}. "
                "Restore the run YAML with its boolean parallel_sampler setting."
            )
        if args.split_threshold is None:
            args.split_threshold = previous_threshold
        if args.parallel_sampler is None:
            args.parallel_sampler = previous_settings["parallel_sampler"]
        args.parallel_sampler = args.parallel_sampler and pool is not None
        settings = {
            "split_threshold": args.split_threshold,
            "parallel_sampler": args.parallel_sampler,
        }
        record.update(settings)
        if args.resume:
            if settings != previous_settings:
                history = saved.get("sampler_settings_history") or []
                record["sampler_settings_history"] = history + [previous_settings]
            saved.update(record)
            record = saved
            temporary_record.write_text(yaml.safe_dump(record, sort_keys=False))
            temporary_record.replace(record_path)
        else:
            # Record the model before the first batch creates a checkpoint.
            with record_path.open("x") as output:
                yaml.safe_dump(record, output, sort_keys=False)
        result = run_nautilus(model=model, pool=pool, args=args, prefix=prefix,
                              names=record["parameters"], cobaya_output=mcmc_config,
                              resume=args.resume)
        record.update(result)
        temporary_record.write_text(yaml.safe_dump(record, sort_keys=False))
        temporary_record.replace(record_path)


def _validated_minimum_score(minimum, fingerprint, names):
    """Check a saved minimum before evaluating its point in this model."""
    required = (
        "point",
        "minus2_log_posterior",
        "input_sha256",
        "parameters",
    )
    if not isinstance(minimum, dict) or minimum.get("mode") != "minimize":
        raise ValueError("--minfile must be a minimize JSON record")
    for key in required:
        if key not in minimum:
            raise ValueError(f"--minfile is missing {key}; use a minimize JSON record")
    if minimum["input_sha256"] != fingerprint or minimum["parameters"] != names:
        raise ValueError("minimum was produced with a different YAML or parameter order")
    score = minimum["minus2_log_posterior"]
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise ValueError("--minfile minus2_log_posterior must be a finite number")
    try:
        numeric_score = float(score)
    except OverflowError as error:
        raise ValueError(
            "--minfile minus2_log_posterior must be a finite number"
        ) from error
    if not np.isfinite(numeric_score):
        raise ValueError("--minfile minus2_log_posterior must be a finite number")
    return numeric_score


def run(mode, project, example=1, hybrid=True, mcmc_config=False, fiducial_example=None):
    """Run a serial or MPI example, with one initialized model per process.

    Arguments:
        mode             = "minimize", "profile" or "nautilus".
        project          = project directory, a Path or string.
        example          = fixed number in the input and output names, or None to read
                           --case from the command line. The selected numbered YAML
                           must exist in the project, including when --input overrides
                           it.
        hybrid           = False for physical-theory Nautilus examples, whose default
                           input is EXAMPLE_NAUTILUS<example>.yaml. Other modes use
                           hybrid=True.
        mcmc_config      = use mcmc/EXAMPLE_EMUL2_MCMC<example>.yaml for hybrid runs.
        fiducial_example = evaluate YAML number for an explicit starting point. A
                           --case launcher can supply a function of the case number; a
                           result of None leaves the starting point to the sampled
                           configuration.
    Side effects:
        Parses the command line and sets the module's _MODEL. Except with
        --check, writes a YAML Nautilus record (JSON for minimize/profile)
        and result files. Nautilus --resume updates the unfinished run at
        the requested prefix.
    """
    global _MODEL
    if not hybrid and mode != "nautilus":
        raise ValueError("Physical-theory examples must select mode='nautilus'.")
    if mcmc_config and not hybrid:
        raise ValueError("The MCMC configuration option requires hybrid mode.")
    parents = []
    if example is None:
        # Read only the case before constructing the case-specific defaults.
        # The full parser below handles --help, all overrides and unknown flags.
        selector = argparse.ArgumentParser(add_help=False)
        case_option = selector.add_argument(
            "--case",
            type=int,
            metavar="N",
            help="case number of an existing project YAML (required)",
        )
        choice, _ = selector.parse_known_args()
        example = choice.case
        if callable(fiducial_example):
            fiducial_example = None if example is None else fiducial_example(example)
        case_option.required = True
        parents.append(selector)
    parser = parser_for(
        mode=mode,
        project=Path(project),
        example=example,
        hybrid=hybrid,
        mcmc_config=mcmc_config,
        fiducial_example=fiducial_example,
        parents=parents,
    )
    args = parser.parse_args()
    if parents:
        case_yaml = parser.get_default("input")
        if 1 > args.case or not case_yaml.is_file():
            parser.error(f"--case {args.case} has no numbered configuration at {case_yaml}")
    # getattr gives 1 for an option this mode does not define, so the check passes it.
    for key in ("nstw", "numpts", "factor", "nlive", "maxfeval", "neff", "nnetworks"):
        value = getattr(args, key, 1)
        if not np.isfinite(value) or value <= 0:
            parser.error(f"--{key} must be positive")
    if args.seed < 0 or args.seed >= 2**32:
        parser.error(f"--seed received {args.seed}; supply an integer in [0, 2**32)")
    if mode == "profile" and not args.check and args.minfile is None:
        parser.error("--minfile is required: first run the matching minimization")
    if mode == "nautilus":
        if not 0 < args.flive < 1:
            parser.error("--flive must lie between zero and one")
        if args.split_threshold is not None and (
            not np.isfinite(args.split_threshold) or args.split_threshold <= 0
        ):
            parser.error(
                f"--split-threshold received {args.split_threshold}. "
                "Supply a finite positive volume threshold."
            )
    # Each emcee sampler copies NumPy's global random state when it is built; rng
    # draws the starting walkers; Nautilus receives the seed directly.
    np.random.seed(args.seed)
    rng = np.random.default_rng(seed=args.seed)
    fiducial = getattr(args, "fiducial", None)
    profile = getattr(args, "profile", None)
    rank, ranks = _mpi_world()
    _MODEL, names, start, fingerprint = load_model(
        filename=args.input, hybrid=hybrid, fiducial=fiducial,
        mcmc_config=mcmc_config, profile=profile,
        resolve_start=(rank == 0 and ranks == 1),
    )
    try:
        if mode == "profile":
            fixed = names.index(profile)
        context = nullcontext(None)
        if ranks > 1:
            from schwimmbad import MPIPool
            context = MPIPool()
        with context as pool:
            # Worker ranks serve evaluations here until the master closes the pool.
            if pool is not None and not pool.is_master():
                pool.wait()
                return
            if start is None:
                start, _ = _MODEL.get_valid_point(
                    max_tries=50*len(names),
                    random_state=np.random.default_rng(42),
                )
            prior, likelihood = evaluate(model=_MODEL, values=start)
            if not np.isfinite(prior+likelihood):
                raise ValueError("the YAML fiducial has a non-finite prior or likelihood")
            print("Sampled parameter order:", dict(enumerate(names)), flush=True)
            print(f"Fiducial log prior={prior:.10g}, log likelihood={likelihood:.10g}", flush=True)
            if args.check:
                return
            prefix = args.root/"chains"/args.outroot
            prefix.parent.mkdir(parents=True, exist_ok=True)
            output_lock = nullcontext()
            if mode != "nautilus":
                from cobaya.output import FileLock
                output_lock = FileLock(filename=str(prefix)+".json")
            with output_lock:
                if mode != "nautilus":
                    suffixes = (".json", ".yaml", "_checkpoint.hdf5", ".1.txt", ".paramnames")
                    if mcmc_config:
                        suffixes += (".updated.yaml", ".updated.dill")
                    # The result tables themselves: an interrupted run can leave one
                    # without its JSON record, and a restart must not overwrite it.
                    if mode == "minimize":
                        suffixes += (".txt",)
                    else:
                        suffixes += (f".{profile}.txt",)
                    _assert_prefix_unused(prefix=prefix, suffixes=suffixes)
                record = {"input": str(args.input.resolve()), "input_sha256": fingerprint,
                          "parameters": names, "mode": mode, "seed": args.seed,
                          "omp_threads": os.environ.get("OMP_NUM_THREADS"), "mpi_ranks": ranks}
                if fiducial is not None:
                    record["fiducial"] = str(fiducial.resolve())
                    record["fiducial_sha256"] = hashlib.sha256(fiducial.read_bytes()).hexdigest()
                if mode == "nautilus":
                    _run_nautilus_record(model=_MODEL, pool=pool, args=args, prefix=prefix,
                                         record=record, hybrid=hybrid, mcmc_config=mcmc_config)
                else:
                    covariance = _MODEL.prior.covmat(ignore_external=True)
                    if args.cov is not None:
                        lines = args.cov.read_text().splitlines()
                        if not lines:
                            raise ValueError("--cov file is empty; supply a named covariance")
                        header = lines[0].lstrip("# ").split()
                        if header != names:
                            raise ValueError("--cov header must match the printed parameter order")
                        covariance = np.loadtxt(args.cov, ndmin=2)
                    if covariance.shape != (len(names), len(names)):
                        raise ValueError("proposal covariance has the wrong shape")
                    if not np.all(np.isfinite(covariance)) or not np.allclose(covariance, covariance.T):
                        raise ValueError("proposal covariance must be finite and symmetric")
                    covariance = 0.5*(covariance+covariance.T)
                    # Cholesky raises LinAlgError unless the covariance is positive
                    # definite; the factor itself is not used.
                    np.linalg.cholesky(covariance)
                    if mode == "minimize":
                        best, score = minimize(start=start, covariance=covariance,
                                               steps=args.nstw, pool=pool, rng=rng)
                        record.update({"point": best.tolist(), "minus2_log_posterior": score,
                                       "nstw": args.nstw})
                        temporary_table = Path(str(prefix)+".txt.tmp")
                        np.savetxt(temporary_table, [np.append(best, score)],
                                   header=" ".join(names)+" minus2_log_posterior")
                        temporary_table.replace(Path(str(prefix)+".txt"))
                    else:
                        minimum = json.loads(args.minfile.read_text())
                        saved_score = _validated_minimum_score(
                            minimum=minimum,
                            fingerprint=fingerprint,
                            names=names,
                        )
                        start = np.array(minimum["point"], dtype=float)
                        prior, likelihood = evaluate(model=_MODEL, values=start)
                        # Re-evaluating the saved minimum must reproduce its saved
                        # score: an operational compatibility check. 0.02 in
                        # -2 log posterior is far below the 0.2 regression tolerance
                        # of the chi2 tests; a trip means this model no longer
                        # reproduces the saved record. A changed YAML, emulator
                        # networks or sampled-parameter order are the usual causes,
                        # though any change to the evaluation can do it.
                        if not np.isfinite(prior) or not np.isfinite(likelihood):
                            raise ValueError("the saved minimum has a non-finite model score")
                        score_difference = abs(-2*(prior+likelihood)-saved_score)
                        if not (score_difference <= 0.02):
                            raise ValueError("the saved minimum score no longer matches this model")
                        # 0.999999 confidence turns an unbounded or very wide prior into
                        # finite grid limits spanning essentially its full support.
                        bounds = _MODEL.prior.bounds(confidence=0.999999)
                        # The grid half-width is --factor proposal standard deviations
                        # of the fixed parameter, clipped to the finite prior bounds.
                        width = args.factor*np.sqrt(covariance[fixed, fixed])
                        lower = max(bounds[fixed, 0], start[fixed]-width)
                        upper = min(bounds[fixed, 1], start[fixed]+width)
                        if lower > upper:
                            raise ValueError(
                                "profile grid is outside the prior's finite "
                                "confidence bounds; reduce --factor or use "
                                "a minimum inside those bounds"
                            )
                        # np.unique sorts the grid, merging in the minimum's own value once.
                        grid = np.unique(np.append(np.linspace(lower, upper, args.numpts), start[fixed]))
                        rows = []
                        for value in grid:
                            initial = start.copy()
                            initial[fixed] = value
                            best, score = minimize(start=initial, covariance=covariance,
                                                   steps=args.nstw, pool=pool, rng=rng, fixed=fixed)
                            rows.append(np.concatenate(([value, score], best)))
                        table = Path(str(prefix)+f".{names[fixed]}.txt")
                        temporary_table = Path(str(table)+".tmp")
                        np.savetxt(temporary_table, rows,
                                   header=names[fixed]+" minus2_log_posterior "+" ".join(names))
                        temporary_table.replace(table)
                        record.update({"profile": names[fixed], "grid": grid.tolist(),
                                       "minfile": str(args.minfile), "nstw": args.nstw})
                if mode != "nautilus":
                    record_path = Path(str(prefix)+".json")
                    temporary_record = Path(str(record_path)+".tmp")
                    temporary_record.write_text(json.dumps(record, indent=2)+"\n")
                    temporary_record.replace(record_path)
    finally:
        _MODEL.close()
        _MODEL = None
