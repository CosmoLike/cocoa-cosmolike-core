"""Distribute and score the w0wa survey calculations.

How to read this module
-----------------------
Start at W0waAccuracyDriver.main for the project-facing run. Read
_plan_row_jobs and evaluate_pool to see how fixed parameter points keep
their row identities across MPI ranks. Then follow the selection and
standalone scoring entry points. Skip output formatting on a first pass.
A stored reference is a previously checked high-accuracy data vector;
an anchor is the exact setting and points that make it safe to reuse.
Provenance records the input files and settings that produced a result.
A digest is a SHA-256 value used here to detect changes to those inputs.

Start at W0waAccuracyDriver.main for project test_w0wa_accuracy.py.
The row scheduler keeps a common warm-up and the original point order.
The two standalone scorers check the fixed-dark-energy baseline and
the combined postprocessing setting against the stored references.
"""

from math import ceil
from pathlib import Path
import math
from statistics import median
import argparse
from copy import deepcopy
import json
import os
import sys

import numpy as np

from . import reference_store
from .common import post_angular_boost
from .worker_process import required_omp_threads
from .w0wa_accuracy import W0waAccuracyCore


# Distribute independent data-vector rows among MPI evaluation workers.
#
# An evaluation job computes one numerical setting at an ordered point bank.
# Large jobs can use several ranks. Each part starts from the original
# warm-up point. The returned arrays preserve row order and timing pairs.

def _plan_row_jobs(
    counts,  # number of points per setting
    costs,  # fixed relative work per point
    size,  # MPI rank count
):
    """Assign ranks to row groups while retaining each setting's point order.

    Each job evaluates one numerical setting at ``count`` points. Its
    estimated work includes one extra warm-up calculation before timing.
    Groups are split only when doing so helps occupy the available ranks;
    the returned owner list maps each interleaved group to one MPI rank.

    Arguments:
      counts = positive point counts, one per numerical setting.
      costs = fixed relative work for one point at each setting.
      size = number of available MPI ranks.

    Returns:
      List of owner lists, one rank number for each group of each setting.

    Raises:
      ValueError if a count, cost or rank count cannot describe a valid
      job plan; stopping prevents points from being silently omitted.
    """
    if 1 > size or len(counts) != len(costs) or not counts:
        raise ValueError("Supply one cost per nonempty job and at least one rank.")
    work = []
    for count, cost in zip(counts, costs, strict=True):
        if 0 >= count or not np.isfinite(cost) or 0 >= cost:
            raise ValueError("Each row job needs a positive row count and a finite positive cost.")
        # The extra evaluation warms the model before timed point rows.
        work.append((count + 1) * cost)

    # With few jobs, give spare ranks to the largest remaining group.
    parts = [1] * len(counts)
    if len(counts) < size:
        for _ in range(size - len(counts)):
            largest = 0
            for index, count in enumerate(counts):
                if parts[index] >= count:
                    continue
                load = (ceil(count / parts[index]) + 1) * costs[index]
                if load > largest:
                    largest = load
                    selected = index
            if 0 == largest:
                break
            parts[selected] += 1
    else:
        # Larger scans already occupy the node. Split only settings that
        # would exceed the average load of one rank by themselves.
        average = sum(work) / size
        for index, load in enumerate(work):
            parts[index] = min(size, counts[index], ceil(load / average))

    chunks = []
    for index, count in enumerate(counts):
        for part in range(parts[index]):
            rows = len(range(part, count, parts[index]))
            chunks.append(((rows + 1) * costs[index], index, part))
    owners = [[None] * n for n in parts]
    loads = [0.] * size
    # Place expensive groups first, balancing the accumulated rank work.
    # A rank cannot own two groups of the same setting, since those groups
    # are meant to run simultaneously across independent workers.
    for cost, index, part in sorted(chunks, key=lambda item: -item[0]):
        available = (rank for rank in range(size) if rank not in owners[index])
        rank = min(available, key=loads.__getitem__)
        owners[index][part] = rank
        loads[rank] += cost
    return owners


def evaluate_row_jobs(
    jobs,  # evaluate() keyword dictionaries with ordered nonempty rows
    mpi_comm,  # MPI communicator, or None for serial execution
    run_jobs,  # callable that evaluates a job list, such as evaluate_all
    costs=None,  # optional fixed weights for a runner accepting explicit owners
    root_only=False,  # only rank zero will score this batch
    row_owners=None,  # optional MPI rank for each row of each paired measurement
):
    """Evaluate jobs with enough row groups to occupy available MPI ranks.

    Rank zero restores the original order and writes split results.
    Without weights the caller retains the equal division of rows.

    Arguments:
      jobs       = ordered evaluate() keyword dictionaries, each with rows and
                   target.
      row_owners = one sequence per job, in its original point order. Use identical
                   ranks for points timed at several settings. Each worker keeps the
                   order of the rows assigned to it.
      mpi_comm   = MPI communicator, or None for one process.
      run_jobs   = callable accepting (jobs, mpi_comm, root_only) returning results
                   in job order; every result has vectors, costs, mask, precision
                   and readback arrays (controls reported by the compiled
                   model after it applied the requested setting).

    Returns:
      A list of complete evaluation results in the original job order,
      or None on the other ranks when root_only is requested.

    Raises:
      ValueError when inputs, row coverage, shapes or survey setup differ.
    """
    if not jobs:
        return run_jobs(jobs=jobs, mpi_comm=mpi_comm)
    targets = set()
    for job in jobs:
        target = Path(job['target'])
        if target in targets:
            raise ValueError(
                f'Evaluation target {target} is repeated; require one file per '
                'setting and choose distinct target paths'
            )
        targets.add(target)
        if not job['rows']:
            raise ValueError(
                f'Evaluation target {target} has zero rows; require at least one '
                'point per setting and provide a nonempty point bank'
            )
    size = 1 if mpi_comm is None else mpi_comm.Get_size()
    if row_owners is not None:
        if costs is not None or len(jobs) != len(row_owners):
            raise ValueError("Paired jobs need one rank list per job and no cost weights.")
        for job, owners in zip(jobs, row_owners, strict=True):
            if len(owners) != len(job["rows"]):
                raise ValueError(f"{job['target']}: assign one rank per timing row.")
            for rank in owners:
                if type(rank) is not int or not 0 <= rank < size:
                    raise ValueError(f"Timing rank {rank} must be in [0, {size}).")
    if 1 == size or (row_owners is None and costs is None and size <= len(jobs)):
        if root_only:
            return run_jobs(jobs=jobs, mpi_comm=mpi_comm, root_only=True)
        return run_jobs(jobs=jobs, mpi_comm=mpi_comm)

    options = {}
    if row_owners is not None:
        options['owners'] = []
    elif costs is not None:
        plan = _plan_row_jobs(
            counts=[len(job['rows']) for job in jobs],
            costs=costs,
            size=size,
        )
        owners = []
        for group in plan:
            owners.extend(group)
        options['owners'] = owners

    expanded = []
    groups = []
    temporary = []
    base_parts = size // len(jobs)
    extra_parts = size % len(jobs)
    for job_index, job in enumerate(jobs):
        rows = job['rows']
        if row_owners is not None:
            # Group even a sparse subset by the original point's owner.
            # Renumbering reused rows would move their timing partners.
            grouped = {}
            for index, rank in enumerate(row_owners[job_index]):
                grouped.setdefault(rank, []).append(index)
            options['owners'].extend(grouped)
            partitions = list(grouped.values())
        elif costs is None:
            parts = min(base_parts + int(job_index < extra_parts), len(rows))
        else:
            parts = len(plan[job_index])
        if row_owners is None:
            partitions = []
            for part in range(parts):
                partitions.append(list(range(part, len(rows), parts)))
        if row_owners is not None or costs is not None:
            if 1 == len(partitions):
                groups.append([(list(range(len(rows))), len(expanded))])
                expanded.append(job)
                continue
        slices = []
        for part, indices in enumerate(partitions):
            chunk_rows = []
            for index in indices:
                chunk_rows.append(rows[index])
            target = Path(job['target'])
            chunk_target = target.with_name(
                f'{target.stem}_part{part}{target.suffix}'
            )
            chunk_job = dict(job)
            chunk_job['rows'] = chunk_rows
            chunk_job['target'] = chunk_target
            chunk_job['warmup'] = job.get('warmup', rows[-1])
            expanded.append(chunk_job)
            temporary.append(chunk_target)
            slices.append((indices, len(expanded) - 1))
        groups.append(slices)
    complete = None
    error = None
    try:
        measured = run_jobs(jobs=expanded, mpi_comm=mpi_comm, root_only=True, **options)
        if 0 == mpi_comm.Get_rank():
            complete = _join_row_jobs(jobs=jobs, groups=groups, measured=measured)
            for job, group, result in zip(jobs, groups, complete, strict=True):
                if 'deferred_error' in result:
                    continue
                if (costs is None and row_owners is None) or 1 < len(group):
                    np.savez_compressed(job["target"], **result)
            for path in temporary:
                path.unlink(missing_ok=True)
                path.with_suffix(".json").unlink(missing_ok=True)
    except Exception as caught:
        error = f"rank {mpi_comm.Get_rank()}: {type(caught).__name__}: {caught}"
    errors = mpi_comm.allgather(error)
    if any(errors):
        raise RuntimeError("; ".join(message for message in errors if message))
    if root_only:
        return complete
    return mpi_comm.bcast(complete, root=0)


def _join_row_jobs(
    jobs,  # settings and their complete banks
    groups,  # original row indices and worker result index for each part
    measured,  # rank results read once on rank zero
):
    """Verify the numerical setup and restore each point to its original row."""
    complete = []
    for job_index, job in enumerate(jobs):
        rows = job['rows']
        slices = groups[job_index]
        # A broad setting evaluated ahead of the selection walk can be
        # unnecessary. Keep its failure until the walk requests that row.
        failure = None
        if job.get("speculative"):
            for _, index in slices:
                if "deferred_error" in measured[index]:
                    failure = measured[index]
                    break
        if failure is not None:
            complete.append(failure)
            continue
        first = measured[slices[0][1]]
        if first['vectors'].ndim != 2:
            raise ValueError(
                f'{job["target"]}: first part has vectors {first["vectors"].shape}; '
                'require a 2-D array of rows and retained bins, then repeat '
                'the evaluation'
            )
        width = first['vectors'].shape[1]
        vectors = np.empty((len(rows), width), dtype=first['vectors'].dtype)
        costs = np.empty((len(rows), 2), dtype=first['costs'].dtype)
        filled = np.zeros(len(rows), dtype=bool)
        for indices, measured_index in slices:
            result = measured[measured_index]
            vector_shape = (len(indices), width)
            if result['vectors'].shape != vector_shape:
                raise ValueError(
                    f'{job["target"]}: part has vectors {result["vectors"].shape}; '
                    f'require {vector_shape} and repeat the evaluation'
                )
            cost_shape = (len(indices), 2)
            if result['costs'].shape != cost_shape:
                raise ValueError(
                    f'{job["target"]}: part has costs {result["costs"].shape}; '
                    f'require {cost_shape} and repeat the evaluation'
                )
            for key in ('mask', 'precision', 'readback'):
                if not np.array_equal(result[key], first[key]):
                    raise ValueError(
                        f'{job["target"]}: parts differ in {key}; require the same '
                        'survey and numerical setup on every rank, then repeat '
                        'the evaluation'
                    )
            for position, index in enumerate(indices):
                if not 0 <= index < len(rows):
                    raise ValueError(
                        f'{job["target"]}: row index {index} is outside the range '
                        f'0 to {len(rows)-1}; repeat the evaluation'
                    )
                if filled[index]:
                    raise ValueError(
                        f'{job["target"]}: point-bank row {index} was evaluated '
                        'twice; require one result per row and repeat the evaluation'
                    )
                vectors[index] = result['vectors'][position]
                costs[index] = result['costs'][position]
                filled[index] = True
        if not filled.all():
            missing = np.flatnonzero(~filled).tolist()
            raise ValueError(
                f'{job["target"]}: point-bank rows {missing} were not evaluated; '
                'require one result per row and repeat the evaluation'
            )
        result = dict(first)
        result['vectors'] = vectors
        result['costs'] = costs
        complete.append(result)

    return complete


# Schedule the focused and broad w0wa comparisons on one MPI team.
#
# A setting costs a model warm-up on each rank that receives it, plus one
# evaluation per assigned point. Use the fixed costs supplied by the survey.
# No timing file enters this calculation.

def pooled_owners(
    counts,  # number of points at each numerical setting
    weights,  # fixed cost per model evaluation, including warm-up
    size,  # MPI ranks in the job
    split_heavy=False,  # long postprocessing grids must start on multiple ranks
):
    """Return one owner per point in the input order of each setting.

    Try successively smaller groups of the most expensive remaining work.
    A group of three points costs four evaluations because it has a warm-up.
    For each grouping, deal the largest groups first. A rank may work on
    several settings, but needs only one model per setting. Prefer the
    shortest expected wait for the last rank, breaking ties by total work.
    """
    if not counts or len(counts) != len(weights) or size < 1:
        raise ValueError("Require one cost per setting and a positive MPI size.")
    for count, weight in zip(counts, weights, strict=True):
        if count < 1 or weight <= 0 or not math.isfinite(weight):
            raise ValueError("Each setting needs rows and a finite positive cost.")

    parts = [1] * len(counts)
    if split_heavy:
        # Even with many cheap settings, split an expensive grid before
        # searching for the best assignment. Only fixed weights enter here.
        typical = median(weights)
        for job, weight in enumerate(weights):
            if weight > 2 * typical:
                # Leave room for each group's extra warm-up. A row
                # twelve times as expensive starts with four groups.
                minimum = max(2, math.ceil(weight / (3 * typical)))
                parts[job] = min(minimum, counts[job], size)
    best = None
    # Allow several groups per rank. Cheap models can fill the remaining
    # time on ranks that received fewer expensive points.
    for _ in range(3 * size + 1):
        chunks = []
        split = None
        largest = 0.0
        for job, count in enumerate(counts):
            for part in range(parts[job]):
                rows = range(part, count, parts[job])
                cost = (1 + len(rows)) * weights[job]
                chunks.append((cost, job, part))
            if parts[job] < min(count, size):
                work = count * weights[job] / parts[job]
                if work > largest:
                    largest = work
                    split = job

        if len(chunks) >= size or split is None:
            loads = [0.0] * size
            groups = []
            for number in parts:
                groups.append([None] * number)
            for cost, job, part in sorted(chunks, reverse=True):
                owner = None
                for rank in range(size):
                    if rank in groups[job]:
                        continue
                    if owner is None or loads[rank] < loads[owner]:
                        owner = rank
                groups[job][part] = owner
                loads[owner] += cost
            score = (max(loads), sum(loads))
            if best is None or score < best:
                best = score
                best_groups = groups
        if split is None:
            break
        parts[split] += 1

    owners = []
    for job, group in enumerate(best_groups):
        owners.append([group[row % len(group)] for row in range(counts[job])])
    return owners


def evaluate_pool(
    jobs,  # independent focused and broad evaluations, each with its own target
    comm,  # the MPI communicator, or None
    cost,  # survey's fixed cost function
    evaluate,  # survey's batch evaluator
    root_only=False,  # only the writer needs the large postprocessing results
    post=False,  # combine identical theory requests in the native scan
):
    """Run expensive groups first and put results back in request order."""
    size = 1 if comm is None else comm.Get_size()
    weights = [cost(job) for job in jobs]
    if post:
        order, owners = post_schedule(
            jobs=jobs,
            weights=weights,
            size=size,
        )
    else:
        order = sorted(range(len(jobs)), key=weights.__getitem__, reverse=True)
        owners = pooled_owners(
            counts=[len(jobs[index]["rows"]) for index in order],
            weights=[weights[index] for index in order],
            size=size,
        )

    # order maps from dispatch position to input job. Schedule costly work first
    # without changing the order expected by callers.
    ranked = [jobs[index] for index in order]
    measured = evaluate_row_jobs(
        jobs=ranked,
        mpi_comm=comm,
        run_jobs=evaluate,
        row_owners=owners,
        root_only=root_only,
    )
    if measured is None:
        return None

    # zip pairs each returned measurement with its original index. Scatter into those
    # positions before comparing settings.
    results = [None] * len(jobs)
    for index, result in zip(order, measured, strict=True):
        results[index] = result
    return results


def previous_references(
    references,  # current and published lookups, indexed by reference name
    store,  # this run's store
    step,  # the earlier step that must have succeeded
    comm,  # MPI communicator or None
):
    """Look up missing references once and agree on one plan before dispatch.

    Reuse is provisional until the new model supplies the precision and
    mask. Only rank zero needs to read a previous run's files.
    """
    problem = None
    if comm is None or comm.Get_rank() == 0:
        try:
            for reference in references.values():
                if reference["entry"] is not None:
                    continue
                entry = reference_store.previous_run_entry(
                    context=store,
                    key=reference["key"],
                    step=step,
                )
                if entry is not None:
                    reference["entry"] = entry
                    reference["previous"] = True
        except Exception as error:
            problem = str(error)

    # Broadcast a read error along with the reference choices so no rank enters the
    # next collective alone.
    if comm is not None:
        problem, references = comm.bcast((problem, references), root=0)
    if problem is not None:
        raise RuntimeError(f"Cannot resolve reference inputs for {step}. {problem}")
    return references


def previous_matches(
    reference,  # a tentative earlier reference
    anchor,  # fresh baseline predictions, precision and mask
    count=None,  # number of rows in the requested bank, if different
):
    """Turn a mismatched earlier reference into a miss before using any row."""
    if not reference.get("previous"):
        return True
    if count is None:
        count = len(anchor["vectors"])

    # The new baseline fixes the mask and precision. A mismatch turns this tentative
    # hit into a fresh calculation.
    try:
        reference_store.check_entry(
            entry=reference["entry"],
            precision=anchor["precision"],
            mask=anchor["mask"],
            count=count,
        )
    except ValueError:
        reference["key"]["reason"] = "Earlier reference differs from the current data."
        reference["entry"] = None
        reference["previous"] = False
        return False
    return True


def prediction(result):
    """Raise a deferred failure only if selection needs this broad setting."""
    if "deferred_error" in result:
        raise RuntimeError(result["deferred_error"])
    return result


# Only local multipliers can change within a group. The integration level
# affects lens-bin initialization. All other settings, including the full
# CAMB request, have to match before we can use an existing prediction.
MULTIPLIERS = (
    "integration_accuracy_ss",
    "integration_accuracy_gs",
    "integration_accuracy_gg",
)


def post_groups(jobs):
    """Group untimed low-level integrations with identical theory and rows.

    Return lists of job indices. Keep costly high-order rules separate
    so each can use the full node. Each survey calls this for one probe.
    """
    groups = []
    signatures = []
    for index, job in enumerate(jobs):
        setting = job["setting"]
        native = setting["likelihood"].copy()
        # A shared trial must specify every multiplier so the worker can
        # apply its integration rule and then restore the original one.
        if (native["integration_accuracy"] not in (0, 1)
                or native.get("use_baryon_pca", False)
                or any(key not in native for key in MULTIPLIERS)):
            groups.append([index])
            signatures.append(None)
            continue

        # Remove only quadrature multipliers from the copy. A difference in CAMB, the
        # probe or the ordered points requires its own group.
        for key in MULTIPLIERS:
            native.pop(key)
        signature = (job["probe"], setting["camb"], native, job["rows"])
        if signature in signatures:
            group = signatures.index(signature)
            groups[group].append(index)
        else:
            signatures.append(signature)
            groups.append([index])
    return groups


def post_schedule(
    jobs,  # all broad settings and any missing references
    weights,  # fixed costs, including one CAMB call per point
    size,  # MPI rank count
):
    """Keep settings sharing CAMB on the same rank for a given point.

    One theory evaluation supplies a group of cheap quadratures. Account
    for their native work and for restoring the original prediction.
    """
    groups = post_groups(jobs)
    costs = []
    for group in groups:
        work = weights[group[0]]
        if len(group) > 1:
            for index in group:
                work += max(0.10, weights[index] - 1.0)
        costs.append(work)

    # Sorting the indices by descending cost preserves the original group identifiers.
    # Every trial sharing a CAMB result needs the same owner.
    order = sorted(range(len(groups)), key=costs.__getitem__, reverse=True)
    plan = pooled_owners(
        counts=[len(jobs[groups[i][0]]["rows"]) for i in order],
        weights=[costs[i] for i in order],
        size=size,
        split_heavy=True,
    )
    indices = []
    owners = []
    for position, group in enumerate(order):
        for index in groups[group]:
            if len(groups[group]) > 1:
                jobs[index] = dict(jobs[index], integration_group=group)
            indices.append(index)
            owners.append(plan[position])
    return indices, owners


def worker_jobs(
    jobs,  # settings after splitting over MPI ranks
    owners,  # one owner for each group of rows
    rank,  # current MPI rank
):
    """Yield a primary calculation and its other integration rules per rank.

    The caller reads one file per original job, just as it does without
    shared predictions. Trial files retain the original point order.
    """
    work = []
    leaders = {}
    for job, owner in zip(jobs, owners, strict=True):
        if owner != rank:
            continue
        item = job.copy()
        group = item.pop("integration_group", None)
        if group is None:
            work.append(item)
            continue

        # The first job in a group runs CAMB. setdefault below creates its trial list
        # on first use and returns the same list thereafter.
        if group not in leaders:
            leaders[group] = item
            work.append(item)
            continue
        leader = leaders[group]
        if item["rows"] != leader["rows"]:
            raise ValueError("Integration trials must use the same ordered points.")
        controls = item["setting"]["likelihood"]
        rule = {name: controls[name] for name in MULTIPLIERS}
        leader.setdefault("trials", []).append((str(item["target"]), rule))
    return work


def integration_sweep(
    ci,  # project native interface
    like,  # warmed up joint or shear likelihood
    read,  # masked-vector getter
    baseline,  # prediction from the original quadrature
    trials,  # output names and alternate multipliers
    extra,  # output name -> lists of predictions and native times
    precision,  # inverse covariance for the original rule
):
    """Repeat only CosmoLike at the current CAMB point, then restore the rule.

    The native time covers the likelihood call, excluding the setter.
    A zero CAMB time marks a reused prediction. These measurements never
    enter the paired MCMC timing step.
    """
    from time import perf_counter

    import numpy as np

    original = {key: getattr(like, key) for key in MULTIPLIERS}
    data = np.asarray(ci.get_dv_masked())

    # The final pair has no output path. It reapplies the original rule and checks
    # that the original vector is recovered.
    for target, rule in trials + [(None, original)]:
        for key, value in rule.items():
            setattr(like, key, value)
        ci.init_accuracy_boost(
            accuracy_boost=like.accuracyboost,
            integration_accuracy=like.integration_accuracy,
            **rule,
        )
        start = perf_counter()
        loglike = like.logp(**like.current_state["params"])
        elapsed = perf_counter() - start

        # The native getter may return a view. Copy it before the next evaluation can
        # overwrite the underlying array.
        vector = np.array(read(), dtype="float64", copy=True)
        if target is None:
            np.testing.assert_array_equal(vector, baseline)
            continue
        if not np.isfinite(vector).all() or not np.isfinite(loglike):
            raise ValueError(f"Nonfinite integration trial {target}.")

        # Replay the likelihood with the original precision to catch a
        # changed vector layout or native state left from an earlier call.
        residual = vector - data
        np.testing.assert_allclose(
            -2.0 * loglike,
            residual @ precision @ residual,
            rtol=1.e-9,
            atol=1.e-9,
        )
        vectors, costs = extra[target]
        vectors.append(vector)
        costs.append([elapsed, 0.0])


# Choose numerical settings for time-varying dark energy.
#
# The project command test_w0wa_accuracy.py supplies the survey inputs.
# The base class measures vectors and timing pairs. This driver scores the
# changes against a finer prediction with the survey's inverse covariance.
# A focused failure matters for sampling. A broad failure can require a
# more accurate prediction when the chain is reprocessed.
#
# main dispatches one step. The preflight checks repeated predictions,
# the timing step pairs each candidate with the baseline on one rank,
# and the two selection steps write separate sampling and postprocessing
# records. Plotting reads those records without rerunning CAMB.

class W0waAccuracyDriver(W0waAccuracyCore):
    """Combine the project controls with the measured costs and distances.

    Every rank enters the same collective calls. Only rank zero needs
    the final predictions for reports and plots.
    """

    def sampler_ladder(self, ladder, mcmc_angular):
        """Choose trial settings at least as strict in angle as the current sampler."""
        return [(name, setting) for name, setting in ladder
                if name != 'high' and setting['camb']['lAccuracyBoost'] >= mcmc_angular]

    def check_sampler_selection(self, ladder, record, mcmc_angular):
        """Require the saved sampler choice to match one eligible candidate."""
        name = record["selected"]
        expected = dict(self.sampler_ladder(ladder, mcmc_angular)).get(name)
        if expected is None or self.canonical(record["selected_controls"]) != self.canonical(expected):
            raise ValueError(f'Selected sampler {name!r} does not match an eligible '
                             'candidate. Rerun the w0wa accuracy ladder.')

    def full_post_ladder(self, ladder, selected, mcmc_angular):
        """Retain the ladder order with the postprocessing angular accuracy."""
        start = [name for name, _ in ladder].index(selected)
        floor = post_angular_boost(
            max(mcmc_angular, ladder[start][1]['camb']['lAccuracyBoost']))
        post_ladder = []
        adjusted = set()
        for name, setting in ladder[start:]:
            angular = floor if name != 'high' else post_angular_boost(2.0)
            if setting['camb']['lAccuracyBoost'] != angular:
                setting = deepcopy(setting)
                setting['camb']['lAccuracyBoost'] = angular
                adjusted.add(name)
            if post_ladder and setting == post_ladder[-1][1]:
                continue
            post_ladder.append((name, setting))
        return post_ladder, adjusted

    def post_broad_target(self, work, name, setting, adjusted):
        """Keep a post-only angular trial separate from the sampler trial."""
        if name in adjusted:
            return work / (self.post_trial_name(setting) + '_broad.npz')
        return work / (name + '_broad.npz')

    def post_trial_name(self, setting):
        """Identify one independently scored angular postprocessing trial."""
        angular = setting['camb']['lAccuracyBoost']
        return f'post_l{angular:g}_{self.canonical(setting)[:16]}'

    def post_trials(self, ladder, sampler):
        """Collect each distinct angular trial any eligible sampler could select."""
        trials = {}
        for selected, setting in sampler:
            mcmc_angular = setting['camb']['lAccuracyBoost']
            post_ladder, adjusted = self.full_post_ladder(ladder, selected, mcmc_angular)
            for name, post in post_ladder:
                if name in adjusted:
                    trials[self.post_trial_name(post)] = post
        return trials

    def runtime_ladder(self, ladder):
        """Preflight every sampler, reference and independent postprocessing trial."""
        return ladder + list(self.post_trials(ladder, self.sampler_ladder(ladder, 1.)).items())

    def checked_post_setting(self, ladder, record, mcmc_angular):
        """Return the scored post settings after checking the recorded ladder."""
        self.check_sampler_selection(ladder, record, mcmc_angular)
        post_ladder, _ = self.full_post_ladder(ladder, record["selected"], mcmc_angular)
        post_candidates = dict(post_ladder)
        expected = post_candidates.get(record["post"])
        if (expected is None
                or self.canonical(record["post_candidate_settings"]) != self.canonical(post_candidates)
                or self.canonical(record["post_controls"]) != self.canonical(expected)):
            raise ValueError("Postprocessing settings do not match the named trial. "
                             "Rerun the w0wa accuracy ladder.")
        return expected

    def select(
        self,
        scores,  # prediction distances by candidate
        broad_scores,  # distances over the full prior
        base,  # baseline candidate name
        cheap,  # candidates within the cost allowance
    ):
        """Return the selected candidate by golden rule 1.

        Arguments:
          scores       = focused prediction distances of every candidate.
          broad_scores = broad prediction distances of the base and of every candidate in cheap.
          base         = name of the base candidate (see affordable).
          cheap        = affordable candidates, in ladder order (see affordable).

        Returns:
          The last candidate in cheap whose median gain reaches GAIN_LIMIT, or
          the base when none does. This script holds the example's only
          selection, and the ladder starts at the LCDM setting, so the base is
          the LCDM start whenever that setting passes; rule 1's shared budget
          equals the per-candidate cost test, and the selected setting already
          passed at every focused row.
        """
        selected = base
        for name in cheap:
            if self.GAIN_LIMIT <= self.median_gain(scores, broad_scores, base, name):
                selected = name
        return selected

    def postprocessing(
        self,
        probe,  # shear or 3x2pt
        ladder,  # ordered numerical candidates
        selected,  # chosen sampler setting
        points,  # sampled parameter rows
        broad_reference,  # finer predictions on broad points
        broad_scores,  # distances over the full prior
        broad_costs,  # per-row costs over the full prior
        out,  # evaluation directory
        mpi_comm=None,  # MPI communicator or None
        prepared=None,  # predictions already available by filename
        adjusted=frozenset(),  # names with independent postprocessing accuracy
    ):
        """Choose the postprocessing setting: the first in ladder order below LIMIT.

        Under MPI, prepared maps filenames to broad results computed ahead
        of the walk. Only a requested setting can affect the verdict.
        Stop at the first setting that passes all broad points. Only distances
        determine the choice.

        Arguments:
          probe           = 'shear' or '3x2pt'.
          ladder          = (name, setting) pairs, cheapest first (candidates()).
          selected        = the MCMC setting chosen by select().
          points          = the focused and broad rows (bank()).
          broad_reference = the finer setting evaluated on the broad rows.

          broad_scores    = broad distances by name, filled in place.
          broad_costs     = the matching measured seconds, filled in place.
          out             = folder of the evaluation files.

          mpi_comm        = MPI communicator, or None for serial execution.
          prepared        = {archive name: evaluate() result} of the broad
                            evaluations run ahead of the walk, or None.
          adjusted        = rungs that need a separate broad result at the
                            postprocessing angular accuracy.

        Returns:
          (name, warning). When no candidate passes, name has the smallest
          largest broad distance (the candidate whose worst broad row is the
          least bad; ties: smaller median, then earlier) and warning lists the
          rows still at or above LIMIT.
        """
        import numpy as np
        settings = dict(ladder)
        order = list(settings)
        order = order[order.index(selected):]
        for name in order:
            if name not in broad_scores:
                job = {
                    'probe': probe,
                    'setting': settings[name],
                    'rows': points['broad'],
                    'target': self.post_broad_target(out, name, settings[name], adjusted),
                }
                if prepared is not None and job['target'].name in prepared:
                    result = prediction(prepared[job['target'].name])
                else:
                    result = self.evaluate_all_rows(jobs=[job], mpi_comm=mpi_comm)[0]
                broad_scores[name] = self.distances(result, broad_reference)
                broad_costs[name] = result['costs']
            values = broad_scores[name]
            if not np.size(values) or not np.isfinite(values).all() or np.any(values < 0):
                raise ValueError(f"{name} has missing or invalid broad distances")
            if np.all(values < self.LIMIT):
                return name, ''
        # No candidate passes: the smallest largest broad distance. The pair
        # (largest, median) is compared as a whole, so the median only breaks a
        # tie; a strict < keeps the earlier candidate on a full tie.
        best = None
        for name in order:
            key = (float(np.max(broad_scores[name])), float(np.median(broad_scores[name])))
            if best is None or key < best_key:
                best = name
                best_key = key
        # list every failing broad row with its distance, as rule 1 asks
        failing = []
        for row in np.flatnonzero(broad_scores[best] >= self.LIMIT):
            failing.append(f'{int(row)}: {float(broad_scores[best][row]):.3g}')
        warning = (f'WARNING: no candidate brings every broad row below {self.LIMIT:g}; '
                   f'postprocessing uses {best} (smallest largest delta chi2), which still '
                   f'fails at '
                   f'broad rows (counted from 0, with delta chi2) {", ".join(failing)}')
        return best, warning

    def test_ladder_postprocessing_fallback(self):
        """The --run postprocessing walk: first passing candidate, else smallest largest."""
        import numpy as np
        ladder = [('base', {}), ('cap400', {}), ('camb2', {}), ('high', {})]
        # every candidate already scored, so the walk evaluates nothing
        scores = {'base': np.array([0.5, 0.01, 0.01]),
                  'cap400': np.array([0.3, 0.3, 0.3]),
                  'camb2': np.array([0.1, 0.1, 0.1]),
                  'high': np.array([0.0, 0.0, 0.0])}
        name, warning = self.postprocessing('3x2pt', ladder, 'cap400', {'broad': []}, None,
                                       scores, {}, None)
        assert 'camb2' == name and '' == warning
        # none passes: base has the smallest median but the larger largest
        # value; cap400 and camb2 share the largest value 0.3 and camb2 has the
        # smaller median; high comes later with the same pair as camb2
        scores['camb2'] = np.array([0.3, 0.05, 0.05])
        scores['high'] = np.array([0.3, 0.05, 0.05])
        name, warning = self.postprocessing('3x2pt', ladder, 'base', {'broad': []}, None,
                                       scores, {}, None)
        assert 'camb2' == name
        assert warning.startswith('WARNING') and 'smallest largest' in warning
        assert '0: 0.3' in warning

    def post_rung(
        self,
        mcmc,  # baseline sampler controls
        changes,  # controls to replace
    ):
        """Return the MCMC setting with some CosmoLike controls changed.

        The likelihood asks CAMB for k up to kmax_boltzmann x accuracyboost.
        kmax_boltzmann is set to the MCMC k range divided by the new
        accuracyboost, so a raised boost leaves the CAMB request, and what
        CAMB computes, the same as in the MCMC setting.

        Arguments:
          mcmc    = the MCMC setting {'likelihood': dict, 'camb': dict}.
          changes = {likelihood key: value} to apply.

        Returns:
          a new setting.

        Raises:
          ValueError when the new kmax_boltzmann does not give back the MCMC
          k range exactly.
        """
        import math

        high_boost = mcmc['likelihood']['accuracyboost']
        if not math.isfinite(high_boost) or 0 >= high_boost:
            raise ValueError(
                f"MCMC accuracyboost={high_boost!r}. Choose a finite positive "
                "boost so the CAMB wavenumber range can be preserved."
            )
        boost = changes.get('accuracyboost', high_boost)
        if not math.isfinite(boost) or 0 >= boost:
            raise ValueError(
                f"Postprocessing accuracyboost={boost!r}. Choose a finite positive "
                "boost so the CAMB wavenumber range can be preserved."
            )
        setting = deepcopy(mcmc)
        setting['likelihood'].update(changes)

        # Hold the physical k range fixed when changing the table boost. The interface
        # multiplies the supplied limit by that boost.
        k_range = mcmc['likelihood']['kmax_boltzmann'] * high_boost
        kmax = k_range / boost
        if not math.isclose(kmax * setting['likelihood']['accuracyboost'], k_range,
                            rel_tol=1.e-12, abs_tol=0.0):
            raise ValueError(f'kmax_boltzmann {kmax} does not reproduce the MCMC k range')
        setting['likelihood']['kmax_boltzmann'] = kmax
        return setting

    def set_integration(
        self,
        setting,  # numerical controls
        row,  # level and individual multipliers
    ):
        """Write one integration setting (level, m_ss, m_gs, m_gg) into a setting.

        The level is an integer and the multipliers are floats, as the yamls
        write them.

        Arguments:
          setting = {'likelihood': dict, 'camb': dict}; changed in place.
          row     = (level, m_ss, m_gs, m_gg) in the order of NATIVE_KEYS: the
                    integration level and the node multipliers of the shear,
                    galaxy-galaxy lensing and clustering rules.

        Returns:
          nothing.
        """
        keys = self.native_helpers().NATIVE_KEYS
        setting['likelihood'][keys[0]] = int(row[0])
        for index in range(1, len(keys)):
            setting['likelihood'][keys[index]] = float(row[index])

    def nonlimber_controls(self, cap):
        """Return the non-Limber controls of one cap with both early exits off.

        Arguments:
          cap = lmax_nonlimber, the largest multipole of the non-Limber projection.

        Returns:
          {'lmax_nonlimber': cap, 'nonlimber_tolerance_gg': 0.0,
           'nonlimber_tolerance_gs': 0.0}: a zero tolerance never takes the
          early exit.
        """
        return {'lmax_nonlimber': cap, 'nonlimber_tolerance_gg': 0.0,
                'nonlimber_tolerance_gs': 0.0}

    def selected_post_line(self, path):
        """Return {key: text value} of the "# selected postprocessing setting" line.

        The non-Limber settings scan and the radial-density scan write their
        choice as one line, "# selected postprocessing setting: key value,
        key value".

        Arguments:
          path = the record.

        Returns:
          {key: value as written}.

        Raises:
          ValueError when the record has no such line, or two.
        """
        prefix = '# selected postprocessing setting:'
        found = []
        for line in path.read_text().splitlines():
            if line.startswith(prefix):
                found.append(line[len(prefix):])
        if 1 != len(found):
            raise ValueError(f'{path}: expected one line "{prefix}", found {len(found)}; '
                             'run its scan again')

        # split first separates the comma-delimited entries. Within each entry,
        # require one key and one value.
        values = {}
        for pair in found[0].split(','):
            words = pair.split()
            if 2 != len(words):
                raise ValueError(f'{path}: cannot read "{pair.strip()}" as "key value"')
            values[words[0]] = words[1]
        return values

    def lcdm_post_record_values(
        self,
        probe,  # shear or 3x2pt
        records,  # input records
    ):
        """Read the keys the LCDM postprocessing records select.

          - the four integration keys: the selected row of the native
            integration selection (one choice for every likelihood);
          - 3x2pt only: lmax_nonlimber, nonlimber_tolerance_gg and
            nonlimber_tolerance_gs from the non-Limber settings scan, and
            nonlimber_accuracyboost from the radial-density scan. Cosmic
            shear has no non-Limber term, so its floor has no non-Limber key.

        Arguments:
          probe   = 'shear' or '3x2pt'.
          records = the three record paths, in the order of LCDM_POST_RECORDS (shear reads only the
                    first).

        Returns:
          {key: value}: the integration level and lmax_nonlimber as ints,
          every other value as a float.

        Raises:
          ValueError naming the record that is missing or cannot be read.
        """
        suites = self.native_helpers()
        records = [Path(record) for record in records]
        # shear reads only the native integration selection
        needed = records
        if 'shear' == probe:
            needed = records[:1]
        for record in needed:
            if not record.is_file():
                raise ValueError(f'The LCDM postprocessing record {record} is missing; '
                                 'the w0wa floor is read from it')
        # Step 1: the integration keys, from the table row with selected = 1.
        # The column names are the '#' line that starts with the first key.
        columns = None
        selected = []
        for line in records[0].read_text().splitlines():
            if line.startswith('# ' + suites.NATIVE_KEYS[0] + ' '):
                columns = line[2:].split()
            elif line.strip() and not line.startswith('#'):
                selected.append(line.split())
        if columns is None or 'selected' not in columns:
            raise ValueError(f'{records[0]}: no column line with "selected"; run the '
                             'native integration selection again')
        rows = []
        for words in selected:
            if len(columns) != len(words):
                raise ValueError(f'{records[0]}: a row has {len(words)} columns, the '
                                 f'header {len(columns)}')
            if '1' == words[columns.index('selected')]:
                rows.append(words)
        if 1 != len(rows):
            raise ValueError(f'{records[0]}: expected one row with selected = 1, found '
                             f'{len(rows)}')
        floor = {}
        for key in suites.NATIVE_KEYS:
            if key not in columns:
                raise ValueError(f'{records[0]}: the table has no column {key}')
            floor[key] = float(rows[0][columns.index(key)])
        floor[suites.NATIVE_KEYS[0]] = abs(int(floor[suites.NATIVE_KEYS[0]]))
        # Step 2 (3x2pt): the non-Limber keys of the two scans
        if '3x2pt' == probe:
            nonlimber = self.selected_post_line(records[1])
            nonlimber.update(self.selected_post_line(records[2]))
            for key in ('lmax_nonlimber', 'nonlimber_tolerance_gg', 'nonlimber_tolerance_gs',
                        'nonlimber_accuracyboost'):
                if key not in nonlimber:
                    raise ValueError(f'{records[1]} and {records[2]} select no {key}')
                floor[key] = float(nonlimber[key])
            floor['lmax_nonlimber'] = int(floor['lmax_nonlimber'])
        return floor

    def lcdm_post_floor(
        self,
        probe,  # shear or 3x2pt
        path=None,  # input file or default survey example
        records=None,  # input records
    ):
        """Read the LCDM postprocessing setting, the floor of the w0wa scan.

        The values come from the committed records of LCDM_POST_RECORDS (the
        copy of a run_end_to_end.sh run first, test_input), never from this
        file (lcdm_post_record_values). Every other CosmoLike key of
        NATIVE_NUMERICAL keeps its value of the LCDM example
        (verify_lcdm_start): the LCDM postprocessing setting changes only the
        keys of the records.

        Arguments:
          probe   = 'shear' or '3x2pt'.
          path    = the --lcdm-example yaml, or None (lcdm_example()).
          records = the three record paths, or None (LCDM_POST_RECORDS).

        Returns:
          {key: value}: the integration level, lmax_nonlimber, lmax and
          pk_z_refinement as ints, every other value as a float.

        Raises:
          ValueError naming the record that is missing or cannot be read.
        """
        if records is None:
            records = []
            for relative in self.LCDM_POST_RECORDS:
                records.append(self.test_input(relative))
        floor = self.lcdm_post_record_values(probe, records)
        # every other key at its LCDM example value (shear: no non-Limber key)
        example = self.verify_lcdm_start(probe, path)['native']
        for key in self.NATIVE_NUMERICAL:
            if key in floor or key not in example:
                continue
            if 'shear' == probe and 'nonlimber' in key:
                continue
            floor[key] = float(example[key])
            if key in ('lmax', 'pk_z_refinement'):
                floor[key] = int(example[key])
        return floor

    def lcdm_floor_problems(
        self,
        likelihood,  # resolved numerical controls
        floor,  # lower bounds on numerical accuracy
    ):
        """List the keys in which a setting is looser than the LCDM floor.

        A larger value is stricter, except for the two early-exit tolerances,
        where a smaller value is stricter (0, the exit off, is the strictest).
        The integration level is compared as an absolute value, as cosmo2D.c
        reads it. kmax_boltzmann is compared as the k range asked of CAMB,
        kmax_boltzmann x accuracyboost: the scan lowers kmax_boltzmann where it
        raises accuracyboost and keeps that range (post_rung).

        Arguments:
          likelihood = the likelihood block of one setting.
          floor      = lcdm_post_floor().

        Returns:
          list of 'key value (floor value)', empty when the setting is at least
          as strict as the floor in every key.
        """
        problems = []
        for key in floor:
            value = float(likelihood[key])
            limit = float(floor[key])
            if 'integration_accuracy' == key:
                value = abs(value)

            # Compare effective wavenumber limits. A smaller non-Limber tolerance is
            # stricter, reversing the usual floor comparison.
            if 'kmax_boltzmann' == key:
                value = value * float(likelihood['accuracyboost'])
                limit = limit * float(floor['accuracyboost'])
            loose = value < limit
            if key.startswith('nonlimber_tolerance'):
                loose = value > limit
            if loose:
                problems.append(f'{key} {likelihood[key]} (floor {floor[key]})')
        return problems

    def cosmolike_post_settings(
        self,
        info,  # resolved Cobaya input
        like,  # survey likelihood name
        probe,  # shear or 3x2pt
        finer,  # strict reference controls
    ):
        """Build the settings of the CosmoLike postprocessing scan.

        Every setting starts from the MCMC setting of the w0wa example, with CAMB
        the same in every row: the 20 grid rows of the native scan, the rungs
        (accuracyboost 2, the boosts and lmax of finer, then "all three"),
        "all three" with each grid row, and for 3x2pt the non-Limber caps of
        POST_NONLIMBER_CAPS alone and combined.

        The reference raises every CosmoLike control to finer with
        NATIVE_REFERENCE; the finer reference uses NATIVE_FINER (stability
        report only).

        Arguments:
          info  = Cobaya input from configuration().
          like  = likelihood name from configuration().
          probe = 'shear' or '3x2pt'.
          finer = the finer setting of the w0wa ladder (candidates()).

        Returns:
          dict with 'keys', 'grid', 'candidates', 'rungs', 'three', 'combined',
          'caps', 'nonlimber', 'nonlimber_combined', 'mcmc', 'reference',
          'finer_reference' and 'floor' (the MCMC integration controls).
        """
        suites = self.native_helpers()
        keys = suites.NATIVE_KEYS
        mcmc = {'likelihood': deepcopy(info['likelihood'][like]),
                'camb': deepcopy(info['theory']['camb']['extra_args'])}
        raised = {}
        for key in self.NATIVE_NUMERICAL:
            raised[key] = finer['likelihood'][key]
        # 3x2pt: the non-Limber caps of the scan (none below the MCMC cap) and
        # the reference cap, the largest, both with the early exits off
        caps = []
        if '3x2pt' == probe:
            for cap in self.POST_NONLIMBER_CAPS:
                if cap >= mcmc['likelihood']['lmax_nonlimber']:
                    caps.append(cap)
            raised.update(self.nonlimber_controls(max(self.POST_NONLIMBER_CAPS)))
        settings = {}
        for label, row in [('reference', self.NATIVE_REFERENCE), ('finer_reference', self.NATIVE_FINER)]:
            setting = self.post_rung(mcmc, raised)
            # a reference never loosens a control of the candidates: a larger
            # value is stricter, except for the early-exit tolerances
            for key in ('lmax', 'accuracyboost', 'internal_accuracyboost',
                        'nonlimber_accuracyboost', 'pk_z_refinement', 'nonlimber_zmax',
                        'lmax_nonlimber', 'nonlimber_tolerance_gg', 'nonlimber_tolerance_gs'):
                value = setting['likelihood'][key]
                loose = value > mcmc['likelihood'][key]
                if not key.startswith('nonlimber_tolerance'):
                    loose = value < mcmc['likelihood'][key]
                if loose:
                    raise ValueError(f'{label}: {key} = {value} is looser than the MCMC value '
                                     f'{mcmc["likelihood"][key]}; raise it in finer')
            self.set_integration(setting, row)
            settings[label] = setting
        grid = []
        candidates = []
        for row in suites.NATIVE_EXTENDED_CANDIDATES:
            grid.append(tuple(row))
            setting = deepcopy(mcmc)
            self.set_integration(setting, row)
            candidates.append(setting)
        # the single-control rungs, then the three controls of finer together;
        # a label lists the changed controls as key=value joined by '+'
        three = {}
        for key in ('accuracyboost', 'internal_accuracyboost', 'lmax'):
            three[key] = finer['likelihood'][key]
        rungs = []
        for changes in [{'accuracyboost': 2},
                        {'accuracyboost': three['accuracyboost']},
                        {'internal_accuracyboost': three['internal_accuracyboost']},
                        {'lmax': three['lmax']},
                        three]:
            label = '+'.join(f'{key}={value}' for key, value in changes.items())
            rungs.append((label, self.post_rung(mcmc, changes)))
        # "all three" with every grid setting, in the grid row order
        combined = []
        for row in grid:
            setting = self.post_rung(mcmc, three)
            self.set_integration(setting, row)
            combined.append(('all three + ' + suites._native_setting_text(setting=row),
                             setting))
        # 3x2pt: each non-Limber cap alone, then with "all three" on every grid
        # setting, cap by cap
        nonlimber = []
        nonlimber_combined = []
        for cap in caps:
            nonlimber.append((f'non-Limber {cap}', self.post_rung(mcmc, self.nonlimber_controls(cap))))
        for cap in caps:
            changes = dict(three)
            changes.update(self.nonlimber_controls(cap))
            for row in grid:
                setting = self.post_rung(mcmc, changes)
                self.set_integration(setting, row)
                nonlimber_combined.append(
                    (f'all three + non-Limber {cap} + '
                     + suites._native_setting_text(setting=row), setting))
        # no row is stricter than the reference it is scored against: a larger
        # value is stricter, except for the early-exit tolerances
        for label, setting in rungs + combined + nonlimber + nonlimber_combined:
            for key in ('lmax', 'accuracyboost', 'internal_accuracyboost',
                        'nonlimber_accuracyboost', 'pk_z_refinement', 'nonlimber_zmax',
                        'lmax_nonlimber', 'nonlimber_tolerance_gg', 'nonlimber_tolerance_gs'):
                value = setting['likelihood'][key]
                limit = settings['reference']['likelihood'][key]
                strict = value < limit
                if not key.startswith('nonlimber_tolerance'):
                    strict = value > limit
                if strict:
                    raise ValueError(f'row {label}: {key} = {value} is stricter than the '
                                     f'reference value {limit}; raise it in finer')
        floor = [abs(int(mcmc['likelihood'][keys[0]]))]
        for key in keys[1:]:
            floor.append(float(mcmc['likelihood'][key]))
        return {'keys': list(keys), 'grid': grid, 'candidates': candidates,
                'rungs': rungs, 'three': three, 'combined': combined, 'caps': caps,
                'nonlimber': nonlimber, 'nonlimber_combined': nonlimber_combined,
                'mcmc': mcmc,
                'reference': settings['reference'],
                'finer_reference': settings['finer_reference'], 'floor': tuple(floor)}

    def cosmolike_post_choice(
        self,
        scores,  # prediction distances by candidate
        grid,  # native quadrature candidates
        floor,  # lower bounds on numerical accuracy
        groups=(),  # additional controls in scan order
        strict=None,  # optional eligibility flags
    ):
        """Choose the CosmoLike postprocessing setting from the broad distances.

        A row is eligible when no integration control is below the MCMC floor
        and, with strict, it is at least as strict as the LCDM postprocessing
        setting. The rows are walked in a fixed node order (grid first, then each
        group) and the first eligible row below LIMIT at every broad row is
        chosen; otherwise the eligible row with the smallest largest distance,
        with a warning. Timings never enter.

        Arguments:
          scores = array (rows, broad rows) of delta chi2, grid rows first.
          grid   = list of (level, m_ss, m_gs, m_gg), one per grid row.
          floor  = the MCMC integration controls in the same order.
          groups = list of (name, rows, node_order) of the other row groups.
          strict = one bool per row (lcdm_floor_problems), or None.

        Returns:
          (order, eligible, passes, chosen, warning).

        Raises:
          ValueError when no row reaches the floor or the shapes differ.
        """
        import numpy as np
        suites = self.native_helpers()
        scores = np.asarray(scores)
        count = len(grid)
        for _, rows, _ in groups:
            count += len(rows)
        if scores.ndim != 2 or scores.shape[0] != count:
            raise ValueError('Require one row of distances per grid row and per group row')
        if strict is None:
            strict = [True] * count
        if len(strict) != count:
            raise ValueError(f'Require one strict flag per row: {len(strict)} flags for '
                             f'{count} rows')
        order = suites._native_selection_order(candidates=grid)
        labels = []
        integrations = []
        for row in grid:
            labels.append(suites._native_setting_text(setting=row))
            integrations.append(row)
        for _, rows, node_order in groups:
            start = len(labels)
            for label, row in rows:
                labels.append(label)
                integrations.append(row)
            walk = range(len(rows))
            if node_order:
                walk = suites._native_selection_order(candidates=[row for _, row in rows])
            for index in walk:
                order.append(start + index)
        eligible = []
        passes = []
        for row in range(len(labels)):
            at_floor = bool(suites._native_at_least_floor(setting=integrations[row],
                                                          floor=floor))
            eligible.append(at_floor and bool(strict[row]))
            if eligible[row]:
                values = np.asarray(scores[row])
                if not values.size or not np.isfinite(values).all() or np.any(values < 0):
                    raise ValueError(f"Invalid postprocessing distances for {labels[row]}")
            passes.append(eligible[row] and bool(np.all(scores[row] < self.LIMIT)))
        if not any(eligible):
            raise ValueError(f'No row reaches the MCMC floor {floor} and the LCDM '
                             'postprocessing floor')
        for row in order:
            if passes[row]:
                return order, eligible, passes, row, ''
        # (largest, median) of each row, compared as a pair: the median only
        # breaks a tie of the largest values; a strict < keeps the earlier row
        chosen = None
        for row in order:
            key = (float(np.max(scores[row])), float(np.median(scores[row])))
            if eligible[row] and (chosen is None or key < best):
                chosen = row
                best = key
        failing = []
        for column in np.flatnonzero(scores[chosen] >= self.LIMIT):
            failing.append(f'{int(column)}: {float(scores[chosen][column]):.3g}')
        tried = f'the {len(grid)} integration settings of the grid'
        for name, rows, _ in groups:
            tried += f', {name} ({len(rows)} rows)'
        warning = (f'WARNING: no row tried ({tried}) brings every broad row below '
                   f'{self.LIMIT:g}; postprocessing uses {labels[chosen]} (smallest largest '
                   f'delta chi2), '
                   f'which still fails at broad rows (counted from 0, with delta chi2) '
                   f'{", ".join(failing)}; a control outside the rows tried limits them')
        return order, eligible, passes, chosen, warning

    def cosmolike_post_rows(self, scan):
        """Return the rows of the CosmoLike postprocessing scan in the row order.

        The row order is the grid rows, then the rungs, the combined rows, the
        non-Limber caps alone and the non-Limber combined rows cap by cap; the
        record blocks 'candidates', 'rungs', 'combined', 'nonlimber' and
        'nonlimber_combined' hold the rows in this order.

        Arguments:
          scan = cosmolike_post_settings().

        Returns:
          {'names': evaluation file per row, 'settings': setting per row,
           'labels': label per row, 'integrations': (level, m_ss, m_gs, m_gg)
           per row, 'row_keys': record block per row, 'groups': the groups of
           cosmolike_post_choice}.
        """
        keys = scan['keys']
        # the grid rows, then the groups after the grid in the walk order:
        # (record key, name in the warning, rows, node order); the non-Limber
        # combined rows form one group per cap, in cap order
        walk = [('rungs', 'the single controls', scan['rungs'], False),
                ('combined', 'all three + a grid setting', scan['combined'], True),
                ('nonlimber', 'the non-Limber caps', scan['nonlimber'], False)]
        size = len(scan['grid'])
        for index, cap in enumerate(scan['caps']):
            walk.append(('nonlimber_combined',
                         f'all three + non-Limber {cap} + a grid setting',
                         scan['nonlimber_combined'][index * size:(index + 1) * size], True))
        # one evaluation file, setting, label, integration setting and record
        # key per row, in the row order
        names = []
        settings = []
        labels = []
        integrations = []
        row_keys = []
        for row in range(size):
            names.append(f'candidate_{row:02d}.npz')
            settings.append(scan['candidates'][row])
            labels.append(self.native_helpers()._native_setting_text(setting=scan['grid'][row]))
            integrations.append(scan['grid'][row])
            row_keys.append('candidates')
        groups = []
        for record_key, name, group_rows, node_order in walk:
            entries = []
            for label, setting in group_rows:
                names.append(f'{record_key}_{len(names):03d}.npz')
                settings.append(setting)
                labels.append(label)
                integrations.append(tuple(setting['likelihood'][key] for key in keys))
                row_keys.append(record_key)
                entries.append((label, integrations[-1]))
            if entries:
                groups.append((name, entries, node_order))
        return {'names': names, 'settings': settings, 'labels': labels,
                'integrations': integrations, 'row_keys': row_keys, 'groups': groups}

    def cosmolike_post_pick(
        self,
        scan,  # postprocessing settings
        layout,  # row order and labels
        scores,  # prediction distances by candidate
    ):
        """Apply the eligibility rules and the walk to the distances of every row.

        A row is eligible when it reaches the MCMC floor (scan['floor']) and is
        at least as strict as the LCDM postprocessing setting in every key
        (scan['lcdm_floor'], lcdm_floor_problems), so the w0wa choice also
        serves LCDM chains.

        Arguments:
          scan   = cosmolike_post_settings() with 'lcdm_floor'.
          layout = cosmolike_post_rows(scan).
          scores = array (rows, broad rows) of delta chi2 in the row order.

        Returns:
          (order, eligible, passes, chosen, warning) of cosmolike_post_choice.
        """
        strict = []
        for setting in layout['settings']:
            problems = self.lcdm_floor_problems(setting['likelihood'], scan['lcdm_floor'])
            strict.append(not problems)
        return self.cosmolike_post_choice(scores, scan['grid'], scan['floor'], layout['groups'],
                                     strict=strict)

    def cosmolike_post_reselect(
        self,
        probe,  # shear or 3x2pt
        scan,  # postprocessing settings
        rows,  # requested parameter rows
        path,  # stored scan JSON
    ):
        """Pick the postprocessing row again from the distances of a stored scan.

        No model runs. The stored distances are reused only when the record holds
        the same scan (probe, settings, references, caps, floor, points and rows);
        the current rules then choose again (cosmolike_post_pick).

        Arguments:
          probe = 'shear' or '3x2pt'.
          scan  = cosmolike_post_settings() with 'lcdm_floor'.
          rows  = the broad points (bank()['broad']).
          path  = the stored cosmolike_postprocessing.json.

        Returns:
          the record with the new flags, choice, 'lcdm_floor' and 'reselected'
          (the sha256 of the stored record).

        Raises:
          ValueError when the record is missing or holds another scan.
        """
        import numpy as np
        if not path.is_file():
            raise ValueError(f'{path} is missing; run --cosmolike-postprocessing without '
                             '--reselect')
        source = self.digest(path)
        record = json.loads(path.read_text())
        layout = self.cosmolike_post_rows(scan)
        # Step 1: the record must hold the current scan
        problems = []
        if probe != record['probe']:
            problems.append(f'probe {record["probe"]}')
        for key, current in [('keys', scan['keys']),
                             ('mcmc_controls', scan['mcmc']),
                             ('reference_controls', scan['reference']),
                             ('finer_controls', scan['finer_reference']),
                             ('three', scan['three']),
                             ('caps', scan['caps']),
                             ('floor', list(scan['floor'])),
                             ('points', rows)]:
            if self.canonical(record[key]) != self.canonical(current):
                problems.append(key)
        # Only the grid candidates are completely identified by their
        # integration tuple. Other rows also change a named control.
        stored = []
        for block in ('candidates', 'rungs', 'combined', 'nonlimber',
                      'nonlimber_combined'):
            for entry in record[block]:
                index = len(stored)
                if index >= len(layout['row_keys']) or layout['row_keys'][index] != block:
                    problems.append(f'unexpected {block} row {index}')
                stored.append(entry)
        if len(stored) != len(layout['settings']):
            problems.append(f'{len(stored)} rows for {len(layout["settings"])}')
        else:
            for index in range(len(stored)):
                label = stored[index].get('control')
                if 'candidates' == layout['row_keys'][index] and label is None:
                    label = layout['labels'][index]
                integration = [float(value) for value in stored[index]['integration']]
                current = [float(value) for value in layout['integrations'][index]]
                if label != layout['labels'][index] or integration != current:
                    problems.append(f'row {index} ({label})')
                elif len(rows) != len(stored[index]['delta_chi2']):
                    problems.append(f'row {index}: {len(stored[index]["delta_chi2"])} '
                                    f'distances for {len(rows)} broad points')
                elif layout['row_keys'][index].startswith('nonlimber'):
                    expected = layout['settings'][index]['likelihood']['lmax_nonlimber']
                    if stored[index].get('cap') != expected:
                        problems.append(f'row {index}: expected cap {expected}')
            # the full setting of the stored choice, the one row whose setting
            # the record holds
            chosen = layout['settings'][record['post']]
            if self.canonical(record['post_controls']) != self.canonical(chosen):
                problems.append(f'post_controls of row {record["post"]}')
        if self.LIMIT != record['threshold']:
            problems.append(f'threshold {record["threshold"]}')
        if problems:
            raise ValueError(f'{path} holds another scan ({", ".join(problems)}); run '
                             '--cosmolike-postprocessing without --reselect')
        # Step 2: the current rules on the stored distances
        scores = []
        for row in stored:
            scores.append(row['delta_chi2'])
        scores = np.asarray(scores)
        order, eligible, passes, chosen, warning = self.cosmolike_post_pick(scan, layout, scores)
        for index in range(len(stored)):
            stored[index]['eligible'] = eligible[index]
            stored[index]['passes'] = passes[index]
        record.update({'order': order, 'lcdm_floor': scan['lcdm_floor'],
                       'post': chosen, 'post_label': layout['labels'][chosen],
                       'post_integration': stored[chosen]['integration'],
                       'post_controls': layout['settings'][chosen],
                       'post_warning': warning,
                       'reselected': {'from_sha256': source}})
        return record

    def cosmolike_post_scan(
        self,
        probe,  # shear or 3x2pt
        like,  # survey likelihood name
        scan,  # postprocessing settings
        rows,  # requested parameter rows
        store,  # reference store and source identity
        work,  # folder for rank-local evaluations
        mpi_comm=None,  # MPI communicator or None
        root=True,  # true on the writing rank
        old_rows=None,  # rows of the previous sample
    ):
        """Evaluate the CosmoLike postprocessing scan at the broad rows.

        The two references come from the reference store when their key matches,
        otherwise rank 0 writes them; every row of scan runs in one batch.

        Arguments:
          probe    = 'shear' or '3x2pt'.
          like     = likelihood name, from configuration().
          scan     = cosmolike_post_settings() with 'lcdm_floor'.
          rows     = the broad points (bank()['broad']).
          store    = the store context (reference_store.open_store).
          old_rows = the broad points of an older bank (--reuse-rows-from), or None.

          mpi_comm = MPI communicator, or None for serial execution.
          root     = True on MPI rank 0 (the only rank that prints and writes).

          work     = folder of the evaluation files.

        Returns:
          the record (see main): per-row distances and times, the choice of
          cosmolike_post_choice and the reference stability.
        """
        import numpy as np
        from shared_test_units import reference_store
        physics = self.provenance_support(probe)
        keys = scan['keys']
        references = {}
        jobs = []
        for label, setting in [('post_reference', scan['reference']),
                               ('post_finer', scan['finer_reference'])]:
            key = reference_store.reference_key(
                context=store,
                name=f'test_w0wa_accuracy/{probe}/{like}/{label}',
                setting=setting,
                points=rows,
                physics_sha256=physics,
            )
            entry = reference_store.lookup(context=store, key=key)
            references[label] = {'key': key, 'entry': entry, 'measured': None,
                                 'setting': setting}
        # A reference missing from this run's store may come from an earlier
        # successful test run (marked 'previous' and checked later against the
        # precision and mask of this run); rank 0 looks, every rank gets the plan.
        references = previous_references(
            references=references,
            store=store,
            step=f'w0wa_cosmolike_post_{probe}',
            comm=mpi_comm,
        )
        reuse = []
        for label, current in references.items():
            setting = current['setting']
            key = current['key']
            entry = current['entry']
            if root:
                print(f'reference {label} (broad rows): {key["reason"]}', flush=True)
            if entry is None and old_rows is not None:
                # A fully reusable bank needs a candidate's live precision.
                reuse.append(label)
            elif entry is None:
                jobs.append({'probe': probe, 'setting': setting, 'rows': rows,
                             'target': work / (label + '.npz')})
        # one evaluation file, setting, label, integration setting and record
        # key per row, in the row order
        layout = self.cosmolike_post_rows(scan)
        size = len(scan['grid'])
        names = layout['names']
        settings = layout['settings']
        labels = layout['labels']
        integrations = layout['integrations']
        row_keys = layout['row_keys']
        for index in range(len(names)):
            jobs.append({'probe': probe, 'setting': settings[index], 'rows': rows,
                         'target': work / names[index]})
        # evaluate_pool runs the most expensive jobs first; post=True puts the
        # rows that differ only in their integration multipliers on one rank,
        # where one CAMB output serves all of them (the 'trials' of worker()).
        measured = evaluate_pool(
            jobs=jobs,
            comm=mpi_comm,
            cost=self._row_cost,
            evaluate=self.evaluate_all,
            root_only=True,
            post=True,
        )
        if reuse:
            # Only rank zero holds the full result list. All ranks need
            # the same data metric to validate the old rows and agree on
            # which missing references to compute.
            anchor = None
            if root:
                first = measured[len(jobs) - len(names)]
                anchor = {'precision': first['precision'], 'mask': first['mask']}
            if mpi_comm is not None:
                anchor = mpi_comm.bcast(anchor, root=0)
            for label in reuse:
                current = references[label]
                current['measured'] = self.reused_reference(
                    probe, like, label, current['setting'], rows, old_rows,
                    store, work, mpi_comm, root, anchor=anchor,
                )
        # Compare the saved mask and precision with the live likelihood.
        # All ranks participate in a replacement if the earlier data differ.
        retry = []
        if root:
            # the first grid row: the row jobs follow the reference jobs
            first = measured[len(jobs) - len(names)]
            for label, current in references.items():
                if not previous_matches(reference=current, anchor=first):
                    retry.append({'probe': probe, 'setting': current['setting'],
                                  'rows': rows, 'target': work / (label + '.npz')})
        if mpi_comm is not None:
            retry = mpi_comm.bcast(retry, root=0)
        if retry:
            more = self.evaluate_all_rows(retry, mpi_comm, root_only=True)
            if root:
                jobs.extend(retry)
                measured.extend(more)
        if not root:
            return None
        # output file name -> result, so each reference finds its job
        results = {}
        for index in range(len(jobs)):
            results[jobs[index]['target'].name] = measured[index]
        # the first grid row lends a stored reference its precision and mask
        anchor = results[names[0]]
        for label in ('post_reference', 'post_finer'):
            if references[label]['measured'] is None:
                references[label]['measured'] = results.get(label + '.npz')
        reference = self.reference_result(references['post_reference'],
                                     references['post_reference']['measured'], anchor, store,
                                     root)
        refined = self.reference_result(references['post_finer'],
                                   references['post_finer']['measured'], anchor, store, root)
        stability = self.distances(reference, refined)
        scores = []
        seconds = []
        for name in names:
            scores.append(self.distances(results[name], reference))
            # column 0 of costs is the CosmoLike time of each row
            seconds.append(float(np.mean(results[name]['costs'][:, 0])))
        scores = np.asarray(scores)
        order, eligible, passes, chosen, warning = self.cosmolike_post_pick(scan, layout, scores)
        table = []
        for row in range(len(scores)):
            entry = {'integration': list(integrations[row]),
                     'max_delta_chi2': float(np.max(scores[row])),
                     'median_delta_chi2': float(np.median(scores[row])),
                     'failures': int(np.count_nonzero(scores[row] >= self.LIMIT)),
                     'cosmolike_seconds': seconds[row],
                     'eligible': eligible[row], 'passes': passes[row],
                     'delta_chi2': scores[row].tolist()}
            if row >= size:
                entry['control'] = labels[row]
            if row_keys[row].startswith('nonlimber'):
                entry['cap'] = settings[row]['likelihood']['lmax_nonlimber']
            table.append(entry)
        record = {'probe': probe, 'keys': keys, 'threshold': self.LIMIT,
                  'points': rows, 'floor': list(scan['floor']),
                  'lcdm_floor': scan['lcdm_floor'], 'order': order}
        # the rows of each record key, in the row order
        for record_key in ('candidates', 'rungs', 'combined', 'nonlimber',
                           'nonlimber_combined'):
            record[record_key] = []
            for row in range(len(table)):
                if record_key == row_keys[row]:
                    record[record_key].append(table[row])
        record.update({'three': scan['three'], 'caps': scan['caps'],
                       'post': chosen, 'post_label': labels[chosen],
                       'post_integration': table[chosen]['integration'],
                       'post_controls': settings[chosen], 'post_warning': warning,
                       'mcmc_controls': scan['mcmc'], 'reference_controls': scan['reference'],
                       'finer_controls': scan['finer_reference'],
                       'reference_integration': list(self.NATIVE_REFERENCE),
                       'finer_integration': list(self.NATIVE_FINER),
                       'reference_stability': stability.tolist(),
                       'omp_threads': required_omp_threads(),
                       'reference_store': store['used']})
        return record

    def cosmolike_post_lines(self, record):
        """Return the text record of the CosmoLike postprocessing scan.

        Arguments:
          record = the record of cosmolike_post_scan().

        Returns:
          list of lines: '#' header lines (what was compared, the reference
          and its stability, the store entries, the order, the floor and the
          rule), one table row per grid row in the native row order, then one
          block per group (rungs, combined rows and, for 3x2pt, the non-Limber
          rows alone and combined), and the choice with its warning.
        """
        import numpy as np
        from shared_test_units import reference_store
        suites = self.native_helpers()
        keys = record['keys']
        # text(setting=row) writes an integration setting as '(0,4,1,1)'
        text = suites._native_setting_text

        def changed(setting):
            """Return 'key value, ...' for every control that differs from the MCMC setting.

            Arguments:
              setting = {'likelihood': dict, 'camb': dict}.

            Returns:
              the differing controls as one comma-separated string.
            """
            words = []
            for block in ('likelihood', 'camb'):
                for key in sorted(setting[block]):
                    if setting[block][key] != record['mcmc_controls'][block].get(key):
                        words.append(f'{key} {setting[block][key]}')
            return ', '.join(words)

        def numbers(row):
            """Return the record columns after the controls, shared by every block.

            Arguments:
              row = one table entry of the record.

            Returns:
              six strings: maximum and median delta chi2, number of failing
              broad points, CosmoLike seconds, eligible (0/1), passes (0/1).
            """
            return [f'{row["max_delta_chi2"]:.6g}', f'{row["median_delta_chi2"]:.6g}',
                    str(row['failures']), f'{row["cosmolike_seconds"]:.6g}',
                    str(int(row['eligible'])), str(int(row['passes']))]

        stability = np.asarray(record['reference_stability'])
        # the k range asked of CAMB, the same in every row (post_rung keeps it)
        k_range = (record['mcmc_controls']['likelihood']['kmax_boltzmann']
                   * record['mcmc_controls']['likelihood']['accuracyboost'])
        limit = f'{record["threshold"]:g}'
        three = ', '.join(f'{key} {value}' for key, value in record['three'].items())
        # header: what was compared, the reference and its stability
        lines = [
            f'# {self.PROJECT.name} w0wa CosmoLike postprocessing scan, {record["probe"]}: the '
            'native integration grid, single-control rungs, the grid combined with '
            'the raised controls and, for 3x2pt, the non-Limber caps alone and combined, '
            f'at the {len(record["points"])} broad w0wa points, scored against the '
            'reference',
            f'# reference: {changed(record["reference_controls"])}; every other control '
            'and CAMB at the MCMC setting of the w0wa example (in every row too)',
            '# the k range asked of CAMB, kmax_boltzmann x accuracyboost, is '
            f'{k_range:g} in every row and in both references (kmax_boltzmann is '
            'lowered where accuracyboost is raised), so CAMB computes the same in all',
            '# reference stability (report only, no limit): the reference against '
            f'{text(setting=record["finer_integration"])}: maximum delta chi2 '
            f'{float(np.max(stability)):.6g}, median {float(np.median(stability)):.6g}',
            '# reference stability per broad row: '
            + ' '.join(f'{value:.6g}' for value in stability),
        ]
        # one '#' line per store entry used (reused or written)
        for line in reference_store.usage_lines(context={'used': record['reference_store']}):
            lines.append('# ' + line)
        if 'reselected' in record:
            source = record['reselected']['from_sha256']
            lines.append('# choice reselected (--reselect, no model evaluated) from the '
                         'stored distances of cosmolike_postprocessing.json (sha256 '
                         f'{source}) with the current eligibility rules; distances, '
                         'times and references are those of that run')
        # every row in the row order of cosmolike_post_rows; record['order']
        # and record['post'] are indices into this list
        blocks = ('rungs', 'combined', 'nonlimber', 'nonlimber_combined')
        rows = list(record['candidates'])
        for block in blocks:
            rows += record[block]
        labels = []
        for row in rows:
            labels.append(row.get('control', text(setting=row['integration'])))
        post_records = (self.LCDM_POST_RECORDS[:1] if 'shear' == record['probe']
                        else self.LCDM_POST_RECORDS)
        # the walk order, the floors and the rule, then the grid table
        lines += [
            '# selection order: the grid rows with the fewest galaxy-rule then shear-rule '
            'Gauss-Legendre nodes first, then the rungs, then the combined rows in the '
            'grid order, then (3x2pt) the non-Limber caps in ascending order, then '
            'the non-Limber combined rows cap by cap in the grid order: '
            + ' | '.join(labels[row] for row in record['order']),
            f'# MCMC floor, the integration controls of the w0wa example (level as absolute '
            f'value): {text(setting=record["floor"])}; a row below it in any control '
            'is not eligible',
            '# LCDM postprocessing floor: '
            + ', '.join(f'{key} {value}' for key, value in record['lcdm_floor'].items())
            + '; read from ' + ', '.join(Path(name).name for name in post_records)
            + ' (the other keys at the LCDM example); a row looser than it in any key is '
            'not eligible (the tolerances no larger, kmax_boltzmann compared as '
            'kmax_boltzmann x accuracyboost)',
            f'# rule: the first eligible row of the selection order with delta chi2 < '
            f'{limit} at every broad point; if none passes, the eligible row of all of '
            'them with the smallest largest delta chi2 (ties: the smaller median, then '
            'the earlier row), with a warning',
            '# time_s = mean CosmoLike time per evaluation over the broad points '
            f'({record["omp_threads"]} OpenMP threads; MPI ranks share the machine); '
            'for information only, the rule never reads it',
            '# for 3x2pt the grid, rung and combined rows keep the MCMC non-Limber cap '
            'and early exits; the non-Limber rows set the cap with both early exits off',
            '# grid rows: the integration setting on the MCMC setting',
            '# ' + ' '.join(keys) + ' max_delta_chi2 median_delta_chi2 '
            f'points_ge_{limit} time_s eligible passes selected',
        ]
        # one line per grid row; the last column is 1 for the selected row
        for index, row in enumerate(record['candidates']):
            values = [f'{float(value):g}' for value in row['integration']]
            values += numbers(row) + [str(int(index == record['post']))]
            lines.append(' '.join(values))
        # first = index of the current row in the full row list
        first = len(record['candidates'])
        for block, title in [
                ('rungs', '# rungs: single CosmoLike controls changed on the MCMC setting, '
                          'in this order (accuracyboost lowers kmax_boltzmann as above); '
                          f'the last is all three: {three}'),
                ('combined', f'# combined rows: all three ({three}) with each grid '
                             'setting, in the grid row order'),
                ('nonlimber', '# non-Limber rows: one cap with both early exits off on '
                              'the MCMC setting, caps ascending'),
                ('nonlimber_combined', f'# non-Limber combined rows: all three ({three}) '
                                       '+ one cap with both early exits off, with each '
                                       'grid setting; caps ascending, grid row order')]:
            # an empty group (shear has no non-Limber rows) gets no table
            if not record[block]:
                continue
            lines += [title,
                      '# control integration max_delta_chi2 median_delta_chi2 '
                      f'points_ge_{limit} time_s eligible passes selected']
            for row in record[block]:
                # 'all three + (0,1,1,1)' -> 'all_three+(0,1,1,1)': one column
                values = [row['control'].replace(' + ', '+').replace(' ', '_'),
                          text(setting=row['integration'])]
                values += numbers(row) + [str(int(first == record['post']))]
                lines.append(' '.join(values))
                first += 1
        lines.append(f'# selected: {record["post_label"]}')
        if record['post_warning']:
            lines.append('# ' + record['post_warning'])
        return lines

    def test_cosmolike_post_choice(self):
        """The postprocessing choice: walk order, MCMC floor, smallest-largest fallback."""
        import numpy as np
        import pytest
        # level 1; MCMC (0,1,1,1); shear multiplier 4; shear multiplier 0.5
        grid = [(1, 1.0, 1.0, 1.0), (0, 1.0, 1.0, 1.0), (0, 4.0, 1.0, 1.0),
                (0, 0.5, 1.0, 1.0)]
        floor = (0, 1.0, 1.0, 1.0)
        scores = np.array([[0.01, 0.01, 0.01],
                           [0.5, 0.01, 0.01],
                           [0.1, 0.1, 0.1],
                           [0.0, 0.0, 0.0]])
        order, eligible, passes, chosen, warning = self.cosmolike_post_choice(scores, grid, floor)
        # equal galaxy-rule nodes at level 0, so the shear nodes order them;
        # level 1 doubles the galaxy-rule nodes and comes last
        assert [3, 1, 2, 0] == order
        # the shear multiplier 0.5 is below the floor: never chosen
        assert [True, True, True, False] == eligible
        assert [True, False, True, False] == passes
        assert 2 == chosen and '' == warning
        # two rungs after the grid rows: a passing grid row wins over them
        rungs = [('the rungs', [('accuracyboost=2', floor), ('lmax=200000', floor)], False)]
        with_rungs = np.vstack([scores, [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
        order, eligible, passes, chosen, warning = self.cosmolike_post_choice(
            with_rungs, grid, floor, rungs)
        assert [3, 1, 2, 0, 4, 5] == order and 2 == chosen and '' == warning
        # no grid row passes: the first passing rung in rung order
        with_rungs[0] = [0.3, 0.3, 0.01]
        with_rungs[2] = [0.3, 0.05, 0.05]
        with_rungs[4] = [0.25, 0.0, 0.0]
        order, eligible, passes, chosen, warning = self.cosmolike_post_choice(
            with_rungs, grid, floor, rungs)
        assert 5 == chosen and '' == warning
        # no row passes: the smallest largest value. Row 1 has the smallest
        # median but the larger largest value, so it is not picked; rows 2 and
        # 4 share the largest value 0.25 and row 2 has the smaller median
        with_rungs[1] = [0.5, 0.05, 0.05]
        with_rungs[2] = [0.25, 0.1, 0.1]
        with_rungs[4] = [0.25, 0.25, 0.25]
        with_rungs[5] = [0.3, 0.06, 0.06]
        order, eligible, passes, chosen, warning = self.cosmolike_post_choice(
            with_rungs, grid, floor, rungs)
        assert 2 == chosen and not any(passes)
        assert warning.startswith('WARNING') and '0: 0.25' in warning
        assert 'the rungs (2 rows)' in warning
        # an equal largest value and median: the earlier row in the walk
        with_rungs[4] = [0.25, 0.1, 0.1]
        order, eligible, passes, chosen, warning = self.cosmolike_post_choice(
            with_rungs, grid, floor, rungs)
        assert 2 == chosen
        with pytest.raises(ValueError):
            self.cosmolike_post_choice(with_rungs, grid, (8, 1.0, 1.0, 1.0), rungs)
        # a row looser than the LCDM floor is not eligible: the walk moves on
        with_rungs[2] = [0.1, 0.1, 0.1]
        strict = [True, True, False, True, True, True]
        order, eligible, passes, chosen, warning = self.cosmolike_post_choice(
            with_rungs, grid, floor, rungs, strict=strict)
        assert not eligible[2] and 4 == chosen and warning.startswith('WARNING')
        with pytest.raises(ValueError):
            self.cosmolike_post_choice(with_rungs, grid, floor, rungs, strict=[True])

    def test_cosmolike_post_reselect(self, tmp_path):
        """--reselect: the stored distances, the LCDM floor, a refused other scan.

        Arguments:
          tmp_path = pytest-provided setup: a fresh empty folder for this test.
        """
        import pytest
        likelihood = {'accuracyboost': 1.0, 'internal_accuracyboost': 1.0,
                      'integration_accuracy': 0, 'integration_accuracy_ss': 1.0,
                      'integration_accuracy_gs': 1.0, 'integration_accuracy_gg': 1.0,
                      'nonlimber_accuracyboost': 1.0, 'nonlimber_tolerance_gg': 0.001,
                      'nonlimber_tolerance_gs': 0.0002, 'lmax_nonlimber': 225,
                      'lmax': 50000, 'kmax_boltzmann': 5.0, 'pk_z_refinement': 1,
                      'nonlimber_zmax': 4.5}
        info = {'likelihood': {'like': likelihood},
                'theory': {'camb': {'extra_args': {'kmax': 10}}}}
        finer = {'likelihood': dict(likelihood, accuracyboost=3, internal_accuracyboost=2,
                                    lmax=200000, kmax_boltzmann=60.0)}
        scan = self.cosmolike_post_settings(info, 'like', 'shear', finer)
        scan['lcdm_floor'] = {'integration_accuracy': 0, 'integration_accuracy_ss': 4.0,
                              'integration_accuracy_gs': 1.0, 'integration_accuracy_gg': 1.0}
        layout = self.cosmolike_post_rows(scan)
        points = [{'w': -1.0}, {'w': -0.9}]
        # every row fails but (0,1,1,1), which sits below the LCDM floor and
        # is therefore ineligible, and the combined (0,4,1,1) row; the stored
        # record claims row 0, (0,1,1,1), so --reselect must move the choice
        # to the eligible passing row
        record = {'probe': 'shear', 'keys': scan['keys'], 'mcmc_controls': scan['mcmc'],
                  'reference_controls': scan['reference'],
                  'finer_controls': scan['finer_reference'], 'three': scan['three'],
                  'caps': scan['caps'], 'floor': list(scan['floor']), 'points': points,
                  'threshold': self.LIMIT, 'post': 0, 'post_controls': layout['settings'][0]}
        for block in ('candidates', 'rungs', 'combined', 'nonlimber', 'nonlimber_combined'):
            record[block] = []
        for index in range(len(layout['settings'])):
            distance = [0.5, 0.5]
            if layout['labels'][index] in ('(0,1,1,1)', 'all three + (0,4,1,1)'):
                distance = [0.1, 0.1]
            row = {'integration': list(layout['integrations'][index]),
                   'delta_chi2': distance, 'eligible': True, 'passes': False}
            if index >= len(scan['grid']):
                row['control'] = layout['labels'][index]
            record[layout['row_keys'][index]].append(row)
        path = tmp_path / 'cosmolike_postprocessing.json'
        path.write_text(json.dumps(record))
        result = self.cosmolike_post_reselect('shear', scan, points, path)
        assert 'all three + (0,4,1,1)' == result['post_label']
        assert '' == result['post_warning']
        assert self.digest(path) == result['reselected']['from_sha256']
        # other broad points, or a row of another scan: refused
        with pytest.raises(ValueError):
            self.cosmolike_post_reselect('shear', scan, points[:1], path)
        # another threshold, or another setting of the stored choice: refused
        record['threshold'] = 0.1
        path.write_text(json.dumps(record))
        with pytest.raises(ValueError):
            self.cosmolike_post_reselect('shear', scan, points, path)
        record['threshold'] = self.LIMIT
        record['post_controls'] = layout['settings'][1]
        path.write_text(json.dumps(record))
        with pytest.raises(ValueError):
            self.cosmolike_post_reselect('shear', scan, points, path)
        record['post_controls'] = layout['settings'][0]
        del record['combined'][0]['control']
        path.write_text(json.dumps(record))
        with pytest.raises(ValueError, match='another scan'):
            self.cosmolike_post_reselect('shear', scan, points, path)
        record['combined'][0]['control'] = 'another row'
        path.write_text(json.dumps(record))
        with pytest.raises(ValueError):
            self.cosmolike_post_reselect('shear', scan, points, path)

    def test_lcdm_post_record_values(self, tmp_path):
        """The LCDM records: one selected row and one selected line, else refused.

        Arguments:
          tmp_path = pytest-provided setup: a fresh empty folder for this test.
        """
        import pytest
        native = tmp_path / 'native_integration_selection.txt'
        nonlimber = tmp_path / 'nonlimber_settings_scan.txt'
        boost = tmp_path / 'nonlimber_boost_scan.txt'
        header = ('# integration_accuracy integration_accuracy_ss integration_accuracy_gs '
                  'integration_accuracy_gg max_delta_chi2 passes selected\n')
        native.write_text(header + '0 1 1 1 3.1 0 0\n0 4 1 1 0.01 1 1\n')
        nonlimber.write_text('# selected postprocessing setting: lmax_nonlimber 225, '
                             'nonlimber_tolerance_gs 0.0002, nonlimber_tolerance_gg 0.0002\n')
        boost.write_text('# selected postprocessing setting: nonlimber_accuracyboost 1\n')
        records = [native, nonlimber, boost]
        values = self.lcdm_post_record_values('3x2pt', records)
        assert (0, 4.0, 1.0, 1.0) == (values['integration_accuracy'],
                                      values['integration_accuracy_ss'],
                                      values['integration_accuracy_gs'],
                                      values['integration_accuracy_gg'])
        assert 225 == values['lmax_nonlimber'] and 0.0002 == values['nonlimber_tolerance_gg']
        assert 1.0 == values['nonlimber_accuracyboost']
        # shear: no non-Limber key, and the non-Limber records are not read
        shear = self.lcdm_post_record_values('shear', [native, tmp_path / 'none', boost])
        for key in values:
            if 'nonlimber' in key:
                assert key not in shear
        # zero or two selected rows, or no selected line: refused
        for table in ('0 4 1 1 0.01 1 0\n', '0 1 1 1 3.1 0 1\n0 4 1 1 0.01 1 1\n'):
            native.write_text(header + table)
            with pytest.raises(ValueError):
                self.lcdm_post_record_values('3x2pt', records)
        native.write_text(header + '0 4 1 1 0.01 1 1\n')
        boost.write_text('# no selection\n')
        with pytest.raises(ValueError):
            self.lcdm_post_record_values('3x2pt', records)

    def test_lcdm_floor_problems(self):
        """The LCDM floor: larger is stricter, but the tolerances and the k range."""
        floor = {'integration_accuracy': 0, 'integration_accuracy_ss': 4.0,
                 'nonlimber_tolerance_gg': 0.0002, 'lmax_nonlimber': 225,
                 'accuracyboost': 1.0, 'kmax_boltzmann': 5.0}
        likelihood = {'integration_accuracy': -3, 'integration_accuracy_ss': 4.0,
                      'nonlimber_tolerance_gg': 0.0, 'lmax_nonlimber': 400,
                      'accuracyboost': 3, 'kmax_boltzmann': 5.0 / 3}
        # exits off, a larger cap, the same k range at a raised accuracyboost
        assert [] == self.lcdm_floor_problems(likelihood, floor)
        likelihood['nonlimber_tolerance_gg'] = 0.001
        likelihood['integration_accuracy_ss'] = 2.0
        likelihood['kmax_boltzmann'] = 1.0
        problems = self.lcdm_floor_problems(likelihood, floor)
        assert 3 == len(problems)
        assert problems[0].startswith('integration_accuracy_ss')

    def test_cosmolike_post_choice_combined(self):
        """Combined rows: walked in grid node order; the smallest largest of all rows."""
        import numpy as np
        grid = [(1, 1.0, 1.0, 1.0), (0, 1.0, 1.0, 1.0), (0, 4.0, 1.0, 1.0),
                (0, 0.5, 1.0, 1.0)]
        floor = (0, 1.0, 1.0, 1.0)
        combined = []
        for row in grid:
            combined.append(('all three + ' + str(row), row))
        groups = [('the single controls',
                   [('accuracyboost=3', floor), ('lmax=200000', floor)], False),
                  ('all three + a grid setting', combined, True)]
        # an intrinsic-alignment tail: every grid row and rung fails with a
        # large largest value; the grid alone would pick row 2 (largest 9e3),
        # the controls alone the rung 4 (largest 30)
        scores = np.array([[1e4, 1.0, 1.0], [1e4, 1.0, 1.0], [9e3, 1.0, 1.0],
                           [1e4, 1.0, 1.0], [30.0, 0.1, 0.1], [1e4, 1.0, 1.0],
                           [0.1, 0.01, 0.01],   # all three + level 1: passes
                           [35.0, 0.1, 0.1],    # all three + (0,1,1,1)
                           [0.3, 0.01, 0.01],   # all three + (0,4,1,1)
                           [0.0, 0.0, 0.0]])    # all three + (0,0.5,1,1): below the floor
        order, eligible, passes, chosen, warning = self.cosmolike_post_choice(
            scores, grid, floor, groups)
        # the combined rows follow the rungs in the node order of the grid
        assert [3, 1, 2, 0, 4, 5, 9, 7, 8, 6] == order
        assert not eligible[9]
        assert 6 == chosen and '' == warning
        # nothing passes: the combined row with the smallest largest value of
        # all rows wins over the grid-alone pick (row 2) and the rungs
        scores[6] = [0.5, 0.01, 0.01]
        order, eligible, passes, chosen, warning = self.cosmolike_post_choice(
            scores, grid, floor, groups)
        assert 8 == chosen and not any(passes)
        assert 'all three + a grid setting (4 rows)' in warning and '0: 0.3' in warning

    def test_cosmolike_post_choice_nonlimber(self):
        """Non-Limber rows: caps alone in their order, then cap by cap in node order."""
        import numpy as np
        grid = [(1, 1.0, 1.0, 1.0), (0, 1.0, 1.0, 1.0)]
        floor = (0, 1.0, 1.0, 1.0)
        caps = [('non-Limber 400', floor), ('non-Limber 800', floor)]
        groups = [('the non-Limber caps', caps, False)]
        for cap in (400, 800):
            rows = [(f'all three + non-Limber {cap} + {row}', row) for row in grid]
            groups.append((f'all three + non-Limber {cap} + a grid setting', rows, True))
        # rows: grid 0-1, caps alone 2-3, cap 400 combined 4-5, cap 800
        # combined 6-7; only the cap-800 combined rows pass
        scores = np.array([[9.0] * 3, [9.0] * 3, [5.0] * 3, [4.0] * 3,
                           [0.5] * 3, [0.6] * 3, [0.1] * 3, [0.05] * 3])
        order, eligible, passes, chosen, warning = self.cosmolike_post_choice(
            scores, grid, floor, groups)
        # level 0 before level 1 inside each grid block; caps ascending
        assert [1, 0, 2, 3, 5, 4, 7, 6] == order
        assert 7 == chosen and '' == warning
        # nothing passes: the smallest largest value over every row
        scores[6] = [0.3] * 3
        scores[7] = [0.25, 0.3, 0.3]
        order, eligible, passes, chosen, warning = self.cosmolike_post_choice(
            scores, grid, floor, groups)
        assert 7 == chosen and 'the non-Limber caps (2 rows)' in warning

    def test_cosmolike_post_settings_nonlimber_caps(self):
        """3x2pt: reference cap 800 with the exits off; caps below the MCMC cap left out."""
        import pytest
        likelihood = {'accuracyboost': 1.0, 'internal_accuracyboost': 1.0,
                      'integration_accuracy': 0, 'integration_accuracy_ss': 1.0,
                      'integration_accuracy_gs': 1.0, 'integration_accuracy_gg': 1.0,
                      'nonlimber_accuracyboost': 1.0, 'nonlimber_tolerance_gg': 0.001,
                      'nonlimber_tolerance_gs': 0.0002, 'lmax_nonlimber': 500,
                      'lmax': 65000, 'kmax_boltzmann': 5.0, 'pk_z_refinement': 1,
                      'nonlimber_zmax': 4.5}
        info = {'likelihood': {'like': likelihood},
                'theory': {'camb': {'extra_args': {'kmax': 10}}}}
        finer = {'likelihood': dict(likelihood, accuracyboost=3, internal_accuracyboost=2,
                                    lmax=200000, kmax_boltzmann=60.0)}
        scan = self.cosmolike_post_settings(info, 'like', '3x2pt', finer)
        for label in ('reference', 'finer_reference'):
            controls = scan[label]['likelihood']
            assert (max(self.POST_NONLIMBER_CAPS), 0.0, 0.0) == (
                controls['lmax_nonlimber'], controls['nonlimber_tolerance_gg'],
                controls['nonlimber_tolerance_gs'])
        # the caps at least the MCMC cap 500, alone and with every grid row
        caps = [cap for cap in self.POST_NONLIMBER_CAPS if cap >= 500]
        assert caps == scan['caps']
        assert len(caps) == len(scan['nonlimber'])
        assert len(caps) * len(scan['grid']) == len(scan['nonlimber_combined'])
        assert 0.0 == scan['nonlimber'][0][1]['likelihood']['nonlimber_tolerance_gg']
        # shear: no non-Limber rows, the reference keeps the MCMC cap
        shear = self.cosmolike_post_settings(info, 'like', 'shear', finer)
        assert [] == shear['caps'] and [] == shear['nonlimber_combined']
        assert 500 == shear['reference']['likelihood']['lmax_nonlimber']
        # an MCMC cap above the reference cap: the reference would be looser
        likelihood['lmax_nonlimber'] = max(self.POST_NONLIMBER_CAPS) + 200
        with pytest.raises(ValueError):
            self.cosmolike_post_settings(info, 'like', '3x2pt', finer)

    def lcdm_record(self):
        """Build a plot record of the saved LCDM 3x2pt accuracy scores.

        The LCDM scores are read from the saved N-models score table
        (figures/accuracy_nmodels75_example2_seed137.txt, or the run's copy):
        75 rows, first the 50 broad/held points, then the 25 focused points;
        column 0 is Omega_m (checked against the point files) and column 2 the
        delta chi2.

        The record has the layout of results.json, so plot_records() draws the
        LCDM and w0wa rows the same way. The inputs are read as they are on
        disk; one that differs from the last commit gets a warning.

        Returns:
          dict with 'model_label', 'points', 'broad_label', 'selected',
          'focused_delta_chi2', 'broad' and 'omega_as_contours'.

        Raises:
          ValueError when the score table is not 75 x 4, or the scores and
          points are in a different order.
        """
        import numpy as np
        # the run's copies in a run of run_end_to_end.sh (stage 4 writes the
        # scores there), else the committed files
        source = self.test_input('data_vector/figures/accuracy_nmodels75_example2_seed137.txt')
        broad_path = self.test_input('nmodels_points_example2.npz')
        focused_path = self.test_input('nmodels_focused_example2.npz')
        contour_path = self.test_input('fisher_reference/3x2pt/lcdm_accuracy_contours.json')
        for path in (source, broad_path, focused_path, contour_path):
            self.warn_if_uncommitted(path)
        scores = np.loadtxt(source, ndmin=2)
        if (75, 4) != scores.shape:
            raise ValueError('LCDM saved scores require 75 rows and four columns')
        points = {}
        for label, path in [('broad', broad_path), ('focused', focused_path)]:
            with np.load(path, allow_pickle=False) as saved:
                names = saved['names'].tolist()
                points[label] = []
                for row in saved['values']:
                    # {name: value} of one point (i-th name with i-th value)
                    points[label].append(dict(zip(names, row.tolist())))
        for index, point in enumerate(points['broad'] + points['focused']):
            if point['omegam'] != scores[index, 0]:
                raise ValueError(f'LCDM score/point ordering differs at row {index}')
        contours = json.loads(contour_path.read_text())['panels']['omegam']
        return {'model_label': 'LCDM 3x2pt', 'points': points,
                'broad_label': 'broad / held mixture', 'selected': 'stored',
                'focused_delta_chi2': {'stored': scores[50:, 2].tolist()},
                'broad': {'selected': {'delta_chi2': scores[:50, 2].tolist()}},
                'omega_as_contours': {'95': contours[0][0], '68': contours[1][0]}}

    def control_label(
        self,
        record,  # saved result to check
        label,  # reference or curve identifier
    ):
        """Return a text label that lists the numerical controls of one setting.

        Arguments:
          record = a results.json record.
          label  = 'selected' or 'post'; the controls are read from record[label + '_controls'].

        Returns:
          a three-line string: the label, the global CosmoLike and CAMB controls,
          then the per-probe integration levels, the non-Limber cap and the two
          early-exit tolerances. Records without controls (the saved LCDM
          record) give label + ' (saved ordinary LCDM)'.
        """
        if label + '_controls' not in record:
            return label + ' (saved ordinary LCDM)'
        setting = record[label + '_controls']
        native = setting['likelihood']
        camb = setting['camb']
        controls = (native['accuracyboost'], native['internal_accuracyboost'],
                    native['integration_accuracy'], native['lmax'],
                    native['kmax_boltzmann'], camb['AccuracyBoost'],
                    camb.get('lAccuracyBoost', 1.0), camb['k_per_logint'], camb['kmax'])
        local = (native['integration_accuracy_ss'], native['integration_accuracy_gs'],
                 native['integration_accuracy_gg'], native['lmax_nonlimber'],
                 native['nonlimber_tolerance_gg'], native['nonlimber_tolerance_gs'])
        return (label + '\nboost/internal/level/lmax/kmax; CAMB boost/angular/grid/kmax='
                + str(controls) + '\nss/gs/gg/cap/tol_gg/tol_gs=' + str(local))

    def figure_helpers(self):
        """Import the shared plane helpers of shared_test_units.figures.

        --plot runs without cocoa_test_utils, which otherwise puts the
        cosmolike_core folder on sys.path; this function puts it there itself
        (once) before the import.

        Returns:
          (resolve_pairs, pair_coordinates).
        """
        core = str(self.COCOA / 'external_modules/code/cosmolike_core')
        if core not in sys.path:
            sys.path.insert(0, core)
        from shared_test_units.figures import pair_coordinates, resolve_pairs
        return resolve_pairs, pair_coordinates

    def record_labels(self):
        """Return the axis labels of the record figures, as Cobaya params blocks.

        The latex of every parameter of the project's params yamls
        (likelihood/params_*.yaml), updated with RECORD_LABELS, so no axis
        shows a raw parameter name.
        """
        from cobaya.yaml import yaml_load_file

        labels = {}
        for path in sorted((self.PROJECT / 'likelihood').glob('params_*.yaml')):
            for name, block in (yaml_load_file(str(path)) or {}).items():
                if isinstance(block, dict) and 'latex' in block:
                    labels[name] = {'latex': block['latex']}
        labels.update(self.RECORD_LABELS)
        return labels

    def record_planes(
        self,
        records,  # input records
        pairs=None,  # requested parameter planes
    ):
        """Resolve the --pairs planes on the points of every record.

        Arguments:
          records = list of record dicts (results.json or lcdm_record()).
          pairs   = the --pairs text; None selects the default planes, keeping those every record's
                    points can build.

        Returns:
          list, one entry per plane: {'tokens': (x, y), 'labels': (x label,
          y label), 'per_record': [resolve_pairs entry of each record]}.

        Raises:
          ValueError when a given pairs text does not resolve on a record, or
          no plane is left.
        """
        resolve_pairs, _ = self.figure_helpers()
        resolved = []
        for record in records:
            names = list(record['points']['focused'][0])
            resolved.append(resolve_pairs(names=names, spec=pairs, params_info=self.record_labels()))

        # Overlay only planes shared by all records. A plane can be missing if one
        # cosmology fixes a parameter.
        planes = []
        for plane in resolved[0]:
            per_record = []
            for record_planes_list in resolved:
                for candidate in record_planes_list:
                    if candidate['tokens'] == plane['tokens']:
                        per_record.append(candidate)
            if len(per_record) == len(records):
                planes.append({'tokens': plane['tokens'], 'labels': plane['labels'],
                               'per_record': per_record})
        if not planes:
            raise ValueError(f'No --pairs plane resolves on the points of every '
                             f'record ({pairs})')
        return planes

    def record_point_values(
        self,
        points,  # points to arrange as a matrix
        names,  # parameter order
    ):
        """Return the 2D array (points, names) of a list of {name: value} points.

        Arguments:
          points = list of {name: value} dicts.
          names  = parameter names, in the column order wanted.

        Returns:
          float64 array of shape (len(points), len(names)).
        """
        import numpy as np
        rows = []
        for point in points:
            rows.append([point[name] for name in names])
        return np.asarray(rows, dtype=np.float64)

    def saved_record_contours(self, record):
        """Return {(x, y): {'68': ..., '95': ...}} of the contours a record holds.

        Arguments:
          record = a results.json record or lcdm_record().

        Returns:
          one entry for 'omega_as_contours' (the plane OMEGA_AS_CONTOURS) and
          one for 'pair_contours', when present; {} when the record has none.
        """
        saved = {}
        if 'omega_as_contours' in record:
            saved[self.OMEGA_AS_CONTOURS] = record['omega_as_contours']
        if 'pair_contours' in record:
            saved[tuple(record['pair_contours']['tokens'])] = record['pair_contours']
        return saved

    def plot_records(
        self,
        paths,  # input record files
        output,  # output file or folder
        pairs=None,  # requested parameter planes
    ):
        """Draw the delta chi2 of each record against x and in each parameter plane.

        One figure row per record: delta chi2 against the first plane's x (log
        scale, LIMIT dashed), then one panel per --pairs plane colored by
        delta chi2, with Fisher contours when the record holds them.

        Arguments:
          paths  = list of results.json paths, or None for the saved LCDM record.
          output = figure file to write.
          pairs  = the --pairs text, or None for the default planes.

        Returns:
          nothing. Writes output.

        Raises:
          ValueError when a score is nonfinite or negative, the point counts
          differ, a plane does not resolve, or the legend covers the data.
        """
        import numpy as np
        from .plot_style import configure_plotting

        configure_plotting()
        from matplotlib import pyplot as plt
        from matplotlib.colors import LogNorm
        _, pair_coordinates = self.figure_helpers()

        records = []
        values = []
        for path in paths:
            if path is None:
                record = self.lcdm_record()
            else:
                self.warn_if_uncommitted(path)
                record = json.loads(path.read_text())
            records.append(record)
            focused = record['points']['focused']
            broad = record['points']['broad']
            focused_scores = record['focused_delta_chi2'][record['selected']]
            if 25 != len(focused) or (len(focused),) != np.shape(focused_scores):
                raise ValueError(
                    f"{path} has {len(focused)} focused rows and a score array "
                    f"of shape {np.shape(focused_scores)}. Regenerate 25 scored rows."
                )
            if not broad or 'selected' not in record['broad']:
                raise ValueError(
                    f"{path} lacks broad points or their MCMC scores. Repeat the scan."
                )
            for label, measured in record['broad'].items():
                distances = measured['delta_chi2']
                if (len(broad),) != np.shape(distances):
                    raise ValueError(
                        f"{path} has {len(broad)} broad rows and {label} scores of "
                        f"shape {np.shape(distances)}. Supply one score per row."
                    )
                values.extend(distances)
            values.extend(focused_scores)
        values = np.asarray(values)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError('Plot scores must be finite and nonnegative')
        planes = self.record_planes(records, pairs)
        floor = max(min(float(values.min()), self.LIMIT) / 3, 1.e-12)
        ceiling = max(float(values.max()), self.LIMIT) * 3
        # the shared delta chi2 color scale of the accuracy figures
        # (record_planes above put cosmolike_core on the path)
        from shared_test_units.figures import DELTA_CHI2_COLOR_RANGE
        norm = LogNorm(vmin=DELTA_CHI2_COLOR_RANGE[0], vmax=DELTA_CHI2_COLOR_RANGE[1])
        # one score column and one column per plane; the width per column is
        # that of the two-column figure
        ncols = 1 + len(planes)
        fig, axes = plt.subplots(len(records), ncols,
                                 figsize=(11.25 * ncols / 2, 4.17 * len(records)),
                                 squeeze=False, constrained_layout=True)
        try:
            for row, record in enumerate(records):
                points = record['points']
                focused = points['focused']
                broad = points['broad']
                names = list(focused[0])
                broad_values = self.record_point_values(broad, names)
                focused_values = self.record_point_values(focused, names)
                # the horizontal coordinate of the score panel: x of the first plane
                first = planes[0]['per_record'][row]
                broad_x, _ = pair_coordinates(pair=first, values=broad_values)
                focused_x, _ = pair_coordinates(pair=first, values=focused_values)
                focused_scores = record['focused_delta_chi2'][record['selected']]
                for label, marker in [('selected', 'o'), ('post', 's')]:
                    if label not in record['broad']:
                        continue
                    scores = np.asarray(record['broad'][label]['delta_chi2'])
                    axes[row, 0].scatter(broad_x, np.maximum(scores, floor), c=scores,
                                         norm=norm, cmap='viridis', marker=marker,
                                         label=(record.get('broad_label', 'Broad prior') +
                                                (' (MCMC)' if label == 'selected'
                                                 else ' (postprocess)')))
                # one 1-D array in the order broad, then focused
                all_scores = np.concatenate([record['broad']['selected']['delta_chi2'],
                                             focused_scores])
                axes[row, 0].scatter(focused_x, np.maximum(focused_scores, floor),
                                     c=focused_scores, marker='^', norm=norm, cmap='viridis',
                                     label='Fisher-focused (MCMC)')
                saved = self.saved_record_contours(record)
                for column, plane in enumerate(planes, start=1):
                    entry = plane['per_record'][row]
                    end = len(broad) + len(focused)
                    for start, stop, marker, shown in [(0, len(broad), 'o', broad_values),
                                                       (len(broad), end, '^', focused_values)]:
                        # (x, y) of every shown point in the plane
                        x, y = pair_coordinates(pair=entry, values=shown)
                        colored = axes[row, column].scatter(
                            x, y, c=all_scores[start:stop], norm=norm, cmap='viridis',
                            marker=marker)
                    contour = saved.get(tuple(plane['tokens']))
                    if contour is not None:
                        for probability, style in [('68', '-'), ('95', '--')]:
                            line = np.asarray(contour[probability])
                            axes[row, column].plot(line[:, 0], line[:, 1], color='black',
                                                   linewidth=1.8, linestyle=style)
                    axes[row, column].set_ylabel(plane['labels'][1], fontsize=24)
                    axes[row, column].set_xlabel(plane['labels'][0], fontsize=24)
                axes[row, 0].axhline(self.LIMIT, color='black', linestyle='--')
                axes[row, 0].set_yscale('log')
                axes[row, 0].set_ylim(floor, ceiling)
                axes[row, 0].set_ylabel(r'$\Delta\chi^2$', fontsize=24)
                axes[row, 0].set_title(record['model_label'], fontsize=19)
                axes[row, 0].set_xlabel(planes[0]['labels'][0], fontsize=24)
                for axis in axes[row]:
                    axis.tick_params(axis='both', labelsize=19)
                legend = axes[row, 0].legend(loc='lower center', bbox_to_anchor=(.5, 1.06),
                                             frameon=False, fontsize=12, ncol=3)
                fig.canvas.draw()
                if legend.get_window_extent().overlaps(axes[row, 0].get_window_extent()):
                    raise ValueError('Legend overlaps the score panel')
            fig.colorbar(colored, ax=axes[:, 1:], label=r'$\Delta\chi^2$', extend='both')
            Path(output).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output, dpi=180)
        finally:
            plt.close(fig)

    def record_contours(
        self,
        probe,  # shear or 3x2pt
        metadata,  # certified Fisher inputs
        pairs=None,  # requested parameter planes
    ):
        """Return the record entry with the Fisher ellipses of the first plane.

        The plane is the first one of --pairs that the Fisher names build
        (resolve_pairs; default omegam:As_1e9). Its ellipses are saved under
        'omega_as_contours' for the plane OMEGA_AS_CONTOURS, else under
        'pair_contours' together with the two names.

        Arguments:
          probe    = 'shear' or '3x2pt'.
          metadata = reference.json contents (names and center).
          pairs    = the --pairs text, or None for the default planes.

        Returns:
          {'omega_as_contours': contours} or {'pair_contours': {'tokens':
          [x, y], '68': ..., '95': ...}}; {} when no plane resolves.
        """
        resolve_pairs, _ = self.figure_helpers()
        planes = resolve_pairs(names=metadata['names'], spec=pairs)
        if not planes:
            return {}
        plane = planes[0]
        ellipses = self.contours(probe, metadata, plane)
        if self.OMEGA_AS_CONTOURS == tuple(plane['tokens']):
            return {'omega_as_contours': ellipses}
        ellipses['tokens'] = list(plane['tokens'])
        return {'pair_contours': ellipses}

    def contours(
        self,
        probe,  # shear or 3x2pt
        metadata,  # certified Fisher inputs
        plane=None,  # requested projection
    ):
        """Return the 68% and 95% Fisher ellipses in one parameter plane.

        Takes the 2 x 2 block C of the bounded Fisher covariance for the two
        columns of the plane, mapped to the plotted coordinates as T C T^T
        (resolve_pairs; T is the identity for two plain columns, so the block
        is used as it is).

        Taking the block of the covariance marginalizes over every other
        parameter: for a Gaussian, the marginal covariance of two parameters
        is their block of the full covariance. The inverse of the 2 x 2 block
        of the Fisher matrix would instead fix the others.

        With that matrix = L L^T (Cholesky), the points center + r L u, u on
        the unit circle, form the ellipse of squared distance r^2; r^2 is the
        chi2 quantile with two degrees of freedom (2.28 at 68%, 5.99 at 95%).

        Arguments:
          probe    = 'shear' or '3x2pt'.
          metadata = reference.json contents (names and center).
          plane    = one entry of resolve_pairs on metadata['names']; None selects (omegam, As_1e9).

        Returns:
          {'68': 257 [x, y] pairs, '95': 257 pairs}; the first and last pair
          coincide, so the curve is closed.
        """
        import numpy as np
        from scipy.stats import chi2
        resolve_pairs, _ = self.figure_helpers()
        names = metadata['names']
        if plane is None:
            plane = resolve_pairs(names=names, spec=':'.join(self.OMEGA_AS_CONTOURS))[0]
        covariance = np.loadtxt(self.REFERENCE / probe / 'bounded_covariance.txt')
        indices = list(plane['columns'])
        # np.ix_ selects the rows and the columns in indices: the 2 x 2 block
        covariance = covariance[np.ix_(indices, indices)]
        center = np.asarray(metadata['center'])[indices]
        transform = plane['transform']
        if not np.array_equal(transform, np.eye(2)):
            # a plane with an alias: the plotted covariance and center
            covariance = transform @ covariance @ transform.T
            center = transform @ center
        angle = np.linspace(0, 2 * np.pi, 257)
        circle = np.array([np.cos(angle), np.sin(angle)])
        root = np.linalg.cholesky(covariance)
        result = {}
        for probability in ('68', '95'):
            radius2 = chi2.ppf(float(probability) / 100, df=2)
            ellipse = center[:, None] + np.sqrt(radius2) * root @ circle
            result[probability] = ellipse.T.tolist()
        return result

    def dry_run_floor(
        self,
        probe,  # shear or 3x2pt
        lcdm_example,  # optional fixed dark-energy example
    ):
        """Describe the LCDM postprocessing floor in the dry-run report.

        Arguments:
          probe        = 'shear' or '3x2pt'.
          lcdm_example = optional LCDM example yaml path.

        Returns:
          one report entry with the checked floor controls.
        """
        return {'lcdm_postprocessing_floor':
                self.lcdm_post_floor(probe, lcdm_example)}

    def records_for(
        self,
        probe,  # one survey likelihood
        filename,  # file relative to the probe's output directory
        environment=None,  # optional launch settings for a test
    ):
        """Find a standalone measurement or use the published input.

        Arguments:
          probe = the survey probe folder.
          filename = the record required for this operation.
          environment = launch variables, or None for the current process.

        Explicit run directories never fall back to a published record.
        """
        if environment is None:
            environment = os.environ
        if environment.get('COCOA_TEST_RUN') or (self.OUTPUT / probe / filename).is_file():
            return self.OUTPUT
        return self.PUBLISHED

    def _parse_options(self):
        """Validate the requested operation and separate input and output paths.

        Returns:
          The parser for reporting launch errors, the parsed options and
          the directory that holds any existing records used by this step.
        """
        parser = argparse.ArgumentParser()
        probes = list(self.PROBES)
        probes.append('both')
        parser.add_argument(
            '--probe',
            choices=probes,
            default='shear',
            help='Use both with --preflight or --retime to share the MPI allocation',
        )
        modes = parser.add_mutually_exclusive_group(required=True)
        for option in ('dry-run', 'preflight', 'points', 'retime', 'run', 'plot',
                       'validate-production', 'apply-selection', 'replay',
                       'check-receipts', 'cosmolike-postprocessing'):
            modes.add_argument('--' + option, action='store_true')
        modes.add_argument('--worker', type=Path)

        # A worker writes a single prediction file. The other modes can work from the
        # survey record directory.
        parser.add_argument('--output', type=Path,
                            help='Record folder, default chains/test_w0wa_accuracy')
        parser.add_argument('--install', action='store_true',
                            help='--points only: publish to the certified Fisher folder')
        parser.add_argument('--work', type=Path, default=self.WORK,
                            help='Temporary vectors under the active run, or '
                                 'chains/w0wa_accuracy for standalone commands')
        parser.add_argument('--fisher-input', type=Path)
        parser.add_argument('--lcdm-record', type=Path)
        parser.add_argument('--lcdm-example', type=Path, default=None,
                            help='LCDM example yaml (default the baseline yamls '
                                 'tests/baseline_yamls/mcmc/EXAMPLE_MCMC1.yaml shear, '
                                 'EXAMPLE_MCMC2.yaml 3x2pt)')
        parser.add_argument('--pairs', default=None,
                            help='Parameter planes x:y,... of the records and the --plot '
                                 'figure (default omegam:As_1e9,w:wa; planes the points '
                                 'lack are left out)')

        # MPI distributes the calculations. Separate options control whether to report
        # or write the selected settings.
        parser.add_argument('--mpi', action='store_true',
                            help='Distribute preflight, paired timing, scoring or postprocessing')
        parser.add_argument('--yaml', type=Path, default=None,
                            help='--apply-selection: yaml to report on or write (default '
                                 'the user\'s example mcmc/EXAMPLE_MCMC3.yaml shear, '
                                 'EXAMPLE_MCMC4.yaml 3x2pt; never a baseline yaml); '
                                 '--validate-production: yaml to check (default the '
                                 'baseline copy)')
        parser.add_argument('--change-log', type=Path, default=None,
                            help='--apply-selection: tab-separated log of every change '
                                 '(or recommendation)')
        parser.add_argument('--write-yamls', action='store_true',
                            help='--apply-selection: write the yaml (default: report '
                                 'the changes only)')

        # Reusing broad rows, rescoring saved distances and recomputing references
        # require different amounts of new model work.
        parser.add_argument('--reuse-rows-from', type=Path, default=None,
                            help='--run and --cosmolike-postprocessing: the previous broad '
                                 'bank (prior_25.txt); a missing broad reference reuses the '
                                 'stored rows of that bank and evaluates only the new rows')
        parser.add_argument('--reselect', action='store_true',
                            help='--cosmolike-postprocessing: no model; pick the row again '
                                 'from the distances of the stored '
                                 'cosmolike_postprocessing.json with the current eligibility '
                                 'rules and rewrite the records')
        parser.add_argument('--recompute-references', action='store_true',
                            help='--run and --cosmolike-postprocessing: compute their '
                                 'references again and rewrite their entries of the '
                                 'reference store')
        args = parser.parse_args()

        # Check whether the caller supplied a path before filling in any default. An
        # implicit path is unsafe for worker output.
        if args.install and (not args.points or args.output is not None):
            parser.error('--install requires --points without --output')
        if args.worker and args.output is None:
            parser.error('--worker requires an explicit --output file')
        records = args.output
        if args.output is None:
            args.output = self.OUTPUT
            if args.validate_production:
                records = self.PUBLISHED
            elif args.reselect:
                records = self.records_for(args.probe, 'cosmolike_postprocessing.json')
            elif args.plot or args.apply_selection:
                records = self.records_for(args.probe, 'results.json')
            else:
                records = args.output

        # Reselection reads saved distances only. Options that request fresh model
        # work would otherwise be silently ignored.
        if args.recompute_references and not (args.run or args.cosmolike_postprocessing):
            parser.error('--recompute-references belongs to --run and '
                         '--cosmolike-postprocessing')
        if args.reselect and not args.cosmolike_postprocessing:
            parser.error('--reselect belongs to --cosmolike-postprocessing')
        if args.reselect and (args.mpi or args.recompute_references or args.reuse_rows_from):
            parser.error('--reselect evaluates nothing: no --mpi, --recompute-references '
                         'or --reuse-rows-from')
        if args.write_yamls and not args.apply_selection:
            parser.error('--write-yamls belongs to --apply-selection')
        return parser, args, records

    def main(self):
        """Parse the options and run one stage (see the module docstring).

        Order of the work:
          - --worker runs at once; then come the MPI checks, --plot and the
            thread checks;
          - --retime and --preflight run with their own preparation
            (run_retime, run_preflight); --points writes the point banks;
          - the other modes read the configuration and the ladder;
            --validate-production, --apply-selection, --check-receipts and
            --replay end there or after reading the banks, --dry-run after the
            LCDM start check;
          - the rest reads the banks and the provenance and runs
            --cosmolike-postprocessing (no receipt needed) or --run, which
            checks the preflight receipt and the run's own paired measurements;
            --check-receipts only reports whether these two match.

        Returns:
          nothing. With MPI, only rank 0 writes files and prints.

        Raises:
          SystemExit (argparse) for an invalid option combination; ValueError
          when a thread variable, the preflight receipt or the recorded timings
          fail their checks.
        """
        (
            parser,
            args,
            records,
        ) = self._parse_options()
        # A worker process evaluates one request and never touches MPI; it can
        # inherit the launcher's variables, so it runs before the MPI checks.
        if args.worker:
            self.worker(json.loads(args.worker.read_text()), args.output)
            return
        mpi_comm = None
        if args.mpi:
            # importing mpi4py.MPI starts MPI; COMM_WORLD holds every rank
            # that mpirun started
            from mpi4py import MPI
            mpi_comm = MPI.COMM_WORLD
        # MPI launchers put the number of ranks in each rank's environment:
        # Open MPI (OMPI_COMM_WORLD_SIZE), MPICH and Intel MPI (PMI_SIZE), PMIx
        # (PMIX_SIZE), MVAPICH2 (MV2_COMM_WORLD_SIZE). Several ranks without
        # --mpi would each run the whole stage.
        launched = 1
        for key in ('OMPI_COMM_WORLD_SIZE', 'PMI_SIZE', 'PMIX_SIZE', 'MV2_COMM_WORLD_SIZE'):
            launched = max(launched, int(os.environ.get(key, '1')))
        if mpi_comm is None and 1 < launched:
            parser.error('Use --mpi when the script runs under mpirun')
        if args.mpi and not (args.preflight or args.retime or args.run
                             or args.cosmolike_postprocessing):
            parser.error('--mpi requires --preflight, --retime, --run '
                         'or --cosmolike-postprocessing')
        if args.plot:
            if '3x2pt' != args.probe:
                parser.error('--plot currently compares tracked 3x2pt LCDM and w0wa records')
            self.plot_records([args.lcdm_record, records / args.probe / 'results.json'],
                         args.output / args.probe / 'lcdm_w0wa_accuracy.png',
                         pairs=args.pairs)
            return
        # One BLAS thread per rank: OpenBLAS, MKL, Accelerate (veclib) and
        # numexpr would otherwise start thread pools beside the OpenMP team.
        for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
                    'NUMEXPR_NUM_THREADS'):
            if '1' != os.environ.get(key):
                raise ValueError(f'Set {key}=1 before starting Python')
        required_omp_threads()
        if args.probe == 'both' and (not (args.preflight or args.retime)
                                     or args.lcdm_example is not None):
            parser.error('--probe both requires --preflight or --retime with baseline examples')
        if args.retime:
            self.run_retime(args=args, mpi_comm=mpi_comm)
            return
        if args.preflight:
            self.run_preflight(args, mpi_comm)
            return
        if args.points:
            if args.fisher_input is None:
                parser.error('--points requires --fisher-input with a certified reference')
            self.dependencies()
            from mcmc_w0wa_fisher import bank as build_bank
            destination = self.REFERENCE if args.install else args.output
            build_bank(probe=args.probe, reference=args.fisher_input,
                       output=destination / args.probe)
            return
        info, like = self.configuration(args.probe)
        ladder, finer = self.candidates(info, like, args.probe, args.lcdm_example)
        if args.validate_production:
            record_path = records / args.probe / 'results.json'
            self.committed(record_path)
            # the baseline copy (info) by default, the yaml the records were
            # made with; --yaml checks another file, such as the user's
            # example mcmc/EXAMPLE_MCMC<n>.yaml
            production_info = info
            if args.yaml is not None:
                production_info, _ = self.configuration(args.probe, args.yaml)
            self.validate_production(args.probe, production_info, like,
                                json.loads(record_path.read_text()), args.yaml)
            print('Production numerical controls equal the committed selection')
            return
        if args.apply_selection:
            # the record of --output, committed or not (a new --run): its
            # selected controls are the new defaults of the w0wa example
            from apply_selected_settings import apply_settings
            record_path = records / args.probe / 'results.json'
            record = json.loads(record_path.read_text())
            target = args.yaml
            if target is None:
                target = self.PROJECT / 'mcmc' / f'EXAMPLE_MCMC{self.PROBES[args.probe]}.yaml'
            # the target's own values (resolved with its class yaml) decide
            # which controls change; the baseline copy the selection computed
            # with is not the file written
            target_info, _ = self.configuration(args.probe, target)
            target_angular = target_info['theory']['camb']['extra_args']['lAccuracyBoost']
            if 'post_candidate_settings' in record:
                self.check_sampler_selection(ladder, record, target_angular)
            elif args.write_yamls:
                raise ValueError(f'{record_path} predates the angular ladder. Run fresh '
                                 '--preflight, --retime and --run before writing the YAML.')
            # only the controls whose selected value differs from the value the
            # target runs with (its own or the class yaml default) are written;
            # a control left to the class yaml stays there when it is unchanged
            native = {}
            camb = {}
            for block, key, current, selected in self.selection_differences(target_info, like, record):
                if block.startswith('likelihood'):
                    native[key] = selected
                else:
                    if 'lAccuracyBoost' == key and selected < current:
                        raise ValueError(f'Selected lAccuracyBoost {selected} is below the '
                                         f'target MCMC value {current}')
                    camb[key] = selected
            selection = f'test_w0wa_accuracy.py --run ({args.probe})'
            if not native and not camb:
                print(f'{target} runs the selection of {record_path}')
            # without --write-yamls the changes are only reported (RECOMMENDED)
            if native:
                apply_settings(target, ('likelihood', like), native, selection, args.change_log,
                               args.write_yamls)
            if camb:
                apply_settings(target, ('theory', 'camb', 'extra_args'), camb, selection,
                               args.change_log, args.write_yamls)
            return
        if args.check_receipts:
            # Check the current local measurements without starting a model.
            source = self.provenance(args.probe, info, ladder, finer)
            out = args.output.resolve() / args.probe
            points = self.bank(args.probe, info)
            _, timing_error = self.read_paired_timings(
                path=self.paired_timing_path(probe=args.probe, work=args.work),
                source=source,
                ladder=ladder,
                focused=points['focused'],
            )
            checks = [('preflight', self.receipt_problem(
                           out / 'preflight' / 'runtime_preflight.json', source, ladder,
                           finer)),
                      ('timing', timing_error)]
            for label, problem in checks:
                if problem is None:
                    print(f'w0wa receipts {args.probe}: {label} match')
                else:
                    print(f'w0wa receipts {args.probe}: {label} repeat: {problem}')
            return
        if args.replay:
            # bank() redraws both banks from the certified reference with the
            # shared draw and requires the committed rows (no model runs)
            points = self.bank(args.probe, info)
            print(f'{args.probe}: reproduced {len(points["focused"])} Fisher-region and '
                  f'{len(points["broad"])} broad-prior points from the saved banks. '
                  'Run fresh --preflight, --retime and --run to check angular accuracy.')
            return
        lcdm_start = self.verify_lcdm_start(args.probe, args.lcdm_example)
        if args.dry_run:
            mcmc_angular = info['theory']['camb']['extra_args']['lAccuracyBoost']
            post_ladders = {name: self.full_post_ladder(ladder, name, mcmc_angular)[0]
                            for name, _ in self.sampler_ladder(ladder, mcmc_angular)}
            print(json.dumps({'configuration': info, 'candidates': ladder, 'finer': finer,
                              'frozen_lcdm_start': lcdm_start,
                              'broad_postprocessing_by_sampler': post_ladders,
                              'cosmolike_postprocessing': self.cosmolike_post_settings(
                                  info, like, args.probe, finer),
                              **self.dry_run_floor(args.probe, args.lcdm_example)},
                             indent=2, default=str))
            return
        points = self.bank(args.probe, info)
        source = self.provenance(args.probe, info, ladder, finer)
        if args.cosmolike_postprocessing:
            self._postprocessing_stage(
                args=args,
                records=records,
                info=info,
                like=like,
                finer=finer,
                points=points,
                source=source,
                mpi_comm=mpi_comm,
            )
            return
        self._sampling_stage(
            args=args,
            info=info,
            like=like,
            ladder=ladder,
            finer=finer,
            points=points,
            source=source,
            mpi_comm=mpi_comm,
        )

    def _postprocessing_stage(
        self,
        args,  # postprocessing options and output paths
        records,  # source of the saved scan for --reselect
        info,  # resolved example
        like,  # survey likelihood name
        finer,  # control setting for reference predictions
        points,  # both banks, of which this stage uses only the broad one
        source,  # identities of the inputs and controls
        mpi_comm,  # communicator shared by the participating ranks
    ):
        """Select the controls for recomputing predictions over the broad prior.

        Arguments:
          args     = parsed command options.
          records  = source directory for a stored scan.
          info     = resolved Cobaya input.
          like     = survey likelihood name.
          finer    = finer reference setting.
          points   = certified point banks from bank().
          source   = input provenance saved with new measurements.
          mpi_comm = MPI communicator or None for a serial calculation.

        Only rank zero writes the selected setting, scores and timings.
        Reselection reads existing distances and does not evaluate a model.
        """
        root = mpi_comm is None or 0 == mpi_comm.Get_rank()
        # The scan reports a postprocessing setting and never writes a yaml.
        scan = self.cosmolike_post_settings(info, like, args.probe, finer)
        # the LCDM postprocessing setting, read from its committed records,
        # is a floor of every row of the scan
        scan['lcdm_floor'] = self.lcdm_post_floor(args.probe, args.lcdm_example)
        out = args.output.resolve() / args.probe
        if args.reselect:
            # no model: the stored distances with the current rules
            record = self.cosmolike_post_reselect(
                args.probe, scan, points['broad'],
                records / args.probe / 'cosmolike_postprocessing.json',
            )
        else:
            # the references are reused from the store when their key matches
            from shared_test_units import reference_store
            store = reference_store.open_store(tests_dir=self.TESTS, producer=self.SCRIPT,
                                               recompute=args.recompute_references)
            work = args.work.resolve() / args.probe / 'cosmolike_postprocessing'
            work.mkdir(parents=True, exist_ok=True)
            old_rows = None
            if args.reuse_rows_from is not None:
                old_rows = reference_store.read_point_table(args.reuse_rows_from)
            record = self.cosmolike_post_scan(args.probe, like, scan, points['broad'], store,
                                         work, mpi_comm, root, old_rows)
            if root:
                record['provenance'] = source
        if root:
            out.mkdir(parents=True, exist_ok=True)
            (out / 'cosmolike_postprocessing.json').write_text(
                json.dumps(record, indent=2) + '\n')
            text = '\n'.join(self.cosmolike_post_lines(record)) + '\n'
            (out / 'cosmolike_postprocessing.txt').write_text(text)
            if 'COCOA_TEST_RUN' in os.environ:
                # The selected index counts each block in scan order.
                rows = []
                for block in ('candidates', 'rungs', 'combined', 'nonlimber',
                              'nonlimber_combined'):
                    rows.extend(record[block])
                selected = rows[record['post']]
                print(f'      Selected postprocessing setting: {record["post_label"]}')
                print(f'      {len(selected["delta_chi2"])} broad points · maximum Δχ² '
                      f'{selected["max_delta_chi2"]:.3g} · '
                      f'{selected["failures"]} at or above {self.LIMIT:g}', flush=True)
                if record['post_warning']:
                    print(record['post_warning'], flush=True)
            else:
                print(text, flush=True)

    def _sampling_stage(
        self,
        args,  # selection options and output paths
        info,  # resolved survey configuration
        like,  # likelihood name
        ladder,  # cumulative candidates, least expensive first
        finer,  # reference controls
        points,  # focused and broad parameter dictionaries
        source,  # input identity for the preflight and timing checks
        mpi_comm,  # MPI communicator or None
    ):
        """Check the run's evidence, score both banks and write the sampling choice.

        Arguments:
          args     = parsed command options.
          info     = resolved Cobaya input.
          like     = survey likelihood name.
          ladder   = ordered candidate names and settings.
          finer    = reference controls used to measure prediction distances.
          points   = certified focused and broad rows.
          source   = provenance required of the preflight and timing records.
          mpi_comm = MPI communicator or None.

        Every rank needs the focused scores before selecting affordable
        candidates. The broad predictions then measure the improvement
        over the base setting. Rank zero writes the combined results.
        """
        root = mpi_comm is None or 0 == mpi_comm.Get_rank()
        mcmc_angular = info['theory']['camb']['extra_args']['lAccuracyBoost']
        sampler = self.sampler_ladder(ladder, mcmc_angular)
        if not sampler:
            raise ValueError(f'No sampler candidate reaches the configured '
                             f'CAMB lAccuracyBoost of {mcmc_angular:g}')
        out = args.output.resolve() / args.probe
        timing_path = self.paired_timing_path(probe=args.probe, work=args.work)
        receipt_path = args.output / args.probe / 'preflight' / 'runtime_preflight.json'
        problem = self.receipt_problem(receipt_path, source, ladder, finer)
        if problem is not None:
            raise ValueError(problem)
        costs_by_setting, problem = self.read_paired_timings(
            path=timing_path,
            source=source,
            ladder=ladder,
            focused=points['focused'],
            mpi_comm=mpi_comm,
        )
        if problem is not None:
            raise ValueError(problem)
        out.mkdir(parents=True, exist_ok=True)
        # the evaluation files of --retime and --run (not records)
        work = args.work.resolve() / args.probe
        work.mkdir(parents=True, exist_ok=True)
        # The references: reused from the project's store when their key
        # matches, otherwise evaluated below and written into the store.
        from shared_test_units import reference_store
        store = reference_store.open_store(tests_dir=self.TESTS, producer=self.SCRIPT,
                                           recompute=args.recompute_references)
        references = self.stored_references(args.probe, like, ladder, finer, points, store)
        references = previous_references(
            references=references,
            store=store,
            step=f'w0wa_run_{args.probe}',
            comm=mpi_comm,
        )
        if root:
            for label, rows in self.REFERENCE_JOBS:
                print(f'reference {label} ({rows} rows): {references[label]["key"]["reason"]}',
                      flush=True)
        # Focused rows: the high and finer references (when not stored) and
        # every ladder candidate. The last ladder entry is the high reference.
        jobs = []
        for label, rows in self.REFERENCE_JOBS:
            if 'focused' == rows and references[label]['entry'] is None:
                jobs.append({'probe': args.probe, 'setting': references[label]['setting'],
                             'rows': points['focused'], 'target': work / (label + '.npz')})
        for name, setting in ladder[:-1]:
            jobs.append({'probe': args.probe, 'setting': setting, 'rows': points['focused'],
                         'target': work / (name + '.npz')})
        # A broad comparison can start while the focused candidates run.
        # On one rank keep the early stop. A partial row replacement also
        # keeps its own ordered check of the old and new rows.
        pooled = (mpi_comm is not None and mpi_comm.Get_size() > 1
                  and args.reuse_rows_from is None)
        if pooled:
            if references['broad_finer']['entry'] is None:
                jobs.append({'probe': args.probe, 'setting': finer,
                             'rows': points['broad'], 'target': work / 'broad_finer.npz'})
            broad_jobs = {work / (name + '_broad.npz'): setting for name, setting in sampler}
            for name, setting in self.post_trials(ladder, sampler).items():
                broad_jobs[work / (name + '_broad.npz')] = setting
            for target, setting in broad_jobs.items():
                jobs.append({'probe': args.probe, 'setting': setting,
                             'rows': points['broad'], 'target': target,
                             'speculative': True})
            measured = evaluate_pool(
                jobs=jobs,
                comm=mpi_comm,
                cost=self._row_cost,
                evaluate=self.evaluate_all,
            )
        else:
            measured = self.evaluate_all_rows(jobs, mpi_comm)

        # Output file name -> result, so each reference finds its job.
        focused_results = {}
        for index in range(len(jobs)):
            focused_results[jobs[index]['target'].name] = measured[index]
        # the base candidate is always measured: it lends a stored reference
        # its precision and mask after the stored digests are checked
        anchor = focused_results[ladder[0][0] + '.npz']
        for label in ('high', 'finer', 'broad_finer'):
            current = references[label]
            # The live precision applies to both banks. The row count must
            # come from the bank being checked, even if the sizes differ.
            if not previous_matches(
                reference=current,
                anchor=anchor,
                count=len(points[current['rows']]),
            ):
                job = {'probe': args.probe, 'setting': current['setting'],
                       'rows': points[current['rows']], 'target': work / (label + '.npz')}
                if pooled or label != 'broad_finer':
                    retry = self.evaluate_all_rows(jobs=[job], mpi_comm=mpi_comm)
                    focused_results[job['target'].name] = retry[0]
        reference = self.reference_result(references['high'], focused_results.get('high.npz'),
                                     anchor, store, root)
        refined = self.reference_result(references['finer'], focused_results.get('finer.npz'),
                                   anchor, store, root)
        stability = self.distances(reference, refined)
        import numpy as np
        if root:
            np.savetxt(out / 'reference_stability.txt', stability, fmt='%.17g')
            # a report only: the selection does not read it
            print(f'reference stability (high against finer): maximum delta chi2 '
                  f'{float(np.max(stability)):.4g}, median {float(np.median(stability)):.4g} '
                  f'over the {len(stability)} focused rows (every row: '
                  f'{out / "reference_stability.txt"})', flush=True)
        scores = {}
        for name, setting in ladder[:-1]:
            scores[name] = self.distances(focused_results[name + '.npz'], refined).tolist()
        scores[ladder[-1][0]] = stability.tolist()
        # Broad rows for the base and every affordable candidate decide the
        # median gain; postprocessing() then walks the ladder for the post setting.
        base, cheap = self.affordable(scores, costs_by_setting, sampler)
        # dict() of (name, setting) pairs gives the lookup table {name: setting}
        settings = dict(ladder)
        broad_names = [base] + cheap
        broad_measured = None
        if references['broad_finer']['entry'] is None and args.reuse_rows_from is not None:
            broad_measured = self.reused_reference(
                args.probe, like, 'broad_finer', finer, points['broad'],
                reference_store.read_point_table(args.reuse_rows_from), store, work,
                mpi_comm, root, anchor=anchor)
        if pooled:
            broad_results = focused_results
            for name in broad_names:
                prediction(broad_results[name + '_broad.npz'])
        else:
            jobs = []
            if references['broad_finer']['entry'] is None and broad_measured is None:
                jobs.append({'probe': args.probe, 'setting': finer, 'rows': points['broad'],
                             'target': work / 'broad_finer.npz'})
            for name in broad_names:
                jobs.append({'probe': args.probe, 'setting': settings[name],
                             'rows': points['broad'], 'target': work / (name + '_broad.npz')})
            measured = self.evaluate_all_rows(jobs, mpi_comm)
            broad_results = {}
            for index in range(len(jobs)):
                broad_results[jobs[index]['target'].name] = measured[index]
        if broad_measured is None:
            broad_measured = broad_results.get('broad_finer.npz')
        broad_reference = self.reference_result(
            references['broad_finer'], broad_measured,
            broad_results[base + '_broad.npz'], store, root)
        broad_scores = {}
        broad_costs = {}
        for name in broad_names:
            broad_scores[name] = self.distances(broad_results[name + '_broad.npz'], broad_reference)
            broad_costs[name] = broad_results[name + '_broad.npz']['costs']
        selected = self.select(scores, broad_scores, base, cheap)
        post_ladder, adjusted = self.full_post_ladder(ladder, selected, mcmc_angular)
        post_scores = {name: broad_scores[name] for name, _ in post_ladder
                       if name in broad_scores and name not in adjusted}
        post_costs = {name: broad_costs[name] for name in post_scores}
        post, post_warning = self.postprocessing(
            args.probe, post_ladder, selected, points, broad_reference, post_scores,
            post_costs, work, mpi_comm, prepared=broad_results if pooled else None,
            adjusted=adjusted)
        if root and post_warning:
            print(post_warning)
        gains = {}
        for name in cheap:
            gains[name] = self.median_gain(scores, broad_scores, base, name)
        broad = {}
        for label, distance, costs in [('base', broad_scores[base], broad_costs[base]),
                                       ('selected', broad_scores[selected], broad_costs[selected]),
                                       ('post', post_scores[post], post_costs[post])]:
            broad[label] = {'delta_chi2': distance.tolist(),
                            'failures': int(np.count_nonzero(distance >= self.LIMIT)),
                            'paired_seconds': costs.tolist()}
        lcdm_base = np.mean(costs_by_setting['base']['lcdm_paired_seconds'], axis=0)
        lcdm_selected = np.mean(
            costs_by_setting[selected]['lcdm_paired_seconds'], axis=0)
        report = {'model_label': 'w0wa ' + args.probe,
                  'points': {'focused': points['focused'], 'broad': points['broad']},
                  # the contours of the first --pairs plane, under the key
                  # record_contours chooses ('omega_as_contours' by default);
                  # ** copies the one entry of the returned dict into this one
                  **self.record_contours(args.probe, points['metadata'], args.pairs),
                  'lcdm_selected_over_base_component_cost':
                  (lcdm_selected / lcdm_base).tolist(),
                  'provenance': source, 'base': base, 'selected': selected,
                  # every CosmoLike and CAMB setting of every candidate and of
                  # the finer reference, class defaults included (the
                  # likelihood block is resolved by update_info), and the CAMB
                  # theory options outside extra_args
                  'candidate_settings': settings, 'finer_setting': finer,
                  'camb_theory_options': self.camb_theory_options(info),
                  'selected_controls': settings[selected], 'post': post,
                  'post_candidate_settings': dict(post_ladder),
                  'post_controls': dict(post_ladder)[post], 'post_warning': post_warning,
                  'focused_delta_chi2': scores, 'broad': broad,
                  'affordable': cheap, 'median_gain': gains, 'gain_limit': self.GAIN_LIMIT,
                  'reference_stability': stability.tolist(), 'threshold': self.LIMIT,
                  # every store entry of the references, reused or written
                  'reference_store': store['used']}
        if root:
            (out / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
            if 'COCOA_TEST_RUN' in os.environ:
                maximum = max(scores[selected])
                count = len(scores[selected])
                failed = sum(value >= self.LIMIT for value in scores[selected])
                print(f'      Selected w0wa setting: {selected} '
                      f'(CAMB lAccuracyBoost {settings[selected]["camb"]["lAccuracyBoost"]:g})')
                print(f'      Broad postprocessing setting: {post} '
                      f'(CAMB lAccuracyBoost {report["post_controls"]["camb"]["lAccuracyBoost"]:g})')
                print(f'      Focused points: {count} checked, {count - failed} passed, '
                      f'{failed} failed · maximum Δχ² {maximum:.3g} (limit {self.LIMIT:g})')
                print(f'      {len(broad_scores[selected])} broad points · maximum Δχ² '
                      f'{max(broad_scores[selected]):.3g} · '
                      f'{broad["selected"]["failures"]} at or above {self.LIMIT:g}', flush=True)


# Shared broad-bank scoring against the stored w0wa reference.

def evaluate_broad(
    accuracy,  # survey accuracy driver
    probe,  # shear or 3x2pt
    setting,  # numerical controls
    rows,  # requested parameter rows
    work,  # folder for rank-local evaluations
    mpi_comm=None,  # MPI communicator or None
):
    """Evaluate and join the broad bank with the shared MPI row helper.

    Arguments:
      accuracy = project w0wa accuracy driver.
      probe    = 'shear' or '3x2pt'.
      setting  = resolved Lambda-CDM baseline controls.
      rows     = broad points in saved bank order.
      work     = folder for the evaluation file and temporary rank parts.
      mpi_comm = MPI communicator, or None for one process.

    Returns:
      An evaluate() result with one vector and cost pair per broad row.

    Raises:
      ValueError when the shared row helper rejects a part.
    """
    jobs = [
        {
            'probe': probe,
            'setting': setting,
            'rows': rows,
            'target': work / 'base_broad.npz',
        },
    ]
    measured = accuracy.evaluate_all_rows(jobs=jobs, mpi_comm=mpi_comm)
    return measured[0]


def score_broad_baseline(
    accuracy,
    producer,
    probe,  # "shear" or "3x2pt"
    output_root,  # folder of <probe>/results.json
    work_root,  # folder of the evaluation file (and of the record without install)
    install,  # True writes the record beside results.json
    dry_run=False,  # True stops after the checks and the reference lookup
    mpi_comm=None,  # MPI communicator, or None for one process
):
    """Score the LCDM MCMC setting at the saved broad w0wa rows of one probe.

    Reads <output_root>/<probe>/results.json, checks its preflight and
    determinism records, evaluates the LCDM setting at the same broad rows
    and writes base_broad_results.json (into <work_root>/<probe>/, or
    beside results.json with install=True). dry_run=True stops after the
    checks and the reference lookup and writes nothing.

    Arguments:
      accuracy   = project w0wa accuracy driver.
      producer   = path of the project scorer for reference provenance.
      probe       = "shear" or "3x2pt".
      output_root = Path of the folder of <probe>/results.json.
      work_root   = Path of the folder of the evaluation file, and of the
                    record without install.
      install     = True writes the record beside results.json.
      dry_run     = True stops after the checks and the reference lookup.
      mpi_comm    = MPI communicator, or None for one process.

    Returns:
      nothing.

    Raises:
      ValueError when results.json, the preflight receipt or the stored
      broad reference does not match the current computation.

    Side effects:
      writes base_broad.npz and the record (rank 0 only); prints a summary.
    """
    root = mpi_comm is None or 0 == mpi_comm.Get_rank()
    info, like = accuracy.configuration(probe)
    ladder, finer = accuracy.candidates(info, like, probe)
    accuracy.verify_lcdm_start(probe)
    points = accuracy.bank(probe, info)
    folder = output_root / probe
    result_path = folder / "results.json"
    selected = json.loads(result_path.read_text())
    accuracy.validate_production(probe, info, like, selected)
    if selected["points"]["broad"] != points["broad"]:
        raise ValueError("The committed broad rows differ from the current bank")
    # The thread counts are left out of the identity: a data vector does
    # not depend on them (the preflight checks this bitwise), so a resume
    # with other threads may score the same record. Only the timings
    # depend on them.
    source = accuracy.provenance(probe, info, ladder, finer)
    recorded = accuracy.computation_identity(selected["provenance"])
    current = accuracy.computation_identity(source)
    if recorded != current:
        raise ValueError("Source files, physics or numerical settings changed since scoring")
    # the determinism record of the probe, as the scoring run (--run) checks it
    problem = accuracy.receipt_problem(
        folder / "preflight" / "runtime_preflight.json", source, ladder, finer)
    if problem is not None:
        raise ValueError(problem)

    # The broad reference (the finer setting at the broad rows) comes from
    # the project's reference store, where test_w0wa_accuracy.py --run put
    # it. Its key holds the setting, the rows and the prior and physics hash.
    # A changed source digest is an immediate miss here because this lookup
    # does not recompute a row before reuse.
    from shared_test_units import reference_store
    store = reference_store.open_store(tests_dir=accuracy.TESTS, producer=producer)
    stored = accuracy.stored_references(probe, like, ladder, finer, points, store)
    stored = stored["broad_finer"]
    if stored["entry"] is None:
        raise ValueError(
            "The reference store holds no broad reference for the current "
            f"computation ({stored['key']['reason']}); run "
            "test_w0wa_accuracy.py --run first"
        )
    if root:
        print(f"{probe}: results.json, preflight receipt and broad reference "
              f"({stored['entry']['file']}) match the current computation", flush=True)
    if dry_run:
        return

    # The evaluation file is not a record: it goes to the work folder.
    work = work_root.resolve() / probe
    work.mkdir(parents=True, exist_ok=True)
    baseline = evaluate_broad(
        accuracy=accuracy,
        probe=probe,
        setting=dict(ladder)["base"],
        rows=points["broad"],
        work=work,
        mpi_comm=mpi_comm,
    )
    # every rank took part in the evaluation; only rank 0 scores and
    # writes the record
    if not root:
        return
    # reference_result checks the stored precision, mask and row count
    # against the baseline before it lends them to the stored vectors. Its
    # positional arguments: the stored broad entry; measured = None (the
    # reference is read from the store, not computed here); the anchor
    # (baseline), whose precision and mask it takes; the store; root =
    # True (only rank 0 reaches this line).
    reference = accuracy.reference_result(stored, None, baseline, store, True)
    distance = accuracy.distances(baseline, reference)
    selected_distance = np.asarray(selected["broad"]["selected"]["delta_chi2"])
    if selected_distance.shape != distance.shape:
        raise ValueError("The selected broad record needs the same 25 rows")
    record = {
        "probe": probe,
        "reference": "finer",
        "bank": "25 broad w0wa points from the matched MCMC prior",
        "baseline": "Lambda-CDM MCMC numerical controls on w0wa coordinates",
        "point_bank_sha256": accuracy.canonical(points["broad"]),
        "baseline_controls": dict(ladder)["base"],
        "reference_controls": finer,
        "threshold": accuracy.LIMIT,
        "failures": int(np.count_nonzero(distance >= accuracy.LIMIT)),
        "maximum_delta_chi2": float(distance.max()),
        "draws_improved_by_selected": int(np.count_nonzero(selected_distance < distance)),
        "median_delta_chi2_reduction": float(np.median(distance - selected_distance)),
        "largest_delta_chi2_reduction": float(np.max(distance - selected_distance)),
        "largest_delta_chi2_increase": float(np.max(selected_distance - distance)),
        "delta_chi2": distance.tolist(),
    }
    # the record goes beside the evaluation file, in the work folder
    # (chains/, outside git); install writes it beside results.json
    output = work / "base_broad_results.json"
    if install:
        output = folder / "base_broad_results.json"
    output.write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {output}", flush=True)
    print(probe, "broad baseline:", record["failures"], "of", len(points["broad"]), "above",
          accuracy.LIMIT, "; maximum", record["maximum_delta_chi2"])


def broad_baseline_main(
    accuracy,  # survey accuracy driver
    score,  # project scoring function
):
    """Parse the project command and call its bound scorer.

    Arguments:
      accuracy = project accuracy driver, including the probe roster.
      score = project scorer with its own input and provenance checks.
    """
    import argparse
    import os
    from pathlib import Path
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", choices=tuple(accuracy.PROBES), required=True)
    parser.add_argument("--output", type=Path,
                        help="Folder of <probe>/results.json, default the local "
                             "measurement or the published record")
    parser.add_argument("--work", type=Path, default=accuracy.WORK,
                        help="Evaluation files under the run or chains/w0wa_accuracy")
    parser.add_argument("--install", action="store_true",
                        help="Write base_broad_results.json beside results.json "
                             "in --output instead of the work folder")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run the checks and look up the reference; evaluate "
                             "and write nothing")
    parser.add_argument("--mpi", action="store_true",
                        help="Split broad baseline rows over MPI ranks")
    arguments = parser.parse_args()
    mpi_comm = None
    if arguments.mpi:
        from mpi4py import MPI
        mpi_comm = MPI.COMM_WORLD
    # the launchers of Open MPI, MPICH, PMIx and MVAPICH set one of these;
    # without --mpi every process would repeat the whole run
    launched = 1
    for key in ('OMPI_COMM_WORLD_SIZE', 'PMI_SIZE', 'PMIX_SIZE', 'MV2_COMM_WORLD_SIZE'):
        launched = max(launched, int(os.environ.get(key, '1')))
    if mpi_comm is None and 1 < launched:
        parser.error('Use --mpi when the script runs under mpirun')
    output = arguments.output
    if output is None:
        if arguments.install and not os.environ.get("COCOA_TEST_RUN"):
            output = accuracy.PUBLISHED
        else:
            output = accuracy.records_for(arguments.probe, "results.json")
    score(
        probe=arguments.probe,
        output_root=output,
        work_root=arguments.work,
        install=arguments.install,
        dry_run=arguments.dry_run,
        mpi_comm=mpi_comm,
    )


# Score the numerical settings used to reprocess a w0wa chain.
#
# The project command score_w0wa_table1_post.py combines the selected
# projection accuracy with stricter CAMB controls. The two measurements
# at a broad point share an MPI rank so their costs are comparable. Each
# distance uses the finer reference for its own set of points.

ROW_KEYS = ("integration_accuracy", "integration_accuracy_ss",
            "integration_accuracy_gs", "integration_accuracy_gg",
            "lmax_nonlimber", "nonlimber_tolerance_gg",
            "nonlimber_tolerance_gs")


def standard_row_explanation(row_label):
    """Describe the selected native row and the combined CAMB setting.

    Arguments:
      row_label = selected CosmoLike postprocessing row label.

    Returns:
      lines for the postprocessing record header.
    """
    return [f"# CosmoLike keys: the selected row of cosmolike_postprocessing.json "
            f"({row_label}); kmax_boltzmann and CAMB wavenumber controls: "
            "the high candidate of the w0wa scan",
            "# CAMB lAccuracyBoost comes from the w0wa broad-prior postprocessing choice"]


def table1_setting(
    probe,  # shear or 3x2pt
    ladder,  # ordered numerical candidates
    output_root,  # record directory
):
    """Return the Table 1 postprocessing setting of one probe.

    The "high" candidate with the ROW_KEYS of the selected row of the
    CosmoLike postprocessing scan; every other CosmoLike key of that row must
    already equal the one of "high".

    Arguments:
      probe       = 'shear' or '3x2pt'.
      ladder      = (name, setting) pairs from accuracy.candidates().
      output_root = the folder of the w0wa records (w0wa_accuracy/).

    Returns:
      (setting, row_label): setting = {'likelihood': dict, 'camb': dict};
      row_label = the label of the selected row in the scan record.

    Raises:
      ValueError when another key of the selected row differs from "high".
    """
    path = output_root / probe / "cosmolike_postprocessing.json"
    record = json.loads(path.read_text())
    row = record["post_controls"]["likelihood"]
    setting = deepcopy(dict(ladder)["high"])
    for boost in (setting["likelihood"]["accuracyboost"],
                  row.get("accuracyboost", setting["likelihood"]["accuracyboost"])):
        if not math.isfinite(boost) or boost <= 0:
            raise ValueError(f"Table 1 accuracyboost must be finite and positive: {boost!r}")
    for key in ROW_KEYS:
        # the shear row's non-Limber keys equal those of high (shear does
        # not read them)
        if key in row and setting["likelihood"].get(key) != row[key]:
            setting["likelihood"][key] = row[key]
    differ = []
    for key, value in row.items():
        if "kmax_boltzmann" != key and setting["likelihood"].get(key) != value:
            differ.append(f"{key}: high {setting['likelihood'].get(key)}, row {value}")
    if differ:
        raise ValueError("The selected row and high differ beyond the integration "
                         "and non-Limber keys and kmax_boltzmann: " + "; ".join(differ))
    return setting, record["post_label"]


def summary(
    accuracy,  # survey accuracy driver
    distance,  # per-point prediction distances
):
    """Return (largest, median, count >= LIMIT) of one set of distances."""
    return (float(np.max(distance)), float(np.median(distance)),
            int(np.count_nonzero(distance >= accuracy.LIMIT)))


def old_record_rows(
    path,  # measured score table
    setting_sha,  # current combined settings
    finer_sha,  # reference settings
    focused_sha,  # ordered focused points
    broad_sha,  # ordered broad points used for the old table
    environment=None,  # launch settings for the thread count check
    baseline_sha=None,  # MCMC setting paired with the postprocessing timings
):
    """Return {(bank, row): (delta_chi2, cosmolike_s, camb_s)} of an existing record.

    Arguments:
      path        = Path of the existing table1_postprocessing.txt.
      setting_sha = canonical SHA-256 of the current combined postprocessing setting.
      finer_sha   = canonical SHA-256 of the current finer reference
                    setting.
      focused_sha = canonical SHA-256 of the current focused rows.
      broad_sha   = canonical SHA-256 of the previous broad rows in order.
      environment = launch variables, or None for the current process.
      baseline_sha = LambdaCDM MCMC setting fingerprint, or None for legacy timings.

    Raises:
      ValueError when the record holds another setting, finer reference or
      focused points, or times of another OpenMP thread count (then every
      row must be evaluated again).
    """
    text = path.read_text()
    # kept times mix with new ones only at the same thread count
    threads = required_omp_threads(environment=environment)
    if f"(report only, {threads} OpenMP threads)" not in text:
        raise ValueError(f"{path} holds times of another thread count than {threads}; "
                         "run without --reuse-rows-from")
    for label, value in (("setting sha256 (canonical JSON)", setting_sha),
                         ("finer reference setting sha256 (canonical JSON)", finer_sha)):
        if f"# {label}: {value}\n" not in text:
            raise ValueError(f"{path} holds another {label}; run without --reuse-rows-from")
    if baseline_sha is not None:
        if f"# timing ΛCDM MCMC setting sha256 (canonical JSON): {baseline_sha}\n" not in text:
            raise ValueError(f"{path} used another MCMC timing setting; run without --reuse-rows-from")
    # The old scores are indexed by position. A different order for the
    # same points would silently attach each score to another cosmology.
    for bank, digest in (("focused", focused_sha), ("broad", broad_sha)):
        headers = [line for line in text.splitlines() if line.startswith(f"# {bank} points:")]
        if len(headers) != 1 or not headers[0].endswith(f", rows sha256 {digest}"):
            raise ValueError(f"{path} holds other {bank} points or a different row order. "
                             "Run without --reuse-rows-from.")
    rows = {}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        bank, row, delta, cosmolike, camb = line.split()
        rows[(bank, int(row))] = (float(delta), float(cosmolike), float(camb))
    return rows


def measure_table(
    accuracy,
    probe,  # shear or 3x2pt
    points,  # ordered broad and focused point lists
    evaluated,  # indices that need new postprocessing predictions
    setting,  # combined postprocessing controls
    baseline,  # LambdaCDM MCMC controls used for the time ratios
    work,  # directory of evaluation files
    mpi_comm,  # optional communicator
):
    """Time both broad predictions on the same rank and restore point order.

    Each group uses its original warm-up and its own model. A partial
    refresh retains the original broad point numbers for rank assignment.
    Only rank zero needs the assembled vectors, masks and times.

    Arguments:
      accuracy  = project w0wa accuracy driver.
      probe     = "shear" or "3x2pt".
      points    = {"broad": [point, ...], "focused": [point, ...]}, each
                  point a {name: value} dict, in bank order.
      evaluated = {"broad": [index, ...], "focused": [index, ...]}: the
                  rows of each bank that need new postprocessing predictions.
      setting   = the combined postprocessing setting, {"likelihood": dict, "camb": dict}.
      baseline  = the LCDM MCMC setting, timed at every broad point for the
                  time ratios.
      work      = Path of the folder of the evaluation files.
      mpi_comm  = MPI communicator, or None for one process.

    Returns:
      (measured, mcmc) on rank 0: measured = {bank: evaluate() result of
      the combined postprocessing setting} for each evaluated bank, mcmc = the evaluate()
      result of the MCMC setting at every broad point; (None, None) on the
      other ranks.
    """
    size = 1 if mpi_comm is None else mpi_comm.Get_size()
    # Rank pairing: paired_owners assigns each point of a group to one
    # rank. With the focused rows to evaluate there are two groups, and
    # they take disjoint halves of the ranks. The MCMC job below reuses
    # broad_ranks, so a broad point runs the combined postprocessing setting and the MCMC
    # setting on the same rank: its time ratio compares two times taken on
    # the same cores.
    groups = 2 if evaluated["focused"] else 1
    broad_ranks = accuracy.paired_owners(
        count=len(points["broad"]),
        size=size,
        groups=groups,
    )
    jobs = []
    owners = []
    names = []
    for bank in ("broad", "focused"):
        if not evaluated[bank]:
            continue
        indices = evaluated[bank]
        ranks = broad_ranks
        if bank == "focused":
            ranks = accuracy.paired_owners(
                count=len(points[bank]),
                size=size,
                group=1,
                groups=groups,
            )
        names.append(bank)
        jobs.append({
            "probe": probe,
            "setting": setting,
            "rows": [points[bank][i] for i in indices],
            "target": work / f"table1_post_{bank}.npz",
        })
        # a partial refresh keeps each point's rank of the full bank
        owners.append([ranks[i] for i in indices])
    jobs.append({
        "probe": probe,
        "setting": baseline,
        "rows": points["broad"],
        "target": work / "table1_mcmc_broad.npz",
    })
    owners.append(broad_ranks)
    results = accuracy.evaluate_pairs(
        jobs=jobs,
        owners=owners,
        mpi_comm=mpi_comm,
    )
    # evaluate_pairs returns the results on rank 0 and None elsewhere
    if results is None:
        return None, None
    # the last result is the MCMC job; the others follow names
    measured = dict(zip(names, results[:-1], strict=True))
    return measured, results[-1]


def score(
    accuracy,
    producer,
    project,
    table1_setting,
    row_explanation,
    probe,  # shear or 3x2pt
    output_root,  # directory of each probe's records
    work_root,  # directory of temporary evaluations
    dry_run,  # verify inputs only
    old_table=None,  # optionally reuse previously measured rows
    mpi_comm=None,  # distribute complete point pairs
    records_root=None,  # existing inputs if separate from the destination
):
    """Evaluate and score the combined postprocessing setting of one probe; write its record.

    Arguments:
      accuracy        = project w0wa accuracy driver.
      producer        = path of the project scorer for provenance.
      project         = project name in the record header.
      table1_setting  = project function that joins native and CAMB controls.
      row_explanation = project function that describes that joined row.
      probe           = "shear" or "3x2pt".

      output_root  = destination for the new postprocessing table.
      work_root    = folder of the temporary evaluations.
      dry_run      = True stops after validating the inputs and references.
      old_table    = previous broad bank (prior_25.txt), or None to evaluate
                     every row. Only unchanged points can reuse a score.
      mpi_comm     = MPI communicator, or None for serial execution.
      records_root = input directory, defaulting to output_root.

    Returns:
      nothing.

    Raises:
      ValueError when the setting is looser than the LCDM postprocessing
      setting, when its non-Limber cap exceeds the reference's, when the
      preflight receipt or a stored reference does not match, when the
      committed record would get times of another thread count, or when a
      stored reference fails its row check.

    Side effects:
      writes the evaluation files in <work_root>/<probe>/ and, on rank 0,
      <output_root>/<probe>/table1_postprocessing.txt; prints the record
      header.
    """
    root = mpi_comm is None or 0 == mpi_comm.Get_rank()
    threads = required_omp_threads()
    if records_root is None:
        records_root = output_root
    # Step 1: the w0wa example, the ladder, the finer reference and the
    # certified point banks, exactly as the w0wa scan builds them.
    info, like = accuracy.configuration(probe)
    ladder, finer = accuracy.candidates(info, like, probe)
    accuracy.verify_lcdm_start(probe)
    points = accuracy.bank(probe, info)
    setting, row_label = table1_setting(probe, ladder, records_root)
    mcmc_angular = info["theory"]["camb"]["extra_args"]["lAccuracyBoost"]
    scan_path = records_root / probe / "cosmolike_postprocessing.json"
    native_scan = json.loads(scan_path.read_text())
    if native_scan["mcmc_controls"]["camb"]["lAccuracyBoost"] != mcmc_angular:
        raise ValueError(f"{scan_path} used different MCMC angular accuracy. "
                         "Rerun the CosmoLike postprocessing scan.")
    source = accuracy.provenance(probe, info, ladder, finer)
    results_path = records_root / probe / "results.json"
    if not results_path.is_file():
        raise ValueError(f"{results_path} is missing. Run the w0wa accuracy ladder first.")
    results = json.loads(results_path.read_text())
    if (accuracy.computation_identity(results["provenance"])
            != accuracy.computation_identity(source)):
        raise ValueError(f"{results_path} has different inputs. Repeat --preflight, "
                         "--retime and --run before scoring Table 1.")
    accuracy.validate_production(probe, info, like, results)
    baseline = dict(ladder)["base"]
    baseline_sha = accuracy.canonical(baseline)
    expected = accuracy.checked_post_setting(ladder, results, mcmc_angular)
    setting["camb"]["lAccuracyBoost"] = expected["camb"]["lAccuracyBoost"]
    # The setting must be at least as strict as the LCDM postprocessing
    # setting in every key, so it also serves LCDM chains.
    floor = accuracy.lcdm_post_floor(probe)
    problems = accuracy.lcdm_floor_problems(setting["likelihood"], floor)
    if root:
        print(f"{probe} LCDM postprocessing floor: {floor}", flush=True)
    # CAMB: no key below the LCDM example's, and the k range CAMB computes
    # no smaller. Cobaya's CAMB runs to the larger of the k the likelihood
    # asks for (kmax_boltzmann x accuracyboost) and extra_args kmax.
    lcdm_camb = accuracy.verify_lcdm_start(probe)["CAMB"]
    for key, value in lcdm_camb.items():
        if setting["camb"][key] < value:
            problems.append(f"CAMB {key} {setting['camb'][key]} (floor {value})")
    likelihood = setting["likelihood"]
    asked = likelihood["kmax_boltzmann"] * likelihood["accuracyboost"]
    k_range = max(asked, setting["camb"]["kmax"])
    lcdm_asked = floor["kmax_boltzmann"] * floor["accuracyboost"]
    lcdm_k_range = max(lcdm_asked, lcdm_camb["kmax"])
    if k_range < lcdm_k_range:
        problems.append(f"CAMB k range {k_range} (floor {lcdm_k_range})")
    if problems:
        raise ValueError("The combined postprocessing setting is looser than the LCDM postprocessing "
                         "setting in " + "; ".join(problems) + "; run "
                         "test_w0wa_accuracy.py --cosmolike-postprocessing --reselect "
                         "(stored distances, no model) or --cosmolike-postprocessing "
                         "again")
    # The score measures the setting only when the reference computes the
    # non-Limber terms over at least as many multipoles as the setting.
    cap = setting["likelihood"].get("lmax_nonlimber")
    reference_cap = finer["likelihood"].get("lmax_nonlimber")
    if cap is not None and reference_cap is not None and cap > reference_cap:
        raise ValueError(f"The combined postprocessing setting has the non-Limber cap {cap}, above the "
                         f"cap {reference_cap} of the finer reference; the score would "
                         "measure the reference's truncation, not the setting.")
    # A standalone reselect writes a new scan but performs no preflight.
    # Locate the receipt independently and check its complete provenance.
    receipt = "preflight/runtime_preflight.json"
    receipt_root = records_root
    if records_root != output_root:
        receipt_root = accuracy.records_for(probe, receipt)
    problem = accuracy.receipt_problem(
        receipt_root / probe / receipt,
        source, ladder, finer)
    if problem is not None:
        raise ValueError(problem)

    # Step 2: the finer references of the scan at both banks, from the
    # store: "finer" at the focused rows, "broad_finer" at the broad rows.
    # The keys are those of accuracy.stored_references; the lookup asks
    # for a row check (check=True) of an entry computed with older sources.
    #
    # Only rank 0 reads the store. An error there is caught and turned into
    # text, which bcast then sends to every rank (on the other ranks it
    # replaces their own None): all ranks raise together. A rank-0 error
    # raised alone would leave the other ranks waiting forever in the next
    # collective call (the evaluation of Step 3). store, stored, labels and
    # changed exist on rank 0 only; the other ranks return before Step 4
    # reads them.
    from shared_test_units import reference_store
    problem = None
    try:
        if root:
            store = reference_store.open_store(tests_dir=accuracy.TESTS, producer=producer)
            stored = accuracy.stored_references(probe, like, ladder, finer, points, store)
            labels = {"broad": "broad_finer", "focused": "finer"}
            for rows, label in labels.items():
                entry = reference_store.lookup(context=store, key=stored[label]["key"],
                                               check=True)
                stored[label]["entry"] = entry
                if entry is None:
                    raise ValueError(f"The reference store holds no {label} reference for the "
                                     f"current computation ({stored[label]['key']['reason']}); "
                                     "run test_w0wa_accuracy.py --run first")
                print(f"{probe} {rows} reference ({label}): {entry['file']}, row check "
                      f"{'pending' if entry['check_pending'] else 'not needed'}", flush=True)
            # the likelihood keys of the setting that differ from the MCMC setting
            base = baseline["likelihood"]
            changed = {}
            for key, value in setting["likelihood"].items():
                if base.get(key) != value:
                    changed[key] = value
            print(f"{probe} combined postprocessing setting, likelihood keys that differ from MCMC: {changed}; "
                  f"CAMB AccuracyBoost {setting['camb']['AccuracyBoost']}, "
                  f"lAccuracyBoost {setting['camb']['lAccuracyBoost']}, k_per_logint "
                  f"{setting['camb']['k_per_logint']}, kmax {setting['camb']['kmax']}", flush=True)
    except Exception as error:
        problem = f"Postprocessing inputs for {probe}: {error}"
    if mpi_comm is not None:
        problem = mpi_comm.bcast(problem, root=0)
    if problem is not None:
        raise ValueError(problem)
    # A record explicitly published in the repository holds the time ratios
    # used in the guide, so it requires the published thread count.
    from shared_test_units.common import TIMING_OMP_THREADS
    if (output_root.resolve() == accuracy.PUBLISHED.resolve()
            and os.environ.get("OMP_NUM_THREADS") != TIMING_OMP_THREADS):
        raise ValueError(
            f"The committed record holds published time ratios, and this run uses "
            f"{os.environ.get('OMP_NUM_THREADS', 'unset')} OpenMP threads. Published times use "
            "the timing count: five threads, or every usable core of a machine "
            f"with fewer than five ({TIMING_OMP_THREADS} here). Rerun with "
            f"OMP_NUM_THREADS={TIMING_OMP_THREADS}, or give --output another folder.")
    if dry_run:
        return

    # Step 3: the combined postprocessing setting at both banks and the MCMC setting at the
    # broad bank; each evaluate() call builds a fresh model.
    work = work_root.resolve() / probe
    work.mkdir(parents=True, exist_ok=True)
    # with --reuse-rows-from: the kept rows of the existing record, and the
    # broad rows to evaluate (indices into the bank)
    evaluated = {"broad": list(range(len(points["broad"]))),
                 "focused": list(range(len(points["focused"])))}
    kept = {}
    if old_table is not None:
        from shared_test_units.reference_store import read_point_table
        old_points = read_point_table(old_table)
        previous = output_root / probe / "table1_postprocessing.txt"
        if records_root != output_root and not previous.is_file():
            folder = accuracy.records_for(probe, previous.name)
            previous = folder / probe / previous.name
        old_rows = old_record_rows(
            previous, accuracy.canonical(setting), accuracy.canonical(finer),
            accuracy.canonical(points["focused"]), accuracy.canonical(old_points),
            baseline_sha=baseline_sha,
        )
        evaluated["focused"] = []
        for index in range(len(points["focused"])):
            kept[("focused", index)] = old_rows[("focused", index)]
        evaluated["broad"] = []
        for index, point in enumerate(points["broad"]):
            if point in old_points:
                kept[("broad", index)] = old_rows[("broad", old_points.index(point))]
            else:
                evaluated["broad"].append(index)
        if root:
            print(f"{probe}: {len(kept)} rows kept from the record; broad rows evaluated: "
                  f"{evaluated['broad']}", flush=True)
    measured, mcmc = measure_table(
        accuracy=accuracy,
        probe=probe,
        points=points,
        evaluated=evaluated,
        setting=setting,
        baseline=baseline,
        work=work,
        mpi_comm=mpi_comm,
    )
    if not root:
        return

    # Step 4: delta chi2 against the stored finer reference. A pending
    # entry first passes the row check: the finer setting computed again
    # at one stored row (a fresh model), compared with the stored row.
    # reference_result then checks the stored precision digest, mask and
    # row count against the measured setting before lending them.
    distance = {}
    for rows, label in labels.items():
        if not evaluated[rows]:
            continue
        entry = stored[label]["entry"]

        # finer_row reads rows and label of this loop pass; check_stored_row
        # calls it within the pass, so the values cannot change meanwhile
        def finer_row(row):
            """Return the finer data vector at one stored row (n_data,).

            Arguments:
              row = index of the row in points[rows].
            """
            result = accuracy.evaluate(probe, finer, [points[rows][row]],
                                       work / f"table1_check_{label}.npz")
            return result["vectors"][0]

        passed = reference_store.check_stored_row(
            context=store, key=stored[label]["key"], entry=entry,
            precision=measured[rows]["precision"], evaluate_row=finer_row)
        print(f"{probe} {label}: {stored[label]['key']['reason']}", flush=True)
        if not passed:
            raise ValueError(f"The stored {label} reference failed its row check; "
                             "run test_w0wa_accuracy.py --run to compute it again")
        # the reference rows of the evaluated points; the anchor of the
        # stored entry's checks has one row per point of the bank
        anchor = measured[rows]
        if "broad" == rows:
            anchor = mcmc
        # positional arguments of reference_result: the stored entry;
        # measured = None (the reference is read from the store, not
        # computed here); the anchor, whose precision and mask it takes; the
        # store; root = True (only rank 0 reaches this line)
        reference = accuracy.reference_result(stored[label], None, anchor, store, True)
        reference = dict(reference)
        reference["vectors"] = reference["vectors"][evaluated[rows]]
        distance[rows] = accuracy.distances(measured[rows], reference)

    # the rows of every bank, in bank order: (delta chi2, CosmoLike s, CAMB s)
    table = {}
    for rows in ("broad", "focused"):
        table[rows] = []
        for index in range(len(points[rows])):
            if index in evaluated[rows]:
                position = evaluated[rows].index(index)
                cost = measured[rows]["costs"][position]
                table[rows].append((float(distance[rows][position]), float(cost[0]),
                                    float(cost[1])))
            else:
                table[rows].append(kept[(rows, index)])
        distance[rows] = np.array([row[0] for row in table[rows]])

    # Step 5: time ratios over the broad rows (report only), defined as in
    # Table 1: CosmoLike = ratio of the mean times, CAMB = median of the
    # per-row ratios. Column 0 of costs is CosmoLike, column 1 CAMB.
    post_costs = np.array([row[1:] for row in table["broad"]])
    mcmc_costs = mcmc["costs"]
    cosmolike_ratio = float(np.mean(post_costs[:, 0]) / np.mean(mcmc_costs[:, 0]))
    camb_ratio = float(np.median(post_costs[:, 1] / mcmc_costs[:, 1]))
    total_ratio = float(np.median(post_costs.sum(axis=1) / mcmc_costs.sum(axis=1)))

    # Step 6: the record (paths relative to Cocoa/).
    script = str(Path(producer).resolve().relative_to(accuracy.COCOA))
    folder = accuracy.REFERENCE / probe
    lines = [
        f"# {project} w0wa {probe}: the combined postprocessing setting scored as one "
        f"setting against the finer reference of the w0wa scan",
        f"# producer: {script}",
        *row_explanation(row_label),
        f"# setting, likelihood keys that differ from the MCMC setting: "
        f"{json.dumps(changed, sort_keys=True)}",
        f"# setting, CAMB: AccuracyBoost {setting['camb']['AccuracyBoost']}, "
        f"lAccuracyBoost {setting['camb']['lAccuracyBoost']}, "
        f"k_per_logint {setting['camb']['k_per_logint']}, kmax {setting['camb']['kmax']}",
        f"# setting sha256 (canonical JSON): {accuracy.canonical(setting)}",
        f"# finer reference setting sha256 (canonical JSON): {accuracy.canonical(finer)}",
        f"# timing ΛCDM MCMC setting sha256 (canonical JSON): {baseline_sha}",
        f"# broad points: prior_25.txt sha256 {accuracy.digest(folder / 'prior_25.txt')}, "
        f"rows sha256 {accuracy.canonical(points['broad'])}",
        f"# focused points: focused_25_joint.txt sha256 "
        f"{accuracy.digest(folder / 'focused_25_joint.txt')}, "
        f"rows sha256 {accuracy.canonical(points['focused'])}",
    ]
    for line in reference_store.usage_lines(store):
        lines.append("# " + line)
    lines.append(f"# limit: delta chi2 < {accuracy.LIMIT:g} at every point")
    for rows in ("broad", "focused"):
        largest, median, failures = summary(accuracy, distance[rows])
        lines.append(f"# {rows}: largest delta chi2 {largest:.6g}, median {median:.6g}, "
                     f"points >= {accuracy.LIMIT:g}: {failures} of {len(distance[rows])}")
    lines.append(f"# time over the MCMC setting at the broad points (report only, "
                 f"{threads} OpenMP threads): CosmoLike "
                 f"{cosmolike_ratio:.3g} (ratio of the means), CAMB {camb_ratio:.3g} "
                 f"(median of the per-point ratios), CosmoLike + CAMB {total_ratio:.3g} "
                 f"(median of the per-point ratios)")
    from shared_test_units.common import TIMING_OMP_THREADS
    if str(threads) != TIMING_OMP_THREADS:
        lines.append(f"# not the timing count {TIMING_OMP_THREADS}: these ratios are "
                     "not publication timings")
    lines.append("# bank row delta_chi2 cosmolike_s camb_s")
    if old_table is not None:
        lines.insert(-1, f"# rows kept from the previous record (same setting, finer "
                         f"reference and focused points): every focused row and the broad "
                         f"rows not in {sorted(evaluated['broad'])}; their times come from "
                         f"that run")
    for rows in ("broad", "focused"):
        for index in range(len(table[rows])):
            delta, cosmolike, camb = table[rows][index]
            lines.append(f"{rows} {index} {delta:.17g} {cosmolike:.6g} {camb:.6g}")
    output = output_root / probe / "table1_postprocessing.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n")
    for line in lines:
        if line.startswith("#"):
            print(line, flush=True)
    print(f"wrote {output}", flush=True)


def main(
    accuracy,  # survey accuracy driver
    score,  # project scoring function
):
    """Parse the project command and call its bound scorer.

    Arguments:
      accuracy = project accuracy driver, including the probe roster.
      score = project scorer with its own input and provenance checks.
    """
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", choices=tuple(accuracy.PROBES), required=True)
    parser.add_argument("--output", type=Path,
                        help="Read and write in this run folder. By default write "
                             "to chains/score_w0wa_table1_post.")
    parser.add_argument("--work", type=Path, default=accuracy.WORK,
                        help="Evaluation files under the run or chains/w0wa_accuracy")
    parser.add_argument("--dry-run", action="store_true",
                        help="Build the setting and look up the references only")
    parser.add_argument("--reuse-rows-from", type=Path, default=None,
                        help="previous broad bank (prior_25.txt): keep the rows of the "
                             "existing record whose point is unchanged")
    parser.add_argument("--mpi", action="store_true",
                        help="Share postprocessing points across MPI ranks")
    arguments = parser.parse_args()
    comm = None
    # Without --mpi, a run under mpirun stops: the launchers of Open MPI,
    # MPICH, PMIx and MVAPICH set one of the variables below, and any() is
    # True when one of them counts more than one process.
    if arguments.mpi:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
    elif any(1 < int(os.environ.get(key, "1")) for key in (
            "OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "MV2_COMM_WORLD_SIZE")):
        parser.error("Use --mpi when launching the Table 1 check on multiple ranks")
    records = arguments.output
    output = arguments.output
    if output is None:
        records = accuracy.records_for(
            arguments.probe, "cosmolike_postprocessing.json",
        )
        output = accuracy.PROJECT / "chains" / "score_w0wa_table1_post"
        if os.environ.get("COCOA_TEST_RUN"):
            output = accuracy.OUTPUT
    score(
        probe=arguments.probe,
        output_root=output,
        records_root=records,
        work_root=arguments.work,
        dry_run=arguments.dry_run,
        old_table=arguments.reuse_rows_from,
        mpi_comm=comm,
    )
