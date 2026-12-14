"""Schedule the focused and broad w0wa comparisons on one MPI team.

A setting costs a model warm-up on each rank that receives it, plus one
evaluation per assigned point. Use the fixed costs supplied by the survey.
No timing file enters this calculation.
"""

import math
from statistics import median

from . import reference_store
from .row_evaluations import evaluate_row_jobs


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
    if comm is not None:
        problem, references = comm.bcast((problem, references), root=0)
    if problem is not None:
        raise RuntimeError(f"Cannot resolve reference inputs for {step}. {problem}")
    return references


def previous_matches(
    reference,  # a tentative earlier reference
    anchor,  # fresh baseline predictions, precision and mask
):
    """Turn a mismatched earlier reference into a miss before using any row."""
    if not reference.get("previous"):
        return True
    try:
        reference_store.check_entry(
            entry=reference["entry"],
            precision=anchor["precision"],
            mask=anchor["mask"],
            count=len(anchor["vectors"]),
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
        if (native["integration_accuracy"] not in (0, 1)
                or native.get("use_baryon_pca", False)):
            groups.append([index])
            signatures.append(None)
            continue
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
        vector = np.array(read(), dtype="float64", copy=True)
        if target is None:
            np.testing.assert_array_equal(vector, baseline)
            continue
        if not np.isfinite(vector).all() or not np.isfinite(loglike):
            raise ValueError(f"Nonfinite integration trial {target}.")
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
