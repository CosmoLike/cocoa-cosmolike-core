"""Distribute independent data-vector rows among MPI evaluation workers.

An evaluation job computes one numerical setting at an ordered point bank.
Large jobs can use several ranks. Each part starts from the original
warm-up point. The returned arrays preserve row order and timing pairs.
"""

from math import ceil
from pathlib import Path

import numpy as np


def _plan_row_jobs(
    counts,  # number of points per setting
    costs,  # fixed relative work per point
    size,  # MPI rank count
):
    """Return the owners of each setting's strided groups in original row order."""
    if 1 > size or len(counts) != len(costs) or not counts:
        raise ValueError("Supply one cost per nonempty job and at least one rank.")
    work = []
    for count, cost in zip(counts, costs, strict=True):
        if 0 >= count or not np.isfinite(cost) or 0 >= cost:
            raise ValueError("Each row job needs a positive row count and a finite positive cost.")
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
                   and readback arrays.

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
