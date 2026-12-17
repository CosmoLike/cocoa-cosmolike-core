"""Spread independent jobs over MPI ranks, and group bins into batches.

Two pieces of the MPI derivative drivers that do not depend on a project:
  - pair_coloring and bins_of_color: a greedy coloring of the tomographic
    bins, so that two bins that share a cross spectrum never sit in the same
    batch (one batch of bins is stepped together in one evaluation);
  - task_owners, run_owned_jobs and peak_rss_mb: a fixed assignment of jobs
    to ranks, the loop that runs a rank's jobs, and the peak memory report.

Words used here:
  - MPI runs several copies of one Python program at once (mpirun -n 4
    python script.py). Each copy is a rank, numbered 0, 1, ..., N - 1; the
    communicator (mpi4py's MPI.COMM_WORLD) is the object that tells a copy
    its rank and the number N of ranks, and that moves data between them.
  - A job is one independent piece of work, e.g. one data-vector
    evaluation at one stencil point; its result does not depend on the
    other jobs, so the jobs can run on any rank in any order.
  - Why batches of bins. A derivative with respect to a per-bin parameter
    (the linear bias b_i of lens bin i, for example) steps that parameter
    and evaluates the data vector again. Stepping the parameters of several
    bins in one evaluation saves evaluations, but only if every spectrum
    depends on at most one stepped bin: then the change of each spectrum
    belongs to one bin alone. A cross spectrum of bins i and j depends on
    both, so i and j must go to different batches. Giving every bin a
    "color" such that the two bins of a pair differ is graph coloring; the
    bins of one color form one batch.

The communicator is passed in, so importing this module does not need mpi4py.
"""
import sys
import time

import numpy as np


def pair_coloring(
    nbins,  # the number of bins to color (the lens bins, for example)
    pairs,  # the cross pairs, 0-based (i, j)
):
    """Return a color per bin: the smallest one its lower-numbered partners lack.

    The partners of a bin are the bins it forms a cross pair with. The bins
    are colored in bin order (greedy coloring): bin i takes the smallest
    color (0, 1, 2, ...) that none of its already colored partners j < i
    has. Two bins of one pair therefore never share a color. The order is
    fixed, so the coloring is reproducible. A greedy coloring need not use
    the fewest colors possible; it is used because each bin's color follows
    from the rule above and can be checked by hand.

    Example: nbins = 4 and pairs = [(0, 1), (1, 2), (0, 2), (2, 3)].
      bin 0: no colored partner        -> color 0
      bin 1: partner 0 has 0           -> color 1
      bin 2: partners 0, 1 have 0, 1   -> color 2
      bin 3: partner 2 has 2           -> color 0
    The result is [0, 1, 2, 0]: three batches, {0, 3}, {1} and {2}.

    Arguments:
      nbins = the number of bins to color (the lens bins, for example).
      pairs = the cross pairs, 0-based (i, j).

    Returns:
      list of int: the color of every bin, length nbins.
    """
    # partners[i] = the set of bins paired with bin i (both directions).
    # "for a, b in pairs" unpacks each (i, j) tuple into a = i and b = j.
    partners = []
    for _ in range(nbins):
        partners.append(set())
    for a, b in pairs:
        partners[a].add(b)
        partners[b].add(a)

    color = []
    for i in range(nbins):
        # the colors taken by the partners that are already colored
        used = set()
        for j in partners[i]:
            if j < i:
                used.add(color[j])

        # the smallest free color
        c = 0
        while c in used:
            c += 1
        color.append(c)

    return color


def bins_of_color(
    color,  # the color of every bin (pair_coloring)
    c,  # the color
):
    """Return the 0-based bins of color c, as an int array.

    Arguments:
      color = the color of every bin (pair_coloring).
      c     = the color.

    Returns:
      int array of the bins with color c, in bin order.
    """
    members = []
    for i in range(len(color)):
        if color[i] == c:
            members.append(i)
    return np.array(members, dtype=int)


def task_owners(
    n_tasks,  # the number of jobs, at least 1
    n_ranks,  # the number of MPI ranks
):
    """Return the rank of each task: k mod n_ranks, the last one on the last rank.

    Round robin (job k on rank k mod n_ranks) spreads the jobs evenly. The
    drivers put an evaluation at the fiducial point first and a second one
    last; comparing the two shows whether a parameter step left a changed
    value behind in the process. The last job is therefore moved to the
    last rank: with several ranks it then runs in another process than the
    first fiducial evaluation (rank 0), after that process has applied its
    own steps.

    Example: n_tasks = 7, n_ranks = 3 gives [0, 1, 2, 0, 1, 2, 2]: job 6
    would be on rank 0 by round robin and goes to rank 2.

    Arguments:
      n_tasks = the number of jobs, at least 1.
      n_ranks = the number of MPI ranks.

    Returns:
      list of int: the rank of every job.
    Raises:
      ValueError for a nonpositive or noninteger job or rank count.
    """
    for label, count in (("jobs", n_tasks), ("ranks", n_ranks)):
        if (isinstance(count, bool) or not isinstance(count, (int, np.integer))
                or 1 > count):
            raise ValueError(
                f"Invalid number of {label}: {count!r}. Supply a positive integer."
            )
    owners = []
    for k in range(n_tasks):
        owners.append(k % n_ranks)
    owners[n_tasks - 1] = n_ranks - 1
    return owners


def peak_rss_mb():
    """Return this process's peak memory in MB (the run reports print it).

    Returns:
      float: the peak resident set size (the largest physical memory the
      process has used) in MB.
    """
    # resource is a standard module of Unix systems (Linux, macOS);
    # getrusage(RUSAGE_SELF).ru_maxrss is the peak resident set size of this
    # process.
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    # macOS reports bytes, Linux kilobytes; MB here is 10^6 bytes
    if "darwin" == sys.platform:
        return peak/1.0e6
    return peak*1024.0/1.0e6


def run_owned_jobs(
    comm,  # the MPI communicator (MPI.COMM_WORLD)
    jobs,  # the job list
    evaluate,  # a function job -> result, run on the owning rank
):
    """Evaluate this rank's share of a job list and gather every result on rank 0.

    Job k runs on the rank task_owners gives it: k mod N (N = the number of
    ranks), the last job on the last rank. Every rank computes the same
    owner list from the same job list, so no message is needed to agree on
    who runs what. Each rank evaluates its jobs in list order; only rank 0
    prints the time of each of its own jobs (the progress lines), so the
    output does not grow with the rank count. comm.gather then sends every
    rank's {job: result} dict to rank 0, which merges them. With one rank
    (plain python or mpirun -n 1) this is the serial run in list order.

    Arguments:
      comm     = the MPI communicator (MPI.COMM_WORLD).
      jobs     = the job list; every rank must hold the same list. Jobs are
                 hashable (tuples), because they key the result dict.
      evaluate = a function job -> result, run on the owning rank.

    Returns:
      (results, timings) on rank 0: results = {job: result}; timings = one
      dict per rank, in rank order, {"jobs", "seconds", "peak_rss_mb"}.
      (None, None) on every other rank.

    Raises:
      ValueError for repeated jobs, RuntimeError for missing results.
    """
    rank = comm.Get_rank()
    owners = task_owners(n_tasks=len(jobs), n_ranks=comm.Get_size())
    # Results are keyed by the complete job. Check all ranks' assignments
    # before the first evaluation so a repeated key cannot erase a result.
    if len(set(jobs)) != len(jobs):
        raise ValueError(
            "Duplicate MPI jobs would overwrite results. "
            "Give each repeated evaluation a distinct job key."
        )
    evaluation_start = time.perf_counter()

    # mine maps each job of this rank to its result
    mine = {}
    for k in range(len(jobs)):
        if owners[k] == rank:
            job_start = time.perf_counter()
            mine[jobs[k]] = evaluate(jobs[k])
            if 0 == rank:
                print(
                    f"{k + 1}/{len(jobs)} {jobs[k]}: "
                    f"{time.perf_counter() - job_start:.1f} s",
                    flush=True,
                )

    timing = {
        "jobs": len(mine),
        "seconds": time.perf_counter() - evaluation_start,
        "peak_rss_mb": peak_rss_mb(),
    }

    # gather returns a list of every rank's value on rank 0, None elsewhere
    gathered = comm.gather(mine, root=0)
    timings = comm.gather(timing, root=0)
    if 0 != rank:
        return None, None

    results = {}
    for part in gathered:
        results.update(part)

    missing = []
    for job in jobs:
        if job not in results:
            missing.append(job)
    if missing:
        raise RuntimeError(f"no rank returned the jobs {missing}")
    return results, timings
