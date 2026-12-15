"""Schedule the fiducial checks and log the work done by each MPI rank.

Under mpirun, every rank runs its own pytest process over the same
collected tests. distribute_classes gives each test one owner rank and
deselects the rest, so the ranks share the fiducial checks without
evaluating any model twice.

Tests move in groups. All methods of one test class share the model
their class setup builds once (pytest calls that shared setup a
fixture; the printed group label "MPI fixture rank" keeps pytest's
word). A method whose factory sets mpi_independent_cost carries its
own work and is assigned alone. _FIXTURE_COST gives each known class a
fixed relative weight; the heaviest groups are placed first on the
least loaded rank. The weights never depend on the run's timings, so
every rank computes the same assignment and a consistency check can
compare the plans across ranks.

RankTimes prints per-test and per-group elapsed seconds at the end of
each rank's run; terminal_output.py recognizes those labeled lines
when it summarizes the step.
"""

from collections import Counter


# Relative work per test. A class's shared setup can build a full
# model, evaluate a stencil or run several whole predictions. Cheap
# input checks count as one. These weights never depend on the run's
# timings.
_FIXTURE_COST = {
    "TestNonLimberTolerance": 5,
    "TestNonLimberEndpoint": 4,
    "TestNonLimberGG": 12,
    "TestNonLimberGGL": 12,
    "TestNonLimberLowrankGG": 12,
    "TestCacheConsistency": 12,
    "TestEmul2Advisory": 10,
    "TestEE2Modifications": 8,
    "TestHalofitVsEE2": 12,
    "TestWggScaleCut": 6,
    "TestFastptTatt": 6,
    "TestPhotozConventions": 8,
}


def class_owners(
    parents,  # shared-setup group or independent job for each selected pytest item
    size,  # MPI rank count
    weights=None,  # fixed cost per item, in collection order
):
    """Assign heavy groups first and return one owner per test in input order."""
    if weights is None:
        weights = [1] * len(parents)
    costs = Counter()
    for group, weight in zip(parents, weights, strict=True):
        costs[group] += weight

    load = [0] * size
    owners = {}
    for group, cost in costs.most_common():
        rank = min(range(size), key=load.__getitem__)
        owners[group] = rank
        load[rank] += cost

    return [owners[group] for group in parents]


def _job(item):
    """Split only methods whose factory explicitly gives them independent work."""
    cost = getattr(item.obj, "mpi_independent_cost", None)
    if cost is None:
        cost = getattr(item.cls, "mpi_independent_cost", None)
    if cost is not None:
        return item.nodeid, cost

    # Keep module functions and all methods using a shared model or
    # output file together, including their setup and restoration.
    group = item.parent.nodeid
    return group, _FIXTURE_COST.get(item.parent.name, 1)


class RankTimes:
    """Collect elapsed seconds for this rank while pytest runs its own tests."""

    def __init__(self, rank):
        """Start a fresh report for one pytest invocation."""
        self.rank = rank
        self.times = {}
        self.parents = {}

    def pytest_collection_finish(self, session):
        """Record each test's group before a setup can fail or skip a test."""
        for item in session.items:
            self.parents[item.nodeid] = item.parent

    def pytest_runtest_logreport(self, report):
        """Include setup and teardown in the work, even when a setup fails."""
        phases = self.times.setdefault(report.nodeid, Counter())
        phases[report.when] += report.duration

    def pytest_terminal_summary(self, terminalreporter):
        """Write the local totals before MPI finalization, with no barrier."""
        if not self.times:
            return
        groups = Counter()
        for nodeid, phases in self.times.items():
            groups[self.parents[nodeid]] += sum(phases.values())
            terminalreporter.write_line(
                f"MPI test rank {self.rank}  {nodeid}  "
                f"setup {phases['setup']:.3f} s  call {phases['call']:.3f} s  "
                f"teardown {phases['teardown']:.3f} s"
            )
        for parent, seconds in groups.items():
            terminalreporter.write_line(
                f"MPI fixture rank {self.rank}  {parent.nodeid}  {seconds:.3f} s"
            )
            sweep = getattr(parent.obj, "mpi_sweep_work", None)
            if sweep is not None:
                points, work = sweep
                terminalreporter.write_line(
                    f"MPI FAST-PT rank {self.rank}  {points} comparisons  "
                    f"{work:.3f} s before gather"
                )
        terminalreporter.write_line(
            f"MPI pytest rank {self.rank}  {len(self.times)} tests  "
            f"{sum(groups.values()):.3f} s"
        )


def distribute_classes(
    config,  # pytest configuration
    items,  # selected pytest items, modified in place
    comm,  # MPI communicator
):
    """Assign whole shared-setup groups and isolated jobs after pytest applies the selection."""
    import pytest

    groups = []
    weights = []
    for item in items:
        group, weight = _job(item)
        groups.append(group)
        weights.append(weight)

    owners = class_owners(
        parents=groups,
        size=comm.Get_size(),
        weights=weights,
    )
    # An inconsistent selection or assignment could omit a test or
    # let two ranks write the same record.
    plan = [(item.nodeid, rank) for item, rank in zip(items, owners, strict=True)]
    if any(other != plan for other in comm.allgather(plan)):
        raise pytest.UsageError("MPI ranks collected or assigned different fiducial tests.")

    rank = comm.Get_rank()
    if 0 == rank:
        counts = [owners.count(worker) for worker in range(comm.Get_size())]
        print(f"Fiducial tests per rank: {counts}", flush=True)

    local = []
    others = []
    for item, owner in zip(items, owners, strict=True):
        if rank == owner:
            local.append(item)
        else:
            others.append(item)
    if items and not local:
        # Pytest treats an empty collection as a failure. This rank has
        # no work only because other ranks own every selected group.
        pytest.exit("No additional fiducial classes for this rank", returncode=0)
    config.hook.pytest_deselected(items=others)
    items[:] = local
    config.pluginmanager.register(RankTimes(rank=rank))
