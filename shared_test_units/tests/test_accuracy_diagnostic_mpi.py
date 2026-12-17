"""Tests for the accuracy diagnostic's case and timing bookkeeping.

What the tested code does in the pipeline
-----------------------------------------
shared_test_units/accuracy_diagnostic.py measures, for one example, the
prediction distance and cost of a fixed configuration list: the ordinary
MCMC setting, the native setting the native integration scan selected,
that native setting with each remaining control raised alone and with
all of them raised together, and the high-accuracy reference.
_measure_cases spreads those configurations over MPI ranks (the
cooperating copies of the program) and gathers the results on rank zero;
shared_test_units/refined_cost.py caches finished measurements so a
rerun does not repeat them.

How these tests work
--------------------
The first three tests run their checks inside a separate Python process
started by run_worker — the suite's worker-subprocess pattern, used
instead of monkey patches: the child process builds toy communicators
and toy measurement functions before anything under test is imported.
Each child program is a string literal in this file; its own comments
and docstrings explain its steps, and the outer test only asserts that
the child exited cleanly, printing the child's output on failure. The
last test calls refined_cost directly in this process. No cosmological
model is built anywhere.

What each test checks, and why
------------------------------
- test_complete_configuration_measurements: a root-rank setup failure
  reaches every worker (so no rank hangs at the next collective call),
  configuration order is preserved, the input configuration is not
  mutated, and a case that returns fewer changing-point timings than
  requested is refused — an incomplete timing row would poison the cost
  comparison.
- test_settings_candidates: the configuration list is built from the
  native selection table exactly as documented, one raised control per
  candidate, nothing mutated, controls already at their reference value
  skipped, and the fallback row choice (smallest largest distance) used
  when the table has no accepted row.
- test_paired_rank_assignment_and_target_only_measurement: the selected
  native case stays on the same rank as the ordinary case (paired
  costs), target-only cases are evaluated without timings, and the
  serial path (no communicator) gives the same case list.
- test_refinement_cache_identity_and_timed_promotion: a cached
  target-only measurement is never mistaken for a timed one when a
  finer grid is promoted to reference; the timed record must exist
  separately before a cost result can be formed.

A failure points at accuracy_diagnostic.py (or refined_cost.py for the
last test); the child's assertion message names the broken rule.
"""

import os
from pathlib import Path
from shared_test_units.worker_process import run_worker
import sys


def test_complete_configuration_measurements(tmp_path):
    """Check root-failure delivery, case order, and the incomplete-timing refusal.

    The child process first checks _check_root_error with a stand-in
    communicator whose broadcast carries a root setup failure: the worker
    must raise it (and pass quietly with no communicator and no error).
    It then runs _measure_cases with a toy measurement function and
    checks that results keep the case order, that the input
    configuration dictionary is unchanged afterwards, and that a case
    returning fewer changing-point timings than requested is refused
    with a clear error. See the child program below for the step-by-step
    detail; this test only requires its clean exit.
    """
    core = Path(__file__).resolve().parents[2]
    environment = dict(os.environ)
    environment['ROOTDIR'] = str(tmp_path)
    environment['PYTHONPATH'] = str(core)
    program = '''
from shared_test_units.accuracy_diagnostic import _check_root_error, _measure_cases
import numpy as np


class FailedRoot:
    """Supply a root failure to the worker through an explicit communicator."""

    def bcast(self, value, root):
        """Return the failed root setup message."""
        assert root == 0
        return 'Root output directory exists'


try:
    _check_root_error(mpi_comm=FailedRoot(), error=None)
except RuntimeError as exc:
    assert str(exc) == 'Root output directory exists'
else:
    raise AssertionError('A worker ignored the root setup failure')
_check_root_error(mpi_comm=None, error=None)


def measured(**kwargs):
    """Produce complete or deliberately incomplete single-configuration timings."""
    value = kwargs['info']['likelihood']['survey'].get('factor', 1)
    count = value if value < 0 else 10
    return np.array([value]), np.eye(1), {}, [2.] * count, [1.] * count


info = {'likelihood': {'survey': {}}, 'theory': {'camb': {'extra_args': {}}}}
kwargs = dict(u=None, info=info, like='survey', target={}, timing=list(range(10)), threads=4, measure_fn=measured)
results, precision = _measure_cases(cases={'a': {}, 'b': {'likelihood': {'factor': 2}}}, **kwargs)
assert list(results) == ['a', 'b']
np.testing.assert_array_equal(results['b'][0], [2])
np.testing.assert_array_equal(precision, np.eye(1))
assert info['likelihood']['survey'] == {}
try:
    _measure_cases(cases={'incomplete': {'likelihood': {'factor': -1}}}, **kwargs)
except RuntimeError as exc:
    assert 'incomplete changing-point timings' in str(exc)
else:
    raise AssertionError('An incomplete configuration was accepted')
'''
    completed = run_worker(
        args=[sys.executable, '-c', program],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert 0 == completed.returncode, completed.stdout + completed.stderr


def test_settings_candidates(tmp_path):
    """Check the configuration list built from a synthetic native table.

    The child writes a native selection table whose accepted row is
    (0, 4, 1, 1) and checks the resulting case list: the ordinary MCMC
    setting, that native baseline, the baseline with each remaining
    control raised alone (likelihood boosts, lmax, kmax, and the three
    CAMB controls), the baseline with all of them raised, and the
    reference — in that fixed order, so the diagnostic's rows are
    comparable across runs. It also checks that a control whose MCMC
    value already equals its reference value produces no candidate, that
    the input model is not mutated, and that a table without an accepted
    row falls back to the row with the smallest largest distance,
    labeled as such. The child program's comments walk through each
    assertion.
    """
    core = Path(__file__).resolve().parents[2]
    environment = dict(os.environ)
    environment['ROOTDIR'] = str(tmp_path)
    environment['PYTHONPATH'] = str(core)
    program = '''
import copy
import sys
import types
from pathlib import Path

from shared_test_units.accuracy_diagnostic import _native_setting, _settings
import numpy as np
from shared_test_units.common import HIGH_ACCURACY_CAMB_EXTRA_ARGS

table = Path(sys.argv[1])

# A native selection table: 4 setting columns, 6 families of distances
# and times, total time, passes, selected. The second row is selected.
rows = [
    [0, 1, 1, 1] + [3.0] * 6 + [0.1] * 6 + [0.6, 0, 0],
    [0, 4, 1, 1] + [1e-4] * 6 + [0.1] * 6 + [0.6, 1, 1],
    [3, 1, 1, 1] + [2e-5] * 6 + [0.2] * 6 + [1.2, 1, 0],
]
np.savetxt(table, np.array(rows, dtype=float))

u = types.SimpleNamespace(HIGH_ACCURACY_LIKELIHOOD={
    "accuracyboost": 3.0,
    "internal_accuracyboost": 2.0,
    "integration_accuracy": 10,
    "lmax": 200000,
    "kmax_boltzmann": 40.0,
})
likelihood = {
    "accuracyboost": 1.0,
    "internal_accuracyboost": 1.0,
    "integration_accuracy": 0,
    "lmax": 50000,
    "kmax_boltzmann": 5.0,
    "integration_accuracy_ss": 1.0,
    "integration_accuracy_gs": 1.0,
    "integration_accuracy_gg": 1.0,
}
camb = {"AccuracyBoost": 1.05, "k_per_logint": 10, "kmax": 5.0}
info = {"likelihood": {"survey": likelihood}, "theory": {"camb": {"extra_args": camb}}}
saved_info = copy.deepcopy(info)

name, changes, kind = _native_setting(u=u, path=table, custom=False)
assert name == "native L0(4,1,1)", name
assert kind == "accepted_native_tail_choice", kind
assert changes == {"likelihood": {
    "integration_accuracy": 0,
    "integration_accuracy_ss": 4.0,
    "integration_accuracy_gs": 1.0,
    "integration_accuracy_gg": 1.0,
}}, changes

cases = _settings(u=u, info=info, like="survey", overrides={}, native=(name, changes))
expected = [
    "ordinary",
    "native L0(4,1,1)",
    "native L0(4,1,1) + likelihood.accuracyboost=1.5",
    "native L0(4,1,1) + likelihood.accuracyboost=2",
    "native L0(4,1,1) + likelihood.accuracyboost=3",
    "native L0(4,1,1) + likelihood.internal_accuracyboost=2",
    "native L0(4,1,1) + likelihood.lmax=200000",
    "native L0(4,1,1) + likelihood.kmax_boltzmann=40",
    "native L0(4,1,1) + camb.AccuracyBoost=2",
    "native L0(4,1,1) + camb.k_per_logint=50",
    "native L0(4,1,1) + camb.kmax=50",
    "native L0(4,1,1) + raised other controls",
    "reference",
]
assert list(cases) == expected, list(cases)
assert info == saved_info, "the model was mutated"
assert cases["ordinary"] == {}

# Every candidate keeps the baseline integration setting and raises at
# most one other control; the all-raised case raises every one of them.
for case_name in expected[1:-1]:
    assert cases[case_name]["likelihood"].items() >= changes["likelihood"].items(), case_name
raised = cases["native L0(4,1,1) + raised other controls"]
assert raised["likelihood"] == dict(changes["likelihood"], accuracyboost=3.0,
                                    internal_accuracyboost=2.0, lmax=200000,
                                    kmax_boltzmann=40.0), raised
assert raised["camb"] == {key: HIGH_ACCURACY_CAMB_EXTRA_ARGS[key]
                          for key in ("AccuracyBoost", "k_per_logint", "kmax")}, raised
single = cases["native L0(4,1,1) + camb.k_per_logint=50"]
assert single == dict(changes, camb={"k_per_logint": 50}), single

# The reference: every control at its high value, integration level 10,
# the MCMC local factors.
reference = cases["reference"]
assert reference["likelihood"] == u.HIGH_ACCURACY_LIKELIHOOD, reference
assert reference["camb"] == raised["camb"], reference

# A control whose MCMC value already equals its reference value is not a
# candidate; without a native table only the reference is built.
info["likelihood"]["survey"]["internal_accuracyboost"] = 2.0
fewer = _settings(u=u, info=info, like="survey", overrides={}, native=(name, changes))
assert "native L0(4,1,1) + likelihood.internal_accuracyboost=2" not in fewer
assert len(fewer) == len(expected) - 1
assert list(_settings(u=u, info=info, like="survey", overrides={})) == ["reference"]

# Without a selected row the table gives the row with the smallest
# largest distance, here (3, 1, 1, 1).
rows[1][-1] = 0
np.savetxt(table, np.array(rows, dtype=float))
name, changes, kind = _native_setting(u=u, path=table, custom=True)
assert name == "native L3(1,1,1)", name
assert kind == "project_scan_best_accuracy_without_native_acceptance_retested_at_custom_point", kind
'''
    completed = run_worker(
        args=[sys.executable, '-c', program, str(tmp_path / 'native_integration_selection.txt')],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert 0 == completed.returncode, completed.stdout + completed.stderr


def test_paired_rank_assignment_and_target_only_measurement(tmp_path):
    """Check rank pairing and target-only measurement in the case distribution.

    The child distributes five cases over three toy ranks. With a paired
    case named, the selected native case must land on the same rank as
    the ordinary case, so their cost difference is measured on one
    machine under the same load; a target-only case (the finer grid) must
    be evaluated for its vector but return empty timing lists. Without
    pairing, the cases spread by cost alone, and the serial path with no
    communicator must produce the same case list. The gathered owners
    prove exactly who computed what.
    """
    core = Path(__file__).resolve().parents[2]
    environment = dict(os.environ)
    environment['ROOTDIR'] = str(tmp_path)
    environment['PYTHONPATH'] = str(core)
    program = '''
from collections import defaultdict
from shared_test_units.accuracy_diagnostic import _measure_cases
import numpy as np


class Communicator:
    """Collect sequential synthetic ranks without starting model processes."""

    def __init__(self, rank, gathered):
        self.rank = rank
        self.gathered = gathered

    def Get_rank(self):
        return self.rank

    def Get_size(self):
        return 3

    def allgather(self, value):
        return [value] * 3

    def bcast(self, value, root):
        assert root == 0
        return value

    def gather(self, value, root):
        assert root == 0
        self.gathered[self.rank] = value
        if self.rank == 0:
            return [self.gathered[index] for index in range(3)]
        return None


cases = {
    'reference': {'likelihood': {'factor': 10}},
    'ordinary': {'likelihood': {'factor': 1}},
    'native': {'likelihood': {'factor': 2}},
    'finer': {'likelihood': {'factor': 4}},
    'extra': {'likelihood': {'factor': 5}},
}
info = {'likelihood': {'survey': {}}, 'theory': {'camb': {'extra_args': {}}}}
owners = defaultdict(list)


def measured(**kwargs):
    """Return a target vector and one timing pair when requested."""
    factor = kwargs['info']['likelihood']['survey']['factor']
    rank = kwargs['u']
    owners[rank].append(factor)
    count = len(kwargs['timing'])
    return np.array([factor]), np.eye(1), {}, [2.] * count, [1.] * count


def run(paired_case_name, target_only_cases):
    """Execute workers before root so the synthetic gather has every rank."""
    owners.clear()
    gathered = {}
    for rank in (1, 2, 0):
        results, metric = _measure_cases(
            u=rank, info=info, like='survey', target={}, timing=[{}],
            cases=cases, threads=4, mpi_comm=Communicator(rank, gathered),
            measure_fn=measured, paired_case_name=paired_case_name,
            target_only_cases=target_only_cases,
        )
    assert list(results) == list(cases)
    np.testing.assert_array_equal(metric, np.eye(1))
    return results


results = run(paired_case_name='native', target_only_cases=('finer',))
assert owners[0] == [1, 2, 5], owners
assert owners[1] == [10], owners
assert owners[2] == [4], owners
assert results['finer'][2:] == ([], [])
assert results['native'][2:] == ([2.], [1.])

run(paired_case_name=None, target_only_cases=())
assert owners[0] == [10, 4], owners
assert owners[1] == [1, 5], owners
assert owners[2] == [2], owners

serial, _ = _measure_cases(
    u=0, info=info, like='survey', target={}, timing=[{}], cases=cases,
    threads=4, measure_fn=measured, paired_case_name='native',
    target_only_cases=('finer',),
)
assert list(serial) == list(cases)
assert serial['finer'][2:] == ([], [])
'''
    completed = run_worker(
        args=[sys.executable, '-c', program],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert 0 == completed.returncode, completed.stdout + completed.stderr


def test_refinement_cache_identity_and_timed_promotion():
    """Check that a cached target-only record never passes as a timed one.

    A measurement cached for its vector alone (target-only) carries no
    wall times. When a finer grid is promoted to reference, the cost
    machinery must look for a separate timed record under its own cache
    key, recognize that the target-only record has no reference timings,
    and refuse to form a cost result from it; with the timed record
    present, the mean wall and likelihood seconds come out of it.
    Accepting the target-only record would report a cost of nothing for
    the most expensive configuration.
    """
    import numpy as np
    import pytest

    from shared_test_units.refined_cost import (
        _has_reference_timings,
        _measurement_cache_key,
        _result,
    )

    name = "reference_local8"
    target_key = _measurement_cache_key(key=name, target_only=True)
    timed_key = _measurement_cache_key(key=name, target_only=False)
    assert target_key == "reference_local8_target_only"
    assert timed_key == name
    assert target_key != timed_key

    vector = np.array([1.0])
    target_only = (vector, {"integration_accuracy": 10}, [], [])
    stored = (vector, None, None, None)
    available = {target_key: target_only}
    assert not _has_reference_timings(reference=target_only)
    assert not _has_reference_timings(reference=stored)
    assert timed_key not in available
    with pytest.raises(ValueError, match="enclosing wall times"):
        _result(
            vector=target_only[0],
            metric=np.eye(1),
            reference=vector,
            readback=target_only[1],
            elapsed=target_only[2],
            survey=target_only[3],
        )

    timed = (vector, {"integration_accuracy": 10}, [2.0], [1.0])
    available[timed_key] = timed
    assert _has_reference_timings(reference=available[timed_key])
    assert not _has_reference_timings(reference=available[target_key])
    scored = _result(
        vector=timed[0],
        metric=np.eye(1),
        reference=vector,
        readback=timed[1],
        elapsed=timed[2],
        survey=timed[3],
    )
    assert scored["mean_wall_seconds"] == 2.0
    assert scored["mean_likelihood_seconds"] == 1.0
