r"""Check how shared tests divide work and launch child processes.

How to read this module
-----------------------

Read the sections in pipeline order: accuracy diagnostic MPI assigns
numerical configurations; EE2 threads checks benchmark team sizes;
estimate memory forecasts arrays; MPI pytest assigns whole test cases;
point distribution assigns sampled rows; threads checks OpenMP settings;
worker preflight checks each rank before an expensive run; worker process
checks child launches and CPU masks; interpreter guard checks launch scripts.

An MPI rank is one process in a cooperating group. Its CPU affinity mask is
the set of processors the operating system permits it to use. OpenMP uses
threads inside that process. A worker is a child process started for one
test operation. Keeping a full rank mask for that child prevents a temporary
one-CPU phase in the parent from silently changing the worker's timing.

Pytest supplies ``tmp_path`` as a private temporary directory and ``capsys``
as a collector of printed output. ``pytest.raises(Error)`` passes only when
the enclosed call raises that error; ``match=`` also checks its message.
``@pytest.mark.parametrize`` runs the same test once per listed input.
Embedded Python strings run in fresh interpreters because environment and
CPU-mask capture must precede the imported code.

From Cocoa/ with its local Python environment active, run:
S=external_modules/code/cosmolike_core/shared_test_units
python -B "$S/worker_process.py" -m pytest -o addopts= -p no:cacheprovider \
    -q "$S/tests/test_workers_and_distribution.py" -k subprocess_semantics
"""

import ast
from collections import Counter
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import pytest

from shared_test_units.worker_process import (
    RANK_CPUS,
    _job,
    class_owners,
    rank_cpus,
    run_worker,
)
from shared_test_units.emulator_inputs_and_ee2 import (
    redraw,
    report_measurements,
    timing_capacity,
    timing_thread_counts,
)
from shared_test_units.diagnose_ee2_threads import benchmark, check_team, saved_binary
from shared_test_units.terminal_output import show_step
from shared_test_units.cost_and_memory import (
    _batch_size,
    GIB,
    dataset_dimensions,
    footprint,
    memory_budget,
    possible_lens_term,
    report,
)
from shared_test_units.suites import accuracy_suite, baryon_accuracy_suite
from shared_test_units.projection_suites import (
    _collect_focused_native_rows,
    _native_array_digest,
)
from shared_test_units.w0wa_scoring import (
    _join_row_jobs,
    _plan_row_jobs,
    evaluate_row_jobs,
)
from shared_test_units.worker_process import validate


# ---------------------------------------------------------------------------
# accuracy diagnostic mpi
# ---------------------------------------------------------------------------
# Tests for the accuracy diagnostic's case and timing bookkeeping.
#
# What the tested code does in the pipeline
# -----------------------------------------
# shared_test_units/accuracy_and_grid.py measures, for one example, the
# prediction distance and cost of a fixed configuration list: the ordinary
# MCMC setting, the native setting the native integration scan selected,
# that native setting with each remaining control raised alone and with
# all of them raised together, and the high-accuracy reference.
# _measure_cases spreads those configurations over MPI ranks (the
# cooperating copies of the program) and gathers the results on rank zero;
# shared_test_units/cost_and_memory.py caches finished measurements so a
# rerun does not repeat them.
#
# How these tests work
# --------------------
# The first three tests run their checks inside a separate Python process
# started by run_worker, the suite's worker-subprocess pattern, used
# instead of monkey patches: the child process builds toy communicators
# and toy measurement functions before anything under test is imported.
# Each child program is a string literal in this file; its own comments
# and docstrings explain its steps, and the outer test only asserts that
# the child exited cleanly, printing the child's output on failure. The
# last test calls refined_cost directly in this process. No cosmological
# model is built anywhere.
#
# What each test checks, and why
# ------------------------------
# - test_complete_configuration_measurements: a root-rank setup failure
#   reaches every worker (so no rank hangs at the next collective call),
#   configuration order is preserved, the input configuration is not
#   mutated, and a case that returns fewer changing-point timings than
#   requested is refused, an incomplete timing row would poison the cost
#   comparison.
# - test_settings_candidates: the configuration list is built from the
#   native selection table exactly as documented, one raised control per
#   candidate, nothing mutated, controls already at their reference value
#   skipped, and the fallback row choice (smallest largest distance) used
#   when the table has no accepted row.
# - test_paired_rank_assignment_and_target_only_measurement: the selected
#   native case stays on the same rank as the ordinary case (paired
#   costs), target-only cases are evaluated without timings, and the
#   serial path (no communicator) gives the same case list.
# - test_refinement_cache_identity_and_timed_promotion: a cached
#   target-only measurement is never mistaken for a timed one when a
#   finer grid is promoted to reference; the timed record must exist
#   separately before a cost result can be formed.
#
# A failure points at accuracy_and_grid.py (or cost_and_memory.py for the
# last test); the child's assertion message names the broken rule.


def _core_pythonpath(core, environment):
    """Let a child import this checkout first and keep its other package paths."""
    inherited = environment.get("PYTHONPATH")
    if inherited:
        return str(core) + os.pathsep + inherited
    return str(core)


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
    # Use a fresh interpreter so the toy MPI communicator is present before the scan
    # imports its worker code.
    core = Path(__file__).resolve().parents[2]
    environment = dict(os.environ)
    environment['ROOTDIR'] = str(tmp_path)
    environment["PYTHONPATH"] = _core_pythonpath(core, environment)
    program = '''
from shared_test_units.accuracy_and_grid import _check_root_error, _measure_cases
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
    control raised alone (likelihood boosts, lmax, kmax, and the four
    CAMB controls), the combined postprocessing fallback, and the
    reference, in that fixed order, so the diagnostic's rows are
    comparable across runs. It also checks that a control whose MCMC
    value already equals its reference value produces no candidate, that
    the input model is not mutated, and that a table without an accepted
    row falls back to the row with the smallest largest distance,
    labeled as such. The child program's comments walk through each
    assertion.
    """
    # The synthetic table fixes one accepted native row, making every raised-control
    # candidate checkable by name.
    core = Path(__file__).resolve().parents[2]
    environment = dict(os.environ)
    environment['ROOTDIR'] = str(tmp_path)
    environment["PYTHONPATH"] = _core_pythonpath(core, environment)
    program = '''
import copy
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from shared_test_units.accuracy_and_grid import _native_setting, _settings
from shared_test_units.common import HIGH_ACCURACY_CAMB_EXTRA_ARGS, post_angular_boost
from shared_test_units.cost_and_memory import _diagnostic_local_controls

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
camb = {"AccuracyBoost": 1.05, "k_per_logint": 10, "kmax": 5.0, "lAccuracyBoost": 1.0}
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
    "native L0(4,1,1) + camb.lAccuracyBoost=4",
    "native L0(4,1,1) + raised other controls",
    "reference",
]
assert list(cases) == expected, list(cases)
assert info == saved_info, "the model was mutated"
assert cases["ordinary"] == {}
assert cases[name]["camb"] == {"lAccuracyBoost": 2.0}

# Every candidate keeps the baseline integration setting and raises at
# most one other control; the all-raised case raises every one of them.
for case_name in expected[1:-1]:
    assert cases[case_name]["likelihood"].items() >= changes["likelihood"].items(), case_name
raised = cases["native L0(4,1,1) + raised other controls"]
assert raised["likelihood"] == dict(changes["likelihood"], accuracyboost=3.0,
                                    internal_accuracyboost=2.0, lmax=200000,
                                    kmax_boltzmann=40.0), raised
expected_camb = {key: HIGH_ACCURACY_CAMB_EXTRA_ARGS[key]
                 for key in ("AccuracyBoost", "k_per_logint", "kmax")}
expected_camb["lAccuracyBoost"] = 2.0
assert raised["camb"] == expected_camb, raised
single = cases["native L0(4,1,1) + camb.k_per_logint=50"]
assert single == dict(changes, camb={"k_per_logint": 50, "lAccuracyBoost": 2.0}), single
single_angular = cases["native L0(4,1,1) + camb.lAccuracyBoost=4"]
assert single_angular == dict(changes, camb={"lAccuracyBoost": 4.0}), single_angular

# The reference: every control at its high value, integration level 10,
# the MCMC local factors.
reference = cases["reference"]
assert reference["likelihood"] == u.HIGH_ACCURACY_LIKELIHOOD, reference
assert reference["camb"] == dict(raised["camb"], lAccuracyBoost=4.0), reference
keys = ("integration_accuracy_ss",)
anchor = _diagnostic_local_controls(
    high=reference, local_keys=keys, factor=4.0, ultra=False,
)
finer = _diagnostic_local_controls(
    high=reference, local_keys=keys, factor=8.0, ultra=True,
)
assert anchor["camb"]["lAccuracyBoost"] == 4.0
assert finer["camb"] == dict(reference["camb"], lAccuracyBoost=5.0)
assert finer["likelihood"][keys[0]] == 8.0
assert keys[0] not in reference["likelihood"]

with pytest.raises(ValueError, match="Reference CAMB lAccuracyBoost must be"):
    _settings(u=u, info=info, like="survey", overrides={"camb": {"lAccuracyBoost": 3.0}})

# A stricter MCMC grid also raises the postprocessing starting point.
stricter = copy.deepcopy(info)
stricter["theory"]["camb"]["extra_args"]["lAccuracyBoost"] = 2.0
at_floor = _settings(
    u=u, info=stricter, like="survey", overrides={}, native=(name, changes),
)
assert at_floor[name]["camb"]["lAccuracyBoost"] == 3.0
assert at_floor[f"{name} + raised other controls"]["camb"]["lAccuracyBoost"] == 3.0
assert at_floor["reference"]["camb"]["lAccuracyBoost"] == 4.0
for invalid in (None, True, "1", float("nan"), float("inf"), 3.0):
    with pytest.raises(ValueError, match="Ordinary CAMB lAccuracyBoost"):
        post_angular_boost(mcmc_angular=invalid)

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


def test_native_cost_angular_score_provenance(tmp_path):
    """Both consumers require score files measured on the requested angular grids."""
    from shared_test_units.nmodels import nmodels_score_matches_angular_grid

    scores = tmp_path / "broad.txt"
    contents = (
        "# ordinary setting theory camb extra_args lAccuracyBoost = 1.0\n"
        "# pushed setting theory camb extra_args lAccuracyBoost = 4.0\n"
        "0 0 0.04\n"
    )
    scores.write_text(contents)
    assert nmodels_score_matches_angular_grid(
        scores=scores,
        ordinary_angular=1.0,
        reference_angular=4.0,
    )

    for invalid in (
        contents.replace("= 4.0", "= 1.0"),
        contents.replace("= 4.0", "= unknown"),
        "0 0 0.04\n",
        contents + "# pushed setting theory camb extra_args lAccuracyBoost = 4.0\n",
    ):
        scores.write_text(invalid)
        assert not nmodels_score_matches_angular_grid(
            scores=scores,
            ordinary_angular=1.0,
            reference_angular=4.0,
        )


def test_native_cost_angular_table(tmp_path, capsys):
    """A refined cost table identifies each saved angular setting it compares."""
    from shared_test_units.readme_tables_w0wa_native import print_cost_diagnostic
    from shared_test_units.terminal_output import cost_lines

    path = tmp_path / "diagnostic.json"
    post = "native L0(4,1,1)"
    row = {
        "delta_chi2": 0.03,
        "delta_chi2_finer": 0.02,
        "mean_wall_seconds": 2.0,
        "mean_likelihood_seconds": 1.0,
    }
    path.write_text(json.dumps({
        "native_scan_choice": {"case_name": post},
        "reference_refinement": {
            "local_factor": 4.0,
            "finer_local_factor": 8.0,
            "finer_camb": {"lAccuracyBoost": 5.0},
        },
        "results": {
            "ordinary": dict(row, actual_controls={"lAccuracyBoost": 1.0}),
            post: dict(row, actual_controls={"lAccuracyBoost": 2.0}),
            f"{post} + camb.lAccuracyBoost=4": row,
            "reference": dict(row, actual_controls={
                "lAccuracyBoost": 4.0,
                "integration_accuracy": 10,
            }),
        },
    }))
    print_cost_diagnostic(record=path)
    output = capsys.readouterr().out
    assert "×4 reference, `lAccuracyBoost=4`" in output
    assert "×8 finer reference, `lAccuracyBoost=5`" in output
    assert "MCMC settings, CAMB `lAccuracyBoost=1`" in output
    assert "postprocessing integration setting, CAMB `lAccuracyBoost=2`" in output
    assert "postprocessing integration setting + CAMB `lAccuracyBoost=4`" in output
    stability = list(cost_lines(name="cost_refined", lines=[
        "Reference local×4 stability Δχ²=0.003; finer local×8 check; "
        "CAMB lAccuracyBoost 4→5",
    ]))
    assert "CAMB lAccuracyBoost 4→5" in stability[0]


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
    # The child records owners and timing calls separately so a misplaced paired cost
    # cannot hide in the gathered result.
    core = Path(__file__).resolve().parents[2]
    environment = dict(os.environ)
    environment['ROOTDIR'] = str(tmp_path)
    environment["PYTHONPATH"] = _core_pythonpath(core, environment)
    program = '''
from collections import defaultdict
from shared_test_units.accuracy_and_grid import _measure_cases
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
    # A target-only cached vector has no timing; promotion must measure it again before
    # comparing costs.
    import numpy as np
    import pytest

    from shared_test_units.cost_and_memory import (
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


# ---------------------------------------------------------------------------
# ee2 threads
# ---------------------------------------------------------------------------
# Tests for the thread handling of the EuclidEmulator2 benchmark.
#
# What the tested code does in the pipeline
# -----------------------------------------
# The EE2 benchmark times Cocoa's modified EuclidEmulator2 against the
# upstream code at several OpenMP team sizes. A timing is honest only
# when its label matches the CPUs that really ran it, so
# shared_test_units/emulator_inputs_and_ee2.py derives the thread series from the
# rank's actual capacity: timing_capacity reads the CPU affinity mask,
# the Linux core topology (two SMT siblings are one physical core when
# OMP_PLACES binds to cores) and the OMP_THREAD_LIMIT; timing_thread_
# counts turns that capacity into the measured series (1, 4, then the
# capacity itself when it differs). report_measurements prints the
# EE2_REPORT lines the terminal display condenses, and redraw rebuilds
# the committed speed table and figure from saved records.
#
# Why these tests exist, and how they work
# ----------------------------------------
# A benchmark labeled "8 threads" that actually ran on 5 CPUs would be a
# false performance claim, which the benchmarking rules forbid. The tests
# check the series at every capacity, the refusals (an empty mask, a
# thread limit of one), the five-thread label flowing through the report
# and the terminal display, that redraw accepts both published
# eight-thread records and new five-thread ones, the SMT sibling
# arithmetic on a synthetic /sys topology, and the affinity diagnostic
# that rejects a team whose threads share one bound CPU or sit outside
# the mask. Nothing here runs the emulator.
#
# A failure points at emulator_inputs_and_ee2.py (or
# diagnose_ee2_threads.py for the replay and team diagnostic).


@pytest.mark.parametrize(
    ("capacity", "expected"),
    (
        (1, (1,)),
        (2, (1, 2)),
        (4, (1, 4)),
        (5, (1, 4, 5)),
        (8, (1, 4, 8)),
        (16, (1, 4, 8)),
    ),
)
def test_timing_thread_counts_fit_rank(capacity, expected):
    """Check the measured thread series at every rank capacity.

    The series is 1, then 4, then the capacity when it adds information
    (5 on a five-CPU rank; capped at 8 above that). A five-CPU rank must
    never report an eight-thread timing it cannot actually run.
    """
    # Capacity five is the boundary where the series adds a five-thread run without
    # pretending eight CPUs exist.
    assert timing_thread_counts(capacity) == expected


def test_timing_thread_counts_rejects_empty_rank():
    """Check that a zero-CPU capacity is refused with a clear message.

    An empty affinity mask means no CPU can run the timing; inventing a
    one-thread series anyway would record a measurement that never
    happened.
    """
    # An empty CPU set cannot produce a meaningful OpenMP timing, so the benchmark must
    # stop.
    with pytest.raises(ValueError, match="at least one available CPU"):
        timing_thread_counts(0)


def test_no_affinity_respects_thread_limit():
    """Check that OMP_THREAD_LIMIT caps the capacity without an affinity mask.

    On a host with no affinity information, the driver's explicit
    OMP_THREAD_LIMIT=1 is the binding constraint: the capacity must be
    1, not the machine's CPU count, because OpenMP will not start a
    larger team however many CPUs exist.
    """
    # Without an affinity mask the explicit OpenMP limit still bounds the team that can
    # run.
    assert 1 == timing_capacity(cpus=None, environment={"OMP_THREAD_LIMIT": "1"})


def test_five_cpu_report_and_terminal_display(capsys):
    """Check the five-thread label from the report to the terminal.

    The report must print a cocoa5 speed line labeled with 5 threads,
    and the condensed terminal table must show the thread count while
    hiding the internal cocoa5 key. A reader of the terminal must see
    how many threads a timing used without reading the raw report.
    """
    # Feed five actual workers through both printers so the terminal label matches the
    # measured team.
    timings = {
        "original": {"omp_max_threads": None, "mean_seconds": 0.04},
        "cocoa1": {"omp_max_threads": 1, "mean_seconds": 0.03},
        "cocoa4": {"omp_max_threads": 4, "mean_seconds": 0.02},
        "cocoa5": {"omp_max_threads": 5, "mean_seconds": 0.01},
    }
    report_measurements(
        distances=np.zeros(10),
        printed=np.zeros(10),
        timings=timings,
        tolerance=0.2,
    )
    lines = capsys.readouterr().out.splitlines()
    assert "EE2_REPORT speed\tcocoa5\t5\t" in "\n".join(lines)
    show_step(stage=3, name="ee2_benchmark", ranks=1, lines=lines)
    output = capsys.readouterr().out
    assert "Cocoa modified" in output
    assert "      5" in output
    assert "cocoa5" not in output


@pytest.mark.parametrize("last", (5, 8))
def test_redraw_reads_five_and_eight_thread_records(tmp_path, last):
    """Check that redraw accepts both record generations.

    Committed records exist with an eight-thread top measurement, and
    new runs on smaller ranks write five. redraw must rebuild the speed
    table (one row per timing plus the header) and the figure from
    either, so refreshing a plot never requires recomputing a timing on
    hardware that matches the old record.
    """
    # Saved records from both team sizes must redraw without silently relabeling either
    # timing.
    np.savez(
        tmp_path / "ee2_predictions.npz",
        parameter_names=["Omm", "As"],
        parameters=[[0.3, 2.1e-9], [0.31, 2.2e-9]],
        delta_chi2=[1.e-5, 2.e-5],
    )
    timings = {
        "original": {
            "implementation": "upstream serial",
            "omp_max_threads": None,
            "mean_seconds": 0.04,
        }
    }
    for count in (1, 4, last):
        timings[f"cocoa{count}"] = {
            "implementation": "Cocoa",
            "omp_max_threads": count,
            "mean_seconds": 0.03 / count,
        }
    (tmp_path / "ee2_timing.json").write_text(json.dumps({
        "project": "lsst_y1", "timings": timings,
    }))
    redraw(tmp_path)
    table = (tmp_path / "ee2_speed.tsv").read_text()
    assert f"Cocoa\t{last}\t" in table
    assert len(table.splitlines()) == 5
    assert (tmp_path / "ee2_modifications.png").is_file()


def test_cpu_siblings_share_a_core_place(tmp_path):
    """Check the physical-core arithmetic on a synthetic SMT topology.

    With simultaneous multithreading, two logical CPU ids (here n and
    n + 32) are siblings on one physical core. The synthetic /sys
    topology gives the rank ten logical CPUs on five cores; with
    OMP_PLACES=cores the capacity must be 5, so the thread series ends
    at a five-thread timing. Counting logical CPUs would claim a
    ten-thread measurement on five cores.
    """
    # Each pair of SMT siblings shares one physical core, so counting logical CPUs would
    # overstate OpenMP places.
    for index in range(5):
        for cpu in (index, index + 32):
            topology = tmp_path / f"cpu{cpu}" / "topology"
            topology.mkdir(parents=True)
            (topology / "thread_siblings_list").write_text(f"{index},{index+32}\n")

    cpus = set(range(5)) | set(range(32, 37))
    capacity = timing_capacity(
        cpus=cpus,
        topology=tmp_path,
        environment={"OMP_PLACES": "cores", "OMP_THREAD_LIMIT": "10"},
    )
    assert (1, 4, 5) == timing_thread_counts(capacity)


def test_ee2_replay_selects_the_cocoa_binary():
    """Thread labels can vary, but every Cocoa row must use one binary."""
    upstream = {"implementation": "upstream serial", "binary_sha256": "a" * 64}
    cocoa = {"implementation": "Cocoa", "binary_sha256": "b" * 64}
    timings = {"original": upstream, "team_five": cocoa}
    assert "b" * 64 == saved_binary(timings=timings)

    # A missing Cocoa measurement cannot be replaced with the serial binary.
    with pytest.raises(ValueError, match="0 Cocoa binaries"):
        saved_binary(timings={"original": upstream})
    timings["team_two"] = {"implementation": "Cocoa"}
    with pytest.raises(ValueError, match="binary_sha256"):
        saved_binary(timings=timings)
    timings["team_two"]["binary_sha256"] = "c" * 64
    with pytest.raises(ValueError, match="2 Cocoa binaries"):
        saved_binary(timings=timings)


def test_ee2_replay_identifies_survey(tmp_path):
    """The request, survey directory and saved project must agree when present."""
    projects = tmp_path / "projects"
    tests = projects / "survey" / "tests"
    published = tests / "data_vector/figures/ee2_modifications"
    published.mkdir(parents=True)
    (tests / "cocoa_test_utils.py").touch()
    checksum = "b" * 64
    cocoa = {"implementation": "Cocoa", "binary_sha256": checksum}
    record = {"timings": {"team_five": cocoa}}
    for directory in (published, tmp_path):
        (directory / "ee2_predictions.npz").touch()
        (directory / "ee2_timing.json").write_text(json.dumps(record))

    # Some saved surveys identify the project only by the folder name.
    found = benchmark(
        projects=projects,
        directory=published,
        project=None,
    )
    assert (published.resolve(), "survey", checksum) == found
    selected = benchmark(
        projects=projects,
        directory=None,
        project="survey",
    )
    assert found == selected
    with pytest.raises(ValueError, match="conflicts"):
        benchmark(
            projects=projects,
            directory=published,
            project="another",
        )

    # A copied run needs a project either in the record or on the command line.
    with pytest.raises(ValueError, match="--project"):
        benchmark(
            projects=projects,
            directory=tmp_path,
            project=None,
        )
    explicit = benchmark(
        projects=projects,
        directory=tmp_path,
        project="survey",
    )
    record["project"] = "survey"
    (tmp_path / "ee2_timing.json").write_text(json.dumps(record))
    inferred = benchmark(
        projects=projects,
        directory=tmp_path,
        project=None,
    )
    assert explicit == inferred
    with pytest.raises(ValueError, match="record names"):
        benchmark(
            projects=projects,
            directory=tmp_path,
            project="another",
        )


def test_affinity_diagnostic_rejects_missing_or_shared_places():
    """Check the team diagnostic that validates a running OpenMP team.

    A healthy two-thread team binds its threads to two distinct CPUs of
    the rank's set. The diagnostic must reject a team that reports only
    one thread, two threads bound to the same CPU (they would
    time-slice), or a thread bound outside the allowed set, each of
    which would silently invalidate the timing taken with that team.
    """
    # The probe must reject workers sharing one place or escaping the rank mask before
    # reporting parallel speed.
    cpus = frozenset({49, 50})
    good = {"places": 2, "active": [[49], [50]]}
    check_team(result=good, cpus=cpus, threads=2)
    for active in ([[49]], [[49], [49], [50]], [[49], [51]]):
        with pytest.raises(RuntimeError):
            check_team(
                result={"places": 2, "active": active},
                cpus=cpus,
                threads=2,
            )


# ---------------------------------------------------------------------------
# estimate memory
# ---------------------------------------------------------------------------
# Check RAM forecasts on small, synthetic inputs without a model or MPI.


def test_slurm_budget():
    """Use the allocation or explicit node budget, even on a larger host."""
    # The scheduler allocation is the memory ceiling for advice even if the host has
    # more RAM.
    env = {"SLURM_JOB_ID": "1", "SLURM_MEM_PER_NODE": str(450 * 1024)}
    assert memory_budget(requested=None, environment=env)[0] == 450 * GIB
    assert memory_budget(requested=16, environment=env)[0] == 16 * GIB
    env.pop("SLURM_MEM_PER_NODE")
    with pytest.raises(ValueError, match="--memory-gib"):
        memory_budget(requested=None, environment=env)
    env.update(SLURM_MEM_PER_CPU="5120", SLURM_CPUS_ON_NODE="90")
    assert memory_budget(requested=None, environment=env)[0] == 450 * GIB


def test_exclusive_node_budget():
    """An explicit zero requests the full node even with an inherited CPU default."""
    # An explicit zero memory request means the exclusive node allocation, not zero
    # usable bytes.
    env = {
        "SLURM_JOB_ID": "1",
        "SLURM_MEM_PER_NODE": "0",
        "SLURM_CPUS_ON_NODE": "90",
        "SLURM_MEM_PER_CPU": "5120",
    }
    available, source = memory_budget(requested=None, environment=env)
    assert available > 0
    assert "--mem=0" in source and "limit unknown" in source
    assert memory_budget(requested=450, environment=env)[0] == 450 * GIB


@pytest.mark.parametrize("budget", [0, -1, float("inf"), float("nan")])
def test_invalid_budget(budget):
    """A nonfinite or nonpositive value must never produce advice."""
    # Nonpositive or nonfinite memory cannot be turned into a safe rank count.
    with pytest.raises(ValueError, match="--memory-gib"):
        memory_budget(requested=budget, environment={})


def test_lens_options():
    """A fixed zero disables its term. A free, nonzero or unknown bin can enable it."""
    # A fixed zero removes a lens term; a sampled or unknown value must leave its memory
    # branch possible.
    params = {"A_B2_1": {"value": 0.0}, "A_BMAG_1": 0}
    assert not possible_lens_term(parameters=params, term="B2")
    assert not possible_lens_term(parameters=params, term="BMAG")
    params["A_B2_2"] = {"prior": {"min": -1, "max": 1}}
    params["A_BMAG_2"] = {"value": 0.5}
    assert possible_lens_term(parameters=params, term="B2")
    assert possible_lens_term(parameters=params, term="BMAG")
    assert possible_lens_term(parameters={}, term="BMAG")


def test_band_geometry(tmp_path):
    """Only the distinct integer neighbors of corrected bands enter a batch."""
    # Only integer neighbors actually touched by the Fourier bands need temporary Limber
    # rows.
    project = tmp_path / "projects" / "survey"
    project.mkdir(parents=True)
    dataset = project / "survey.dataset"
    like = {"path": "projects/survey", "data_file": dataset.name}
    dims = "lens_ntomo = 6\nsource_ntomo = 4\n"
    dataset.write_text(dims + "n_theta = 10\n")
    assert dataset_dimensions(project=project, likelihood=like) == (6, 4, None)
    dataset.write_text(dims + "n_cl = 2\nl_min = 2\nl_max = 32\n")
    _, _, centers = dataset_dimensions(project=project, likelihood=like)
    assert centers == pytest.approx([4.0, 16.0])
    assert _batch_size(cap=1600, centers=None) == 1600
    assert _batch_size(cap=1600, centers=centers) == 4
    assert _batch_size(cap=32, centers=[2.4, 2.8, 3.5, 31.2]) == 3


def test_report_totals(capsys):
    """Temporary arrays from sequential calls never add to each other's peak."""
    # Sequential scratch arrays overlap in time with persistent arrays, but not with one
    # another.
    arrays = {
        "persistent": {"gg": 5 * GIB, "gs": 8 * GIB},
        "scratch": {"gg": 18 * GIB, "gs": 47 * GIB},
    }
    peak = footprint(arrays)
    assert peak == 60 * GIB
    row = {"label": "finer", "dataset": "sample", "arrays": arrays, 1: 37 * GIB, 2: peak}
    report(
        rows=[row], notes=[], ranks=[4, 10], budget=450 * GIB, extra=GIB, details=False,
    )
    text = capsys.readouterr().out
    assert "244.00" in text and "+206.00" in text
    assert "610.00" in text and "-160.00" in text
    assert text.count("OVER BUDGET") == 1


# ---------------------------------------------------------------------------
# mpi pytest
# ---------------------------------------------------------------------------
# Tests for the MPI job boundaries of the stage-3 pytest suites.
#
# What the tested code does in the pipeline
# -----------------------------------------
# Stage 3 runs the accuracy and baryon unittest suites under MPI (several
# cooperating copies of the program, the ranks). worker_process._job assigns
# each collected test method a grouping key and a cost weight, and
# class_owners places the groups on ranks: methods that share one
# expensive class setup (a loaded model) stay together unless the split
# mode deliberately partitions individual refinements, and heavier groups
# are placed first so cheap tests cannot crowd them out. The suites under
# test come from shared_test_units/suites.py (accuracy_suite,
# baryon_accuracy_suite).
#
# Why these tests exist, and how they work
# ----------------------------------------
# The project harness is the object that prepares a model and runs its
# predictions and refinements for a test. Whatever the rank count and split
# mode, every refinement runs exactly once, each on a rank that built its own
# class-level setup. The _Predictions stand-in replaces the project
# harness: it writes a marker file in place of the ordinary prediction
# and asserts that every later refinement on that rank reads exactly that
# marker, which catches a refinement running on a rank whose setup
# belongs to another example. The test then simulates every rank in one
# process and compares the multiset of executed calls with the serial
# run. No cosmological model is constructed.
#
# A failure points at _job or class_owners in worker_process.py, or at the
# suite factories in suites.py.


class _Predictions:
    """A stand-in for the project harness that verifies setup ownership.

    The real harness computes an ordinary prediction per (example,
    alignment) pair and then refines it control by control. This
    stand-in writes the pair's name into the reference file instead of a
    vector, and every refinement asserts it reads back exactly that
    name: a refinement scheduled onto a rank that prepared a different
    example's setup fails immediately. It records every call so the
    tests can compare serial and distributed execution call by call.
    """

    ACCURACY_KNOBS = [(f"control {n}", {}, {}) for n in range(8)]

    def __init__(self):
        """Track the jobs actually invoked, including full-accuracy comparisons."""
        self.calls = []

    def require_cocoa_environment(self):
        """Synthetic predictions need no native libraries."""

    def verify_frozen(self):
        """The synthetic vectors use no input files."""

    def _run_isolated(
        self,
        function,  # name of the requested evaluation
        example,  # frozen configuration
        tatt,  # alignment choice
        reference_path,  # ordinary vector for the current rank
        high_accuracy=False,  # all controls raised
        knob=None,  # single control raised
    ):
        """Keep a stand-in for the ordinary prediction in the real scratch folder."""
        assert function == "prediction"
        path = Path(reference_path)
        key = f"{example}/{tatt}"
        if not high_accuracy and knob is None:
            assert not path.exists()
            path.write_text(key)
            return
        assert path.read_text() == key
        self.calls.append((key, knob))
        return 0.

    def baryon_accuracy_delta(
        self,
        baryon,  # feedback prescription
        knob=None,  # single refinement or all raised
    ):
        """Track both the model and its refinement."""
        self.calls.append((baryon, knob))
        return 0.


def _cases(
    predictions,  # synthetic project harness
    split,  # use the MPI selectors
):
    """Build the serial or distributed unittest roster, restoring the environment."""
    # Restore the MPI selector even if suite construction raises.
    previous = os.environ.get("COCOA_MPI_CLASSES")
    os.environ["COCOA_MPI_CLASSES"] = "1" if split else "0"
    try:
        accuracy = accuracy_suite(
            u=predictions,
            name="TestAccuracy",
            checks=[
                ("test_a1", "A1", "shear", False, "NLA"),
                ("test_a2", "A2", "shear", True, "TATT"),
            ],
            knob_scan=("shear", "joint"),
        )
        return accuracy, baryon_accuracy_suite(u=predictions)
    finally:
        if previous is None:
            del os.environ["COCOA_MPI_CLASSES"]
        else:
            os.environ["COCOA_MPI_CLASSES"] = previous


def _evaluate(
    size,  # simulated ranks
    split,  # partition individual refinements
):
    """Run each assigned method with its rank's own class-level setup."""
    # Count the calls made by the actual collected cases, including class cleanup.
    predictions = _Predictions()
    jobs = []
    keys = []
    weights = []
    for cls in _cases(predictions=predictions, split=split):
        parent = SimpleNamespace(name=cls.__name__, nodeid=cls.__name__)
        for name in unittest.defaultTestLoader.getTestCaseNames(cls):
            item = SimpleNamespace(
                parent=parent,
                nodeid=f"{parent.name}::{name}",
                cls=cls,
                obj=getattr(cls, name),
            )
            key, cost = _job(item)
            jobs.append((cls, name))
            keys.append(key)
            weights.append(cost)

    owners = class_owners(
        parents=keys,
        size=size,
        weights=weights,
    )
    assert len(set(owners)) == size
    for rank in range(size):
        methods = {}
        for (cls, name), owner in zip(jobs, owners, strict=True):
            if owner == rank:
                methods.setdefault(cls, []).append(name)
        for cls, names in methods.items():
            cls.setUpClass()
            try:
                for name in names:
                    instance = cls(methodName=name)
                    getattr(instance, name)()
            finally:
                cls.doClassCleanups()
    return Counter(predictions.calls)


@pytest.mark.parametrize("size", [1, 2, 18])
def test_all_refinements_once(size):
    """Check that every refinement runs exactly once at any rank count.

    The serial roster is the truth: 33 distinct calls, each once (the
    two accuracy checks and the baryon suite with eight controls each,
    plus their full-accuracy comparisons). The distributed run at 1, 2
    and 18 ranks with the split selectors must execute exactly the same
    multiset of calls, a dropped refinement would silently skip a
    control's accuracy check, and a doubled one wastes a model build.
    """
    # Compare distributed calls with the serial multiset to expose dropped or repeated
    # refinements.
    serial = _evaluate(size=1, split=False)
    assert 33 == len(serial)
    assert set(serial.values()) == {1}
    assert _evaluate(size=size, split=True) == serial


def test_heavy_fixture_starts_first_and_stays_whole():
    """Check the placement of one expensive shared-setup group.

    Ten cheap tests compete with two heavy groups. The heavy "model"
    group must be placed first, stay whole on one rank, and the cheap
    tests fill the other rank: splitting the heavy group would rebuild
    its expensive setup, and placing cheap tests first would leave the
    heavy group to serialize the whole stage at the end.
    """
    # The costly model setup is shared by its methods and must stay on one rank.
    groups = ["cheap"] * 10 + ["model", "single", "model"]
    weights = [1] * 10 + [9, 8, 9]
    owners = class_owners(
        parents=groups,
        size=2,
        weights=weights,
    )
    assert [1] * 10 + [0, 1, 0] == owners


# ---------------------------------------------------------------------------
# point distribution
# ---------------------------------------------------------------------------
# Tests for the row-level MPI distribution of the accuracy checks.
#
# What the tested code does in the pipeline
# -----------------------------------------
# Several accuracy steps evaluate "banks" of rows, one bank is the full
# set of parameter points one job evaluates, usually 25, under MPI, the
# mode where several copies of the program (ranks) share the work. The
# helpers under test split each bank's rows over ranks and put the pieces
# back together:
#
# - _plan_row_jobs decides how many worker ranks each bank gets, from its
#   relative cost (an expensive reference bank gets many workers, a cheap
#   one few);
# - evaluate_row_jobs runs the caller's job runner on the split work,
#   optionally with explicit per-row owners so two paired settings time
#   the same row on the same rank;
# - _join_row_jobs reassembles the measured pieces into complete banks in
#   original row order;
# - _collect_focused_native_rows restores the focused native rows that
#   ranks computed in strides;
# - class_owners (worker_process) keeps every test sharing one expensive class
#   setup on a single rank, so the setup is built once.
#
# Why these tests exist, and how they work
# ----------------------------------------
# Reassembly is where silent corruption can enter: a swapped or dropped
# row attaches a Delta chi^2 score or a timing to the wrong point, and the
# selection built on those scores goes wrong without any error message.
# The tests therefore use synthetic vectors whose values encode their own
# row identity, drive the helpers with a stand-in communicator, and check
# both the happy path (complete banks in order, at several rank counts)
# and every refusal (invalid owner lists, malformed result shapes, failed
# workers, repeated or missing row positions, mismatched precision or
# readback, the settings each worker reports it actually used). No
# cosmological model is built.
#
# A failure points at w0wa_scoring.py, projection_suites.py or
# worker_process.py; the self-identifying values show which row moved.


class FakeComm:
    """A stand-in for an mpi4py communicator, answering as rank zero.

    It reports a chosen size, says it is rank zero, and returns an
    allgather where only rank zero contributed. The tests simulate the
    other ranks' evaluations themselves, so the row placement logic can
    run in one process without launching MPI.
    """

    def __init__(self, size):
        self.size = size

    def Get_size(self):
        return self.size

    def Get_rank(self):
        return 0

    def allgather(self, value):
        return [value] + [None] * (self.size - 1)


@pytest.mark.parametrize("size", [1, 2, 18])
def test_paired_row_owners_keep_sparse_ids_and_timing_pairs(size, tmp_path):
    """Check that explicit row owners pair two settings row by row.

    Two jobs (a postprocessing and an MCMC setting) evaluate the same
    sparse row ids with the same owner list, so each row's cost pair is
    measured on one rank. The toy runner records who visited what and
    returns vectors that encode the row id; the test checks that both
    settings visited identical (row, rank) pairs, that every rank
    worked, and that the joined vectors and costs sit in the original
    sparse order. A broken pairing would compare timings taken on
    different machines.
    """
    # Sparse row IDs reveal a join that mistakenly substitutes list positions for
    # original point IDs.
    sparse_ids = [100 + 19 * index for index in range(25)]
    row_ids = sparse_ids[::2] + sparse_ids[1::2]
    owners = [row_id % size for row_id in row_ids]
    jobs = [
        dict(rows=row_ids, target=tmp_path / "post.npz"),
        dict(rows=row_ids, target=tmp_path / "mcmc.npz"),
    ]
    visited = {"post": [], "mcmc": []}

    def run_jobs(jobs, mpi_comm, root_only=False, owners=None):
        # Return one result per assigned job while preserving its owner and setting.
        assert root_only
        assert mpi_comm.Get_size() == size
        if owners is None:
            owners = [0] * len(jobs)
        results = []
        for job, rank in zip(jobs, owners, strict=True):
            setting = "post" if job["target"].stem.startswith("post") else "mcmc"
            offset = 100 if "post" == setting else 200
            rows = job["rows"]
            # Record ownership before joining so row reordering cannot hide a rank change.
            for row_id in rows:
                visited[setting].append((row_id, rank))
            result = dict(
                vectors=np.array([[row_id + offset, -row_id] for row_id in rows]),
                costs=np.array([[row_id + offset, row_id + 1] for row_id in rows]),
                mask=np.ones(2),
                precision=np.eye(2),
                readback=setting,
            )
            np.savez_compressed(job["target"], **result)
            job["target"].with_suffix(".json").write_text("{}")
            results.append(result)
        return results

    results = evaluate_row_jobs(
        jobs=jobs,
        mpi_comm=FakeComm(size),
        run_jobs=run_jobs,
        row_owners=[owners, owners],
        root_only=True,
    )
    expected_visits = sorted(zip(row_ids, owners))
    for setting, result in zip(("post", "mcmc"), results, strict=True):
        assert sorted(visited[setting]) == expected_visits
        offset = 100 if "post" == setting else 200
        expected_vectors = np.array([[row_id + offset, -row_id] for row_id in row_ids])
        expected_costs = np.array([[row_id + offset, row_id + 1] for row_id in row_ids])
        np.testing.assert_array_equal(result["vectors"], expected_vectors)
        np.testing.assert_array_equal(result["costs"], expected_costs)
    assert visited["post"] == visited["mcmc"]
    assert {rank for _, rank in visited["post"]} == set(range(size))


@pytest.mark.parametrize(
    "row_owners,costs,match",
    [
        ([], None, "one rank list per job"),
        ([[0, 1]], [1], "no cost weights"),
        ([[0]], None, "assign one rank per timing row"),
        ([[0, -1]], None, "must be in"),
        ([[0, 2]], None, "must be in"),
        ([[0, True]], None, "must be in"),
        ([[0, 1.0]], None, "must be in"),
    ],
)
def test_paired_row_owners_reject_invalid_input(row_owners, costs, match, tmp_path):
    """Check that a broken owner list is refused before any evaluation.

    Each parametrized case breaks the owner input differently: the wrong
    number of lists, missing cost weights, too few owners for the rows,
    and ranks that are negative, out of range, or not plain integers
    (True and 1.0 both look like valid indices but hide type mistakes).
    The toy runner fails the test if it is ever called: validation must
    come first, because a half-started evaluation leaves partial files.
    """
    # Reject a broken owner map before a rank evaluates rows that cannot be paired
    # later.
    def run_jobs(jobs, mpi_comm, root_only=False):
        pytest.fail("Invalid owner lists must not start an evaluation")

    jobs = [dict(rows=[3, 7], target=tmp_path / "test.npz")]
    with pytest.raises(ValueError, match=match):
        evaluate_row_jobs(
            jobs=jobs,
            mpi_comm=FakeComm(2),
            run_jobs=run_jobs,
            row_owners=row_owners,
            costs=costs,
        )


@pytest.mark.parametrize("bad_field", ["vectors", "costs"])
def test_paired_row_owners_reject_wrong_result_shape(bad_field, tmp_path):
    """Check that a wrong-shaped partial result stops the join.

    One of the two split results returns vectors (or costs) with the
    wrong width. The join must raise an error naming the bad field
    instead of broadcasting or truncating it into a bank that looks
    complete but holds misaligned numbers.
    """
    # A partial vector with the wrong shape cannot be placed into the original data-
    # vector row.
    def run_jobs(jobs, mpi_comm, root_only=False, owners=None):
        # Corrupt one field at a time so the distributor names the invalid shape.
        assert root_only
        assert owners == [0, 1]
        results = []
        for job in jobs:
            result = dict(
                vectors=np.ones((1, 2)),
                costs=np.ones((1, 2)),
                mask=np.ones(2),
                precision=np.eye(2),
                readback="setting",
            )
            # An empty list is false. Only the first chunk gets a third column.
            if not results:
                result[bad_field] = np.ones((1, 3))
            results.append(result)
        return results

    jobs = [dict(rows=[3, 7], target=tmp_path / "test.npz")]
    with pytest.raises(RuntimeError, match=bad_field):
        evaluate_row_jobs(
            jobs=jobs,
            mpi_comm=FakeComm(2),
            run_jobs=run_jobs,
            row_owners=[[0, 1]],
            root_only=True,
        )


@pytest.mark.parametrize("size", [1, 2, 18, 30])
def test_focused_native_order(size):
    """Check the strided reassembly of the focused native rows.

    Each rank computed rows rank, rank + size, rank + 2 size, ...; with
    more ranks than rows, some ranks contributed nothing. The restore
    must give back the 25 rows bitwise in original order, the one timing,
    and the precision whose digest every part carried. The sizes 1, 2,
    18 and 30 cover serial, split, uneven and idle-rank cases.
    """
    # The identity precision makes the synthetic row distances hand-checkable after
    # strided reassembly.
    precision = np.eye(3)
    vectors = np.arange(75.).reshape(25, 3)
    parts = []
    for rank in range(size):
        result = None
        if rank < len(vectors):
            result = (vectors[rank::size], 0.5, _native_array_digest(precision))
        parts.append((None, result))
    restored, seconds, actual = _collect_focused_native_rows(
        gathered=parts, count=len(vectors), precision=precision,
    )
    assert vectors.tobytes() == restored.tobytes()
    np.testing.assert_array_equal(actual, precision)
    assert 0.5 == seconds


def test_focused_native_failures():
    """Check that the focused-row restore refuses damaged contributions.

    Three broken second parts in turn: a rank that reported a failure, a
    rank that contributed nothing although rows are missing, and a rank
    whose precision digest differs from the others. Each must raise;
    patching around any of them would score focused points against rows
    computed under different conditions or not at all.
    """
    # Missing or damaged focused rows must stop selection rather than lower the reported
    # worst error.
    precision = np.eye(2)
    good = (None, (np.ones((1, 2)), 1., _native_array_digest(precision)))
    for bad, error in (
        (("rank 1 failed", None), RuntimeError),
        ((None, None), ValueError),
        ((None, (np.ones((1, 2)), 1., "changed")), ValueError),
    ):
        with pytest.raises(error):
            _collect_focused_native_rows(
                gathered=[good, bad], count=2, precision=precision,
            )


def test_row_jobs():
    """Check the join of one bank computed in strides by 18 ranks.

    Every part carries the same mask, precision and readback (the
    numerical controls the worker actually used); the join must restore
    vectors and cost pairs in original row order, and must refuse a part
    whose readback differs, such a part ran under other controls and its
    rows cannot be mixed into the bank.
    """
    # Twenty-five points over eighteen ranks forces short strided parts and tests the
    # join order.
    rows = list(range(25))
    vectors = np.arange(75.).reshape(25, 3)
    costs = np.arange(50.).reshape(25, 2)
    measured = []
    groups = []
    for rank in range(18):
        indices = rows[rank::18]
        groups.append((indices, rank))
        measured.append(dict(vectors=vectors[indices], costs=costs[indices],
                             mask=np.ones(3), precision=np.eye(3), readback="setting"))
    inputs = dict(jobs=[dict(rows=rows, target="test")], groups=[groups],
                  measured=measured)
    result, = _join_row_jobs(**inputs)
    np.testing.assert_array_equal(vectors, result["vectors"])
    np.testing.assert_array_equal(costs, result["costs"])
    measured[1]["readback"] = "changed"
    with pytest.raises(ValueError, match="readback"):
        _join_row_jobs(**inputs)


@pytest.mark.parametrize("size", [1, 2, 18])
def test_row_job_plan(size):
    """Check the structure of the weighted bank plan at several rank counts.

    Six banks with costs from 1 to 45 are planned. Each bank must get
    between one and min(size, rows) distinct, valid worker ranks whose
    strides cover every row exactly once; every rank must be used; the
    plan must be deterministic; and at 18 ranks the most expensive bank
    must get more workers than a cheap one: cost, not position, decides
    the split.

    Arguments:
      size = available MPI rank count.
    """
    # Equal point counts isolate the effect of the fixed per-bank cost weights on owner
    # placement.
    counts = [25] * 6
    costs = [1, 1, 1, 5, 15, 45]
    plan = _plan_row_jobs(counts=counts, costs=costs, size=size)
    assert plan == _plan_row_jobs(counts=counts, costs=costs, size=size)
    assert len(plan) == len(counts)
    used = set()
    for count, ranks in zip(counts, plan, strict=True):
        assert 1 <= len(ranks) <= min(size, count)
        assert len(ranks) == len(set(ranks))
        for rank in ranks:
            assert 0 <= rank < size
            used.add(rank)
        restored_indices = []
        for part in range(len(ranks)):
            restored_indices.extend(range(part, count, len(ranks)))
        assert sorted(restored_indices) == list(range(count))
    assert used == set(range(size))
    if 18 == size:
        assert len(plan[-1]) > len(plan[0])


def test_row_job_plan_splits_heavy_job_among_many_banks():
    """Check that a dominant bank is split even when jobs outnumber ranks.

    Twenty-one banks share 18 ranks, and the last bank costs a thousand
    times the others. A planner that simply assigned one rank per job
    would leave that reference bank serial while cheap banks finish and
    idle; the plan must give it several distinct workers.
    """
    # A dominant bank still needs spare ranks even when the number of banks exceeds the
    # rank count.
    counts = [25] * 21
    costs = [1] * 20 + [1000]
    plan = _plan_row_jobs(counts=counts, costs=costs, size=18)
    assert len(plan) == len(counts)
    for ranks in plan:
        assert ranks
    assert len(plan[-1]) > 1
    assert len(plan[-1]) == len(set(plan[-1]))


def test_row_job_plan_caps_short_banks():
    """Check that a bank never gets more workers than it has rows.

    A one-row bank can only be computed by one rank; handing it more
    workers would create empty parts that the join would then have to
    treat as missing contributions. The cap is per bank, so the 25-row
    bank may still use many ranks.
    """
    # One-row and two-row banks cannot occupy more workers than points they contain.
    counts = [1, 2, 25]
    costs = [1, 1, 1]
    plan = _plan_row_jobs(counts=counts, costs=costs, size=18)
    for count, ranks in zip(counts, plan, strict=True):
        assert 1 <= len(ranks) <= count


def test_row_jobs_restore_interleaved_parts():
    """Check the join when two banks' parts arrive interleaved.

    The measured list mixes parts of the two banks in gather order, not
    job order. The join must sort every part back to its own bank and
    row positions; the two banks use distinct value ranges and readback
    labels, so a cross-bank swap or a misplaced row would change the
    compared arrays.
    """
    # Distinct vector values reveal whether interleaved rank arrivals are restored to
    # bank order.
    first_vectors = np.arange(15.).reshape(5, 3)
    second_vectors = np.arange(100., 109.).reshape(3, 3)
    first_costs = np.arange(10.).reshape(5, 2)
    second_costs = np.arange(20., 26.).reshape(3, 2)
    jobs = [
        dict(rows=list(range(5)), target="first"),
        dict(rows=list(range(3)), target="second"),
    ]
    groups = [
        [([0, 2, 4], 1), ([1, 3], 3)],
        [([0, 2], 0), ([1], 2)],
    ]
    measured = []
    for vectors, costs, indices, readback in (
        (second_vectors, second_costs, [0, 2], "second"),
        (first_vectors, first_costs, [0, 2, 4], "first"),
        (second_vectors, second_costs, [1], "second"),
        (first_vectors, first_costs, [1, 3], "first"),
    ):
        measured.append(dict(
            vectors=vectors[indices], costs=costs[indices],
            mask=np.ones(3), precision=np.eye(3), readback=readback,
        ))
    first, second = _join_row_jobs(jobs=jobs, groups=groups, measured=measured)
    np.testing.assert_array_equal(first["vectors"], first_vectors)
    np.testing.assert_array_equal(first["costs"], first_costs)
    np.testing.assert_array_equal(second["vectors"], second_vectors)
    np.testing.assert_array_equal(second["costs"], second_costs)


@pytest.mark.parametrize("indices", [[1, 2], [1], [1, -1]])
def test_row_jobs_reject_corrupt_placement(indices):
    """Check that corrupt claimed row positions stop the join.

    The second part claims positions that duplicate an existing row,
    leave a row missing, or are negative. Each must raise: a bank with a
    silently repeated or absent row would carry one point's prediction
    under another point's name.

    Arguments:
      indices = claimed positions for the second result part.
    """
    # Repeated or missing claimed positions would attach a chi2 score to the wrong
    # cosmology.
    rows = list(range(4))
    vectors = np.arange(8.).reshape(4, 2)
    costs = np.arange(8.).reshape(4, 2)
    measured = []
    for part_indices in ([0, 2], indices):
        measured.append(dict(
            vectors=vectors[part_indices], costs=costs[part_indices],
            mask=np.ones(2), precision=np.eye(2), readback="setting",
        ))
    groups = [[([0, 2], 0), (indices, 1)]]
    with pytest.raises(ValueError):
        _join_row_jobs(
            jobs=[dict(rows=rows, target="test")],
            groups=groups,
            measured=measured,
        )


def test_fixture_ownership():
    """Check that tests sharing one class setup land on one rank.

    Expensive pytest class fixtures (a loaded model) must be built once:
    every test whose parent group is the same, even when the group's
    members are not adjacent in the list, must get the same owner rank,
    and all 18 ranks must still receive work. Splitting a group would
    rebuild the fixture on every rank that holds a member.
    """
    # The repeated parent IDs mark tests that share one expensive class setup and must
    # keep one owner.
    parents = list(range(23)) + [0, 4, 0, 12]
    owners = class_owners(parents=parents, size=18)
    assert set(owners) == set(range(18))
    for index, group in enumerate(parents):
        assert owners[index] == owners[parents.index(group)]


# ---------------------------------------------------------------------------
# threads
# ---------------------------------------------------------------------------
# Tests for the OpenMP thread rules of the shared test harness.
#
# What the tested code does in the pipeline
# -----------------------------------------
# The race and determinism checks only mean something at a known OpenMP
# team size, so the harness enforces one: OMP_NUM_THREADS must be an
# integer of at least 2 (REQUIRED_OMP_THREADS, 4, is the default a
# project entry point sets when the user set nothing), it must fit inside
# the MPI rank's CPU set. Every entry point that starts a race check
# (harness construction, assert_omp_threads, or the own_process
# decorator that reruns a test in its own interpreter) validates it
# before any work. Purely serial helpers (plots, freeze, redshift
# studies) must stay importable at one thread, because report-only
# scripts run there.
#
# Why these tests exist, and how they work
# ----------------------------------------
# OMP_NUM_THREADS is read when libraries initialize, so each case runs in
# a fresh Python process (run_worker) with the environment set before the
# import, the suite's substitute for monkey patching. The embedded
# string-literal programs construct the public harness without loading an
# interface or survey data and print or raise; the outer test asserts on
# the child's exit status and output. A wrongly accepted team size would
# let a race test pass while exercising fewer threads than it claims.
#
# A failure points at the thread validation in shared_test_units
# (__init__/harness) or at a serial helper that grew a thread requirement.


# Construct the public project object without loading an interface or data.
CONSTRUCT = """
from shared_test_units import CocoaTestHarness

def construct():
    return CocoaTestHarness(
        worker_file="tests/cocoa_test_utils.py",
        interface_module="cosmolike_example_interface",
        examples={},
        tatt_point={},
        accuracy_knobs=[],
        high_accuracy_likelihood={},
        fastpt_low_settings={},
        fastpt_high_settings={},
        fastpt_points=[],
    )
"""


class TestValidationThreads(unittest.TestCase):
    """Check the OpenMP thread count before a race test can run."""

    def run_python(
        self,
        value,    # OpenMP threads per worker, or None for the default four
        program,  # Python code to execute with this environment
    ):
        """Run program in a fresh interpreter with a chosen OMP_NUM_THREADS.

        The variable is removed from the inherited environment first, so
        value None really means "the user set nothing", and the core
        folder goes on PYTHONPATH so the child can import
        shared_test_units.
        """
        # Launch a fresh interpreter to check the default and explicit thread settings.
        environment = dict(os.environ)
        environment.pop("OMP_NUM_THREADS", None)
        if value is not None:
            environment["OMP_NUM_THREADS"] = value
        core = Path(__file__).resolve().parents[2]
        environment["PYTHONPATH"] = _core_pythonpath(core, environment)
        return run_worker(
            args=[
                sys.executable,
                "-B",
                "-c",
                program,
            ],
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_default_and_override(self):
        """Check the default team, explicit overrides and the rank CPU cap.

        With no user value, the entry-point default of 4 applies; an
        explicit 2 or 6 is honored, unless it exceeds the MPI rank's
        CPU set, in which case the child must fail with a message naming
        the rank's CPUs, because a team larger than the CPU set would
        time-slice and invalidate any timing or race observation.
        """
        # A fresh child reads OMP_NUM_THREADS at import, so each case must set it before
        # importing the harness.
        program = CONSTRUCT + """
import os
from shared_test_units import REQUIRED_OMP_THREADS, assert_omp_threads
# a project entry point sets the default count when the user set none
os.environ.setdefault("OMP_NUM_THREADS", REQUIRED_OMP_THREADS)
construct()
assert_omp_threads()
print(REQUIRED_OMP_THREADS)
"""
        for value, expected in [(None, "4"), ("2", "2"), ("6", "6")]:
            with self.subTest(value=value):
                too_large = (value is not None and RANK_CPUS is not None
                             and int(value) > len(RANK_CPUS))
                if too_large and os.environ.get("COCOA_TEST_RUN"):
                    with self.assertRaisesRegex(
                            RuntimeError, f"Requested {value} OpenMP threads.*with CPUs"):
                        self.run_python(value=value, program=program)
                    continue
                result = self.run_python(value=value, program=program)
                if too_large:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("the rank has only CPUs", result.stderr)
                    continue
                self.assertEqual(
                    result.returncode,
                    0,
                    result.stderr,
                )
                self.assertEqual(result.stdout.strip(), expected)

    def test_invalid_count(self):
        """Check that every entry point rejects a meaningless team size.

        For each invalid value (0, 1, negative, fractional, nan, empty),
        the child calls all three entry points, harness construction,
        the direct assertion, and a test wrapped in own_process, and
        each must raise a ValueError telling the user to choose an
        integer of at least 2, before any test body runs. One thread
        cannot race with itself, so accepting 1 would make a race check
        vacuous.
        """
        # Every public entry point must reject a one-thread race check before the test
        # body runs.
        program = CONSTRUCT + """
from shared_test_units import assert_omp_threads, own_process

@own_process("unused.py")
def isolated(test):
    raise AssertionError("the test body ran")

def isolated_call():
    return isolated(None)

for check in (
    construct,
    assert_omp_threads,
    isolated_call,
):
    try:
        check()
    except ValueError as error:
        assert "choose an integer >= 2" in str(error), str(error)
    else:
        raise AssertionError("the invalid worker count was accepted")
"""
        for value in [
            "0",
            "1",
            "-1",
            "2.5",
            "nan",
            "",
        ]:
            with self.subTest(value=value):
                result = self.run_python(value=value, program=program)
                self.assertEqual(
                    result.returncode,
                    0,
                    result.stderr,
                )

    def test_serial_helpers(self):
        """Check that the serial helper modules import at one thread.

        Plotting, covariance, freeze and redshift-study helpers run in
        report-only scripts where OMP_NUM_THREADS is 1. Importing them
        must not trigger the race-check validation; a stray harness
        import in one of these modules would break every serial script.
        """
        # Plot and freeze helpers must import in a one-thread process because they do no
        # race check.
        program = """
import shared_test_units.covariance_fom_and_checks
import shared_test_units.redshift_checks
import shared_test_units.figures
import shared_test_units.redshift_checks
import shared_test_units.figures
import shared_test_units.freeze
import shared_test_units.suites
"""
        result = self.run_python(value="1", program=program)
        self.assertEqual(
            result.returncode,
            0,
            result.stderr,
        )


# ---------------------------------------------------------------------------
# worker preflight
# ---------------------------------------------------------------------------
# Tests for shared_test_units/worker_process.py, the OpenMP preflight.
#
# What the tested code does in the pipeline
# -----------------------------------------
# Before a long MPI run, the preflight proves that every rank really can
# run its OpenMP team: rank_cpus checks that no OpenMP runtime was loaded
# before the rank's CPU mask was captured (a runtime that started earlier
# pinned its threads to the wrong mask) and that the mask holds enough
# CPUs for the requested team; build_loop compiles a small probe library
# into the run folder, one per launch, so resumed runs keep their own
# probes; and validate reads the per-rank probe results (which CPUs the
# child saw, which cores are exclusive, and the measured CosmoLike and
# CAMB CPU-to-wall ratios) and returns one error per broken rank.
#
# Why these tests exist, and how they work
# ----------------------------------------
# A failed preflight condition does not crash a run, it quietly turns an
# 18-rank allocation into time-sliced noise, and every timing taken
# afterwards lies. The tests feed synthetic /proc/self/maps lines (the
# OpenMP runtimes under their real file names, and a pthreads OpenBLAS
# that must not count as one), synthetic rank rows with one broken field
# each, and a stand-in compiler script, so no cluster, affinity API or
# real compiler is needed. The verdict test pins the exact ratio
# boundary: 4.0 passes for a five-thread team and 3.99999 fails, and a
# NaN ratio fails.
#
# A failure points at rank_cpus, validate or build_loop.


CORE = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("runtime", [
    "libgomp.so.1",
    "libgomp-1234.so.1.0.0",
    "libomp.so.5",
    "libiomp5.so",
])
def test_native_runtime_before_capture(runtime):
    """Check that a preloaded OpenMP runtime is refused, whatever the CPUs.

    The four file names are the GNU, versioned GNU, LLVM and Intel
    OpenMP runtimes as they appear in /proc/self/maps. If one is mapped
    before the rank mask is captured, its thread pool was created under
    the wrong mask, so rank_cpus must raise even though five CPUs are
    available, the message names the libraries that must load later.
    """
    # An OpenMP library loaded before mask capture may pin threads outside the intended
    # rank allocation.
    with pytest.raises(RuntimeError, match="before CosmoLike, CAMB or EE2"):
        rank_cpus(
            maps=f"1000-2000 r-xp 0 01:01 42 /env/lib/{runtime}\n",
            cpus=range(5),
            requested="5",
        )


def test_rank_capacity():
    """Check the capacity rule and the pthreads OpenBLAS exception.

    A pthreads build of OpenBLAS maps a similar library name but owns no
    OpenMP thread pool, so it must not trigger the preload refusal: the
    five-CPU rank passes and returns its mask. The same maps on a
    one-CPU rank must be refused for a five-thread request, naming
    OMP_NUM_THREADS, five threads on one CPU would time-slice.
    """
    # A pthreads OpenBLAS mapping is not an OpenMP runtime and must not trigger a false
    # preflight failure.
    maps = "1000-2000 r-xp 0 01:01 42 /env/lib/libopenblas-0.3.29-pthreads.so"
    cpus = {1, 5, 9, 13, 17}
    assert cpus == rank_cpus(maps=maps, cpus=cpus, requested="5")
    with pytest.raises(RuntimeError, match="OMP_NUM_THREADS=5"):
        rank_cpus(maps=maps, cpus={1}, requested="5")


def _row(rank):
    """Build one healthy rank row: five exclusive cores and passing ratios.

    The ratios imitate the probe's measurement of CPU seconds per wall
    second; 4.6 and 4.0 both clear the five-thread boundary of 4.0, so
    a test breaks exactly the field it wants to see rejected.
    """
    # A disjoint group of five cores represents one rank with a full OpenMP team.
    cpus = list(range(rank * 5, rank * 5 + 5))
    results = {"CosmoLike": {"ratio": 4.6}, "CAMB": {"ratio": 4.0}}
    return dict(
        cpus=cpus,
        cores=[str(cpu) for cpu in cpus],
        child=dict(cpus=cpus.copy(), results=results),
    )


def test_worker_verdict():
    """Check every per-rank verdict with one broken field at a time.

    Eighteen healthy rows pass with no errors. Then five rows each break
    one condition: a child that lost its CPUs, two ranks claiming the
    same exclusive core, a CAMB ratio just under the boundary (3.99999
    against 4.0, the comparison must be exact, not rounded), a NaN
    CosmoLike ratio, and a worker that exited. validate must return
    exactly one error per broken rank, naming the rank and the condition.
    """
    # Break one rank field at a time so the preflight reports each independent placement
    # failure.
    rows = [_row(rank) for rank in range(18)]
    assert not validate(rows=rows, threads=5)
    rows[1]["child"]["cpus"] = [5]
    rows[2]["cores"][0] = "0"
    rows[3]["child"]["results"]["CAMB"]["ratio"] = 3.99999
    rows[4]["child"]["results"]["CosmoLike"]["ratio"] = float("nan")
    rows[5] = {"error": "worker exited"}
    errors = validate(rows=rows, threads=5)
    assert 5 == len(errors)
    for rank, message in enumerate(("child CPUs", "exclusive cores", "CAMB",
                                    "CosmoLike", "worker exited"), start=1):
        assert f"rank {rank} " in errors[rank-1]
        assert message in errors[rank-1]


def test_build_loop_retains_unique_outputs_on_resume(tmp_path):
    """Check probe-file ownership across launches and the failed-build path.

    A stand-in compiler script writes a per-launch marker instead of
    compiling, so this runs on machines without the Linux affinity API.
    Two successful launches must produce two distinct probe libraries in
    the run folder, each holding its own marker (a resumed run must not
    overwrite the first run's probe), and a failing compiler must raise
    without leaving a third file behind.
    """
    # A stand-in compiler writes a different marker per launch. This checks
    # file ownership even on machines without the Linux affinity API.
    compiler = tmp_path / "compiler.py"
    compiler.write_text("""
from pathlib import Path
import sys

output = Path(sys.argv[sys.argv.index("-o") + 1])
output.write_text(sys.argv[1])
if "failed" == sys.argv[1]:
    sys.exit(2)
""")
    directory = tmp_path / "run folder"
    directory.mkdir()
    environment = dict(os.environ)
    program = """
import sys
from shared_test_units.worker_process import build_loop

print(build_loop(directory=sys.argv[1]))
"""

    libraries = []
    for marker in ("first", "resume", "failed"):
        environment["C_COMPILER"] = shlex.join([sys.executable, str(compiler), marker])
        child = run_worker(
            args=[sys.executable, "-c", program, str(directory)],
            cwd=CORE,
            env=environment,
            capture_output=True,
            text=True,
        )
        if "failed" == marker:
            assert 0 != child.returncode
            assert "CalledProcessError" in child.stderr
            break
        assert 0 == child.returncode, child.stderr
        library = Path(child.stdout.strip())
        assert directory == library.parent
        assert library.is_file()
        libraries.append(library)

    assert libraries[0] != libraries[1]
    assert set(libraries) == set(directory.iterdir())
    assert "first" == libraries[0].read_text()
    assert "resume" == libraries[1].read_text()


# ---------------------------------------------------------------------------
# worker process
# ---------------------------------------------------------------------------
# Tests for shared_test_units/worker_process.py, the worker launcher.
#
# What the tested code does in the pipeline
# -----------------------------------------
# run_worker is the suite's one way to start a child process (a worker):
# test drivers use it instead of subprocess.run so that, under MPI on
# Linux, every child starts with its rank's CPU set. A rank is pinned to
# its CPUs through the scheduler affinity mask (the set of CPUs the
# kernel may run a process on); RANK_CPUS captures that mask at import.
# Code inside a worker may narrow its own mask (OpenBLAS pinning, a
# one-CPU phase), and a child launched afterwards must still get the full
# rank mask, then the caller's narrowed mask must be restored, or the
# rest of the rank's work would run on one CPU.
#
# Why these tests exist, and how they work
# ----------------------------------------
# run_worker must behave exactly like subprocess.run for everything else
# (environment, captured output, check=True failures, missing
# executables, timeouts, nesting), so the first test checks those
# semantics on every platform. The Linux-only test runs a fresh
# interpreter (a string-literal program, so no package import can capture
# the test runner's wider mask first), narrows the mask to one CPU, and
# checks after every launch outcome, success, nonzero exit, missing
# executable, timeout, a nested worker, and a fork without exec, that
# the child saw the rank mask and the caller got its narrow mask back.
# The program's own comments walk through those stages.
#
# A failure points at run_worker's mask save and restore logic (or, for
# the first test, at its pass-through of subprocess options).


PROCESS_CORE = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("script", ["worker_process.py", "cost_and_memory.py"])
def test_startup_before_numerical_imports(script):
    """Let rank setup and the memory estimator start before BLAS loads.

    A Fisher driver still has to set thread limits when the wrapper starts.
    A site package imported by the wrapper can initialize BLAS too early.
    """
    # -S omits site-packages and -E ignores PYTHONPATH, where Cocoa keeps
    # NumPy. A fresh interpreter catches imports hidden by the test process.
    command = [sys.executable, "-B", "-S", "-E",
               str(PROCESS_CORE / "shared_test_units" / script)]
    run_worker(args=command + ["--help"], capture_output=True, check=True)


def test_subprocess_semantics(tmp_path):
    """Check that run_worker keeps subprocess.run semantics on every OS.

    The environment reaches the child and captured text output comes back.
    ``check=True`` turns a nonzero exit status into CalledProcessError,
    Python's exception for a child command that failed; its ``returncode``
    identifies the child's status. A missing executable
    raises FileNotFoundError, while a child that exceeds the time limit
    raises TimeoutExpired. A worker can itself launch a worker. Test drivers
    use these distinctions to stop on a failed calculation while retaining
    the child's output as the reason for failure.

    Arguments:
      tmp_path = pytest's private directory for the missing executable path.
    """
    # Pass an explicit environment to prove the wrapper forwards it to Python.
    environment = dict(os.environ)
    environment["COCOA_WORKER_TEST"] = "passed"
    result = run_worker(
        args=[
            sys.executable,
            "-c",
            "import os; print(os.environ['COCOA_WORKER_TEST'])",
        ],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "passed" == result.stdout.strip()

    # Exit status 7 must raise only because check=True requested an exception.
    with pytest.raises(subprocess.CalledProcessError) as failed:
        run_worker(
            args=[sys.executable, "-c", "import sys; sys.exit(7)"],
            check=True,
        )
    assert 7 == failed.value.returncode

    # An absent program fails before any child can return an exit status.
    with pytest.raises(FileNotFoundError):
        run_worker(args=[str(tmp_path / "missing-worker")])

    # A sleeping child is killed when it exceeds the 0.05 s bound.
    with pytest.raises(subprocess.TimeoutExpired):
        run_worker(
            args=[sys.executable, "-c", "import time; time.sleep(5)"],
            timeout=0.05,
        )

    # Run a second launch inside the first child to check nested ownership.
    nested_code = """
import sys
from shared_test_units.worker_process import run_worker
result = run_worker(
    args=[sys.executable, "-c", "print('nested')"],
    capture_output=True,
    text=True,
    check=True,
)
print(result.stdout.strip())
"""
    nested = run_worker(
        args=[sys.executable, "-c", nested_code],
        cwd=PROCESS_CORE,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "nested" == nested.stdout.strip()


@pytest.mark.skipif(
    not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"),
    reason="Linux CPU affinity is unavailable",
)
def test_rank_mask_restored_across_linux_launches(tmp_path):
    """Check the Linux affinity round trip through every launch outcome.

    A fresh interpreter pins itself to two CPUs before importing the
    worker module (so RANK_CPUS captures exactly those two), then
    narrows to one CPU. Every run_worker call after that, successful,
    failing, missing, timed out, and nested, must hand the child the
    two-CPU rank mask and give the caller back its one-CPU mask. A fork
    without exec is different: it has not started a new rank, so its
    children get the narrow mask it inherited. The string-literal child
    program carries the step-by-step comments; this test only requires
    its clean exit.
    """
    if 2 > len(RANK_CPUS):
        pytest.skip("At least two allowed CPUs are needed for the affinity check")

    # The script is a fresh interpreter: no package import can capture the
    # test runner's wider mask before its two-CPU rank assignment.
    program = '''
import json
import os
import subprocess
import sys

rank = sorted(os.sched_getaffinity(0))[:2]
os.sched_setaffinity(0, rank)
os.environ["OMP_NUM_THREADS"] = "2"
from shared_test_units.worker_process import RANK_CPUS, run_worker
assert frozenset(rank) == RANK_CPUS
os.sched_setaffinity(0, {rank[0]})
one = {rank[0]}
mask_code = "import json, os; print(json.dumps(sorted(os.sched_getaffinity(0))))"
command = [sys.executable, "-c", mask_code]

# A reduced child environment cannot hide that the parent is a test rank.
os.environ["COCOA_TEST_RUN"] = "affinity-test"
try:
    run_worker(args=command, env={"OMP_NUM_THREADS": "3"})
except RuntimeError as error:
    assert "Requested 3 OpenMP threads" in str(error)
else:
    raise AssertionError("Three threads were admitted on a two-CPU rank")

fixed = run_worker(args=command, capture_output=True, text=True, check=True)
assert rank == json.loads(fixed.stdout)
assert one == os.sched_getaffinity(0)

try:
    run_worker(args=[sys.executable, "-c", "import sys; sys.exit(7)"], check=True)
except subprocess.CalledProcessError as error:
    assert 7 == error.returncode
else:
    raise AssertionError("The failed child was accepted")
assert one == os.sched_getaffinity(0)

try:
    run_worker(args=[sys.argv[1]])
except FileNotFoundError:
    pass
else:
    raise AssertionError("The missing executable was accepted")
assert one == os.sched_getaffinity(0)

try:
    run_worker(
        args=[sys.executable, "-c", "import time; time.sleep(5)"],
        timeout=0.05,
    )
except subprocess.TimeoutExpired:
    pass
else:
    raise AssertionError("The timed-out child was accepted")
assert one == os.sched_getaffinity(0)

nested_code = """
import json
import os
import sys
from shared_test_units.worker_process import run_worker
both = sorted(os.sched_getaffinity(0))
os.sched_setaffinity(0, {both[0]})
code = "import json, os; print(json.dumps(sorted(os.sched_getaffinity(0))))"
child = run_worker(
    args=[sys.executable, "-c", code],
    capture_output=True,
    text=True,
    check=True,
)
assert both == json.loads(child.stdout)
assert {both[0]} == os.sched_getaffinity(0)
print(json.dumps(both))
"""
nested = run_worker(
    args=[sys.executable, "-c", nested_code],
    capture_output=True,
    text=True,
    check=True,
)
assert rank == json.loads(nested.stdout)
assert one == os.sched_getaffinity(0)

# A fork without exec keeps the narrow mask; it has not started a new rank.
read_end, write_end = os.pipe()
fork_pid = os.fork()
if 0 == fork_pid:
    os.close(read_end)
    try:
        forked = run_worker(
            args=command,
            capture_output=True,
            text=True,
            check=True,
        )
        os.write(write_end, forked.stdout.encode())
        os._exit(0)
    except BaseException as error:
        os.write(write_end, repr(error).encode())
        os._exit(1)
os.close(write_end)
fork_output = os.read(read_end, 4096).decode()
os.close(read_end)
_, fork_status = os.waitpid(fork_pid, 0)
assert os.WIFEXITED(fork_status) and 0 == os.WEXITSTATUS(fork_status), fork_output
assert [rank[0]] == json.loads(fork_output)
assert one == os.sched_getaffinity(0)
print(json.dumps(rank))
'''
    missing = tmp_path / "missing-worker"
    completed = run_worker(
        args=[sys.executable, "-c", program, str(missing)],
        cwd=PROCESS_CORE,
        capture_output=True,
        text=True,
        check=False,
    )
    assert 0 == completed.returncode, completed.stdout + completed.stderr
    assert sorted(RANK_CPUS)[:2] == json.loads(completed.stdout)


def test_outer_thread_count():
    """A timed rank needs one explicit positive OpenMP count before any work."""
    # The rank environment must name a positive team before a worker can claim an OpenMP
    # timing.
    from shared_test_units.worker_process import required_omp_threads

    assert 5 == required_omp_threads(environment={"OMP_NUM_THREADS": "5"})
    for value in ("", "0", "-1", "1.5", "three", "2,4"):
        with pytest.raises(ValueError, match="OMP_NUM_THREADS"):
            required_omp_threads(environment={"OMP_NUM_THREADS": value})
    with pytest.raises(ValueError, match="OMP_NUM_THREADS"):
        required_omp_threads(environment={})


# ---------------------------------------------------------------------------
# shared drivers
# ---------------------------------------------------------------------------
# Catch copied test implementations without restricting survey-specific drivers.


def repeated_implementations(folders):
    """Find substantial matching functions in different surveys.

    Compare executable statements, ignoring comments and docstrings. Small
    bindings and configuration tables are deliberately outside this check.
    A project name in a path or compiled import should not hide a copy.
    """
    # Replace all survey names, including those left in a verbatim copy.
    # Match longer names first because lssty1xdesi itself contains desi.
    names = {folder.parents[1].name for folder in folders}
    surveys = sorted(names, key=len, reverse=True)
    seen = {}
    duplicates = []
    for folder in folders:
        for path in sorted(folder.glob("*.py")):
            tree = ast.parse(path.read_text(), filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, ast.FunctionDef):
                    continue
                if ast.get_docstring(node, clean=False) is not None:
                    node.body = node.body[1:]
                # Count statements, not raw lines. A multiline call to a
                # shared suite is still just one statement.
                statements = sum(isinstance(part, ast.stmt) for part in ast.walk(node)) - 1
                if statements < 30:
                    continue
                source = ast.unparse(node)
                for name in surveys:
                    source = source.replace(name, "SURVEY")
                earlier = seen.get(source)
                if earlier is None:
                    seen[source] = path
                elif earlier.parents[2] != folder.parents[1]:
                    duplicates.append(f"{node.name} in {earlier} and {path}")
    return duplicates


def test_shared_drivers_compare_surveys_not_probe_folders(tmp_path):
    """Allow reuse within one survey and detect renamed or verbatim copies."""
    first = tmp_path / "roman_real/tests/data_vector"
    sibling = tmp_path / "roman_real/tests/covariance"
    second = tmp_path / "roman_kl/tests/data_vector"
    for folder in (first, sibling, second):
        folder.mkdir(parents=True)

    # Reach the guard's 30-statement threshold with a survey-specific import.
    source = "def check():\n    import cosmolike_roman_real_interface\n"
    source += "    calculate()\n"*29
    for folder in (first, sibling):
        (folder / "run.py").write_text(source)
    assert [] == repeated_implementations(folders=[first, sibling])

    for copy in (source, source.replace("roman_real", "roman_kl")):
        (second / "run.py").write_text(copy)
        assert 1 == len(repeated_implementations(folders=[first, second]))


def test_shared_survey_drivers(pytestconfig):
    """Check the installed two-point surveys during a cross-project audit."""
    # Compare across surveys. A single survey can legitimately have two
    # independent drivers with some identical operations.
    root = Path(__file__).resolve().parents[5]
    folders = []
    for project in launch_projects(root=root, pytestconfig=pytestconfig):
        if (project / "tests/survey_test_settings.py").is_file():
            folders.append(project / "tests/data_vector")
            folders.append(project / "tests/covariance")
    if len(folders) <= 2:
        pytest.skip("Cross-survey comparison needs at least two surveys")
    duplicates = repeated_implementations(folders)
    assert not duplicates, (
        "Share the copied test logic in shared_test_units\n"
        + "\n".join(duplicates)
    )


# ---------------------------------------------------------------------------
# interpreter guard
# ---------------------------------------------------------------------------
# Refuse a test driver that launches the Conda interpreter directly.
#
# Cocoa runs Python from the .local virtual environment that start_cocoa.sh
# activates: the environment variable VIRTUAL_ENV names it, and `python` on
# the PATH is its interpreter ($VIRTUAL_ENV/bin/python). That interpreter
# finds Cobaya and the other packages Cocoa installs into .local. The Conda
# interpreter ($CONDA_PREFIX/bin/python) is the same Python program but does
# not read .local, so a script launched with it fails to import Cobaya (for
# example "No module named 'cobaya.yaml'").
#
# The check reads every *.sh, *.sbatch and *.py file in shared_test_units/
# and the selected projects' tests/ and scripts/ directories. A standalone
# core audit covers all participating projects. The check ignores run folders
# under chains/ and fails on any line that launches the Conda interpreter:
#   - a path built from CONDA_PREFIX: $CONDA_PREFIX/bin/python,
#     ${CONDA_PREFIX}/bin/python3, os.environ["CONDA_PREFIX"] +
#     "/bin/python", os.path.join(..."CONDA_PREFIX"..., "bin", "python");
#   - an absolute path into a Conda installation or environment, such as
#     /home/me/miniforge3/envs/cocoa/bin/python3;
#   - conda run ... python.
# Allowed: python or python3 (after start_cocoa.sh they are the venv's),
# ${PYTHON3}, $VIRTUAL_ENV/bin/python*, ${ROOTDIR}/.local/bin/python*, and
# other programs of the Conda environment such as $CONDA_PREFIX/bin/mpirun.
#
# The check compares the text of each line and never resolves a path:
# $ROOTDIR/.local/bin/python3.11 is a symbolic link to the Conda
# python3.11, so a resolved path would flag the venv itself. It is a text
# search, not a proof: a path assembled across several lines is not seen.
#
# Run this file with pytest from the activated Cocoa environment.


# The file types that launch Python: shell scripts, SLURM scripts, Python.
SCANNED_SUFFIXES = (".sh", ".sbatch", ".py")
# A line launches the Conda interpreter when it matches one of three
# forms (python3 and python3.11 match too: each pattern stops at
# "python"):
#   1. CONDA_PREFIX and, after it on the same line, the text bin/python
#      or the two path parts "bin" and "python" (an os.path.join);
#   2. an absolute path into a Conda installation (miniforge, miniconda,
#      anaconda, mambaforge, micromamba, optionally /envs/<name>) or into
#      any .../envs/<name>/bin/python;
#   3. conda run followed by python.
CONDA_PYTHON = re.compile(
    r"CONDA_PREFIX.*(bin/python|[\"']bin[\"']\s*,\s*[\"']python)"
    r"|/(mini(forge|conda)\d*|anaconda\d*|mambaforge|micromamba)"
    r"(/envs/[^/\s\"']+)?/bin/python"
    r"|/envs/[^/\s\"']+/bin/python"
    r"|\bconda\s+run\b.*\bpython"
)
# The message of a failure.
ADVICE = (
    "Cocoa runs Python from the .local virtual environment that "
    "start_cocoa.sh activates: use python or $VIRTUAL_ENV/bin/python"
)


def _cocoa_root():
    """Return the Cocoa folder, six parent entries above this file.

    This file is Cocoa/external_modules/code/cosmolike_core/
    shared_test_units/tests/test_workers_and_distribution.py.

    Returns:
      the Cocoa folder (Path).
    """
    # Count from tests/ at index zero. Index five is the Cocoa directory.
    return Path(__file__).resolve().parents[5]


def conda_interpreter_lines(
    root,  # the Cocoa folder
    projects,  # survey folders selected for this run
):
    """Return every line that launches the Conda interpreter.

    Arguments:
      root     = the Cocoa folder or a temporary copy of its layout.
      projects = project folders to check alongside the shared tests.

    Returns:
      list of "relative/path:line: text" entries, in sorted file order;
      empty when no scanned file names the Conda interpreter. This file
      itself is not read: its documentation quotes the forbidden paths.
    """
    found = []
    this_file = Path(__file__).resolve()
    files = set()
    folders = [root / "external_modules/code/cosmolike_core/shared_test_units"]
    for project in projects:
        folders.extend([project / "tests", project / "scripts"])
    for folder in folders:
        for path in sorted(folder.rglob("*")):
            parts = path.relative_to(root).parts
            # Run outputs and bytecode caches are not sources.
            if "chains" in parts or "__pycache__" in parts:
                continue
            if path.suffix in SCANNED_SUFFIXES and path.is_file():
                files.add(path)
    for path in sorted(files):
        if path.resolve() == this_file:
            continue
        text = path.read_text(errors="replace")
        # splitlines() gives the lines without their newline characters;
        # enumerate(..., start=1) numbers them from 1, as editors do
        for number, line in enumerate(text.splitlines(), start=1):
            if CONDA_PYTHON.search(line):
                relative = path.relative_to(root)
                found.append(f"{relative}:{number}: {line.strip()}")
    return found


def test_no_conda_interpreter_launch(pytestconfig):
    """No scanned script launches $CONDA_PREFIX/bin/python."""
    # A test runner must use Cocoa’s local environment or it may import different
    # numerical libraries.
    root = _cocoa_root()
    projects = launch_projects(root=root, pytestconfig=pytestconfig)
    found = conda_interpreter_lines(root=root, projects=projects)
    assert [] == found, ADVICE + ":\n  " + "\n  ".join(found)


def test_guard_can_fail(tmp_path):
    """The search finds the forbidden forms and leaves mpirun alone."""
    # These forbidden command forms prove the source scanner can detect a real Conda
    # launch.
    folder = tmp_path / "projects" / "toy" / "tests"
    folder.mkdir(parents=True)
    (folder / "run.sh").write_text(
        'mpirun="$CONDA_PREFIX/bin/mpirun"\n'
        'python="$CONDA_PREFIX/bin/python"\n'
        '"${CONDA_PREFIX}"/bin/python3 -m pytest\n'
        'python="${VIRTUAL_ENV}/bin/python"\n'
        '/home/me/miniforge3/envs/cocoa/bin/python3.11 script.py\n'
        'conda run -n cocoa python script.py\n'
        '"${ROOTDIR}/.local/bin/python3.11" script.py\n'
        '"${PYTHON3}" -m pip --version\n'
        'python3 -m pytest\n'
    )
    (folder / "launch.py").write_text(
        'import os\n'
        'a = os.environ["CONDA_PREFIX"] + "/bin/python"\n'
        'b = os.path.join(os.environ["CONDA_PREFIX"], "bin", "python3")\n'
    )
    found = conda_interpreter_lines(root=tmp_path, projects=[folder.parent])
    lines = []
    for entry in found:
        lines.append(entry.split(": ", 1)[0])
    assert [
        "projects/toy/tests/launch.py:2",
        "projects/toy/tests/launch.py:3",
        "projects/toy/tests/run.sh:2",
        "projects/toy/tests/run.sh:3",
        "projects/toy/tests/run.sh:5",
        "projects/toy/tests/run.sh:6",
    ] == lines


# Select the project sources that belong to a Cocoa launch check.


def project_folders(
    root,  # Cocoa folder
    paths,  # run folder, YAML folder and pytest selectors
):
    """Return the projects under test, or all installed projects for a core audit.

    A survey run can select only shared unit tests. Its run or YAML folder
    still identifies the survey. Standalone project tests can instead name
    their files on the pytest command line. Check all named projects.
    """
    projects = root / "projects"
    selected = set()
    for path in paths:
        if not path:
            continue
        # A pytest node ID can include ::Class::test after the filename.
        target = Path(path.split("::", 1)[0]).resolve()
        if target.is_relative_to(projects):
            parts = target.relative_to(projects).parts
            if parts and (projects / parts[0]).is_dir():
                selected.add(projects / parts[0])
    if not selected and projects.is_dir():
        selected.update(projects.iterdir())

    folders = []
    for project in sorted(selected):
        if project.is_dir():
            folders.append(project)
    return folders


def launch_projects(
    root,  # Cocoa folder
    pytestconfig,  # command-line selectors supplied by pytest
):
    """Find the projects selected by this runner and its pytest command."""
    paths = list(pytestconfig.args)
    paths.append(os.environ.get("COCOA_TEST_RUN"))
    paths.append(os.environ.get("COCOA_TEST_YAMLS"))
    return project_folders(root=root, paths=paths)


# Keep subprocess creation in one place so new tests inherit rank affinity.


SHARED = Path(__file__).resolve().parents[1]
COCOA = SHARED.parents[3]


def violations(source):
    """Return launch line numbers, including calls through imported aliases.

    Git revision lookups read text only. The refusal check forks without
    launching another interpreter. The parent may already have used OpenMP.
    """
    tree = ast.parse(source)
    modules = {"subprocess"}
    direct = {"Popen": "Popen"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for name in node.names:
                if "subprocess" == name.name:
                    modules.add(name.asname or name.name)
        elif isinstance(node, ast.ImportFrom) and "subprocess" == node.module:
            for name in node.names:
                direct[name.asname or name.name] = name.name

    # Search inside string literals for embedded worker programs. Check
    # ordinary calls below so the explicit git exception still applies.
    pattern = re.compile(
        r"\b(?:subprocess\s*\.\s*(?:run|Popen|call|check_call|check_output)|Popen)\s*\("
    )
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if pattern.search(node.value):
                bad.append(node.lineno)
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if isinstance(fn, ast.Name):
            method = direct.get(fn.id)
        elif isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id in modules:
            method = fn.attr
        else:
            continue
        if "check_output" == method:
            command = node.args[0] if node.args else None
            for option in node.keywords:
                if "args" == option.arg:
                    command = option.value
            if isinstance(command, (ast.List, ast.Tuple)) and command.elts:
                first = command.elts[0]
                if isinstance(first, ast.Constant) and "git" == first.value:
                    continue
        if method in ("run", "Popen", "call", "check_call", "check_output"):
            bad.append(node.lineno)
    return sorted(set(bad))


def test_no_direct_launch(pytestconfig):
    """Check the shared tests and the surveys selected for this run."""
    roots = [SHARED]
    for project in launch_projects(root=COCOA, pytestconfig=pytestconfig):
        if (project / "tests").is_dir():
            roots.append(project / "tests")

    problems = []
    for folder in roots:
        for path in sorted(folder.rglob("*.py")):
            if path == SHARED / "worker_process.py":
                continue
            for line in violations(source=path.read_text(encoding="utf-8")):
                problems.append(f"{path.relative_to(COCOA)}:{line}")
    assert not problems, "Use shared_test_units.worker_process.run_worker in\n" + "\n".join(problems)


def test_project_run_and_core_audit(tmp_path):
    """An unrelated checkout is checked only if selected or running a full audit."""
    active = tmp_path / "projects" / "active"
    other = tmp_path / "projects" / "other"
    run = active / "chains" / "data_vector_tests" / "123"
    run.mkdir(parents=True)
    other.mkdir()
    selector = str(other / "tests/test_check.py") + "::test_example"
    assert [active] == project_folders(root=tmp_path, paths=[str(run)])
    assert [active] == project_folders(root=tmp_path, paths=[str(run / "yamls")])
    assert [other] == project_folders(root=tmp_path, paths=[selector])
    assert [active, other] == project_folders(root=tmp_path, paths=[str(run), selector])
    assert [active, other] == project_folders(root=tmp_path, paths=[])


def test_launch_detection():
    """Exercise the guard even when every production launch is correct."""
    assert [1] == violations("subprocess." + "run(cmd)")
    assert [2] == violations("import subprocess as sp\nsp." + "Po" + "pen(cmd)")
    assert [2] == violations("from subprocess import run as start\nstart(cmd)")
    assert [] == violations("subprocess." + "check_output(['git', 'rev-parse', 'HEAD'])")
    assert [1] == violations("subprocess." + "check_output(['python', 'test.py'])")
    for method in ("run", "Popen", "call", "check_call", "check_output"):
        assert [1] == violations(f"code = 'subprocess.{method}(command)'")
    assert [] == violations("os.fork()\nrun_worker(args=command)")


if "__main__" == __name__:
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
