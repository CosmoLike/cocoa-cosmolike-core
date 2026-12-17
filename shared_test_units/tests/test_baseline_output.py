"""Tests for the baseline-YAML check of shared_test_units/baseline_yamls.py.

What the tested code does in the pipeline
-----------------------------------------
Each project keeps baseline copies of its example yamls under
tests/baseline_yamls/: the configurations its frozen references and
benchmarks were computed with. check_baseline_yamls reads every copy
through the ordinary yaml path and verifies the pinning rules — every
likelihood setting the class yaml declares must appear explicitly, and
the CAMB block must carry the required standards (halofit_version
mead2020, nnu and standard_neutrino_neff 3.046) and every pinned CAMB
control. baseline_main renders the result in the shared terminal format
("N checked, P passed, F failed" plus one FAIL line per file) and
returns the process status.

Why these tests exist, and how they work
----------------------------------------
An unpinned setting in a baseline silently drifts with the code default
(golden rule 11), and a miscounted summary hides a failure in a long
run. The tests write small real files — one good copy, one copy with
three separate problems, one missing, one unparseable — and check that
each file counts once however many settings fail, that every problem is
named with its observed and expected values, that a complete copy
passes without a per-file success line, and that a difference between
the baseline and the project's live example is a report, not a failure
(the live example may legitimately move ahead of the baseline).

A failure points at check_baseline_yamls or baseline_main.
"""

from types import SimpleNamespace

from shared_test_units.baseline_yamls import baseline_main, check_baseline_yamls


def test_baseline_check_counts_files_and_lists_reasons(tmp_path, capsys):
    """Check the per-file counting and the named reasons.

    The bad copy carries three independent problems (a missing explicit
    likelihood setting, nnu at CAMB's own default 3.044 instead of
    3.046, and a missing CAMB kmax pin); it must still count as one
    failed file, with all three reasons in its message. A missing file
    and an unparseable one fail with their own reasons, the unparseable
    one also noted as skipped in the report. The summary line must read
    4 checked, 1 passed, 3 failed, and the exit status must be nonzero.

    Arguments:
      tmp_path = temporary project folder.
      capsys = pytest's capture of the command output.
    """
    tests = tmp_path / "tests"
    copies = tests / "baseline_yamls"
    copies.mkdir(parents=True)
    classes = tmp_path / "likelihood"
    classes.mkdir()
    (classes / "survey.yaml").write_text("integration_accuracy: 1\n")
    good = """likelihood: {survey: {integration_accuracy: 1}}
theory:
  camb:
    extra_args:
      halofit_version: mead2020
      nnu: 3.046
      standard_neutrino_neff: 3.046
      AccuracyBoost: 1
      k_per_logint: 10
      kmax: 10
"""
    (copies / "good.yaml").write_text(good)
    bad = good.replace("integration_accuracy: 1", "other_setting: 1")
    bad = bad.replace("nnu: 3.046", "nnu: 3.044")
    bad = bad.replace("kmax: 10\n", "")
    (copies / "bad.yaml").write_text(bad)
    (copies / "invalid.yaml").write_text("likelihood: [\n")
    (tmp_path / "invalid.yaml").write_text("likelihood: {}\n")
    project = SimpleNamespace(
        TESTS_DIR=str(tests),
        BASELINE_YAMLS=(
            "good.yaml",
            "bad.yaml",
            "missing.yaml",
            "invalid.yaml",
        ),
    )

    problems = check_baseline_yamls(u=project)
    assert 3 == len(problems)
    assert problems[0].startswith("bad.yaml: ")
    assert "Missing explicit likelihood setting: integration_accuracy" in problems[0]
    assert "CAMB nnu = 3.044, expected 3.046" in problems[0]
    assert "Missing explicit CAMB setting: kmax" in problems[0]
    assert problems[1].startswith("missing.yaml: baseline YAML is missing")
    assert problems[2].startswith("invalid.yaml: invalid baseline YAML")

    status = baseline_main(u=project, argv=["--check-baseline-yamls"])
    output = capsys.readouterr().out.splitlines()
    assert 1 == status
    assert output[0] == "Baseline YAMLs    4 checked, 1 passed, 3 failed"
    failures = [line for line in output if line.startswith("FAIL  ")]
    assert 3 == len(failures)
    assert failures[0].startswith("FAIL  bad.yaml: ")
    assert failures[1].startswith("FAIL  missing.yaml: ")
    assert failures[2].startswith("FAIL  invalid.yaml: ")
    assert any(line.startswith("baseline report: invalid.yaml skipped (invalid YAML:")
               for line in output)


def test_baseline_check_passes_complete_copy(tmp_path, capsys):
    """Check the passing path: zero status and no per-file success line.

    A complete copy passes with the summary counting it once; individual
    success lines are deliberately omitted (the terminal rules print
    failures, not successes), so the test asserts no FAIL line and a
    zero exit status.

    Arguments:
      tmp_path = temporary project folder.
      capsys = pytest's capture of the command output.
    """
    tests = tmp_path / "tests"
    copies = tests / "baseline_yamls"
    copies.mkdir(parents=True)
    (copies / "complete.yaml").write_text("likelihood: {}\n")
    project = SimpleNamespace(
        TESTS_DIR=str(tests),
        BASELINE_YAMLS=("complete.yaml",),
    )

    status = baseline_main(u=project, argv=["--check-baseline-yamls"])
    output = capsys.readouterr().out.splitlines()
    assert 0 == status
    assert output[0] == "Baseline YAMLs    1 checked, 1 passed, 0 failed"
    assert not any(line.startswith("FAIL  ") for line in output)


def test_example_difference_remains_report_only(tmp_path, capsys):
    """Check that example drift is a report, never a failure.

    The project's live example differs from the baseline copy in one
    params value. The baseline itself is still valid, so the check must
    pass with status zero while the report names the differing block and
    counts the differing settings — the reader decides whether the
    baseline needs refreshing, the check does not decide for them.

    Arguments:
      tmp_path = temporary project folder.
      capsys = pytest's capture of the command output.
    """
    tests = tmp_path / "tests"
    copies = tests / "baseline_yamls"
    copies.mkdir(parents=True)
    (copies / "example.yaml").write_text("likelihood: {}\nparams: {x: 1}\n")
    (tmp_path / "example.yaml").write_text("likelihood: {}\nparams: {x: 2}\n")
    project = SimpleNamespace(
        TESTS_DIR=str(tests),
        BASELINE_YAMLS=("example.yaml",),
    )

    status = baseline_main(u=project, argv=["--check-baseline-yamls"])
    output = capsys.readouterr().out.splitlines()
    assert 0 == status
    assert output[0] == "Baseline YAMLs    1 checked, 1 passed, 0 failed"
    difference = (
        "baseline report: example.yaml: params: (block): example 'differs', "
        "baseline 'differs'"
    )
    assert difference in output
    assert "baseline report: 1 setting(s) differ" in output
