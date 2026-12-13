"""Check the baseline YAML summary and file-level failures with temporary files."""

from types import SimpleNamespace

from shared_test_units.baseline_yamls import baseline_main, check_baseline_yamls


def test_baseline_check_counts_files_and_lists_reasons(tmp_path, capsys):
    """Each copy contributes one result even when several settings are wrong.

    The class and baseline YAMLs are ordinary files, so the check follows
    the same read path as a project run.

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
    """A complete baseline receives one pass and no individual success line.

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
    """A changed example is reported but does not fail its baseline copy.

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
