"""Check the joint refinement's place in each survey accuracy run.

The check reads the scripts that the runs source. It does not start a model.
Run it with ``python -m pytest shared_test_units/tests/test_joint_sequence.py``.
"""

from pathlib import Path
import re

import pytest

from cocoa_launch_scope import launch_projects


COCOA = Path(__file__).resolve().parents[5]


def _shell_code(source):
    """Return shell commands without standalone comment lines.

    A comment can quote an obsolete step, so counting it as an operation
    would let this sequence check pass after the real call moves. Newlines
    remain available to distinguish commands and stage boundaries.

    Arguments:
      source = shell script text.

    Returns:
      str of the script's non-comment lines, including blank lines.
    """
    lines = []
    for line in source.splitlines():
        if not line.lstrip().startswith("#"):
            lines.append(line)
    return "\n".join(lines)


def test_joint_follows_final_mcmc_selections(pytestconfig):
    """Check selected runners and the shared step before any model runs.

    The three grid runners apply four controls to both probes. The other
    four runners apply their ordinary survey group. Every project sources
    the same helper once at the end of Stage 2; that helper restores normal
    OpenMP threads and verifies a completed record before skipping it.

    Arguments:
      pytestconfig = pytest's command-line selectors and run environment.

    Returns:
      None; pytest reports an assertion if a shell sequence changes.
    """
    selected = launch_projects(root=COCOA, pytestconfig=pytestconfig)
    projects = []
    for project in selected:
        if (project / "tests/data_vector/nonlimber_joint_refinement.py").is_file():
            projects.append(project)
    if not projects:
        pytest.skip("No participating survey is selected or installed")

    source_command = (
        'source "${CORE_DIR:?}/shared_test_units/run_joint_refinement.sh" '
        '|| return 1'
    )
    for project in projects:
        runner_path = project / "tests/data_vector/run_numerical_accuracy.sh"
        assert runner_path.is_file(), f"Missing accuracy runner: {runner_path}"
        runner = _shell_code(runner_path.read_text(encoding="utf-8"))

        if "run_step nonlimber_boost_default " in runner:
            stage2_heading = 'if begin_stage 2 "selections"; then'
        else:
            stage2_heading = (
                'if begin_stage 2 "integration and projection accuracy"; then'
            )
        stage2_start = runner.index(stage2_heading)
        stage4_start = runner.index('if begin_stage 4 "N-random-models check"; then')
        stage2_end = runner.rfind("\nfi\n", stage2_start, stage4_start)
        assert stage2_start < stage2_end < stage4_start, project.name
        stage2 = runner[stage2_start:stage2_end]

        assert 1 == runner.count(source_command), project.name
        assert 1 == stage2.count(source_command), project.name
        assert "run_step nonlimber_joint" not in runner, project.name
        source_position = stage2.index(source_command)
        after_source = stage2[source_position + len(source_command):]
        assert not after_source.strip(), (
            f"{project.name}: the joint step must close Stage 2"
        )

        if "run_step nonlimber_boost_default " in runner:
            grid_start = stage2.index(
                "for EFFECT in pk_z pk_k lensing_efficiency fastpt; do"
            )
            grid_end = stage2.index("\n  done", grid_start)
            grid_loop = stage2[grid_start:grid_end]
            assert "for PROBE in shear 3x2pt; do" in grid_loop
            grid_default = 'run_step "grid_default_${EFFECT:?}_${PROBE:?}"'
            assert 1 == grid_loop.count(grid_default), project.name
            assert grid_loop.index(grid_default) < grid_loop.index("\n    done")

            required_steps = (
                "run_step nonlimber_default",
                'run_step "integration_default_${PROBE:?}"',
                "run_step nonlimber_boost_default",
                grid_default,
                "run_step grid_install",
                "run_step grid_plot",
            )
        else:
            ordinary_group = 'GROUP="ordinary"'
            ordinary_apply = 'run_step "apply_${GROUP:?}"'
            assert 1 == stage2.count(ordinary_group), project.name
            assert 1 == stage2.count(ordinary_apply), project.name
            assert stage2.index(ordinary_group) < stage2.index(ordinary_apply)
            required_steps = (
                ordinary_group,
                'run_step "accuracy_${PROBE:?}"',
                ordinary_apply,
            )

        previous = -1
        for command in required_steps:
            assert 1 == stage2.count(command), (
                f"{project.name}: expected one Stage 2 command: {command}"
            )
            position = stage2.index(command)
            assert previous < position < source_position, (
                f"{project.name}: Stage 2 command is out of order: {command}"
            )
            previous = position

    helper_path = COCOA / (
        "external_modules/code/cosmolike_core/shared_test_units/"
        "run_joint_refinement.sh"
    )
    assert helper_path.is_file(), f"Missing sourced joint step: {helper_path}"
    helper = _shell_code(helper_path.read_text(encoding="utf-8"))
    joint_calls = list(
        re.finditer(r"^[ \t]*run_step nonlimber_joint\b", helper, re.M)
    )
    assert 1 == len(joint_calls), "The shared step must run the joint diagnostic once"
    joint_start = joint_calls[0].start()
    assignments = re.findall(
        r"^[ \t]*STEP_THREADS=([^\n]+)", helper[:joint_start], re.M
    )
    assert assignments and '"${THREADS:?}"' == assignments[-1]
    resume_start = helper.find("if step_done nonlimber_joint; then")
    record_check = helper.find("--check-record")
    assert 0 <= resume_start < record_check < joint_start
    resume_block = helper[resume_start:joint_start]
    assert "step_environment" in resume_block
    assert '"${PYTHON:?}" "${CORE_DIR:?}/shared_test_units/rank_entry.py"' in resume_block
    assert "if ! (" in resume_block
    assert "printf 'nonlimber_joint 0\\n' >> \"${PROGRESS:?}\"" in resume_block
    assert 2 == helper.count('"${DATA_VECTOR_DIR:?}/nonlimber_joint_refinement.py"')
    assert "--mpi" in helper[joint_start:]
