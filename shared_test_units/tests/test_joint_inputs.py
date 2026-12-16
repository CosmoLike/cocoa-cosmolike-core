"""Check the joint refinement's saved-input identity and publication guard.

Small resolved configurations stand in for the ordinary N-models example.
The records contain a real temporary NumPy archive and summary text, so
these checks run without Cobaya, CAMB or a compiled likelihood.
"""

from copy import deepcopy
import json

import numpy as np
import pytest

from shared_test_units.nonlimber_joint import (
    JOINT_ROWS,
    JointRefinement,
    RECORD_NAME,
    check_record,
    joint_inputs,
    require_current_record,
    resolve_settings,
    setting_names,
    sha256_of_file,
)


def _experiment(tmp_path):
    """Return independent resolved inputs, points and projection settings.

    The values represent an ordinary 3x2pt CAMB example after Stage 2 has
    selected its native cap, local multipliers and redshift grid.

    Arguments:
      tmp_path = pytest's private directory for the synthetic Cocoa root.

    Returns:
      study, inputs, points, groups, cocoa_root for joint_inputs.
    """
    cocoa_root = tmp_path / "Cocoa"
    native = {
        "integration_accuracy": 0,
        "accuracyboost": 1.0,
        "lmax_nonlimber": 225,
        "nonlimber_tolerance_gg": 0.001,
        "nonlimber_tolerance_gs": 0.0002,
        "nonlimber_accuracyboost": 4.0,
        "nonlimber_lowrank_gg": 0,
        "adopt_limber_gg": 0,
        "adopt_limber_gs": 0,
        "internal_accuracyboost": 1.0,
        "pk_z_refinement": 2,
        "integration_accuracy_gs": 1,
        "nonlimber_zmax": 1.5,
        "data_file": str(cocoa_root / "projects/toy/data/vector.txt"),
    }
    camb = {
        "halofit_version": "mead2020",
        "nnu": 3.046,
        "standard_neutrino_neff": 3.046,
        "AccuracyBoost": 1.2,
        "k_per_logint": 20,
        "kmax": 10.0,
    }
    inputs = {
        "example": "evaluate2",
        "likelihood": "toy.combo_3x2pt",
        "info": {
            "likelihood": {"toy.combo_3x2pt": native},
            "theory": {"camb": {"extra_args": camb, "stop_at_error": True}},
            "params": {"omegam": {"prior": {"min": 0.2, "max": 0.475}}},
            "prior": {"amplitude_box": "As_1e9 < 3.0"},
        },
    }
    study = JointRefinement(
        project="toy",
        probe="3x2pt",
        space="real",
        sizes_getter="sizes",
        blocks=("ss", "gs", "gg"),
        split=("gs", "gg"),
        projection={
            "nonlimber_lowrank_gg": 0,
            "adopt_limber_gg": 0,
            "adopt_limber_gs": 0,
        },
    )
    points = [
        {"omegam": 0.30, "As_1e9": 2.1},
        {"omegam": 0.42, "As_1e9": 1.9},
        {"omegam": 0.474, "As_1e9": 2.0},
    ]
    groups = ["drawn", "held", "targeted"]
    return study, inputs, points, groups, cocoa_root


def _identity(study, inputs, points, groups, cocoa_root):
    """Compute the guard identity from one synthetic numerical experiment.

    Arguments:
      study      = projection declaration.
      inputs     = resolved Cobaya-like dictionary.
      points     = ordered sampled coordinates.
      groups     = one category per point.
      cocoa_root = root replaced with the portable path marker.

    Returns:
      the joint_inputs dictionary.
    """
    return joint_inputs(
        study=study,
        inputs=inputs,
        points=points,
        groups=groups,
        cocoa_root=cocoa_root,
    )


def _record(tmp_path, expected, camb):
    """Write a minimal valid triple of joint records under tmp_path.

    Arguments:
      tmp_path = record directory.
      expected = identity of the resolved inputs.
      camb     = checked CAMB options of the ordinary example.

    Returns:
      JSON path and mutable record dictionary, for corruption cases.
    """
    base = tmp_path / RECORD_NAME
    archive = base.with_suffix(".npz")
    np.savez(archive, row1_candidate=np.array([1.0, 2.0]))
    table = base.with_suffix(".txt")
    table.write_text("# synthetic joint scores\n", encoding="utf-8")
    controls = expected["controls"]
    evaluated = resolve_settings(mcmc=controls)
    names = setting_names(mcmc=controls)
    scores = []
    for index, group in enumerate(("drawn", "held", "targeted"), start=1):
        scores.append({
            "row": index,
            "group": group,
            "scores": {label: 0.01 for label, _, _ in JOINT_ROWS},
        })
    record = {
        "joint_quadrature_and_cap": {"scores": scores},
        "sources": {
            "joint_inputs": expected,
            "table_sha256": sha256_of_file(table),
        },
        "settings": {
            "likelihood_read_back": controls,
            "candidate": evaluated[names["candidate"]],
            "reference": evaluated[names["reference"]],
            "evaluated": evaluated,
            "camb": dict(camb, **{"N_eff applied": camb["nnu"]}),
        },
        "score_vectors": {"sha256": sha256_of_file(archive)},
    }
    json_path = base.with_suffix(".json")
    json_path.write_text(json.dumps(record), encoding="utf-8")
    return json_path, record


def test_joint_identity_tracks_final_numerical_inputs(tmp_path):
    """Cap, boost, local grids, CAMB, physics and point order enter identity."""
    study, inputs, points, groups, cocoa_root = _experiment(tmp_path)
    baseline = _identity(study, inputs, points, groups, cocoa_root)
    camb = inputs["info"]["theory"]["camb"]["extra_args"]
    _record(tmp_path, baseline, camb)
    assert baseline["controls"]["lmax_nonlimber"] == 225
    assert baseline["controls"]["pk_z_refinement"] == 2
    assert baseline["controls"]["integration_accuracy_gs"] == 1

    changes = (
        ("lmax_nonlimber", 150, "controls"),
        ("nonlimber_accuracyboost", 5.0, "controls"),
        ("internal_accuracyboost", 1.5, "controls"),
        ("pk_z_refinement", 3, "controls"),
        ("integration_accuracy_gs", 2, "controls"),
        ("nonlimber_zmax", 1.8, "controls"),
    )
    for key, value, changed_field in changes:
        changed_inputs = deepcopy(inputs)
        changed_inputs["info"]["likelihood"]["toy.combo_3x2pt"][key] = value
        changed = _identity(study, changed_inputs, points, groups, cocoa_root)
        assert changed[changed_field] != baseline[changed_field], key
        assert changed["likelihood_sha256"] != baseline["likelihood_sha256"], key
        with pytest.raises(ValueError, match="joint inputs changed"):
            check_record(output_dir=tmp_path, expected=changed, camb=camb)

    changed_inputs = deepcopy(inputs)
    changed_inputs["info"]["theory"]["camb"]["extra_args"]["AccuracyBoost"] = 1.5
    changed = _identity(study, changed_inputs, points, groups, cocoa_root)
    assert changed["camb_sha256"] != baseline["camb_sha256"]
    with pytest.raises(ValueError, match="camb_sha256"):
        check_record(output_dir=tmp_path, expected=changed, camb=camb)

    changed_inputs = deepcopy(inputs)
    changed_inputs["info"]["params"]["omegam"]["prior"]["max"] = 0.47
    changed = _identity(study, changed_inputs, points, groups, cocoa_root)
    assert changed["physics_sha256"] != baseline["physics_sha256"]
    with pytest.raises(ValueError, match="physics_sha256"):
        check_record(output_dir=tmp_path, expected=changed, camb=camb)

    reordered = _identity(study, inputs, points[::-1], groups[::-1], cocoa_root)
    assert reordered["points_sha256"] != baseline["points_sha256"]
    assert reordered["groups_sha256"] != baseline["groups_sha256"]
    with pytest.raises(ValueError, match="points_sha256"):
        check_record(output_dir=tmp_path, expected=reordered, camb=camb)

    shortened = _identity(study, inputs, points[:-1], groups[:-1], cocoa_root)
    assert shortened["points_sha256"] != baseline["points_sha256"]
    assert shortened["groups_sha256"] != baseline["groups_sha256"]
    with pytest.raises(ValueError, match="points_sha256"):
        check_record(output_dir=tmp_path, expected=shortened, camb=camb)


def test_joint_identity_refuses_different_projection(tmp_path):
    """A changed projection switch cannot label an ordinary joint record."""
    study, inputs, points, groups, cocoa_root = _experiment(tmp_path)
    inputs["info"]["likelihood"]["toy.combo_3x2pt"]["adopt_limber_gs"] = 1
    with pytest.raises(ValueError, match="adopt_limber_gs"):
        _identity(study, inputs, points, groups, cocoa_root)


def test_record_accepts_unchanged_inputs_and_refuses_stale_counts(tmp_path):
    """A complete record passes; a different point or group count fails."""
    study, inputs, points, groups, cocoa_root = _experiment(tmp_path)
    expected = _identity(study, inputs, points, groups, cocoa_root)
    camb = inputs["info"]["theory"]["camb"]["extra_args"]
    _record(tmp_path, expected, camb)
    check_record(output_dir=tmp_path, expected=expected, camb=camb)

    shorter = _identity(study, inputs, points[:-1], groups[:-1], cocoa_root)
    with pytest.raises(ValueError, match="points_sha256"):
        check_record(output_dir=tmp_path, expected=shorter, camb=camb)
    other_groups = _identity(study, inputs, points, groups[:-1], cocoa_root)
    with pytest.raises(ValueError, match="groups_sha256"):
        check_record(output_dir=tmp_path, expected=other_groups, camb=camb)


@pytest.mark.parametrize(
    ("part", "key", "value", "message"),
    (
        ("settings", "likelihood_read_back", {}, "likelihood readback"),
        ("settings", "candidate", {}, "candidate or refinement"),
        ("joint_quadrature_and_cap", "scores", [], "point groups"),
        ("settings", "evaluated", {}, "candidate or refinement"),
        ("settings", "camb", {}, "CAMB setting"),
        ("score_vectors", "sha256", "0" * 64, "score vectors changed"),
        ("sources", "table_sha256", "0" * 64, "summary table changed"),
    ),
)
def test_record_refuses_changed_readbacks_and_digests(
    tmp_path, part, key, value, message
):
    """The saved readbacks and file digests must agree with current inputs."""
    study, inputs, points, groups, cocoa_root = _experiment(tmp_path)
    expected = _identity(study, inputs, points, groups, cocoa_root)
    camb = inputs["info"]["theory"]["camb"]["extra_args"]
    path, record = _record(tmp_path, expected, camb)
    record[part][key] = value
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        check_record(output_dir=tmp_path, expected=expected, camb=camb)


def test_record_refuses_legacy_missing_and_corrupt_files(tmp_path):
    """Legacy identity, missing outputs and damaged payloads cannot publish."""
    study, inputs, points, groups, cocoa_root = _experiment(tmp_path)
    expected = _identity(study, inputs, points, groups, cocoa_root)
    camb = inputs["info"]["theory"]["camb"]["extra_args"]
    path, record = _record(tmp_path, expected, camb)
    record["sources"].pop("joint_inputs")
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="predates final-setting verification"):
        check_record(output_dir=tmp_path, expected=expected, camb=camb)

    path, record = _record(tmp_path, expected, camb)
    path.with_suffix(".npz").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="score vectors changed"):
        check_record(output_dir=tmp_path, expected=expected, camb=camb)

    _record(tmp_path, expected, camb)
    path.with_suffix(".txt").unlink()
    with pytest.raises(FileNotFoundError):
        check_record(output_dir=tmp_path, expected=expected, camb=camb)

    _record(tmp_path, expected, camb)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        check_record(output_dir=tmp_path, expected=expected, camb=camb)

    _record(tmp_path, expected, camb)
    path.write_text("{truncated", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        check_record(output_dir=tmp_path, expected=expected, camb=camb)


def _publisher_project(tmp_path):
    """Create a tiny driver that verifies the guard's subprocess arguments.

    Arguments:
      tmp_path = pytest's private directory.

    Returns:
      project and run paths.
    """
    project = tmp_path / "Cocoa/projects/toy"
    driver = project / "tests/data_vector/nonlimber_joint_refinement.py"
    driver.parent.mkdir(parents=True)
    driver.write_text(
        """import os
from pathlib import Path
import sys

run = Path(os.environ['COCOA_TEST_RUN'])
assert os.environ['COCOA_TEST_YAMLS'] == str(run / 'yamls')
assert os.environ['COBAYA_NOMPI'] == '1'
assert sys.argv[1:] == [
    '--check-record', '--output-dir', str(run / 'tests/data_vector/figures')
]
if (run / 'stale').exists():
    raise SystemExit('stale joint inputs')
""",
        encoding="utf-8",
    )
    run = tmp_path / "run"
    run.mkdir()
    return project, run


def test_publish_guard_checks_progress_and_subprocess_failure(tmp_path):
    """Publication requires completion and a successful fresh input check."""
    project, run = _publisher_project(tmp_path)
    with pytest.raises(ValueError, match="did not finish"):
        require_current_record(project=project, run=run)

    progress = run / "progress.txt"
    progress.write_text("nonlimber_joint 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="did not finish"):
        require_current_record(project=project, run=run)

    progress.write_text("nonlimber_joint 1\n", encoding="utf-8")
    require_current_record(project=project, run=run)

    (run / "stale").touch()
    with pytest.raises(ValueError, match="Cannot publish: stale joint inputs"):
        require_current_record(project=project, run=run)
