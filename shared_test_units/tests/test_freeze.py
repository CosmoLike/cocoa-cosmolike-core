"""Tests for the frozen-reference writer and the prediction distance.

What the tested code does in the pipeline
-----------------------------------------
Each project freezes its examples: shared_test_units/freeze.py archives
an example's fully resolved configuration as a Python module in
tests/frozen/, so later regression runs compare against exactly the
settings the reference was computed with. Golden rule 11 applies at
freeze time: a CAMB example must pin every CAMB extra_arg explicitly,
because a missing pin would silently freeze today's CAMB default.
shared_test_units/harness.py scores a candidate against the frozen
ordinary prediction with the prediction distance
Delta chi^2 = delta_d^T C^-1 delta_d, and suites.py applies the strict
focused limit (every point below 0.2).

Why these tests exist, and how they work
----------------------------------------
The freeze step rewrites committed references, so its failure mode is
destructive: an incomplete example must never replace or erase the last
complete reference. The tests drive the writer with toy projects and
configurations (no Boltzmann code runs); the overwrite test runs
freeze_main in a separate Python process, as the generator script does.
The two distance tests pin the algebra on two-entry vectors small
enough to verify by hand: the distance is between predictions, not
between fits to the observed point, and the full covariance (not its
diagonal) decides whether a correlated error crosses the 0.2 limit.

A failure points at freeze.py (archiving and pin checks) or harness.py
and suites.py (the distance and the focused check).
"""

from pathlib import Path
from types import SimpleNamespace
import os
import runpy
from shared_test_units.worker_process import run_worker
import sys

import pytest
from cobaya.yaml import yaml_dump, yaml_load
from shared_test_units.freeze import freeze_example


@pytest.mark.parametrize("theory", ["camb", "emulbaosn"])
def test_freeze_preserves_ia_and_theory_settings(
    tmp_path,  # directory for the test project
    theory,  # CAMB or the emulated background provider
):
    """Check the archive round trip for a CAMB and an emulated example.

    The frozen module's yaml snapshot must carry the example's
    intrinsic-alignment choice (IA_model 1, the TATT model) and its full
    theory block unchanged, for both a fully pinned CAMB example and an
    emulated background provider. For CAMB, removing one pin
    (DoLateRadTruncation) must make a refreeze fail with an error naming
    the file and the key, and the existing archive must keep its bytes:
    a reference must never be replaced by one with fewer pins.
    """
    tests = tmp_path / "tests"
    frozen = tests / "frozen"
    frozen.mkdir(parents=True)
    source = tmp_path / "example.yaml"
    target = frozen / "frozen_config_example.py"
    example = {
        "provenance": source.name,
        "frozen_module": target.name,
        "likelihood": "survey",
    }
    if "camb" == theory:
        args = {
            "neutrino_hierarchy": "degenerate",
            "MassiveNuMethod": "Nu_best",
            "meffsterile": 0.,
            "TCMB": 2.7255,
            "bbn_predictor": "PRIMAT_Yp_DH_ErrorMC_2021.dat",
            "Alens": 1.,
            "omk": 0.,
            "recombination_model": "Recfast",
            "reionization_model": "Tanh",
            "non_linear_model": "Halofit",
            "initial_power_model": "InitialPowerLaw",
            "lSampleBoost": 1.,
            "lAccuracyBoost": 1.,
            "DoLateRadTruncation": True,
            "lens_margin": 150,
            "k_eta_fac": 2.5,
            "lens_k_eta_reference": 18000.,
        }
    else:
        example["emulator"] = True
        args = {"device": "cpu"}
    info = {
        "likelihood": {"survey": {"IA_model": 1}},
        "theory": {theory: {"extra_args": args}},
        "sampler": {"evaluate": {"override": {}}},
        "params": {},
    }
    source.write_text(yaml_dump(info))

    def build(settings):
        def resolved_info():
            return settings

        return SimpleNamespace(
            info=resolved_info,
            parameterization=SimpleNamespace(sampled_params=dict),
        )

    project = SimpleNamespace(
        TESTS_DIR=str(tests),
        FROZEN_DIR=str(frozen),
        EXAMPLES={"example": example},
        make_model=build,
    )
    freeze_example(
        u=project,
        example="example",
        stamp="test",
    )
    module = runpy.run_path(path_name=str(target))
    snapshot = yaml_load(module["yaml_string"])
    assert 1 == snapshot["likelihood"]["survey"]["IA_model"]
    assert snapshot["theory"] == info["theory"]
    if "camb" == theory:
        # A missing pin must fail before the current reference is replaced.
        before = target.read_bytes()
        del args["DoLateRadTruncation"]
        source.write_text(yaml_dump(info))
        with pytest.raises(ValueError, match="example.yaml.*DoLateRadTruncation"):
            freeze_example(
                u=project,
                example="example",
                stamp="test",
            )
        assert target.read_bytes() == before


def test_overwrite_rejects_missing_camb_pins_before_removing_data(tmp_path):
    """Check that --overwrite validates pins before deleting anything.

    The generator's overwrite mode replaces the frozen data wholesale,
    so the pin check must run first. A CAMB example with empty
    extra_args must make the child process exit with an error naming the
    missing pins, and the existing reference_chi2.json must keep its
    exact content. The test runs freeze_main in a separate Python
    process, as the real generator script does.
    """
    tests = tmp_path / "tests"
    frozen = tests / "frozen"
    frozen.mkdir(parents=True)
    previous = frozen / "reference_chi2.json"
    previous.write_text('{"example1_nla": 0.25}\n')
    source = tmp_path / "example.yaml"
    source.write_text("theory: {camb: {extra_args: {}}}\n")
    program = """
from types import SimpleNamespace
from shared_test_units import require_cocoa_environment
from shared_test_units.freeze import freeze_main

project = SimpleNamespace(
    TESTS_DIR="tests",
    FROZEN_DIR="tests/frozen",
    EXAMPLES={"example": {"provenance": "example.yaml"}},
    require_cocoa_environment=require_cocoa_environment,
)
freeze_main(
    u=project,
    script_file="generate_frozen_reference.py",
    usage="",
    vectors={},
)
"""
    core = Path(__file__).resolve().parents[2]
    environment = dict(os.environ)
    environment["ROOTDIR"] = str(tmp_path)
    source_path = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = str(core) + os.pathsep + source_path
    completed = run_worker(
        args=[
            sys.executable,
            "-c",
            program,
            "--overwrite",
        ],
        env=environment,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert 0 != completed.returncode
    assert "example.yaml: missing explicit CAMB extra_args" in completed.stderr
    assert '{"example1_nla": 0.25}\n' == previous.read_text()


def test_fiducial_prediction_distance_off_the_observed_minimum(tmp_path):
    """Check that the distance compares predictions, not observed fits.

    Two predictions displaced symmetrically about the measured vector
    give identical observed chi^2, yet they differ from each other by
    (2 offset)^T C^-1 (2 offset) = four times that chi^2. The first call
    stores the ordinary prediction; the second must return exactly that
    factor of four. A distance computed against the observed point
    instead of the stored prediction would report zero here.
    """
    import numpy as np
    from shared_test_units.harness import _fiducial_prediction_distance

    measured = np.array([4.0, -2.0])
    offset = np.array([1.0, 0.5])
    precision = np.array([[2.0, -0.5], [-0.5, 1.0]])
    reference = tmp_path / "ordinary.npz"
    # Symmetric displacements give the same observed chi2. The distance
    # between their predictions is four times either observed chi2.
    observed_chi2 = float(offset @ precision @ offset)
    _fiducial_prediction_distance(
        vector=measured - offset,
        precision=precision,
        reference_path=reference,
        ordinary=True,
    )
    distance = _fiducial_prediction_distance(
        vector=measured + offset,
        precision=precision,
        reference_path=reference,
        ordinary=False,
    )
    assert 4.0 * observed_chi2 == distance


def test_focused_threshold_detects_correlated_prediction_error(tmp_path):
    """Check that the focused limit uses the full covariance, strictly.

    With correlation 0.75, the shift [0.25, 0.25] scores 0.125 from the
    diagonal terms alone but 0.21875 with the off-diagonal terms — above
    the 0.2 limit a diagonal-only check would miss. The focused check
    must accept scores strictly below 0.2, and must fail listing every
    offending point (here indices 2 and 3, counted from 1), with a score
    exactly at 0.2 counted as a failure.
    """
    import numpy as np
    from shared_test_units.harness import _fiducial_prediction_distance
    from shared_test_units.suites import _check_focused_distances

    precision = np.array([[1.0, 0.75], [0.75, 1.0]])
    reference = tmp_path / "ordinary.npz"
    _fiducial_prediction_distance(
        vector=np.zeros(2),
        precision=precision,
        reference_path=reference,
        ordinary=True,
    )
    distance = _fiducial_prediction_distance(
        vector=np.array([0.25, 0.25]),
        precision=precision,
        reference_path=reference,
        ordinary=False,
    )
    # The diagonal contribution is 0.125; the off-diagonal adds 0.09375.
    assert 0.21875 == distance
    _check_focused_distances(distances=[0.0, 0.199], limit=0.2)
    with pytest.raises(AssertionError, match=r"\[2, 3\]"):
        _check_focused_distances(distances=[0.199, 0.2, distance], limit=0.2)
