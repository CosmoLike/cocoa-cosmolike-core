r"""Check emulator-only runs, survey projections and their MPI job plans.

How to read this module
-----------------------

Read hybrid sampling first for the CAMB-free EMUL2 route, then matter
emulator draws for reproducible test points, native MPI for rank ownership,
native output for printed verdicts, projection memory for C array sizes,
projection exports for public import names, and w0wa jobs for the accuracy
scan's row scheduler. The tests use small synthetic inputs where possible.

EMUL2 supplies matter power and background quantities from emulators;
CAMB is the independent comparison calculation. A native trial pairs one
survey family with one numerical setting and evaluates ordered cosmological
points. A cached result is one read from an earlier checked run. An MPI
rank is one cooperating process; a gathered record joins its rank results.
``tmp_path`` is a pytest-provided temporary directory, and ``capsys``
captures printed text. ``pytest.raises(Error, match=...)`` requires the
call to raise that error with the given message pattern. A parametrized
test runs once for each listed input. Tests that launch child interpreters
keep the child's imports inside its program string so it sees the intended
environment before any model or CPU-mask code is imported.

From Cocoa/ with its local Python environment active, run:
S=external_modules/code/cosmolike_core/shared_test_units
python -B "$S/worker_process.py" -m pytest -o addopts= -p no:cacheprovider \
    -q "$S/tests/test_emulator_and_native.py" -k weighted_trial_ownership
"""


import copy
import json
import os
from pathlib import Path
import sys
from textwrap import dedent
from types import SimpleNamespace
import unittest

import h5py
import numpy as np
import pytest
import yaml

from shared_test_units.worker_process import run_worker
from cobaya.yaml import yaml_dump
from shared_test_units import (
    CocoaTestHarness,
    _inside_sigma8_window,
    _matter_emulator_window_draws,
)
from shared_test_units.emulator import (
    _matter_emulator_emul2_example,
    _matter_emulator_reference_complete,
    _matter_emulator_score_counts,
    draw_matter_emulator_focused_points,
)
from shared_test_units import projection_suites
from shared_test_units.projection_suites import (
    _print_focused_native_summary,
    _print_native_broad_summary,
)
from shared_test_units.cost_and_memory import _array_bytes, _lens_width, estimate
from shared_test_units import native_integration
from shared_test_units import reference_store
from shared_test_units import w0wa_scoring as w0wa_jobs

# ---------------------------------------------------------------------------
# hybrid sampling
# ---------------------------------------------------------------------------
# Tests for cocoa_hybrid_sampling.py, the shared EMUL2 sampler launcher.
#
# What the tested code does in the pipeline
# -----------------------------------------
# cocoa_hybrid_sampling.py is the launcher that every project's
# EXAMPLE_EMUL2_*.py script wraps. EMUL2 is the hybrid mode of a survey
# likelihood (use_emulator: 2): trained emulators supply the matter power
# spectra and the background, and CosmoLike computes the survey
# projections, so CAMB must not appear anywhere in the theory block, not
# even for the background. Nautilus is the launcher's nested sampler: it
# draws points from the prior, keeps a set of "live" points, and assigns
# each evaluated point a posterior weight; its checkpoint is the HDF5 file
# it saves while it runs, so a run can be resumed.
#
# Why these tests exist, and how they work
# ----------------------------------------
# A hidden CAMB call in an EMUL2 run would invalidate the run (the
# emulator route is the thing being used and certified) while looking
# exactly like a working chain, so the CAMB guards must fire early and in
# every disguise. The sampler bookkeeping (option defaults, checkpoints,
# leftover outputs) protects long runs: a wrong resume or a silently
# overwritten result costs days of computation.
#
#   - test_resolved_emul2_providers_refuse_hidden_backends: the resolved
#     Cobaya model is inspected provider by provider; emulator theories
#     must supply every requirement, and a CAMB power source or a nested
#     CAMB model inside emulmps is refused;
#   - test_emul2_rejects_camb_before_building_model: an input that names
#     CAMB directly, as the class of another theory, or as a source of the
#     matter emulator is refused before any model is built;
#   - test_emul2_comparison_candidate_has_no_camb: the emulator-only
#     candidate that the shared emulator-versus-CAMB comparison builds
#     from a CAMB reference input has no CAMB entry and no CAMB-only
#     parameter, and the reference input stays unchanged;
#   - test_emul2_comparison_candidate_rejects_camb_sources: the same
#     candidate refuses an emulmps lin_source or boost_source of camb,
#     both for the full EMUL2 route and for the matter-power-only
#     diagnostic;
#   - test_profile_sampled_name: the profile option selects a sampled
#     parameter by name, loads an explicit fiducial without evaluating
#     the model, and refuses names that are not sampled;
#   - test_nautilus_effective_sample_target: the default target of
#     effective samples (--neff) and the cap on likelihood calls
#     (--maxfeval), which the bounded tests below rely on;
#   - test_nautilus_posterior_output: Nautilus saves evaluated points to
#     its checkpoint even when it cannot assign posterior weights; two
#     analytic likelihoods (a flat one, and one finite at a single point)
#     show that the checkpoint and the posterior chain then report
#     different quantities;
#   - test_nautilus_resumes_checkpoint: a resumed run continues from the
#     checkpoint, and a changed setting is refused without touching it;
#   - test_minimize_refuses_a_leftover_result_table: a minimization whose
#     result table chains/<outroot>.txt already exists stops before it
#     samples and leaves the table's bytes unchanged.
#
# Except for the provider and comparison-candidate tests, which call the
# shared code directly, each test runs the launcher in a separate Python
# process (subprocess), as a user would, and reads its output and the
# files it writes; analytic toy likelihoods replace the survey, so no
# emulator weights or survey data are needed. A failure points at
# cocoa_hybrid_sampling.py (or shared_test_units/emulator.py for the
# provider checks). Run this file with pytest from the activated Cocoa
# environment.


# The background theory blocks of an EMUL2 example, reduced to what the
# comparison candidate copies: the H(z) network (emulbaosn) and the sound
# horizon (emulrdrag).
EMUL2_THEORY = {
    "emulbaosn": {
        "provides": [
            "comoving_radial_distance",
            "angular_diameter_distance",
            "Hubble",
        ],
        "extra_args": {"ord": [None, [
            "omegam",
            "H0",
            "w",
            "wa",
        ]]},
    },
    "emulrdrag"
        : {"provides": ["rdrag"], "extra_args": {"ord": [["omegabh2", "omegach2"]]}},
}


@pytest.mark.parametrize("project", ("des_y3", "lsst_y1", "lssty1xdesi"))
def test_ee2_likelihood_requirements(project):
    """Both theory routes must declare the parameters read by EE2.

    The installed likelihood class is constructed without loading survey
    data. Supply small grids in place of the grids produced by initialize,
    then inspect the actual get_requirements method for each theory route.
    Check the EE2 parameters, the ordinary matter-power and distance
    requests, and the data-vector emulator (which bypasses EE2).
    A child process avoids loading different projects' native libraries
    into the same interpreter.

    Arguments:
        project = the installed survey project whose likelihood is checked.
    """
    from importlib.util import find_spec

    root = Path(__file__).resolve().parents[5]
    interface = root / "projects" / project / "interface"
    if not interface.is_dir():
        pytest.skip(f"{project} project is not installed")
    if find_spec(f"cobaya.likelihoods.{project}") is None:
        pytest.skip(f"{project} likelihood is not linked into Cobaya")
    native = f"cosmolike_{project}_interface"
    if not (interface / f"{native}.so").is_file() and find_spec(native) is None:
        pytest.skip(f"{native} is not compiled")
    if find_spec("euclidemu2") is None:
        pytest.skip("EuclidEmulator2 is not installed")

    code = dedent("""
        import sys
        import numpy as np
        from cobaya.component import get_component_class

        project, interface = sys.argv[1:]
        sys.path.insert(0, interface)
        name = f"{project}.cosmic_shear"
        cls = get_component_class(
            name=name, kind="likelihood", allow_external=False,
        )
        like = cls(name=name, initialize=False)
        like.probe = "xi"
        like._load_cb_power = True
        like.z_interp_1D = np.array([0.0, 1.0])
        like.z_interp_2D = np.array([0.0, 1.0])
        like.z_interp_2D_camb = np.array([0.0, 1.0])
        like.log10k_interp_2D = np.array([-3.0, 1.0])
        ee2_params = {"ns", "omegab", "mnu", "w", "wa"}
        for route in (0, 1, 2):
            like.use_emulator = route
            for nonlinear in (1, 2):
                like.non_linear_emul = nonlinear
                for optional_theories in (False, True):
                    like.IA_code = int(optional_theories)
                    like.external_baryon_suppression = optional_theories
                    requirements = like.get_requirements()
                    if route == 1:
                        assert requirements == {"cosmic_shear": None}
                        continue
                    if nonlinear == 1:
                        missing = ee2_params - requirements.keys()
                        assert not missing, (route, nonlinear, missing)
                    else:
                        assert not {"ns", "w", "wa"} & requirements.keys()
                    assert {"As", "H0", "omegam", "omegab",
                            "Pk_interpolator", "comoving_radial_distance"
                            } <= requirements.keys()
                    assert requirements["Pk_interpolator"]["vars_pairs"] == [
                        ("delta_tot", "delta_tot"), ("delta_nonu", "delta_nonu"),
                    ]
                    assert ("omnuh2" in requirements) == (route == 0)
                    assert ("Cl" in requirements) == (route == 0)
                    if route == 2:
                        assert "mnu" in requirements
                    for quantity in ("IA_PS", "bias_PS", "baryon_suppression"):
                        assert (quantity in requirements) == optional_theories
        """)
    completed = run_worker(
        args=[sys.executable, "-B", "-c", code, project, str(interface)],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_resolved_emul2_providers_refuse_hidden_backends():
    """Check the resolved-model guard that finds CAMB hidden behind emulators.

    A resolved Cobaya model records which theory supplies each requirement
    (its providers). check_emul2_providers must map every requirement to
    the expected emulator theory and report input parameters as such. It
    must also look inside emulmps, whose fields can quietly reroute the
    power spectrum to CAMB after the input was accepted: lin_source or
    boost_source set to camb, the _use_camb flag, or a nested CAMB model
    object each must raise, and a distance requirement served by the
    wrong theory must raise too. The theories are built with
    initialize=False, so no trained weights are loaded and the test stays
    cheap; the per-project cases exercise the real weights.
    """
    from types import SimpleNamespace

    from cobaya.component import get_component_class
    from cobaya.parameterization import Parameterization
    from cobaya.theory import Provider
    from shared_test_units.emulator import check_emul2_providers

    # Use the installed Cocoa theory classes. initialize=False leaves their
    # trained weights unloaded. The seven project cases initialize real weights.
    theories = {}
    for name in ("emulmps", "emulbaosn"):
        cls = get_component_class(
            name=name,
            kind="theory",
            allow_external=False,
        )
        theories[name] = cls(name=name, initialize=False)
    matter = theories["emulmps"]
    matter._need_cold_power = True
    matter.cold_power = "eisenstein_hu"
    matter.lin_source = "emul"
    matter.boost_source = "emul"
    matter._use_camb = False
    matter._camb_model = None
    suppliers = {
        "Pk_interpolator": matter,
        "comoving_radial_distance": theories["emulbaosn"],
    }
    model = SimpleNamespace(
        theory=theories,
        parameterization=Parameterization({"H0": {"prior": [60, 75]}}),
        output_params=[],
    )
    model.provider = Provider(model=model, requirement_providers=suppliers)
    assert check_emul2_providers(model) == {
        "Pk_interpolator": "emulmps",
        "comoving_radial_distance": "emulbaosn",
        "H0": "input",
    }
    for field, value in (
        ("lin_source", "camb"),
        ("boost_source", "camb"),
        ("_use_camb", True),
        ("_camb_model", object()),
    ):
        previous = getattr(matter, field)
        setattr(matter, field, value)
        with pytest.raises(ValueError, match="CAMB power source or nested CAMB"):
            check_emul2_providers(model)
        setattr(matter, field, previous)
    suppliers["comoving_radial_distance"] = matter
    with pytest.raises(ValueError, match="Expected emulbaosn"):
        check_emul2_providers(model)


@pytest.mark.parametrize(
    "theory,reason",
    [
        ({"camb": {"extra_args": {"WantTransfer": False}}}, "emulator theory providers"),
        ({"background": {"class": "camb.camb"}}, "emulator theory providers"),
        (
            {"emulmps"
            : {"extra_args": {"lin_source": "camb"}}},
            "lin_source and boost_source",
        ),
        (
            {"emulmps"
            : {"extra_args": {"boost_source": "CAMB"}}},
            "lin_source and boost_source",
        ),
        (
            {"matter": {"class": "emulmps",
                        "extra_args": {"lin_source": "camb"}}},
            "lin_source and boost_source",
        ),
    ],
)
def test_emul2_rejects_camb_before_building_model(
    tmp_path,  # pytest's temporary directory for the input YAML
    theory,  # the theory block of the input
    reason,  # text the error message must contain
):
    """The sampler refuses both direct and nested CAMB even for background.

    The four parametrized cases: a theory named camb; a theory named
    background whose class is camb.camb (CAMB used only for the
    background); and the matter emulator emulmps asked to take its linear
    power (lin_source) or its nonlinear boost (boost_source) from CAMB.
    Each must stop with the EMUL2 ValueError naming the reason.

    Arguments:
        tmp_path = pytest's temporary directory for the input YAML.
        theory = the theory block of the input.
        reason = text the error message must contain.
    """
    # parents[2] of this file is the cosmolike_core folder, where
    # cocoa_hybrid_sampling.py lives; the child process runs there so that
    # the import finds it. The 10 s timeout bounds a run that would hang.
    core = Path(__file__).resolve().parents[2]
    config = {
        "likelihood": {"survey": {"use_emulator": 2}},
        "params": {"mnu": {"value": 0.06}},
        "theory": theory,
    }
    source = tmp_path / "input.yaml"
    source.write_text(yaml.safe_dump(config))
    code = (
        "from pathlib import Path\n"
        "import sys\n"
        "from cocoa_hybrid_sampling import load_model\n"
        "load_model(filename=Path(sys.argv[1]))\n"
    )
    command = [
        sys.executable,
        "-c",
        code,
        str(source),
    ]
    completed = run_worker(
        args=command,
        cwd=core,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert 0 != completed.returncode
    assert "ValueError: EMUL2" in completed.stderr, completed.stderr
    assert reason in completed.stderr, completed.stderr


def test_hybrid_rejects_null_likelihood_before_model_build(tmp_path):
    """A null survey likelihood cannot carry the EMUL2 setting."""
    source = tmp_path / "input.yaml"
    source.write_text(
        "likelihood: {survey: null}\n"
        "params: {mnu: 0.06}\n"
    )
    core = Path(__file__).resolve().parents[2]
    code = (
        "from pathlib import Path\n"
        "import sys\n"
        "from cocoa_hybrid_sampling import load_model\n"
        "load_model(filename=Path(sys.argv[1]))\n"
    )
    completed = run_worker(
        args=[sys.executable, "-c", code, str(source)],
        cwd=core,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert 0 != completed.returncode
    assert "ValueError: hybrid examples require use_emulator: 2" in completed.stderr


def test_hybrid_seed_rejected_before_model_load(tmp_path):
    """The CLI rejects a seed outside NumPy's supported range."""
    core = Path(__file__).resolve().parents[2]
    code = (
        "from cocoa_hybrid_sampling import run\n"
        "run(mode='minimize', project='.', hybrid=True)\n"
    )
    completed = run_worker(
        args=[sys.executable, "-c", code, "--seed", "-1",
              "--input", str(tmp_path / "missing.yaml")],
        cwd=core,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert 0 != completed.returncode
    assert "--seed received -1" in completed.stderr
    assert "missing.yaml" not in completed.stderr


def test_hybrid_minfile_requires_identity_and_finite_score():
    """A damaged saved minimum must fail before its point is evaluated."""
    from cocoa_hybrid_sampling import _validated_minimum_score

    record = {
        "mode": "minimize",
        "point": [0.3],
        "minus2_log_posterior": 4.0,
        "input_sha256": "source",
        "parameters": ["om"],
    }
    assert 4.0 == _validated_minimum_score(
        minimum=record, fingerprint="source", names=["om"],
    )
    for missing in ("input_sha256", "parameters"):
        broken = dict(record)
        del broken[missing]
        with pytest.raises(ValueError, match=missing):
            _validated_minimum_score(
                minimum=broken, fingerprint="source", names=["om"],
            )
    for bad_score in (float("nan"), float("inf"), -float("inf"), True, "4"):
        broken = dict(record)
        broken["minus2_log_posterior"] = bad_score
        with pytest.raises(ValueError, match="finite number"):
            _validated_minimum_score(
                minimum=broken, fingerprint="source", names=["om"],
            )


def _launcher_environment(variables):
    """Give the child only the rank and size hints of the case under test."""
    environment = os.environ.copy()
    for key in (
        "OMPI_COMM_WORLD_SIZE", "OMPI_COMM_WORLD_RANK", "PMI_SIZE", "PMI_RANK",
        "PMIX_SIZE", "PMIX_RANK", "MV2_COMM_WORLD_SIZE",
        "MV2_COMM_WORLD_RANK", "SLURM_PROCID", "SLURM_STEP_NUM_TASKS", "SLURM_NTASKS",
    ):
        environment.pop(key, None)
    environment.update(variables)
    return environment


@pytest.mark.parametrize("launcher", [
    {},
    {"SLURM_NTASKS": "8"},
    {"SLURM_NTASKS": "8", "SLURM_PROCID": "0"},
    {"SLURM_PROCID": "0", "SLURM_STEP_NUM_TASKS": "1", "PMIX_RANK": "0"},
    {"PMI_RANK": "0", "PMI_SIZE": "1"},
    {"OMPI_COMM_WORLD_SIZE": "1", "OMPI_COMM_WORLD_RANK": "0"},
    {"MV2_COMM_WORLD_SIZE": "1", "MV2_COMM_WORLD_RANK": "0"},
    {"SLURM_PROCID": "0", "SLURM_NTASKS": "1"},
    {"SLURM_PROCID": "0", "SLURM_NTASKS": "8", "SLURM_STEP_NUM_TASKS": "1"},
])
def test_hybrid_mpi_world_stays_serial(launcher):
    """Serial Python and a one-task Slurm step must not initialize MPI."""
    core = Path(__file__).resolve().parents[2]
    code = (
        "import sys\n"
        "from cocoa_hybrid_sampling import _mpi_world\n"
        "assert _mpi_world() == (0, 1)\n"
        "assert 'mpi4py' not in sys.modules\n"
    )
    completed = run_worker(
        args=[sys.executable, "-c", code],
        cwd=core,
        env=_launcher_environment(variables=launcher),
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert 0 == completed.returncode, completed.stdout + completed.stderr


@pytest.mark.parametrize("launcher", [
    {"OMPI_COMM_WORLD_SIZE": "4"},
    {"PMI_SIZE": "4"},
    {"PMIX_SIZE": "4"},
    {"MV2_COMM_WORLD_SIZE": "4"},
    {"SLURM_STEP_NUM_TASKS": "4"},
    {"SLURM_STEP_NUM_TASKS": "4", "PMI_SIZE": "1"},
    {"SLURM_STEP_NUM_TASKS": "1", "OMPI_COMM_WORLD_SIZE": "4"},
    {"SLURM_STEP_NUM_TASKS": "1", "SLURM_PROCID": "1"},
    {"PMI_SIZE": "1", "PMI_RANK": "1"},
])
def test_hybrid_mpi_world_refuses_mismatched_launcher(launcher):
    """A multi-rank environment cannot launch independent serial masters."""
    core = Path(__file__).resolve().parents[2]
    code = (
        "from cocoa_hybrid_sampling import _mpi_world\n"
        "_mpi_world()\n"
    )
    completed = run_worker(
        args=[sys.executable, "-c", code],
        cwd=core,
        env=_launcher_environment(variables=launcher),
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert 0 != completed.returncode
    if "4" in launcher.values():
        assert "MPI launcher advertises 4 ranks" in completed.stderr
    else:
        assert "nonzero rank" in completed.stderr


def test_hybrid_worker_skips_reference_start(tmp_path):
    """An MPI worker constructs the model without probing a valid point."""
    source = tmp_path / "input.yaml"
    source.write_text(
        "likelihood:\n"
        "  analytic: {external: 'lambda x: -0.5*x*x'}\n"
        "params:\n"
        "  x: {prior: {min: -1, max: 1}}\n"
        "sampler: {mcmc: {}}\n"
    )
    core = Path(__file__).resolve().parents[2]
    code = (
        "from pathlib import Path\n"
        "import sys\n"
        "from cocoa_hybrid_sampling import load_model\n"
        "model, names, start, _ = load_model(\n"
        "    filename=Path(sys.argv[1]), hybrid=False,\n"
        "    mcmc_config=True, resolve_start=False,\n"
        ")\n"
        "assert names == ['x']\n"
        "assert start is None\n"
        "model.close()\n"
    )
    completed = run_worker(
        args=[sys.executable, "-c", code, str(source)],
        cwd=core,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert 0 == completed.returncode, completed.stdout + completed.stderr


def test_hybrid_collection_labels_use_output_column_names(tmp_path):
    """Prior and likelihood labels follow their Cobaya output columns."""
    config = {
        "likelihood": {
            "toy_likelihood.Toy": {
                "external": "lambda x, ns, mnu: -0.5*x*x",
            },
        },
        "params": {
            "x": [-1.0, 1.0],
            "ns": {
                "prior": {"min": 0.85, "max": 1.1},
                "latex": "n_s",
            },
            "mnu": 0.06,
            "sigma8": {
                "derived": "lambda x, ns: 0.8 + x + ns",
                "latex": r"\sigma_8",
            },
        },
        "prior": {
            "joint": "lambda x, ns: -0.5*(x + ns)**2",
        },
    }
    source = tmp_path / "input.yaml"
    source.write_text(yaml.safe_dump(config, sort_keys=False))
    core = Path(__file__).resolve().parents[2]
    code = dedent(
        """
        import json
        from pathlib import Path
        import sys

        from cocoa_hybrid_sampling import _collection_labels
        from cobaya.collection import SampleCollection
        from cobaya.model import get_model
        from cobaya.yaml import yaml_load_file

        info = yaml_load_file(sys.argv[1])
        with get_model(info) as model:
            collection = SampleCollection(
                model,
                output=None,
                name="1",
                sample_type="nested",
            )
            labels = _collection_labels(
                model=model,
                collection=collection,
            )
        print(json.dumps(labels))
        """
    )
    completed = run_worker(
        args=[sys.executable, "-c", code, str(source)],
        cwd=core,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert 0 == completed.returncode, completed.stdout + completed.stderr
    labels = json.loads(completed.stdout.splitlines()[-1])
    assert labels["x"] == "x"
    assert labels["ns"] == "n_s"
    assert labels["sigma8"] == r"\sigma_8"
    assert labels["minuslogprior"] == r"-\log\pi"
    assert labels["minuslogprior__0"] == r"-\log\pi_\mathrm{0}"
    assert labels["minuslogprior__joint"] == r"-\log\pi_\mathrm{joint}"
    assert labels["chi2"] == r"\chi^2"
    assert labels["chi2__toy_likelihood.Toy"] == (
        r"\chi^2_\mathrm{toy\ likelihood.Toy}"
    )


def test_emul2_comparison_candidate_has_no_camb():
    """The same point can compare all-emulator theory with a CAMB reference.

    _matter_emulator_candidate (shared_test_units/) copies a reference input
    that uses CAMB and turns the copy into an EMUL2 input: CAMB is replaced
    by the three emulator theories (emulmps for the matter power and sigma8,
    emulbaosn for distances, emulrdrag for the sound horizon r_drag),
    use_emulator becomes 2, the parameters only CAMB computes (omegal,
    omegan2, omegan) are removed, and tau is kept with drop: True so no
    theory receives it. The asserts also check that the reference input is
    left unchanged.
    """
    from shared_test_units import _matter_emulator_candidate

    # parents[5] of this file is the Cocoa root (cosmolike_core sits in
    # external_modules/code/), where the emulator data folders live.
    root = Path(__file__).resolve().parents[5]
    info = {
        "likelihood": {"survey": {"use_emulator": 0, "non_linear_emul": 2}},
        "params": {
            "As_1e9": {"value": 2.1, "drop": True},
            "omegal": {"derived": True},
            "omegan2": {"derived": True},
            "omegan": {"derived": "lambda omegan2, H0: omegan2/((H0/100)**2)"},
            "sigma8": {"derived": True},
            "tau": {"value": 0.054},
        },
        "theory": {"camb": {"extra_args": {}}},
    }
    matter_theory = "emulmps.emulmps.emulmps"
    candidate = _matter_emulator_candidate(
        info=info,
        likelihood_name="survey",
        root=root,
        data_dir=root / "external_modules/data/emultrf",
        matter_theory=matter_theory,
        candidate_extra_args=None,
        use_emulator_switch=True,
        emul2_theory=EMUL2_THEORY,
    )
    assert list(info["theory"]) == ["camb"]
    assert 0 == info["likelihood"]["survey"]["use_emulator"]
    assert "omegal" in info["params"]
    assert set(candidate["theory"]) == {
        "emulmps",
        "emulbaosn",
        "emulrdrag",
    }
    assert 2 == candidate["likelihood"]["survey"]["use_emulator"]
    assert "sigma8" in candidate["theory"]["emulmps"]["provides"]
    assert "comoving_radial_distance" in candidate["theory"]["emulbaosn"]["provides"]
    assert candidate["theory"]["emulrdrag"]["provides"] == ["rdrag"]
    assert "omegal" not in candidate["params"]
    assert "omegan2" not in candidate["params"]
    assert "omegan" not in candidate["params"]
    assert candidate["params"]["tau"] == {"value": 0.054, "drop": True}
    assert info["params"]["tau"] == {"value": 0.054}


@pytest.mark.parametrize("source", ["lin_source", "boost_source"])
@pytest.mark.parametrize("use_emulator_switch", [True, False])
def test_emul2_comparison_candidate_rejects_camb_sources(
    use_emulator_switch,  # the comparison mode
    source,  # the emulmps option set to camb
):
    """The comparison candidate never takes emulmps power from CAMB.

    emulmps can take its linear power (lin_source) or its nonlinear boost
    (boost_source) from CAMB. The comparison would then score CAMB against
    CAMB, so _matter_emulator_candidate must stop with a ValueError in both
    modes: the full EMUL2 route (use_emulator_switch True) and the
    matter-power-only diagnostic (False).

    Arguments:
        use_emulator_switch = the comparison mode.
        source = the emulmps option set to camb.
    """
    from shared_test_units import _matter_emulator_candidate

    # parents[5] of this file is the Cocoa root (see the test above).
    root = Path(__file__).resolve().parents[5]
    info = {
        "likelihood": {"survey": {"use_emulator": 0}},
        "params": {"As_1e9": {"value": 2.1, "drop": True}},
        "theory": {"camb": {"extra_args": {}}},
    }
    with pytest.raises(ValueError, match="lin_source and boost_source"):
        _matter_emulator_candidate(
            info=info,
            likelihood_name="survey",
            root=root,
            data_dir=root / "external_modules/data/emultrf",
            matter_theory="emulmps.emulmps.emulmps",
            candidate_extra_args={source: "camb"},
            use_emulator_switch=use_emulator_switch,
            emul2_theory=EMUL2_THEORY,
        )


def test_profile_sampled_name(tmp_path):
    """Check profile names and the separate fiducial without sampling.

    The ordered toy model has two sampled names and one derived name.
    Its likelihood raises if called. A bad name must fail before Cobaya
    tries to find a valid reference point for an MCMC input.

    Arguments:
        tmp_path = pytest's temporary directory for the toy input and fiducial.
    Returns:
        None if the selector and initial point match the toy model's sampled order.
    """
    # A profile coordinate must be sampled; using a fixed name would produce a
    # meaningless minimization axis.
    source = tmp_path / "input.yaml"
    source.write_text(
        "likelihood:\n"
        "  toy: {external: 'lambda x, ns: 1 / 0'}\n"
        "params:\n"
        "  x: {prior: {min: -1, max: 1}}\n"
        "  ns: {prior: {min: 0.9, max: 1.1}}\n"
        "  twice_ns: {derived: 'lambda ns: 2 * ns'}\n"
        "sampler: {mcmc: {}}\n",
    )
    fiducial = tmp_path / "point.yaml"
    fiducial.write_text("sampler: {evaluate: {override: {ns: 0.97, x: 0.1}}}\n")
    code = dedent(
        """
        from pathlib import Path
        import sys

        from cocoa_hybrid_sampling import load_model, parser_for

        source = Path(sys.argv[1])
        fiducial = Path(sys.argv[2])
        parser = parser_for(mode="profile", project=source.parent, example=1)
        defaults = parser.parse_args(args=[])
        assert defaults.profile == "ns"
        assert defaults.fiducial is None
        assert "--profile NAME" in parser.format_help()
        options = parser.parse_args(
            args=["--profile", "x", "--fiducial", str(fiducial)],
        )
        model, names, start, _ = load_model(
            filename=source, hybrid=False, fiducial=options.fiducial,
            profile=options.profile,
        )
        model.close()
        assert names == ["x", "ns"]
        assert names.index(options.profile) == 0
        assert names.index(defaults.profile) == 1
        assert start.tolist() == [0.1, 0.97]

        parser = parser_for(mode="minimize", project=source.parent, example=1)
        assert parser.parse_args(args=[]).fiducial is None
        options = parser.parse_args(args=["--fiducial", str(fiducial)])
        assert options.fiducial == fiducial

        # Existing MCMC-based launchers keep their configured fiducial default.
        parser = parser_for(
            mode="nautilus", project=source.parent, example=1,
            mcmc_config=True, fiducial_example=2,
        )
        assert parser.parse_args(args=[]).fiducial == source.parent / "EXAMPLE_EVALUATE2.yaml"

        for profile in ("1", "-1", "missing", "twice_ns"):
            try:
                load_model(filename=source, hybrid=False, mcmc_config=True, profile=profile)
            except ValueError as error:
                assert f"--profile {profile!r}" in str(error)
                assert "Choose one of: x, ns." in str(error)
            else:
                raise AssertionError(f"Accepted invalid profile name {profile!r}")
        """,
    )
    core = Path(__file__).resolve().parents[2]
    command = [
        sys.executable,
        "-c",
        code,
        str(source),
        str(fiducial),
    ]
    completed = run_worker(
        args=command,
        cwd=core,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert 0 == completed.returncode, completed.stdout + completed.stderr


def test_nautilus_effective_sample_target():
    """Read the shared target and check explicit options for a bounded test.

    The child process builds the launcher's Nautilus command parser and
    checks two things: without options, --neff (the target number of
    effective posterior samples) is 15000 and --maxfeval (the cap on
    likelihood calls) is 5000000; given explicit values, the parser keeps
    them. The other Nautilus tests rely on this to run with small budgets.
    """
    # Read launcher defaults from a child command so the bounded sample test uses the
    # user-facing options.
    core = Path(__file__).resolve().parents[2]
    code = (
        "from pathlib import Path\n"
        "from cocoa_hybrid_sampling import parser_for\n"
        "parser = parser_for(mode='nautilus', project=Path('.'), example=1)\n"
        "defaults = parser.parse_args(args=[])\n"
        "assert defaults.neff == 15000\n"
        "assert defaults.maxfeval == 5000000\n"
        "options = parser.parse_args(args=['--neff', '50', '--maxfeval', '100'])\n"
        "assert options.neff == 50 and options.maxfeval == 100\n"
    )
    command = [
        sys.executable,
        "-c",
        code,
    ]
    completed = run_worker(
        args=command,
        cwd=core,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert 0 == completed.returncode, completed.stdout + completed.stderr


@pytest.mark.parametrize("sample_case", [
    "discarded",
    "rejected",
    "retained",
])
def test_nautilus_posterior_output(
    tmp_path,  # directory for the YAML, sampler checkpoint and chain
    sample_case,  # whether the budget discards, rejects or keeps the batch
):
    """Check the checkpoint and chain from a one-batch Nautilus run.

    Nautilus first draws an exploration batch from the prior; when the
    live points hold less than the fraction --flive of the evidence (the
    integral of likelihood times prior), it may discard that batch as
    exploration only. The run is capped at 100 likelihood calls, one
    batch. The three cases:
      - "discarded": a flat likelihood with a high stopping fraction
        (0.5) discards the whole exploration batch and leaves zero
        effective samples;
      - "rejected": a likelihood finite only at the supplied start
        (x = y = 0) rejects every prior draw (log-likelihood minus
        infinity) and leaves undefined weights;
      - "retained": a flat likelihood that keeps the exploration batch
        gives the usual chain output, with a finite positive effective
        sample size.
    In the first two cases the checkpoint still holds 100 evaluated
    points, while the run summary reports zero posterior samples and no
    chain file is written.

    Arguments:
        tmp_path = directory for the YAML, sampler checkpoint and chain.
        sample_case = whether the budget discards, rejects or keeps the batch.
    Returns:
        None when the checkpoint, run summary and chain agree.
    """
    likelihood = "lambda x, y: 0.0"
    live_fraction = "0.01"
    if "rejected" == sample_case:
        likelihood = "lambda x, y: 0.0 if x == 0.0 and y == 0.0 else -float('inf')"
    if "discarded" == sample_case:
        # Ten live points hold one tenth of a flat 100-draw batch's evidence.
        # A threshold of one half then discards that batch as exploration.
        live_fraction = "0.5"
    config = {
        "likelihood": {"analytic": {"external": likelihood}},
        "params": {
            "x": {"prior": {"min": -1.0, "max": 1.0}},
            "y": {"prior": {"min": -1.0, "max": 1.0}},
        },
        "sampler": {"evaluate": {"override": {"x": 0.0, "y": 0.0}}},
    }
    source = tmp_path / "input.yaml"
    source.write_text(yaml.safe_dump(config, sort_keys=False))
    core = Path(__file__).resolve().parents[2]
    # The regular launcher runs in its own interpreter and owns the Cobaya
    # model. The test supplies a cheap YAML instead of survey data.
    command = [
        sys.executable,
        "-c",
        "from cocoa_hybrid_sampling import run\n"
        "run(mode='nautilus', project='.', hybrid=False)",
        "--input",
        str(source),
        "--root",
        str(tmp_path),
        "--outroot",
        "analytic",
        "--nlive",
        "10",
        "--maxfeval",
        "100",
        "--flive",
        live_fraction,
    ]
    run = run_worker(
        command,
        cwd=core,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert 0 == run.returncode, run.stdout + run.stderr

    chains = tmp_path / "chains"
    record = yaml.safe_load((chains / "analytic.yaml").read_text())
    assert 100 == record["evaluations"]
    assert not record["converged"]
    with h5py.File(chains / "analytic_checkpoint.hdf5", "r") as checkpoint:
        sampler = checkpoint["sampler"]
        scores = sampler["log_l_0"][:]
        discarded_exploration = sampler.attrs["_discard_exploration"]
    assert scores.shape == (100,)
    assert discarded_exploration == ("discarded" == sample_case)
    chain = chains / "analytic.1.txt"
    parameter_names = chains / "analytic.paramnames"
    if "retained" == sample_case:
        assert 100 == record["posterior_samples"]
        assert np.isclose(record["effective_samples"], 100.0)
        values = np.loadtxt(chain)
        assert np.isfinite(values).all()
        assert values.shape[1] == 5  # weight, -log like, x, y, chi2
        assert parameter_names.is_file()
        assert "chi2*" in parameter_names.read_text()
        # Two uniform priors of width two give constant -2 log posterior.
        # GetDist drops constant columns on load. Check this flat case on
        # disk and test the derived name with a varying score below.
        np.testing.assert_allclose(values[:, -1], 2.0*np.log(4.0))
    else:
        if "discarded" == sample_case:
            assert np.isfinite(scores).all()
        else:
            assert np.isneginf(scores).all()
        assert 0 == record["posterior_samples"]
        assert 0.0 == record["effective_samples"]
        assert record["log_evidence"] is None
        assert not chain.exists()
        assert not parameter_names.exists()


def test_plain_nautilus_reserves_score_name_before_sampling(tmp_path):
    """Reject an ambiguous output column before writing a checkpoint."""
    from cobaya.model import get_model
    from cocoa_hybrid_sampling import parser_for, run_nautilus

    info = {
        "likelihood": {"analytic": {"external": "lambda chi2, y: -0.5*(chi2+y)**2"}},
        "params": {name: {"prior": {"min": -1., "max": 1.}}
                   for name in ("chi2", "y")},
    }
    args = parser_for("nautilus", tmp_path, 1, hybrid=False).parse_args([])
    with get_model(info) as model:
        names = list(model.parameterization.sampled_params())
        with pytest.raises(ValueError, match="chi2 conflicts"):
            run_nautilus(model, None, args, tmp_path / "plain", names)
    assert not (tmp_path / "plain_checkpoint.hdf5").exists()


def test_plain_nautilus_full_posterior_score(tmp_path):
    """Use Cobaya's Gaussian and external priors in the saved score.

    The independent Gaussian prior belongs to Nautilus's draw measure;
    the external joint prior is already inside its saved likelihood.
    GetDist must expose the final score through the derived chi2 name.
    Undefined zero-weight rows carry no posterior mass and are omitted.
    """
    from cobaya.model import get_model
    from cocoa_hybrid_sampling import _plain_nautilus_rows
    from getdist import loadMCSamples

    info = {
        "likelihood": {
            "analytic": {"external": "lambda x, y: -0.5*(x+y)**2"},
        },
        "params": {
            "x": {"prior": {"dist": "norm", "loc": 0.2, "scale": 0.3}},
            "y": {"prior": {"min": -1.0, "max": 1.0}},
        },
        "prior": {
            "joint": "lambda x, y: -0.5*((x-y)/0.4)**2",
        },
    }
    model = get_model(info)
    try:
        points = np.array([
            [0.1, 0.2], [-0.3, 0.4], [0.3, -0.4], [-0.1, -0.2],
            [0.0, 0.0],
        ])
        results = [model.logposterior(point, cached=False)
                   for point in points[:4]]
        log_like = np.array([
            result.loglike + sum(result.logpriors[1:])
            for result in results
        ] + [-np.inf])
        log_weight = np.array([np.log(0.1), np.log(0.2),
                               np.log(0.3), np.log(0.4), -np.inf])
        rows = _plain_nautilus_rows(model, points, log_weight, log_like)
        assert rows.shape == (4, 5)
        assert np.allclose(rows[:, 0], np.array([0.1, 0.2, 0.3, 0.4]))
        assert np.array_equal(rows[:, 1], -log_like[:4])
        assert np.array_equal(rows[:, 2:4], points[:4])
        assert np.allclose(rows[:, 4],
                           [-2*result.logpost for result in results])
        assert not np.allclose(rows[:, 4], 2*rows[:, 1])
        with pytest.raises(ValueError, match="positive-weight"):
            _plain_nautilus_rows(model, points[:1],
                                 log_weight[:1], np.array([-np.inf]))

        prefix = tmp_path / "analytic"
        np.savetxt(str(prefix)+".1.txt", rows,
                   header="weight neg_log_likelihood x y chi2")
        (tmp_path / "analytic.paramnames").write_text(
            "x x\ny y\nchi2* \\chi^2_{\\rm post}\n")
        samples = loadMCSamples(str(prefix), no_cache=True,
                                settings={"ignore_rows": 0})
        assert np.allclose(samples.getParams().chi2, rows[:, 4])
    finally:
        model.close()


def test_nautilus_resumes_checkpoint(tmp_path):
    """Resume a bounded sample with the default likelihood-call budget.

    Three launcher runs share one checkpoint:
      1. a run capped at --maxfeval 100 stops unconverged with 100
         positively weighted samples in its chain;
      2. --resume with a changed --nlive (11 instead of 10) must fail
         before it touches the checkpoint (its bytes stay identical);
      3. --resume with the same settings and the default call cap
         continues until --neff 150 effective samples, and its chain
         replaces the first one (the weights in column 0 sum to one).

    Arguments:
        tmp_path = pytest's temporary directory for the YAML and outputs.
    """
    # A resume must retain the existing checkpoint bytes when changed settings make it
    # incompatible.
    config = {
        "likelihood": {"analytic": {"external": "lambda x, y: 0.0"}},
        "params": {
            "x": {"prior": {"min": -1.0, "max": 1.0}},
            "y": {"prior": {"min": -1.0, "max": 1.0}},
        },
        "sampler": {"evaluate": {"override": {"x": 0.0, "y": 0.0}}},
    }
    source = tmp_path / "input.yaml"
    source.write_text(yaml.safe_dump(config, sort_keys=False))
    core = Path(__file__).resolve().parents[2]
    command = [
        sys.executable,
        "-c",
        "from cocoa_hybrid_sampling import run\n"
        "run(mode='nautilus', project='.', hybrid=False)",
        "--input",
        str(source),
        "--root",
        str(tmp_path),
        "--outroot",
        "analytic",
        "--nlive",
        "10",
        "--flive",
        "0.09",
        "--neff",
        "150",
    ]
    bounded = run_worker(
        command + ["--maxfeval", "100"],
        cwd=core,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert 0 == bounded.returncode, bounded.stdout + bounded.stderr
    prefix = tmp_path / "chains" / "analytic"
    checkpoint = prefix.with_name("analytic_checkpoint.hdf5")
    chain = prefix.with_suffix(".1.txt")
    record = prefix.with_suffix(".yaml")
    first = yaml.safe_load(record.read_text())
    assert 100 == first["evaluations"] and not first["converged"]
    assert len(np.loadtxt(chain)) == first["posterior_samples"] == 100

    original_checkpoint = checkpoint.read_bytes()
    invalid = run_worker(
        command + [
            "--resume",
            "--nlive",
            "11",
        ],
        cwd=core,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert 0 != invalid.returncode
    assert "nlive was 10, requested 11" in invalid.stdout + invalid.stderr
    assert checkpoint.read_bytes() == original_checkpoint

    resumed = run_worker(
        command + ["--resume"],
        cwd=core,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert 0 == resumed.returncode, resumed.stdout + resumed.stderr
    assert "Resuming nautilus run" in resumed.stdout
    result = yaml.safe_load(record.read_text())
    assert result["converged"] and 150 <= result["effective_samples"]
    assert 5_000_000 == result["maxfeval"] and 100 < result["evaluations"]
    samples = np.loadtxt(chain)
    assert len(samples) == result["posterior_samples"]
    np.testing.assert_allclose(samples[:, 0].sum(), 1.0)
    with h5py.File(checkpoint, "r") as saved:
        assert saved["sampler"].attrs["n_like"] == result["evaluations"]


def test_minimize_refuses_a_leftover_result_table(tmp_path):
    """Refuse to start when a result table of the same name already exists.

    An interrupted minimization can leave chains/<outroot>.txt without its
    JSON record. A restart with the same --outroot must stop before it
    samples, and the leftover table must keep its bytes.
    """
    config = {
        # Minimize runs only in the hybrid mode, which requires
        # use_emulator: 2 in every likelihood and a fixed mnu = 0.06 eV,
        # and which writes print_datavector: False into the likelihood
        # options. Cobaya rejects options an inline external lambda does
        # not declare, so the toy likelihood is a small class (toylike.py,
        # written below) carrying both names as class attributes.
        "likelihood": {"toylike.Toy": {"python_path": str(tmp_path),
                                       "use_emulator": 2}},
        "params": {"x": {"prior": {"min": -1.0, "max": 1.0}},
                   "mnu": {"value": 0.06}},
        "sampler": {"evaluate": {"override": {"x": 0.0}}},
    }
    # The outer literal uses ''' so the toy's own docstrings can use """.
    (tmp_path / "toylike.py").write_text(
        dedent(
            '''
        from cobaya.likelihood import Likelihood


        class Toy(Likelihood):
            """A Gaussian in the sampled x that accepts the hybrid options.

            use_emulator and print_datavector are class attributes so
            Cobaya accepts the option the input YAML carries and the one
            the launcher writes; the toy itself uses neither.
            """

            use_emulator = 2
            print_datavector = False

            def get_requirements(self):
                """Request x and mnu, so the fixed mnu has a consumer."""
                return {"x": None, "mnu": None}

            def logp(self, **params_values):
                """Return the log likelihood -x^2/2 at the sampled x."""
                return -0.5*self.provider.get_param("x")**2
        ''',
        ),
    )
    source = tmp_path / "input.yaml"
    source.write_text(yaml.safe_dump(config, sort_keys=False))
    chains = tmp_path / "chains"
    chains.mkdir()
    leftover = chains / "analytic.txt"
    leftover.write_text("# x minus2_log_posterior\n0.0 0.0\n")
    core = Path(__file__).resolve().parents[2]
    command = [
        sys.executable,
        "-c",
        "from cocoa_hybrid_sampling import run\n"
        "run(mode='minimize', project='.', hybrid=True)",
        "--input",
        str(source),
        "--root",
        str(tmp_path),
        "--outroot",
        "analytic",
    ]
    run = run_worker(
        command,
        cwd=core,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert 0 != run.returncode, (
        "the minimizer started although chains/analytic.txt existed:\n"
        + run.stdout + run.stderr)
    assert "already exists" in run.stdout + run.stderr, run.stdout + run.stderr
    assert "# x minus2_log_posterior\n0.0 0.0\n" == leftover.read_text(), (
        "the leftover result table was modified")


# ---------------------------------------------------------------------------
# matter emulator draws
# ---------------------------------------------------------------------------
# Tests for how the emulator comparison and the N-models check choose points.
#
# What the tested code does in the pipeline
# -----------------------------------------
# Two shared checks evaluate a likelihood at many test cosmologies. The
# emulator-versus-CAMB comparison scores the full emulator route against a
# separate CAMB-only evaluation at fixed points. The N-models check
# evaluates an example at many random broad-prior models, to probe the
# numerical settings far from the fiducial model. Both depend on how their
# points are drawn and recorded, and that machinery (in
# shared_test_units/emulator.py, suites.py and common.py) is what this
# file tests, with toy models and toy configurations, no CAMB and no
# compiled interface, so the tests run in seconds.
#
# Terms used below. The "sigma8 window" keeps a broad draw only when the
# CAMB sigma8 (the amplitude of matter fluctuations in 8 Mpc/h spheres)
# falls inside the range the emulators were trained on. The "focused
# draw" takes 25 points from a saved Fisher summary (center, covariance
# and bounds of the local Gaussian approximation to the posterior): 13
# inside the joint 68% region and 12 in the 68-95% shell. A point table
# is an npz record of drawn points whose coordinates can be regenerated
# from the stored per-row seeds; "held" rows keep the parameters named by
# the reader's hold argument at their fiducial values, which isolates the
# mechanism under study.
#
# Why these tests exist, and how each works
# -----------------------------------------
# Silent point-selection errors do not crash: they quietly test the wrong
# region, drop failures, or break reproducibility. Each test pins one
# rule:
#
#   - test_excluded_finite_row_cannot_inflate_e5_pass_count: the score
#     counters of the emulator comparison count only rows that were
#     actually scored, and a row with a nonfinite reference or a sigma8
#     outside the window leaves the reference incomplete instead of
#     raising the pass rate;
#   - test_unknown_dark_energy_model_has_no_implicit_emul2_match: a CAMB
#     dark energy model with no declared EMUL2 support adapter is refused
#     instead of silently mapped to the CPL (w0, wa) networks;
#   - test_focused_draw_filters_matched_support_before_selection: the
#     focused draw rejects proposals outside the EMUL2 support caps and
#     the sigma8 window before selecting the 13 + 12 split, applies the
#     window identically through the scalar and the batched interface,
#     writes byte-identical outputs for equal seeds, and carries fixed
#     parameters through unchanged;
#   - test_window_draws_keep_failures: the window filter keeps the first
#     n_models candidates inside the window and also keeps every point
#     whose evaluation failed (nonfinite likelihood or sigma8, an
#     exception, missing derived values), so the scoring run records the
#     failure instead of hiding it; finite points outside the window are
#     counted as discarded;
#   - test_window_draws_cap: a window no candidate ever enters stops with
#     an error after 20 times n_models draws instead of looping forever;
#   - test_nmodels_box_override_skips_unsampled: a box override applies
#     only to parameters with uniform priors; fixed and Gaussian-prior
#     parameters are skipped, and an override outside the frozen box is
#     refused;
#   - test_nmodels_current_info_keeps_example_settings: the ordinary side
#     of the N-models check is the example exactly as its samplers run it
#     (its CAMB controls and its intrinsic-alignment model); only the
#     pushed side raises to the high-accuracy settings, and never lowers
#     a CAMB control the example set higher;
#   - test_analysis_prior_and_focused_draw_boundaries: the shared
#     analysis-prior cuts (Omega_m < 0.475, 0.89 <= n_s <= 1.04) tighten
#     the example's own bounds before any draw, and the focused draw
#     keeps nuisance columns so cosmology and nuisance parameters stay
#     jointly drawn;
#   - test_independent_stress_point_table and
#     test_stress_point_table_sigma8_record: the point-table reader
#     regenerates coordinates from the stored seeds and refuses a changed
#     coordinate, a changed held row, a boundary violation, a broken
#     source record or an unexplained seed replacement;
#   - test_gaussian_prior_draws and test_stress_point_table_gaussian_record:
#     Gaussian-prior parameters are drawn from their declared priors
#     (truncation bounds and hard external cuts respected), the same seed
#     reproduces the same values, and the table reader redraws those
#     columns from the row seeds and refuses any altered value.
#
# A failure means the point-selection logic changed, not the physics: the
# fixtures are synthetic and seeded. Run this file with pytest from the
# activated Cocoa environment.


WINDOW = (0.6, 1.0)


def test_excluded_finite_row_cannot_inflate_e5_pass_count():
    """Check that unscored rows cannot inflate the comparison's pass counts.

    The score counters receive the per-point distances and a mask of rows
    that were actually scored. A masked row must not count as scored or
    passed, and the completeness check must mark a row with a nonfinite
    reference or a sigma8 outside the training window as incomplete.
    Otherwise an unsupported cosmology would silently raise the reported
    pass rate of the emulator-versus-CAMB comparison.
    """
    # The finite but unscored row tests that pass counts come from selected comparisons,
    # not all stored distances.
    distances = np.array([0.1, 0.01, 2.0, np.nan])
    scored = np.array([True, False, True, True])
    counts = _matter_emulator_score_counts(distances, scored, limit=1.0)
    assert counts["scored"] == 3
    assert counts["passed"] == 1
    assert counts["below"][0.2] == 1
    assert counts["at_least_four"] == 0
    # Isolate a missing CAMB prediction from a missing sigma8. Either
    # failure must be detected even if the other column is finite.
    finite = np.array([True, True, False, True])
    for window, last_ok in ((WINDOW, False), (None, True)):
        complete = _matter_emulator_reference_complete(
            scored=scored,
            finite_reference=finite,
            camb_sigma8=np.array([0.8, 0.8, 0.9, np.nan]),
            sigma8_window=window,
        )
        assert complete.tolist() == [True, False, False, last_ok]


def test_hubble_network_at_fixed_dark_energy(tmp_path):
    """A CPL network covers LambdaCDM. The reverse fails even for fixed w."""
    from shared_test_units.emulator import _matter_emulator_support

    folder = tmp_path / "tests/baseline_yamls"
    folder.mkdir(parents=True)
    path = folder / "EXAMPLE_EMUL2_EVALUATE1.yaml"
    info = {
        "params": {"w": {"value": -1.}, "wa": 0.},
        "theory": {"camb": {"extra_args": {"dark_energy_model": "ppf"}}},
    }
    for inputs in (["H0", "w", "wa"], ["H0"]):
        example = {
            "likelihood": {"toy.survey": {}},
            "theory": {"emulbaosn": {"extra_args": {"ord": [inputs]}}},
        }
        path.write_text(yaml_dump(example))
        for w in (-1., -0.9):
            info["params"]["w"] = {"value": w}
            _, _, matched = _matter_emulator_emul2_example(
                project=tmp_path,
                info=info,
                likelihood_name="toy.survey",
            )
            assert matched == (-1. == w or "wa" in inputs)

    example["prior"] = {"emulator_w0pwa_cap": "lambda w0pwa: 0. if w0pwa < -0.7 else -np.inf"}
    inside, _ = _matter_emulator_support(
        example=example,
        points=[{}, {"wa": 0.4}],
        info=info,
    )
    assert [True, False] == inside.tolist()


def test_unknown_dark_energy_model_has_no_implicit_emul2_match(tmp_path):
    """Check that an unknown dark energy model is refused, never guessed.

    The EMUL2 background networks are trained for the CPL expansion
    (w(a) = w0 + wa(1 - a)). An input whose CAMB block names another
    dark_energy_model must raise and ask for an explicit support adapter:
    mapping it silently onto the CPL networks would compare the emulator
    against a background it was never trained for.
    """
    # An unfamiliar dark-energy model cannot silently inherit the audited emulator
    # route.
    info = {
        "params": {},
        "theory": {"camb": {"extra_args": {"dark_energy_model": "oscillatory"}}},
    }
    with pytest.raises(ValueError, match="explicit support adapter"):
        _matter_emulator_emul2_example(tmp_path, info, "toy.survey")


def _toy_summary(
    names,  # Fisher coordinate names
    center,  # Fisher center, one value per name
    sigma,  # standard deviation of each coordinate (diagonal covariance)
    lower,  # lower prior bound of each coordinate
    upper,  # upper prior bound of each coordinate
):
    """Return a toy Fisher summary: center, diagonal covariance and bounds.

    The focused draw reads only this summary (the committed
    reference.json and bounded_covariance.txt of a real reference).
    """
    return {
        "names": list(names),
        "center": np.asarray(center, dtype=np.float64),
        "covariance": np.diag(np.asarray(sigma, dtype=np.float64)**2),
        "lower": np.asarray(lower, dtype=np.float64),
        "upper": np.asarray(upper, dtype=np.float64),
    }


def test_focused_draw_filters_matched_support_before_selection(tmp_path):
    """Check that support filtering happens before the 13 + 12 selection.

    The toy Fisher summary is centered where many proposals violate the
    EMUL2 caps on w and w0 + wa and a toy sigma8 window rejects large
    nuisance values. The draw must reject those proposals first and only
    then select 13 points inside the joint 68% radius and 12 in the
    68-95% shell, so the committed counts refer to supported points. The
    test also proves three interface properties: equal seeds give
    byte-identical files, the batched window callback selects exactly the
    same points as the scalar one (and is actually called in batches),
    and a parameter the example fixes passes through unchanged.
    """
    names = ["omegam", "ns", "As_1e9", "w", "w0pwa", "nuisance"]
    summary = _toy_summary(
        names=names,
        center=[0.30, 0.96, 2.1, -1.2, -0.9, 10.0],
        sigma=[0.01, 0.01, 0.1, 0.1, 0.1, 1.0],
        lower=[0.2, 0.89, 1.0, -2.0, -2.0, -np.inf],
        upper=[0.475, 1.04, 3.5, -0.01, -0.4, np.inf],
    )
    example = {"prior": {
        "emulator_w_cap": "lambda w: 0.0 if w >= -1.35 else -np.inf",
        "emulator_w0pwa_cap": (
            "lambda w0pwa: 0.0 if w0pwa <= -0.7 else -np.inf"
        ),
    }}
    base = {
        "omegam": 0.30,
        "ns": 0.96,
        "As_1e9": 2.1,
        "w": -1.2,
        "w0pwa": -0.9,
        "nuisance": 10.0,
        "fixed": 7.0,
    }
    info = {"params": {name: {"value": value} for name, value in base.items()}}

    def toy_window(point):
        # the toy sigma8 window rejects a large nuisance value
        return point["nuisance"] < 11.0

    window_batches = []

    def toy_window_batch(points):
        """Check the same exact window for each point in its input order."""
        accepted = []
        window_batches.append([point["nuisance"] for point in points])
        for point in points:
            accepted.append(toy_window(point))
        return accepted

    paths = []
    for folder in ("first", "second"):
        paths.append(draw_matter_emulator_focused_points(
            summary=summary,
            destination=tmp_path / folder,
            seed=10137,
            base_point=base,
            support_example=example,
            support_info=info,
            window_check=toy_window,
            window_label="toy sigma8 in [0.6, 1.0]",
        ))
    draw_matter_emulator_focused_points(
        summary=summary,
        destination=tmp_path / "batch",
        seed=10137,
        base_point=base,
        support_example=example,
        support_info=info,
        window_check=None,
        window_batch=toy_window_batch,
        window_label="toy sigma8 in [0.6, 1.0]",
    )
    assert paths[0].read_bytes() == paths[1].read_bytes()
    for filename in (
        "focused_points.txt",
        "focused_definition.txt",
        "focused_selection.json",
    ):
        scalar_file = tmp_path / "first" / filename
        batch_file = tmp_path / "batch" / filename
        assert scalar_file.read_bytes() == batch_file.read_bytes()
    assert 1 < len(window_batches)
    assert any(1 < len(points) for points in window_batches)
    rows = np.genfromtxt(paths[0], names=True)
    assert rows.shape == (25,)
    assert all(rows["w"] >= -1.35)
    assert all(rows["w0pwa"] <= -0.7)
    assert all(rows["nuisance"] < 11.0)
    assert set(rows["fixed"]) == {7.0}
    selection = json.loads((tmp_path / "first/focused_selection.json").read_text())
    assert 13 == sum(selection["inner"]) and 25 == len(selection["inner"])
    assert selection["rejected"]["emul2_support"] > 0
    assert selection["rejected"]["camb_sigma8_window"] > 0
    for flag, radius2 in zip(selection["inner"], selection["radius2"]):
        if flag:
            assert radius2 <= selection["inner_limit"]
        else:
            assert selection["inner_limit"] < radius2 <= selection["joint_95_limit"]


class ToyModel:
    """A stand-in for a Cobaya model whose point carries its own result.

    The point's "s8" entry is the sigma8 the evaluation reports, "loglike"
    (default 0) its log-likelihood; "fail" makes the evaluation raise, and
    "no_derived" returns no derived values, as Cobaya does at a point
    outside the prior.
    """

    parameterization = SimpleNamespace(derived_params=lambda: {"sigma8": None})

    def logposterior(
        self,
        params_values,  # sampled parameter values
        cached,  # allow use of the previous Cobaya result
    ):
        if params_values.get("fail"):
            raise RuntimeError("toy evaluation failure")
        derived = [] if params_values.get("no_derived") else [params_values["s8"]]
        return SimpleNamespace(loglike=params_values.get("loglike", 0.0), derived=derived)


def test_window_draws_keep_failures():
    """Check which draws the sigma8 window keeps and which it discards.

    The filter walks the candidates and extra draws until it has n_models
    kept points. It must keep points inside the window and every point
    whose evaluation failed (nonfinite sigma8, minus-infinite likelihood,
    an exception, or missing derived values), because the scoring run has
    to record those failures; a dropped failure would make a broken
    region look clean. Finite points outside the window are the only ones
    discarded, and they are counted. The batched window interface must
    keep exactly the same points as the scalar one.
    """
    # Keep failed draws visible so a sigma8 filter cannot make an inaccurate region
    # disappear.
    model = ToyModel()
    candidates = [
        {"s8": 0.5},
        {"s8": 0.7},
        {"s8": np.nan},
        {"s8": 1.2},
        {"s8": 0.8, "loglike": -np.inf},
    ]
    extra = {
        5: {"s8": 1.01},
        6: {"s8": 0.9, "fail": True},
        7: {"s8": 0.0, "no_derived": True},
        8: {"s8": 0.6},
    }
    kept, discarded = _matter_emulator_window_draws(
        candidates,
        lambda index: extra[index],
        lambda point: _inside_sigma8_window(
            model,
            point,
            WINDOW,
        ),
        n_models=6,
    )
    assert 0.7 == kept[0]["s8"]
    assert np.isnan(kept[1]["s8"])
    assert kept[2]["loglike"] == -np.inf
    assert kept[3].get("fail") and kept[4].get("no_derived")
    assert 0.6 == kept[5]["s8"]
    assert 3 == discarded

    batches = []

    def window_batch(points):
        batches.append(len(points))
        return [_inside_sigma8_window(model, point, WINDOW) for point in points]

    batch_kept, batch_discarded = _matter_emulator_window_draws(
        candidates=candidates,
        draw=lambda index: extra[index],
        inside=None,
        n_models=6,
        window_batch=window_batch,
    )
    assert batch_discarded == discarded
    assert all(left is right for left, right in zip(batch_kept, kept, strict=True))
    assert [6, 3] == batches


def test_window_draws_cap():
    """Check that a window no draw can satisfy stops instead of looping.

    Every draw lands outside the window, so no point is ever kept. The
    filter must give up after 20 times n_models draws (here 40) with a
    ValueError naming the window, in both the scalar and the batched
    interface. Without the cap, a wrong window or a broken emulator
    support region would spin forever inside an unattended run.
    """
    # An impossible support window needs a finite stopping rule instead of an endless
    # redraw loop.
    calls = []

    def draw(index):
        calls.append(index)
        return {"s8": 2.0}

    with pytest.raises(
        ValueError,
        match="random draws have CAMB sigma8 inside the window",
    ):
        _matter_emulator_window_draws(
            [],
            draw,
            lambda point: _inside_sigma8_window(
                ToyModel(),
                point,
                WINDOW,
            ),
            n_models=2,
        )
    assert calls == list(range(40))

    calls.clear()
    batch_lengths = []

    def outside_batch(points):
        """Reject every point while recording the batch sizes."""
        batch_lengths.append(len(points))
        return [False] * len(points)

    with pytest.raises(
        ValueError,
        match="random draws have CAMB sigma8 inside the window",
    ):
        _matter_emulator_window_draws(
            candidates=[],
            draw=draw,
            inside=None,
            n_models=2,
            window_batch=outside_batch,
        )
    assert calls == list(range(40))
    assert 40 == sum(batch_lengths)


class ToyHarness(CocoaTestHarness):
    """A stand-in for a project's test harness with an in-memory configuration.

    CocoaTestHarness normally loads a project's frozen example
    configuration and fiducial point from committed files. This subclass
    returns a small dictionary and point supplied by the test instead, so
    nmodels_points can be exercised without a project checkout. Only the
    two loaders are replaced; the drawing logic under test is inherited
    unchanged.
    """

    def __init__(
        self,
        info,  # Cobaya configuration returned to the test
        point,  # sampled cosmological values of the test
    ):
        self.info = info
        self.point = point

    def load_frozen_info(
        self,
        example,  # configuration key in the project examples
        tatt=False,  # activate the tidal-alignment and tidal-torquing model
        **kwargs,  # additional options of the model configuration
    ):
        return self.info

    def load_frozen_point(self, example):
        return dict(self.point)


def test_nmodels_box_override_skips_unsampled():
    """Check which parameters an N-models box override may touch.

    A box override narrows the uniform prior range a broad draw uses. It
    must apply only to parameters the example samples with a uniform
    prior: a fixed parameter stays out of the drawn points, and a
    Gaussian-prior parameter keeps its fiducial value here (its scatter
    is handled by the Gaussian draw, not by a box). An override whose
    range falls outside the frozen box must be refused, because it would
    silently test a region the example cannot reach.
    """
    # Only sampled coordinates can widen a draw box; fixed parameters keep their
    # configured values.
    info = {"params": {
        "x": {"prior": {"min": 0.0, "max": 1.0}},
        "z": {"prior": {
            "dist": "norm",
            "loc": 0.1,
            "scale": 0.01,
        }},
        "y": 0.3,
    }}
    harness = ToyHarness(info, {"x": 0.5, "z": 0.1})
    points, _ = harness.nmodels_points(
        "toy",
        box_overrides={
            "x": (0.2, 0.3),
            "y": (0.0, 1.0),
            "z": (0.0, 1.0),
        },
        n_models=20,
        seed=7,
    )
    assert all(0.2 <= point["x"] <= 0.3 for point in points)
    assert all(0.1 == point["z"] for point in points)
    assert all("y" not in point for point in points)
    with pytest.raises(ValueError, match="inside the frozen box"):
        harness.nmodels_points(
            "toy",
            box_overrides={"x": (0.5, 1.5)},
            n_models=1,
        )


# A survey likelihood class the toy example names, so Cobaya's
# update_info resolves the example's options without a compiled
# interface. The module name is unique to this file.
TOY_LIKELIHOOD_MODULE = """from cobaya.likelihood import Likelihood


class Survey(Likelihood):
    \"\"\"Toy survey likelihood: only its options are read.\"\"\"

    accuracyboost = 1.0
    integration_accuracy = 0
    IA_model = 0
    print_datavector = True

    def logp(self, **params_values):
        return 0.0
"""


@pytest.mark.parametrize("angular_boost", [None, 1., 5.])
def test_nmodels_current_info_keeps_example_settings(tmp_path, angular_boost):
    """The ordinary N-models side is the example's own CAMB and IA model.

    The toy example is a TATT case (IA_model 1) with CAMB settings no
    shared baseline uses (AccuracyBoost 1.1, k_per_logint 50, kmax 60).
    The ordinary configuration must keep all four; the pushed one keeps
    the IA model, raises the likelihood to the project's
    HIGH_ACCURACY_LIKELIHOOD and applies the fine CAMB angular grid. Each
    other numerical CAMB control takes the larger of the example's and
    HIGH_ACCURACY_CAMB_EXTRA_ARGS's value
    (kmax stays 60, above the pushed 50).
    """
    from shared_test_units import HIGH_ACCURACY_CAMB_EXTRA_ARGS
    from shared_test_units.suites import nmodels_current_info

    project = tmp_path / "toy_project"
    (project / "tests").mkdir(parents=True)
    (project / "nmodels_toy_likelihood.py").write_text(TOY_LIKELIHOOD_MODULE)
    example_camb = {
        "AccuracyBoost": 1.1,
        "k_per_logint": 50,
        "kmax": 60.0,
        "halofit_version": "mead2020",
        "nnu": 3.046,
        "standard_neutrino_neff": 3.046,
    }
    if angular_boost is not None:
        example_camb["lAccuracyBoost"] = angular_boost
    (project / "EXAMPLE_EVALUATE2.yaml").write_text(
        yaml_dump(
            {
                "likelihood": {"toy.survey": {
                    "class": "nmodels_toy_likelihood.Survey",
                    "python_path": str(project),
                    "IA_model": 1,
                    "print_datavector": True,
                }},
                "theory": {"camb"
                    : {"path": "example/camb", "extra_args": dict(example_camb)}},
                "params": {"H0": {"prior": {"min": 60.0, "max": 80.0}}},
                "sampler": {"evaluate": {"override": {"H0": 67.0}}},
                "output": "chains/toy",
            },
        ),
    )
    # the project's cocoa_test_utils module, reduced to what the function reads
    u = SimpleNamespace(
        TESTS_DIR=str(project / "tests"),
        EXAMPLES={"example2": {
            "provenance": "EXAMPLE_EVALUATE2.yaml",
            "likelihood": "toy.survey",
        }},
        HIGH_ACCURACY_LIKELIHOOD={"accuracyboost": 3.0, "integration_accuracy": 4},
    )

    ordinary, fiducial = nmodels_current_info(u=u, example="example2")
    assert fiducial == {"H0": 67.0}
    camb = ordinary["theory"]["camb"]["extra_args"]
    for key, value in example_camb.items():
        assert camb[key] == value, f"ordinary CAMB {key} = {camb[key]}, example {value}"
    options = ordinary["likelihood"]["toy.survey"]
    assert 1 == options["IA_model"], "the ordinary side must keep the example's TATT"
    assert 1.0 == options["accuracyboost"] and 0 == options["integration_accuracy"]
    assert options["print_datavector"] is False

    pushed, _ = nmodels_current_info(
        u=u,
        example="example2",
        high_accuracy=True,
    )
    camb = pushed["theory"]["camb"]["extra_args"]
    expected = dict(HIGH_ACCURACY_CAMB_EXTRA_ARGS)
    expected["kmax"] = 60.0
    expected["lAccuracyBoost"] = max(4., angular_boost or 1.)
    for key, value in expected.items():
        assert camb[key] == value, f"pushed CAMB {key} = {camb[key]}, expected {value}"
    options = pushed["likelihood"]["toy.survey"]
    assert 1 == options["IA_model"], "the pushed side must keep the example's TATT model"
    assert 3.0 == options["accuracyboost"] and 4 == options["integration_accuracy"]


def test_analysis_prior_and_focused_draw_boundaries(tmp_path):
    """Check that the shared analysis-prior cuts tighten every draw boundary.

    All projects intersect their own priors with the emulator-friendly
    cuts Omega_m < 0.475 and 0.89 <= n_s <= 1.04. The configuration
    reader must apply them even when the example's prior is wider, and
    the focused draw must reject proposals beyond them even when the
    Fisher region leans against the edge. The test also pins two
    reproducibility properties: the same seed rewrites a byte-identical
    point file, and nuisance columns survive into the output (dropping
    one would break the joint cosmology-nuisance draw), with extra
    base-point parameters carried through at their fixed values.
    """
    from shared_test_units.emulator import (
        _matter_emulator_configuration,
        draw_matter_emulator_focused_points,
    )

    fiducial = {
        "omegam": 0.3,
        "ns": 0.96,
        "As_1e9": 2.1,
        "H0": 70.0,
    }
    source = tmp_path / "benchmark.yaml"
    source.write_text(yaml_dump({
        "sampler": {"evaluate": {"override": fiducial}},
        "params": {
            "omegam": {"prior": {"min": 0.1, "max": 0.5}},
            "ns": {"prior": {"min": 0.87, "max": 1.07}},
            "As_1e9": {"prior": {"min": 1.01, "max": 3.5}},
            "H0": {"prior": {"min": 60, "max": 82}},
            "omegab": 0.049,
            "w": -1.0,
        },
        "likelihood": {"survey": {}},
    }))
    _, _, bounds, _, _ = _matter_emulator_configuration(source)
    inside = np.nextafter(0.475, -np.inf)
    assert bounds["omegam"][1] == inside
    assert bounds["ns"] == (0.89, 1.04)

    # A Fisher region centered next to the Omega_m and ns edges of the
    # analysis box: proposals beyond 0.475 or 1.04 are rejected even
    # though the wider prior bounds (0.5, 1.07) allow them.
    names = ["omegam", "ns", "DZ_source"]
    summary = _toy_summary(
        names=names,
        center=[0.47, 1.035, 0.0],
        sigma=[0.01, 0.01, 0.01],
        lower=[0.1, 0.87, -0.1],
        upper=[0.5, 1.07, 0.1],
    )
    path = draw_matter_emulator_focused_points(
        summary=summary,
        destination=tmp_path,
        seed=137,
    )
    first = path.read_bytes()
    points = np.loadtxt(path)
    # Dropping the nuisance column would break the joint draw and its
    # correlation with cosmology, even if both cosmological rows survived.
    assert "DZ_source" in path.read_text().splitlines()[0]
    assert (25, 3) == points.shape
    assert np.all(points[:, 0] < 0.475) and np.all(points[:, 1] <= 1.04)
    selection = json.loads((tmp_path / "focused_selection.json").read_text())
    assert selection["rejected"]["analysis_box"] > 0
    assert 13 == sum(selection["inner"])
    draw_matter_emulator_focused_points(summary=summary, destination=tmp_path, seed=137)
    assert first == path.read_bytes()
    base = {"ns": 0.96, "omegam": 0.3, "DZ_source": 0.0, "TATT_only": 0.05}
    path = draw_matter_emulator_focused_points(
        summary=summary,
        destination=tmp_path,
        seed=137,
        base_point=base,
    )
    full = np.genfromtxt(path, names=True)
    assert set(full.dtype.names) == set(base)
    assert np.all(full["TATT_only"] == 0.05)
    np.testing.assert_array_equal(full["DZ_source"], points[:, 2])


@pytest.mark.parametrize(
    "change, message",
    [
        ("digest", "has changed"),
        ("upper_matter", "outside Omega_m or ns"),
        ("upper_tilt", "outside Omega_m or ns"),
        ("lower_tilt", "outside Omega_m or ns"),
        ("external", "outside the current prior"),
        ("held", "changed a held parameter"),
        ("source", "source record"),
        ("seed", "source record"),
    ],
)
def test_independent_stress_point_table(tmp_path, change, message):
    """Check every refusal of the saved broad point table.

    The table reader rebuilds trust in a committed point table before an
    expensive run reads it. The "none" baseline accepts a valid record of
    50 rows with 25 held rows. Each other parameter breaks one guarantee:
    a changed file digest, a coordinate at or beyond the Omega_m and n_s
    analysis cuts, a point outside an external prior cut, a held row
    whose held parameter moved off the fiducial, an unfinished source
    record, and a seed replaced without its recorded reason. Each must
    raise with the matching message; accepting any of them would let an
    expensive run score points that no longer match their provenance.
    """
    # Perturb boundary rows so table validation sees independent stress failures.
    from shared_test_units.common import sha256_of
    from shared_test_units.suites import _nmodels_table_points

    slots = np.arange(50)
    values = np.tile([0.3, 0.89, 2.], (50, 1))
    values[0] = [np.nextafter(0.475, -np.inf), 1.04, 1.6]
    values[2, 0] = 0.15  # The project controls the lower matter-density bound.
    info = {"params": {
        "omegam": {"prior": {"min": 0.1, "max": 0.5}},
        "ns": {"prior": {"min": 0.87, "max": 1.07}},
        "bias": {"prior": {"min": 0., "max": 3.}},
    }, "prior": {"bias_cut": "lambda bias: 0. if bias < 2.5 else -np.inf"}}
    record = {
        "names": ["omegam", "ns", "bias"],
        "values": values,
        "held": slots % 2 == 1,
        "source_rows": slots,
        "original_seeds": 137 + slots,
        "seeds": 137 + slots,
        "replacement": slots == 0,
        "source_sha256": "a" * 64,
        "source_revision": "b" * 40,
    }
    record["seeds"][0] = 187
    path = tmp_path / "points.npz"
    np.savez(file=path, **record)
    args = {
        "path": path,
        "expected_hash": sha256_of(path),
        "info": info,
        "fiducial": {"omegam": 0.3, "ns": 0.96, "bias": 2.},
        "hold": ("bias",),
        "amplitude_cut": None,
    }
    points, held = _nmodels_table_points(**args)
    assert len(points) == 50 and sum(held) == 25
    if change == "digest":
        record["proposal"] = "altered source description"
    elif change == "upper_matter":
        values[0, 0] = 0.475
    elif change == "upper_tilt":
        values[0, 1] = np.nextafter(1.04, np.inf)
    elif change == "lower_tilt":
        values[0, 1] = np.nextafter(0.89, -np.inf)
    elif change == "external":
        values[0, 2] = 2.5
    elif change == "held":
        values[1, 2] = 1.99
    elif change == "source":
        record["source_revision"] = "pending"
    elif change == "seed":
        record["seeds"][0] = 138
    np.savez(file=path, **record)
    if change != "digest":
        args["expected_hash"] = sha256_of(path)
    with pytest.raises(ValueError, match=message):
        _nmodels_table_points(**args)


@pytest.mark.parametrize("change", ["none", "window", "gap", "previous"])
def test_stress_point_table_sigma8_record(tmp_path, change):
    """Check the sigma8 bookkeeping of replaced rows in the point table.

    When a drawn row fails the sigma8 window, its seed is replaced and
    the rejection is recorded (previous seed, rejected seeds with their
    sigma8, the window itself). The "none" case accepts a record whose
    replacement story is complete. The broken cases must be refused: a
    stored sigma8 outside the window, a replaced seed with no recorded
    rejection filling the gap, and a previous-seed chain that does not
    lead back to the original seed. The record must tell, for every row,
    why this seed and not the original one.
    """
    # A sigma8 receipt must match the exact source rows used for the draw.
    import json

    from shared_test_units.common import sha256_of
    from shared_test_units.suites import _nmodels_table_points

    slots = np.arange(50)
    values = np.tile([0.3, 0.96, 2.], (50, 1))
    info = {"params": {
        "omegam": {"prior": {"min": 0.1, "max": 0.5}},
        "ns": {"prior": {"min": 0.87, "max": 1.07}},
        "bias": {"prior": {"min": 0., "max": 3.}},
    }}
    seeds = 137 + slots
    seeds[0] = 187  # a domain replacement
    previous = seeds.copy()
    seeds[[0, 4]] = [188, 190]  # sigma8 replacements; seed 189 was skipped
    reasons = np.full(50, "", dtype="<U6")
    reasons[[0, 4]] = "sigma8"
    record = {
        "names": ["omegam", "ns", "bias"],
        "values": values,
        "held": slots % 2 == 1,
        "source_rows": slots,
        "original_seeds": 137 + slots,
        "seeds": seeds,
        "replacement": seeds != 137 + slots,
        "source_sha256": "a" * 64,
        "source_revision": "b" * 40,
        "previous_seeds": previous,
        "replacement_reason": reasons,
        "sigma8": np.full(50, 0.8),
        "rejected_seeds_json": json.dumps([{"slot": 4, "seed": 189, "sigma8": 1.2}]),
        "sigma8_window": np.array([0.6, 1.0]),
    }
    if change == "window":
        record["sigma8"][3] = 1.05
    elif change == "gap":
        record["rejected_seeds_json"] = "[]"
    elif change == "previous":
        record["previous_seeds"][2] = 140
    path = tmp_path / "points.npz"
    np.savez(file=path, **record)
    args = {
        "path": path,
        "expected_hash": sha256_of(path),
        "info": info,
        "fiducial": {"omegam": 0.3, "ns": 0.96, "bias": 2.},
        "hold": ("bias",),
        "amplitude_cut": None,
    }
    if change == "none":
        points, held = _nmodels_table_points(**args)
        assert len(points) == 50 and sum(held) == 25
        return
    with pytest.raises(ValueError, match="source record|sigma8 record"):
        _nmodels_table_points(**args)


def test_gaussian_prior_draws():
    """Check the Gaussian-prior draw used for nuisance scatter.

    Broad points scatter Gaussian-prior parameters from their declared
    priors while uniform-prior parameters are drawn elsewhere. Over 400
    seeds the draw must leave the uniform parameter untouched, reproduce
    itself at equal seeds, match the declared mean and width (checked
    statistically), respect truncnorm bounds and an external hard cut,
    and never mutate the input point. All values distinct across seeds
    proves the seed actually enters the draw.
    """
    # Draw Gaussian and truncated parameters within their own prior bounds.
    from shared_test_units.common import draw_gaussian_prior_values

    info = {"params": {
        "omegam": {"prior": {"min": 0.1, "max": 0.5}},
        "shift": {"prior": {"dist": "norm", "loc": 0.01, "scale": 0.002}},
        "calibration": {"prior": {"dist": "truncnorm", "loc": 0., "scale": 0.005,
                                  "min": -0.004, "max": 0.004}},
        "cut": {"prior": {"dist": "norm", "loc": 0., "scale": 1.}},
    }, "prior": {"cut_positive": "lambda cut: 0. if cut > 0. else -np.inf"}}
    point = {"omegam": 0.3, "shift": 0.01, "calibration": 0., "cut": 0.5}
    rows = []
    for seed in range(400):
        drawn = draw_gaussian_prior_values(info=info, point=point, seed=seed)
        assert 0.3 == drawn["omegam"]
        assert drawn == draw_gaussian_prior_values(info=info, point=point, seed=seed)
        rows.append([drawn["shift"], drawn["calibration"], drawn["cut"]])
    rows = np.array(rows)
    assert 0.01 == point["shift"]  # the input point is not changed
    assert abs(rows[:, 0].mean() - 0.01) < 0.0005
    assert 0.0017 < rows[:, 0].std() < 0.0023
    assert np.all(np.abs(rows[:, 1]) <= 0.004)
    assert np.all(rows[:, 2] > 0.)
    assert len(np.unique(rows[:, 0])) == len(rows)


@pytest.mark.parametrize("change", ["none", "value", "seed"])
def test_stress_point_table_gaussian_record(tmp_path, change):
    """Check that Gaussian-prior columns are regenerated, not trusted.

    The table reader redraws every Gaussian-prior column from each row's
    seed and compares it with the stored value. The "none" case accepts a
    table whose columns were drawn that way (and shows that all 50 values
    differ, so the comparison has power). A stored value moved by 1e-6
    and a replaced seed whose column was not redrawn must both be
    refused: a Gaussian column that cannot be regenerated from its seed
    has lost its provenance.
    """
    # Regenerating Gaussian columns from seeds catches an archive that stores altered
    # numbers.
    from shared_test_units.common import draw_gaussian_prior_values, sha256_of
    from shared_test_units.suites import _nmodels_table_points

    slots = np.arange(50)
    info = {"params": {
        "omegam": {"prior": {"min": 0.1, "max": 0.5}},
        "ns": {"prior": {"min": 0.87, "max": 1.07}},
        "shift": {"prior": {"dist": "norm", "loc": 0.01, "scale": 0.002}},
    }}
    names = ["omegam", "ns", "shift"]
    seeds = 137 + slots
    values = np.tile([0.3, 0.96, 0.01], (50, 1))
    for slot in slots:
        point = dict(zip(names, values[slot]))
        drawn = draw_gaussian_prior_values(info=info, point=point, seed=int(seeds[slot]))
        values[slot] = [drawn[name] for name in names]
    if change == "value":
        values[3, 2] += 1e-6
    record = {
        "names": names,
        "values": values,
        "held": slots % 2 == 1,
        "source_rows": slots,
        "original_seeds": 137 + slots,
        "seeds": seeds,
        "replacement": seeds != 137 + slots,
        "source_sha256": "a" * 64,
        "source_revision": "b" * 40,
        "gaussian_names": np.array(["shift"]),
    }
    if change == "seed":
        record["seeds"] = seeds.copy()
        record["seeds"][0] = 187
        record["original_seeds"] = 137 + slots
        record["replacement"] = record["seeds"] != 137 + slots
    path = tmp_path / "points.npz"
    np.savez(file=path, **record)
    args = {
        "path": path,
        "expected_hash": sha256_of(path),
        "info": info,
        "fiducial": {"omegam": 0.3, "ns": 0.96, "shift": 0.01},
        "hold": ("omegam",),
        "amplitude_cut": None,
    }
    if change == "none":
        points, held = _nmodels_table_points(**args)
        assert len(points) == 50 and sum(held) == 25
        assert len(np.unique(values[:, 2])) == 50
        return
    with pytest.raises(ValueError, match="Gaussian-prior values"):
        _nmodels_table_points(**args)


# ---------------------------------------------------------------------------
# native mpi
# ---------------------------------------------------------------------------
# Tests for the MPI bookkeeping of the native integration scan.
#
# What the tested code does in the pipeline
# -----------------------------------------
# The native integration scan (shared_test_units/projection_suites.py)
# compares CosmoLike's own numerical settings on full data vectors. One
# "trial" is a (family, setting) pair: a family is a probe plus its
# intrinsic-alignment model (shear_nla, 3x2pt_tatt, ...), and a setting is
# one tuple of numerical controls from the reference/candidates/finer
# ladder. Each trial evaluates the same ordered points (changing
# cosmologies).
#
# The work runs under MPI: several copies of the program (ranks) evaluate
# slices of the trials and send their records to rank zero (a "gather").
# The helpers under test organize this:
#
# - _native_trial_jobs decides which rank evaluates which point slice of
#   which trial. The first ten points of a trial are its timed prefix and
#   stay whole on one rank, so the recorded seconds mean one machine's
#   uninterrupted work; the remaining tail of each family is split over
#   ranks once, and every active setting of that family reuses the same
#   split ("shared rows"), so each changing cosmology needs one CAMB
#   calculation per family. A finer setting already found in the
#   reference store ("cached") is read, not computed, and keeps one owner.
# - _merge_native_parts reassembles the gathered slices into one complete
#   record per trial.
# - _collect_native_mpi_trials orders those records per family and
#   setting, carrying the times and the one stored precision matrix.
# - _native_postprocessing_choice picks the postprocessing candidate when
#   no candidate passes the tolerance: the one with the smallest largest
#   Delta chi^2, warning the user.
# - _native_array_digest fingerprints a vector array for the consistency
#   checks between ranks.
#
# Why these tests exist, and how they work
# ----------------------------------------
# A reassembly mistake would attach vectors to the wrong trial or point
# and silently corrupt the setting selection; a split timed prefix would
# make the committed timings meaningless; an unbalanced plan wastes a
# cluster allocation. The tests build synthetic rank records whose vector
# rows carry their own identity (column 0 = the trial's task number,
# column 1 = the point index), so any misplacement is visible in the
# merged arrays. No cosmological model is built, and the plans are checked
# to be deterministic (two calls give identical jobs).
#
# A failure points at the named helper in projection_suites.py; the
# synthetic inputs rule out numerical causes.


def test_native_mpi_collection():
    """Check that gathered trial records collect into ordered family results.

    Six synthetic records (two families, three settings) arrive split
    over two gather groups in interleaved order. The collection must
    return, per family, the vectors and seconds in setting order and the
    one precision matrix that was stored with the first setting. It must
    refuse an incomplete or duplicated record set, and any record whose
    precision digest, CAMB grid digests or controls differ from the
    others, because such records were not computed under the same
    conditions.
    """
    # Synthetic vectors encode family and trial so a gather with swapped records fails
    # visibly.
    families = {"shear": {}, "joint": {}}
    settings = [(7, 1, 1, 1), (0, 1, 1, 1), (0, 2, 2, 2)]
    records = []
    for task in range(6):
        family = list(families)[task // len(settings)]
        setting_index = task % len(settings)
        precision = None
        if 0 == setting_index:
            precision = np.eye(2)
        records.append({
            "task": task,
            "family": family,
            "setting_index": setting_index,
            "vectors": np.full((2, 2), task),
            "seconds": float(task + 1),
            "precision": precision,
            "precision_digest": "precision",
            "grid_digests": {1: ["grid"]},
            "controls": {},
        })
    gathered = [records[::2], records[1::2]]
    result = projection_suites._collect_native_mpi_trials(
        gathered=gathered,
        families=families,
        settings=settings,
    )
    for column, family in enumerate(families):
        means, times, precision, controls = result[family]
        for row in range(len(settings)):
            task = column * len(settings) + row
            np.testing.assert_array_equal(means[row], records[task]["vectors"])
            assert times[row] == records[task]["seconds"]
        np.testing.assert_array_equal(precision, np.eye(2))
        assert {} == controls
    for invalid in ([records[:-1]], [records + [records[0]]]):
        with pytest.raises(RuntimeError, match="Incomplete|Duplicate"):
            projection_suites._collect_native_mpi_trials(
                gathered=invalid,
                families=families,
                settings=settings,
            )
    for field in ("precision_digest", "grid_digests", "controls"):
        changed = copy.deepcopy(records)
        changed[1][field] = "different"
        with pytest.raises(RuntimeError, match="precision, CAMB grids or controls differ"):
            projection_suites._collect_native_mpi_trials(
                gathered=[changed],
                families=families,
                settings=settings,
            )


def test_native_mpi_array_digest():
    """Check what the cross-rank array fingerprint sees and ignores.

    Ranks compare array digests to prove they hold the same numbers. The
    digest must ignore the memory layout (C order versus Fortran order,
    which hold equal numbers), but must change with the shape, the dtype
    and a single value moved by one representable step, the smallest
    change a computation can produce.
    """
    # Moving one float by one representable step should change the fingerprint of the
    # exact array bytes.
    array = np.arange(12, dtype=np.float64).reshape(3, 4)
    digest = projection_suites._native_array_digest(array)
    assert digest == projection_suites._native_array_digest(np.asfortranarray(array))
    assert digest != projection_suites._native_array_digest(array.reshape(4, 3))
    assert digest != projection_suites._native_array_digest(array.astype(np.float32))
    changed = array.copy()
    changed[0, 0] = np.nextafter(changed[0, 0], 1.0)
    assert digest != projection_suites._native_array_digest(changed)


def test_native_postprocessing_choice_largest():
    """Check the fallback choice when no postprocessing candidate passes.

    With every candidate above the tolerance somewhere, the choice must
    minimize the largest Delta chi^2 over all families and points, the
    worst case is what postprocessing has to survive, not the median,
    which the hand-built rows separate: row 0 has the best median but a
    5.0 outlier. A tie on the largest value falls to the smaller median,
    and a full tie to the earlier row of the fixed cost order, so the
    choice is deterministic. The warning must say which rule was used.
    """
    candidates = [(0, 1.0, 1.0, 1.0), (0, 2.0, 1.0, 1.0), (0, 4.0, 1.0, 1.0)]
    small = np.full((3, 3), 0.01)
    # row 0 has the smallest median but the largest value 5; rows 1 and 2
    # share the largest value 0.3 and row 2 has the smaller median
    shear = np.array([[5.0, 0.01, 0.01], [0.3, 0.3, 0.3], [0.3, 0.25, 0.25]])
    choice = projection_suites._native_postprocessing_choice(
        distances=[shear, small],
        finer_passes=np.ones(3, dtype=bool),
        reference_stable=True,
        floor=(0, 1.0, 1.0, 1.0),
        tolerance=0.2,
        candidates=candidates,
        families=["shear", "joint"],
        seeds=[1, 2, 3],
    )
    order, passes, eligible, chosen, warning_lines = choice
    assert [0, 1, 2] == order and not passes.any() and eligible.all()
    assert 2 == chosen
    assert "smallest largest delta chi2" in warning_lines[0]
    # a full tie: the earlier row of the cost order
    shear[1] = shear[2]
    choice = projection_suites._native_postprocessing_choice(
        distances=[shear, small],
        finer_passes=np.ones(3, dtype=bool),
        reference_stable=True,
        floor=(0, 1.0, 1.0, 1.0),
        tolerance=0.2,
        candidates=candidates,
        families=["shear", "joint"],
        seeds=[1, 2, 3],
    )
    assert 1 == choice[3]


def _synthetic_native_part(
    task,  # family and setting position in the scan
    family,  # probe and intrinsic-alignment choice
    setting_index,  # position within the family's settings
    start,  # first point in this rank's slice
    stop,  # point after this rank's slice
    points,  # ordered seed and coordinate pairs
    cached,  # whether the finer setting was read from the store
):
    """Build one rank's slice record with self-identifying vector rows.

    Each vector row is (task number, point index), so a merged array
    shows at a glance which trial and point every row came from. The
    record imitates what a real rank sends back: grid digests only for
    computed (not cached) points, a timing only on the timed prefix
    (start 0), NaN seconds for a cached read, and the precision matrix
    only once per family.
    """

    # Point indices and vectors identify which rank produced each synthetic task.
    point_indices = np.arange(start, stop)
    vectors = np.column_stack((np.full(stop - start, task), point_indices))

    # Computed points carry grid digests; cached points need no new grid receipt.
    grid_digests = {}
    if not cached:
        for point_index in point_indices:
            seed = points[point_index][0]
            grid_digests[(seed, "field", True)] = [f"grid-{family}-{seed}"]
    seconds = None
    if cached:
        seconds = float("nan")
    elif 0 == start:
        seconds = float(task + 1)

    # The first setting can inject a synthetic precision record for root handling.
    precision = None
    if 0 == start and 0 == setting_index:
        precision = np.eye(2) * (task + 1)

    # Return the same record shape as a native worker without running its physics.
    return {
        "task": task,
        "family": family,
        "setting_index": setting_index,
        "start": start,
        "stop": stop,
        "vectors": vectors,
        "seconds": seconds,
        "precision": precision,
        "precision_digest": f"precision-{family}",
        "grid_digests": grid_digests,
        "controls": {"family": family},
    }


@pytest.mark.parametrize("size", [1, 2, 18, 150])
@pytest.mark.parametrize("reuse", [0, 2, 6])
def test_weighted_trial_ownership(size, reuse):
    """Check that planning and reassembly preserve each point's trial.

    Six families times the full extended ladder (the reference, every
    candidate, the finer setting) are planned at several rank counts and
    with 0, 2 or 6 families holding a cached finer reference. The
    plan must be deterministic, give a cached trial exactly one owner,
    split trials only where ranks demand it (at 18 ranks with no cache,
    splits of 12 + 13 points appear), and cover every point of every
    trial exactly once. The synthetic parts built from the plan must then
    merge and collect into vectors whose self-identifying rows sit in
    original point order, with the prefix timings kept and NaN seconds
    marking the cached reads.

    Arguments:
      size = number of simulated MPI ranks (1, 2, 18, 150).
      reuse = number of families whose finer reference is cached.
    """
    # Each family is one probe and intrinsic-alignment model. The 25 points
    # include a ten-point timing prefix that one rank must finish intact.
    families = [
        "shear_nla", "shear_tatt",
        "2x2pt_nla", "2x2pt_tatt",
        "3x2pt_nla", "3x2pt_tatt",
    ]
    settings = [
        projection_suites.NATIVE_EXTENDED_REFERENCE,
        *projection_suites.NATIVE_EXTENDED_CANDIDATES,
        projection_suites.NATIVE_EXTENDED_FINER,
    ]
    points = [(seed, {"seed": seed}) for seed in range(1, 26)]
    # An empty stored record marks a finer trial as reusable for this family.
    cached = {name: {} for name in families[:reuse]}
    jobs = projection_suites._native_trial_jobs(
        families=families,
        settings=settings,
        size=size,
        npoints=len(points),
        stored_finer=cached,
    )
    count = len(settings)
    total = count * len(families)
    assert len(jobs) == total
    assert jobs == projection_suites._native_trial_jobs(
        families=families,
        settings=settings,
        size=size,
        npoints=len(points),
        stored_finer=cached,
    )
    batches = [[] for _ in range(size)]
    split_count = 0
    # The task number encodes family and setting. Recover both with divmod,
    # then verify that every point index belongs to exactly one rank.
    for task, job in enumerate(jobs):
        family_index, setting_index = divmod(task, count)
        family = families[family_index]
        is_cached = family in cached and setting_index == count - 1
        covered = []
        assert job
        if 1 == size or is_cached:
            assert len(job) == 1
        if len(job) > 1:
            split_count += 1
            if 18 == size and 0 == reuse:
                # Twenty-five points divided between two owners give 12+13.
                assert sorted(stop - start for start, stop in job.values()) == [12, 13]
        for rank, (start, stop) in job.items():
            assert 0 <= rank < size
            assert 0 <= start < stop <= len(points)
            covered.extend(range(start, stop))
            batches[rank].append(_synthetic_native_part(
                task=task,
                family=family,
                setting_index=setting_index,
                start=start,
                stop=stop,
                points=points,
                cached=is_cached,
            ))
        assert sorted(covered) == list(range(len(points)))
    if 18 == size and 0 == reuse:
        assert split_count > 0
    # Reassemble simulated rank outputs, then regroup them by family and
    # setting as the real MPI root does after gathering its workers.
    merged = projection_suites._merge_native_parts(
        gathered=batches,
        jobs=jobs,
        points=points,
        families=families,
        settings=settings,
        stored_finer=cached,
    )
    results = projection_suites._collect_native_mpi_trials(
        gathered=[merged],
        families=families,
        settings=settings,
    )
    for family_index, family in enumerate(families):
        values, times, precision, controls = results[family]
        assert controls == {"family": family}
        np.testing.assert_array_equal(
            precision,
            np.eye(2) * (family_index * count + 1),
        )
        for setting_index in range(count):
            task = family_index * count + setting_index
            point_indices = np.arange(len(points))
            expected = np.column_stack((np.full(len(points), task), point_indices))
            # Column 0 must still name the trial; column 1 must return to
            # original point order even when different ranks made the rows.
            np.testing.assert_array_equal(values[setting_index], expected)
            if family in cached and setting_index == count - 1:
                assert np.isnan(times[setting_index])
            else:
                assert times[setting_index] == float(task + 1)


@pytest.mark.parametrize("npoints", [1, 10])
def test_short_native_trials_remain_whole(npoints):
    """Check that a trial of at most ten points is never split.

    Ten points are the timed prefix, and a timing is meaningful only when
    one rank runs it uninterrupted. Even with 18 ranks available, each
    short trial must keep exactly one owner covering all its points;
    parallel speed never outranks a valid timing.
    """
    # The ten-point timed prefix has one owner so its elapsed seconds describe one
    # uninterrupted trial.
    families = ["shear_nla", "3x2pt_tatt"]
    settings = [
        projection_suites.NATIVE_EXTENDED_REFERENCE,
        projection_suites.NATIVE_EXTENDED_FINER,
    ]
    jobs = projection_suites._native_trial_jobs(
        families=families,
        settings=settings,
        size=18,
        npoints=npoints,
    )
    assert len(jobs) == len(families) * len(settings)
    for job in jobs:
        assert len(job) == 1
        assert list(job.values()) == [(0, npoints)]


@pytest.mark.parametrize("size", [1, 2, 18])
@pytest.mark.parametrize("cached_count", [0, 3, 6])
@pytest.mark.parametrize("npoints", [1, 10, 25])
def test_shared_native_row_ownership(size, cached_count, npoints):
    """Check the shared tail split that saves repeated CAMB calculations.

    Beyond the ten timed prefix points, every active setting of a family
    evaluates the same tail points, so the plan assigns each family one
    tail split that all its settings share: a rank then computes CAMB
    once per changing cosmology and reuses it across settings. The test
    checks that the shared split covers points 10..npoints exactly once,
    that short runs (npoints <= 10) have no tail at all, that a cached
    finer trial keeps the full range on one rank, and that repeated
    planning reproduces the same jobs and shared rows.

    Arguments:
      size = number of simulated MPI ranks.
      cached_count = number of families with a stored finer reference.
      npoints = number of changing cosmologies in each setting.
    """
    # Reuse one family’s tail owners across settings so the same cosmology need not
    # rerun CAMB per setting.
    families = [
        "shear_nla", "shear_tatt", "2x2pt_nla",
        "2x2pt_tatt", "3x2pt_nla", "3x2pt_tatt",
    ]
    settings = [
        projection_suites.NATIVE_EXTENDED_REFERENCE,
        projection_suites.NATIVE_EXTENDED_CANDIDATES[0],
        projection_suites.NATIVE_EXTENDED_FINER,
    ]
    stored_finer = {family: {} for family in families[:cached_count]}
    shared_rows = {}
    jobs = projection_suites._native_trial_jobs(
        families=families,
        settings=settings,
        size=size,
        npoints=npoints,
        stored_finer=stored_finer,
        shared_rows=shared_rows,
    )
    repeat_rows = {}
    assert jobs == projection_suites._native_trial_jobs(
        families=families,
        settings=settings,
        size=size,
        npoints=npoints,
        stored_finer=stored_finer,
        shared_rows=repeat_rows,
    )
    assert shared_rows == repeat_rows
    if npoints <= 10:
        assert {} == shared_rows
        assert jobs == projection_suites._native_trial_jobs(
            families=families,
            settings=settings,
            size=size,
            npoints=npoints,
            stored_finer=stored_finer,
        )
        return

    assert set(shared_rows) == set(families)
    assert len(jobs) == len(families) * len(settings)
    for family_index, family in enumerate(families):
        covered = []
        for rank, (start, stop) in shared_rows[family].items():
            assert 0 <= rank < size
            assert 10 <= start < stop <= npoints
            covered.extend(range(start, stop))
        assert covered == list(range(10, npoints))
        for setting_index in range(len(settings)):
            task = family_index * len(settings) + setting_index
            assert len(jobs[task]) == 1
            rank, bounds = next(iter(jobs[task].items()))
            assert 0 <= rank < size
            if family in stored_finer and setting_index == len(settings) - 1:
                assert bounds == (0, npoints)
            else:
                assert bounds == (0, 10)


def test_shared_native_fixed_cost_plan():
    """Pin one two-rank plan exactly, so the cost weights cannot drift.

    The planner balances ranks with fixed relative cost weights (a
    cached finer reference costs almost nothing and has no tail work).
    This test freezes the complete expected output for one small case:
    which rank owns each timed prefix and the exact contiguous tail
    ranges per family. A change in the weights or the assignment rule
    shows up here as a changed plan, even if the other tests' coverage
    properties still hold.
    """
    # An exact two-rank plan pins the workload weights that protect expensive tails from
    # imbalance.
    families = ["shear_nla", "3x2pt_tatt"]
    settings = [
        projection_suites.NATIVE_EXTENDED_REFERENCE,
        projection_suites.NATIVE_EXTENDED_FINER,
    ]
    shared_rows = {}
    jobs = projection_suites._native_trial_jobs(
        families=families,
        settings=settings,
        size=2,
        npoints=25,
        stored_finer={"3x2pt_tatt": {}},
        shared_rows=shared_rows,
    )
    assert jobs == [
        {1: (0, 10)},
        {1: (0, 10)},
        {0: (0, 10)},
        {0: (0, 25)},
    ]
    assert shared_rows == {
        "shear_nla": {0: (10, 16), 1: (16, 25)},
        "3x2pt_tatt": {0: (10, 15), 1: (15, 25)},
    }


@pytest.mark.parametrize("size", [1, 2, 18])
@pytest.mark.parametrize("cached_count", [0, 3, 6])
def test_shared_native_parts_reassemble(size, cached_count):
    """Check the merge of prefix and shared-tail records into whole trials.

    Each active setting sends one prefix record plus one tail record per
    rank of its family's shared split, while a cached finer trial sends
    its complete stored array; at one rank, the same rank owns prefix and
    tail. The merge and collection must produce, for every trial, vectors
    in original point order (checked through the self-identifying rows),
    the prefix timing or NaN for cached reads, and the family's one
    precision matrix.

    Arguments:
      size = number of simulated MPI ranks.
      cached_count = number of families with a stored finer reference.
    """
    # The vector columns carry task and point IDs to expose any misplaced shared-tail
    # part.
    families = [
        "shear_nla", "shear_tatt", "2x2pt_nla",
        "2x2pt_tatt", "3x2pt_nla", "3x2pt_tatt",
    ]
    settings = [
        projection_suites.NATIVE_EXTENDED_REFERENCE,
        projection_suites.NATIVE_EXTENDED_CANDIDATES[0],
        projection_suites.NATIVE_EXTENDED_FINER,
    ]
    points = [(seed, {"seed": seed}) for seed in range(1, 26)]
    stored_finer = {family: {} for family in families[:cached_count]}
    shared_rows = {}
    jobs = projection_suites._native_trial_jobs(
        families=families,
        settings=settings,
        size=size,
        npoints=len(points),
        stored_finer=stored_finer,
        shared_rows=shared_rows,
    )
    gathered = [[] for _ in range(size)]
    for task, job in enumerate(jobs):
        family_index, setting_index = divmod(task, len(settings))
        family = families[family_index]
        cached = family in stored_finer and setting_index == len(settings) - 1
        for rank, (start, stop) in job.items():
            gathered[rank].append(_synthetic_native_part(
                task=task,
                family=family,
                setting_index=setting_index,
                start=start,
                stop=stop,
                points=points,
                cached=cached,
            ))
        if cached:
            continue
        for rank, (start, stop) in shared_rows[family].items():
            gathered[rank].append(_synthetic_native_part(
                task=task,
                family=family,
                setting_index=setting_index,
                start=start,
                stop=stop,
                points=points,
                cached=False,
            ))
    if 1 == size:
        assert len(gathered[0]) > len(jobs)

    merged = projection_suites._merge_native_parts(
        gathered=gathered,
        jobs=jobs,
        points=points,
        families=families,
        settings=settings,
        stored_finer=stored_finer,
        shared_rows=shared_rows,
    )
    results = projection_suites._collect_native_mpi_trials(
        gathered=[merged],
        families=families,
        settings=settings,
    )
    for family_index, family in enumerate(families):
        vectors, times, precision, controls = results[family]
        assert controls == {"family": family}
        np.testing.assert_array_equal(
            precision,
            np.eye(2) * (family_index * len(settings) + 1),
        )
        for setting_index in range(len(settings)):
            task = family_index * len(settings) + setting_index
            expected = np.column_stack((
                np.full(len(points), task),
                np.arange(len(points)),
            ))
            np.testing.assert_array_equal(vectors[setting_index], expected)
            if family in stored_finer and setting_index == len(settings) - 1:
                assert np.isnan(times[setting_index])
            else:
                assert times[setting_index] == float(task + 1)


@pytest.mark.parametrize("corruption", [
    "missing", "duplicate", "task", "family", "setting_index",
    "precision_digest", "controls", "start", "stop", "grids",
    "width", "precision", "seconds",
])
def test_native_part_merge_rejects_corruption(corruption):
    """Check that every way a slice can be wrong is caught at the merge.

    Two ranks each hold one slice of one trial; each parameter value
    breaks one field of the second slice: a missing or duplicated
    record, a wrong trial identity (task, family, setting index),
    mismatched precision or controls, shifted slice bounds, a missing
    CAMB grid digest, a wrong vector width, a precision matrix from a
    slice that must not carry one, and a timing from outside the timed
    prefix. Each must raise before collection: a merge that patched over
    any of these would hand the scan silently inconsistent vectors.
    """
    # A malformed slice must fail before it can be scored as a complete native trial.
    families = ["shear_nla"]
    settings = [projection_suites.NATIVE_EXTENDED_REFERENCE]
    points = [(seed, {"seed": seed}) for seed in range(1, 26)]
    jobs = [{0: (0, 13), 1: (13, 25)}]
    gathered = [
        [_synthetic_native_part(
            task=0,
            family=families[0],
            setting_index=0,
            start=0,
            stop=13,
            points=points,
            cached=False,
        )],
        [_synthetic_native_part(
            task=0,
            family=families[0],
            setting_index=0,
            start=13,
            stop=25,
            points=points,
            cached=False,
        )],
    ]
    if "missing" == corruption:
        gathered[1].clear()
    elif "duplicate" == corruption:
        gathered[1].append(copy.deepcopy(gathered[1][0]))
    else:
        record = gathered[1][0]
        if "task" == corruption:
            record["task"] = 1
        elif "family" == corruption:
            record["family"] = "3x2pt_tatt"
        elif "setting_index" == corruption:
            record["setting_index"] = 1
        elif "precision_digest" == corruption:
            record["precision_digest"] = "different"
        elif "controls" == corruption:
            record["controls"] = {"family": "different"}
        elif "start" == corruption:
            record["start"] = 12
        elif "stop" == corruption:
            record["stop"] = 24
        elif "grids" == corruption:
            del record["grid_digests"][(14, "field", True)]
        elif "width" == corruption:
            record["vectors"] = np.zeros((12, 3))
        elif "precision" == corruption:
            record["precision"] = np.eye(2)
        elif "seconds" == corruption:
            record["seconds"] = 1.0
    with pytest.raises(RuntimeError):
        projection_suites._merge_native_parts(
            gathered=gathered,
            jobs=jobs,
            points=points,
            families=families,
            settings=settings,
        )


def test_grid_choice_follows_filename_only(tmp_path):
    """A parent named like a record must survive the broad-to-focused lookup."""
    # A parent folder name resembling a record must not change which focused choice is
    # read.
    from shared_test_units.accuracy_and_grid import mcmc_lower_bound, MCMC_PREFIX

    folder = tmp_path / "results_broad.txt"
    folder.mkdir()
    broad = folder / "pk_z_shear_broad.txt"
    focused = folder / "pk_z_shear_focused.txt"
    focused.write_text(MCMC_PREFIX + "pk_z_refinement 4\n")
    setting, source = mcmc_lower_bound(effect="pk_z", record=str(broad))
    assert (4,) == setting
    assert focused.name in source


@pytest.mark.parametrize("contents", ["", "# selected MCMC setting: unknown\n",
                                     "# selected MCMC setting: pk_z_refinement 2\n" * 2])
def test_grid_rejects_corrupt_focused_choice(tmp_path, contents):
    """A corrupt record cannot relax the postprocessing lower bound."""
    # A damaged focused record cannot lower the minimum numerical accuracy for broad
    # points.
    from shared_test_units.accuracy_and_grid import mcmc_lower_bound

    (tmp_path / "pk_z_shear_focused.txt").write_text(contents)
    with pytest.raises(ValueError, match="focused"):
        mcmc_lower_bound(effect="pk_z", record=str(tmp_path / "pk_z_shear_broad.txt"))


def test_multiple_selected_rows_are_not_a_missing_native_table(tmp_path):
    """Ambiguous native choices must stop publication before any copy."""
    # Two selected rows are ambiguous, so publication must stop without copying either
    # setting.
    from shared_test_units.accuracy_and_grid import NativeAccuracy

    class Survey:
        """Expose only the paths the constructor uses."""
        TESTS_DIR = str(tmp_path)

        def test_output(self, name):
            """Put the example output under the temporary project."""
            # Keep every synthetic record inside pytest’s temporary survey tree so tests
            # cannot touch saved project output.
            return tmp_path / name

    study = NativeAccuracy(
        u=Survey(),
        script=__file__,
        defaults={},
        reference=(1, 1),
        finer=(2, 2),
        excluded=(),
    )
    path = tmp_path / "selection.txt"
    assert study._native_selected_setting(path) is None
    path.write_text("1 1 1\n2 2 1\n")
    with pytest.raises(ValueError, match="selected"):
        study._native_selected_setting(path)


# ---------------------------------------------------------------------------
# native output
# ---------------------------------------------------------------------------
# Tests for the terminal summaries of the native integration selection.
#
# What the tested code does in the pipeline
# -----------------------------------------
# After the native integration scan scores its settings, two printers in
# shared_test_units/projection_suites.py summarize the verdicts in the
# shared terminal format: _print_focused_native_summary reports, per
# intrinsic-alignment family, the focused Delta chi^2 scores of the
# selected setting against the reference and finer targets, with the
# selected controls listed one per line; _print_native_broad_summary does
# the same for the chosen postprocessing row over the eligible broad
# points.
#
# Why these tests exist, and how they work
# ----------------------------------------
# The summaries are how a reader audits the selection, so three details
# must hold exactly: the counts ("N checked, P passed, F failed") add
# over families and targets; the strictness of the limit is preserved in
# print (0.199999 rounds to 0.2 but passed, so it must display as <0.2,
# while a true 0.2 failed and must not); and only the controls the
# setting actually raises are listed (shear shows its ss factor, not the
# unused gs and gg ones; the joint probe shows all three with their
# multipliers). The tests feed hand-built score arrays and read the
# captured output. No model runs.
#
# A failure means a printer in projection_suites.py changed; the asserted
# fragments name the line that broke.


def test_focused_native_summary_shear(capsys):
    """Check the passing shear summary and its strict-limit display.

    All four family-target scores pass. The score 0.199999 would print
    as 0.2 after rounding, which would look like a failure under the
    strict limit, so the display must say <0.2 for it; the small scores
    print rounded. Only the shear control the setting raises
    (integration_accuracy_ss) may appear in the selected-setting block.
    """
    # The printed limit must distinguish a score just below 0.2 from a true failure at
    # 0.2.
    scores = {
        "shear_nla": (np.array([0.00148978, 0.199999]),
                      np.array([0.0017, 0.002])),
        "shear_tatt": (np.array([0.0017, 0.001]),
                       np.array([0.00148978, 0.001])),
    }
    _print_focused_native_summary(
        label="shear",
        selected_setting=(0, 2, 1, 1),
        reference_setting=(7, 2, 2, 2),
        finer_setting=(7, 4, 4, 4),
        scores=scores,
        tolerance=0.2,
    )
    output = capsys.readouterr().out
    assert "Focused native accuracy    4 checked, 4 passed, 0 failed" in output
    assert "NLA (2), TATT (2)" in output
    assert "NLA             <0.2" in output
    assert "0.0015" in output
    assert "0.0017" in output
    assert "  Selected MCMC setting\n" in output
    assert "    integration_accuracy_ss" in output
    assert "integration_accuracy_gs" not in output
    assert "integration_accuracy_gg" not in output
    assert output.count("PASS") == 2


def test_focused_native_summary_joint(capsys):
    """Check the joint-probe summary with one failing score.

    The 3x2pt setting raises the gs and gg multipliers, so both must be
    printed with their factors (gs x2, gg x4). One NLA score sits
    exactly at the 0.2 limit, which the strict rule counts as a failure:
    the summary must show 3 passed, 1 failed, with one FAIL line and one
    PASS line per family verdict.
    """
    # One exact-limit failure checks that the joint summary does not round it into a
    # pass.
    scores = {
        "3x2pt_nla": (np.array([0.01, 0.2]), np.array([0.02, 0.03])),
        "3x2pt_tatt": (np.array([0.001, 0.02]), np.array([0.02, 0.03])),
    }
    _print_focused_native_summary(
        label="3x2pt",
        selected_setting=(0, 2, 4, 2),
        reference_setting=(7, 2, 2, 2),
        finer_setting=(7, 4, 4, 4),
        scores=scores,
        tolerance=0.2,
    )
    output = capsys.readouterr().out
    assert "4 checked, 3 passed, 1 failed" in output
    assert "gs ×2" in output
    assert "gg ×4" in output
    assert output.count("FAIL") == 1
    assert output.count("PASS") == 1


def test_native_broad_summary_uses_eligible_points(capsys):
    """Check the broad summary of the chosen postprocessing row.

    Only the chosen candidate row (index 1) is summarized, over the
    eligible broad points of each family, and the text must say so. The
    same strict-limit display rules apply: 0.199999 passes and shows as
    <0.2, exactly 0.2 fails and shows as 0.2, giving 3 passed and 1
    failed with one PASS and one FAIL verdict. The selected controls
    print one per line with their values.
    """
    # Count only eligible broad points when explaining the postprocessing setting.
    distances = [
        np.array([[0.3, 0.3], [0.199999, 0.00148978]]),
        np.array([[0.4, 0.4], [0.2, 0.0017]]),
    ]
    _print_native_broad_summary(
        families={"shear_nla": {}, "shear_tatt": {}},
        distances=distances,
        chosen=1,
        selected=(0, 2, 1, 1),
        keys=(
            "integration_accuracy",
            "integration_accuracy_ss",
            "integration_accuracy_gs",
            "integration_accuracy_gg",
        ),
        tolerance=0.2,
    )
    output = capsys.readouterr().out
    assert "Selected postprocessing setting\n" in output
    assert "    integration_accuracy_ss  2\n" in output
    assert "Broad native accuracy    4 checked, 3 passed, 1 failed" in output
    assert "each eligible broad point" in output
    assert "shear_nla (2)" in output
    assert "<0.2" in output
    assert "shear_tatt (2)" in output
    assert "0.2" in output
    assert output.count("PASS") == 1
    assert output.count("FAIL") == 1


def test_cmb_pixel_window_reads_second_column(tmp_path):
    """Check the native DES x Planck loader with two distinct input columns.

    The window is indexed by row number. The first column is a label.
    A separate Python process keeps this initialization out of other tests.
    """
    root = Path(__file__).resolve().parents[5]
    interface = root / "projects/desy1xplanck/interface"
    if not (interface / "cosmolike_desy1xplanck_interface.so").is_file():
        pytest.skip("Compile desy1xplanck to exercise the CMB window loader")

    # Supply labels that cannot be mistaken for window amplitudes.
    path = tmp_path / "window.txt"
    path.write_text("50 1.0\n51 0.75\n52 0.25\n")
    program = """
import ctypes
import sys
import cosmolike_desy1xplanck_interface as ci

ci.init_cmb_cross_correlation(lmin=0, lmax=2, fwhm=0., healpixwin_filename=sys.argv[1])
# The C reader in this same loaded library returns the weight for one ell.
pixel = ctypes.CDLL(ci.__file__).w_pixel
pixel.argtypes = [ctypes.c_int]
pixel.restype = ctypes.c_double
assert [pixel(ell) for ell in range(-1, 4)] == [0., 1., 0.75, 0.25, 0.]
"""
    run_worker(
        args=[sys.executable, "-c", program, str(path)],
        cwd=interface,
        check=True,
    )


# ---------------------------------------------------------------------------
# projection memory
# ---------------------------------------------------------------------------
# Check the dominant projection allocation estimates without building a model.
#
# The fixed dimensions come from the C accuracy ladder: six lens and four
# source bins, 800/1600 exact multipoles, and one or two Gauss-Legendre panels.
# The tests pin byte counts of the arrays that dominate the memory advice.
# Run the ``projection_memory`` selector with the pytest command above.


def _native():
    """Build a resolved finer-setting dictionary for a small source-only test.

    Returns:
      Dictionary of the native controls the projection estimator reads.
    """
    # The finer control changes the integration rule while keeping the same physics.
    return {
        "accuracyboost": 3.0,
        "adopt_limber_gg": 0,
        "adopt_limber_gs": 0,
        "integration_accuracy": 10,
        "integration_accuracy_gg": 4.0,
        "integration_accuracy_gs": 4.0,
        "integration_accuracy_ss": 4.0,
        "integration_accuracy_gk": 4.0,
        "integration_accuracy_ks": 4.0,
        "lensing_efficiency_refinement": 8,
        "lmax_nonlimber": 1600,
        "nonlimber_accuracyboost": 8.0,
        "nonlimber_lowrank_gg": 0,
    }


def test_projection_row_padding():
    """Check the C layout independently on an array small enough to count."""
    # Two rows of nine doubles occupy two 64-byte blocks each. The two
    # row pointers share one further block. Eight doubles fit in one.
    assert _array_bytes(2, 9) == (2 * 2 + 1) * 64
    assert _array_bytes(2, 8) == (2 + 1) * 64
    assert _array_bytes(2, 512) == 64 + 2 * (4096 + 128)


def _gs_pools(
    cap,  # number of multipoles in the shared wavenumber grid
    radial,  # samples per radial transform
):
    """Count the shared 16-ell grid and the actual GGL pools."""
    bins = 6 + 4
    pointer_view = ((bins * 8 + 63) // 64 * 64
                    + (bins * 3 * 8 + 63) // 64 * 64
                    + bins * 3 * cap * 8)
    return ((cap * 8 + 63) // 64 * 64 + _array_bytes(16, radial)
            + _array_bytes(bins, 3, 16, radial)
            + _array_bytes(bins, 3, radial)
            + pointer_view)


class TestProjectionMemory(unittest.TestCase):
    """Exact C array dimensions and optional branches control the estimate."""

    def test_finer_nonlimber_batches(self):
        """Check that the scratch tables fit the current range of multipoles.

        The global boost 3 times non-Limber boost 8 rounds to 32, so the
        radial grid has 511 * 32 + 1 = 16353 samples. The cap is 1600
        multipoles. At integration level 10, the largest lens integral has
        8192 base nodes * factor 4 * two lens panels = 65536 nodes.
        Each C double row is padded to a 64-byte boundary, and pointer
        tables are counted as well. The exact byte assertions below therefore
        follow the C allocator layout, beyond just multiplying dimensions.
        """
        result = estimate(
            native=_native(),
            active=("ss", "gs", "gg"),
            nlens=6,
            nsource=4,
            nonlinear_bias=False,
        )
        # Unknown IA allows either 2 NLA or 6 TATT planes for the combined
        # nonlinear/linear gs call. The fewer planes can reserve more bytes
        # because the integer group width rounds down.
        self.assertEqual(
            result["scratch"]["gs_nonlimber_limber_batch"],
            max(_array_bytes(2, 6, 170, 65536),
                _array_bytes(6, 6, 56, 65536)),
        )
        # gg has 4 terms on the same grid when nonlinear bias is disabled.
        self.assertEqual(
            result["scratch"]["gg_nonlimber_limber_batch"],
            _array_bytes(4, 6, 85, 65536),
        )
        # Both y and Fy hold 16 multipoles, while fx holds one radial
        # row per component; GG allows optional velocity rows.
        self.assertEqual(result["persistent"]["gs_fkem_full_cap"], _gs_pools(cap=1600, radial=511 * 32 + 1))
        radial = 511 * 32 + 1
        gg_rows = 3 * 6
        gg_view = ((gg_rows * 8 + 63) // 64 * 64
                   + (gg_rows * 3 * 8 + 63) // 64 * 64
                   + gg_rows * 3 * 1600 * 8)
        gg_pools = ((1600 * 8 + 63) // 64 * 64 + _array_bytes(16, radial)
                    + _array_bytes(gg_rows, 3, 16, radial)
                    + _array_bytes(gg_rows, 3, radial)
                    + gg_view)
        self.assertEqual(result["persistent"]["gg_fkem_full_cap"], gg_pools)
        self.assertLess(result["persistent"]["gs_fkem_full_cap"],
                        _array_bytes(10, 3, 1600, radial))
        # The coarse full-only calculation has one fewer power plane.
        self.assertEqual(
            result["scratch"]["gs_limber_table"],
            max(_array_bytes(1, 6, 341, 65536),
                _array_bytes(5, 6, 68, 65536)),
        )
        self.assertEqual(result["scratch"]["gg_limber_table"],
                         _array_bytes(3, 6, 113, 65536))

    def test_lens_batch_boundary(self):
        """Check the last full group and a one-column tail in both kernels."""
        # The longest lens bin sets the width. At the finer setting a
        # second integration panel doubles the number of radial nodes.
        for planes, one, two in ((1, 682, 341), (2, 341, 170),
                                 (4, 170, 85), (6, 113, 56),
                                 (9, 75, 37), (10, 68, 34), (11, 62, 31)):
            for panels, limit in ((1, one), (2, two)):
                nodes = 32768 * panels
                for count in (limit - 1, limit, limit + 1):
                    self.assertEqual(
                        _lens_width(count, planes, 6, nodes), min(count, limit),
                    )
            # One column still makes progress when it exceeds the target.
            self.assertEqual(_lens_width(50, planes, 8192, 65536), 1)
            self.assertEqual(_lens_width(0, planes, 6, 65536), 0)

    def test_fourier_band_centers(self):
        """Only the temporary Limber batch shrinks with sparse band centers."""
        result = estimate(
            native=_native(),
            active=("gs",),
            nlens=6,
            nsource=4,
            nonlinear_bias=False,
            centers=[20.3, 20.6, 21.2, 2000.0],
        )
        # Only 20, 21 and 22 need the non-Limber correction.
        size = result["scratch"]["gs_nonlimber_limber_batch"]
        self.assertLess(size, result["scratch"]["gs_limber_table"])
        self.assertEqual(result["persistent"]["gs_fkem_full_cap"], _gs_pools(cap=1600, radial=511 * 32 + 1))
        real = estimate(
            native=_native(), active=("gs",), nlens=6, nsource=4,
            nonlinear_bias=False,
        )
        self.assertEqual(result["persistent"]["gs_fkem_full_cap"],
                         real["persistent"]["gs_fkem_full_cap"])
        self.assertLess(result["scratch"]["gs_nonlimber_limber_batch"],
                        real["scratch"]["gs_nonlimber_limber_batch"])

    def test_reference_grid_and_one_panel(self):
        """A lower ladder level and one lens panel reduce distinct axes."""
        # One lens panel and a lower ladder level shrink independent array dimensions in
        # the estimate.
        native = _native()
        native["lmax_nonlimber"] = 800
        native["nonlimber_accuracyboost"] = 4.0
        native["lensing_efficiency_refinement"] = 4
        native["integration_accuracy_gs"] = 2.0
        native["integration_accuracy_gg"] = 2.0
        native["integration_accuracy_ss"] = 2.0
        result = estimate(
            native=native,
            active=("ss", "gs", "gg"),
            nlens=6,
            nsource=4,
            nonlinear_bias=False,
            panels=2,
        )
        self.assertEqual(
            result["scratch"]["gs_nonlimber_limber_batch"],
            max(_array_bytes(2, 6, 341, 32768),
                _array_bytes(6, 6, 113, 32768)),
        )
        self.assertEqual(result["scratch"]["gg_nonlimber_limber_batch"],
                         _array_bytes(4, 6, 170, 32768))
        self.assertEqual(result["persistent"]["gs_fkem_full_cap"], _gs_pools(cap=800, radial=511 * 16 + 1))
        one_panel = estimate(
            native=native,
            active=("ss", "gs", "gg"),
            nlens=6,
            nsource=4,
            nonlinear_bias=False,
            panels=1,
        )
        # The width doubles within a column, with the integer floor.
        self.assertEqual(
            one_panel["scratch"]["gs_nonlimber_limber_batch"],
            max(_array_bytes(2, 6, 682, 16384),
                _array_bytes(6, 6, 227, 16384)),
        )
        self.assertEqual(one_panel["scratch"]["gg_nonlimber_limber_batch"],
                         _array_bytes(4, 6, 341, 16384))
        self.assertEqual(
            one_panel["persistent"]["gs_fkem_full_cap"],
            result["persistent"]["gs_fkem_full_cap"],
        )

    def test_one_loop_bias_and_limber_switch(self):
        """The bias table adds GG scratch, while Limber omits FKEM caches."""
        # One-loop bias adds clustering scratch, while Limber removes non-Limber
        # retained pools.
        native = _native()
        plain = estimate(
            native=native,
            active=("gs", "gg"),
            nlens=6,
            nsource=4,
            nonlinear_bias=False,
        )
        biased = estimate(
            native=native,
            active=("gs", "gg"),
            nlens=6,
            nsource=4,
            nonlinear_bias=True,
        )
        self.assertEqual(
            biased["scratch"]["gg_nonlimber_limber_batch"],
            max(plain["scratch"]["gg_nonlimber_limber_batch"],
                _array_bytes(4, 6, 34, 65536)
                + _array_bytes(6, 6, 34, 65536)),
        )
        self.assertEqual(
            biased["scratch"]["gs_nonlimber_limber_batch"],
            max(plain["scratch"]["gs_nonlimber_limber_batch"],
                _array_bytes(5, 6, 68, 65536),
                _array_bytes(9, 6, 37, 65536)),
        )
        native["adopt_limber_gg"] = 1
        native["adopt_limber_gs"] = 1
        limber = estimate(
            native=native,
            active=("gs", "gg"),
            nlens=6,
            nsource=4,
            nonlinear_bias=False,
        )
        self.assertNotIn("gg_fkem_full_cap", limber["persistent"])
        self.assertNotIn("gs_fkem_full_cap", limber["persistent"])
        self.assertNotIn("gs_nonlimber_limber_batch", limber["scratch"])

    def test_lowrank_uses_its_own_cap_and_pools(self):
        """The low-rank path must not report the standard FKEM allocation."""
        # SVD uses its own multipole cap and factor pools, not the full FKEM allocation.
        native = _native()
        native["nonlimber_lowrank_gg"] = 1
        native["nonlimber_lowrank_rank"] = 5
        native["nonlimber_lowrank_lmax"] = 225
        result = estimate(
            native=native,
            active=("gg",),
            nlens=6,
            nsource=0,
            nonlinear_bias=False,
        )
        self.assertIn("gg_lowrank_pools_upper", result["persistent"])
        radial = 511 * 32 + 1
        rows = 6 * (5 + 3)
        pair_upper = 6 * 5 // 2
        view = ((rows * 8 + 63) // 64 * 64
                + (rows * 3 * 8 + 63) // 64 * 64
                + rows * 3 * 225 * 8)
        expected = ((225 * 8 + 63) // 64 * 64 + _array_bytes(16, radial)
                    + _array_bytes(rows, 3, 16, radial)
                    + _array_bytes(rows, 3, radial) + view
                    + _array_bytes(6, 5, 2045)
                    + _array_bytes(6, 5, 128)
                    + _array_bytes(6, 16, radial)
                    + _array_bytes(pair_upper, 16, radial)
                    + _array_bytes(4, pair_upper, 225))
        self.assertEqual(result["persistent"]["gg_lowrank_pools_upper"], expected)
        self.assertIn("gg_lowrank_limber_batch", result["scratch"])
        self.assertNotIn("gg_fkem_full_cap", result["persistent"])
        self.assertNotIn("gg_nonlimber_limber_batch", result["scratch"])
        self.assertEqual(
            result["scratch"]["gg_lowrank_limber_batch"],
            _array_bytes(4, 6, 85, 65536),
        )

    def test_active_ordinary_vs_tatt_planes(self):
        """A short batch exposes all actual full and linear-term planes."""
        native = _native()
        centers = [20.0, 30.0, 40.0]
        native["IA_model"] = 0
        nla = estimate(
            native=native, active=("gs", "gg"), nlens=6, nsource=4,
            nonlinear_bias=False, centers=centers,
        )["scratch"]
        native["IA_model"] = 1
        tatt = estimate(
            native=native, active=("gs", "gg"), nlens=6, nsource=4,
            nonlinear_bias=True, centers=centers,
        )["scratch"]
        self.assertEqual(nla["gs_limber_table"], _array_bytes(1, 6, 3, 65536))
        self.assertEqual(nla["gs_nonlimber_limber_batch"],
                         _array_bytes(2, 6, 6, 65536))
        self.assertEqual(tatt["gs_limber_table"], _array_bytes(8, 6, 3, 65536))
        self.assertEqual(tatt["gs_nonlimber_limber_batch"],
                         _array_bytes(9, 6, 6, 65536))
        self.assertEqual(nla["gg_limber_table"], _array_bytes(3, 6, 3, 65536))
        self.assertEqual(tatt["gg_limber_table"],
                         _array_bytes(3, 6, 3, 65536)
                         + _array_bytes(6, 6, 3, 65536))
        self.assertEqual(tatt["gg_nonlimber_limber_batch"],
                         _array_bytes(4, 6, 6, 65536)
                         + _array_bytes(6, 6, 6, 65536))

    def test_shell_tables_and_extra_probes(self):
        """Persistent lensing samples and CMB cross probes use their own axes."""
        # Source and lens trapezoids remain allocated across calls while each extra
        # probe has separate scratch.
        native = _native()
        result = estimate(
            native=native,
            active=("ss", "gk", "ks", "kk"),
            nlens=6,
            nsource=4,
            nonlinear_bias=False,
        )
        self.assertGreater(result["persistent"]["source_lensing_trapezoids"], 0)
        self.assertGreater(result["persistent"]["lens_lensing_trapezoids"], 0)
        plain = result["scratch"]["gk_limber_table"]
        self.assertEqual(plain, _array_bytes(1, 6, 341, 65536))
        biased = estimate(
            native=native, active=("gk",), nlens=6, nsource=4,
            nonlinear_bias=True,
        )
        self.assertEqual(biased["scratch"]["gk_limber_table"],
                         max(plain, _array_bytes(1, 6, 85, 65536)
                             + _array_bytes(3, 6, 85, 65536)))
        # At a short grid, the biased path uses precisely four planes.
        short = estimate(
            native=native, active=("gk",), nlens=6, nsource=4,
            nonlinear_bias=True, centers=[20.0, 30.0, 40.0],
        )
        self.assertEqual(short["scratch"]["gk_limber_table"],
                         _array_bytes(1, 6, 3, 65536)
                         + _array_bytes(3, 6, 3, 65536))
        self.assertGreater(result["scratch"]["ks_limber_table"], 0)
        self.assertNotIn("gs_nonlimber_limber_batch", result["scratch"])

    def test_requires_resolved_controls(self):
        """A missing per-probe multiplier cannot silently become the C default."""
        # Missing per-probe controls must not fall back to mutable C defaults in memory
        # advice.
        native = _native()
        del native["integration_accuracy_gs"]
        with self.assertRaisesRegex(ValueError, "integration_accuracy_gs"):
            estimate(
                native=native,
                active=("gs",),
                nlens=6,
                nsource=4,
                nonlinear_bias=False,
            )


# ---------------------------------------------------------------------------
# projection exports
# ---------------------------------------------------------------------------


def test_integration_exports():
    """Survey wrappers and shared scans must use the same objects.

    The identity comparison below catches a copied settings table even if
    its values initially agree. A later update could leave the copy out
    of date.
    """
    names = (
        "NATIVE_KEYS",
        "NATIVE_REFERENCE",
        "NATIVE_CANDIDATES",
        "NATIVE_EXTENDED_REFERENCE",
        "NATIVE_6X2PT_KEYS",
        "NATIVE_TIMING_THREADS",
        "_interface",
        "_native_space",
        "_native_trial_info",
        "_native_at_least_floor",
        "_native_trial",
        "_native_node_counts",
        "_native_selection_order",
        "_native_mpi_trials",
        "native_integration_suite",
        "read_focused_native_selection",
        "select_focused_native_setting",
        "check_focused_native_accuracy",
        "search_native_integration_cost",
    )

    # getattr looks up each public name as an importer would. The is test
    # compares the two objects themselves, including mutable tables.
    for name in names:
        current = getattr(native_integration, name)
        assert getattr(projection_suites, name) is current, name


# ---------------------------------------------------------------------------
# w0wa jobs
# ---------------------------------------------------------------------------
# Tests for shared_test_units/w0wa_scoring.py, the w0wa job scheduler.
#
# What the tested code does in the pipeline
# -----------------------------------------
# The w0wa accuracy steps evaluate several settings at 25 points each,
# with very different per-point costs (a high CAMB reference costs far
# more than an ordinary setting). w0wa_jobs plans that work for MPI (the
# cooperating copies of the program, called ranks):
#
# - pooled_owners assigns every (setting, row) evaluation to a rank,
#   counting the one warm-up evaluation a rank pays per setting it
#   touches, so the plan minimizes the real finishing time (the makespan:
#   the load of the busiest rank), not just the row counts;
# - evaluate_pool hands each rank its split jobs, runs the caller's
#   evaluator, and returns the measured records in original job order;
# - previous_references and previous_matches reuse a reference stored by
#   an earlier successful run provisionally: the payload is loaded, but it
#   only counts once a freshly computed anchor (vectors, precision, mask)
#   matches it exactly; otherwise it is dropped and recomputed;
# - prediction defers a broad-point failure: the error is raised only when
#   that point's result is actually requested, so one failed broad model
#   does not kill the focused results.
#
# Why these tests exist, and how they work
# ----------------------------------------
# A scheduling mistake wastes a cluster allocation or, worse, attaches a
# result to the wrong setting; a reference reused without the anchor check
# would score candidates against numbers from a different computation.
# The tests drive the scheduler with toy evaluators whose vectors identify
# their job and row (value, row index), a stand-in root communicator, and
# a real reference-store fixture, no cosmological model is built.
#
# A failure points at w0wa_scoring.py (or reference_store.py for the fixture
# itself); the self-identifying toy vectors show any misplaced row.


class RootComm:
    """A stand-in for an mpi4py communicator, seen from rank zero only.

    The scheduler's root rank asks a communicator for its size and rank,
    gathers error states and broadcasts results. This class answers those
    calls for a single-process test: it reports a chosen size, always
    says it is rank zero, and returns the root's own values from
    allgather and bcast. No other rank exists, so the tests simulate the
    other ranks' work themselves where they need it.
    """

    def __init__(self, size):
        """Set the number of ranks represented by this root process."""
        self.size = size

    def Get_size(self):
        """Return the represented MPI size."""
        return self.size

    def Get_rank(self):
        """Return the root rank."""
        return 0

    def allgather(self, value):
        """Return the root's error state for the toy evaluation."""
        return [value]

    def bcast(self, value, root=0):
        """Return the root's complete result."""
        return value


def _makespan(counts, weights, owners, size):
    """Compute the makespan of a plan: the load of the busiest rank.

    A rank's load counts, for every setting it touches, its assigned
    rows plus one warm-up evaluation, each at that setting's weight,
    the same cost model the scheduler optimizes. The makespan is the
    time the whole batch takes, because the batch ends when the busiest
    rank ends.
    """
    # MPI waits for the last rank. Sum each rank’s assigned work separately.
    loads = [0.0] * size
    for count, weight, row_owners in zip(counts, weights, owners, strict=True):
        assert len(row_owners) == count
        for rank in set(row_owners):
            loads[rank] += (row_owners.count(rank) + 1) * weight
    return max(loads), loads


@pytest.mark.parametrize("size", [1, 2, 18])
def test_pooled_owners_cover_rows_and_ranks(size):
    """Check that the pooled plan is complete, valid and deterministic.

    Four settings of 25 rows with realistic weights (a heavy CAMB
    reference down to an ordinary setting) are planned at 1, 2 and 18
    ranks. Every row must get exactly one valid owner, every rank must
    receive some work, and planning twice must give the same assignment,
    so the run is reproducible. An idle rank would waste allocation time
    for the whole batch.
    """
    counts = [25, 25, 25, 25]
    # High CAMB and native references for 3x2pt plus shear.
    weights = [45.0, 14.0, 8.0, 7.0]
    owners = w0wa_jobs.pooled_owners(counts=counts, weights=weights, size=size)
    assert len(owners) == len(counts)
    assert all(len(group) == count for group, count in zip(owners, counts))
    assert all(type(rank) is int and 0 <= rank < size
               for group in owners for rank in group)
    makespan, loads = _makespan(counts, weights, owners, size)
    assert all(load > 0 for load in loads)
    assert makespan == max(loads)
    assert owners == w0wa_jobs.pooled_owners(
        counts=counts,
        weights=weights,
        size=size,
    )


@pytest.mark.parametrize("size", [2, 18])
def test_pooled_makespan_vs_prior_planner(size):
    """Check that the pooled planner beats the earlier per-job planner.

    The earlier planner split each setting over ranks without counting
    the per-setting warm-up a rank pays, so spreading a heavy setting
    thinly multiplied warm-ups. On the realistic mixed-reference batch,
    the pooled plan's makespan must be strictly smaller; this is the
    measured reason the pooled planner exists.
    """
    # The costly tail gives pooling a chance to reduce the slowest rank’s total work.
    counts = [25, 25, 25, 25]
    weights = [45.0, 14.0, 8.0, 7.0]
    prior_parts = w0wa_jobs._plan_row_jobs(
        counts=counts,
        costs=weights,
        size=size,
    )
    prior_owners = []
    for count, parts in zip(counts, prior_parts, strict=True):
        prior_owners.append([parts[row % len(parts)] for row in range(count)])
    prior_time, _ = _makespan(counts, weights, prior_owners, size)
    pooled = w0wa_jobs.pooled_owners(counts=counts, weights=weights, size=size)
    pooled_time, _ = _makespan(counts, weights, pooled, size)
    assert pooled_time < prior_time


def _toy_evaluate(jobs, mpi_comm, root_only=False, owners=None):
    """Evaluate split jobs with toy arrays and create their temporary files."""
    # The row numbers identify misplaced vectors after collection from the ranks.
    if owners is not None:
        assert len(owners) == len(jobs)
        assert all(0 <= owner < mpi_comm.Get_size() for owner in owners)
    measured = []
    for job in jobs:
        rows = job["rows"]
        vectors = np.array([[job["value"], row] for row in rows], dtype=float)
        result = {
            "vectors": vectors,
            "costs": np.array([[row, row + 1] for row in rows], dtype=float),
            "mask": np.array([1, 1], dtype=np.int8),
            "precision": np.eye(2),
            "readback": np.array([1.0, 2.0]),
        }
        target = Path(job["target"])
        np.savez_compressed(target, **result)
        target.with_suffix(".json").write_text("{}")
        measured.append(result)
    return measured


def _toy_cost(job):
    """Return the fixed relative cost carried by a toy job."""
    # A fixed input weight makes the assignment reproducible across machines.
    return job["value"]


@pytest.mark.parametrize("size", [1, 2, 18])
def test_evaluate_pool_restores_jobs_and_rows(tmp_path, size):
    """Check the evaluate_pool round trip at several rank counts.

    Three jobs with distinct costs are split, evaluated by a toy
    evaluator whose vectors carry (job value, row index), and
    reassembled. The results must come back in the original job order
    with every row in place, and each job's target file must exist. A
    reordered result would attach a measurement to the wrong setting.
    """
    # Self-identifying row values make missing or reordered MPI parts visible after
    # collection.
    jobs = [
        {"target": tmp_path / "shear.npz", "rows": list(range(25)), "value": 7},
        {"target": tmp_path / "joint.npz", "rows": list(range(25)), "value": 45},
        {"target": tmp_path / "finer.npz", "rows": list(range(25)), "value": 14},
    ]
    comm = None if size == 1 else RootComm(size)
    result = w0wa_jobs.evaluate_pool(
        jobs=jobs,
        comm=comm,
        cost=_toy_cost,
        evaluate=_toy_evaluate,
        root_only=True,
    )
    assert len(result) == len(jobs)
    for job, measured in zip(jobs, result, strict=True):
        expected = np.array([[job["value"], row] for row in job["rows"]])
        np.testing.assert_array_equal(measured["vectors"], expected)
        assert Path(job["target"]).is_file()


def _reference_fixture(tmp_path):
    """Save a real reference-store entry inside a finished sibling w0wa run.

    The fixture builds two run folders: an old run whose w0wa step is
    marked successful (summary and progress files) and which holds one
    genuine store entry (vectors, a precision with one masked row, the
    mask), and a current run whose store is empty but points at the same
    committed location. The reuse tests then ask the current run to find
    the old entry.
    """
    # Only the earlier run gets predictions. A hit must therefore come from it.
    cocoa = tmp_path / "Cocoa"
    runs = cocoa / "projects" / "lsst_y1" / "chains" / "data_vector_tests"
    old = runs / "01-old"
    current = runs / "02-current"
    old.mkdir(parents=True)
    current.mkdir()
    (old / "summary.txt").write_text("6\tw0wa_run_shear\t0\t1\n")
    (old / "progress.txt").write_text("w0wa_run_shear 0\nw0wa_run_shear 1\n")
    producer = "projects/lsst_y1/tests/data_vector/test_w0wa_accuracy.py"
    old_context = reference_store.make_context(
        path=old / "tests" / reference_store.STORE_SUBFOLDER,
        cocoa_root=cocoa,
        sources_sha256="a" * 64,
        producer=producer,
    )
    context = reference_store.make_context(
        path=current / "tests" / reference_store.STORE_SUBFOLDER,
        committed=cocoa / "projects" / "lsst_y1" / "tests"
                  / reference_store.STORE_SUBFOLDER,
        cocoa_root=cocoa,
        sources_sha256="a" * 64,
        producer=producer,
    )
    key = reference_store.reference_key(
        context=context,
        name="w0wa/shear/high",
        setting={"accuracy": 7},
        points=[{"omega_m": 0.3}, {"omega_m": 0.31}],
        physics_sha256="b" * 64,
    )
    precision = np.diag([2.0, 0.0, 3.0])
    mask = reference_store.mask_from_precision(precision=precision)
    vectors = np.array([[1.0, 0.0, 2.0], [3.0, 0.0, 4.0]])
    reference_store.save(
        context=old_context,
        key=key,
        vectors=vectors,
        precision=precision,
        mask=mask,
    )
    return context, key, vectors, precision, mask


def test_previous_references_and_anchor(tmp_path):
    """Check that a prior-run reference stays provisional until anchored.

    previous_references loads the sibling run's stored payload but must
    not list it as used yet. previous_matches then compares it with a
    freshly computed anchor (vectors, precision, mask): an exact match
    confirms the reuse, while a changed precision must drop the entry
    (entry None, previous False, a reason naming the difference) so the
    reference is recomputed. Without the anchor step, a reference from a
    run with different survey inputs could silently become the score
    target.
    """
    # A prior-run vector stays provisional until its setting and point anchor are
    # checked.
    context, key, vectors, precision, mask = _reference_fixture(tmp_path)
    references = {"high": {"entry": None, "key": key}}
    resolved = w0wa_jobs.previous_references(
        references=references,
        store=context,
        step="w0wa_run_shear",
        comm=None,
    )
    assert resolved["high"]["previous"] is True
    assert context["used"] == []
    np.testing.assert_array_equal(resolved["high"]["entry"]["vectors"], vectors)
    anchor = {"vectors": vectors, "precision": precision, "mask": mask}
    assert w0wa_jobs.previous_matches(reference=resolved["high"], anchor=anchor)
    changed = dict(anchor)
    changed["precision"] = precision + np.eye(3)
    assert not w0wa_jobs.previous_matches(
        reference=resolved["high"],
        anchor=changed,
    )
    assert resolved["high"]["entry"] is None
    assert resolved["high"]["previous"] is False
    assert "differs" in key["reason"]


def test_previous_references_preserves_existing_and_misses(tmp_path):
    """Check that prior-run lookup never disturbs what the current run has.

    An entry the current run already resolved must pass through
    untouched (the very same object), and an entry whose computation
    sources differ from the stored one must stay a miss instead of being
    filled from the sibling. A miss with no entry also trivially passes
    previous_matches, because there is nothing to anchor.
    """
    # A missing prior reference must not overwrite a valid entry already held in this
    # run.
    context, key, _, _, _ = _reference_fixture(tmp_path)
    current_entry = {"current": True}
    context["sources_sha256"] = "c" * 64
    references = {
        "current": {"entry": current_entry, "key": key},
        "missing": {"entry": None, "key": dict(key)},
    }
    resolved = w0wa_jobs.previous_references(
        references=references,
        store=context,
        step="w0wa_run_shear",
        comm=None,
    )
    assert resolved["current"]["entry"] is current_entry
    assert resolved["missing"]["entry"] is None
    assert w0wa_jobs.previous_matches(
        reference=resolved["missing"],
        anchor={},
    )
    assert context["used"] == []


def test_prediction_defers_only_selected_failure():
    """Check that a deferred broad-point failure fires only when read.

    A broad model that failed is stored as a deferred error. prediction
    must return a good record unchanged and raise the stored error only
    when the failed record is actually requested, so one broken broad
    point does not abort the focused analysis that never reads it, but
    can never be used silently either.
    """
    # A failed broad point should raise when read, while unrelated focused points remain
    # usable.
    good = {"vectors": np.ones((2, 3))}
    deferred = {"deferred_error": "broad model failed"}
    assert w0wa_jobs.prediction(good) is good
    with pytest.raises(RuntimeError, match="broad model failed"):
        w0wa_jobs.prediction(deferred)


@pytest.mark.parametrize("size", [1, 2, 18])
def test_postprocessing_shares_only_matching_quadratures(
    tmp_path,  # pytest's private output directory
    size,  # serial, small MPI run or the full Puma allocation
):
    """Check the postprocessing path through row splitting and reassembly.

    Only the first two settings may share CAMB. Changing the transfer grid,
    the global integration level, the non-Limber limit or the probe must
    give an independent calculation. Distinct row values detect a swap.
    """
    rows = list(range(25))
    jobs = []
    for index in range(6):
        native = {
            "integration_accuracy": 1 if index == 3 else 0,
            "integration_accuracy_ss": 2 if index == 1 else 1,
            "integration_accuracy_gs": 1,
            "integration_accuracy_gg": 1,
            "lmax_nonlimber": 400 if index == 4 else 225,
        }
        jobs.append({
            "probe": "shear" if index == 5 else "3x2pt",
            "rows": rows,
            "target": tmp_path / f"candidate_{index}.npz",
            "value": index + 1,
            "setting": {
                "likelihood": native,
                "camb": {"kmax": 20 if index == 2 else 10},
            },
        })
    visits = []

    def measure(
        jobs,  # split jobs in scheduling order
        mpi_comm,  # serial or toy communicator
        root_only=False,  # results are read at rank zero
        owners=None,  # assigned rank per split job
    ):
        """Simulate all ranks with integer vectors and a shared warm-up."""

        # Default ownership partitions jobs by their assigned MPI rank.
        if owners is None:
            owners = [0] * len(jobs)

        # Capture every rank's written outputs for conflict checks.
        written = {}
        for rank in range(size):
            work = w0wa_jobs.worker_jobs(
                jobs=jobs,
                owners=owners,
                rank=rank,
            )

            # Collect each rank's visits and synthetic trial writes in execution order.
            for first in work:
                assert first.get("warmup", first["rows"][-1]) == 24
                visits.extend(first["rows"])
                group = [(first["target"], first["value"])]
                for target, rule in first.get("trials", []):
                    assert first["value"] == 1
                    assert rule["integration_accuracy_ss"] == 2
                    group.append((Path(target), 2))
                for target, value in group:
                    written[target] = (value, first["rows"])

        # Verify each job's observed owner before returning the synthetic trial.
        for job in jobs:
            assert written[job["target"]] == (job["value"], job["rows"])
        return _toy_evaluate(
            jobs=jobs,
            mpi_comm=mpi_comm,
            root_only=root_only,
            owners=owners if mpi_comm is not None else None,
        )

    comm = None if size == 1 else RootComm(size)
    result = w0wa_jobs.evaluate_pool(
        jobs=jobs,
        comm=comm,
        cost=_toy_cost,
        evaluate=measure,
        root_only=True,
        post=True,
    )
    assert sorted(visits) == sorted(5 * rows)
    for index, record in enumerate(result):
        assert np.all(record["vectors"][:, 0] == index + 1)
        np.testing.assert_array_equal(record["vectors"][:, 1], rows)


def test_postprocessing_splits_the_costly_tail():
    """Check that the heavy tail settings are split over several ranks.

    Fifty cheap settings plus seven increasingly heavy ones at 18 ranks:
    with split_heavy, each of the seven heavy settings must spread its
    25 rows over at least two ranks, and the heaviest at least as widely
    as the next one. Keeping a 38x-cost setting on one rank would make
    that rank the whole batch's finishing time.
    """
    # The high-cost tail should use several ranks instead of leaving one rank to finish
    # last.
    costs = [1.0] * 50 + [3.9, 9.7, 11.3, 13.1, 14.9, 19.5, 38.0]
    owners = w0wa_jobs.pooled_owners(
        counts=[25] * len(costs),
        weights=costs,
        size=18,
        split_heavy=True,
    )
    for assignment in owners[-7:]:
        assert len(set(assignment)) >= 2
    assert len(set(owners[-1])) >= len(set(owners[-2]))


def test_default_worker_receives_its_survey(tmp_path):
    """Use the production call signature, including Python's implicit self."""
    # The default worker must receive the survey instance that owns the output.
    from shared_test_units.w0wa_accuracy import W0waAccuracyCore

    class Survey(W0waAccuracyCore):
        """Stand in for a survey without starting a physical model."""

        COCOA = tmp_path

        def worker(
            self,
            request,  # serialized model settings and ordered points
            output,  # prediction archive in the rank's working folder
        ):
            """Write the requested rows so evaluate must read the archive back."""
            assert Path.cwd() == self.COCOA
            assert request["warmup"] == request["rows"][-1]
            np.savez(output, values=[row["x"] for row in request["rows"]])

    result = Survey().evaluate(
        probe="shear",
        setting={},
        rows=[{"x": 1}, {"x": 2}],
        target=tmp_path / "predictions.npz",
    )
    np.testing.assert_array_equal(result["values"], [1, 2])


def test_ordinary_row_cost_needs_no_selection_driver():
    """The rank scheduler can price an ordinary job before any selection."""
    # The scheduler must price the baseline job before any selection object exists.
    from shared_test_units.w0wa_accuracy import W0waAccuracyCore

    controls = {
        "integration_accuracy": 0,
        "integration_accuracy_ss": 1.,
        "integration_accuracy_gs": 1.,
        "integration_accuracy_gg": 1.,
        "accuracyboost": 1.,
    }
    job = {
        "probe": "shear",
        "setting": {"likelihood": controls,
                    "camb": {"AccuracyBoost": 1.05, "lAccuracyBoost": 1.0}},
    }
    assert 1. < W0waAccuracyCore()._row_cost(job) < 2.


@pytest.mark.parametrize("boost", [0., -1., np.inf, np.nan])
def test_invalid_postprocessing_boost(boost):
    """The k range can be preserved only for finite, positive boosts."""
    # An invalid boost cannot preserve a finite positive k range, so reject it before
    # planning.
    from shared_test_units.w0wa_scoring import W0waAccuracyDriver

    controls = {"accuracyboost": 1., "kmax_boltzmann": 5.}
    with pytest.raises(ValueError, match="accuracyboost"):
        W0waAccuracyDriver().post_rung(
            mcmc={"likelihood": controls},
            changes={"accuracyboost": boost},
        )
    assert 1. == controls["accuracyboost"]


if "__main__" == __name__:
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
