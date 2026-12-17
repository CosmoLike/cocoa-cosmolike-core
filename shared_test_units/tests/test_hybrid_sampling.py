"""Tests for cocoa_hybrid_sampling.py, the shared EMUL2 sampler launcher.

What the tested code does in the pipeline
-----------------------------------------
cocoa_hybrid_sampling.py is the launcher that every project's
EXAMPLE_EMUL2_*.py script wraps. EMUL2 is the hybrid mode of a survey
likelihood (use_emulator: 2): trained emulators supply the matter power
spectra and the background, and CosmoLike computes the survey
projections, so CAMB must not appear anywhere in the theory block — not
even for the background. Nautilus is the launcher's nested sampler: it
draws points from the prior, keeps a set of "live" points, and assigns
each evaluated point a posterior weight; its checkpoint is the HDF5 file
it saves while it runs, so a run can be resumed.

Why these tests exist, and how they work
----------------------------------------
A hidden CAMB call in an EMUL2 run would invalidate the run (the
emulator route is the thing being used and certified) while looking
exactly like a working chain, so the CAMB guards must fire early and in
every disguise. The sampler bookkeeping (option defaults, checkpoints,
leftover outputs) protects long runs: a wrong resume or a silently
overwritten result costs days of computation.

  - test_resolved_emul2_providers_refuse_hidden_backends: the resolved
    Cobaya model is inspected provider by provider; emulator theories
    must supply every requirement, and a CAMB power source or a nested
    CAMB model inside emulmps is refused;
  - test_emul2_rejects_camb_before_building_model: an input that names
    CAMB directly, as the class of another theory, or as a source of the
    matter emulator is refused before any model is built;
  - test_emul2_comparison_candidate_has_no_camb: the emulator-only
    candidate that the shared emulator-versus-CAMB comparison builds
    from a CAMB reference input has no CAMB entry and no CAMB-only
    parameter, and the reference input stays unchanged;
  - test_emul2_comparison_candidate_rejects_camb_sources: the same
    candidate refuses an emulmps lin_source or boost_source of camb,
    both for the full EMUL2 route and for the matter-power-only
    diagnostic;
  - test_profile_sampled_name: the profile option selects a sampled
    parameter by name, loads an explicit fiducial without evaluating
    the model, and refuses names that are not sampled;
  - test_nautilus_effective_sample_target: the default target of
    effective samples (--neff) and the cap on likelihood calls
    (--maxfeval), which the bounded tests below rely on;
  - test_nautilus_posterior_output: Nautilus saves evaluated points to
    its checkpoint even when it cannot assign posterior weights; two
    analytic likelihoods (a flat one, and one finite at a single point)
    show that the checkpoint and the posterior chain then report
    different quantities;
  - test_nautilus_resumes_checkpoint: a resumed run continues from the
    checkpoint, and a changed setting is refused without touching it;
  - test_minimize_refuses_a_leftover_result_table: a minimization whose
    result table chains/<outroot>.txt already exists stops before it
    samples and leaves the table's bytes unchanged.

Except for the provider and comparison-candidate tests, which call the
shared code directly, each test runs the launcher in a separate Python
process (subprocess), as a user would, and reads its output and the
files it writes; analytic toy likelihoods replace the survey, so no
emulator weights or survey data are needed. A failure points at
cocoa_hybrid_sampling.py (or shared_test_units/emulator.py for the
provider checks). Run this file with pytest from the activated Cocoa
environment.
"""

from pathlib import Path
from shared_test_units.worker_process import run_worker
import sys
from textwrap import dedent

import h5py
import numpy as np
import pytest
import yaml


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
        assert np.isfinite(np.loadtxt(chain)).all()
        assert parameter_names.is_file()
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
