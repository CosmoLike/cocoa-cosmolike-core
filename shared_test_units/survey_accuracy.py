"""Compare complete predictions at fixed joint points for one survey at a time.

This module is the driver behind each project's accuracy run. For every
case (one probe combination and its Evaluate configuration) it draws 25
focused points from the saved Fisher region and 25 broad points from the
analysis priors, with cosmology and nuisance parameters varied together;
evaluates each candidate numerical setting and a refined reference at
exactly those points; and scores each candidate by the prediction
distance Δχ² = δd^T C^-1 δd with the survey's retained covariance. The
selection, reporting and plotting steps then read the saved score
records.

main() exposes the steps as a command line (draw, projections, timing,
scores, apply, table, plot, ...), each writing its records into the run
folder so later steps and reruns reuse finished work instead of
recomputing it.
"""

import argparse
from copy import deepcopy
from dataclasses import dataclass, replace
from hashlib import sha256
from functools import lru_cache
import importlib
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from zipfile import BadZipFile

import numpy as np

from . import baseline_yamls, survey_joint, survey_joint_draws
from .common import make_model
from .projection_suites import _check_native_threads, _masked_vector_fn
from .reference_store import previous_run_folders
from .survey_test_settings import load as load_survey_settings


LIMIT = 0.2
COUNT = 25
OPTICAL = ("ss", "gs", "gg")
BLOCKS = {
    "cosmic_shear": ("ss",),
    "combo_2x2pt": ("gs", "gg"),
    "combo_3x2pt": OPTICAL,
    "combo_6x2pt": (*OPTICAL, "gk", "ks", "kk"),
    "combo_4x2pt_N": ("gg", "cg", "N", "cc", "cs"),
    "combo_6x2pt_N": (*OPTICAL, "cg", "N", "cc", "cs"),
    "combo_6x2ptN": ("gg", "cg", "N", "cc", "cs"),
}
CAMB_KEYS = ("AccuracyBoost", "k_per_logint", "kmax")
GRID_KEYS = (
    "pk_z_refinement", "pk_k_refinement", "lensing_efficiency_refinement",
    "fastpt_refinement",
)


@dataclass(frozen=True)
class Case:
    """One Evaluate configuration and the saved covariance used to propose points."""

    example: int
    probe: str
    reference: str
    recenter: bool = False
    sampler: int | None = None
    lcdm: str | None = None
    tatt: bool = False
    extend_shear_quadrature: bool = False

    @property
    def active(self):
        return BLOCKS[self.probe]


def digest(value):
    """Fingerprint a JSON-serializable value with SHA-256 over sorted keys."""
    text = json.dumps(value, sort_keys=True, allow_nan=False)
    return sha256(text.encode()).hexdigest()


def save(path, value):
    """Write a JSON record, creating the parent folders when needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def configuration(
    project,  # project folder
    case,  # Evaluate source and requested likelihood
):
    """Resolve the target class before choosing its sampled coordinates."""
    from cobaya.input import update_info
    from cobaya.yaml import yaml_load_file

    folder = Path(baseline_yamls.yaml_folder(tests_dir=project / "tests"))
    source = folder / f"EXAMPLE_EVALUATE{case.example}.yaml"
    info = yaml_load_file(str(source))
    name = f"{project.name}.{case.probe}"
    original, = info["likelihood"]
    block = info["likelihood"][original]
    if original != name:
        # An optical subset inherits the common inputs. Its data file,
        # fixed parameters and block layout belong to the target class.
        from .baseline_yamls import _class_options

        block = _class_options(project_dir=project, likelihood_name=name)
        for key in ("path", "kmax_boltzmann", "IA_model"):
            block[key] = info["likelihood"][original][key]
        info["likelihood"] = {name: block}
    if case.sampler is not None:
        path = folder / "mcmc" / f"EXAMPLE_MCMC{case.sampler}.yaml"
        sampler = yaml_load_file(str(path))
        if set(sampler["likelihood"]) != {name}:
            raise ValueError(f"{path} does not sample {name}")
        sampler["sampler"] = info["sampler"]
        info = sampler
        block = info["likelihood"][name]
    info.pop("output", None)
    info["timing"] = True
    info["debug"] = False
    info["stop_at_error"] = True
    block["print_datavector"] = False
    if block["use_emulator"] != 0 or block["non_linear_emul"] != 2:
        raise ValueError(f"{name} requires the ordinary CAMB route")
    extra = info["theory"]["camb"]["extra_args"]
    physics = (extra["halofit_version"], extra["nnu"], extra["standard_neutrino_neff"])
    if physics != ("mead2020", 3.046, 3.046):
        raise ValueError(f"{source} has inconsistent nonlinear or neutrino settings")
    resolved = update_info(info)
    if case.tatt:
        # These are the TATT variants of each project's frozen optical checks.
        import runpy

        origin = runpy.run_path(str(project / "tests/cocoa_test_utils.py"))
        resolved["likelihood"][name]["IA_model"] = 1
        for key, value in origin["TATT_POINT"].items():
            parameter = resolved["params"][key]
            if isinstance(parameter, dict) and "prior" in parameter:
                # Move the Fisher and draw center without fixing a sampled parameter.
                resolved["sampler"]["evaluate"]["override"][key] = float(value)
                continue
            resolved["params"][key] = {"value": float(value)}
    if 0 == resolved["likelihood"][name]["IA_model"]:
        # The Fisher excludes these three TATT-only coordinates under NLA.
        # Keep their example constants in the private test likelihood too.
        center = resolved["sampler"]["evaluate"]["override"]
        for key, spec in resolved["params"].items():
            if not key.endswith(("_A2_1", "_A2_2", "_BTA_1")):
                continue
            if isinstance(spec, dict) and "prior" in spec:
                resolved["params"][key] = {"value": float(center.pop(key))}
    if case.probe == "combo_2x2pt":
        # The joint example's numerical overrides also apply to this mask.
        declarations = load_survey_settings(
            project=project,
            required=("two_by_two_parent_sampler", "two_by_two_parent_examples"),
        )
        parent = replace(case, probe="combo_3x2pt")
        if declarations["two_by_two_parent_sampler"] is not None:
            parent = replace(
                parent,
                sampler=declarations["two_by_two_parent_sampler"],
            )
        examples = declarations["two_by_two_parent_examples"]
        parent_example = examples.get(case.example, examples.get("default"))
        if parent_example is not None:
            parent = replace(parent, example=parent_example)
        joint = configuration(project=project, case=parent)
        shared = controls(joint)
        for key, value in shared["native"].items():
            if key in resolved["likelihood"][name]:
                resolved["likelihood"][name][key] = value
        resolved["theory"]["camb"]["extra_args"].update(shared["camb"])
    return resolved


def controls(info):
    name, = info["likelihood"]
    block = info["likelihood"][name]
    native = {}
    for key in block:
        if key.startswith(("integration_accuracy", "adopt_limber_", "nonlimber_",
                           "cluster_adopt_limber_")) or key in (
            "accuracyboost", "internal_accuracyboost", "lmax", "lmax_nonlimber",
            "kmax_boltzmann", *GRID_KEYS,
        ):
            native[key] = block[key]
    camb = info["theory"]["camb"]["extra_args"]
    return {"native": native, "camb": {key: camb[key] for key in CAMB_KEYS}}


def settings(
    info,  # resolved input
    case,  # active probe blocks
    lcdm=None,  # selected controls for the matching fixed-dark-energy model
    local=None,  # control minima of the one-at-a-time focused checks
):
    """Construct cumulative trials, then two independent accuracy targets."""
    current = controls(info)
    if lcdm is not None:
        current = deepcopy(lcdm)
    native = current["native"]
    camb = current["camb"]
    local_keys = []
    for block in case.active:
        key = "integration_accuracy_" + block.lower()
        if key not in native:
            raise ValueError(f"Missing {key} for {case.probe}")
        local_keys.append(key)
    trials = {"ordinary": deepcopy(current)}
    for key, value in (local or {}).items():
        if key in native and native[key] < value:
            native[key] = type(native[key])(value)
    if native != trials["ordinary"]["native"]:
        trials["local_grids"] = deepcopy(current)
    if "gg" in case.active:
        native["nonlimber_tolerance_gg"] = 0.0
        native["nonlimber_tolerance_gs"] = 0.0
        if current != list(trials.values())[-1]:
            trials["no_early_exit"] = deepcopy(current)
        native["lmax_nonlimber"] = max(400, native["lmax_nonlimber"])
        if current != list(trials.values())[-1]:
            trials["higher_multipoles"] = deepcopy(current)
        for block in case.active:
            if block not in ("gg", "gs", "cg", "cc"):
                continue
            key = f"adopt_limber_{block}"
            if block in ("cg", "cc"):
                key = "cluster_" + key
            if native.get(key) == 1:
                native[key] = 0
                trials[f"nonlimber_{block}"] = deepcopy(current)
    if native["kmax_boltzmann"] < 10:
        native["kmax_boltzmann"] = 10.0
        trials["kmax10"] = deepcopy(current)
    for key in local_keys:
        native[key] = max(native[key], 2.0)
    if "gg" in case.active:
        native["nonlimber_accuracyboost"] = max(2, native["nonlimber_accuracyboost"])
        if native["nonlimber_lowrank_gg"]:
            native["nonlimber_accuracyboost"] = max(8, native["nonlimber_accuracyboost"])
    if current != list(trials.values())[-1]:
        trials["denser_integrals"] = deepcopy(current)
    for key in GRID_KEYS:
        native[key] = max(native[key], 2)
    if current != list(trials.values())[-1]:
        trials["denser_grids"] = deepcopy(current)
    camb.update(AccuracyBoost=2, k_per_logint=50, kmax=50)
    trials["denser_camb"] = deepcopy(current)
    native.update(accuracyboost=max(3, native["accuracyboost"]),
                  internal_accuracyboost=max(2, native["internal_accuracyboost"]),
                  integration_accuracy=max(10, native["integration_accuracy"]),
                  kmax_boltzmann=40.0)
    if "lmax" in native:
        native["lmax"] = max(native["lmax"], 200000)
    if "gg" in case.active:
        native["lmax_nonlimber"] = max(native["lmax_nonlimber"], 800)
        native["nonlimber_accuracyboost"] = max(4, native["nonlimber_accuracyboost"])
        if native["nonlimber_lowrank_gg"]:
            native["nonlimber_lowrank_rank"] = max(8, native["nonlimber_lowrank_rank"])
    for key in GRID_KEYS:
        native[key] = max(native[key], 4)
    for key in local_keys:
        floor = 3 if "N" in case.active else 2
        native[key] = max(native[key], floor)
    trials["reference"] = deepcopy(current)
    native["kmax_boltzmann"] = 60.0
    if "gg" in case.active:
        native["lmax_nonlimber"] *= 2
        native["nonlimber_accuracyboost"] *= 2
        if native["nonlimber_lowrank_gg"]:
            native["nonlimber_lowrank_rank"] = 16
    for key in GRID_KEYS:
        native[key] = max(native[key], 8)
    for key in local_keys:
        native[key] = max(4.0, native[key])
    camb.update(AccuracyBoost=3, k_per_logint=70, kmax=70)
    trials["finer"] = current
    return trials


def _point_identity(info):
    """Keep physical inputs and priors while excluding selected numerical controls."""
    physical = deepcopy(info)
    name, = physical["likelihood"]
    for key in controls(info)["native"]:
        physical["likelihood"][name].pop(key)
    for key in CAMB_KEYS:
        physical["theory"]["camb"]["extra_args"].pop(key)
    return physical


def sample(project, case, info, label, run):
    """Replay this case's complete focused and broad points from its run Fisher.

    Arguments:
      project = survey project directory.
      case    = case choosing the likelihood and data mask.
      info    = current resolved Evaluate configuration.
      label   = case label used in the run-local Fisher folder.
      run     = isolated run directory containing the joint reference.

    Returns:
      Dictionary of source metadata, ordered names, center, covariance and
      two 25-row point banks. No files are written.

    Raises:
      ValueError when the full Fisher, prior, physics or case identity changed.
    """
    from cobaya.yaml import yaml_load_file

    reference = run / "survey_fisher" / label / "point_reference"
    if not reference.is_dir():
        raise ValueError(
            f"{label} has no run-local joint Fisher at {reference}; "
            "start a new draw run before using these points."
        )
    benchmark = yaml_load_file(str(reference / "benchmark.yaml"))
    if _point_identity(benchmark) != _point_identity(info):
        raise ValueError(
            f"{label} joint Fisher physical inputs or priors changed; "
            "start a new run."
        )
    names, center, precision, bounds = survey_joint.read_joint(
        folder=reference, info=info,
    )
    summary = json.loads((reference / "reference.json").read_text())
    saved_bounds = (
        [float("-inf") if value is None else value for value in summary["lower"]],
        [float("inf") if value is None else value for value in summary["upper"]],
    )
    if (summary["names"] != names
            or not np.array_equal(summary["center"], center)
            or not np.array_equal(saved_bounds[0], bounds[0])
            or not np.array_equal(saved_bounds[1], bounds[1])):
        raise ValueError(
            f"{label} reference.json differs from the full Fisher archive; "
            "start a new run."
        )
    matrix_path = reference / "fisher.txt"
    with matrix_path.open() as stream:
        header = stream.readline().strip().removeprefix("# ").split()
    matrix = np.atleast_2d(np.loadtxt(matrix_path))
    if header != names or not np.array_equal(matrix, precision):
        raise ValueError(
            f"{label} fisher.txt differs from the full Fisher archive; "
            "start a new run."
        )
    focused, broad, radii, inner = survey_joint.joint_draws(
        folder=reference, info=info, seed=10137,
    )
    covariance = survey_joint.read_covariance(folder=reference, names=names)
    covariance_path = reference / "bounded_covariance.txt"
    origin = {
        "reference_dir": str(reference.relative_to(run)),
        "fisher_matrix_path": str((reference / "fisher.txt").relative_to(run)),
        "proposal_matrix_path": str(covariance_path.relative_to(run)),
        "proposal_sha256": sha256(covariance_path.read_bytes()).hexdigest(),
        "metric": survey_joint.METRIC,
        "proposal_only": False,
        "approximation_label": "",
        "bounded": True,
        "case": label,
        "probe": case.probe,
        "seed": 10137,
        "physical_digest": digest(_point_identity(info)),
        "fisher_sha256": sha256(
            (reference / "fisher.npz").read_bytes()
        ).hexdigest(),
        "benchmark_sha256": sha256(
            (reference / "benchmark.yaml").read_bytes()
        ).hexdigest(),
        "reference_sha256": sha256(
            (reference / "reference.json").read_bytes()
        ).hexdigest(),
        "matrix_sha256": sha256(matrix_path.read_bytes()).hexdigest(),
    }
    return {
        "source": origin,
        "names": names,
        "center": center.tolist(),
        "covariance": covariance.tolist(),
        "focused_radius2": radii,
        "focused_inner": inner,
        "focused": focused,
        "broad": broad,
    }


def validate(
    project,  # project root
    cases,  # available checks
    out=None,  # when given, store points in this run
    comm=None,  # MPI communicator for full joint Fisher derivatives
):
    """Validate pending cases or build and save their case-local joint banks."""
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior

    rank = 0 if comm is None else comm.Get_rank()
    run = None if out is None else out.parents[2]
    checked = 0
    for label, case in cases.items():
        info = configuration(project=project, case=case)
        unused_model, center, unused_cuts = survey_joint.fisher_inputs(info=info)
        prior = Prior(
            parameterization=Parameterization(info_params=info["params"]),
            info_prior=info.get("prior"),
        )
        prior_row = np.asarray([center[name] for name in prior.params])
        log_priors = np.asarray(prior.logps(x=prior_row))
        if not np.isfinite(log_priors).all():
            raise ValueError(
                f"{label} joint Fisher center lies outside its Cobaya prior; "
                "correct the Evaluate center before drawing."
            )
        if np.any(log_priors[1:] != 0.0):
            raise ValueError(
                f"{label} has a finite external-prior weight; "
                "joint drawing requires hard cuts only."
            )
        if out is None:
            survey_joint_draws.draw_broad_points(info=info, count=1)
        ladder = settings(info=info, case=case)
        for entry in ladder.values():
            for key in GRID_KEYS:
                if entry["native"][key] < 1:
                    raise ValueError(f"{label} needs a positive {key}")
        if out is not None:
            reference = run / "survey_fisher" / label / "point_reference"
            target = out / label / "points.json"
            exists = target.is_file() if rank == 0 else None
            if comm is not None:
                exists = comm.bcast(exists, root=0)
            if exists:
                survey_joint.verify_reference(
                    project=project,
                    case=case,
                    info=info,
                    folder=reference,
                )
            else:
                survey_joint.fit(
                    project=project,
                    case=case,
                    info=survey_joint.refined(info),
                    folder=reference,
                    comm=comm,
                )
            problem = None
            if rank == 0:
                try:
                    draws = sample(
                        project=project, case=case, info=info,
                        label=label, run=run,
                    )
                    if target.exists():
                        if json.loads(target.read_text()) != draws:
                            raise ValueError(
                                f"{target} holds a different point bank; start a new run."
                            )
                    else:
                        save(target, draws)
                    print(f"  {label}   25 joint Fisher focused and 25 broad points   "
                          f"blocks {', '.join(case.active)}")
                except Exception as error:
                    problem = f"{label}: {type(error).__name__}: {error}"
            check_root_phase(comm=comm, problem=problem)
        else:
            print(f"  {label}   joint Fisher and points pending   "
                  f"blocks {', '.join(case.active)}")
        checked += 1
    if rank == 0:
        print(f"  Survey inputs    {checked} checked, {checked} passed, 0 failed")


def verify_draws(project, cases, run):
    """Refuse completed ordinary draw banks that differ from the current inputs."""
    for label, case in cases.items():
        info = configuration(project=project, case=case)
        survey_joint.verify_reference(
            project=project,
            case=case,
            info=info,
            folder=run / "survey_fisher" / label / "point_reference",
        )
        expected = sample(
            project=project, case=case, info=info, label=label, run=run,
        )
        path = run / "tests/data_vector/survey_accuracy" / label / "points.json"
        if not path.is_file() or json.loads(path.read_text()) != expected:
            raise ValueError(f"{path} is missing or stale; start a new run.")
        print(f"  {label}   joint Fisher points verified")


def distance(
    left,  # masked prediction
    right,  # matched target on the same rows
    precision,  # full masked inverse covariance
):
    residual = left - right
    value = float(residual @ precision @ residual)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"Invalid prediction distance {value}")
    return value


def survey(
    ci,  # active project extension
    case,  # optical, Fourier or cluster container
):
    if "N" in case.active:
        return (ci.compute_data_vector_cluster_masked, ci.get_mask_cluster,
                ci.get_inv_cov_masked_cluster, ci.get_dv_masked_cluster)
    read = _masked_vector_fn(u=None, ci=ci)
    return read, ci.get_mask, ci.get_inv_cov_masked, ci.get_dv_masked


def ordered(
    groups,  # lists of (original index, result) returned by the MPI ranks
    count,  # number of input rows
):
    rows = [None] * count
    for group in groups:
        for index, result in group:
            if not 0 <= index < count or rows[index] is not None:
                raise ValueError(f"Unexpected or duplicate row {index}")
            rows[index] = result
    if None in rows:
        raise ValueError(f"Missing MPI row {rows.index(None)}")
    return rows


def model_input(
    info,  # resolved scientific configuration
    setting,  # only numerical settings change
):
    trial = deepcopy(info)
    trial.pop("sampler", None)
    name, = trial["likelihood"]
    trial["likelihood"][name].update(setting["native"])
    trial["theory"]["camb"]["extra_args"].update(setting["camb"])
    return trial


@lru_cache(maxsize=None)
def _code_digest(project):
    """Hash the loaded libraries and Python prediction sources once per process."""
    import camb

    extension = importlib.import_module(f"cosmolike_{project.name}_interface")
    paths = [Path(extension.__file__), Path(__file__)]
    paths.extend(sorted((project / "likelihood").glob("*.py")))
    source = Path(camb.__file__).parent
    for pattern in ("*.py", "*.so", "*.dylib"):
        paths.extend(sorted(source.glob(pattern)))
    fingerprint = sha256()
    for path in paths:
        fingerprint.update(path.name.encode())
        fingerprint.update(path.read_bytes())
    return fingerprint.hexdigest()


def physical_inputs(
    project,  # project and compiled library
    info,  # resolved likelihood including fixed cosmology and nuisance settings
):
    """Bind cached predictions to the physical model, alongside the trial controls."""
    physical = deepcopy(info)
    name, = physical["likelihood"]
    block = physical["likelihood"][name]
    for key in controls(info)["native"]:
        block.pop(key)
    for key in CAMB_KEYS:
        physical["theory"]["camb"]["extra_args"].pop(key)
    return digest([physical, _code_digest(project)])


def evaluate(
    project,  # survey folder
    case,  # probe combination
    info,  # resolved input
    setting,  # single configuration
    points,  # rows on this rank
    warmup,  # fixed first model call before timing
    mode,  # timing, scores, preflight, block or projections
):
    """Keep the provider and the matching native vector in the same process."""
    ci = importlib.import_module(f"cosmolike_{project.name}_interface")
    threads = int(os.environ["OMP_NUM_THREADS"])
    read, read_mask, read_precision, read_data = survey(ci=ci, case=case)
    trial = model_input(info=info, setting=setting)
    name, = trial["likelihood"]
    declarations = load_survey_settings(
        project=project,
        required=("block_cases", "block_probe_overrides", "projection_gg_cap"),
    )
    rows = []
    with make_model(info=trial) as model:
        like = model.likelihood[name]
        theory = []
        for key, component in model.theory.items():
            if key == "camb" or key.startswith("camb."):
                theory.append(component)
        if not theory:
            raise ValueError(f"{name} has no CAMB timer")
        for key, value in setting["native"].items():
            if getattr(like, key) != value:
                raise ValueError(f"Native setting {key} differs from {value}")
        preflight = mode == "preflight"
        if preflight:
            if threads < 2:
                raise ValueError("The thread comparison needs two or more OpenMP threads")
            like.set_cache_size(0)
        ci.set_omp_threads(n=threads)
        warm = model.logposterior(warmup, cached=preflight)
        if not np.isfinite(warm.logpost):
            raise ValueError(f"{name} has a nonfinite warm-up posterior")
        _check_native_threads(ci=ci, expected=threads)
        _, transfer = model.theory["camb.transfers"].get_CAMB_transfers()
        params = transfer.Params
        camb = setting["camb"]
        if (params.Accuracy.AccuracyBoost != camb["AccuracyBoost"]
                or params.Transfer.k_per_logint != camb["k_per_logint"]
                or params.Transfer.kmax < camb["kmax"]
                or abs(params.N_eff - 3.046) > 1.e-12
                or params.NonLinearModel.halofit_version != "mead2020"):
            raise ValueError(f"CAMB readback differs for {name}")
        mask = np.asarray(read_mask()).reshape(-1).copy()
        precision = np.array(read_precision(), dtype=np.float64)
        data = np.array(read_data(), dtype=np.float64)
        if (not np.isin(mask, [0, 1]).all() or not mask.any()
                or precision.shape != (mask.size, mask.size)
                or data.shape != mask.shape or not np.isfinite(precision).all()):
            raise ValueError(f"{name} has inconsistent data, mask or covariance")
        identity_hash = sha256(physical_inputs(project=project, info=info).encode())
        for array in (mask, precision, data):
            identity_hash.update(array.tobytes())
        for attribute in ("lens_file", "source_file", "nz_cluster_file"):
            path = getattr(like, attribute, None)
            if path:
                identity_hash.update(Path(path).read_bytes())
        identity = identity_hash.hexdigest()
        layout = None
        if declarations.get("block_diagnostics") and mode in ("scores", "projections"):
            from .survey_blocks import block_layout, layout_getters

            probe = declarations["block_probe_overrides"].get(case.probe, case.probe)
            names, active = declarations["block_cases"][probe]
            if tuple(active) != tuple(case.active):
                raise ValueError(f"{probe}: active blocks {active} differ from {case.active}")
            sizes, starts, _ = layout_getters(ci=ci, names=tuple(names))
            layout = block_layout(
                names=names,
                active=active,
                read_sizes=sizes,
                read_starts=starts,
                mask=mask,
            )
        for index, point in enumerate(points):
            ci.set_omp_threads(n=threads)
            team = threads
            if preflight:
                if index == len(points) - 1:
                    team = 1
                like._cosmolike_omp_threads = team
            try:
                before = like.timer.time_sum
                camb_before = sum(part.timer.time_sum for part in theory)
                result = model.logposterior(point, cached=preflight)
                times = [like.timer.time_sum - before,
                         sum(part.timer.time_sum for part in theory) - camb_before]
                _check_native_threads(ci=ci, expected=team)
                if getattr(like, "use_baryon_pca", False):
                    prefix = declarations.get("baryon_prefix")
                    if prefix is None:
                        raise ValueError(f"{name} needs its baryon parameter prefix")
                    coefficients = []
                    for pc in range(like.npcs):
                        coefficients.append(point.get(f"{prefix}{pc + 1}", 0.0))

                    def read():
                        return ci.compute_data_vector_masked_with_baryon_pcs(Q=coefficients)

                vector = np.array(read(), dtype=np.float64)
                if (vector.shape != mask.shape or not np.isfinite(vector).all()
                        or not np.isfinite(result.logpost)):
                    raise ValueError(f"{name} produced an invalid prediction at {point}")
                np.testing.assert_array_equal(mask, np.asarray(read_mask()).reshape(-1))
                np.testing.assert_array_equal(precision, read_precision())
                np.testing.assert_allclose(
                    distance(left=vector, right=data, precision=precision),
                    -2.0 * result.loglikes[0],
                    rtol=1.e-8,
                    atol=1.e-8,
                )
                row = {"vector": vector, "time": times}
                if layout is not None:
                    if np.any(vector[mask == 0] != 0):
                        raise AssertionError(f"{name}: nonzero predictions on removed rows")
                    row["block_layout"] = layout
                if mode == "blocks":
                    from .survey_blocks import check_blocks

                    probe = case.probe
                    probe = declarations["block_probe_overrides"].get(probe, probe)
                    block_cases = declarations["block_cases"]
                    if probe in block_cases:
                        block_names, expected_active = block_cases[probe]
                        row["response"] = check_blocks(
                            like=like,
                            ci=ci,
                            read_vector=read,
                            block_names=block_names,
                            expected_active=expected_active,
                        )
                    row["retained"] = int(mask.sum())
                    row["length"] = int(mask.size)
                if mode == "projections":
                    from .survey_projections import variants
                    from .survey_refinement import grid_scores

                    vectors = variants(
                        like=like,
                        ci=ci,
                        read_vector=read,
                        active=case.active,
                        gg_cap_source=declarations["projection_gg_cap"],
                        extend_shear_quadrature=case.extend_shear_quadrature,
                    )
                    if layout is not None:
                        from .survey_blocks import projection_responses

                        row["responses"] = projection_responses(
                            vectors=vectors,
                            layout=layout,
                            mask=mask,
                            compare_svd=0 == int(getattr(like, "include_HOD_GX", 0)),
                        )
                    row["grid_scores"] = grid_scores(vectors=vectors, precision=precision)
                    row["distances"] = projection_distances(
                        vectors=vectors,
                        precision=precision,
                    )
                rows.append(row)
            finally:
                ci.set_omp_threads(n=threads)
        if preflight:
            for index in (1, 3):
                np.testing.assert_array_equal(rows[0]["vector"], rows[index]["vector"])
            if np.array_equal(rows[0]["vector"], rows[2]["vector"]):
                raise ValueError("Changing the cosmology left the prediction unchanged")
            np.testing.assert_allclose(rows[0]["vector"], rows[4]["vector"],
                                       rtol=1.e-10, atol=1.e-12)
    return rows, identity, precision


def projection_distances(
    vectors,  # pairs of matched engines and independent grid refinements
    precision,  # inverse covariance of this exact probe
):
    results = {}
    for name, vector in vectors.items():
        if name == "ordinary" or name.startswith("grid:"):
            continue
        prefix = name.split(";", 1)[0]
        target = "ordinary"
        if prefix.endswith((":FKEM", ":non-Limber")):
            continue
        if prefix.endswith(":SVD"):
            target = name.replace(":SVD", ":FKEM", 1)
        if prefix.endswith(":Limber"):
            target = name.replace(":Limber", ":non-Limber", 1)
        results[name] = distance(left=vector, right=vectors[target], precision=precision)
    return results


def select(
    scores,  # candidates in increasing accuracy order, focused rows first
    times,  # paired native and CAMB costs in original point order
):
    """Apply the focused requirement before considering broad-prior performance."""
    passing = []
    for name, values in scores.items():
        if len(values) != 2 * COUNT or not np.all(np.isfinite(values)):
            raise ValueError(f"Missing or invalid scores for {name}")
        if max(values[:COUNT]) < LIMIT:
            passing.append(name)
    if not passing:
        raise ValueError("No setting passes all 25 focused points")
    base = passing[0]
    selected = base
    base_time = np.mean(times[base], axis=0)
    for name in passing[1:]:
        gain = []
        for group in (slice(None, COUNT), slice(COUNT, None)):
            gain.append(np.median(scores[base][group]) - np.median(scores[name][group]))
        extra = np.mean(times[name], axis=0) - base_time
        if max(gain) >= 0.1 and np.all((extra < 0.1 * base_time) | (extra < 0.01)):
            selected = name
    eligible = list(passing)
    eligible = eligible[eligible.index(selected):]
    post = min(eligible, key=lambda name: np.median(scores[name][COUNT:]))
    for name in eligible:
        if max(scores[name][COUNT:]) < LIMIT:
            post = name
            break
    return base, selected, post


def plan_rows(
    counts,  # fixed count for each calculation
    size,  # participating ranks
    weights,  # fixed relative cost per row
):
    """Assign expensive settings first. Each rank gets whole model evaluations."""
    plan = [[] for _ in counts]
    load = [0] * size
    for job in sorted(range(len(counts)), key=lambda i: -weights[i]):
        for _ in range(counts[job]):
            owner = min(range(size), key=load.__getitem__)
            load[owner] += weights[job]
            plan[job].append(owner)
    return plan


def distribute(
    comm,  # optional MPI communicator
    project,  # survey root
    case,  # probe and data layout
    info,  # resolved input
    trials,  # all configurations for these same points
    points,  # original row order
    mode,  # measurement type
    offset=0,  # rotate the first paired position across probes
):
    """Return ordered vectors on rank zero, keeping timing pairs on one rank."""
    rank = 0 if comm is None else comm.Get_rank()
    size = 1 if comm is None else comm.Get_size()
    n = len(points)
    weights = {
        "finer": 14,
        "native_finer": 14,
        "reference": 7,
        "native_reference": 7,
        "denser_camb": 3,
    }
    owners = plan_rows(
        counts=[n] * len(trials),
        size=size,
        weights=[weights.get(key, 1) for key in trials],
    )
    local = []
    start = perf_counter()
    identity = None
    precision = None
    count = 0
    for job, (name, setting) in enumerate(trials.items()):
        parts = owners[job]
        if mode == "timing":
            parts = [(offset + i) % size for i in range(n)]
        indices = [i for i, owner in enumerate(parts) if rank == owner]
        if not indices:
            continue
        rows, check, precision = evaluate(
            project=project,
            case=case,
            info=info,
            setting=setting,
            points=[points[i] for i in indices],
            warmup=points[-1],
            mode=mode,
        )
        if identity is not None and identity != check:
            raise ValueError("The covariance, mask or data changed across settings")
        identity = check
        for i, row in zip(indices, rows, strict=True):
            local.append((job * n + i, row))
        count += len(indices)
    work = perf_counter() - start
    group = (local, identity, count, work)
    groups = [group] if comm is None else comm.gather(group, root=0)
    if rank:
        return None, None, None
    identities = {g[1] for g in groups if g[1] is not None}
    if len(identities) != 1:
        raise ValueError("MPI ranks used different covariance, mask or data")
    for index, (_, _, num, secs) in enumerate(groups):
        print(f"MPI work for {mode} rank {index}: {num} rows in {secs:.3f} s")
    merged = ordered(groups=[g[0] for g in groups], count=len(trials) * n)
    output = {}
    for job, name in enumerate(trials):
        output[name] = merged[job * n:(job + 1) * n]
    return output, identities.pop(), precision


def grid_choice(
    out,  # numerical output folder
    label,  # probe combination
):
    name = label.replace("2x2pt", "3x2pt")
    path = out / name / "grid_selection.json"
    record = json.loads(path.read_text())
    if record["unresolved"]:
        raise ValueError(f"Unresolved integration controls in {path}")
    return record["selected"]


def baseline_for_case(
    case,  # assigned probe
    out,  # current run
):
    if not case.lcdm:
        return None
    result = json.loads((out / case.lcdm / "results.json").read_text())
    return result["settings"][result["selected"]]


def check_preflight(
    comm,  # optional MPI communicator
    project,  # project root
    cases,  # configurations
    out,  # record root
):
    """Run the repeat/change/revisit test with a full CAMB team."""
    rank = 0 if comm is None else comm.Get_rank()
    size = 1 if comm is None else comm.Get_size()
    jobs = []
    weights = []
    for label, case in cases.items():
        info = configuration(project=project, case=case)
        ordinary = baseline_for_case(case=case, out=out)
        ladder = settings(info=info, case=case, lcdm=ordinary,
                          local=grid_choice(out=out, label=label))
        draws = json.loads((out / label / "points.json").read_text())
        for name, setting in ladder.items():
            jobs.append((label, case, info, name, setting, draws["focused"][:2]))
            weights.append({"finer": 14, "reference": 7, "denser_camb": 3}.get(name, 1))
    plan = plan_rows(counts=[1] * len(jobs), size=size, weights=weights)
    local = []
    for index, job in enumerate(jobs):
        if plan[index][0] != rank:
            continue
        label, case, info, name, setting, (first, other) = job
        start = perf_counter()
        rows, identity, _ = evaluate(
            project=project,
            case=case,
            info=info,
            setting=setting,
            points=[first, first, other, first, first],
            warmup=first,
            mode="preflight",
        )
        print(f"MPI work for {label} {name} rank {rank}: {perf_counter() - start:.3f} s")
        local.append((index, {
            "label": label, "setting": name, "survey": identity,
            "inputs": digest([setting, first, other]),
            "threads": int(os.environ["OMP_NUM_THREADS"]),
        }))
    groups = [local] if comm is None else comm.gather(local, root=0)
    if not rank:
        checks = ordered(groups=groups, count=len(jobs))
        for label in cases:
            results = [item for item in checks if item["label"] == label]
            save(out / label / "thread_checks.json", results)
        print(f"  Cache and thread consistency    {len(jobs)} checked, "
              f"{len(jobs)} passed, 0 failed")


def report_projection(
    rows,  # individual measurements at 25 focused and 25 broad points
    folder,  # this probe's output
    identity,  # digest of the actual retained survey
):
    """Select the projection grids and save this probe's projection scores.

    choose_grids must resolve every projection setting from the per-row
    grid scores; an unresolved setting is printed as FAIL and stops the
    run, because later stages would inherit an uncertified projection.
    The saved projection_checks.json pairs the survey digest with the
    per-setting distance series, and the printed table shows the
    largest focused and broad distances per setting.
    """
    from .survey_refinement import choose_grids

    grid = choose_grids(rows=[row["grid_scores"] for row in rows])
    save(folder / "grid_selection.json", grid)
    values = {}
    for key in rows[0]["distances"]:
        values[key] = [item["distances"][key] for item in rows]
    report = {"survey": identity, "scores": values}
    if "block_layout" in rows[0]:
        layout = rows[0]["block_layout"]
        for row in rows:
            if row["block_layout"] != layout:
                raise ValueError(f"{folder.name}: projection rows have different layouts")
            if row["responses"].keys() != rows[0]["responses"].keys():
                raise ValueError(f"{folder.name}: projection rows tested different controls")
        report["block_layout"] = layout
        report["changed_rows"] = [row["responses"] for row in rows]
        report["group_sizes"] = {"focused": COUNT, "broad": COUNT}
        print(f"      Block isolation    {len(layout)} blocks × {len(rows)} points")
    save(folder / "projection_checks.json", report)
    for key, pair in grid["reference_pairs"].items():
        if pair == ["x16", "x32"]:
            earlier = max(grid["scores"][key]["x4_to_x8"])
            current = max(grid["scores"][key]["x16_to_x32"])
            print(f"  {key}   max Δχ²   ×4 vs ×8 {earlier:.6g}   "
                  f"×16 vs ×32 {current:.6g} over all {len(rows)} points")
    for key, problem in grid["unresolved"].items():
        print(f"  FAIL  {key}   {problem['reason']} at rows {problem['points']}")
    if grid["unresolved"]:
        raise ValueError(f"{folder.name} cannot certify the listed projection settings")
    print("      Largest Δχ² vs ordinary settings          Focused    Broad")
    for key, series in values.items():
        label = key.split(";", 1)[0]
        if label.endswith(":Limber"):
            label += " vs non-Limber"
        elif label.endswith(":SVD"):
            label += " vs FKEM"
        print(f"      {label:<40} {max(series[:COUNT]):8.2g} {max(series[COUNT:]):8.2g}")


def read_reference(
    path,  # saved reference.npz
    fingerprint,  # current controls, sample, label and thread digest
    survey,  # current physical inputs, mask, covariance and data digest
    source,  # current point-source digest
    settings_digest,  # current reference and finer controls digest
    points_digest,  # current ordered sample digest
    count,  # number of focused and broad rows
    checksum,  # digest recorded by the completed stage
    names=("reference", "finer"),  # archive vector field names
):
    """Read only complete, finite references bound to this numerical comparison.

    A damaged or incomplete cache is a miss so the numerical path can
    recompute it. The completed result must sign off the archive digest.
    """
    if path.is_symlink() or not path.is_file():
        return None
    if not isinstance(checksum, str):
        return None
    try:
        if checksum is not None and sha256(path.read_bytes()).hexdigest() != checksum:
            return None
        with np.load(path, allow_pickle=False) as saved:
            if str(saved["inputs"]) != fingerprint or str(saved["survey"]) != survey:
                return None
            for key, expected in (
                ("source", source),
                ("settings", settings_digest),
                ("points", points_digest),
            ):
                if key not in saved:
                    return None
                if str(saved[key]) != expected:
                    return None
            reference = saved[names[0]].copy()
            finer = saved[names[1]].copy()
            precision_digest = None
            if "precision_sha256" not in saved:
                return None
            precision_digest = str(saved["precision_sha256"])
        if (reference.dtype != np.float64 or finer.dtype != np.float64
                or reference.ndim != 2 or finer.shape != reference.shape
                or reference.shape[0] != count
                or not np.isfinite(reference).all()
                or not np.isfinite(finer).all()):
            return None
        return {names[0]: reference, names[1]: finer}, precision_digest
    except (BadZipFile, EOFError, KeyError, OSError, TypeError, ValueError):
        return None


def previous_reference(
    run,  # current run root
    label,  # exact successful accuracy step
    draws,  # current sample and source record
    ladder,  # current complete numerical ladder
    fingerprint,  # current full comparison digest
    survey,  # measured current survey identity
    names=("reference", "finer"),  # archive vector names
    archive="reference.npz",  # distinct output for each numerical stage
    result_name="results.json",  # successful step's result record
    step=None,  # successful step marker; default accuracy_<label>
    source=None,  # source digest including postprocessing code when relevant
):
    """Find a verified matching reference pair in a successful sibling run."""
    if source is None:
        source = digest(draws["source"])
    if step is None:
        step = f"accuracy_{label}"
    points = draws["focused"] + draws["broad"]
    settings_digest = digest([ladder[name] for name in names])
    points_digest = digest(points)
    for prior in previous_run_folders(run=run, step=step):
        tests = prior / "tests"
        data_vector = tests / "data_vector"
        survey_accuracy = data_vector / "survey_accuracy"
        folder = survey_accuracy / label
        linked = (tests, data_vector, survey_accuracy, folder)
        if any(path.is_symlink() for path in linked):
            continue
        points_path = folder / "points.json"
        results_path = folder / result_name
        if points_path.is_symlink() or results_path.is_symlink():
            continue
        try:
            saved_draws = json.loads(points_path.read_text())
            result = json.loads(results_path.read_text())
        except (OSError, ValueError, TypeError):
            continue
        if not isinstance(result, dict):
            continue
        if (saved_draws != draws or result.get("label") != label
                or result.get("inputs") != fingerprint
                or result.get("survey") != survey
                or result.get("settings") != ladder):
            continue
        if (result.get("reference_source") != source
                or not isinstance(result.get("reference_sha256"), str)):
            continue
        loaded = read_reference(
            path=folder / archive,
            fingerprint=fingerprint,
            survey=survey,
            source=source,
            settings_digest=settings_digest,
            points_digest=points_digest,
            count=len(points),
            checksum=result.get("reference_sha256"),
            names=names,
        )
        if loaded is not None:
            return loaded, prior
    return None, None


def choose_reference(
    run,  # current run root
    folder,  # current probe output directory
    label,  # exact accuracy step
    draws,  # current sample and its source
    ladder,  # current numerical settings
    fingerprint,  # full current comparison digest
    survey,  # current measured survey identity
    recompute,  # force fresh reference evaluations
    names=("reference", "finer"),  # archive vector names
    archive="reference.npz",  # stage-specific archive file
    result_name="results.json",  # stage-specific result record
    step=None,  # exact prior successful step
    source=None,  # source digest, including stage code when relevant
):
    """Use the current run first, then a verified successful sibling run."""
    if recompute:
        return None, None, None
    if source is None:
        source = digest(draws["source"])
    points = draws["focused"] + draws["broad"]
    checksum = None
    result_path = folder / result_name
    if result_path.is_file() and not result_path.is_symlink():
        try:
            result = json.loads(result_path.read_text())
        except (OSError, ValueError, TypeError):
            result = None
        if (isinstance(result, dict)
                and result.get("inputs") == fingerprint
                and result.get("survey") == survey
                and result.get("settings") == ladder
                and result.get("reference_source") == source):
            checksum = result.get("reference_sha256")
    loaded = read_reference(
        path=folder / archive,
        fingerprint=fingerprint,
        survey=survey,
        source=source,
        settings_digest=digest([ladder[name] for name in names]),
        points_digest=digest(points),
        count=len(points),
        checksum=checksum,
        names=names,
    )
    if loaded is not None:
        references, precision_digest = loaded
        return references, precision_digest, run
    previous, origin = previous_reference(
        run=run,
        label=label,
        draws=draws,
        ladder=ladder,
        fingerprint=fingerprint,
        survey=survey,
        names=names,
        archive=archive,
        result_name=result_name,
        step=step,
        source=source,
    )
    if previous is None:
        return None, None, None
    references, precision_digest = previous
    return references, precision_digest, origin


def store_reference(
    path,  # current run's self-contained reference.npz
    references,  # validated reference and finer arrays
    fingerprint,  # current full comparison digest
    survey,  # current survey identity
    draws,  # point sample and source
    ladder,  # numerical settings
    precision,  # current masked inverse covariance
    names=("reference", "finer"),  # archive vector names
    source=None,  # source digest, including stage code when relevant
):
    """Save a checked pair with enough metadata to validate a later run."""
    points = draws["focused"] + draws["broad"]
    if source is None:
        source = digest(draws["source"])
    precision_digest = sha256(np.ascontiguousarray(precision).tobytes()).hexdigest()
    np.savez_compressed(
        path,
        inputs=fingerprint,
        survey=survey,
        source=source,
        settings=digest([ladder[name] for name in names]),
        points=digest(points),
        precision_sha256=precision_digest,
        **references,
    )
    return sha256(path.read_bytes()).hexdigest()


def checked_score_distribution(
    comm,  # optional MPI communicator
    project,  # owning survey project
    case,  # active probe
    info,  # resolved configuration
    trials,  # settings to evaluate
    points,  # ordered sample rows
):
    """Deliver rank-zero distribution failures before another collective."""
    rank = 0 if comm is None else comm.Get_rank()
    problem = None
    rows = identity = precision = None
    try:
        rows, identity, precision = distribute(
            comm=comm,
            project=project,
            case=case,
            info=info,
            trials=trials,
            points=points,
            mode="scores",
        )
    except Exception as error:
        if rank:
            raise
        problem = str(error)
    if comm is not None:
        problem = comm.bcast(problem, root=0)
    if problem is not None:
        raise ValueError(problem)
    return rows, identity, precision


def check_root_phase(
    comm,  # optional MPI communicator
    problem,  # rank-zero exception text, or None
):
    """Share a root-only failure before any rank enters the next phase."""
    if comm is not None:
        problem = comm.bcast(problem, root=0)
    if problem is not None:
        raise ValueError(problem)


def distribute_with_references(
    comm,  # optional MPI communicator
    project,  # owning survey project
    case,  # active probe
    info,  # resolved physical configuration
    trials,  # all candidate and reference settings
    points,  # ordered focused and broad rows
    folder,  # current probe output folder
    label,  # probe label in the result record
    draws,  # sample and source record
    fingerprint,  # full stage input digest
    survey,  # current measured survey identity
    recompute,  # force fresh reference predictions
    names=("reference", "finer"),  # reference and finer trial names
    archive="reference.npz",  # self-contained local archive
    result_name="results.json",  # successful stage result record
    step=None,  # successful sibling step
    source=None,  # source identity beyond the measured survey
):
    """Evaluate candidate rows and provide checked reference rows on rank zero.

    Root selects a local or successful sibling archive and broadcasts that
    decision. Every rank then evaluates the same remaining trials. The fresh
    candidate survey and precision verify the saved pair; a mismatch makes
    every rank evaluate both references before scoring continues.
    """
    rank = 0 if comm is None else comm.Get_rank()
    run = folder.parents[3]
    if source is None:
        source = digest(draws["source"])
    path = folder / archive
    references = None
    precision_digest = None
    origin = None
    problem = None
    if rank == 0:
        try:
            references, precision_digest, origin = choose_reference(
                run=run,
                folder=folder,
                label=label,
                draws=draws,
                ladder=trials,
                fingerprint=fingerprint,
                survey=survey,
                recompute=recompute,
                names=names,
                archive=archive,
                result_name=result_name,
                step=step,
                source=source,
            )
        except Exception as error:
            problem = (f"{label} reference lookup failed ({type(error).__name__}); "
                       "check the run-local records")
    check_root_phase(comm=comm, problem=problem)
    if comm is not None:
        references, precision_digest, origin = comm.bcast(
            (references, precision_digest, origin), root=0,
        )
    active = dict(trials)
    if references is not None:
        for name in names:
            del active[name]
    rows, identity, precision = checked_score_distribution(
        comm=comm,
        project=project,
        case=case,
        info=info,
        trials=active,
        points=points,
    )
    need_recompute = False
    problem = None
    if rank == 0:
        try:
            if identity != survey:
                raise ValueError(f"{label} survey changed since its recorded selection")
            expected_shape = (len(points), len(precision))
            current_precision_digest = sha256(
                np.ascontiguousarray(precision).tobytes()
            ).hexdigest()
            if references is not None:
                for name in names:
                    if references[name].shape != expected_shape:
                        need_recompute = True
                if precision_digest != current_precision_digest:
                    need_recompute = True
            if references is None:
                references = {}
                for name in names:
                    references[name] = np.stack([row["vector"] for row in rows[name]])
        except Exception as error:
            problem = str(error)
    check_root_phase(comm=comm, problem=problem)
    if comm is not None:
        need_recompute = comm.bcast(need_recompute, root=0)
    if need_recompute:
        fresh_trials = {name: trials[name] for name in names}
        fresh, fresh_identity, fresh_precision = checked_score_distribution(
            comm=comm,
            project=project,
            case=case,
            info=info,
            trials=fresh_trials,
            points=points,
        )
        problem = None
        if rank == 0:
            try:
                if (fresh_identity != identity
                        or not np.array_equal(fresh_precision, precision)):
                    raise ValueError("Survey changed while recomputing references")
                references = {}
                for name in names:
                    references[name] = np.stack([row["vector"] for row in fresh[name]])
                origin = None
            except Exception as error:
                problem = str(error)
        check_root_phase(comm=comm, problem=problem)
    problem = None
    checksum = None
    if rank == 0:
        try:
            if origin != run or need_recompute:
                checksum = store_reference(
                    path=path,
                    references=references,
                    fingerprint=fingerprint,
                    survey=identity,
                    draws=draws,
                    ladder=trials,
                    precision=precision,
                    names=names,
                    source=source,
                )
                if origin is not None:
                    print(f"      Reused verified reference predictions for {label}")
            else:
                checksum = sha256(path.read_bytes()).hexdigest()
            for name in names:
                rows[name] = [{"vector": vector} for vector in references[name]]
        except Exception as error:
            problem = (f"{label} reference staging failed ({type(error).__name__}); "
                       "check the run-local records")
    check_root_phase(comm=comm, problem=problem)
    if rank:
        return None, None, None, None
    return rows, identity, precision, checksum


def run_case(
    comm,  # MPI communicator or None
    project,  # project folder
    case,  # this data vector
    label,  # stable name in the run folder
    out,  # numerical records from this run
    mode,  # stage within this run
    recompute,  # ignore the current run's stored reference predictions
):
    """Run one stage of one case at the stored points, under MPI when given.

    The stage (mode) decides what is evaluated: the projection trials,
    the timing measurements, or the candidate-versus-reference scores.
    The case's stored draws, grid choice and setting ladder are read
    from the run folder, so every stage of every rerun sees the same
    points and settings.
    """
    rank = 0 if comm is None else comm.Get_rank()
    info = configuration(project=project, case=case)
    folder = out / label
    draws = json.loads((folder / "points.json").read_text())
    points = draws["focused"] + draws["broad"]
    lcdm = baseline_for_case(case=case, out=out)
    local = None if mode == "projections" else grid_choice(out=out, label=label)
    ladder = settings(info=info, case=case, lcdm=lcdm, local=local)
    ordinary = {"ordinary": ladder["ordinary"]}
    if mode == "projections":
        rows, identity, _ = distribute(
            comm=comm,
            project=project,
            case=case,
            info=info,
            trials=ordinary,
            points=points,
            mode=mode,
        )
        if rank:
            return
        report_projection(rows=rows["ordinary"], folder=folder, identity=identity)
        return
    candidates = {k: v for k, v in ladder.items() if k not in ("reference", "finer")}
    fingerprint = digest([label, ladder, points, int(os.environ["OMP_NUM_THREADS"])])
    timings = out.parents[2] / "paired_times" / f"{label}.json"
    measurement = json.loads(timings.read_text())
    verify_thread_checks(
        path=folder / "thread_checks.json",
        trials=ladder,
        points=points,
        identity=measurement["survey"],
    )
    if measurement["inputs"] != fingerprint:
        raise ValueError(f"Repeat the paired timing for {label}. The inputs changed.")
    rows, identity, precision, reference_checksum = distribute_with_references(
        comm=comm,
        project=project,
        case=case,
        info=info,
        trials=ladder,
        points=points,
        folder=folder,
        label=label,
        draws=draws,
        fingerprint=fingerprint,
        survey=measurement["survey"],
        recompute=recompute,
    )
    if rank:
        return
    target = rows["finer"]
    scores = {}
    for name in (*candidates, "reference"):
        scores[name] = []
        for left, right in zip(rows[name], target, strict=True):
            scores[name].append(distance(
                left=left["vector"], right=right["vector"], precision=precision,
            ))
    distances = {}
    if "block_layout" in rows["ordinary"][0]:
        from .survey_block_scores import breakdown

        distances["blocks"] = breakdown(
            rows=rows,
            target="finer",
            precision=precision,
            totals=scores,
            focused_count=COUNT,
        )
    stability = scores.pop("reference")
    distances.update(scores=scores, reference_to_finer=stability)
    save(folder / "distances.json", distances)
    if max(stability) >= LIMIT:
        raise ValueError(f"{label} reference changes by Δχ² = {max(stability):.3g} "
                         "on refinement. No setting can be certified.")
    eligible = dict(scores)
    if "local_grids" in ladder and not case.lcdm:
        del eligible["ordinary"]
    base, selected, post = select(scores=eligible, times=measurement["times"])
    if case.probe == "combo_2x2pt":
        # This is a masked diagnostic of the 3x2pt choice. An independent
        # timing fluctuation must never choose controls for this subset.
        parent = label.replace("2x2pt", "3x2pt")
        shared = json.loads((out / parent / "results.json").read_text())
        selected = shared["selected"]
        post = shared["postprocessing"]
        if post == "reference":
            scores[post] = stability
        for stage in (selected, post):
            shared_trial = shared["settings"][stage]
            for key, value in ladder[stage]["native"].items():
                if key == "integration_accuracy_ss":
                    continue
                if shared_trial["native"].get(key) != value:
                    raise ValueError(f"{label} differs from {parent} in {key}")
        if max(scores[selected][:COUNT]) >= LIMIT:
            raise ValueError(f"{label} fails with the shared {parent} setting {selected}")
    result = {
        "label": label, "survey": identity, "settings": ladder, "base": base,
        "selected": selected, "postprocessing": post, "scores": scores,
        "reference_to_finer": stability, "inputs": fingerprint,
        "reference_source": digest(draws["source"]),
        "reference_sha256": reference_checksum,
    }
    save(folder / "results.json", result)
    print("      Largest Δχ² against the finer prediction")
    print("      Setting                  Focused    Broad")
    for name, values in scores.items():
        print(f"      {name:<23} {max(values[:COUNT]):8.3g} {max(values[COUNT:]):8.3g}")
    print(f"      Selected {selected} for MCMC and {post} for postprocessing.")
    for index, value in enumerate(scores[post][COUNT:], 1):
        if value >= LIMIT:
            print(f"      Warning   Broad point {index} has Δχ² = {value:.3g} after reweighting.")


def apply_results(
    project,  # project root
    cases,  # selected subset
    out,  # records
):
    """Write only the matching Evaluate and sampler copies in the active run."""
    from .survey_settings import apply_settings
    from cobaya.yaml import yaml_load_file

    run = out.parents[2]
    folder = run / "yamls"
    for label, case in cases.items():
        record = json.loads((out / label / "results.json").read_text())
        selected = record["settings"][record["selected"]]
        files = [f"EXAMPLE_EVALUATE{case.example}.yaml"]
        if case.sampler is not None:
            files.append(f"mcmc/EXAMPLE_MCMC{case.sampler}.yaml")
        if case.tatt:
            continue
        for relative in files:
            path = folder / relative
            data = yaml_load_file(str(path))
            key = f"{project.name}.{case.probe}"
            if key not in data["likelihood"]:
                continue
            for block, values in (
                (("likelihood", key), selected["native"]),
                (("theory", "camb", "extra_args"), selected["camb"]),
            ):
                apply_settings(
                    path=str(path),
                    block=block,
                    values=values,
                    selection=f"{label} focused accuracy",
                    change_log=str(run / "working_changes.tsv"),
                    write=True,
                )


def publish(
    project,  # project root
    run,  # a finished run
):
    """Publish the generated records separately from the ephemeral timings."""
    import shutil

    if not (run / "summary.txt").is_file() or not (run / "yamls").is_dir():
        raise ValueError(f"{run} is missing its summary or working inputs")
    from .nonlimber_joint import require_current_record

    require_current_record(project=project, run=run)
    tests = project / "tests"
    outputs = [(run / "tests", tests), (run / "yamls", tests / "baseline_yamls")]
    if (run / "survey_fisher").is_dir():
        outputs.append((run / "survey_fisher", tests / "fisher_reference/survey_fisher"))
    for pattern, folder in (("e5_*", "data_vector/figures"), ("fom_*", "fisher_reference")):
        for path in sorted(run.glob(pattern)):
            if path.is_dir():
                outputs.append((path, tests / folder / path.name))
    for source, target in outputs:
        for path in sorted(source.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            if path.name in ("timing.json", ".DS_Store", "reference.npz",
                             "native_post_reference.npz",
                             "table1_paired.md", "table1_paired.json") or path.suffix in (".py", ".pyc"):
                continue
            destination = target / path.relative_to(source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)


def main(
    project,  # owning survey
    cases,  # case labels in report order
):
    """Run one step of the survey accuracy command line for this project.

    The project's driver script calls this with its own cases table.
    Each step reads the records earlier steps wrote into the run folder
    and writes its own, so the steps can run in separate processes and
    a finished step is never repeated.

    Returns:
      the process exit code (0 on success).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=(
        "baseline", "check", "draw", "verify-draws", "blocks", "preflight", "projections",
        "timing", "scores", "apply", "cost", "native-post", "table", "plot", "publish",
    ))
    parser.add_argument("--probe", choices=tuple(cases))
    parser.add_argument("--group", choices=("ordinary", "w0wa"))
    parser.add_argument("--mpi", action="store_true")
    parser.add_argument("--recompute-references", action="store_true")
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    if args.step == "publish":
        if not args.run:
            parser.error("publish needs --run")
        publish(project=project, run=args.run.resolve())
        return 0
    if args.step == "baseline":
        tests = project / "tests"
        files = sorted(tests.glob("baseline_yamls/**/*.yaml"))
        paths = [str(p.relative_to(tests / "baseline_yamls")) for p in files]
        expected = {f"EXAMPLE_EVALUATE{case.example}.yaml" for case in cases.values()}
        for case in cases.values():
            if case.sampler is not None:
                expected.add(f"mcmc/EXAMPLE_MCMC{case.sampler}.yaml")
        paths = sorted(set(paths) | expected)
        inputs = SimpleNamespace(TESTS_DIR=str(tests), BASELINE_YAMLS=paths)
        problems = baseline_yamls.check_baseline_yamls(u=inputs)
        print(f"Baseline YAMLs    {len(paths)} checked, {len(paths) - len(problems)} "
              f"passed, {len(problems)} failed")
        for problem in problems:
            print(f"FAIL  {problem}")
        return int(bool(problems))
    if args.probe:
        cases = {args.probe: cases[args.probe]}
    if args.group:
        paired = args.group == "w0wa"
        cases = {k: c for k, c in cases.items() if bool(c.lcdm) == paired}
    if not cases:
        parser.error("No matching cases")
    if args.step == "check":
        validate(project=project, cases=cases)
        return 0
    comm = None
    rank = 0
    if args.mpi:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
    elif int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1")) > 1:
        parser.error("Use --mpi to distribute evaluations")
    run = Path(os.environ["COCOA_TEST_RUN"]).resolve()
    out = run / "tests/data_vector/survey_accuracy"
    if args.step == "native-post":
        from .survey_refinement import confirm_post, run_native_post

        run_native_post(
            comm=comm,
            project=project,
            cases=cases,
            out=out,
            recompute=args.recompute_references,
        )
        confirm_post(comm=comm, project=project, cases=cases, out=out)
    elif args.step == "table":
        from .survey_table import run_table

        run_table(comm=comm, project=project, cases=cases, out=out)
    elif args.step == "draw":
        validate(project=project, cases=cases, out=out, comm=comm)
    elif args.step == "verify-draws":
        verify_draws(project=project, cases=cases, run=run)
    elif args.step == "preflight":
        check_preflight(comm=comm, project=project, cases=cases, out=out)
    elif args.step in ("blocks", "timing"):
        measure_group(
            comm=comm,
            project=project,
            cases=cases,
            out=out,
            mode=args.step,
        )
    elif args.step == "cost":
        from .survey_cost import run_cost

        run_cost(comm=comm, project=project, cases=cases, out=out)
    elif args.step == "apply":
        if rank == 0:
            apply_results(project=project, cases=cases, out=out)
    elif args.step == "plot":
        from .survey_plots import plot_accuracy

        for label in cases:
            plot_accuracy(folder=out / label)
    else:
        for label, case in cases.items():
            run_case(
                comm=comm,
                project=project,
                case=case,
                label=label,
                out=out,
                mode=args.step,
                recompute=args.recompute_references,
            )
    return 0


def verify_thread_checks(
    path,  # recorded per-candidate preflight checks
    trials,  # ordered comparison
    points,  # trial points
    identity,  # mask, data and precision digest
):
    checks = json.loads(path.read_text())
    if len(checks) != len(trials):
        raise ValueError(f"{path} does not cover the current candidates")
    for check, (name, trial) in zip(checks, trials.items(), strict=True):
        if (check["setting"] != name or check["survey"] != identity
                or check["threads"] != int(os.environ["OMP_NUM_THREADS"])
                or check["inputs"] != digest([trial, *points[:2]])):
            raise ValueError(f"Repeat the cache and thread check for {name}")


def measure_group(
    comm,  # optional communicator
    project,  # project folder
    cases,  # cases sharing this MPI allocation
    out,  # current numerical output
    mode,  # blocks or timing
):
    """Deal independent probes together. Each MPI rank keeps a row across trials."""
    rank = 0 if comm is None else comm.Get_rank()
    size = 1 if comm is None else comm.Get_size()
    count = 10 if mode == "timing" else 1
    local = []
    start = perf_counter()
    for index, (label, case) in enumerate(cases.items()):
        positions = [i for i in range(count) if (index * count + i) % size == rank]
        if not positions:
            continue
        info = configuration(project=project, case=case)
        folder = out / label
        draws = json.loads((folder / "points.json").read_text())
        points = draws["focused"] + draws["broad"]
        ordinary = baseline_for_case(case=case, out=out)
        ladder = settings(info=info, case=case, lcdm=ordinary,
                          local=grid_choice(out=out, label=label))
        entries = {}
        for name, setting in ladder.items():
            if name in ("reference", "finer"):
                continue
            if mode == "blocks" and name != "ordinary":
                continue
            rows, identity, _ = evaluate(
                project=project,
                case=case,
                info=info,
                setting=setting,
                points=[points[i] for i in positions],
                warmup=points[count],
                mode=mode,
            )
            verify_thread_checks(
                path=folder / "thread_checks.json",
                trials=ladder,
                points=points,
                identity=identity,
            )
            for position, row in zip(positions, rows, strict=True):
                if mode == "blocks":
                    entries[position] = {
                        "survey": identity,
                        "active": case.active,
                        "length": row["length"],
                        "retained": row["retained"],
                        "changed": row.get("response", {}),
                    }
                else:
                    entries.setdefault(position, {})[name] = row["time"]
        key = digest([label, ladder, points, int(os.environ["OMP_NUM_THREADS"])])
        for position in positions:
            local.append((index * count + position, (key, identity, entries[position])))
    elapsed = perf_counter() - start
    print(f"MPI work for {mode} rank {rank}: {len(local)} rows in {elapsed:.3f} s")
    groups = [local] if comm is None else comm.gather(local, root=0)
    if rank:
        return
    assembled = ordered(groups=groups, count=len(cases) * count)
    for index, label in enumerate(cases):
        records = assembled[index * count:(index + 1) * count]
        key, identity, first = records[0]
        if mode == "blocks":
            save(out / label / "blocks.json", first)
            print(f"      {label}    {first['retained']} of {first['length']} rows retained")
            continue
        costs = {name: [] for name in first}
        for fingerprint, survey_id, row in records:
            if fingerprint != key or survey_id != identity or row.keys() != first.keys():
                raise ValueError(f"Different MPI inputs for {label}")
            for name, times in row.items():
                if not np.all(np.isfinite(times)) or min(times) <= 0:
                    raise ValueError(f"Invalid paired time {times} for {label} {name}")
                costs[name].append(times)
        path = out.parents[2] / "paired_times" / f"{label}.json"
        save(path, {"inputs": key, "survey": identity, "times": costs})
        print(f"      {label}    10 changing points after warm-up, paired by rank.")
