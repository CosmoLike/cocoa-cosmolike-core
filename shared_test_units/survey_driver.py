r"""Drive a survey's numerical accuracy checks from points to saved scores.

How to read this file
---------------------
Read Case, configuration and settings first: they identify one likelihood,
its active observable blocks and the ordered numerical trials. sample and
validate draw and check 25 focused Fisher points and 25 broad prior points.
evaluate and distribute compute each model vector, while distance and select
turn full-covariance prediction errors into the MCMC and postprocessing
choices. The reference helpers check whether a saved refined vector can be
reused. main exposes that sequence as command-line steps. Later entry points
prepare E5, bias, Fisher and N-model comparisons using the same case records.

In this module a point contains cosmology and nuisance parameter values;
a vector contains the predicted observables retained after scale cuts.
The precision matrix C^-1 weights a vector difference by the full survey
covariance: Delta chi^2 = delta_d^T C^-1 delta_d. A digest is a SHA-256
fingerprint of the exact saved inputs; it prevents reusing an old result
after points, settings or survey data change. MPI ranks split model rows;
gathering restores their original point order before scoring.

From Cocoa/ with its test environment active, study selection with:
  S=external_modules/code/cosmolike_core/shared_test_units
  python -B "$S/worker_process.py" -m pytest -o addopts= \
    -p no:cacheprovider -q -k select \
    "$S/tests/test_survey_pipeline.py"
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
import runpy
import sys
import importlib.util

import numpy as np
from cobaya.yaml import yaml_dump, yaml_load_file

from . import (
    baseline_yamls,
    survey_points_and_blocks,
)
from .common import (
    CAMB_ANGULAR_POST,
    nonlinear_tolerances,
    CAMB_ANGULAR_FINE,
    CAMB_ANGULAR_ULTRA,
    post_angular_boost,
    make_model,
    FOCUSED_INNER,
    FOCUSED_SHELL,
    CHI2_TOLERANCE,
)
from .projection_suites import _check_native_threads, _masked_vector_fn
from .reference_store import previous_run_folders
from .survey_reporting import load as load_survey_settings
from .emulator import (
    _inside_sigma8_window,
    _matter_emulator_emul2_example,
    _matter_emulator_support,
)
from .nonlimber_bias import quadratic_bias_center


# Compare complete predictions at fixed joint points for one survey at a time.
#
# This module is the driver behind each project's accuracy run. For every
# case (one probe combination and its Evaluate configuration) it draws 25
# focused points from the saved Fisher region and 25 broad points from the
# analysis priors, with cosmology and nuisance parameters varied together;
# evaluates each candidate numerical setting and a refined reference at
# exactly those points; and scores each candidate by the prediction
# distance Delta chi^2 = deltad^T C^-1 deltad with the survey's retained covariance. The
# selection, reporting and plotting steps then read the saved score
# records.
#
# main() exposes the steps as a command line (draw, projections, timing,
# scores, apply, table, plot, ...), each writing its records into the run
# folder so later steps and reruns reuse finished work instead of
# recomputing it.


LIMIT = CHI2_TOLERANCE
COUNT = 25
# Prefer a finer setting only for a measurable median gain in Delta chi2.
# Accept an extra cost below 10 percent or below 10 ms per evaluation.
MIN_DELTA_CHI2_GAIN = 0.1
RELATIVE_TIME_MARGIN = 0.1
ABSOLUTE_TIME_MARGIN_SECONDS = 0.01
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
CAMB_KEYS = ("AccuracyBoost", "lAccuracyBoost", "k_per_logint", "kmax")
REFERENCE_SOLVER = (
    "AccuracyBoost", "Accuracy.IntTolBoost", "Accuracy.neutrino_q_boost",
    "DoLateRadTruncation",
)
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
    refined_camb_reference: bool = False
    retained_blocks: tuple = ()  # masks of a common vector can retain different probes
    analysis_physics: tuple = ()  # physics of a separately specified analysis
    fourier_bands: bool = False  # use the Fourier scan's full reference cap

    @property
    def active(self):
        """Return the observable blocks computed by this probe.

        Returns: block names in native data-vector order.
        """
        return self.retained_blocks or BLOCKS[self.probe]

    @property
    def cluster_vector(self):
        """A masked optical subset still reads the full joint precision matrix."""
        return "N" in BLOCKS[self.probe]

    @property
    def camb_physics(self):
        """Return the requested physical model, independent of numerical accuracy."""
        physics = dict(baseline_yamls.STANDARD_CAMB)
        physics.update(self.analysis_physics)
        return physics


def digest(value):
    """Return a short identifier for these exact inputs.

    SHA-256 turns the encoded values into a 64-character string called a
    digest. Sorting the keys makes dictionary order irrelevant. The order
    of the point list matters because the prediction rows follow it.
    """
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
    for key, expected in case.camb_physics.items():
        if extra.get(key) != expected:
            raise ValueError(f"{source}: CAMB {key}={extra.get(key)!r}, expected {expected!r}")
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
    """Extract the pinned native and CAMB controls from one resolved input.

    Arguments:
      info = Cobaya model mapping with one likelihood and a CAMB theory block.

    Returns: native and CAMB dictionaries for the accuracy ladder.
    Side effects: none; the resolved input remains unchanged.
    """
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
    requested = {key: camb[key] for key in CAMB_KEYS}
    requested.update(nonlinear_tolerances(options=camb))
    return {"native": native, "camb": requested}


def reference_camb(case, finer):
    """Return the CAMB controls for this case's fine or ultra-fine prediction.

    lAccuracyBoost sets the angular hierarchy independently of the transfer
    grid. In the optional high-accuracy solver, CAMB multiplies each of the
    two tolerance factors by the global boost. Hold those products at three
    so changing the boost does not switch neutrino quadrature rules.
    """
    density = 70 if finer else 50
    camb = {
        "AccuracyBoost": 3 if finer else 2,
        "lAccuracyBoost": CAMB_ANGULAR_ULTRA if finer else CAMB_ANGULAR_FINE,
        "k_per_logint": density,
        "kmax": density,
    }
    if case.refined_camb_reference:
        boost = 5 if finer else 4
        camb["AccuracyBoost"] = boost
        camb["Accuracy.IntTolBoost"] = 3.0 / boost
        camb["Accuracy.neutrino_q_boost"] = 3.0 / boost
        camb["DoLateRadTruncation"] = False
    return camb


def _post_trials(trials):
    """Pair each MCMC trial with a new calculation at higher angular accuracy.

    Each copy keeps the same native and transfer settings. An MCMC gain
    that already raised the angular level from one to two therefore gets
    a postprocessing comparison at three. Both fit below the references.
    """
    post = {}
    for name, trial in trials.items():
        candidate = deepcopy(trial)
        camb = candidate["camb"]
        camb["lAccuracyBoost"] = post_angular_boost(mcmc_angular=camb["lAccuracyBoost"])
        post["post_" + name] = candidate
    return post


def settings(
    info,  # resolved input
    case,  # active probe blocks
    lcdm=None,  # selected controls for the matching fixed-dark-energy model
    local=None,  # control minima of the one-at-a-time focused checks
):
    """Construct cumulative trials, then two independent accuracy targets."""

    # Start from this case's pinned controls or the matching LCDM selection.
    current = controls(info)
    if lcdm is not None:
        requested = nonlinear_tolerances(options=current["camb"])
        current = deepcopy(lcdm)
        current["camb"].update(requested)
    native = current["native"]
    camb = current["camb"]

    # Only active observable blocks contribute local integration controls.
    local_keys = []
    for block in case.active:
        key = "integration_accuracy_" + block.lower()
        if key not in native:
            raise ValueError(f"Missing {key} for {case.probe}")
        local_keys.append(key)

    # Store each cumulative trial before raising the next group of controls.
    trials = {"ordinary": deepcopy(current)}
    for key, value in (local or {}).items():
        if key in native and native[key] < value:
            native[key] = type(native[key])(value)
    if native != trials["ordinary"]["native"]:
        trials["local_grids"] = deepcopy(current)

    # Non-Limber clustering trials remove early exits before raising the cap.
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

    # Raise the Boltzmann range before dense native and CAMB grids.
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

    # Test a denser CAMB calculation within the MCMC cost budget. Its
    # postprocessing counterpart is scored separately at the same points.
    camb.update(AccuracyBoost=2, lAccuracyBoost=CAMB_ANGULAR_POST,
                k_per_logint=50, kmax=50)
    trials["denser_camb"] = deepcopy(current)
    trials.update(_post_trials(trials=trials))

    # The reference increases native accuracy and all active grid controls.
    camb.update(reference_camb(case=case, finer=False))
    native.update(accuracyboost=max(3, native["accuracyboost"]),
                  internal_accuracyboost=max(2, native["internal_accuracyboost"]),
                  integration_accuracy=max(10, native["integration_accuracy"]),
                  kmax_boltzmann=40.0)
    if "lmax" in native:
        native["lmax"] = max(native["lmax"], 200000)
    if "gg" in case.active:
        if case.fourier_bands:
            from .fourier_scans import REFERENCE_CAP

            # Both references must project the same measured bands. Switching
            # a band from Limber to FKEM between them can dominate Delta chi^2 even
            # when CAMB and the radial integrals have converged. SVD uses its
            # own clustering cutoff while FKEM still covers galaxy-shear.
            native["lmax_nonlimber"] = REFERENCE_CAP
            if native["nonlimber_lowrank_gg"]:
                native["nonlimber_lowrank_lmax"] = REFERENCE_CAP
        else:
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

    # The finer target is stricter than the reference on both routes.
    native["kmax_boltzmann"] = 60.0
    if "gg" in case.active:
        if not case.fourier_bands:
            native["lmax_nonlimber"] *= 2
        native["nonlimber_accuracyboost"] *= 2
        if native["nonlimber_lowrank_gg"]:
            native["nonlimber_lowrank_rank"] = 16
    for key in GRID_KEYS:
        native[key] = max(native[key], 8)
    for key in local_keys:
        native[key] = max(4.0, native[key])
    camb.update(reference_camb(case=case, finer=True))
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
    # A point bank is reusable only when its Fisher source and physical
    # priors still match.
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
    names, center, precision, bounds = survey_points_and_blocks.read_joint(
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
    focused, broad, radii, inner = survey_points_and_blocks.joint_draws(
        folder=reference, info=info, seed=10137,
    )
    covariance = survey_points_and_blocks.read_covariance(folder=reference, names=names)
    covariance_path = reference / "bounded_covariance.txt"
    origin = {
        "reference_dir": str(reference.relative_to(run)),
        "fisher_matrix_path": str((reference / "fisher.txt").relative_to(run)),
        "proposal_matrix_path": str(covariance_path.relative_to(run)),
        "proposal_sha256": sha256(covariance_path.read_bytes()).hexdigest(),
        "metric": survey_points_and_blocks.METRIC,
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
    # Check the fiducial against the joint prior before computing derivatives.
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior

    rank = 0 if comm is None else comm.Get_rank()
    run = None if out is None else out.parents[2]
    checked = 0
    for label, case in cases.items():
        info = configuration(project=project, case=case)
        unused_model, center, unused_cuts = survey_points_and_blocks.fisher_inputs(info=info)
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
            survey_points_and_blocks.draw_broad_points(info=info, count=1)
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
                survey_points_and_blocks.verify_reference(
                    project=project,
                    case=case,
                    info=info,
                    folder=reference,
                )
            else:
                survey_points_and_blocks.fit(
                    project=project,
                    case=case,
                    info=survey_points_and_blocks.refined(info),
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
    # Replaying the draw detects prior or proposal drift even when the saved file parses.
    for label, case in cases.items():
        info = configuration(project=project, case=case)
        survey_points_and_blocks.verify_reference(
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
            raise ValueError(f"Start a new run. {path} is missing or out of date.")
        print(f"  {label}   joint Fisher points verified")


def distance(
    left,  # masked prediction
    right,  # matched target on the same rows
    precision,  # full masked inverse covariance
):
    """Measure one full-covariance prediction difference.

    Arguments:
      left = candidate vector on retained survey rows.
      right = reference vector on those same rows.
      precision = inverse covariance for exactly those rows.

    Returns: nonnegative Delta chi^2 = (left-right)^T C^-1 (left-right).
    Raises: ValueError if the distance is negative or not finite.
    """
    residual = left - right
    value = float(residual @ precision @ residual)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"Invalid prediction distance {value}")
    return value


def survey(
    ci,  # active project extension
    case,  # optical, Fourier or cluster container
):
    """Choose native vector, mask, covariance and data getters for a case.

    Arguments:
      ci = initialized compiled interface for this survey.
      case = probe whose active blocks identify cluster or optical layout.

    Returns: four getters for the same masked data-vector layout.
    """
    if case.cluster_vector:
        return (ci.compute_data_vector_cluster_masked, ci.get_mask_cluster,
                ci.get_inv_cov_masked_cluster, ci.get_dv_masked_cluster)
    space = "fourier" if case.fourier_bands else "real"
    if (case.fourier_bands
            and hasattr(ci, "compute_data_vector_3x2pt_real_sizes")
            and not hasattr(ci, "compute_data_vector_fourier_masked")):
        raise ValueError("Fourier survey data need compute_data_vector_fourier_masked "
                         "on a dual-space interface; check the project binding.")
    read = _masked_vector_fn(u=SimpleNamespace(BINNING_SPACE=space), ci=ci)
    return read, ci.get_mask, ci.get_inv_cov_masked, ci.get_dv_masked


def ordered(
    groups,  # lists of (original index, result) returned by the MPI ranks
    count,  # number of input rows
):
    """Restore original point order after MPI ranks return their rows.

    Arguments:
      groups = per-rank lists of (original index, model result) pairs.
      count = number of expected model rows.

    Returns: one result per input row in its original order.
    Raises: ValueError for a missing, repeated or out-of-range row; any of
      these would attach a score to the wrong cosmology.
    """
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
    """Apply only numerical trial settings to a copied model input.

    Arguments:
      info = resolved scientific configuration for the case.
      setting = chosen native and CAMB numerical controls.

    Returns: a new model mapping without sampler instructions.
    Side effects: none; the scientific input is not mutated.
    """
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


def _check_camb(params, like, camb, name, physics):
    """Check the live CAMB calculation after warming up the survey model.

    params is CAMB's actual parameter object. Compare it with the trial
    controls and the survey likelihood's requested redshift grid. A
    mismatched solver or transfer table invalidates the comparison.
    """
    nonlinear_tolerances(options=camb, model=params.NonLinearModel)
    accuracy = params.Accuracy
    transfer = params.Transfer
    if (accuracy.AccuracyBoost != camb["AccuracyBoost"]
            or accuracy.lAccuracyBoost != camb["lAccuracyBoost"]
            or transfer.k_per_logint != camb["k_per_logint"]
            or not transfer.kmax >= camb["kmax"]
            or not np.isclose(params.N_eff, physics["nnu"], atol=1.e-12, rtol=0.)
            or params.NonLinearModel.halofit_version != physics["halofit_version"]):
        raise ValueError(f"CAMB did not adopt the requested controls for {name}: {camb}")
    if "HMCode_logT_AGN" in physics:
        if (params.NonLinearModel.HMCode_logT_AGN != physics["HMCode_logT_AGN"]
                or params.num_nu_massive != physics["num_massive_neutrinos"]
                or params.num_nu_massless != physics["num_nu_massless"]):
            raise ValueError(f"CAMB did not reproduce the requested feedback or neutrinos for {name}")
    if "Accuracy.IntTolBoost" not in camb:
        return

    # CAMB stores the transfer redshifts in decreasing order. The global
    # boost and the likelihood can each increase the requested k range.
    expected = max(5 * accuracy.AccuracyBoost, camb["kmax"],
                   like.kmax_boltzmann * like.accuracyboost)
    count = transfer.PK_num_redshifts
    redshifts = np.asarray(transfer.PK_redshifts)[:count][::-1]
    if (accuracy.IntTolBoost != camb["Accuracy.IntTolBoost"]
            or accuracy.neutrino_q_boost != camb["Accuracy.neutrino_q_boost"]
            or params.DoLateRadTruncation != camb["DoLateRadTruncation"]
            or transfer.kmax != expected or count != 210
            or not np.array_equal(redshifts, like.z_interp_2D_camb)):
        raise ValueError(f"CAMB solver or transfer grid differs for {name}: "
                         f"expected {camb}, 210 redshifts and kmax={expected}")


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
    # One live model supplies both provider timings and the native vector for each point.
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
        _check_camb(params=transfer.Params, like=like, camb=setting["camb"], name=name,
                    physics=case.camb_physics)
        # Freeze the survey metric after warm-up; later trials must use identical rows.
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
        if mode in ("blocks", "scores", "projections"):
            probe = declarations["block_probe_overrides"].get(case.probe, case.probe)
            blocks = declarations["block_cases"].get(probe)
            if blocks is not None:
                names, active = blocks
                if case.retained_blocks:
                    active = case.retained_blocks
        if declarations.get("block_diagnostics") and mode in ("scores", "projections"):
            from .survey_points_and_blocks import block_layout, layout_getters

            if blocks is None:
                raise ValueError(f"Missing block layout for {probe}")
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
        # Reuse the live likelihood, checking its mask and metric after each evaluation.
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
                        """Read the masked prediction with the current baryon coefficients.

                        Returns: one native data vector on the survey mask.
                        """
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
                    from .survey_points_and_blocks import check_blocks

                    if blocks is not None:
                        row["response"] = check_blocks(
                            like=like,
                            ci=ci,
                            read_vector=read,
                            block_names=names,
                            expected_active=active,
                        )
                    row["retained"] = int(mask.sum())
                    row["length"] = int(mask.size)
                if mode == "projections":
                    from .survey_points_and_blocks import variants
                    from .survey_points_and_blocks import grid_scores

                    orders = {}
                    vectors = variants(
                        like=like,
                        ci=ci,
                        read_vector=read,
                        active=case.active,
                        gg_cap_source=declarations["projection_gg_cap"],
                        shear_orders=orders,
                        extend_shear_quadrature=case.extend_shear_quadrature,
                    )
                    if layout is not None:
                        from .survey_points_and_blocks import projection_responses

                        row["responses"] = projection_responses(
                            vectors=vectors,
                            layout=layout,
                            mask=mask,
                            compare_svd=0 == int(getattr(like, "include_HOD_GX", 0)),
                        )
                    row["grid_scores"] = grid_scores(vectors=vectors, precision=precision)
                    if orders:
                        shear = row["grid_scores"]["integration_accuracy_ss"]
                        shear["nodes"] = {
                            level: orders[value] for level, value in shear["values"].items()
                        }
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
    """Score matched projection engines with the survey precision.

    FKEM is paired with SVD and non-Limber with Limber at the same model
    point. An unmatched or omitted pair would mix projection changes with
    unrelated numerical differences.

    Arguments:
      vectors = named native predictions for ordinary and matched trials.
      precision = inverse covariance for their common masked rows.

    Returns: Delta chi^2 by named engine trial.
    """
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
    scores,  # MCMC candidates and matching post_ trials, focused rows first
    times,  # paired native and CAMB costs for MCMC candidates only
):
    """Apply the focused requirement before considering broad-prior performance."""

    # The focused bank sets the pass condition for the ordinary MCMC base.
    passing = []
    for name, values in scores.items():
        if len(values) != 2 * COUNT or not np.all(np.isfinite(values)):
            raise ValueError(f"Missing or invalid scores for {name}")
        if not name.startswith("post_") and max(values[:COUNT]) < LIMIT:
            passing.append(name)
    if not passing:
        raise ValueError("No setting passes all 25 focused points")
    base = passing[0]
    selected = base

    # A later passing trial earns selection only under the base-time budget.
    base_time = np.mean(times[base], axis=0)
    for name in passing[1:]:
        gain = []
        for group in (slice(None, COUNT), slice(COUNT, None)):
            gain.append(np.median(scores[base][group]) - np.median(scores[name][group]))
        extra = np.mean(times[name], axis=0) - base_time
        if (max(gain) >= MIN_DELTA_CHI2_GAIN
                and np.all((extra < RELATIVE_TIME_MARGIN * base_time)
                           | (extra < ABSOLUTE_TIME_MARGIN_SECONDS))):
            selected = name

    # Test every postprocessing copy from the selected MCMC rung upwards.
    # A copy can pass even when the lower angular level failed. Each must
    # pass all focused points before its broad-prior scores can count.
    candidates = [name for name in scores if not name.startswith("post_")]
    eligible = []
    for name in candidates[candidates.index(selected):]:
        post = "post_" + name
        if max(scores[post][:COUNT]) < LIMIT:
            eligible.append(post)
    if not eligible:
        raise ValueError("No postprocessing setting passes all 25 focused points")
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
    evaluator=None,  # optional local evaluator for a focused check
):
    """Return ordered vectors on rank zero for the assigned point-trial jobs."""

    # Each point-trial job has one owner so MPI work is deterministic.
    if evaluator is None:
        evaluator = evaluate
    rank = 0 if comm is None else comm.Get_rank()
    size = 1 if comm is None else comm.Get_size()
    n = len(points)
    weights = {
        "finer": 14,
        "native_finer": 14,
        "reference": 7,
        "native_reference": 7,
        "denser_camb": 3,
        "post_denser_camb": 4,
    }
    owners = plan_rows(
        counts=[n] * len(trials),
        size=size,
        weights=[weights.get(key, 1) for key in trials],
    )

    # Keep rows in job order with one survey identity for every local result.
    local = []
    start = perf_counter()
    identity = None
    precision = None
    count = 0
    local_error = None
    try:
        for job, (name, setting) in enumerate(trials.items()):
            parts = owners[job]
            indices = [i for i, owner in enumerate(parts) if rank == owner]
            if not indices:
                continue
            rows, check, precision = evaluator(
                project=project,
                case=case,
                info=info,
                setting=setting,
                points=[points[i] for i in indices],
                warmup=points[-1],
                mode=mode,
            )
            if identity is not None and identity != check:
                raise ValueError(
                    "The covariance, mask or data changed across settings"
                )
            identity = check
            for i, row in zip(indices, rows, strict=True):
                local.append((job * n + i, row))
            count += len(indices)
    except Exception as error:
        if comm is None:
            raise
        local_error = f"rank {rank}: {type(error).__name__}: {error}"

    # Gather timings and rows only after every local trial has completed.
    work = perf_counter() - start
    group = (local, identity, count, work, local_error)
    groups = [group] if comm is None else comm.gather(group, root=0)
    if comm is not None:
        problem = None
        if 0 == rank:
            for group in groups:
                if group[4] is not None:
                    problem = group[4]
                    break
        problem = comm.bcast(problem, root=0)
        if problem is not None:
            raise ValueError(f"Survey score distribution failed: {problem}")
    # Root validates the assembled rows before workers enter another case.
    problem = None
    output = None
    survey_identity = None
    if 0 == rank:
        try:
            identities = {g[1] for g in groups if g[1] is not None}
            if len(identities) != 1:
                raise ValueError("MPI ranks used different covariance, mask or data")
            for index, (_, _, num, secs, _) in enumerate(groups):
                print(f"MPI work for {mode} rank {index}: {num} rows in {secs:.3f} s")
            merged = ordered(groups=[g[0] for g in groups], count=len(trials) * n)
            output = {}
            for job, name in enumerate(trials):
                output[name] = merged[job * n:(job + 1) * n]
            survey_identity = identities.pop()
        except Exception as error:
            problem = f"{type(error).__name__}: {error}"
    check_root_phase(comm=comm, problem=problem)
    if rank:
        return None, None, None
    return output, survey_identity, precision


def grid_choice(
    out,  # numerical output folder
    label,  # probe combination
):
    """Read the containing probe's certified grid controls.

    The 2x2pt combination uses its containing 3x2pt scan so shared blocks
    receive one consistent integration floor.

    Arguments:
      out = run folder containing grid-selection records.
      label = current probe label.

    Returns: selected control values.
    Raises: ValueError if any control remains unresolved.
    """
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
    """Read the fixed-dark-energy numerical floor for a w0wa case.

    Arguments:
      case = probe with an optional matching LCDM result label.
      out = folder containing that result's selected settings.

    Returns: the LCDM selected setting, or None if this case has no
      matching LCDM run.
    """
    if not case.lcdm:
        return None
    return _read_selection(path=out / case.lcdm / "results.json", label=case.lcdm)


def check_preflight(
    comm,  # optional MPI communicator
    project,  # project root
    cases,  # configurations
    out,  # record root
):
    """Run the repeat/change/revisit test with a full CAMB team."""
    rank = 0 if comm is None else comm.Get_rank()
    size = 1 if comm is None else comm.Get_size()

    # Preflight each active probe under its own case and thread controls.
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
            weights.append({"finer": 14, "reference": 7, "denser_camb": 3,
                            "post_denser_camb": 4}.get(name, 1))

    # Assign checks across ranks before any model is initialized.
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

    # Root collects the independent cache and thread checks.
    groups = [local] if comm is None else comm.gather(local, root=0)
    if not rank:
        checks = ordered(groups=groups, count=len(jobs))
        for label in cases:
            results = [item for item in checks if item["label"] == label]
            save(out / label / "thread_checks.json", results)
        print(f"  Cache and thread consistency    {len(jobs)} checked, "
              f"{len(jobs)} passed, 0 failed")


def _projection_record(
    rows,  # measurements in the original point order
    folder,  # probe folder for error messages
    identity,  # survey data and covariance fingerprint
):
    """Group distances by setting after checking that block labels agree."""
    # Each input row is one point. The output follows one setting across
    # all points, keeping the focused and broad samples in their input order.
    values = {}
    for key in rows[0]["distances"]:
        series = []
        for item in rows:
            series.append(item["distances"][key])
        values[key] = series
    report = {"survey": identity, "scores": values}

    # Block diagnostics are meaningful only when every point has the same
    # layout and tests the same set of numerical controls.
    if "block_layout" in rows[0]:
        layout = rows[0]["block_layout"]
        for row in rows:
            if row["block_layout"] != layout:
                raise ValueError(f"{folder.name}: projection rows have different layouts")
            if row["responses"].keys() != rows[0]["responses"].keys():
                raise ValueError(f"{folder.name}: projection rows tested different controls")
        report["block_layout"] = layout
        responses = []
        for row in rows:
            responses.append(row["responses"])
        report["changed_rows"] = responses
        report["group_sizes"] = {"focused": COUNT, "broad": COUNT}
        print(f"      Block isolation    {len(layout)} blocks × {len(rows)} points")
    return report


def _check_projection_grid(
    grid,  # pairs and convergence scores from choose_grids
    count,  # total number of focused and broad points
    label,  # probe name for error messages
):
    """Show stronger reference checks and stop on any unresolved control."""
    # A failed x4/x8 convergence check can require the x16/x32 pair.
    # Show both distances so the stricter reference choice is visible.
    for key, pair in grid["reference_pairs"].items():
        if ["x16", "x32"] == pair:
            earlier = max(grid["scores"][key]["x4_to_x8"])
            current = max(grid["scores"][key]["x16_to_x32"])
            print(f"  {key}   max Δχ²   ×4 vs ×8 {earlier:.6g}   "
                  f"×16 vs ×32 {current:.6g} over all {count} points")

    # Do not pass an uncertified grid to later accuracy stages.
    for key, problem in grid["unresolved"].items():
        print(f"  FAIL  {key}   {problem['reason']} at rows {problem['points']}")
    if grid["unresolved"]:
        raise ValueError(f"{label} cannot certify the listed projection settings")


def _print_projection_maxima(values):
    """Show focused and broad maxima separately for every comparison."""
    # Keys contain metadata after ';'. The prefix names the comparison
    # printed for the first COUNT focused and remaining broad points.
    print("      Largest Δχ² vs ordinary settings          Focused    Broad")
    for key, series in values.items():
        label = key.split(";", 1)[0]
        if label.endswith(":Limber"):
            label += " vs non-Limber"
        elif label.endswith(":SVD"):
            label += " vs FKEM"
        # The slice before COUNT excludes that index. The next slice starts
        # there, so a broad outlier cannot enter the focused maximum.
        focused_max = max(series[:COUNT])
        broad_max = max(series[COUNT:])
        print(f"      {label:<40} {focused_max:8.2g} {broad_max:8.2g}")


def report_projection(
    rows,  # individual measurements at 25 focused and 25 broad points
    folder,  # this probe's output
    identity,  # digest of the actual retained survey
):
    """Select projection grids and save per-setting scores for one probe.

    The rows are ordered as COUNT focused points followed by COUNT broad
    points. choose_grids tests the same refinement pair at every point;
    an unresolved setting must stop before later accuracy stages use it.

    Arguments:
      rows     = per-point dictionaries with grid_scores and distances;
                 optional block_layout and responses describe isolated blocks.
      folder   = output directory for this probe.
      identity = digest of the retained survey inputs, mask and covariance.

    Raises:
      ValueError if block layouts or control lists differ between points,
      or if a projection setting cannot be certified.

    Side effects:
      Writes grid_selection.json and projection_checks.json to folder and
      prints convergence and focused/broad distance summaries.
    """
    # This import is deferred because the grid module also uses this driver.
    from .survey_points_and_blocks import choose_grids

    # Choose one common refinement grid from every point's convergence scores.
    grid_scores = []
    for row in rows:
        grid_scores.append(row["grid_scores"])
    grid = choose_grids(rows=grid_scores)
    if "nodes" in grid_scores[0].get("integration_accuracy_ss", {}):
        grid["shear_nodes"] = [item["integration_accuracy_ss"]["nodes"]
                               for item in grid_scores]
    save(path=folder / "grid_selection.json", value=grid)

    # Save diagnostics even for an unstable reference. The exception must
    # block selection, but the failing scores are needed to explain it.
    report = _projection_record(rows=rows, folder=folder, identity=identity)
    save(path=folder / "projection_checks.json", value=report)
    _check_projection_grid(grid=grid, count=len(rows), label=folder.name)
    _print_projection_maxima(values=report["scores"])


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

    The checksum in the completed result identifies the exact bytes of
    the saved file. Return None when they differ or a required array is
    missing so the run computes both predictions again.
    """

    # Only a regular local archive can supply reusable predictions.
    if path.is_symlink() or not path.is_file():
        return None
    if not isinstance(checksum, str):
        return None

    # Verify archive checksums, identities and vector shapes before reuse.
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

    # A point bank is the ordered list of cosmologies and nuisance values.
    # Two banks can share a source and still have different rows.
    points = draws["focused"] + draws["broad"]
    settings_digest = digest([ladder[name] for name in names])
    points_digest = digest(points)

    # Search only successful sibling runs for a matching checked pair.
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

    # An explicit recompute request bypasses every saved reference.
    if recompute:
        return None, None, None
    if source is None:
        source = digest(draws["source"])
    points = draws["focused"] + draws["broad"]
    checksum = None

    # A local archive is reused only with a successful result record.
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

    # A verified sibling archive is the final reuse option.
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
    # Fingerprint the metric and every point so a later score cannot mix survey runs.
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
    """Tell every process if rank zero failed while gathering the scores."""
    # A collective is an MPI operation that all ranks must enter. Without
    # this error report the others could wait for rank zero indefinitely.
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
        problem = str(error)
    if comm is not None:
        problem = comm.bcast(problem if 0 == rank else None, root=0)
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


@dataclass(frozen=True)
class ReferenceFiles:
    """Names shared by the writer and reader of one reference pair.

    Like a C struct, this groups related fields. frozen=True prevents a
    stage from accidentally assigning a different filename partway through.
    """

    names: tuple[str, str]  # settings in increasing order of accuracy
    archive: str  # file containing both prediction arrays
    result: str  # record of the completed comparison
    step: str | None  # None uses the probe's accuracy step


STANDARD_REFERENCES = ReferenceFiles(
    names=("reference", "finer"),
    archive="reference.npz",
    result="results.json",
    step=None,
)
NATIVE_REFERENCES = ReferenceFiles(
    names=("native_reference", "native_finer"),
    archive="native_post_reference.npz",
    result="native_postprocessing.json",
    step="w0wa_native_post",
)


@dataclass(frozen=True)
class SurveyComparison:
    """Inputs shared by every rank when scoring one survey probe.

    The folder ends in the probe label, e.g. survey_accuracy/shear.
    The three fingerprints answer different questions. Did the numerical
    trials change? Did the observed data or weights change? Did the source
    of the points or the native postprocessing procedure change?
    """

    folder: Path
    trials: dict  # controls for each candidate and both reference settings
    draws: dict  # focused and broad rows in their original order
    fingerprint: str  # identity of this numerical comparison
    survey: str  # identity of the measured data, mask and covariance
    source: str  # identity of the point source and any extra stage inputs
    files: ReferenceFiles


def _load_reference_pair(
    comm,  # MPI communicator, or None on one process
    comparison,  # inputs for this probe
    recompute,  # force new predictions even if a saved pair matches
):
    """Let rank zero search the current run and its successful siblings.

    Returns the two arrays, the saved precision fingerprint and the run
    that supplied them. Three None values mean both arrays must be computed.
    """
    folder = comparison.folder
    files = comparison.files
    pair = None
    problem = None
    if comm is None or 0 == comm.Get_rank():
        try:
            pair = choose_reference(
                run=folder.parents[3],
                folder=folder,
                label=folder.name,
                draws=comparison.draws,
                ladder=comparison.trials,
                fingerprint=comparison.fingerprint,
                survey=comparison.survey,
                recompute=recompute,
                names=files.names,
                archive=files.archive,
                result_name=files.result,
                step=files.step,
                source=comparison.source,
            )
        except Exception as error:
            problem = (f"{folder.name} reference lookup failed ({type(error).__name__}); "
                       "check the run-local records")

    # Send a read error first. Otherwise workers could wait forever for a
    # pair the lead rank could not read.
    check_root_phase(comm=comm, problem=problem)
    if comm is not None:
        pair = comm.bcast(pair, root=0)
    return pair


def _reference_vectors(
    rows,  # ordered predictions, grouped by numerical setting
    names,  # the two reference settings
):
    """Stack one vector per point into two matrices of shape (points, data bins)."""
    vectors = {}
    for name in names:
        vectors[name] = np.stack([row["vector"] for row in rows[name]])
    return vectors


def _pair_matches_data(
    references,  # previously saved prediction matrices
    count,  # number of points in the two samples together
    precision,  # live masked inverse covariance
    saved_digest,  # SHA-256 of the saved inverse covariance
):
    """A saved pair must cover the same rows and use exactly the same weights."""
    expected = (count, len(precision))
    for vectors in references.values():
        if vectors.shape != expected:
            return False

    # Compare the numbers in row order, independent of how NumPy stores the
    # matrix in memory. Equal dimensions alone would miss changed weights.
    current = np.ascontiguousarray(precision).tobytes()
    return saved_digest == sha256(current).hexdigest()


def _stage_reference_pair(
    comparison,  # probe inputs and destination
    references,  # verified reference and finer matrices
    precision,  # inverse covariance used by the candidates
    origin,  # run that supplied this pair, or None for newly computed rows
):
    """Give this run its own copy and return the SHA-256 of the saved file."""
    folder = comparison.folder
    path = folder / comparison.files.archive
    if origin == folder.parents[3]:
        return sha256(path.read_bytes()).hexdigest()

    # A later restart must still work after the earlier run is removed.
    checksum = store_reference(
        path=path,
        references=references,
        fingerprint=comparison.fingerprint,
        survey=comparison.survey,
        draws=comparison.draws,
        ladder=comparison.trials,
        precision=precision,
        names=comparison.files.names,
        source=comparison.source,
    )
    if origin is not None:
        print(f"      Reused verified reference predictions for {folder.name}")
    return checksum


def distribute_with_references(
    comm,  # MPI communicator or None
    project,  # survey project directory
    case,  # probe configuration
    info,  # resolved likelihood and theory inputs
    comparison,  # SurveyComparison for the current probe
    recompute,  # ignore saved predictions
):
    """Score candidates against two predictions at stricter settings.

    Rank zero returns the ordered rows, survey identity, inverse covariance
    and saved file checksum. The other ranks participate in the same MPI
    calls and return four None values.

    Raises:
      ValueError on all ranks if the survey changes or rank zero cannot
      read, validate or save the reference pair.
    """
    rank = 0 if comm is None else comm.Get_rank()
    names = comparison.files.names
    points = comparison.draws["focused"] + comparison.draws["broad"]
    references, saved_digest, origin = _load_reference_pair(
        comm=comm, comparison=comparison, recompute=recompute,
    )

    # The copy lets us omit the saved trials from today's work while keeping
    # their controls available if the new covariance rules out reuse.
    active = dict(comparison.trials)
    if references is not None:
        for name in names:
            del active[name]
    rows, identity, precision = checked_score_distribution(
        comm=comm, project=project, case=case, info=info, trials=active, points=points,
    )

    # Only rank zero has the assembled rows. Share its decision before
    # any process starts a second evaluation.
    retry = False
    problem = None
    if 0 == rank:
        try:
            if identity != comparison.survey:
                raise ValueError(f"{comparison.folder.name} survey changed since its recorded selection")
            if references is None:
                references = _reference_vectors(rows=rows, names=names)
            else:
                retry = not _pair_matches_data(
                    references=references, count=len(points),
                    precision=precision, saved_digest=saved_digest,
                )
        except Exception as error:
            problem = str(error)
    check_root_phase(comm=comm, problem=problem)
    if comm is not None:
        retry = comm.bcast(retry, root=0)

    # An out-of-date pair costs two trials. All other predictions remain
    # valid.
    if retry:
        targets = {name: comparison.trials[name] for name in names}
        fresh, fresh_identity, fresh_precision = checked_score_distribution(
            comm=comm, project=project, case=case, info=info, trials=targets, points=points,
        )
        if 0 == rank:
            try:
                if (fresh_identity != identity
                        or not np.array_equal(fresh_precision, precision)):
                    raise ValueError("Survey changed while recomputing references")
                references = _reference_vectors(rows=fresh, names=names)
                origin = None
            except Exception as error:
                problem = str(error)
        check_root_phase(comm=comm, problem=problem)

    # Feed scoring the same row layout whether the vectors came from disk
    # or from the evaluations above. Workers wait for the write to succeed.
    checksum = None
    if 0 == rank:
        try:
            checksum = _stage_reference_pair(
                comparison=comparison, references=references,
                precision=precision, origin=origin,
            )
            for name in names:
                rows[name] = [{"vector": vector} for vector in references[name]]
        except Exception as error:
            problem = (f"{comparison.folder.name} reference staging failed "
                       f"({type(error).__name__}); check the run-local records")
    check_root_phase(comm=comm, problem=problem)
    if rank:
        return None, None, None, None
    return rows, identity, precision, checksum


def _subset_choices(label, ladder, scores, parent):
    """Test both 3x2pt choices on their 2x2pt subset, without reselecting.

    The subset has no shear-shear rows. All other controls must match
    the parent. Keep the first focused pass for the cost comparison.
    """
    selected = parent["selected"]
    post = parent["postprocessing"]
    if (selected.startswith("post_") or not post.startswith("post_")
            or selected not in scores or post not in scores):
        raise ValueError(f"{label} cannot reproduce the shared 3×2pt choices")
    for stage in (selected, post):
        shared = parent["settings"][stage]
        if shared["camb"] != ladder[stage]["camb"]:
            raise ValueError(f"{label} differs from 3×2pt in {stage} CAMB controls")
        for key, value in ladder[stage]["native"].items():
            if key != "integration_accuracy_ss" and shared["native"].get(key) != value:
                raise ValueError(f"{label} differs from 3×2pt in {key}")
        if max(scores[stage][:COUNT]) >= LIMIT:
            raise ValueError(f"{label} fails with the shared 3×2pt setting {stage}")
    for name, values in scores.items():
        if not name.startswith("post_") and max(values[:COUNT]) < LIMIT:
            return name, selected, post
    raise ValueError(f"{label} has no passing MCMC baseline")


def _check_reference_stability(
    label,  # probe name in the run directory
    stability,  # full-covariance Delta chi^2 for each reference pair
):
    """Require agreement at every focused and broad point before selection.

    Arguments: label names the case. The first COUNT scores are focused.
    Returns: None on success.
    Raises: ValueError with the failing indices in distances.json.
    """
    failed = []
    for index, score in enumerate(stability):
        if not np.isfinite(score) or 0 > score:
            raise ValueError(
                f"{label} reference row {index} has invalid Δχ²={score}. "
                "Check the predictions and the masked covariance."
            )
        if score >= LIMIT:
            failed.append(index)
    if failed:
        peak = int(np.argmax(stability))
        group = "focused" if peak < COUNT else "broad"
        raise ValueError(
            f"{label} reference changes by Δχ² = {stability[peak]:.6g} "
            f"on refinement at {group} row {peak}. "
            f"Rows failing Δχ² < {LIMIT:g} (zero-based): {failed}. "
            "No setting can be certified. See distances.json."
        )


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
        problem = None
        if 0 == rank:
            try:
                report_projection(
                    rows=rows["ordinary"], folder=folder, identity=identity,
                )
            except Exception as error:
                problem = f"{label} projection report failed: {error}"
        check_root_phase(comm=comm, problem=problem)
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
    comparison = SurveyComparison(
        folder=folder, trials=ladder, draws=draws, fingerprint=fingerprint,
        survey=measurement["survey"], source=digest(draws["source"]),
        files=STANDARD_REFERENCES,
    )
    rows, identity, precision, reference_checksum = distribute_with_references(
        comm=comm, project=project, case=case, info=info,
        comparison=comparison, recompute=recompute,
    )
    problem = None
    if 0 == rank:
        try:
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
                from .survey_points_and_blocks import breakdown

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
            _check_reference_stability(label=label, stability=stability)
            eligible = dict(scores)
            if "local_grids" in ladder and not case.lcdm:
                del eligible["ordinary"]
                del eligible["post_ordinary"]
            if case.probe == "combo_2x2pt":
                # This is a masked diagnostic of the 3x2pt choice. An independent
                # timing fluctuation must never choose controls for this subset.
                parent = label.replace("2x2pt", "3x2pt")
                shared = json.loads((out / parent / "results.json").read_text())
                base, selected, post = _subset_choices(
                    label=label, ladder=ladder, scores=eligible, parent=shared,
                )
            else:
                base, selected, post = select(scores=eligible, times=measurement["times"])
            result = {
                "label": label, "survey": identity, "settings": ladder, "base": base,
                "selected": selected, "postprocessing": post, "scores": scores,
                "reference_to_finer": stability, "inputs": fingerprint,
                "threads": int(os.environ["OMP_NUM_THREADS"]),
                "reference_source": comparison.source,
                "reference_sha256": reference_checksum,
            }
            save(folder / "results.json", result)
            print("      Largest Δχ² against the finer prediction")
            print("      Setting                    lAccuracyBoost    Focused    Broad")
            for name, values in scores.items():
                level = ladder[name]["camb"]["lAccuracyBoost"]
                print(f"      {name:<27} {level:>13g} {max(values[:COUNT]):10.3g} "
                      f"{max(values[COUNT:]):8.3g}")
            print(f"      Reference lAccuracyBoost {CAMB_ANGULAR_FINE:g} to "
                  f"{CAMB_ANGULAR_ULTRA:g}    largest Δχ² {max(stability):.4g}")
            print(f"      Selected {selected} for MCMC and {post} for postprocessing.")
            for index, value in enumerate(scores[post][COUNT:], 1):
                if value >= LIMIT:
                    print(f"      Warning   Broad point {index} has Δχ² = {value:.3g} after reweighting.")
        except Exception as error:
            problem = f"{label} score report failed: {error}"
    check_root_phase(comm=comm, problem=problem)


def apply_results(
    project,  # project root
    cases,  # selected subset
    out,  # records
):
    """Write only the matching Evaluate and sampler copies in the active run."""
    # Only the selected controls enter copied examples; physical YAML fields stay pinned.
    from .survey_reporting import apply_settings
    from cobaya.yaml import yaml_load_file

    run = out.parents[2]
    folder = run / "yamls"
    for label, case in cases.items():
        selected = _read_selection(path=out / label / "results.json", label=label)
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
    # A completed run publishes reproducible records but excludes transient timings.
    import shutil

    if not (run / "summary.txt").is_file() or not (run / "yamls").is_dir():
        raise ValueError(f"{run} is missing its summary or working inputs")
    from .nonlimber_checks import require_current_record
    from .publication_guard import changed_paths
    from . import reference_store

    require_current_record(project=project, run=run)
    tests = project / "tests"
    outputs = [(run / "tests", tests), (run / "yamls", tests / "baseline_yamls")]
    if (run / "survey_fisher").is_dir():
        outputs.append((run / "survey_fisher", tests / "fisher_reference/survey_fisher"))
    for pattern, folder in (("e5_*", "data_vector/figures"), ("fom_*", "fisher_reference")):
        for path in sorted(run.glob(pattern)):
            if path.is_dir():
                outputs.append((path, tests / folder / path.name))
    changed = changed_paths(
        project=project,
        run=run,
        extra_outputs=outputs[2:],
    )
    store = Path(reference_store.STORE_SUBFOLDER)
    reference_store.publish_store(
        run_store=run / "tests" / store,
        committed=tests / store,
    )
    for source, target in outputs:
        for path in sorted(source.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            if path.name in ("timing.json", ".DS_Store", "reference.npz",
                             "native_post_reference.npz",
                             "table1_paired.md", "table1_paired.json") or path.suffix in (".py", ".pyc"):
                continue
            destination = target / path.relative_to(source)
            if source == run / "tests" and store in path.relative_to(source).parents:
                continue
            if str(destination.relative_to(project)) not in changed:
                continue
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
    # Publish uses an existing run; the other steps resolve one active run below.
    parser = argparse.ArgumentParser(
        description="Check one survey's joint points, predictions and numerical choices.",
    )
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
    # Baseline validation precedes any point or model work in this run.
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
        physics = {}
        for case in cases.values():
            if case.analysis_physics:
                physics[f"EXAMPLE_EVALUATE{case.example}.yaml"] = case.analysis_physics
        problems = baseline_yamls.check_baseline_yamls(u=inputs, case_physics=physics)
        print(f"Baseline YAMLs    {len(paths)} checked, {len(paths) - len(problems)} "
              f"passed, {len(problems)} failed")
        for profile in sorted(set(physics.values())):
            options = dict(profile)
            print(f"Additional CAMB model: {options['halofit_version']}, "
                  f"N_eff = {options['nnu']}, "
                  f"{options['num_massive_neutrinos']} massive neutrinos")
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
        from .survey_points_and_blocks import confirm_post, run_native_post

        run_native_post(
            comm=comm,
            project=project,
            cases=cases,
            out=out,
            recompute=args.recompute_references,
        )
        confirm_post(comm=comm, project=project, cases=cases, out=out)
    elif args.step == "table":
        from .survey_reporting import run_table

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
        from .survey_reporting import run_cost

        run_cost(comm=comm, project=project, cases=cases, out=out)
    elif args.step == "apply":
        if rank == 0:
            apply_results(project=project, cases=cases, out=out)
    elif args.step == "plot":
        from .figures import plot_accuracy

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
    """Require a cache-and-thread preflight for every current trial.

    The receipt binds trial order, the first points, survey identity and
    OpenMP thread count. An out-of-date receipt cannot certify this score
    run.

    Arguments:
      path = JSON receipt written by the preflight.
      trials = ordered candidate settings to score.
      points = current joint parameter points.
      identity = fingerprint of the current mask, data and precision.

    Raises: ValueError if the receipt is incomplete or from other inputs.
    """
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

    # Keep all settings of one probe point on a single rank.
    rank = 0 if comm is None else comm.Get_rank()
    size = 1 if comm is None else comm.Get_size()
    count = 10 if mode == "timing" else 1
    local = []
    start = perf_counter()
    for index, (label, case) in enumerate(cases.items()):
        positions = [i for i in range(count) if (index * count + i) % size == rank]
        if not positions:
            continue

        # Resolve this probe's settings and fixed points before measuring.
        info = configuration(project=project, case=case)
        folder = out / label
        draws = json.loads((folder / "points.json").read_text())
        points = draws["focused"] + draws["broad"]
        ordinary = baseline_for_case(case=case, out=out)
        ladder = settings(info=info, case=case, lcdm=ordinary,
                          local=grid_choice(out=out, label=label))

        # Block mode records changed rows; timing mode records paired seconds.
        entries = {}
        for name, setting in ladder.items():
            if name in ("reference", "finer") or name.startswith("post_"):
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

    # Gather rows after local model evaluations have finished.
    elapsed = perf_counter() - start
    print(f"MPI work for {mode} rank {rank}: {len(local)} rows in {elapsed:.3f} s")
    groups = [local] if comm is None else comm.gather(local, root=0)
    if rank:
        return

    # Root restores probe and point order before saving results.
    assembled = ordered(groups=groups, count=len(cases) * count)
    for index, label in enumerate(cases):
        records = assembled[index * count:(index + 1) * count]
        key, identity, first = records[0]
        if mode == "blocks":
            save(out / label / "blocks.json", first)
            print(f"      {label}    {first['retained']} of {first['length']} rows retained")
            continue

        # Reject inconsistent rank inputs and nonpositive paired times.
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


# Prepare run-local emulator and Fisher inputs at selected survey settings.
#
# Only numerical controls in the run's copied YAMLs change. Saved benchmark
# points, physical parameters, masks, data and prior cuts retain their bytes.
# Projects without a saved joint E5 table draw one from their live example;
# CAMB checks its sigma8 window before the table is handed to the comparison.


# A benchmark name selects exactly the likelihood measured by its survey
# accuracy case. The example entries are the live joint probes without a
# saved joint E5 point bank.
E5_SEED = 40137
E5_MAX_BATCHES = 20
SIGMA8_WINDOW = (0.6, 1.0)


def cases(project):
    """Read the project's declared live examples without running its CLI.

    Arguments: project = the survey project folder.
    Returns: mapping from survey labels to Case declarations.
    Side effects: imports the local accuracy_run module.
    """
    return runpy.run_path(str(project / "tests/data_vector/accuracy_run.py"))["CASES"]


def selection(run, label):
    """Read one measured MCMC selection from the current run.

    Arguments: run = isolated run folder; label = survey accuracy case.
    Returns: selected native and CAMB controls.
    Raises: ValueError for an incomplete or mismatched result.
    Side effects: none.
    """
    path = run / "tests/data_vector/survey_accuracy" / label / "results.json"
    return _read_selection(path=path, label=label)


def _read_selection(path, label):
    """Read one MCMC choice, excluding postprocessing and reference settings."""
    result = json.loads(path.read_text())
    selected = result["selected"]
    if (result["label"] != label or selected not in result["settings"]
            or selected in ("reference", "finer", "combined") or selected.startswith("post_")):
        raise ValueError(f"{path} has no matching MCMC selection for {label}")

    # Only a measured candidate may supply a new baseline or working YAML.
    chosen = result["settings"][selected]
    optional = nonlinear_tolerances(options=chosen.get("camb", {}))
    if (set(chosen) != {"native", "camb"}
            or set(chosen["camb"]) != set(CAMB_KEYS).union(optional)
            or type(chosen["camb"]["lAccuracyBoost"]) not in (int, float)
            or chosen["camb"]["lAccuracyBoost"] not in (1., CAMB_ANGULAR_POST)):
        raise ValueError(f"{path} has invalid MCMC controls for {selected}. Repeat scoring.")

    # Compare against the original measured candidates. The thread count
    # belongs to scoring, even when the later YAML writer runs serially.
    scores = np.asarray(result.get("scores", {}).get(selected, []), dtype=float)
    if (scores.shape != (2 * COUNT,) or not np.isfinite(scores).all()
            or np.any(scores < 0.) or max(scores[:COUNT]) >= LIMIT):
        raise ValueError(f"{path} has no passing MCMC scores for {selected}. Repeat scoring.")
    points = json.loads((path.parent / "points.json").read_text())
    run = path.parents[4]
    timing = json.loads((run / "paired_times" / f"{label}.json").read_text())
    inputs = digest([label, result["settings"], points["focused"] + points["broad"],
                     result["threads"]])
    if (inputs != result["inputs"] or inputs != timing["inputs"]
            or timing["survey"] != result["survey"] or selected not in timing["times"]):
        raise ValueError(f"{path} differs from the paired MCMC trials. Repeat timing and scoring.")
    return chosen


def apply_one(project, run, path, label, likelihood):
    """Apply one selection while preserving all non-control YAML fields.

    Arguments:
      project    = survey project folder.
      run        = isolated run folder.
      path       = YAML file in the run copy.
      label      = survey accuracy selection supplying its controls.
      likelihood = expected likelihood class name after the project prefix.

    Returns: none.
    Raises: ValueError when the class or a physical field differs.
    Side effects: edits only the run-local YAML and appends its change log.
    """
    # Reject another likelihood before changing controls in the run-local benchmark.
    from cobaya.yaml import yaml_load_file

    from .survey_reporting import apply_settings

    if not path.is_file() or not path.is_relative_to(run):
        raise ValueError(f"The selected benchmark must be inside {run}: {path}")
    before = yaml_load_file(str(path))
    name = f"{project.name}.{likelihood}"
    if set(before["likelihood"]) != {name}:
        raise ValueError(f"{path} does not contain only {name}")
    chosen = selection(run=run, label=label)
    for block, values in (
        (("likelihood", name), chosen["native"]),
        (("theory", "camb", "extra_args"), chosen["camb"]),
    ):
        apply_settings(
            path=path,
            block=block,
            values=values,
            selection=f"{label} focused accuracy",
            change_log=run / "working_changes.tsv",
            write=True,
        )
    after = yaml_load_file(str(path))
    original = deepcopy(before)
    updated = deepcopy(after)
    for entry in (original, updated):
        for key in chosen["native"]:
            entry["likelihood"][name].pop(key, None)
        for key in chosen["camb"]:
            entry["theory"]["camb"]["extra_args"].pop(key, None)
    if original != updated:
        raise ValueError(f"{path} changed a physical input outside selected controls")
    for key, value in chosen["native"].items():
        if after["likelihood"][name][key] != value:
            raise ValueError(f"{path} did not set native control {key}")
    for key, value in chosen["camb"].items():
        if after["theory"]["camb"]["extra_args"][key] != value:
            raise ValueError(f"{path} did not set CAMB control {key}")
    print(f"Prepared {path} from {label} selected controls")


def prepare_benchmark(project, run):
    """Apply selections to the copied benchmarks and live E5 examples.

    Arguments: project = survey folder; run = isolated run folder.
    Returns: none.
    Side effects: writes only YAMLs and the change log inside run.
    """
    # Both frozen benchmarks and live E5 examples must use the same selected controls.
    declarations = load_survey_settings(
        project=project,
        required=("benchmarks", "live_e5"),
    )
    reference = run / "tests/fisher_reference"
    for relative, label, likelihood in declarations["benchmarks"]:
        apply_one(
            project=project,
            run=run,
            path=reference / relative,
            label=label,
            likelihood=likelihood,
        )
    for relative, label, likelihood in declarations["live_e5"]:
        apply_one(
            project=project,
            run=run,
            path=run / "yamls" / relative,
            label=label,
            likelihood=likelihood,
        )


def _table(path, points):
    """Save a named-column joint table, refusing changed existing rows.

    Arguments: path = run-local text file; points = 25 complete dictionaries.
    Returns: none.
    Raises: ValueError when an existing table has different bytes.
    Side effects: writes the table inside the run folder.
    """
    names = sorted(points[0])
    if len(points) != 25 or any(set(point) != set(names) for point in points):
        raise ValueError(f"{path} needs 25 complete joint points")
    lines = ["# " + " ".join(names)]
    for point in points:
        lines.append(" ".join(format(point[name], ".17g") for name in names))
    content = "\n".join(lines) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text() != content:
        raise ValueError(f"{path} already has different E5 points")
    path.write_text(content)


def e5_points(project, run, comm):
    """Screen model-specific joint draws against EMUL2 support and CAMB sigma8.

    Rank zero chooses candidates in fixed order; MPI ranks evaluate their
    assigned sigma8 checks in separate models. Numerical failures stay in
    the table so the E5 comparison can report them as failures.

    Arguments: project = survey folder; run = isolated run; comm = MPI group.
    Returns: none.
    Raises: ValueError when 25 rows per group cannot be found.
    Side effects: rank zero writes broad and focused tables in run/tests.
    """
    rank = 0 if comm is None else comm.Get_rank()
    size = 1 if comm is None else comm.Get_size()
    declared = cases(project)
    # The E5 bank must start from the very points and resolved configuration
    # that the survey accuracy selection used; otherwise its verdict would
    # concern a different scientific example.
    selections = load_survey_settings(
        project=project,
        required=("live_e5",),
    )
    for relative, label, unused_likelihood in selections["live_e5"]:
        case = declared[label]
        info = configuration(project=project, case=case)
        source = run / "tests/data_vector/survey_accuracy" / label / "points.json"
        selected = json.loads(source.read_text())
        expected = sample(
            project=project, case=case, info=info, label=label, run=run,
        )
        if selected != expected:
            raise ValueError(f"{source} changed after survey accuracy selection")
        support_info = deepcopy(info)
        name, = support_info["likelihood"]
        support_info["likelihood"][name]["use_emulator"] = 2
        unused_path, emulator_example, matched = _matter_emulator_emul2_example(
            project,
            info,
            name,
        )
        if not matched:
            raise ValueError(f"{label} has no model-matched EMUL2 example")
        # EMUL2 support is tested separately from CAMB sigma8: the hybrid
        # emulator may accept a point that the physical CAMB background
        # places outside the required sigma8 window.
        reference = run / selected["source"]["reference_dir"]
        if not reference.is_dir():
            raise ValueError(f"{label} has no case-local joint Fisher at {reference}")
        model = None
        problem = None
        try:
            trial = model_input(
                info=info,
                setting=controls(info),
            )
            model = make_model(info=trial)
        except Exception as error:
            problem = f"rank {rank}: {type(error).__name__}: {error}"
        problems = [problem] if comm is None else comm.allgather(problem)
        if any(problems):
            if model is not None:
                model.close()
            raise ValueError(f"{label}: CAMB sigma8 model failed: {problems}")
        kept = {"focused": [], "broad": []}
        # Preserve the 13-inner/12-shell Fisher split while screening rows.
        # Replacements use later fixed-seed batches, never a relaxed cut.
        remaining = {True: FOCUSED_INNER, False: FOCUSED_SHELL}
        focused_inner = []
        seen = set()
        try:
            for batch in range(E5_MAX_BATCHES):
                if rank == 0:
                    draw_error = None
                    offered = []
                    try:
                        if batch == 0:
                            candidates = selected
                            inner = selected["focused_inner"]
                        else:
                            (
                                focused,
                                broad,
                                unused_radii,
                                inner,
                            ) = survey_points_and_blocks.joint_draws(
                                folder=reference,
                                info=support_info,
                                seed=E5_SEED + batch,
                            )
                            candidates = {"focused": focused, "broad": broad}
                        for group in ("focused", "broad"):
                            if len(kept[group]) == 25:
                                continue
                            for position, point in enumerate(candidates[group]):
                                is_inner = inner[position] if "focused" == group else None
                                if is_inner is not None and not remaining[is_inner]:
                                    continue
                                signature = json.dumps(point, sort_keys=True)
                                if signature in seen:
                                    continue
                                if not survey_points_and_blocks._inside_test_region(point, True):
                                    continue
                                supported, unused_cuts = _matter_emulator_support(
                                    emulator_example,
                                    [point],
                                    info,
                                )
                                if not supported[0]:
                                    continue
                                offered.append((group, point, signature, is_inner))
                    except Exception as error:
                        draw_error = f"{type(error).__name__}: {error}"
                    payload = (draw_error, offered)
                else:
                    payload = None
                draw_error, offered = payload if comm is None else comm.bcast(payload, root=0)
                if draw_error is not None:
                    raise ValueError(f"{label} E5 draw failed: {draw_error}")
                local = []
                # Ranks own disjoint offered indices. Root accepts them in
                # original proposal order after gathering the CAMB decisions.
                for index in range(rank, len(offered), size):
                    point = offered[index][1]
                    accepted = _inside_sigma8_window(
                        model=model,
                        point=point,
                        window=SIGMA8_WINDOW,
                    )
                    local.append((index, accepted))
                gathered = [local] if comm is None else comm.gather(local, root=0)
                if rank == 0:
                    decisions = {}
                    for part in gathered:
                        for index, accepted in part:
                            decisions[index] = accepted
                    for index, (group, point, signature, is_inner) in enumerate(offered):
                        if (decisions[index] and signature not in seen
                                and len(kept[group]) < 25):
                            if "focused" == group:
                                if not remaining[is_inner]:
                                    continue
                                remaining[is_inner] -= 1
                                focused_inner.append(is_inner)
                            kept[group].append(point)
                            seen.add(signature)
                    done = all(len(kept[group]) == 25 for group in kept)
                    print(f"E5 {label} joint rows after batch {batch}: "
                          f"focused {len(kept['focused'])}/25, "
                          f"broad {len(kept['broad'])}/25", flush=True)
                else:
                    done = None
                done = done if comm is None else comm.bcast(done, root=0)
                if done:
                    break
            else:
                raise ValueError(f"{label}: unable to obtain 25 focused and 25 broad E5 rows")
        finally:
            model.close()
        if rank == 0:
            folder = run / "tests/data_vector/e5_inputs" / label
            # The provenance record makes the screened point tables
            # traceable to their source Fisher matrix and configuration.
            _table(folder / "focused.txt", kept["focused"])
            _table(folder / "broad.txt", kept["broad"])
            save(folder / "provenance.json", {
                "selection": label,
                "source": str(source.relative_to(run)),
                "seed": E5_SEED,
                "sigma8_window": SIGMA8_WINDOW,
                "focused_count": 25,
                "focused_inner": focused_inner,
                "fisher_sha256": selected["source"]["fisher_sha256"],
                "broad_count": 25,
                "configuration": str(relative),
                "configuration_digest": digest(info),
            })


def benchmark_main():
    """Parse one run-local preparation or MPI point-screen command.

    Arguments: none; values come from the command line.
    Returns: process exit status.
    Side effects: writes only the selected run folder.
    """

    # Parse the requested benchmark stage before any survey model is loaded.
    parser = argparse.ArgumentParser(
        prog="survey_reporting.py benchmarks",
        description="Prepare emulator and Fisher inputs using the selected survey settings.",
    )
    parser.add_argument("step", choices=("prepare", "e5-points"))
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--mpi", action="store_true")
    args = parser.parse_args()

    # Resolve run paths and reject a missing output directory.
    project = args.project.resolve()
    run = args.run.resolve()
    if not run.is_dir():
        parser.error(f"{run} is not an existing run folder")
    sys.path.insert(0, str(project / "interface"))
    if args.step == "prepare":
        if args.mpi:
            parser.error("prepare uses one process")
        prepare_benchmark(project=project, run=run)
        return 0

    # Only the point stage needs an MPI communicator.
    comm = None
    if args.mpi:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
    elif int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1")) > 1:
        parser.error("Use --mpi when launching several ranks")
    e5_points(project=project, run=run, comm=comm)
    return 0


# Compare galaxy clustering projections on the survey accuracy point banks.
#
# The ordinary study keeps quadratic bias fixed. Each free-bias comparison
# computes a joint Fisher for this mask, alignment model and cosmology. The
# 25 focused rows and 25 separate prior draws are shared by all engines.
# Use --check for configuration validation, --fisher to compute and draw,
# and the default action to compare the verified predictions.
#
# Run ``python shared_test_units/survey_reporting.py bias --project PROJECT --case LABEL
# --check`` to inspect the input without a model. Use ``--mpi`` under mpi4py.


# The LSST free-quadratic-bias comparison uses this flat support for b2.
BIAS_MIN = -3.0
BIAS_MAX = 3.0
# Refinement tests four times the production radial density; KL starts at 4.
RADIAL_FACTOR = 4.0
# The focused and broad rows each have this count in survey_accuracy.
POINT_COUNT = 25
# The free-bias projection comparison uses the two published SVD ranks.
SVD_RANKS = (5, 16)
# The ordinary accuracy checks use this full-metric focused threshold.
BIAS_FOCUSED_LIMIT = CHI2_TOLERANCE


def load_case(
    project,  # survey project directory
    label,  # case name in accuracy_run.py
):
    """Load the survey case table without constructing a theory model.

    The case table defines which example, prior and mask supplied the saved
    joint points. Loading that table prevents a label from silently using a
    different example when this study is resumed.

    Arguments:
      project = path to one survey project.
      label   = key in that project's accuracy_run.CASES.

    Returns:
      Case selected by label.

    Raises:
      ValueError when the label or case table is missing.
    """
    path = project / "tests/data_vector/accuracy_run.py"
    spec = importlib.util.spec_from_file_location("survey_accuracy_run", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load survey cases from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if label not in module.CASES:
        raise ValueError(f"{label} is absent from {path}")
    return module.CASES[label]


def free_bias_model(info):
    """Vary b2 with the sampled lens bins, using the LSST study fiducial."""
    center = info["sampler"]["evaluate"]["override"]
    params = info["params"]
    quadratic_names = []
    for linear in survey_points_and_blocks.sampled_center(info):
        if "_B1_" not in linear:
            continue
        quadratic = linear.replace("_B1_", "_B2_", 1)
        spec = params.get(quadratic)
        if not isinstance(spec, dict) or spec.get("value") != 0 or "prior" in spec:
            raise ValueError(f"Expected fixed zero {quadratic} before the free-bias test")
        # The relation sets the expansion point only. Each b2 has its own
        # derivative column and prior, as in nonlimber_bias.BiasStudy.
        b = center[linear]
        value = quadratic_bias_center(linear=b)
        if not BIAS_MIN < value < BIAS_MAX or 0 == value:
            raise ValueError(f"Invalid quadratic bias center {quadratic}={value}")
        center[quadratic] = value
        spec.pop("value")
        spec["prior"] = {"min": BIAS_MIN, "max": BIAS_MAX}
        quadratic_names.append(quadratic)
    if not quadratic_names:
        raise ValueError("The free-bias study needs sampled linear galaxy biases")
    return quadratic_names


def prepare_bias(
    project,  # project directory
    label,  # exact mask and physical model
):
    """Resolve the free-bias Fisher and matched comparisons independently of draw files."""
    # Bias-engine comparisons require clustering and an active non-Limber baseline.
    case = load_case(project=project, label=label)
    declarations = load_survey_settings(
        project=project,
        required=("bias_production", "bias_fourier_layout", "bias_fisher"),
    )
    if "gg" not in case.active:
        raise ValueError(f"{label} has no galaxy clustering block")
    info = configuration(project=project, case=case)
    quadratic_names = free_bias_model(info)

    likelihood_name, = info["likelihood"]
    base = info["likelihood"][likelihood_name]
    if (0 != base["adopt_limber_gg"]
            or base["nonlimber_accuracyboost"] <= 0
            or base["lmax_nonlimber"] <= 0):
        raise ValueError(f"{label} needs active non-Limber gg and positive controls")
    cap = int(base["lmax_nonlimber"])
    production = declarations["bias_production"]
    if production is not None:
        production_rank, production_cap = production
        if (1 != base["nonlimber_lowrank_gg"]
                or production_rank != base["nonlimber_lowrank_rank"]
                or production_cap != base["nonlimber_lowrank_lmax"]):
            raise ValueError(
                f"{project.name} production must retain SVD rank "
                f"{production_rank} to {production_cap}"
            )
        cap = int(base["nonlimber_lowrank_lmax"])
    radial = float(base["nonlimber_accuracyboost"])
    modes = {}
    # Each mode changes one projection assumption at the same physical point.
    for name, switch, rank, boost in (
        ("fkem", 0, 5, radial),
        ("svd5", 1, SVD_RANKS[0], radial),
        ("svd16", 1, SVD_RANKS[1], radial),
        ("fkem_radial", 0, 5, radial * RADIAL_FACTOR),
        ("svd16_radial", 1, SVD_RANKS[1], radial * RADIAL_FACTOR),
    ):
        setting = deepcopy(info)
        block = setting["likelihood"][likelihood_name]
        block["lmax_nonlimber"] = cap
        block["nonlimber_lowrank_lmax"] = cap
        block["nonlimber_lowrank_gg"] = switch
        block["nonlimber_lowrank_rank"] = rank
        block["nonlimber_accuracyboost"] = boost
        block["nonlimber_tolerance_gg"] = 0.0
        block["nonlimber_tolerance_gs"] = 0.0
        modes[name] = setting
    if production is not None:
        setting = deepcopy(modes["svd5"])
        block = setting["likelihood"][likelihood_name]
        block["nonlimber_lowrank_rank"] = production_rank
        modes["svd2_matched"] = setting
        setting = deepcopy(modes["svd2_matched"])
        block = setting["likelihood"][likelihood_name]
        block["lmax_nonlimber"] = int(base["lmax_nonlimber"])
        modes["svd2_production_caps"] = setting
    forecast = survey_points_and_blocks.refined(modes["fkem"])
    native = forecast["likelihood"][likelihood_name]
    native.update(declarations["bias_fisher"])
    survey_points_and_blocks.fisher_inputs(forecast)
    provenance = {
        "case": label,
        "seed": 25026,
        "quadratic_names": quadratic_names,
        "quadratic_prior": [BIAS_MIN, BIAS_MAX],
        "fisher_names": list(survey_points_and_blocks.sampled_center(forecast)),
        "focused_count": POINT_COUNT,
        "broad_count": POINT_COUNT,
        "focused_scope": "Joint Fisher including all active quadratic biases",
        "metric": survey_points_and_blocks.METRIC,
        "matched_gg_cap": cap,
        "matched_gs_cap": cap,
        "radial_base": radial,
        "radial_refined": radial * RADIAL_FACTOR,
    }
    return case, forecast, modes, provenance


def checksum(path):
    """Fingerprint the exact bytes of a saved archive.

    Arguments:
      path = file whose content is being checked before reuse.

    Returns: SHA-256 hexadecimal digest of those bytes.
    """
    return sha256(path.read_bytes()).hexdigest()


def proof(
    project,  # project containing the likelihood and sources
    forecast,  # private joint forecast inputs
    folder,  # study output directory
    precision,  # native data precision for the current case
):
    """Bind the sampled points to the inputs, code, survey metric and full matrix."""
    # Bind the forecast to source code and exact saved matrices.
    # A different metric would invalidate its scored points.
    from shared_test_units import common, fisher

    code = {}
    for path in (
        __file__,
        common.__file__,
        fisher.__file__,
        survey_points_and_blocks.__file__,
    ):
        code[Path(path).name] = checksum(Path(path))
    files = {}
    for name in (
        "fisher.npz",
        "benchmark.yaml",
        "quadratic_stencils.json",
        "bounded_covariance.txt",
        "reference.json",
    ):
        files[name] = checksum(folder / name)
    return {
        "survey_code": _code_digest(project),
        "sources": code,
        "files": files,
        "forecast": digest(forecast),
        "precision_sha256": sha256(precision.tobytes()).hexdigest(),
    }


def point_record(
    folder,  # run-local Fisher and point bank
    forecast,  # actual sampled priors and center
    provenance,  # names, seed and mask label
    receipt,  # hashes of configuration, model, Fisher and metric
):
    """Reproduce and classify all 25 joint focused and 25 prior points."""
    focused, broad, radii, inner = survey_points_and_blocks.joint_draws(
        folder=folder,
        info=forecast,
        seed=provenance["seed"],
    )
    return {
        "source_sha256": receipt["files"]["fisher.npz"],
        "joint_fisher": receipt,
        "provenance": provenance,
        "groups": ["focused"] * POINT_COUNT + ["broad"] * POINT_COUNT,
        "points": focused + broad,
        "focused_radius2": radii,
        "focused_inner": inner,
    }


def study_points(
    project,  # project root
    case,  # mask, likelihood and physics
    forecast,  # full free-bias derivative model
    provenance,  # point and setting definitions
    folder,  # case-local files
    comm,  # optional MPI communicator
    build,  # compute a new matrix and point banks
):
    """Generate or verify the same full bank on rank zero before distribution."""

    # Only root builds the saved point bank; all ranks share its receipt.
    rank = 0 if comm is None else comm.Get_rank()
    if build:
        precision = survey_points_and_blocks.fit(
            project=project,
            case=case,
            info=forecast,
            folder=folder,
            comm=comm,
            quadratic=provenance["quadratic_names"],
        )
    else:
        precision = survey_points_and_blocks.verify_reference(
            project=project,
            case=case,
            info=forecast,
            folder=folder,
        )

    # The receipt binds points to the current source and survey inputs.
    receipt = proof(
        project=project,
        forecast=forecast,
        folder=folder,
        precision=precision,
    )
    if comm is not None:
        signatures = comm.allgather(digest(receipt))
        if 1 != len(set(signatures)):
            raise ValueError(f"{folder.name}: ranks disagree on joint Fisher inputs")

    # Root verifies the saved bank before broadcasting it.
    problem = None
    saved = None
    if 0 == rank:
        try:
            path = folder / "bias_points.json"
            saved = point_record(
                folder=folder,
                forecast=forecast,
                provenance=provenance,
                receipt=receipt,
            )
            if build:
                save(path, saved)
                dimension = len(provenance["fisher_names"])
                print(f"Joint Fisher    {dimension} parameters    "
                      "25 focused points (13 inner, 12 shell)    25 broad-prior points",
                      flush=True)
            elif saved != json.loads(path.read_text()):
                raise ValueError(f"Free-bias points in {path} changed. Repeat --fisher.")
        except Exception as error:
            problem = f"{type(error).__name__}: {error}"
    check_root_phase(comm=comm, problem=problem)
    if comm is not None:
        saved = comm.bcast(saved, root=0)
    return saved


def run_bias_case(
    comm,  # MPI communicator or None
    project,  # survey project directory
    label,  # case key in accuracy_run.py
    run,  # run folder holding input and output
    action,  # check, fisher, verify, verify-results or compare
):
    """Evaluate each projection on identical rows and score the full vector.

    Every rank owns a strided set of complete points for every mode. The
    inverse covariance is obtained from the same survey model and mask as
    the vectors. A declared production-cap result is a separate diagnostic
    from comparisons made at a matched multipole cap.

    Arguments:
      comm    = MPI communicator or None for one process.
      project = path to one survey project.
      label   = accuracy_run case key.
      run     = directory holding the free-bias Fisher, points and scores.
      action  = check inputs, build the Fisher, verify points or saved
                results, or compare projections.

    Returns:
      None. Rank zero writes a JSON report and compressed prediction arrays.

    Raises:
      ValueError when masks, metrics, point banks or predictions disagree.
    """
    case, forecast, modes, provenance = prepare_bias(
        project=project,
        label=label,
    )
    declarations = load_survey_settings(
        project=project,
        required=("bias_production", "bias_fourier_layout"),
    )
    rank = 0 if comm is None else comm.Get_rank()
    size = 1 if comm is None else comm.Get_size()
    if "check" == action:
        if 0 == rank:
            inspected = {}
            for name, info in modes.items():
                inspected[name] = controls(info)
                inspected[name]["physical_camb"] = info["theory"]["camb"]["extra_args"]
            report = {
                "fisher": controls(forecast),
                "modes": inspected,
                **provenance,
            }
            print(json.dumps(report, indent=2))
        return
    folder = run / "tests/data_vector/survey_bias" / label
    record = study_points(
        project=project,
        case=case,
        forecast=forecast,
        provenance=provenance,
        folder=folder,
        comm=comm,
        build="fisher" == action,
    )
    if action in ("fisher", "verify"):
        return
    points = record["points"]
    provenance["point_sha256"] = checksum(folder / "bias_points.json")
    provenance["fisher_sha256"] = record["source_sha256"]
    provenance["comparisons_sha256"] = digest(modes)
    if "verify-results" == action:
        saved = json.loads((folder / "results.json").read_text())
        if (saved["provenance"] != provenance
                or saved["predictions_sha256"] != checksum(folder / "predictions.npz")
                or saved["precision_sha256"] != record["joint_fisher"]["precision_sha256"]
                or saved["scores_sha256"] != digest(saved["scores"])):
            raise ValueError(f"{label}: free-bias comparison changed since the joint draw")
        report_comparisons(label=label, scores=saved["scores"])
        return
    if size > len(points):
        raise ValueError(f"Use at most {len(points)} MPI ranks for {label}")
    indices = list(range(rank, len(points), size))
    local = {}
    identity = None
    precision = None
    for name, info in modes.items():
        settings = controls(info)
        rows, current, matrix = evaluate(
            project=project,
            case=case,
            info=info,
            setting=settings,
            points=[points[index] for index in indices],
            warmup=points[-1],
            mode="scores",
        )
        if identity is not None and current != identity:
            raise ValueError(f"{label} changed survey mask or covariance in {name}")
        identity = current
        if precision is None:
            precision = matrix
        else:
            np.testing.assert_array_equal(precision, matrix)
        local[name] = np.stack([row["vector"] for row in rows])
    batch = (indices, local, identity)
    gathered = [batch] if comm is None else comm.gather(batch, root=0)
    if 0 != rank:
        return
    if len({part[2] for part in gathered}) != 1:
        raise ValueError(f"{label} MPI ranks used different masked survey data")
    order = np.argsort(np.concatenate([part[0] for part in gathered]))
    ids = np.concatenate([part[0] for part in gathered])[order]
    np.testing.assert_array_equal(ids, np.arange(len(points)))
    vectors = {}
    for name in modes:
        combined = np.concatenate([part[1][name] for part in gathered])
        vectors[name] = combined[order]
    ci = importlib.import_module(f"cosmolike_{project.name}_interface")
    if case.cluster_vector:
        sizes = list(ci.compute_data_vector_cluster_sizes())
        if len(sizes) != 7 or sum(sizes) != vectors["fkem"].shape[1]:
            raise ValueError(f"{label} cluster block sizes disagree with its vector")
        gg_start = sum(sizes[:2])
        gg_end = gg_start + sizes[2]
    elif declarations["bias_fourier_layout"]:
        sizes = list(ci.compute_data_vector_3x2pt_fourier_sizes())
        if len(sizes) != 3 or sum(sizes) > vectors["fkem"].shape[1]:
            raise ValueError(f"{label} Fourier block sizes disagree with its vector")
        gg_start = sum(sizes[:2])
        # An appended Fourier gg-cross block is also galaxy clustering.
        gg_end = vectors["fkem"].shape[1]
    else:
        sizes = list(ci.compute_data_vector_3x2pt_real_sizes())
        if len(sizes) != 3 or sum(sizes) != vectors["fkem"].shape[1]:
            raise ValueError(f"{label} optical block sizes disagree with its vector")
        gg_start = sum(sizes[:2])
        gg_end = gg_start + sizes[2]
    for name in ("svd5", "svd16"):
        if not np.array_equal(vectors["fkem"][:, :gg_start],
                              vectors[name][:, :gg_start]):
            raise ValueError(f"{label} {name} changed a block before gg")
        if not np.array_equal(vectors["fkem"][:, gg_end:],
                              vectors[name][:, gg_end:]):
            raise ValueError(f"{label} {name} changed a block after gg")
    if np.array_equal(vectors["fkem"][:, gg_start:gg_end],
                      vectors["svd16"][:, gg_start:gg_end]):
        raise ValueError(f"{label} FKEM and SVD rank 16 have identical gg rows")
    pairs = (
        ("fkem", "svd5"),
        ("fkem", "svd16"),
        ("svd5", "svd16"),
        ("fkem", "fkem_radial"),
        ("svd16", "svd16_radial"),
    )
    if declarations["bias_production"] is not None:
        pairs += (
            ("svd2_matched", "svd5"),
            ("svd2_matched", "svd16"),
            ("svd2_production_caps", "svd2_matched"),
        )
    scores = {}
    for left, right in pairs:
        key = f"{left}_vs_{right}"
        scores[key] = []
        for first, second in zip(vectors[left], vectors[right], strict=True):
            scores[key].append(distance(
                left=first,
                right=second,
                precision=precision,
            ))
    if sha256(precision.tobytes()).hexdigest() != record["joint_fisher"]["precision_sha256"]:
        raise ValueError(f"{label} comparison uses a different data precision from its Fisher")
    np.savez_compressed(folder / "predictions.npz", **vectors)
    mode_settings = {}
    for name, info in modes.items():
        mode_settings[name] = controls(info)
        mode_settings[name]["physical_camb"] = info["theory"]["camb"]["extra_args"]
        likelihood_name, = info["likelihood"]
        mode_settings[name]["IA_model"] = info["likelihood"][likelihood_name]["IA_model"]
        block = info["likelihood"][likelihood_name]
        mode_settings[name]["bias_model"] = block["bias_model"]
    record = {
        "provenance": provenance,
        "modes": mode_settings,
        "survey_identity": identity,
        "vector_length": int(precision.shape[0]),
        "gg_rows": [gg_start, gg_end],
        "precision_sha256": sha256(precision.tobytes()).hexdigest(),
        "scores": scores,
        "scores_sha256": digest(scores),
        "predictions_sha256": checksum(folder / "predictions.npz"),
    }
    (folder / "results.json").write_text(json.dumps(record, indent=2) + "\n")
    report_comparisons(label=label, scores=scores)


def report_comparisons(
    label,  # probe name in the log
    scores,  # 25 focused and 25 broad distances for each comparison
):
    """Count focused checks before rounding the maxima for display."""
    # Production-cap diagnostics are reported but the focused matched tests set the gate.
    failures = []
    checked = 0
    for name, values in scores.items():
        print(f"{label} {name}: focused max {max(values[:POINT_COUNT])}; "
              f"broad max {max(values[POINT_COUNT:])}", flush=True)
        if name == "svd2_production_caps_vs_svd2_matched":
            continue
        checked += len(values[:POINT_COUNT])
        for index, value in enumerate(values[:POINT_COUNT]):
            if value >= BIAS_FOCUSED_LIMIT or not np.isfinite(value):
                failures.append((name, index, value))
    print(f"Focused comparisons (Δχ² < {BIAS_FOCUSED_LIMIT:g})    {checked} checked, "
          f"{checked - len(failures)} passed, {len(failures)} failed", flush=True)
    if failures:
        details = ", ".join(
            f"{name} point {index}: {value:.4g}"
            for name, index, value in failures
        )
        raise ValueError(f"{label} focused projection distances exceed "
                         f"{BIAS_FOCUSED_LIMIT}: {details}")


def bias_main():
    """Parse a run-local survey bias comparison and distribute its models.

    Arguments:
      none; command-line options name the project, case and run directory.

    Returns:
      integer process status for use by the project shell driver.

    Raises:
      argparse errors for missing paths or invalid MPI usage.
    """
    # Resolve the run before MPI setup so every rank reads the same case files.
    parser = argparse.ArgumentParser(
        prog="survey_reporting.py bias",
        description="Compare galaxy clustering projections at the selected survey points.",
    )
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--run", type=Path)
    stage = parser.add_mutually_exclusive_group()
    for action in ("check", "fisher", "verify", "verify-results"):
        stage.add_argument("--" + action, action="store_const", dest="action", const=action)
    parser.set_defaults(action="compare")
    parser.add_argument("--mpi", action="store_true")
    args = parser.parse_args()
    project = args.project.resolve()
    run_name = args.run or os.environ.get("COCOA_TEST_RUN")
    if run_name is None:
        parser.error("Pass --run or set COCOA_TEST_RUN")
    run = Path(run_name).resolve()
    sys.path.insert(0, str(project / "tests"))
    interface = os.environ.get("COCOA_TEST_INTERFACE_DIR", project / "interface")
    sys.path.insert(0, str(interface))
    sys.path.insert(0, str(project.parents[1] / "cobaya"))
    comm = None
    if args.mpi:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
    elif int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1")) > 1:
        parser.error("Pass --mpi for more than one process")
    run_bias_case(
        comm=comm,
        project=project,
        label=args.case,
        run=run,
        action=args.action,
    )
    return 0


# Write a survey accuracy case as a run-local Fisher benchmark.
#
# The accuracy run draws its focused points from a Fisher region. This
# small command resolves one case of the project's accuracy_run.py CASES
# table, fixes its dark-energy choice, and saves the exact probe
# configuration as a run-local benchmark YAML, so the run can compute a
# Fisher reference that matches the case it will test. The driver calls
# it in a separate process to keep the thread settings it pins at import.


def prepare_fisher(
    project,  # project directory
    label,  # key in tests/data_vector/accuracy_run.py CASES
    output,  # run-local benchmark YAML
):
    """Resolve a fixed-dark-energy case and save its exact probe configuration."""
    from .freeze import checked_chains_file

    output = checked_chains_file(project, output)
    # Fisher inputs must name a fixed-dark-energy case with its own pinned settings.
    cases_path = project / "tests/data_vector/accuracy_run.py"
    spec = importlib.util.spec_from_file_location("survey_accuracy_run", cases_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load survey cases from {cases_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if label not in module.CASES:
        raise ValueError(f"Unknown Fisher case {label} in {cases_path}")
    case = module.CASES[label]
    declarations = load_survey_settings(
        project=project,
        required=(
            "fisher_keep_dark_energy",
            "fisher_amplitude_benchmark",
            "fisher_remove_amplitude_cut",
        ),
    )
    interface = Path(os.environ.get("COCOA_TEST_INTERFACE_DIR", project / "interface"))
    sys.path.insert(0, str(interface))
    sys.path.insert(0, str(project / "tests"))
    sys.path.insert(0, str(project.parents[1] / "cobaya"))
    info = configuration(project=project, case=case)
    params = info["params"]
    center = info["sampler"]["evaluate"]["override"]
    for name in ("w", "w0pwa"):
        specification = params.get(name)
        if not isinstance(specification, dict):
            raise ValueError(f"{label} has no {name} specification")
        if "prior" in specification:
            if center.get(name) != -1.0:
                raise ValueError(f"{label} needs an LCDM center with {name}=-1")
            if not declarations["fisher_keep_dark_energy"]:
                params[name] = {"value": -1.0, "latex": specification.get("latex", name)}
                center.pop(name)
        elif specification.get("value") != -1.0:
            raise ValueError(f"{label} needs fixed {name}=-1 for an LCDM Fisher summary")
    amplitude_file = declarations["fisher_amplitude_benchmark"]
    if amplitude_file is not None and "gg" in case.active:
        from compare_emulator_camb import AMPLITUDE_BIAS_CUTS

        prior = info.get("prior", {})
        if "amplitude_cut" not in prior:
            raise ValueError(f"{label} needs the clustering amplitude prior")
        benchmark = project / "tests/fisher_reference" / amplitude_file
        split = yaml_load_file(str(benchmark))["prior"]
        del prior["amplitude_cut"]
        for name in AMPLITUDE_BIAS_CUTS:
            if name not in split or name in prior:
                raise ValueError(f"{benchmark} needs the declared {name} prior")
            prior[name] = split[name]
        info["prior"] = prior
    if declarations["fisher_remove_amplitude_cut"]:
        from compare_emulator_camb import remove_redundant_amplitude_cut

        remove_redundant_amplitude_cut(info, info)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml_dump(info))
    print(f"Prepared {output}", flush=True)


def fisher_main():
    """Parse --project, --case and --output, then write the benchmark."""
    parser = argparse.ArgumentParser(
        prog="survey_reporting.py fisher",
        description="Prepare the fixed dark energy benchmark for one survey case.",
    )
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    project = args.project.resolve()
    prepare_fisher(project=project, label=args.case, output=args.output)


# Measure 75 joint survey points against a refined prediction.
#
# The first 25 points are Fisher-region proposals from the survey run, the
# next 25 are its broad prior draws, and the last 25 are independent broad
# draws from the same live Evaluate configuration. This command evaluates
# ordinary and refined predictions with the same mask and precision and
# keeps every point, vector and figure in the run folder.


EXTRA_BROAD_SEED = 20137
NMODELS_FOCUSED_LIMIT = CHI2_TOLERANCE


def inputs(
    project,  # project folder containing the live Evaluate YAMLs
    label,  # key in the project's accuracy_run.CASES
    run,  # isolated test run folder
):
    """Resolve a primary example and verify its saved 50 rows.

    Repeating the deterministic draw detects a changed prior, Fisher
    proposal or Evaluate configuration before any expensive model call.

    Arguments:
      project = project folder containing tests/data_vector/accuracy_run.py.
      label   = one key of that file's CASES mapping.
      run     = directory containing tests/data_vector/survey_accuracy.

    Returns:
      (case, resolved input, points record, output folder).

    Raises:
      ValueError when the saved rows differ from the current inputs.
    Side effects: none.
    """
    # Recompute the deterministic 50-row bank before comparing saved model vectors.
    cases_file = project / "tests/data_vector/accuracy_run.py"
    cases = runpy.run_path(str(cases_file))["CASES"]
    if label not in cases:
        raise ValueError(f"Unknown survey case {label!r} in {cases_file}")
    case = cases[label]
    info = configuration(project=project, case=case)
    folder = run / "tests/data_vector/survey_accuracy" / label
    path = folder / "points.json"
    saved = json.loads(path.read_text())
    expected = sample(
        project=project, case=case, info=info, label=label, run=run,
    )
    if saved != expected:
        raise ValueError(f"{path} differs from the live Evaluate inputs or joint Fisher")
    if len(saved["focused"]) != 25 or len(saved["broad"]) != 25:
        raise ValueError(f"{path} must hold 25 focused and 25 broad rows")
    return case, info, saved, folder


def prepare_nmodels(
    project,  # owning survey project
    label,  # primary live example
    run,  # isolated run folder
):
    """Save 75 verified joint draws before constructing a model.

    The extra broad stream uses seed 20137 so its rows are independent of
    the survey accuracy sample's seed 10137.

    Arguments:
      project = survey project folder.
      label   = key in accuracy_run.CASES.
      run     = isolated test run folder.

    Returns:
      JSON record with 25 focused and 50 broad parameter dictionaries.

    Raises:
      ValueError when rows repeat or the inputs changed.
    Side effects: writes nmodels75/points.json inside the run folder.
    """

    # Use the same selected sample and case configuration as accuracy scoring.
    case, info, selected, folder = inputs(project=project, label=label, run=run)
    extra = survey_points_and_blocks.draw_broad_points(
        info=info, seed=EXTRA_BROAD_SEED, count=25,
    )
    points = selected["focused"] + selected["broad"] + extra

    # All 75 focused and broad point dictionaries must be distinct.
    signatures = [json.dumps(point, sort_keys=True) for point in points]
    if len(signatures) != 75 or len(set(signatures)) != 75:
        raise ValueError(f"{label} has repeated or missing joint rows")
    record = {
        "case": label,
        "source": selected["source"],
        "extra_broad_seed": EXTRA_BROAD_SEED,
        "extra_broad_source": "Cobaya prior and numerical test region",
        "configuration_digest": digest(info),
        "groups": ["focused"] * 25 + ["broad"] * 50,
        "points": points,
    }

    # Refuse to replace an existing point bank with different contents.
    target = folder / "nmodels75" / "points.json"
    if target.exists():
        previous = json.loads(target.read_text())
        if previous != record:
            raise ValueError(f"{target} already holds different points")
    else:
        save(target, record)
    print(f"N-models {label}: 25 focused and 50 broad joint rows in {target}")
    if selected["source"]["proposal_only"]:
        print(f"  Fisher proposal only: {selected['source']['approximation_label']}")
    return record


def measure(
    project,  # owning survey project
    label,  # primary live example
    run,  # isolated run folder
    comm,  # MPI communicator distributing complete predictions
):
    """Evaluate ordinary and finer vectors and record their distances.

    Each MPI rank builds only its assigned models. Rank zero checks the
    shared mask, data and precision, computes all 75 quadratic distances,
    and writes the score record and figure into the run folder.

    Arguments:
      project = survey project folder.
      label   = key in accuracy_run.CASES.
      run     = isolated test run folder.
      comm    = MPI communicator, or None for one process.

    Returns:
      exit code 0 when all focused rows pass, otherwise 1.

    Raises:
      ValueError when the prepared rows or covariance differ.
    Side effects: rank zero writes records and a PNG inside the run folder.
    """
    # The N-model rows must share the Evaluate configuration used by focused points.
    rank = 0 if comm is None else comm.Get_rank()
    declarations = load_survey_settings(project=project)
    case, info, selected, folder = inputs(
        project=project,
        label=label,
        run=run,
    )
    # N-model points extend the broad sample without replacing the 25 focused rows.
    record = json.loads((folder / "nmodels75/points.json").read_text())
    if record["configuration_digest"] != digest(info):
        raise ValueError(f"{label} N-models rows use another Evaluate configuration")
    if len(record["points"]) != 75:
        raise ValueError(f"{label} N-models record needs 75 rows")
    extra = survey_points_and_blocks.draw_broad_points(
        info=info, seed=EXTRA_BROAD_SEED, count=25,
    )
    expected = selected["focused"] + selected["broad"] + extra
    if (record["points"] != expected or record["source"] != selected["source"]
            or record["groups"] != ["focused"] * 25 + ["broad"] * 50):
        raise ValueError(f"{label} N-models rows changed after preparation")
    ladder = settings(info=info, case=case)
    trials = {
        "ordinary": ladder["ordinary"],
        "finer": ladder["finer"],
    }
    rows, survey_identity, precision = distribute(
        comm=comm,
        project=project,
        case=case,
        info=info,
        trials=trials,
        points=record["points"],
        mode="scores",
    )
    if rank:
        return 0
    ordinary = np.stack([item["vector"] for item in rows["ordinary"]])
    finer = np.stack([item["vector"] for item in rows["finer"]])
    residual = ordinary - finer
    distances = np.einsum("ni,ij,nj->n", residual, precision, residual)
    if distances.shape != (75,) or not np.isfinite(distances).all():
        raise ValueError(f"{label} has missing or nonfinite N-models distances")
    if np.any(distances < 0):
        raise ValueError(f"{label} has a negative covariance distance")
    output = folder / "nmodels75"
    np.savez_compressed(
        file=output / "vectors.npz",
        ordinary=ordinary,
        finer=finer,
        precision=precision,
    )
    report = {
        "case": label,
        "survey": survey_identity,
        "points_digest": digest(record),
        "ordinary": trials["ordinary"],
        "finer": trials["finer"],
        "focused_limit": NMODELS_FOCUSED_LIMIT,
        "focused_passed": int(np.count_nonzero(distances[:25] < NMODELS_FOCUSED_LIMIT)),
        "broad_passed": int(np.count_nonzero(distances[25:] < NMODELS_FOCUSED_LIMIT)),
        "distances": distances.tolist(),
        "fisher_proposal_only": record["source"]["proposal_only"],
    }
    if declarations.get("block_diagnostics"):
        from shared_test_units.survey_points_and_blocks import breakdown

        report["blocks"] = breakdown(
            rows=rows,
            target="finer",
            precision=precision,
            totals={"ordinary": distances},
            focused_count=len(selected["focused"]),
        )
    save(output / "scores.json", report)
    draw_figure(
        project=project, label=label, selected=selected,
        record=record, info=info, output=output, distances=distances, trials=trials,
    )
    print(f"N-models {label}: focused {report['focused_passed']}/25, "
          f"broad {report['broad_passed']}/50 below {NMODELS_FOCUSED_LIMIT}")
    return 0 if report["focused_passed"] == 25 else 1


def draw_figure(
    project,  # project directory
    label,  # probe name
    selected,  # proposal center, names and covariance for the focused sample
    record,  # 75 points in measurement order
    info,  # resolved Evaluate input
    output,  # run-local folder
    distances,  # 25 focused and 50 broad scores
    trials,  # ordinary and finer numerical settings
):
    """Draw the measured scores and the region used to propose focused points."""
    # Contours use the proposal covariance restricted to the plotted cosmology plane.
    from shared_test_units.figures import random_models_triangle

    from shared_test_units.figures import _ellipse

    columns = [selected["names"].index(name) for name in ("omegam", "As_1e9")]
    center = np.asarray(selected["center"])[columns]
    covariance = np.asarray(selected["covariance"])[np.ix_(columns, columns)]
    panel = []
    for level in (0.95, 0.68):
        curve = _ellipse(center=center, covariance=covariance, probability=level)
        panel.append([curve.tolist()])
    label = f"{project.name} {label}   25 focused and 50 broad points"
    if record["source"]["proposal_only"]:
        label += "   Proposal contours"
    random_models_triangle(
        fisher_panel=panel,
        points=record["points"],
        deltas=distances,
        fiducial=info["sampler"]["evaluate"]["override"],
        path=output / "accuracy_nmodels75.png",
        limit=NMODELS_FOCUSED_LIMIT,
        colorbarlabel=r"$\Delta\chi^2$",
        focused=[True] * 25 + [False] * 50,
        label=label,
        data_path=output / "accuracy_nmodels75.txt",
        data_header=[
            f"ordinary={json.dumps(trials['ordinary'], sort_keys=True)}",
            f"finer={json.dumps(trials['finer'], sort_keys=True)}",
            f"fisher_proposal_only={record['source']['proposal_only']}",
        ],
    )


def nmodels_main():
    """Parse one run-local prepare or MPI measurement command.

    Arguments: none; values come from the command line.
    Returns: process exit status.
    Side effects: writes run-local records for the selected command.
    """

    # Parse the requested N-model stage before loading project models.
    parser = argparse.ArgumentParser(
        prog="survey_reporting.py nmodels",
        description="Measure the joint survey points against a refined prediction.",
    )
    parser.add_argument("step", choices=("prepare", "measure"))
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--mpi", action="store_true")
    args = parser.parse_args()

    # The run directory must already exist before preparing or measuring.
    project = args.project.resolve()
    run = args.run.resolve()
    if not run.is_dir():
        parser.error(f"{run} is not an existing test run")
    sys.path.insert(0, str(project / "interface"))
    if args.step == "prepare":
        if args.mpi:
            parser.error("prepare uses one process")
        prepare_nmodels(project=project, label=args.label, run=run)
        return 0

    # Create an MPI communicator only for the measurement stage.
    comm = None
    if args.mpi:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
    elif int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1")) > 1:
        parser.error("Use --mpi when launching several ranks")
    return measure(project=project, label=args.label, run=run, comm=comm)
