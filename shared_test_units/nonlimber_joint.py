"""The joint refinement of the non-Limber cap and the integration level.

When the MCMC non-Limber setting of a project's N-models example is
refined, does the error come from the cap (with its early exits) or from
the integration level? Every row compares two settings at the same point
with delta chi2 = (d_a - d_b)^T C^-1 (d_a - d_b). The candidate is the
MCMC setting read back from the initialized likelihood (MCMC_KEYS); the
reference is level REFERENCE_LEVEL at cap REFERENCE_CAP with both early
exits off and the MCMC radial boost. The rows (JOINT_ROWS): joint, cap
only, level only at either cap. The detail rows (detail_pairs) compare
higher caps and the doubled radial boost at the MCMC level.

The points are the 50 broad N-models points of the example and three
boundary points near the upper edge of the Omega_m prior. A project
gives its boundary points (an explicit list) or takes edge_points (a rule
on the broad points).

Every setting keeps the example's projection: the switches of
JointRefinement.projection (low-rank gg, Limber-only gg or gs) are read
back and required, never changed. A setting changes only the integration
level, the cap lmax_nonlimber, the two early-exit tolerances and the
radial boost nonlimber_accuracyboost.

A project binds the study with a thin driver,
projects/<project>/tests/data_vector/nonlimber_joint_refinement.py:

    study = JointRefinement(project=..., probe=..., space=...,
                            sizes_getter=..., blocks=..., split=...,
                            projection=...)
    sys.exit(main(u=u, study=study, script=__file__))

Outputs in --output-dir (default chains/nonlimber_joint_refinement/ of
the project): nonlimber_cap_reference.json, .npz (the detail vectors and
the precision) and .txt (the tables). The level-REFERENCE_LEVEL vectors
go to the reference store (--recompute-references computes them again;
--reuse-rows-from OLD_TABLE reuses the rows a new table keeps).
--dry-run runs the configuration, initialization and A/B/A checks, times
one evaluation of every setting, prints the plan and writes nothing.
"""

import argparse
from copy import deepcopy
from ctypes import CDLL
from dataclasses import dataclass
import hashlib
import json
import os
import sys
import time
import traceback

import numpy as np


# The likelihood keys of the MCMC setting, read back from the initialized
# likelihood: the candidate takes its level, cap, exits and radial boost;
# the projection switches are checked against JointRefinement.projection.
MCMC_KEYS = (
    "integration_accuracy",
    "accuracyboost",
    "lmax_nonlimber",
    "nonlimber_tolerance_gg",
    "nonlimber_tolerance_gs",
    "nonlimber_accuracyboost",
    "nonlimber_lowrank_gg",
    "adopt_limber_gg",
    "adopt_limber_gs",
)
# The reference refines the level and the cap together: level 7 lies far
# above every MCMC level of the projects (0 or 1), and cap 400 above every
# MCMC cap (150 or 225), with both early exits off. The cap-only row uses
# the same level.
REFERENCE_LEVEL = 7
REFERENCE_CAP = 400
# The higher caps of the detail rows, at the MCMC level with both exits
# off, up to the stability cap 600 of the non-Limber settings scan.
# setting_names and detail_pairs need three caps with REFERENCE_CAP first
# (resolve_settings checks it); every cap must exceed the MCMC cap.
DETAIL_CAPS = (400, 500, 600)

# The physics every configuration this run reads must have (golden rule 13
# of the Cocoa maintenance rules): HMCode2020 nonlinear power and N_eff =
# 3.046. CAMB numerical controls follow the final working example.
REQUIRED_CAMB_PHYSICS = {
    "halofit_version": "mead2020",
    "nnu": 3.046,
    "standard_neutrino_neff": 3.046,
}
# The class-yaml keys whose example value the configuration takes
# (read_shipped_values), as in the non-Limber settings scan.
SHIPPED_KEYS = (
    "lmax_nonlimber",
    "nonlimber_tolerance_gs",
    "nonlimber_tolerance_gg",
)

# The rows of the joint table: (score name, setting a, setting b), with
# the names of setting_names.
JOINT_ROWS = (
    ("joint", "candidate", "reference"),
    ("cap_only_at_level7", "level7_mcmc_cap", "reference"),
    ("level_only_at_mcmc_cap", "candidate", "level7_mcmc_cap"),
    ("level_only_at_reference_cap", "mcmc_level_reference_cap", "reference"),
)

# The default boundary rule (edge_points): the Omega_m of the three
# boundary points; None stands for the upper edge of the Omega_m prior.
# The third point also moves n_s just inside the upper edge 1.04 of the
# analysis box. Omega_m and n_s do not enter the amplitude cut on
# A_s b_i^2, so the points stay inside every prior (main checks it).
BOUNDARY_OMEGAM = (0.473, 0.474, None)
BOUNDARY_NS = (None, None, 1.0399)

# The record files, in --output-dir.
RECORD_NAME = "nonlimber_cap_reference"
# The producer named in the records, relative to the project folder, and
# this module, relative to the Cocoa folder.
PRODUCER = "tests/data_vector/nonlimber_joint_refinement.py"
SHARED_MODULE = ("external_modules/code/cosmolike_core/shared_test_units/"
                 "nonlimber_joint.py")


@dataclass(frozen=True)
class JointRefinement:
    """Project inputs of the joint refinement.

    Fields:
      project      = the project folder name, e.g. "lsst_y1" (records).
      probe        = the probe of the N-models example, e.g. "3x2pt".
      space        = "real" or "fourier", the space of the scored vector.
      sizes_getter = name of the interface function returning the block
                     sizes of the masked vector, in vector order.
      blocks       = the block names, one per size (survey_blocks names:
                     ss, gs, gg, gk, ks, kk).
      split        = the blocks scored one by one in the detail rows; the
                     other blocks must not change in any detail pair.
      projection   = {likelihood key: value} the example must run: the
                     low-rank and Limber-only switches.
      extra_keys   = likelihood keys read back and recorded in addition to
                     MCMC_KEYS (for example the low-rank rank and cap).
      boundary     = function (info, points, held) returning the boundary
                     points; None takes edge_points.
      boundary_text = how the boundary points are made, for the records.
      notes        = lines the records add about the project's projection.
    """

    project: str
    probe: str
    space: str
    sizes_getter: str
    blocks: tuple
    split: tuple
    projection: dict
    extra_keys: tuple = ()
    boundary: object = None
    boundary_text: str = ""
    notes: tuple = ()


# ---- the project bindings ---------------------------------------------------
#
# The functions of this block are the only place the study meets the
# project's test harness (u, its tests/cocoa_test_utils.py). They read the
# example as the N-models check and the non-Limber settings scan read it.


def sha256_of_file(path):
    """Return the SHA-256 digest of a file, so the record names its points.

    Arguments:
      path = the file to fingerprint.

    Returns:
      the hexadecimal digest string.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        # read in 1 MB pieces; an empty piece means the end of the file
        piece = stream.read(1 << 20)
        while 0 < len(piece):
            digest.update(piece)
            piece = stream.read(1 << 20)
    return digest.hexdigest()


def read_shipped_values(
    u,  # the project's cocoa_test_utils module
    likelihood_name,  # the Cobaya likelihood name, e.g. "lsst_y1.combo_3x2pt"
    example,  # the EXAMPLES key of the N-models check
):
    """Read the cap and tolerances of the example under test.

    The class yaml gives every key of SHIPPED_KEYS; the example yaml
    replaces the ones it states.

    Arguments:
      u               = the project's cocoa_test_utils module.
      likelihood_name = the Cobaya likelihood name; its class yaml is
                        likelihood/<text after the last dot>.yaml.
      example         = the EXAMPLES key of the N-models check.

    Returns:
      {key: value} for SHIPPED_KEYS.

    Raises:
      KeyError naming a key the class yaml does not declare.
    """
    from cobaya.yaml import yaml_load_file

    # "lsst_y1.combo_3x2pt" -> "combo_3x2pt": the text after the last dot
    module_name = likelihood_name.split(".")[-1]
    path = os.path.join(
        os.path.dirname(u.TESTS_DIR),
        "likelihood",
        module_name + ".yaml",
    )
    declared = yaml_load_file(path)
    values = {}
    for key in SHIPPED_KEYS:
        if key not in declared:
            raise KeyError(
                f"{path} does not declare {key}; every class yaml states "
                "every CosmoLike option its likelihood reads",
            )
        values[key] = declared[key]
    source_path = os.path.join(os.path.dirname(u.TESTS_DIR),
                               u.EXAMPLES[example]["provenance"])
    source = yaml_load_file(source_path)["likelihood"][likelihood_name] or {}
    for key in SHIPPED_KEYS:
        if key in source:
            values[key] = source[key]
    return values


def load_inputs(u):
    """Load the N-models example configuration and its broad points.

    The configuration is the one the N-random-models check builds its
    ordinary model from: the example yaml as its samplers run it (in a test
    run, the run's working copy). The points are the broad N-models points:
    the pinned point table when the harness has one (NMODELS_POINT_TABLES),
    else the seeded draws from the example prior (nmodels_draw).

    Arguments:
      u = the project's cocoa_test_utils module.

    Returns:
      dict with
        "example"        = the EXAMPLES key of the N-models check;
        "info"           = the Cobaya input dictionary;
        "likelihood"     = the likelihood name, e.g. "lsst_y1.combo_3x2pt";
        "configuration"  = the configuration file, relative to the project;
        "archive"        = the point table, relative to the project, or None
                           when the points are prior draws;
        "archive_sha256" = the table's SHA-256 digest, or None;
        "points"         = list of {sampled name: value} dictionaries;
        "held"           = boolean array (n_points,), True for a held point.

    Raises:
      ValueError when the harness does not run the current-prior N-models
      check (NMODELS_CURRENT_PRIOR).
    """
    from shared_test_units.baseline_yamls import stable_path, tests_path
    from shared_test_units.suites import nmodels_current_info, nmodels_draw

    if not getattr(u, "NMODELS_CURRENT_PRIOR", False):
        raise ValueError("the joint refinement reads the current-prior N-models "
                         "example; the harness does not set NMODELS_CURRENT_PRIOR")
    # NMODELS_EXAMPLES holds (example key, display label) pairs; the
    # N-models check of every project scans one example
    example = u.NMODELS_EXAMPLES[0][0]
    likelihood_name = u.EXAMPLES[example]["likelihood"]
    # the example yaml with every Cobaya default filled in; the second
    # return value (the evaluate point) is not needed here
    info, unused_fiducial = nmodels_current_info(
        u=u,
        example=example,
        high_accuracy=False,
    )
    # the committed name of the yaml (a run's working copy is labelled as
    # its baseline yaml), so the record does not name a job folder;
    # realpath: stable_path resolves symbolic links
    project_dir = os.path.realpath(os.path.dirname(u.TESTS_DIR))
    configuration = os.path.relpath(
        stable_path(os.path.join(project_dir, u.EXAMPLES[example]["provenance"])),
        project_dir,
    )
    # A YAML can spell the same CAMB range as 10 or 10.0. The stored
    # references use the float spelling. Preserve the chosen value.
    camb = info["theory"]["camb"]["extra_args"]
    if type(camb.get("kmax")) is int:
        camb["kmax"] = float(camb["kmax"])
    shipped = read_shipped_values(
        u=u,
        likelihood_name=likelihood_name,
        example=example,
    )
    for key, value in shipped.items():
        if info["likelihood"][likelihood_name][key] != value:
            raise ValueError(f"The resolved {key} differs from {configuration}")
    points, held = nmodels_draw(
        u=u,
        example=example,
    )
    archive = None
    archive_sha256 = None
    table = getattr(u, "NMODELS_POINT_TABLES", {}).get(example)
    if table is not None:
        # each table entry is (file name, pin); nmodels_draw verified the pin
        table_name, unused_pin = table
        path = tests_path(u, table_name)
        archive = os.path.join("tests", table_name)
        archive_sha256 = sha256_of_file(path)
    return {
        "example": example,
        "info": info,
        "likelihood": likelihood_name,
        "configuration": configuration,
        "archive": archive,
        "archive_sha256": archive_sha256,
        "points": points,
        "held": np.asarray(held, dtype=bool),
    }


# Each record describes the resolved example, including the grids that
# Stage 2 selects after the radial boost. Include all local multipliers
# present in this likelihood, even for blocks outside the probe split.
GRID_KEYS = (
    "internal_accuracyboost", "pk_z_refinement", "pk_k_refinement",
    "fastpt_refinement", "lensing_efficiency_refinement",
    "nonlimber_zmax", "nonlimber_lowrank_rank", "nonlimber_lowrank_lmax",
    "lmax", "kmax_boltzmann",
)


def joint_inputs(
    study,  # survey and projection declaration
    inputs,  # resolved run configuration from load_inputs
    points,  # complete broad and boundary coordinates in row order
    groups,  # held, drawn or targeted for each row
    cocoa_root,  # checkout root, removed from path-dependent settings
):
    """Identify one numerical experiment across run folders and MPI layouts.

    Arguments:
      study      = survey projection and block choices.
      inputs     = resolved example as read by the N-models check.
      points     = sampled and boundary coordinates in evaluation order.
      groups     = each point's role in the comparison.
      cocoa_root = local checkout prefix to remove from paths.

    Returns:
      The numerical settings and digests of the model and ordered points.

    Raises:
      ValueError if the example uses a different projection.
    """
    from . import reference_store

    info = inputs["info"]
    native = info["likelihood"][inputs["likelihood"]]
    keys = list(MCMC_KEYS) + list(study.extra_keys)
    for key in native:
        if key in GRID_KEYS or key.startswith("integration_accuracy_"):
            if key not in keys:
                keys.append(key)
    controls = {key: native[key] for key in keys}
    for key, value in study.projection.items():
        if controls[key] != value:
            raise ValueError(f"{study.project} needs {key}={value} for this projection study")

    return {
        "project": study.project,
        "example": inputs["example"],
        "likelihood": inputs["likelihood"],
        "controls": controls,
        "likelihood_sha256": reference_store.canonical_digest(
            reference_store.portable(value=native, cocoa_root=cocoa_root)
        ),
        "camb_sha256": reference_store.canonical_digest(
            reference_store.portable(
                value=info["theory"]["camb"]["extra_args"],
                cocoa_root=cocoa_root,
            )
        ),
        "physics_sha256": reference_store.physics_digest(info=info, cocoa_root=cocoa_root),
        "points_sha256": reference_store.points_digest(points=points),
        "groups_sha256": reference_store.canonical_digest(groups),
    }


def check_record(
    output_dir,  # directory of the three saved records
    expected,  # identity computed from the current run's resolved inputs
    camb,  # required CAMB settings from the final working example
):
    """Check the saved comparison without evaluating the model.

    Arguments:
      output_dir = folder containing the joint JSON, text and vector files.
      expected   = joint_inputs for the current working copies.
      camb       = checked CAMB physics and numerical controls.

    Returns:
      None when the inputs, readbacks and companion files agree.

    Raises:
      OSError for a missing file, ValueError for changed inputs or output,
      and KeyError for an incomplete record.
    """
    base = os.path.join(output_dir, RECORD_NAME)
    with open(base + ".json", encoding="utf-8") as stream:
        record = json.load(stream)
    saved = record["sources"].get("joint_inputs")
    if saved != expected:
        if not isinstance(saved, dict):
            raise ValueError("joint record predates final-setting verification")
        changed = [key for key in expected if saved.get(key) != expected[key]]
        raise ValueError("joint inputs changed: " + ", ".join(changed))

    from .reference_store import canonical_digest

    scores = record["joint_quadrature_and_cap"]["scores"]
    groups = [row["group"] for row in scores]
    if canonical_digest(groups) != expected["groups_sha256"]:
        raise ValueError("joint scores no longer cover the expected point groups")
    for index, row in enumerate(scores, start=1):
        if row["row"] != index:
            raise ValueError("joint scores are out of order")
        for label, _, _ in JOINT_ROWS:
            if not np.isfinite(row["scores"][label]):
                raise ValueError(f"nonfinite {label} score at joint row {index}")

    controls = expected["controls"]
    evaluated = resolve_settings(mcmc=controls)
    names = setting_names(mcmc=controls)
    settings = record["settings"]
    if settings["likelihood_read_back"] != controls:
        raise ValueError("joint likelihood readback differs from the final working YAML")
    if (settings["candidate"] != evaluated[names["candidate"]]
            or settings["reference"] != evaluated[names["reference"]]
            or settings["evaluated"] != evaluated):
        raise ValueError("joint candidate or refinement settings changed")
    for key, value in camb.items():
        if settings["camb"].get(key) != value:
            raise ValueError(f"joint CAMB setting {key} differs from the final working YAML")
    if settings["camb"].get("N_eff applied") != camb["nnu"]:
        raise ValueError("joint CAMB neutrino readback differs from the requested value")
    if record["score_vectors"]["sha256"] != sha256_of_file(base + ".npz"):
        raise ValueError("joint score vectors changed")
    if record["sources"]["table_sha256"] != sha256_of_file(base + ".txt"):
        raise ValueError("joint summary table changed")


def require_current_record(
    project,  # project root
    run,  # run folder supplied to the publisher
):
    """Check a completed joint step before publishing any part of a run.

    Harness imports bind example paths. Start a fresh interpreter with
    this run's paths, even if the publisher already imported its harness.

    Arguments:
      project = project whose records would be replaced.
      run     = folder of the run to publish.

    Returns:
      None when the record is current or the project has no joint study.

    Raises:
      ValueError for an unfinished, missing or stale comparison.
    """
    from pathlib import Path
    from .worker_process import run_worker

    project = Path(project).resolve()
    run = Path(run).resolve()
    driver = project / "tests/data_vector/nonlimber_joint_refinement.py"
    if not driver.is_file():
        return
    progress = run / "progress.txt"
    completed = False
    if progress.is_file():
        for line in progress.read_text().splitlines():
            words = line.split()
            if words and words[0] == "nonlimber_joint":
                completed = words == ["nonlimber_joint", "1"]
    if not completed:
        raise ValueError(f"Joint refinement did not finish. Resume the run with --resume {run}")
    env = dict(os.environ)
    env["COCOA_TEST_YAMLS"] = str(run / "yamls")
    env["COCOA_TEST_RUN"] = str(run)
    env["COBAYA_NOMPI"] = "1"
    command = [
        sys.executable,
        str(Path(__file__).with_name("rank_entry.py")),
        str(driver),
        "--check-record",
        "--output-dir",
        str(run / "tests/data_vector/figures"),
    ]
    result = run_worker(
        args=command,
        env=env,
        cwd=project.parents[1],
        capture_output=True,
        text=True,
    )
    if result.returncode:
        detail = (result.stderr or result.stdout).strip().splitlines()
        reason = detail[-1] if detail else "no verification result"
        raise ValueError(f"Cannot publish: {reason}. Resume the run with --resume {run}")


def check_camb_physics(
    u,  # the project's cocoa_test_utils module
    info,  # the Cobaya input dictionary the model is built from
    configuration,  # its file name, for the error message
):
    """Refuse a configuration off the current physics standard.

    Golden rule 13: every configuration a long run reads is checked before
    the run starts. The CAMB block must state HMCode2020 and N_eff = 3.046
    explicitly; a missing key is an error, never replaced by CAMB's default.

    Arguments:
      u             = the project's cocoa_test_utils module.
      info          = the Cobaya input dictionary the model is built from.
      configuration = its file name, for the error message.

    Returns:
      dict {key: value} of the checked CAMB settings, for the record.

    Raises:
      ValueError naming the key, its value and the required value.
    """
    extra_args = info["theory"]["camb"]["extra_args"]
    checked = {}
    for key, required in REQUIRED_CAMB_PHYSICS.items():
        if key not in extra_args:
            raise ValueError(
                f"{configuration}: the CAMB extra_args do not state {key}; "
                f"the run requires {key}: {required} written explicitly",
            )
        if extra_args[key] != required:
            raise ValueError(
                f"{configuration}: CAMB {key} = {extra_args[key]!r}, the run "
                f"requires {required!r}; move the configuration to the "
                "current physics before running",
            )
        checked[key] = extra_args[key]
    for key in ("AccuracyBoost", "k_per_logint", "kmax"):
        value = extra_args.get(key)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not np.isfinite(value) or value < 0
                or (value == 0 and key != "k_per_logint")):
            raise ValueError(f"{configuration}: invalid or missing CAMB {key}")
        if key == "k_per_logint" and int(value) != value:
            raise ValueError(f"{configuration}: CAMB k_per_logint must be an integer")
        checked[key] = value
    return checked


def vector_reader(u):
    """Return what the study needs to read and score the data vector.

    Arguments:
      u = the project's cocoa_test_utils module.

    Returns:
      (ci, read_vector, precision, space): the compiled interface; a
      zero-argument function returning the masked theory vector (masked
      entries 0) of the state loaded in cosmolike; the (n, n) masked
      inverse covariance; "real" or "fourier".
    """
    # _interface imports the project's compiled interface; _masked_vector_fn
    # returns the function that reads the masked theory vector the likelihood
    # scores; _native_space says whether that vector is in real or Fourier
    # space. They are the functions the N-random-models check uses.
    from shared_test_units.projection_suites import (
        _interface,
        _masked_vector_fn,
        _native_space,
    )

    ci = _interface(u)
    read_vector = _masked_vector_fn(u, ci)
    precision = np.array(ci.get_inv_cov_masked(), dtype="float64")
    space = _native_space(u, ci)
    return ci, read_vector, precision, space


# ---- the points --------------------------------------------------------------


def edge_points(
    info,  # the Cobaya input dictionary (the Omega_m prior)
    points,  # the broad points, {parameter: value} each
    held,  # per point, True for a held draw
):
    """Return the three boundary points of BOUNDARY_OMEGAM and BOUNDARY_NS.

    The rule: the three drawn (not held) broad points with the largest
    Omega_m (ties: the earlier row), with Omega_m moved to
    BOUNDARY_OMEGAM (None: the upper edge of the omegam prior of info) and
    n_s to BOUNDARY_NS where it is not None.

    Arguments:
      info   = the Cobaya input dictionary.
      points = the broad points of the N-models table, in order.
      held   = per point, True for a held draw.

    Returns:
      a list of three {parameter: value} dicts.
    """
    edge = float(info["params"]["omegam"]["prior"]["max"])
    # the key (-Omega_m, row) sorts by decreasing Omega_m, ties by the
    # earlier row
    drawn = []
    for index, point in enumerate(points):
        if not held[index]:
            drawn.append((-float(point["omegam"]), index))
    drawn.sort()
    boundary = []
    for slot, (unused_key, index) in enumerate(drawn[:len(BOUNDARY_OMEGAM)]):
        point = dict(points[index])
        point["omegam"] = edge
        if BOUNDARY_OMEGAM[slot] is not None:
            point["omegam"] = BOUNDARY_OMEGAM[slot]
        if BOUNDARY_NS[slot] is not None:
            point["ns"] = BOUNDARY_NS[slot]
        boundary.append(point)
    return boundary


def edge_points_text():
    """Return the record text of edge_points, built from its constants.

    Returns:
      one sentence naming the rule, BOUNDARY_OMEGAM and BOUNDARY_NS.
    """
    omegam = []
    for value in BOUNDARY_OMEGAM:
        if value is None:
            omegam.append("the upper edge of its prior")
        else:
            omegam.append(f"{value:g}")
    moved = []
    for slot, value in enumerate(BOUNDARY_NS):
        if value is not None:
            moved.append(f"point {slot + 1} also at n_s = {value:g}")
    return (f"the {len(BOUNDARY_OMEGAM)} drawn broad points with the largest "
            f"Omega_m, moved to Omega_m = {', '.join(omegam[:-1])} and "
            f"{omegam[-1]}; {', '.join(moved)} (edge_points of "
            "shared_test_units/nonlimber_joint.py)")


# ---- the settings ------------------------------------------------------------


def setting_names(mcmc):
    """Return the names of the evaluated settings, by role.

    The names give the vector keys of the npz (row<N>_<name>): bB_cL is
    radial boost B (b1 = the MCMC boost, b2 = twice it) at cap L and the
    MCMC level; l7_ adds level 7.

    Arguments:
      mcmc = the read-back MCMC values (the keys of MCMC_KEYS).

    Returns:
      {role: name} with roles "candidate", "reference", "level7_mcmc_cap",
      "mcmc_level_reference_cap".
    """
    cap = int(mcmc["lmax_nonlimber"])
    return {
        "candidate": f"b1_c{cap}",
        "reference": f"l{REFERENCE_LEVEL}_b1_c{REFERENCE_CAP}",
        "level7_mcmc_cap": f"l{REFERENCE_LEVEL}_b1_c{cap}",
        "mcmc_level_reference_cap": f"b1_c{REFERENCE_CAP}",
    }


def resolve_settings(mcmc):
    """Build every evaluated setting from the read-back MCMC values.

    The settings, in order: the MCMC setting (the candidate); the caps of
    DETAIL_CAPS with both exits off at the MCMC level and boost; the first
    and last of those caps at twice the MCMC boost; level REFERENCE_LEVEL at
    the MCMC cap with the MCMC exits; and the reference, level
    REFERENCE_LEVEL at REFERENCE_CAP with both exits off. Every setting
    keeps the MCMC radial boost but the two doubled ones.

    Arguments:
      mcmc = the read-back MCMC values (the keys of MCMC_KEYS).

    Returns:
      {name: {"level", "cap", "gg_tol", "gs_tol", "boost"}} in that order.

    Raises:
      ValueError when a cap of DETAIL_CAPS does not exceed the MCMC cap.
    """
    level = int(mcmc["integration_accuracy"])
    cap = int(mcmc["lmax_nonlimber"])
    gg_tol = float(mcmc["nonlimber_tolerance_gg"])
    gs_tol = float(mcmc["nonlimber_tolerance_gs"])
    boost = float(mcmc["nonlimber_accuracyboost"])
    if 3 != len(DETAIL_CAPS) or REFERENCE_CAP != DETAIL_CAPS[0]:
        raise ValueError(f"DETAIL_CAPS {DETAIL_CAPS} must hold three caps, the first "
                         f"REFERENCE_CAP {REFERENCE_CAP}: setting_names and "
                         "detail_pairs name the settings that way")
    for higher in DETAIL_CAPS:
        if higher <= cap:
            raise ValueError(f"detail cap {higher} does not exceed the MCMC cap {cap}")
    settings = {}
    settings[f"b1_c{cap}"] = {
        "level": level,
        "cap": cap,
        "gg_tol": gg_tol,
        "gs_tol": gs_tol,
        "boost": boost,
    }
    for higher in DETAIL_CAPS:
        settings[f"b1_c{higher}"] = {
            "level": level,
            "cap": higher,
            "gg_tol": 0.0,
            "gs_tol": 0.0,
            "boost": boost,
        }
    for higher in (DETAIL_CAPS[0], DETAIL_CAPS[-1]):
        settings[f"b2_c{higher}"] = {
            "level": level,
            "cap": higher,
            "gg_tol": 0.0,
            "gs_tol": 0.0,
            "boost": 2.0 * boost,
        }
    settings[f"l{REFERENCE_LEVEL}_b1_c{cap}"] = {
        "level": REFERENCE_LEVEL,
        "cap": cap,
        "gg_tol": gg_tol,
        "gs_tol": gs_tol,
        "boost": boost,
    }
    settings[f"l{REFERENCE_LEVEL}_b1_c{REFERENCE_CAP}"] = {
        "level": REFERENCE_LEVEL,
        "cap": REFERENCE_CAP,
        "gg_tol": 0.0,
        "gs_tol": 0.0,
        "boost": boost,
    }
    return settings


def detail_pairs(mcmc):
    """Return the pairs of the detail rows, all at the MCMC level.

    The MCMC setting against each higher cap, consecutive higher caps,
    the first against the last higher cap, and the doubled boost against
    its own cap and against the MCMC setting.

    Arguments:
      mcmc = the read-back MCMC values.

    Returns:
      tuple of (setting a, setting b) names.
    """
    cap = int(mcmc["lmax_nonlimber"])
    first = DETAIL_CAPS[0]
    middle = DETAIL_CAPS[1]
    last = DETAIL_CAPS[-1]
    return (
        (f"b1_c{cap}", f"b1_c{first}"),
        (f"b1_c{cap}", f"b1_c{middle}"),
        (f"b1_c{cap}", f"b1_c{last}"),
        (f"b1_c{first}", f"b1_c{middle}"),
        (f"b1_c{middle}", f"b1_c{last}"),
        (f"b1_c{first}", f"b1_c{last}"),
        (f"b1_c{cap}", f"b2_c{last}"),
        (f"b1_c{first}", f"b2_c{first}"),
        (f"b1_c{last}", f"b2_c{last}"),
        (f"b2_c{first}", f"b2_c{last}"),
    )


def stored_names(mcmc):
    """Return the settings kept in the reference store: the two at level 7.

    Arguments:
      mcmc = the read-back MCMC values.

    Returns:
      (level 7 at the MCMC cap, the reference), two setting names.
    """
    names = setting_names(mcmc=mcmc)
    return (names["level7_mcmc_cap"], names["reference"])


def apply_setting(
    ci,  # the project's compiled interface
    like,  # the initialized likelihood (its accuracyboost and multipliers)
    setting,  # one value of resolve_settings
):
    """Send one setting to cosmolike; the cap goes last (new table nonce).

    init_accuracy_boost gets the likelihood's accuracyboost, the setting's
    level and every probe multiplier the likelihood reads, with the same
    default 1.0 the likelihood uses when its yaml has no such key.

    Arguments:
      ci      = the project's compiled interface.
      like    = the initialized likelihood.
      setting = {"level", "cap", "gg_tol", "gs_tol", "boost"}.

    Returns:
      nothing; cosmolike's global settings change.
    """
    ci.init_accuracy_boost(
        accuracy_boost=like.accuracyboost,
        integration_accuracy=int(setting["level"]),
        integration_accuracy_ss=getattr(like, "integration_accuracy_ss", 1.0),
        integration_accuracy_gs=getattr(like, "integration_accuracy_gs", 1.0),
        integration_accuracy_gg=getattr(like, "integration_accuracy_gg", 1.0),
        integration_accuracy_gk=getattr(like, "integration_accuracy_gk", 1.0),
        integration_accuracy_ks=getattr(like, "integration_accuracy_ks", 1.0),
        integration_accuracy_kk=getattr(like, "integration_accuracy_kk", 1.0),
        integration_accuracy_cg=getattr(like, "integration_accuracy_cg", 1.0),
        integration_accuracy_cc=getattr(like, "integration_accuracy_cc", 1.0),
        integration_accuracy_cs=getattr(like, "integration_accuracy_cs", 1.0),
        integration_accuracy_n=getattr(like, "integration_accuracy_n", 1.0),
    )
    ci.init_nonlimber_accuracy_boost(nonlimber_boost=setting["boost"])
    ci.init_nonlimber_tolerance(
        gg_tol=setting["gg_tol"],
        gs_tol=setting["gs_tol"],
    )
    ci.init_lmax_nonlimber(lmax=setting["cap"])


def vector_of(
    ci,  # the project's compiled interface
    like,  # the initialized likelihood
    read_vector,  # zero-argument function returning the masked theory vector
    setting,  # one value of resolve_settings
):
    """Apply one setting and return the data vector of the loaded point.

    Arguments:
      ci, like    = as in apply_setting.
      read_vector = zero-argument function returning the masked theory vector of
                    the state loaded in cosmolike.
      setting     = {"level", "cap", "gg_tol", "gs_tol", "boost"}.

    Returns:
      float64 array (n_data,), masked entries 0.

    Raises:
      AssertionError when the vector has a non-finite entry.
    """
    apply_setting(
        ci=ci,
        like=like,
        setting=setting,
    )
    vector = np.array(read_vector(), dtype="float64")
    if not np.isfinite(vector).all():
        raise AssertionError(f"setting {setting}: non-finite data vector")
    return vector


# ---- the checks --------------------------------------------------------------


def check_initialization(
    u,  # the project's cocoa_test_utils module
    model,  # the Cobaya model of the example
    ci,  # the project's compiled interface
    like,  # the initialized likelihood
    read_vector,  # zero-argument function returning the masked theory vector
    point,  # {sampled name: value}, the first point of the process
    production,  # the MCMC setting (resolve_settings form)
):
    """Compare the likelihood's own initialization with the setter path.

    The likelihood sends its accuracy settings to cosmolike only when it
    initializes. The point is evaluated before any setter call, so its
    vector comes from that initialization; the MCMC setting sent through
    the setters must then give the same vector bit for bit. Every other
    check of this study compares the setter path with itself.

    Arguments:
      u                      = the project's cocoa_test_utils module.
      model, ci, like, read_vector = the model and its interface.
      point                  = the first point of the process.
      production             = the MCMC setting.

    Returns:
      the record line of the check.

    Raises:
      AssertionError when the two vectors differ in any bit.
    """
    u.evaluate_chi2(model, point)
    initialized = np.array(read_vector(), dtype="float64")
    through_setters = vector_of(
        ci=ci,
        like=like,
        read_vector=read_vector,
        setting=production,
    )
    if not np.array_equal(initialized, through_setters):
        largest = float(np.max(np.abs(initialized - through_setters)))
        raise AssertionError(
            "the MCMC setting sent through the setters gives another vector than "
            f"the likelihood's initialization (largest difference {largest:.3e}): "
            "the setter path does not reproduce the likelihood",
        )
    return ("initialization at the first point: the likelihood's own vector and "
            "the setter path at the MCMC setting are identical bit for bit")


def check_leftover_state(
    ci,  # the project's compiled interface
    like,  # the initialized likelihood
    read_vector,  # zero-argument function returning the masked theory vector
    settings,  # the resolve_settings dictionary
    names,  # the setting_names dictionary
):
    """Candidate, reference, candidate (A/B/A) at the loaded point.

    Arguments:
      ci, like, read_vector = the interface of the model.
      settings              = the resolve_settings dictionary.
      names                 = the setting_names dictionary.

    Returns:
      the record line of the check.

    Raises:
      AssertionError when the two candidate vectors differ in any bit, or
      when the reference equals them (the setters changed nothing).
    """
    vectors = []
    for role in ("candidate", "reference", "candidate"):
        vector = vector_of(
            ci=ci,
            like=like,
            read_vector=read_vector,
            setting=settings[names[role]],
        )
        vectors.append(vector)
    if np.array_equal(vectors[0], vectors[1]):
        raise AssertionError("the reference gave the candidate vector bit for bit: "
                             "the setters did not reach cosmolike")
    if not np.array_equal(vectors[0], vectors[2]):
        raise AssertionError("A/B/A: the candidate after the reference differs from "
                             "the first candidate vector: a cached table kept the "
                             "reference setting")
    return ("A/B/A at the first point: candidate, reference, candidate; the two "
            "candidate vectors are identical bit for bit")


def applied_physics(
    model,  # the Cobaya model, after one evaluation
    ci,  # the project's compiled interface
    threads,  # the OpenMP threads OMP_NUM_THREADS asks for
):
    """Return the N_eff CAMB applied, after checking cosmolike's threads.

    Arguments:
      model   = the Cobaya model, after one evaluation.
      ci      = the project's compiled interface.
      threads = the OpenMP thread count of the run.

    Returns:
      N_eff of CAMB's transfer parameters, rounded to 6 decimals.

    Raises:
      AssertionError when cosmolike runs another OpenMP thread count.
    """
    # CDLL opens the library already loaded, so this is the OpenMP team in use
    native = CDLL(ci.__file__).omp_get_max_threads()
    if native != threads:
        raise AssertionError(f"cosmolike runs {native} OpenMP threads, "
                             f"OMP_NUM_THREADS asks {threads}")
    # the first return value (CAMB's results) is not needed
    unused_results, transfer = model.theory["camb.transfers"].get_CAMB_transfers()
    return round(float(transfer.Params.N_eff), 6)


def scan_point(
    u,  # the project's cocoa_test_utils module
    model,  # the Cobaya model of the example
    ci,  # the project's compiled interface
    like,  # the initialized likelihood
    read_vector,  # zero-argument function returning the masked theory vector
    point,  # {sampled name: value}
    settings,  # the resolve_settings dictionary
    candidate,  # the name of the MCMC setting
    stored,  # {name: stored vector of this point} for the stored settings
):
    """Evaluate one point with Cobaya once, then every setting without CAMB.

    Arguments:
      u                           = the project's cocoa_test_utils module.
      model, ci, like, read_vector = the model and its interface.
      point     = {sampled name: value}.
      settings  = the resolve_settings dictionary.
      candidate = the name of the MCMC setting.
      stored    = {name: float64 (n_data,)} of the settings found in the reference
                  store; they are not computed again.

    Returns:
      (vectors, seconds): {name: float64 (n_data,)} and {name: time of
      one data-vector computation [s], NaN when stored}.

    Raises:
      AssertionError when the MCMC setting, applied again after the
      point, does not give back the Cobaya vector bit for bit.
    """
    production = settings[candidate]
    apply_setting(
        ci=ci,
        like=like,
        setting=production,
    )
    u.evaluate_chi2(model, point)
    cobaya_vector = np.array(read_vector(), dtype="float64")
    vectors = {}
    seconds = {}
    for name in settings:
        if name in stored:
            vectors[name] = np.array(stored[name], dtype="float64")
            seconds[name] = np.nan
            continue
        start = time.perf_counter()
        vectors[name] = vector_of(
            ci=ci,
            like=like,
            read_vector=read_vector,
            setting=settings[name],
        )
        seconds[name] = time.perf_counter() - start
    returned = vector_of(
        ci=ci,
        like=like,
        read_vector=read_vector,
        setting=production,
    )
    if not np.array_equal(returned, cobaya_vector):
        raise AssertionError(f"the MCMC setting, applied again, gave another vector "
                             f"than the Cobaya evaluation at {point}")
    return vectors, seconds


# ---- the reference store -----------------------------------------------------


def reference_key(
    store,  # the reference-store context
    inputs,  # the return value of load_inputs
    points,  # the evaluated points, {sampled name: value} each
    setting,  # one value of resolve_settings
    name,  # the setting's name (stored_names)
):
    """Return the store key of one level-7 setting at the evaluated points.

    The key parts are those of the settings scan's reference: the resolved
    likelihood block (every class default filled) with the setting's
    level, cap, exits and boost, the CAMB extra_args, the points and the
    physics digest.

    Arguments:
      store   = the reference-store context.
      inputs  = the return value of load_inputs.
      points  = the evaluated points.
      setting = {"level", "cap", "gg_tol", "gs_tol", "boost"}.
      name    = the setting's name.

    Returns:
      the key of reference_store.reference_key.
    """
    from cobaya.input import update_info
    from shared_test_units import reference_store

    resolved = update_info(deepcopy(inputs["info"]))
    block = resolved["likelihood"][inputs["likelihood"]]
    block["integration_accuracy"] = setting["level"]
    block["lmax_nonlimber"] = setting["cap"]
    block["nonlimber_tolerance_gg"] = setting["gg_tol"]
    block["nonlimber_tolerance_gs"] = setting["gs_tol"]
    block["nonlimber_accuracyboost"] = setting["boost"]
    physics = reference_store.physics_digest(
        info=resolved,
        cocoa_root=store["cocoa_root"],
    )
    return reference_store.reference_key(
        context=store,
        name=(f"nonlimber_joint_refinement/{inputs['example']}/"
              f"{inputs['likelihood']}/{name}"),
        setting={
            "likelihood": block,
            "camb": resolved["theory"]["camb"]["extra_args"],
        },
        points=points,
        physics_sha256=physics,
    )


def look_up_references(
    u,  # the project's cocoa_test_utils module
    script,  # path of the project's driver (the store's producer)
    inputs,  # the return value of load_inputs
    points,  # the evaluated points
    settings,  # the resolve_settings dictionary
    stored_settings,  # the names of stored_names
    precision,  # (n_data, n_data) masked inverse covariance
    recompute,  # True: --recompute-references
    old_points=None,  # the points of an older table, or None
):
    """Open the store and look up the stored settings (rank 0 only).

    Arguments:
      u               = the project's cocoa_test_utils module.
      script          = path of the project's driver.
      inputs, points, settings = the inputs of the run.
      stored_settings = the names of the settings the store keeps.
      precision       = the masked inverse covariance of the model.
      recompute       = True turns every lookup into a miss.
      old_points      = with --reuse-rows-from, the points of the old table; a
                        missing entry then reuses the rows both tables share.

    Returns:
      (store, keys, stored, partial): the store context, {name: key},
      {name: entry or None} and {name: {row index: vector}} of the reused
      rows (empty without old_points).

    Raises:
      ValueError from reference_store.check_entry when a stored entry
      does not belong to this model's data.
    """
    from shared_test_units import reference_store

    store = reference_store.open_store(
        tests_dir=u.TESTS_DIR,
        producer=os.path.abspath(script),
        recompute=recompute,
    )
    keys = {}
    stored = {}
    partial = {}
    for name in stored_settings:
        keys[name] = reference_key(
            store=store,
            inputs=inputs,
            points=points,
            setting=settings[name],
            name=name,
        )
        stored[name] = reference_store.lookup(
            context=store,
            key=keys[name],
        )
        print(f"reference store, {name}: {keys[name]['reason']}", flush=True)
        if stored[name] is not None:
            reference_store.check_entry(
                entry=stored[name],
                precision=precision,
                mask=reference_store.mask_from_precision(precision=precision),
                count=len(points),
            )
        elif old_points is not None:
            old_key = reference_key(
                store=store,
                inputs=inputs,
                points=old_points,
                setting=settings[name],
                name=name,
            )
            reused = reference_store.reuse_rows(
                context=store,
                old_key=old_key,
                old_points=old_points,
                new_points=points,
            )
            if reused is not None:
                if (reused["precision_sha256"]
                        != reference_store.precision_digest(precision=precision)
                        or not np.array_equal(
                            reused["mask"],
                            reference_store.mask_from_precision(precision=precision))):
                    raise ValueError(f"{reused['file']} belongs to other data")
                partial[name] = reused["rows"]
            print(f"reference store, {name}: {len(partial.get(name, {}))} rows "
                  f"reused from the old points ({old_key['reason']})", flush=True)
    return store, keys, stored, partial


# ---- the scores and the records ----------------------------------------------


def block_masks(
    ci,  # the project's compiled interface
    study,  # the JointRefinement of the project
    n_data,  # length of the masked data vector
):
    """Return one boolean mask per block of the masked vector.

    The vector holds the blocks of study.blocks, in the sizes that the
    interface function study.sizes_getter returns.

    Arguments:
      ci     = the project's compiled interface.
      study  = the JointRefinement of the project.
      n_data = length of the masked data vector.

    Returns:
      {block name: boolean array (n_data,)}, True on the block's entries.

    Raises:
      AssertionError when the interface returns another number of blocks
      or sizes that do not add up to n_data.
    """
    sizes = []
    for size in getattr(ci, study.sizes_getter)():
        sizes.append(int(size))
    if len(study.blocks) != len(sizes) or sum(sizes) != n_data:
        raise AssertionError(f"block sizes {sizes} are not the {len(study.blocks)} "
                             f"blocks {study.blocks} adding up to the {n_data} "
                             "entries of the data vector")
    edges = np.cumsum([0] + sizes)
    masks = {}
    for index, block in enumerate(study.blocks):
        mask = np.zeros(n_data, dtype=bool)
        mask[edges[index]:edges[index + 1]] = True
        masks[block] = mask
    return masks


def split_score(
    difference,  # float64 (n_data,), the vector difference
    precision,  # (n_data, n_data) masked inverse covariance
    masks,  # {block: boolean (n_data,)} of the split blocks, in study order
):
    """Return {full, <block>..., cross}: full = sum of the blocks + cross.

    The identity holds when every block outside masks is unchanged
    (check_unsplit_blocks).

    Arguments:
      difference = the difference of two vectors of the same point.
      precision  = the masked inverse covariance.
      masks      = the block masks of the split blocks.

    Returns:
      dict of floats: the whole delta chi2, the diagonal term of each
      block (the blocks of the full precision) and the cross term, the
      sum over block pairs a < b of 2 d_a^T P d_b.
    """
    parts = {}
    for block, mask in masks.items():
        parts[block] = np.where(mask, difference, 0.0)
    score = {"full": float(difference @ precision @ difference)}
    for block in masks:
        score[block] = float(parts[block] @ precision @ parts[block])
    blocks = list(masks)
    cross = 0.0
    for first in range(len(blocks)):
        for second in range(first + 1, len(blocks)):
            cross += float(2.0 * parts[blocks[first]] @ precision
                           @ parts[blocks[second]])
    score["cross"] = cross
    return score


def check_unsplit_blocks(
    results,  # {point index: (vectors, seconds)} of every point
    pairs,  # the detail pairs
    masks,  # {block: boolean (n_data,)} of every block
    split,  # the split blocks
):
    """Check that no detail pair changes a block outside the split.

    Arguments:
      results = {point index: ({name: vector}, {name: seconds})}.
      pairs   = the detail pairs.
      masks   = the masks of every block.
      split   = the blocks the detail rows score one by one.

    Returns:
      the blocks some detail pair changes at some point, in vector order.

    Raises:
      AssertionError naming the block, the pair and the point when a
      block outside the split changes.
    """
    changed = []
    for block, mask in masks.items():
        for index in sorted(results):
            vectors = results[index][0]
            for a, b in pairs:
                if np.array_equal(vectors[a][mask], vectors[b][mask]):
                    continue
                if block not in split:
                    raise AssertionError(
                        f"the detail pair {a} / {b} changes the {block} block at "
                        f"row {index + 1}; add it to the split blocks")
                if block not in changed:
                    changed.append(block)
    return changed


def changed_blocks(
    results,  # {point index: (vectors, seconds)}
    pairs,  # (setting a, setting b) names
    masks,  # {block: boolean (n_data,)} of every block
):
    """Return the blocks any of the pairs changes at any point, in vector order.

    Arguments:
      results = {point index: ({name: vector}, {name: seconds})}.
      pairs   = the compared settings.
      masks   = the masks of every block.

    Returns:
      list of block names.
    """
    changed = []
    for block, mask in masks.items():
        for index in sorted(results):
            vectors = results[index][0]
            for a, b in pairs:
                if not np.array_equal(vectors[a][mask], vectors[b][mask]):
                    if block not in changed:
                        changed.append(block)
    return changed


def statistics(
    values,  # list of floats, one per point
    rows,  # the point indices (0-based) of the group
):
    """Return the largest value, its row and the median over some rows.

    Arguments:
      values = one float per point.
      rows   = the 0-based point indices of the group.

    Returns:
      {"max", "row" (one-based), "median"}.
    """
    column = []
    for index in rows:
        column.append(values[index])
    column = np.array(column)
    top = int(np.argmax(column))
    return {
        "max": float(column[top]),
        "row": int(rows[top]) + 1,
        "median": float(np.median(column)),
    }


def point_text(
    inputs,  # the return value of load_inputs
    groups,  # "drawn", "held" or "targeted" per point
):
    """Return the record text of the evaluated points.

    Arguments:
      inputs = the return value of load_inputs.
      groups = the group of every evaluated point.

    Returns:
      (broad, sample_label): the sentence naming the broad points and the
      table header of their column.
    """
    drawn = groups.count("drawn")
    held = groups.count("held")
    boundary = groups.count("targeted")
    broad = drawn + held
    source = (f"{inputs['archive']} (sha256 {inputs['archive_sha256']})")
    if inputs["archive"] is None:
        source = ("seeded draws from the example prior "
                  "(shared_test_units.common.draw_nmodels_prior_rows)")
    text = (f"{source}, {broad} broad points ({drawn} drawn, {held} held) + "
            f"{boundary} boundary points")
    label = f"{broad} broad"
    if 0 < held:
        label = f"{broad} broad and held"
    return text, label


def summarize(
    study,  # the JointRefinement of the project
    results,  # {point index: (vectors, seconds)} of every point
    inputs,  # the return value of load_inputs
    points,  # the evaluated points
    groups,  # "drawn", "held" or "targeted" per point
    settings,  # the resolve_settings dictionary
    names,  # the setting_names dictionary
    pairs,  # the detail pairs
    precision,  # (n_data, n_data) masked inverse covariance
    ci,  # the project's compiled interface (block_masks)
    store,  # the reference-store context
    keys,  # {name: store key} of the stored settings
    stored,  # {name: stored entry or None} of the stored settings
    context,  # dict of the record facts (camb_physics, recorded, ...)
):
    """Score the rows, store the references and write the three records.

    Arguments:
      study               = the JointRefinement of the project.
      results             = {point index: ({name: vector}, {name: seconds})}.
      inputs              = the return value of load_inputs.
      points, groups      = the evaluated points and their groups.
      settings, names     = the resolve_settings and setting_names dictionaries.
      pairs               = the detail pairs.
      precision           = the masked inverse covariance.
      ci                  = the project's compiled interface.
      store, keys, stored = the reference store, the keys of the stored settings
                            and their stored entries (None: computed now).
      context             = {"camb_physics", "recorded", "threads", "size",
                            "checks", "output_dir"}.

    Returns:
      nothing; the JSON, npz and text records are written and the text
      record is printed.
    """
    from shared_test_units import reference_store
    from shared_test_units.common import save_npz_deterministic

    n_points = len(points)
    candidate = names["candidate"]
    reference = names["reference"]
    # Step 1: the joint-table scores at every point.
    scores = {}
    for label, role_a, role_b in JOINT_ROWS:
        scores[label] = []
        for index in range(n_points):
            difference = (results[index][0][names[role_a]]
                          - results[index][0][names[role_b]])
            scores[label].append(float(difference @ precision @ difference))
    sample = []
    boundary = []
    for index in range(n_points):
        if "targeted" == groups[index]:
            boundary.append(index)
        else:
            sample.append(index)

    # Step 2: the stored references computed in this run enter the store.
    mask = reference_store.mask_from_precision(precision=precision)
    for name in keys:
        if stored[name] is None:
            rows = []
            for index in range(n_points):
                rows.append(results[index][0][name])
            reference_store.save(
                context=store,
                key=keys[name],
                vectors=np.vstack(rows),
                precision=precision,
                mask=mask,
            )

    # Step 3: the detail rows: the sample row with the largest joint delta
    # chi2, then the boundary rows; their vectors and split scores. No
    # detail pair may change a block outside the split, at any point.
    masks = block_masks(
        ci=ci,
        study=study,
        n_data=len(precision),
    )
    changed = check_unsplit_blocks(
        results=results,
        pairs=pairs,
        masks=masks,
        split=study.split,
    )
    level_changed = changed_blocks(
        results=results,
        pairs=(
            (candidate, names["level7_mcmc_cap"]),
            (names["mcmc_level_reference_cap"], reference),
        ),
        masks=masks,
    )
    split_masks = {}
    for block in study.split:
        split_masks[block] = masks[block]
    joint = []
    for index in sample:
        joint.append(scores["joint"][index])
    largest = sample[int(np.argmax(joint))]
    detail = [largest] + boundary
    stacked = []
    for index in detail:
        for name in settings:
            stacked.append(results[index][0][name])
    stacked = np.vstack(stacked)
    # coordinates where any two stored vectors differ; the omitted ones
    # carry identical predictions in every setting at every detail row
    retained = np.flatnonzero(np.any(stacked != stacked[0], axis=0))
    arrays = {
        "full_vector_indices": retained,
        "precision": precision[np.ix_(retained, retained)],
    }
    points_record = []
    for index in detail:
        split = {}
        for a, b in pairs:
            difference = results[index][0][a] - results[index][0][b]
            split[f"{a}__{b}"] = split_score(
                difference=difference,
                precision=precision,
                masks=split_masks,
            )
        for name in settings:
            arrays[f"row{index + 1}_{name}"] = results[index][0][name][retained]
        kind = "sample"
        if "targeted" == groups[index]:
            kind = "boundary"
        points_record.append({
            "one_based_row": index + 1,
            "kind": kind,
            "group": groups[index],
            "point": points[index],
            "scores": split,
        })
    output_dir = context["output_dir"]
    os.makedirs(output_dir, exist_ok=True)
    npz_path = os.path.join(output_dir, RECORD_NAME + ".npz")
    # fixed member times, so equal arrays give equal bytes and digest
    save_npz_deterministic(
        path=npz_path,
        arrays=arrays,
    )

    # Step 4: the JSON record.
    rows = []
    for index in range(n_points):
        row_scores = {}
        for label, unused_a, unused_b in JOINT_ROWS:
            row_scores[label] = scores[label][index]
        rows.append({
            "row": index + 1,
            "group": groups[index],
            "scores": row_scores,
        })
    sample_statistics = {}
    boundary_statistics = {}
    for label, unused_a, unused_b in JOINT_ROWS:
        sample_statistics[label] = statistics(
            values=scores[label],
            rows=sample,
        )
        boundary_statistics[label] = statistics(
            values=scores[label],
            rows=boundary,
        )
    precision_digest = hashlib.sha256(
        np.ascontiguousarray(precision).tobytes()).hexdigest()
    others = []
    for block in study.blocks:
        if block not in study.split:
            others.append(block)
    cross_parts = []
    for position in range(len(study.split)):
        for second in study.split[position + 1:]:
            cross_parts.append(f"2 d_{study.split[position]}^T P d_{second}")
    cross_text = " + ".join(cross_parts)
    boost = settings[candidate]["boost"]
    mcmc_cap = settings[candidate]["cap"]
    points_line, sample_label = point_text(
        inputs=inputs,
        groups=groups,
    )
    record = {
        "description": (
            f"Joint refinement of the non-Limber cap and the integration level of "
            f"the {study.project} {study.probe} MCMC setting. Rows 1-{len(sample)} "
            f"are the broad N-models points; rows {len(sample) + 1}-{n_points} are "
            "boundary points near the upper edge of the Omega_m prior, excluded "
            f"from the {len(sample)}-row statistics."),
        "units": (
            "All distances are delta chi2 = d^T C^-1 d with the masked inverse "
            f"covariance. In the detail rows full = {' + '.join(study.split)} + "
            "cross: the diagonal terms use the blocks of the full precision and "
            f"cross = {cross_text}. The detail pairs share the MCMC integration "
            f"level and leave the other blocks ({', '.join(others)}) unchanged "
            "(checked at every point). The integration level (the joint and "
            "level-only rows) changes the blocks "
            f"{', '.join(level_changed)} (found at the evaluated points)."),
        "producer": PRODUCER,
        "shared_module": SHARED_MODULE,
        "settings": {
            "camb": context["camb_physics"],
            "candidate": settings[candidate],
            "reference": settings[reference],
            "evaluated": settings,
            "likelihood_read_back": context["recorded"],
            "openmp_threads_per_mpi_rank": context["threads"],
            "mpi_ranks": context["size"],
            "keys": (f"b1_cL / b2_cL: nonlimber_accuracyboost {boost:g} / "
                     f"{2.0 * boost:g} and cap L at the MCMC level ({mcmc_cap} with "
                     "the MCMC early exits, higher caps with both exits off); "
                     f"l{REFERENCE_LEVEL}_: integration level {REFERENCE_LEVEL}."),
            "projection_notes": list(study.notes),
            "detail_pairs_change_blocks": changed,
            "level_rows_change_blocks": level_changed,
        },
        "sources": {
            "point_table": {
                "path": inputs["archive"],
                "sha256": inputs["archive_sha256"],
            },
            "points": points_line,
            "boundary_points": study.boundary_text or edge_points_text(),
            "configuration": inputs["configuration"],
            "joint_inputs": context["joint_inputs"],
            "precision_float64_c_order_sha256": precision_digest,
            "precision_shape": list(precision.shape),
            "reference_store": reference_store.usage_lines(context=store),
        },
        "score_vectors": {
            "path": RECORD_NAME + ".npz",
            "sha256": sha256_of_file(npz_path),
            "stored_coordinates": int(len(retained)),
            "usage": ("Use row<N>_<setting> vectors and precision. For two keys a, b, "
                      "d = vectors[a] - vectors[b]; delta chi2 = d @ precision @ d. "
                      "full_vector_indices maps the stored coordinates to the masked "
                      "vector; every omitted coordinate is identical in every setting "
                      "at each detail row."),
        },
        "points": points_record,
        "joint_quadrature_and_cap": {
            "method": " ".join(context["checks"]),
            "sample": sample_statistics,
            "boundary": boundary_statistics,
            "scores": rows,
        },
    }
    json_path = os.path.join(output_dir, RECORD_NAME + ".json")

    # Step 5: the text record (the joint table and the detail rows).
    camb_text = []
    for key, value in context["camb_physics"].items():
        camb_text.append(f"{key} {value}")
    lines = [
        "# joint refinement of the non-Limber cap and the integration level, "
        f"{study.project} {study.probe} ({study.space} space)",
        f"# producer: {PRODUCER} (shared module {SHARED_MODULE})",
        f"# candidate (MCMC setting): {settings[candidate]}",
        f"# reference: {settings[reference]}",
        f"# points: {points_line}",
        f"# boundary points: {study.boundary_text or edge_points_text()}",
        f"# configuration: {inputs['configuration']}; CAMB " + ", ".join(camb_text),
        f"# threads: {context['threads']} OpenMP per process, "
        f"{context['size']} process(es)",
    ]
    for line in study.notes:
        lines.append("# " + line)
    for line in context["checks"]:
        lines.append("# " + line)
    for line in reference_store.usage_lines(context=store):
        lines.append("# " + line)
    lines.append("")
    lines.append(f"| row | {sample_label}: max (row) / median "
                 f"| {len(boundary)} boundary: max (row) |")
    lines.append("|---|---|---|")
    for label, unused_a, unused_b in JOINT_ROWS:
        top = sample_statistics[label]
        edge = boundary_statistics[label]
        lines.append(f"| {label} | {top['max']:.3g} ({top['row']}) / "
                     f"{top['median']:.3g} | {edge['max']:.3g} ({edge['row']}) |")
    lines.append("")
    header = "| detail row | pair | full | " + " | ".join(study.split) + " | cross |"
    lines.append(header)
    lines.append("|---" * (4 + len(study.split)) + "|")
    for entry in points_record:
        for pair, split in entry["scores"].items():
            cells = [f"{split['full']:.3g}"]
            for block in study.split:
                cells.append(f"{split[block]:.3g}")
            cells.append(f"{split['cross']:.3g}")
            lines.append(f"| {entry['one_based_row']} | {pair} | "
                         + " | ".join(cells) + " |")
    text_path = os.path.join(output_dir, RECORD_NAME + ".txt")
    with open(text_path, "w") as stream:
        stream.write("\n".join(lines) + "\n")
    record["sources"]["table_sha256"] = sha256_of_file(text_path)
    with open(json_path, "w") as stream:
        stream.write(json.dumps(record, indent=1) + "\n")
    print("\n".join(lines), flush=True)
    print(f"records written: {json_path}, {npz_path}, {text_path}", flush=True)


# ---- the dry run and the driver ----------------------------------------------


def dry_run(
    u,  # the project's cocoa_test_utils module
    study,  # the JointRefinement of the project
    model,  # the Cobaya model of the example
    ci,  # the project's compiled interface
    like,  # the initialized likelihood
    read_vector,  # zero-argument function returning the masked theory vector
    precision,  # (n_data, n_data) masked inverse covariance
    point,  # the first point
    settings,  # the resolve_settings dictionary
    names,  # the setting_names dictionary
    stored_settings,  # the names of stored_names
    n_points,  # number of points of the full run
    threads,  # OpenMP threads per process
):
    """Run the checks and time every setting at the first point; write nothing.

    Arguments:
      u, study                     = the harness and the project inputs.
      model, ci, like, read_vector = the model and its interface.
      precision = the masked inverse covariance (block_masks reads its size).
      point     = the first point.
      settings  = the resolve_settings dictionary.
      names     = the setting_names dictionary.
      stored_settings = the names of the settings the store keeps.
      n_points  = number of points of the full run.
      threads   = the OpenMP thread count of the run.

    Returns:
      nothing; prints the checks, the block layout, the blocks each
      setting changes, the timings and the estimated cost.
    """
    candidate = names["candidate"]
    start = time.perf_counter()
    initialization = check_initialization(
        u=u,
        model=model,
        ci=ci,
        like=like,
        read_vector=read_vector,
        point=point,
        production=settings[candidate],
    )
    cobaya_seconds = time.perf_counter() - start
    print(initialization, flush=True)
    n_eff = applied_physics(
        model=model,
        ci=ci,
        threads=threads,
    )
    print(f"N_eff applied by CAMB: {n_eff}", flush=True)
    print(check_leftover_state(
        ci=ci,
        like=like,
        read_vector=read_vector,
        settings=settings,
        names=names,
    ), flush=True)
    masks = block_masks(
        ci=ci,
        study=study,
        n_data=len(precision),
    )
    layout = []
    for block, mask in masks.items():
        layout.append(f"{block} {int(mask.sum())}")
    print(f"blocks: {len(precision)} entries: " + ", ".join(layout), flush=True)
    # one untimed pass, so first-time allocations stay out of the times;
    # it also says which blocks each setting changes against the candidate
    reference_vector = vector_of(
        ci=ci,
        like=like,
        read_vector=read_vector,
        setting=settings[candidate],
    )
    for name in settings:
        vector = vector_of(
            ci=ci,
            like=like,
            read_vector=read_vector,
            setting=settings[name],
        )
        changed = []
        for block, mask in masks.items():
            if not np.array_equal(vector[mask], reference_vector[mask]):
                changed.append(block)
        print(f"  {name} changes against {candidate}: {changed}", flush=True)
        if settings[name]["level"] == settings[candidate]["level"]:
            for block in changed:
                if block not in study.split:
                    raise AssertionError(
                        f"{name} changes the {block} block at the MCMC level; add "
                        "it to the split blocks of the driver")
    timing = {}
    for name in settings:
        start = time.perf_counter()
        vector_of(
            ci=ci,
            like=like,
            read_vector=read_vector,
            setting=settings[name],
        )
        timing[name] = time.perf_counter() - start
    # per point: the Cobaya evaluation, every setting and the restore check
    per_point = cobaya_seconds + sum(timing.values()) + timing[candidate]
    stored_cost = 0.0
    for name in stored_settings:
        stored_cost += timing[name]
    print(f"first point: Cobaya evaluation (CAMB + likelihood) {cobaya_seconds:.2f} s")
    for name in settings:
        print(f"  {name}: {timing[name]:.2f} s")
    print(f"estimated cost: {per_point:.1f} s per point, "
          f"{per_point * n_points / 60:.1f} min for {n_points} points in one process "
          f"({(per_point - stored_cost) * n_points / 60:.1f} min when the level-7 "
          "vectors are stored); divide by the number of MPI processes", flush=True)
    print("dry run: nothing written", flush=True)


def main(
    u,  # the project's cocoa_test_utils module
    study,  # the JointRefinement of the project
    script,  # path of the project's driver
    argv=None,  # the command-line arguments (None: sys.argv)
):
    """Run the comparison (or the dry run) of one project.

    Arguments:
      u      = the project's cocoa_test_utils module.
      study  = the JointRefinement of the project.
      script = path of the project's driver (the store's producer).
      argv   = the command-line arguments, None for sys.argv.

    Returns:
      the exit status, 0 on success.

    Raises:
      RuntimeError when a process failed (MPI: on every process).
    """
    parser = argparse.ArgumentParser(
        description=(f"The joint refinement of the non-Limber cap and the "
                     f"integration level, {study.project} {study.probe}"))
    parser.add_argument("--output-dir",
                        default=os.path.join(os.path.dirname(u.TESTS_DIR), "chains",
                                             "nonlimber_joint_refinement"),
                        help="folder of the three records (default "
                             "chains/nonlimber_joint_refinement in the project; "
                             "tests/data_vector/figures writes the published records)")
    parser.add_argument("--check-record", action="store_true",
                        help="check saved outputs against the final working inputs without a model")
    parser.add_argument("--recompute-references", action="store_true",
                        help="compute the level-7 vectors again")
    parser.add_argument("--dry-run", action="store_true",
                        help="check and time every setting at the first point; "
                             "write nothing")
    parser.add_argument("--mpi", action="store_true",
                        help="split the points over the MPI processes of mpirun")
    parser.add_argument("--reuse-rows-from", default=None,
                        help="previous broad point table: reuse the stored level-7 "
                             "vectors of the rows it shares with the current one")
    args = parser.parse_args(argv)
    if args.check_record and (args.dry_run or args.mpi or args.recompute_references
                              or args.reuse_rows_from):
        parser.error("Use --check-record with --output-dir only")
    if args.dry_run and args.mpi:
        parser.error("--dry-run runs in one process; drop --mpi")
    communicator = None
    rank = 0
    size = 1
    if args.mpi:
        from mpi4py import MPI

        communicator = MPI.COMM_WORLD
        rank = communicator.Get_rank()
        size = communicator.Get_size()
    threads = int(os.environ["OMP_NUM_THREADS"])
    boundary_rule = study.boundary
    if boundary_rule is None:
        boundary_rule = edge_points

    # Step 1: the configuration, the broad points, the boundary points and
    # the CAMB physics check (golden rule 13).
    u.require_cocoa_environment()
    inputs = load_inputs(u)
    camb_physics = check_camb_physics(
        u=u,
        info=inputs["info"],
        configuration=inputs["configuration"],
    )
    # plain floats, so the record and the store keys hold JSON numbers
    points = []
    for point in inputs["points"]:
        values = {}
        for name, value in point.items():
            values[name] = float(value)
        points.append(values)
    groups = []
    for held in inputs["held"]:
        if held:
            groups.append("held")
        else:
            groups.append("drawn")
    broad = list(points)
    names_sorted = sorted(points[0])
    for boundary in boundary_rule(info=inputs["info"], points=broad,
                                  held=inputs["held"]):
        if sorted(boundary) != names_sorted:
            raise ValueError("a boundary point does not name the sampled parameters "
                             f"of the broad points: "
                             f"{sorted(set(boundary) ^ set(names_sorted))}")
        points.append(dict(boundary))
        groups.append("targeted")

    expected = joint_inputs(
        study=study,
        inputs=inputs,
        points=points,
        groups=groups,
        cocoa_root=os.path.dirname(os.path.dirname(os.path.dirname(u.TESTS_DIR))),
    )
    if args.check_record:
        try:
            check_record(
                output_dir=args.output_dir,
                expected=expected,
                camb=camb_physics,
            )
        except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
            print(f"Joint refinement needs refreshing: {error}", file=sys.stderr)
            return 1
        return 0

    # Check the initialized model against the same inputs used for resume.
    with u.make_model(inputs["info"]) as model:
        like = model.likelihood[inputs["likelihood"]]
        recorded = {}
        for key, value in expected["controls"].items():
            recorded[key] = getattr(like, key)
            if recorded[key] != value:
                raise ValueError(
                    f"Initialized {key}={recorded[key]} differs from the selected {value}"
                )
        settings = resolve_settings(mcmc=recorded)
        names = setting_names(mcmc=recorded)
        pairs = detail_pairs(mcmc=recorded)
        stored_settings = stored_names(mcmc=recorded)
        (
            ci,
            read_vector,
            precision,
            space,
        ) = vector_reader(u)
        if study.space != space:
            raise ValueError(f"the {study.project} joint refinement scores the "
                             f"{study.space}-space vector; the model loads {space}")
        # the block layout before any evaluation: a wrong sizes_getter or
        # block list stops here, not after the run
        masks = block_masks(
            ci=ci,
            study=study,
            n_data=len(precision),
        )
        # every point inside the prior (hard cuts included) before any
        # evaluation: an outside point stops the run at its turn otherwise
        for index in range(len(points)):
            if not np.isfinite(model.logprior(points[index])):
                raise ValueError(f"point {index + 1} ({groups[index]}) lies outside "
                                 f"the prior of {inputs['configuration']}: "
                                 f"{points[index]}")

        # Step 3: the stored level-7 vectors. Rank 0 looks them up and every
        # process receives them, with any failure, so no process waits
        # forever on a rank-0 error.
        store = None
        keys = {}
        stored = {}
        partial = {}
        for name in stored_settings:
            stored[name] = None
        old_points = None
        if args.reuse_rows_from is not None:
            from shared_test_units.reference_store import read_point_table

            # the boundary rule on the old table, with its held flags when
            # the table stores them (the N-models npz tables do)
            old_points = read_point_table(args.reuse_rows_from)
            old_held = np.zeros(len(old_points), dtype=bool)
            if args.reuse_rows_from.endswith(".npz"):
                with np.load(args.reuse_rows_from, allow_pickle=False) as table:
                    if "held" in table.files:
                        old_held = np.asarray(table["held"], dtype=bool)
            for boundary in boundary_rule(info=inputs["info"], points=old_points,
                                          held=old_held):
                old_points.append(dict(boundary))
        failure = None
        if 0 == rank:
            try:
                (
                    store,
                    keys,
                    stored,
                    partial,
                ) = look_up_references(
                    u=u,
                    script=script,
                    inputs=inputs,
                    points=points,
                    settings=settings,
                    stored_settings=stored_settings,
                    precision=precision,
                    recompute=args.recompute_references,
                    old_points=old_points,
                )
            except Exception as error:
                if communicator is None:
                    raise
                traceback.print_exc()
                failure = f"rank 0: {type(error).__name__}: {error}"
        if communicator is not None:
            stored, partial, failure = communicator.bcast((stored, partial, failure),
                                                          root=0)
        if failure is not None:
            raise RuntimeError(f"the reference lookup failed: {failure}")
        points_line, unused_label = point_text(
            inputs=inputs,
            groups=groups,
        )
        print(f"plan: {len(points)} points ({points_line}), {len(settings)} settings "
              f"per point, {threads} OpenMP threads x {size} process(es)",
              flush=True)
        for name, setting in settings.items():
            print(f"  {name}: {setting}", flush=True)
        camb_text = []
        for key, value in camb_physics.items():
            camb_text.append(f"{key} {value}")
        print("CAMB: " + ", ".join(camb_text), flush=True)

        if args.dry_run:
            dry_run(
                u=u,
                study=study,
                model=model,
                ci=ci,
                like=like,
                read_vector=read_vector,
                precision=precision,
                point=points[0],
                settings=settings,
                names=names,
                stored_settings=stored_settings,
                n_points=len(points),
                threads=threads,
            )
            return 0

        # Step 4: this process's points: rank, rank + size, ...
        local = {}
        checks = []
        failure = None
        try:
            for index in range(rank, len(points), size):
                start = time.perf_counter()
                row = {}
                for name in stored_settings:
                    if stored[name] is not None:
                        row[name] = stored[name]["vectors"][index]
                    elif index in partial.get(name, {}):
                        row[name] = partial[name][index]
                if not local:
                    checks.append(check_initialization(
                        u=u,
                        model=model,
                        ci=ci,
                        like=like,
                        read_vector=read_vector,
                        point=points[index],
                        production=settings[names["candidate"]],
                    ))
                    camb_physics["N_eff applied"] = applied_physics(
                        model=model,
                        ci=ci,
                        threads=threads,
                    )
                    checks.append(check_leftover_state(
                        ci=ci,
                        like=like,
                        read_vector=read_vector,
                        settings=settings,
                        names=names,
                    ))
                local[index] = scan_point(
                    u=u,
                    model=model,
                    ci=ci,
                    like=like,
                    read_vector=read_vector,
                    point=points[index],
                    settings=settings,
                    candidate=names["candidate"],
                    stored=row,
                )
                if 1 == len(local):
                    # a detail pair that changes a block outside the split
                    # stops the run at its first point, not after it
                    check_unsplit_blocks(
                        results=local,
                        pairs=pairs,
                        masks=masks,
                        split=study.split,
                    )
                print(f"  rank {rank}: point {index + 1}/{len(points)} "
                      f"({time.perf_counter() - start:.1f} s)", flush=True)
        except Exception as error:
            if communicator is None:
                raise
            # every process must reach the gather below, or the others wait
            traceback.print_exc()
            failure = f"rank {rank}: {type(error).__name__}: {error}"

        # Step 5: rank 0 scores and writes the records (the model stays
        # open: block_masks reads the compiled interface).
        gathered = [(local, failure, checks, camb_physics)]
        if communicator is not None:
            gathered = communicator.gather(gathered[0], root=0)
        status = 0
        if 0 == rank:
            try:
                results = {}
                for part_local, part_failure, part_checks, part_physics in gathered:
                    if part_failure is not None:
                        raise RuntimeError(f"the run failed: {part_failure}")
                    results.update(part_local)
                    if part_checks:
                        checks = part_checks
                        camb_physics = part_physics
                if len(results) != len(points):
                    raise RuntimeError(f"{len(points) - len(results)} points have "
                                       "no result")
                summarize(
                    study=study,
                    results=results,
                    inputs=inputs,
                    points=points,
                    groups=groups,
                    settings=settings,
                    names=names,
                    pairs=pairs,
                    precision=precision,
                    ci=ci,
                    store=store,
                    keys=keys,
                    stored=stored,
                    context={
                        "camb_physics": camb_physics,
                        "recorded": recorded,
                        "joint_inputs": expected,
                        "threads": threads,
                        "size": size,
                        "checks": checks,
                        "output_dir": os.path.abspath(args.output_dir),
                    },
                )
            except Exception:
                if communicator is None:
                    raise
                traceback.print_exc()
                status = -1
        if communicator is not None:
            status = communicator.bcast(status, root=0)
    if 0 > status:
        raise RuntimeError("rank 0 could not write the records (traceback above)")
    return status
