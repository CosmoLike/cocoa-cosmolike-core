"""Compare integration rules, interpolation grids and numerical costs.

GridScan varies one grid at a time. The diagnostic command times changes
to CAMB and CosmoLike at a fixed target. NativeAccuracy supplies the
survey-specific selections and command-line modes used by test_accuracy.py.
The numerical kernels and per-probe rules live in native_integration.

How to read this module
-----------------------
Start with scan_point and select_setting: one physical point is compared
under several numerical grids before a setting is chosen. GridScan.main
then applies that rule to a survey's point banks. The diagnostic code
measures candidate cost after the numerical comparison; skip MPI assignment
and report formatting on a first reading. A reference is the more accurate
data vector at the same point, scored with the same inverse covariance.
"""

import os
import argparse
from ctypes import CDLL
from pathlib import Path
import json
import shutil
import time
import traceback
from contextlib import chdir
from copy import deepcopy
from hashlib import sha256
from time import perf_counter
import sys
import unittest

import numpy as np
import pytest

from . import (
    projection_suites as suites,
    projection_suites,
    reference_store,
)
from .worker_process import (
    omp_max_threads,
    required_omp_threads,
    run_worker,
)
from .baseline_yamls import tests_path
from .common import (
    CAMB_ANGULAR_FINE,
    CAMB_ANGULAR_ULTRA,
    HIGH_ACCURACY_CAMB_EXTRA_ARGS,
    TIMING_OMP_THREADS,
    post_angular_boost,
    require_timing_threads,
)
from .freeze import configure_nmodels_threads
from .nmodels import nmodels_score_matches_angular_grid
from .projection_suites import (
    _check_native_threads,
    _interface,
    _masked_vector_fn,
)
from .suites import (
    nmodels_current_info,
    nmodels_draw,
    nmodels_focused_points,
)
from .plot_style import set_figure_style



# Compare independent sampling grids on a project's focused and broad draws.
#
# The project supplies its harness, likelihood names and point source. Each
# trial updates just the specified grid while keeping the other MCMC controls.

# 0.2 is the chi2 band of the MCMC accuracy rule: a setting is good enough
# when no point moves by more.
DELTA_CHI2_LIMIT = 0.2

# The likelihoods of the native check this script uses: the frozen
# example of each probe and its intrinsic-alignment model.
FAMILIES = {
    "shear_nla": {"example": "example1", "tatt": False},
    "shear_tatt": {"example": "example1", "tatt": True},
    "3x2pt_nla": {"example": "example2", "tatt": False},
    "3x2pt_tatt": {"example": "example2", "tatt": True},
}

# The effects. keys = the likelihood keys of a setting, in its order;
# defaults = their values when a likelihood does not declare them;
# route = how a setting reaches cosmolike (set_setting); ia = the
# intrinsic-alignment model of the likelihood the effect runs on;
# candidates in the order the selection walks them, then the reference
# and the finer reference.
EFFECTS = {
    "pk_z": {
        "keys": ("pk_z_refinement",),
        "defaults": (1,),
        "route": "python",
        "ia": "nla",
        "candidates": ((1,), (2,), (4,)),
        "reference": (8,),
        "finer": (16,),
        "grid": "the z nodes of the P(k, z) tables: 175 r nodes in [0, 5) and "
                "34 r + 1 in [5, 49.99] (set_pk_grids)",
    },
    "pk_k": {
        "keys": ("pk_k_refinement",),
        "defaults": (1,),
        "route": "python",
        "ia": "nla",
        "candidates": ((1,), (2,), (4,)),
        "reference": (8,),
        "finer": (16,),
        "grid": "the k nodes of the P(k, z) tables: 1499 r + 1 nodes uniform "
                "in log10 k over [-4.99, 2] (k in 1/Mpc; set_pk_grids)",
    },
    "lensing_efficiency": {
        "keys": ("lensing_efficiency_refinement",),
        "defaults": (1,),
        "route": "lensing_efficiency",
        "ia": "nla",
        "candidates": ((1,), (2,), (4,)),
        "reference": (8,),
        "finer": (16,),
        "grid": "the scale-factor grid of the lensing-efficiency tables: "
                "N_a = 255 r + 1 nodes (cosmolike init_lensing_efficiency_refinement)",
    },
    "fastpt": {
        "keys": ("fastpt_refinement", "internal_accuracyboost"),
        "defaults": (1, 1.0),
        "route": "fastpt",
        "ia": "tatt",
        "candidates": ((1, 1.0), (1, 2.0), (2, 1.0), (2, 2.0), (4, 1.0)),
        "reference": (8, 1.0),
        "finer": (16, 1.0),
        "grid": "the C FAST-PT output k grid, N = 1100 r nodes over [0.05, 1e6) "
                "in H0/c, and the internal convolution grid, internal_accuracyboost "
                "x N nodes (cosmolike init_fastpt_refinement, init_fpt_internal_boost)",
    },
}

# The likelihood settings of the record, read back from the initialized
# likelihood: everything the rows share.
RECORDED_KEYS = (
    "accuracyboost",
    "integration_accuracy",
    "integration_accuracy_ss",
    "integration_accuracy_gs",
    "integration_accuracy_gg",
    "internal_accuracyboost",
    "nonlimber_accuracyboost",
    "lmax_nonlimber",
    "nonlimber_tolerance_gg",
    "nonlimber_tolerance_gs",
    "nonlimber_zmax",
    "pk_z_refinement",
    "pk_k_refinement",
    "fastpt_refinement",
    "lensing_efficiency_refinement",
    "kmax_boltzmann",
    "lmax",
    "IA_model",
)
# The record line of the focused choice; the broad run reads it back.
MCMC_PREFIX = "# selected MCMC setting: "


def setting_text(
    effect,  # a key of EFFECTS
    setting,  # one value per key of the effect
):
    """Return a setting as "key value, key value".

    Arguments:
      effect  = a key of EFFECTS; it names the likelihood keys.
      setting = tuple of one value per key of the effect, in the order of
                EFFECTS[effect]["keys"].

    Returns:
      str, e.g. "fastpt_refinement 2, internal_accuracyboost 1".
    """
    parts = []
    for key, value in zip(EFFECTS[effect]["keys"], setting, strict=True):
        parts.append(f"{key} {value:g}")
    return ", ".join(parts)


def row_name(setting):
    """Return the short table label of a setting, e.g. "2" or "(2, 1)".

    Arguments:
      setting = tuple of one value per key of the effect.
    """
    if 1 == len(setting):
        return f"{setting[0]:g}"
    return "(" + ", ".join(f"{value:g}" for value in setting) + ")"


# ---- the settings ------------------------------------------------------------


def set_setting(
    effect,  # a key of EFFECTS
    like,  # the likelihood object of the model
    ci,  # the project's compiled interface
    setting,  # one value per key of the effect
):
    """Install one setting; the next refresh and read use it.

    Python keys (pk_z, pk_k) set the likelihood attribute and rebuild its
    P(k, z) nodes (set_pk_grids); the tables are filled at the next
    refresh. The C setters redraw cosmolike's table nonce (Ntable.random),
    so every cached table rebuilds at the next data vector.

    Arguments:
      effect  = a key of EFFECTS; its "route" picks the setter.
      like    = the likelihood object of the Cobaya model.
      ci      = the project's compiled interface.
      setting = tuple of one value per key of the effect.

    Returns:
      nothing; a likelihood attribute (Python keys) or a global setting of
      cosmolike (C keys) changes.

    Raises:
      ValueError when the route of the effect is unknown.
    """
    route = EFFECTS[effect]["route"]
    if "python" == route:
        setattr(like, EFFECTS[effect]["keys"][0], int(setting[0]))
        like.set_pk_grids()
    elif "lensing_efficiency" == route:
        ci.init_lensing_efficiency_refinement(refinement=int(setting[0]))
    elif "fastpt" == route:
        ci.init_fastpt_refinement(refinement=int(setting[0]))
        ci.init_fpt_internal_boost(internal_boost=float(setting[1]))
    else:
        raise ValueError(f"unknown route {route!r}")


def refresh(
    effect,  # a key of EFFECTS
    like,  # the likelihood object of the model
):
    """Fill the P(k, z) tables again from the loaded CAMB results (Python keys).

    set_cosmo_related reads the provider of the last Cobaya evaluation, so
    the tables hold the same cosmology on the new nodes. The C keys need
    no refresh: their setters already forced the rebuild.

    Arguments:
      effect = a key of EFFECTS.
      like   = the likelihood object of the Cobaya model.
    """
    if "python" == EFFECTS[effect]["route"]:
        like.set_cosmo_related()


def vector_at(
    effect,  # a key of EFFECTS
    like,  # the likelihood object of the model
    ci,  # the project's compiled interface
    read_vector,  # zero-argument function returning the masked theory vector
    setting,  # one value per key of the effect
):
    """Install a setting and return the data vector of the loaded point.

    Arguments:
      effect      = a key of EFFECTS.
      like        = the likelihood object of the Cobaya model.
      ci          = the project's compiled interface.
      read_vector = zero-argument function returning the masked theory
                    vector.
      setting     = tuple of one value per key of the effect.

    Returns:
      float64 array (n_data,), masked entries 0.
    """
    set_setting(effect=effect, like=like, ci=ci, setting=setting)
    refresh(effect=effect, like=like)
    return np.array(read_vector(), dtype="float64")


def check_leftover_state(
    effect,  # a key of EFFECTS
    like,  # the likelihood object of the model
    ci,  # the project's compiled interface
    read_vector,  # zero-argument function returning the masked theory vector
    production,  # the likelihood's own setting
):
    """Evaluate the MCMC setting, the reference, then the MCMC setting (A/B/A).

    Arguments:
      effect      = a key of EFFECTS.
      like        = the likelihood object of the Cobaya model.
      ci          = the project's compiled interface.
      read_vector = zero-argument function returning the masked theory
                    vector.
      production  = tuple, the likelihood's own setting (the MCMC setting).

    Returns:
      the record line of the check.

    Raises:
      AssertionError when the two MCMC vectors differ in any bit (a table
      kept the reference grid), or when the reference vector equals them
      (the setting did not reach cosmolike).
    """
    # The return to production must reproduce its first vector bitwise; otherwise the
    # reference setting left native state behind.
    reference = EFFECTS[effect]["reference"]
    common = {"effect": effect, "like": like, "ci": ci, "read_vector": read_vector}
    first = vector_at(setting=production, **common)
    other = vector_at(setting=reference, **common)
    again = vector_at(setting=production, **common)
    if np.array_equal(first, other):
        raise AssertionError(
            f"{row_name(reference)} gave the {row_name(production)} vector bit "
            "for bit: the setting did not reach cosmolike",
        )
    if not np.array_equal(first, again):
        largest = float(np.max(np.abs(first - again)))
        raise AssertionError(
            f"A/B/A: {row_name(production)} after {row_name(reference)} differs "
            f"from the first {row_name(production)} vector by up to {largest:.3e}: "
            "a cached table keeps the old grid, so the scan is not valid",
        )
    return (f"A/B/A at the first point: {row_name(production)}, "
            f"{row_name(reference)}, {row_name(production)}: the two "
            f"{row_name(production)} vectors are identical bit for bit; "
            f"{row_name(reference)} differs from them")


def scan_point(
    model,  # the Cobaya model
    like,  # its likelihood object
    ci,  # the project's compiled interface
    read_vector,  # zero-argument function returning the masked theory vector
    effect,  # a key of EFFECTS
    point,  # {sampled name: value}
    settings,  # the evaluated settings, in table order
    production,  # the likelihood's own setting
    rotation,  # position of the first timed setting
    threads,  # OpenMP threads of the timed calls, or None (no timing)
    first,  # True at the first point of the process: A/B/A and a warm-up
):
    """Evaluate one point with Cobaya once, then every setting without CAMB.

    The order of the timed settings rotates from point to point, so an
    order effect spreads over all of them; the first point runs one
    untimed pass first, so first-time allocations stay out of the times.

    Arguments:
      model       = the Cobaya model of the family.
      like        = its likelihood object.
      ci          = the project's compiled interface.
      read_vector = zero-argument function returning the masked theory
                    vector.

      effect      = a key of EFFECTS.
      point       = dict {sampled parameter name: value}.
      settings    = list of the evaluated settings (tuples) in table order:
                    the candidates, the reference, the finer reference.
      production  = tuple, the likelihood's own setting.

      rotation    = index into settings of the first timed setting.
      threads     = OpenMP threads of the timed calls; None skips the
                    timing.
      first       = True at the first point of this process: run the A/B/A
                    check and one untimed warm-up pass.

    Returns:
      (vectors, seconds, abba): {setting: float64 (n_data,)}; {setting:
      time of one refresh and data vector [s], NaN when not timed}; the
      A/B/A record line, or None after the first point.

    Raises:
      AssertionError when a vector is not finite, when the A/B/A check
      fails, or when the restored MCMC setting does not give back the
      Cobaya vector bit for bit.
    """
    common = {"effect": effect, "like": like, "ci": ci, "read_vector": read_vector}
    # the full evaluation (CAMB, then the likelihood) at the MCMC setting;
    # it loads the cosmology every setting below reuses
    set_setting(effect=effect, like=like, ci=ci, setting=production)
    result = model.logposterior(point, cached=False)
    if not np.isfinite(result.logpost):
        raise AssertionError(f"non-finite posterior at {point}")
    cobaya_vector = np.array(read_vector(), dtype="float64")
    abba = None
    if first:
        abba = check_leftover_state(production=production, **common)
        for setting in settings:
            vector_at(setting=setting, **common)
    vectors = {}
    seconds = {}
    for step in range(len(settings)):
        # the modulo wraps the index: rotation 2 of 5 settings times the
        # settings in the order 2, 3, 4, 0, 1
        setting = settings[(rotation + step) % len(settings)]
        if threads is not None:
            # some libraries reset the OpenMP team; every timed call
            # starts from the same thread count
            ci.set_omp_threads(n=threads)
        start = time.perf_counter()
        vector = vector_at(setting=setting, **common)
        seconds[setting] = np.nan
        if threads is not None:
            seconds[setting] = time.perf_counter() - start
        vectors[setting] = vector
        if not np.isfinite(vector).all():
            raise AssertionError(f"{row_name(setting)}: non-finite vector at {point}")
    returned = vector_at(setting=production, **common)
    if not np.array_equal(returned, cobaya_vector):
        raise AssertionError(
            f"the MCMC setting {row_name(production)}, restored, gave another "
            f"vector than the Cobaya evaluation at {point}: the setter path "
            "does not reproduce the likelihood",
        )
    return vectors, seconds, abba


# ---- the inputs ----------------------------------------------------------------


def production_setting(
    effect,  # a key of EFFECTS
    like,  # the initialized likelihood
):
    """Return the likelihood's own setting of the effect's keys.

    A key the likelihood does not declare takes its default from EFFECTS;
    each value is cast to the type of its default (int or float).

    Arguments:
      effect = a key of EFFECTS.
      like   = the initialized likelihood.

    Returns:
      tuple of one value per key of the effect.
    """
    values = []
    for key, default in zip(EFFECTS[effect]["keys"], EFFECTS[effect]["defaults"],
                            strict=True):
        values.append(type(default)(getattr(like, key, default)))
    return tuple(values)


def select_setting(
    deltas,  # (n_points, n_settings) delta chi2 against the reference
    settings,  # the evaluated settings, the column order of deltas
    candidates,  # the candidates in selection order
    lower_bound,  # the first candidate allowed
):
    """Return the first candidate at or after lower_bound passing at every point, or None.

    Arguments:
      deltas      = (n_points, n_settings) delta chi2 against the reference.
      settings    = list of the evaluated settings, the column order of
                    deltas.
      candidates  = tuple of the candidates in selection order.
      lower_bound = the first candidate allowed, an entry of candidates.
    """
    # the slice keeps the candidates from lower_bound to the end
    for candidate in candidates[candidates.index(lower_bound):]:
        column = deltas[:, settings.index(candidate)]
        if np.all(column < DELTA_CHI2_LIMIT):
            return candidate
    return None


NO_SELECTION = "none (no candidate passes at every point)"


def _focused_choice(
    effect,  # grid varied by this scan
    path,  # one focused text record
):
    """Read one unambiguous setting or the explicit no-selection result.

    Arguments:
      effect = key of EFFECTS that determines the available settings.
      path   = Path of the saved focused scan.

    Returns:
      The candidate tuple, or None when no candidate passed. Missing or
      repeated choice lines indicate an incomplete or corrupt record.
    """
    # Only the exact printed candidate is accepted, so an out-of-date
    # selection cannot silently choose another grid.
    choices = []
    for line in path.read_text().splitlines():
        if line.startswith(MCMC_PREFIX):
            choices.append(line[len(MCMC_PREFIX):].strip())
    if 1 == len(choices):
        text = choices[0]
        if NO_SELECTION == text:
            return None
        for candidate in EFFECTS[effect]["candidates"]:
            if text == setting_text(effect=effect, setting=candidate):
                return candidate
    raise ValueError(
        f"{path} has focused choices {choices!r}. Expected one {effect} "
        "selection. Repeat the focused scan before applying it."
    )


def mcmc_lower_bound(
    effect,  # a key of EFFECTS
    record,  # path of the broad record beside its focused counterpart
):
    """The broad scan must be at least as accurate as the MCMC setting.

    Arguments:
      effect = grid under study.
      record = path of the broad result, ending in _broad.txt.

    Returns:
      A lower bound and a description of its source. Only an absent
      record or an explicit no-selection result permits the first candidate.
    """
    broad = Path(record)
    suffix = "_broad.txt"
    if not broad.name.endswith(suffix):
        raise ValueError(f"{broad} must end in {suffix}. Supply the broad record.")
    path = broad.with_name(broad.name.removesuffix(suffix) + "_focused.txt")
    if path.exists():
        selected = _focused_choice(effect=effect, path=path)
        if selected is not None:
            return selected, f"the MCMC setting of {path.name}"
    return EFFECTS[effect]["candidates"][0], (
        f"the first candidate: {path.name} is absent or selects nothing"
    )


def statistics(
    column,  # (n_points,) delta chi2 of one setting
):
    """Return "max / median / count >= 0.2" of one column."""
    above = int(np.sum(column >= DELTA_CHI2_LIMIT))
    return (f"{float(np.max(column)):.3g} / {float(np.median(column)):.3g} / "
            f"{above} of {len(column)}")


def delta_text(value):
    """Show a compact delta chi2 without rounding it across the selection limit.

    The text is the shortest one with 4 to 17 significant digits whose
    value sits on the same side of DELTA_CHI2_LIMIT as the true value:
    0.19996 prints as "0.19996", not as "0.2".

    Arguments:
      value = float delta chi2.

    Returns:
      str.
    """
    for digits in range(4, 18):
        formatted = f"{value:.{digits}g}"
        shown = float(formatted)
        if (shown < DELTA_CHI2_LIMIT) == (value < DELTA_CHI2_LIMIT) and (
            (shown > DELTA_CHI2_LIMIT) == (value > DELTA_CHI2_LIMIT)
        ):
            return formatted
    return f"{value:.17g}"


def dry_run(
    model,  # the Cobaya model
    like,  # its likelihood object
    ci,  # the project's compiled interface
    read_vector,  # zero-argument function returning the masked theory vector
    effect,  # a key of EFFECTS
    point,  # the first point of the sample
    settings,  # every setting
    production,  # the likelihood's own setting
    precision,  # (n, n) masked inverse covariance
):
    """Run the A/B/A check and time one evaluation per setting at one point.

    Every setting is timed after one untimed pass; the distances to the
    reference are printed. Nothing is written.

    Arguments:
      model       = the Cobaya model of the family.
      like        = its likelihood object.
      ci          = the project's compiled interface.
      read_vector = zero-argument function returning the masked theory
                    vector.

      effect      = a key of EFFECTS.
      point       = dict {sampled parameter name: value}, the first point
                    of the sample.
      settings    = list of every setting: the candidates, the reference,
                    the finer reference.
      production  = tuple, the likelihood's own setting.
      precision   = (n_data, n_data) masked inverse covariance C^-1.

    Raises:
      AssertionError when the A/B/A check fails, or when the restored MCMC
      setting does not give back the Cobaya vector bit for bit.
    """

    # Keep the same model and vector reader for the Cobaya and direct checks.
    common = {"effect": effect, "like": like, "ci": ci, "read_vector": read_vector}
    start = time.perf_counter()
    set_setting(effect=effect, like=like, ci=ci, setting=production)
    model.logposterior(point, cached=False)
    cobaya_seconds = time.perf_counter() - start
    cobaya_vector = np.array(read_vector(), dtype="float64")
    print(check_leftover_state(production=production, **common), flush=True)

    # Compare each trial at one point before any timing interpretation.
    vectors = {}
    for setting in settings:
        vectors[setting] = vector_at(setting=setting, **common)

    # Time the same trial sequence separately from the vector comparison.
    timing = {}
    for setting in settings:
        start = time.perf_counter()
        vector_at(setting=setting, **common)
        timing[setting] = time.perf_counter() - start

    # Restoring production controls must reproduce the Cobaya vector bit for bit.
    returned = vector_at(setting=production, **common)
    if not np.array_equal(returned, cobaya_vector):
        raise AssertionError("the restored MCMC setting does not give back the "
                             "Cobaya vector bit for bit")
    print("restored MCMC setting: the Cobaya vector bit for bit", flush=True)
    reference = EFFECTS[effect]["reference"]
    print(f"first point: Cobaya evaluation (CAMB + likelihood) {cobaya_seconds:.2f} s")
    for setting in settings:
        difference = vectors[setting] - vectors[reference]
        print(f"  {row_name(setting)}: {1000.0 * timing[setting]:.1f} ms, "
              f"{timing[setting] / timing[reference]:.2f} x reference; delta chi2 "
              f"to the reference {float(difference @ precision @ difference):.3g}")
    print("dry run: nothing written", flush=True)


class GridScan:
    """Run a survey's grid comparisons with its own input and output paths.

    Arguments:
      u = the project's Cocoa test harness.
      likelihoods = working-copy likelihoods updated for each probe.
      description = the project command's help text.
      reference = reader of the joint TATT point directory, if used.
      replay_native = use the native controls selected earlier in this run.
    """

    def __init__(
        self,
        u,  # project input readers and compiled interface
        likelihoods,  # likelihoods to update for each probe
        description,  # CLI help
        reference=None,  # optional joint TATT point reader
        replay_native=False,  # check this run's earlier integration choice
    ):
        """Bind the scan to one project without initializing a cosmology."""
        self.u = u
        self.likelihoods = likelihoods
        self.description = description
        self.reference = reference
        self.replay_native = replay_native
        self.project = os.path.dirname(u.TESTS_DIR)
        self.published = u.test_output("data_vector/figures")

    def broad_points(self):
        """Return the 25 broad points of the native check and their file.

        The rows of fisher_reference/3x2pt/prior_25_joint.txt, checked against
        the SHA-256 byte fingerprint that joint_points.json records (as
        test_accuracy.py reads them). Ids are 1000 + the row number.

        Returns:
          ([(id, point), ...], path of the table).

        Raises:
          ValueError when the table's bytes differ from that fingerprint or
          its rows and columns have another shape.
        """
        u = self.u
        folder = os.path.join(u.test_input("fisher_reference"), "3x2pt")
        table = os.path.join(folder, "prior_25_joint.txt")
        with open(os.path.join(folder, "joint_points.json")) as stream:
            expected = json.load(stream)["sha256"]["prior_25_joint.txt"]
        if expected != u.sha256_of(table):
            raise ValueError(f"{table} differs from the digest of joint_points.json")
        with open(table) as stream:
            names = stream.readline().removeprefix("#").split()
        rows = np.loadtxt(table, ndmin=2)
        if rows.shape != (25, len(names)):
            raise ValueError(f"{table} must hold 25 rows of {len(names)} columns")
        points = []
        for row, values in enumerate(rows, start=1):
            # zip pairs each column name with the value of that column
            points.append((1000 + row, dict(zip(names, map(float, values), strict=True))))
        return points, table

    def load_inputs(
        self,
        family,  # a key of FAMILIES
        bank,  # "focused" or "broad"
        effect,  # a key of EFFECTS
    ):
        """Return the Cobaya input of a family at the MCMC settings and the points.

        The input is the trial input of the native check at the MCMC native
        setting of the class yaml (projection_suites._native_trial_info): the
        frozen example, the class yaml's non-Limber cap and early exits.

        The grid keys take the values of the MCMC example. In a test run that
        is the working copy, which holds the grid selections made before this
        one. The keys of the effect then start at its first candidate.

        Two checks guard the input:
          - the other numerical controls must equal the MCMC example's
            (_native_mcmc_controls);
          - the CAMB block must hold HMCode2020 and N_eff 3.046
            (_check_fixed_physics).

        Arguments:
          family = a key of FAMILIES (probe and intrinsic-alignment model).
          bank   = "focused" (the MCMC sample) or "broad" (the postprocessing
                   sample).
          effect = a key of EFFECTS.

        Returns:
          dict with "info", "likelihood" (name), "points" ([(id, point)]),
          "archive" (the points file, relative to the project) and
          "archive_sha256".

        Raises:
          ValueError from broad_points; AssertionError from the two checks
          above, naming the control or the CAMB setting that differs.
        """
        from shared_test_units.freeze import _read_freeze_source

        u = self.u
        config = FAMILIES[family]
        case = u.EXAMPLES[config["example"]]
        like_name = case["likelihood"]
        project_dir = self.project
        if bank == "focused" and self.reference is not None:
            directory, table_hash = self.reference(example=config["example"])
            common, ordinary = suites._focused_native_inputs(
                u=u,
                family=family,
                config=config,
                directory=directory,
                table_hash=table_hash,
            )
            points = common["points"]
            archive = os.path.join(directory, "focused_nuisance_25.npz")
            info, _ = common["inputs"]
        else:
            if "focused" == bank:
                relative = u.NATIVE_FOCUSED[config["example"]][1]
                common, ordinary = suites._focused_native_inputs(
                    u=u,
                    family=family,
                    config=config,
                    directory=None,
                    table_hash=u.focused_pin(relative),
                    table=u.test_input(relative),
                )
                points = common["points"]
                expected_camb = common["expected_camb"]
                archive = u.test_input(relative)
            else:
                points, archive = self.broad_points()
                source = _read_freeze_source(project_dir=project_dir, source=case["provenance"])
                expected_camb = source["theory"]["camb"]["extra_args"]
                ordinary = suites._shipped_setting(u, like_name.split(".")[-1] + ".yaml")
            info, _, _ = suites._native_trial_info(
                u=u,
                config=config,
                expected_camb=expected_camb,
                setting=ordinary,
            )
        # the grid keys of the MCMC example, so a selection made by an earlier
        # grid check of the same run stays in place
        live = _read_freeze_source(project_dir=project_dir, source=case["provenance"])
        live = live["likelihood"][like_name] or {}
        block = info["likelihood"][like_name]
        for name in EFFECTS:
            for key in EFFECTS[name]["keys"]:
                if key in live:
                    block[key] = live[key]
        _, selected_native = suites._native_mcmc_controls(
            u=u,
            family=family,
            case=case,
            block=block,
            label="frozen trial",
        )
        if self.replay_native:
            if "focused" == bank and ordinary != selected_native:
                raise ValueError(
                    f"{family} focused controls {ordinary} differ from the MCMC "
                    f"controls {selected_native}. Repeat the native selection."
                )
            ordinary = selected_native
            for key, value in zip(suites.NATIVE_KEYS, ordinary, strict=True):
                block[key] = value
        for key, value in zip(EFFECTS[effect]["keys"], EFFECTS[effect]["candidates"][0],
                              strict=True):
            block[key] = value
        suites._check_fixed_physics(info)
        return {
            "info": info,
            "likelihood": like_name,
            "points": points,
            "archive": os.path.relpath(os.path.realpath(archive), os.path.realpath(project_dir)),
            "archive_sha256": u.sha256_of(archive),
        }

    def nla_null_check(
        self,
        probe,  # "shear" or "3x2pt"
        bank,  # "focused" or "broad"
    ):
        """Evaluate the probe's NLA likelihood at FAST-PT r = 1 and at the reference.

        NLA without one-loop terms never calls C FAST-PT, so the two vectors
        must be identical bit for bit. A difference is recorded, not raised:
        it means this likelihood reads FAST-PT tables (one-loop galaxy bias).

        Arguments:
          probe = "shear" or "3x2pt"; the NLA family of this probe runs.
          bank  = "focused" or "broad"; the first point of this sample is
                  evaluated.

        Returns:
          the record line.
        """
        from shared_test_units.projection_suites import _interface, _masked_vector_fn

        # NLA bypasses FAST-PT. Changing its grid should leave this vector
        # unchanged, even when the intrinsic-alignment amplitude is nonzero.
        u = self.u
        inputs = self.load_inputs(family=f"{probe}_nla", bank=bank, effect="fastpt")
        ci = _interface(u)
        read_vector = _masked_vector_fn(u, ci)
        reference = EFFECTS["fastpt"]["reference"]
        with u.make_model(inputs["info"]) as model:
            like = model.likelihood[inputs["likelihood"]]
            production = production_setting(effect="fastpt", like=like)
            seed, point = inputs["points"][0]
            family_point = suites._family_point(model=model, point=point, seed=seed)
            result = model.logposterior(family_point, cached=False)
            if not np.isfinite(result.logpost):
                raise AssertionError(f"non-finite posterior at {family_point}")
            precision = np.array(ci.get_inv_cov_masked(), dtype="float64")
            common = {"effect": "fastpt", "like": like, "ci": ci, "read_vector": read_vector}
            first = vector_at(setting=production, **common)
            other = vector_at(setting=reference, **common)
        if np.array_equal(first, other):
            return (f"NLA null check ({probe}_nla, point {seed}): {row_name(production)} "
                    f"and {row_name(reference)} give identical vectors bit for bit "
                    "(NLA never calls FAST-PT)")
        difference = other - first
        return (f"NLA null check ({probe}_nla, point {seed}): {row_name(production)} and "
                f"{row_name(reference)} differ, delta chi2 "
                f"{float(difference @ precision @ difference):.3g}: this NLA "
                "likelihood reads FAST-PT tables (one-loop galaxy bias)")


    # ---- the selection and the record ------------------------------------------------

    def summarize(
        self,
        gathered,  # one (results, failure, A/B/A line, CAMB N_eff) per process
        context,  # dict of the run facts (effect, family, bank, inputs, ...)
    ):
        """Score, select and write the record and the vectors (rank 0).

        Arguments:
          gathered = list with one (results, failure, A/B/A line, CAMB N_eff)
                     per process; results = {point index: (vectors, seconds)}
                     of scan_point; failure = None or the error text of the
                     process.
          context  = dict of the run facts: effect, family, bank, settings,
                     inputs, precision, recorded, camb, null_line, threads,
                     size and record.

        Returns:
          the exit status: 1 when the focused sample selects nothing, else 0.

        Raises:
          RuntimeError when a process failed or a point has no result.

        Side effects:
          writes the record and, beside it, the vectors (.npz); prints the
          record.
        """
        effect = context["effect"]
        bank = context["bank"]
        settings = context["settings"]
        points = context["inputs"]["points"]
        precision = context["precision"]
        reference = EFFECTS[effect]["reference"]
        finer = EFFECTS[effect]["finer"]
        candidates = EFFECTS[effect]["candidates"]
        results = {}
        abba_line = None
        n_eff = None
        for part_results, part_failure, part_abba, part_n_eff in gathered:
            if part_failure is not None:
                raise RuntimeError(f"the scan failed: {part_failure}")
            results.update(part_results)
            if part_abba is not None:
                abba_line = part_abba
                n_eff = part_n_eff
        if len(results) != len(points):
            raise RuntimeError(f"{len(points) - len(results)} points have no result")
        # Step 1: delta chi2 of every row against the reference, and the times;
        # the finer row is the distance of the reference to the finer reference
        deltas = np.zeros((len(points), len(settings)))
        seconds = np.zeros((len(points), len(settings)))
        for index in range(len(points)):
            vectors, times = results[index]
            for position, setting in enumerate(settings):
                difference = vectors[setting] - vectors[reference]
                # @ is the matrix product: d^T C^-1 d, one number
                deltas[index, position] = float(difference @ precision @ difference)
                seconds[index, position] = times[setting]
        # Step 2: the selection (it reads only delta chi2)
        label = "MCMC"
        lower_bound = candidates[0]
        bound_source = "the first candidate"
        if "broad" == bank:
            label = "postprocessing"
            lower_bound, bound_source = mcmc_lower_bound(effect=effect, record=context["record"])
        selected = select_setting(
            deltas=deltas,
            settings=settings,
            candidates=candidates,
            lower_bound=lower_bound,
        )
        status = 0
        selected_text = NO_SELECTION
        if selected is not None:
            selected_text = setting_text(effect=effect, setting=selected)
        elif "focused" == bank:
            status = 1
        # Step 3: the record
        inputs = context["inputs"]
        recorded = ", ".join(f"{key} {value}" for key, value in context["recorded"].items())
        camb = ", ".join(f"{key} {value}" for key, value in context["camb"].items())
        header = [
            f"accuracy grid scan: {os.path.basename(self.project)} {context['family']}, effect {effect}: the "
            f"{label} setting from the {bank} points",
            "script: tests/data_vector/accuracy_grid_scan.py",
            f"grid: {EFFECTS[effect]['grid']}",
            f"points: {inputs['archive']} (sha256 {inputs['archive_sha256']}), "
            f"{len(points)} points",
            f"CAMB: {camb}, N_eff applied {n_eff}",
            f"likelihood {inputs['likelihood']}, shared by every row but for "
            f"{', '.join(EFFECTS[effect]['keys'])}: {recorded}",
            f"threads: {context['threads']} OpenMP per process, {context['size']} process(es)",
            f"reference: {setting_text(effect=effect, setting=reference)}; finer "
            f"reference {setting_text(effect=effect, setting=finer)}",
            "delta chi2 = (d - d_ref)^T C^-1 (d - d_ref), C^-1 the masked inverse "
            f"covariance; '>= 0.2' counts the points at or above {DELTA_CHI2_LIMIT}",
            "time: one table refresh and one cosmolike data vector, mean +- standard "
            f"error over the points, at {TIMING_OMP_THREADS} threads only; reported only",
            abba_line,
        ]
        if context["null_line"] is not None:
            header.append(context["null_line"])
        lines = ["# " + line for line in header]
        lines.append("")
        lines.append("| setting | role | max / median / >= 0.2 | time [ms] |")
        lines.append("|---|---|---|---|")
        for position, setting in enumerate(settings):
            role = "candidate"
            if reference == setting:
                role = "reference"
            if finer == setting:
                role = "finer reference: the reference's own error, no limit"
            milliseconds = 1000.0 * seconds[:, position]
            time_text = "not timed"
            if np.isfinite(milliseconds).all():
                # standard error of the mean: the sample standard deviation
                # (ddof=1 divides by n - 1) over sqrt(n)
                error = float(np.std(milliseconds, ddof=1)) / np.sqrt(len(milliseconds))
                time_text = f"{np.mean(milliseconds):.1f} +- {error:.1f}"
            lines.append(f"| {row_name(setting)} | {role} | "
                         f"{statistics(deltas[:, position])} | {time_text} |")
        lines.append("")
        candidate_text = "; ".join(row_name(candidate) for candidate in candidates)
        lines.append(f"# rule: the first of {candidate_text}, from {row_name(lower_bound)} "
                     f"({bound_source}), with delta chi2 < {DELTA_CHI2_LIMIT} at every one "
                     f"of the {len(points)} points; none passing selects nothing")
        column = deltas[:, settings.index(finer)]
        lines.append(f"# reference to finer: {row_name(reference)} against {row_name(finer)}: "
                     f"maximum delta chi2 {column.max():.4g}, median "
                     f"{np.median(column):.4g}; reported, no limit")
        if "focused" == bank:
            lines.append(f"{MCMC_PREFIX}{selected_text}")
        else:
            lines.append(f"# selected postprocessing setting: {selected_text}")
        text = "\n".join(lines) + "\n"
        print(text, flush=True)
        if selected is not None:
            column = deltas[:, settings.index(selected)]
            failed = int(np.count_nonzero(column >= DELTA_CHI2_LIMIT))
            maximum = float(np.max(column))
            maximum_text = delta_text(maximum)
            print(f"      Selected {bank} grid: {len(column)} checked, "
                  f"{len(column) - failed} passed, {failed} failed · maximum "
                  f"Δχ² {maximum_text} (limit {DELTA_CHI2_LIMIT:g})", flush=True)
        else:
            # nothing passes: report the allowed candidate with the smallest
            # largest delta chi2, and the point where that largest value sits
            allowed = candidates[candidates.index(lower_bound):]
            best_candidate = None
            best_maximum = float("inf")
            best_worst_index = 0
            for candidate in allowed:
                column = deltas[:, settings.index(candidate)]
                worst_index = int(np.argmax(column))
                maximum = float(column[worst_index])
                if maximum < best_maximum:
                    best_candidate = candidate
                    best_maximum = maximum
                    best_worst_index = worst_index
            maximum_text = delta_text(best_maximum)
            point_id = points[best_worst_index][0]
            print(f"      No {bank} grid selected: no allowed candidate passes "
                  f"all {len(points)} points; closest allowed row "
                  f"{row_name(best_candidate)} reaches maximum Δχ² {maximum_text} "
                  f"at point {best_worst_index + 1} (ID {point_id}), "
                  f"limit {DELTA_CHI2_LIMIT:g}", flush=True)
        record = context["record"]
        Path(record).parent.mkdir(parents=True, exist_ok=True)
        with open(record, "w") as f:
            f.write(text)
        # the vectors of every row, for later checks (not published): "ids",
        # "deltas" (n_points, n_settings) and one "vectors_<row name>"
        # (n_points, n_data) per setting
        arrays = {"ids": np.array([seed for seed, _ in points]), "deltas": deltas}
        for setting in settings:
            arrays["vectors_" + row_name(setting)] = np.vstack(
                [results[index][0][setting] for index in range(len(points))])
        np.savez(Path(record).with_suffix(".npz"), **arrays)
        print(f"record written: {record}", flush=True)
        return status

    def install(
        self,
        directory,  # folder of completed scans (--output-dir of the runs)
    ):
        """Copy the records of a folder into tests/data_vector/figures/.

        Returns:
          0; prints every copied file.
        """
        # the records of this script: .txt files whose first word is that of
        # an effect (pk for pk_z and pk_k, lensing, fastpt)
        names = []
        for name in sorted(os.listdir(directory)):
            if not name.endswith(".txt"):
                continue
            for effect in EFFECTS:
                if name.startswith(effect + "_"):
                    names.append(name)
                    break
        if not names:
            raise FileNotFoundError(f"{directory} holds no record of this script")
        for name in names:
            target = os.path.join(self.published, "accuracy_grid_" + name)
            shutil.copyfile(os.path.join(directory, name), target)
            print(f"installed {target}", flush=True)
        return 0

    def apply_selection(
        self,
        record,  # a focused record <effect>_<probe>_focused.txt
        yamls,  # the working copies of a test run (RUN/yamls)
        change_log,  # tab-separated log of every change, or None
    ):
        """Write the MCMC setting of a focused record into the working copies.

        The probe and the effect come from the record name; the setting from
        its "selected MCMC setting" line. No file of the repository is written
        (apply_selected_settings.apply_working).

        Arguments:
          record     = path of a focused record <effect>_<probe>_focused.txt.
          yamls      = folder of the working copies of a test run (RUN/yamls).
          change_log = path of the tab-separated log of the yaml changes, or
                       None (no log).

        Returns:
          0.

        Raises:
          ValueError when the record names no MCMC setting.
        """
        from .survey_reporting import apply_working

        # the probe is the word before "_focused.txt"; the effect is all that
        # precedes it (an effect name may hold underscores)
        path = Path(record)
        suffix = "_focused.txt"
        effect, _, probe = path.name.removesuffix(suffix).rpartition("_")
        if (not path.name.endswith(suffix) or effect not in EFFECTS
                or probe not in self.likelihoods):
            raise ValueError(
                f"Unknown record {path}. Supply <effect>_<probe>_focused.txt "
                "from this project's focused scan."
            )
        candidate = _focused_choice(effect=effect, path=path)
        if candidate is None:
            raise ValueError(f"{path} names no MCMC setting. Check the failed rows.")
        values = dict(zip(EFFECTS[effect]["keys"], candidate, strict=True))
        text = setting_text(effect=effect, setting=candidate)
        made = apply_working(
            folder=yamls,
            likelihoods=self.likelihoods[probe],
            values=values,
            selection=f"accuracy_grid_scan.py --effect {effect} --likelihood {probe}",
            change_log=change_log,
        )
        print(f"working copies: MCMC setting of {effect} ({probe}) {text} "
              f"({len(made)} yaml lines changed in {yamls})", flush=True)
        return 0

    def main(self):
        """Run the scan (or the dry run) of one effect, probe and sample.

        Returns:
          the exit status: 1 when the focused sample selects nothing, else 0.
        """
        parser = argparse.ArgumentParser(description=self.description)
        parser.add_argument("--effect", choices=tuple(EFFECTS), default="pk_z")
        parser.add_argument("--likelihood", choices=("shear", "3x2pt"), default="3x2pt",
                            help="the probe; the effect fixes NLA or TATT")
        parser.add_argument("--bank", choices=("focused", "broad"), default="focused",
                            help="25 focused points (MCMC) or 25 broad (postprocessing)")
        parser.add_argument("--output-dir", default=None,
                            help="folder of the records (default chains/accuracy_grid_scan)")
        parser.add_argument("--dry-run", action="store_true",
                            help="check and time each setting at the first point; "
                                 "write nothing")
        parser.add_argument("--mpi", action="store_true",
                            help="split the points over the MPI processes of mpirun")
        parser.add_argument("--install", default=None, metavar="SCAN_DIRECTORY",
                            help="copy the records of a scan folder into "
                                 "tests/data_vector/figures/ and stop")
        parser.add_argument("--apply-selection", default=None, metavar="FOCUSED_RECORD",
                            help="write the record's MCMC setting into --yamls and stop")
        parser.add_argument("--yamls", default=None, help="working copies of a test run")
        parser.add_argument("--change-log", default=None, help="log of the yaml changes")
        args = parser.parse_args()
        if args.install is not None:
            return self.install(directory=args.install)
        if args.apply_selection is not None:
            if args.yamls is None:
                parser.error("--apply-selection needs --yamls")
            return self.apply_selection(record=args.apply_selection, yamls=args.yamls,
                                   change_log=args.change_log)
        output_dir = args.output_dir
        if output_dir is None:
            output_dir = os.path.join(self.project, "chains",
                                      "accuracy_grid_scan")
        record = os.path.join(os.path.abspath(output_dir),
                              f"{args.effect}_{args.likelihood}_{args.bank}.txt")
        if args.dry_run and args.mpi:
            parser.error("--dry-run runs in one process; drop --mpi")
        communicator = None
        if args.mpi:
            from mpi4py import MPI

            communicator = MPI.COMM_WORLD
        else:
            # the launchers of Open MPI, MPICH, PMIx and MVAPICH set one of
            # these; without --mpi every process would repeat the scan
            for key in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE",
                        "MV2_COMM_WORLD_SIZE"):
                if 1 < int(os.environ.get(key, "1")):
                    parser.error("use --mpi under mpirun")
        return self._run_ranks(
            args=args,
            record=record,
            communicator=communicator,
        )

    def _run_ranks(
        self,
        args,  # parsed scan options
        record,  # file rank zero will write
        communicator,  # MPI communicator, or None for serial runs
    ):
        """Collect errors from model setup as well as prediction failures.

        A rank must reach gather even if its first model could not be
        built. Otherwise the other ranks would wait there forever.
        Rank zero checks all failures before using its local metadata.
        """
        rank = 0
        size = 1
        if communicator is not None:
            rank = communicator.Get_rank()
            size = communicator.Get_size()
        try:
            part, context = self._measure_rank(
                args=args,
                record=record,
                rank=rank,
                size=size,
            )
            if args.dry_run:
                return 0  # The parser allows dry runs only in serial.
        except Exception as error:
            if communicator is None:
                raise
            traceback.print_exc()
            failure = f"rank {rank}: {type(error).__name__}: {error}"
            part = ({}, failure, None, None)
            context = None

        gathered = [part]
        if communicator is not None:
            gathered = communicator.gather(part, root=0)
        status = 0
        if 0 == rank:
            try:
                for item in gathered:
                    if item[1] is not None:
                        raise RuntimeError(f"the scan failed: {item[1]}")
                status = self.summarize(gathered=gathered, context=context)
            except Exception:
                if communicator is None:
                    raise
                traceback.print_exc()
                status = -1

        # Every rank sees the same exit status even when only one failed.
        if communicator is not None:
            status = communicator.bcast(status, root=0)
        if 0 > status:
            raise RuntimeError("Grid scan failed. See the failing rank's traceback.")
        return status

    def _measure_rank(
        self,
        args,  # parsed scan options
        record,  # selected output path
        rank,  # zero-based process index
        size,  # number of processes dividing the rows
    ):
        """Run the rank's strided rows and return its scores and scan metadata.

        The first result travels through MPI. The second stays local so
        the large precision matrix is never sent between ranks.
        """
        threads = required_omp_threads()
        # times only at the timing thread count; accuracy at any count
        timed_threads = None
        if str(threads) == TIMING_OMP_THREADS:
            timed_threads = threads

        # Step 1: the configuration, the points and the physics checks, before
        # the model is built
        u = self.u
        u.require_cocoa_environment()
        effect = args.effect
        family = f"{args.likelihood}_{EFFECTS[effect]['ia']}"
        inputs = self.load_inputs(family=family, bank=args.bank, effect=effect)
        points = inputs["points"]
        camb = {}
        for key in ("halofit_version", "nnu", "standard_neutrino_neff", *u.NATIVE_SCAN_CAMB):
            camb[key] = inputs["info"]["theory"]["camb"]["extra_args"][key]
        settings = list(EFFECTS[effect]["candidates"]) + [EFFECTS[effect]["reference"],
                                                          EFFECTS[effect]["finer"]]

        # Step 2: the FAST-PT null check on the probe's NLA likelihood (rank 0,
        # before the scanned model: each build resets cosmolike's globals)
        null_line = None
        if "fastpt" == effect and 0 == rank:
            null_line = self.nla_null_check(probe=args.likelihood, bank=args.bank)
            print(null_line, flush=True)

        # Step 3: the model and the settings every row shares
        from shared_test_units.projection_suites import _interface, _masked_vector_fn

        ci = _interface(u)
        read_vector = _masked_vector_fn(u, ci)
        local = {}
        abba_line = None
        n_eff = None
        with u.make_model(inputs["info"]) as model:
            like = model.likelihood[inputs["likelihood"]]
            recorded = {}
            for key in RECORDED_KEYS:
                recorded[key] = getattr(like, key, "not declared")
            production = production_setting(effect=effect, like=like)
            if production != EFFECTS[effect]["candidates"][0]:
                raise AssertionError(f"the likelihood's setting {production} is not the "
                                     "first candidate: the rows would not start at the "
                                     "MCMC setting")
            if "python" == EFFECTS[effect]["route"] and like.external_baryon_suppression:
                raise AssertionError("external_baryon_suppression fixes the P(k, z) nodes "
                                     "of get_requirements; the scan needs it off")
            precision = np.array(ci.get_inv_cov_masked(), dtype="float64")
            print(f"plan: {effect} on {family}, {args.bank} sample, {len(points)} points "
                  f"({inputs['archive']}), settings {[row_name(s) for s in settings]}, "
                  f"{threads} OpenMP threads x {size} process(es); record {record}",
                  flush=True)
            print("likelihood: " + ", ".join(f"{k} {recorded[k]}" for k in recorded))
            print("CAMB: " + ", ".join(f"{k} {camb[k]}" for k in camb), flush=True)
            if args.dry_run:
                seed, point = points[0]
                dry_run(
                    model=model,
                    like=like,
                    ci=ci,
                    read_vector=read_vector,
                    effect=effect,
                    point=suites._family_point(model=model, point=point, seed=seed),
                    settings=settings,
                    production=production,
                    precision=precision,
                )
                return None, None

            # Step 4: this process's points: rank, rank + size, ... Every MPI
            # process runs this same code; the stride hands each point to
            # exactly one process (with 2 processes, rank 1 takes the indices
            # 1, 3, 5, ...).
            for index in range(rank, len(points), size):
                start = time.perf_counter()
                seed, point = points[index]
                (
                    vectors,
                    seconds,
                    abba,
                ) = scan_point(
                    model=model,
                    like=like,
                    ci=ci,
                    read_vector=read_vector,
                    effect=effect,
                    point=suites._family_point(model=model, point=point, seed=seed),
                    settings=settings,
                    production=production,
                    rotation=index % len(settings),
                    threads=timed_threads,
                    first=(0 == len(local)),
                )
                if abba is not None:
                    abba_line = abba
                    # CDLL opens the library already loaded, so this is the
                    # OpenMP team in use; then the N_eff CAMB applied
                    native = omp_max_threads(CDLL(ci.__file__))
                    if native != threads:
                        raise AssertionError(f"cosmolike runs {native} OpenMP "
                                             f"threads, OMP_NUM_THREADS asks {threads}")
                    unused_results, transfer = (
                        model.theory["camb.transfers"].get_CAMB_transfers()
                    )
                    n_eff = round(float(transfer.Params.N_eff), 6)
                local[index] = (vectors, seconds)
                print(f"  rank {rank}: point {index + 1}/{len(points)} "
                      f"({time.perf_counter() - start:.1f} s)", flush=True)

        context = {
            "effect": effect,
            "family": family,
            "bank": args.bank,
            "settings": settings,
            "inputs": inputs,
            "precision": precision,
            "recorded": recorded,
            "camb": camb,
            "null_line": null_line,
            "threads": threads,
            "size": size,
            "record": record,
        }
        return (local, None, abba_line, n_eff), context


# Measure numerical settings at a fixed survey point against a common reference.
#
# The configurations (_settings), in a fixed order:
#   ordinary          = the MCMC settings, for context;
#   native L...       = the postprocessing integration setting of the native
#                       selection table with the postprocessing CAMB angular floor;
#   native L... + X   = the baseline with one non-integration control X
#                       raised to its reference value (accuracyboost also
#                       at 1.5 and 2);
#   native L... + raised other controls
#                     = the baseline with every such control raised, with the
#                       postprocessing angular resolution capped below the reference;
#   reference         = every control at u.HIGH_ACCURACY_LIKELIHOOD and the
#                       high CAMB values (integration level 10 in lsst_y1).
# The measured run (--output) and --dry-run need --native-selection.
# --refine-from then rescores the run against references with finer native
# integration and CAMB angular resolution (cost_and_memory.refine).
#
# The published diagnosis carries a receipt (receipt.json in the published
# folder, written by --install with --native-selection): the digests of
# everything the diagnosis is computed from (diagnostic_receipt_parts).
# --check-receipt compares them with today's and prints "cost receipt:
# match" or "cost receipt: repeat" with the parts that differ; a test driver
# runs the diagnosis only after "repeat".

# Each configuration is evaluated untimed at the target (its vector, and
# the warm-up of every cache), then timed at TIMING_COUNT other points. One
# timed point is enough: an evaluation costs seconds to minutes, so the
# ratios between configurations are clear from a single call, and every
# extra point adds one evaluation per configuration.
TIMING_COUNT = 1

LOCAL = ("integration_accuracy_ss", "integration_accuracy_gs", "integration_accuracy_gg")
CMB_LOCAL = ("integration_accuracy_gk", "integration_accuracy_ks", "integration_accuracy_kk")
CLUSTER_LOCAL = (
    "integration_accuracy_cg", "integration_accuracy_n",
    "integration_accuracy_cc", "integration_accuracy_cs",
)
CAMB = ("AccuracyBoost", "k_per_logint", "kmax")


def _local_keys(u):
    """Return the project's optical, CMB-lensing or cluster integration controls."""
    keys = tuple(getattr(u, "ACCURACY_DIAGNOSTIC_LOCAL_KEYS", LOCAL))
    if keys not in (LOCAL, LOCAL + CMB_LOCAL, LOCAL + CLUSTER_LOCAL):
        raise ValueError(
            "ACCURACY_DIAGNOSTIC_LOCAL_KEYS must name ss, gs, gg, "
            "ss, gs, gg, gk, ks, kk, or ss, gs, gg, cg, n, cc, cs in that order"
        )
    return keys


def _validate_points(
    info,  # resolved model and current scientific priors
    like,  # the single Gaussian survey likelihood
    target,  # full sampled coordinates at the suspected failure
    timing,  # TIMING_COUNT full points, other than the target, for timing
):
    """Check explicit coordinates, coupled priors and distinct nuisance/cosmology inputs."""
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior

    prior = Prior(Parameterization(info["params"]), info_prior=info.get("prior"))
    names = set(prior.params)
    if len(timing) != TIMING_COUNT:
        raise ValueError(f"Supply exactly {TIMING_COUNT} timing row(s).")
    rows = [target]
    rows.extend(timing)
    for index, point in enumerate(rows):
        if set(point) != names:
            raise ValueError(f"Row {index} has different sampled names: {set(point) ^ names}")
        values = np.array([point[name] for name in prior.params], dtype=float)
        if not np.isfinite(values).all() or not np.isfinite(prior.logps(x=values)).all():
            raise ValueError(f"Row {index} is outside the supplied model's prior.")
    nuisance = names.intersection(info["likelihood"][like]["params"])
    for label, group in (("nuisance", nuisance), ("cosmology", names - nuisance)):
        # Every timed point must vary both groups independently of the target.
        coordinates = set()
        for point in rows:
            coordinate = []
            for name in sorted(group):
                coordinate.append(point[name])
            coordinates.add(tuple(coordinate))
        if not group or len(coordinates) != 1 + TIMING_COUNT:
            raise ValueError(f"Target and timing rows must have distinct {label} coordinates.")


def _native_setting(
    u,  # project interface: local keys and native likelihood families
    path,  # native_integration_selection.txt of the native scan
    custom,  # True when the diagnosis reads a supplied (--config) point
):
    """Read the postprocessing integration setting of a native selection table.

    The setting is the selected row. A table without a selected row gives
    the row with the smallest largest Delta chi^2 over the families.

    Returns:
      (name, changes, kind): the case name "native L<level>(<factors>)",
      the likelihood overrides {"likelihood": {integration_accuracy and
      the local factors}} and the kind of the choice.
    """
    local_keys = _local_keys(u=u)
    native_table = Path(path).resolve()
    native = np.loadtxt(native_table)
    setting_columns = 1 + len(local_keys)
    families = tuple(getattr(u, "ACCURACY_DIAGNOSTIC_NATIVE_FAMILIES", ()))
    n_families = len(families) if families else 6
    # One distance and one time per family, then total time and two flags.
    expected_columns = setting_columns + 2 * n_families + 3
    if (native.ndim != 2 or native.shape[0] < 1 or
            native.shape[1] != expected_columns or
            not np.isfinite(native).all()):
        raise ValueError(
            f"Expected a native candidate table for {n_families} families "
            f"with {setting_columns} setting columns ({expected_columns} columns total)"
        )
    if families:
        headings = []
        for line in native_table.read_text().splitlines():
            if line.startswith("# integration_accuracy "):
                headings.append(line.removeprefix("# ").split())
        expected_heading = ["integration_accuracy", *local_keys]
        expected_heading += [f"max_delta_chi2_{family}" for family in families]
        expected_heading += [f"time_s_{family}" for family in families]
        expected_heading += ["time_s_total", "passes", "selected"]
        if len(headings) != 1 or headings[0] != expected_heading:
            raise ValueError("Native selection table has different controls or likelihood families")
    # The selected row may fail the pass flag: when no candidate passes,
    # the scan still selects the smallest largest Delta chi^2 (ties: the smaller
    # largest-per-family median) and records a warning. Tables written
    # before that rule select no failing row, so both kinds read here.
    if not np.all(np.isin(native[:, -2:], [0, 1])):
        raise ValueError("Native selected and passing flags must be 0 or 1")
    chosen = np.flatnonzero(native[:, -1] == 1)
    if len(chosen) > 1:
        raise ValueError("Multiple native settings selected")
    if len(chosen) == 1:
        row = native[chosen[0]]
        kind = "accepted_native_tail_choice"
        if 0 == row[-2]:
            kind = "native_choice_without_passing_candidate"
    else:
        # An unresolved survey still gets its best measured high-grid case.
        row = native[np.argmin(native[:, setting_columns:setting_columns + n_families].max(axis=1))]
        kind = "best_accuracy_without_native_acceptance"
    if custom:
        kind = f"project_scan_{kind}_retested_at_custom_point"
    level = int(row[0])
    factors = []
    for value in row[1:setting_columns]:
        factors.append(float(value))
    changes = {"likelihood": {"integration_accuracy": level}}
    for key, factor in zip(local_keys, factors, strict=True):
        changes["likelihood"][key] = factor
    factor_label = ",".join(f"{factor:g}" for factor in factors)
    return f"native L{level}({factor_label})", changes, kind


def _settings(
    u,  # project's pushed native accuracy controls
    info,  # resolved ordinary model (never mutated)
    like,  # component name of the survey
    overrides,  # optional numerical reference overrides by component
    native=None,  # (name, changes) of _native_setting, or None
):
    """Return the configurations of the diagnosis in their fixed order.

    The order: the MCMC settings ("ordinary"), the baseline (the MCMC
    settings with the postprocessing integration and angular settings), the
    baseline with one non-integration control raised to its reference
    value, each in turn (likelihood controls, then CAMB), the baseline
    with all of them raised, and the reference. The combined postprocessing
    controls retain the postprocessing angular boost (2 or 3). The native scan
    selects the integration controls.

    With native None only the reference is returned (the accuracy-only
    reference reads nothing else).
    """
    local_keys = _local_keys(u=u)
    normal = {
        "likelihood": info["likelihood"][like],
        "camb": info["theory"]["camb"]["extra_args"],
    }
    high = {"likelihood": dict(u.HIGH_ACCURACY_LIKELIHOOD), "camb": {}}
    for key in CAMB:
        high["camb"][key] = HIGH_ACCURACY_CAMB_EXTRA_ARGS[key]
    high["camb"]["lAccuracyBoost"] = CAMB_ANGULAR_FINE
    angular = normal["camb"].get("lAccuracyBoost")
    post_angular = post_angular_boost(mcmc_angular=angular)
    for group, options in high.items():
        for key, value in options.items():
            options[key] = max(normal[group][key], value)
    for group, options in overrides.items():
        if group not in high or not isinstance(options, dict):
            raise ValueError("Reference overrides use likelihood and camb mappings.")
        allowed = set(high[group])
        if group == "likelihood":
            allowed.update(local_keys)
        for key, value in options.items():
            if key not in allowed:
                raise ValueError(f"Unsupported numerical override: {group}.{key}")
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f"{group}.{key} requires a numerical value.")
            if key in ("lmax", "integration_accuracy", "k_per_logint") and type(value) != int:
                raise ValueError(f"{group}.{key} requires an integer.")
            if "integration_accuracy" == key:
                if not 0 <= value <= 126:
                    raise ValueError("The reference integration level must be in [0, 126].")
            elif value <= 0:
                raise ValueError(f"{group}.{key} must be positive.")
            if not np.isfinite(value) or value < normal[group][key]:
                raise ValueError(f"{group}.{key} must keep or raise the ordinary setting.")
            if "lAccuracyBoost" == key and value != CAMB_ANGULAR_FINE:
                raise ValueError(
                    f"Reference CAMB lAccuracyBoost must be {CAMB_ANGULAR_FINE:g} "
                    "to keep a distinct finer setting."
                )
            high[group][key] = value
    if native is None:
        return {"reference": high}

    # The baseline and the candidates built on it. A control enters when
    # its reference value is above the baseline value; accuracyboost also
    # takes the intermediate steps 1.5 and 2 (each costs little).
    base_name, native_changes = native
    base_changes = deepcopy(native_changes)
    base_changes.setdefault("camb", {})["lAccuracyBoost"] = post_angular
    integration = ("integration_accuracy", *local_keys)
    candidates = {"ordinary": {}, base_name: deepcopy(base_changes)}
    raised = deepcopy(base_changes)
    for group, options in high.items():
        for key, stop in options.items():
            if key in integration:
                continue
            base = base_changes.get(group, {}).get(key, normal[group][key])
            values = [stop]
            if key == "accuracyboost":
                values = [min(1.5, stop), min(2, stop), stop]
            for value in values:
                if value <= base:
                    continue
                changes = deepcopy(base_changes)
                changes.setdefault(group, {})[key] = value
                candidates[f"{base_name} + {group}.{key}={value:g}"] = changes
            if stop > base and key != "lAccuracyBoost":
                raised.setdefault(group, {})[key] = stop
    # The combined fallback raises the remaining controls at the same
    # postprocessing angular level. The isolated trial above varies angle.
    candidates[f"{base_name} + raised other controls"] = raised
    candidates["reference"] = high
    return candidates


def _read_inputs(
    u,  # survey test helpers
    args,  # parsed command options
):
    """Load the teaching example or a supplied model with its complete input points.

    args.native_selection (a native selection table, or None) gives the
    baseline of the configurations; without it only the reference is
    built (_settings).

    Returns:
      (info, like, target, timing, cases, label, hashes, expected_score,
      native_choice): native_choice is {"kind", "setting", "case_name",
      "high_controls_case_name"}, or None without a table.
    """
    from cobaya.input import update_info
    from cobaya.yaml import yaml_load_file

    expected_score = None
    scores = None
    if args.config:
        if args.point is None or args.timing_points is None or args.seed is not None:
            raise ValueError("--config requires --point and --timing-points.")
        source = args.config.resolve()
        info = yaml_load_file(str(source))
        info.pop("sampler", None)
        info.pop("output", None)
        info = update_info(info)
        if "camb" not in info["theory"] or len(info["likelihood"]) != 1:
            raise ValueError("Supply one Gaussian survey likelihood and the CAMB provider.")
        like = next(iter(info["likelihood"]))
        if like not in {case["likelihood"] for case in u.EXAMPLES.values()}:
            raise ValueError(f"The project interface does not own likelihood {like}.")
        target = yaml_load_file(str(args.point))
        table = np.genfromtxt(args.timing_points, names=True, ndmin=1)
        timing = []
        for row in table:
            timing.append({name: float(row[name]) for name in table.dtype.names})
        sources = [source, args.point, args.timing_points]
        label = "Supplied parameter point"
        provenance = args.point.with_name("provenance.json")
        if provenance.is_file():
            metadata = json.loads(provenance.read_text())
            supplied_label = metadata.get("point_label")
            if supplied_label is not None:
                if not isinstance(supplied_label, str) or not supplied_label.strip():
                    raise ValueError("Point provenance has an invalid point_label.")
                label = supplied_label.strip()
    else:
        if args.point is not None or args.timing_points is not None:
            raise ValueError("Use --config with custom point and timing files.")
        example = "example2"
        info, center = nmodels_current_info(u=u, example=example)
        case = u.EXAMPLES[example]
        like = case["likelihood"]
        tests = Path(u.TESTS_DIR)
        source = tests.parent / case["provenance"]
        seed = 191 if args.seed is None else args.seed
        broad_path = Path(tests_path(u, u.NMODELS_POINT_TABLES[example][0]))
        with np.load(broad_path, allow_pickle=False) as saved:
            seeds = list(saved["seeds"])
        if seed not in seeds:
            raise ValueError(f"Unknown saved broad-point seed {seed}.")
        index = seeds.index(seed)
        broad, _ = nmodels_draw(u=u, example=example)
        target = broad[index]
        # Some standalone timing studies use an archived joint 95% bank
        # pinned by its full file hash. Keep that validator separate from
        # the current 68%/95% draw and its replay checks.
        if getattr(u, "ACCURACY_DIAGNOSTIC_ARCHIVED_TIMING", False):
            from .fourier_scans import archived_focused_points

            focused, _ = archived_focused_points(
                u=u, example=example, info=info, center=center,
            )
        else:
            focused, _ = nmodels_focused_points(u=u, example=example)
        timing = focused[:TIMING_COUNT]
        scores = Path(tests_path(u, case["nmodels_broad_scores"]))
        focused_path = Path(tests_path(u, u.NMODELS_FOCUSED_POINT_TABLES[example][0]))
        sources = [source, broad_path, focused_path, scores]
        label = f"{dict(u.NMODELS_EXAMPLES)[example]}, seed {seed}"
    info["likelihood"][like]["print_datavector"] = False
    allowed = getattr(u, "ACCURACY_DIAGNOSTIC_ALLOWED_LIKELIHOODS", None)
    if allowed is not None and like not in allowed:
        raise ValueError(f"The cost diagnostic does not support {like}.")
    info["timing"] = True
    info["stop_at_error"] = True
    info["debug"] = 30
    _validate_points(info=info, like=like, target=target, timing=timing)
    if info["likelihood"][like].get("use_emulator", 0):
        raise ValueError("Supply the native survey likelihood for numerical diagnostics.")
    overrides = {}
    if args.reference_overrides:
        overrides = yaml_load_file(str(args.reference_overrides))
        sources.append(args.reference_overrides)
    native = None
    native_choice = None
    if args.native_selection is not None:
        name, changes, kind = _native_setting(
            u=u,
            path=args.native_selection,
            custom=args.config is not None,
        )
        native = (name, changes)
        setting = [changes["likelihood"]["integration_accuracy"]]
        for key in _local_keys(u=u):
            setting.append(changes["likelihood"][key])
        native_choice = {
            "kind": kind,
            "setting": setting,
            "case_name": name,
            "high_controls_case_name": f"{name} + raised other controls",
        }
        sources.append(Path(args.native_selection))
    cases = _settings(
        u=u,
        info=info,
        like=like,
        overrides=overrides,
        native=native,
    )
    if scores is not None and args.reference_overrides is None:
        score_matches = nmodels_score_matches_angular_grid(
            scores=scores,
            ordinary_angular=info["theory"]["camb"]["extra_args"]["lAccuracyBoost"],
            reference_angular=cases["reference"]["camb"]["lAccuracyBoost"],
        )
        if score_matches:
            expected_score = float(np.loadtxt(scores, ndmin=2)[index, 2])
    # hashes = {file: SHA-256} of the input files (yaml text, point
    # tables, scores): a receipt saved as input_sha256, never compared.
    # A refinement compares the record's own target, timing points,
    # cases and tolerance, plus the computation identity.
    # the keys name the committed files (stable_path), so a file of a test
    # run's folder is labelled as tests/... and never by its job folder
    from .baseline_yamls import stable_path

    project = Path(u.TESTS_DIR).parent.resolve()
    hashes = {}
    for path in sources:
        name = os.path.relpath(stable_path(path.resolve()), project)
        hashes[name] = sha256(path.read_bytes()).hexdigest()
    return info, like, target, timing, cases, label, hashes, expected_score, native_choice


def diagnostic_computation_identity(
    u,  # project interface; its tests folder locates Cocoa and the project
):
    """Return the computation identity of this project.

    It is common.computation_sources_digest of the project's sources.

    Arguments:
      u = the project's cocoa_test_utils module.

    Returns:
      the SHA-256 digest of the CosmoLike, Cobaya, CAMB, likelihood,
      interface and data sources (str).
    """
    from .common import computation_sources_digest

    tests = Path(u.TESTS_DIR).resolve()
    return computation_sources_digest(
        cocoa_root=tests.parents[2],
        project=tests.parent.name,
    )


def _measure(
    u,  # project's model builder and native survey interface
    info,  # resolved settings for this single configuration
    like_name,  # Gaussian survey likelihood
    target,  # fixed point, also used for the untimed warm-up
    timing,  # TIMING_COUNT changing points for cost, or empty for accuracy-only reference
    precision,  # masked survey precision from the reference, or None
    threads,  # required OpenMP count, with one BLAS thread
    timed_vectors=None,  # optional list receiving each survey mean after both timers stop
):
    """Capture the target mean and optionally time the changing points."""

    # Select the survey vector reader before constructing the expensive model.
    ci = _interface(u)
    cluster_space = bool(getattr(u, "ACCURACY_DIAGNOSTIC_CLUSTER", False))
    allowed = getattr(u, "ACCURACY_DIAGNOSTIC_ALLOWED_LIKELIHOODS", None)
    if allowed is not None and like_name not in allowed:
        raise ValueError(f"The cost diagnostic does not support {like_name}.")
    read_vector = (ci.compute_data_vector_cluster_masked if cluster_space
                   else _masked_vector_fn(u, ci))
    with u.make_model(info) as model:
        like = model.likelihood[like_name]
        result = model.logposterior(target, cached=False)
        if not np.isfinite(result.logpost):
            raise ValueError("The target has a nonfinite posterior under these settings.")
        _check_native_threads(ci=ci, expected=threads)

        # The live masked precision must agree with the reference used for scores.
        metric = np.array(
            ci.get_inv_cov_masked_cluster() if cluster_space else ci.get_inv_cov_masked()
        )
        if precision is not None:
            np.testing.assert_array_equal(metric, precision)
        vector = np.array(read_vector(), dtype=float)
        observed_residual = vector - np.asarray(
            ci.get_dv_masked_cluster() if cluster_space else ci.get_dv_masked()
        )
        np.testing.assert_allclose(
            -2.0 * result.loglike,
            observed_residual @ metric @ observed_residual,
            rtol=1e-9,
            atol=1e-9,
        )

        # A readback is the value CAMB actually adopted after initialization;
        # compare it with the requested YAML control before scoring the trial.
        requested = info["theory"]["camb"]["extra_args"]
        _, transfer = model.theory["camb.transfers"].get_CAMB_transfers()
        params = transfer.Params
        readback = {
            "AccuracyBoost": params.Accuracy.AccuracyBoost,
            "lAccuracyBoost": params.Accuracy.lAccuracyBoost,
            "k_per_logint": params.Transfer.k_per_logint,
            "effective_kmax": params.Transfer.kmax,
        }
        for key in ("AccuracyBoost", "lAccuracyBoost", "k_per_logint"):
            if readback[key] != requested[key]:
                raise ValueError(
                    f"CAMB applied {key}={readback[key]}; requested {requested[key]}."
                )
        if readback["effective_kmax"] < requested["kmax"]:
            raise ValueError("Effective CAMB kmax falls below the requested cutoff.")
        readback["requested_kmax"] = requested["kmax"]

        # Check the native likelihood controls against the same resolved input.
        native_controls = (
            *u.HIGH_ACCURACY_LIKELIHOOD,
            *_local_keys(u=u),
            "lmax_nonlimber",
            "nonlimber_accuracyboost",
            "nonlimber_tolerance_gg",
            "nonlimber_tolerance_gs",
            "nonlimber_zmax",
            "nonlimber_lowrank_gg",
            "nonlimber_lowrank_rank",
            "nonlimber_lowrank_lmax",
        )
        for key in native_controls:
            if key not in info["likelihood"][like_name]:
                continue
            readback[key] = getattr(like, key)
            if readback[key] != info["likelihood"][like_name][key]:
                raise ValueError(f"Likelihood did not adopt requested {key}.")

        # An accuracy-only reference stops before the changing-point timing loop.
        if not timing:
            return vector, metric, readback, [], []

        # Separate wall time from the native likelihood timer at each changing point.
        elapsed = []
        survey = []
        for index, point in enumerate(timing, start=1):
            before = like.timer.time_sum
            start = perf_counter()
            result = model.logposterior(point, cached=False)
            elapsed.append(perf_counter() - start)
            survey.append(like.timer.time_sum - before)
            if elapsed[-1] <= survey[-1]:
                raise RuntimeError(
                    f"Timing row {index}: CosmoLike component exceeds its enclosing wall time."
                )
            if not np.isfinite(result.logpost):
                raise ValueError(f"Nonfinite posterior at timing row {index}.")
            if timed_vectors is not None:
                timed_vectors.append(np.array(read_vector(), dtype=float))
        if len(timing) != like.timer.n_avg() or min(survey) <= 0:
            raise RuntimeError("The likelihood timer did not measure all changing points.")
        _check_native_threads(ci=ci, expected=threads)
    return vector, metric, readback, elapsed, survey


def _check_rank_errors(
    mpi_comm,  # communicator, or None for serial execution
    error,  # local failure text, or None when preparation succeeded
):
    """Reject rank preparation failures before any rank enters the next collective."""
    errors = [error]
    if mpi_comm is not None:
        errors = mpi_comm.allgather(error)
    failures = []
    for failure in errors:
        if failure is not None:
            failures.append(failure)
    if failures:
        raise RuntimeError("Diagnostic rank failure: " + "; ".join(failures))


def _check_root_error(
    mpi_comm,  # communicator, or None for serial execution
    error,  # root failure text, or None when the operation succeeded
):
    """Make every rank reject a failed root operation before its next collective."""
    if mpi_comm is not None:
        error = mpi_comm.bcast(error, root=0)
    if error is not None:
        raise RuntimeError(error)


def _measure_cases(
    u,  # project model builder and native interface
    info,  # resolved ordinary model
    like,  # survey likelihood name
    target,  # shared warm-up and accuracy point
    timing,  # changing points in their measured order
    cases,  # ordered configuration names and numerical overrides
    threads,  # OpenMP threads per process
    precision=None,  # common masked survey precision, when already known
    mpi_comm=None,  # MPI communicator, or None for serial execution
    measure_fn=_measure,  # complete single-configuration measurement
    paired_case_name=None,  # native case measured on the ordinary case's rank
    target_only_cases=(),  # cases needing only the target vector, without cost timing
):
    """Measure whole configurations and gather ordered results on rank zero.

    Each model retains its target warm-up and complete changing-point sequence.
    All ranks check input agreement and failures before gathering vectors and
    timing lists. Rank zero receives (measurements, precision); workers receive
    (None, None). The model context closes on the rank that built it.
    """
    rank = 0
    size = 1
    if mpi_comm is not None:
        rank = mpi_comm.Get_rank()
        size = mpi_comm.Get_size()
        signature = None
        error = None
        try:
            serialized = json.dumps({
                "info": info,
                "target": target,
                "timing": timing,
                "cases": cases,
                "threads": threads,
                "paired_case_name": paired_case_name,
                "target_only_cases": sorted(target_only_cases),
            }, sort_keys=True)
            encoded = serialized.encode()
            input_hash = sha256(encoded)
            signature = input_hash.hexdigest()
        except Exception as exc:
            error = f"Rank {rank} input serialization failed: {type(exc).__name__}: {exc}"
        _check_rank_errors(mpi_comm=mpi_comm, error=error)
        signatures = mpi_comm.allgather(signature)
        if 1 != len(set(signatures)):
            raise ValueError("MPI ranks loaded different model, point or timing inputs")
    if set(target_only_cases) - set(cases):
        raise ValueError("Target-only cases must name requested configurations")
    if paired_case_name is not None:
        if (not isinstance(paired_case_name, str) or
                paired_case_name in ("ordinary", "reference") or
                "ordinary" not in cases or paired_case_name not in cases):
            raise ValueError(
                f"Cannot pair ordinary with {paired_case_name!r}: both distinct "
                "ordinary and native cases must be present; check the native selection"
            )
    local = {}
    local_metric = precision
    error = None
    # Assign each whole configuration to one rank. Paired ordinary/native
    # settings stay on rank zero so their timing context is the same.
    try:
        with chdir(os.environ["ROOTDIR"]):
            next_owner = 1
            for index, (name, changes) in enumerate(cases.items()):
                owner = index % size
                if paired_case_name is not None:
                    if name in ("ordinary", paired_case_name):
                        owner = 0
                    else:
                        owner = next_owner % size
                        next_owner += 1
                if rank != owner:
                    continue
                trial = deepcopy(info)
                trial["likelihood"][like].update(changes.get("likelihood", {}))
                trial["theory"]["camb"]["extra_args"].update(changes.get("camb", {}))
                if 0 == rank:
                    print(f"measuring {name}", flush=True)
                case_timing = [] if name in target_only_cases else timing
                measured = measure_fn(
                    u=u,
                    info=trial,
                    like_name=like,
                    target=target,
                    timing=case_timing,
                    precision=local_metric,
                    threads=threads,
                )
                (
                    vector,
                    metric,
                    readback,
                    elapsed,
                    survey,
                ) = measured
                if not np.isfinite(vector).all() or not np.isfinite(metric).all():
                    raise ValueError(f"{name}: nonfinite vector or masked precision")
                if len(elapsed) != len(case_timing) or len(survey) != len(case_timing):
                    raise ValueError(f"{name}: incomplete changing-point timings")
                wall = np.asarray(elapsed, dtype=float)
                native = np.asarray(survey, dtype=float)
                if wall.shape != (len(case_timing),) or native.shape != (len(case_timing),):
                    raise ValueError(f"{name}: changing-point timings must be one-dimensional")
                if not np.isfinite(wall).all() or not np.isfinite(native).all():
                    raise ValueError(f"{name}: nonfinite changing-point timings")
                if np.any(native <= 0) or np.any(wall <= native):
                    raise ValueError(f"{name}: invalid enclosing/component timing pair")
                if local_metric is None:
                    local_metric = metric
                np.testing.assert_array_equal(metric, local_metric)
                local[name] = (vector, readback, elapsed, survey)
    except Exception as exc:
        error = f"Rank {rank}: {type(exc).__name__}: {exc}"
    if mpi_comm is None:
        if error is not None:
            raise RuntimeError(error)
        return local, local_metric
    _check_rank_errors(mpi_comm=mpi_comm, error=error)
    # Before gathering, compare the shape, dtype and bytes of each rank's
    # precision matrix; a mixed metric would make residuals incomparable.
    digest = None
    error = None
    try:
        if local_metric is not None:
            contiguous_metric = np.ascontiguousarray(local_metric)
            metric_bytes = contiguous_metric.tobytes()
            metric_hash = sha256(metric_bytes)
            digest = metric_hash.hexdigest()
            digest = (local_metric.shape, str(local_metric.dtype), digest)
    except Exception as exc:
        error = f"Rank {rank} precision digest failed: {type(exc).__name__}: {exc}"
    _check_rank_errors(mpi_comm=mpi_comm, error=error)
    gathered = mpi_comm.gather((local, digest), root=0)
    ordered = None
    error = None
    if 0 == rank:
        # Reassemble in the caller's case order; MPI arrival order is not a
        # scientific ordering and duplicates mean a configuration ran twice.
        try:
            combined = {}
            expected_digest = None
            for measurements, metric_digest in gathered:
                if metric_digest is not None:
                    if expected_digest is None:
                        expected_digest = metric_digest
                    if expected_digest != metric_digest:
                        raise ValueError("MPI configurations have different masked precision matrices")
                for name, measured in measurements.items():
                    if name in combined:
                        raise ValueError(f"Duplicate MPI configuration {name}")
                    combined[name] = measured
            if set(combined) != set(cases):
                raise ValueError("MPI results do not contain every requested configuration")
            ordered = {}
            for name in cases:
                ordered[name] = combined[name]
        except Exception as exc:
            error = f"MPI result validation failed: {type(exc).__name__}: {exc}"
    _check_root_error(mpi_comm=mpi_comm, error=error)
    if 0 != rank:
        return None, None
    return ordered, local_metric


def plot_diagnostic(directory):
    """Redraw fixed-point residuals and observed mean costs from the saved record."""
    # The reference timing and score must be finite before they define the plot scale
    # and acceptance bands.
    import matplotlib
    import matplotlib.pyplot as plt

    record = json.loads((directory / "diagnostic.json").read_text())
    unverified = record.get("reference_status") == "unverified"
    results = record["results"]
    reference_wall = results["reference"]["mean_wall_seconds"]
    reference_cosmolike = results["reference"]["mean_likelihood_seconds"]
    if not np.isfinite([reference_wall, reference_cosmolike]).all() or min(
        reference_wall, reference_cosmolike
    ) <= 0:
        raise ValueError("Reference runtimes must be finite and positive.")
    rows = np.arange(len(results))
    # Keep temporary plot style local so diagnostic rendering does not affect later
    # figures.
    with matplotlib.rc_context():
        set_figure_style()
        fig, (accuracy, wall_cost, native_cost) = plt.subplots(
            1, 3, sharey=True,
            figsize=(11, max(7, 1.5 + 0.28 * len(results))),
            layout="constrained",
        )
        labels = []
        for row, (name, measurement) in enumerate(results.items()):
            labels.append(name.replace("likelihood.", "").replace("camb.", "CAMB "))
            if "ordinary" == name:
                labels[-1] = "MCMC settings"
            distance = measurement["delta_chi2"]
            finer_distance = measurement.get("delta_chi2_finer")
            passed = not unverified and distance < record["limit"] and (
                finer_distance is None or finer_distance < record["limit"]
            )
            symbol = "o" if passed else "x"
            color = "#0072B2" if passed else "#D55E00"
            if unverified:
                symbol = "o" if distance < record["limit"] else "x"
                color = "#E69F00"
            if "reference" == name:
                labels[-1] = "reference (zero by definition)"
                symbol = "D"
                color = "0.5"
            accuracy.plot(distance, row, symbol, color=color)
            wall_change = 100 * (measurement["mean_wall_seconds"] / reference_wall - 1)
            cosmolike_change = 100 * (
                measurement["mean_likelihood_seconds"] / reference_cosmolike - 1
            )
            wall_cost.plot(wall_change, row, "o", color="#0072B2")
            native_cost.plot(cosmolike_change, row, "^", color="#E69F00")
        accuracy.axvline(record["limit"], linestyle="--", color="0.35")
        accuracy.set_xscale("symlog", linthresh=record["limit"] / 10)
        largest = max(item["delta_chi2"] for item in results.values())
        accuracy.set_xlim(left=0, right=1.5 * max(largest, record["limit"]))
        accuracy.set_xlabel(r"Prediction distance $\Delta\chi^2$")
        accuracy.set_yticks(rows, labels=labels)
        if len(rows) > 24:
            accuracy.tick_params(axis="y", labelsize=9)
        accuracy.invert_yaxis()
        wall_cost.set_title("CAMB + CosmoLike")
        native_cost.set_title("CosmoLike")
        wall_cost.set_xlabel("Change from full reference [%]")
        native_cost.set_xlabel("Change from CosmoLike reference [%]")
        for axis in (wall_cost, native_cost):
            axis.axvline(0, linestyle="--", color="0.35")
        title = (
            f"{record['point_label']} · {record['omp_threads']} OpenMP threads; "
            f"{record['blas_threads']} BLAS thread"
        )
        note = record.get("reference_note")
        if note:
            if unverified:
                title += f"\nReference: {note}; independent finer-grid convergence unverified"
            else:
                title += f"\nReference: {note}; pass requires both reference distances < {record['limit']:g}"
        fig.suptitle(title)
        fig.savefig(directory / "accuracy_cost.png", dpi=180)
        plt.close(fig)


# The receipt of a published diagnosis, next to its files.
RECEIPT_NAME = "receipt.json"


def diagnostic_receipt_parts(
    u,  # project interface; its tests folder locates Cocoa and the project
    seed,  # saved broad-point seed of the target (None: the default, 191)
    native_selection,  # the native selection table: the baseline of the cases
):
    """Return the digest of every part the published diagnosis is computed from.

    No model is built. The parts:
      store_identity     = the source files of the computation (CosmoLike,
                           Cobaya, CAMB, the likelihood, the interface and
                           the data) and the model physics (params, prior,
                           theory options; reference_store.physics_digest);
      numerical_settings = the resolved likelihood block and CAMB
                           extra_args of the example (after Cobaya's
                           update_info), the MCMC baseline of the grid;
      points             = the target and the timing points (names and
                           values; reference_store.points_digest);
      native_selection   = the bytes of the native selection table;
      grid               = the configurations (_settings, built on the
                           native selection), the seed, the local factors
                           of the refinement and the limit.
    Test scripts, thread counts and timings are not parts: they change no
    computed number. check_diagnostic_receipt compares the thread count of
    the published times separately.

    Arguments:
      u                = the project's cocoa_test_utils module.
      seed             = the target seed, or None for the default.
      native_selection = path of native_integration_selection.txt.

    Returns:
      dict {part name: SHA-256 digest}.
    """
    # The receipt binds point rows, native controls, and grid values to the diagnostic
    # being published.
    from . import reference_store

    inputs = argparse.Namespace(
        config=None,
        point=None,
        timing_points=None,
        seed=seed,
        reference_overrides=None,
        native_selection=Path(native_selection),
    )
    (
        info,
        like,
        target,
        timing,
        cases,
        _,
        _,
        _,
        _,
    ) = _read_inputs(u=u, args=inputs)
    tests = Path(u.TESTS_DIR).resolve()
    cocoa_root = tests.parents[2]
    numerical = {
        "likelihood": info["likelihood"][like],
        "camb": info["theory"]["camb"]["extra_args"],
    }
    identity = {
        "computation_sources_sha256": diagnostic_computation_identity(u=u),
        "physics_sha256": reference_store.physics_digest(info=info, cocoa_root=cocoa_root),
    }
    # Portable paths let the same calculation identity survive relocation of the
    # checkout.
    portable_numerical = reference_store.portable(value=numerical, cocoa_root=cocoa_root)
    point_rows = [target]
    point_rows.extend(timing)
    return {
        "store_identity": reference_store.canonical_digest(value=identity),
        "numerical_settings": reference_store.canonical_digest(value=portable_numerical),
        "points": reference_store.points_digest(points=point_rows),
        "native_selection": sha256(Path(native_selection).read_bytes()).hexdigest(),
        "grid": _diagnostic_grid_digest(u=u, cases=cases, seed=seed),
    }


def _diagnostic_grid_digest(
    u,  # survey test settings
    cases,  # ordered numerical overrides of all diagnostic cases
    seed,  # target point seed, or None for the default
):
    """Return the shared provenance digest for a measured grid and its receipt.

    Arguments:
      u     = the project's cocoa_test_utils module.
      cases = numerical likelihood and CAMB overrides for each cost case.
      seed  = integer key of the broad target point, or None for the default.

    Returns:
      SHA-256 fingerprint of the numerical grid and refinement policy.
    """
    grid = {
        "cases": cases,
        "seed": 191 if seed is None else seed,
        "anchor_local_factor": getattr(
            u, "ACCURACY_DIAGNOSTIC_ANCHOR_LOCAL_FACTOR", None,
        ),
        "finer_local_factor": getattr(u, "ACCURACY_DIAGNOSTIC_FINER_LOCAL_FACTOR", None),
        "finer_camb_angular_floor": CAMB_ANGULAR_ULTRA,
        "limit": float(u.CHI2_TOLERANCE),
    }
    return reference_store.canonical_digest(value=grid)


def check_diagnostic_receipt(
    u,  # project interface
    seed,  # saved broad-point seed of the target (None: 191)
    native_selection,  # the native selection table: the baseline of the cases
    published,  # folder of the published diagnosis
):
    """Print whether the published diagnosis was computed from today's parts.

    Arguments:
      u                = the project's cocoa_test_utils module.
      seed             = the target seed, or None.
      native_selection = path of native_integration_selection.txt.
      published        = the published folder holding receipt.json.

    Returns:
      0. The printed line is "cost receipt: match" when every part of the
      receipt equals today's and the published times were measured at the
      timing thread count, else "cost receipt: repeat: <reason>".
    """
    path = Path(published) / RECEIPT_NAME
    record = Path(published) / "diagnostic.json"
    for required in (path, record):
        if not required.is_file():
            print(f"cost receipt: repeat: {required} does not exist", flush=True)
            return 0
    saved = json.loads(path.read_text())["parts"]
    today = diagnostic_receipt_parts(
        u=u,
        seed=seed,
        native_selection=native_selection,
    )
    differing = []
    for name in sorted(set(saved) | set(today)):
        if saved.get(name) != today.get(name):
            differing.append(name)
    # the published times are reused only at the timing thread count
    timed = json.loads(record.read_text())["omp_threads"]
    if str(timed) != TIMING_OMP_THREADS:
        print(f"cost receipt: repeat: the published times use {timed} OpenMP threads, "
              f"the timing count is {TIMING_OMP_THREADS}", flush=True)
    elif differing:
        print(f"cost receipt: repeat: these parts differ from {path}: "
              f"{', '.join(differing)}", flush=True)
    else:
        print("cost receipt: match", flush=True)
    return 0


# The files of a completed diagnosis that a project publishes (its
# README links them): the record, the vectors, the reference stability
# and the figure diagnose --replot draws.
PUBLISHED_FILES = (
    "diagnostic.json",
    "vectors.npz",
    "reference_stability.npz",
    "accuracy_cost.png",
)


def install_diagnostic(
    directory,  # folder of a completed diagnosis (--output or --refine-from run)
    published,  # folder of the published records
    receipt_parts=None,  # diagnostic_receipt_parts of today, or None (no receipt)
    identity=None,  # diagnostic_computation_identity of today, with receipt_parts
):
    """Copy a completed diagnosis into the project's published folder.

    A diagnosis is complete when its folder holds complete.rc with the
    status 0 (the measured and refined runs write it last) and every file
    of PUBLISHED_FILES; accuracy_cost.png comes from diagnose --replot.
    reference_stability.npz exists only after a refinement against a
    finer reference; a folder without it publishes the other files and
    removes nothing. In the published diagnostic.json the field
    reference_stability_sha256 is the checksum of this run's reference,
    or null when this run supplied none.

    With receipt_parts, the receipt (receipt.json) is written after the
    files: {"parts": receipt_parts}. The diagnosis must have been computed
    with today's sources (its record's computation_identity equals
    identity), so the receipt never names parts the files did not come
    from.

    Arguments:
      directory     = the completed diagnosis folder.
      published     = the published folder, for example
                      projects/<project>/tests/data_vector/figures/accuracy_diagnostic.
      receipt_parts = diagnostic_receipt_parts() of today, or None.
      identity      = diagnostic_computation_identity() of today (with receipt_parts).

    Returns:
      0. Each copied file prints "Installed" with "CHANGED" when its
      bytes differ from the published file, "unchanged" otherwise.

    Raises:
      FileNotFoundError when complete.rc, diagnostic.json, vectors.npz
      or accuracy_cost.png is missing; ValueError when complete.rc does
      not hold 0, or when receipt_parts is given and the diagnosis has
      another computation identity than today's.
    """
    # A complete marker and matching receipt are required before any diagnostic files
    # replace published results.
    import shutil

    directory = Path(directory)
    published = Path(published)
    marker = directory / "complete.rc"
    if not marker.is_file():
        raise FileNotFoundError(f"{directory} has no complete.rc; the diagnosis did not finish.")
    if "0" != marker.read_text().strip():
        raise ValueError(f"{marker} holds {marker.read_text().strip()!r}, not 0.")
    names = []
    for name in PUBLISHED_FILES:
        if (directory / name).is_file():
            names.append(name)
        elif "reference_stability.npz" != name:
            raise FileNotFoundError(
                f"{directory} lacks {name}; run diagnose --replot {directory} "
                "for the figure, or rerun the diagnosis.")
    # An earlier refinement may still be present at the destination.
    # A null checksum means this diagnosis supplies no reference.
    reference = directory / "reference_stability.npz"
    reference_sha256 = None
    if reference.is_file():
        reference_sha256 = sha256(reference.read_bytes()).hexdigest()
    diagnostic = json.loads((directory / "diagnostic.json").read_text())
    diagnostic["reference_stability_sha256"] = reference_sha256
    diagnostic_bytes = (json.dumps(diagnostic, indent=2) + "\n").encode()
    if receipt_parts is not None:
        if diagnostic.get("computation_identity") != identity:
            raise ValueError(
                f"{directory} was computed with other sources (its "
                "computation_identity differs from today's); rerun the "
                "diagnosis before installing it with a receipt.")
        if diagnostic.get("grid_sha256") != receipt_parts["grid"]:
            raise ValueError(
                f"{directory} was computed with a different numerical grid; "
                "rerun the diagnosis before installing it with a receipt."
            )
    # Only after every source check passes may the published directory be changed.
    published.mkdir(parents=True, exist_ok=True)
    for name in names:
        source = directory / name
        target = published / name
        state = "CHANGED"
        if "diagnostic.json" == name:
            if target.is_file() and target.read_bytes() == diagnostic_bytes:
                state = "unchanged"
            target.write_bytes(diagnostic_bytes)
        else:
            if target.is_file() and target.read_bytes() == source.read_bytes():
                state = "unchanged"
            shutil.copyfile(source, target)
        print(f"Installed {target} ({state})", flush=True)
    if receipt_parts is not None:
        receipt = published / RECEIPT_NAME
        temporary = published / (RECEIPT_NAME + ".tmp")
        temporary.write_text(json.dumps({"parts": receipt_parts}, indent=2,
                                        sort_keys=True) + "\n")
        temporary.replace(receipt)
        print(f"Installed {receipt}", flush=True)
    return 0


def _main(
    u,  # survey test helpers
    argv,  # command arguments
    *,
    mpi_comm=None,  # MPI communicator or None
):
    """Run the point diagnosis, print its preflight, or redraw a measured result."""
    parser = argparse.ArgumentParser(
        description="Measure a numerical control at fixed points against a finer model.",
    )
    parser.add_argument("--seed", type=int, help="Saved survey stress-point seed (default 191)")
    parser.add_argument("--config", type=Path, help="Custom single-survey CAMB input YAML")
    parser.add_argument("--point", type=Path, help="YAML mapping of all sampled parameters")
    parser.add_argument("--timing-points", type=Path, help=f"{TIMING_COUNT} row(s); header gives sampled names")
    parser.add_argument("--reference-overrides", type=Path, help="Numerical likelihood/camb YAML")
    parser.add_argument("--output", type=Path, help="New directory for the measured results")
    parser.add_argument("--dry-run", action="store_true", help="Check inputs before model builds")
    parser.add_argument("--replot", type=Path, help="Redraw a previous result without model calls")
    parser.add_argument("--refine-from", type=Path, help="Saved timed diagnosis to rescore against finer local grids")
    parser.add_argument("--native-selection", type=Path, help="Native selection table: its postprocessing integration setting is the baseline of the configurations")
    parser.add_argument("--reference-only-local", type=float, help="Measure one high-controls local-factor reference vector without timings")
    parser.add_argument(
        "--reference-only-ultra",
        action="store_true",
        help="Use the finer CAMB angular setting for --reference-only-local",
    )
    parser.add_argument("--accuracy-only-anchor", type=Path, help="Reduced-thread local reference at the timed reference factor")
    parser.add_argument("--accuracy-only-finer", type=Path, help="Reduced-thread independent finer reference vector")
    parser.add_argument("--unverified-reference", action="store_true", help="Rescore against timed local ×4 when a finer grid is unavailable; make no pass claim")
    parser.add_argument("--mpi", action="store_true", help="Distribute complete configurations across MPI ranks; retain the sequential timing rows")
    parser.add_argument("--install", type=Path, help="Copy a completed diagnosis (after --replot) into the published folder; no model calls")
    parser.add_argument("--published", type=Path, help="Published folder for --install (default <project>/tests/data_vector/figures/accuracy_diagnostic)")
    parser.add_argument("--recompute-references", action="store_true", help="With --refine-from: measure the finer grids again and rewrite their reference-store entries")
    parser.add_argument("--check-receipt", action="store_true", help="Print whether the published receipt matches today's computation (needs --native-selection; no model calls)")
    args = parser.parse_args(argv)
    args.mpi_comm = mpi_comm
    root = mpi_comm is None or 0 == mpi_comm.Get_rank()
    if args.reference_only_ultra and args.reference_only_local is None:
        parser.error("--reference-only-ultra requires --reference-only-local")
    if args.recompute_references and args.refine_from is None:
        parser.error("--recompute-references requires --refine-from")
    published = args.published
    if published is None:
        # the run's copy in a test run (baseline_yamls.test_output: a run
        # never installs into tests/), else the committed folder
        from .baseline_yamls import test_output

        published = Path(test_output(
            tests_dir=u.TESTS_DIR,
            relative="data_vector/figures/accuracy_diagnostic",
        ))
    if args.check_receipt:
        if args.native_selection is None or mpi_comm is not None:
            parser.error("--check-receipt needs --native-selection and one process")
        check_diagnostic_receipt(
            u=u,
            seed=args.seed,
            native_selection=args.native_selection,
            published=published,
        )
        return
    if args.replot:
        if root:
            plot_diagnostic(args.replot)
        return
    if args.install is not None:
        if mpi_comm is not None:
            parser.error("--install copies files; run it in one process")
        # with --native-selection the install also writes the receipt
        receipt_parts = None
        identity = None
        if args.native_selection is not None:
            receipt_parts = diagnostic_receipt_parts(
                u=u,
                seed=args.seed,
                native_selection=args.native_selection,
            )
            identity = diagnostic_computation_identity(u=u)
        install_diagnostic(
            directory=args.install,
            published=published,
            receipt_parts=receipt_parts,
            identity=identity,
        )
        return
    if args.published is not None:
        parser.error("--published requires --install")
    if args.reference_only_local is not None:
        if (args.refine_from is not None or args.native_selection is not None or
                args.output is None or args.unverified_reference):
            parser.error("--reference-only-local requires --output and no refinement options")
        from .cost_and_memory import measure_accuracy_only

        if root:
            measure_accuracy_only(u=u, args=args)
        return
    if args.refine_from is not None:
        if args.native_selection is None or args.output is None:
            parser.error("--refine-from requires --native-selection and --output")
        if (args.accuracy_only_anchor is None) != (args.accuracy_only_finer is None):
            parser.error("Supply both --accuracy-only-anchor and --accuracy-only-finer")
        if args.unverified_reference and args.accuracy_only_finer is not None:
            parser.error("An unverified reference cannot also use a finer reference file")
        from .cost_and_memory import refine

        refine(u=u, args=args)
        return
    if args.native_selection is None:
        parser.error("--native-selection is required: its setting is the baseline of the configurations")
    if args.accuracy_only_anchor is not None or args.accuracy_only_finer is not None:
        parser.error("Accuracy-only reference files require --refine-from")
    if args.unverified_reference:
        parser.error("--unverified-reference requires --refine-from")
    if args.output is None and not args.dry_run:
        parser.error("--output is required for a measured run")
    inputs = None
    error = None
    try:
        inputs = _read_inputs(u=u, args=args)
    except Exception as exc:
        error = f"Cannot prepare diagnostic inputs: {type(exc).__name__}: {exc}"
    _check_rank_errors(mpi_comm=mpi_comm, error=error)
    (
        info,
        like,
        target,
        timing,
        cases,
        label,
        hashes,
        saved_score,
        native_choice,
    ) = inputs
    threads = int(u._cct.REQUIRED_OMP_THREADS)
    record = {
        "point_label": label,
        "target": target,
        "timing_points": timing,
        "input_sha256": hashes,
        "computation_identity": diagnostic_computation_identity(u=u),
        "likelihood": like,
        "ordinary_configuration": info,
        "case_overrides": cases,
        "grid_sha256": _diagnostic_grid_digest(u=u, cases=cases, seed=args.seed),
        "archived_ordinary_distance": saved_score,
        "native_scan_choice": native_choice,
        "limit": float(u.CHI2_TOLERANCE),
        "omp_threads": threads,
        "blas_threads": 1,
        "results": {},
        "mpi_ranks": 1 if mpi_comm is None else mpi_comm.Get_size(),
        "timing_sequence": f"one target warmup followed by {TIMING_COUNT} changing row(s) per configuration",
    }
    if root:
        print(f"{label}; {len(cases)} builds, one target and {TIMING_COUNT} changing row(s) per build.")
        print(f"Execution: {record['mpi_ranks']} ranks; {threads} OpenMP threads per rank; one BLAS thread per rank.")
        print(f"Target: {json.dumps(target)}")
        print(f"Input files and SHA-256: {json.dumps(hashes, indent=2)}")
        numerical_keys = (
            *u.HIGH_ACCURACY_LIKELIHOOD,
            *_local_keys(u=u),
            "lmax_nonlimber",
            "nonlimber_accuracyboost",
            "nonlimber_tolerance_gg",
            "nonlimber_tolerance_gs",
            "nonlimber_zmax",
            "nonlimber_lowrank_gg",
            "nonlimber_lowrank_rank",
            "nonlimber_lowrank_lmax",
            "data_file",
            "IA_model",
        )
        ordinary = info["likelihood"][like]
        print("MCMC settings, CosmoLike controls:", {k: ordinary[k] for k in numerical_keys if k in ordinary})
        print(f"MCMC settings, CAMB arguments: {json.dumps(info['theory']['camb']['extra_args'])}")
        print(f"Native selection ({native_choice['kind']}): baseline {native_choice['case_name']}")
        for name, changes in cases.items():
            shown = name
            if "ordinary" == name:
                shown = "MCMC settings"
            print(f"  {shown}: {changes}")
    if args.dry_run:
        return
    if args.config is None and args.reference_overrides is None and saved_score is None:
        raise ValueError(
            "The broad N-models score record uses different CAMB angular settings. "
            "Repeat the N-models stage before measuring the cost grid."
        )
    # the diagnosis measures times: it runs at the timing thread count
    require_timing_threads(threads=threads)

    output = args.output.resolve()
    error = None
    if root:
        try:
            output.mkdir(parents=True, exist_ok=False)
        except Exception as exc:
            error = f"Cannot create diagnostic output {output}: {type(exc).__name__}: {exc}"
    _check_root_error(mpi_comm=mpi_comm, error=error)
    error = None
    try:
        configure_nmodels_threads(u=u)
    except Exception as exc:
        error = f"Cannot configure diagnostic threads: {type(exc).__name__}: {exc}"
    _check_rank_errors(mpi_comm=mpi_comm, error=error)
    execution_cases = {"reference": cases["reference"]}
    for name, changes in cases.items():
        if "reference" != name:
            execution_cases[name] = changes
    measurements, precision = _measure_cases(
        u=u,
        info=info,
        like=like,
        target=target,
        timing=timing,
        cases=execution_cases,
        threads=threads,
        mpi_comm=mpi_comm,
        paired_case_name=(native_choice["case_name"] if getattr(
            u, "PAIRED_COST_DIAGNOSTIC", False
        ) else None),
    )
    if not root:
        return
    vectors = {}
    reference = measurements["reference"][0]
    for name in cases:
        vector, readback, elapsed, survey = measurements[name]
        vectors[name] = vector
        residual = vector - reference
        distance = float(residual @ precision @ residual)
        if not np.isfinite(distance) or distance < 0:
            raise ValueError(f"{name}: invalid prediction distance {distance}.")
        record["results"][name] = {
            "delta_chi2": distance,
            "actual_controls": readback,
            "wall_seconds": elapsed,
            "likelihood_seconds": survey,
            "mean_wall_seconds": float(np.mean(elapsed)),
            "mean_likelihood_seconds": float(np.mean(survey)),
        }
        print(
            f"{name}: delta chi2 = {distance:.6g}; "
            f"CAMB + CosmoLike {np.mean(elapsed):.4g} s, "
            f"CosmoLike {np.mean(survey):.4g} s",
            flush=True,
        )
    if saved_score is not None:
        np.testing.assert_allclose(
            record["results"]["ordinary"]["delta_chi2"], saved_score, rtol=1e-8, atol=1e-12,
        )
    # Order the figure by input control; ranking compares the qualified trials
    # and omits the reference, whose residual vanishes by construction.
    results = {name: record["results"][name] for name in cases}
    record["results"] = results
    passed = [name for name in results if name != "reference" and
              results[name]["delta_chi2"] < record["limit"]]
    def wall_seconds(name):
        """Return a passing case's measured enclosing runtime for ranking."""
        return results[name]["mean_wall_seconds"]

    def likelihood_seconds(name):
        """Return a passing case's measured CosmoLike runtime for ranking."""
        return results[name]["mean_likelihood_seconds"]

    record["qualified_by_wall_time"] = sorted(passed, key=wall_seconds)
    record["qualified_by_likelihood_time"] = sorted(
        passed, key=likelihood_seconds,
    )
    temporary_vectors = output / "vectors.partial.npz"
    np.savez_compressed(
        temporary_vectors,
        names=list(cases),
        vectors=np.vstack([vectors[name] for name in cases]),
        precision=precision,
    )
    temporary_vectors.replace(output / "vectors.npz")
    temporary_record = output / "diagnostic.partial.json"
    temporary_record.write_text(json.dumps(record, indent=2) + "\n")
    temporary_record.replace(output / "diagnostic.json")
    plot_diagnostic(output)
    (output / "complete.rc").write_text("0\n")
    if passed:
        print("Fastest qualifying model:", record["qualified_by_wall_time"][0])
    else:
        print("No tested candidate meets the target.")


def main(
    u,  # survey test helpers
    argv,  # command arguments
):
    """Select serial or MPI execution and terminate peer ranks on an uncaught failure."""
    # MPI failures abort all ranks; an exception on one rank would otherwise leave peers
    # waiting at a collective.
    mpi_comm = None
    if "--mpi" in argv:
        from mpi4py import MPI

        mpi_comm = MPI.COMM_WORLD
    try:
        if mpi_comm is not None:
            if "1" != os.environ.get("COBAYA_NOMPI"):
                raise RuntimeError("Set COBAYA_NOMPI=1 before importing Cobaya for a diagnostic MPI run")
        else:
            for key in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "MV2_COMM_WORLD_SIZE"):
                if 1 < int(os.environ.get(key, "1")):
                    raise RuntimeError("Multiple processes require diagnose --mpi to avoid concurrent output")
        _main(u=u, argv=argv, mpi_comm=mpi_comm)
    except Exception as exc:
        if mpi_comm is not None:
            print(f"Rank {mpi_comm.Get_rank()}: diagnostic failed: {type(exc).__name__}: {exc}", flush=True)
            mpi_comm.Abort(1)
        raise


# Run the native integration checks for a survey with a focused selection.
#
# The project keeps its advisory test roster, the family labels and its
# reference settings. The shared driver uses the same native suite for the
# command-line run and the corresponding pytest checks.

def boundary_suite(
    script,  # path to the project test
    verbose=True,  # include diagnostics
):
    """Build the integration-level check against the project's own library."""
    # Boundary trials use child processes because the native range check terminates the
    # process for invalid levels.
    class TestAccuracyBoundaries(unittest.TestCase):
        """Check the accepted range of integration_accuracy, with no cosmology.

        init_accuracy_boost accepts levels in [-126, 126] (the cross-bin
        clustering rule reaches the 8192-node cap at 126; the emulated-vector
        route asks for -1) and exits the process outside it. Each trial imports
        the compiled library in its own process, so a refused level ends that
        process and not pytest.
        """

        def test_integration_levels(self):
            """Accept every level in [-126, 126]; refuse +-127 with the message."""
            # Each integration level runs in isolation so a native exit can be
            # checked without ending the test runner.
            from pathlib import Path

            project = Path(script).resolve().parents[2]
            interface = project / "interface"
            code = (
                "import sys\n"
                "sys.path.insert(0, sys.argv[1])\n"
                "from pathlib import Path\n"
                "sys.path.insert(0, str(Path(sys.argv[1]).resolve().parents[2] "
                "/ 'external_modules/code/cosmolike_core'))\n"
                "from shared_test_units.worker_process import RANK_CPUS\n"
                f"import cosmolike_{project.name}_interface as ci\n"
                "ci.initial_setup()\n"
                "ci.init_accuracy_boost(accuracy_boost=1.0, "
                "integration_accuracy=int(sys.argv[2]))\n"
            )
            # The accepted endpoints and first refused levels locate the native boundary
            # exactly.
            for level in (
                -1,
                0,
                10,
                62,
                126,
                -126,
                127,
                -127,
            ):
                with self.subTest(level=level):
                    result = run_worker(
                        args=[
                            sys.executable,
                            "-c",
                            code,
                            str(interface),
                            str(level),
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if 126 >= abs(level):
                        self.assertEqual(
                            result.returncode,
                            0,
                            result.stderr,
                        )
                        if verbose:
                            print(f"  PASS integration_accuracy={level}: accepted", flush=True)
                    else:
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn(
                            "must be in [-126, 126]",
                            result.stdout + result.stderr,
                        )
                        if verbose:
                            print(f"  PASS integration_accuracy={level}: rejected; "
                                  "message confirms the allowed interval [-126, 126]",
                                  flush=True)

    return TestAccuracyBoundaries


# The six likelihoods, in the order of the A-checks. Each entry names its
# frozen configuration (a key of u.EXAMPLES, which holds the MCMC example
# settings), the intrinsic-alignment model (tatt False = NLA, True = TATT)
# and the label of the figure.
NATIVE_FAMILIES = {
    "shear_nla": {
        "example": "example1",
        "tatt": False,
        "label": "cosmic shear, NLA",
    },
    "shear_tatt": {
        "example": "example1",
        "tatt": True,
        "label": "cosmic shear, TATT",
    },
    "2x2pt_nla": {
        "example": "example2_2x2pt",
        "tatt": False,
        "label": "2x2pt, NLA",
    },
    "2x2pt_tatt": {
        "example": "example2_2x2pt",
        "tatt": True,
        "label": "2x2pt, TATT",
    },
    "3x2pt_nla": {
        "example": "example2",
        "tatt": False,
        "label": "3x2pt, NLA",
    },
    "3x2pt_tatt": {
        "example": "example2",
        "tatt": True,
        "label": "3x2pt, TATT",
    },
}


AGREEMENT_FAMILY = "shear_tatt"
# A recomputed row must agree with the stored row to delta chi2 below this
# value: far above the noise between two processes (about 1e-11 for TATT)
# and far below the 0.2 accuracy limit of the tests.
AGREEMENT_LIMIT = 1.e-4


def test_native_cost_ranking():
    """A faster local refinement can beat the first passing setting."""
    unit = (0, 1, 1, 1)
    shear = (0, 2, 1, 1)
    clustering = (0, 1, 1, 2)
    # Each record gives max focused, max broad, and summed mean times in seconds.
    measured = {unit: (0.05, 0.3, 1.5)}
    assert unit == projection_suites._cheapest_native_setting(
        measured=measured,
        tolerance=0.2,
        include_broad=False,
    )
    assert None is projection_suites._cheapest_native_setting(
        measured=measured,
        tolerance=0.2,
        include_broad=True,
    )
    measured[shear] = (0.05, 0.1, 1.2)
    measured[clustering] = (0.05, 0.2, 0.8)
    assert clustering == projection_suites._cheapest_native_setting(
        measured=measured,
        tolerance=0.2,
        include_broad=False,
    )
    assert shear == projection_suites._cheapest_native_setting(
        measured=measured,
        tolerance=0.2,
        include_broad=True,
    )
    assert None is projection_suites._cheapest_native_setting(
        measured=measured,
        tolerance=0.04,
        include_broad=False,
    )
    for seconds in (0.0, float("nan")):
        with pytest.raises(ValueError, match="invalid measured likelihood time"):
            projection_suites._cheapest_native_setting(
                measured={unit: (0.05, 0.05, seconds)},
                tolerance=0.2,
                include_broad=False,
            )


# The rules of diagnose --cost-point. "largest": the broad N-models point
# with the largest delta chi2 of the MCMC settings against the pushed
# settings, in the score record the diagnosis itself reads.
COST_POINT_RULES = ("largest",)


class NativeAccuracy:
    """Settings and input readers for one project's native comparisons.

    Arguments:
      u = Cocoa test harness for this project.
      script = path of its test_accuracy.py, including for reference hashes.
      defaults = the likelihood classes belonging to each probe.
      excluded = folders and examples protected from default changes.
      reference, finer = the two quadrature settings to compare.
      joint_reference = project reader of a joint Fisher directory and its
          pin, or None for surveys with a focused LCDM table.
      cost_seed = optional survey-specific check of broad score coordinates.
      diagnostic_seed = optional reader of the native 3x2pt diagnostic seed.
      install_pdf = include the PDF in the recorded cost scan.
      check_timing = require the published thread count when installing.
    """

    def __init__(
        self,
        u,  # survey test helpers
        script,  # test_accuracy.py path recorded with the inputs
        defaults,  # class YAMLs by probe
        reference,  # first reference quadrature
        finer,  # independent check of the reference
        excluded,  # inputs protected from publication
        joint_reference=None,  # optional reader for a joint Fisher bank
        cost_seed=None,  # optional survey-specific point selection
        diagnostic_seed=None,  # optional native diagnostic point reader
        install_pdf=False,  # include the vector figure with published records
        check_timing=True,  # require the prescribed thread count
    ):
        """Bind survey settings without loading the heavy numerical model."""
        self.u = u
        self.script = os.path.abspath(script)
        self.defaults = defaults
        self.excluded = excluded
        self.reference = reference
        self.finer = finer
        self.joint_reference = joint_reference
        self.cost_seed = cost_seed or self.cost_point_seed
        self.diagnostic_seed = diagnostic_seed
        self.install_pdf = install_pdf
        self.check_timing = check_timing
        self.published = u.test_output("data_vector/figures")

    def focused_inputs(self, example):
        """Return the directory, table and pin for one focused sample."""
        if self.joint_reference is not None:
            folder, pin = self.joint_reference(example)
            return folder, None, pin
        table, pin = self._native_focused_table(example)
        return None, table, pin

    def _native_points(self):
        """Return the 25 broad points of the native check.

        The points are the rows of fisher_reference/3x2pt/prior_25_joint.txt,
        the broad table of the hybrid-emulator check and Figure 1 of the
        README, checked against the SHA-256 that joint_points.json records.
        Their ids are 1000 + the row number (1001 to 1025). Each likelihood
        keeps only the parameters it samples (projection_suites._family_point):
        the native models are LCDM, so the rows' w and w0pwa are not used.

        Returns:
          25 (id, point) pairs in table order.
        """
        # The saved broad rows are hash checked before their identifiers are reused in
        # the native scan.
        import json

        folder = os.path.join(self.u.test_input("fisher_reference"), "3x2pt")
        table = os.path.join(folder, "prior_25_joint.txt")
        with open(os.path.join(folder, "joint_points.json")) as stream:
            expected = json.load(stream)["sha256"]["prior_25_joint.txt"]
        if expected != self.u.sha256_of(table):
            raise ValueError(f"{table} differs from the digest of joint_points.json.")
        with open(table) as stream:
            names = stream.readline().removeprefix("#").split()
        rows = np.loadtxt(table, ndmin=2)
        if rows.shape != (25, len(names)):
            raise ValueError(f"{table} must hold 25 rows of {len(names)} columns.")
        selected = []
        print("\n  Native integration points: the 25 broad points", flush=True)
        for row, values in enumerate(rows, start=1):
            point = {}
            for name, value in zip(names, values, strict=True):
                point[name] = float(value)
            print(f"    broad row {row} (id {1000 + row}): Omega_m "
                  f"{point['omegam']:.4f}, n_s {point['ns']:.4f}", flush=True)
            selected.append((1000 + row, point))
        return selected


    def _open_reference_store(
        self,
        recompute=False,  # True computes every reference again
    ):
        """Return the context of the project's reference store.

        Opening the store hashes the source files of the computation (a few
        seconds); each command opens it once.

        Arguments:
          recompute = True turns every lookup into a miss (--recompute-references).

        Returns:
          the context of shared_test_units.reference_store.open_store.
        """
        return reference_store.open_store(
            tests_dir=self.u.TESTS_DIR,
            producer=self.script,
            recompute=recompute,
        )


    def plot_native_integration(self, directory):
        """Redraw the native quadrature figure from saved survey results.

        Arguments:
          directory = folder of the saved per-likelihood tables.

        Side effects:
          writes the figure into directory.
        """
        from shared_test_units.figures import plot_native_integration as draw

        draw(
            directory=directory,
            families=NATIVE_FAMILIES,
            n_candidates=None,
            tolerance=self.u.CHI2_TOLERANCE,
        )


    def _native_focused_table(
        self,
        example,  # frozen example of the probe (example1 or example2)
    ):
        """Return the LCDM focused table of the native check and its pin.

        The native integration check is a check in LCDM. The 25 focused
        points of a probe (13 inside the joint 68% region, 12 between 68%
        and 95%) are drawn from the frozen example's conditional LCDM Fisher
        summary (w0 = -1, wa = 0 fixed; u.NATIVE_FOCUSED).

        The trials build the frozen example, as the broad half does
        (projection_suites._focused_native_table_inputs).

        The pin is a SHA-256 fingerprint of the table's payload: its parameter
        names, numerical values and draw seed. The pin is stored in
        tests/fisher_reference/pins.json; tests/fisher_region.py draw
        --tables native writes both files.

        Arguments:
          example = the frozen example of the probe, example1 (shear) or
                    example2 (3x2pt).

        Returns:
          (table path, pin); the run's copy of the table in a run of
          run_end_to_end.sh, else the committed one.
        """
        relative = self.u.NATIVE_FOCUSED[example][1]
        return self.u.test_input(relative), self.u.focused_pin(relative)


    def _native_selected_setting(
        self,
        path,  # a native_integration_selection.txt
    ):
        """Return the selected native setting of a selection table, or None.

        The table has one row per candidate: the controls first (one column
        per name of the header line), the last column the selected flag (1
        for the postprocessing choice).

        Arguments:
          path = the selection table.

        Returns:
          the controls of the selected row as a tuple of floats, or None
          for an absent file. An existing table must select exactly one row.
        """
        # A missing selection stays distinct from a malformed table; only one marked,
        # finite row can set production controls.
        import numpy as np

        if not os.path.isfile(path):
            return None
        count = len(self.reference)
        table = np.loadtxt(path, comments="#", ndmin=2)
        if table.shape[1] <= count or not np.isfinite(table[:, :count]).all():
            raise ValueError(
                f"{path} has shape {table.shape}. Supply {count} finite controls "
                "and a selection flag per row. Regenerate the native table."
            )
        flags = table[:, -1]
        chosen = np.flatnonzero(1 == flags)
        if 1 != len(chosen) or not np.isin(flags, [0, 1]).all():
            raise ValueError(
                f"{path} has flags {flags.tolist()}. Exactly one selected row "
                "is required. Regenerate the native selection."
            )
        return tuple(table[chosen[0], :count].tolist())

    def install_native(
        self,
        directory,  # folder of a completed native scan (--native-output)
        published=None,  # folder of the published records
    ):
        """Install a native scan's records and compare its postprocessing choice.

        Copies the per-likelihood tables, the selection table and the figure
        from directory into published, then compares the new selected setting
        with the published one. The installed selection table is the record of
        the postprocessing setting (not a yaml default).

        Arguments:
          directory = folder of a completed native scan (--native-output).
          published = folder of the published records (default:
                      NATIVE_PUBLISHED, tests/data_vector/figures or its copy
                      in a test run).

        Returns:
          0. A changed setting is printed on a line that starts with
          "CHANGED" (git diff shows the new records).

        Raises:
          FileNotFoundError when a record of the scan is missing;
          ValueError when a per-likelihood table holds times measured at a
          count other than the timing count (common.timing_record_problem).
        """
        import shutil

        from shared_test_units.common import timing_record_problem

        if published is None:
            published = self.published
        names = []
        for family in NATIVE_FAMILIES:
            names.append(f"native_integration_{family}.txt")
        for name in ("native_integration_selection.txt",
                     "native_integration_candidates.png"):
            names.append(name)
        if self.install_pdf:
            names.append("native_integration_candidates.pdf")
        for name in names:
            if not os.path.isfile(os.path.join(directory, name)):
                raise FileNotFoundError(f"{directory} lacks {name}; rerun the native scan.")
        # the published times (Figure 2) must come from the timing count
        if self.check_timing:
            for name in names:
                if not name.endswith(".txt"):
                    continue
                problem = timing_record_problem(
                    path=os.path.join(directory, name),
                    pattern=r"time = .*?, (\d+) OpenMP threads",
                )
                if problem is not None:
                    raise ValueError(problem)
        selection = "native_integration_selection.txt"
        old = self._native_selected_setting(os.path.join(published, selection))
        new = self._native_selected_setting(os.path.join(directory, selection))
        if new is None:
            raise ValueError(f"{directory}/{selection} has no selected row.")
        os.makedirs(published, exist_ok=True)
        for name in names:
            shutil.copyfile(os.path.join(directory, name), os.path.join(published, name))
            print(f"Installed {os.path.join(published, name)}", flush=True)
        keys = ("integration_accuracy", "integration_accuracy_ss",
                "integration_accuracy_gs", "integration_accuracy_gg")
        if old == new:
            print(f"Native postprocessing setting unchanged: {dict(zip(keys, new))}",
                  flush=True)
            return 0
        print(
            "CHANGED: native postprocessing setting "
            f"{dict(zip(keys, new))}; previously {old}. Update the README text that "
            "quotes this setting.",
            flush=True,
        )
        return 0


    def test_focused_native_accuracy(
        self,
        family,  # survey probe and intrinsic-alignment prescription
    ):
        """Require ordinary quadrature to agree with level seven on the 25 full draws.

        Use the project's joint Fisher directory or its focused LCDM table.
        TATT rows include every sampled intrinsic-alignment parameter.

        Arguments:
          family = a key of NATIVE_FAMILIES; pytest runs the function once
                   per entry of the parametrize list above.
        """
        directory, table, table_hash = self.focused_inputs(NATIVE_FAMILIES[family]["example"])
        projection_suites.check_focused_native_accuracy(
            u=self.u,
            family=family,
            config=NATIVE_FAMILIES[family],
            directory=directory,
            table_hash=table_hash,
            reference_setting=self.reference,
            finer_setting=self.finer,
            store=self._open_reference_store(),
            table=table,
        )


    # The stored reference the agreement check recomputes: the level-7
    # reference of cosmic shear with TATT on its 25 focused points. TATT is
    # the family whose vectors differ most between two processes (FAST-PT
    # amplifies the last bits of CAMB's linear power), and cosmic shear is
    # the cheapest probe to evaluate.
    def check_reference_store(
        self,
        dry_run=False,  # True checks the stored files only (no model)
    ):
        """Recompute the first row of one stored reference and compare it with the store.

        First every manifest entry (a saved file name and its SHA-256 byte
        fingerprint) is checked against its file, including with dry_run.
        Then the first point of the stored level-7 reference of
        AGREEMENT_FAMILY is evaluated again and
        delta chi2 = (v_new - v_stored)^T C^-1 (v_new - v_stored) is printed.

        Arguments:
          dry_run = True checks the stored files only.

        Returns:
          0 when the row agrees to delta chi2 < AGREEMENT_LIMIT, when the
          store holds no entry with today's key, or with dry_run; 1 when the
          row differs by more.

        Raises:
          ValueError when the manifest cannot be read or the stored entry
          does not belong to today's precision and mask.
        """
        store_path = os.path.join(self.u.TESTS_DIR, reference_store.STORE_SUBFOLDER)
        checked, problems = reference_store.verify_store(path=store_path)
        print(f"reference store: {checked} entries hold the numbers of the manifest",
              flush=True)
        for line in problems:
            print(f"  not reusable (computed again when needed): {line}", flush=True)
        if dry_run:
            return 0
        family = AGREEMENT_FAMILY
        config = NATIVE_FAMILIES[family]
        directory, table, table_hash = self.focused_inputs(config["example"])
        common, _ = projection_suites._focused_native_inputs(
            u=self.u,
            family=family,
            config=config,
            directory=directory,
            table_hash=table_hash,
            table=table,
        )
        store = self._open_reference_store()
        setting = self.reference
        key = projection_suites._native_reference_key(
            store=store,
            u=self.u,
            config=config,
            expected_camb=common["expected_camb"],
            family=family,
            setting=setting,
            points=common["points"],
            inputs=common.get("inputs"),
        )
        entry = reference_store.lookup(context=store, key=key)
        if entry is None:
            print(f"reference store agreement: no entry for {key['name']} "
                  f"({key['reason']}); nothing to compare", flush=True)
            return 0
        # the same trial at the first focused point only
        first = dict(common)
        first["points"] = common["points"][:1]
        vectors, _, precision = projection_suites._native_trial(
            setting=setting,
            expected_precision=None,
            **first,
        )
        reference_store.check_entry(
            entry=entry,
            precision=precision,
            mask=reference_store.mask_from_precision(precision=precision),
            count=len(common["points"]),
        )
        difference = vectors[0] - entry["vectors"][0]
        delta = float(difference @ precision @ difference)
        row_id = common["points"][0][0]
        print(f"reference store agreement: {family} {setting}, Fisher row {row_id}: "
              f"delta chi2 {delta:.3g} between the stored and the new vector "
              f"(limit {AGREEMENT_LIMIT:g}; {entry['file']})", flush=True)
        if not delta < AGREEMENT_LIMIT:
            return 1
        return 0


    def select_focused_native(
        self,
        probe,  # "shear" or "3x2pt"
        output,  # new folder receiving the records
        recompute_references=False,  # True computes the stored references again
        mpi_comm=None,  # distribute the rows of every trial over these ranks
    ):
        """Select the MCMC native setting of one probe on its 25 focused points.

        The NLA and TATT families walk the native candidates in node-count order
        and stop at the first with delta chi2 < 0.2 at every focused point against
        the reference and the finer reference
        (projection_suites.select_focused_native_setting). References come from
        the reference store when their key matches.

        With MPI, rank 0 walks the candidates and the other ranks evaluate
        the rows rank 0 sends them.

        Arguments:
          probe                = shear or 3x2pt; the NLA and TATT families
                                 of that probe are selected together.
          output               = new folder that receives the records.
          recompute_references = True computes the stored level-7 references
                                 again and rewrites their store entries.
          mpi_comm             = MPI communicator whose ranks share the rows
                                 of every trial, or None for one process.

        Returns:
          0. The records go to output (focused_native_selection_<probe>.txt,
          focused_<family>.txt).

        Raises:
          RuntimeError when the reference is unstable or no candidate passes.
        """
        families = {}
        for ia in ("nla", "tatt"):
            family = f"{probe}_{ia}"
            families[family] = NATIVE_FAMILIES[family]
        directory, table, table_hash, store = None, None, None, None
        root = mpi_comm is None or 0 == mpi_comm.Get_rank()
        error = None
        if root:
            try:
                directory, table, table_hash = self.focused_inputs(families[f"{probe}_nla"]["example"])
                store = self._open_reference_store(recompute=recompute_references)
            except Exception as caught:
                error = str(caught)
        # Only rank 0 reads the table and opens the store. If it failed alone,
        # the other ranks would wait forever for its first request. bcast is
        # a collective call: every rank calls it, and every rank receives
        # rank 0's value of error (None on success), so all ranks stop
        # together with the same message.
        if mpi_comm is not None:
            error = mpi_comm.bcast(error, root=0)
        if error is not None:
            raise RuntimeError(error)
        setting = projection_suites.select_focused_native_setting(
            u=self.u,
            label=probe,
            families=families,
            directory=directory,
            table_hash=table_hash,
            table=table,
            candidates=projection_suites.NATIVE_EXTENDED_CANDIDATES,
            reference_setting=self.reference,
            finer_setting=self.finer,
            output=output,
            store=store,
            mpi_comm=mpi_comm,
        )
        if root and self.joint_reference is not None:
            print(f"{probe}: selected MCMC native setting {setting}", flush=True)
        return 0


    def apply_focused_native(
        self,
        directory,  # folder of a completed selection (--select-focused-native)
        probe,  # "shear" or "3x2pt"
        project=None,  # project folder to write; None = this project
        figures=None,  # published records folder; None = <project>/tests/data_vector/figures
        change_log=None,  # tab-separated log of every yaml change, or None
        write=False,  # True writes the yamls and the records; False only reports
        yamls=None,  # the working copies of a test run to write instead, or None
    ):
        """Make a focused native selection the MCMC default and publish its records.

        The selected setting goes into the class yamls of
        FOCUSED_NATIVE_DEFAULTS[probe] and every pinning yaml (apply_defaults),
        and the records are copied into figures. With write=False it only
        reports; with yamls (a test run) it writes the working copies and
        publishes nothing.

        Arguments:
          directory  = folder of a completed selection
                       (--select-focused-native --output).
          probe      = shear or 3x2pt.
          project    = project folder whose yamls are written; None means
                       this project.
          figures    = folder of the published records; None means
                       <project>/tests/data_vector/figures.
          change_log = tab-separated file that logs every yaml change (or
                       recommendation), or None.
          write      = True writes the yamls and publishes the records;
                       False only reports the changes.
          yamls      = folder of the working copies of a test run (RUN/yamls)
                       to write instead, or None; nothing is then published
                       into tests/.

        Returns:
          0. A changed default is printed on a line that starts with
          "CHANGED"; git diff shows the yamls.

        Raises:
          ValueError when the record names no selected setting or a record
          file is missing.
        """
        import shutil

        from .survey_reporting import apply_defaults

        if project is None:
            project = os.path.dirname(self.u.TESTS_DIR)
        if figures is None:
            figures = os.path.join(project, "tests", "data_vector", "figures")
        record = os.path.join(directory, f"focused_native_selection_{probe}.txt")
        names = [os.path.basename(record)]
        for ia in ("nla", "tatt"):
            names.append(f"focused_{probe}_{ia}.txt")
        # validate every input before the first write
        for name in names:
            if not os.path.isfile(os.path.join(directory, name)):
                raise ValueError(f"{directory} lacks {name}; rerun --select-focused-native.")
        setting = projection_suites.read_focused_native_selection(record)
        if setting is None:
            raise ValueError(f"{record} names no selected MCMC setting.")
        values = {}
        for key, value in zip(projection_suites.NATIVE_KEYS, setting, strict=True):
            values[key] = value
        if yamls is not None:
            from .survey_reporting import apply_working

            made = apply_working(
                folder=yamls,
                likelihoods=self.defaults[probe],
                values=values,
                selection=f"test_accuracy.py --select-focused-native ({probe})",
                change_log=change_log,
            )
            print(f"working copies: MCMC native default of {probe} {values} "
                  f"({len(made)} yaml lines changed in {yamls})", flush=True)
            # in a test run the records go into the run's copy of the published
            # folder (RUN/tests/data_vector/figures), where publish --kind run
            # finds them; never into tests/
            from shared_test_units.baseline_yamls import run_tests_dir

            if run_tests_dir() is not None:
                run_figures = os.path.join(run_tests_dir(), "data_vector", "figures")
                os.makedirs(run_figures, exist_ok=True)
                for name in names:
                    shutil.copyfile(os.path.join(directory, name),
                                    os.path.join(run_figures, name))
                    print(f"Installed {os.path.join(run_figures, name)}", flush=True)
            return 0
        made = apply_defaults(
            project=project,
            likelihoods=self.defaults[probe],
            values=values,
            selection=f"test_accuracy.py --select-focused-native ({probe})",
            change_log=change_log,
            write=write,
            excluded=self.excluded,
        )
        if not write:
            if made:
                print(f"RECOMMENDED: MCMC native default of {probe} {values} "
                      f"({len(made)} yaml lines, not written; --write-yamls writes "
                      "them and publishes the records)", flush=True)
            else:
                print(f"MCMC native default of {probe} unchanged: {values}", flush=True)
            return 0
        os.makedirs(figures, exist_ok=True)
        for name in names:
            shutil.copyfile(os.path.join(directory, name), os.path.join(figures, name))
            print(f"Installed {os.path.join(figures, name)}", flush=True)
        if made:
            print(f"CHANGED: MCMC native default of {probe} is now {values} "
                  f"({len(made)} yaml lines). The README quotes the MCMC settings.",
                  flush=True)
        else:
            print(f"MCMC native default of {probe} unchanged: {values}", flush=True)
        return 0


    def test_native_cost_search(
        self,
        probe,  # survey data vector, evaluated under NLA and TATT
    ):
        """Measure only settings required to find ordinary and broad-prior accuracy.

        Arguments:
          probe = shear or 3x2pt; pytest runs the function once per value.
        """
        families = {}
        for ia in ("nla", "tatt"):
            family = f"{probe}_{ia}"
            families[family] = NATIVE_FAMILIES[family]
        # the LCDM points of the native check: the probe's focused table and
        # the 25 broad points, scored against the reference of Table 2
        directory, table, table_hash = self.focused_inputs(families[f"{probe}_nla"]["example"])
        active = ("integration_accuracy_ss",)
        if "3x2pt" == probe:
            active = projection_suites.NATIVE_KEYS[1:]
        if self.joint_reference is not None:
            projection_suites.search_native_integration_cost(
                u=self.u,
                families=families,
                active_keys=active,
                directory=directory,
                table_hash=table_hash,
            )
            return
        projection_suites.search_native_integration_cost(
            u=self.u,
            families=families,
            active_keys=active,
            directory=directory,
            table_hash=table_hash,
            table=table,
            broad_points=self._native_points(),
            reference_setting=self.reference,
            report_name=probe,
        )


    def cost_point_seed(
        self,
        rule,  # a name of COST_POINT_RULES
    ):
        """Return the seed of the cost-diagnostic point that a rule selects.

        The record is the broad score record of the N-random-models check; its
        row i belongs to the broad point of seed seeds[i], and its third column
        is the delta chi2 of the MCMC settings.

        Arguments:
          rule = "largest": the row with the largest delta chi2 (first on a tie).

        Returns:
          (seed, row, delta chi2, record path relative to tests/).

        Raises:
          ValueError for an unknown rule, or when the record and the point
          table have different row counts.
        """
        from shared_test_units.baseline_yamls import tests_path

        if rule not in COST_POINT_RULES:
            raise ValueError(f"unknown --cost-point rule {rule!r}; use one of {COST_POINT_RULES}")
        relative = self.u.EXAMPLES["example2"]["nmodels_broad_scores"]
        scores = np.loadtxt(tests_path(self.u, relative), ndmin=2)
        table = tests_path(self.u, self.u.NMODELS_POINT_TABLES["example2"][0])
        with np.load(table, allow_pickle=False) as saved:
            seeds = saved["seeds"].tolist()
        if len(seeds) != len(scores):
            raise ValueError(f"{relative} has {len(scores)} rows, the point table "
                             f"{len(seeds)}")
        row = int(np.argmax(scores[:, 2]))
        return int(seeds[row]), row, float(scores[row, 2]), relative


    # __name__ is "__main__" only when this file runs directly as a
    # script; pytest imports the module instead, so this block stays
    # idle under pytest
    def main(self, native_suite):
        """Run the same project test class directly or under the MPI launcher."""
        if sys.argv[1:2] == ["--native-mpi"]:
            import argparse

            parser = argparse.ArgumentParser()
            parser.add_argument("--native-mpi", action="store_true", required=True)
            parser.add_argument("--native-output", required=True, metavar="FRESH_DIRECTORY")
            parser.add_argument("--recompute-references", action="store_true",
                                help="compute the finer references again and rewrite "
                                     "their reference-store entries")
            args = parser.parse_args()
            # One instance of the test class, for one method. The test method
            # reads native_output and recompute_references from its instance,
            # the way this script passes the options; a set native_output also
            # lifts the skip that pytest applies to the hours-long scan.
            test = native_suite("test_native_integration_accuracy")
            test.native_output = args.native_output
            test.recompute_references = args.recompute_references
            suite = unittest.TestSuite()
            suite.addTest(test)
            result = unittest.TextTestRunner(verbosity=2).run(suite)
            raise SystemExit(0 if result.wasSuccessful() and not result.skipped else 1)
        elif sys.argv[1:2] == ["diagnose"]:

            # --cost-point RULE: the point chosen by a rule (cost_point_seed),
            # passed on to the diagnosis as --seed
            argv = sys.argv[2:]
            if "--cost-point" in argv:
                if "--seed" in argv:
                    raise SystemExit("Use --cost-point or --seed, not both.")
                position = argv.index("--cost-point")
                if position + 1 == len(argv):
                    raise SystemExit(f"--cost-point needs a rule: {COST_POINT_RULES}")
                rule = argv[position + 1]
                seed, row, value, record = self.cost_seed(rule=rule)
                print(f"cost-diagnostic point: --cost-point {rule} is seed {seed} (broad "
                      f"row {row}, MCMC delta chi2 {value:.3g} in {record})", flush=True)
                # the slice assignment replaces the two entries
                # "--cost-point RULE" of argv, in place, by "--seed SEED"
                argv[position:position + 2] = ["--seed", str(seed)]
            main(u=self.u, argv=argv)
        elif sys.argv[1:2] == ["--redraw-native"]:
            import argparse

            parser = argparse.ArgumentParser(description="Redraw the integration scan.")
            parser.add_argument("--redraw-native", required=True, metavar="TABLE_DIRECTORY")
            args = parser.parse_args()
            self.plot_native_integration(directory=args.redraw_native)
        elif sys.argv[1:2] == ["--install-native"]:
            import argparse

            parser = argparse.ArgumentParser(
                description="Install a native scan's records into tests/data_vector/"
                            "figures and print whether its postprocessing setting "
                            "changed.")
            parser.add_argument("--install-native", required=True, metavar="SCAN_DIRECTORY")
            parser.add_argument("--figures", default=self.published,
                                help="published folder (default tests/data_vector/figures)")
            args = parser.parse_args()
            raise SystemExit(self.install_native(directory=args.install_native,
                                            published=args.figures))
        elif sys.argv[1:2] == ["--select-focused-native"]:
            import argparse

            parser = argparse.ArgumentParser(
                description="Select the MCMC native setting of a probe on its 25 "
                            "focused points (first passing candidate in node-count "
                            "order).")
            parser.add_argument("--select-focused-native", action="store_true", required=True)
            parser.add_argument("--mpi", action="store_true",
                                help="split the focused points across MPI ranks")
            parser.add_argument("--probe", choices=tuple(self.defaults), required=True)
            parser.add_argument("--output", required=True, metavar="FRESH_DIRECTORY")
            parser.add_argument("--recompute-references", action="store_true",
                                help="compute the level-7 references again and rewrite "
                                     "their reference-store entries")
            args = parser.parse_args()
            comm = None
            if args.mpi:
                from mpi4py import MPI
                comm = MPI.COMM_WORLD
            raise SystemExit(self.select_focused_native(
                mpi_comm=comm,
                probe=args.probe,
                output=args.output,
                recompute_references=args.recompute_references,
            ))
        elif sys.argv[1:2] == ["--apply-focused-native"]:
            import argparse

            parser = argparse.ArgumentParser(
                description="Report (default) or write (--write-yamls) a focused "
                            "native selection in the class yamls and every pinning "
                            "example or benchmark yaml; --write-yamls also publishes "
                            "its records.")
            parser.add_argument("--apply-focused-native", required=True,
                                metavar="SELECTION_DIRECTORY")
            parser.add_argument("--probe", choices=tuple(self.defaults), required=True)
            parser.add_argument("--project", default=None,
                                help="project folder to write (default this project; "
                                     "a copy in dry runs)")
            parser.add_argument("--figures", default=None,
                                help="published records folder (default "
                                     "<project>/tests/data_vector/figures)")
            parser.add_argument("--change-log", default=None,
                                help="tab-separated log of every yaml change "
                                     "(or recommendation)")
            parser.add_argument("--write-yamls", action="store_true",
                                help="write the yamls and publish the records "
                                     "(default: report the changes only)")
            parser.add_argument("--yamls", default=None, metavar="WORKING_COPIES",
                                help="write the working copies of a test run "
                                     "(RUN/yamls) instead; no record is published")
            args = parser.parse_args()
            if args.yamls is not None and (args.write_yamls or args.project is not None
                                           or args.figures is not None):
                parser.error("--yamls writes only the working copies; drop "
                             "--write-yamls, --project and --figures")
            raise SystemExit(self.apply_focused_native(
                directory=args.apply_focused_native,
                probe=args.probe,
                project=args.project,
                figures=args.figures,
                change_log=args.change_log,
                write=args.write_yamls,
                yamls=args.yamls,
            ))
        elif self.diagnostic_seed is not None and sys.argv[1:2] == ["--cost-seed"]:
            import argparse

            parser = argparse.ArgumentParser(
                description="Print the seed of the cost-diagnostic point: the native "
                            "point with the largest 3x2pt NLA delta chi2 at level 0.")
            parser.add_argument("--cost-seed", required=True, metavar="NATIVE_3X2PT_NLA_RECORD")
            args = parser.parse_args()
            print(self.diagnostic_seed(record=args.cost_seed))
        elif sys.argv[1:2] == ["--check-reference-store"]:
            import argparse

            parser = argparse.ArgumentParser(
                description="Recompute the first row of one stored reference and "
                            "compare it with the reference store.")
            parser.add_argument("--check-reference-store", action="store_true", required=True)
            parser.add_argument("--dry-run", action="store_true",
                                help="check the stored files against the manifest only "
                                     "(no model)")
            args = parser.parse_args()
            raise SystemExit(self.check_reference_store(dry_run=args.dry_run))
        else:
            unittest.main(verbosity=2)


def native_pytest_functions(study):
    @pytest.mark.parametrize(
        "family", ["shear_nla", "shear_tatt", "3x2pt_nla", "3x2pt_tatt"])
    def test_focused_native_accuracy(family):
        study.test_focused_native_accuracy(family=family)

    @pytest.mark.skipif(
        "1" != os.environ.get("COCOA_NATIVE_COST_SEARCH"),
        reason="set COCOA_NATIVE_COST_SEARCH=1 to time quadrature refinements",
    )
    @pytest.mark.parametrize("probe", ["shear", "3x2pt"])
    def test_native_cost_search(probe):
        study.test_native_cost_search(probe=probe)

    return test_focused_native_accuracy, test_native_cost_search


def fourier_focused_test(
    u,  # survey test helpers
    reference,  # reference bank reader
):
    """Bind a focused test to the project's own pinned Fourier Fisher tables."""
    # Each Fourier family uses its own pinned point table at the same refined
    # setting, so a family-specific failure remains visible.
    @pytest.mark.parametrize(
        "family",
        [
            "shear_nla",
            "shear_tatt",
            "3x2pt_nla",
            "3x2pt_tatt",
        ],
    )
    def test_focused_native_accuracy(
        family,  # survey probe and intrinsic-alignment prescription
    ):
        """Require MCMC quadrature to agree with level seven on the 25 full draws.

        Each probe uses its own CPL Fisher calibration. NLA and TATT compare the
        same cosmologies and nuisances, with the extra TATT coefficients fixed at
        the project's test values.

        Arguments:
          family = a key of NATIVE_FAMILIES; pytest runs the function once
                   per entry of the parametrize list above.
        """
        directory, table_hash = reference(NATIVE_FAMILIES[family]["example"])
        projection_suites.check_focused_native_accuracy(
            u=u,
            family=family,
            config=NATIVE_FAMILIES[family],
            directory=directory,
            table_hash=table_hash,
            reference_setting=projection_suites.NATIVE_EXTENDED_REFERENCE,
            finer_setting=projection_suites.NATIVE_EXTENDED_FINER,
        )

    return test_focused_native_accuracy


def fourier_main(
    u,  # survey test helpers
    native_suite,  # bound native test class
):
    """Run the Fourier native scan, cost diagnostic, redraw or unit tests."""
    if sys.argv[1:2] == ["--native-mpi"]:
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--native-mpi", action="store_true", required=True)
        parser.add_argument("--native-output", required=True, metavar="FRESH_DIRECTORY")
        args = parser.parse_args()
        # One instance of the test class, for one method. The test method
        # reads native_output from its instance; a set native_output also
        # lifts the skip that pytest applies to the hours-long scan.
        test = native_suite("test_native_integration_accuracy")
        test.native_output = args.native_output
        suite = unittest.TestSuite()
        suite.addTest(test)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        # status 1 also for a skipped scan: the user asked for the scan
        raise SystemExit(0 if result.wasSuccessful() and not result.skipped else 1)
    elif sys.argv[1:2] == ["diagnose"]:

        main(u=u, argv=sys.argv[2:])
    elif sys.argv[1:2] == ["--redraw-native"]:
        import argparse
        from shared_test_units.figures import plot_native_integration

        parser = argparse.ArgumentParser(
            description="Redraw the native integration comparison.",
        )
        parser.add_argument(
            "--redraw-native",
            required=True,
            metavar="TABLE_DIRECTORY",
        )
        args = parser.parse_args()
        plot_native_integration(
            directory=args.redraw_native,
            families=NATIVE_FAMILIES,
            n_candidates=None,
            tolerance=u.CHI2_TOLERANCE,
        )
    else:
        unittest.main(verbosity=2)
