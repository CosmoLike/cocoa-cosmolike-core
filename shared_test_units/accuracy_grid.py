"""Compare independent sampling grids on a project's focused and broad draws.

The project supplies its harness, likelihood names and point source. Each
trial updates just the specified grid while keeping the other MCMC controls.
"""

import os
import argparse
from ctypes import CDLL
import json
import shutil
import time
import traceback

import numpy as np
from shared_test_units import projection_suites as suites
from shared_test_units.common import TIMING_OMP_THREADS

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


def mcmc_lower_bound(
    effect,  # a key of EFFECTS
    record,  # path of the broad record; the focused one sits beside it
):
    """Return (lower bound, its source) of the postprocessing selection.

    The bound is the MCMC setting of the focused record of the same
    effect and probe. Without that record, or when it selected nothing,
    the bound is the first candidate, and the returned text says so.

    Arguments:
      effect = a key of EFFECTS.
      record = path of the broad record <effect>_<probe>_broad.txt.
    """
    candidates = EFFECTS[effect]["candidates"]
    path = record.replace("_broad.txt", "_focused.txt")
    if os.path.isfile(path):
        with open(path) as f:
            for line in f:
                if not line.startswith(MCMC_PREFIX):
                    continue
                text = line[len(MCMC_PREFIX):].strip()
                for candidate in candidates:
                    if text == setting_text(effect=effect, setting=candidate):
                        return candidate, f"the MCMC setting of {os.path.basename(path)}"
    return candidates[0], (f"the first candidate: {os.path.basename(path)} is "
                           "absent or selects nothing")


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
    common = {"effect": effect, "like": like, "ci": ci, "read_vector": read_vector}
    start = time.perf_counter()
    set_setting(effect=effect, like=like, ci=ci, setting=production)
    model.logposterior(point, cached=False)
    cobaya_seconds = time.perf_counter() - start
    cobaya_vector = np.array(read_vector(), dtype="float64")
    print(check_leftover_state(production=production, **common), flush=True)
    vectors = {}
    for setting in settings:
        vectors[setting] = vector_at(setting=setting, **common)
    timing = {}
    for setting in settings:
        start = time.perf_counter()
        vector_at(setting=setting, **common)
        timing[setting] = time.perf_counter() - start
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

    def __init__(self, u, likelihoods, description, reference=None, replay_native=False):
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
        the SHA-256 that joint_points.json records (as test_accuracy.py reads
        them). Ids are 1000 + the row number.

        Returns:
          ([(id, point), ...], path of the table).

        Raises:
          ValueError when the table differs from its digest or has another shape.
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
            if "focused" == bank:
                assert ordinary == selected_native, (
                    f"{family}: the focused native setting differs from the MCMC example"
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
        selected_text = "none (no candidate passes at every point)"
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
        os.makedirs(os.path.dirname(record), exist_ok=True)
        with open(record, "w") as f:
            f.write(text)
        # the vectors of every row, for later checks (not published): "ids",
        # "deltas" (n_points, n_settings) and one "vectors_<row name>"
        # (n_points, n_data) per setting
        arrays = {"ids": np.array([seed for seed, _ in points]), "deltas": deltas}
        for setting in settings:
            arrays["vectors_" + row_name(setting)] = np.vstack(
                [results[index][0][setting] for index in range(len(points))])
        np.savez(record.replace(".txt", ".npz"), **arrays)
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
        names = sorted(name for name in os.listdir(directory)
                       if name.endswith(".txt") and name.split("_")[0] in
                       ("pk", "lensing", "fastpt"))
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
        from .survey_settings import apply_working

        # the probe is the word before "_focused.txt"; the effect is all that
        # precedes it (an effect name may hold underscores)
        name = os.path.basename(record)
        probe = name.split("_")[-2]
        effect = name[:-len(f"_{probe}_focused.txt")]
        if effect not in EFFECTS or probe not in self.likelihoods:
            raise ValueError(f"{record} is not a focused record of this script")
        text = None
        with open(record) as handle:
            for line in handle:
                if line.startswith(MCMC_PREFIX):
                    text = line[len(MCMC_PREFIX):].strip()
        values = None
        for candidate in EFFECTS[effect]["candidates"]:
            if text == setting_text(effect=effect, setting=candidate):
                values = dict(zip(EFFECTS[effect]["keys"], candidate, strict=True))
        if values is None:
            raise ValueError(f"{record} names no MCMC setting ({text})")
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
        rank = 0
        size = 1
        if args.mpi:
            from mpi4py import MPI

            communicator = MPI.COMM_WORLD
            rank = communicator.Get_rank()
            size = communicator.Get_size()
        else:
            # the launchers of Open MPI, MPICH, PMIx and MVAPICH set one of
            # these; without --mpi every process would repeat the scan
            for key in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE",
                        "MV2_COMM_WORLD_SIZE"):
                if 1 < int(os.environ.get(key, "1")):
                    parser.error("use --mpi under mpirun")
        threads = int(os.environ["OMP_NUM_THREADS"])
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
        failure = None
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
                return 0

            # Step 4: this process's points: rank, rank + size, ... Every MPI
            # process runs this same code; the stride hands each point to
            # exactly one process (with 2 processes, rank 1 takes the indices
            # 1, 3, 5, ...).
            try:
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
                        native = CDLL(ci.__file__).omp_get_max_threads()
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
            except Exception as error:
                if communicator is None:
                    raise
                # every process must reach the gather below, or the others wait
                traceback.print_exc()
                failure = f"rank {rank}: {type(error).__name__}: {error}"

        # Step 5: rank 0 scores, selects and writes the record. gather is a
        # collective call: every process sends its tuple, rank 0 receives the
        # list of all of them (in rank order) and the others receive None.
        gathered = [(local, failure, abba_line, n_eff)]
        if communicator is not None:
            gathered = communicator.gather(gathered[0], root=0)
        status = 0
        if 0 == rank:
            try:
                status = self.summarize(
                    gathered=gathered,
                    context={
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
                    },
                )
            except Exception:
                if communicator is None:
                    raise
                # the other processes wait in the broadcast below; -1 tells
                # them to stop with an error instead of waiting forever
                traceback.print_exc()
                status = -1
        if communicator is not None:
            status = communicator.bcast(status, root=0)
        if 0 > status:
            raise RuntimeError("rank 0 could not summarize the scan (traceback above)")
        return status
