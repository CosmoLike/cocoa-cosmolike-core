"""Compute and validate non-Limber projection comparisons.

How to read this module
-----------------------
Start at scan_point and choose_setting to see one setting scored and then
selected. Read reference_stability before accepting a strict comparison
target. JointRefinement and main repeat the check with controls varied
together. Skip record serialization and MPI helpers on a first pass.
A project helper (u) is the survey's cocoa_test_utils module with example
settings and paths; a digest is a SHA-256 fingerprint of exact file bytes.

The first group of functions handles the single-control scans. The test
factory binds them to a project's compiled interface. JointRefinement and
main run a second check with the chosen controls varied together.
"""

import hashlib
import os
import time
from ctypes import CDLL
import numpy as np
from shared_test_units.worker_process import omp_max_threads
import argparse
from copy import deepcopy
from dataclasses import dataclass, replace
import json
import sys
import traceback


# Shared evaluation and selection steps of the project non-Limber scans.
#
# Each caller passes its harness, setting ladder and project-specific checks
# explicitly. The survey scripts own their command lines, input paths and
# published records.

def sha256_of_file(path):
    """Return the SHA-256 digest of a file, so the record names its points.

    Arguments:
      path = the file to fingerprint.

    Returns:
      the hexadecimal digest string.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        # read in 1 MB pieces; an empty piece means the end of the file
        piece = f.read(1 << 20)
        while 0 < len(piece):
            digest.update(piece)
            piece = f.read(1 << 20)
    return digest.hexdigest()


def prepare_environment(*, u):
    """Check the Cocoa environment and move to ROOTDIR.

    The yaml paths (the data sets, CAMB's folder) are relative to ROOTDIR,
    the Cocoa/ folder start_cocoa.sh exports.

    Returns:
      nothing; the working directory becomes ROOTDIR.

    Raises:
      RuntimeError when ROOTDIR is not exported.
    """
    u.require_cocoa_environment()


def build_model(
    info,  # resolved model options
    *,
    u,  # survey test helpers
):
    """Build the Cobaya model of the N-models example.

    Arguments:
      info = the Cobaya input dictionary of load_scan_inputs.

    Returns:
      the Cobaya model, usable in a with-statement that closes it.
    """
    return u.make_model(info)


def evaluate_point(
    model,  # the Cobaya model
    point,  # {sampled name: value}
    *,
    u,
):
    """Run the full evaluation (CAMB, then the likelihood) at one point.

    Arguments:
      model = the Cobaya model.
      point = {sampled name: value}.

    Returns:
      the chi2; cosmolike now holds the point's cosmology and nuisance
      parameters.

    Raises:
      AssertionError when the chi2 is not finite.
    """
    return u.evaluate_chi2(model, point)


def format_number(value):
    """Format a statistic for the table; None prints as "-".

    Arguments:
      value = a float or None.

    Returns:
      the formatted text.
    """
    if value is None:
        return "-"
    return f"{value:.3g}"


def apply_setting(
    ci,  # the project's compiled interface
    setting,  # {"cap", "gs_tol", "gg_tol"}
):
    """Send one cap and one tolerance pair to cosmolike.

    The cap goes last on purpose: init_lmax_nonlimber draws a new table
    nonce (Ntable.random), so every cosmolike table rebuilds at the next
    data-vector request, whatever changed. That makes each timed call a
    full rebuild, as at a new MCMC step, and makes the timings of different
    settings comparable.

    Arguments:
      ci      = the project's compiled interface.
      setting = {"cap": lmax_nonlimber, "gs_tol": gamma_t tolerance, "gg_tol":
                w(theta) tolerance}.

    Returns:
      nothing; cosmolike's global settings change.
    """
    ci.init_nonlimber_tolerance(
        gg_tol=setting["gg_tol"],
        gs_tol=setting["gs_tol"],
    )
    ci.init_lmax_nonlimber(lmax=setting["cap"])


def parse_selection(
    text,  # saved setting line
    *,
    SHIPPED_KEYS,  # required control names
):
    """Turn the text of a selected setting into likelihood values.

    Arguments:
      text = "lmax_nonlimber 225, nonlimber_tolerance_gs 0.0001,
             nonlimber_tolerance_gg 0.0001" (recorded_selection).

    Returns:
      {key: value} for SHIPPED_KEYS: the cap as int, the tolerances as
      float.

    Raises:
      ValueError when a key of SHIPPED_KEYS is missing or repeated.
    """
    values = {}
    for item in text.split(","):
        # each item is "<key> <value>"; split() drops the spaces around it
        words = item.split()
        if 2 != len(words) or words[0] not in SHIPPED_KEYS or words[0] in values:
            raise ValueError(
                f"cannot read the setting {text!r}: one '<key> <value>' item "
                f"per key of {SHIPPED_KEYS} is required")
        if "lmax_nonlimber" == words[0]:
            values[words[0]] = int(words[1])
        else:
            values[words[0]] = float(words[1])
    if len(values) != len(SHIPPED_KEYS):
        raise ValueError(f"the setting {text!r} lacks a key of {SHIPPED_KEYS}")
    return values


def group_statistics(
    deltas,  # (n_points,) delta chi2 of one setting
    selected,  # (n_points,) boolean, the points of the group
    *,
    DELTA_CHI2_LIMIT,
):
    """Return the largest, the median and the count at or above the limit.

    Arguments:
      deltas   = (n_points,) delta chi2 of one setting.
      selected = (n_points,) boolean, the points of the group.

    Returns:
      (largest, median, above, count); largest and median are None for an
      empty group.
    """
    values = deltas[selected]
    count = len(values)
    if 0 == count:
        return None, None, 0, 0
    # a point fails at delta chi2 >= limit, the same test as choose_setting
    above = int(np.sum(values >= DELTA_CHI2_LIMIT))
    return float(np.max(values)), float(np.median(values)), above, count


def example_setting(shipped):
    """Return the Lambda-CDM example's setting in the form of a scan row.

    Arguments:
      shipped = {key: value} for SHIPPED_KEYS, from read_shipped_values.

    Returns:
      dict {"cap", "gg_tol", "gs_tol"}, the form of build_settings.
    """
    return {
        "cap": shipped["lmax_nonlimber"],
        "gg_tol": shipped["nonlimber_tolerance_gg"],
        "gs_tol": shipped["nonlimber_tolerance_gs"],
    }


def scan_local_points(
    model,  # the Cobaya model of the example
    ci,  # the project's compiled interface
    read_vector,  # zero-argument function returning the masked theory vector
    precision,  # (n, n) masked inverse covariance
    points,  # all stored points
    settings,  # the list of build_settings
    reference_index,  # position of the reference in settings
    production,  # the likelihood's own setting
    threads,  # OpenMP threads of the timed calls
    rank,  # this process's MPI rank (0 without MPI)
    size,  # number of MPI processes (1 without MPI)
    camb_physics,  # dict of checked CAMB settings, completed here
    stored=None,  # reference_store entry of the sample, or None
    *,
    scan_point,
    REQUIRED_CAMB_PHYSICS,
):
    """Scan this process's share of the points: rank, rank + size, ...

    After the first point it checks what the run itself applied: the
    OpenMP team of the compiled library and the N_eff CAMB computed with.

    Arguments:
      model           = the Cobaya model of the example.
      ci              = the project's compiled interface.
      read_vector     = zero-argument function returning the masked theory
                        vector.
      precision       = (n, n) masked inverse covariance.

      points          = all stored points; this process takes every size-th
                        one starting at rank.
      settings        = the list of build_settings.
      reference_index = position of the reference in settings.
      production      = the likelihood's own setting.
      stored          = the stored reference entry of the sample (its row i
                        is the reference vector of point i), or None.

      threads         = OpenMP threads of the timed calls.
      rank            = this process's MPI rank (0 without MPI).
      size            = the number of MPI processes (1 without MPI).

      camb_physics    = dict of checked CAMB settings; the applied N_eff is
                        added to it.

    Returns:
      {point index: (deltas, seconds, reference vector)} for this
      process's points.

    Raises:
      AssertionError when the OpenMP team or CAMB's N_eff differs from the
      requested one, or when scan_point refuses a point.
    """
    local = {}
    first = True
    for index in range(rank, len(points), size):
        start = time.perf_counter()
        stored_reference = None
        if stored is not None:
            stored_reference = stored["vectors"][index]
        (
            deltas,
            seconds,
            reference,
        ) = scan_point(
            model=model,
            ci=ci,
            read_vector=read_vector,
            precision=precision,
            point=points[index],
            settings=settings,
            reference_index=reference_index,
            production=production,
            rotation=index % len(settings),
            threads=threads,
            warm_up=first,
            stored_reference=stored_reference,
        )
        if first:
            # CDLL opens the compiled library already loaded in this
            # process, so omp_get_max_threads reports the team in use
            native_threads = omp_max_threads(CDLL(ci.__file__))
            if native_threads != threads:
                raise AssertionError(
                    f"cosmolike runs {native_threads} OpenMP threads, "
                    f"OMP_NUM_THREADS asks for {threads}",
                )
            # the first return value (CAMB's results object) is not needed
            unused_results, transfer = (
                model.theory["camb.transfers"].get_CAMB_transfers()
            )
            neff = float(transfer.Params.N_eff)
            if not abs(neff - REQUIRED_CAMB_PHYSICS["nnu"]) <= 1e-6:
                raise AssertionError(
                    f"CAMB ran with N_eff = {neff}, the run requires "
                    f"{REQUIRED_CAMB_PHYSICS['nnu']}",
                )
            camb_physics["N_eff applied"] = round(neff, 6)
            first = False
        local[index] = (deltas, seconds, reference)
        print(
            f"  rank {rank}: point {index + 1}/{len(points)} "
            f"({time.perf_counter() - start:.1f} s)",
            flush=True,
        )
    return local


def build_settings(
    space,  # real or Fourier observables
    *,
    SCAN_SETTINGS,  # candidate grid
    REFERENCE_CAP,  # reference multipole limit
):
    """List the scanned settings, the reference included.

    Arguments:
      space = "real" or "fourier", the space of the scored data vector.
              Fourier-space vectors never take the early exit, so there the only
              tolerance pair is the reference pair.

    Returns:
      (settings, reference_index): a list of dictionaries {"cap", "gs_tol",
      "gg_tol"} in SCAN_SETTINGS order, and the position of the reference.
    """
    if space not in ("real", "fourier"):
        raise ValueError(
            f"projection space {space!r} is unsupported; use 'real' or 'fourier'"
        )
    settings = []
    for cap, gg_tol, gs_tol in SCAN_SETTINGS:
        if space == "real" or (gg_tol == 0.0 and gs_tol == 0.0):
            settings.append({"cap": cap, "gg_tol": gg_tol, "gs_tol": gs_tol})
    reference = {"cap": REFERENCE_CAP, "gg_tol": 0.0, "gs_tol": 0.0}
    return settings, settings.index(reference)


def scan_point(
    model,  # the Cobaya model of the example
    ci,  # the project's compiled interface
    read_vector,  # zero-argument function returning the masked theory vector
    precision,  # (n, n) masked inverse covariance
    point,  # {sampled name: value}
    settings,  # the list of build_settings
    reference_index,  # position of the reference in settings
    production,  # the likelihood's own setting, {"cap", "gs_tol", "gg_tol"}
    rotation,  # position of the first timed setting
    threads,  # OpenMP threads of the timed calls
    warm_up,  # True runs one untimed pass over the settings first
    stored_reference=None,  # the stored reference vector of the point, or None
    *,
    apply_setting,
    evaluate_point,
):
    """Evaluate one point once with Cobaya, then every setting without CAMB.

    Arguments:
      model            = the Cobaya model of the example.
      ci               = the project's compiled interface.
      read_vector      = zero-argument function returning the masked theory vector
                         of the cosmology loaded in cosmolike.
      precision        = (n, n) masked inverse covariance.
      point            = {sampled name: value}.
      stored_reference = the reference vector of this point from the reference
                         store; the reference row is then not computed and its
                         time is NaN.

      settings         = the list of build_settings.
      reference_index  = position of the reference in settings.
      production       = the likelihood's own setting.

      rotation         = position of the first timed setting; rotating it from
                         point to point spreads any order effect over all
                         settings.
      threads          = OpenMP threads of the timed calls.
      warm_up          = True runs one untimed pass over the settings first.

    Returns:
      (deltas, seconds, reference): float arrays (n_settings,) of delta
      chi2 against the reference and of the time of one data-vector
      computation [s], and the reference vector (n_data,).

    Raises:
      AssertionError when a vector is not finite or has the wrong length,
      or when the likelihood's settings, restored after the scan, do not
      give back the Cobaya vector bit for bit.
    """
    n_settings = len(settings)
    # the full evaluation (CAMB, then the likelihood) at the likelihood's
    # own settings; it also loads the cosmology the scan reuses
    apply_setting(
        ci=ci,
        setting=production,
    )
    evaluate_point(
        model=model,
        point=point,
    )
    cobaya_vector = np.array(read_vector(), dtype="float64")
    if cobaya_vector.shape != (len(precision),):
        raise AssertionError(
            f"the masked vector has {cobaya_vector.shape} entries, the "
            f"masked inverse covariance {len(precision)} rows",
        )
    # a stored reference row is neither warmed up nor computed
    skipped = -1
    if stored_reference is not None:
        skipped = reference_index
    if warm_up:
        for index in range(n_settings):
            if index == skipped:
                continue
            apply_setting(
                ci=ci,
                setting=settings[index],
            )
            read_vector()
    vectors = [None] * n_settings
    seconds = np.zeros(n_settings)
    if stored_reference is not None:
        vectors[reference_index] = np.array(stored_reference, dtype="float64")
        seconds[reference_index] = np.nan
    for step in range(n_settings):
        index = (rotation + step) % n_settings
        if index == skipped:
            continue
        apply_setting(
            ci=ci,
            setting=settings[index],
        )
        # some libraries reset the process-wide OpenMP team; every timed
        # call starts from the same thread count
        ci.set_omp_threads(n=threads)
        start = time.perf_counter()
        vector = read_vector()
        seconds[index] = time.perf_counter() - start
        vector = np.array(vector, dtype="float64")
        if not np.isfinite(vector).all():
            raise AssertionError(
                f"setting {settings[index]}: the data vector has non-finite "
                f"entries at {point}",
            )
        vectors[index] = vector
    # back to the likelihood's settings: the vector must be the one of the
    # Cobaya evaluation, bit for bit, or the setter path does not reproduce
    # the likelihood (and the next point would start from a wrong state)
    apply_setting(
        ci=ci,
        setting=production,
    )
    returned = np.array(read_vector(), dtype="float64")
    if not np.array_equal(returned, cobaya_vector):
        largest = float(np.max(np.abs(returned - cobaya_vector)))
        raise AssertionError(
            "after the scan, the likelihood's own settings "
            f"{production} gave another vector than the Cobaya evaluation "
            f"(largest difference {largest:.3e}) at {point}: the compiled "
            "setters do not reproduce the likelihood, so the scan is not valid",
        )
    reference = vectors[reference_index]
    deltas = np.zeros(n_settings)
    for index in range(n_settings):
        difference = vectors[index] - reference
        deltas[index] = float(difference @ precision @ difference)
    return deltas, seconds, reference


def reference_stability(
    settings,  # the list of build_settings
    deltas,  # (n_points, n_settings) delta chi2 against the reference
    held,  # (n_points,) boolean held flags
    *,
    STABILITY_CAP,
    REFERENCE_CAP,
):
    """Score the STABILITY_CAP row against the reference, as a report.

    Arguments:
      settings = the list of build_settings.
      deltas   = (n_points, n_settings) delta chi2 against the reference.
      held     = (n_points,) boolean, True for a held point; it labels the values
                 of the second line.

    Returns:
      lines: the record lines, the largest value and the median of the
      STABILITY_CAP row (both exits off), then its value at every point
      in point order (h after a held point's value).

    Raises:
      ValueError when the scan has no STABILITY_CAP row.
    """
    # The zero-tolerance high-cap row measures whether the reference itself has
    # stabilized.
    row = {"cap": STABILITY_CAP, "gg_tol": 0.0, "gs_tol": 0.0}
    if row not in settings:
        raise ValueError(
            f"the scan has no row (cap {STABILITY_CAP}, both exits off); "
            "add it to SCAN_SETTINGS",
        )
    column = deltas[:, settings.index(row)]
    n_points = len(column)
    values = []
    for point in range(n_points):
        mark = ""
        if held[point]:
            mark = "h"
        values.append(f"{float(column[point]):.4g}{mark}")
    lines = [
        f"reference stability: cap {STABILITY_CAP} against the reference cap "
        f"{REFERENCE_CAP} (both exits off): maximum delta chi2 "
        f"{float(np.max(column)):.4g} over the {n_points} points, median "
        f"{float(np.median(column)):.4g}",
        f"reference stability: delta chi2 per point (h = held): {' '.join(values)}",
    ]
    return lines


def eligible_positions(
    settings,  # the list of build_settings
    example,  # the example's setting, {"cap", "gg_tol", "gs_tol"}
    bank="broad",  # the test sample: "focused" or "broad"
):
    """Return the positions of the settings the selection may choose.

    On the focused sample every setting is eligible: the selection
    chooses the MCMC setting itself, so it may be looser or stricter than
    the one the example ships today. On the broad sample the scan chooses
    the postprocessing setting, which evaluates chain samples again after
    an MCMC run with the example's setting; a looser postprocessing
    setting would be less accurate than the run it checks.
    A setting is at least as strict when its cap is not lower and neither
    tolerance is larger. A tolerance of 0 disables the early exit and is
    the strictest value, so the plain numerical comparison is right for it
    too.

    Arguments:
      settings = the list of build_settings.
      example  = the example's setting, from example_setting.
      bank     = "focused" (every setting) or "broad" (at least as strict as
                 the example).

    Returns:
      list of positions in settings, in scan order.

    Raises:
      ValueError when no setting is at least as strict as the example.
    """
    # Broad rows must be at least as strict as production before they can serve as
    # comparison references.
    if bank not in ("focused", "broad"):
        raise ValueError(
            f"sample bank {bank!r} is unsupported; use 'focused' or 'broad'"
        )
    eligible = []
    if "focused" == bank:
        for index in range(len(settings)):
            eligible.append(index)
        return eligible
    for index in range(len(settings)):
        setting = settings[index]
        if (setting["cap"] >= example["cap"]
                and setting["gg_tol"] <= example["gg_tol"]
                and setting["gs_tol"] <= example["gs_tol"]):
            eligible.append(index)
    if 0 == len(eligible):
        raise ValueError(
            f"no scanned setting is at least as strict as the Lambda-CDM "
            f"example's (cap {example['cap']}, tolerances gg "
            f"{example['gg_tol']:g}, gs {example['gs_tol']:g}): add such a "
            "row to SCAN_SETTINGS, or raise REFERENCE_CAP to at least the "
            "example's cap",
        )
    return eligible


def selection_order(settings):
    """Return the positions of the settings, cheapest setting first.

    The selection walks the settings in this order and stops at the first
    one that passes, so the order states which setting costs least. The
    key of a setting is

        (number of zero tolerances, cap, -gg tolerance, -gs tolerance)

    and Python compares two keys entry by entry, like words in a
    dictionary: a later entry matters only when all earlier entries are
    equal. The entries, in that order:
      - a zero tolerance never takes the early exit, so it computes every
        block of 16 multipoles up to the cap; fewer zeros is cheaper;
      - a lower cap computes fewer multipoles with the non-Limber
        projection;
      - a larger tolerance exits earlier, so the tolerances enter with a
        minus sign (the larger tolerance sorts first);
      - the gg tolerance comes before the gs tolerance because the
        clustering non-Limber block costs most.
    The key uses only the settings, never a measured time, so every run
    walks the same order. The record's table keeps the SCAN_SETTINGS
    order; only the selection walks this one.

    Arguments:
      settings = the list of build_settings, dictionaries {"cap", "gg_tol",
                 "gs_tol"}.

    Returns:
      list of positions in settings, cheapest setting first.

    Raises:
      AssertionError when the sorted positions are not every position of
      settings exactly once.
    """
    keys = []
    for index in range(len(settings)):
        setting = settings[index]
        # count the tolerances that disable the early exit (value 0)
        zeros = 0
        if 0.0 == setting["gg_tol"]:
            zeros += 1
        if 0.0 == setting["gs_tol"]:
            zeros += 1
        # the position goes last: it only separates two identical rows, so
        # it never changes the order the four cost entries give
        key = (
            zeros,
            setting["cap"],
            -setting["gg_tol"],
            -setting["gs_tol"],
            index,
        )
        keys.append(key)
    # sorted returns a new list with the keys in ascending order, compared
    # entry by entry as described above
    keys = sorted(keys)
    order = []
    for key in keys:
        # the last entry of each key is the position of its setting
        order.append(key[-1])
    # every setting must appear exactly once, or a setting could be skipped
    # or tried twice by the selection
    if sorted(order) != list(range(len(settings))):
        raise AssertionError(
            f"the selection order {order} is not a permutation of the "
            f"{len(settings)} settings; check selection_order",
        )
    return order


def choose_setting(
    settings,  # the list of build_settings
    deltas,  # (n_points, n_settings) delta chi2
    held,  # (n_points,) boolean held flags
    example,  # the example's setting, {"cap", "gg_tol", "gs_tol"}
    bank="broad",  # the test sample: "focused" or "broad"
    *,
    eligible_positions,
    selection_order,
    DELTA_CHI2_LIMIT,
):
    """Choose the setting of one test sample.

    Walks the eligible settings (eligible_positions) in selection_order and
    selects the first with delta chi2 < DELTA_CHI2_LIMIT at every point. When
    none passes it still selects, with a warning listing the failing points:
    on the broad sample the smallest largest delta chi2, on the focused sample
    the smallest median.

    Arguments:
      settings = the settings in the declared scan order.
      deltas   = (n_points, n_settings) delta chi2 against the reference.
      held     = (n_points,) boolean held flags (labels of the warning).
      example  = the Lambda-CDM example's setting, from example_setting.
      bank     = "focused" or "broad".

    Returns:
      dict with "eligible", "order" (cheapest first), "passing", "chosen",
      "chosen_note" and "warning" (empty when a setting passes).

    Raises:
      ValueError when no setting is at least as strict as the example.
    """
    if bank not in ("focused", "broad"):
        raise ValueError(
            f"sample bank {bank!r} is unsupported; use 'focused' or 'broad'"
        )
    if (deltas.ndim != 2 or not deltas.shape[0]
            or deltas.shape[1] != len(settings)
            or not np.isfinite(deltas).all() or np.any(deltas < 0)):
        raise ValueError("Need finite nonnegative distances for every point and setting")
    n_points = deltas.shape[0]
    eligible = eligible_positions(
        settings=settings,
        example=example,
        bank=bank,
    )
    # the cheapest-first order of all settings, then only the eligible ones
    # in that order; looser settings are never walked
    full_order = selection_order(settings=settings)
    order = []
    for index in full_order:
        if index in eligible:
            order.append(index)

    # a setting passes when its largest delta chi2 over the points is below
    # the limit, i.e. every point is below it
    passing = []
    for index in range(len(settings)):
        largest = float(np.max(deltas[:, index]))
        if DELTA_CHI2_LIMIT > largest:
            passing.append(index)

    # the first passing setting of the cheapest-first order
    chosen = None
    for index in order:
        if index in passing:
            chosen = index
            break

    warning = []
    if chosen is None:
        # no setting passes. Broad sample (postprocessing): the smallest
        # largest delta chi2, the pair (largest, median) compared as a
        # whole so the median only breaks a tie. Focused sample (MCMC): the
        # smallest median. The strict < keeps the earlier setting of the
        # order on a full tie.
        best = None
        for index in order:
            largest = float(np.max(deltas[:, index]))
            median = float(np.median(deltas[:, index]))
            key = (median,)
            if "broad" == bank:
                key = (largest, median)
            if best is None or key < best:
                chosen = index
                best = key
        setting = settings[chosen]
        statistic = f"smallest median delta chi2 over the points, {best[0]:.4g}"
        if "broad" == bank:
            statistic = (f"smallest largest delta chi2 over the points, {best[0]:.4g} "
                         f"(median {best[1]:.4g})")
        warning.append(
            f"WARNING: no eligible setting has delta chi2 < {DELTA_CHI2_LIMIT} "
            f"at every one of the {n_points} points; selected the {statistic}, at "
            f"lmax_nonlimber {setting['cap']}, nonlimber_tolerance_gs "
            f"{setting['gs_tol']:g}, nonlimber_tolerance_gg "
            f"{setting['gg_tol']:g}",
        )
        warning.append(
            f"WARNING: points with delta chi2 >= {DELTA_CHI2_LIMIT} at the "
            "selected setting (point number in the archive, from 1):",
        )
        for point in range(n_points):
            value = float(deltas[point, chosen])
            if DELTA_CHI2_LIMIT <= value:
                group = "drawn"
                if held[point]:
                    group = "held"
                warning.append(
                    f"WARNING:   point {point + 1} of {n_points} ({group}): "
                    f"delta chi2 {value:.4g}",
                )
    chosen_note = "selected for postprocessing"
    if "focused" == bank:
        chosen_note = "selected for MCMC"
    return {
        "eligible": eligible,
        "order": order,
        "passing": passing,
        "chosen": chosen,
        "chosen_note": chosen_note,
        "warning": warning,
    }


def check_camb_physics_joint(
    info,  # the Cobaya input dictionary the model is built from
    configuration,  # its file name, for the error message
    *,
    REQUIRED_CAMB_PHYSICS,
    u,
):
    """Refuse a configuration off the current physics standard.

    Golden rule 13: every configuration a long run reads is checked before
    the run starts. The CAMB block must state HMCode2020 and N_eff = 3.046
    explicitly; a missing key is an error, never replaced by CAMB's default.

    Arguments:
      info          = the Cobaya input dictionary the model is built from.
      configuration = its file name, for the error message.

    Returns:
      dict {key: value} of the checked CAMB settings, for the record.

    Raises:
      ValueError naming the key, its value and the required value.
    """
    extra_args = info["theory"]["camb"]["extra_args"]
    checked = {}
    for key in REQUIRED_CAMB_PHYSICS:
        required = REQUIRED_CAMB_PHYSICS[key]
        if key not in extra_args:
            raise ValueError(
                f"{configuration}: the CAMB extra_args do not state {key}; "
                f"the run requires {key}: {required} written explicitly",
            )
        if extra_args[key] != required:
            raise ValueError(
                f"{configuration}: CAMB {key} = {extra_args[key]!r}, the run "
                f"requires {required!r}; move the configuration to the "
                "current physics before scanning",
            )
        checked[key] = extra_args[key]
    # the CAMB accuracy of the example, recorded as the run uses it
    for key in (
        "AccuracyBoost",
        "k_per_logint",
        "kmax",
    ):
        checked[key] = extra_args.get(key, "not set")
    return checked


def read_shipped_values_joint(
    likelihood_name,  # selected survey likelihood
    *,
    TESTS_DIR,  # project test directory
    SHIPPED_KEYS,  # required control names
    u,  # survey test helpers
    project_relative,  # format a path for the record
):
    """Read the cap and the tolerances the likelihood class yaml ships.

    Arguments:
      likelihood_name = the Cobaya likelihood name, e.g. "lsst_y1.combo_3x2pt";
                        its class yaml is likelihood/combo_3x2pt.yaml.

    Returns:
      (values, path): {key: value} for SHIPPED_KEYS, and the yaml path
      relative to the project.

    Raises:
      KeyError naming a key the class yaml does not declare.
    """
    from cobaya.yaml import yaml_load_file

    # "lsst_y1.combo_3x2pt" -> "combo_3x2pt": the text after the last dot
    module_name = likelihood_name.split(".")[-1]
    path = os.path.join(
        os.path.dirname(TESTS_DIR),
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
    return values, project_relative(path)


def build_settings_joint(
    space,  # real or Fourier observables
    *,
    REFERENCE_PAIR,  # reference tolerances
    TOLERANCE_PAIRS,  # trial early-exit tolerances
    LMAX_NONLIMBER_CAPS,  # trial multipole limits
    REFERENCE_CAP,  # reference multipole limit
):
    """List the scanned settings, the reference included.

    Arguments:
      space = "real" or "fourier", the space of the scored data vector.
              Fourier-space vectors never take the early exit, so there the only
              tolerance pair is the reference pair.

    Returns:
      (settings, reference_index): a list of dictionaries {"cap", "gs_tol",
      "gg_tol"} in construction-cost order (cap ascending, then the
      TOLERANCE_PAIRS order), and the position of the reference.
    """

    # Real and Fourier scans use different cap lists; reject unknown spaces first.
    if space not in ("real", "fourier"):
        raise ValueError(
            f"projection space {space!r} is unsupported; use 'real' or 'fourier'"
        )
    if "fourier" == space:
        pairs = (REFERENCE_PAIR,)
    else:
        pairs = TOLERANCE_PAIRS

    # Retain insertion order because later reports name settings in this order.
    settings = []
    reference_index = None

    # The first matching cap becomes the reference index for comparisons.
    for cap in LMAX_NONLIMBER_CAPS:
        for pair in pairs:
            if REFERENCE_CAP == cap and REFERENCE_PAIR == pair:
                reference_index = len(settings)
            settings.append(
                {
                    "cap": cap,
                    "gs_tol": pair[0],
                    "gg_tol": pair[1],
                },
            )

    # A missing reference would make every distance ambiguous.
    if reference_index is None:
        raise ValueError(
            f"reference cap {REFERENCE_CAP} and tolerance pair {REFERENCE_PAIR} "
            "are absent from the scan settings; include the reference cap "
            "and pair in the scan ladders"
        )
    return settings, reference_index


def group_statistics_joint(
    deltas,  # (n_points,) delta chi2 of one setting
    selected,  # (n_points,) boolean, the points of the group
    *,
    DELTA_CHI2_LIMIT,
):
    """Return the largest, the median and the count at or above the limit.

    Arguments:
      deltas   = (n_points,) delta chi2 of one setting.
      selected = (n_points,) boolean, the points of the group.

    Returns:
      (largest, median, above, count); largest and median are None for an
      empty group.
    """
    values = deltas[selected]
    count = len(values)
    if 0 == count:
        return None, None, 0, 0
    above = int(np.sum(values >= DELTA_CHI2_LIMIT))
    return float(np.max(values)), float(np.median(values)), above, count


def scan_local_points_joint(
    model,  # the Cobaya model of the example
    ci,  # the project's compiled interface
    read_vector,  # zero-argument function returning the masked theory vector
    precision,  # (n, n) masked inverse covariance
    points,  # all stored points
    settings,  # the list of build_settings
    reference_index,  # position of the reference in settings
    production,  # the likelihood's own setting
    threads,  # OpenMP threads of the timed calls
    rank,  # this process's MPI rank (0 without MPI)
    size,  # number of MPI processes (1 without MPI)
    camb_physics,  # dict of checked CAMB settings, completed here
    *,
    scan_point,
    REQUIRED_CAMB_PHYSICS,
):
    """Scan this process's share of the points: rank, rank + size, ...

    After the first point it checks what the run itself applied: the
    OpenMP team of the compiled library and the N_eff CAMB computed with.

    Arguments:
      model           = the Cobaya model of the example.
      ci              = the project's compiled interface.
      read_vector     = zero-argument function returning the masked theory
                        vector.
      precision       = (n, n) masked inverse covariance.

      points          = all stored points; this process takes every size-th
                        one starting at rank.
      settings        = the list of build_settings.
      reference_index = position of the reference in settings.
      production      = the likelihood's own setting.

      threads         = OpenMP threads of the timed calls.
      rank            = this process's MPI rank (0 without MPI).
      size            = the number of MPI processes (1 without MPI).

      camb_physics    = dict of checked CAMB settings; the applied N_eff is
                        added to it.

    Returns:
      {point index: (deltas, seconds)} for this process's points.

    Raises:
      AssertionError when the OpenMP team or CAMB's N_eff differs from the
      requested one, or when scan_point refuses a point.
    """
    local = {}
    first = True
    for index in range(rank, len(points), size):
        start = time.perf_counter()
        (
            deltas,
            seconds,
        ) = scan_point(
            model=model,
            ci=ci,
            read_vector=read_vector,
            precision=precision,
            point=points[index],
            settings=settings,
            reference_index=reference_index,
            production=production,
            rotation=index % len(settings),
            threads=threads,
            warm_up=first,
        )
        if first:
            # CDLL opens the compiled library already loaded in this
            # process, so omp_get_max_threads reports the team in use
            native_threads = omp_max_threads(CDLL(ci.__file__))
            if native_threads != threads:
                raise AssertionError(
                    f"cosmolike runs {native_threads} OpenMP threads, "
                    f"OMP_NUM_THREADS asks for {threads}",
                )
            # the first return value (CAMB's results object) is not needed
            unused_results, transfer = (
                model.theory["camb.transfers"].get_CAMB_transfers()
            )
            neff = float(transfer.Params.N_eff)
            if not abs(neff - REQUIRED_CAMB_PHYSICS["nnu"]) <= 1e-6:
                raise AssertionError(
                    f"CAMB ran with N_eff = {neff}, the run requires "
                    f"{REQUIRED_CAMB_PHYSICS['nnu']}",
                )
            camb_physics["N_eff applied"] = round(neff, 6)
            first = False
        local[index] = (deltas, seconds)
        print(
            f"  rank {rank}: point {index + 1}/{len(points)} "
            f"({time.perf_counter() - start:.1f} s)",
            flush=True,
        )
    return local


def compared_keys(
    space,  # "real" or "fourier"
    likelihood_values,  # the recorded likelihood settings
):
    """Return the shipped keys whose value reaches the data vector.

    Arguments:
      space             = "real" or "fourier".
      likelihood_values = the recorded likelihood settings; their
                          adopt_limber_gg and adopt_limber_gs say which
                          tolerance is in use.

    Returns:
      (keys, notes): the SHIPPED_KEYS the check compares, and one sentence
      per key it does not compare, saying why.
    """
    # Fourier spectra never use the real-space early exits, so those controls cannot
    # affect that comparison.
    keys = ["lmax_nonlimber"]
    notes = []
    if "fourier" == space:
        notes.append(
            "the tolerances are not compared: the Fourier-space data vector "
            "never takes the early exit")
        return keys, notes
    if 0 == int(likelihood_values["adopt_limber_gs"]):
        keys.append("nonlimber_tolerance_gs")
    else:
        notes.append(
            "nonlimber_tolerance_gs is not compared: gamma_t is Limber "
            "(adopt_limber_gs 1), so it does not reach the data vector")
    if 0 == int(likelihood_values["adopt_limber_gg"]):
        keys.append("nonlimber_tolerance_gg")
    else:
        notes.append(
            "nonlimber_tolerance_gg is not compared: w(theta) is Limber "
            "(adopt_limber_gg 1), so it does not reach the data vector")
    return keys, notes


# Bind projection-scan checks to a project's actual inputs and interface.
#
# The checks cover non-Limber reference stability, Limber decisions and the
# quadratic-bias comparison. The project wrapper supplies its harness, compiled
# interface, bias study and likelihood name to ``build_nonlimber_checks``.
# The returned test functions run through that project's configuration.

def scan_module(name):
    """Import a project scan and restore the environment keys it sets.

    The thin scan wrappers set OpenMP, BLAS and Cobaya variables before
    importing numerical libraries. Restoring only those keys preserves
    unrelated changes that other code may make during the import.

    Arguments:
      name = importable name of the project's scan wrapper.

    Returns:
      the imported scan module.
    """
    # Thread variables are restored after import so a scan wrapper cannot change later
    # tests in this process.
    from importlib import import_module

    wrapper_keys = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "COBAYA_NOMPI",
    )
    saved = {}
    for key in wrapper_keys:
        saved[key] = os.environ.get(key)
    try:
        return import_module(name)
    finally:
        for key in wrapper_keys:
            value = saved[key]
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def build_nonlimber_checks(u, ci, bias, likelihood):
    """Bind the numerical checks to the project's actual scan drivers.

    Arguments:
      u = project test harness with the run-local input lookup.
      ci = project interface.
      bias = the bias study module, including its published FKEM cap.
      likelihood = 3x2pt likelihood name in the project benchmark.

    Returns the input readers and test functions collected by the project.
    """
    def _ordinary_nonlimber_inputs(
        example,  # path of the CPL benchmark relative to the project's tests folder
        tatt,  # this comparison uses nonlinear alignment
    ):
        """Read the CPL 3x2pt fiducial at ordinary likelihood and CAMB settings.

        The shared tolerance suite calls this function for the configuration
        and the point it evaluates.

        Arguments:
          example = path of the CPL benchmark yaml, relative to the project's
                    tests folder.
          tatt    = True asks for TATT intrinsic alignment; this comparison
                    runs with NLA only, so True fails the assertion below.

        Returns:
          (info, point): the Cobaya input dictionary without its sampler
          block, and the {parameter: value} point of its evaluate override.
        """
        from cobaya.yaml import yaml_load_file

        if tatt:
            raise ValueError(
                f"intrinsic-alignment choice tatt={tatt!r} is unsupported for "
                "this NLA projection check; run it with tatt=False"
            )
        # the run's copy in a run of run_end_to_end.sh (its selections write
        # the benchmark there), else the committed benchmark
        path = u.test_input(example)
        info = yaml_load_file(str(path))
        point = info.pop("sampler")["evaluate"]["override"]
        return info, point


    def _benchmark_nonlimber_settings():
        """Return the non-Limber settings the 3x2pt benchmark runs with.

        The focused non-Limber selection of a test run writes the chosen
        tolerances into the run's copy of this benchmark (u.test_input), so the
        expected values are read here, not written as literals: a new default
        needs no edit of this file.

        Returns:
          ((gg tolerance, gs tolerance), lmax_nonlimber) of the benchmark's
          likelihood block.
        """
        from cobaya.yaml import yaml_load_file

        path = u.test_input("fisher_reference/3x2pt/benchmark.yaml")
        block = yaml_load_file(str(path))["likelihood"][likelihood]
        tolerances = (block["nonlimber_tolerance_gg"], block["nonlimber_tolerance_gs"])
        return tolerances, block["lmax_nonlimber"]

    def test_focused_projection_tolerance():
        """A broad disagreement is advisory and a focused value at the limit fails."""
        # The prior-bank outlier must not affect the focused-only acceptance decision.
        import numpy as np
        import pytest
        from .nonlimber_bias import check_focused_agreement

        groups = np.repeat(["prior", "focused"], 25)
        distances = np.zeros(len(groups))
        distances[0] = 1.
        check_focused_agreement(
            distances=distances,
            groups=groups,
            limit=.2,
        )
        distances[-1] = .2
        with pytest.raises(ValueError, match="strictly below"):
            check_focused_agreement(
                distances=distances,
                groups=groups,
                limit=.2,
            )


    def test_svd_nonlinear_bias_white_noise_window():
        """Split the SVD white-noise term at high k and recover ordinary clustering.

        With nonzero quadratic bias, k_cut = 4 h/Mpc near the study cap,
        this projection samples spherical Bessel functions far above the
        turning point in their argument. Check both the spectrum near the cap
        and the angular correlation that sums all retained multipoles.
        """
        import numpy as np
        from shared_test_units.projection_suites import W_GG_SCALE_CUT_PARTITION_RTOL

        (
            info,
            center,
            _,
        ) = bias.configuration(u, mode="svd16")
        (
            model,
            ordinary,
            _,
        ) = bias.model_at_center(
            u=u,
            ci=ci,
            info=info,
            center=center,
        )
        with model:
            # Orders below 249 enter the Bessel table; 249-251 straddle the splice.
            cap = bias.STUDY_CAP
            ells = np.array([100., cap - 2., cap - 1., float(cap), cap + 1.])
            for observable in ("spectrum", "angular correlation"):
                pieces = []
                for cut, keep_ir in (
                    (-1., 1),
                    (4., 1),
                    (4., 0),
                ):
                    if observable == "spectrum":
                        part, _ = ci.C_gg_kwindow_tomo_ells(
                            kmax=cut,
                            keep_ir=keep_ir,
                            ells=ells,
                        )
                    else:
                        part = ci.w_gg_kwindow_tomo(kmax=cut, keep_ir=keep_ir)
                    assert np.isfinite(part).all(), observable
                    pieces.append(part)
                (
                    full,
                    infrared,
                    ultraviolet,
                ) = pieces
                scale = np.abs(infrared) + np.abs(ultraviolet)
                residual = np.abs(infrared + ultraviolet - full)
                assert np.all(residual <= W_GG_SCALE_CUT_PARTITION_RTOL * scale), observable
            np.testing.assert_array_equal(
                ordinary,
                bias.prediction(
                    model=model,
                    ci=ci,
                    point=center,
                ),
            )


    def test_scan_reference_stability():
        """Cap 800 is the reference; the cap-600 row is reported without a verdict."""
        import numpy as np

        scan = scan_module("nonlimber_settings_scan")
        assert 800 == scan.REFERENCE_CAP and 600 == scan.STABILITY_CAP
        settings, reference_index = scan.build_settings(space="real")
        assert {"cap": 800, "gg_tol": 0.0, "gs_tol": 0.0} == settings[reference_index]
        # the two reference caps come last in the cheapest-first order
        order = scan.selection_order(settings=settings)
        caps = [settings[index]["cap"] for index in order[-2:]]
        assert [600, 800] == caps
        stability = settings.index({"cap": 600, "gg_tol": 0.0, "gs_tol": 0.0})
        held = np.array([False, True, False])
        deltas = np.zeros((3, len(settings)))
        deltas[:, stability] = [0.001, 0.5, 0.005]
        lines = scan.reference_stability(settings=settings, deltas=deltas, held=held)
        # the largest value, the median and every point, with no verdict
        assert 2 == len(lines)
        assert "maximum delta chi2 0.5 over the 3 points, median 0.005" in lines[0]
        assert lines[1].endswith("0.001 0.5h 0.005")
        for word in ("passed", "FAILED", "limit"):
            assert word not in " ".join(lines)


    def test_scan_postprocessing_fallback():
        """None passes: broad takes the smallest largest, focused the smallest median."""
        import numpy as np

        scan = scan_module("nonlimber_settings_scan")
        settings, _ = scan.build_settings(space="real")
        # the loosest example: every row is eligible on the broad sample too
        example = {"cap": min(setting["cap"] for setting in settings),
                   "gg_tol": max(setting["gg_tol"] for setting in settings),
                   "gs_tol": max(setting["gs_tol"] for setting in settings)}
        order = scan.selection_order(settings=settings)
        held = np.array([False, False, True])
        deltas = np.ones((3, len(settings)))
        # the first row of the order has the smallest median but the largest
        # value 5; the second and third share the largest value 0.3 and the
        # third has the smaller median
        deltas[:, order[0]] = [5.0, 0.01, 0.01]
        deltas[:, order[1]] = [0.3, 0.3, 0.3]
        deltas[:, order[2]] = [0.3, 0.25, 0.25]
        broad = scan.choose_setting(settings=settings, deltas=deltas, held=held,
                                    example=example, bank="broad")
        assert order[2] == broad["chosen"]
        assert "smallest largest delta chi2" in broad["warning"][0]
        # the MCMC rule on the focused sample stays the smallest median
        focused = scan.choose_setting(settings=settings, deltas=deltas, held=held,
                                      example=example, bank="focused")
        assert order[0] == focused["chosen"]
        assert "smallest median delta chi2" in focused["warning"][0]


    def test_limber_scan_decision(tmp_path):
        """One point at or above 0.2 keeps the non-Limber calculation; post bounds by MCMC.

        Arguments:
          tmp_path = a new empty folder for this test. pytest passes it
                     because the argument has this name (a pytest-provided setup).
        """
        import numpy as np

        limber = scan_module("nonlimber_limber_scan")
        # lensing: every point below 0.2, the largest just below; clustering:
        # one point exactly at 0.2 (at or above the limit fails)
        deltas = {
            "adopt_limber_gs": np.array([0.01, 0.199999, 0.05]),
            "adopt_limber_gg": np.array([0.0, 0.2, 0.0]),
        }
        focused = limber.decide(deltas=deltas, bank="focused")
        assert {"adopt_limber_gs": 1, "adopt_limber_gg": 0} == focused
        # broad: the same scores with Limber allowed for both in MCMC give the
        # same answer; an MCMC value 0 keeps 0 even when every point passes
        broad = limber.decide(
            deltas=deltas,
            bank="broad",
            mcmc={"adopt_limber_gs": 1, "adopt_limber_gg": 1},
        )
        assert focused == broad
        passing = {
            "adopt_limber_gs": np.array([0.01, 0.02]),
            "adopt_limber_gg": np.array([0.01, 0.02]),
        }
        bounded = limber.decide(
            deltas=passing,
            bank="broad",
            mcmc={"adopt_limber_gs": 0, "adopt_limber_gg": 1},
        )
        assert {"adopt_limber_gs": 0, "adopt_limber_gg": 1} == bounded
        # refusals: no MCMC value on the broad sample, an unknown sample, a
        # non-finite score
        for bad in (
            {"deltas": passing, "bank": "broad", "mcmc": None},
            {"deltas": passing, "bank": "held", "mcmc": None},
            {"deltas": {"adopt_limber_gs": np.array([np.nan]),
                        "adopt_limber_gg": np.array([0.0])},
             "bank": "focused", "mcmc": None},
        ):
            try:
                limber.decide(**bad)
            except ValueError:
                continue
            raise AssertionError(f"decide accepted {bad}")
        # the record line round trip, read back as the broad run and the
        # installer read it
        text = limber.format_selection(focused)
        assert "adopt_limber_gs 1, adopt_limber_gg 0" == text
        record = tmp_path / limber.RECORD_NAMES["focused"]
        record.write_text("# a header\n" + limber.SELECTION_PREFIXES["focused"] + text + "\n")
        bound, source = limber.mcmc_bound(output_dir=str(tmp_path))
        assert focused == bound and "MCMC decision" in source
        record.unlink()
        bound, source = limber.mcmc_bound(output_dir=str(tmp_path))
        assert {"adopt_limber_gs": 0, "adopt_limber_gg": 0} == bound
        assert "absent" in source and "default" in source


    def test_selected_settings_report(tmp_path):
        """Report mode writes no yaml; --from-report applies it or refuses an edited file.

        Arguments:
          tmp_path = a new empty folder for this test (pytest-provided setup).
        """
        from .survey_reporting import apply_report, apply_settings

        block = ("likelihood", likelihood)
        camb = ("theory", "camb", "extra_args")
        first = tmp_path / "first.yaml"
        second = tmp_path / "second.yaml"
        for path in (first, second):
            path.write_text("theory:\n  camb:\n    extra_args:\n      kmax: 10.0\n"
                            f"likelihood:\n  {likelihood}:\n"
                            "    lmax_nonlimber: 225  # the cap\n")
        original = first.read_text()
        report = tmp_path / "recommended_settings.tsv"
        for path in (first, second):
            changes = apply_settings(path, block, {"lmax_nonlimber": 300}, "unit test",
                                     report, False)
            assert [("lmax_nonlimber", "225", "300")] == changes
        # a CAMB row, as the w0wa selection reports it
        changes = apply_settings(first, camb, {"kmax": 20.0}, "unit test", report, False)
        assert [("kmax", "10.0", "20.0")] == changes
        assert original == first.read_text()
        assert original == second.read_text()
        lines = report.read_text().splitlines()
        assert "file\tblock\tkey\tcurrent\trecommended\tselection" == lines[0]
        assert 4 == len(lines)
        # an edit after the run: that file is refused and left as edited,
        # the other file is written (both blocks)
        edited = original.replace("225", "250")
        second.write_text(edited)
        made, refused = apply_report(report=report, change_log=tmp_path / "log.tsv")
        assert [str(second)] == refused
        assert edited == second.read_text()
        assert 2 == len(made)
        assert "lmax_nonlimber: 300  # the cap" in first.read_text()
        assert "kmax: 20.0" in first.read_text()
        # applying again: the yaml already holds every recommendation of
        # first, which is not a refusal; second is still refused
        made, refused = apply_report(report=report)
        assert [] == made
        assert [str(second)] == refused


    def test_bias_compare_caps():
        """The study compares FKEM and SVD at the MCMC cap and at the scan caps 600 and 800."""
        import numpy as np
        from shared_test_units.nonlimber_bias import projection_distances

        scan = scan_module("nonlimber_settings_scan")
        assert (scan.STABILITY_CAP, scan.REFERENCE_CAP) == bias.SCAN_REFERENCE_CAPS
        caps = bias.compare_caps()
        assert caps == bias.study.compare_caps
        assert bias.STUDY_CAP == bias.study.cap
        assert bias.STUDY_CAP not in caps
        assert caps[-2:] == (600, 800) and len(set(caps)) == len(caps)
        if bias.selected_cap() not in (bias.STUDY_CAP, 600, 800):
            assert bias.selected_cap() == caps[0]
        # synthetic layout: shear, galaxy-shear and clustering blocks of two
        sizes = (2, 2, 2)
        base = np.ones((50, 6))
        full = {}
        for suffix, gs in (("", 0.0), ("_cap600", 0.1), ("_cap800", 0.2)):
            for mode, gg in (("fkem", 0.0), ("svd5", 0.01), ("svd16", 0.01)):
                vector = base.copy()
                vector[:, 2:4] += gs
                vector[:, 4:] += gg
                full[mode + suffix] = vector
        pairs, scores, records = projection_distances(
            full=full,
            sizes=sizes,
            precision=np.eye(6),
            compare_caps=(600, 800),
        )
        assert 15 == len(pairs) == len(scores)
        np.testing.assert_allclose(records["fkem_cap800_svd16_cap800"]["focused_max"], 2e-4)
        np.testing.assert_allclose(records["fkem_fkem_cap600"]["focused_max"], 0.02)


    def test_bias_cap_figures(tmp_path):
        """Install publishes the per-cap figures; seeding never copies them.

        Arguments:
          tmp_path = a new empty folder for this test (pytest-provided setup).
        """
        # Seeding installs only declared outputs, leaving an unrelated cap figure
        # outside the published study.
        from shared_test_units.nonlimber_bias import STUDY_INSTALLED, install_study, seed_study

        published = tmp_path / "published"
        run = tmp_path / "run"
        published.mkdir()
        run.mkdir()
        for name in ("fisher.npz", "bias_comparison_cap999.png"):
            (published / name).write_text(name)
        for name in (*STUDY_INSTALLED, "bias_comparison_cap600.png",
                     "bias_comparison_cap600.pdf"):
            (run / name).write_text(name)
        install_study(output=run, published=published)
        assert (published / "bias_comparison_cap600.pdf").is_file()
        assert not (published / "bias_comparison_cap999.png").exists()
        seed_study(output=tmp_path / "seeded", published=published)
        seeded = sorted(path.name for path in (tmp_path / "seeded").iterdir())
        assert ["fisher.npz"] == seeded

    return {
        "ordinary_inputs": _ordinary_nonlimber_inputs,
        "settings": _benchmark_nonlimber_settings,
        "focused_projection_tolerance": test_focused_projection_tolerance,
        "svd_nonlinear_bias_white_noise_window": test_svd_nonlinear_bias_white_noise_window,
        "scan_reference_stability": test_scan_reference_stability,
        "scan_postprocessing_fallback": test_scan_postprocessing_fallback,
        "limber_scan_decision": test_limber_scan_decision,
        "selected_settings_report": test_selected_settings_report,
        "bias_compare_caps": test_bias_compare_caps,
        "bias_cap_figures": test_bias_cap_figures,
    }


# The joint refinement of the non-Limber cap and the integration level.
#
# When the MCMC non-Limber setting of a project's N-models example is
# refined, does the error come from the cap (with its early exits) or from
# the integration level? Every row compares two settings at the same point
# with delta chi2 = (d_a - d_b)^T C^-1 (d_a - d_b). The candidate is the
# MCMC setting read back from the initialized likelihood (MCMC_KEYS); the
# reference is level REFERENCE_LEVEL at cap REFERENCE_CAP with both early
# exits off and the MCMC radial boost. The rows (JOINT_ROWS): joint, cap
# only, level only at either cap. The detail rows (detail_pairs) compare
# higher caps and the doubled radial boost at the MCMC level.
#
# The points are the 50 broad N-models points of the example and three
# boundary points near the upper edge of the Omega_m prior. A project
# gives its boundary points (an explicit list) or takes edge_points (a rule
# on the broad points).
#
# Every setting keeps the example's projection: the switches of
# JointRefinement.projection (low-rank gg, Limber-only gg or gs) are read
# back and required, never changed. A setting changes only the integration
# level, the cap lmax_nonlimber, the two early-exit tolerances and the
# radial boost nonlimber_accuracyboost.
#
# A project binds the study with a thin driver,
# projects/<project>/tests/data_vector/nonlimber_joint_refinement.py:
#
#     study = JointRefinement(project=..., probe=..., space=...,
#                             sizes_getter=..., blocks=..., split=...,
#                             projection=...)
#     sys.exit(main(u=u, study=study, script=__file__))
#
# Outputs in --output-dir (default chains/nonlimber_joint_refinement/ of
# the project): nonlimber_cap_reference.json, .npz (the detail vectors and
# the precision) and .txt (the tables). The level-REFERENCE_LEVEL vectors
# go to the reference store (--recompute-references computes them again;
# --reuse-rows-from OLD_TABLE reuses the rows a new table keeps).
# --dry-run runs the configuration, initialization and A/B/A checks, times
# one evaluation of every setting, prints the plan and writes nothing.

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
# A selected cap of 400 needs a higher comparison target. The survey
# accuracy reference already computes non-Limber spectra through 800;
# two higher caps check whether the 800-vector is stable.
ADAPTIVE_REFERENCE_CAP = 800
ADAPTIVE_DETAIL_CAPS = (800, 900, 1000)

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
                 "nonlimber_checks.py")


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
      inputs_loader = optional zero-argument loader of a verified run-local
                      configuration and joint points; None uses load_inputs.
      split_loader = optional function of resolved likelihood controls that
                     chooses active detail blocks after selection.
      adaptive_caps = choose an 800 reference when the selected cap is 400
                      or higher; False keeps the established 400 ladder.
      refine_svd_cap = vary SVD clustering's own cap with the FKEM cap;
                       False preserves the selected SVD cap.
      focused_gate = require focused joint scores below 0.2 in saved records.
      verify_camb_controls = read back the requested CAMB accuracy and k range.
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
    inputs_loader: object = None
    split_loader: object = None
    adaptive_caps: bool = False
    refine_svd_cap: bool = False
    focused_gate: bool = False
    verify_camb_controls: bool = False


# ---- the project bindings ---------------------------------------------------
#
# The functions of this block are the only place the study meets the
# project's test harness (u, its tests/cocoa_test_utils.py). They read the
# example as the N-models check and the non-Limber settings scan read it.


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
    # The joint receipt records resolved controls and all point and group hashes before
    # publication.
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

    # The final digest covers point and group order as well as numerical controls.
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


def _check_joint_score(
    value,  # full masked prediction distance, never a signed cross term
    label,  # pair of numerical settings
    row,  # one-based point number
):
    """Reject invalid Delta chi^2 before saving or reusing the joint comparison.

    Arguments: value = Delta chi^2 for the named comparison and point.
    Returns: None for a finite, nonnegative distance.
    Raises: ValueError if the prediction or inverse covariance is inconsistent.
    """
    if not np.isfinite(value) or value < 0:
        reason = "negative" if value < 0 else "nonfinite"
        raise ValueError(
            f"{reason} {label} score at joint row {row}: {value}. "
            "Expected finite Δχ² ≥ 0. Check the vectors and masked covariance."
        )


def check_record(
    output_dir,  # directory of the three saved records
    expected,  # identity computed from the current run's resolved inputs
    camb,  # required CAMB settings from the final working example
    study=None,  # optional joint projection policy
):
    """Check the saved comparison without evaluating the model.

    Arguments:
      output_dir = folder containing the joint JSON, text and vector files.
      expected   = joint_inputs for the current working copies.
      camb       = checked CAMB physics and numerical controls.
      study      = optional project policy for the cap ladder and SVD cap.

    Returns:
      None when the inputs, instantiated CAMB and likelihood controls
      (readbacks), and companion files agree.

    Raises:
      OSError for a missing file, ValueError for changed inputs or output,
      and KeyError for an incomplete record.
    """
    # Every saved row and vector hash is checked against the current joint inputs before
    # it is published.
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

    # Saved scores are checked against the current groups before native settings are
    # trusted.
    scores = record["joint_quadrature_and_cap"]["scores"]
    groups = [row["group"] for row in scores]
    if canonical_digest(groups) != expected["groups_sha256"]:
        raise ValueError("joint scores no longer cover the expected point groups")
    for index, row in enumerate(scores, start=1):
        if row["row"] != index:
            raise ValueError("joint scores are out of order")
        for label, _, _ in JOINT_ROWS:
            value = row["scores"][label]
            _check_joint_score(value=value, label=label, row=index)
        if (getattr(study, "focused_gate", False) and "focused" == row["group"]
                and row["scores"]["joint"] >= 0.2):
            raise ValueError(
                f"focused joint score at row {index} is "
                f"{row['scores']['joint']}; it must be below 0.2"
            )

    # Readback settings must equal the requested candidate and reference controls.
    controls = expected["controls"]
    adaptive = getattr(study, "adaptive_caps", False)
    refine_svd = getattr(study, "refine_svd_cap", False)
    evaluated = resolve_settings(
        mcmc=controls, adaptive_caps=adaptive, refine_svd_cap=refine_svd,
    )
    names = setting_names(
        mcmc=controls, adaptive_caps=adaptive, refine_svd_cap=refine_svd,
    )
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
    if getattr(study, "verify_camb_controls", False):
        effective_kmax = max(
            5 * camb["AccuracyBoost"],
            camb["kmax"],
            controls["kmax_boltzmann"] * controls["accuracyboost"],
        )
        readbacks = {
            "AccuracyBoost applied": camb["AccuracyBoost"],
            "lAccuracyBoost applied": camb["lAccuracyBoost"],
            "k_per_logint applied": camb["k_per_logint"],
            "effective kmax applied": effective_kmax,
            "halofit_version applied": camb["halofit_version"],
        }
        for key in (
            "HMCode_logT_AGN",
            "num_massive_neutrinos",
            "num_nu_massless",
        ):
            if key in camb:
                readbacks[key + " applied"] = camb[key]
        for key, value in readbacks.items():
            if settings["camb"].get(key) != value:
                raise ValueError(f"joint CAMB readback {key} differs from the selected YAML")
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
      ValueError for an unfinished, missing or out-of-date comparison.
    """
    # A completed run is verified in a child process before its joint record can be
    # installed.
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
    # The verifier runs under the saved YAML directory to check the record actually
    # being published.
    command = [
        sys.executable,
        str(Path(__file__).with_name("worker_process.py")),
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
    verify_angular=False,  # require and record CAMB's angular boost
    required_physics=None,  # case-specific CAMB physics, or the legacy standard
):
    """Refuse a configuration off the selected analysis physics.

    Golden rule 13: every configuration a long run reads is checked before
    the run starts. The default requires HMCode2020 and N_eff = 3.046;
    a case may supply its own physical model. A missing key is an error.

    Arguments:
      u             = the project's cocoa_test_utils module.
      info          = the Cobaya input dictionary the model is built from.
      configuration = its file name, for the error message.
      verify_angular = also require CAMB's angular boost in the record.
      required_physics = case-specific physical controls, or the default.

    Returns:
      dict {key: value} of the checked CAMB settings, for the record.

    Raises:
      ValueError naming the key, its value and the required value.
    """

    # Read resolved CAMB arguments, including values inherited from the model.
    extra_args = info["theory"]["camb"]["extra_args"]
    checked = {}

    # Every required physics value must match before accuracy knobs are inspected.
    if required_physics is None:
        required_physics = REQUIRED_CAMB_PHYSICS
    for key, required in required_physics.items():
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

    # Accuracy controls can vary, but their resolved values must be recorded.
    keys = ["AccuracyBoost", "k_per_logint", "kmax"]
    if verify_angular:
        keys.append("lAccuracyBoost")
    for key in keys:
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
            "shared_test_units/nonlimber_checks.py)")


# ---- the settings ------------------------------------------------------------


def effective_nonlimber_cap(mcmc, *, refine_svd_cap=False):
    """Return the cap used by the selected clustering projection.

    Arguments:
      mcmc           = resolved likelihood controls, including the projection flag.
      refine_svd_cap = whether this study also refines SVD clustering.

    Returns:
      The FKEM or SVD clustering transition multipole.
    """
    cap = int(mcmc["lmax_nonlimber"])
    if not refine_svd_cap:
        return cap
    if 1 == int(mcmc["adopt_limber_gg"]):
        return cap
    if 1 == int(mcmc["nonlimber_lowrank_gg"]):
        lowrank_cap = int(mcmc["nonlimber_lowrank_lmax"])
        if 0 == int(mcmc["adopt_limber_gs"]):
            return max(cap, lowrank_cap)
        return lowrank_cap
    return cap


def joint_cap_plan(mcmc, *, adaptive_caps=False, refine_svd_cap=False):
    """Choose a strict cap ladder above the selected active projection.

    Arguments:
      mcmc           = resolved MCMC controls, including both Limber flags.
      adaptive_caps  = allow the 800 reference when the selected cap reaches 400.
      refine_svd_cap = include SVD clustering's cap in the plan.

    Returns:
      (reference cap, three increasing detail caps).

    Raises:
      ValueError when no non-Limber block is active or the selected cap
      reaches the supported 800-multipole reference.
    """
    if not adaptive_caps:
        return REFERENCE_CAP, DETAIL_CAPS
    if (1 == int(mcmc["adopt_limber_gg"])
            and 1 == int(mcmc["adopt_limber_gs"])):
        raise ValueError("gg and gs both use Limber; a non-Limber cap has no effect")
    cap = effective_nonlimber_cap(mcmc=mcmc, refine_svd_cap=refine_svd_cap)
    if cap < REFERENCE_CAP:
        return REFERENCE_CAP, DETAIL_CAPS
    if cap < ADAPTIVE_REFERENCE_CAP:
        return ADAPTIVE_REFERENCE_CAP, ADAPTIVE_DETAIL_CAPS
    raise ValueError(
        f"selected non-Limber cap {cap} needs a verified reference above "
        f"{ADAPTIVE_REFERENCE_CAP}"
    )


def setting_names(mcmc, *, adaptive_caps=False, refine_svd_cap=False):
    """Return the names of the evaluated settings, by role.

    The names give the vector keys of the npz (row<N>_<name>): bB_cL is
    radial boost B (b1 = the MCMC boost, b2 = twice it) at cap L and the
    MCMC level; l7_ adds level 7.

    Arguments:
      mcmc           = the read-back MCMC values (the keys of MCMC_KEYS).
      adaptive_caps  = allow the 800 reference when the selected cap reaches 400.
      refine_svd_cap = also refine the separate SVD clustering cap.

    Returns:
      {role: name} with roles "candidate", "reference", "level7_mcmc_cap",
      "mcmc_level_reference_cap".
    """
    cap = effective_nonlimber_cap(mcmc=mcmc, refine_svd_cap=refine_svd_cap)
    reference_cap, unused_detail_caps = joint_cap_plan(
        mcmc=mcmc, adaptive_caps=adaptive_caps, refine_svd_cap=refine_svd_cap,
    )
    return {
        "candidate": f"b1_c{cap}",
        "reference": f"l{REFERENCE_LEVEL}_b1_c{reference_cap}",
        "level7_mcmc_cap": f"l{REFERENCE_LEVEL}_b1_c{cap}",
        "mcmc_level_reference_cap": f"b1_c{reference_cap}",
    }


def resolve_settings(mcmc, *, adaptive_caps=False, refine_svd_cap=False):
    """Build every evaluated setting from the read-back MCMC values.

    The settings, in order: the MCMC setting (the candidate); the caps of
    DETAIL_CAPS with both exits off at the MCMC level and boost; the first
    and last of those caps at twice the MCMC boost; level REFERENCE_LEVEL at
    the MCMC cap with the MCMC exits; and the reference, level
    REFERENCE_LEVEL at REFERENCE_CAP with both exits off. Every setting
    keeps the MCMC radial boost but the two doubled ones.

    Arguments:
      mcmc           = the read-back MCMC values (the keys of MCMC_KEYS).
      adaptive_caps  = allow the 800 reference when the selected cap reaches 400.
      refine_svd_cap = also refine the separate SVD clustering cap.

    Returns:
      {name: {"level", "cap", "gg_tol", "gs_tol", "boost"}} in that order.

    Raises:
      ValueError when a cap of DETAIL_CAPS does not exceed the MCMC cap.
    """

    # Use the read-back MCMC controls as the baseline for every comparison.
    level = int(mcmc["integration_accuracy"])
    cap = effective_nonlimber_cap(mcmc=mcmc, refine_svd_cap=refine_svd_cap)
    reference_cap, detail_caps = joint_cap_plan(
        mcmc=mcmc, adaptive_caps=adaptive_caps, refine_svd_cap=refine_svd_cap,
    )
    gg_tol = float(mcmc["nonlimber_tolerance_gg"])
    gs_tol = float(mcmc["nonlimber_tolerance_gs"])
    boost = float(mcmc["nonlimber_accuracyboost"])

    # The detail cap list must match the names used by the saved scan records.
    if 3 != len(detail_caps) or reference_cap != detail_caps[0]:
        raise ValueError(f"DETAIL_CAPS {DETAIL_CAPS} must hold three caps, the first "
                         f"REFERENCE_CAP {REFERENCE_CAP}: setting_names and "
                         "detail_pairs name the settings that way")
    for higher in detail_caps:
        if higher <= cap:
            raise ValueError(f"detail cap {higher} does not exceed the MCMC cap {cap}")

    # Keep settings ordered from ordinary inference toward stricter references.
    settings = {}
    settings[f"b1_c{cap}"] = {
        "level": level,
        "cap": cap,
        "gg_tol": gg_tol,
        "gs_tol": gs_tol,
        "boost": boost,
    }

    # Disable both early exits when testing larger non-Limber caps.
    for higher in detail_caps:
        settings[f"b1_c{higher}"] = {
            "level": level,
            "cap": higher,
            "gg_tol": 0.0,
            "gs_tol": 0.0,
            "boost": boost,
        }

    # Double only the radial boost for the two designated cap checks.
    for higher in (detail_caps[0], detail_caps[-1]):
        settings[f"b2_c{higher}"] = {
            "level": level,
            "cap": higher,
            "gg_tol": 0.0,
            "gs_tol": 0.0,
            "boost": 2.0 * boost,
        }

    # The same cap at the reference integration level isolates that level's effect.
    settings[f"l{REFERENCE_LEVEL}_b1_c{cap}"] = {
        "level": REFERENCE_LEVEL,
        "cap": cap,
        "gg_tol": gg_tol,
        "gs_tol": gs_tol,
        "boost": boost,
    }

    # The final setting is the strict reference for every measured vector.
    settings[f"l{REFERENCE_LEVEL}_b1_c{reference_cap}"] = {
        "level": REFERENCE_LEVEL,
        "cap": reference_cap,
        "gg_tol": 0.0,
        "gs_tol": 0.0,
        "boost": boost,
    }
    if refine_svd_cap and 1 == int(mcmc["nonlimber_lowrank_gg"]):
        selected_names = (f"b1_c{cap}", f"l{REFERENCE_LEVEL}_b1_c{cap}")
        for name, setting in settings.items():
            if name in selected_names:
                setting["gg_cap"] = int(mcmc["nonlimber_lowrank_lmax"])
                setting["gs_cap"] = int(mcmc["lmax_nonlimber"])
            else:
                setting["gg_cap"] = setting["cap"]
                setting["gs_cap"] = setting["cap"]
    return settings


def detail_pairs(mcmc, *, adaptive_caps=False, refine_svd_cap=False):
    """Return the pairs of the detail rows, all at the MCMC level.

    The MCMC setting against each higher cap, consecutive higher caps,
    the first against the last higher cap, and the doubled boost against
    its own cap and against the MCMC setting.

    Arguments:
      mcmc           = the read-back MCMC values.
      adaptive_caps  = allow the 800 reference when the selected cap reaches 400.
      refine_svd_cap = also refine the separate SVD clustering cap.

    Returns:
      tuple of (setting a, setting b) names.
    """
    # Detail pairs isolate cap changes from radial-grid changes while retaining the
    # production anchor.
    cap = effective_nonlimber_cap(mcmc=mcmc, refine_svd_cap=refine_svd_cap)
    unused_reference_cap, caps = joint_cap_plan(
        mcmc=mcmc, adaptive_caps=adaptive_caps, refine_svd_cap=refine_svd_cap,
    )
    first, middle, last = caps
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


def stored_names(mcmc, *, adaptive_caps=False, refine_svd_cap=False):
    """Return the settings kept in the reference store: the two at level 7.

    Arguments:
      mcmc           = the read-back MCMC values.
      adaptive_caps  = allow the 800 reference when the selected cap reaches 400.
      refine_svd_cap = also refine the separate SVD clustering cap.

    Returns:
      (level 7 at the MCMC cap, the reference), two setting names.
    """
    names = setting_names(
        mcmc=mcmc, adaptive_caps=adaptive_caps, refine_svd_cap=refine_svd_cap,
    )
    return (names["level7_mcmc_cap"], names["reference"])


def apply_joint_setting(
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
    # The integration level and projection exits must be applied together for each joint
    # comparison.
    factors = {}
    if hasattr(ci, "init_accuracy_boost_cluster"):
        for name in ("cg", "cc", "cs", "n"):
            key = f"integration_accuracy_{name}"
            factors[key] = getattr(like, key, 1.0)
    if hasattr(ci, "init_accuracy_boost_cmb"):
        for name in ("gk", "ks", "kk"):
            key = f"integration_accuracy_{name}"
            factors[key] = getattr(like, key, 1.0)
    ci.init_accuracy_boost(
        accuracy_boost=like.accuracyboost,
        integration_accuracy=int(setting["level"]),
        integration_accuracy_ss=getattr(like, "integration_accuracy_ss", 1.0),
        integration_accuracy_gs=getattr(like, "integration_accuracy_gs", 1.0),
        integration_accuracy_gg=getattr(like, "integration_accuracy_gg", 1.0),
        **factors,
    )
    ci.init_nonlimber_accuracy_boost(nonlimber_boost=setting["boost"])
    ci.init_nonlimber_tolerance(
        gg_tol=setting["gg_tol"],
        gs_tol=setting["gs_tol"],
    )
    ci.init_lmax_nonlimber(lmax=setting.get("gs_cap", setting["cap"]))
    if "gg_cap" in setting:
        ci.init_lowrank_nonlimber_gg(
            flag=1,
            nrank=int(like.nonlimber_lowrank_rank),
            lmax=setting["gg_cap"],
        )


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
    apply_joint_setting(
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
    # The setter path must reproduce the likelihood vector before it is trusted for the
    # scan.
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
    # The candidate-reference-candidate order detects native tables that keep the
    # reference setting.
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


def check_camb_applied(
    model,  # evaluated Cobaya model with CAMB transfers
    like,  # initialized survey likelihood requesting a k range
    requested,  # selected CAMB accuracy and transfer controls
):
    """Check the CAMB controls and effective transfer range used by Y6.

    CAMB raises transfer kmax when the likelihood or global accuracy needs
    more modes. The effective value must match that resolved request, so a
    changed solver or likelihood range cannot pass with the YAML alone.

    Arguments:
      model     = evaluated model exposing CAMB's transfer parameters.
      like      = likelihood with kmax_boltzmann and accuracyboost.
      requested = checked selected CAMB controls from check_camb_physics.

    Returns:
      Actual CAMB readbacks for the saved joint record.

    Raises:
      ValueError when an actual control differs from its selected value.
    Side effects: none.
    """
    unused_results, transfer = model.theory["camb.transfers"].get_CAMB_transfers()
    params = transfer.Params
    accuracy = params.Accuracy
    transfer_controls = params.Transfer
    effective_kmax = max(
        5 * requested["AccuracyBoost"],
        requested["kmax"],
        like.kmax_boltzmann * like.accuracyboost,
    )
    actual = {
        "AccuracyBoost applied": float(accuracy.AccuracyBoost),
        "lAccuracyBoost applied": float(accuracy.lAccuracyBoost),
        "k_per_logint applied": int(transfer_controls.k_per_logint),
        "effective kmax applied": float(transfer_controls.kmax),
        "halofit_version applied": str(params.NonLinearModel.halofit_version),
    }
    expected = {
        "AccuracyBoost applied": requested["AccuracyBoost"],
        "lAccuracyBoost applied": requested["lAccuracyBoost"],
        "k_per_logint applied": requested["k_per_logint"],
        "effective kmax applied": effective_kmax,
        "halofit_version applied": requested["halofit_version"],
    }
    if not np.isclose(params.N_eff, requested["nnu"], atol=1e-12, rtol=0.0):
        raise ValueError(
            f"CAMB N_eff={params.N_eff} differs from selected {requested['nnu']}"
        )
    if "HMCode_logT_AGN" in requested:
        actual["HMCode_logT_AGN applied"] = float(
            params.NonLinearModel.HMCode_logT_AGN
        )
        actual["num_massive_neutrinos applied"] = int(params.num_nu_massive)
        actual["num_nu_massless applied"] = int(params.num_nu_massless)
        expected["HMCode_logT_AGN applied"] = requested["HMCode_logT_AGN"]
        expected["num_massive_neutrinos applied"] = requested["num_massive_neutrinos"]
        expected["num_nu_massless applied"] = requested["num_nu_massless"]
    for key, value in expected.items():
        if actual[key] != value:
            raise ValueError(
                f"CAMB {key}={actual[key]} differs from selected {value}"
            )
    return actual


def scan_joint_point(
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

    # Evaluate the production setting through Cobaya once at this point.
    production = settings[candidate]
    apply_joint_setting(
        ci=ci,
        like=like,
        setting=production,
    )
    u.evaluate_chi2(model, point)
    cobaya_vector = np.array(read_vector(), dtype="float64")

    # Reuse archived vectors; time only settings computed in this process.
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

    # Reapplying production must reproduce Cobaya's masked vector bit for bit.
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
    # The key uses resolved settings and physics so a changed projection cannot reuse an
    # old vector.
    from cobaya.input import update_info
    from shared_test_units import reference_store

    resolved = update_info(deepcopy(inputs["info"]))
    block = resolved["likelihood"][inputs["likelihood"]]
    block["integration_accuracy"] = setting["level"]
    block["lmax_nonlimber"] = setting.get("gs_cap", setting["cap"])
    if "gg_cap" in setting:
        block["nonlimber_lowrank_lmax"] = setting["gg_cap"]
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
    # Partial reuse is allowed only for rows whose point keys and resolved reference
    # inputs still match.
    from shared_test_units import reference_store

    store = reference_store.open_store(
        tests_dir=u.TESTS_DIR,
        producer=os.path.abspath(script),
        recompute=recompute,
    )
    keys = {}
    stored = {}
    partial = {}
    # Each named setting is looked up independently so partial row reuse remains
    # explicit.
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
                if (not reference_store.same_precision(entry=reused, precision=precision)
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
    groups,  # sample group or "targeted" per point
):
    """Return the record text of the evaluated points.

    Arguments:
      inputs = the return value of load_inputs.
      groups = the group of every evaluated point.

    Returns:
      (broad, sample_label): the sentence naming the broad points and the
      table header of their column.
    """
    focused = groups.count("focused")
    survey_broad = groups.count("broad")
    drawn = groups.count("drawn")
    held = groups.count("held")
    boundary = groups.count("targeted")
    broad = drawn + held
    source = (f"{inputs['archive']} (sha256 {inputs['archive_sha256']})")
    if inputs["archive"] is None:
        source = ("seeded draws from the example prior "
                  "(shared_test_units.common.draw_nmodels_prior_rows)")
    if focused or survey_broad:
        text = (f"{source}, {focused} focused and {survey_broad} broad joint "
                f"points + {boundary} boundary points")
        return text, f"{focused} focused + {survey_broad} broad"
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
            value = float(difference @ precision @ difference)
            _check_joint_score(value=value, label=label, row=index + 1)
            scores[label].append(value)
    sample = []
    boundary = []
    focused = []
    broad = []
    for index in range(n_points):
        if "targeted" == groups[index]:
            boundary.append(index)
        else:
            sample.append(index)
            if "focused" == groups[index]:
                focused.append(index)
            elif "broad" == groups[index]:
                broad.append(index)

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
    focused_statistics = {}
    broad_statistics = {}
    for label, unused_a, unused_b in JOINT_ROWS:
        sample_statistics[label] = statistics(
            values=scores[label],
            rows=sample,
        )
        boundary_statistics[label] = statistics(
            values=scores[label],
            rows=boundary,
        )
        if focused:
            focused_statistics[label] = statistics(
                values=scores[label],
                rows=focused,
            )
        if broad:
            broad_statistics[label] = statistics(
                values=scores[label],
                rows=broad,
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
    sample_kind = "broad N-models"
    if focused:
        sample_kind = "joint sample"
    record = {
        "description": (
            f"Joint refinement of the non-Limber cap and the integration level of "
            f"the {study.project} {study.probe} MCMC setting. Rows 1-{len(sample)} "
            f"are the {sample_kind} points; rows {len(sample) + 1}-{n_points} are "
            "the boundary points described in sources.boundary_points, excluded "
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
    if focused:
        record["joint_quadrature_and_cap"]["focused"] = focused_statistics
        record["joint_quadrature_and_cap"]["broad"] = broad_statistics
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
    if focused:
        lines.append("")
        lines.append("| row | focused: max (row) / median | broad: max (row) / median |")
        lines.append("|---|---|---|")
        for label, unused_a, unused_b in JOINT_ROWS:
            focused_score = focused_statistics[label]
            broad_score = broad_statistics[label]
            lines.append(
                f"| {label} | {focused_score['max']:.3g} "
                f"({focused_score['row']}) / {focused_score['median']:.3g} | "
                f"{broad_score['max']:.3g} ({broad_score['row']}) / "
                f"{broad_score['median']:.3g} |"
            )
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
    if focused and focused_statistics["joint"]["max"] >= 0.2:
        raise AssertionError(
            "the MCMC non-Limber setting exceeds delta chi2 0.2 against "
            "the joint refinement at a focused point; inspect the saved scores"
        )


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
    camb_physics=None,  # checked selected CAMB values, for the Y6 readback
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
      camb_physics = selected CAMB controls checked before model setup.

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
    if study.verify_camb_controls:
        applied = check_camb_applied(
            model=model,
            like=like,
            requested=camb_physics,
        )
        print(f"CAMB accuracy and effective kmax applied: {applied}", flush=True)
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
    if study.inputs_loader is None:
        inputs = load_inputs(u)
    else:
        inputs = study.inputs_loader()
    if study.split_loader is not None:
        native = inputs["info"]["likelihood"][inputs["likelihood"]]
        study = replace(study, split=study.split_loader(native))
    camb_physics = check_camb_physics(
        u=u,
        info=inputs["info"],
        configuration=inputs["configuration"],
        verify_angular=study.verify_camb_controls,
        required_physics=inputs.get("camb_physics"),
    )
    # plain floats, so the record and the store keys hold JSON numbers
    points = []
    for point in inputs["points"]:
        values = {}
        for name, value in point.items():
            values[name] = float(value)
        points.append(values)
    groups = []
    if "groups" in inputs:
        groups = list(inputs["groups"])
        if len(groups) != len(points):
            raise ValueError("joint point groups must match the point count")
        if any(group not in ("focused", "broad", "held", "drawn")
               for group in groups):
            raise ValueError("joint point groups contain an unknown sample kind")
    else:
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
                study=study,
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
        settings = resolve_settings(
            mcmc=recorded,
            adaptive_caps=study.adaptive_caps,
            refine_svd_cap=study.refine_svd_cap,
        )
        names = setting_names(
            mcmc=recorded,
            adaptive_caps=study.adaptive_caps,
            refine_svd_cap=study.refine_svd_cap,
        )
        pairs = detail_pairs(
            mcmc=recorded,
            adaptive_caps=study.adaptive_caps,
            refine_svd_cap=study.refine_svd_cap,
        )
        stored_settings = stored_names(
            mcmc=recorded,
            adaptive_caps=study.adaptive_caps,
            refine_svd_cap=study.refine_svd_cap,
        )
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
                camb_physics=camb_physics,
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
                    if study.verify_camb_controls:
                        camb_physics.update(check_camb_applied(
                            model=model,
                            like=like,
                            requested=camb_physics,
                        ))
                    checks.append(check_leftover_state(
                        ci=ci,
                        like=like,
                        read_vector=read_vector,
                        settings=settings,
                        names=names,
                    ))
                local[index] = scan_joint_point(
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
            except Exception as error:
                if communicator is None:
                    raise
                traceback.print_exc()
                status = f"{type(error).__name__}: {error}"
        if communicator is not None:
            status = communicator.bcast(status, root=0)
    if isinstance(status, str):
        raise RuntimeError(f"the joint refinement failed: {status}")
    return status
