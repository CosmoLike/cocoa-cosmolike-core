"""Shared evaluation and selection steps of the project non-Limber scans.

Each caller passes its harness, setting ladder and project-specific checks
explicitly. The survey scripts own their command lines, input paths and
published records.
"""

import hashlib
import os
import time
from ctypes import CDLL

import numpy as np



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


def build_model(info, *, u):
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


def parse_selection(text, *, SHIPPED_KEYS):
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
            native_threads = CDLL(ci.__file__).omp_get_max_threads()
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
            if 1e-6 < abs(neff - REQUIRED_CAMB_PHYSICS["nnu"]):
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


def build_settings(space, *, SCAN_SETTINGS, REFERENCE_CAP):
    """List the scanned settings, the reference included.

    Arguments:
      space = "real" or "fourier", the space of the scored data vector.
              Fourier-space vectors never take the early exit, so there the only
              tolerance pair is the reference pair.

    Returns:
      (settings, reference_index): a list of dictionaries {"cap", "gs_tol",
      "gg_tol"} in SCAN_SETTINGS order, and the position of the reference.
    """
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


def read_shipped_values_joint(likelihood_name, *, TESTS_DIR, SHIPPED_KEYS, u, project_relative):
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
    space, *, REFERENCE_PAIR, TOLERANCE_PAIRS, LMAX_NONLIMBER_CAPS,
    REFERENCE_CAP,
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
    if "fourier" == space:
        pairs = (REFERENCE_PAIR,)
    else:
        pairs = TOLERANCE_PAIRS
    settings = []
    reference_index = None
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
    return settings, reference_index


def group_statistics_joint(
    deltas,  # (n_points,) delta chi2 of one setting
    selected,  # (n_points,) boolean, the points of the group
    *,
    DELTA_CHI2_LIMIT,
):
    """Return the largest, the median and the count above the limit.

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
    above = int(np.sum(values > DELTA_CHI2_LIMIT))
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
            native_threads = CDLL(ci.__file__).omp_get_max_threads()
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
            if 1e-6 < abs(neff - REQUIRED_CAMB_PHYSICS["nnu"]):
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
