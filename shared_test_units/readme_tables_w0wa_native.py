"""Format w0wa and native-accuracy README tables.

The w0wa tables describe dark-energy accuracy scans and Fisher forecasts.
Native tables report integration settings, run costs and model checks.
Every table reads saved records so its values reflect a completed run.

How to read this file
---------------------
Start with table_w0wa_selected for the chosen sampling setting. Read
read_fom_ladder for the test of forecast stability. For projection
accuracy, follow selected_post to lcdm_post_setting. The scan proposes
a setting, then the cost record checks it with the other controls fixed.
Skip the numeric formatting functions on the first pass.
"""

import ast
import math
import re
import copy
import json

import numpy as np

from .readme_results import (
    dchi2_text,
    markdown_table,
    with_count,
    setting_text as decimal_setting_text,
    EXAMPLE_YAMLS,
    example_settings,
    read_json,
    read_text,
    LIMIT,
)
from .emulator import EMULATOR_BOX_CAPS, EMULATOR_OMEGABH2_BOUND


# The two probes of the w0wa, hybrid-emulator and FoM checks, with the
# names the README rows give them.
PROBES = ("shear", "3x2pt")
PROBE_TITLES = {"shear": "Cosmic shear", "3x2pt": "3×2pt"}


# ------------------------------------------------------------------------------
# Record reading
# ------------------------------------------------------------------------------

def field(
    mapping,  # record fields to search
    key,  # required field name
    where,  # record location for errors
):
    """Return mapping[key], or fail naming the record and the key.

    Arguments:
      mapping = a dict read from a record.
      key     = the key the table needs.
      where   = text naming the record (and the part of it) for the error.

    Returns:
      the value.

    Raises:
      KeyError naming where and key when the key is missing.
    """
    if key not in mapping:
        raise KeyError(f"{where} has no field {key!r} (fields: "
                       f"{', '.join(sorted(str(k) for k in mapping))})")
    return mapping[key]


def _finite_max(values, where):
    """Return the largest finite value in a nonempty record field.

    A NaN can disappear from Python's max comparison when a finite value
    precedes it, so validate every recorded value before formatting a table.

    Arguments:
      values = iterable of recorded numbers.
      where  = record field named in an error.

    Returns:
      the largest number.

    Raises:
      ValueError when the field is empty or contains a nonfinite number.
    """
    numbers = list(values)
    if not numbers or not all(math.isfinite(value) for value in numbers):
        raise ValueError(f"{where} needs nonempty finite values")
    return max(numbers)


# ------------------------------------------------------------------------------
# Cell texts
# ------------------------------------------------------------------------------

def setting_text(value):
    """Return a numerical setting as the README writes it.

    Integer values lose their decimal point (1.0 -> "1", 200000.0 ->
    "200000"); other values keep their shortest form (1.05, 0.0002).

    Arguments:
      value = an int or float.

    Returns:
      the text.
    """
    number = float(value)
    if number == math.floor(number):
        return str(int(number))
    return f"{number:g}"


def integration_text(values):
    """Return an integration setting as "(a, b, c, d)".

    Arguments:
      values = the four values (integration_accuracy, _ss, _gs, _gg).

    Returns:
      the text, for example "(0, 4, 1, 1)".
    """
    texts = []
    for value in values:
        texts.append(setting_text(value))
    return "(" + ", ".join(texts) + ")"


def percent_text(fraction):
    """Return the size of a fractional change as a percentage.

    The number follows the delta chi2 notation (dchi2_text), so 8.7e-5
    becomes "8.7x10-^3%".

    Arguments:
      fraction = a fractional change (0.01 = 1%).

    Returns:
      the text.
    """
    return dchi2_text(100.0 * abs(fraction)) + "%"


def bold(text):
    """Return text in markdown bold."""
    return f"**{text}**"


# ------------------------------------------------------------------------------
# Table 19: native integration accuracy in w0waCDM
# ------------------------------------------------------------------------------

# The sections of cosmolike_postprocessing.json, in the order of the
# record's row index ("post" counts the rows of these lists in turn).
SCAN_SECTIONS = ("candidates", "rungs", "combined", "nonlimber",
                 "nonlimber_combined")


def compact_integration(values):
    """Return an integration setting as the record's labels write it.

    Arguments:
      values = the four integration values.

    Returns:
      the text, for example "(0,4,1,1)".
    """
    return integration_text(values).replace(" ", "")


def three_control_label(three):
    """Match the three-control rung label written by cosmolike_post_settings."""
    return "+".join(f"{key}={value}" for key, value in three.items())


def three_text(three):
    """Return the raised controls of the combined rows as README text.

    Arguments:
      three = the record's "three" field, for example
              {"accuracyboost": 3, "internal_accuracyboost": 2, "lmax": 200000}.

    Returns:
      the text, for example
      "`accuracyboost` 3, `internal_accuracyboost` 2, `lmax` 200000".
    """
    parts = []
    for key, value in three.items():
        parts.append(f"`{key}` {setting_text(value)}")
    return ", ".join(parts)


def scan_rows(
    scan,  # postprocessing scan record
    path,  # record location for errors
):
    """Return every row of the postprocessing scan with its section.

    Arguments:
      scan = the content of cosmolike_postprocessing.json.
      path = its file, for errors.

    Returns:
      a list of (section, row) pairs in the record's row-index order.

    Raises:
      KeyError when a section is missing.
    """
    rows = []
    for section in SCAN_SECTIONS:
        for row in field(scan, section, path):
            rows.append((section, row))
    return rows


def selected_description(
    scan,  # postprocessing scan record
    path,  # record location for errors
):
    """Describe the selected row of one probe's postprocessing scan.

    The record's "post" field indexes the rows of scan_rows; its
    "post_label" must name the same row, which checks the index.

    Arguments:
      scan = the content of cosmolike_postprocessing.json.
      path = its file, for errors.

    Returns:
      a dict: base = the settings without the non-Limber cap (README
      text), cap = the non-Limber cap of the row or None.

    Raises:
      KeyError when a field is missing.
      ValueError when post and post_label name different rows, or the
      row is of a section this table cannot describe.
    """
    rows = scan_rows(scan, path)
    index = field(scan, "post", path)
    label = field(scan, "post_label", path)
    if index < 0 or len(rows) <= index:
        raise ValueError(f"{path}: post = {index} is outside the "
                         f"{len(rows)} rows of the scan")
    section, row = rows[index]
    integration = field(row, "integration", f"{path} row {index}")

    # a grid row has no control: the record labels it by its integration
    if "control" in row:
        row_label = row["control"]
    else:
        row_label = compact_integration(integration)
    if row_label != label:
        raise ValueError(f"{path}: post = {index} is the row {row_label!r}, "
                         f"post_label is {label!r}")

    # The caller prints the cap separately. A cap alone uses the same
    # integration and global settings as its starting row.
    base = "integration " + integration_text(integration)
    cap = None
    if section in ("nonlimber", "nonlimber_combined"):
        cap = field(row, "cap", f"{path} row {index}")
    if section in ("combined", "nonlimber_combined"):
        base = three_text(field(scan, "three", path)) + " and " + base
    elif "rungs" == section:
        control = field(row, "control", f"{path} row {index}")
        three = field(scan, "three", path)
        if control == three_control_label(three):
            base = three_text(three) + " and " + base
        else:
            base = control + " and " + base
    elif section not in ("candidates", "nonlimber"):
        raise ValueError(f"{path}: unexpected section {section!r} for {label!r}")
    return {"base": base, "cap": cap}


def mcmc_grid_row(
    scan,  # postprocessing scan record
    path,  # record location for errors
):
    """Find the scan grid row at the recorded MCMC integration controls.

    Arguments:
      scan = the postprocessing scan record.
      path = its file, for errors.

    Returns:
      (row, integration), with integration in the record's key order.

    Raises:
      KeyError or ValueError naming a missing control or grid row.
    """
    # Match the selected MCMC integration tuple to an actual scan candidate.
    keys = field(scan, "keys", path)
    controls = field(field(scan, "mcmc_controls", path), "likelihood",
                     f"{path} mcmc_controls")
    integration = []
    for key in keys:
        integration.append(field(controls, key, f"{path} mcmc_controls.likelihood"))
    found = None
    for row in field(scan, "candidates", path):
        values = field(row, "integration", f"{path} grid row")
        if compact_integration(values) == compact_integration(integration):
            found = row
    if found is None:
        raise ValueError(f"{path}: no grid row at the MCMC integration "
                         f"{integration_text(integration)}")
    return found, integration


# The early-exit tolerances; a reference that sets both to 0 reads "with
# both early exits off".
EARLY_EXIT_KEYS = ("nonlimber_tolerance_gg", "nonlimber_tolerance_gs")


def raised_controls(
    scan,  # the content of cosmolike_postprocessing.json
    name,  # "reference_controls" or "finer_controls"
    path,  # the record, for errors
):
    """Return the likelihood controls a reference of the scan raises.

    The reference keeps CAMB and every other control at the MCMC setting
    of the w0wa example, so the function compares the record's controls
    of the reference with its mcmc_controls, key by key. Two kinds of keys
    are left out of the result: the integration keys (the record's
    "keys"), which a row writes as one integration setting, and
    kmax_boltzmann, which the reference lowers where it raises
    accuracyboost so that the k range asked of CAMB, kmax_boltzmann x
    accuracyboost, stays the MCMC one; the function checks that product.

    Arguments:
      scan = the content of cosmolike_postprocessing.json.
      name = the controls of the reference: "reference_controls" or
             "finer_controls".
      path = the record, for errors.

    Returns:
      a dict {likelihood key: value} in the record's key order.

    Raises:
      KeyError when a field is missing; ValueError when the reference
      changes CAMB or the k range asked of CAMB.
    """
    # Hold CAMB range fixed while isolating which native controls the reference raises.
    mcmc = field(scan, "mcmc_controls", path)
    reference = field(scan, name, path)
    if field(reference, "camb", f"{path} {name}") != field(mcmc, "camb",
                                                          f"{path} mcmc_controls"):
        raise ValueError(f"{path}: {name} changes CAMB; the table native_w0wa states CAMB "
                         "at the MCMC settings")
    likelihood = field(reference, "likelihood", f"{path} {name}")
    mcmc_likelihood = field(mcmc, "likelihood", f"{path} mcmc_controls")
    k_range = (field(likelihood, "kmax_boltzmann", f"{path} {name}")
               * field(likelihood, "accuracyboost", f"{path} {name}"))
    mcmc_range = (field(mcmc_likelihood, "kmax_boltzmann", f"{path} mcmc_controls")
                  * field(mcmc_likelihood, "accuracyboost", f"{path} mcmc_controls"))
    if not math.isclose(k_range, mcmc_range, rel_tol=1e-12):
        raise ValueError(f"{path}: {name} asks CAMB for k up to {k_range:g}, "
                         f"the MCMC setting for {mcmc_range:g}; the table "
                         "needs the same k range")
    skipped = list(field(scan, "keys", path))
    skipped.append("kmax_boltzmann")
    raised = {}
    for key, value in likelihood.items():
        if key in skipped:
            continue
        if key not in mcmc_likelihood or mcmc_likelihood[key] != value:
            raised[key] = value
    return raised


def controls_text(controls):
    """Return raised controls as README text.

    Arguments:
      controls = {likelihood key: value}, for example
                 {"lmax_nonlimber": 800, "nonlimber_tolerance_gg": 0.0,
                 "nonlimber_tolerance_gs": 0.0}.

    Returns:
      the text, for example "`lmax_nonlimber` 800 with both early exits
      off"; each other key is written "`key` value".
    """
    exits_off = True
    for key in EARLY_EXIT_KEYS:
        if key not in controls or 0 != controls[key]:
            exits_off = False
    parts = []
    for key, value in controls.items():
        if exits_off and key in EARLY_EXIT_KEYS:
            continue
        parts.append(f"`{key}` {setting_text(value)}")
    text = ", ".join(parts)
    if exits_off:
        text += " with both early exits off"
    return text


def reference_label(
    scans,  # {probe: content of cosmolike_postprocessing.json}
    paths,  # {probe: its file}, for errors
    name,  # "reference_controls" or "finer_controls"
    integration_name,  # "reference_integration" or "finer_integration"
    title,  # the start of the label
):
    """Describe one reference of the scan of both probes as a row label.

    Arguments:
      scans            = {probe: content of cosmolike_postprocessing.json}.
      paths            = {probe: its file}, for errors.
      name             = the controls: "reference_controls" or "finer_controls".
      integration_name = the record's integration setting of that reference:
                         "reference_integration" or "finer_integration".
      title            = the start of the label, e.g. "Reference".

    Returns:
      the label, for example "Reference: integration (7, 2, 2, 2),
      `accuracyboost` 3, ...; for 3x2pt also `lmax_nonlimber` 800 with
      both early exits off".

    Raises:
      KeyError or ValueError naming the record when a field is missing or
      the integration setting disagrees with the controls.
    """
    integrations = {}
    raised = {}
    for probe in PROBES:
        scan = scans[probe]
        path = paths[probe]
        integration = field(scan, integration_name, path)
        controls = field(field(scan, name, path), "likelihood", f"{path} {name}")
        recorded = []
        for key in field(scan, "keys", path):
            recorded.append(field(controls, key, f"{path} {name}"))
        if compact_integration(recorded) != compact_integration(integration):
            raise ValueError(f"{path}: {integration_name} = {integration}, but "
                             f"{name} holds {recorded}")
        integrations[probe] = integration_text(integration)
        raised[probe] = raised_controls(scan=scan, name=name, path=path)

    # the keys both probes raise to the same value, then the 3x2pt extras
    shared = {}
    extra = {}
    for key, value in raised["3x2pt"].items():
        if key in raised["shear"] and raised["shear"][key] == value:
            shared[key] = value
        else:
            extra[key] = value
    shear_only = False
    for key in raised["shear"]:
        if key not in shared:
            shear_only = True
    if shear_only or integrations["shear"] != integrations["3x2pt"]:
        return (f"{title}: cosmic shear integration {integrations['shear']}, "
                f"{controls_text(raised['shear'])}; 3×2pt integration "
                f"{integrations['3x2pt']}, {controls_text(raised['3x2pt'])}")
    label = f"{title}: integration {integrations['shear']}"
    if shared:
        label += f", {controls_text(shared)}"
    if extra:
        label += f"; for 3×2pt also {controls_text(extra)}"
    return label


def finer_label(
    scans,  # {probe: content of cosmolike_postprocessing.json}
    paths,  # {probe: its file}, for errors
):
    """Describe the finer reference: its integration, the rest as the reference.

    Arguments:
      scans = {probe: content of cosmolike_postprocessing.json}.
      paths = {probe: its file}, for errors.

    Returns:
      the label, for example "Finer reference: integration (7, 4, 4, 4),
      the other settings of the reference".

    Raises:
      ValueError when the finer reference differs from the reference in a
      control other than the integration keys, or between the probes.
    """
    # Finer and reference differ only in integration, so one shared label is valid.
    texts = set()
    for probe in PROBES:
        scan = scans[probe]
        path = paths[probe]
        finer = raised_controls(scan=scan, name="finer_controls", path=path)
        reference = raised_controls(scan=scan, name="reference_controls", path=path)
        if finer != reference:
            raise ValueError(f"{path}: the finer reference raises {finer}, the "
                             f"reference {reference}; only the integration "
                             "keys may differ")
        texts.add(integration_text(field(scan, "finer_integration", path)))
    if 1 != len(texts):
        raise ValueError(f"the probes have different finer references: {sorted(texts)}")
    return (f"Finer reference: integration {texts.pop()}, the other settings "
            "of the reference")


def table_native_w0wa(
    records,  # lookup of the files in this run
    *,
    reference_rows=False,  # True adds the reference and finer-reference rows
):
    """Table 19: the native integration check in w0waCDM (broad points).

    Records (written by the run into RUN/tests):
      data_vector/w0wa_accuracy/shear/cosmolike_postprocessing.json
      data_vector/w0wa_accuracy/3x2pt/cosmolike_postprocessing.json
    (the JSON twins of the cosmolike_postprocessing.txt records the README
    links; same rows, same numbers).

    Rows, each with the largest Delta chi2 over the broad points and, in
    parentheses, the points at or above the record's threshold:
      1. the grid row at the MCMC integration setting (the integration
         keys of the record's mcmc_controls);
      2. the grid row with the smallest largest Delta chi2 (ties: the
         smaller median, then the earlier row);
      3. the rung that raises the three controls of the record's "three"
         field together, at its integration setting;
      4. the selected row (the record's "post" and "post_label");
    with reference_rows, two more rows:
      5. the reference, its settings from the record's reference_controls
         (reference_label); the cells are empty, the distance is not
         defined;
      6. the finer reference (finer_label), with the largest distance of
         the reference from it, the record's reference_stability.
    Columns: cosmic shear and 3x2pt, both with NLA.

    Arguments:
      records        = function(relative) -> absolute path of an existing
                       file; relative is looked up under RUN/tests first,
                       then under RUN.
      reference_rows = True adds rows 5 and 6 (default: False).

    Returns:
      the markdown table text (header, separator, rows), no caption.

    Raises:
      FileNotFoundError, KeyError or ValueError naming the record and the
      field that is missing or inconsistent.
    """
    # Step 1: read both scans
    scans = {}
    paths = {}
    for probe in PROBES:
        relative = f"data_vector/w0wa_accuracy/{probe}/cosmolike_postprocessing.json"
        scans[probe], paths[probe] = read_json(records, relative)

    # Step 2: the MCMC grid row of each probe
    mcmc_rows = {}
    mcmc_labels = {}
    for probe in PROBES:
        scan = scans[probe]
        path = paths[probe]
        mcmc_rows[probe], mcmc = mcmc_grid_row(scan, path)
        mcmc_labels[probe] = integration_text(mcmc)

    # Step 3: the grid row with the smallest largest delta chi2
    best_rows = {}
    for probe in PROBES:
        best = None
        for row in field(scans[probe], "candidates", paths[probe]):
            # strict comparisons keep the earlier row on a full tie
            if best is None:
                best = row
            elif row["max_delta_chi2"] < best["max_delta_chi2"]:
                best = row
            elif (row["max_delta_chi2"] == best["max_delta_chi2"]
                  and row["median_delta_chi2"] < best["median_delta_chi2"]):
                best = row
        best_rows[probe] = best

    # Step 4: the rung that raises the three controls together; its
    # control text joins them as key=value with "+" (test_w0wa_accuracy.py)
    three_rows = {}
    for probe in PROBES:
        three = field(scans[probe], "three", paths[probe])
        if three != scans["shear"]["three"]:
            raise ValueError(f"the probes raise different controls: "
                             f"{paths['shear']} three = {scans['shear']['three']}, "
                             f"{paths[probe]} three = {three}")
        control = three_control_label(three)
        three_rows[probe] = None
        for row in field(scans[probe], "rungs", paths[probe]):
            if control == row.get("control"):
                three_rows[probe] = row
        if three_rows[probe] is None:
            raise ValueError(f"{paths[probe]}: no rung with the control "
                             f"{control!r}")

    # Step 5: the selected row of each probe
    selected = {}
    selected_rows = {}
    for probe in PROBES:
        selected[probe] = selected_description(scans[probe], paths[probe])
        index = scans[probe]["post"]
        selected_rows[probe] = scan_rows(scans[probe], paths[probe])[index][1]

    # Step 6: the row labels, built from the records
    if mcmc_labels["shear"] == mcmc_labels["3x2pt"]:
        mcmc_label = f"MCMC settings, integration {mcmc_labels['shear']}"
    else:
        mcmc_label = (f"MCMC settings, integration (shear {mcmc_labels['shear']}; "
                      f"3×2pt {mcmc_labels['3x2pt']})")

    best_shear = integration_text(best_rows["shear"]["integration"])
    best_3x2pt = integration_text(best_rows["3x2pt"]["integration"])
    if best_shear == best_3x2pt:
        best_label = ("Integration only, the grid row with the smallest "
                      f"largest Δχ² ({best_shear})")
    else:
        best_label = ("Integration only, the grid row with the smallest "
                      f"largest Δχ² (shear {best_shear}; 3×2pt {best_3x2pt})")

    three_label = three_text(scans["shear"]["three"])
    rung_shear = integration_text(three_rows["shear"]["integration"])
    rung_3x2pt = integration_text(three_rows["3x2pt"]["integration"])
    if rung_shear == rung_3x2pt:
        rung_label = f"{three_label}, at integration {rung_shear}"
    else:
        rung_label = (f"{three_label}, at integration (shear {rung_shear}; "
                      f"3×2pt {rung_3x2pt})")

    shear_pick = selected["shear"]
    combo_pick = selected["3x2pt"]
    if shear_pick["cap"] is not None:
        raise ValueError(f"{paths['shear']}: the cosmic-shear selection has a "
                         f"non-Limber cap")
    if shear_pick["base"] == combo_pick["base"] and combo_pick["cap"] is None:
        selected_label = f"Selected: {shear_pick['base']}"
    elif shear_pick["base"] == combo_pick["base"]:
        selected_label = (f"Selected: {shear_pick['base']}; for 3×2pt also "
                          f"`lmax_nonlimber` at {setting_text(combo_pick['cap'])} "
                          f"with both early exits off")
    else:
        cap_text = ""
        if combo_pick["cap"] is not None:
            cap_text = (f", `lmax_nonlimber` at {setting_text(combo_pick['cap'])} "
                        f"with both early exits off")
        selected_label = (f"Selected: cosmic shear {shear_pick['base']}; "
                          f"3×2pt {combo_pick['base']}{cap_text}")

    # Step 7: the cells, largest delta chi2 (points at or above the limit)
    labelled = [(mcmc_label, mcmc_rows), (best_label, best_rows),
                (rung_label, three_rows), (selected_label, selected_rows)]
    rows = []
    for label, by_probe in labelled:
        cells = [label]
        for probe in PROBES:
            row = by_probe[probe]
            where = f"{paths[probe]} row {row.get('control', row['integration'])}"
            cells.append(with_count(field(row, "max_delta_chi2", where),
                                    field(row, "failures", where)))
        rows.append(cells)

    # Step 8: the two references, when the project shows them
    if reference_rows:
        rows.append([reference_label(scans=scans, paths=paths,
                                     name="reference_controls",
                                     integration_name="reference_integration",
                                     title="Reference"), "", ""])
        cells = [finer_label(scans=scans, paths=paths)]
        for probe in PROBES:
            path = paths[probe]
            stability = field(scans[probe], "reference_stability", path)
            threshold = field(scans[probe], "threshold", path)
            failures = 0
            for distance in stability:
                if threshold <= distance:
                    failures += 1
            largest = _finite_max(stability, f"{path} reference_stability")
            cells.append(with_count(largest, failures))
        rows.append(cells)

    header = ["Settings (CAMB at the MCMC settings)", "Cosmic shear, NLA",
              "3×2pt, NLA"]
    return markdown_table(header=header, align=["left", "right", "right"],
                          rows=rows)


# ------------------------------------------------------------------------------
# Tables 20 and 21: the limited N-random-models check in w0waCDM
# ------------------------------------------------------------------------------

# The candidates of the w0wa ladder (test_w0wa_accuracy.py candidates()),
# in order, then the reference; each with its Table 20 column title. The
# reference is the record's finer_setting.
LADDER = (("base", "ΛCDM setting"),
          ("zero_early_exit", "Non-Limber early exits off"),
          ("cap400", "Non-Limber $`\\ell_{\\max}`$"),
          ("camb2", "CAMB accuracy"),
          ("mcmc_high", "Raised sampler setting"),
          ("high", "All raised"),
          ("finer", "Reference"))

# The rows of Table 20: a section title, or (label, block, key, probes),
# block = "likelihood" or "camb" of a candidate setting, probes = the
# probes whose values the row shows.
SCAN_SETTING_ROWS = (
    "**Integration**",
    ("`integration_accuracy`", "likelihood", "integration_accuracy", PROBES),
    ("`integration_accuracy_ss`", "likelihood", "integration_accuracy_ss", PROBES),
    "**CAMB, k range, `lmax` and boosts**",
    ("`accuracyboost`", "likelihood", "accuracyboost", PROBES),
    ("`internal_accuracyboost`", "likelihood", "internal_accuracyboost", PROBES),
    ("`kmax_boltzmann`", "likelihood", "kmax_boltzmann", PROBES),
    ("`lmax`", "likelihood", "lmax", PROBES),
    ("CAMB `AccuracyBoost`", "camb", "AccuracyBoost", PROBES),
    ("CAMB `lAccuracyBoost`", "camb", "lAccuracyBoost", PROBES),
    ("CAMB `k_per_logint`", "camb", "k_per_logint", PROBES),
    ("CAMB `kmax`", "camb", "kmax", PROBES),
    "**3×2pt only**",
    ("`integration_accuracy_gs`", "likelihood", "integration_accuracy_gs", ("3x2pt",)),
    ("`integration_accuracy_gg`", "likelihood", "integration_accuracy_gg", ("3x2pt",)),
    ("`lmax_nonlimber`", "likelihood", "lmax_nonlimber", ("3x2pt",)),
    ("`nonlimber_tolerance_gg`", "likelihood", "nonlimber_tolerance_gg", ("3x2pt",)),
    ("`nonlimber_tolerance_gs`", "likelihood", "nonlimber_tolerance_gs", ("3x2pt",)),
)


def ladder_settings(
    result,  # Fisher ladder result
    path,  # record location for errors
):
    """Return the setting of every Table 20 column for one probe.

    The cosmic-shear ladder has no zero_early_exit or cap400 candidate:
    those two only change 3x2pt keys (test_w0wa_accuracy.py
    candidates()), so its setting at those columns is the candidate
    before them. This is the only value the table derives.

    Arguments:
      result = the content of one probe's results.json.
      path   = its file, for errors.

    Returns:
      a dict: column name -> {"likelihood": dict, "camb": dict}.

    Raises:
      KeyError when the record has no base or finer setting.
    """
    # Absent shear-only rungs inherit the previous setting, preserving table alignment.
    candidates = field(result, "candidate_settings", path)
    settings = {}
    previous = None
    for name, _ in LADDER:
        if "finer" == name:
            settings[name] = field(result, "finer_setting", path)
        elif name in candidates:
            settings[name] = candidates[name]
        elif name == "mcmc_high":
            continue
        elif previous is None:
            raise KeyError(f"{path} candidate_settings has no {name!r} and no "
                           f"candidate before it")
        else:
            settings[name] = settings[previous]
        previous = name
    return settings


def table_w0wa_scan_settings(records):
    """Table 20: the settings of the w0wa scan, one column per candidate.

    Records (written by the run into RUN/tests):
      data_vector/w0wa_accuracy/shear/results.json
      data_vector/w0wa_accuracy/3x2pt/results.json
    Each holds candidate_settings (the ladder base, zero_early_exit and
    cap400 for 3x2pt only, camb2, high) and finer_setting (the
    reference), each with a likelihood and a camb block.

    Rows: the keys of SCAN_SETTING_ROWS under three section titles.
    Columns: the LambdaCDM setting, the four candidates and the reference. A
    row of both probes shows one value when the probes agree and
    "shear / 3x2pt" when they differ (lmax).

    Arguments:
      records = function(relative) -> absolute path of an existing file;
                relative is looked up under RUN/tests first, then under RUN.

    Returns:
      the markdown table text (header, separator, rows), no caption.

    Raises:
      FileNotFoundError or KeyError naming the record and the missing
      candidate or key.
    """
    # Step 1: the setting of every column, per probe
    settings = {}
    paths = {}
    for probe in PROBES:
        relative = f"data_vector/w0wa_accuracy/{probe}/results.json"
        result, paths[probe] = read_json(records, relative)
        settings[probe] = ladder_settings(result, paths[probe])

    # Step 2: one row per key, one cell per column
    columns = [(name, title) for name, title in LADDER
               if any(name in settings[probe] for probe in PROBES)]
    width = 1 + len(columns)
    rows = []
    for entry in SCAN_SETTING_ROWS:
        if isinstance(entry, str):
            rows.append([entry] + [""] * (width - 1))
            continue
        label, block, key, probes = entry
        cells = [label]
        for name, _ in columns:
            texts = []
            for probe in probes:
                if name not in settings[probe]:
                    texts.append("–")
                    continue
                setting = field(settings[probe][name], block,
                                f"{paths[probe]} {name}")
                value = field(setting, key, f"{paths[probe]} {name}.{block}")
                texts.append(setting_text(value))
            # one value when every probe agrees, else shear / 3x2pt
            if 1 == len(set(texts)):
                cells.append(texts[0])
            else:
                cells.append(" / ".join(texts))
        rows.append(cells)

    header = ["Key"]
    for _, title in columns:
        header.append(title)
    align = ["left"] * width
    table = markdown_table(header=header, align=align, rows=rows)
    # markdown_table aligns left or right; the README centers the values
    # of this table, so the separator line is rewritten
    lines = table.split("\n")
    lines[1] = "| --- |" + " :---: |" * len(columns)
    return "\n".join(lines)


def table_w0wa_selected(
    records,  # lookup of this run's results
    *,
    candidate_table,  # scan table number in the project README
    candidate_labels=LADDER,  # display names, or None for the recorded keys
):
    """Write selected w0wa MCMC settings at focused and broad points.

    Records (written by the run into RUN/tests):
      data_vector/w0wa_accuracy/shear/results.json
      data_vector/w0wa_accuracy/3x2pt/results.json
    Fields read: selected and base (candidate names), focused_delta_chi2
    (per candidate, one value per focused point), broad["selected"]
    (delta_chi2 per broad point and failures, the points at or above the
    threshold) and threshold.

    Rows: cosmic shear, 3x2pt. Columns: the selected candidate, the
    largest Delta chi2 at the focused points, and the largest at the broad
    points with the points at or above the threshold. The point counts and
    the threshold of the header come from the records.

    Arguments:
      records = function(relative) -> absolute path of an existing file;
                relative is looked up under RUN/tests first, then under RUN.
      candidate_table = number of the README table that lists the scan settings.
      candidate_labels = (record name, README title) pairs; None prints the
                         record name as a code label.

    Returns:
      the markdown table text (header, separator, rows), no caption.

    Raises:
      FileNotFoundError, KeyError or ValueError naming the record and the
      field that is missing or inconsistent.
    """
    titles = None
    if candidate_labels is not None:
        titles = {}
        for name, title in candidate_labels:
            titles[name] = title

    rows = []
    focused_counts = set()
    broad_counts = set()
    thresholds = set()
    for probe in PROBES:
        relative = f"data_vector/w0wa_accuracy/{probe}/results.json"
        result, path = read_json(records, relative)

        # Step 1: the selected candidate and its README name
        name = field(result, "selected", path)
        if name == "base":
            setting = "the ΛCDM numerical setting"
        elif titles is None:
            setting = f"`{name}` of Table {candidate_table}"
        elif name in titles:
            setting = f"the candidate \"{titles[name]}\" of Table {candidate_table}"
        else:
            raise ValueError(f"{path}: selected = {name!r} is not a candidate "
                             f"of Table {candidate_table}")

        # Step 2: the focused points at the selected candidate
        focused = field(field(result, "focused_delta_chi2", path), name,
                        f"{path} focused_delta_chi2")
        focused_counts.add(len(focused))

        # Step 3: the broad points at the selected candidate; the recorded
        # count must agree with the scores, else the record is inconsistent
        broad = field(field(result, "broad", path), "selected", f"{path} broad")
        scores = field(broad, "delta_chi2", f"{path} broad.selected")
        failures = field(broad, "failures", f"{path} broad.selected")
        threshold = field(result, "threshold", path)
        counted = 0
        for score in scores:
            if threshold <= score:
                counted += 1
        if counted != failures:
            raise ValueError(f"{path}: broad.selected.failures = {failures}, "
                             f"but {counted} scores are at or above {threshold}")
        broad_counts.add(len(scores))
        thresholds.add(threshold)

        rows.append([PROBE_TITLES[probe], setting,
                     dchi2_text(_finite_max(focused, f"{path} focused_delta_chi2.{name}")),
                     with_count(_finite_max(scores, f"{path} broad.selected.delta_chi2"),
                                failures)])

    # one header for both probes: the point counts and limits must agree
    if 1 != len(focused_counts) or 1 != len(broad_counts) or 1 != len(thresholds):
        raise ValueError(f"the probes differ in point counts or limits: focused "
                         f"{sorted(focused_counts)}, broad {sorted(broad_counts)}, "
                         f"threshold {sorted(thresholds)}")
    focused_count = focused_counts.pop()
    broad_count = broad_counts.pop()
    limit = setting_text(thresholds.pop())
    header = ["Likelihood", "Selected setting",
              f"{focused_count} focused: largest $`\\Delta\\chi^2`$",
              f"{broad_count} broad: largest $`\\Delta\\chi^2`$ (points ≥ {limit})"]
    return markdown_table(header=header,
                          align=["left", "left", "right", "right"], rows=rows)


def shared_probe_text(texts):
    """Write one shared cell, or the probe values in shear-first order.

    Arguments:
      texts = list of cell texts for the probes that hold a setting.

    Returns:
      one text when values agree, otherwise values joined by " / ".
    """
    if 1 == len(set(texts)):
        return texts[0]
    return " / ".join(texts)


def candidate_integration_text(likelihood):
    """Write an integration setting as a level and its local multipliers.

    Arguments:
      likelihood = likelihood block of a candidate setting.

    Returns:
      text such as "10 (x2)" or "10 (1, 2, 2)".
    """
    level = setting_text(field(likelihood, "integration_accuracy",
                               "the candidate setting"))
    factors = []
    for key in ("integration_accuracy_ss", "integration_accuracy_gs",
                "integration_accuracy_gg"):
        factors.append(setting_text(field(likelihood, key, "the candidate setting")))
    if 1 == len(set(factors)):
        return f"{level} (×{factors[0]})"
    return f"{level} ({', '.join(factors)})"


def table_w0wa_controls(records):
    """Write the candidate controls of a w0wa scan in compact rows.

    Arguments:
      records = function(relative) -> absolute path of an existing record.

    Returns:
      markdown table text, without a caption.

    Raises:
      KeyError naming a missing candidate or control.
    """
    # Name probe-specific candidates so a 3x2pt control is not attributed to shear.
    ladders = {}
    for probe in PROBES:
        result, path = read_json(records,
                                 f"data_vector/w0wa_accuracy/{probe}/results.json")
        ladder = dict(field(result, "candidate_settings", path))
        ladder["finer"] = field(result, "finer_setting", path)
        ladders[probe] = ladder
    rows = []
    for name in ladders["3x2pt"]:
        probes = []
        for probe in PROBES:
            if name in ladders[probe]:
                probes.append(probe)
        label = f"`{name}`"
        if ["3x2pt"] == probes:
            label += " (3×2pt only)"
        cells = [label]
        integration = []
        for probe in probes:
            integration.append(candidate_integration_text(
                ladders[probe][name]["likelihood"]))
        cells.append(shared_probe_text(integration))
        for key in ("accuracyboost", "internal_accuracyboost", "kmax_boltzmann", "lmax"):
            texts = []
            for probe in probes:
                value = field(ladders[probe][name]["likelihood"], key, name)
                if "lmax" == key:
                    texts.append(f"{int(value):,}")
                else:
                    texts.append(setting_text(value))
            cells.append(shared_probe_text(texts))
        camb = []
        for probe in probes:
            block = ladders[probe][name]["camb"]
            values = []
            for key in ("AccuracyBoost", "lAccuracyBoost", "k_per_logint", "kmax"):
                values.append(setting_text(field(block, key, name)))
            camb.append("<br>".join(values))
        cells.append(shared_probe_text(camb))
        combo = ladders["3x2pt"][name]["likelihood"]
        cells.append(setting_text(combo["lmax_nonlimber"]))
        gg = combo["nonlimber_tolerance_gg"]
        gs = combo["nonlimber_tolerance_gs"]
        if 0 == gg and 0 == gs:
            cells.append("off")
        else:
            cells.append(f"{decimal_setting_text(gg)}/{decimal_setting_text(gs)}")
        rows.append(cells)
    header = ["Setting", "Integration level (local ×)", "`accuracy`<br>`boost`",
              "`internal_`<br>`accuracyboost`", "`kmax_`<br>`boltzmann`", "`lmax`",
              "CAMB<br>`AccuracyBoost`<br>`lAccuracyBoost`<br>`k_per_logint`<br>`kmax`",
              "Non-Limber cap",
              "Early exits gg/gs"]
    return markdown_table(header=header, align=["left"] + ["right"] * 8,
                          rows=rows)


def table_cosmolike_postprocessing(records):
    """Write the MCMC, selected, and reference scores of a broad w0wa scan.

    Arguments:
      records = function(relative) -> absolute path of an existing record.

    Returns:
      markdown table text, without a caption.

    Raises:
      KeyError or ValueError naming a missing or inconsistent field.
    """
    # Compare broad scores at the MCMC, selected post and reference controls.
    rows = []
    for probe in PROBES:
        scan, path = read_json(
            records, f"data_vector/w0wa_accuracy/{probe}/cosmolike_postprocessing.json")
        mcmc_row, unused_integration = mcmc_grid_row(scan, path)
        selected = selected_description(scan, path)
        index = field(scan, "post", path)
        selected_row = scan_rows(scan, path)[index][1]
        description = selected["base"]
        if selected["cap"] is not None:
            description += (f", `lmax_nonlimber` at "
                            f"{setting_text(selected['cap'])} with both early "
                            "exits off")
        stability = field(scan, "reference_stability", path)
        scores = []
        for row in (mcmc_row, selected_row):
            where = f"{path} row {row.get('control', row['integration'])}"
            scores.append(with_count(field(row, "max_delta_chi2", where),
                                     field(row, "failures", where)))
        rows.append([PROBE_TITLES[probe], scores[0], description, scores[1],
                     dchi2_text(_finite_max(stability, f"{path} reference_stability"))])
    header = ["Likelihood", "MCMC setting:<br>largest $`\\Delta\\chi^2`$",
              "Selected setting", "Selected setting:<br>largest $`\\Delta\\chi^2`$",
              "Reference vs finer:<br>largest $`\\Delta\\chi^2`$"]
    return markdown_table(header=header,
                          align=["left", "right", "left", "right", "right"],
                          rows=rows)


# ------------------------------------------------------------------------------
# Table 23: the EMUL2 support bounds of the hybrid-emulator test
# ------------------------------------------------------------------------------

# README math of each parameter an EMUL2 support prior bounds.
CAP_PARAMETERS = {
    "ns": "n_s",
    "w": "w_0",
    "w0pwa": "w_0 + w_a",
}
# README math of each side of a bound.
CAP_SIDES = {
    "upper": "\\le",
    "lower": "\\ge",
}


def table_emul2_caps(records):
    """Table 23: the EMUL2 support priors the hybrid-emulator test adds to its box.

    The values come from shared_test_units/emulator.py, which lists the
    emulator_* priors the test accepts and refuses any other expression
    under their names: the joint baryon-density cap
    (EMULATOR_OMEGABH2_CAP, bound EMULATOR_OMEGABH2_BOUND), then the
    one-parameter caps of EMULATOR_BOX_CAPS, whose bounds the test adds to
    the box of allowed values. No run record holds them, so the function
    reads none.

    Rows: the baryon-density cap, then one per prior of EMULATOR_BOX_CAPS
    in its order. Columns: the prior name and its bound in README math.

    Arguments:
      records = function(relative) -> absolute path; not read.

    Returns:
      the markdown table text (header, separator, rows), no caption.

    Raises:
      ValueError when a prior bounds a parameter or a side this table
      cannot name.
    """
    # Omega_b h^2 = omegab (H0/100)^2, the expression of the cap
    bound = setting_text(EMULATOR_OMEGABH2_BOUND)
    rows = [["`emulator_omegabh2_cap`", f"$`\\Omega_b h^2 < {bound}`$"]]
    for name, cap in EMULATOR_BOX_CAPS.items():
        # each entry is (expression, parameter, box side, bound)
        parameter = cap[1]
        side = cap[2]
        bound = cap[3]
        if parameter not in CAP_PARAMETERS or side not in CAP_SIDES:
            raise ValueError(f"EMULATOR_BOX_CAPS[{name!r}] bounds {parameter!r} on "
                             f"the {side!r} side; add its README math to "
                             "CAP_PARAMETERS and CAP_SIDES")
        math_text = (f"{CAP_PARAMETERS[parameter]} {CAP_SIDES[side]} "
                     f"{setting_text(bound)}")
        rows.append([f"`{name}`", f"$`{math_text}`$"])
    return markdown_table(header=["Prior", "Bound"], align=["left", "left"],
                          rows=rows)


# ------------------------------------------------------------------------------
# Table 24: EMUL2 against CAMB
# ------------------------------------------------------------------------------

# The limits of the two count columns: definitions of the table, matched
# against the "delta_chi2 < L: n/N" lines of summary.txt.
EMUL2_LIMITS = ("0.2", "1.0")


def emul2_summary(
    records,  # relative-path record finder
    relative,  # summary path within the run
):
    """Read the median, maximum and limit counts of one E5 summary.txt.

    The record is written by the hybrid-emulator test (test_emul2.py,
    compare_emulator_camb.py), with lines such as

      median=0.190964874; maximum=7.52591055
      delta_chi2 < 0.2: 13/25

    Arguments:
      records  = function(relative) -> absolute path.
      relative = the summary.txt path, relative to RUN/tests (or RUN).

    Returns:
      a dict: median, maximum (floats) and count[limit] (int) for every
      limit of EMUL2_LIMITS.

    Raises:
      FileNotFoundError from records; ValueError naming the file and the
      line that is missing.
    """
    # Require both distances and limit counts from the same E5 summary.
    lines, path = read_text(records, relative)
    summary = {"count": {}}
    pattern = re.compile(r"^median=(\S+); maximum=(\S+)$")
    for line in lines:
        found = pattern.match(line.strip())
        if found:
            summary["median"] = float(found.group(1))
            summary["maximum"] = float(found.group(2))
    if "median" not in summary:
        raise ValueError(f"{path} has no line 'median=...; maximum=...'")
    for limit in EMUL2_LIMITS:
        pattern = re.compile(r"^delta_chi2 < " + re.escape(limit) + r": (\d+)/(\d+)$")
        for line in lines:
            found = pattern.match(line.strip())
            if found:
                summary["count"][limit] = int(found.group(1))
        if limit not in summary["count"]:
            raise ValueError(f"{path} has no line 'delta_chi2 < {limit}: n/N'")
    return summary


def table_emul2_distances(records):
    """Table 24: distance between the EMUL2 and CAMB predictions.

    Records (the run's own folders, RUN/e5_<probe>; RUN/tests holds only
    the copies published before the run, which publish_run.sh replaces
    with these):
      e5_shear/summary.txt        cosmic shear, broad draws
      e5_shear/local/summary.txt  cosmic shear, focused draws
      e5_3x2pt/summary.txt        3x2pt, broad draws
      e5_3x2pt/local/summary.txt  3x2pt, focused draws

    Rows: shear broad, shear focused, 3x2pt broad, 3x2pt focused.
    Columns: median and maximum Delta chi2 of the scored draws, and the
    draws below 0.2 and below 1.

    Arguments:
      records = function(relative) -> absolute path of an existing file;
                relative is looked up under RUN/tests first, then under RUN.

    Returns:
      the markdown table text (header, separator, rows), no caption.

    Raises:
      FileNotFoundError or ValueError naming the summary and the missing
      line.
    """
    # Keep broad and focused EMUL2 comparisons in separate rows.
    titles = {"shear": "Shear", "3x2pt": "3×2pt"}
    draws = (("broad", "summary.txt"), ("focused", "local/summary.txt"))
    rows = []
    for probe in PROBES:
        for kind, name in draws:
            summary = emul2_summary(records, f"e5_{probe}/{name}")
            cells = [f"{titles[probe]}, {kind}",
                     dchi2_text(summary["median"], maximum=False),
                     dchi2_text(summary["maximum"])]
            for limit in EMUL2_LIMITS:
                cells.append(str(summary["count"][limit]))
            rows.append(cells)
    header = ["Probe and draws", "Median Δχ²", "Maximum Δχ²",
              "Draws with Δχ² < 0.2", "Draws with Δχ² < 1"]
    return markdown_table(header=header,
                          align=["left", "right", "right", "right", "right"],
                          rows=rows)


# ------------------------------------------------------------------------------
# Table 26: the FoM ladder
# ------------------------------------------------------------------------------

# The columns of fom_accuracy.tsv that Table 26 reads.
FOM_COLUMNS = ("target", "setting", "stage", "likelihood_accuracyboost",
               "integration_accuracy", "CAMB_AccuracyBoost", "k_per_logint",
               "estimated_fractional_change_from_previous")


def read_fom_ladder(
    records,  # lookup of the ladder
    relative,  # TSV record path
    *,
    read_radial=False,  # the radial grid is a separate control in some scans
):
    """Read one probe's FoM ladder record.

    Arguments:
      records  = function(relative) -> absolute path.
      relative = the fom_accuracy.tsv path, relative to RUN/tests (or RUN).
      read_radial = require and validate the selected radial boost.

    Returns:
      a dict: selected = the setting name of the "# selected Fisher
      setting" line; settings = the setting names in record order;
      columns[setting] = the setting columns of its first row;
      largest[setting] = the largest absolute fractional FoM change from
      the previous setting over the targets; path = the file.

    Raises:
      FileNotFoundError from records; ValueError naming the file when the
      selected line, the header or a column is missing, or when one
      setting has different columns in two targets.
    """
    lines, path = read_text(records, relative)

    # Step 1: the selected setting, "# selected Fisher setting: NAME (STAGE); ..."
    selected = None
    for line in lines:
        found = re.match(r"^# selected Fisher setting: (\S+) \((\w+)\)", line)
        if found:
            selected = found.group(1)
    if selected is None:
        raise ValueError(f"{path} has no '# selected Fisher setting' line")

    # Step 2: the header, the first line that is not a comment
    body = []
    for line in lines:
        if line.strip() and not line.startswith("#"):
            body.append(line.split("\t"))
    if not body:
        raise ValueError(f"{path} has no header line")
    header = body[0]
    for name in FOM_COLUMNS:
        if name not in header:
            raise ValueError(f"{path} has no column {name!r}")
    at = {}
    for name in FOM_COLUMNS:
        at[name] = header.index(name)

    radial = None
    radial_key = "nonlimber_accuracyboost"
    if read_radial:
        if radial_key not in header:
            raise ValueError(f"{path} has no column {radial_key!r}")
        at[radial_key] = header.index(radial_key)

    # Step 3: per setting, its columns and the largest change over targets
    settings = []
    columns = {}
    largest = {}
    for cells in body[1:]:
        if len(cells) <= max(at.values()):
            raise ValueError(f"{path}: incomplete row {cells}")
        setting = cells[at["setting"]]
        if "MCMC (as run)" == setting:
            # An extra comparison with the MCMC run is outside the
            # refinement ladder and has no change from a previous row.
            continue
        if read_radial and setting == selected:
            value = float(cells[at[radial_key]])
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{path}: invalid radial boost {value}")
            if radial is not None and radial != value:
                raise ValueError(f"{path}: {setting} has radial boosts {radial} and {value}")
            radial = value
        values = (float(cells[at["likelihood_accuracyboost"]]),
                  float(cells[at["integration_accuracy"]]),
                  float(cells[at["CAMB_AccuracyBoost"]]),
                  float(cells[at["k_per_logint"]]))
        change = abs(float(cells[at["estimated_fractional_change_from_previous"]]))
        if not math.isfinite(change) or not all(map(math.isfinite, values)):
            raise ValueError(f"{path} has a nonfinite value for {setting}")
        if setting not in columns:
            settings.append(setting)
            columns[setting] = values
            largest[setting] = change
        elif columns[setting] != values:
            raise ValueError(f"{path}: setting {setting} has columns {values} in "
                             f"target {cells[at['target']]}, {columns[setting]} "
                             f"before")
        else:
            largest[setting] = max(largest[setting], change)
    if selected not in columns:
        raise ValueError(f"{path}: the selected setting {selected} has no row")
    return {"selected": selected, "settings": settings, "columns": columns,
            "largest": largest, "path": path, "radial": radial}


# The blocks of a rung's numerical_settings.txt: the line "likelihood={...}"
# and the line "CAMB={...}", each a Python dict literal.
RUNG_BLOCKS = ("likelihood", "CAMB")


def fom_rung_settings(
    records,  # lookup of the ladder
    probe,  # shear or 3x2pt
):
    """Read the numerical settings of every rung of one probe's FoM ladder.

    Each row of fom_<probe>/fisher/fom_accuracy.tsv names the settings file
    of its rung (column numerical_settings_file, relative to the fisher
    folder). The file states the settings the rung computed with, in the
    lines of RUNG_BLOCKS.

    Arguments:
      records = function(relative) -> absolute path.
      probe   = shear or 3x2pt.

    Returns:
      a dict {setting name: {"likelihood": dict, "CAMB": dict}} in record
      order.

    Raises:
      FileNotFoundError from records; ValueError naming the file when a
      column or a line is missing, or one setting names two files.
    """
    folder = f"fom_{probe}/fisher"
    lines, path = read_text(records, f"{folder}/fom_accuracy.tsv")
    body = []
    for line in lines:
        if line.strip() and not line.startswith("#"):
            body.append(line.split("\t"))
    if not body:
        raise ValueError(f"{path} has no header line")
    header = body[0]
    for name in ("setting", "numerical_settings_file"):
        if name not in header:
            raise ValueError(f"{path} has no column {name!r}")
    setting_at = header.index("setting")
    file_at = header.index("numerical_settings_file")

    # Step 1: the settings file of each rung
    files = {}
    for cells in body[1:]:
        if len(cells) <= max(setting_at, file_at):
            raise ValueError(f"{path}: incomplete row {cells}")
        setting = cells[setting_at]
        name = cells[file_at]
        if setting in files and files[setting] != name:
            raise ValueError(f"{path}: setting {setting} names {files[setting]} "
                             f"and {name}")
        files[setting] = name

    # Step 2: the blocks of each file; literal_eval reads a dict literal
    # without running code
    settings = {}
    for setting, name in files.items():
        settings_lines, settings_path = read_text(records, f"{folder}/{name}")
        blocks = {}
        for line in settings_lines:
            for block in RUNG_BLOCKS:
                if line.startswith(block + "="):
                    blocks[block] = ast.literal_eval(line[len(block) + 1:])
        for block in RUNG_BLOCKS:
            if block not in blocks:
                raise ValueError(f"{settings_path} has no line {block}=")
        settings[setting] = blocks
    return settings


def power_limit(
    rung,  # one entry of fom_rung_settings
    where,  # the rung and its file, for errors
):
    """Return the largest wavenumber of the matter power at one rung.

    The likelihood asks CAMB for the matter power up to accuracyboost x
    kmax_boltzmann, and CAMB computes up to the larger of this request and
    its own kmax.

    Arguments:
      rung  = one entry of fom_rung_settings.
      where = the rung and its file, for errors.

    Returns:
      the wavenumber in 1/Mpc, a float.
    """
    likelihood = rung["likelihood"]
    request = (field(likelihood, "accuracyboost", where)
               * field(likelihood, "kmax_boltzmann", where))
    return max(request, field(rung["CAMB"], "kmax", where))


def table_fom_ladder(
    records,  # lookup of the files in this run
    *,
    power_column=False,  # True adds the largest wavenumber of the matter power
):
    """Table 26: the FoM ladder, the Fisher setting in bold.

    Records (the run's own folders, RUN/fom_<probe>; RUN/tests holds only
    the copies published before the run, which publish_run.sh replaces
    with these as fisher_reference/forecast_<probe>/fisher/):
      fom_shear/fisher/fom_accuracy.tsv
      fom_3x2pt/fisher/fom_accuracy.tsv

    Rows: the settings of the ladder in record order. Columns: CosmoLike
    accuracyboost, integration level, CAMB AccuracyBoost / k_per_logint,
    and per probe the largest absolute estimated FoM change from the
    previous setting over the three targets, in percent; the first
    setting has no previous one ("-"). The bold row is the "# selected
    Fisher setting" of the records. With power_column, a column after the
    CAMB one gives the largest wavenumber of the matter power of each
    rung (power_limit), read from the rung's numerical_settings.txt.

    Arguments:
      records      = function(relative) -> absolute path of an existing
                     file; relative is looked up under RUN/tests first,
                     then under RUN.
      power_column = True adds the wavenumber column (default: False).

    Returns:
      the markdown table text (header, separator, rows), no caption.

    Raises:
      FileNotFoundError or ValueError naming the record when a field is
      missing, or when the probes differ in settings or selection.
    """
    # Step 1: both ladders; one table needs the same settings and choice
    ladders = {}
    for probe in PROBES:
        ladders[probe] = read_fom_ladder(records,
                                         f"fom_{probe}/fisher/fom_accuracy.tsv")
    shear = ladders["shear"]
    combo = ladders["3x2pt"]
    if shear["settings"] != combo["settings"] or shear["columns"] != combo["columns"]:
        raise ValueError(f"the ladders differ: {shear['path']} has "
                         f"{shear['columns']}, {combo['path']} has "
                         f"{combo['columns']}")
    if shear["selected"] != combo["selected"]:
        raise ValueError(f"the probes select different Fisher settings: "
                         f"{shear['path']} {shear['selected']}, {combo['path']} "
                         f"{combo['selected']}")

    # Step 2: the largest wavenumber of each rung; one column needs the
    # same value for both probes
    limits = {}
    if power_column:
        rungs = {}
        for probe in PROBES:
            rungs[probe] = fom_rung_settings(records=records, probe=probe)
        for setting in shear["settings"]:
            values = set()
            for probe in PROBES:
                if setting not in rungs[probe]:
                    raise ValueError(f"fom_{probe}: no settings file for {setting}")
                where = f"fom_{probe} rung {setting}"
                values.add(power_limit(rung=rungs[probe][setting], where=where))
            if 1 != len(values):
                raise ValueError(f"the probes reach different wavenumbers at "
                                 f"{setting}: {sorted(values)}")
            limits[setting] = values.pop()

    # Step 3: one row per setting
    rows = []
    first = shear["settings"][0]
    for setting in shear["settings"]:
        boost, level, camb_boost, per_logint = shear["columns"][setting]
        cells = [setting_text(boost), setting_text(level),
                 f"{setting_text(camb_boost)}/{setting_text(per_logint)}"]
        if power_column:
            cells.append(setting_text(limits[setting]))
        for probe in PROBES:
            if first == setting:
                cells.append("–")
            else:
                cells.append(percent_text(ladders[probe]["largest"][setting]))
        if shear["selected"] == setting:
            bolded = []
            for cell in cells:
                bolded.append(bold(cell))
            cells = bolded
        rows.append(cells)

    header = ["CosmoLike `accuracyboost`", "Integration level", "CAMB"]
    if power_column:
        header.append("Matter power up to (Mpc⁻¹)")
    header += ["Shear, largest FoM change", "3×2pt, largest FoM change"]
    return markdown_table(header=header, align=["right"] * len(header), rows=rows)


# ------------------------------------------------------------------------------
# Table 28: non-Limber early exits inside a derivative stencil
# ------------------------------------------------------------------------------

# README names of the stencil coordinates; a lens-bias name
# <SURVEY>_B1_<n> becomes b_n.
STENCIL_COORDINATES = {"w": "$`w_0`$", "wa": "$`w_a`$"}


def coordinate_title(name):
    """Return the README column title of one stencil coordinate.

    Arguments:
      name = the coordinate as the record names it ("w", "wa", "survey_B1_5").

    Returns:
      the title, for example "$`b_5`$".

    Raises:
      ValueError when the name is not one this table knows.
    """
    if name in STENCIL_COORDINATES:
        return STENCIL_COORDINATES[name]
    found = re.fullmatch(r"[A-Za-z0-9_]+_B1_(\d+)", name)
    if found:
        return f"$`b_{found.group(1)}`$"
    raise ValueError(f"no README title for the stencil coordinate {name!r}")


def _stencil_entry_order(entry):
    """Return descending cap and engine priority from a stencil entry.

    Arguments:
      entry = tuple starting with negative cap and engine priority.

    Returns:
      a two-item tuple used as the sort key.
    """
    return entry[:2]


def table_stencil_exits(records):
    """Write fourth-difference stencil norms with early exits off.

    Record (written by the run's fiducial pytest step into RUN/tests):
      data_vector/figures/nonlimber_stencil_level0.json
    Fields read: coordinate_order (the columns),
    whitened_fourth_difference_divided_by_sqrt70 (one list per engine and
    cap, keys FKEM_cap_<cap> and SVD_cap_<cap>) and configuration.SVD_rank.

    Rows: caps in descending order, FKEM before SVD at each cap. Columns:
    the fourth-difference norm divided by sqrt(70) per coordinate.

    Arguments:
      records = function(relative) -> absolute path of an existing file;
                relative is looked up under RUN/tests first, then under RUN.

    Returns:
      the markdown table text (header, separator, rows), no caption.

    Raises:
      FileNotFoundError, KeyError or ValueError naming the record and the
      field that is missing or malformed.
    """
    record, path = read_json(records,
                             "data_vector/figures/nonlimber_stencil_level0.json")
    order = field(record, "coordinate_order", path)
    norms = field(record, "whitened_fourth_difference_divided_by_sqrt70", path)
    rank = field(field(record, "configuration", path), "SVD_rank",
                 f"{path} configuration")

    # Step 1: sort the entries, caps descending, FKEM before SVD
    engines = {"FKEM": (0, "FKEM"), "SVD": (1, f"SVD rank {setting_text(rank)}")}
    entries = []
    for key, values in norms.items():
        found = re.match(r"^(FKEM|SVD)_cap_(\d+)$", key)
        if not found:
            raise ValueError(f"{path}: unknown entry {key!r} (expected "
                             f"FKEM_cap_<cap> or SVD_cap_<cap>)")
        if len(values) != len(order):
            raise ValueError(f"{path}: {key} has {len(values)} values for "
                             f"{len(order)} coordinates")
        engine = found.group(1)
        cap = int(found.group(2))
        entries.append((-cap, engines[engine][0], engines[engine][1], cap, values))
    entries.sort(key=_stencil_entry_order)

    # Step 2: one row per engine and cap
    rows = []
    for _, _, engine, cap, values in entries:
        cells = [f"{engine}, {cap}"]
        for value in values:
            cells.append(dchi2_text(value))
        rows.append(cells)

    header = ["Engine, $`\\ell_{\\max}`$"]
    for name in order:
        header.append(coordinate_title(name))
    return markdown_table(header=header,
                          align=["left"] + ["right"] * len(order), rows=rows)


# ------------------------------------------------------------------------------
# Table 25: the controls of the LCDM examples and of the Fisher forecasts
# ------------------------------------------------------------------------------

# The 3x2pt column comes first when the probes have different controls.
FISHER_PROBES = ("3x2pt", "shear")


def example_controls(
    records,  # lookup of the working Evaluate inputs
    likelihoods,  # required component name for each probe
):
    """Read the controls for the MCMC column of the Fisher summary."""
    # Read live example controls for the MCMC column, not an inferred default.
    controls = {}
    for probe in FISHER_PROBES:
        example = example_settings(records=records, probe=probe, likelihoods=likelihoods)
        name = likelihoods[probe]
        path = records(EXAMPLE_YAMLS[probe])
        block = example["likelihood"]
        camb = example["camb"]
        values = {}
        for key in ("accuracyboost", "integration_accuracy", "nonlimber_accuracyboost",
                    "nonlimber_tolerance_gg", "nonlimber_tolerance_gs"):
            values[key] = field(block, key, f"{path} likelihood {name}")
        for key in ("AccuracyBoost", "k_per_logint"):
            values[key] = field(camb, key, f"{path} CAMB extra_args")
        controls[probe] = values
    return controls


def probes_text(
    controls,  # controls by probe
    key,  # control to display
):
    """Return one control of both examples: one value, or both when they differ.

    Arguments:
      controls = the example_controls dictionary.
      key      = the control.

    Returns:
      the text, for example "1" or "3x2pt 1; shear 2".
    """
    texts = {}
    for probe in FISHER_PROBES:
        texts[probe] = setting_text(controls[probe][key])
    if texts["3x2pt"] == texts["shear"]:
        return texts["3x2pt"]
    return f"3×2pt {texts['3x2pt']}; shear {texts['shear']}"


# The settings no rung of the FoM ladder changes, in README order: (README
# label, block of the example yaml, key). The example's "camb" block is the
# "CAMB" block of a rung's numerical_settings.txt.
LADDER_FIXED = (
    ("CosmoLike `lmax_nonlimber`", "likelihood", "lmax_nonlimber"),
    ("CosmoLike `integration_accuracy_ss`", "likelihood", "integration_accuracy_ss"),
    ("CosmoLike `integration_accuracy_gs`", "likelihood", "integration_accuracy_gs"),
    ("CosmoLike `integration_accuracy_gg`", "likelihood", "integration_accuracy_gg"),
    ("CosmoLike `lmax`", "likelihood", "lmax"),
    ("CosmoLike `kmax_boltzmann` (Mpc⁻¹)", "likelihood", "kmax_boltzmann"),
    ("CAMB `kmax` (Mpc⁻¹)", "camb", "kmax"),
)
# The rung block of each example block.
RUNG_BLOCK_OF = {
    "likelihood": "likelihood",
    "camb": "CAMB",
}


def ladder_fixed_rows(
    records,  # lookup of the working examples and Fisher records
    likelihoods,  # required component names
):
    """Return the rows of the settings every rung of the FoM ladder keeps.

    For each setting of LADDER_FIXED, the MCMC cell comes from the run's
    working example yaml and the Fisher cell from the numerical settings of
    the ladder's rungs (fom_rung_settings), which must all hold the value
    of the example.

    Arguments:
      records     = function(relative) -> absolute path.
      likelihoods = {probe: likelihood name} of the examples.

    Returns:
      a list of rows [label, MCMC cell, Fisher cell].

    Raises:
      ValueError naming the record when a value is missing or a rung
      sets a setting of LADDER_FIXED to another value than the example.
    """
    examples = {}
    rungs = {}
    for probe in FISHER_PROBES:
        examples[probe] = example_settings(records=records, probe=probe,
                                           likelihoods=likelihoods)
        rungs[probe] = fom_rung_settings(records=records, probe=probe)
    rows = []
    for label, block, key in LADDER_FIXED:
        # {probe: {key: value}}, the layout probes_text reads
        mcmc = {}
        kept = {}
        for probe in FISHER_PROBES:
            where = f"{EXAMPLE_YAMLS[probe]} {block}"
            mcmc[probe] = {key: field(examples[probe][block], key, where)}
            values = set()
            for setting, rung in rungs[probe].items():
                where = f"fom_{probe} rung {setting}"
                values.add(field(rung[RUNG_BLOCK_OF[block]], key, where))
            if 1 != len(values):
                raise ValueError(f"fom_{probe}: the rungs of the FoM ladder set "
                                 f"{key} to {sorted(values)}; LADDER_FIXED lists "
                                 "only settings the ladder keeps")
            value = values.pop()
            # the ladder keeps the MCMC value of the run's working example
            if float(value) != float(mcmc[probe][key]):
                raise ValueError(f"fom_{probe}: the rungs of the FoM ladder set "
                                 f"{key} to {value}, the working example "
                                 f"{EXAMPLE_YAMLS[probe]} to {mcmc[probe][key]}")
            kept[probe] = {key: value}
        rows.append([label, probes_text(mcmc, key), probes_text(kept, key)])
    return rows


def table_fisher_controls(
    records,  # lookup of the working examples and Fisher records
    *,
    likelihoods,  # required component names
    radial_from_ladder=False,  # whether the Fisher scan refines this grid
    ladder_fixed=False,  # True adds the settings every rung of the ladder keeps
):
    """Write the LCDM MCMC and Fisher forecast controls.

    Records: the run's working copies of the example yamls
    (yamls/EXAMPLE_EVALUATE1.yaml, shear; yamls/EXAMPLE_EVALUATE2.yaml,
    3x2pt) for the MCMC column, and the FoM ladder of the 3x2pt screen
    (fom_3x2pt/fisher/fom_accuracy.tsv, the run's own folder) for the
    Fisher column: its "# selected Fisher setting" row gives the
    CosmoLike accuracyboost, the integration level and the CAMB
    AccuracyBoost and k_per_logint. A scan with radial refinement also
    supplies its measured nonlimber_accuracyboost. Other scans keep the
    corresponding MCMC value for each probe. Every
    Fisher derivative turns both non-Limber early exits off.

    With ladder_fixed, rows follow for the settings of LADDER_FIXED, which
    every rung of the FoM ladder keeps (ladder_fixed_rows).

    Arguments:
      records            = function(relative) -> absolute path of an
                           existing file; relative is looked up under
                           RUN/tests first, then under RUN.
      likelihoods        = {probe: likelihood name} of the examples.
      radial_from_ladder = True reads nonlimber_accuracyboost of the Fisher
                           column from the ladder (default: False).
      ladder_fixed       = True adds the rows of LADDER_FIXED (default: False).

    Returns:
      the markdown table text (header, separator, rows), no caption.

    Raises:
      FileNotFoundError or ValueError naming the record when a field is
      missing, or when the two probes select different Fisher settings.
    """
    # Separate derivative settings from each example's ordinary MCMC controls.
    controls = example_controls(records=records, likelihoods=likelihoods)
    ladders = {}
    for probe in PROBES:
        ladders[probe] = read_fom_ladder(
            records=records,
            relative=f"fom_{probe}/fisher/fom_accuracy.tsv",
            read_radial=radial_from_ladder,
        )
    shear = ladders["shear"]
    combo = ladders["3x2pt"]
    if shear["columns"][shear["selected"]] != combo["columns"][combo["selected"]]:
        raise ValueError(f"the probes select different Fisher settings: "
                         f"{shear['path']} {shear['selected']}, {combo['path']} "
                         f"{combo['selected']}")
    radial = probes_text(controls, "nonlimber_accuracyboost")
    if radial_from_ladder:
        if shear["radial"] != combo["radial"]:
            raise ValueError(f"the probes select different radial boosts: "
                             f"{shear['radial']} and {combo['radial']}")
        radial = setting_text(combo["radial"])
    boost, level, camb_boost, per_logint = combo["columns"][combo["selected"]]
    exits = []
    for probe in FISHER_PROBES:
        gg = setting_text(controls[probe]["nonlimber_tolerance_gg"])
        gs = setting_text(controls[probe]["nonlimber_tolerance_gs"])
        label = "shear"
        if "3x2pt" == probe:
            label = "3×2pt"
        exits.append(f"{label} {gg}, {gs}")
    rows = [
        ["CosmoLike `accuracyboost`", probes_text(controls, "accuracyboost"),
         setting_text(boost)],
        ["CosmoLike `integration_accuracy`",
         probes_text(controls, "integration_accuracy"), setting_text(level)],
        ["CosmoLike `nonlimber_accuracyboost`",
         probes_text(controls, "nonlimber_accuracyboost"),
         radial],
        ["CAMB `AccuracyBoost`", probes_text(controls, "AccuracyBoost"),
         setting_text(camb_boost)],
        ["CAMB `k_per_logint`", probes_text(controls, "k_per_logint"),
         setting_text(per_logint)],
        ["Non-Limber early exit (`nonlimber_tolerance_gg`, `_gs`)", "; ".join(exits),
         "off (0, 0)"],
    ]
    if ladder_fixed:
        rows += ladder_fixed_rows(records=records, likelihoods=likelihoods)
    header = ["Control", "ΛCDM examples (MCMC)", "Fisher"]
    return markdown_table(header=header, align=["left", "right", "right"], rows=rows)


# Native-integration, model and recommended-settings tables.


# ---- record names -----------------------------------------------------------

NATIVE_SELECTION = "data_vector/figures/native_integration_selection.txt"
COST_RECORD = "data_vector/figures/accuracy_diagnostic/diagnostic.json"
NONLIMBER_SCAN = "data_vector/figures/nonlimber_settings_scan.txt"
NONLIMBER_BOOST = "data_vector/figures/nonlimber_boost_scan.txt"
NONLIMBER_LIMBER = "data_vector/figures/nonlimber_limber_scan.txt"

# The N-random-models record of all 75 points; its name carries the
# example and the draw seed of the check.
NMODELS_RECORD = "data_vector/figures/accuracy_nmodels75_example2_seed137.txt"

# The effects of the grid checks, as in accuracy_grid_<effect>_<probe>_broad.txt
GRID_EFFECTS = ("pk_z", "pk_k", "lensing_efficiency", "fastpt")

# The four keys of a native integration setting, in the order of the records
NATIVE_KEYS = ("integration_accuracy", "integration_accuracy_ss",
               "integration_accuracy_gs", "integration_accuracy_gg")

# The non-Limber keys; cosmic shear has no galaxy clustering and never reads
# them, so its cells say n/a.
NONLIMBER_KEYS = ("lmax_nonlimber", "nonlimber_tolerance_gg", "nonlimber_tolerance_gs",
                  "nonlimber_accuracyboost", "nonlimber_zmax", "adopt_limber_gg",
                  "adopt_limber_gs")

# README names of the probes and alignment models of a record family
PROBE_NAMES = {"shear": "Cosmic shear", "2x2pt": "2×2pt", "3x2pt": "3×2pt"}
ALIGNMENT_NAMES = {"nla": "NLA", "tatt": "TATT"}


# ---- reading records --------------------------------------------------------

def read_lines(path):
    """Return the lines of a text record without their line ends.

    Arguments:
      path = the absolute path of the record.

    Returns:
      the list of lines.
    """
    with open(path) as stream:
        return stream.read().splitlines()


def comment_lines(path):
    """Return the comment lines of a record without their leading "# ".

    Arguments:
      path = the absolute path of the record.

    Returns:
      the list of comment texts.
    """
    texts = []
    for line in read_lines(path):
        if line.startswith("#"):
            texts.append(line[1:].strip())
    return texts


def texts_after(
    texts,  # comment texts from the record
    prefix,  # required start of a comment
):
    """Return the remainder of every text that starts with prefix.

    Arguments:
      texts  = the comment texts of a record.
      prefix = the start to look for.

    Returns:
      the list of remainders, stripped; empty when no text matches.
    """
    found = []
    for text in texts:
        if text.startswith(prefix):
            found.append(text[len(prefix):].strip())
    return found


def one_text_after(
    texts,  # comment texts from the record
    prefix,  # required start of a comment
    path,  # record location for errors
):
    """Return the remainder of the one comment text that starts with prefix.

    Arguments:
      texts  = the comment texts of the record.
      prefix = the start to look for.
      path   = the record, named in the error.

    Returns:
      the remainder, stripped.

    Raises:
      ValueError when no text or more than one text starts with prefix.
    """
    found = texts_after(texts=texts, prefix=prefix)
    if 1 != len(found):
        raise ValueError(f"{path}: expected one line '# {prefix} ...', found {len(found)}")
    return found[0]


def one_match(
    pattern,  # regular expression to search
    texts,  # comment texts from the record
    path,  # record location for errors
):
    """Return the groups of the one comment text that pattern finds.

    Arguments:
      pattern = a regular expression searched in each text.
      texts   = the comment texts of the record.
      path    = the record, named in the error.

    Returns:
      the tuple of the match's groups.

    Raises:
      ValueError when no text or more than one text matches.
    """
    found = []
    for text in texts:
        match = re.search(pattern, text)
        if match is not None:
            found.append(match.groups())
    if 1 != len(found):
        raise ValueError(f"{path}: expected one comment line matching "
                         f"'{pattern}', found {len(found)}")
    return found[0]


def to_number(
    value,  # number or text from a record
    where,  # record location for errors
):
    """Return a setting value as an int or a float.

    Arguments:
      value = the value read from a record (number or text).
      where = the record and key, named in the error.

    Returns:
      the int (a text without a decimal point or exponent) or float.

    Raises:
      ValueError when the value is not a number.
    """
    if isinstance(value, bool):
        raise ValueError(f"{where}: {value!r} is not a number")
    if isinstance(value, (int, float)):
        return value
    text = str(value).strip()
    try:
        if re.fullmatch(r"[+-]?\d+", text):
            return int(text)
        return float(text)
    except ValueError:
        raise ValueError(f"{where}: {value!r} is not a number") from None


def setting_tuple(
    text,  # parenthesized integration setting
    where,  # record location for errors
):
    """Return "(7, 2.0, 2.0, 2.0)" or "(7,2,2,2)" as a tuple of floats.

    Arguments:
      text  = the parenthesized setting, with or without spaces.
      where = the record, named in the error.

    Returns:
      the tuple of floats.

    Raises:
      ValueError when an entry is not a number.
    """
    entries = text.strip().strip("()").split(",")
    values = []
    for entry in entries:
        values.append(float(to_number(value=entry, where=where)))
    return tuple(values)


def setting_pairs(
    text,  # key-value setting text
    where,  # record location for errors
):
    """Return "key value, key value" as a dict of numbers.

    Arguments:
      text  = the pairs, as the selection lines of the records write them.
      where = the record, named in the error.

    Returns:
      the dict key -> number.

    Raises:
      ValueError when a pair is not "key number".
    """
    pairs = {}
    for pair in text.split(","):
        fields = pair.split()
        if 2 != len(fields):
            raise ValueError(f"{where}: '{pair.strip()}' is not 'key value'")
        pairs[fields[0]] = to_number(value=fields[1], where=f"{where}, {fields[0]}")
    return pairs


def selected_post(
    records,  # lookup of the scan record
    relative,  # path of the scan
    allow_none=False,  # only grid tables with an explicit "none" cell permit this
):
    """Return a selected postprocessing setting or None when none passed.

    Arguments:
      records  = the record lookup (see the module docstring).
      relative = the scan record, relative to the run.

    Returns:
      the dict key -> number of its selection line, or None when it names
      no passing setting.

    Raises:
      ValueError when the record has no such line, or more than one.
    """
    path = records(relative)
    text = one_text_after(texts=comment_lines(path),
                          prefix="selected postprocessing setting:", path=path)
    if text.startswith("none"):
        if allow_none:
            return None
        raise ValueError(f"{path}: no postprocessing setting passed")
    return setting_pairs(text=text, where=path)


def setting_value(
    setting,  # settings read from a record
    block,  # likelihood or CAMB settings group
    key,  # required setting name
    where,  # record location for errors
):
    """Return one numerical setting of a settings dict.

    Arguments:
      setting = {"likelihood": dict, "camb": dict}.
      block   = "likelihood" or "camb".
      key     = the key in that block.
      where   = the source, named in the error.

    Returns:
      the number.

    Raises:
      ValueError when the key is missing or not a number.
    """
    if key not in setting[block]:
        raise ValueError(f"{where}: no {block} key '{key}'")
    return to_number(value=setting[block][key], where=f"{where}, {block} {key}")


def native_field(
    data,  # record fields to search
    keys,  # nested field names in lookup order
    path,  # record location for errors
):
    """Return data[keys[0]][keys[1]]...; name the missing field otherwise.

    Arguments:
      data = the parsed JSON record.
      keys = the path of keys.
      path = the record, named in the error.

    Returns:
      the value.

    Raises:
      ValueError when a key is missing.
    """
    value = data
    for depth, key in enumerate(keys):
        if not isinstance(value, dict) or key not in value:
            raise ValueError(f"{path}: no field {'.'.join(str(k) for k in keys[:depth + 1])}")
        value = value[key]
    return value


# ---- formatting -------------------------------------------------------------

def ratio_text(value):
    """Return a time ratio with two significant digits: 5.22 -> "5.2", 12.7 -> "13".

    Arguments:
      value = a positive float.

    Returns:
      the text.
    """
    decimals = 1 - math.floor(math.log10(abs(value)))
    rounded = round(value, decimals)
    if 0 < decimals:
        return f"{rounded:.{decimals}f}"
    return f"{rounded:.0f}"


def family_label(family):
    """Return the README label of a record family: "shear_nla" -> "Cosmic shear, NLA".

    Arguments:
      family = "<probe>_<alignment>" as the records name it.

    Returns:
      the label.

    Raises:
      ValueError for an unknown probe or alignment model.
    """
    probe, alignment = family.rsplit("_", 1)
    if probe not in PROBE_NAMES or alignment not in ALIGNMENT_NAMES:
        raise ValueError(f"unknown record family '{family}'")
    return f"{PROBE_NAMES[probe]}, {ALIGNMENT_NAMES[alignment]}"


# ---- the native integration records -----------------------------------------

def native_selection(records):
    """Read the broad-point selection record of the native integration check.

    Arguments:
      records = the record lookup.

    Returns:
      a dict with
        path      = the record's absolute path;
        reference = the reference setting, a tuple in NATIVE_KEYS order;
        finer     = the finer reference setting;
        points    = the number of broad points of each likelihood;
        families  = the likelihood families, in the record's column order;
        finer_distance = family -> largest delta chi2, reference to finer;
        rows      = one dict per candidate: "setting" (tuple), "scores"
                    (family -> largest delta chi2), "selected" (bool).

    Raises:
      ValueError when a line or column the table needs is missing.
    """
    path = records(NATIVE_SELECTION)
    lines = read_lines(path)
    texts = comment_lines(path)
    reference = setting_tuple(text=one_match(pattern=r"against the reference (\([^)]*\))",
                                             texts=texts, path=path)[0], where=path)
    finer = setting_tuple(text=one_match(pattern=r"also checked against (\([^)]*\))",
                                         texts=texts, path=path)[0], where=path)
    points = int(one_match(pattern=r"largest delta chi2 over (\d+) eligible points",
                           texts=texts, path=path)[0])
    finer_distance = {}
    for text in texts_after(texts=texts, prefix="reference to finer, largest delta chi2:"):
        family, value = text.split()
        finer_distance[family] = float(value)
    # the column header is the comment line that starts with the four keys
    columns = None
    for text in texts:
        if text.startswith(" ".join(NATIVE_KEYS)):
            columns = text.split()
    if columns is None:
        raise ValueError(f"{path}: no column header starting with {' '.join(NATIVE_KEYS)}")
    families = []
    for name in columns:
        if name.startswith("max_delta_chi2_"):
            families.append(name[len("max_delta_chi2_"):])
    for family in families:
        if family not in finer_distance:
            raise ValueError(f"{path}: no 'reference to finer' line for {family}")
    if "selected" not in columns:
        raise ValueError(f"{path}: no 'selected' column")
    rows = []
    for line in lines:
        if line.startswith("#") or not line.strip():
            continue
        fields = line.split()
        if len(fields) != len(columns):
            raise ValueError(f"{path}: row '{line}' has {len(fields)} fields; the "
                             f"header has {len(columns)}")
        entry = dict(zip(columns, fields))
        scores = {}
        for family in families:
            scores[family] = float(entry["max_delta_chi2_" + family])
        setting = tuple(float(entry[key]) for key in NATIVE_KEYS)
        rows.append({"setting": setting, "scores": scores,
                     "selected": "1" == entry["selected"]})
    return {"path": path, "reference": reference, "finer": finer, "points": points,
            "families": families, "finer_distance": finer_distance, "rows": rows}


def native_post_row(selection):
    """Return the one selected row of the native selection record.

    Arguments:
      selection = the dict of native_selection.

    Returns:
      the row dict.

    Raises:
      ValueError when no row or more than one row is selected.
    """
    chosen = [row for row in selection["rows"] if row["selected"]]
    if 1 != len(chosen):
        raise ValueError(f"{selection['path']}: expected one selected row, found {len(chosen)}")
    return chosen[0]


def focused_selection(
    records,  # relative-path record finder
    probe,  # probe name in the record path
):
    """Read the focused-point selection record of one probe.

    Arguments:
      records = the record lookup.
      probe   = "shear" or "3x2pt".

    Returns:
      a dict with
        path      = the record's absolute path;
        reference, finer = the reference settings (tuples);
        mcmc      = the selected MCMC setting (tuple);
        finer_distance = family -> largest delta chi2, reference to finer;
        scores    = (setting, family) -> largest delta chi2 to the reference;
        finer_scores = the same distances to the finer reference;
        points    = family -> number of focused points (from the per-point
                    records focused_<family>.txt).

    Raises:
      ValueError when a line the table needs is missing.
    """
    relative = f"data_vector/figures/focused_native_selection_{probe}.txt"
    path = records(relative)
    texts = comment_lines(path)
    reference, finer = one_match(pattern=r"^reference (\([^)]*\)); finer (\([^)]*\))$",
                                 texts=texts, path=path)
    mcmc = one_text_after(texts=texts, prefix="selected MCMC setting:", path=path)
    finer_distance = {}
    for text in texts_after(texts=texts, prefix="reference to finer, largest delta chi2:"):
        family, value = text.split()
        finer_distance[family] = float(value)
    # rows: level m_ss m_gs m_gg family max_to_reference max_to_finer row passes
    scores = {}
    finer_scores = {}
    for line in read_lines(path):
        if line.startswith("#") or not line.strip():
            continue
        fields = line.split()
        if 9 != len(fields):
            raise ValueError(f"{path}: row '{line}' does not have the 9 fields of "
                             "'level m_ss m_gs m_gg family max_to_reference max_to_finer "
                             "worst_fisher_row passes'")
        setting = tuple(float(value) for value in fields[:4])
        if fields[4] not in finer_distance:
            raise ValueError(f"{path}: no 'reference to finer' line for {fields[4]}")
        scores[(setting, fields[4])] = float(fields[5])
        finer_scores[(setting, fields[4])] = float(fields[6])
    points = {}
    for family in finer_distance:
        per_point = records(f"data_vector/figures/focused_{family}.txt")
        count = 0
        for line in read_lines(per_point):
            if line.strip() and not line.startswith("#"):
                count += 1
        points[family] = count
    return {"path": path, "reference": setting_tuple(text=reference, where=path),
            "finer": setting_tuple(text=finer, where=path),
            "mcmc": setting_tuple(text=mcmc, where=path),
            "finer_distance": finer_distance, "scores": scores,
            "finer_scores": finer_scores, "points": points}


def native_records(records):
    """Read and compare the broad and focused native integration records.

    Arguments:
      records = the record lookup.

    Returns:
      A dict with the broad and focused records, selected post and MCMC
      rows, and the common MCMC integration setting.

    Raises:
      ValueError when the focused scans disagree with each other or with
      the broad scan, or when the MCMC setting has no broad candidate.
    """
    # The single MCMC column requires matching focused and broad selections.
    broad = native_selection(records)
    post = native_post_row(broad)
    focused = []
    for probe in ("shear", "3x2pt"):
        focused.append(focused_selection(records=records, probe=probe))
    # Both probe scans must support one shared selected-control column.
    mcmc = focused[0]["mcmc"]
    for record in focused:
        if record["mcmc"] != mcmc:
            raise ValueError(f"{record['path']} selects the MCMC setting "
                             f"{record['mcmc']}, {focused[0]['path']} selects {mcmc}; "
                             "the tables have one MCMC column")
        if record["reference"] != broad["reference"] or record["finer"] != broad["finer"]:
            raise ValueError(f"{record['path']}: the references {record['reference']}, "
                             f"{record['finer']} differ from those of {broad['path']}")
    mcmc_row = None
    for row in broad["rows"]:
        if row["setting"] == mcmc:
            mcmc_row = row
    if mcmc_row is None:
        raise ValueError(f"{broad['path']}: the MCMC setting {mcmc} is not a candidate")
    return {"broad": broad, "post": post, "focused": focused, "mcmc": mcmc,
            "mcmc_row": mcmc_row}


# ---- Table 2 ----------------------------------------------------------------

def table_native_integration(records):
    """Table 2: the native integration settings and their largest delta chi2.

    Records (relative to the run):
      data_vector/figures/native_integration_selection.txt, the broad-point
        scan: the reference and finer reference settings, the number of
        broad points, every candidate's largest delta chi2 per likelihood,
        the selected (post) row and the reference-to-finer distances.
      data_vector/figures/focused_native_selection_<probe>.txt (shear,
        3x2pt): the selected MCMC setting, its largest delta chi2 at the
        focused points and the reference-to-finer distances.
      data_vector/figures/focused_<probe>_<model>.txt: the per-point
        focused records, counted for the number of focused points.

    Columns: MCMC (the focused selection's MCMC setting), Post (the selected
    row of the broad scan), Reference, Finer reference. Rows: the four
    integration keys, then the largest delta chi2 of each likelihood at the
    focused points and at the broad points. A reference cell is empty (the
    reference scored against itself is not defined); a dash marks a value
    no record holds (the focused scan stops at the MCMC setting, so a post
    setting it did not reach has no focused score).

    Arguments:
      records = function(relative) -> absolute path of an existing file;
                relative is looked up under RUN/tests first, then under RUN.

    Returns:
      the markdown table text (header, separator, rows), no caption.

    Raises:
      ValueError when a record lacks a line, when the two focused records
      select different MCMC settings, when a focused record uses another
      reference than the broad scan, or when the MCMC setting is not a
      candidate of the broad scan.
    """
    data = native_records(records)
    broad = data["broad"]
    post = data["post"]
    focused = data["focused"]
    mcmc = data["mcmc"]
    mcmc_row = data["mcmc_row"]

    # Step 2: the setting rows
    rows = []
    for index, key in enumerate(NATIVE_KEYS):
        rows.append([f"`{key}`", decimal_setting_text(mcmc[index]),
                     decimal_setting_text(post["setting"][index]),
                     decimal_setting_text(broad["reference"][index]),
                     decimal_setting_text(broad["finer"][index])])

    # Step 3: the focused points; every family of a probe must have the
    # same number of points, which the block title states
    counts = set()
    for record in focused:
        for count in record["points"].values():
            counts.add(count)
    if 1 != len(counts):
        raise ValueError(f"the focused records hold different numbers of points: {counts}")
    rows.append([f"**Largest Δχ², {counts.pop()} focused points**", "", "", "", ""])
    for record in focused:
        for family, finer_distance in record["finer_distance"].items():
            if (mcmc, family) not in record["scores"]:
                raise ValueError(f"{record['path']}: no row for {mcmc} {family}")
            post_text = "–"
            if (post["setting"], family) in record["scores"]:
                post_text = dchi2_text(record["scores"][(post["setting"], family)])
            rows.append([family_label(family), dchi2_text(record["scores"][(mcmc, family)]),
                         post_text, "", dchi2_text(finer_distance)])

    # Step 4: the broad points
    rows.append([f"**Largest Δχ², {broad['points']} broad points**", "", "", "", ""])
    for family in broad["families"]:
        rows.append([family_label(family), dchi2_text(mcmc_row["scores"][family]),
                     dchi2_text(post["scores"][family]), "",
                     dchi2_text(broad["finer_distance"][family])])
    return markdown_table(header=["", "MCMC", "Post", "Reference", "Finer reference"],
                          align=["left", "left", "left", "left", "left"], rows=rows)


def table_native_settings(records):
    """Return separate setting, focused maximum and broad maximum rows.

    Arguments:
      records = the record lookup for the native selection files.

    Returns:
      The markdown table with MCMC, postprocessing and two reference columns.

    Raises:
      ValueError when the records disagree or focused point counts differ.
    """
    # Compare the same native keys across MCMC, post and reference columns.
    data = native_records(records)
    broad = data["broad"]
    post = data["post"]
    mcmc = data["mcmc"]
    rows = []
    for index, key in enumerate(NATIVE_KEYS):
        rows.append([f"`{key}`", decimal_setting_text(mcmc[index]),
                     decimal_setting_text(post["setting"][index]),
                     decimal_setting_text(broad["reference"][index]),
                     decimal_setting_text(broad["finer"][index])])
    mcmc_focused = []
    post_focused = []
    finer_focused = []
    counts = set()
    for record in data["focused"]:
        for family, finer_distance in record["finer_distance"].items():
            mcmc_focused.append(record["scores"][(mcmc, family)])
            if (post["setting"], family) in record["scores"]:
                post_focused.append(record["scores"][(post["setting"], family)])
            finer_focused.append(finer_distance)
            counts.add(record["points"][family])
    if 1 != len(counts):
        raise ValueError(f"the focused records hold different numbers of points: {counts}")
    post_text = "–"
    if len(post_focused) == len(mcmc_focused):
        post_text = dchi2_text(_finite_max(post_focused, "focused postprocessing distances"))
    rows.append([f"Largest Δχ², {counts.pop()} focused points",
                 dchi2_text(_finite_max(mcmc_focused, "focused MCMC distances")),
                 post_text, "–",
                 dchi2_text(_finite_max(finer_focused, "focused finer distances"))])
    rows.append([f"Largest Δχ², {broad['points']} broad points",
                 dchi2_text(_finite_max(data["mcmc_row"]["scores"].values(),
                                        "broad MCMC distances")),
                 dchi2_text(_finite_max(post["scores"].values(),
                                        "broad postprocessing distances")), "–",
                 dchi2_text(_finite_max(broad["finer_distance"].values(),
                                        "broad finer distances"))])
    return markdown_table(
        header=["", "MCMC", "Postprocessing", "Reference", "Finer reference"],
        align=["left", "center", "center", "center", "center"], rows=rows)


def table_native_focused(records):
    """Return each focused likelihood's native integration distance.

    Arguments:
      records = the record lookup for the focused and broad selection files.

    Returns:
      A markdown table of MCMC and reference distances by likelihood.

    Raises:
      ValueError when the records disagree or an MCMC row is missing.
    """
    data = native_records(records)
    rows = []
    for record in data["focused"]:
        for family, finer_distance in record["finer_distance"].items():
            setting = (data["mcmc"], family)
            if setting not in record["scores"]:
                raise ValueError(f"{record['path']}: no row for {data['mcmc']} {family}")
            rows.append([family_label(family), dchi2_text(record["scores"][setting]),
                         dchi2_text(record["finer_scores"][setting]), dchi2_text(finer_distance)])
    return markdown_table(
        header=["Likelihood", "MCMC vs<br>reference", "MCMC vs<br>finer reference",
                "Reference vs<br>finer reference"],
        align=["left", "right", "right", "right"], rows=rows)


def table_native_broad(records):
    """Return each broad likelihood's native integration distance.

    Arguments:
      records = the record lookup for the broad and focused selection files.

    Returns:
      A markdown table of MCMC, post and reference distances by likelihood.
    """
    data = native_records(records)
    broad = data["broad"]
    rows = []
    for family in broad["families"]:
        rows.append([family_label(family),
                     dchi2_text(data["mcmc_row"]["scores"][family]),
                     dchi2_text(data["post"]["scores"][family]),
                     dchi2_text(broad["finer_distance"][family])])
    return markdown_table(
        header=["Likelihood", "MCMC vs<br>reference", "Postprocessing vs<br>reference",
                "Reference vs<br>finer reference"],
        align=["left", "right", "right", "right"], rows=rows)


# ---- Table 17 ---------------------------------------------------------------

def cost_record(records):
    """Return the cost-search record, its path and the post integration case.

    Arguments:
      records = the record lookup.

    Returns:
      (data, path, post_name, raised_name): the parsed diagnostic.json, its
      path, the case name of the post integration setting alone and the
      case name of that setting with every other setting raised.

    Raises:
      ValueError when a field the tables need is missing.
    """
    data, path = read_json(records=records, relative=COST_RECORD)
    post_name = native_field(data=data, keys=("native_scan_choice", "case_name"), path=path)
    raised_name = native_field(data=data, keys=("native_scan_choice", "high_controls_case_name"),
                        path=path)
    results = native_field(data=data, keys=("results",), path=path)
    for name in ("ordinary", "reference", post_name, raised_name):
        if name not in results:
            raise ValueError(f"{path}: no field results.{name}")
    return data, path, post_name, raised_name


def table_cost_search(records):
    """Table 17: the postprocessing cost search at the worst broad point.

    Record: data_vector/figures/accuracy_diagnostic/diagnostic.json (the
    producer of this table in the repository is cost_diagnostic_table.py).
    Every configuration of results, in the record's order, is one row:
    the MCMC settings, the post integration setting (PIS) alone, the PIS
    with one setting raised, the PIS with every other setting raised, and
    the reference. Columns: delta chi2 against the search's reference and
    against its finer reference, then the mean full (wall) and CosmoLike
    times as a percentage of the reference's. The reference's level and
    local multiplier, and the finer multiplier of the header, come from
    the record (results.reference.actual_controls, reference_refinement).

    Arguments:
      records = function(relative) -> absolute path of an existing file;
                relative is looked up under RUN/tests first, then under RUN.

    Returns:
      the markdown table text (header, separator, rows), no caption.

    Raises:
      ValueError when a field is missing or a configuration has a name the
      table cannot label.
    """
    data, path, post_name, raised_name = cost_record(records)
    results = data["results"]
    refinement = native_field(data=data, keys=("reference_refinement",), path=path)
    factor = native_field(data=refinement, keys=("local_factor",), path=f"{path} reference_refinement")
    finer_factor = native_field(data=refinement, keys=("finer_local_factor",),
                         path=f"{path} reference_refinement")
    level = native_field(data=results, keys=("reference", "actual_controls", "integration_accuracy"),
                  path=f"{path} results")
    wall = native_field(data=results, keys=("reference", "mean_wall_seconds"), path=f"{path} results")
    cosmolike = native_field(data=results, keys=("reference", "mean_likelihood_seconds"),
                      path=f"{path} results")

    rows = []
    for name, entry in results.items():
        # the README label of each configuration
        if "ordinary" == name:
            label = "MCMC settings"
        elif "reference" == name:
            label = (f"reference (all raised, level {decimal_setting_text(level)}, "
                     f"×{decimal_setting_text(factor)})")
        elif post_name == name:
            label = "post integration setting (PIS)"
        elif raised_name == name:
            label = "PIS + the other settings of the search raised"
        elif name.startswith(post_name + " + likelihood.") or \
                name.startswith(post_name + " + camb."):
            # "native L0(4,1,1) + camb.kmax=50" -> "PIS + `kmax=50`"
            raised = name[len(post_name) + 3:].split(".", 1)[1]
            label = f"PIS + `{raised}`"
        else:
            raise ValueError(f"{path}: results.{name} is no configuration of the search")
        angular = entry.get("actual_controls", {}).get("lAccuracyBoost")
        if angular is not None and name in ("ordinary", "reference", post_name, raised_name):
            label += f", CAMB `lAccuracyBoost={angular:g}`"
        delta = native_field(data=entry, keys=("delta_chi2",), path=f"{path} results.{name}")
        delta_finer = native_field(data=entry, keys=("delta_chi2_finer",), path=f"{path} results.{name}")
        entry_wall = native_field(data=entry, keys=("mean_wall_seconds",), path=f"{path} results.{name}")
        entry_cosmolike = native_field(data=entry, keys=("mean_likelihood_seconds",),
                                path=f"{path} results.{name}")
        rows.append([label, dchi2_text(delta), dchi2_text(delta_finer),
                     f"{100.0 * entry_wall / wall:.0f}%",
                     f"{100.0 * entry_cosmolike / cosmolike:.0f}%"])
    finer_header = f"Δχ² vs ×{decimal_setting_text(finer_factor)} finer reference"
    finer_camb = refinement.get("finer_camb")
    if finer_camb and "lAccuracyBoost" in finer_camb:
        finer_header += f", CAMB `lAccuracyBoost={finer_camb['lAccuracyBoost']:g}`"
    header = ["Configuration", f"Δχ² vs ×{decimal_setting_text(factor)} reference",
              finer_header, "Full time", "CosmoLike time"]
    return markdown_table(header=header, align=["left", "right", "right", "right", "right"],
                          rows=rows)


# ---- Table 16 ---------------------------------------------------------------

def nmodels_settings(
    records,  # relative-path record finder
    nmodels_record=NMODELS_RECORD,  # N-models record path
):
    """Read the MCMC and reference settings of the N-random-models record.

    Arguments:
      records = the record lookup.
      nmodels_record = the record path relative to the run.

    Returns:
      (settings, path): settings = {"ordinary": {"likelihood": dict,
      "camb": dict}, "pushed": {...}} with every value as written in the
      record (Python literals), path = the record's absolute path.

    Raises:
      ValueError when the record states no ordinary or no pushed setting.
    """
    path = records(nmodels_record)
    settings = {"ordinary": {"likelihood": {}, "camb": {}},
                "pushed": {"likelihood": {}, "camb": {}}}
    for text in comment_lines(path):
        match = re.match(r"^(ordinary|pushed) setting likelihood \S+ (\S+) = (.*)$", text)
        if match is not None:
            settings[match.group(1)]["likelihood"][match.group(2)] = match.group(3)
            continue
        match = re.match(r"^(ordinary|pushed) setting theory camb extra_args (\S+) = (.*)$",
                         text)
        if match is not None:
            settings[match.group(1)]["camb"][match.group(2)] = match.group(3)
    for kind in settings:
        for block in ("likelihood", "camb"):
            if not settings[kind][block]:
                raise ValueError(f"{path}: no '{kind} setting' lines of the {block}")
    # the values are Python literals ("1.0", "0.001", "'mead2020'")
    for kind in settings:
        for block in ("likelihood", "camb"):
            for key, text in settings[kind][block].items():
                try:
                    settings[kind][block][key] = ast.literal_eval(text)
                except (ValueError, SyntaxError):
                    settings[kind][block][key] = text
    return settings, path


def effective_tolerance(
    tolerance,  # non-Limber tolerance setting
    accuracyboost,  # overall accuracy boost
):
    """Return the non-Limber early-exit tolerance the code uses after the boost.

    The rule of nonlimber_tolerance_boosted in cosmolike/nonlimber/cosmo2D_nonlimber.c: above a
    global accuracyboost AB of 1, the setting is divided by 1 + 2 (AB - 1);
    a tolerance of 0 (no early exit) stays 0.

    Arguments:
      tolerance     = the yaml setting.
      accuracyboost = the global accuracyboost.

    Returns:
      the tolerance in use.
    """
    if 1.0 < accuracyboost:
        return tolerance / (1.0 + 2.0 * (accuracyboost - 1.0))
    return tolerance


def radial_grid_factor(
    accuracyboost,  # overall accuracy boost
    nonlimber_accuracyboost,  # radial accuracy boost
):
    """Return the factor by which the non-Limber radial grid gets denser.

    The rule of set_nl_nchi in cosmolike/generic_interface.cpp: the product
    of the two boosts, rounded up to a power of two (nested interval
    doubling); 1 when the product is at most 1.

    Arguments:
      accuracyboost           = the global accuracyboost.
      nonlimber_accuracyboost = the non-Limber boost.

    Returns:
      the integer factor.
    """
    product = accuracyboost * nonlimber_accuracyboost
    if product <= 1.0:
        return 1
    return 2 ** math.ceil(math.log2(product))


def nmodels_cell(
    setting,  # settings read from a record
    key,  # setting displayed in the cell
    where,  # record location for errors
):
    """Return one cell of Table 16, with the value the code uses in parentheses.

    Arguments:
      setting = {"likelihood": dict, "camb": dict} of one column.
      key     = ("likelihood" or "camb", key) of the row.
      where   = the source, named in the error.

    Returns:
      the cell text.
    """
    block, name = key
    value = setting_value(setting=setting, block=block, key=name, where=where)
    text = decimal_setting_text(value)
    if "likelihood" != block:
        return text
    boost = setting_value(setting=setting, block="likelihood", key="accuracyboost", where=where)
    if name in ("nonlimber_tolerance_gg", "nonlimber_tolerance_gs") and 1.0 < boost and 0 < value:
        used = effective_tolerance(tolerance=value, accuracyboost=boost)
        return f"{text} ({decimal_setting_text(used)})"
    if "nonlimber_accuracyboost" == name:
        factor = radial_grid_factor(accuracyboost=boost, nonlimber_accuracyboost=value)
        if 1 < factor:
            return f"{text} (radial grid ×{factor})"
    return text


def table_nmodels_settings(
    records,  # relative-path record finder
    *,
    likelihoods,  # expected likelihood names by probe
):
    """Table 16: the settings of the N-random-models check.

    Records (relative to the run):
      data_vector/figures/accuracy_nmodels75_example2_seed137.txt: the
        "ordinary setting" (MCMC, 3x2pt) and "pushed setting" (reference)
        comment lines.
      yamls/EXAMPLE_EVALUATE1.yaml: the cosmic shear MCMC settings; a cell
        whose shear value differs from the 3x2pt one shows both (the check
        itself runs only 3x2pt). The non-Limber rows show 3x2pt only.
      data_vector/figures/accuracy_diagnostic/diagnostic.json: the finer
        independent angular and native refinement at the cost-search point.
        Older records carry only the first native refinement. The measured
        fine controls must match the N-models reference except for native
        integration multipliers.

    Derived, not recorded: the values in parentheses, which the code uses
    after the global accuracyboost (effective_tolerance and
    radial_grid_factor state the C rules).

    Columns: Setting, MCMC value, Reference, Finer reference. Rows grouped
    by the check that selects each key; the bold group rows carry no value.

    Arguments:
      records = function(relative) -> absolute path of an existing file;
                relative is looked up under RUN/tests first, then under RUN.
      likelihoods = the exact likelihood names in the Evaluate yaml files.

    Returns:
      the markdown table text (header, separator, rows), no caption.

    Raises:
      ValueError when a record lacks a setting, or when the cost search's
      reference differs from the N-models reference beyond the integration
      multipliers.
    """
    settings, path = nmodels_settings(records)
    mcmc = settings["ordinary"]
    reference = settings["pushed"]
    shear = example_settings(records=records, probe="shear", likelihoods=likelihoods)

    # The 75-point reference and the cost check use the same fine CAMB
    # setting. Only the cost point has an independent ultra-fine evaluation.
    data, cost_path, _, _ = cost_record(records)
    refinement = data["reference_refinement"]
    factor = refinement["first_local_factor"]
    last_column = "Finer reference"
    finer = {"likelihood": dict(reference["likelihood"]), "camb": dict(reference["camb"])}
    if "finer_camb" in refinement:
        if not refinement["converged"] or not refinement["finer_camb"]:
            raise ValueError(f"{cost_path} lacks a validated ultra-fine comparison")
        last_column = "Ultra-fine reference (cost point)"
        factor = refinement["finer_local_factor"]
        finer["camb"].update(refinement["finer_camb"])
        angular = finer["camb"]["lAccuracyBoost"]
        applied = refinement.get("finer_readback")
        if (angular <= reference["camb"]["lAccuracyBoost"]
                or applied is not None and applied["lAccuracyBoost"] != angular):
            raise ValueError(f"{cost_path} has inconsistent ultra-fine lAccuracyBoost")
    for key in NATIVE_KEYS[1:]:
        finer["likelihood"][key] = float(factor)
    readback = native_field(data=data, keys=("results", "reference", "actual_controls"),
                     path=cost_path)
    # The readback records the settings reported by the running model.
    # It calls the input kmax requested_kmax to distinguish it from the
    # larger effective limit CAMB may use.
    checks = {"AccuracyBoost": ("camb", "AccuracyBoost"),
              "lAccuracyBoost": ("camb", "lAccuracyBoost"),
              "k_per_logint": ("camb", "k_per_logint"),
              "requested_kmax": ("camb", "kmax")}
    for key in readback:
        if key in NATIVE_KEYS[1:] or "effective_kmax" == key:
            continue
        block, name = checks.get(key, ("likelihood", key))
        expected = setting_value(setting=reference, block=block, key=name, where=path)
        if to_number(value=readback[key], where=f"{cost_path} {key}") != expected:
            raise ValueError(f"{cost_path}: the cost search's reference has {key} = "
                             f"{readback[key]}, the N-models reference ({path}) {expected}; "
                             "it is not the finer reference of the table nmodels_settings")

    # Step 2: the rows; (label, (block, key) or None for a group title,
    # whether cosmic shear reads the key)
    layout = [
        ("**[Native integration](#native_integration_accuracy)**", None, False),
        ("`integration_accuracy` (CosmoLike)", ("likelihood", "integration_accuracy"), True),
        ("`integration_accuracy_ss`, `_gs`, `_gg` (CosmoLike)", "multipliers", True),
        ("**[Non-Limber checks](#nonlimber_checks)**", None, False),
        ("`lmax_nonlimber` (CosmoLike)", ("likelihood", "lmax_nonlimber"), False),
        ("`nonlimber_tolerance_gg` (CosmoLike)", ("likelihood", "nonlimber_tolerance_gg"), False),
        ("`nonlimber_tolerance_gs` (CosmoLike)", ("likelihood", "nonlimber_tolerance_gs"), False),
        ("`nonlimber_accuracyboost` (CosmoLike)", ("likelihood", "nonlimber_accuracyboost"),
         False),
        ("`nonlimber_zmax` (CosmoLike)", ("likelihood", "nonlimber_zmax"), False),
        ("**[Grid checks](#grid_checks)**", None, False),
        ("`pk_z_refinement` (CosmoLike)", ("likelihood", "pk_z_refinement"), True),
        ("`pk_k_refinement` (CosmoLike)", ("likelihood", "pk_k_refinement"), True),
        ("`lensing_efficiency_refinement` (CosmoLike)",
         ("likelihood", "lensing_efficiency_refinement"), True),
        ("`fastpt_refinement` (CosmoLike)", ("likelihood", "fastpt_refinement"), True),
        ("`internal_accuracyboost` (CosmoLike)", ("likelihood", "internal_accuracyboost"), True),
        ("**Global settings of this check**", None, False),
        ("`accuracyboost` (CosmoLike)", ("likelihood", "accuracyboost"), True),
        ("`lmax` (CosmoLike)", ("likelihood", "lmax"), True),
        ("`kmax_boltzmann` (CosmoLike)", ("likelihood", "kmax_boltzmann"), True),
        ("`AccuracyBoost` (CAMB)", ("camb", "AccuracyBoost"), True),
        ("`lAccuracyBoost` (CAMB)", ("camb", "lAccuracyBoost"), True),
        ("`k_per_logint` (CAMB)", ("camb", "k_per_logint"), True),
        ("`kmax` (CAMB)", ("camb", "kmax"), True),
    ]
    sources = {"mcmc": (mcmc, path), "reference": (reference, path),
               "finer": (finer, f"{path} with the multipliers of {cost_path}"),
               "shear": (shear, records(EXAMPLE_YAMLS["shear"]))}
    rows = []
    for label, key, shear_reads in layout:
        if key == ("camb", "lAccuracyBoost") and "lAccuracyBoost" not in readback:
            # Older cost reports did not measure the angular hierarchy.
            continue
        if key is None:
            rows.append([label, "", "", ""])
            continue
        cells = {}
        for column, (setting, where) in sources.items():
            if "multipliers" == key:
                # one value when the three multipliers agree, else all three
                texts = []
                for name in NATIVE_KEYS[1:]:
                    texts.append(nmodels_cell(setting=setting, key=("likelihood", name),
                                              where=where))
                cells[column] = texts[0] if 1 == len(set(texts)) else ", ".join(texts)
            else:
                cells[column] = nmodels_cell(setting=setting, key=key, where=where)
        mcmc_text = cells["mcmc"]
        if shear_reads and cells["shear"] != cells["mcmc"]:
            mcmc_text = f"{cells['shear']} (shear); {cells['mcmc']} (3×2pt)"
        rows.append([label, mcmc_text, cells["reference"], cells["finer"]])
    return markdown_table(header=["Setting", "MCMC value", "Reference", last_column],
                          align=["left", "left", "left", "left"], rows=rows)


def table_nmodels_results(
    records,  # relative-path record finder
    *,
    nmodels_record=NMODELS_RECORD,  # N-models record path
):
    """Return the largest N-models distance for each recorded point group.

    Arguments:
      records        = the record lookup.
      nmodels_record = the relative path of the point record.

    Returns:
      A markdown table with counts, maximum distances and failure counts.

    Raises:
      ValueError when required columns or point groups are missing.
    """
    # Derive group maxima from the saved per-point scores and group flags.
    path = records(nmodels_record)
    header = None
    for value in comment_lines(path):
        if value.startswith("omegam "):
            header = value.split()
    if header is None or "delta_chi2" not in header or "group" not in header:
        raise ValueError(f"{path}: no column line naming delta_chi2 and group")
    values = np.loadtxt(path)
    distances = values[:, header.index("delta_chi2")]
    groups = values[:, header.index("group")]
    rows = []
    for group, name in ((0, "broad"), (1, "held"), (2, "focused")):
        members = distances[group == groups]
        if 0 == len(members):
            raise ValueError(f"{path}: no point of the group {group} ({name})")
        rows.append([f"{len(members)} {name}", dchi2_text(float(np.max(members))),
                     str(int(np.sum(members >= LIMIT)))])
    return markdown_table(
        header=["Points", "Largest Δχ²", "Points with Δχ² ≥ 0.2"],
        align=["left", "right", "right"], rows=rows)


RAISED_ROWS = (
    ("`accuracyboost` (cosmolike)", "likelihood", "accuracyboost"),
    ("`integration_accuracy` (cosmolike)", "likelihood", "integration_accuracy"),
    ("`internal_accuracyboost` (cosmolike)", "likelihood", "internal_accuracyboost"),
    ("`lmax` (cosmolike)", "likelihood", "lmax"),
    ("`kmax_boltzmann` (cosmolike)", "likelihood", "kmax_boltzmann"),
    ("`AccuracyBoost` (CAMB)", "camb", "AccuracyBoost"),
    ("`lAccuracyBoost` (CAMB)", "camb", "lAccuracyBoost"),
    ("`k_per_logint` (CAMB)", "camb", "k_per_logint"),
    ("`kmax` (CAMB)", "camb", "kmax"),
)


def table_raised_settings(
    records,  # relative-path record finder
    *,
    nmodels_record=NMODELS_RECORD,  # N-models record path
):
    """Return the ordinary and raised controls of an N-models check.

    Arguments:
      records        = the record lookup.
      nmodels_record = the relative path of the point record.

    Returns:
      A markdown table with one row per raised control.
    """
    settings, path = nmodels_settings(records, nmodels_record=nmodels_record)
    rows = []
    for label, block, key in RAISED_ROWS:
        if key == "lAccuracyBoost" and (
                settings["ordinary"][block].get(key) == settings["pushed"][block].get(key)):
            continue
        cells = [label]
        for kind in ("ordinary", "pushed"):
            value = setting_value(setting=settings[kind], block=block, key=key,
                                  where=f"{path} {kind} setting")
            cells.append(decimal_setting_text(value))
        rows.append(cells)
    return markdown_table(
        header=["Setting", "MCMC value", "Raised value"],
        align=["left", "center", "center"], rows=rows)


# ---- Table 1 ----------------------------------------------------------------

# The rows of Table 1: (label, block, key). Every key in which a post
# column differs from the MCMC column must be a row; otherwise the
# function stops.
EXTENDED_TABLE1_ROWS = (
    ("`accuracyboost`", "likelihood", "accuracyboost"),
    ("`internal_accuracyboost`", "likelihood", "internal_accuracyboost"),
    ("`integration_accuracy`", "likelihood", "integration_accuracy"),
    ("`integration_accuracy_ss`", "likelihood", "integration_accuracy_ss"),
    ("`integration_accuracy_gs`", "likelihood", "integration_accuracy_gs"),
    ("`integration_accuracy_gg`", "likelihood", "integration_accuracy_gg"),
    ("`lmax`", "likelihood", "lmax"),
    ("`lmax_nonlimber`", "likelihood", "lmax_nonlimber"),
    ("`nonlimber_accuracyboost`", "likelihood", "nonlimber_accuracyboost"),
    ("`nonlimber_tolerance_gg`", "likelihood", "nonlimber_tolerance_gg"),
    ("`nonlimber_tolerance_gs`", "likelihood", "nonlimber_tolerance_gs"),
    ("`pk_z_refinement`", "likelihood", "pk_z_refinement"),
    ("`pk_k_refinement`", "likelihood", "pk_k_refinement"),
    ("`lensing_efficiency_refinement`", "likelihood", "lensing_efficiency_refinement"),
    ("`fastpt_refinement`", "likelihood", "fastpt_refinement"),
    ("`kmax_boltzmann`", "likelihood", "kmax_boltzmann"),
    ("CAMB `AccuracyBoost`", "camb", "AccuracyBoost"),
    ("CAMB `lAccuracyBoost`", "camb", "lAccuracyBoost"),
    ("CAMB `k_per_logint`", "camb", "k_per_logint"),
    ("CAMB `kmax`", "camb", "kmax"),
)

# The compact layout includes only the shear multiplier. The other
# integration settings must stay unchanged if the table omits them.
OMITTED_INTEGRATION = (
    "integration_accuracy",
    "integration_accuracy_gs",
    "integration_accuracy_gg",
)
TABLE1_ROWS = tuple(row for row in EXTENDED_TABLE1_ROWS if row[2] not in OMITTED_INTEGRATION)
SHEAR_UNUSED = NONLIMBER_KEYS + ("integration_accuracy_gs", "integration_accuracy_gg")

GRID_KEYS = {"pk_z": "pk_z_refinement", "pk_k": "pk_k_refinement",
             "lensing_efficiency": "lensing_efficiency_refinement",
             "fastpt": "fastpt_refinement"}


def cost_case_passes(
    data,  # cost-search record
    name,  # case to check against the limit
    path,  # record location for errors
):
    """Return whether a cost case passes against both recorded references.

    Arguments:
      data = the cost record.
      name = the case name in the results section.
      path = the record path, used in errors.

    Returns:
      True when both distances are below the record's limit.
    """
    limit = native_field(data=data, keys=("limit",), path=path)
    for distance in ("delta_chi2", "delta_chi2_finer"):
        value = native_field(data=data, keys=("results", name, distance), path=path)
        if value >= limit:
            return False
    return True


def lcdm_post_setting(
    records,  # lookup for this run
    probe,  # shear or 3x2pt
    mcmc,  # working example controls
    post_native,  # selected integration setting
    cost,  # cost study record, path and case names
    allow_raised=False,  # allow the measured case with other controls raised
    allow_empty_grid=False,  # allow a grid with no passing row
):
    """Return the LCDM post setting of one probe.

    The MCMC setting takes the native, grid and non-Limber selections. If
    the post integration case fails either cost limit, the case with the
    other controls raised must pass and supplies those overrides.

    Arguments:
      records     = the record lookup.
      probe       = "shear" or "3x2pt".
      mcmc        = the MCMC setting of the probe (example_settings).
      post_native = the selected row of the native scan.
      cost        = (data, path, post_name, raised_name) of cost_record.

    Returns:
      (setting, case, unselected grid keys): setting holds likelihood and
      CAMB blocks, and case names the passing cost-search configuration.

    Raises:
      ValueError when the cost search scored another integration setting
      than the native scan selected, or when neither case passes the limit.
    """
    # A post setting must pass both cost limits with the chosen native integration.
    data, cost_path, post_name, raised_name = cost
    chosen = native_field(data=data, keys=("native_scan_choice", "setting"), path=cost_path)
    if tuple(float(value) for value in chosen) != post_native["setting"]:
        raise ValueError(f"{cost_path}: the search scored the integration setting {chosen}; "
                         f"the native scan selected {post_native['setting']}")
    case = post_name
    if not cost_case_passes(data=data, name=case, path=cost_path):
        if not allow_raised:
            raise ValueError(f"{cost_path}: the post integration setting alone fails "
                             "the cost check at fixed controls")
        case = raised_name
        if not cost_case_passes(data=data, name=case, path=cost_path):
            raise ValueError(f"{cost_path}: neither {post_name!r} nor {raised_name!r} "
                             "passes; Table 1 has no ΛCDM post setting")
    setting = {"likelihood": dict(mcmc["likelihood"]), "camb": dict(mcmc["camb"])}
    # The baseline cost trial already includes the postprocessing angular
    # step. Keep the value CAMB actually used, even for a native-only grid choice.
    measured = data["results"][case].get("actual_controls", {})
    if "lAccuracyBoost" in measured:
        angular = measured["lAccuracyBoost"]
        requested = native_field(data=data, keys=("case_overrides", case, "camb",
                                                  "lAccuracyBoost"), path=cost_path)
        if angular != requested or angular <= mcmc["camb"]["lAccuracyBoost"]:
            raise ValueError(f"{cost_path} has inconsistent postprocessing lAccuracyBoost")
        setting["camb"]["lAccuracyBoost"] = angular
    for index, key in enumerate(NATIVE_KEYS):
        setting["likelihood"][key] = post_native["setting"][index]
    unselected = []
    for effect in GRID_EFFECTS:
        relative = f"data_vector/figures/accuracy_grid_{effect}_{probe}_broad.txt"
        selected = selected_post(
            records=records,
            relative=relative,
            allow_none=allow_empty_grid,
        )
        if selected is None:
            unselected.append(GRID_KEYS[effect])
            continue
        setting["likelihood"].update(selected)
    if "3x2pt" == probe:
        for relative in (NONLIMBER_SCAN, NONLIMBER_BOOST, NONLIMBER_LIMBER):
            setting["likelihood"].update(selected_post(records=records, relative=relative))
    if not allow_raised:
        return setting, case, unselected
    overrides = native_field(data=data, keys=("case_overrides", case), path=cost_path)
    for block in ("likelihood", "camb"):
        for key, value in overrides.get(block, {}).items():
            if key in NATIVE_KEYS:
                continue
            current = setting[block].get(key)
            if current is not None and float(current) > float(value):
                continue
            setting[block][key] = value
    return setting, case, unselected


def w0wa_post(
    records,  # relative-path record finder
    probe,  # probe whose postprocessing scan is read
    mcmc,  # ordinary MCMC settings
    rows=TABLE1_ROWS,  # controls displayed in the table
):
    """Return the w0waCDM post setting of one probe and its time ratios.

    Records: data_vector/w0wa_accuracy/<probe>/table1_postprocessing.txt
    (the likelihood keys that differ from the MCMC setting, the CAMB keys
    and the time ratios over the MCMC setting) and .../results.json (the
    LambdaCDM MCMC setting used for the differences and timing ratio,
    candidate_settings.base, which must equal the MCMC column in every key).

    Arguments:
      records = the record lookup.
      probe   = "shear" or "3x2pt".
      mcmc    = the MCMC setting of the probe (example_settings).
      rows    = the controls displayed by the recommended settings table.

    Returns:
      (setting, ratios): setting = {"likelihood": dict, "camb": dict};
      ratios = (CosmoLike, CAMB, CosmoLike + CAMB) time over MCMC.

    Raises:
      ValueError when a line is missing, when the ratios were not timed at
      the timing thread count, or when the w0wa MCMC setting differs from
      the MCMC column.
    """
    path = records(f"data_vector/w0wa_accuracy/{probe}/table1_postprocessing.txt")
    texts = comment_lines(path)
    changed = json.loads(one_text_after(
        texts=texts, prefix="setting, likelihood keys that differ from the MCMC setting:",
        path=path))
    camb = setting_pairs(text=one_text_after(texts=texts, prefix="setting, CAMB:", path=path),
                         where=path)
    # the scorer writes this line when the ratios are not Table 1 timings
    if texts_after(texts=texts, prefix="not the timing count"):
        raise ValueError(f"{path}: the time ratios were not measured at the timing "
                         "thread count")
    ratios = one_match(pattern=r"CosmoLike ([0-9.eE+-]+) \(ratio of the means\), CAMB "
                               r"([0-9.eE+-]+) \(median of the per-point ratios\), "
                               r"CosmoLike \+ CAMB ([0-9.eE+-]+)",
                       texts=texts, path=path)

    # the w0wa MCMC setting the record's differences are taken from
    results, results_path = read_json(records=records,
                                      relative=f"data_vector/w0wa_accuracy/{probe}/results.json")
    base = native_field(data=results, keys=("candidate_settings", "base"), path=results_path)
    for _, block, key in rows:
        if "shear" == probe and key in SHEAR_UNUSED:
            continue
        first = setting_value(setting=base, block=block, key=key, where=results_path)
        second = setting_value(setting=mcmc, block=block, key=key, where=EXAMPLE_YAMLS[probe])
        if first != second:
            raise ValueError(f"{results_path}: the w0wa MCMC setting has {block} {key} = "
                             f"{first}, the MCMC yaml {second}; Table 1 has one MCMC column")

    setting = {"likelihood": dict(mcmc["likelihood"]), "camb": dict(mcmc["camb"])}
    setting["likelihood"].update(changed)
    setting["camb"].update(camb)
    return setting, tuple(float(value) for value in ratios)


def fisher_setting(
    records,  # relative-path record finder
    probe,  # probe whose Fisher ladder is read
    mcmc,  # ordinary MCMC settings
    read_radial,  # whether the ladder selects a radial boost
):
    """Return the Fisher-forecast setting of one probe.

    The FoM ladder of the probe (fom_<probe>/fisher/fom_accuracy.tsv)
    selects the CosmoLike accuracyboost and integration level and the CAMB
    AccuracyBoost and k_per_logint, and, when the scan refines it, the
    radial nonlimber_accuracyboost. Every Fisher derivative turns both
    non-Limber early exits off. Every other control keeps its MCMC value,
    as in the Fisher controls table.

    Arguments:
      records     = function(relative) -> absolute path of a run record.
      probe       = "shear" or "3x2pt".
      mcmc        = the probe's MCMC setting ({"likelihood": ..., "camb": ...}).
      read_radial = the ladder also selects nonlimber_accuracyboost.

    Returns:
      the Fisher setting, in the layout of mcmc.
    """
    ladder = read_fom_ladder(records=records,
                             relative=f"fom_{probe}/fisher/fom_accuracy.tsv",
                             read_radial=read_radial)
    boost, level, camb_boost, per_logint = ladder["columns"][ladder["selected"]]
    setting = copy.deepcopy(mcmc)
    setting["likelihood"]["accuracyboost"] = boost
    setting["likelihood"]["integration_accuracy"] = level
    setting["likelihood"]["nonlimber_tolerance_gg"] = 0
    setting["likelihood"]["nonlimber_tolerance_gs"] = 0
    if read_radial:
        setting["likelihood"]["nonlimber_accuracyboost"] = ladder["radial"]
    setting["camb"]["AccuracyBoost"] = camb_boost
    setting["camb"]["k_per_logint"] = per_logint
    return setting


def check_rows(
    mcmc,  # ordinary MCMC settings
    post,  # postprocessing settings
    probe,  # probe displayed in the table
    column,  # column name used in errors
    rows=TABLE1_ROWS,  # controls displayed in the table
):
    """Stop when a post column differs from MCMC in a key Table 1 has no row for.

    Arguments:
      mcmc   = the MCMC setting.
      post   = the post setting of the column.
      probe  = "shear" or "3x2pt".
      column = the column's name, for the error.
      rows   = the controls displayed by the recommended settings table.

    Raises:
      ValueError naming the keys without a row.
    """
    keys = set()
    for _, block, key in rows:
        keys.add((block, key))
    missing = []
    for block in ("likelihood", "camb"):
        for key, value in post[block].items():
            if "shear" == probe and key in NONLIMBER_KEYS:
                continue
            if mcmc[block].get(key) == value or (block, key) in keys:
                continue
            missing.append(f"{block} {key}: MCMC {mcmc[block].get(key)}, post {value}")
    if missing:
        raise ValueError(f"Table 1, {probe} {column}: these keys change and have no row: "
                         + "; ".join(missing))


def lcdm_time_texts(
    cost,  # parsed cost-search record and path
    case,  # selected cost-search case
    cap,  # non-Limber cap shown in the settings column
):
    """Return measured post to MCMC time ratios for one cost case.

    Arguments:
      cost = the parsed cost record and its case names.
      case = the selected case name.

    Returns:
      Three time cell texts for CosmoLike, CAMB and their sum.
    """
    data, path, _, _ = cost
    texts = []
    for kind in ("mean_likelihood_seconds", "mean_camb_seconds", "mean_wall_seconds"):
        post_time = data["results"][case].get(kind)
        mcmc_time = data["results"]["ordinary"].get(kind)
        if post_time is None or mcmc_time is None:
            if kind == "mean_camb_seconds":
                texts.append("–")
                continue
            raise ValueError(f"{path}: no {kind} of {case!r} or 'ordinary'")
        text = ratio_text(post_time / mcmc_time)
        controls = data["results"][case].get("actual_controls", {})
        measured = controls.get("lmax_nonlimber")
        if measured is not None and measured != cap and "mean_camb_seconds" != kind:
            text += f" (at MCMC non-Limber, cap {measured:g})"
        texts.append(text)
    return tuple(texts)


def w0wa_scan_post(
    records,  # relative-path record finder
    probe,  # probe whose postprocessing scan is read
    mcmc,  # ordinary MCMC settings
    rows,  # controls displayed in the table
):
    """Build a post setting from a w0wa scan without a scored table record.

    Arguments:
      records = the record lookup.
      probe   = the probe name in the w0wa record paths.
      mcmc    = the MCMC likelihood and CAMB settings.
      rows    = the controls displayed by the recommended settings table.

    Returns:
      The post setting and three time cell texts; unmeasured times are dashes.

    Raises:
      ValueError when the selected scan has no MCMC row.
    """

    # The w0wa scan supplies the post controls while unmeasured time stays blank.
    scan, scan_path = read_json(
        records, f"data_vector/w0wa_accuracy/{probe}/cosmolike_postprocessing.json")
    results, results_path = read_json(
        records, f"data_vector/w0wa_accuracy/{probe}/results.json")
    scan_entries = scan_rows(scan, scan_path)
    selected_row = scan_entries[field(scan, "post", scan_path)][1]
    mcmc_row, _ = mcmc_grid_row(scan=scan, path=scan_path)
    post_controls = field(scan, "post_controls", scan_path)["likelihood"]
    candidate_settings = field(results, "post_controls", results_path)
    setting = {"likelihood": dict(mcmc["likelihood"]), "camb": dict(mcmc["camb"])}
    for _, block, key in rows:
        if block == "likelihood" and key != "kmax_boltzmann":
            setting["likelihood"][key] = field(
                post_controls, key, f"{scan_path} post_controls")
    setting["likelihood"]["kmax_boltzmann"] = candidate_settings["likelihood"]["kmax_boltzmann"]
    for _, block, key in rows:
        if block == "camb":
            setting["camb"][key] = candidate_settings["camb"][key]
    ratio = selected_row["cosmolike_seconds"] / mcmc_row["cosmolike_seconds"]
    return setting, (ratio_text(ratio), "–", "–")


def table_recommended_settings(
    records,  # lookup for this run
    *,
    likelihoods,  # expected component names
    rows=TABLE1_ROWS,  # controls to display
    fisher_radial_from_ladder=False,  # the FoM ladder selects the radial boost
    allow_raised=False,  # the LCDM cost search may raise other controls
    allow_empty_grid=False,  # show a "none" cell for unselected grids
    allow_w0wa_scan_fallback=False,  # a probe may have only separate scan records
):
    """Return the recommended MCMC and post settings with recorded times.

    Records (relative to the run):
      yamls/EXAMPLE_EVALUATE1.yaml, yamls/EXAMPLE_EVALUATE2.yaml: the MCMC
        columns (the run's working copies; recommended_settings.tsv lists
        where they differ from the baseline yamls).
      data_vector/figures/native_integration_selection.txt: the post
        integration keys of the LCDM columns.
      data_vector/figures/accuracy_grid_<effect>_<probe>_broad.txt: the
        post grid keys of the LCDM columns.
      data_vector/figures/nonlimber_settings_scan.txt,
        nonlimber_boost_scan.txt, nonlimber_limber_scan.txt: the post
        non-Limber keys of the LCDM 3x2pt column.
      data_vector/figures/accuracy_diagnostic/diagnostic.json: the cost
        case that passes against both references and its time ratios.
      data_vector/w0wa_accuracy/<probe>/table1_postprocessing.txt and
        results.json: the scored w0waCDM columns and time ratios. When
        allowed, the w0wa scan and results provide a column without a
        scored table record.

    A time ratio appears only where a record measured it: the 3x2pt LCDM
    column from the cost diagnostic, the w0waCDM columns from their scored
    records; every other ratio is a dash, never copied from another column.

    Columns: Key, then MCMC, LCDM post, w0waCDM post and Fisher for cosmic
    shear and for 3x2pt. The Fisher columns come from fisher_setting (the
    FoM ladder of each probe). Rows: TABLE1_ROWS, then the three time ratios.

    Arguments:
      records = function(relative) -> absolute path of an existing file;
                relative is looked up under RUN/tests first, then under RUN.
      likelihoods = exact likelihood names required in each Evaluate yaml.
      rows = the displayed (label, block, key) controls.
      fisher_radial_from_ladder = the FoM ladder also selects the radial
            nonlimber_accuracyboost (as in table_fisher_controls).
      allow_w0wa_scan_fallback = use the scan when no scored w0wa table
                                  record exists.

    Returns:
      the markdown table text (header, separator, rows), no caption.

    Raises:
      ValueError when a record lacks a field, when a post column changes a
      key Table 1 has no row for, or when a consistency check fails.
    """
    cost = cost_record(records)
    post_native = native_post_row(native_selection(records))
    columns = []
    times = []
    for probe in ("shear", "3x2pt"):
        mcmc = example_settings(records=records, probe=probe, likelihoods=likelihoods)
        lcdm, case, unselected = lcdm_post_setting(
            records=records,
            probe=probe,
            mcmc=mcmc,
            post_native=post_native,
            cost=cost,
            allow_raised=allow_raised,
            allow_empty_grid=allow_empty_grid,
        )
        scored = f"data_vector/w0wa_accuracy/{probe}/table1_postprocessing.txt"
        if allow_w0wa_scan_fallback:
            try:
                records(scored)
                has_score = True
            except FileNotFoundError:
                has_score = False
        else:
            has_score = True
        if has_score:
            w0wa, ratios = w0wa_post(records=records, probe=probe, mcmc=mcmc,
                                     rows=rows)
            w0wa_times = tuple(ratio_text(ratio) for ratio in ratios)
        else:
            w0wa, w0wa_times = w0wa_scan_post(records=records, probe=probe,
                                              mcmc=mcmc, rows=rows)
        check_rows(mcmc=mcmc, post=lcdm, probe=probe, column="LCDM post", rows=rows)
        check_rows(mcmc=mcmc, post=w0wa, probe=probe, column="w0waCDM post", rows=rows)
        if probe == "shear":
            lcdm_times = ("–", "–", "–")
        else:
            lcdm_times = lcdm_time_texts(
                cost=cost,
                case=case,
                cap=lcdm["likelihood"]["lmax_nonlimber"],
            )
        fisher = fisher_setting(records=records, probe=probe, mcmc=mcmc,
                                read_radial=fisher_radial_from_ladder)
        check_rows(mcmc=mcmc, post=fisher, probe=probe, column="Fisher", rows=rows)
        columns.extend([(probe, mcmc, []), (probe, lcdm, unselected),
                        (probe, w0wa, []), (probe, fisher, [])])
        # no record times the Fisher setting: its ratios are dashes
        for index in range(3):
            times.append(("1", lcdm_times[index], w0wa_times[index], "–"))

    output_rows = []
    for label, block, key in rows:
        row = [label]
        for probe, setting, unselected in columns:
            if "shear" == probe and key in SHEAR_UNUSED:
                row.append("n/a")
                continue
            if key in unselected:
                row.append("none")
                continue
            value = setting_value(setting=setting, block=block, key=key,
                                  where=f"Table 1 {probe} column")
            row.append(decimal_setting_text(value))
        output_rows.append(row)
    labels = ("CosmoLike time (× MCMC)", "CAMB time (× MCMC)",
              "CosmoLike + CAMB time (× MCMC)")
    for index, label in enumerate(labels):
        output_rows.append([label, *times[index], *times[3 + index]])
    header = ["Key", "Shear, MCMC", "Shear, ΛCDM post.", "Shear, w0waCDM post.",
              "Shear, Fisher", "3×2pt, MCMC", "3×2pt, ΛCDM post.",
              "3×2pt, w0waCDM post.", "3×2pt, Fisher"]
    return markdown_table(header=header, align=["left"] * 9, rows=output_rows)


# The non-integration settings, named as in the record.
OTHER_SETTINGS = ("likelihood.accuracyboost", "likelihood.internal_accuracyboost",
                  "likelihood.lmax", "likelihood.kmax_boltzmann", "camb.AccuracyBoost",
                  "camb.k_per_logint", "camb.kmax")


def cost_diagnostic_label(name):
    """Return the README label of one record entry, or None to leave it out.

    The entry names of diagnostic.json:
      - "ordinary": the MCMC settings;
      - "reference": every setting raised, integration_accuracy level 10
        and the per-probe integration factors x4 (the finer reference
        uses x8);
      - "native L<level>(<ss>,<gs>,<gg>)": the postprocessing integration
        setting, its integration_accuracy level and its shear,
        galaxy-galaxy lensing and clustering factors;
      - "<base> + <group>.<key>=<value>": one setting raised on top of
        the postprocessing integration setting;
      - "<base> + raised other controls": every non-integration setting
        raised on top of it.

    Arguments:
      name = the entry name, a key of the record's "results".
    """
    if "ordinary" == name:
        return "MCMC settings"
    if "reference" == name:
        return "reference (all raised, level 10, ×4)"
    if name.endswith("+ raised other controls"):
        return "postprocessing integration setting + every other setting raised"
    # the postprocessing integration setting alone, named by its level and
    # factors ("native L<level>(<ss>,<gs>,<gg>)") or by its shear factor
    if name.startswith("native L") and "+" not in name:
        return "postprocessing integration setting"
    if "likelihood.integration_accuracy_ss=4" == name:
        return "postprocessing integration setting"
    # one non-integration setting raised: "<base> + <setting>" raises it on
    # top of the postprocessing integration setting; a name without " + "
    # raises it on top of the MCMC settings
    setting = name.split(" + ")[-1]
    if setting.startswith("camb.lAccuracyBoost="):
        angular = setting.split(".", 1)[1]
        return f"postprocessing integration setting + CAMB `{angular}`"
    if setting.split("=")[0] in OTHER_SETTINGS:
        start = "postprocessing integration setting" if " + " in name else "MCMC settings"
        return f"{start} + `{setting.split('.', 1)[1]}`"
    return None


def print_cost_diagnostic(record):
    """Print the Markdown table of the record's search configurations.

    Arguments:
      record = path of the diagnostic.json to read.
    """
    with open(record) as stream:
        diagnostic = json.load(stream)
    results = diagnostic["results"]
    # The two time columns divide by different reference times:
    #   - Full time: the mean wall time of one evaluation (CAMB + CosmoLike)
    #     over the reference's wall time;
    #   - CosmoLike time: the mean CosmoLike time over the reference's
    #     CosmoLike time.
    # The two percentages are not on one scale, so their difference is
    # not the share of CAMB.
    wall = results["reference"]["mean_wall_seconds"]
    native = results["reference"]["mean_likelihood_seconds"]
    reference_header = "Δχ² vs ×4 reference"
    finer_header = "Δχ² vs ×8 finer reference"
    refinement = diagnostic.get("reference_refinement", {})
    finer_camb = refinement.get("finer_camb")
    if finer_camb is not None:
        reference_angular = results["reference"]["actual_controls"]["lAccuracyBoost"]
        finer_angular = finer_camb["lAccuracyBoost"]
        reference_header = (
            f"Δχ² vs ×{refinement['local_factor']:g} reference, "
            f"`lAccuracyBoost={reference_angular:g}`"
        )
        finer_header = (
            f"Δχ² vs ×{refinement['finer_local_factor']:g} finer reference, "
            f"`lAccuracyBoost={finer_angular:g}`"
        )
    print(f"| Configuration | {reference_header} | {finer_header} "
          "| Full time | CosmoLike time |")
    print("| --- | ---: | ---: | ---: | ---: |")
    # the rows in the record's order: MCMC settings, the postprocessing
    # integration setting alone, the single raises, all raised, reference
    post_name = (diagnostic.get("native_scan_choice") or {}).get("case_name")
    for name, entry in results.items():
        text = cost_diagnostic_label(name)
        if text is None:
            continue
        if name in ("ordinary", post_name):
            angular = entry.get("actual_controls", {}).get("lAccuracyBoost")
            if angular is not None:
                text += f", CAMB `lAccuracyBoost={angular:g}`"
        if name == "reference" and finer_camb is not None:
            level = entry["actual_controls"]["integration_accuracy"]
            factor = refinement["local_factor"]
            text = f"reference (all raised, level {level:g}, ×{factor:g})"
        # each time as a percentage of the same time of the reference
        print(f"| {text} | {entry['delta_chi2']:.3g} | {entry['delta_chi2_finer']:.3g} "
              f"| {100 * entry['mean_wall_seconds'] / wall:.0f}% "
              f"| {100 * entry['mean_likelihood_seconds'] / native:.0f}% |")
