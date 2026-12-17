"""Formatters of the w0waCDM, hybrid-emulator and FoM result tables.

Each formatter writes one result table from an end-to-end run. The
project's driver selects the tables and supplies any layout options.
The tables cover native w0wa integration, scan settings and selections,
postprocessing, EMUL2 distances, the FoM ladder and Fisher controls,
and non-Limber stencil early exits.

Every function takes records = function(relative) -> absolute path,
which looks up relative under RUN/tests first, then under RUN (the run
folder). Where a record lives matters:

  - the w0wa scan and the stencil check write into the run's copy of
    tests/ (RUN/tests/data_vector/...);
  - the hybrid-emulator test and the FoM screens write into their own run
    folders (RUN/e5_<probe>, RUN/fom_<probe>); RUN/tests holds only the
    copies published before the run, until publish_run.sh copies the new
    ones. These tables therefore read RUN/e5_<probe> and RUN/fom_<probe>,
    never the published copies.

A missing record or field raises an error that names the file and the
field: a table is never filled with a guessed value.
"""

import ast
import math
import re

from shared_test_units.emulator import EMULATOR_BOX_CAPS
from shared_test_units.emulator import EMULATOR_OMEGABH2_BOUND
from shared_test_units.readme_format import dchi2_text, markdown_table, with_count
from shared_test_units.readme_format import setting_text as decimal_setting_text
from shared_test_units.readme_records import (
    EXAMPLE_YAMLS,
    example_settings,
    read_json,
    read_text,
)

# The two probes of the w0wa, hybrid-emulator and FoM checks, with the
# names the README rows give them.
PROBES = ("shear", "3x2pt")
PROBE_TITLES = {"shear": "Cosmic shear", "3x2pt": "3×2pt"}


# ------------------------------------------------------------------------------
# Record reading
# ------------------------------------------------------------------------------

def field(mapping, key, where):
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
    becomes "8.7×10⁻³%".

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


def scan_rows(scan, path):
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


def selected_description(scan, path):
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

    three = three_text(field(scan, "three", path))
    if "candidates" == section:
        return {"base": "integration " + integration_text(integration),
                "cap": None}
    if "combined" == section:
        return {"base": f"{three} and integration "
                        f"{integration_text(integration)}", "cap": None}
    if "nonlimber_combined" == section:
        return {"base": f"{three} and integration "
                        f"{integration_text(integration)}",
                "cap": field(row, "cap", f"{path} row {index}")}
    raise ValueError(f"{path}: the selected row {label!r} is in the section "
                     f"{section!r}. Expected grid, combined or "
                     f"non-Limber combined rows")


def mcmc_grid_row(scan, path):
    """Find the scan grid row at the recorded MCMC integration controls.

    Arguments:
      scan = the postprocessing scan record.
      path = its file, for errors.

    Returns:
      (row, integration), with integration in the record's key order.

    Raises:
      KeyError or ValueError naming a missing control or grid row.
    """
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
    mcmc = field(scan, "mcmc_controls", path)
    reference = field(scan, name, path)
    if field(reference, "camb", f"{path} {name}") != field(mcmc, "camb",
                                                          f"{path} mcmc_controls"):
        raise ValueError(f"{path}: {name} changes CAMB; Table 19 states CAMB "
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
      `accuracyboost` 3, ...; for 3×2pt also `lmax_nonlimber` 800 with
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

    # the keys both probes raise to the same value, then the 3×2pt extras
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
        parts = []
        for key, value in three.items():
            parts.append(f"{key}={value}")
        control = "+".join(parts)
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
            cells.append(with_count(max(stability), failures))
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
    ("CAMB `k_per_logint`", "camb", "k_per_logint", PROBES),
    ("CAMB `kmax`", "camb", "kmax", PROBES),
    "**3×2pt only**",
    ("`integration_accuracy_gs`", "likelihood", "integration_accuracy_gs", ("3x2pt",)),
    ("`integration_accuracy_gg`", "likelihood", "integration_accuracy_gg", ("3x2pt",)),
    ("`lmax_nonlimber`", "likelihood", "lmax_nonlimber", ("3x2pt",)),
    ("`nonlimber_tolerance_gg`", "likelihood", "nonlimber_tolerance_gg", ("3x2pt",)),
    ("`nonlimber_tolerance_gs`", "likelihood", "nonlimber_tolerance_gs", ("3x2pt",)),
)


def ladder_settings(result, path):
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
    candidates = field(result, "candidate_settings", path)
    settings = {}
    previous = None
    for name, _ in LADDER:
        if "finer" == name:
            settings[name] = field(result, "finer_setting", path)
        elif name in candidates:
            settings[name] = candidates[name]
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
    Columns: the ΛCDM setting, the four candidates and the reference. A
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
    width = 1 + len(LADDER)
    rows = []
    for entry in SCAN_SETTING_ROWS:
        if isinstance(entry, str):
            rows.append([entry] + [""] * (width - 1))
            continue
        label, block, key, probes = entry
        cells = [label]
        for name, _ in LADDER:
            texts = []
            for probe in probes:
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
    for _, title in LADDER:
        header.append(title)
    align = ["left"] * width
    table = markdown_table(header=header, align=align, rows=rows)
    # markdown_table aligns left or right; the README centers the values
    # of this table, so the separator line is rewritten
    lines = table.split("\n")
    lines[1] = "| --- |" + " :---: |" * len(LADDER)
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
        if field(result, "base", path) == name:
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

        rows.append([PROBE_TITLES[probe], setting, dchi2_text(max(focused)),
                     with_count(max(scores), failures)])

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
      text such as "10 (×2)" or "10 (1, 2, 2)".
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
            for key in ("AccuracyBoost", "k_per_logint", "kmax"):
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
              "CAMB<br>`AccuracyBoost`<br>`k_per_logint`<br>`kmax`", "Non-Limber cap",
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
                     dchi2_text(max(stability))])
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


def emul2_summary(records, relative):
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
    setting has no previous one ("—"). The bold row is the "# selected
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
                cells.append("—")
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
    entries.sort(key=lambda entry: entry[:2])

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

# The 3×2pt column comes first when the probes have different controls.
FISHER_PROBES = ("3x2pt", "shear")


def example_controls(
    records,  # lookup of the working Evaluate inputs
    likelihoods,  # required component name for each probe
):
    """Read the controls for the MCMC column of the Fisher summary."""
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


def probes_text(controls, key):
    """Return one control of both examples: one value, or both when they differ.

    Arguments:
      controls = the example_controls dictionary.
      key      = the control.

    Returns:
      the text, for example "1" or "3×2pt 1; shear 2".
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
