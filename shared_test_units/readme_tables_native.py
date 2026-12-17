"""Rebuild native accuracy and recommended settings tables from run records.

The tables cover recommended MCMC and post settings, native integration
scores, N-random-models settings and distances, raised settings, and the
postprocessing cost search. Drivers select the corresponding layout and
provide the expected likelihood names explicitly.

Each function takes records, a function that maps a path relative to the
run (for example "data_vector/figures/native_integration_selection.txt")
to the absolute path of an existing file; it looks under RUN/tests first,
then under RUN. Each function returns the markdown table (header,
separator, rows) without its caption.

Every number of a table comes from a record. A missing record or field
stops the function with an error that names the file and the field; no
value is ever guessed. Scores use the shared notation of readme_format.
"""

import ast
import copy
import json
import math
import re

import numpy as np

from shared_test_units.readme_format import LIMIT, dchi2_text, markdown_table, setting_text
from shared_test_units.readme_records import EXAMPLE_YAMLS, example_settings, read_json
from shared_test_units.readme_tables_w0wa_fom import read_fom_ladder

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


def texts_after(texts, prefix):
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


def one_text_after(texts, prefix, path):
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


def one_match(pattern, texts, path):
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


def to_number(value, where):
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


def setting_tuple(text, where):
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


def setting_pairs(text, where):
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


def setting_value(setting, block, key, where):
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


def field(data, keys, path):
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


def focused_selection(records, probe):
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
    broad = native_selection(records)
    post = native_post_row(broad)
    focused = []
    for probe in ("shear", "3x2pt"):
        focused.append(focused_selection(records=records, probe=probe))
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
        rows.append([f"`{key}`", setting_text(mcmc[index]),
                     setting_text(post["setting"][index]),
                     setting_text(broad["reference"][index]),
                     setting_text(broad["finer"][index])])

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
    data = native_records(records)
    broad = data["broad"]
    post = data["post"]
    mcmc = data["mcmc"]
    rows = []
    for index, key in enumerate(NATIVE_KEYS):
        rows.append([f"`{key}`", setting_text(mcmc[index]),
                     setting_text(post["setting"][index]),
                     setting_text(broad["reference"][index]),
                     setting_text(broad["finer"][index])])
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
        post_text = dchi2_text(max(post_focused))
    rows.append([f"Largest Δχ², {counts.pop()} focused points",
                 dchi2_text(max(mcmc_focused)), post_text, "–",
                 dchi2_text(max(finer_focused))])
    rows.append([f"Largest Δχ², {broad['points']} broad points",
                 dchi2_text(max(data["mcmc_row"]["scores"].values())),
                 dchi2_text(max(post["scores"].values())), "–",
                 dchi2_text(max(broad["finer_distance"].values()))])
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
    post_name = field(data=data, keys=("native_scan_choice", "case_name"), path=path)
    raised_name = field(data=data, keys=("native_scan_choice", "high_controls_case_name"),
                        path=path)
    results = field(data=data, keys=("results",), path=path)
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
    refinement = field(data=data, keys=("reference_refinement",), path=path)
    factor = field(data=refinement, keys=("local_factor",), path=f"{path} reference_refinement")
    finer_factor = field(data=refinement, keys=("finer_local_factor",),
                         path=f"{path} reference_refinement")
    level = field(data=results, keys=("reference", "actual_controls", "integration_accuracy"),
                  path=f"{path} results")
    wall = field(data=results, keys=("reference", "mean_wall_seconds"), path=f"{path} results")
    cosmolike = field(data=results, keys=("reference", "mean_likelihood_seconds"),
                      path=f"{path} results")

    rows = []
    for name, entry in results.items():
        # the README label of each configuration
        if "ordinary" == name:
            label = "MCMC settings"
        elif "reference" == name:
            label = (f"reference (all raised, level {setting_text(level)}, "
                     f"×{setting_text(factor)})")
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
        delta = field(data=entry, keys=("delta_chi2",), path=f"{path} results.{name}")
        delta_finer = field(data=entry, keys=("delta_chi2_finer",), path=f"{path} results.{name}")
        entry_wall = field(data=entry, keys=("mean_wall_seconds",), path=f"{path} results.{name}")
        entry_cosmolike = field(data=entry, keys=("mean_likelihood_seconds",),
                                path=f"{path} results.{name}")
        rows.append([label, dchi2_text(delta), dchi2_text(delta_finer),
                     f"{100.0 * entry_wall / wall:.0f}%",
                     f"{100.0 * entry_cosmolike / cosmolike:.0f}%"])
    header = ["Configuration", f"Δχ² vs ×{setting_text(factor)} reference",
              f"Δχ² vs ×{setting_text(finer_factor)} finer reference", "Full time",
              "CosmoLike time"]
    return markdown_table(header=header, align=["left", "right", "right", "right", "right"],
                          rows=rows)


# ---- Table 16 ---------------------------------------------------------------

def nmodels_settings(records, nmodels_record=NMODELS_RECORD):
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


def effective_tolerance(tolerance, accuracyboost):
    """Return the non-Limber early-exit tolerance the code uses after the boost.

    The rule of nonlimber_tolerance_boosted in cosmolike/cosmo2D.c: above a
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


def radial_grid_factor(accuracyboost, nonlimber_accuracyboost):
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


def nmodels_cell(setting, key, where):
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
    text = setting_text(value)
    if "likelihood" != block:
        return text
    boost = setting_value(setting=setting, block="likelihood", key="accuracyboost", where=where)
    if name in ("nonlimber_tolerance_gg", "nonlimber_tolerance_gs") and 1.0 < boost and 0 < value:
        used = effective_tolerance(tolerance=value, accuracyboost=boost)
        return f"{text} ({setting_text(used)})"
    if "nonlimber_accuracyboost" == name:
        factor = radial_grid_factor(accuracyboost=boost, nonlimber_accuracyboost=value)
        if 1 < factor:
            return f"{text} (radial grid ×{factor})"
    return text


def table_nmodels_settings(records, *, likelihoods):
    """Table 16: the settings of the N-random-models check.

    Records (relative to the run):
      data_vector/figures/accuracy_nmodels75_example2_seed137.txt: the
        "ordinary setting" (MCMC, 3x2pt) and "pushed setting" (reference)
        comment lines.
      yamls/EXAMPLE_EVALUATE1.yaml: the cosmic shear MCMC settings; a cell
        whose shear value differs from the 3x2pt one shows both (the check
        itself runs only 3x2pt). The non-Limber rows show 3x2pt only.
      data_vector/figures/accuracy_diagnostic/diagnostic.json: the finer
        reference. It is derived: the reference with the three integration
        multipliers at reference_refinement.first_local_factor (the first
        refinement of the cost search, whose own reference it is); every
        other key the record reads back (results.reference.actual_controls)
        must equal the reference.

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

    # Step 1: the finer reference, from the cost search's first refinement
    data, cost_path, _, _ = cost_record(records)
    factor = field(data=data, keys=("reference_refinement", "first_local_factor"),
                   path=cost_path)
    finer = {"likelihood": dict(reference["likelihood"]), "camb": dict(reference["camb"])}
    for key in NATIVE_KEYS[1:]:
        finer["likelihood"][key] = float(factor)
    readback = field(data=data, keys=("results", "reference", "actual_controls"),
                     path=cost_path)
    # the read-back controls name CAMB's kmax "requested_kmax"
    checks = {"AccuracyBoost": ("camb", "AccuracyBoost"),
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
                             "it is not the finer reference of Table 16")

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
        ("`k_per_logint` (CAMB)", ("camb", "k_per_logint"), True),
        ("`kmax` (CAMB)", ("camb", "kmax"), True),
    ]
    sources = {"mcmc": (mcmc, path), "reference": (reference, path),
               "finer": (finer, f"{path} with the multipliers of {cost_path}"),
               "shear": (shear, records(EXAMPLE_YAMLS["shear"]))}
    rows = []
    for label, key, shear_reads in layout:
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
    return markdown_table(header=["Setting", "MCMC value", "Reference", "Finer reference"],
                          align=["left", "left", "left", "left"], rows=rows)


def table_nmodels_results(records, *, nmodels_record=NMODELS_RECORD):
    """Return the largest N-models distance for each recorded point group.

    Arguments:
      records        = the record lookup.
      nmodels_record = the relative path of the point record.

    Returns:
      A markdown table with counts, maximum distances and failure counts.

    Raises:
      ValueError when required columns or point groups are missing.
    """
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
    ("`k_per_logint` (CAMB)", "camb", "k_per_logint"),
    ("`kmax` (CAMB)", "camb", "kmax"),
)


def table_raised_settings(records, *, nmodels_record=NMODELS_RECORD):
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
        cells = [label]
        for kind in ("ordinary", "pushed"):
            value = setting_value(setting=settings[kind], block=block, key=key,
                                  where=f"{path} {kind} setting")
            cells.append(setting_text(value))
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


def cost_case_passes(data, name, path):
    """Return whether a cost case passes against both recorded references.

    Arguments:
      data = the cost record.
      name = the case name in the results section.
      path = the record path, used in errors.

    Returns:
      True when both distances are below the record's limit.
    """
    limit = field(data=data, keys=("limit",), path=path)
    for distance in ("delta_chi2", "delta_chi2_finer"):
        value = field(data=data, keys=("results", name, distance), path=path)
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
    data, cost_path, post_name, raised_name = cost
    chosen = field(data=data, keys=("native_scan_choice", "setting"), path=cost_path)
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
    overrides = field(data=data, keys=("case_overrides", case), path=cost_path)
    for block in ("likelihood", "camb"):
        for key, value in overrides.get(block, {}).items():
            if key in NATIVE_KEYS:
                continue
            current = setting[block].get(key)
            if current is not None and float(current) > float(value):
                continue
            setting[block][key] = value
    return setting, case, unselected


def w0wa_post(records, probe, mcmc, rows=TABLE1_ROWS):
    """Return the w0waCDM post setting of one probe and its time ratios.

    Records: data_vector/w0wa_accuracy/<probe>/table1_postprocessing.txt
    (the likelihood keys that differ from the MCMC setting, the CAMB keys
    and the time ratios over the MCMC setting) and .../results.json (the
    w0wa MCMC setting, candidate_settings.base, which must equal the MCMC
    column in every Table 1 key).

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
    base = field(data=results, keys=("candidate_settings", "base"), path=results_path)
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


def fisher_setting(records, probe, mcmc, read_radial):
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


def check_rows(mcmc, post, probe, column, rows=TABLE1_ROWS):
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


def lcdm_time_texts(cost, case):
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
        texts.append(ratio_text(post_time / mcmc_time))
    return tuple(texts)


def w0wa_scan_post(records, probe, mcmc, rows):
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
    from shared_test_units import readme_tables_w0wa_fom as w0wa_fom

    scan, scan_path = w0wa_fom.read_json(
        records, f"data_vector/w0wa_accuracy/{probe}/cosmolike_postprocessing.json")
    results, results_path = w0wa_fom.read_json(
        records, f"data_vector/w0wa_accuracy/{probe}/results.json")
    scan_rows = w0wa_fom.scan_rows(scan, scan_path)
    selected_row = scan_rows[w0wa_fom.field(scan, "post", scan_path)][1]
    mcmc_row, _ = w0wa_fom.mcmc_grid_row(scan=scan, path=scan_path)
    post_controls = w0wa_fom.field(scan, "post_controls", scan_path)["likelihood"]
    candidate = w0wa_fom.field(results, "post", results_path)
    candidate_settings = results["candidate_settings"][candidate]
    setting = {"likelihood": dict(mcmc["likelihood"]), "camb": dict(mcmc["camb"])}
    for _, block, key in rows:
        if block == "likelihood" and key != "kmax_boltzmann":
            setting["likelihood"][key] = w0wa_fom.field(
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
            lcdm_times = lcdm_time_texts(cost=cost, case=case)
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
            row.append(setting_text(value))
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
        results = json.load(stream)["results"]
    # The two time columns divide by different reference times:
    #   - Full time: the mean wall time of one evaluation (CAMB + CosmoLike)
    #     over the reference's wall time;
    #   - CosmoLike time: the mean CosmoLike time over the reference's
    #     CosmoLike time.
    # The two percentages are not on one scale, so their difference is
    # not the share of CAMB.
    wall = results["reference"]["mean_wall_seconds"]
    native = results["reference"]["mean_likelihood_seconds"]
    print("| Configuration | Δχ² vs ×4 reference | Δχ² vs ×8 finer reference "
          "| Full time | CosmoLike time |")
    print("| --- | ---: | ---: | ---: | ---: |")
    # the rows in the record's order: MCMC settings, the postprocessing
    # integration setting alone, the single raises, all raised, reference
    for name, entry in results.items():
        text = cost_diagnostic_label(name)
        if text is None:
            continue
        # each time as a percentage of the same time of the reference
        print(f"| {text} | {entry['delta_chi2']:.3g} | {entry['delta_chi2_finer']:.3g} "
              f"| {100 * entry['mean_wall_seconds'] / wall:.0f}% "
              f"| {100 * entry['mean_likelihood_seconds'] / native:.0f}% |")
