"""Rebuild non-Limber tables from one survey's data-vector test records.

The project declares its record paths and the tables in its guide.
The formatters read settings and measurements from the run.

Terms used below:

  record     = a text, JSON or npz file a test script writes, for example
               figures/nonlimber_settings_scan.txt. Every number of a table
               comes from a record; no function stores a result.
  focused    = the 25 points drawn close to the fiducial; they decide the
               MCMC setting.
  broad      = the points drawn over the whole prior; "held" points are
               extra broad points that only check a decision. Together they
               decide the postprocessing ("post") setting.
  delta chi2 = (d_a - d_b)^T C^-1 (d_a - d_b), the distance between two
               predictions d_a and d_b in units of the survey covariance C;
               a setting passes when it stays below 0.2.
  cap        = lmax_nonlimber, the largest multipole of the non-Limber
               calculation; the README writes it as ell_max.

Every table function takes one argument, records: a function that turns a
record path relative to the run's tests folder (for example
"data_vector/figures/nonlimber_boost_scan.txt") into the absolute path of
an existing file. A function raises a clear error naming the record and
the field when something it needs is missing; it never fills a cell with
a guess. Numbers are written with readme_format, so a value has the same
notation in every table of every project.

Usage, from a script that binds records to a run folder:

    text = table_settings_scan(records=records)
    print(text)
"""

import os
import re

import numpy as np

from shared_test_units.nonlimber_bias import COMPARE_MODES
from shared_test_units.nonlimber_bias import FISHER_ACCURACYBOOST
from shared_test_units.nonlimber_bias import RADIAL_FACTOR
from shared_test_units.nonlimber_bias import RADIAL_MODES
from shared_test_units.nonlimber_bias import STUDY_TOLERANCES
from shared_test_units.nonlimber_bias import SVD_RANKS
from shared_test_units.readme_records import read_example, read_json, read_text
from shared_test_units.readme_format import setting_text
from shared_test_units.readme_format import dchi2_text
from shared_test_units.readme_format import markdown_table
from shared_test_units.readme_format import row_text
from shared_test_units.readme_format import with_count
from shared_test_units.suites import NONLIMBER_ENDPOINT_ENGINES
from shared_test_units.suites import NONLIMBER_ENDPOINT_GS_OVERRIDES
from shared_test_units.suites import NONLIMBER_ENDPOINT_OVERRIDES
from shared_test_units.suites import NONLIMBER_ENDPOINT_STEPS

# The records, relative to the run's tests folder (records() also looks
# under the run folder itself). The figures/ copies are the published ones.
SETTINGS_FOCUSED = "data_vector/figures/nonlimber_settings_scan_focused.txt"
SETTINGS_BROAD = "data_vector/figures/nonlimber_settings_scan.txt"
LIMBER_FOCUSED = "data_vector/figures/nonlimber_limber_scan_focused.txt"
LIMBER_BROAD = "data_vector/figures/nonlimber_limber_scan.txt"
JOINT_RECORD = "data_vector/figures/nonlimber_cap_reference.json"
BOOST_FOCUSED = "data_vector/figures/nonlimber_boost_scan_focused.txt"
BOOST_BROAD = "data_vector/figures/nonlimber_boost_scan.txt"
# The pytest log of the run; it lies under the run folder, not under tests/.
PYTEST_LOG = "logs/fiducial_pytest.log"

# The cell of a comparison that does not exist (a setting against itself).
NO_VALUE = "–"

# The title of a group column in the scan records: "<group>: max / median
# / >= 0.2", one column per group of points (focused, drawn or held).
GROUP_COLUMN_END = ": max / median / >= 0.2"

# The keys of one evaluated setting in the joint-refinement record.
JOINT_SETTING_KEYS = (
    "level",
    "cap",
    "gg_tol",
    "gs_tol",
    "boost",
)

# The radial-node rule of the boost scan, as its record states it. Table 11
# computes the node counts with this rule, so a record that states another
# rule must stop the table instead of giving wrong counts.
RADIAL_NODES_RULE = ("NL_Nchi = 511 m + 1 with m = accuracyboost x boost rounded "
                     "up to a power of two")

# Escape sequences that color the pytest output ("\x1b[32m" and so on);
# they are removed before a log line is read.
COLOR_CODES = re.compile(r"\x1b\[[0-9;]*m")


# ---- reading the records ----------------------------------------------------


def header_text(
    lines,  # the record lines
    prefix,  # the start of the wanted comment line, without the "# "
    path,  # the record path, for the error message
):
    """Return the text after prefix on the one comment line that starts with it.

    The scan records state their facts on comment lines such as
    "# selected MCMC setting: lmax_nonlimber 225, ...". A fact must appear
    once: zero lines means the record comes from another producer version,
    and with two lines the table would depend on which one is read.

    Arguments:
      lines  = the record lines.
      prefix = the start of the line after "# ", for example
               "selected MCMC setting: ".
      path   = the record path.

    Returns:
      the rest of the line, stripped.

    Raises:
      ValueError when not exactly one line starts with "# " + prefix.
    """
    start = "# " + prefix
    found = []
    for line in lines:
        if line.startswith(start):
            found.append(line[len(start):].strip())
    if 1 != len(found):
        raise ValueError(f"{path}: {len(found)} lines start with {start!r}; the "
                         "table needs exactly one. Check that the record comes "
                         "from the current version of its producer script.")
    return found[0]


def parse_settings(
    text,  # e.g. "lmax_nonlimber 225, nonlimber_tolerance_gs 0.0002"
    path,  # the record path, for the error message
):
    """Return the settings of a "key value, key value" text as strings.

    The values stay the record's own text ("0.0002", not 2e-04), so the
    README shows a setting as the likelihood yaml writes it.

    Arguments:
      text = the comma-separated "key value" pairs.
      path = the record path.

    Returns:
      {key: value text}.

    Raises:
      ValueError when a part is not one key and one value, or a key repeats.
    """
    settings = {}
    for part in text.split(","):
        words = part.split()
        if 2 != len(words):
            raise ValueError(f"{path}: cannot read the setting {part!r} of {text!r}; "
                             "each part must be '<key> <value>'")
        if words[0] in settings:
            raise ValueError(f"{path}: the key {words[0]} appears twice in {text!r}")
        settings[words[0]] = words[1]
    return settings


def selected_settings(
    lines,  # the record lines
    prefix,  # "selected MCMC setting: " or "selected postprocessing setting: "
    path,  # the record path, for the error message
):
    """Return the settings a scan record selects, as {key: value text}.

    Arguments:
      lines  = the record lines.
      prefix = the start of the selection line after "# ".
      path   = the record path.

    Returns:
      {key: value text}, the return value of parse_settings.
    """
    text = header_text(
        lines=lines,
        prefix=prefix,
        path=path,
    )
    return parse_settings(
        text=text,
        path=path,
    )


def require_keys(
    entry,  # a dict of a record: parsed settings, a table row or JSON
    keys,  # the keys the table reads from it
    name,  # what the entry is, for the error message
    path,  # the record path, for the error message
):
    """Check that a dict of a record holds every key the table reads.

    The tables read each record dict right after this check, so a record
    of an older or newer producer fails here, with the record and the
    missing keys named, and not later with a bare KeyError.

    Arguments:
      entry = the dict.
      keys  = the keys read from it.
      name  = what the dict is, e.g. "the selected MCMC setting".
      path  = the record path.

    Returns:
      entry, unchanged.

    Raises:
      KeyError naming the record, the dict and every missing key.
    """
    if not isinstance(entry, dict):
        raise KeyError(f"{path}: {name} is not a key-value entry but {entry!r}")
    missing = []
    for key in keys:
        if key not in entry:
            missing.append(key)
    if 0 < len(missing):
        raise KeyError(f"{path}: {name} has no {', '.join(missing)}; it has "
                       f"{', '.join(map(str, entry))}. Check that the record comes "
                       "from the current version of its producer.")
    return entry


def json_field(
    record,  # the loaded JSON record
    keys,  # the nested keys, outermost first
    path,  # the record path, for the error message
):
    """Return a nested field of a JSON record.

    Arguments:
      record = the loaded JSON record.
      keys   = the nested keys, for example ("settings", "candidate").
      path   = the record path.

    Returns:
      the field value.

    Raises:
      KeyError naming the record and the first missing key.
    """
    value = record
    walked = []
    for key in keys:
        walked.append(str(key))
        if not isinstance(value, dict) or key not in value:
            raise KeyError(f"{path}: the record has no field {'.'.join(walked)}; "
                           "check that it comes from the current producer")
        value = value[key]
    return value


def cells_of(line):
    """Return the stripped cells of a markdown table line "| a | b |".

    Arguments:
      line = the table line.

    Returns:
      list of cell texts, without the empty pieces outside the outer bars.
    """
    # split("|") gives an empty piece before the first bar and after the
    # last one; [1:-1] drops those two pieces
    pieces = line.strip().split("|")[1:-1]
    return [piece.strip() for piece in pieces]


def record_table(
    lines,  # the record lines
    first_title,  # the title of the first column, e.g. "cap"
    columns,  # the column titles the caller reads
    path,  # the record path, for the error message
):
    """Return the rows of the one markdown table whose first title is first_title.

    Arguments:
      lines       = the record lines.
      first_title = the title of its first column.
      columns     = the titles the caller reads; each must be in the header.
      path        = the record path.

    Returns:
      list of {column title: cell text}, in record order.

    Raises:
      ValueError when no table or several tables start with that title, or
      when a row has another number of cells than the header; KeyError
      when the header lacks one of columns.
    """
    starts = []
    for index in range(len(lines)):
        if lines[index].startswith(f"| {first_title} |"):
            starts.append(index)
    if 1 != len(starts):
        raise ValueError(f"{path}: {len(starts)} tables start with the column "
                         f"{first_title!r}; the table needs exactly one")
    titles = cells_of(lines[starts[0]])
    missing = []
    for title in columns:
        if title not in titles:
            missing.append(title)
    if 0 < len(missing):
        raise KeyError(f"{path}: the table of {first_title!r} has no column "
                       f"{missing}; its columns are {titles}")
    rows = []
    # the line after the header is the separator "|---|---|"; the rows
    # follow until the first line that is not a table line
    index = starts[0] + 2
    while index < len(lines) and lines[index].startswith("|"):
        cells = cells_of(lines[index])
        if len(cells) != len(titles):
            raise ValueError(f"{path}: the row {lines[index]!r} has {len(cells)} "
                             f"cells; its header {titles} has {len(titles)}")
        row = {}
        for position in range(len(titles)):
            row[titles[position]] = cells[position]
        rows.append(row)
        index += 1
    if 0 == len(rows):
        raise ValueError(f"{path}: the table of {first_title!r} has no rows")
    return rows


def group_cell(
    cell,  # e.g. "0.0392 / 0.0197 / 0 of 25" or "no held points"
    path,  # the record path, for the error message
):
    """Read a group cell "max / median / N of M" of a scan record.

    Arguments:
      cell = the cell text.
      path = the record path.

    Returns:
      (largest delta chi2, points at or above 0.2, points of the group),
      or None for a group without points ("no held points").

    Raises:
      ValueError when the cell has another form.
    """
    if cell.startswith("no ") and cell.endswith(" points"):
        return None
    match = re.match(r"^(\S+) / (\S+) / (\d+) of (\d+)$", cell)
    if match is None:
        raise ValueError(f"{path}: cannot read the group cell {cell!r}; the form "
                         "is 'max / median / N of M'")
    largest = float(match.group(1))
    above = int(match.group(3))
    total = int(match.group(4))
    return largest, above, total


def row_maximum_and_count(
    row,  # {column title: cell text} of a scan record table
    path,  # the record path, for the error message
):
    """Return the largest delta chi2 of a scan row and its points at or above 0.2.

    The largest value is the "all: max" cell; the count adds the counts of
    every group column (focused, or drawn and held).

    Arguments:
      row  = one row of a settings-scan or boost-scan record table.
      path = the record path.

    Returns:
      (largest delta chi2, number of points at or above 0.2).

    Raises:
      KeyError when the row has no "all: max" cell; ValueError when it has
      no group column.
    """
    require_keys(
        entry=row,
        keys=("all: max",),
        name="the scan table row",
        path=path,
    )
    largest = float(row["all: max"])
    count = 0
    groups = 0
    for title in row:
        if title.endswith(GROUP_COLUMN_END):
            parsed = group_cell(cell=row[title], path=path)
            if parsed is not None:
                count += parsed[1]
                groups += 1
    if 0 == groups:
        raise ValueError(f"{path}: the row {row} has no group column ending in "
                         f"{GROUP_COLUMN_END!r}")
    return largest, count


def point_counts(
    lines,  # the record lines
    path,  # the record path, for the error message
):
    """Return the point counts from the "# points:" line of a scan record.

    Arguments:
      lines = the record lines.
      path  = the record path.

    Returns:
      (all points, held points among them).

    Raises:
      ValueError when the line does not end with "N points: A drawn, B held".
    """
    text = header_text(
        lines=lines,
        prefix="points: ",
        path=path,
    )
    match = re.search(r"(\d+) points: (\d+) drawn, (\d+) held$", text)
    if match is None:
        raise ValueError(f"{path}: cannot read the point counts of {text!r}; the line "
                         "must end with 'N points: A drawn, B held'")
    total = int(match.group(1))
    held = int(match.group(3))
    return total, held


def points_label(
    total,  # the number of points
    held,  # the number of held points among them
    focused,  # True for the focused points
):
    """Return the README name of a point sample, e.g. "50 broad and held".

    Arguments:
      total   = the number of points.
      held    = the number of held points among them.
      focused = True for the focused points.

    Returns:
      "N focused", "N broad and held" or "N broad".
    """
    if focused:
        return f"{total} focused"
    if 0 < held:
        return f"{total} broad and held"
    return f"{total} broad"


def record_points_label(
    lines,  # the record lines
    path,  # the record path, for the error message
    focused,  # True for a focused record
):
    """Return the README name of the points of a scan record.

    Arguments:
      lines   = the record lines.
      path    = the record path.
      focused = True for a focused record.

    Returns:
      the return value of points_label for the record's "# points:" line.
    """
    total, held = point_counts(
        lines=lines,
        path=path,
    )
    return points_label(
        total=total,
        held=held,
        focused=focused,
    )


def lmax_text(cap):
    """Return the README math of a cap.

    Arguments:
      cap = the cap, a number or its text.

    Returns:
      the inline math, e.g. "$`\\ell_{\\max}=225`$".
    """
    return f"$`\\ell_{{\\max}}={cap}`$"


# ---- Table 3: the recommended non-Limber settings ---------------------------


# The rows of Table 3: (likelihood key, what it controls, where it is
# tested). The order and the texts are the README's; the values come from
# the records.
RECOMMENDED_ROWS = (
    (
        "adopt_limber_gs",
        "galaxy–galaxy lensing: Limber everywhere (1) or FKEM until the switch (0)",
        "[Limber at every multipole](#nonlimber_fiducial)",
    ),
    (
        "adopt_limber_gg",
        "clustering: Limber everywhere (1) or FKEM until the switch (0)",
        "[Limber at every multipole](#nonlimber_fiducial)",
    ),
    (
        "lmax_nonlimber",
        "highest multipole of the non-Limber calculation",
        "[Transition](#nonlimber_projection)",
    ),
    (
        "nonlimber_tolerance_gg",
        "early exit of clustering",
        "[Transition](#nonlimber_projection)",
    ),
    (
        "nonlimber_tolerance_gs",
        "early exit of galaxy–galaxy lensing",
        "[Transition](#nonlimber_projection)",
    ),
    (
        "nonlimber_lowrank_gg",
        "clustering engine: FKEM (0) or low-rank SVD (1)",
        "[Low-rank clustering](#nonlimber_lowrank)",
    ),
    (
        "nonlimber_accuracyboost",
        "radial grid density",
        "[Radial grid density](#nonlimber_density)",
    ),
    (
        "nonlimber_zmax",
        "radial grid end (redshift)",
        None,  # built from the endpoint value, which the record gives
    ),
)
# The selections of Table 3: (focused record, broad record, the keys its
# "selected" lines give).
RECOMMENDED_SOURCES = (
    (
        LIMBER_FOCUSED,
        LIMBER_BROAD,
        ("adopt_limber_gs", "adopt_limber_gg"),
    ),
    (
        SETTINGS_FOCUSED,
        SETTINGS_BROAD,
        ("lmax_nonlimber", "nonlimber_tolerance_gg", "nonlimber_tolerance_gs"),
    ),
    (
        BOOST_FOCUSED,
        BOOST_BROAD,
        ("nonlimber_accuracyboost",),
    ),
)
# The two keys that no test selects: the boost-scan record reads them back
# from the example, and the same value serves MCMC and postprocessing.
UNSELECTED_KEYS = (
    "nonlimber_lowrank_gg",
    "nonlimber_zmax",
)


def add_settings(
    target,  # {key: value text} being filled
    source,  # {key: value text} from one record line
    keys,  # the keys to copy
    path,  # the record path, for the error message
):
    """Copy some keys of a parsed settings line into target.

    Arguments:
      target = the dict being filled; changed in place.
      source = the parsed settings of one record line.
      keys   = the keys to copy.
      path   = the record of source.

    Returns:
      nothing; target holds the copied keys.

    Raises:
      KeyError when source lacks a key; ValueError when target already
      holds one, because two records would then claim the same cell.
    """
    require_keys(
        entry=source,
        keys=keys,
        name="the settings line",
        path=path,
    )
    for key in keys:
        if key in target:
            raise ValueError(f"{path}: {key} was already read from another record")
        target[key] = source[key]


NONLIMBER_ROWS = (
    ("Galaxy–galaxy lensing", "adopt_limber_gs"),
    ("Galaxy clustering", "adopt_limber_gg"),
    ("FKEM cap", "lmax_nonlimber"),
    ("Clustering engine", "nonlimber_lowrank_gg"),
    ("Radial grid boost", "nonlimber_accuracyboost"),
    ("Radial grid end (redshift)", "nonlimber_zmax"),
)

# The README name of each nonlimber_lowrank_gg value.
CLUSTERING_ENGINES = {0: "FKEM", 1: "low-rank SVD"}


def table_nonlimber_defaults(
    records,  # lookup of the files in this run
    *,
    likelihoods,  # expected likelihood names keyed by probe
    heading,  # column title used by this survey
):
    """Show the non-Limber controls of the working 3×2pt example.

    The likelihood must match the declared probe. Every key is required
    so that an omitted switch cannot look like a measured choice.
    """
    data, path = read_example(
        records=records,
        probe="3x2pt",
        likelihoods=likelihoods,
    )
    block = data["likelihood"][likelihoods["3x2pt"]]
    rows = []
    for observable, key in NONLIMBER_ROWS:
        if key not in block:
            raise ValueError(f"{path}: missing non-Limber control {key}")
        value = block[key]
        cell = f"`{setting_text(value)}`"
        if key == "nonlimber_lowrank_gg":
            if value not in CLUSTERING_ENGINES:
                raise ValueError(f"{path}: invalid {key}={value}. Expected 0 or 1.")
            cell += f" ({CLUSTERING_ENGINES[value]})"
        rows.append([observable, f"`{key}`", cell])
    return markdown_table(
        header=["Observable", "Setting", heading],
        align=["left", "left", "left"],
        rows=rows,
    )


def table_recommended_nonlimber(records):
    """Return Table 3, the recommended non-Limber settings for MCMC and post.

    Records read (the MCMC column from the focused records, the Post column
    from the broad records):
      - nonlimber_limber_scan_focused.txt / nonlimber_limber_scan.txt: the
        lines "selected MCMC setting:" / "selected postprocessing setting:"
        give adopt_limber_gs and adopt_limber_gg;
      - nonlimber_settings_scan_focused.txt / nonlimber_settings_scan.txt:
        the same lines give lmax_nonlimber and the two tolerances;
      - nonlimber_boost_scan_focused.txt / nonlimber_boost_scan.txt: the
        same lines give nonlimber_accuracyboost.
    No test selects nonlimber_lowrank_gg and nonlimber_zmax: both columns
    show the value the focused boost scan read back from the example (its
    line "likelihood, shared by every row but for the boost:").

    Rows: one per likelihood key, in the README order. Columns: the key,
    what it controls, the MCMC value, the post value, the subsection that
    tests it (the nonlimber_zmax row names the endpoint value).

    Arguments:
      records = function(relative) -> absolute path of an existing file;
                relative is looked up under RUN/tests first, then under RUN.

    Returns:
      the markdown table text (header, separator, rows), no caption.

    Raises:
      ValueError or KeyError naming the record and the missing line or key.
    """
    mcmc = {}
    post = {}
    # Step 1: the selections, one pair of records per check.
    for focused_name, broad_name, keys in RECOMMENDED_SOURCES:
        focused, focused_path = read_text(
            records=records,
            relative=focused_name,
        )
        broad, broad_path = read_text(
            records=records,
            relative=broad_name,
        )
        mcmc_setting = selected_settings(
            lines=focused,
            prefix="selected MCMC setting: ",
            path=focused_path,
        )
        post_setting = selected_settings(
            lines=broad,
            prefix="selected postprocessing setting: ",
            path=broad_path,
        )
        add_settings(
            target=mcmc,
            source=mcmc_setting,
            keys=keys,
            path=focused_path,
        )
        add_settings(
            target=post,
            source=post_setting,
            keys=keys,
            path=broad_path,
        )
    # Step 2: the two keys no test selects, as the example ships them.
    boost, boost_path = read_text(
        records=records,
        relative=BOOST_FOCUSED,
    )
    example = selected_settings(
        lines=boost,
        prefix="likelihood, shared by every row but for the boost: ",
        path=boost_path,
    )
    add_settings(
        target=mcmc,
        source=example,
        keys=UNSELECTED_KEYS,
        path=boost_path,
    )
    add_settings(
        target=post,
        source=example,
        keys=UNSELECTED_KEYS,
        path=boost_path,
    )
    # Step 3: the rows.
    rows = []
    for key, controls, tested in RECOMMENDED_ROWS:
        if tested is None:
            tested = (f"behavior only, not the accuracy of {mcmc[key]}: "
                      "[Radial endpoint](#nonlimber_endpoint)")
        rows.append([
            f"`{key}`",
            controls,
            f"`{mcmc[key]}`",
            f"`{post[key]}`",
            tested,
        ])
    return markdown_table(
        header=["Setting", "What it controls", "MCMC", "Post", "Tested in"],
        align=["left", "left", "right", "right", "left"],
        rows=rows,
    )


# ---- Table 4: the settings of the quadratic-bias study and the endpoint test


# The early-exit tolerances; a run that sets both to 0 reads "both early
# exits off".
EARLY_EXIT_KEYS = ("nonlimber_tolerance_gg", "nonlimber_tolerance_gs")


def run_settings_text(settings):
    """Return the settings of one run as README text.

    Arguments:
      settings = {likelihood key: value}, in the order the text gives them.

    Returns:
      the text, for example "`lmax_nonlimber` 250, both early exits off,
      `nonlimber_lowrank_gg` 0": each key as "`key` value", except that
      both tolerances at 0 read "both early exits off" at the place of the
      first one.
    """
    exits_off = True
    for key in EARLY_EXIT_KEYS:
        if key not in settings or 0 != settings[key]:
            exits_off = False
    parts = []
    for key, value in settings.items():
        if exits_off and EARLY_EXIT_KEYS[0] == key:
            parts.append("both early exits off")
            continue
        if exits_off and key in EARLY_EXIT_KEYS:
            continue
        parts.append(f"`{key}` {setting_text(value)}")
    return ", ".join(parts)


def study_settings(
    cap,  # the non-Limber cap of the run
    mode,  # the study configuration: "fisher", "fkem" or a key of SVD_RANKS
):
    """Return the non-Limber settings of one quadratic-bias study run.

    The settings are those of BiasStudy.configuration: both caps at the
    run's cap, the tolerances of STUDY_TOLERANCES, and the engine
    int(mode in SVD_RANKS) with the SVD rank of the mode. FKEM ignores the
    rank, so an FKEM run leaves it out.

    Arguments:
      cap  = the cap, an int.
      mode = the configuration name.

    Returns:
      a dict {likelihood key: value} in README order.
    """
    settings = {
        "lmax_nonlimber": cap,
        "nonlimber_lowrank_lmax": cap,
    }
    for key, value in STUDY_TOLERANCES.items():
        settings[key] = value
    settings["nonlimber_lowrank_gg"] = int(mode in SVD_RANKS)
    if mode in SVD_RANKS:
        settings["nonlimber_lowrank_rank"] = SVD_RANKS[mode]
    return settings


def engine_label(mode):
    """Return the README name of the engine of a study configuration.

    Arguments:
      mode = "fisher", "fkem" or a key of SVD_RANKS.

    Returns:
      "FKEM" or "low-rank SVD".
    """
    return CLUSTERING_ENGINES[int(mode in SVD_RANKS)]


def table_check_settings(
    records,  # lookup of the files in this run
    *,
    study,  # the project's BiasStudy (its nonlimber_bias.study)
):
    """Return Table 4, the settings of the quadratic-bias study and the endpoint test.

    Rows, each one run of a check, in the order the check runs them:
      1. the Fisher matrix of the study's point draw (mode "fisher"): FKEM
         at the study cap, with accuracyboost FISHER_ACCURACYBOOST, the
         project's integration_accuracy (study.fisher_integration) and its
         CAMB settings (study.fisher_camb), when it sets any;
      2. the comparison: every engine of COMPARE_MODES at the study cap,
         then at each cap of study.compare_caps;
      3. the radial stage: every engine of RADIAL_MODES at the study cap,
         at the radial boost of the run's working 3×2pt example
         (study.radial when the example does not set it), then at
         RADIAL_FACTOR times that boost;
      4. the endpoint sequence checks (suites.py, nonlimber_endpoint_suite):
         one row per engine of NONLIMBER_ENDPOINT_ENGINES, with
         NONLIMBER_ENDPOINT_OVERRIDES and NONLIMBER_ENDPOINT_GS_OVERRIDES
         (Table 3 lists adopt_limber_gs, so the likelihood has galaxy–galaxy
         lensing), and the endpoints of NONLIMBER_ENDPOINT_STEPS.
    Columns: the check, the run, and the settings it sets.

    Arguments:
      records = function(relative) -> absolute path of an existing file;
                relative is looked up under RUN/tests first, then under RUN.
      study   = the project's BiasStudy.

    Returns:
      the markdown table text (header, separator, rows), no caption.

    Raises:
      ValueError or KeyError naming the record when the working example is
      missing or holds an invalid radial boost.
    """
    name = "Quadratic-bias study"
    rows = []

    # Step 1: the Fisher matrix of the point draw
    settings = study_settings(cap=study.cap, mode="fisher")
    settings["accuracyboost"] = FISHER_ACCURACYBOOST
    settings["integration_accuracy"] = study.fisher_integration
    text = run_settings_text(settings)
    if study.fisher_camb:
        for key, value in study.fisher_camb.items():
            text += f", CAMB `{key}` {setting_text(value)}"
    run = f"Fisher matrix of the point draw, {engine_label('fisher')}"
    rows.append([name, run, text])

    # Step 2: the comparison, the study cap first
    caps = [study.cap]
    for cap in study.compare_caps:
        caps.append(cap)
    for cap in caps:
        for mode in COMPARE_MODES:
            settings = study_settings(cap=cap, mode=mode)
            rows.append([name, f"comparison, {engine_label(mode)}",
                         run_settings_text(settings)])

    # Step 3: the radial stage, at the example's boost and at the higher one
    data, path = read_example(
        records=records,
        probe="3x2pt",
        likelihoods={"3x2pt": study.likelihood},
    )
    block = data["likelihood"][study.likelihood] or {}
    base = block.get("nonlimber_accuracyboost", study.radial)
    if isinstance(base, bool) or not isinstance(base, (int, float)) or base <= 0:
        raise ValueError(f"{path}: nonlimber_accuracyboost = {base!r}; expected "
                         "a positive number")
    for boost in (base, RADIAL_FACTOR * base):
        for mode in RADIAL_MODES:
            settings = study_settings(cap=study.cap, mode=mode)
            settings["nonlimber_accuracyboost"] = boost
            rows.append([name, f"radial stage, {engine_label(mode)}",
                         run_settings_text(settings)])

    # Step 4: the endpoint sequences, one per engine; the endpoint itself
    # moves through the steps, so it is written last as a sequence
    for engine in NONLIMBER_ENDPOINT_ENGINES:
        settings = {}
        for key, value in NONLIMBER_ENDPOINT_OVERRIDES.items():
            if "nonlimber_zmax" == key:
                continue
            # FKEM ignores the rank of the low-rank engine
            if "nonlimber_lowrank_rank" == key and 0 == engine:
                continue
            settings[key] = value
        for key, value in NONLIMBER_ENDPOINT_GS_OVERRIDES.items():
            settings[key] = value
        settings["nonlimber_lowrank_gg"] = engine
        steps = []
        for value in NONLIMBER_ENDPOINT_STEPS:
            steps.append(setting_text(value))
        start = setting_text(NONLIMBER_ENDPOINT_OVERRIDES["nonlimber_zmax"])
        text = (f"{run_settings_text(settings)}, `nonlimber_zmax` {start}, "
                f"then {', '.join(steps)} in turn")
        rows.append(["Endpoint test", f"sequence check, {CLUSTERING_ENGINES[engine]}",
                     text])

    return markdown_table(
        header=["Check", "Run", "Settings of the run"],
        align=["left", "left", "left"],
        rows=rows,
    )


# ---- Table 5: Limber at every multipole -------------------------------------


# The observables of Table 5: (the likelihood switch, the README label),
# in the README row order.
LIMBER_OBSERVABLES = (
    ("adopt_limber_gs", "Galaxy–galaxy lensing"),
    ("adopt_limber_gg", "Galaxy clustering"),
)


def limber_results(
    records,  # function(relative) -> absolute path of an existing record
    relative,  # LIMBER_FOCUSED or LIMBER_BROAD
    focused,  # True for the focused record
):
    """Read one Limber record: per switch, the largest delta chi2, the count
    at or above 0.2 and the decision.

    The largest value comes from the per-point table (four significant
    digits). The count and the decision come from the record's verdict
    line "<observable>: N of M points at or above 0.2; MCMC: ... (<key> 0)",
    where key 0 keeps the non-Limber calculation.

    Arguments:
      records  = function(relative) -> absolute path of an existing file.
      relative = the record.
      focused  = True for the focused record (the MCMC decision).

    Returns:
      (points label, {key: (largest, count, needed)}), needed True when the
      record keeps the non-Limber calculation (key 0).

    Raises:
      ValueError when a column or the verdict line of a switch is missing,
      or when the verdict counts another number of points than the record.
    """
    lines, path = read_text(
        records=records,
        relative=relative,
    )
    total, held = point_counts(
        lines=lines,
        path=path,
    )
    table = record_table(
        lines=lines,
        first_title="point",
        columns=(),
        path=path,
    )
    result = {}
    for key, unused_label in LIMBER_OBSERVABLES:
        # the per-point column of this switch: its title ends "(<key> 1)"
        titles = []
        for title in table[0]:
            if title.endswith(f"({key} 1)"):
                titles.append(title)
        if 1 != len(titles):
            raise ValueError(f"{path}: {len(titles)} columns end with '({key} 1)'; "
                             "the per-point table needs exactly one")
        largest = None
        for row in table:
            value = float(row[titles[0]])
            if largest is None or largest < value:
                largest = value
        # the verdict line of this switch, written by the scan's summarize
        pattern = re.compile(r"^# .+: (\d+) of (\d+) points at or above 0\.2; "
                             r"(MCMC|postprocessing): .+ \(" + key + r" ([01])\)$")
        verdicts = []
        for line in lines:
            match = pattern.match(line)
            if match is not None:
                verdicts.append(match)
        if 1 != len(verdicts):
            raise ValueError(f"{path}: {len(verdicts)} verdict lines name {key}; "
                             "the table needs exactly one")
        count = int(verdicts[0].group(1))
        if int(verdicts[0].group(2)) != total:
            raise ValueError(f"{path}: the verdict of {key} counts "
                             f"{verdicts[0].group(2)} points; the record has {total}")
        needed = "0" == verdicts[0].group(4)
        result[key] = (largest, count, needed)
    label = points_label(
        total=total,
        held=held,
        focused=focused,
    )
    return label, result


def table_limber_everywhere(records):
    """Return Table 5, Limber at every multipole for one observable.

    Records read: nonlimber_limber_scan_focused.txt (the MCMC decision)
    and nonlimber_limber_scan.txt (the post decision). Each lists the
    delta chi2 of every point when one switch (adopt_limber_gs or
    adopt_limber_gg) is set to 1, against the MCMC prediction.

    Rows: per observable (galaxy-galaxy lensing, then clustering), the
    focused points, then the broad and held points. Columns: observable,
    points, largest delta chi2, points at or above 0.2, and the decision
    ("MCMC: yes" when the focused record keeps the non-Limber calculation,
    "Post: yes" for the broad record; "no" when Limber suffices).

    Arguments:
      records = function(relative) -> absolute path of an existing file;
                relative is looked up under RUN/tests first, then under RUN.

    Returns:
      the markdown table text (header, separator, rows), no caption.

    Raises:
      ValueError when a record lacks a column, a verdict or the point count.
    """
    focused_label, focused = limber_results(
        records=records,
        relative=LIMBER_FOCUSED,
        focused=True,
    )
    broad_label, broad = limber_results(
        records=records,
        relative=LIMBER_BROAD,
        focused=False,
    )
    rows = []
    for key, label in LIMBER_OBSERVABLES:
        for points, results, role in (
            (focused_label, focused, "MCMC"),
            (broad_label, broad, "Post"),
        ):
            largest, count, needed = results[key]
            answer = "no"
            if needed:
                answer = "yes"
            rows.append([
                label,
                points,
                dchi2_text(largest),
                str(count),
                f"{role}: {answer}",
            ])
    return markdown_table(
        header=[
            "Observable",
            "Points",
            "Max $`\\Delta\\chi^2`$",
            "Points with $`\\Delta\\chi^2 \\geq 0.2`$",
            "Non-Limber calculation needed",
        ],
        align=["left", "left", "right", "right", "left"],
        rows=rows,
    )


# ---- Table 6: the settings scan ---------------------------------------------


# The likelihood keys of one settings-scan setting, in the order of the
# README label: the cap, then the clustering and lensing tolerances.
SCAN_KEYS = (
    "lmax_nonlimber",
    "nonlimber_tolerance_gg",
    "nonlimber_tolerance_gs",
)
# The settings-scan table columns of the same three values.
SCAN_COLUMNS = (
    "cap",
    "tol gg",
    "tol gs",
)


def scan_row(
    lines,  # the settings-scan record lines
    setting,  # {key: value text} with the keys of SCAN_KEYS
    path,  # the record path, for the error message
):
    """Return the settings-scan table row of one (cap, tol gg, tol gs) setting.

    Arguments:
      lines   = the settings-scan record lines.
      setting = the setting, e.g. the parsed "selected MCMC setting" line.
      path    = the record path.

    Returns:
      {column title: cell text} of the one row holding the setting.

    Raises:
      KeyError when the setting lacks a key; ValueError when no row or
      several rows hold the setting.
    """
    require_keys(
        entry=setting,
        keys=SCAN_KEYS,
        name="the setting",
        path=path,
    )
    table = record_table(
        lines=lines,
        first_title="cap",
        columns=SCAN_COLUMNS,
        path=path,
    )
    found = []
    for row in table:
        # the record prints each value with the same code, so the parsed
        # floats compare exactly
        same = True
        for position in range(len(SCAN_KEYS)):
            wanted = float(setting[SCAN_KEYS[position]])
            if wanted != float(row[SCAN_COLUMNS[position]]):
                same = False
        if same:
            found.append(row)
    if 1 != len(found):
        raise ValueError(f"{path}: {len(found)} rows hold the setting {setting}; the "
                         "table needs exactly one")
    return found[0]


def setting_label(
    role,  # "MCMC" or "Post"
    setting,  # {key: value text} with the keys of SCAN_KEYS
):
    """Return the README label of a setting.

    Arguments:
      role    = "MCMC" or "Post".
      setting = the setting, checked by scan_row.

    Returns:
      the label, e.g. "MCMC: $`\\ell_{\\max}=225`$, gg 0.001, gs 0.0002".
    """
    cap = setting["lmax_nonlimber"]
    gg = setting["nonlimber_tolerance_gg"]
    gs = setting["nonlimber_tolerance_gs"]
    return f"{role}: {lmax_text(cap)}, gg {gg}, gs {gs}"


def stability_row(
    lines,  # the settings-scan record lines
    path,  # the record path, for the error message
    label,  # the README name of the points
):
    """Return the Table 6 row of the stability check of one record.

    The record line "reference stability: cap 600 against the reference
    cap 800 (both exits off): maximum delta chi2 0.0006121 over the 25
    points, ..." gives the stability cap and the largest delta chi2.

    Arguments:
      lines = the settings-scan record lines.
      path  = the record path.
      label = the README name of its points.

    Returns:
      the three cells of the row.

    Raises:
      ValueError when the line has another form or counts another number
      of points than the record.
    """
    text = header_text(
        lines=lines,
        prefix="reference stability: cap ",
        path=path,
    )
    match = re.match(r"^(\d+) against the reference cap \d+ \(both exits off\): "
                     r"maximum delta chi2 (\S+) over the (\d+) points", text)
    if match is None:
        raise ValueError(f"{path}: cannot read the stability line {text!r}")
    total, unused_held = point_counts(
        lines=lines,
        path=path,
    )
    if int(match.group(3)) != total:
        raise ValueError(f"{path}: the stability line counts {match.group(3)} points; "
                         f"the record has {total}")
    return [
        f"{lmax_text(match.group(1))}, both exits off (stability)",
        label,
        dchi2_text(float(match.group(2))),
    ]


def table_settings_scan(
    records,  # lookup of the files in this run
    *,
    focused_record=SETTINGS_FOCUSED,  # path of the focused selection
):
    """Return Table 6, the settings scan of lmax_nonlimber and the early exits.

    Records read: nonlimber_settings_scan_focused.txt (the focused points,
    the MCMC selection) and nonlimber_settings_scan.txt (the broad and
    held points, the postprocessing selection). Both score every setting
    against the reference cap 800 with both early exits off.

    Rows, in the README order:
      1. the selected MCMC setting at the focused points: largest delta chi2;
      2. the same setting at the broad and held points: largest delta chi2
         and, in parentheses, the points at or above 0.2;
      3. the selected postprocessing setting at the broad and held points,
         the same way;
      4-5. the stability check (the stability cap against the reference)
         at the focused, then the broad and held points.
    Rows 1-3 read the "all: max" cell of the scan table (three significant
    digits); rows 4-5 read the record's "reference stability" line (four).

    Arguments:
      records = function(relative) -> absolute path of an existing file;
                relative is looked up under RUN/tests first, then under RUN.

      focused_record = location of the focused scan relative to the run.

    Returns:
      the markdown table text (header, separator, rows), no caption.

    Raises:
      ValueError or KeyError naming the record and the missing line, row
      or column.
    """
    focused, focused_path = read_text(
        records=records,
        relative=focused_record,
    )
    broad, broad_path = read_text(
        records=records,
        relative=SETTINGS_BROAD,
    )
    # Step 1: the two selections and the names of the two point samples.
    mcmc = selected_settings(
        lines=focused,
        prefix="selected MCMC setting: ",
        path=focused_path,
    )
    post = selected_settings(
        lines=broad,
        prefix="selected postprocessing setting: ",
        path=broad_path,
    )
    focused_label = record_points_label(
        lines=focused,
        path=focused_path,
        focused=True,
    )
    broad_label = record_points_label(
        lines=broad,
        path=broad_path,
        focused=False,
    )
    # Step 2: the MCMC setting at both samples, the post setting at the
    # broad sample. The focused row shows no count, as in the README.
    rows = []
    row = scan_row(
        lines=focused,
        setting=mcmc,
        path=focused_path,
    )
    largest, unused_count = row_maximum_and_count(
        row=row,
        path=focused_path,
    )
    rows.append([
        setting_label(role="MCMC", setting=mcmc),
        focused_label,
        dchi2_text(largest),
    ])
    for role, setting in (("MCMC", mcmc), ("Post", post)):
        row = scan_row(
            lines=broad,
            setting=setting,
            path=broad_path,
        )
        largest, count = row_maximum_and_count(
            row=row,
            path=broad_path,
        )
        rows.append([
            setting_label(role=role, setting=setting),
            broad_label,
            with_count(largest, count),
        ])
    # Step 3: the stability rows.
    rows.append(stability_row(
        lines=focused,
        path=focused_path,
        label=focused_label,
    ))
    rows.append(stability_row(
        lines=broad,
        path=broad_path,
        label=broad_label,
    ))
    return markdown_table(
        header=["Setting", "Points", "Max $`\\Delta\\chi^2`$"],
        align=["left", "left", "right"],
        rows=rows,
    )


# ---- Tables 7 and 8: the joint refinement -----------------------------------


def joint_setting(
    record,  # the loaded joint-refinement record
    keys,  # where the setting is, e.g. ("settings", "candidate")
    path,  # the record path, for the error message
):
    """Return one setting of the joint-refinement record, every key checked.

    Arguments:
      record = the loaded record.
      keys   = the nested keys of the setting.
      path   = the record path.

    Returns:
      {"level", "cap", "gg_tol", "gs_tol", "boost"}.

    Raises:
      KeyError naming the missing field.
    """
    setting = json_field(
        record=record,
        keys=keys,
        path=path,
    )
    return require_keys(
        entry=setting,
        keys=JOINT_SETTING_KEYS,
        name=".".join(keys),
        path=path,
    )


def joint_groups(
    record,  # the loaded joint-refinement record
    path,  # the record path, for the error message
):
    """Count the points of the joint refinement by kind.

    The record's per-point scores carry the group of each point: "drawn"
    and "held" are the broad N-random-models points, "targeted" the
    boundary points near the Omega_m prior edge.

    Arguments:
      record = the loaded record.
      path   = the record path.

    Returns:
      (broad points, held points among them, boundary points).

    Raises:
      ValueError on an unknown group.
    """
    scores = json_field(
        record=record,
        keys=("joint_quadrature_and_cap", "scores"),
        path=path,
    )
    broad = 0
    held = 0
    boundary = 0
    for entry in scores:
        group = entry.get("group")
        if group in ("drawn", "held"):
            broad += 1
            if "held" == group:
                held += 1
        elif "targeted" == group:
            boundary += 1
        else:
            raise ValueError(f"{path}: the point of row {entry.get('row')} has the "
                             f"group {group!r}; expected drawn, held or targeted")
    return broad, held, boundary


def table_joint_refinement(records):
    """Return Table 7, the joint refinement of the cap and the integration level.

    Record read: nonlimber_cap_reference.json (written by
    shared_test_units/nonlimber_joint.py, summarize). Its field
    joint_quadrature_and_cap holds, per comparison, the largest delta chi2
    and its one-based row over the broad points ("sample") and over the
    boundary points ("boundary"). The settings come from
    settings.candidate (the MCMC setting) and settings.reference.

    Rows, in the README order (the record's score names in brackets):
      1. the MCMC setting against the reference [joint];
      2. the MCMC cap with the MCMC exits against the reference, both at
         the reference level [cap_only_at_level7];
      3. the MCMC level against the reference level, both at the MCMC cap
         and exits [level_only_at_mcmc_cap];
      4. the same, both at the reference cap with the exits off
         [level_only_at_reference_cap].
    Columns: the comparison; the broad points: largest delta chi2 (its
    row); the boundary points: largest delta chi2.

    Arguments:
      records = function(relative) -> absolute path of an existing file;
                relative is looked up under RUN/tests first, then under RUN.

    Returns:
      the markdown table text (header, separator, rows), no caption.

    Raises:
      KeyError naming a missing field; ValueError when the reference keeps
      an early exit on (row 4 states "with exits off").
    """
    record, path = read_json(
        records=records,
        relative=JOINT_RECORD,
    )
    candidate = joint_setting(
        record=record,
        keys=("settings", "candidate"),
        path=path,
    )
    reference = joint_setting(
        record=record,
        keys=("settings", "reference"),
        path=path,
    )
    if 0.0 != reference["gg_tol"] or 0.0 != reference["gs_tol"]:
        raise ValueError(f"{path}: the reference keeps an early exit (gg "
                         f"{reference['gg_tol']}, gs {reference['gs_tol']}); the "
                         "README row 'with exits off' needs both at 0")
    cap = candidate["cap"]
    level = candidate["level"]
    reference_level = reference["level"]
    comparisons = (
        ("joint", "The MCMC setting against the reference"),
        (
            "cap_only_at_level7",
            f"$`\\ell_{{\\max}}`$ only: {lmax_text(cap)} with the MCMC early exits "
            f"against the reference, both at level {reference_level}",
        ),
        (
            "level_only_at_mcmc_cap",
            f"Level only: level {level} against level {reference_level}, both at "
            f"{lmax_text(cap)} with the MCMC early exits",
        ),
        (
            "level_only_at_reference_cap",
            f"Level only: level {level} against level {reference_level}, both at "
            f"{lmax_text(reference['cap'])} with exits off",
        ),
    )
    rows = []
    for name, label in comparisons:
        # sample = the broad points, boundary = the boundary points; each
        # holds the largest delta chi2 ("max") and its one-based "row"
        sample = json_field(
            record=record,
            keys=("joint_quadrature_and_cap", "sample", name),
            path=path,
        )
        boundary = json_field(
            record=record,
            keys=("joint_quadrature_and_cap", "boundary", name),
            path=path,
        )
        require_keys(
            entry=sample,
            keys=("max", "row"),
            name=f"joint_quadrature_and_cap.sample.{name}",
            path=path,
        )
        require_keys(
            entry=boundary,
            keys=("max",),
            name=f"joint_quadrature_and_cap.boundary.{name}",
            path=path,
        )
        rows.append([
            label,
            row_text(sample["max"], sample["row"]),
            dchi2_text(boundary["max"]),
        ])
    broad, held, boundary_count = joint_groups(
        record=record,
        path=path,
    )
    broad_label = points_label(
        total=broad,
        held=held,
        focused=False,
    )
    return markdown_table(
        header=["Comparison", broad_label, f"{boundary_count} boundary"],
        align=["left", "right", "right"],
        rows=rows,
    )


def table_joint_boundary(records):
    """Return Table 8, the most sensitive boundary point of the joint refinement.

    Record read: nonlimber_cap_reference.json. Its "points" list holds the
    detail rows (the broad point with the largest joint delta chi2, then
    the boundary points); each has "scores" {"a__b": {"full", ...}}, the
    delta chi2 between the evaluated settings a and b (settings.evaluated).

    The table keeps the pairs that compare the MCMC setting (the evaluated
    setting equal to settings.candidate) with another setting. "The most
    sensitive boundary point" is derived here: the boundary point with the
    largest delta chi2 over those pairs. Every compared setting must be at
    the MCMC integration level with both early exits off, as the caption
    states.

    Rows: one per compared setting, in record order: its cap, and its
    nonlimber_accuracyboost when it differs from the MCMC one. Column:
    the full delta chi2 of the MCMC setting against it.

    Arguments:
      records = function(relative) -> absolute path of an existing file;
                relative is looked up under RUN/tests first, then under RUN.

    Returns:
      the markdown table text (header, separator, rows), no caption.

    Raises:
      KeyError naming a missing field; ValueError when the MCMC setting is
      not found exactly once, when a compared setting breaks the caption
      (another level, an exit on), or when the record has no boundary point.
    """
    record, path = read_json(
        records=records,
        relative=JOINT_RECORD,
    )
    candidate = joint_setting(
        record=record,
        keys=("settings", "candidate"),
        path=path,
    )
    evaluated = json_field(
        record=record,
        keys=("settings", "evaluated"),
        path=path,
    )
    # Step 1: the name of the MCMC setting among the evaluated ones.
    names = []
    for name in evaluated:
        if evaluated[name] == candidate:
            names.append(name)
    if 1 != len(names):
        raise ValueError(f"{path}: {len(names)} evaluated settings equal the "
                         f"candidate {candidate}; the table needs exactly one")
    start = names[0] + "__"
    # Step 2: the boundary point with the largest delta chi2 over the pairs
    # that start with the MCMC setting.
    points = json_field(
        record=record,
        keys=("points",),
        path=path,
    )
    chosen = None
    chosen_largest = None
    for point in points:
        require_keys(
            entry=point,
            keys=("kind", "scores"),
            name="an entry of points",
            path=path,
        )
        if "boundary" != point["kind"]:
            continue
        for pair, scores in point["scores"].items():
            if not pair.startswith(start):
                continue
            require_keys(
                entry=scores,
                keys=("full",),
                name=f"the scores of {pair}",
                path=path,
            )
            if chosen_largest is None or chosen_largest < scores["full"]:
                chosen_largest = scores["full"]
                chosen = point
    if chosen is None:
        raise ValueError(f"{path}: no boundary point scores a pair that starts with "
                         f"{start!r}")
    # Step 3: one row per compared setting, in record order.
    rows = []
    for pair, scores in chosen["scores"].items():
        if not pair.startswith(start):
            continue
        other = pair[len(start):]
        setting = joint_setting(
            record=evaluated,
            keys=(other,),
            path=path,
        )
        if setting["level"] != candidate["level"]:
            raise ValueError(f"{path}: the compared setting {other} has level "
                             f"{setting['level']}; the caption states the MCMC "
                             f"level {candidate['level']}")
        if 0.0 != setting["gg_tol"] or 0.0 != setting["gs_tol"]:
            raise ValueError(f"{path}: the compared setting {other} keeps an early "
                             f"exit (gg {setting['gg_tol']}, gs {setting['gs_tol']}); "
                             "the caption states both off")
        label = lmax_text(setting["cap"])
        if setting["boost"] != candidate["boost"]:
            label = f"{label}, `nonlimber_accuracyboost` {setting['boost']:g}"
        rows.append([
            label,
            dchi2_text(scores["full"]),
        ])
    return markdown_table(
        header=["Compared with", f"Δχ² of {lmax_text(candidate['cap'])}"],
        align=["left", "right"],
        rows=rows,
    )


# ---- Table 9: the clustering engines of the quadratic-bias study ------------


# The fields of one pair of bias_comparison.json that Table 9 reads.
BIAS_PAIR_KEYS = (
    "broad_max",
    "focused_max",
    "broad_below_0p2",
)


def bias_pair(
    distances,  # the loaded bias_comparison.json
    name,  # the pair name, e.g. "fkem_cap225_svd16_cap225"
    path,  # the record path, for the error message
):
    """Return one pair of bias_comparison.json, its fields checked.

    Arguments:
      distances = the loaded record.
      name      = the pair name.
      path      = the record path.

    Returns:
      {"broad_max", "focused_max", "broad_below_0p2", ...}.

    Raises:
      KeyError naming the missing pair or field.
    """
    pair = json_field(
        record=distances,
        keys=(name,),
        path=path,
    )
    return require_keys(
        entry=pair,
        keys=BIAS_PAIR_KEYS,
        name=f"the pair {name}",
        path=path,
    )


def npz_array(
    path,  # the npz record
    name,  # the array name
):
    """Return one array of an npz record.

    np.load reads an npz member only when it is asked for, so this reads
    one small array and not the stored predictions next to it.

    Arguments:
      path = the npz record.
      name = the array name.

    Returns:
      the array.

    Raises:
      KeyError naming the record and the missing array.
    """
    with np.load(path) as archive:
        if name not in archive.files:
            raise KeyError(f"{path}: no array {name!r}; it holds {archive.files}")
        return archive[name]


def table_bias_engines(
    records,  # lookup of the files in this run
    *,
    bias_folder,  # name of the study folder under data_vector/figures
):
    """Return Table 9, the clustering engines at each cap with free b_2.

    Records read:
      - bias_comparison.json: per pair of predictions
        "<a>_<b>", broad_max, focused_max and broad_below_0p2 (the broad
        points below 0.2). The producer (shared_test_units/nonlimber_bias.py,
        projection_distances) scores the first 25 points as broad and the
        last 25 as focused. Pairs at the study cap carry no suffix; pairs
        at another cap end in "_cap<cap>".
      - bias_comparison.npz: "caps", the study cap first,
        then the other caps in record order.
      - bias_points.npz: "group", the sample of each
        point ("prior" = broad); it gives the number of broad points.
      - nonlimber_settings_scan_focused.txt: the selected MCMC cap, which
        marks its row "(MCMC)".

    Rows: one per cap, in record order. Columns: the cap; FKEM against
    rank-16 SVD, largest delta chi2 at the focused points; the same at the
    broad points with the count at or above 0.2; rank 5 against rank 16,
    the larger of the focused and broad maxima; FKEM at this cap against
    FKEM at the study cap, broad points ("–" for the study cap itself).

    Arguments:
      records = function(relative) -> absolute path of an existing file;
                relative is looked up under RUN/tests first, then under RUN.

      bias_folder = folder of the bias study relative to data_vector/figures.

    Returns:
      the markdown table text (header, separator, rows), no caption.

    Raises:
      KeyError naming a missing pair, field or array; ValueError when the
      point table has no broad point.
    """
    folder = os.path.join("data_vector/figures", bias_folder)
    distances, distances_path = read_json(
        records=records,
        relative=os.path.join(folder, "bias_comparison.json"),
    )
    caps = []
    vectors_path = records(os.path.join(folder, "bias_comparison.npz"))
    for cap in npz_array(path=vectors_path, name="caps"):
        caps.append(int(cap))
    points_path = records(os.path.join(folder, "bias_points.npz"))
    groups = npz_array(path=points_path, name="group").tolist()
    broad = groups.count("prior")
    if 0 == broad:
        raise ValueError(f"{points_path}: no point has the group 'prior' (broad)")
    focused, focused_path = read_text(
        records=records,
        relative=SETTINGS_FOCUSED,
    )
    mcmc = selected_settings(
        lines=focused,
        prefix="selected MCMC setting: ",
        path=focused_path,
    )
    require_keys(
        entry=mcmc,
        keys=("lmax_nonlimber",),
        name="the selected MCMC setting",
        path=focused_path,
    )
    mcmc_cap = int(mcmc["lmax_nonlimber"])
    study_cap = caps[0]
    rows = []
    for cap in caps:
        suffix = ""
        if study_cap != cap:
            suffix = f"_cap{cap}"
        engines = bias_pair(
            distances=distances,
            name=f"fkem{suffix}_svd16{suffix}",
            path=distances_path,
        )
        ranks = bias_pair(
            distances=distances,
            name=f"svd5{suffix}_svd16{suffix}",
            path=distances_path,
        )
        against_study = NO_VALUE
        if study_cap != cap:
            fkem = bias_pair(
                distances=distances,
                name=f"fkem_fkem{suffix}",
                path=distances_path,
            )
            against_study = dchi2_text(fkem["broad_max"])
        label = str(cap)
        if mcmc_cap == cap:
            label = f"{cap} (MCMC)"
        above = broad - engines["broad_below_0p2"]
        ranks_largest = max(ranks["broad_max"], ranks["focused_max"])
        rows.append([
            label,
            dchi2_text(engines["focused_max"]),
            with_count(engines["broad_max"], above),
            dchi2_text(ranks_largest),
            against_study,
        ])
    return markdown_table(
        header=[
            "$`\\ell_{\\max}`$",
            "FKEM–SVD 16,<br>focused",
            "FKEM–SVD 16,<br>broad",
            "SVD 5–SVD 16,<br>largest",
            f"FKEM against<br>{lmax_text(study_cap)}, broad",
        ],
        align=["left", "right", "right", "right", "right"],
        rows=rows,
    )


# ---- Table 10: the radial endpoint checks -------------------------------------


# The pytest class of the endpoint checks (test_nonlimber_endpoint.py).
ENDPOINT_CLASS = "test_nonlimber_endpoint.py::TestNonLimberEndpoint::"
# The rows of Table 10: (check, engines, what it verifies, the pytest tests
# of the row, the detail of a pass). The texts are the README's. The
# details are definitions of the tests in shared_test_units/suites.py
# (nonlimber_endpoint_suite), not results: each sequence test moves the
# endpoint three times (4 to 5, to 4.5, back to 4) and fails on any move;
# each invalid-value test sends seven values and fails on any of them.
ENDPOINT_ROWS = (
    (
        "Endpoint sequence, NLA",
        "FKEM; SVD rank 5",
        "In one running process the endpoint moves from 4 to 5, then to 4.5, then "
        "back to 4. After each move the prediction must equal, entry by entry, the "
        "prediction of a new process started directly at that endpoint. So no table "
        "computed for an earlier endpoint is reused by mistake.",
        ("test_endpoint_nla_engine0", "test_endpoint_nla_engine1"),
        "3 of 3 moves, each engine",
    ),
    (
        "Endpoint sequence, TATT",
        "FKEM; SVD rank 5",
        "The same sequence and comparison, with TATT intrinsic alignments.",
        ("test_endpoint_tatt_engine0", "test_endpoint_tatt_engine1"),
        "3 of 3 moves, each engine",
    ),
    (
        "The endpoint changes the prediction",
        "FKEM",
        "The predictions at endpoints 4 and 5 must both be finite and must differ, "
        "so the setting reaches the calculation. Moving back to 4 must give the "
        "first prediction again, entry by entry.",
        ("test_endpoint_changes_projection",),
        "",
    ),
    (
        "Default and accuracy boosts",
        NO_VALUE,
        "After a reset of the native state the endpoint is the library default, "
        "4.0. An endpoint set to 5.0 must stay 5.0 when `accuracyboost`, "
        "`integration_accuracy` and `nonlimber_accuracyboost` are raised: those "
        "settings refine the grid but never move its end.",
        ("test_default_and_accuracy_independence",),
        "",
    ),
    (
        "Project yaml",
        NO_VALUE,
        "When the 3×2pt example does not set the endpoint itself, the value must "
        "come from the likelihood yaml: 4.5, this project's choice.",
        ("test_project_yaml_endpoint",),
        "",
    ),
    (
        "Invalid values, compiled code",
        NO_VALUE,
        "Each of 3.999, 3, 0, −1, NaN, +∞ and −∞ is sent to the compiled code in a "
        "new process. Each process must stop with an error containing "
        "`must be finite and >= 4.0`.",
        ("test_invalid_endpoints",),
        "7 of 7",
    ),
    (
        "Invalid values, notebook wrapper",
        NO_VALUE,
        "The notebook wrapper must refuse the same seven values with an error "
        "before they reach the compiled code, and keep the endpoint it had before "
        "(5.0).",
        ("test_notebook_endpoint_validation",),
        "7 of 7",
    ),
)


def pytest_outcomes(lines):
    """Return the outcomes a pytest log gives the endpoint tests.

    pytest names a test with its outcome only in the short summary at the
    end of a session: "FAILED <path>::<class>::<test> - <reason>" for a
    failure, and "PASSED <path>::<class>::<test>" for a pass when pytest
    runs with -rA. A log of several sessions (one per MPI rank, or a rerun)
    can name a test more than once.

    Arguments:
      lines = the log lines.

    Returns:
      {test name: set of outcomes such as {"PASSED"}} for the tests of
      ENDPOINT_CLASS that the log names.
    """
    pattern = re.compile(r"^(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS) (\S+)")
    outcomes = {}
    for line in lines:
        plain = COLOR_CODES.sub("", line)
        match = pattern.match(plain)
        if match is None:
            continue
        node = match.group(2)
        position = node.find(ENDPOINT_CLASS)
        if 0 > position:
            continue
        name = node[position + len(ENDPOINT_CLASS):]
        if name not in outcomes:
            outcomes[name] = set()
        outcomes[name].add(match.group(1))
    return outcomes


def table_endpoint_checks(records):
    """Return Table 10, the checks of the endpoint test and their results.

    Record read: logs/fiducial_pytest.log, the pytest log of the run. The
    Result cell of a row is "pass" (with the detail of ENDPOINT_ROWS) when
    the log names every test of the row as PASSED, and "fail" when it names
    one with another outcome. The other columns are the README's
    definitions of the checks.

    The log must name each test with its outcome, which pytest does only
    with -rA ("PASSED <test>" lines). A log written without -rA names only
    the failed tests; a test missing from it may have passed, been skipped
    or never run, so this function refuses to guess.

    Arguments:
      records = function(relative) -> absolute path of an existing file;
                relative is looked up under RUN/tests first, then under RUN.

    Returns:
      the markdown table text (header, separator, rows), no caption.

    Raises:
      LookupError listing the tests the log does not name, or naming a test
      the log gives two outcomes (passed in one session, failed in another).
    """
    lines, path = read_text(
        records=records,
        relative=PYTEST_LOG,
    )
    outcomes = pytest_outcomes(lines=lines)
    missing = []
    rows = []
    for check, engines, verifies, tests, detail in ENDPOINT_ROWS:
        passed = True
        for test in tests:
            if test not in outcomes:
                missing.append(test)
                continue
            if 1 != len(outcomes[test]):
                raise LookupError(f"{path}: {ENDPOINT_CLASS}{test} has the outcomes "
                                  f"{sorted(outcomes[test])}; one session must decide it")
            if {"PASSED"} != outcomes[test]:
                passed = False
        result = "fail"
        if passed:
            result = "pass"
            if "" != detail:
                result = f"pass: {detail}"
        rows.append([check, engines, verifies, result])
    if 0 < len(missing):
        raise LookupError(f"{path} names no outcome for {len(missing)} endpoint tests "
                          f"({', '.join(missing)}). The log lists only the failed "
                          "tests; run the pytest step with -rA so it prints one "
                          "PASSED or FAILED line per test.")
    return markdown_table(
        header=["Check", "Engines", "What it verifies", "Result"],
        align=["left", "left", "left", "left"],
        rows=rows,
    )


# ---- Table 11: the radial grid density --------------------------------------


# The boost-scan table columns Table 11 reads.
BOOST_COLUMNS = (
    "boost",
    "role",
    "all: max",
    "time [ms]",
)


def radial_nodes(
    boost,  # nonlimber_accuracyboost of the row
    accuracyboost,  # the likelihood accuracyboost
    path,  # the record path, for the error message
):
    """Return the radial nodes of the non-Limber grid, by the record's rule.

    The rule (RADIAL_NODES_RULE): 511 m + 1 nodes, m = accuracyboost x
    boost rounded up to a power of two. A product below one shrinks the
    grid in another way, which this function does not compute.

    Arguments:
      boost         = nonlimber_accuracyboost of the row.
      accuracyboost = the likelihood accuracyboost the rows share.
      path          = the record path.

    Returns:
      the node count, an int.

    Raises:
      ValueError when the product is below one.
    """
    product = accuracyboost * boost
    if 1.0 > product:
        raise ValueError(f"{path}: accuracyboost x boost = {product} is below one; "
                         "the node rule of this table covers products of one or more")
    power = 1
    while power < product:
        power *= 2
    return 511 * power + 1


def boost_rows(
    lines,  # the boost-scan record lines
    path,  # the record path, for the error message
):
    """Return the rows of a boost-scan record table, keyed by boost.

    Arguments:
      lines = the boost-scan record lines.
      path  = the record path.

    Returns:
      {boost text: {column title: cell text}}, in record order.

    Raises:
      ValueError when a boost has two rows.
    """
    table = record_table(
        lines=lines,
        first_title="boost",
        columns=BOOST_COLUMNS,
        path=path,
    )
    rows = {}
    for row in table:
        if row["boost"] in rows:
            raise ValueError(f"{path}: the boost {row['boost']} has two rows")
        rows[row["boost"]] = row
    return rows


def finer_maximum(
    lines,  # the boost-scan record lines
    path,  # the record path, for the error message
):
    """Return the largest delta chi2 of the reference against the finer reference.

    The line "reference to finer: boost 8 against 16: maximum delta chi2
    6.045e-09, ..." states it with four significant digits; the table cell
    has three, and rounding twice can move the last README digit
    (6.045e-09 -> 6.05e-09 -> 6.1).

    Arguments:
      lines = the boost-scan record lines.
      path  = the record path.

    Returns:
      the largest delta chi2, a float.

    Raises:
      ValueError when the line has another form.
    """
    text = header_text(
        lines=lines,
        prefix="reference to finer: ",
        path=path,
    )
    match = re.search(r"maximum delta chi2 (\S+),", text)
    if match is None:
        raise ValueError(f"{path}: cannot read the largest value of {text!r}")
    return float(match.group(1))


def boost_label(
    boost,  # the boost text of the row
    role,  # the role cell of the row
    mcmc,  # the selected MCMC boost text
    post,  # the selected postprocessing boost text
    path,  # the record path, for the error message
):
    """Return the README label of a boost row.

    Arguments:
      boost = the boost of the row.
      role  = its role in the record: candidate, reference or finer reference.
      mcmc  = the selected MCMC boost.
      post  = the selected postprocessing boost.
      path  = the record path.

    Returns:
      the boost with "(MCMC and post)", "(MCMC)", "(post)", "(reference)" or
      "(finer reference)" added where it applies.

    Raises:
      ValueError on an unknown role.
    """
    if "reference" == role:
        return f"{boost} (reference)"
    if role.startswith("finer reference"):
        return f"{boost} (finer reference)"
    if "candidate" != role:
        raise ValueError(f"{path}: the boost {boost} has the role {role!r}; "
                         "expected candidate, reference or finer reference")
    is_mcmc = float(mcmc) == float(boost)
    is_post = float(post) == float(boost)
    if is_mcmc and is_post:
        return f"{boost} (MCMC and post)"
    if is_mcmc:
        return f"{boost} (MCMC)"
    if is_post:
        return f"{boost} (post)"
    return boost


def table_radial_density(records):
    """Return Table 11, the largest delta chi2 against boost 8 per radial boost.

    Records read: nonlimber_boost_scan_focused.txt (the focused points, the
    MCMC selection) and nonlimber_boost_scan.txt (the broad and held points,
    the postprocessing selection). Each row of their tables scores one
    nonlimber_accuracyboost against the reference boost; the "finer
    reference" row scores the reference against a finer grid.

    Rows: one per boost, in record order; the label adds "(MCMC and post)",
    "(MCMC)" or "(post)" for the selected boosts and "(reference)" or
    "(finer reference)" from the record's role column. Columns:
      - Radial nodes: derived from the record's accuracyboost and the rule
        RADIAL_NODES_RULE, which the record must state;
      - the focused and the broad points: the "all: max" cell with the
        points at or above 0.2 ("–" for the reference); the finer reference
        reads its "reference to finer" line instead (four digits);
      - Time [ms]: the mean time of one data-vector computation over the
        broad and held points, rounded to a millisecond.

    Arguments:
      records = function(relative) -> absolute path of an existing file;
                relative is looked up under RUN/tests first, then under RUN.

    Returns:
      the markdown table text (header, separator, rows), no caption.

    Raises:
      ValueError or KeyError naming the record and the missing line, row,
      column or rule.
    """
    focused, focused_path = read_text(
        records=records,
        relative=BOOST_FOCUSED,
    )
    broad, broad_path = read_text(
        records=records,
        relative=BOOST_BROAD,
    )
    # Step 1: the node rule and the accuracyboost the rows share.
    stated = False
    for line in broad:
        if line.startswith("#") and RADIAL_NODES_RULE in line:
            stated = True
    if not stated:
        raise ValueError(f"{broad_path}: no line states the node rule "
                         f"{RADIAL_NODES_RULE!r}; the Radial nodes column cannot "
                         "be derived")
    shared = selected_settings(
        lines=broad,
        prefix="likelihood, shared by every row but for the boost: ",
        path=broad_path,
    )
    require_keys(
        entry=shared,
        keys=("accuracyboost",),
        name="the shared likelihood line",
        path=broad_path,
    )
    accuracyboost = float(shared["accuracyboost"])
    # Step 2: the two selections and the names of the point samples.
    mcmc = selected_settings(
        lines=focused,
        prefix="selected MCMC setting: ",
        path=focused_path,
    )
    post = selected_settings(
        lines=broad,
        prefix="selected postprocessing setting: ",
        path=broad_path,
    )
    require_keys(
        entry=mcmc,
        keys=("nonlimber_accuracyboost",),
        name="the selected MCMC setting",
        path=focused_path,
    )
    require_keys(
        entry=post,
        keys=("nonlimber_accuracyboost",),
        name="the selected postprocessing setting",
        path=broad_path,
    )
    focused_label = record_points_label(
        lines=focused,
        path=focused_path,
        focused=True,
    )
    broad_label = record_points_label(
        lines=broad,
        path=broad_path,
        focused=False,
    )
    # Step 3: one README row per boost of the broad record.
    focused_rows = boost_rows(
        lines=focused,
        path=focused_path,
    )
    broad_rows = boost_rows(
        lines=broad,
        path=broad_path,
    )
    if list(focused_rows) != list(broad_rows):
        raise ValueError(f"the boosts of {focused_path} ({list(focused_rows)}) and "
                         f"{broad_path} ({list(broad_rows)}) differ")
    rows = []
    for boost, broad_row in broad_rows.items():
        role = broad_row["role"]
        cells = []
        for row, lines, path in (
            (focused_rows[boost], focused, focused_path),
            (broad_row, broad, broad_path),
        ):
            if "reference" == role:
                cells.append(NO_VALUE)
                continue
            largest, count = row_maximum_and_count(
                row=row,
                path=path,
            )
            if role.startswith("finer reference"):
                largest = finer_maximum(
                    lines=lines,
                    path=path,
                )
            cells.append(with_count(largest, count))
        label = boost_label(
            boost=boost,
            role=role,
            mcmc=mcmc["nonlimber_accuracyboost"],
            post=post["nonlimber_accuracyboost"],
            path=broad_path,
        )
        nodes = radial_nodes(
            boost=float(boost),
            accuracyboost=accuracyboost,
            path=broad_path,
        )
        # the time cell reads "122.0 +- 0.9": the mean, then its error
        mean = float(broad_row["time [ms]"].split("+-")[0])
        rows.append([
            label,
            str(nodes),
            cells[0],
            cells[1],
            f"{mean:.0f}",
        ])
    return markdown_table(
        header=[
            "`nonlimber_accuracyboost`",
            "Radial nodes",
            focused_label,
            broad_label,
            "Time [ms]",
        ],
        align=["left", "right", "right", "right", "right"],
        rows=rows,
    )
