"""Write the grid, photo-z, nonlinear and FAST-PT result tables of a test README.

Each function below rebuilds one result table of the data-vector test README
(tests/data_vector/README.md) from the record files of one finished test
run, so no number of these tables is typed by hand:

  table_pk_z_nodes             Table 12, redshift nodes of P(k, z)
  table_pk_k_nodes             Table 13, wavenumber nodes of P(k, z)
  table_lensing_efficiency     Table 14, scale-factor grid of the lensing
                               efficiencies
  table_fastpt_grids           Table 15, FAST-PT output and convolution grids
  table_photoz_conventions     Table 29, photo-z reading conventions
  table_hmcode2020_vs_ee2      Table 31, HMCode2020 against EuclidEmulator2
  table_fastpt_grid_accuracy   Table 32, CFASTPT against the Python FAST-PT

Every function takes one argument, records: a function that maps a path
relative to the run's copy of the tests folder (RUN/tests, else RUN) to
the absolute path of the file (readme_results.record_finder). Most
records are the files the tests install under tests/data_vector/figures/.
The grid tables (12 to 15) read the scan folder of the run,
RUN/accuracy_grid_scan/, instead: its .npz files keep every Δχ² at full
precision, while the installed text records keep three significant
digits, too few to round to the two digits of the README without an
error in the last digit (1.85e-05 is 1.85122e-05, which rounds to 1.9).

Terms used below:

  - delta chi2 (Δχ²): the distance (d - d_ref)^T C^-1 (d - d_ref) between
    two predicted data vectors d and d_ref, with C^-1 the inverse
    covariance of the survey; 0.2 is the accuracy limit of the tests.
  - focused points: 25 cosmologies drawn near the fiducial model, where
    the MCMC setting is chosen; broad points: 25 cosmologies spread over
    the prior, where the postprocessing setting is chosen.
  - reference / finer reference: the grid every candidate is scored
    against, and a grid twice as fine that scores the reference itself.

A record that is missing, or that lacks a line or a field a table needs,
raises an error naming the file and the field: the functions never fill
a cell with a guess.
"""

import numpy as np

# The shared number notation of every README table (dchi2_text) and the
# markdown writer (markdown_table).
from shared_test_units.readme_format import dchi2_text, markdown_table
from shared_test_units.readme_records import read_json

# The folder of the installed records, relative to the tests folder.
FIGURES = "data_vector/figures"

# The folder of the grid-scan records, relative to the run folder: the
# text record and the .npz of every Δχ² of each scan.
GRID_SCANS = "accuracy_grid_scan"

# The probes of the grid checks, in the README's row order: the probe
# name in the record file names, its name inside a setting-row label
# ("`pk_z_refinement`, cosmic shear") and at the start of a Δχ²-row label
# ("Cosmic shear, NLA").
GRID_PROBES = (
    ("shear", "cosmic shear", "Cosmic shear"),
    ("3x2pt", "3×2pt", "3×2pt"),
)

# The two banks of points of the grid checks, in the README's row order.
# The focused bank selects the MCMC setting, the broad bank the
# postprocessing setting.
GRID_BANKS = (
    "focused",
    "broad",
)

# The record line that names the selected setting, per bank.
GRID_SELECTED_PREFIX = {
    "focused": "# selected MCMC setting: ",
    "broad": "# selected postprocessing setting: ",
}

# The text a grid record writes after the selection prefix when no
# candidate passes; the tables then show "none".
GRID_NONE_SELECTED = "none"

# The photo-z alternatives of Table 29, in the README's row order: the key
# in the record's delta_chi2 field and the row label.
PHOTOZ_ALTERNATIVES = (
    ("linear", "linear"),
    ("steffen", "Steffen"),
    ("Z_MID", "Z_MID"),
)

# The probes of Table 31, in the README's row order: the frozen example
# whose record holds the probe (nonlinear_<example>.txt) and the row label.
NONLINEAR_PROBES = (
    ("example1", "Cosmic shear"),
    ("example2", "3×2pt"),
)

# The two distance columns of the nonlinear records, in the README's
# column order: gravity-only HMCode2020 and HMCode2020 with feedback,
# each against EuclidEmulator2.
NONLINEAR_COLUMNS = (
    "delta_chi2_hmcode2020",
    "delta_chi2_hmcode2020_feedback",
)

# The probes of Table 32, in the README's row order: the probe name the
# FAST-PT record writes in each entry's description and the row label.
FASTPT_PROBES = (
    ("cosmic shear", "Cosmic shear"),
    ("3x2pt", "3×2pt"),
    ("2x2pt", "2×2pt"),
)


def parse_setting_text(
    text,  # "key value, key value", as the grid records write a setting
    path,  # the record, named in errors
):
    """Split a setting text of a grid record into its keys and values.

    The grid scan writes a setting as "pk_z_refinement 1" or, for the
    FAST-PT pair, "fastpt_refinement 1, internal_accuracyboost 1". The
    values stay text: the record wrote them with the shortest notation
    (format g), the same text the record uses as row names.

    Arguments:
      text = the setting text.
      path = the record, named in errors.

    Returns:
      (keys, values): two lists of str of the same length.

    Raises:
      ValueError when a part is not "key value".
    """
    keys = []
    values = []
    for part in text.split(", "):
        words = part.split()
        if 2 != len(words):
            raise ValueError(f"{path}: the setting '{text}' has the part '{part}'; "
                             "each part must be 'key value'")
        keys.append(words[0])
        values.append(words[1])
    return keys, values


def setting_row_name(values):
    """Return the record's row name of a setting: "2" or "(2, 1)".

    Arguments:
      values = the setting values (list of str), one per key.

    Returns:
      the row name, as the grid scan writes it in its table.
    """
    if 1 == len(values):
        return values[0]
    return "(" + ", ".join(values) + ")"


def read_grid_record(
    path,  # an <effect>_<probe>_<bank>.txt record of accuracy_grid_scan/
    bank,  # "focused" or "broad": names the selection line to read
):
    """Read one grid-scan record into the fields the grid tables use.

    The grid scan (accuracy_grid_scan.py) writes a text record: comment
    lines with the effect, the points and the reference settings, a
    markdown table with one row per setting ("max / median / >= 0.2"
    of the Δχ² against the reference over the points), and a last
    line with the selected setting. This function reads those lines
    back. The table keeps three significant digits of each largest Δχ²
    (read_grid_scan replaces them with the full values of the .npz).

    Arguments:
      path = the record file.
      bank = "focused" (reads the selected MCMC setting) or "broad"
             (reads the selected postprocessing setting).

    Returns:
      dict with
        effect   = the grid key family, for example "pk_z" (str);
        family   = the likelihood, for example "shear_nla" (str);
        points   = the number of points scored (int);
        keys     = the setting keys (list of str);
        reference, finer = the reference and finer-reference values
                   (lists of str, one per key);
        selected = the selected values (list of str), or None when no
                   candidate passed;
        rows     = the row names in the order of the table (list of str);
        printed  = {row name: largest Δχ² as the table prints it (str)}.

    Raises:
      ValueError naming the record and the missing or malformed line.
    """
    with open(path) as stream:
        lines = stream.read().splitlines()
    record = {
        "effect": None,
        "family": None,
        "points": None,
        "keys": None,
        "reference": None,
        "finer": None,
        "selected": None,
        "rows": [],
        "printed": {},
    }
    found_selection = False
    selected_prefix = GRID_SELECTED_PREFIX[bank]
    for line in lines:
        if line.startswith("# accuracy grid scan: "):
            # "# accuracy grid scan: <survey> shear_nla, effect pk_z: the ..."
            head = line[len("# accuracy grid scan: "):]
            names, _, rest = head.partition(", effect ")
            record["family"] = names.split()[-1]
            record["effect"] = rest.split(":")[0]
        elif line.startswith("# points: "):
            # "# points: <archive> (sha256 ...), 25 points"
            last = line.rsplit(", ", 1)[-1]
            words = last.split()
            if 2 != len(words) or "points" != words[1]:
                raise ValueError(f"{path}: the points line '{line}' does not end "
                                 "with ', N points'")
            record["points"] = int(words[0])
        elif line.startswith("# reference: "):
            # "# reference: pk_z_refinement 8; finer reference pk_z_refinement 16"
            text = line[len("# reference: "):]
            reference_text, separator, finer_text = text.partition("; finer reference ")
            if "" == separator:
                raise ValueError(f"{path}: the reference line '{line}' names no "
                                 "finer reference")
            keys, reference = parse_setting_text(text=reference_text, path=path)
            finer_keys, finer = parse_setting_text(text=finer_text, path=path)
            if keys != finer_keys:
                raise ValueError(f"{path}: the reference keys {keys} differ from the "
                                 f"finer-reference keys {finer_keys}")
            record["keys"] = keys
            record["reference"] = reference
            record["finer"] = finer
        elif line.startswith(selected_prefix):
            found_selection = True
            text = line[len(selected_prefix):].strip()
            # a failed selection reads "none (no candidate passes at every point)"
            if not text.startswith(GRID_NONE_SELECTED):
                _, record["selected"] = parse_setting_text(text=text, path=path)
        elif line.startswith("| ") and not line.startswith("| setting "):
            # a table row: | setting | role | max / median / >= 0.2 | time [ms] |
            cells = line.strip().strip("|").split("|")
            if 4 != len(cells):
                raise ValueError(f"{path}: the table row '{line}' does not have "
                                 "4 cells")
            name = cells[0].strip()
            statistics = cells[2].strip()
            record["rows"].append(name)
            record["printed"][name] = statistics.split(" / ")[0]
    # every field must have been found: a record cut short (an interrupted
    # scan) must not produce a table
    for field in ("effect", "family", "points", "keys"):
        if record[field] is None:
            raise ValueError(f"{path}: no line gives the {field} of the scan; the "
                             "record is incomplete (rerun accuracy_grid_scan.py)")
    if not found_selection:
        raise ValueError(f"{path}: no line starts with '{selected_prefix.strip()}'; "
                         "the record is incomplete (rerun accuracy_grid_scan.py)")
    if 0 == len(record["rows"]):
        raise ValueError(f"{path}: the record has no table rows")
    return record


def read_grid_scan(
    records,  # function(relative) -> absolute path of a run record
    effect,  # the grid family, as in the record file names
    probe,  # "shear" or "3x2pt"
    bank,  # "focused" or "broad"
):
    """Read one grid scan: its text record and the full Δχ² of its .npz.

    The scan writes <effect>_<probe>_<bank>.txt and, beside it, an .npz
    with the array deltas: one row per point, one column per setting in
    the order of the text table (the arrays vectors_<row name> follow the
    same order). The text gives the settings and the selection; the .npz
    gives each largest Δχ² at full precision. Two checks tie the files
    to one scan: the .npz names the same settings in the same order,
    and each of its maxima, printed with three significant digits,
    equals the text record's value.

    Arguments:
      records = function(relative) -> absolute path of an existing file.
      effect  = the grid family, for example "pk_z".
      probe   = "shear" or "3x2pt".
      bank    = "focused" or "broad".

    Returns:
      (record, path): the read_grid_record dict with one more field,
      maximum = {row name: largest Δχ² over the points (float)}, and the
      text record's path (for error messages).

    Raises:
      FileNotFoundError (from records) when a file is missing;
      ValueError when the two files do not describe the same scan.
    """
    name = f"{GRID_SCANS}/{effect}_{probe}_{bank}"
    path = records(f"{name}.txt")
    archive_path = records(f"{name}.npz")
    record = read_grid_record(
        path=path,
        bank=bank,
    )
    if effect != record["effect"]:
        raise ValueError(f"{path}: the record scans the effect {record['effect']}, "
                         f"not {effect}")
    with np.load(archive_path) as archive:
        if "deltas" not in archive.files:
            raise ValueError(f"{archive_path}: no array 'deltas'")
        deltas = archive["deltas"]
        # the setting names, in the order the scan saved them
        names = []
        for key in archive.files:
            if key.startswith("vectors_"):
                names.append(key[len("vectors_"):])
    if names != record["rows"]:
        raise ValueError(f"{archive_path} saves the settings {names}; {path} lists "
                         f"{record['rows']}")
    expected_shape = (record["points"], len(names))
    if expected_shape != deltas.shape:
        raise ValueError(f"{archive_path}: deltas has the shape {deltas.shape}; the "
                         f"record needs {expected_shape} (points, settings)")
    # the largest Δχ² of each setting over the points (one column each)
    largest = np.max(deltas, axis=0)
    record["maximum"] = {}
    for index, row in enumerate(names):
        value = float(largest[index])
        # the text record wrote the same maximum with format .3g
        if float(f"{value:.3g}") != float(record["printed"][row]):
            raise ValueError(f"{archive_path}: the largest Δχ² of {row} is "
                             f"{value:.6g}; {path} prints {record['printed'][row]}")
        record["maximum"][row] = value
    return record, path


def grid_maximum(
    record,  # a read_grid_record dict
    values,  # the setting values (list of str), or None for no selection
    path,  # the record, named in errors
):
    """Return the largest Δχ² of one setting of a grid record as README text.

    Arguments:
      record = the read_grid_scan dict (with the field maximum).
      values = the setting values, or None when the selection chose no
               setting (the cell then reads "none").
      path   = the record, named in errors.

    Returns:
      the cell text, for example "1.7×10⁻⁵" (dchi2_text).

    Raises:
      ValueError when the record has no row of that setting.
    """
    if values is None:
        return GRID_NONE_SELECTED
    name = setting_row_name(values)
    if name not in record["maximum"]:
        raise ValueError(f"{path}: no table row of the setting {name}; the rows are "
                         f"{list(record['maximum'])}")
    return dchi2_text(record["maximum"][name])


def grid_table(
    records,  # function(relative) -> absolute path of a run record
    effect,  # the grid family: "pk_z", "pk_k", "lensing_efficiency" or "fastpt"
):
    """Write the result table of one grid check (Tables 12 to 15).

    The table has the columns MCMC, Postprocessing, Reference and Finer
    reference. Its first rows give the settings: one row per probe and
    per key (the FAST-PT check has two keys). Then, for the focused and
    the broad points, one row per probe gives the largest Δχ² against
    the reference of the MCMC setting, of the postprocessing setting
    and of the finer reference. The Reference cell of a Δχ² row is
    empty: the reference is the setting the distance is measured from.

    Arguments:
      records = function(relative) -> absolute path of an existing file;
                relative is looked up under RUN/tests first, then RUN.
      effect  = the grid family, as in the record file names.

    Returns:
      the markdown table text (header, separator, rows), no caption.

    Raises:
      FileNotFoundError (from records) when a record is missing;
      ValueError when a record is incomplete, belongs to another effect,
      or the focused and broad records disagree on the reference.
    """
    # Step 1: read the four scans of the effect (two probes, two banks)
    scans = {}
    paths = {}
    for probe, _, _ in GRID_PROBES:
        for bank in GRID_BANKS:
            scan, path = read_grid_scan(
                records=records,
                effect=effect,
                probe=probe,
                bank=bank,
            )
            scans[(probe, bank)] = scan
            paths[(probe, bank)] = path
    # Step 2: the two banks of one probe must share the likelihood, the keys
    # and the reference settings, since the table shows them once per probe
    for probe, _, _ in GRID_PROBES:
        focused = scans[(probe, "focused")]
        broad = scans[(probe, "broad")]
        for field in ("family", "keys", "reference", "finer"):
            if focused[field] != broad[field]:
                raise ValueError(f"{paths[(probe, 'focused')]} and "
                                 f"{paths[(probe, 'broad')]} differ in the {field}: "
                                 f"{focused[field]} against {broad[field]}")
    # Step 3: the setting rows, one per probe and key
    rows = []
    for probe, probe_text, _ in GRID_PROBES:
        focused = scans[(probe, "focused")]
        broad = scans[(probe, "broad")]
        for index, key in enumerate(focused["keys"]):
            mcmc_text = GRID_NONE_SELECTED
            if focused["selected"] is not None:
                mcmc_text = focused["selected"][index]
            post_text = GRID_NONE_SELECTED
            if broad["selected"] is not None:
                post_text = broad["selected"][index]
            rows.append([
                f"`{key}`, {probe_text}",
                mcmc_text,
                post_text,
                focused["reference"][index],
                focused["finer"][index],
            ])
    # Step 4: the Δχ² rows, one block per bank; both probes must score the
    # same number of points, since the block label states one number
    for bank in GRID_BANKS:
        counts = []
        for probe, _, _ in GRID_PROBES:
            counts.append(scans[(probe, bank)]["points"])
        if 1 != len(set(counts)):
            raise ValueError(f"the {bank} records of {effect} score different numbers "
                             f"of points: {counts}")
        rows.append([f"**Largest Δχ², {counts[0]} {bank} points**", "", "", "", ""])
        for probe, _, probe_label in GRID_PROBES:
            scan = scans[(probe, bank)]
            path = paths[(probe, bank)]
            # the record names the likelihood "shear_nla": its last part is
            # the intrinsic-alignment model of the row label
            model = scan["family"].rpartition("_")[2].upper()
            mcmc = scans[(probe, "focused")]["selected"]
            post = scans[(probe, "broad")]["selected"]
            mcmc_text = grid_maximum(
                record=scan,
                values=mcmc,
                path=path,
            )
            post_text = grid_maximum(
                record=scan,
                values=post,
                path=path,
            )
            finer_text = grid_maximum(
                record=scan,
                values=scan["finer"],
                path=path,
            )
            rows.append([f"{probe_label}, {model}", mcmc_text, post_text, "", finer_text])
    header = ["", "MCMC", "Postprocessing", "Reference", "Finer reference"]
    align = ["left", "right", "right", "right", "right"]
    return markdown_table(
        header=header,
        align=align,
        rows=rows,
    )


def table_pk_z_nodes(records):
    """Write Table 12: the redshift nodes of P(k, z).

    Records: RUN/accuracy_grid_scan/pk_z_{shear,3x2pt}_{focused,broad}
    .txt and .npz, written by accuracy_grid_scan.py --effect pk_z.
    Rows: the selected value of pk_z_refinement per probe, then the
    largest Δχ² against the reference (pk_z_refinement 8) at the focused
    and at the broad points, per probe (NLA likelihoods). Columns: the
    MCMC setting (focused selection), the postprocessing setting (broad
    selection), the reference and the finer reference. See grid_table.

    Arguments:
      records = function(relative) -> absolute path of an existing file;
                relative is looked up under RUN/tests first, then under RUN.

    Returns:
      the markdown table text (header, separator, rows), no caption.

    Raises:
      FileNotFoundError or ValueError, as grid_table.
    """
    return grid_table(
        records=records,
        effect="pk_z",
    )


def table_pk_k_nodes(records):
    """Write Table 13: the wavenumber nodes of P(k, z).

    Records: RUN/accuracy_grid_scan/pk_k_{shear,3x2pt}_{focused,broad}
    .txt and .npz, written by accuracy_grid_scan.py --effect pk_k.
    Rows and columns as Table 12, for the key pk_k_refinement (NLA
    likelihoods). See grid_table.

    Arguments:
      records = function(relative) -> absolute path of an existing file;
                relative is looked up under RUN/tests first, then under RUN.

    Returns:
      the markdown table text (header, separator, rows), no caption.

    Raises:
      FileNotFoundError or ValueError, as grid_table.
    """
    return grid_table(
        records=records,
        effect="pk_k",
    )


def table_lensing_efficiency(records):
    """Write Table 14: the scale-factor grid of the lensing efficiencies.

    Records: RUN/accuracy_grid_scan/lensing_efficiency_{shear,3x2pt}_
    {focused,broad}.txt and .npz, written by accuracy_grid_scan.py
    --effect lensing_efficiency. Rows and columns as Table 12, for the key
    lensing_efficiency_refinement (NLA likelihoods). See grid_table.

    Arguments:
      records = function(relative) -> absolute path of an existing file;
                relative is looked up under RUN/tests first, then under RUN.

    Returns:
      the markdown table text (header, separator, rows), no caption.

    Raises:
      FileNotFoundError or ValueError, as grid_table.
    """
    return grid_table(
        records=records,
        effect="lensing_efficiency",
    )


def table_fastpt_grids(records):
    """Write Table 15: the FAST-PT output and convolution grids.

    Records: RUN/accuracy_grid_scan/fastpt_{shear,3x2pt}_{focused,broad}
    .txt and .npz, written by accuracy_grid_scan.py --effect fastpt.
    The check varies the pair (fastpt_refinement, internal_accuracyboost),
    so the setting rows give each key of the pair on its own row, per
    probe. The Δχ² rows are those of Table 12, for the TATT likelihoods
    (the only ones that read the FAST-PT tables). See grid_table.

    Arguments:
      records = function(relative) -> absolute path of an existing file;
                relative is looked up under RUN/tests first, then under RUN.

    Returns:
      the markdown table text (header, separator, rows), no caption.

    Raises:
      FileNotFoundError or ValueError, as grid_table.
    """
    return grid_table(
        records=records,
        effect="fastpt",
    )


def table_photoz_conventions(records):
    """Write Table 29: the fit χ² of the default photo-z convention and the
    Δχ² of each alternative from it.

    Record: data_vector/figures/photoz_conventions_example1.json, written
    by test_photoz_conventions.py at the frozen cosmic-shear example (NLA)
    after all of its assertions passed. Rows: the default convention
    (its measured fit χ², which the test requires to agree with the frozen
    reference within 0.2), then the linear and Steffen interpolations and
    the Z_MID reading, each with its Δχ² against the default prediction.

    Arguments:
      records = function(relative) -> absolute path of an existing file;
                relative is looked up under RUN/tests first, then under RUN.

    Returns:
      the markdown table text (header, separator, rows), no caption.

    Raises:
      FileNotFoundError (from records) when the record is missing;
      ValueError when a field is missing, the record is not of a passed
      test, or it holds an alternative this table does not list.
    """
    record, path = read_json(records=records, relative=f"{FIGURES}/photoz_conventions_example1.json")
    for field in ("printed_default_chi2", "delta_chi2", "result"):
        if field not in record:
            raise ValueError(f"{path}: the record has no field '{field}'")
    # the default row calls its χ² the frozen reference: true only when the
    # test passed, since the test compares the two
    if "passed" != record["result"]:
        raise ValueError(f"{path}: the test result is '{record['result']}', not "
                         "'passed'; rerun test_photoz_conventions.py")
    # an alternative added to the test needs a row label here: refuse
    # rather than drop it from the table
    listed = []
    for key, _ in PHOTOZ_ALTERNATIVES:
        listed.append(key)
    for key in record["delta_chi2"]:
        if key not in listed:
            raise ValueError(f"{path}: the alternative '{key}' has no row in "
                             "PHOTOZ_ALTERNATIVES; add its label")
    default_chi2 = float(record["printed_default_chi2"])
    rows = [[
        "default",
        f"χ² = {dchi2_text(default_chi2)}, the "
        "[frozen reference](../frozen/reference_chi2.json)",
    ]]
    for key, label in PHOTOZ_ALTERNATIVES:
        if key not in record["delta_chi2"]:
            raise ValueError(f"{path}: the field delta_chi2 has no '{key}'")
        distance = float(record["delta_chi2"][key])
        rows.append([label, f"Δχ² = {dchi2_text(distance)}"])
    return markdown_table(
        header=["Convention", "Result"],
        align=["left", "left"],
        rows=rows,
    )


def read_nonlinear_record(
    path,  # a nonlinear_<example>.txt record
    source,  # the frozen example the record must hold
):
    """Read one HMCode2020-versus-EE2 record into its distance columns.

    test_matter_power.py (TestHalofitVsEE2) writes one text file per
    probe: a line "# source=example1; mask=frozen; ...", a line naming
    the columns, then one row per cosmology with Ω_m, n_s, 10⁹A_s and
    the Δχ² of each HMCode2020 prediction from the EE2 prediction.

    Arguments:
      path   = the record file.
      source = the frozen example the record must hold ("example1").

    Returns:
      {column name: (n_cosmologies,) array of Δχ²}, for the names of
      NONLINEAR_COLUMNS.

    Raises:
      ValueError when the source, the mask or a column is not the one
      the table states.
    """
    with open(path) as stream:
        lines = stream.read().splitlines()
    settings = {}
    names = None
    for line in lines:
        if not line.startswith("#"):
            continue
        text = line[1:].strip()
        if text.startswith("source="):
            # "source=example1; mask=frozen; HMCode2020 versus ...": keep the
            # parts written as key=value
            for part in text.split("; "):
                key, separator, value = part.partition("=")
                if "=" == separator:
                    settings[key] = value
        else:
            names = text.split()
    if source != settings.get("source"):
        raise ValueError(f"{path}: the record holds source={settings.get('source')}, "
                         f"not {source}")
    # the README table states the frozen survey mask
    if "frozen" != settings.get("mask"):
        raise ValueError(f"{path}: the record uses mask={settings.get('mask')}; "
                         "the table states the frozen mask")
    if names is None:
        raise ValueError(f"{path}: no comment line names the columns")
    values = np.loadtxt(path, comments="#", ndmin=2)
    if values.shape[1] != len(names):
        raise ValueError(f"{path}: {values.shape[1]} columns of numbers, "
                         f"{len(names)} column names")
    columns = {}
    for name in NONLINEAR_COLUMNS:
        if name not in names:
            raise ValueError(f"{path}: no column '{name}'; the columns are {names}")
        columns[name] = values[:, names.index(name)]
    return columns


def table_hmcode2020_vs_ee2(records):
    """Write Table 31: the distance of each HMCode2020 prediction from EE2.

    Records: data_vector/figures/nonlinear_example1.txt (cosmic shear) and
    nonlinear_example2.txt (3×2pt), written by test_matter_power.py
    (TestHalofitVsEE2) with the frozen survey mask. Each cell is the
    median of the Δχ² over the cosmologies of the record, followed by its
    smallest and largest value: gravity-only HMCode2020 in the first
    column, HMCode2020 with feedback in the second.

    Arguments:
      records = function(relative) -> absolute path of an existing file;
                relative is looked up under RUN/tests first, then under RUN.

    Returns:
      the markdown table text (header, separator, rows), no caption.

    Raises:
      FileNotFoundError (from records) when a record is missing;
      ValueError as read_nonlinear_record.
    """
    rows = []
    for source, label in NONLINEAR_PROBES:
        path = records(f"{FIGURES}/nonlinear_{source}.txt")
        columns = read_nonlinear_record(
            path=path,
            source=source,
        )
        row = [label]
        for name in NONLINEAR_COLUMNS:
            distances = columns[name]
            median = float(np.median(distances))
            smallest = float(np.min(distances))
            largest = float(np.max(distances))
            # the median and the smallest value round to nearest; the
            # largest is a maximum and never rounds down
            row.append(f"{dchi2_text(median, maximum=False)} "
                       f"({dchi2_text(smallest, maximum=False)}–"
                       f"{dchi2_text(largest)})")
        rows.append(row)
    return markdown_table(
        header=[
            "Probe",
            "Gravity-only HMCode2020 Δχ², median (range)",
            "HMCode2020 with feedback Δχ², median (range)",
        ],
        align=["left", "right", "right"],
        rows=rows,
    )


def fastpt_entry_probe(
    entry,  # one entry of the FAST-PT record
    path,  # the record, named in errors
):
    """Return the probe an entry of the FAST-PT record scores.

    The record writes it in the description, between the first opening
    parenthesis and the next comma: "example1 (cosmic shear, TATT, ...".

    Arguments:
      entry = the entry (dict with the field description).
      path  = the record, named in errors.

    Returns:
      the probe text, for example "cosmic shear".

    Raises:
      ValueError when the description has no "(probe," part.
    """
    description = entry.get("description", "")
    _, opening, rest = description.partition("(")
    probe, comma, _ = rest.partition(",")
    if "" == opening or "" == comma:
        raise ValueError(f"{path}: the description '{description}' does not name "
                         "its probe as '(probe, ...'")
    return probe.strip()


def table_fastpt_grid_accuracy(records):
    """Write Table 32: the largest distance of the Python FAST-PT from CFASTPT.

    Record: data_vector/figures/fastpt_grid_comparison.json, written by
    test_fastpt.py (the CFASTPT versus FASTPT sweep) with the frozen
    mask. The table reads its block default_camb_and_cosmolike (the MCMC
    CAMB and CosmoLike settings): per probe, the largest Δχ² over the
    TATT points between CFASTPT and the Python FAST-PT on its default
    grids (first column) and on its refined grids (second column).

    Arguments:
      records = function(relative) -> absolute path of an existing file;
                relative is looked up under RUN/tests first, then under RUN.

    Returns:
      the markdown table text (header, separator, rows), no caption.

    Raises:
      FileNotFoundError (from records) when the record is missing;
      ValueError when the mask is not frozen, a sweep of the block never
      ran, or a probe of the table has no entry.
    """
    record, path = read_json(records=records, relative=f"{FIGURES}/fastpt_grid_comparison.json")
    if "frozen" != record.get("mask"):
        raise ValueError(f"{path}: the record uses mask={record.get('mask')}; the "
                         "table states the frozen mask")
    if "default_camb_and_cosmolike" not in record:
        raise ValueError(f"{path}: the record has no block "
                         "'default_camb_and_cosmolike' (run test_fastpt.py)")
    # the record holds one entry per sweep; an entry still None is a sweep
    # that never ran in the run that wrote the record
    entries = {}
    for index, entry in enumerate(record["default_camb_and_cosmolike"]):
        if entry is None:
            raise ValueError(f"{path}: entry {index} of default_camb_and_cosmolike "
                             "is empty: its sweep did not run (run test_fastpt.py)")
        probe = fastpt_entry_probe(
            entry=entry,
            path=path,
        )
        entries[probe] = entry
    rows = []
    for probe, label in FASTPT_PROBES:
        if probe not in entries:
            raise ValueError(f"{path}: no entry of the probe '{probe}'; the entries "
                             f"are {list(entries)}")
        entry = entries[probe]
        for field in ("max_delta_chi2_default_grid", "max_delta_chi2_refined_grid"):
            if field not in entry:
                raise ValueError(f"{path}: the entry of '{probe}' has no '{field}'")
        default_text = dchi2_text(float(entry["max_delta_chi2_default_grid"]))
        refined_text = dchi2_text(float(entry["max_delta_chi2_refined_grid"]))
        rows.append([label, default_text, refined_text])
    return markdown_table(
        header=[
            "Probe",
            "Default FAST-PT grids, max Δχ²",
            "Refined FAST-PT grids, max Δχ²",
        ],
        align=["left", "right", "right"],
        rows=rows,
    )
