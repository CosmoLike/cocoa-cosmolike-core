r"""Read run records, format numerical results, and install README tables.

The formatting helpers keep delta chi-squared values and numerical settings
consistent across project READMEs. Record readers return both values and source
paths so a missing or malformed run is visible. Grid table builders format
power-spectrum, lensing, FastPT, photo-z and nonlinear-model records.

A project driver calls main with its figure and table definitions to redraw
figures, write result tables, and optionally install them in a README.

How to read this file
---------------------
Start with record_finder to locate a measurement in a run folder.
Then read write_tables to see how each Table calls its formatter and
how failures are reported. The final sections turn grid and covariance
results into rows. Skip the rounding rules when tracing input paths.
"""

from decimal import (
    Decimal,
    ROUND_HALF_UP,
    ROUND_UP,
)
import json
import argparse
from dataclasses import dataclass, field
import os
import shutil
import sys
import tarfile
import copy
from pathlib import Path

import yaml
import numpy as np

from .worker_process import run_worker
from .common import (
    CHI2_TOLERANCE,
    check_reference_focused_table,
    focused_table_digest,
    load_reference_focused_summary,
    make_model,
    save_npz_deterministic,
    sha256_of,
)
from .emulator import (
    _inside_sigma8_window,
    _match_matter_emulator_prescription,
    _matter_emulator_configuration,
    _matter_emulator_emul2_example,
    check_benchmark_physics,
    check_reference_physics,
    draw_matter_emulator_focused_points,
)


# The accuracy limit of every delta chi2 test (the 0.2 rule); dchi2_text
# never prints a value on either side of it as the limit itself.
LIMIT = CHI2_TOLERANCE

# The superscript digits of the powers of ten.
SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def rounded(value, decimals, maximum):
    """Return value rounded to decimals places, as a Decimal.

    The value is read from its shortest float text (repr), so a stored
    0.29 is the decimal 0.29, not the binary number just above it.

    Arguments:
      value    = a float.
      decimals = the decimal places kept (may be negative for tens).
      maximum  = True rounds away from zero (a maximum never rounds down),
                 False rounds to nearest.

    Returns:
      the rounded Decimal.
    """
    mode = ROUND_HALF_UP
    if maximum:
        mode = ROUND_UP
    return Decimal(repr(value)).quantize(Decimal(1).scaleb(-decimals), rounding=mode)


def power_text(value, maximum=True):
    """Return value as "a.bx10^n" with two significant digits.

    Arguments:
      value   = a nonzero float.
      maximum = True rounds away from zero, False to nearest.

    Returns:
      the text, for example "6.1x10-^4".
    """
    exponent = Decimal(repr(abs(value))).adjusted()
    mantissa = rounded(float(Decimal(repr(value)).scaleb(-exponent)), 1, maximum)
    # rounding 9.96 up gives 10.0: write it as 1.0 of the next decade
    if 10 <= abs(mantissa):
        mantissa = mantissa.scaleb(-1).quantize(Decimal("0.1"))
        exponent += 1
    return f"{mantissa}×10{str(exponent).translate(SUPERSCRIPT)}"


def dchi2_text(value, maximum=True):
    """Return a delta chi2 (or another score) as README text.

    The rule (Cocoa maintenance skill, Section 3.1):
      - 0 is "0";
      - 100 and above: an integer with thousands separators;
      - 1 to 100: two decimals;
      - 0.01 to 1: two significant digits (0.29, 0.015);
      - below 0.01: two significant digits in scientific notation.
    A maximum (the default) never rounds down: its last digit rounds away
    from zero. A median, a range's lower end or another central value
    passes maximum=False and rounds to nearest. A value that two digits
    would print as the 0.2 limit without being exactly 0.2 keeps a third
    digit, so the side of the limit stays visible (0.1955 is "0.196").
    The form is chosen after rounding, so 0.0099 that rounds to 0.01
    prints "0.010". A negative value keeps its sign.

    Arguments:
      value   = a float.
      maximum = True for a maximum (the default), False otherwise.

    Returns:
      the text.
    """
    if 0.0 == value:
        return "0"
    size = abs(value)
    if 100 <= abs(rounded(value, 2, maximum)):
        return f"{rounded(value, 0, maximum):,}"
    if 1 <= abs(rounded(value, 2, maximum)):
        return str(rounded(value, 2, maximum))
    if size < 0.01:
        text = power_text(value, maximum)
        # 0.0099 rounds up to 1.0x10-^2, which the fixed notation prints
        if not text.endswith("×10⁻²"):
            return text
    # two significant digits in fixed notation: the leading digit of 0.29
    # is at 10^-1 (two decimals), that of 0.0143 at 10^-2 (three decimals)
    leading = Decimal(repr(size)).adjusted()
    decimals = 1 - leading
    # rounding 0.0996 up gives 0.100: keep two digits, 0.10
    if decimals > 2 and abs(rounded(value, decimals, maximum)) >= Decimal(1).scaleb(leading + 1):
        decimals -= 1
    text = str(rounded(value, decimals, maximum))
    while LIMIT == float(text) and LIMIT != value:
        decimals += 1
        text = str(rounded(value, decimals, maximum))
    return text


def with_count(value, count):
    """Return "value (count)": a score and the points at or above the limit.

    Arguments:
      value = the largest score.
      count = the number of points at or above the limit.

    Returns:
      the text, for example "0.30 (2)".
    """
    return f"{dchi2_text(value)} ({int(count)})"


def row_text(value, row):
    """Return "value (row N)": a score and the record row it comes from."""
    return f"{dchi2_text(value)} (row {int(row)})"


def markdown_table(header, align, rows):
    """Return a markdown table.

    Arguments:
      header = the column titles.
      align  = one of "left", "right", "center" per column.
      rows   = lists of cell texts, one list per row.

    Returns:
      the table text: the header line, the separator and one line per
      row, ending without a newline.

    Raises:
      ValueError when a row has another number of cells than header.
    """
    # Check column counts so a malformed measurement cannot shift table headings.
    marks = []
    for side in align:
        if "right" == side:
            marks.append("---:")
        elif "center" == side:
            marks.append(":---:")
        else:
            marks.append("---")
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(marks) + " |"]
    for row in rows:
        if len(row) != len(header):
            raise ValueError(f"row {row} has {len(row)} cells; the header has "
                             f"{len(header)}")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def setting_text(value):
    """Return a setting as README text: 1.0 -> "1", 4e-05 -> "0.00004".

    Arguments:
      value = an int or float.

    Returns:
      the text, never in exponent notation.
    """
    if isinstance(value, int):
        return str(value)
    if float(value).is_integer():
        return str(int(value))
    # 12 significant digits remove the binary noise of 0.0002/5; Decimal
    # then writes the value without an exponent
    return format(Decimal(f"{value:.12g}"), "f")


# The run's working copies of the Evaluate examples: the MCMC settings the
# run recommends (its selections write into them; recommended_settings.tsv
# lists where they differ from tests/baseline_yamls).
EXAMPLE_YAMLS = {
    "shear": "yamls/EXAMPLE_EVALUATE1.yaml",
    "3x2pt": "yamls/EXAMPLE_EVALUATE2.yaml",
}


def read_json(
    records,  # lookup for this run
    relative,  # record path under the run
):
    """Return the parsed content of a JSON record.

    Arguments:
      records  = function(relative) -> absolute path.
      relative = the record path, relative to RUN/tests (or RUN).

    Returns:
      (content, path): the parsed JSON and the file it came from.

    Raises:
      FileNotFoundError from records when the run has no such file.
      ValueError when the file is not valid JSON.
    """
    path = records(relative)
    with open(path, encoding="utf-8") as stream:
        try:
            content = json.load(stream)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path} is not valid JSON: {error}") from error
    return content, path


def read_text(
    records,  # lookup for this run
    relative,  # record path under the run
):
    """Return the lines of a text record.

    Arguments:
      records  = function(relative) -> absolute path.
      relative = the record path, relative to RUN/tests (or RUN).

    Returns:
      (lines, path): the lines without their newline and the file.

    Raises:
      FileNotFoundError from records when the run has no such file.
    """
    path = records(relative)
    with open(path, encoding="utf-8") as stream:
        lines = stream.read().splitlines()
    return lines, path


def read_example(
    records,  # lookup for this run
    probe,  # shear or 3x2pt
    likelihoods,  # exact component names declared by the project
):
    """Read one working example and verify its probe before reading settings."""
    path = records(EXAMPLE_YAMLS[probe])
    with open(path, encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    names = list(data["likelihood"])
    expected = likelihoods[probe]
    if names != [expected]:
        raise ValueError(f"{path}: expected the likelihood {expected}, found {names}")
    return data, path


def example_settings(
    records,  # lookup for this run
    probe,  # shear or 3x2pt
    likelihoods,  # exact component names declared by the project
):
    """Return the numerical controls from the likelihood and CAMB blocks."""
    data, path = read_example(records=records, probe=probe, likelihoods=likelihoods)
    try:
        camb = data["theory"]["camb"]["extra_args"]
    except KeyError as error:
        raise ValueError(f"{path}: missing CAMB extra_args") from error
    return {
        "likelihood": dict(data["likelihood"][likelihoods[probe]]),
        "camb": dict(camb),
    }


# The marker line that precedes each generated table in a README.
MARKER = "<!-- results: {key} -->"


@dataclass(frozen=True)
class Figure:
    """One README figure.

    Fields:
      path    = the image path the README uses, relative to tests/data_vector/,
                for example "figures/native_integration_candidates.png".
      command = the producer's command line, relative to the Cocoa folder,
                with the placeholders {run} (the run folder), {tests} (RUN/tests),
                {figure} (the output image) and {folder} (its folder); empty:
                the producer needs a model, so the run's own drawing is copied.
      inputs  = records (files or folders, relative to tests/data_vector/ of the
                run) copied to the same place in the output folder before the
                command runs, for producers that redraw inside a folder of
                records.
      source  = for a copied figure (no command), the run's drawing, relative
                to the run folder; empty: tests/data_vector/<path> of the run.
    """

    path: str
    command: tuple = ()
    inputs: tuple = ()
    source: str = ""


@dataclass(frozen=True)
class Table:
    """One README result table.

    Fields:
      key       = the name of the table's marker line in the README.
      formatter = function that reads run records and returns the table text.
      options   = keyword arguments specific to this table, such as the
                  survey's likelihood names or the location of a scan.
    """

    key: str
    formatter: object
    options: dict = field(default_factory=dict)


def extract_run(
    archive,  # a run tar (.tar.xz or .tar.gz)
    project_dir,  # the project folder
    runs,  # the folder of runs inside chains/, e.g. "data_vector_tests"
):
    """Extract a run tar into chains/<runs>/ of the project.

    The run is the folder of the tar that holds summary.txt: either the
    top folder (RUN/...) or a deeper path (projects/<p>/chains/<runs>/RUN/...).
    Its files go to chains/<runs>/RUN/; other members of the tar (a job's
    Slurm logs) are listed and left out. An existing folder of that name
    is used as it is, never overwritten.

    Arguments:
      archive     = the tar file.
      project_dir = the project folder.
      runs        = the folder of runs inside chains/.

    Returns:
      the run folder (str).

    Raises:
      ValueError when the tar holds no summary.txt.
    """
    with tarfile.open(archive, mode="r:*") as stream:
        prefix = None
        for member in stream:
            parts = member.name.split("/")
            if "summary.txt" == parts[-1] and member.isfile():
                candidate = "/".join(parts[:-1])
                if prefix is None or len(candidate) < len(prefix):
                    prefix = candidate
        if prefix is None:
            raise ValueError(f"{archive} holds no summary.txt: it is not a run")
    name = prefix.split("/")[-1]
    target = os.path.join(project_dir, "chains", runs)
    run = os.path.join(target, name)
    if os.path.isdir(run):
        print(f"using the extracted run folder {run}", flush=True)
        return run
    os.makedirs(target, exist_ok=True)
    print(f"extracting {archive} into {target} (a few minutes)", flush=True)
    # a second pass from the start of the archive; each member under the
    # run folder is renamed to start at RUN/, and the data filter refuses
    # absolute paths and links leaving the folder
    skipped = []
    with tarfile.open(archive, mode="r:*") as stream:
        for member in stream:
            if member.name == prefix or member.name.startswith(prefix + "/"):
                member.name = name + member.name[len(prefix):]
                stream.extract(member, path=target, filter="data")
            elif not member.isdir():
                skipped.append(member.name)
    for path in skipped:
        print(f"left out (outside the run folder): {path}", flush=True)
    return run


def record_finder(run):
    """Return the records function of the formatters for one run folder.

    Arguments:
      run = the run folder.

    Returns:
      function(relative) -> absolute path: RUN/tests/relative when it
      exists, else RUN/relative.

    Raises (from the returned function):
      FileNotFoundError naming both candidate paths.
    """
    def records(relative):
        """Return the run's file at relative (under RUN/tests, else RUN)."""
        for root in (os.path.join(run, "tests"), run):
            path = os.path.join(root, relative)
            if os.path.exists(path):
                return path
        raise FileNotFoundError(f"the run has no {relative} (looked in "
                                f"{run}/tests and {run})")
    return records


def draw_figures(
    figures,  # the project's Figure list
    run,  # the run folder
    output,  # the output folder
    cocoa_root,  # the Cocoa folder
    folder="tests/data_vector",  # the README's folder, relative to the project
):
    """Redraw (or copy) every figure into output/<figure path>.

    Each producer runs with COCOA_TEST_RUN set to the run folder, so the
    readers of published inputs take the run's copies.

    Arguments:
      figures    = the project's Figure list.
      run        = the run folder.
      output     = the output folder.
      cocoa_root = the Cocoa folder (the producers' working folder).
      folder     = the README's folder relative to the project; the run keeps
                   its copy of that folder at RUN/<folder>.

    Returns:
      list of (figure path, "redrawn" / "copied" / failure text).
    """
    environment = dict(os.environ)
    environment["COCOA_TEST_RUN"] = run
    results = []
    for figure in figures:
        target = os.path.join(output, figure.path)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        if not figure.command:
            source = os.path.join(run, folder, figure.path)
            if figure.source:
                source = os.path.join(run, figure.source)
            if not os.path.isfile(source):
                results.append((figure.path, f"FAILED: the run has no {source}"))
                continue
            shutil.copyfile(source, target)
            results.append((figure.path, "copied from the run"))
            continue
        for relative in figure.inputs:
            source = os.path.join(run, folder, relative)
            copy = os.path.join(output, relative)
            if os.path.isdir(source):
                shutil.copytree(source, copy, dirs_exist_ok=True)
            else:
                os.makedirs(os.path.dirname(copy), exist_ok=True)
                shutil.copyfile(source, copy)
        # the run's drawing may sit in a copied folder: remove it, so only a
        # redrawn figure is found below
        if os.path.exists(target):
            os.remove(target)
        fields = {
            "run": run,
            "tests": os.path.join(run, "tests"),
            "figure": target,
            "folder": os.path.dirname(target),
        }
        argv = [sys.executable]
        for part in figure.command:
            argv.append(part.format(**fields))
        # run_worker, not subprocess.run: on Linux an OpenMP parent may sit on
        # one core, and a child started from it inherits that one core;
        # run_worker starts the child with the rank's original CPU set
        finished = run_worker(
            args=argv,
            cwd=cocoa_root,
            env=environment,
            capture_output=True,
            text=True,
        )
        if 0 != finished.returncode or not os.path.isfile(target):
            last = (finished.stderr or finished.stdout).strip().splitlines()[-3:]
            results.append((figure.path, "FAILED: " + " / ".join(last)))
            continue
        results.append((figure.path, "redrawn"))
    return results


def write_tables(
    tables,  # the project's Table list
    run,  # the run folder
):
    """Write every table from the run's records.

    Arguments:
      tables = the project's Table list.
      run    = the run folder.

    Returns:
      (texts, failures): {key: table text} and {key: error text}.
    """
    records = record_finder(run=run)
    texts = {}
    failures = {}
    for table in tables:
        try:
            texts[table.key] = table.formatter(records, **table.options)
        except (FileNotFoundError, KeyError, ValueError) as error:
            failures[table.key] = f"{type(error).__name__}: {error}"
    return texts, failures


def results_text(
    readme,  # the README, relative to the project
    run,  # the run folder
    texts,  # {key: table text}
    failures,  # {key: error text}
    figure_results,  # the list of draw_figures
):
    """Return README_results.md: every table under its key, then the figures.

    Arguments:
      readme         = the README, relative to the project.
      run            = the run folder.
      texts          = the written tables.
      failures       = the tables that could not be written.
      figure_results = the figures and what happened to each.

    Returns:
      the markdown text.
    """
    # Failed tables remain visible in the run report rather than silently disappearing.
    lines = [
        f"# README results of run {os.path.basename(os.path.normpath(run))}",
        "",
        "Each table below replaces the table that follows the line",
        f"`<!-- results: KEY -->` in {readme} (or run this",
        "script again with --install).",
        "",
    ]
    if figure_results:
        lines[4] = "script again with --install). The figures are in this folder,"
        lines.insert(5, "under the paths the README uses.")
    for key, text in texts.items():
        lines.append(f"## {key}")
        lines.append("")
        lines.append(text)
        lines.append("")
    if failures:
        lines.append("## Tables not written")
        lines.append("")
        for key, error in failures.items():
            lines.append(f"- {key}: {error}")
        lines.append("")
    if figure_results:
        lines.append("## Figures")
        lines.append("")
        for path, status in figure_results:
            lines.append(f"- {path}: {status}")
    return "\n".join(lines) + "\n"


def install_tables(
    readme,  # the README path
    texts,  # {key: table text}
):
    """Replace each marked table of the README with its written text.

    The table is the block of lines starting with "|" that follows the
    marker line, after the caption (any lines between them stay).

    Arguments:
      readme = the README path.
      texts  = {key: table text}.

    Returns:
      (changed, missing): the keys whose table changed and the keys the
      README has no marker for.

    Raises:
      ValueError when a marker is repeated or has no table after it.
    """
    lines = open(readme).read().split("\n")
    changed = []
    missing = []
    for key, text in texts.items():
        marker = MARKER.format(key=key)
        if lines.count(marker) > 1:
            raise ValueError(f"{readme} has marker {key!r} more than once. "
                             "Remove the duplicate before installing tables.")
        if marker not in lines:
            missing.append(key)
            continue
        start = lines.index(marker) + 1
        # the first table line after the marker, then its last line
        while start < len(lines) and not lines[start].startswith("|"):
            if lines[start].startswith("<!-- results:"):
                raise ValueError(f"{readme}: the marker of {key} has no table "
                                 "before the next marker")
            start += 1
        if start == len(lines):
            raise ValueError(f"{readme}: the marker of {key} has no table after it")
        end = start
        while end < len(lines) and lines[end].startswith("|"):
            end += 1
        new = text.split("\n")
        if lines[start:end] != new:
            lines[start:end] = new
            changed.append(key)
    with open(readme, "w") as stream:
        stream.write("\n".join(lines))
    return changed, missing


def main(
    project_dir,  # the project folder
    figures,  # the project's Figure list
    tables,  # the project's Table list
    argv=None,  # the command-line arguments (None: sys.argv)
    readme="tests/data_vector/README.md",  # the README, relative to the project
    runs="data_vector_tests",  # the folder of runs inside chains/
):
    """Write (and with --install, install) a run's figures and tables.

    Arguments:
      project_dir = the project folder.
      figures     = the project's Figure list.
      tables      = the project's Table list.
      argv        = the command-line arguments, None for sys.argv.
      readme      = the README the tables and figures belong to, relative to
                    the project; figure paths are relative to its folder.
      runs        = the folder of runs inside chains/ (data_vector_tests,
                    covariance_tests).

    Returns:
      0 when every figure and table was written, 1 otherwise.
    """
    parser = argparse.ArgumentParser(
        description="Redraw the README figures and write its result tables from a run")
    parser.add_argument("--run", required=True,
                        help="the run: RUN.tar.xz or an extracted run folder")
    parser.add_argument("--output", default=None,
                        help="output folder (default chains/readme_results/<run> "
                             "in the project)")
    parser.add_argument("--install", action="store_true",
                        help=f"copy the figures beside {readme} and replace its "
                             "marked tables")
    parser.add_argument("--tables-only", action="store_true",
                        help="write the tables, draw no figure")
    args = parser.parse_args(argv)
    project_dir = os.path.abspath(project_dir)
    cocoa_root = os.path.dirname(os.path.dirname(project_dir))

    # Step 1: the run folder.
    run = os.path.abspath(args.run)
    if os.path.isfile(run):
        run = extract_run(archive=run, project_dir=project_dir, runs=runs)
    if not os.path.isfile(os.path.join(run, "summary.txt")):
        raise ValueError(f"{run} is not a run folder: it has no summary.txt")
    _warn_failed_steps(Path(run) / "summary.txt")
    name = os.path.basename(os.path.normpath(run))
    output = args.output or os.path.join(project_dir, "chains", "readme_results", name)
    output = os.path.abspath(output)

    # draw_figures removes an old image before calling its producer.
    # Check the N-models destination before touching any previous results.
    if not args.tables_only:
        from .freeze import checked_chains_file

        for figure in figures:
            if figure.command and "plot_nmodels_accuracy.py" == Path(figure.command[0]).name:
                checked_chains_file(
                    project=project_dir,
                    filename=Path(output) / "README_results.md",
                )
                checked_chains_file(
                    project=project_dir,
                    filename=Path(output) / figure.path,
                )
    os.makedirs(output, exist_ok=True)

    # Step 2: the figures, then the tables.
    figure_results = []
    if not args.tables_only:
        figure_results = draw_figures(
            figures=figures,
            run=run,
            output=output,
            cocoa_root=cocoa_root,
            folder=os.path.dirname(readme),
        )
    texts, failures = write_tables(
        tables=tables,
        run=run,
    )
    path = os.path.join(output, "README_results.md")
    with open(path, "w") as stream:
        stream.write(results_text(
            readme=readme,
            run=run,
            texts=texts,
            failures=failures,
            figure_results=figure_results,
        ))
    for figure_path, status in figure_results:
        print(f"{figure_path}: {status}", flush=True)
    for key, error in failures.items():
        print(f"table {key} NOT WRITTEN: {error}", flush=True)
    print(f"wrote {path} ({len(texts)} tables)", flush=True)

    # Step 3: --install copies the figures and replaces the tables.
    figure_failed = False
    for unused_path, status in figure_results:
        if status.startswith("FAILED"):
            figure_failed = True
    if args.install:
        data_vector = os.path.join(project_dir, os.path.dirname(readme))
        for figure_path, status in figure_results:
            if not status.startswith("FAILED"):
                shutil.copyfile(os.path.join(output, figure_path),
                                os.path.join(data_vector, figure_path))
        changed, missing = install_tables(
            readme=os.path.join(project_dir, readme),
            texts=texts,
        )
        print(f"README tables changed: {', '.join(changed) or 'none'}", flush=True)
        if missing:
            print(f"README has no marker for: {', '.join(missing)}", flush=True)
            figure_failed = True
        print(f"review with: git -C {project_dir} diff", flush=True)
    if failures or figure_failed:
        return 1
    return 0


# Grid and nonlinear-model result tables.

# The shared number notation of every README table (dchi2_text) and the
# markdown writer (markdown_table).

# The folder of the installed records, relative to the tests folder.
FIGURES = "data_vector/figures"

# The folder of the grid-scan records, relative to the run folder: the
# text record and the .npz of every Delta chi^2 of each scan.
GRID_SCANS = "accuracy_grid_scan"

# The probes of the grid checks, in the README's row order: the probe
# name in the record file names, its name inside a setting-row label
# ("`pk_z_refinement`, cosmic shear") and at the start of a Delta chi^2-row label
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

# The photo-z alternatives of Table 31, in the README's row order: the key
# in the record's delta_chi2 field and the row label.
PHOTOZ_ALTERNATIVES = (
    ("linear", "linear"),
    ("steffen", "Steffen"),
    ("Z_MID", "Z_MID"),
)

# The probes of Table 33, in the README's row order: the frozen example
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

# The probes of Table 34, in the README's row order: the probe name the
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
    of the Delta chi^2 against the reference over the points), and a last
    line with the selected setting. This function reads those lines
    back. The table keeps three significant digits of each largest Delta chi^2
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
        printed  = {row name: largest Delta chi^2 as the table prints it (str)}.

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
    """Read one grid scan: its text record and the full Delta chi^2 of its .npz.

    The scan writes <effect>_<probe>_<bank>.txt and, beside it, an .npz
    with the array deltas: one row per point, one column per setting in
    the order of the text table (the arrays vectors_<row name> follow the
    same order). The text gives the settings and the selection; the .npz
    gives each largest Delta chi^2 at full precision. Two checks tie the files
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
      maximum = {row name: largest Delta chi^2 over the points (float)}, and the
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
    # the largest Delta chi^2 of each setting over the points (one column each)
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
    """Return the largest Delta chi^2 of one setting of a grid record as README text.

    Arguments:
      record = the read_grid_scan dict (with the field maximum).
      values = the setting values, or None when the selection chose no
               setting (the cell then reads "none").
      path   = the record, named in errors.

    Returns:
      the cell text, for example "1.7x10-^5" (dchi2_text).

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
    """Write the result table of one grid check (Tables 13 to 16).

    The table has the columns MCMC, Postprocessing, Reference and Finer
    reference. Its first rows give the settings: one row per probe and
    per key (the FAST-PT check has two keys). Then, for the focused and
    the broad points, one row per probe gives the largest Delta chi^2 against
    the reference of the MCMC setting, of the postprocessing setting
    and of the finer reference. The Reference cell of a Delta chi^2 row is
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
    # Step 4: the Delta chi^2 rows, one block per bank; both probes must score the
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
    """Write Table 13: the redshift nodes of P(k, z).

    Records: RUN/accuracy_grid_scan/pk_z_{shear,3x2pt}_{focused,broad}
    .txt and .npz, written by accuracy_grid_scan.py --effect pk_z.
    Rows: the selected value of pk_z_refinement per probe, then the
    largest Delta chi^2 against the reference (pk_z_refinement 8) at the focused
    and at the broad points, per probe (NLA likelihoods). Columns: the
    MCMC setting (focused selection), the postprocessing setting (broad
    selection), the reference and the finer reference. See grid_table.

    Arguments:
      records = function(relative) -> absolute path of an existing file;
                relative is looked up under RUN/tests first, then under RUN.

    Returns:
      the markdown table text (header, separator, rows), no caption.

    Raises:
      FileNotFoundError if a grid record is missing. ValueError if the
      focused and broad runs use different references or omit a setting.
    """
    return grid_table(
        records=records,
        effect="pk_z",
    )


def table_pk_k_nodes(records):
    """Write Table 14: the wavenumber nodes of P(k, z).

    Records: RUN/accuracy_grid_scan/pk_k_{shear,3x2pt}_{focused,broad}
    .txt and .npz, written by accuracy_grid_scan.py --effect pk_k.
    Rows and columns as Table 13, for the key pk_k_refinement (NLA
    likelihoods). See grid_table.

    Arguments:
      records = function(relative) -> absolute path of an existing file;
                relative is looked up under RUN/tests first, then under RUN.

    Returns:
      the markdown table text (header, separator, rows), no caption.

    Raises:
      FileNotFoundError if a grid record is missing. ValueError if the
      focused and broad runs use different references or omit a setting.
    """
    return grid_table(
        records=records,
        effect="pk_k",
    )


def table_lensing_efficiency(records):
    """Write Table 15: the scale-factor grid of the lensing efficiencies.

    Records: RUN/accuracy_grid_scan/lensing_efficiency_{shear,3x2pt}_
    {focused,broad}.txt and .npz, written by accuracy_grid_scan.py
    --effect lensing_efficiency. Rows and columns as Table 13, for the key
    lensing_efficiency_refinement (NLA likelihoods). See grid_table.

    Arguments:
      records = function(relative) -> absolute path of an existing file;
                relative is looked up under RUN/tests first, then under RUN.

    Returns:
      the markdown table text (header, separator, rows), no caption.

    Raises:
      FileNotFoundError if a grid record is missing. ValueError if the
      focused and broad runs use different references or omit a setting.
    """
    return grid_table(
        records=records,
        effect="lensing_efficiency",
    )


def table_fastpt_grids(records):
    """Write Table 16: the FAST-PT output and convolution grids.

    Records: RUN/accuracy_grid_scan/fastpt_{shear,3x2pt}_{focused,broad}
    .txt and .npz, written by accuracy_grid_scan.py --effect fastpt.
    The check varies the pair (fastpt_refinement, internal_accuracyboost),
    so the setting rows give each key of the pair on its own row, per
    probe. The Delta chi^2 rows are those of Table 13, for the TATT likelihoods
    (the only ones that read the FAST-PT tables). See grid_table.

    Arguments:
      records = function(relative) -> absolute path of an existing file;
                relative is looked up under RUN/tests first, then under RUN.

    Returns:
      the markdown table text (header, separator, rows), no caption.

    Raises:
      FileNotFoundError if a grid record is missing. ValueError if the
      focused and broad runs use different references or omit a setting.
    """
    return grid_table(
        records=records,
        effect="fastpt",
    )


def table_photoz_conventions(records):
    """Write Table 31: the fit chi^2 of the default photo-z convention and the
    Delta chi^2 of each alternative from it.

    Record: data_vector/figures/photoz_conventions_example1.json, written
    by test_photoz_conventions.py at the frozen cosmic-shear example (NLA)
    after all of its assertions passed. Rows: the default convention
    (its measured fit chi^2, which the test requires to agree with the frozen
    reference within 0.2), then the linear and Steffen interpolations and
    the Z_MID reading, each with its Delta chi^2 against the default prediction.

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
    # the default row calls its chi^2 the frozen reference: true only when the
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


def _warn_failed_steps(summary):
    """Report the last status of each step, including steps run again on resume."""
    states = {}
    for line in summary.read_text().splitlines():
        fields = line.split()
        if not fields or fields[0] in ("stage", "#") or line.lstrip().startswith("#"):
            continue
        if len(fields) >= 3:
            states[fields[1]] = fields[2]
    for step, status in states.items():
        if "0" != status:
            print(f"WARNING: {step} failed. Its record may be the committed one.")


def check_nonlinear_pair(paths):
    """Check the two HMCode records before drawing either the figure or table.

    The first header names the probe, mask and frozen configuration.
    Two legacy files can be redrawn together, with an explicit warning
    that their common settings cannot be verified.
    """
    import warnings

    settings = []
    for path, (source, _) in zip(paths, NONLINEAR_PROBES, strict=True):
        with open(path) as stream:
            line = stream.readline().removeprefix("#").strip()
        if line.split()[-2:] == list(NONLINEAR_COLUMNS):
            settings.append(None)
            continue
        first, _, rest = line.partition("; ")
        if f"source={source}" != first or not rest.startswith("mask="):
            raise ValueError(f"{path}: expected source={source} and a survey mask.")
        settings.append(rest)
    if settings[0] != settings[1]:
        raise ValueError(
            f"{paths[0]} and {paths[1]} do not identify the same mask and "
            "frozen settings. Recompute both nonlinear comparisons together."
        )
    if settings[0] is None:
        warnings.warn(
            f"{paths[0]} and {paths[1]} have no source headers. "
            "Their mask and frozen settings cannot be verified.",
            stacklevel=2,
        )


def read_nonlinear_record(
    path,  # a nonlinear_<example>.txt record
    source,  # the frozen example the record must hold
):
    """Read one HMCode2020-versus-EE2 record into its distance columns.

    test_matter_power.py (TestHalofitVsEE2) writes one text file per
    probe: a line "# source=example1; mask=frozen; ...", a line naming
    the columns, then one row per cosmology with Omega_m, n_s, 10^9A_s and
    the Delta chi^2 of each HMCode2020 prediction from the EE2 prediction.

    Arguments:
      path   = the record file.
      source = the frozen example the record must hold ("example1").

    Returns:
      {column name: (n_cosmologies,) array of Delta chi^2}, for the names of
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
    if settings and source != settings.get("source"):
        raise ValueError(f"{path}: the record holds source={settings.get('source')}, "
                         f"not {source}")
    # the README table states the frozen survey mask
    if settings and "frozen" != settings.get("mask"):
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
    """Write Table 33: the distance of each HMCode2020 prediction from EE2.

    Records: data_vector/figures/nonlinear_example1.txt (cosmic shear) and
    nonlinear_example2.txt (3x2pt), written by test_matter_power.py
    (TestHalofitVsEE2) with the frozen survey mask. Each cell is the
    median of the Delta chi^2 over the cosmologies of the record, followed by its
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
    paths = [records(f"{FIGURES}/nonlinear_{source}.txt") for source, _ in NONLINEAR_PROBES]
    check_nonlinear_pair(paths)
    rows = []
    for path, (source, label) in zip(paths, NONLINEAR_PROBES, strict=True):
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
    """Write Table 34: the largest distance of the Python FAST-PT from CFASTPT.

    Record: data_vector/figures/fastpt_grid_comparison.json, written by
    test_fastpt.py (the CFASTPT versus FASTPT sweep) with the frozen
    mask. The table reads its block default_camb_and_cosmolike (the MCMC
    CAMB and CosmoLike settings): per probe, the largest Delta chi^2 over the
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


# Covariance-profile and convergence tables.


# The three numerical profiles and the two halo refinements, in the order
# of the README.
PROFILES = ("mcmc", "midpoint", "postprocessing")
HALO_TRIALS = ("postprocessing", "halo_128", "halo_256")
# The README names of the profiles and matrices.
PROFILE_TITLES = {
    "mcmc": "MCMC",
    "midpoint": "Midpoint",
    "postprocessing": "Postprocessing",
    "halo_128": "`halo_128`",
    "halo_256": "`halo_256`",
}
# The FoM targets of convergence.json, with their README column titles.
TARGETS = (
    ("w0_wa", "$`(w_0,w_a)`$"),
    ("As_Om_w0wa", "$`(10^9A_s,\\Omega_m)`$, dark energy free"),
    ("As_Om_lcdm", "$`(10^9A_s,\\Omega_m)`$, ΛCDM"),
)
# The profile pairs of the two comparison tables, as convergence.json
# names them ("first__second").
PROFILE_PAIRS = ("mcmc__midpoint", "mcmc__postprocessing", "midpoint__postprocessing")
HALO_PAIRS = ("postprocessing__halo_128", "halo_128__halo_256", "postprocessing__halo_256")
# The PTE thresholds of the goodness-of-fit diagnostics.
THRESHOLDS = ("0.05", "0.01")


def covariance_read_json(records, relative):
    """Return the parsed JSON record at relative.

    Arguments:
      records  = function(relative) -> absolute path.
      relative = the record, relative to the run folder.

    Returns:
      the parsed object.

    Raises:
      FileNotFoundError from records; ValueError naming the file when it
      is not valid JSON.
    """
    path = records(relative)
    with open(path) as stream:
        try:
            return json.load(stream)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path} is not valid JSON: {error}") from error


def covariance_field(mapping, key, where):
    """Return mapping[key], or fail naming the record and the key.

    Raises:
      KeyError naming where and key when the key is missing.
    """
    if key not in mapping:
        raise KeyError(f"{where} has no {key!r}")
    return mapping[key]


def covariance_setting_text(value):
    """Return a setting as the README writes it: exact, integers grouped.

    Settings keep every digit (Section 3.1 of the Cocoa maintenance
    skill): 65000 is "65,000", 1.525 is "1.525", 45.0 is "45".

    Arguments:
      value = an int or float.

    Returns:
      the text.
    """
    number = float(value)
    if number == int(number):
        return f"{int(number):,}"
    return f"{number:g}"


def signed_percent(fraction, maximum=False):
    """Return a signed fractional change as a percentage.

    The size follows dchi2_text with an explicit sign: 4.12e-5 is
    "+4.1x10-^3%". A change rounds to nearest; a change chosen as the
    largest in magnitude passes maximum=True and rounds away from zero.

    Arguments:
      fraction = the fractional change (0.01 = 1%).
      maximum  = True for the largest of several changes.

    Returns:
      the text.
    """
    percent = 100.0 * fraction
    if 0.0 == percent:
        return "0%"
    sign = "+"
    if percent < 0.0:
        sign = "−"
    return sign + dchi2_text(abs(percent), maximum=maximum) + "%"


def table_profile_settings(records):
    """Table: the settings of the MCMC, Midpoint and Postprocessing matrices.

    Records: plan.json, its "trials" (the covariance controls) and
    "profiles" (the data-vector and CAMB settings each profile mirrors).
    Two rows share a key name: the native nonlimber_accuracyboost is the
    data-vector setting of the profile, the effective FFTLog distance
    factor the covariance's own (trials accuracy_parameters).
    The halo level is the trial's integration_accuracy_halo when it sets
    one, else the inherited integration_accuracy.

    Raises:
      FileNotFoundError, KeyError naming a missing field.
    """
    # Distinguish native data-vector controls from covariance integration controls.
    plan = covariance_read_json(records, "plan.json")
    trials = covariance_field(plan, "trials", "plan.json")
    profiles = covariance_field(plan, "profiles", "plan.json")
    rows_spec = (
        ("Shared core table factor `core_accuracyboost`", "trial", "core_accuracyboost"),
        ("Gaussian radial level `integration_accuracy_limber`", "trial",
         "integration_accuracy_limber"),
        ("Gaussian nodes per radial panel", "trial", "limber_nquad"),
        ("Halo level `integration_accuracy_halo`, inherited", "halo", None),
        ("Signal cutoff `ell_max`", "trial", "ell_max"),
        ("Data-vector exclusive non-Limber cap", "profile", "lmax_nonlimber"),
        ("Covariance last corrected multipole `nonlimber_lmax`", "trial", "nonlimber_lmax"),
        ("Native `nonlimber_accuracyboost`", "profile", "nonlimber_accuracyboost"),
        ("Effective FFTLog distance factor", "accuracy", "nonlimber_accuracyboost"),
        ("FFTLog distance samples", "trial", "nonlimber_nchi"),
        ("CAMB `AccuracyBoost`", "profile", "AccuracyBoost"),
        ("CAMB `k_per_logint`", "profile", "k_per_logint"),
        ("CAMB input `kmax` in inverse Mpc", "profile", "kmax"),
        ("Likelihood `kmax_boltzmann` in inverse Mpc", "profile", "kmax_boltzmann"),
        ("Effective CAMB range in inverse Mpc", "profile", "effective_kmax"),
    )
    rows = []
    for title, source, key in rows_spec:
        row = [title]
        for name in PROFILES:
            trial = covariance_field(trials, name, "plan.json trials")
            if "trial" == source:
                value = covariance_field(trial, key, f"plan.json trials {name}")
            elif "accuracy" == source:
                value = covariance_field(covariance_field(trial, "accuracy_parameters", f"plan.json trials {name}"),
                              key, f"plan.json trials {name} accuracy_parameters")
            elif "profile" == source:
                value = covariance_field(covariance_field(profiles, name, "plan.json profiles"), key,
                              f"plan.json profiles {name}")
            else:
                parameters = covariance_field(trial, "accuracy_parameters", f"plan.json trials {name}")
                value = parameters.get("integration_accuracy_halo",
                                       covariance_field(trial, "integration_accuracy",
                                             f"plan.json trials {name}"))
            row.append(covariance_setting_text(value))
        rows.append(row)
    header = ["Setting", "MCMC", "Midpoint", "Postprocessing"]
    return markdown_table(header=header, align=["left", "right", "right", "right"],
                          rows=rows)


def table_halo_settings(records):
    """Table: the halo integration of the Postprocessing matrix and its refinements.

    Records: plan.json "trials" of postprocessing, halo_128 and halo_256.
    The radial, mass and tree rules must share one node count; the
    function stops otherwise, because the table has one column for them.

    Raises:
      FileNotFoundError, KeyError naming a missing field; ValueError when
      the three node counts of a trial differ.
    """
    # One displayed halo-node value is valid only if all three rules agree.
    plan = covariance_read_json(records, "plan.json")
    trials = covariance_field(plan, "trials", "plan.json")
    rows = []
    for name in HALO_TRIALS:
        trial = covariance_field(trials, name, "plan.json trials")
        where = f"plan.json trials {name}"
        nodes = set()
        for key in ("radial_nquad", "halo_mass_nquad", "tree_nquad"):
            nodes.add(int(covariance_field(trial, key, where)))
        if 1 != len(nodes):
            raise ValueError(f"{where}: the radial, mass and tree rules have "
                             f"different node counts {sorted(nodes)}")
        parameters = covariance_field(trial, "accuracy_parameters", where)
        level = parameters.get("integration_accuracy_halo",
                               covariance_field(trial, "integration_accuracy", where))
        rows.append([f"`{name}`", covariance_setting_text(level), covariance_setting_text(nodes.pop()),
                     covariance_setting_text(covariance_field(trial, "tree_npanel", where))])
    header = ["Matrix", "Halo level", "Nodes per radial, mass and tree panel",
              "Tree panels"]
    return markdown_table(header=header, align=["left", "right", "right", "right"],
                          rows=rows)


def comparison_rows(records, pairs):
    """Return the rows of a FoM comparison table for the given profile pairs.

    Each row: the pair, the signed FoM change of each target (second
    against first), and the change of a marginalized error that is
    largest in magnitude, with its sign and parameter.

    Raises:
      FileNotFoundError, KeyError naming a missing pair or field.
    """
    # Preserve signed FoM shifts and identify the largest marginalized-error change.
    record = covariance_read_json(records, "convergence.json")
    comparisons = covariance_field(record, "comparisons", "convergence.json")
    rows = []
    for pair in pairs:
        comparison = covariance_field(comparisons, pair, "convergence.json comparisons")
        first, second = pair.split("__")
        row = [f"{PROFILE_TITLES[first]} → {PROFILE_TITLES[second]}"]
        fom = covariance_field(comparison, "fom", f"convergence.json comparisons {pair}")
        for target, unused_title in TARGETS:
            row.append(signed_percent(covariance_field(fom, target, f"comparisons {pair} fom")))
        sigma = covariance_field(comparison, "sigma", f"convergence.json comparisons {pair}")
        largest = None
        for parameter, change in sigma.items():
            if largest is None or abs(change) > abs(sigma[largest]):
                largest = parameter
        row.append(f"{signed_percent(sigma[largest], maximum=True)} (`{largest}`)")
        rows.append(row)
    return rows


def comparison_header():
    """Return the header of the FoM comparison tables."""
    header = ["Change"]
    for unused_target, title in TARGETS:
        header.append(f"FoM {title}")
    header.append("Largest error change (parameter)")
    return header


def table_profile_fom_changes(records):
    """Table: signed FoM and error changes between the three profiles.

    Records: convergence.json "comparisons" of mcmc__midpoint,
    mcmc__postprocessing and midpoint__postprocessing (fractional changes;
    printed in percent).

    Raises:
      FileNotFoundError, KeyError naming a missing pair or field.
    """
    return markdown_table(header=comparison_header(), align=["left"] + ["right"] * 4,
                          rows=comparison_rows(records, PROFILE_PAIRS))


def table_halo_fom_changes(records):
    """Table: signed FoM and error changes of the halo refinements.

    Records: convergence.json "comparisons" of postprocessing__halo_128,
    halo_128__halo_256 and postprocessing__halo_256.

    Raises:
      FileNotFoundError, KeyError naming a missing pair or field.
    """
    return markdown_table(header=comparison_header(), align=["left"] + ["right"] * 4,
                          rows=comparison_rows(records, HALO_PAIRS))


def table_goodness_of_fit(records):
    """Table: the goodness-of-fit of every matrix on the shared mocks.

    Records: convergence.json "diagnostics": "n_mocks", "degrees_of_freedom",
    and per matrix "originals"/<name>/"gof" (the mean chi-square and the
    fractions of mocks with PTE below 0.05 and 0.01); per pair
    "original_pairs" (the fraction of mocks whose verdict at each threshold
    differs between the two matrices, in either direction).

    Raises:
      FileNotFoundError, KeyError naming a missing field.
    """
    record = covariance_read_json(records, "convergence.json")
    diagnostics = covariance_field(record, "diagnostics", "convergence.json")
    originals = covariance_field(diagnostics, "originals", "convergence.json diagnostics")
    pairs = covariance_field(diagnostics, "original_pairs", "convergence.json diagnostics")
    rows = []
    for name in PROFILES + HALO_TRIALS[1:]:
        gof = covariance_field(covariance_field(originals, name, "diagnostics originals"), "gof",
                    f"diagnostics originals {name}")
        rejection = covariance_field(gof, "rejection_fraction", f"originals {name} gof")
        row = [PROFILE_TITLES[name],
               dchi2_text(covariance_field(covariance_field(gof, "chi2", f"originals {name} gof"), "mean",
                                f"originals {name} gof chi2"), maximum=False)]
        for threshold in THRESHOLDS:
            row.append(dchi2_text(covariance_field(rejection, threshold,
                                        f"originals {name} rejection_fraction"),
                                  maximum=False))
        rows.append(row)
    # the largest fraction of mocks that change verdict between any two
    # matrices, at each threshold
    changed = []
    for threshold in THRESHOLDS:
        largest = 0.0
        for pair, verdicts in pairs.items():
            entry = covariance_field(verdicts, threshold, f"original_pairs {pair}")
            share = (covariance_field(entry, "first_reject_second_accept_fraction", pair)
                     + covariance_field(entry, "first_accept_second_reject_fraction", pair))
            largest = max(largest, share)
        changed.append(dchi2_text(largest))
    rows.append(["Largest share of mocks that change verdict between a compared pair "
                 "(the rows of Tables 3 and 4)", "–"] + changed)
    header = [
        f"Matrix ({covariance_setting_text(covariance_field(diagnostics, 'n_mocks', 'diagnostics'))} mocks, "
        f"{covariance_setting_text(covariance_field(diagnostics, 'degrees_of_freedom', 'diagnostics'))} "
        "degrees of freedom)",
        "Mean $`\\chi^2`$",
        "Share with PTE < 0.05",
        "Share with PTE < 0.01",
    ]
    return markdown_table(header=header, align=["left", "right", "right", "right"],
                          rows=rows)


def table_component_swaps(records):
    """Table: the FoM change when one component of Postprocessing is replaced.

    Records: convergence.json "diagnostics"/"swaps": each replacement's
    component, source matrix, status and fractional FoM shifts against
    Postprocessing. A replacement whose status is not "valid" (an
    indefinite mixed total) prints its status instead of shifts.

    Raises:
      FileNotFoundError, KeyError naming a missing field.
    """
    # An indefinite mixed covariance has no meaningful FoM shift to display.
    record = covariance_read_json(records, "convergence.json")
    swaps = covariance_field(covariance_field(record, "diagnostics", "convergence.json"), "swaps",
                  "convergence.json diagnostics")
    names = {"gaussian": "G", "ssc": "SSC", "cng": "cNG"}
    rows = []
    for key, swap in swaps.items():
        component = covariance_field(swap, "component", f"swaps {key}")
        source = covariance_field(swap, "source", f"swaps {key}")
        row = [f"{names.get(component, component)} from {PROFILE_TITLES.get(source, source)}"]
        if "valid" != covariance_field(swap, "status", f"swaps {key}"):
            for unused_target in TARGETS:
                row.append(f"({swap['status']})")
        else:
            shifts = covariance_field(covariance_field(swap, "shifts", f"swaps {key}"), "fom", f"swaps {key} shifts")
            for target, unused_title in TARGETS:
                row.append(signed_percent(covariance_field(shifts, target, f"swaps {key} shifts fom")))
        rows.append(row)
    header = ["Postprocessing with one component replaced"]
    for unused_target, title in TARGETS:
        header.append(f"FoM {title}")
    return markdown_table(header=header, align=["left"] + ["right"] * 3, rows=rows)


# Write the E5 focused tables of a saved Fisher reference folder.
#
# E5 compares the EMUL2 and CAMB predictions at 25 broad and 25 focused
# points of each probe. The focused points are drawn from the Fisher
# region of the probe's saved reference folder (tests/fisher_reference/
# for cosmic shear, tests/fisher_reference/3x2pt/ for 3x2pt). That folder
# is the committed definition of the region: reference.json holds the
# Fisher names, center and prior bounds, bounded_covariance.txt the
# covariance (common.load_reference_focused_summary). No Fisher archive or
# bounded-sample file is read.
#
# The draw is the shared one (common.draw_focused_rows through
# emulator.draw_matter_emulator_focused_points): 13 rows inside the joint
# 68% Fisher region and 12 between the joint 68% and 95% regions, from a
# fixed seed. This module only writes the draw in the four formats the
# readers expect:
#   - focused_25_joint.txt   every benchmark coordinate, one row per point
#                            (E5, test_emul2 and the native checks);
#   - focused_25.txt         the cosmological columns only (the Fisher
#                            names the survey likelihood does not declare
#                            in its params block, in the Fisher order);
#   - focused_nuisance_25.npz the Fisher coordinates, the proposal numbers
#                            and the NLA and TATT values of the coordinates
#                            outside the Fisher (native integration check),
#                            written with fixed zip metadata
#                            (common.save_npz_deterministic), so the same
#                            draw always gives the same bytes; it is pinned
#                            by a fingerprint of the parameter names, values
#                            and seed (common.focused_table_digest).
#   - joint_points.json      the inputs and draw settings behind both tables.
# The project driver tests/fisher_region.py (mode draw) calls it.


# The seed of the E5 focused draw: the comparison's base seed 137 plus
# the offset 10000 that run_matter_emulator_prior_check uses.
E5_FOCUSED_SEED = 10137


def redraw_e5_focused_tables(
    project,  # project folder, for example Cocoa/projects/lsst_y1
    reference,  # saved Fisher reference folder of one probe
    sigma8_window,  # (lower, upper) bounds on CAMB sigma8, or None
    tatt_point,  # {name: value} of the extra TATT coordinates
    destination=None,  # folder receiving the tables; None writes into reference
    seed=E5_FOCUSED_SEED,  # seed of the Gaussian proposals
    get_model=None,  # Cobaya model constructor; None uses make_model
    mpi_comm=None,  # split the CAMB window checks across ranks
):
    """Redraw the four focused tables of one E5 reference folder.

    Steps:
      1. read the benchmark (reference/benchmark.yaml) as the E5
         comparison does, and check its physics and the reference's;
      2. read the Fisher summary of the folder (center, covariance,
         bounds);
      3. build the CAMB model of the sigma8 window, as the comparison
         does, and draw 13 inner and 12 shell rows through the analysis
         box, the baryon-density cut, the benchmark priors, the matched
         EMUL2 support and the window;
      4. write focused_25_joint.txt, focused_25.txt,
         focused_nuisance_25.npz, the draw records and joint_points.json;
      5. check the written joint table with the reader's own check.

    The coordinates outside the Fisher (the extra TATT coefficients) keep
    their benchmark (NLA) values in the joint table; the native check
    also evaluates TATT at tatt_point, recorded in the .npz.

    Arguments:
      project       = project folder (Path or str).
      reference     = saved Fisher reference folder with benchmark.yaml,
                      reference.json, bounded_covariance.txt and
                      joint_points.json.
      sigma8_window = (lower, upper) CAMB sigma8 window, or None.
      tatt_point    = {name: value} of the TATT coordinates; its names must be
                      exactly the benchmark coordinates outside the Fisher.
      destination   = output folder; None replaces the tables of reference.
      seed          = seed of the Gaussian proposals.
      get_model     = Cobaya model constructor.
      mpi_comm      = optional MPI communicator; only rank zero publishes the
                      tables.

    Returns:
      {file name: digest} of the four written files: the SHA-256 of the
      file bytes, except focused_nuisance_25.npz, whose digest is the
      payload digest of common.focused_table_digest (names, values,
      seed), the value its pin holds.

    Side effects:
      Writes the four files plus focused_definition.txt and
      focused_selection.json into destination; prints their digests.

    Raises:
      ValueError when the physics, the names or the TATT coordinates
      disagree, or the draw cannot fill both groups.
    """
    from tempfile import TemporaryDirectory

    if get_model is None:
        get_model = make_model

    project = Path(project)
    reference = Path(reference)
    destination = reference if destination is None else Path(destination)

    # Step 1: the benchmark, read and adjusted as the E5 comparison does.
    benchmark = reference / "benchmark.yaml"
    (
        info,
        base_point,
        _,
        _,
        _,
    ) = _matter_emulator_configuration(benchmark)
    likelihood_name = next(iter(info["likelihood"]))
    check_benchmark_physics(info=info, source=benchmark, project=project)
    check_reference_physics(directory=reference, project=project)
    _match_matter_emulator_prescription(info, likelihood_name, True)
    (
        _,
        emul2_example,
        _,
    ) = _matter_emulator_emul2_example(project, info, likelihood_name)

    # Step 2: the committed definition of the region.
    summary = load_reference_focused_summary(reference)
    names = summary["names"]
    outside = []
    for name in sorted(base_point):
        if name not in names:
            outside.append(name)
    if set(outside) != set(tatt_point):
        raise ValueError(
            f"The benchmark coordinates outside the Fisher {outside} must be "
            f"the TATT coordinates {sorted(tatt_point)}.",
        )

    # Step 3: the window model and the draw.
    model = None
    window_check = None
    window_label = None
    if sigma8_window is not None:
        settings = copy.deepcopy(info)
        settings["likelihood"][likelihood_name]["use_emulator"] = 0
        model = get_model(settings)
        if "sigma8" not in model.parameterization.derived_params():
            model.close()
            raise ValueError("The sigma8 window needs sigma8 as a derived parameter.")

        def window_check(point):
            """True when CAMB's derived sigma8 at point is inside the window."""
            return _inside_sigma8_window(model, point, sigma8_window)

        window_label = f"CAMB sigma8 in {list(sigma8_window)}"
    try:
        with TemporaryDirectory() as work:
            table = draw_matter_emulator_focused_points(
                summary=summary,
                destination=work,
                seed=seed,
                base_point=base_point,
                prior_info=info,
                support_example=emul2_example,
                support_info=info,
                window_check=window_check,
                window_label=window_label,
                window_comm=mpi_comm,
            )
            if mpi_comm is not None and 0 != mpi_comm.Get_rank():
                return None
            joint_text = Path(table).read_text()
            definition = (Path(work) / "focused_definition.txt").read_text()
            selection = json.loads((Path(work) / "focused_selection.json").read_text())
    finally:
        if model is not None:
            model.close()

    # Step 4: the four tables and the records.
    destination.mkdir(parents=True, exist_ok=True)
    joint_path = destination / "focused_25_joint.txt"
    joint_path.write_text(joint_text)
    (destination / "focused_definition.txt").write_text(definition)
    (destination / "focused_selection.json").write_text(
        json.dumps(selection, indent=2, sort_keys=True) + "\n",
    )
    header = joint_text.splitlines()[0].removeprefix("#").split()
    rows = np.loadtxt(joint_path, ndmin=2)
    fisher_columns = []
    for name in names:
        fisher_columns.append(header.index(name))
    # The cosmological columns: every Fisher name the survey likelihood
    # does not declare as its own (nuisance) parameter in the params
    # block of the benchmark, in the Fisher order. A new model's names
    # (w1, omegam_growth, ...) are cosmological by the same rule.
    nuisance = info["likelihood"][likelihood_name].get("params") or {}
    cosmology = []
    cosmology_columns = []
    for name in names:
        if name not in nuisance:
            cosmology.append(name)
            cosmology_columns.append(header.index(name))
    if not cosmology:
        raise ValueError(
            f"Every Fisher name of {reference} is a parameter of the likelihood "
            f"{likelihood_name}; focused_25.txt needs cosmological columns.",
        )
    cosmology_path = destination / "focused_25.txt"
    np.savetxt(cosmology_path, rows[:, cosmology_columns], header=" ".join(cosmology))
    nla_extra = {}
    tatt_extra = {}
    for name in outside:
        nla_extra[name] = float(base_point[name])
        tatt_extra[name] = float(tatt_point[name])
    nuisance_path = destination / "focused_nuisance_25.npz"
    # fixed zip metadata: the same draw always gives the same file bytes,
    # so joint_points.json (which quotes them) changes only with the draw
    save_npz_deterministic(
        path=nuisance_path,
        arrays={
            "names": np.array(names),
            "values": rows[:, fisher_columns],
            "proposal_indices": np.array(selection["proposal_indices"], dtype=np.int64),
            "inner": np.array(selection["inner"], dtype=bool),
            "radius2": np.array(selection["radius2"]),
            "seed": np.array(seed, dtype=np.int64),
            "original_E5_table_sha256": np.array(sha256_of(cosmology_path)),
            # receipts, never compared by a reader
            "reference_sha256": np.array(sha256_of(reference / "reference.json")),
            "covariance_sha256": np.array(sha256_of(reference / "bounded_covariance.txt")),
            "benchmark_sha256": np.array(sha256_of(benchmark)),
            "nla_extra_json": np.array(json.dumps(nla_extra, sort_keys=True)),
            "tatt_extra_json": np.array(json.dumps(tatt_extra, sort_keys=True)),
        },
    )
    provenance = json.loads((reference / "joint_points.json").read_text())
    if provenance["columns"] != header:
        raise ValueError(f"{reference}/joint_points.json lists other columns.")
    provenance["sha256"]["focused_25_joint.txt"] = sha256_of(joint_path)
    provenance["focused"] = {
        "source": "focused_nuisance_25.npz",
        "source_sha256": sha256_of(nuisance_path),
        "original_cosmology_table": "focused_25.txt",
        "original_cosmology_table_sha256": sha256_of(cosmology_path),
        "region": "reference.json center and bounded_covariance.txt",
        "seed": seed,
        "proposal_indices": selection["proposal_indices"],
        "rejected": selection["rejected"],
        "method": (
            "Shared draw_focused_rows: Gaussian proposals center + L g with "
            "L L^T the bounded covariance; 13 rows with r2 = g.g inside the "
            "joint 68% region and 12 between 68% and 95%. Proposals pass the "
            "Fisher bounds, the analysis box, omegabh2 < 0.035, the benchmark "
            "priors, the matched EMUL2 support and the CAMB sigma8 window."
        ),
        "nla_fixed_columns": nla_extra,
        "tatt_fixed_for_native_crosscheck": tatt_extra,
        "scope": (
            "The native TATT response is evaluated on the NLA focused rows "
            "with its extra coefficients fixed. These points do not "
            "independently sample the TATT nuisance posterior."
        ),
    }
    provenance_path = destination / "joint_points.json"
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")

    # Step 5: the reader's own check of 13 inner and 12 shell rows.
    check_reference_focused_table(table=joint_path, reference=reference)
    digests = {}
    for path in (joint_path, cosmology_path, nuisance_path, provenance_path):
        digests[path.name] = sha256_of(path)
        print(f"Wrote {path}: SHA-256 {digests[path.name]}", flush=True)
    # the pin of the .npz is the digest of its payload (names, values,
    # seed): the receipts inside it (the benchmark digest, for example)
    # may change while the points stay the same
    digests[nuisance_path.name] = focused_table_digest(nuisance_path)
    print(f"Payload SHA-256 of {nuisance_path.name} (its pin): "
          f"{digests[nuisance_path.name]}", flush=True)
    return digests
