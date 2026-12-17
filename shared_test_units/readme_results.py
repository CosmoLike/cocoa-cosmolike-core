"""Update a test README's figures and result tables from one test run.

A run of run_end_to_end.sh leaves every record and figure of the tests in
its run folder (a tar of it, RUN.tar.xz, is how a cluster run comes
back). This module turns that folder into the two things a README shows:

  - the figures: each one redrawn from the run's records by its
    producer, or copied from the run when its producer needs a model;
  - the result tables: each one written from the run's records by a
    formatter (the table_* functions of shared_test_units/readme_tables_*.py,
    with the number notation of readme_format.py), in the layout of the
    README.

It writes them into one output folder: figures/ (the README's own
paths) and README_results.md (every table under its key, ready to paste).
With --install it also copies the figures beside the README and
replaces each table of the README (tests/data_vector/README.md, or
tests/covariance/README.md for a covariance run) that follows its marker
line

    <!-- results: KEY -->

so that no number of the README is typed by hand. A project binds the
module with a thin driver per README (tests/data_vector/ or
tests/covariance/update_readme_results.py) that lists its figures
(Figure) and tables (Table):

    sys.exit(main(project_dir=..., figures=FIGURES, tables=TABLES))

Run from the Cocoa/ folder with start_cocoa.sh sourced:

    python projects/<project>/tests/data_vector/update_readme_results.py \\
        --run RUN.tar.xz [--install]

A tar is extracted into projects/<project>/chains/data_vector_tests/
(or chains/covariance_tests/); an extracted run folder is used as it is.
"""

import argparse
from dataclasses import dataclass, field
import os
import shutil
import sys
import tarfile

from shared_test_units.worker_process import run_worker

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
      ValueError when a marker has no table after it.
    """
    lines = open(readme).read().split("\n")
    changed = []
    missing = []
    for key, text in texts.items():
        marker = MARKER.format(key=key)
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
    name = os.path.basename(os.path.normpath(run))
    output = args.output or os.path.join(project_dir, "chains", "readme_results", name)
    output = os.path.abspath(output)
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
