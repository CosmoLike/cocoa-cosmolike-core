"""Refuse a test driver that launches the Conda interpreter directly.

Cocoa runs Python from the .local virtual environment that start_cocoa.sh
activates: the environment variable VIRTUAL_ENV names it, and `python` on
the PATH is its interpreter ($VIRTUAL_ENV/bin/python). That interpreter
finds Cobaya and the other packages Cocoa installs into .local. The Conda
interpreter ($CONDA_PREFIX/bin/python) is the same Python program but does
not read .local, so a script launched with it fails to import Cobaya (for
example "No module named 'cobaya.yaml'").

The check reads every *.sh, *.sbatch and *.py file in shared_test_units/
and the selected projects' tests/ and scripts/ directories. A standalone
core audit covers all participating projects. The check ignores run folders
under chains/ and fails on any line that launches the Conda interpreter:
  - a path built from CONDA_PREFIX: $CONDA_PREFIX/bin/python,
    ${CONDA_PREFIX}/bin/python3, os.environ["CONDA_PREFIX"] +
    "/bin/python", os.path.join(..."CONDA_PREFIX"..., "bin", "python");
  - an absolute path into a Conda installation or environment, such as
    /home/me/miniforge3/envs/cocoa/bin/python3;
  - conda run ... python.
Allowed: python or python3 (after start_cocoa.sh they are the venv's),
${PYTHON3}, $VIRTUAL_ENV/bin/python*, ${ROOTDIR}/.local/bin/python*, and
other programs of the Conda environment such as $CONDA_PREFIX/bin/mpirun.

The check compares the text of each line and never resolves a path:
$ROOTDIR/.local/bin/python3.11 is a symbolic link to the Conda
python3.11, so a resolved path would flag the venv itself. It is a text
search, not a proof: a path assembled across several lines is not seen.

Run this file with pytest from the activated Cocoa environment.
"""

from pathlib import Path
import re

from cocoa_launch_scope import launch_projects


# The file types that launch Python: shell scripts, SLURM scripts, Python.
SCANNED_SUFFIXES = (".sh", ".sbatch", ".py")
# A line launches the Conda interpreter when it matches one of three
# forms (python3 and python3.11 match too: each pattern stops at
# "python"):
#   1. CONDA_PREFIX and, after it on the same line, the text bin/python
#      or the two path parts "bin" and "python" (an os.path.join);
#   2. an absolute path into a Conda installation (miniforge, miniconda,
#      anaconda, mambaforge, micromamba, optionally /envs/<name>) or into
#      any .../envs/<name>/bin/python;
#   3. conda run followed by python.
CONDA_PYTHON = re.compile(
    r"CONDA_PREFIX.*(bin/python|[\"']bin[\"']\s*,\s*[\"']python)"
    r"|/(mini(forge|conda)\d*|anaconda\d*|mambaforge|micromamba)"
    r"(/envs/[^/\s\"']+)?/bin/python"
    r"|/envs/[^/\s\"']+/bin/python"
    r"|\bconda\s+run\b.*\bpython"
)
# The message of a failure.
ADVICE = (
    "Cocoa runs Python from the .local virtual environment that "
    "start_cocoa.sh activates: use python or $VIRTUAL_ENV/bin/python"
)


def _cocoa_root():
    """Return the Cocoa folder: four levels above this file.

    This file is Cocoa/external_modules/code/cosmolike_core/
    shared_test_units/tests/test_interpreter_guard.py.

    Returns:
      the Cocoa folder (Path).
    """
    return Path(__file__).resolve().parents[5]


def conda_interpreter_lines(
    root,  # the Cocoa folder
    projects,  # survey folders selected for this run
):
    """Return every line that launches the Conda interpreter.

    Arguments:
      root     = the Cocoa folder or a temporary copy of its layout.
      projects = project folders to check alongside the shared tests.

    Returns:
      list of "relative/path:line: text" entries, in sorted file order;
      empty when no scanned file names the Conda interpreter. This file
      itself is not read: its documentation quotes the forbidden paths.
    """
    found = []
    this_file = Path(__file__).resolve()
    files = set()
    folders = [root / "external_modules/code/cosmolike_core/shared_test_units"]
    for project in projects:
        folders.extend([project / "tests", project / "scripts"])
    for folder in folders:
        for path in sorted(folder.rglob("*")):
            parts = path.relative_to(root).parts
            # Run outputs and bytecode caches are not sources.
            if "chains" in parts or "__pycache__" in parts:
                continue
            if path.suffix in SCANNED_SUFFIXES and path.is_file():
                files.add(path)
    for path in sorted(files):
        if path.resolve() == this_file:
            continue
        text = path.read_text(errors="replace")
        # splitlines() gives the lines without their newline characters;
        # enumerate(..., start=1) numbers them from 1, as editors do
        for number, line in enumerate(text.splitlines(), start=1):
            if CONDA_PYTHON.search(line):
                relative = path.relative_to(root)
                found.append(f"{relative}:{number}: {line.strip()}")
    return found


def test_no_conda_interpreter_launch(pytestconfig):
    """No scanned script launches $CONDA_PREFIX/bin/python."""
    root = _cocoa_root()
    projects = launch_projects(root=root, pytestconfig=pytestconfig)
    found = conda_interpreter_lines(root=root, projects=projects)
    assert [] == found, ADVICE + ":\n  " + "\n  ".join(found)


def test_guard_can_fail(tmp_path):
    """The search finds the forbidden forms and leaves mpirun alone."""
    folder = tmp_path / "projects" / "toy" / "tests"
    folder.mkdir(parents=True)
    (folder / "run.sh").write_text(
        'mpirun="$CONDA_PREFIX/bin/mpirun"\n'
        'python="$CONDA_PREFIX/bin/python"\n'
        '"${CONDA_PREFIX}"/bin/python3 -m pytest\n'
        'python="${VIRTUAL_ENV}/bin/python"\n'
        '/home/me/miniforge3/envs/cocoa/bin/python3.11 script.py\n'
        'conda run -n cocoa python script.py\n'
        '"${ROOTDIR}/.local/bin/python3.11" script.py\n'
        '"${PYTHON3}" -m pip --version\n'
        'python3 -m pytest\n'
    )
    (folder / "launch.py").write_text(
        'import os\n'
        'a = os.environ["CONDA_PREFIX"] + "/bin/python"\n'
        'b = os.path.join(os.environ["CONDA_PREFIX"], "bin", "python3")\n'
    )
    found = conda_interpreter_lines(root=tmp_path, projects=[folder.parent])
    lines = []
    for entry in found:
        lines.append(entry.split(": ", 1)[0])
    assert [
        "projects/toy/tests/launch.py:2",
        "projects/toy/tests/launch.py:3",
        "projects/toy/tests/run.sh:2",
        "projects/toy/tests/run.sh:3",
        "projects/toy/tests/run.sh:5",
        "projects/toy/tests/run.sh:6",
    ] == lines
