"""List paths and code names in the cosmolike-dev skill that may be out of date.

The skill names code by its functions, types and symbols, the way a grep
finds them. One reference, references/code_map.md, says which file holds
what. A path or a name written anywhere else can go out of date when a
file moves or a function is renamed; this script lists the candidates.

The report is informational: the script always exits with status 0. It
prints three lists and one check of the code map. Each finding reads
"file:line: text", with the file relative to the skill folder.

1. Missing core paths: paths that start with a core folder or with the
   skill's references/ folder and do not exist. This is the list to act
   on. Fix every entry that points to core code. An entry that only shares
   its first folder with a core folder (the theory/ folder of an external
   code, for example) stays as written.
2. Paths not checked: paths that point outside the core folders (projects,
   external codes, URLs, install paths, other skills), and every path in
   a dated record.
3. Unknown names: backticked identifiers that contain "_" and that git
   grep finds in none of cosmolike/, shared_test_units/ and
   cosmolike_notebook_utils/. A retired name appears here. So do project
   names, yaml keys and names that an audit quotes from an older core
   revision.
4. Code-map rows: backticked names in the last cell of a row of
   references/code_map.md that occur in none of the files of that row.

Words used below:

- core tree: the files of the cosmolike_core repository that exist on
  disk, tracked or new (`git ls-files --cached --others
  --exclude-standard`), without the skills under .claude/.
- core folder: a folder at the root of the core tree that holds code
  (CORE_FOLDERS below).
- path: a word with a "/" that starts with a core folder or with
  references/, ends in .c, .h, .cpp, .hpp, .py or .md, or fills a
  backticked span that ends in "/" (a folder). A relative link is first
  looked up next to the Markdown file that holds it. Otherwise leading
  "./" and "../" and every folder above cosmolike_core/ are removed, and
  a path into this skill (.claude/skills/cosmolike-dev/...) is read from
  the skill folder. A path that is the end of a core path
  (halo_model/halo.c) counts as found.
- dated record: a skill file that keeps the paths it had when it was
  measured, as provenance: the files under references/threepcf_study/ and
  every file whose name ends in a date (refreeze_20260928.md). Lists 1
  and 3 skip these files.

Run from the cosmolike_core root (Cocoa/external_modules/code/cosmolike_core):

    python3 .claude/skills/cosmolike-dev/references/check_skill_paths.py

To check a copy of the skill against this repository, give the folder that
holds the copy's SKILL.md:

    python3 .claude/skills/cosmolike-dev/references/check_skill_paths.py \
        /path/to/the/copy/cosmolike-dev
"""

import argparse
import os
import re
import subprocess
import sys


# Folders at the root of the core tree that hold code. A path that starts
# with one of them is checked against the core tree.
CORE_FOLDERS = (
    "cosmolike/",
    "cosmolike_notebook_utils/",
    "shared_test_units/",
    "cfastpt/",
    "theory/",
    "log.c/",
)

# Folders that git grep searches for the names of list 3.
NAME_FOLDERS = (
    "cosmolike",
    "shared_test_units",
    "cosmolike_notebook_utils",
)

# File extensions that make a word with a "/" a path.
PATH_EXTENSIONS = (
    ".c",
    ".h",
    ".cpp",
    ".hpp",
    ".py",
    ".md",
)

# A word with at least one "/", not inside a longer word or a URL.
PATH_WORD = re.compile(r"(?<![\w./:-])((?:\.{1,2}/)*[\w.-]+(?:/[\w.-]*)+)")
BACKTICK_SPAN = re.compile(r"`([^`\n]+)`")
# A backticked identifier, alone or written as a call: name or name(...).
NAME_SPAN = re.compile(r"^([A-Za-z_]\w*)(?:\(.*\))?$")
DATED_NAME = re.compile(r"_\d{8}\.md$")


def git_output(arguments,  # git arguments after "git"
               folder):    # folder the command runs in
    """Run one git command and return its standard output as text.

    Arguments:
      arguments = list of git arguments, for example ["ls-files"].
      folder    = working folder of the command.

    Returns:
      the command's standard output (str).

    Raises:
      subprocess.CalledProcessError when git fails. git grep exits with
      status 1 when nothing matches; that status is not a failure here,
      and the output is then empty.
    """
    command = ["git"] + arguments
    try:
        output = subprocess.check_output(
            command,
            cwd=folder,
            text=True,
            errors="replace",
        )
    except subprocess.CalledProcessError as failure:
        nothing_matched = "grep" == arguments[0] and 1 == failure.returncode
        if not nothing_matched:
            raise
        output = ""
    return output


def repository_root():
    """Return the root of the git repository of the working folder.

    Returns:
      the root folder (str); "" when the working folder is not inside a
      git repository.
    """
    try:
        output = git_output(
            arguments=["rev-parse", "--show-toplevel"],
            folder=os.getcwd(),
        )
    except subprocess.CalledProcessError:
        return ""
    return output.strip()


def core_tree(root):
    """List the files and folders of the core tree.

    Arguments:
      root = repository root folder.

    Returns:
      (files, folders): two sets of paths relative to root. folders holds
      every folder that contains a listed file, without a trailing "/".
    """
    listed = git_output(
        arguments=[
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
        ],
        folder=root,
    ).splitlines()

    files = set()
    folders = set()
    for path in listed:
        # The skills are documentation, not code.
        if path.startswith(".claude/"):
            continue
        # A deleted file stays in the index until the deletion is staged.
        full_path = os.path.join(
            root,
            path,
        )
        if not os.path.exists(full_path):
            continue
        files.add(path)
        parent = os.path.dirname(path)
        while "" != parent:
            folders.add(parent)
            parent = os.path.dirname(parent)
    return files, folders


def is_dated_record(relative_path):
    """Return True for a skill file that keeps its paths as provenance.

    Arguments:
      relative_path = path of a Markdown file relative to the skill folder.
    """
    if relative_path.startswith("references/threepcf_study/"):
        return True
    if DATED_NAME.search(relative_path):
        return True
    return False


def skill_markdown_files(skill_folder):
    """List every Markdown file of the skill, dated records included.

    Arguments:
      skill_folder = folder that holds SKILL.md.

    Returns:
      sorted list of paths relative to skill_folder.
    """
    found = []
    for folder, _, names in os.walk(skill_folder):
        for name in names:
            if not name.endswith(".md"):
                continue
            path = os.path.join(
                folder,
                name,
            )
            relative_path = os.path.relpath(
                path,
                skill_folder,
            )
            found.append(relative_path)
    return sorted(found)


def normalized_path(word,        # path word as written in the skill
                    skill_name): # name of the skill folder (cosmolike-dev)
    """Remove the parts of a path word that do not name a file.

    Removes a trailing full stop, a "/.h" pair suffix (spectra_cov.c/.h),
    every folder above cosmolike_core/ or Cocoa/, and leading "./" and
    "../". A path into this skill (.claude/skills/cosmolike-dev/...)
    becomes relative to the skill folder.

    Arguments:
      word       = path word as written in the skill.
      skill_name = name of the skill folder, for example "cosmolike-dev".

    Returns:
      the normalized path (str); "" when nothing remains.
    """
    path = word.rstrip(".")
    path = re.sub(
        r"/\.(?:h|hpp)$",
        "",
        path,
    )
    if "cosmolike_core/" in path:
        path = path.split("cosmolike_core/")[-1]
    if path.startswith("Cocoa/"):
        path = path[len("Cocoa/"):]
    while path.startswith("./") or path.startswith("../"):
        first_slash = path.index("/")
        path = path[first_slash + 1:]
    own_skill = ".claude/skills/" + skill_name + "/"
    if own_skill in path:
        path = path.split(own_skill)[-1]
    return path


def is_end_of_core_path(path,     # normalized path
                        files,    # core files
                        folders): # core folders
    """Return True if a path is a core file or folder, or the end of one.

    Arguments:
      path    = normalized path; a trailing "/" marks a folder.
      files   = set of core files, relative to the repository root.
      folders = set of core folders, without a trailing "/".
    """
    name = path.rstrip("/")
    if name in files or name in folders:
        return True
    for candidate in files | folders:
        if candidate.endswith("/" + name):
            return True
    return False


def classify_path(word,          # path word as written
                  backticked,    # True if the word fills a backticked span
                  markdown_path, # absolute path of the Markdown file
                  context):      # dict of the core tree, see main()
    """Decide whether a path exists, is missing or lies outside the core.

    Arguments:
      word          = path word as written in the skill.
      backticked    = True if the word fills a backticked span.
      markdown_path = absolute path of the file the word is in.
      context       = dict with "skill_folder", "skill_name", "files" and
                      "folders" (see main).

    Returns:
      "found", "missing" (a core or skill path that does not exist),
      "outside" (a path this script does not check) or "ignored" (not a
      file path, for example h/Mpc, P_cb/P_mm or theory/weight).
    """
    files = context["files"]
    folders = context["folders"]

    path = normalized_path(
        word=word,
        skill_name=context["skill_name"],
    )
    if "" == path:
        return "ignored"
    last_part = path.rstrip("/").split("/")[-1]
    names_file = path.endswith(PATH_EXTENSIONS)
    names_folder = path.endswith("/") and backticked
    in_core = path.startswith(CORE_FOLDERS)
    in_skill = path.startswith("references/")

    # A core-folder word is a path if it names a file, a folder or fills a
    # backticked span: "theory/weight" in a sentence is not one. Any other
    # word is a path only if it names a file or a backticked folder.
    if in_core or in_skill:
        if "." not in last_part and not path.endswith("/") and not backticked:
            return "ignored"
    elif not names_file and not names_folder:
        return "ignored"

    # A pair written as halo.c/halo_cluster.c names two files, no folder.
    for part in path.split("/")[:-1]:
        if part.endswith(PATH_EXTENSIONS):
            return "ignored"

    # A relative link is first looked up next to the file that holds it.
    next_to_markdown = os.path.join(
        os.path.dirname(markdown_path),
        word,
    )
    if os.path.exists(next_to_markdown):
        return "found"

    if in_skill:
        skill_path = os.path.join(
            context["skill_folder"],
            path,
        )
        if os.path.exists(skill_path):
            return "found"
        return "missing"

    if in_core:
        name = path.rstrip("/")
        if name in files or name in folders:
            return "found"
        return "missing"

    if is_end_of_core_path(
        path=path,
        files=files,
        folders=folders,
    ):
        return "found"
    return "outside"


def path_words(line):
    """Return the path words of one Markdown line.

    Arguments:
      line = one line of a Markdown file.

    Returns:
      list of (word, backticked) pairs in the order they appear;
      backticked is True when the word fills a backticked span.
    """
    spans = []
    for match in BACKTICK_SPAN.finditer(line):
        spans.append(match.group(1).strip())

    words = []
    for match in PATH_WORD.finditer(line):
        word = match.group(1)
        words.append((word, word in spans))
    return words


def backticked_names(line):
    """Return the backticked identifiers of a line that contain "_".

    A span counts when it is one identifier, alone (`growfac_all`) or
    written as a call (`nz_source_photoz()`, `p_lin(k, a)`).

    Arguments:
      line = one line of a Markdown file.

    Returns:
      list of identifiers (str) in the order they appear.
    """
    names = []
    for match in BACKTICK_SPAN.finditer(line):
        span = match.group(1).strip()
        name = NAME_SPAN.match(span)
        if name is None:
            continue
        if "_" not in name.group(1):
            continue
        names.append(name.group(1))
    return names


def names_found_by_git_grep(root,   # repository root folder
                            names): # set of identifiers to look for
    """Return the names that git grep finds in the folders of list 3.

    One git grep call prints every whole-word identifier of the tracked
    and new files of NAME_FOLDERS; a name is found when it is one of them.

    Arguments:
      root  = repository root folder.
      names = set of identifiers.

    Returns:
      set of the identifiers found at least once.
    """
    arguments = [
        "grep",
        "--untracked",
        "-I",
        "-h",
        "-o",
        "-w",
        "-E",
        "[A-Za-z_][A-Za-z0-9_]*",
        "--",
    ]
    for folder in NAME_FOLDERS:
        arguments.append(folder)
    output = git_output(
        arguments=arguments,
        folder=root,
    )
    source_words = set(output.splitlines())
    found = set()
    for name in names:
        if name in source_words:
            found.add(name)
    return found


def files_of_span(span,   # backticked path of a code-map cell
                  files): # core files, relative to the repository root
    """Return the core files that one backticked code-map path names.

    A path ending in "/" names every file under that folder; a "*" matches
    any part of one file name (no "/").

    Arguments:
      span  = path as written in the cell, for example
              cosmolike/covariances/*_interface_cov.cpp.
      files = set of core files.

    Returns:
      sorted list of core files.
    """
    matched = []
    if span.endswith("/"):
        for path in files:
            if path.startswith(span):
                matched.append(path)
    elif "*" in span:
        pattern = re.escape(span).replace(
            r"\*",
            r"[^/]*",
        )
        for path in files:
            if re.fullmatch(
                pattern,
                path,
            ):
                matched.append(path)
    elif span in files:
        matched.append(span)
    return sorted(matched)


def files_of_cell(cell,   # first cell of a code-map row, or a heading
                  files): # core files
    """Return the core files that the backticked paths of a cell name.

    A span that starts with "." (`.h`, `.hpp`) changes the extension of
    the path before it: `cosmolike/IA.c`, `.h` names IA.c and IA.h.

    Arguments:
      cell  = text of the cell or heading.
      files = set of core files.

    Returns:
      list of core files; empty when the cell names no path.
    """
    matched = []
    last_path = ""
    for match in BACKTICK_SPAN.finditer(cell):
        span = match.group(1).strip()
        if span.startswith(".") and "/" not in span:
            if "" == last_path:
                continue
            stem = os.path.splitext(last_path)[0]
            span_path = stem + span
        elif "/" in span or span.endswith(PATH_EXTENSIONS):
            span_path = span
            last_path = span
        else:
            continue
        matched.extend(
            files_of_span(
                span=span_path,
                files=files,
            )
        )
    return matched


def code_map_findings(skill_folder, # folder that holds SKILL.md
                      root,         # repository root folder
                      files):       # core files
    """Check that each name of a code-map row occurs in one of its files.

    A row's files are the backticked paths of its first cell. A row whose
    first cell names no path (the struct table) takes the files of the
    heading above it. The names are the backticked spans of the last cell;
    "..." is skipped. A name occurs in a file when the file's text holds
    it as a whole word.

    Arguments:
      skill_folder = folder that holds SKILL.md.
      root         = repository root folder.
      files        = set of core files.

    Returns:
      list of findings, "references/code_map.md:line: text".
    """
    map_path = os.path.join(
        skill_folder,
        "references",
        "code_map.md",
    )
    if not os.path.isfile(map_path):
        return ["references/code_map.md: file not found"]
    with open(
        map_path,
        encoding="utf-8",
    ) as markdown:
        lines = markdown.read().splitlines()

    texts = {}
    findings = []
    heading_files = []
    for number, line in enumerate(
        lines,
        start=1,
    ):
        where = "references/code_map.md:" + str(number) + ": "
        if line.startswith("#"):
            heading_files = files_of_cell(
                cell=line,
                files=files,
            )
            continue
        if not line.startswith("|"):
            continue
        cells = line.strip().strip("|").split("|")
        if 2 > len(cells):
            continue
        names = BACKTICK_SPAN.findall(cells[-1])
        if 0 == len(names):
            continue

        row_files = files_of_cell(
            cell=cells[0],
            files=files,
        )
        if 0 == len(row_files):
            row_files = heading_files
        if 0 == len(row_files):
            findings.append(where + "the row names no existing file")
            continue

        for name in names:
            name = name.strip()
            if "..." == name:
                continue
            word = re.compile(r"\b" + re.escape(name) + r"\b")
            occurs = False
            for path in row_files:
                if path not in texts:
                    full_path = os.path.join(
                        root,
                        path,
                    )
                    with open(
                        full_path,
                        encoding="utf-8",
                        errors="replace",
                    ) as source:
                        texts[path] = source.read()
                if word.search(texts[path]):
                    occurs = True
                    break
            if not occurs:
                findings.append(where + name + " is in none of the row's files")
    return findings


def print_findings(title,     # section title
                   findings): # list of "file:line: text" strings
    """Print one report section.

    Arguments:
      title    = section title.
      findings = list of formatted findings.
    """
    print(title + " (" + str(len(findings)) + ")")
    if 0 == len(findings):
        print("  none")
    for finding in findings:
        print("  " + finding)
    print()


def main():
    """Scan the skill and print the report; always return 0."""
    # The default skill folder is the one that holds this script.
    default_skill_folder = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
    parser = argparse.ArgumentParser(
        description="List paths and code names of the cosmolike-dev skill "
                    "that may be out of date. Run from the cosmolike_core "
                    "root; the report always exits with status 0.",
    )
    parser.add_argument(
        "skill_folder",
        nargs="?",
        default=default_skill_folder,
        help="folder that holds the SKILL.md to check "
             "(default: the skill that holds this script)",
    )
    options = parser.parse_args()
    skill_folder = os.path.abspath(options.skill_folder)

    # The core tree is the git repository of the working folder.
    root = repository_root()
    core_folder = os.path.join(
        root,
        "cosmolike",
    )
    if "" == root or not os.path.isdir(core_folder):
        print(
            "check_skill_paths.py: run it from the cosmolike_core root",
            file=sys.stderr,
        )
        return 0
    skill_file = os.path.join(
        skill_folder,
        "SKILL.md",
    )
    if not os.path.isfile(skill_file):
        print(
            "check_skill_paths.py: no SKILL.md in " + skill_folder,
            file=sys.stderr,
        )
        return 0

    files, folders = core_tree(root)
    context = {
        "skill_folder": skill_folder,
        "skill_name": os.path.basename(skill_folder),
        "files": files,
        "folders": folders,
    }

    missing = []
    not_checked = []
    named = []

    # Scan every line of every Markdown file of the skill.
    for relative_path in skill_markdown_files(skill_folder):
        markdown_path = os.path.join(
            skill_folder,
            relative_path,
        )
        dated = is_dated_record(relative_path)
        with open(
            markdown_path,
            encoding="utf-8",
        ) as markdown:
            lines = markdown.read().splitlines()

        for number, line in enumerate(
            lines,
            start=1,
        ):
            where = relative_path + ":" + str(number) + ": "

            for word, backticked in path_words(line):
                kind = classify_path(
                    word=word,
                    backticked=backticked,
                    markdown_path=markdown_path,
                    context=context,
                )
                if "ignored" == kind:
                    continue
                if dated or "outside" == kind:
                    not_checked.append(where + word)
                elif "missing" == kind:
                    missing.append(where + word)

            if dated or "references/code_map.md" == relative_path:
                continue
            for name in backticked_names(line):
                named.append((where, name))

    # One git grep call looks for every name of list 3.
    distinct_names = set()
    for where, name in named:
        distinct_names.add(name)
    found_names = names_found_by_git_grep(
        root=root,
        names=distinct_names,
    )
    unknown_names = []
    for where, name in named:
        if name not in found_names:
            unknown_names.append(where + name)

    map_rows = code_map_findings(
        skill_folder=skill_folder,
        root=root,
        files=files,
    )

    print_findings(
        "1. Missing core paths (fix those that point to core code)",
        missing,
    )
    print_findings(
        "2. Paths not checked (outside the core folders, or in a dated record)",
        not_checked,
    )
    print_findings(
        "3. Unknown names (not found by git grep in "
        + ", ".join(NAME_FOLDERS) + ")",
        unknown_names,
    )
    print_findings(
        "4. Code-map rows: names missing from the row's files",
        map_rows,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
