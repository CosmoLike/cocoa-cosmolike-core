"""Write the settings a selection chose into a yaml, keeping its comments.

A test run writes no yaml of the repository. Each selection writes its
choice into the run's working copies of the baseline yamls (apply_settings);
at the end the run compares them with the baseline yamls (compare_yamls)
and writes recommended_settings.tsv. The user applies that report to the
project yamls with --from-report (apply_report). Baseline yamls are never
written here (apply_settings refuses them).

The yaml is edited as text, so comments and other lines stay: a stated
key gets its new value on its own line, a missing key is added at the end
of the block with a one-line comment. The result is read back with Cobaya's
yaml reader and must hold the chosen values; otherwise nothing is written.
Each change prints one line and the unified diff; change_log gets one
tab-separated line per key (file, block, key, old, new, selection). In
report mode (write=False) the lines start with "RECOMMENDED" and no yaml
is written.

Applying a report, from the Cocoa/ folder (no model, no scan):

    python projects/lsst_y1/tests/data_vector/apply_selected_settings.py \\
        --from-report RUN_FOLDER/recommended_settings.tsv \\
        [--change-log RUN_FOLDER/yaml_changes.tsv]

A file whose current value changed after the run is left unchanged, with a
message naming the key and the three values; the command then exits with
status 1 and the line stays in the report, to apply by hand.
"""

import difflib
import os
import re
import sys


# The recommended value of a key the working copy no longer states.
DELETED = "(deleted)"

# The header of the report compare_yamls writes: one line per setting in
# which a working copy differs from its baseline yaml. "example" is the
# path relative to the project of the example the copy belongs to.
WORKING_REPORT_COLUMNS = [
    "example",
    "block",
    "key",
    "baseline",
    "recommended",
    "selection",
]


def _is_baseline_yaml(path):
    """Return True when a file lies in a tests/baseline_yamls/ folder.

    Arguments:
      path = a file path (text).

    Returns:
      True or False; the test uses the absolute path, so a relative path
      given from any folder is recognized.
    """
    marker = os.sep + os.path.join("tests", "baseline_yamls") + os.sep
    return marker in os.path.abspath(path)


def _record_path(path):
    """Return how the printed lines and the change log name a file.

    Arguments:
      path = a file path (text).

    Returns:
      the path relative to the current folder when the file lies below
      it (a run starts in Cocoa/, so for example
      "projects/lsst_y1/likelihood/combo_3x2pt.yaml"), else the path as
      given.
    """
    relative = os.path.relpath(os.path.abspath(path), os.getcwd())
    # relpath climbs with ".." when the file is not below the folder
    if relative.startswith(".."):
        return path
    return relative


def format_value(value):
    """Return the yaml text of one setting value.

    A float keeps the shortest text that reads back to the same number
    (Python's repr). Scientific notation gets a decimal point in the
    mantissa (1.0e-05, not 1e-05), because the YAML 1.1 reader of Cobaya
    reads 1e-05 as a string.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        text = repr(value)
        if "e" in text:
            mantissa, exponent = text.split("e")
            if "." not in mantissa:
                mantissa = mantissa + ".0"
            text = mantissa + "e" + exponent
        return text
    return str(value)


def _key_lines(lines):
    """Yield (line index, indentation, key) of every mapping-key line."""
    pattern = re.compile(r"^( *)([A-Za-z0-9_.\-]+):(\s|$)")
    for index, line in enumerate(lines):
        match = pattern.match(line)
        if match:
            yield index, len(match.group(1)), match.group(2)


def _read_yaml_text(text, path):
    """Parse yaml text as if it were the file path.

    Cobaya's !defaults directive (a class yaml's "params: !defaults
    [params_source]") names files next to the yaml, so only the file
    reader resolves it. The text is written to a hidden file in the
    folder of path, read with yaml_load_file, and the file is removed.

    Arguments:
      text = the yaml text.
      path = the file the text belongs to.

    Returns:
      the parsed yaml (a dict for a configuration file).
    """
    from cobaya.yaml import yaml_load_file

    folder, name = os.path.split(os.path.abspath(path))
    temporary = os.path.join(folder, "." + name + ".selection-check.yaml")
    with open(temporary, "w") as handle:
        handle.write(text)
    try:
        return yaml_load_file(temporary)
    finally:
        os.remove(temporary)


def _find_block(lines, block, path):
    """Return (header index, header indentation, child indentation, end index).

    The block is the mapping reached by the keys of block from the top of
    the file; end index is the line after its last child line. An empty
    block is the top level of the file (a class yaml): header index -1,
    children at indentation 0, end after the last non-empty line.
    """
    if 0 == len(block):
        end = len(lines)
        while 0 < end and "" == lines[end - 1].strip():
            end -= 1
        return -1, -1, 0, end
    stack = []
    header = None
    for index, indent, key in _key_lines(lines):
        while stack and stack[-1][0] >= indent:
            stack.pop()
        stack.append((indent, key))
        keys = []
        for item in stack:
            keys.append(item[1])
        if tuple(keys) == tuple(block):
            header = (index, indent)
            break
    if header is None:
        raise KeyError(f"{path}: no block {'/'.join(block)}")
    start, indent = header
    child = None
    end = start + 1
    for index in range(start + 1, len(lines)):
        text = lines[index]
        stripped = text.strip()
        if "" == stripped:
            continue
        depth = len(text) - len(text.lstrip(" "))
        if depth <= indent and not stripped.startswith("#"):
            break
        if depth <= indent:
            # a comment at the header's depth belongs to what follows
            continue
        if child is None and not stripped.startswith("#"):
            child = depth
        end = index + 1
    if child is None:
        child = indent + 2
    return start, indent, child, end


def apply_settings(
    path,  # yaml file to edit
    block,  # tuple of keys from the top, e.g. ("likelihood", "lsst_y1.combo_3x2pt"); () = top level
    values,  # {key: chosen value} for that block
    selection,  # name of the selection, for the comment and the log
    change_log=None,  # tab-separated log to append to, or None
    write=True,  # False: report the changes, write no yaml
):
    """Write the chosen values into one block of a yaml; return the changes.

    With write=False the changes are computed, checked and printed as
    recommendations (lines that start with "RECOMMENDED"), and logged with
    the report header; the yaml is not written.

    Returns:
      list of (key, old value text or None when absent, new value text),
      only the keys whose value changed.

    Raises:
      KeyError when the block does not exist; ValueError when path is a
      baseline yaml of the tests or when the edited text does not read
      back to the chosen values (the file is then left as it was).
    """
    # a str path: difflib and the log write it as text
    path = os.fspath(path)
    if _is_baseline_yaml(path):
        raise ValueError(f"{path} is a baseline yaml of the tests; it changes "
                         "only by a reviewed developer edit, never by a selection")
    if change_log is not None:
        change_log = os.fspath(change_log)
    # shown = the file as printed and logged (relative to the run folder);
    # block_text = the block as printed, "(top level)" for a class yaml
    shown = _record_path(path)
    block_text = "/".join(block)
    if "" == block_text:
        block_text = "(top level)"
    with open(path) as handle:
        original = handle.read()
    lines = original.split("\n")
    current = _read_yaml_text(original, path)
    for key in block:
        current = current[key]
    changes = []
    added = []
    for key in values:
        text = format_value(values[key])
        if key in current and current[key] == values[key]:
            continue
        start, _, child, end = _find_block(lines, block, path)
        line_pattern = re.compile(r"^( {%d})%s:(\s*)([^#]*?)(\s+#.*)?$" % (child, re.escape(key)))
        position = None
        for index in range(start + 1, end):
            if line_pattern.match(lines[index]):
                position = index
                break
        if position is None and key in current:
            # the block holds the key, but not on a line at the child
            # indentation: adding it would write a second, duplicate key
            raise ValueError(f"{path}: {key} is set in {block_text} at an "
                             "indentation this writer does not edit; the file "
                             "is unchanged")
        if position is None:
            added.append((key, text, child, end))
            changes.append((key, None, text))
            continue
        match = line_pattern.match(lines[position])
        old = match.group(3).strip()
        comment = match.group(4) or ""
        lines[position] = f"{match.group(1)}{key}: {text}{comment}"
        changes.append((key, old, text))
    # absent keys go after the last line of the block, last first so the
    # recorded positions stay valid
    for key, text, child, end in reversed(added):
        lines[end:end] = [
            " " * child + f"# {key}: chosen by {selection}",
            " " * child + f"{key}: {text}",
        ]
    if not changes:
        print(f"{shown}: {block_text} already holds the selection of {selection}",
              flush=True)
        return changes
    edited = "\n".join(lines)
    check = _read_yaml_text(edited, path)
    for key in block:
        check = check[key]
    for key in values:
        if check.get(key) != values[key]:
            raise ValueError(f"{path}: {key} reads back as {check.get(key)!r}, "
                             f"not {values[key]!r}; the file is unchanged")
    # report mode: the same lines with a prefix, and no write
    prefix = ""
    header = "file\tblock\tkey\told\tnew\tselection\n"
    if write:
        with open(path, "w") as handle:
            handle.write(edited)
    else:
        prefix = "RECOMMENDED "
        header = "file\tblock\tkey\tcurrent\trecommended\tselection\n"
    for key, old, new in changes:
        print(f"{prefix}{shown}: {block_text}: {key}: {old} -> {new} ({selection})",
              flush=True)
    diff = difflib.unified_diff(original.split("\n"), lines, fromfile=shown,
                                tofile=shown, lineterm="")
    print("\n".join(diff), flush=True)
    if not write:
        print(f"{shown} not written (report only)", flush=True)
    if change_log is not None:
        new_log = not os.path.isfile(change_log)
        with open(change_log, "a") as handle:
            if new_log:
                handle.write(header)
            for key, old, new in changes:
                handle.write(f"{shown}\t{block_text}\t{key}\t{old}\t{new}\t{selection}\n")
    return changes


def _settings_blocks(
    data,  # a yaml configuration
):
    """Return {block text: {key: value}} of the settings of a configuration.

    The blocks are each likelihood block ("likelihood/<name>"), the
    options of each theory block ("theory/<name>") and its extra_args
    ("theory/<name>/extra_args"); a nested value stays one value.
    """
    blocks = {}
    for name in data.get("likelihood") or {}:
        blocks["likelihood/" + name] = dict(data["likelihood"][name] or {})
    for name in data.get("theory") or {}:
        options = dict(data["theory"][name] or {})
        arguments = options.pop("extra_args", None) or {}
        blocks["theory/" + name] = options
        blocks["theory/" + name + "/extra_args"] = dict(arguments)
    return blocks


def compare_yamls(
    baseline,  # the baseline yamls (tests/baseline_yamls)
    working,  # the working copies of a run (RUN/yamls)
    output,  # the report to write (RUN/recommended_settings.tsv)
    change_log=None,  # the run's log of the working-copy writes, or None
):
    """Write the settings in which the working copies differ from the baseline.

    Each line names the example (the path of the copy relative to the
    folder, which is the example's path relative to the project), the
    block, the key, the baseline value, the working value and the
    selection that wrote it (the last line of change_log for that file,
    block and key; "run" when the log has none).

    Arguments:
      baseline   = the baseline yamls folder.
      working    = the working copies folder.
      output     = the report file (WORKING_REPORT_COLUMNS).
      change_log = the tab-separated log of apply_settings, or None.

    Returns:
      the number of lines written.
    """
    from cobaya.yaml import yaml_load_file

    writers = {}
    if change_log is not None and os.path.isfile(change_log):
        with open(change_log) as handle:
            for row in handle.read().splitlines()[1:]:
                fields = row.split("\t")
                if 6 != len(fields):
                    continue
                relative = os.path.relpath(os.path.abspath(fields[0]),
                                           os.path.abspath(working))
                writers[(relative, fields[1], fields[2])] = fields[5]
    lines = []
    for folder, subfolders, files in os.walk(baseline):
        subfolders.sort()
        for name in sorted(files):
            if not name.endswith(".yaml"):
                continue
            path = os.path.join(folder, name)
            relative = os.path.relpath(path, baseline)
            first = _settings_blocks(data=yaml_load_file(path))
            copy = os.path.join(working, relative)
            if not os.path.isfile(copy):
                raise ValueError(f"{copy} is missing from the working copies")
            second = _settings_blocks(data=yaml_load_file(copy))
            for block in first:
                for key in second.get(block, {}):
                    old = first[block].get(key)
                    new = second[block][key]
                    if key in first[block] and old == new:
                        continue
                    selection = writers.get((relative, block, key), "run")
                    lines.append(f"{relative}\t{block}\t{key}\t{format_value(old)}\t"
                                 f"{format_value(new)}\t{selection}")
                # a key the working copy lost (no selection deletes one, so
                # a hand edit of the copy): reported, never applied
                for key in first[block]:
                    if key in second.get(block, {}):
                        continue
                    lines.append(f"{relative}\t{block}\t{key}\t"
                                 f"{format_value(first[block][key])}\t{DELETED}\trun")
    with open(output, "w") as handle:
        handle.write("\t".join(WORKING_REPORT_COLUMNS) + "\n")
        for line in lines:
            handle.write(line + "\n")
    if lines:
        print(f"{len(lines)} numerical settings differ from the baseline YAMLs",
              flush=True)
    else:
        print("Numerical settings match the baseline YAMLs.", flush=True)
    return len(lines)


def _translate_working_rows(
    rows,  # the lines of a compare_yamls report after its header
    project,  # the project folder whose yamls receive the report
    report,  # the report path, for messages
):
    """Turn the lines of a compare_yamls report into lines naming the yaml to write.

    A likelihood setting goes into the user's example when the example states
    the key or fixes dark energy, else into the class yaml; a theory setting
    goes into the example.

    Arguments:
      rows    = the report lines (example, block, key, baseline, recommended,
                selection).
      project = the project folder.
      report  = the report path.

    Returns:
      list of lines in the form apply_report reads (file, block, key,
      current, recommended, selection), file relative to the current folder.

    Raises:
      ValueError when a line has not six fields, an example is missing,
      or two lines conflict on one class-yaml key.
    """
    from cobaya.yaml import yaml_load_file

    translated = []
    class_values = {}
    for number, row in enumerate(rows, start=2):
        fields = row.split("\t")
        if 6 != len(fields):
            raise ValueError(f"{report}, line {number}: {len(fields)} fields, not 6")
        example, block_text, key, current, recommended, selection = fields
        if DELETED == recommended:
            raise ValueError(f"{report}, line {number}: the run's working copy of "
                             f"{example} lost {key} ({block_text}); a run never "
                             "deletes a setting, so nothing is written")
        path = os.path.join(project, example)
        if not os.path.isfile(path):
            raise ValueError(f"{report}, line {number}: the example {path} "
                             "does not exist")
        target = path
        target_block = block_text
        if block_text.startswith("likelihood/"):
            name = block_text.split("/", 1)[1]
            source = yaml_load_file(path)
            stated = (source.get("likelihood") or {}).get(name) or {}
            dark = source.get("params", {}).get("w", {})
            variable = isinstance(dark, dict) and "prior" in dark
            if key not in stated and not variable:
                class_path = os.path.join(project, "likelihood", name.split(".")[-1] + ".yaml")
                defaults = yaml_load_file(class_path)
                expected = _read_yaml_text(f"{key}: {current}\n", class_path)[key]
                if defaults.get(key) != expected:
                    raise ValueError(f"{path} inherited a different value of {key}")
                current = "None"
            if key not in stated and variable:
                module = name.split(".")[-1]
                target = os.path.join(project, "likelihood", module + ".yaml")
                target_block = "(top level)"
                earlier = class_values.get((target, key))
                if earlier is not None and earlier != recommended:
                    raise ValueError(
                        f"{report}: {key} of {target} gets {earlier} and {recommended} "
                        "from two examples; nothing is written")
                if earlier is not None:
                    continue
                class_values[(target, key)] = recommended
        translated.append("\t".join([_record_path(target), target_block, key,
                                     current, recommended, selection]))
    return translated


def apply_report(
    report,  # recommended_settings.tsv of a run
    change_log=None,  # tab-separated log of the writes, or None
    project=None,  # project folder of a compare_yamls report; None = this one
):
    """Write every recommendation of a report into its yaml.

    Every line is checked before any write: the yaml exists and the key still
    holds the report's current value. A file with a failing line is refused
    and named; the other files are written with apply_settings, in report
    order. A compare_yamls report is first translated
    (_translate_working_rows).

    Arguments:
      report     = the report file.
      change_log = tab-separated log of the writes (the yaml_changes.tsv columns),
                   or None.

    Returns:
      (made, refused): made = list of (file, block, key, old text, new
      text); refused = sorted list of the files left unchanged.

    Raises:
      ValueError when the report is not a report, a line has not six
      fields, a yaml is missing or a line names a baseline yaml (then
      nothing is written).
    """
    with open(report) as handle:
        rows = handle.read().splitlines()
    if 2 <= len(rows) and rows[0].split("\t") == WORKING_REPORT_COLUMNS:
        if project is None:
            raise ValueError("Applying a run report requires the project folder")
        translated = _translate_working_rows(
            rows=rows[1:],
            project=project,
            report=report,
        )
        rows = ["file\tblock\tkey\tcurrent\trecommended\tselection"] + translated
    if 2 > len(rows) or rows[0].split("\t")[:5] != [
            "file", "block", "key", "current", "recommended"]:
        raise ValueError(f"{report} is not a report of recommended settings "
                         "(or recommends nothing)")
    # (file, block, selection) -> {key: value}, in the order of the report
    groups = {}
    refused = set()
    for number, row in enumerate(rows[1:], start=2):
        fields = row.split("\t")
        if 6 != len(fields):
            raise ValueError(f"{report}, line {number}: {len(fields)} fields, not 6")
        path, block_text, key, current, recommended, selection = fields
        if _is_baseline_yaml(path):
            raise ValueError(f"{report}, line {number}: {path} is a baseline yaml "
                             "of the tests, which this script never writes")
        if not os.path.isfile(path):
            raise ValueError(f"{report}, line {number}: {path} does not exist "
                             "(run from the Cocoa/ folder of the run)")
        block = ()
        if "(top level)" != block_text:
            block = tuple(block_text.split("/"))
        with open(path) as handle:
            data = _read_yaml_text(handle.read(), path)
        # the block of the report; a block removed after the run is
        # refused like an edited value
        for name in block:
            if isinstance(data, dict):
                data = data.get(name)
        # the recommended text is yaml: read it back as the value
        value = _read_yaml_text(f"{key}: {recommended}\n", path)[key]
        found = "(block not found)"
        same = False
        holds = False
        if isinstance(data, dict):
            # compare values, not texts: "None" is a key the block does
            # not state, any other text is read as yaml
            present = key in data
            found = data[key] if present else "(not stated)"
            same = present == ("None" != current)
            if same and present:
                same = data[key] == _read_yaml_text(f"{key}: {current}\n", path)[key]
            holds = present and data[key] == value
        if holds:
            print(f"{path}: {block_text}: {key} already holds the recommendation "
                  f"{recommended} ({selection})", flush=True)
            continue
        if not same:
            print(f"REFUSED {path}: {block_text}: {key} is {found} in the yaml, "
                  f"the run measured with {current}, the recommended value is "
                  f"{recommended} ({selection}). The file is unchanged: it was "
                  f"edited after the run. Apply the line of {report} by hand "
                  "if it still holds.", flush=True)
            refused.add(path)
            continue
        groups.setdefault((path, block, selection), {})[key] = value
    made = []
    for (path, block, selection), values in groups.items():
        if path in refused:
            continue
        changes = apply_settings(path, block, values, selection, change_log)
        block_text = "/".join(block) or "(top level)"
        for key, old, new in changes:
            made.append((_record_path(path), block_text, key, old, new))
    return made, sorted(refused)


def main(script):
    """Apply a report of recommended settings (--from-report).

    Returns:
      0 when every file was written or already held the report; 1 when a
      file was refused (its lines stay in the report). A changed yaml
      prints a line that starts with "CHANGED".
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="Write the recommended settings of a report-only test run "
                    "(RUN/recommended_settings.tsv) into the yamls. Run from the "
                    "Cocoa/ folder.")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--from-report", metavar="REPORT")
    modes.add_argument("--compare-yamls", metavar="WORKING_COPIES",
                       help="no yaml written: write --output, the settings in "
                            "which the working copies of a run differ from the "
                            "baseline yamls")
    parser.add_argument("--change-log", default=None,
                        help="--from-report: tab-separated log of every yaml "
                             "change; --compare-yamls: the run's log of the "
                             "working-copy writes (names the selections)")
    parser.add_argument("--output", default=None,
                        help="--compare-yamls: the report to write")
    parser.add_argument("--project", default=None,
                        help="--from-report: project folder of a --compare-yamls "
                             "report (default this project)")
    args = parser.parse_args()
    if args.compare_yamls is not None:
        if args.output is None:
            parser.error("--compare-yamls needs --output")
        tests = os.path.dirname(os.path.dirname(os.path.abspath(script)))
        compare_yamls(
            baseline=os.path.join(tests, "baseline_yamls"),
            working=args.compare_yamls,
            output=args.output,
            change_log=args.change_log,
        )
        return 0
    made, refused = apply_report(
        report=args.from_report,
        change_log=args.change_log,
        project=args.project or os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(script)))),
    )
    if made:
        print(f"CHANGED: {len(made)} yaml lines from {args.from_report}; review "
              "with git diff", flush=True)
    elif not refused:
        print(f"unchanged: the yamls already hold {args.from_report}", flush=True)
    if refused:
        print(f"{len(refused)} file(s) refused and left unchanged: "
              f"{', '.join(refused)}; their lines stay in {args.from_report}",
              flush=True)
        return 1
    return 0
