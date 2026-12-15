"""Keep subprocess creation in one place so new tests inherit rank affinity."""

import ast
import re
from pathlib import Path


SHARED = Path(__file__).resolve().parents[1]
COCOA = SHARED.parents[3]


def violations(source):
    """Return launch line numbers, including calls through imported aliases.

    Git revision lookups read text only. The existing os.fork abort
    control neither execs a worker nor starts an OpenMP region.
    """
    tree = ast.parse(source)
    modules = {"subprocess"}
    direct = {"Popen": "Popen"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for name in node.names:
                if "subprocess" == name.name:
                    modules.add(name.asname or name.name)
        elif isinstance(node, ast.ImportFrom) and "subprocess" == node.module:
            for name in node.names:
                direct[name.asname or name.name] = name.name

    # Include calls inside Python code passed as a string to a worker.
    pattern = re.compile(r"\b(?:subprocess\s*\.\s*run|Popen)\s*\(")
    bad = []
    for number, line in enumerate(source.splitlines(), start=1):
        if pattern.search(line):
            bad.append(number)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if isinstance(fn, ast.Name):
            method = direct.get(fn.id)
        elif isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id in modules:
            method = fn.attr
        else:
            continue
        if "check_output" == method:
            command = node.args[0] if node.args else None
            for option in node.keywords:
                if "args" == option.arg:
                    command = option.value
            if isinstance(command, (ast.List, ast.Tuple)) and command.elts:
                first = command.elts[0]
                if isinstance(first, ast.Constant) and "git" == first.value:
                    continue
        if method in ("run", "Popen", "call", "check_call", "check_output"):
            bad.append(node.lineno)
    return sorted(set(bad))


def test_no_direct_launch():
    """Inspect the shared tests and every installed survey test tree."""
    roots = [SHARED]
    projects = COCOA / "projects"
    if projects.is_dir():
        for project in sorted(projects.iterdir()):
            if "lssty1xdesi" == project.name:
                continue
            if (project / "tests").is_dir():
                roots.append(project / "tests")

    problems = []
    for folder in roots:
        for path in sorted(folder.rglob("*.py")):
            if path == SHARED / "worker_process.py":
                continue
            for line in violations(source=path.read_text(encoding="utf-8")):
                problems.append(f"{path.relative_to(COCOA)}:{line}")
    assert not problems, "Use shared_test_units.worker_process.run_worker in\n" + "\n".join(problems)


def test_launch_detection():
    """Exercise the guard even when every production launch is correct."""
    assert [1] == violations("subprocess." + "run(cmd)")
    assert [2] == violations("import subprocess as sp\nsp." + "Po" + "pen(cmd)")
    assert [2] == violations("from subprocess import run as start\nstart(cmd)")
    assert [] == violations("subprocess.check_output(['git', 'rev-parse', 'HEAD'])")
    assert [1] == violations("subprocess.check_output(['python', 'test.py'])")
    assert [1] == violations("code = 'subprocess." + "run(command)'")
    assert [] == violations("os.fork()\nrun_worker(args=command)")
