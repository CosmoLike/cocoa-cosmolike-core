"""Catch copied test implementations without restricting survey-specific drivers."""

import ast
from pathlib import Path

from cocoa_launch_scope import launch_projects


def repeated_implementations(folders):
    """Find substantial matching functions in different surveys.

    Compare executable statements, ignoring comments and docstrings. Small
    bindings and configuration tables are deliberately outside this check.
    A project name in a path or compiled import should not hide a copy.
    """
    seen = {}
    duplicates = []
    for folder in folders:
        for path in sorted(folder.glob("*.py")):
            tree = ast.parse(path.read_text(), filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, ast.FunctionDef):
                    continue
                if ast.get_docstring(node, clean=False) is not None:
                    node.body = node.body[1:]
                # Count statements, not raw lines. A multiline call to a
                # shared suite is still just one statement.
                statements = sum(isinstance(part, ast.stmt) for part in ast.walk(node)) - 1
                if statements < 30:
                    continue
                source = ast.unparse(node).replace(folder.parents[1].name, "SURVEY")
                earlier = seen.get(source)
                if earlier is None:
                    seen[source] = path
                elif earlier.parent != folder:
                    duplicates.append(f"{node.name} in {earlier} and {path}")
    return duplicates


def test_shared_survey_drivers(pytestconfig):
    """Check the installed two-point surveys during a cross-project audit."""
    root = Path(__file__).resolve().parents[5]
    folders = []
    for project in launch_projects(root=root, pytestconfig=pytestconfig):
        if (project / "tests/survey_test_settings.py").is_file():
            folders.append(project / "tests/data_vector")
            folders.append(project / "tests/covariance")
    if len(folders) > 2:
        duplicates = repeated_implementations(folders)
        assert not duplicates, "Share the copied test logic in shared_test_units\n" + "\n".join(duplicates)
