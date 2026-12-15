"""Select the project sources that belong to a Cocoa launch check."""

import os
from pathlib import Path


def project_folders(
    root,  # Cocoa folder
    paths,  # run folder, YAML folder and pytest selectors
):
    """Return the projects under test, or all installed projects for a core audit.

    A survey run can select only shared unit tests. Its run or YAML folder
    still identifies the survey. Standalone project tests can instead name
    their files on the pytest command line. Check all named projects.
    """
    projects = root / "projects"
    selected = set()
    for path in paths:
        if not path:
            continue
        # A pytest node ID can include ::Class::test after the filename.
        target = Path(path.split("::", 1)[0]).resolve()
        if target.is_relative_to(projects):
            parts = target.relative_to(projects).parts
            if parts and (projects / parts[0]).is_dir():
                selected.add(projects / parts[0])
    if not selected and projects.is_dir():
        selected.update(projects.iterdir())

    folders = []
    for project in sorted(selected):
        if "lssty1xdesi" != project.name and project.is_dir():
            folders.append(project)
    return folders


def launch_projects(
    root,  # Cocoa folder
    pytestconfig,  # command-line selectors supplied by pytest
):
    """Find the projects selected by this runner and its pytest command."""
    paths = list(pytestconfig.args)
    paths.append(os.environ.get("COCOA_TEST_RUN"))
    paths.append(os.environ.get("COCOA_TEST_YAMLS"))
    return project_folders(root=root, paths=paths)
