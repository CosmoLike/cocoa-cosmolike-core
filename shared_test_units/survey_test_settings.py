"""Read one project's declarations for shared survey test drivers.

Each project keeps its choices in tests/survey_test_settings.py. Loading by
the explicit project path avoids a module-name collision when several survey
projects are inspected in one Python process. The declarations are data;
shared_test_units retains the calculations and their validation.
"""

from pathlib import Path
import runpy


def load(
    project,  # owning project directory
    required=(),  # fields used by the caller's survey test step
):
    """Return the declarations in one project's test settings file.

    Arguments:
      project  = path to the owning project folder.
      required = field names that must be declared for this test step.

    Returns:
      A mapping of survey test choices, without initializing a model.

    Raises:
      ValueError if the file or its SETTINGS mapping is missing.
    Side effects: executes only the project's declarative Python file.
    """
    path = Path(project) / "tests/survey_test_settings.py"
    if not path.is_file():
        raise ValueError(
            f"{path} is missing; declare the project's shared survey test inputs"
        )
    settings = runpy.run_path(str(path)).get("SETTINGS")
    if not isinstance(settings, dict):
        raise ValueError(f"{path} must define a SETTINGS dictionary")
    for key in required:
        if key not in settings:
            raise ValueError(f"{path} is missing {key}; declare the survey test choice")
    return settings
