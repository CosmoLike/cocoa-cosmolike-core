"""Load an explicitly selected three-point binding and project test inputs.

How to read this module
-----------------------
Read selected_module for the compiled extension selection, then
selected_helper for its project input file. Both require an explicit path
so a test cannot silently bind another build.
"""

import importlib
import importlib.util
import os
from pathlib import Path
import sys

import pytest


def selected_module():
    """Return the requested native extension with an explicit import name."""
    name = os.environ.get("COCOA_3PCF_MODULE")
    if not name:
        pytest.skip(
            "Set COCOA_3PCF_MODULE to run this optional native check",
            allow_module_level=True,
        )
    return importlib.import_module(name)


def selected_helper():
    """Load the project input module from its explicit path once per process."""
    # Resolve a single explicit helper path so tests cannot pick up another
    # project's fixture from the module search path.
    name = os.environ.get("COCOA_3PCF_TEST_HELPER")
    if not name:
        raise ValueError(
            "COCOA_3PCF_TEST_HELPER is unset; give the project input file path"
        )
    path = Path(name).resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"COCOA_3PCF_TEST_HELPER={path} is not a file; select the "
            "project's controlled-input Python module"
        )
    module_name = "cocoa_selected_3pcf_test_helper"
    if module_name not in sys.modules:
        specification = importlib.util.spec_from_file_location(module_name, path)
        module = importlib.util.module_from_spec(specification)
        sys.modules[module_name] = module
        try:
            specification.loader.exec_module(module)
        except BaseException:
            del sys.modules[module_name]
            raise
    return sys.modules[module_name]
