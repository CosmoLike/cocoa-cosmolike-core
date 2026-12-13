"""Check that compiled interface log setters control C diagnostics."""

import ctypes
import importlib

import pytest


def test_compiled_log_level_setters(capfd):
    """Info, debug, then info must filter the same C logger."""
    module_name = "cosmolike_lsst_y1_interface"
    if importlib.util.find_spec(module_name) is None:
        pytest.skip("LSST Y1 compiled interface is unavailable")
    ci = importlib.import_module(module_name)
    library = ctypes.CDLL(ci.__file__)
    emit = library.log_log
    emit.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p)
    emit.restype = None

    for setter, threshold in (
        (ci.set_log_level_info, 2),
        (ci.set_log_level_debug, 1),
        (ci.set_log_level_info, 2),
    ):
        setter()
        capfd.readouterr()
        for level in range(6):
            marker = f"cocoa-log-probe-{level}".encode()
            emit(level, b"probe.c", 1, marker)
        output = capfd.readouterr().err
        for level in range(6):
            marker = f"cocoa-log-probe-{level}"
            assert (marker in output) == (level >= threshold), output
