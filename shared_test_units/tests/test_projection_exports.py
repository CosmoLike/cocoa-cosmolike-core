"""Guard for the native-integration names that survey scripts import.

The native integration code lives in shared_test_units/
native_integration.py, but the surveys' committed test scripts still
import its names — the constant tables, the private helpers and the
public entry points — from shared_test_units/projection_suites.py, the
module that owned them earlier. projection_suites therefore re-exports
them, and this guard pins that contract.

The check is identity (is), not equality: a re-export that copied a
table or dictionary would pass an equality test at import time and then
drift apart as soon as one copy is changed at run time, leaving the two
modules computing with different settings. A failure means a name was
removed, renamed or turned into a copy; restore the re-export in
projection_suites.py or update every survey script in the same change.
"""

from shared_test_units import native_integration
from shared_test_units import projection_suites


def test_integration_exports():
    """Check that every re-exported name is the very same object.

    The list covers the constant setting tables, the private helpers the
    survey scripts call directly, and the public entry points. Each must
    resolve from projection_suites to the identical object owned by
    native_integration, so there is exactly one copy of every table and
    function at run time.
    """
    names = (
        "NATIVE_KEYS",
        "NATIVE_REFERENCE",
        "NATIVE_CANDIDATES",
        "NATIVE_EXTENDED_REFERENCE",
        "NATIVE_6X2PT_KEYS",
        "NATIVE_TIMING_THREADS",
        "_interface",
        "_native_space",
        "_native_trial_info",
        "_native_at_least_floor",
        "_native_trial",
        "_native_node_counts",
        "_native_selection_order",
        "_native_mpi_trials",
        "native_integration_suite",
        "read_focused_native_selection",
        "select_focused_native_setting",
        "check_focused_native_accuracy",
        "search_native_integration_cost",
    )
    for name in names:
        current = getattr(native_integration, name)
        assert getattr(projection_suites, name) is current, name
