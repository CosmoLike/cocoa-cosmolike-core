"""Protect the integration imports used by existing survey test scripts."""

from shared_test_units import native_integration
from shared_test_units import projection_suites


def test_integration_exports():
    """Names used by survey scripts must resolve to the same functions and data.

    The one module owns the integration code. The other still serves the
    old import paths, including the private helpers used in the surveys.
    A copied array or dictionary could drift after initialization.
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
