"""Initialization and OpenMP helpers for the single active C/C++ model."""

from math import isfinite
from numbers import Integral, Real
from . import raw


_PROBE_FACTORS = {f"integration_accuracy_{probe}" for probe in (
    "ss", "gs", "gg", "cg", "cc", "cs", "n", "gk", "ks", "kk",
)}


def _thread_count(n_threads):
    if isinstance(n_threads, bool) or not isinstance(n_threads, Integral):
        raise ValueError("n_threads must be a positive integer")
    n_threads = int(n_threads)
    if not 1 <= n_threads <= 2**31 - 1:
        raise ValueError("n_threads must be between 1 and INT_MAX")
    return n_threads


def _positive_factor(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return float(value)


def set_omp_threads(n_threads):
    """Set the number of OpenMP workers for subsequent native calculations."""
    raw.set_omp_threads(_thread_count(n_threads))


def initialize(n_threads=None, *, accuracy_boost=1.0, integration_accuracy=0, **accuracy):
    """Reset the active model and apply numerical settings.

    Install survey geometry, sample distributions, cosmology, and nuisance
    parameters afterwards through raw. With n_threads=None the current
    OpenMP setting is retained. Additional accuracy controls are forwarded
    to raw.init_accuracy_boost.
    """
    if n_threads is not None:
        n_threads = _thread_count(n_threads)
    accuracy_boost = _positive_factor(accuracy_boost, "accuracy_boost")
    if isinstance(integration_accuracy, bool) or not isinstance(integration_accuracy, Integral):
        raise ValueError("integration_accuracy must be an integer")
    # These are the same bounds used by the standalone native setter;
    # check them before resetting a previously initialized model.
    if not 1.0 <= accuracy_boost <= 1024.0 or not -126 <= integration_accuracy <= 126:
        raise ValueError("Require accuracy_boost in [1,1024] and integration_accuracy in [-126,126]")
    for name, value in accuracy.items():
        if name in _PROBE_FACTORS:
            accuracy[name] = _positive_factor(value, name)
            if accuracy[name] > (2**31 - 1)/8192.0:
                raise ValueError(f"{name} exceeds the quadrature node limit")
        elif name == "internal_accuracyboost":
            if value is not None:
                accuracy[name] = _positive_factor(value, name)
        else:
            raise TypeError(f"Unknown accuracy control {name!r}")
    raw.initial_setup()
    if n_threads is not None:
        raw.set_omp_threads(n_threads)
    raw.init_accuracy_boost(
        accuracy_boost=accuracy_boost,
        integration_accuracy=int(integration_accuracy),
        **accuracy,
    )
