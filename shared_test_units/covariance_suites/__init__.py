"""Covariance checks bound to each survey's own compiled interface.

How to read this module
-----------------------
Start with preserve_omp_threads: it brackets tests that change the
process-wide OpenMP team. The other modules bind checks to a survey interface.


Each project binds the factories in this package to its survey inputs and
compiled library. Thread sweeps call OpenMP's process-wide runtime, so tests
that change its team size restore the entering value even after an assertion.
"""

import ctypes
from contextlib import contextmanager

from ..worker_process import omp_max_threads


@contextmanager
def preserve_omp_threads(ci):
    """Restore the native thread count after a bound test changes it.

    The context manager also works as a decorator. Reading the value from
    the same loaded library keeps the saved state tied to the tested core.

    Arguments:
      ci = compiled survey interface whose OpenMP runtime the test changes.

    Returns:
      context manager that yields nothing and restores the entering count.
    """
    library = ctypes.CDLL(ci.__file__)
    original = omp_max_threads(library)
    try:
        yield
    finally:
        ci.set_omp_threads(original)
