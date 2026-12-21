"""Standalone CosmoLike calculations for Python and notebooks.

The :data:`raw` extension uses one active, process-global cosmology,
redshift configuration, nuisance model and numerical settings for its
two-point, halo and analytic covariance calculations. Initialize the
state before evaluating these quantities and complete one configuration
before installing another. Separate Python threads must not install
or change the active state while a calculation is running. OpenMP
parallelism inside native kernels is controlled by set_omp_threads.

The three-point PhysicsModel and ProjectionGrid objects in
raw.threepcf own their physical tables and are independent of subsequent
changes to the active cosmology. Build a new model when its physical
inputs change. Reusable transform plans own their FFT scratch.
"""

import math
import re
import sys

from cosmolike_notebook_utils import covariance, fisher
from cosmolike_notebook_utils.camb_cosmology import get_camb_cosmology as _get_camb_tables

from . import _cosmolike_core as raw
from . import analytic_nz
from ._state import initialize, set_omp_threads

# These are re-exports of the same shared modules used by Cocoa.
# Both import forms use one module object.
sys.modules[f"{__name__}.covariance"] = covariance
sys.modules[f"{__name__}.fisher"] = fisher

__all__ = [
    "raw", "covariance", "fisher", "analytic_nz",
    "initialize", "set_omp_threads", "get_camb_cosmology",
]

_CAMB_TABLE_KEYS = (
    "log10k_2D", "z_2D", "lnP_linear", "lnP_nonlinear", "G",
    "z_G", "z_1D", "chi", "omegan2", "lnP_linear_cb",
)


def get_camb_cosmology(
    omegam, omegab, H0, ns, As_1e9, w=-1.0, w0pwa=None, mnu=0.06, *,
    wa=None, **options,
):
    """Run CAMB and return keyword arguments for raw.set_cosmology.

    The underlying shared CAMB helper supplies all ten cosmology tables.
    In this facade they are returned as a dictionary, for example
    raw.set_cosmology(omegam=omegam, omegab=omegab, H0=H0, **tables).

    Specify either wa or w0pwa (the sum w + wa) for the CPL dark-energy
    model. If both are omitted the equation of state is constant.
    Remaining keyword arguments are forwarded to the shared CAMB helper.
    Wavenumbers are in h/Mpc, distances in Mpc/h and power spectra in
    (Mpc/h)^3; linear and nonlinear log-power tables are flattened with
    redshift varying fastest. The optional CAMB dependency is required
    only when this function is called.
    """
    if w0pwa is None:
        w0pwa = w if wa is None else w + wa
    elif wa is not None and not math.isclose(w0pwa, w + wa, abs_tol=1e-12, rel_tol=1e-12):
        raise ValueError("w0pwa and wa must agree with w0pwa = w + wa")
    try:
        import camb
        version_match = re.match(r"^(\d+)\.(\d+)", camb.__version__)
        if version_match is None:
            raise RuntimeError(
                f"CAMB version {camb.__version__!r} has no numeric major.minor; "
                "install camb>=1.5,<2"
            )
        version = (int(version_match.group(1)), int(version_match.group(2)))
        if not (1, 5) <= version < (2, 0):
            raise RuntimeError(
                f"CAMB version {camb.__version__!r} is unsupported; "
                "install camb>=1.5,<2"
            )
        values = _get_camb_tables(
            omegam=omegam, omegab=omegab, H0=H0, ns=ns, As_1e9=As_1e9,
            w=w, w0pwa=w0pwa, mnu=mnu, **options,
        )
    except ModuleNotFoundError as exc:
        if exc.name == "camb":
            raise ModuleNotFoundError(
                "CAMB is required for get_camb_cosmology; install cosmolike-core[camb].",
                name="camb",
            ) from exc
        raise
    return dict(zip(_CAMB_TABLE_KEYS, values, strict=True))
