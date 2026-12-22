"""Shared helpers for the EXAMPLE_EVALUATE notebooks of every project.

Each Cosmolike project ships Jupyter notebooks that drive the compiled
interface directly (their own CAMB run, set_cosmology, the nuisance
setters, compute_data_vector_masked). The functions that do not
depend on a project live here, once.

Private copies in each notebook would drift apart, and every interface
upgrade would have to be repeated in each one. Each notebook imports
the package once:

    sys.path.insert(0, os.environ['ROOTDIR']
                    + '/external_modules/code/cosmolike_core')
    import cosmolike_notebook_utils as cnu

Design rule for this package: it never imports a project's compiled
interface (cosmolike_<project>_interface). Each project compiles its
own interface module, so a function that needs cosmolike receives the
notebook's interface-bound callable as an argument instead (the `dv`
and `ddv` parameters of the Fisher helpers).

The import above binds the functions named at the end of this file
(cnu.plot_xi, cnu.get_Fisher, ...). They come from these modules:

  camb_cosmology     get_camb_cosmology: one CAMB run packaged into
                     the tuple set_cosmology consumes, on the nested
                     dyadic grids shared with the likelihoods.
  plot_datavectors   tomographic plots of the data vectors: cosmic
                     shear (plot_C_ss_tomo_limber, plot_xi),
                     galaxy-galaxy lensing (plot_C_gs_tomo_limber,
                     plot_gammat_tomo_limber), galaxy clustering
                     (plot_C_gg_tomo, plot_wtheta_tomo), and the
                     baryonic-feedback (bfmt) parameter sweeps
                     (plot_baryon_suppression).
  plot_diagnostics   plot_scale_cuts: a per-bin scale cut (l_max of the
                     Fourier band powers, theta_min in real space)
                     against k_max at z = 0, one curve per bin.
                     plot_response_function: a data vector's response
                     to the matter power spectrum, both
                     d ln DV / d ln k and the cumulative R(k_max).
                     plot_thread_scaling is not bound as cnu.*.
  plot_fastpt        matched C-FAST-PT and Python FAST-PT spectra,
                     residuals, internal-grid and radial-kernel plots.
  fisher             get_ddv and get_ddv_dkit differentiate the mean.
                     get_Fisher and get_Fisher2 assemble information,
                     add_gaussian_priors adds prior precision, and
                     get_FoM measures a constraint. get_stencil_noise,
                     get_fom_noise_weights and predict_fom_noise estimate
                     sensitivity to numerical errors. plot_Fisher,
                     plot_Fisher_amplitude_cut and plot_Fisher_prior_walls
                     show contours. Import the fisher module for helpers
                     such as five_point and stable_inverse.

The other modules and the two subpackages are not imported by this
file, so `import cosmolike_notebook_utils as cnu` does not bind them.
Notebooks, project wrappers and tests import them explicitly:

    from cosmolike_notebook_utils import caches
    from cosmolike_notebook_utils import covariance as cov
    from cosmolike_notebook_utils import plot_covariances as pcov
    from cosmolike_notebook_utils import plot_datavectors_cluster as pdc
    from cosmolike_notebook_utils.plot_diagnostics import (
        plot_thread_scaling)
    threepcf = importlib.import_module("cosmolike_notebook_utils.3pcf")

  caches             caches of notebook results in a project's chains/
                     folder: read_or_build reads a cache when the file
                     is there and otherwise computes and writes it; a
                     cache made with other settings stops the read with
                     a message naming every difference, and no file is
                     replaced without overwrite=True.
                     Independent jobs on MPI ranks: a greedy coloring
                     that groups tomographic bins into batches so no
                     batch holds both bins of a cross pair, and the
                     fixed job-to-rank assignment and loop, with the
                     MPI communicator passed in.
  covariance         subpackage: component preparation, Gaussian
                     blocks, real-space and Fourier survey matrices,
                     dense-linear lookup tables and covariance
                     eigenvalue diagnostics; its forecast_cluster
                     module is imported explicitly for cluster counts.
  plot_covariances   correlation triangles, component maps/histograms,
                     standard deviations per angular or multipole bin,
                     and halo trispectrum terms, from supplied arrays.
  plot_datavectors_cluster
                     the cluster blocks of the data vector (counts,
                     cluster lensing, cluster clustering, cluster x
                     galaxy), with the conventions of plot_datavectors.
  plot_diagnostics   plot_thread_scaling: elapsed times and speedups
                     from supplied OpenMP timing records.
  plot_nz_reconstruction
                     compare a redshift histogram with the saved curves
                     reconstructed by the compiled distribution reader;
                     the file also runs as a command-line redraw.
  3pcf               subpackage: three-point shear and aperture
                     statistic figures and the comparison of parameter
                     responses. A Python name cannot begin with a
                     digit, so importlib imports it.

The notebooks keep everything project-specific: fiducial parameter
values, tomographic-bin layouts, the interface init sequence, and
thin wrappers that bind those to the functions here.
"""

from importlib import import_module as _import_module

from .camb_cosmology import get_camb_cosmology
from .fisher import (add_gaussian_priors, get_Fisher, get_Fisher2,
                     get_FoM, get_ddv, get_ddv_dkit,
                     get_fom_noise_weights, get_stencil_noise,
                     plot_Fisher, plot_Fisher_amplitude_cut,
                     plot_Fisher_prior_walls, predict_fom_noise)
from .plot_fastpt import (plot_bias_comparison, plot_ia_comparison,
                          plot_internal_boost_and_p13_kernels)


# The plotting modules import matplotlib at module scope. Resolve their
# existing public attributes only when requested, allowing numeric helpers
# to be used in installations without plotting dependencies.
_LAZY_PLOTTING = {
    "plot_C_gg_tomo": "plot_datavectors",
    "plot_C_gs_tomo_limber": "plot_datavectors",
    "plot_C_ss_tomo_limber": "plot_datavectors",
    "plot_baryon_suppression": "plot_datavectors",
    "plot_gammat_tomo_limber": "plot_datavectors",
    "plot_wtheta_tomo": "plot_datavectors",
    "plot_xi": "plot_datavectors",
    "plot_response_function": "plot_diagnostics",
    "plot_scale_cuts": "plot_diagnostics",
    "plot_datavectors": "plot_datavectors",
    "plot_diagnostics": "plot_diagnostics",
}


def __getattr__(name):
    if name not in _LAZY_PLOTTING:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name = _LAZY_PLOTTING[name]
    module = _import_module("." + module_name, __name__)
    value = module if name == module_name else getattr(module, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY_PLOTTING))


__all__ = [
    "camb_cosmology", "fisher", "plot_fastpt", "get_camb_cosmology",
    "add_gaussian_priors", "get_Fisher", "get_Fisher2", "get_FoM",
    "get_ddv", "get_ddv_dkit", "get_fom_noise_weights", "get_stencil_noise",
    "plot_Fisher", "plot_Fisher_amplitude_cut", "plot_Fisher_prior_walls",
    "predict_fom_noise", "plot_bias_comparison", "plot_ia_comparison",
    "plot_internal_boost_and_p13_kernels", "set_notebook_accuracy",
    *_LAZY_PLOTTING,
]


def set_notebook_accuracy(
    interface,
    *,
    accuracy_boost,
    integration_accuracy,
    internal_accuracyboost,
    **probe_multipliers,
):
    """Apply global, probe and supported FAST-PT boosts in one native call.

    The native setter validates the FAST-PT grid with the other grids before
    changing numerical state. An interface without this parameter, such as
    DESI, accepts only ``None`` for the FAST-PT request.

    Arguments:
      interface            = the project's compiled module with init_accuracy_boost.
      accuracy_boost       = positive finite global sampling factor.
      integration_accuracy = native integration order level.
      internal_accuracyboost = positive finite FAST-PT fraction, or None
          when the interface has no FAST-PT grid control.
      **probe_multipliers  = positive finite integration_accuracy_* factors.

    Raises:
      ValueError if a factor is invalid.
      TypeError if the binding does not accept a requested control. Pass
      internal_accuracyboost=None for a binding without a FAST-PT setting.

    The call changes the interface's process-global numerical settings.
    """
    from math import isfinite

    boost = float(accuracy_boost)
    if not (0 < boost and isfinite(boost)):
        raise ValueError(f"accuracy_boost={accuracy_boost!r} must be finite and positive")
    if internal_accuracyboost is not None:
        fraction = float(internal_accuracyboost)
        if not (0 < fraction and isfinite(fraction) and isfinite(boost * fraction)):
            raise ValueError(
                f"internal_accuracyboost={internal_accuracyboost!r} must be finite "
                "and positive with a finite boosted value"
            )
    for name, value in probe_multipliers.items():
        factor = float(value)
        if not (0 < factor and isfinite(factor)):
            raise ValueError(f"{name}={value!r} must be finite and positive")
        probe_multipliers[name] = factor

    if internal_accuracyboost is not None:
        probe_multipliers["internal_accuracyboost"] = fraction
    # The combined setter is the authority on accepted keywords. The
    # standalone interface supports this fraction without a second setter.
    interface.init_accuracy_boost(
        accuracy_boost=boost,
        integration_accuracy=integration_accuracy,
        **probe_multipliers,
    )
