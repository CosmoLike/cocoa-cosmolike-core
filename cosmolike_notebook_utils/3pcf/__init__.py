"""Array-only figures for three-point shear and aperture statistics.

Python identifiers cannot begin with a digit. Import this package with
importlib.import_module("cosmolike_notebook_utils.3pcf").
The functions calculate no cosmology and import no compiled interface.
See README.md for array axes, estimator labels and paper comparisons.

The files of this package:

  plots                 aperture moments (plot_Map3); natural shear
                        components as maps (plot_Gamma) or as slices
                        (plot_natural_components); signed intrinsic
                        alignment terms (plot_ia_components,
                        plot_ia_operator_placement); source-versus-port
                        residuals (plot_code_comparison); parameter
                        errors (plot_parameter_errors); and
                        check_figure_labels, which refuses a label or
                        legend that touches the data.
  derivative_templates  parameter-response fits (compare_templates,
                        plot_derivative_templates) and the Fisher
                        accuracy plots (plot_noise_contributions,
                        plot_accuracy_screen, plot_full_checks,
                        plot_xi_preflight). This file does not import
                        it; load it with importlib.import_module(
                        "cosmolike_notebook_utils.3pcf.derivative_templates").
  tests/test_plots.py   pytest checks of the plotted arrays.
  tests/render_examples.py
                        draws every figure family into the des_3pcf
                        project's chains/3pcf_plot_examples/ folder.

The package also re-exports three figures of plot_covariances:
plot_correlation, plot_covariance_components and plot_covariance_diagonal.
"""

from .plots import (
    plot_Map3,
    plot_Gamma,
    plot_natural_components,
    plot_ia_components,
    plot_ia_operator_placement,
    check_figure_labels,
    plot_code_comparison,
    plot_parameter_errors,
)
from ..plot_covariances import (
    plot_correlation,
    plot_covariance_components,
    plot_covariance_diagonal,
)

__all__ = [
    "plot_Map3",
    "plot_Gamma",
    "plot_natural_components",
    "plot_ia_components",
    "plot_ia_operator_placement",
    "plot_code_comparison",
    "plot_parameter_errors",
    "plot_correlation",
    "plot_covariance_components",
    "plot_covariance_diagonal",
    "check_figure_labels",
]
