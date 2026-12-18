"""Notebook tools for covariance components and survey assembly.

Covariance here means the covariance of the measured data vector, not a
power spectrum: with d_i one angular-bin correlation or one bandpower
estimate, Cov[i,j] = <(d_i - <d_i>)(d_j - <d_j>)> describes how two
estimates fluctuate together across realizations of the survey. The
angular spectra C_ell below are inputs to this matrix, not the matrix
itself.

A survey covariance has three components: the Gaussian part G, built from
the two Wick pairings of signal-plus-noise power spectra, where the signal
spectra may use the nonlinear matter power and the selected Gaussian
extensions; the super-sample covariance SSC, from the
response of the measured spectra to density modes larger than the survey
footprint; and the connected non-Gaussian part cNG, built from the
halo-model matter trispectrum. The forecast returns the three components
separately.

The caller supplies an initialized project interface. This package never
imports a project's compiled module. Reading a supplied likelihood covariance
requires an explicit call to the comparison tools in likelihood.py.
Survey numbers, redshift files and modeling choices belong to the notebook
or project example. The underlying C components run with OpenMP threads and
SIMDe vector instructions; Python prepares common inputs and assembles the
requested matrix blocks.

The kernels module prepares geometry and spectra, survey assembles
galaxy and shear covariances, and precision compares the matrices.
Import forecast_cluster explicitly for counts and cluster correlations.
"""

from .kernels import (
    DenseLogTable, angular_rule, cap_mask, correlation_pair_area,
    covariance_accuracy, footprint_area, footprint_mask, gaussian_block,
    halo_mass_edges, halo_power_response, halo_trispectrum,
    load_covariance_accuracy, load_mask_cl, mask_area, noise_powers,
    observed_spectra, realspace_block, refine_power_tables, shear_gaussian,
)
from .precision import covariance_modes, compare_covariances
from .survey import realspace_covariance, fourier_covariance, observable_rows
