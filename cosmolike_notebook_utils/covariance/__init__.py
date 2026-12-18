"""Notebook tools for covariance components and survey assembly.

Covariance here means the covariance of the measured data vector, not a
power spectrum: with d_i one angular-bin correlation or one bandpower
estimate, Cov[i,j] = <(d_i - <d_i>)(d_j - <d_j>)> describes how two
estimates fluctuate together across realizations of the survey. The
angular spectra C_ell below are inputs to this matrix, not the matrix
itself.

A survey covariance has three components, which the forecast returns
separately:
  - the Gaussian part G, built from the two Wick pairings of
    signal-plus-noise power spectra; the signal spectra may use the
    nonlinear matter power and the selected Gaussian extensions;
  - the super-sample covariance SSC, from the response of the measured
    spectra to density modes larger than the survey footprint;
  - the connected non-Gaussian part cNG, built from the halo-model
    matter trispectrum.

The caller supplies an initialized project interface. This package never
imports a project's compiled module. Reading a supplied likelihood
covariance requires an explicit call to the comparison tools in
likelihood.py.

Survey numbers, redshift files and modeling choices belong to the
notebook or project example. The underlying C components run with OpenMP
threads and SIMDe vector instructions; Python prepares common inputs and
assembles the requested matrix blocks.

Module map, in reading order:

  kernels           accuracy settings, mask and footprint geometry, noise,
                    angular spectra, Gaussian blocks, halo-model inputs
                    and dense power tables
  survey            G, SSC and cNG of one galaxy and shear survey, in
                    real or Fourier space
  forecast          install a galaxy and shear forecast in a project
                    interface, then compute and save its covariance
  forecast_cluster  the cluster 6x2pt+N forecast: counts, catalog
                    geometry, Y localization and the joint covariance
  precision         precision-matrix expansion from simulations, and the
                    eigenvalue and comparison checks of a covariance
  likelihood        read a supplied likelihood covariance and select the
                    same entries
  command_line      evaluate and save one covariance from a Cobaya-style
                    YAML file

Importing the package exposes the kernels, precision and survey functions
imported below. Import the other modules explicitly, for example
forecast_cluster for counts and cluster correlations.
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
