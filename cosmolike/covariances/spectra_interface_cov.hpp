#ifndef COSMOLIKE_SPECTRA_INTERFACE_COV_HPP
#define COSMOLIKE_SPECTRA_INTERFACE_COV_HPP

#include <pybind11/pybind11.h>

namespace cosmolike_interface {

// Register every galaxy/shear covariance binding on a project module:
// the production NumPy bindings in the submodule module.covariance, and
// the Armadillo notebook bindings with the same names on module itself.
// Each project interface calls this once, unless built with
// COSMOLIKE_NO_COVARIANCE.
void bind_covariance(pybind11::module_& module);

// Notebook bindings of the individual components (python_components_cov.cpp).
// Each copies its Python inputs into owning Armadillo containers.
void bind_covariance_components(pybind11::module_& module);

// Production bindings for command-line covariance runs, registered in the
// submodule `covariance` of a project's Python module.
//
// Array contract shared by every binding:
// - Inputs are borrowed. Each array argument must already be C-contiguous
//   float64 (int32 for integer maps); noconvert() makes pybind11 reject
//   any other dtype or layout instead of silently copying it. The C code
//   reads the caller's memory and never writes to it.
// - Outputs are new NumPy arrays that own their memory. A later call or a
//   cosmology change cannot modify an earlier result.
// - Each binding checks the shapes, values and initialized state listed
//   in its comment before any C call, so those mistakes stop the process
//   at the binding (critical + exit, like every check in these files)
//   with a message naming the input, before any partial C computation.
//   The C routines keep their own fatal checks (for example flat
//   geometry, or a computed pair area <= 0).
//
// Numerical work stays in the shared C routines, also called by the
// Armadillo notebook wrappers. The conversions call no BLAS routine; the
// C routines run their own OpenMP loops, with the team size chosen by the
// module's set_omp_threads (which also keeps OpenBLAS at one thread).

// Create parent.covariance; register the components, the matrix
// assemblers and covariance_limber_spectra (alias covariance_spectra).
void bind_covariance_production(pybind11::module_& parent);

// Component bindings of components_interface_cov.cpp: quadrature rule,
// Wick and projection sums, angular and band operators, pair noise, mask
// and SSC terms, halo moments, power, tree averages, halo trispectrum
// and halo response.
void bind_production_components_cov(pybind11::module_& module);

// Whole Gaussian and connected matrices, matrix_interface_cov.cpp.
void bind_production_matrices_cov(pybind11::module_& module);

// Cluster bindings of cluster_interface_cov.cpp, added to the existing
// parent.covariance: call bind_covariance_production(parent) first.
void bind_production_cluster_cov(pybind11::module_& parent);

}
#endif
