#ifndef COSMOLIKE_SPECTRA_INTERFACE_COV_HPP
#define COSMOLIKE_SPECTRA_INTERFACE_COV_HPP

#include <pybind11/pybind11.h>

namespace cosmolike_interface {

// Register every galaxy/shear covariance binding on a project module:
// the production NumPy bindings in the submodule module.covariance, and
// the Armadillo notebook bindings with the same names on module itself.
//
// Each project interface calls this once, unless built with
// COSMOLIKE_NO_COVARIANCE.
void bind_covariance(pybind11::module_& module);

// Production bindings for command-line covariance runs, registered in the
// submodule `covariance` of a project's Python module.
//
// Array contract shared by every binding:
// - Inputs are borrowed: C reads the caller's memory in place, without a
//   copy, and never writes to it.
// - Each array argument must already be C-contiguous (row-major, each row
//   one unbroken block) float64, or int32 for integer maps;
//   original_array_cov<T> and storage_cov enforce dtype, layout and mask
//   rules before borrowing. The optional B spectrum has the same check unless
//   it is None.
// - Outputs are NumPy arrays allocated by the binding, which own their
//   memory. A later call or a cosmology change cannot modify an earlier
//   result.
// - A type or layout mismatch raises TypeError.
// - The bindings check shapes, values and initialized state before
//   calling a kernel. A failed physical check reports the input and
//   stops the process.
// - The C routines keep their own fatal checks (for example flat
//   geometry, or a computed pair area <= 0).
//
// Numerical work stays in the shared C routines, also called by the
// Armadillo notebook wrappers. The conversions call no BLAS routine; the
// C routines run their own OpenMP loops, with the team size chosen by the
// module's set_omp_threads (which also keeps OpenBLAS at one thread).

// Create parent.covariance; register the components, the matrix
// assemblers and covariance_limber_spectra (alias covariance_spectra).
void bind_covariance_production(pybind11::module_& parent);
}
#endif
