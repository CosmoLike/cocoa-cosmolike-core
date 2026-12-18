#include <cmath>
#include <vector>
#include <cstdlib>
#include <spdlog/spdlog.h>

// Abort on invalid input like the data-vector layer: print through
// the shared logger, then end the process. No C++ exceptions.
using spdlog::critical;
using std::exit;

#include <pybind11/numpy.h>
#include "spectra_interface_cov.hpp"
#include "gaussian_cov.h"
#include "cosmolike/basics.h"

namespace py = pybind11;

namespace cosmolike_interface {
// Every array argument below is registered with noconvert(): pybind11
// accepts only C-contiguous float64 (matrix_array_cov) or int32
// (index_array_cov) arrays, and the C assemblers read the caller's memory
// directly. Each returned matrix is a new NumPy array owned by Python.
using matrix_array_cov = py::array_t<double, py::array::c_style>;
using index_array_cov = py::array_t<int, py::array::c_style>;

// ---------------------------------------------------------------------------
// Assemble a Gaussian matrix from supplied field spectra and bin operators.
//
// An observable AB fluctuates with CD through the Wick pairings AC*BD and
// AD*BC. Each pairing needs the internal crossed field spectrum, including
// pairs absent from the observable list. The input therefore contains the
// complete field matrix at every consecutive integer multipole.
//
// Real-space white noise has an infinite multipole tail. The harmonic sum
// keeps signal and mixed noise, while the exact pair-area expression adds
// pure noise. Fourier bandpowers instead retain noise in the harmonic sum.
// The existing C primitives perform both calculations, including their
// SIMDe contractions. The shared C assembler distributes observable blocks
// across OpenMP workers; each worker retains the same ordered ell sums.
//
// This boundary validates the inputs once and transposes the spectra once
// into contiguous field-pair rows. gaussian_matrix_cov then allocates its
// scratch once per worker. NumPy owns the returned matrix, so later calls
// or cosmology changes cannot alter it. No cosmology or likelihood state
// is read or changed in this calculation.
//
// ARRAYS CROSSING THE BOUNDARY
//   spectra[nell,nfield,nfield]  signal C_AB at ell_min..ell_min+nell-1;
//                                real space wants shear legs in the
//                                observed-shear convention, while the
//                                Fourier binding averages the
//                                core-convention C_ell of the measured
//                                bandpowers; dimensionless
//   noise[nfield]                white noise 1/n or sigma_component^2/n,
//                                n per steradian; nonnegative
//   rows[nobs,3] or [nobs,2]     int32 (probe,A,B) in real space, (A,B)
//                                for Fourier bands; probe 0..3 is xi+,
//                                xi-, gamma_t, w
//   operators[4,nbin,nell]       real-space bin operators, or
//   operators[nbin,nell]         Fourier band weights
//   pair_area[nbin]              real space: ordered-pair area in sr^2
//   b_spectra                    empty, or [nell,nfield,nfield] BB
//                                signal (real space only)
//   output[nobs*nbin,nobs*nbin]  owned matrix, bin inside observable
// Validation: ranks and shapes, finite values, ell_min >= 0 (>= 2 in real
// space), 0 < area_sr <= 4 pi, nonnegative noise, probe IDs in 0..3,
// field IDs below nfield and positive pair areas. No lazy core table is
// read, so no warm-up is needed; the conversion calls no BLAS routine.
// ---------------------------------------------------------------------------


// ---------------------------------------------------------------------------
// Add catalog windows to an already angularly projected matter trispectrum.
//
// Observable r measures a pair of fields A,B. At radial shell alpha it
// carries the product W_r = W_A W_B. The connected covariance is therefore
//
//   C[(r,i),(s,j)] = sum_alpha W_r(alpha) W_s(alpha)
//                   T[t(r,i),t(s,j),alpha] measure(alpha).
//
// The combined index t(r,i) = p_r*nbin+i places bin inside probe.
// T already contains both angular/band transforms; measure contains
// dchi/(survey_area*f_K^6). A different catalog pair changes W, while
// every pair with the same two probes and angular bins shares T.
//
// The shared connected_matrix_cov C routine owns grouping, parallel work
// and SIMD radial sums. This boundary only checks the arrays and borrows
// their rows. NumPy owns the result; neither interface changes the input.
//
// ARRAYS CROSSING THE BOUNDARY
//   probes[nobs]                    int32 probe of each observable, 0..3
//   pair_window[nobs,nnode]         W_A W_B, in (c/H0)^-2
//   projected[4*nbin,4*nbin,nnode]  T after both angular/band transforms,
//                                   in (c/H0)^9; C reads only entries whose
//                                   combined row index t <= column index
//   measure[nnode]                  dchi/(area*f_K^6), in (c/H0)^-5
//   output[nobs*nbin,nobs*nbin]     dimensionless, bin inside observable;
//                                   each computed entry is mirrored
// Validation: ranks and shapes (projected square with a multiple of four
// rows), probe IDs in 0..3 and finite values. C runs one OpenMP team over
// (probe,bin) blocks with private scratch and reads no core table; the
// conversion calls no BLAS routine.
// ---------------------------------------------------------------------------
static matrix_array_cov connected_matrix_cpp(
    const index_array_cov& probes,       // [observable], probe IDs 0..3
    const matrix_array_cov& pair_window, // [observable,node], W_A W_B
    const matrix_array_cov& projected,   // [4*bin,4*bin,node], transformed T
    const matrix_array_cov& measure      // [node], dchi/(area*f_K^6)
  )
{
  // --- 1. CHECK SHAPES AND VALUES BEFORE ALLOCATION OR PARALLEL WORK ---

  if (probes.ndim() != 1
      || probes.size() < 1
      || measure.ndim() != 1
      || measure.size() < 1
      || pair_window.ndim() != 2
      || pair_window.shape(0) != probes.size()
      || pair_window.shape(1) != measure.size()
      || projected.ndim() != 3
      || projected.shape(0) < 4
      || projected.shape(0)%4 != 0
      || projected.shape(1) != projected.shape(0)
      || projected.shape(2) != measure.size()) {
    critical("{}: need probes[observable], "
      "pair_window[observable,node], projected[4*bin,4*bin,node] and measure[node]", "connected_matrix_cpp");
    exit(1);
  }
  for (py::ssize_t row=0; row<probes.size(); row++) {
    if (probes.data()[row] < XI_PLUS_COV
        || probes.data()[row] > W_THETA_COV) {
      critical("{}: connected probe IDs must lie in 0..3",
        "connected_matrix_cpp");
      exit(1);
    }
  }
  for (const auto* array : {&pair_window, &projected, &measure}) {
    for (py::ssize_t index=0; index<array->size(); index++) {
      if (!std::isfinite(array->data()[index])) {
        critical("{}: connected projection inputs must be finite",
          "connected_matrix_cpp");
        exit(1);
      }
    }
  }

  const int nobs = probes.size();           // measured field-pair count
  const int nnode = measure.size();         // common radial sample count
  const int ntransform = projected.shape(0); // four probes times bin count
  const int nbin = ntransform/4;            // bins within each observable
  const int ndata = nobs*nbin;              // complete covariance dimension

  // Borrow radial rows in their original order. Grouping catalogs and
  // assigning blocks to workers belong to C, shared with the notebook API.
  // Row t*ntransform+u of matter is the radial T row of the combined
  // indices (t,u), which is how C addresses projected.
  std::vector<const double*> windows(nobs);
  std::vector<const double*> matter(ntransform*ntransform);
  matrix_array_cov output({ndata, ndata});
  std::vector<double*> result(ndata);
  for (int row=0; row<nobs; row++) {
    windows[row] = pair_window.data(row, 0);
  }
  for (int row=0; row<ntransform*ntransform; row++) {
    matter[row] = projected.data()+(size_t) row*nnode;
  }
  for (int row=0; row<ndata; row++) {
    result[row] = output.mutable_data(row, 0);
  }
  connected_matrix_cov(nobs, nbin, nnode, probes.data(), windows.data(),
      matter.data(), measure.data(), result.data());
  return output;
}


void bind_production_matrices_cov(py::module_& module)
{
  module.def("covariance_project_connected", &connected_matrix_cpp,
      R"doc(Project a connected matter table through every catalog pair.

probes[observable] is contiguous int32: 0 xi+, 1 xi-, 2 gamma_t, 3 w.
pair_window[observable,node] contains W_A*W_B in (c/H0)^-2.
projected[4*nbin,4*nbin,node] contains the already angularly/band-projected
matter trispectrum in (c/H0)^9, with bin inside probe on both axes.
Only its probe/bin upper triangle is consumed and mirrored in the result.
measure[node] supplies dchi/(area*f_K^6), in (c/H0)^-5. These three arrays
are contiguous float64 and share their radial nodes. Signed inputs are
retained. The common matter model and its approximations belong to the
caller; this operation does not compute halo physics or add SSC/noise.

Returns an owned symmetric [nobservable*nbin,nobservable*nbin] matrix,
with bin inside observable. Every entry retains increasing radial-node
sum order. No input or cosmology/likelihood state is changed.
)doc",
      py::arg("probes").noconvert(), py::arg("pair_window").noconvert(),
      py::arg("projected").noconvert(), py::arg("measure").noconvert());
}
}
