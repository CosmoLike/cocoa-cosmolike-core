#include <cmath>
#include <stdexcept>
#include <cstdlib>
#include <spdlog/spdlog.h>

// Abort on invalid input like the data-vector layer: print through
// the shared logger, then end the process. No C++ exceptions.
using spdlog::critical;
using std::exit;

#include <carma.h>
#include <armadillo>
#include "covariance_wrapper_cov.hpp"
#include "gaussian_cov.h"
#include "cosmolike/basics.h"

namespace py = pybind11;

namespace cosmolike_interface {

// ---------------------------------------------------------------------------
// Assemble Cov(AB,CD) from the Wick pairings AC*BD and AD*BC.
//
// spectra(ell,A,B) includes all internal field crosses, even those absent
// from the observable list. Each observable specifies the fields measured
// together. A bin operator converts its harmonic spectrum into the chosen
// angular statistic or Fourier bandpower. For observables r=AB and s=CD
// in bins i and j, the shared C assembler gaussian_matrix_cov computes
//
//   Cov[(r,i),(s,j)] = sum_ell K_i(ell) G_AB,CD(ell) K_j(ell),
//   G_AB,CD(ell)     = [(C_AC+N_AC)(C_BD+N_BD) + (C_AD+N_AD)(C_BC+N_BC)]
//                      / [(2 ell+1) fsky],   fsky = area_sr/(4 pi).
//
// N_AC equals noise(A) only when A and C are the same catalog: different
// catalogs have independent white noise. K_i is the bin-i row of the
// observable's probe operator; Fourier bands have a single probe row.
// Real-space spectra must use the convention of the spin operators: each
// source leg of a core C_ell carries sqrt((ell-1)(ell+2)/(ell(ell+1))),
// as observed_spectra applies in Python. Fourier bands average the core
// C_ell directly, and white noise never takes this factor.
//
// Real-space noise has an infinite multipole tail: integrate the signal
// and mixed terms, then add the exact pure-noise pair-count expression.
// Fourier bands instead keep all noise terms in their finite harmonic sum.
// With b_spectra, xi+/xi- blocks also add the BB Wick term (signal and
// mixed noise), with sign +1 for equal and -1 for different xi estimators:
// xi+ measures EE+BB and xi- measures EE-BB.
//
// The result is an arma::Mat [nobs*nbin,nobs*nbin], bin varying fastest
// inside each observable; C writes both triangles from one number. The
// estimators are dimensionless, and so is their covariance. All inputs
// are const Armadillo copies made by the binding, so the caller's NumPy
// arrays, in any memory order or slice, are never modified.
//
// Public arrays use Armadillo axes. The short C workspace copies below
// follow cosmo2D_wrapper.cpp: C requires contiguous multipole rows, whereas
// Armadillo stores columns contiguously. No pointer vectors describe user
// arrays. The shared C assembler retains SIMD arithmetic and sum order;
// complete independent observable blocks share an OpenMP team.
// ---------------------------------------------------------------------------


// ---------------------------------------------------------------------------
// Project the connected matter trispectrum through catalog windows.
//
// For an observable r measuring fields A,B, pair_window(r,node)=W_A W_B.
// projected(p*nbin+i,q*nbin+j,node) already contains both angular transforms
// of the matter trispectrum. The remaining integral is
//
//   C[(r,i),(s,j)] = sum_node W_r W_s projected measure.
//
// Group observables by probe because catalog pairs with the same probes
// share this transformed matter function. A task handles one pair of
// angular bins and all its catalog pairs. The C projection retains its
// ordered radial sum and SIMD arithmetic; Armadillo gives the notebook
// explicit observable, angular-bin and radial-node axes.
//
// Units: W_A W_B in (c/H0)^-2, the transformed trispectrum in (c/H0)^9
// and measure = dchi/(area f_K^6) in (c/H0)^-5 per sr, so the result, an
// arma::Mat [nobs*nbin,nobs*nbin] with bin inside observable, is
// dimensionless. C reads only the upper triangle i <= j of the combined
// (probe,bin) index of projected and writes both triangles of the result.
// Inputs are const Armadillo copies; the caller's arrays are untouched.
// ---------------------------------------------------------------------------
arma::Mat<double> covariance_project_connected_cpp(
    const arma::Col<int>& probes,        // (observable), xi+,xi-,gamma_t,w
    const arma::Mat<double>& pair_window,// (observable,node), W_A W_B
    const arma::Cube<double>& projected, // (4*bin,4*bin,node), transformed T
    const arma::Col<double>& measure     // (node), dchi/(area*f_K^6)
  )
{
  if (probes.is_empty()
      || measure.is_empty()
      || pair_window.n_rows != probes.n_elem
      || pair_window.n_cols != measure.n_elem
      || projected.n_rows < 4
      || projected.n_rows%4 != 0
      || projected.n_cols != projected.n_rows
      || projected.n_slices != measure.n_elem
      || !pair_window.is_finite()
      || !projected.is_finite()
      || !measure.is_finite()) {
    critical("{}: inconsistent connected projection axes",
      "covariance_project_connected_cpp");
    exit(1);
  }
  if (arma::any(probes < XI_PLUS_COV)
      || arma::any(probes > W_THETA_COV)) {
    critical("{}: connected probe IDs must lie in 0..3",
      "covariance_project_connected_cpp");
    exit(1);
  }

  const int nobs = probes.n_elem;   // measured catalog pairs
  const int nnode = measure.n_elem; // common radial quadrature
  const int nbin = projected.n_rows/4; // angular bins per statistic
  arma::Mat<double> output(nobs*nbin, nobs*nbin);
  const int ntransform = 4*nbin; // combined probe and angular-bin axis
  double** windows = (double**) malloc2d(nobs, nnode);
  double** matter = (double**) malloc2d(ntransform*ntransform, nnode);
  double** result = (double**) malloc2d(nobs*nbin, nobs*nbin);

  // Copy by physical indices. C expects the radial node to vary fastest;
  // its assembler supplies probe grouping, integration and parallel work.
  for (int row=0; row<nobs; row++) {
    for (int node=0; node<nnode; node++) {
      windows[row][node] = pair_window(row, node);
    }
  }
  for (int first=0; first<ntransform; first++) {
    for (int second=0; second<ntransform; second++) {
      for (int node=0; node<nnode; node++) {
        matter[first*ntransform+second][node] = projected(first, second, node);
      }
    }
  }

  // One call groups the observables by probe, integrates every angular
  // block over the radial nodes and overwrites both triangles of result.
  connected_matrix_cov(nobs, nbin, nnode, probes.memptr(), windows,
      matter, measure.memptr(), result);

  // Copy back by (row, column) and release the C workspaces.
  for (int row=0; row<nobs*nbin; row++) {
    for (int col=0; col<nobs*nbin; col++) {
      output(row, col) = result[row][col];
    }
  }
  free(windows);
  free(matter);
  free(result);
  return output;
}

}
