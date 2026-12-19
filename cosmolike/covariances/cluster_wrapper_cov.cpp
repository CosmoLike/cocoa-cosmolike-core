#include "dimensions_cov.hpp"
#include <climits>
#include <carma.h>
#include "notebook_bindings_cov.hpp"
#include "cluster_interface_cov.hpp"
#include <armadillo>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <spdlog/spdlog.h>
#include "cluster_wrapper_cov.hpp"
#include "cluster_cov.h"
#include "cosmolike/basics.h"
#include "cosmolike/halo_model/halo.h"
#include "cosmolike/structs.h"
#include "cosmolike/cluster_data_vector/structs_cluster.h"
#include "spectra_cov.h"

// Abort on invalid input like the data-vector layer: print through
// the shared logger, then end the process. No C++ exceptions.
using spdlog::critical;
using std::exit;
namespace py = pybind11;

namespace cosmolike_interface {

// ---------------------------------------------------------------------------
// Armadillo notebook wrappers of the cluster covariance components.
//
// The notebook binding below copies each NumPy argument into an owning
// arma::Col, arma::Mat or arma::Cube (Armadillo vector, matrix and
// rank-3 array) with notebook_input_cov. C-order, Fortran-order, sliced
// and read-only arrays are all accepted and never modified.
//
// Each wrapper below checks shapes and physical domains, copies its
// inputs into malloc2d/malloc3d C workspaces with contiguous rows, and
// calls one shared routine of covariances/cluster_cov.c.
//
// Every integral, SIMD loop and OpenMP team stays in C, in the same
// routines that the production interface
// (covariances/cluster_interface_cov.cpp) calls.
//
// The results return to Armadillo by physical indices.
//
// CARMA, a small library that converts Armadillo containers to NumPy
// arrays, exports them as a Python dict of self-contained NumPy arrays
// whose memory stays valid across later calls
// (covariances/gaussian_wrapper_cov.cpp gives the details).
//
// Checks print through the shared logger and end the process (critical
// and exit, the data-vector layer's pattern); the C routines trust the
// sizes these checks establish. L denotes one consistent length unit,
// c/H0 in the survey workflow.
// ---------------------------------------------------------------------------


// ---------------------------------------------------------------------------
// Expose count-shell quantities without assigning a mass-selection model.
//
// NumPy supplies selected abundances and their derivatives with respect
// to delta_b, the background density mode averaged over the survey. C
// converts them to counts per radial distance, using the shell volume.
//
// Shape and value checks precede C; a malformed notebook input stops the
// process (critical + exit) with a message naming it, before any partial
// C computation. Each result stays valid across later calls. No
// likelihood, nuisance parameter or cosmology state is read or changed.
//
// With n_i the selected comoving abundance of count bin i and
// B_i = dn_i/d(delta_b), a shell of thickness dchi holds the volume
// area_sr f_K^2 dchi, so counts_shell_cluster_cov returns
//
//   dN_i/dchi = area_sr f_K^2 n_i,
//   Phi_i(chi) = area_sr f_K^2 B_i,
//
// both in L^-1. Integrating dN_i/dchi gives the mean count. Its
// super-sample covariance with bin j is integral dchi sigma_b^2 Phi_i Phi_j.
// In the Limber approximation sigma_b^2 multiplies a radial Dirac delta,
// so it has units of length (see counts_shell_cluster_cov).
//
// Inputs: distance arma::Col [nnode] (f_K in L); density and derivative
// arma::Mat [ncount,nnode] in L^-3. Returns a dict of arma::Mat
// [ncount,nnode]: shell_density (dN_i/dchi) and shell_response (Phi_i).
// ---------------------------------------------------------------------------
py::dict covariance_counts_shell_cpp(
    const arma::Col<double>& distance, // [nnode], f_K in L
    const arma::Mat<double>& density,  // [ncount,nnode], selected n_i, L^-3
    const arma::Mat<double>& derivative, // matching dn_i/d(delta_b), L^-3
    const double area_sr               // survey solid angle, sr
  )
{
  if (distance.n_elem < 1
      || density.n_rows < 1
      || density.n_cols != distance.n_elem
      || derivative.n_rows != density.n_rows
      || derivative.n_cols != density.n_cols) {
    critical("{}: distance must be nonempty [nnode]; "
      "density and derivative must both have shape "
      "[ncount,nnode], with ncount > 0", "covariance_counts_shell_cpp");
    exit(1);
  }

  // The shell volume area_sr f_K^2 dchi needs a solid angle in (0,4 pi].
  if (!std::isfinite(area_sr)
      || area_sr <= 0.0
      || area_sr > 4.0*M_PI) {
    critical("{}: area_sr must be finite and in (0,4*pi]",
      "covariance_counts_shell_cpp");
    exit(1);
  }

  // A positive distance gives a physical shell volume. Zero abundances
  // are allowed where a bin's selection vanishes; signed responses permit
  // a selection model whose environmental change reduces the abundance.
  for (arma::uword node=0; node<distance.n_elem; node++) {
    if (!std::isfinite(distance(node))
        || distance(node) <= 0.0) {
      critical("{}: distance must be finite and positive",
        "covariance_counts_shell_cpp");
      exit(1);
    }
  }
  for (arma::uword entry=0; entry<density.n_elem; entry++) {
    if (!std::isfinite(density(entry))
        || density(entry) < 0.0
        || !std::isfinite(derivative(entry))) {
      critical("{}: density must be finite and nonnegative; "
        "derivative must be finite and may have either "
        "sign", "covariance_counts_shell_cpp");
      exit(1);
    }
  }

  const arma::uword ncount = density.n_rows;
  const arma::uword nnode = distance.n_elem;
  checked_count_cov(ncount, "count bins");
  checked_count_cov(nnode, "radial nodes");
  arma::Mat<double> shell(ncount, nnode);
  arma::Mat<double> response(ncount, nnode);
  double*** work = (double***) malloc3d(4, ncount, nnode);

  // Abundance and its response share the same catalog and radial axes.
  // C consumes contiguous shell rows; the notebook retains matrix axes.
  // Planes 0 and 1 hold n_i and B_i; planes 2 and 3 receive
  // dN_i/dchi and Phi_i.
  for (arma::uword bin=0; bin<ncount; bin++) {
    for (arma::uword node=0; node<nnode; node++) {
      work[0][bin][node] = density(bin, node);
      work[1][bin][node] = derivative(bin, node);
    }
  }
  counts_shell_cluster_cov(ncount, nnode, area_sr, distance.memptr(),
      work[0], work[1], work[2], work[3]);

  for (arma::uword bin=0; bin<ncount; bin++) {
    for (arma::uword node=0; node<nnode; node++) {
      shell(bin, node) = work[2][bin][node];
      response(bin, node) = work[3][bin][node];
    }
  }
  free(work);

  // mat_to_arr binds the non-const shell by reference and moves it into a
  // heap Mat owned by the new NumPy array; shell is left empty.
  py::dict result;
  result["shell_density"] = carma::mat_to_arr(shell);
  result["shell_response"] = carma::mat_to_arr(response);
  return result;
}


// ---------------------------------------------------------------------------
// Project supplied cluster ingredients without importing a survey model.
//
// All arrays share the same radial nodes. The caller obtains normalized
// cluster windows, selected biases and one-halo profiles from its model.
//
// This wrapper checks shapes before copying the C workspace. Each
// returned spectrum stays valid across later calls. The galaxy/shear
// block comes separately from covariance_limber_spectra_cpp.
//
// With q_c the normalized cluster window (integral q_c dchi = 1), b_c its
// selected bias and F_ell the core harmonic shear spin factor, the C
// routine limber_cluster_cov evaluates the Limber spectra
//
//   C_cc' = sum_node dchi q_c q_c' b_c b_c' P_NL / f_K^2,
//   C_cg  = sum_node dchi q_c b_c W_g P_NL / f_K^2,
//   C_cs  = F_ell sum_node dchi q_c W_s (b_c P_NL + P_cm^1h) / f_K^2.
//
// P_NL is the nonlinear matter power and W_g, W_s the galaxy and source
// lensing windows; W_g already contains the galaxy bias.
//
// Only cluster-source spectra see the selected halo's own mass profile, the
// one-halo cluster-matter power P_cm^1h. No noise, intrinsic alignment,
// magnification or redshift-space distortion enters.
//
// Inputs (one length unit L):
//   ell        arma::Col [nell]
//   distance   arma::Col [nnode], f_K in L
//   dchi       arma::Col [nnode], radial weights in L
//   base       arma::Mat [nbase,nnode], nlens galaxy windows, then lensing
//              windows, in L^-1
//   window     arma::Mat [ncluster,nnode], q_c in L^-1
//   bias       arma::Mat [ncluster,nnode], b_c
//   power      arma::Mat [nell,nnode], P_NL at k=(ell+1/2)/f_K, in L^3
//   profile    arma::Cube [nrichness,nell,nnode], P_cm^1h in L^3
//   richness   arma::Col<int> [ncluster], the profile row of each category
//
// Returns a dict of dimensionless arma::Cube: cluster_base
// [nell,ncluster,nbase] and cluster_cluster [nell,ncluster,ncluster].
// ---------------------------------------------------------------------------
py::dict covariance_cluster_spectra_cpp(
    const arma::Col<double>& ell,       // [nell], multipoles >= 2
    const arma::Col<double>& distance,  // [nnode], f_K in L
    const arma::Col<double>& dchi,      // [nnode], radial weights in L
    const arma::Mat<double>& base,      // [nbase,nnode], W_g then W_s, L^-1
    const arma::Mat<double>& window,    // [ncluster,nnode], q_c, L^-1
    const arma::Mat<double>& bias,      // [ncluster,nnode], selected b_c
    const arma::Mat<double>& power,     // [nell,nnode], P_NL at (ell+1/2)/f_K
    const arma::Cube<double>& profile,   // [nrichness,nell,nnode], P_cm^1h, L^3
    const arma::Col<int>& richness, // [ncluster], profile row of each q_c
    const int nlens                     // leading galaxy fields in base
  )
{
  if (ell.n_elem < 1
      || distance.n_elem < 1
      || dchi.n_elem != distance.n_elem) {
    critical("{}: ell/distance/dchi/richness must be "
      "vectors; base/window/bias/power matrices; profile a 3D "
      "array; ell/distance nonempty", "covariance_cluster_spectra_cpp");
    exit(1);
  }

  // Axis lengths, then the shapes that tie every array to them.
  const arma::uword nell = ell.n_elem;
  const arma::uword nnode = distance.n_elem;
  const arma::uword nbase = base.n_rows;
  const arma::uword ncluster = window.n_rows;
  const arma::uword nrichness = profile.n_rows;
  checked_count_cov(nell, "multipoles");
  checked_count_cov(nnode, "radial nodes");
  checked_count_cov(nbase, "base fields");
  checked_count_cov(ncluster, "cluster fields");
  checked_count_cov(nrichness, "richness bins");

  if (nbase < 1
      || ncluster < 1
      || nrichness < 1
      || nlens < 0
      || static_cast<arma::uword>(nlens) > nbase
      || base.n_cols != nnode
      || window.n_cols != nnode
      || bias.n_rows != ncluster
      || bias.n_cols != nnode
      || power.n_rows != nell
      || power.n_cols != nnode
      || profile.n_cols != nell
      || profile.n_slices != nnode
      || richness.n_elem != ncluster) {
    critical("{}: need base[nbase,nnode], "
      "window/bias[ncluster,nnode], power[nell,nnode], "
      "profile[nrichness,nell,nnode], richness[ncluster], "
      "positive field counts and 0<=nlens<=nbase",
      "covariance_cluster_spectra_cpp");
    exit(1);
  }

  // Reject nonfinite values before any output allocation or C operation.
  // Signed windows and profiles can be supplied; they are never clipped.
  if (!ell.is_finite()
      || !distance.is_finite()
      || !dchi.is_finite()
      || !base.is_finite()
      || !window.is_finite()
      || !bias.is_finite()
      || !power.is_finite()
      || !profile.is_finite()) {
    critical("{}: covariance inputs must be finite",
      "covariance_cluster_spectra_cpp");
    exit(1);
  }

  // limber_cluster_cov requires ell >= 2 (its header in
  // covariances/cluster_cov.c), positive distances for k=(ell+1/2)/f_K and
  // positive radial weights. The bound ell < 1e77 keeps the source spin
  // factor (ell-1) ell (ell+1) (ell+2), of order ell^4, below the largest
  // double (about 1.8e308).
  for (arma::uword index=0; index<nell; index++) {
    if (ell(index) < 2.0 || ell(index) >= 1.e77) {
      critical("{}: cluster spectrum ell must be >= 2",
        "covariance_cluster_spectra_cpp");
      exit(1);
    }
  }
  for (arma::uword node=0; node<nnode; node++) {
    if (distance(node) <= 0.0
        || dchi(node) <= 0.0) {
      critical("{}: distance and dchi must be positive",
        "covariance_cluster_spectra_cpp");
      exit(1);
    }
  }

  // Cluster field c reads profile row richness(c); an index outside
  // [0,nrichness) would read outside the C profile workspace.
  for (arma::uword field=0; field<ncluster; field++) {
    if (richness(field) < 0
        || static_cast<arma::uword>(richness(field)) >= nrichness) {
      critical("{}: richness indices must be in [0,nrichness)",
        "covariance_cluster_spectra_cpp");
      exit(1);
    }
  }

  const int ncross = checked_count_cov(
      std::uint64_t(ncluster)*nbase, "cluster cross pairs");
  const int npair = checked_count_cov(
      std::uint64_t(ncross)
          +std::uint64_t(ncluster)*(std::uint64_t(ncluster)+1)/2,
      "cluster pairs");
  if (npair == INT_MAX) {
    critical("{}: cluster pair count exceeds C loop range",
      "covariance_cluster_spectra_cpp");
    exit(1);
  }
  arma::Cube<double> cross(nell, ncluster, nbase);
  arma::Cube<double> auto_spectra(nell, ncluster, ncluster);
  double** base_c = (double**) malloc2d(nbase, nnode);
  double*** cluster_c = (double***) malloc3d(2, ncluster, nnode);
  double** power_c = (double**) malloc2d(nell, nnode);
  double*** profile_c = (double***) malloc3d(nrichness, nell, nnode);
  double** triangular = (double**) malloc2d(npair, nell);

  // Match C's radial rows by copying physical indices. Each catalog has
  // its own window/bias; a richness category selects its one-halo profile.
  for (arma::uword node=0; node<nnode; node++) {
    for (arma::uword field=0; field<nbase; field++) {
      base_c[field][node] = base(field, node);
    }
    for (arma::uword field=0; field<ncluster; field++) {
      cluster_c[0][field][node] = window(field, node);
      cluster_c[1][field][node] = bias(field, node);
    }
    for (arma::uword index=0; index<nell; index++) {
      power_c[index][node] = power(index, node);
      for (arma::uword bin=0; bin<nrichness; bin++) {
        profile_c[bin][index][node] = profile(bin, index, node);
      }
    }
  }
  limber_cluster_cov(nell, ell.memptr(), nnode, distance.memptr(),
      dchi.memptr(), nbase, nlens, base_c, ncluster, cluster_c[0],
      cluster_c[1], power_c, profile_c, richness.memptr(), triangular);

  // Expose explicit field axes instead of C's triangular pair index.
  // Both auto-spectrum triangles receive exactly the same value.
  // C rows list the ncluster*nbase (cluster,base) pairs, cluster-major,
  // then the cluster upper triangle (0,0),(0,1),...,(1,1),... .
  //
  // Cross rows first, in cluster-major (cluster,base) order.
  arma::uword pair = 0;
  for (arma::uword field=0; field<ncluster; field++) {
    for (arma::uword other=0; other<nbase; other++) {
      for (arma::uword index=0; index<nell; index++) {
        cross(index, field, other) = triangular[pair][index];
      }
      pair++;
    }
  }

  // Then the cluster upper triangle, mirrored into both halves.
  for (arma::uword field=0; field<ncluster; field++) {
    for (arma::uword other=field; other<ncluster; other++) {
      for (arma::uword index=0; index<nell; index++) {
        const double value = triangular[pair][index];
        auto_spectra(index, field, other) = value;
        auto_spectra(index, other, field) = value;
      }
      pair++;
    }
  }

  free(base_c);
  free(cluster_c);
  free(power_c);
  free(profile_c);
  free(triangular);

  py::dict result;
  result["cluster_base"] = carma::cube_to_arr(cross);
  result["cluster_cluster"] = carma::cube_to_arr(auto_spectra);
  return result;
}


// ---------------------------------------------------------------------------
// Non-Limber correction of the joint cluster forecast spectra.
//
// The Limber spectra of the joint forecast (all_pairs_spectra in
// cosmolike_notebook_utils/covariance/forecast_cluster.py) sample the
// matter power at one wavenumber per shell, k = (ell+1/2)/f_K.
//
// Below nonlimber_lmax this misses the exact projection of thin redshift
// bins and, for density fields, the redshift-space (Kaiser) term.
// Following Fang et al. (arXiv:1911.11947), the hybrid spectrum is
//
//   C = C_Limber[P_NL] + C_exact[P_lin] - C_Limber[P_lin],
//
// with both linear terms on the separable field D(a) delta(k,1).
//
// This wrapper returns the last two terms, the correction, for every pair
// of lenses, selected clusters and sources (cluster_nonlimber_cov); the
// caller adds it to its Limber spectra of the same fields.
//
// Source-source rows are zero. With include_rsd every lens and cluster
// transfer gains -integral dchi W f D j_l''(k chi).
//
// The radial snapshot is built here, without IA, from the same a_edges,
// nquad and nwindow as the caller's Limber spectra, so the matched term
// uses their windows and nodes.
//
// Input checks stop the process (critical + exit) before any allocation.
// Returns ell [nell] = 2..nonlimber_lmax and correction
// [nell,nfield,nfield], both valid across later calls.
// ---------------------------------------------------------------------------
py::dict covariance_cluster_nonlimber_cpp(
    const arma::Col<double>& a_edges, // [npanel+1] scale-factor panel edges
    const int nquad,                  // Gauss-Legendre nodes per panel
    const int nwindow,                // uniform-a efficiency samples
    const bool include_rsd,           // Kaiser term on density fields
    const int nonlimber_lmax,         // last corrected integer multipole
    const int nonlimber_nchi,         // log-distance samples, 2^n+1
    const double nonlimber_chi_min    // positive near distance in c/H0
  )
{
  // The checks of covariance_limber_spectra_cpp for the shared inputs.
  if (a_edges.n_elem < 2
      || nwindow < 2) {
    critical("{}: need at least two a_edges and nwindow >= 2",
      "covariance_cluster_nonlimber_cpp");
    exit(1);
  }

  // Each consecutive pair of edges is one Gauss-Legendre panel in scale
  // factor, of positive width between the far boundary and a=1.
  require_scale_edges_cov(a_edges.memptr(), a_edges.n_elem, limits.a_min,
    "covariance_cluster_nonlimber_cpp");

  // radial_inputs_cov places nquad nodes in each panel, and that node
  // count must fit an int; nquad > 0 guards the division. Then only the
  // supported Gauss-Legendre sizes are accepted.
  if (nquad > 0 && a_edges.n_elem-1 > INT_MAX/nquad) {
    critical("{}: radial node count exceeds int range", "radial_inputs_cov");
    exit(1);
  }
  require_quadrature_cov(nquad, "covariance_cluster_nonlimber_cpp");

  // The correction starts at ell = 2, and FFTLog needs a power-of-two
  // number of log-distance intervals, nchi-1 = 2^n >= 64.
  if (nonlimber_lmax < 2
      || nonlimber_lmax > INT_MAX-16
      || nonlimber_nchi < 65
      || nonlimber_nchi-1 > INT_MAX/4
      || 0 != ((nonlimber_nchi-1) & (nonlimber_nchi-2))
      || !std::isfinite(nonlimber_chi_min)
      || nonlimber_chi_min <= 0.0) {
    critical("{}: non-Limber requires lmax >= 2, nchi=2^n+1 >= 65, "
      "chi_min > 0", "covariance_cluster_nonlimber_cpp");
    exit(1);
  }

  // The windows read the distance, growth and linear power tables, and
  // every field family needs at least one bin.
  if (nullptr == cosmology.chi
      || nullptr == cosmology.G
      || nullptr == cosmology.lnPL
      || redshift.clustering_nbin < 1
      || redshift.shear_nbin < 1
      || cluster.zdist_nbin < 1
      || cluster.richness_nbin < 1) {
    critical("{}: initialize lens/source/cluster samples and "
      "set_cosmology first", "covariance_cluster_nonlimber_cpp");
    exit(1);
  }

  // The separable field D(a) delta(k,1) excludes massive neutrinos, and
  // insert_clusters (covariances/cluster_cov.c) gives the cluster fields a
  // density window only, with no magnification term.
  if (0.0 != cosmology.Omega_nu
      || 0.0 != cluster.magnification) {
    critical("{}: non-Limber requires massless neutrinos and zero "
      "cluster magnification", "covariance_cluster_nonlimber_cpp");
    exit(1);
  }

  // unique_ptr owns the temporary snapshot. Its deleter, of type
  // decltype(&free_radial_cov), points at that C function, which
  // releases the snapshot when this function returns or throws.
  std::unique_ptr<radial_cov, decltype(&free_radial_cov)> radial(
      radial_inputs_cov(a_edges.n_elem-1, a_edges.memptr(), nquad,
                        nwindow, 0), &free_radial_cov);

  // Joint fields: lenses, clusters (redshift bin major), sources. The
  // counts are formed in 64 bits and must fit an int (checked_count_cov).
  const int ncount = checked_count_cov(
    std::uint64_t(cluster.zdist_nbin)*cluster.richness_nbin, "ncount");
  const int nfield = checked_count_cov(
    std::uint64_t(radial->nlens)+ncount+radial->nsource, "nfield");
  const int npair = checked_count_cov(
      std::uint64_t(nfield)*(std::uint64_t(nfield)+1)/2, "npair");
  const int nell = nonlimber_lmax-1;
  arma::Col<double> ell(nell);
  arma::Cube<double> correction(nell, nfield, nfield);
  double** triangular = (double**) malloc2d(npair, nell);
  cluster_nonlimber_cov(radial.get(), a_edges(0), nwindow,
      include_rsd ? 1 : 0, nonlimber_lmax, nonlimber_nchi,
      nonlimber_chi_min, triangular);

  // Expand the i-major triangle; both mirror entries get the same value.
  for (int index=0; index<nell; index++) {
    ell(index) = index+2.0;
  }
  int pair = 0;
  for (int first=0; first<nfield; first++) {
    for (int second=first; second<nfield; second++) {
      for (int index=0; index<nell; index++) {
        correction(index, first, second) = triangular[pair][index];
        correction(index, second, first) = triangular[pair][index];
      }
      pair++;
    }
  }
  free(triangular);

  py::dict result;

  // CARMA returns a column as [n,1]; reshape(-1) gives the 1D vector.
  py::object ell_arr = carma::col_to_arr(ell);
  result["ell"] = ell_arr.attr("reshape")(-1);
  result["correction"] = carma::cube_to_arr(correction);
  return result;
}


// ---------------------------------------------------------------------------
// Keep the selection and mass rule explicit at the notebook boundary.
//
// weight already contains the selected abundance and mass quadrature.
// Profiles are shared by every selection at a given state, so C can reuse
// them for single and pair moments without choosing a mass function or
// reading cluster globals.
//
// Outputs expose state and selection separately; only the temporary C row
// map combines them into a flat population index.
//
// Write dn S_i for weight (dlnM dn/dlnM times the membership probability
// S_i, which enters once) and p(k) = (M/rho) u(k|M) for profile. The C
// routine moments_cluster_cov sums over the mass nodes
//
//   density = sum dn S_i,           biased_density = sum dn S_i b,
//   J01(K)  = sum dn S_i p(K),      J11(K) = sum dn S_i b p(K),
//   J02(K,Q) = sum dn S_i p(K) p(Q),
//   J03_KKQ = sum dn S_i p(K)^2 p(Q), J03_KQQ = sum dn S_i p(K) p(Q)^2.
//
// Inputs: weight arma::Cube [state,selection,mass] in L^-3, bias
// arma::Mat [state,mass], profile arma::Cube [state,k,mass] in L^3.
//
// Returns a dict: density and biased_density arma::Mat [state,selection]
// in L^-3; J01 and J11 arma::Cube [state,selection,k], dimensionless;
// J02, J03_KKQ and J03_KQQ arma::Cube [state,selection,kpair] in L^3,
// L^6 and L^6, kpair running over the k pairs (0,0),(0,1),...,(1,1),... .
// ---------------------------------------------------------------------------
py::dict covariance_cluster_moments_cpp(
    const arma::Cube<double>& weight,  // [state,selection,mass], dn S_i, L^-3
    const arma::Mat<double>& bias,    // [state,mass], linear halo bias
    const arma::Cube<double>& profile  // [state,k,mass], (M/rho)u(k|M), L^3
  )
{
  const arma::uword na = weight.n_rows; // independent radial states
  const arma::uword nselection = weight.n_cols; // observed categories
  const arma::uword nmass = weight.n_slices; // mass quadrature nodes
  const arma::uword nk = profile.n_cols; // profiles per radial state
  checked_count_cov(na, "states");
  checked_count_cov(nselection, "selections");
  checked_count_cov(nmass, "mass nodes");
  checked_count_cov(nk, "profile modes");

  if (na < 1
      || nselection < 1
      || nmass < 1
      || nk < 1
      || bias.n_rows != na
      || bias.n_cols != nmass
      || profile.n_rows != na
      || profile.n_slices != nmass) {
    critical("{}: all counts must be positive; weight, "
      "bias and profile must share their state and mass "
      "dimensions", "covariance_cluster_moments_cpp");
    exit(1);
  }

  // Every value enters the mass sums.
  if (!weight.is_finite()
      || !bias.is_finite()
      || !profile.is_finite()) {
    critical("{}: covariance inputs must be finite",
      "covariance_cluster_moments_cpp");
    exit(1);
  }

  // weight is a selected abundance times a quadrature weight: never negative.
  for (arma::uword entry=0; entry<weight.n_elem; entry++) {
    if (weight(entry) < 0.0) {
      critical("{}: selected mass weights must be nonnegative",
        "covariance_cluster_moments_cpp");
      exit(1);
    }
  }

  // The C routine indexes the k pairs with an int. nk = 65535 is the
  // largest count whose pair count nk*(nk+1)/2 still fits INT_MAX.
  const auto nrow = checked_count_cov(
      std::uint64_t(na)*nselection, "moment rows");
  if (nk > 65535) {
    critical("{}: packed mode count exceeds int range", "covariance");
    exit(1);
  }
  const int npair = checked_count_cov(
      std::uint64_t(nk)*(nk+1)/2, "mode pairs");
  arma::Mat<double> density(na, nselection);
  arma::Mat<double> biased_density(na, nselection);
  arma::Cube<double> j01(na, nselection, nk);
  arma::Cube<double> j11(na, nselection, nk);
  arma::Cube<double> j02(na, nselection, npair);
  arma::Cube<double> j03_kkq(na, nselection, npair);
  arma::Cube<double> j03_kqq(na, nselection, npair);
  double*** weight_c = (double***) malloc3d(na, nselection, nmass);
  double** bias_c = (double**) malloc2d(na, nmass);
  double*** profile_c = (double***) malloc3d(na, nk, nmass);
  double** density_c = (double**) malloc2d(2, nrow);
  double*** single_c = (double***) malloc3d(2, nrow, nk);
  double*** pair_c = (double***) malloc3d(3, nrow, npair);

  // Preserve state, selection and mass as distinct physical coordinates.
  // The membership probability is already in weight and enters once.
  for (arma::uword state=0; state<na; state++) {
    for (arma::uword mass=0; mass<nmass; mass++) {
      bias_c[state][mass] = bias(state, mass);
      for (arma::uword bin=0; bin<nselection; bin++) {
        weight_c[state][bin][mass] = weight(state, bin, mass);
      }
      for (arma::uword mode=0; mode<nk; mode++) {
        profile_c[state][mode][mass] = profile(state, mode, mass);
      }
    }
  }
  moments_cluster_cov(na, nselection, nk, nmass, weight_c, bias_c,
      profile_c, density_c, single_c, pair_c);

  // C combines state and selection into a population row. Unpack that
  // index, and name the physical moments instead of adding a fourth axis.
  // The two J03 quantities repeat K or Q respectively in their profiles.
  for (arma::uword state=0; state<na; state++) {
    for (arma::uword bin=0; bin<nselection; bin++) {
      const arma::uword row = state*nselection+bin;
      density(state, bin) = density_c[0][row];
      biased_density(state, bin) = density_c[1][row];
      for (arma::uword mode=0; mode<nk; mode++) {
        j01(state, bin, mode) = single_c[0][row][mode];
        j11(state, bin, mode) = single_c[1][row][mode];
      }
      for (arma::uword pair=0; pair<npair; pair++) {
        j02(state, bin, pair) = pair_c[0][row][pair];
        j03_kkq(state, bin, pair) = pair_c[1][row][pair];
        j03_kqq(state, bin, pair) = pair_c[2][row][pair];
      }
    }
  }

  free(weight_c);
  free(bias_c);
  free(profile_c);
  free(density_c);
  free(single_c);
  free(pair_c);

  py::dict result;
  result["density"] = carma::mat_to_arr(density);
  result["biased_density"] = carma::mat_to_arr(biased_density);
  result["J01"] = carma::cube_to_arr(j01);
  result["J11"] = carma::cube_to_arr(j11);
  result["J02"] = carma::cube_to_arr(j02);
  result["J03_KKQ"] = carma::cube_to_arr(j03_kkq);
  result["J03_KQQ"] = carma::cube_to_arr(j03_kqq);
  return result;
}


// ---------------------------------------------------------------------------
// Read physical halo inputs on a caller-owned covariance mass rule.
//
// This is separate from the supplied-weight moment integrator: notebooks
// can inspect the abundance/profile samples or pass an independent model
// to that integrator. All state and shape guards precede lazy core reads,
// allocation and parallel work. The outputs stay valid across later calls.
//
// For every state a, richness bin and mass node the C routine
// halo_samples_cluster_cov evaluates the selected abundance measure
//
//   weight = dlnM (rho_cb/M) f(nu,a) nu (dlnnu/dlnM) S_lambda(M,z),
//   nu     = 1.686/sigma_cb(M,a),
//
// with the initialized multiplicity f of HMF_TINKER_2010, the halo mass
// function of Tinker et al. (2010), arXiv:1001.3162, and the lognormal
// richness selection S_lambda.
//
// The other outputs are the linear halo bias b_h(M,a) and the profile
// (M/rho_m) u_NFW(k|M), with u_NFW the normalized Fourier profile of a
// Navarro-Frenk-White (NFW) halo. Massless neutrinos give rho_cb = rho_m.
//
// Inputs: a arma::Col [state]; k arma::Mat [state,k] in (c/H0)^-1; lnm
// and dlnm arma::Col [mass], ln(M/[Msun/h]) and positive dlnM weights.
//
// Returns a dict: weight arma::Cube [state,richness,mass] in (c/H0)^-3,
// bias arma::Mat [state,mass] and profile arma::Cube [state,k,mass] in
// (c/H0)^3, ready for covariance_cluster_moments_cpp.
// ---------------------------------------------------------------------------
py::dict covariance_cluster_halo_samples_cpp(
    const arma::Col<double>& a,       // scale factors [state]
    const arma::Mat<double>& k,       // wavenumbers [state,k], (c/H0)^-1
    const arma::Col<double>& lnm,     // ln(M/[Msun/h]) [mass]
    const arma::Col<double>& dlnm     // positive quadrature measures [mass]
  )
{
  if (a.n_elem < 1
      || k.n_rows != a.n_elem
      || k.n_cols < 1
      || lnm.n_elem < 1
      || dlnm.n_elem != lnm.n_elem) {
    critical("{}: need nonempty a[state], k[state,k], lnm[mass], dlnm[mass]",
      "covariance_cluster_halo_samples_cpp");
    exit(1);
  }

  // The C routine supports only this initialized model: massless
  // neutrinos, the HMF_TINKER_2010 abundance, NFW profiles and a lognormal
  // mass-richness relation with positive scatter and no extra selection.
  // Omega_m and the richness parameters must be finite, and
  // set_cosmology must have filled the linear power and growth tables.
  if (0.0 != cosmology.Omega_nu
      || !std::isfinite(cosmology.Omega_m)
      || cosmology.Omega_m <= 0.0
      || like.halo_model[0] != HMF_TINKER_2010
      || like.halo_model[3] != HALO_PROFILE_NFW
      || cluster.richness_nbin < 1
      || cluster.mor_model != CLUSTER_MOR_LOGNORMAL
      || cluster.selection_model != CLUSTER_SELECTION_NONE
      || !std::isfinite(cluster.mor[2])
      || !std::isfinite(cluster.mor_pivot_mass)
      || !std::isfinite(cluster.mor_pivot_1pz)
      || cluster.mor[2] <= 0.0
      || cluster.mor_pivot_mass <= 0.0
      || cluster.mor_pivot_1pz <= 0.0
      || nullptr == cosmology.lnPL
      || nullptr == cosmology.G) {
    critical("{}: initialize massless cosmology, NFW "
      "halos, richness bins and a lognormal MOR with positive "
      "scatter and selection_model=0", "covariance_cluster_halo_samples_cpp");
    exit(1);
  }

  // hmf_alpha_mode sets the amplitude convention of the mass function.
  if (cluster.hmf_alpha_mode != CLUSTER_HMF_ALPHA_FIXED
      && cluster.hmf_alpha_mode != CLUSTER_HMF_ALPHA_NORMALIZED) {
    critical("{}: cluster hmf_alpha_mode must be 0 or 1",
      "covariance_cluster_halo_samples_cpp");
    exit(1);
  }

  // NaN passes every range comparison below, so test finiteness first.
  if (!a.is_finite()
      || !k.is_finite()
      || !lnm.is_finite()
      || !dlnm.is_finite()) {
    critical("{}: covariance inputs must be finite",
      "covariance_cluster_halo_samples_cpp");
    exit(1);
  }

  // Sample points inside the core tables: a in [a_min,1), k >= 0, and
  // mass nodes inside the halo_model/halo.c mass range with dlnm > 0.
  for (arma::uword state=0; state<a.n_elem; state++) {
    if (a(state) < limits.a_min
        || a(state) >= 1.0) {
      critical("{}: a must lie in [limits.a_min,1)",
        "covariance_cluster_halo_samples_cpp");
      exit(1);
    }
  }

  for (arma::uword entry=0; entry<k.n_elem; entry++) {
    if (k(entry) < 0.0) {
      critical("{}: k must be nonnegative in core units",
        "covariance_cluster_halo_samples_cpp");
      exit(1);
    }
  }

  for (arma::uword node=0; node<lnm.n_elem; node++) {
    if (lnm(node) < std::log(limits.halo_m[RANGE_MIN])
        || lnm(node) > std::log(limits.halo_m[RANGE_MAX])
        || dlnm(node) <= 0.0) {
      critical("{}: lnm must lie in the core sigma mass "
        "range; dlnm must be > 0", "covariance_cluster_halo_samples_cpp");
      exit(1);
    }
  }

  const arma::uword na = a.n_elem; // independent scale-factor states
  const arma::uword nk = k.n_cols; // wavenumbers per state
  const arma::uword nmass = lnm.n_elem; // mass quadrature nodes
  const arma::uword nrichness = cluster.richness_nbin; // selection bins
  checked_count_cov(na, "states");
  checked_count_cov(nk, "profile modes");
  checked_count_cov(nmass, "mass nodes");
  checked_count_cov(nrichness, "richness bins");
  checked_count_cov(std::uint64_t(na)+2, "work rows");
  arma::Cube<double> weight(na, nrichness, nmass);
  arma::Mat<double> bias(na, nmass);
  arma::Cube<double> profile(na, nk, nmass);
  double** k_c = (double**) malloc2d(na, nk);
  double*** weight_c = (double***) malloc3d(na, nrichness, nmass);
  double** bias_c = (double**) malloc2d(na, nmass);
  double*** profile_c = (double***) malloc3d(na, nk, nmass);

  // C samples all requested states in one batch. Its contiguous mass
  // rows are copied into Armadillo without changing any physical axes.
  for (arma::uword state=0; state<na; state++) {
    for (arma::uword mode=0; mode<nk; mode++) {
      k_c[state][mode] = k(state, mode);
    }
  }
  halo_samples_cluster_cov(na, a.memptr(), nk, k_c, nmass,
      lnm.memptr(), dlnm.memptr(), weight_c, bias_c, profile_c);

  for (arma::uword state=0; state<na; state++) {
    for (arma::uword mass=0; mass<nmass; mass++) {
      bias(state, mass) = bias_c[state][mass];
      for (arma::uword bin=0; bin<nrichness; bin++) {
        weight(state, bin, mass) = weight_c[state][bin][mass];
      }
      for (arma::uword mode=0; mode<nk; mode++) {
        profile(state, mode, mass) = profile_c[state][mode][mass];
      }
    }
  }

  free(k_c);
  free(weight_c);
  free(bias_c);
  free(profile_c);

  py::dict result;
  result["weight"] = carma::cube_to_arr(weight);
  result["bias"] = carma::mat_to_arr(bias);
  result["profile"] = carma::cube_to_arr(profile);
  return result;
}

// --- Notebook registration ------------------------------------------------
// Copy NumPy values into Armadillo before calling the typed wrappers.
// CARMA hands each returned allocation to its NumPy array, which keeps it
// valid across later calls.
//
// The arguments carry no noconvert(): notebook_input_cov copies any NumPy
// layout.
void bind_covariance_cluster_notebook(py::module_& module)
{
  // Halo-model ingredients: sample the halo model on covariance nodes,
  // then integrate the selected mass moments.
  //
  // Docstrings are raw string literals, R"doc( ... )doc": the text between
  // the delimiters is kept verbatim, line breaks and quotes included.
  module.def("covariance_cluster_halo_samples",
      [](
          const py::object& a,
          const py::object& k,
          const py::object& lnm,
          const py::object& dlnm) {
        const arma::Col<double> a_input =
            notebook_input_cov<arma::Col<double>>(a, 1);
        const arma::Mat<double> k_input =
            notebook_input_cov<arma::Mat<double>>(k, 2);
        const arma::Col<double> lnm_input =
            notebook_input_cov<arma::Col<double>>(lnm, 1);
        const arma::Col<double> dlnm_input =
            notebook_input_cov<arma::Col<double>>(dlnm, 1);

        return covariance_cluster_halo_samples_cpp(
            a_input,
            k_input, lnm_input, dlnm_input);
      },
      R"doc(Sample the initialized halo/richness model on covariance nodes.

Arguments (float64):
    a: [state], limits.a_min <= a < 1.
    k: [state,k], nonnegative wavenumbers in inverse c/H0.
    lnm: [mass], ln(M/[Msun/h]) inside the core sigma mass range.
    dlnm: [mass], positive quadrature weights for dlnM.
Returns:
    A dict of new, self-contained NumPy arrays whose memory stays valid
    across later calls:
    weight[state,richness,mass], selected dn in (c/H0)^-3;
    bias[state,mass], dimensionless linear halo bias;
    profile[state,k,mass], (M/rho_m)*u_NFW in (c/H0)^3.
    Pass these arrays to covariance_cluster_moments for mass integration.
Scope:
    Requires initialized massless cosmology, NFW (Navarro-Frenk-White)
    halo profiles, lognormal richness selection and selection_model=0. The
    HMF (halo mass function) amplitude follows the initialized cluster
    hmf_alpha_mode. No redshift-bin selection, low-mass completion,
    catalog normalization or environmental response is added.
    Core reader tables are warmed serially; model settings are not changed.
)doc",
      py::arg("a"), py::arg("k"),
      py::arg("lnm"), py::arg("dlnm"));

  module.def("covariance_cluster_moments", [](
          const py::object& weight,
          const py::object& bias,
          const py::object& profile) {
        const arma::Cube<double> weight_input =
            notebook_input_cov<arma::Cube<double>>(weight, 3);
        const arma::Mat<double> bias_input =
            notebook_input_cov<arma::Mat<double>>(bias, 2);
        const arma::Cube<double> profile_input =
            notebook_input_cov<arma::Cube<double>>(profile, 3);

        return covariance_cluster_moments_cpp(
            weight_input,
            bias_input, profile_input);
      },
      R"doc(Integrate selected halo moments with supplied mass quadrature.

Arguments (float64; one consistent length unit L):
    weight: [state,selection,mass], dlnM*(dn/dlnM)*S_i, in L^-3.
        S_i is the membership probability, included once, even for a
        same-halo correlation with multiple cluster legs. Weight >= 0.
    bias: [state,mass], finite linear halo bias, dimensionless.
    profile: [state,k,mass], finite (M/rho)*u(k|M), in L^3.
Returns:
    A dict of new, self-contained NumPy arrays whose memory stays valid
    across later calls:
    density[state,selection]: n_i; biased_density[state,selection]:
        integral dn S_i b. Both have units L^-3.
    J01[state,selection,k] and J11[state,selection,k], dimensionless.
    J02[state,selection,kpair], J03_KKQ[state,selection,kpair] and
        J03_KQQ[state,selection,kpair], with units L^3,L^6,L^6. Pair
        order is the k-grid's upper triangle: (0,0),(0,1),...,(1,1),... .
    J_beta_mu = integral dn S_i b_beta product(profile), b_0=1, b_1=b.
Scope:
    These are unnormalized ingredients, not a covariance. No mass function,
    low-mass completion, survey mask, shot noise or catalog normalization is
    chosen. The fixed-selection interpretation requires S_i not to respond
    to the background overdensity; an environmental derivative is separate.
    Distinct exclusive observed categories share no same-halo term, even
    when their true-mass distributions overlap. Their different-halo and
    super-sample correlations must still be computed.
)doc",
      py::arg("weight"), py::arg("bias"),
      py::arg("profile"));

  // Angular spectra: Limber cluster spectra, then their non-Limber correction.
  module.def("covariance_cluster_spectra", [](
          const py::object& ell,
          const py::object& distance,
          const py::object& dchi,
          const py::object& base,
          const py::object& window,
          const py::object& bias,
          const py::object& power,
          const py::object& profile,
          const py::object& richness,
          const int nlens) {

        // Private Armadillo copies of every array (notebook_input_cov).
        const arma::Col<double> ell_input =
            notebook_input_cov<arma::Col<double>>(ell, 1);
        const arma::Col<double> distance_input =
            notebook_input_cov<arma::Col<double>>(distance, 1);
        const arma::Col<double> dchi_input =
            notebook_input_cov<arma::Col<double>>(dchi, 1);
        const arma::Mat<double> base_input =
            notebook_input_cov<arma::Mat<double>>(base, 2);
        const arma::Mat<double> window_input =
            notebook_input_cov<arma::Mat<double>>(window, 2);
        const arma::Mat<double> bias_input =
            notebook_input_cov<arma::Mat<double>>(bias, 2);
        const arma::Mat<double> power_input =
            notebook_input_cov<arma::Mat<double>>(power, 2);
        const arma::Cube<double> profile_input =
            notebook_input_cov<arma::Cube<double>>(profile, 3);
        const arma::Col<int> richness_input =
            notebook_input_cov<arma::Col<int>>(richness, 1);

        return covariance_cluster_spectra_cpp(
            ell_input,
            distance_input, dchi_input, base_input, window_input, bias_input,
            power_input, profile_input, richness_input, nlens);
      },
      R"doc(Project every cluster-galaxy, cluster-source and cluster pair.

Arguments (float64, except richness as int32):
    ell: [nell], multipoles >= 2.
    distance, dchi: [nnode], positive transverse distances/radial weights.
    base: [nbase,nnode], biased galaxy windows followed by lensing windows.
    window, bias: [ncluster,nnode], normalized q_c and selected bias b_c.
    power: [nell,nnode], nonlinear matter P at k=(ell+1/2)/f_K.
    profile: [nrichness,nell,nnode], selected P_cm^1h on the same grid.
    richness: [ncluster], index of each category's selected profile.
    nlens: number of leading galaxy fields in base, from 0 to nbase.
Units:
    One length unit L for distance/dchi; windows L^-1; power/profile L^3.
    Bias and the returned angular spectra are dimensionless.
Returns:
    New, self-contained NumPy arrays cluster_base[nell,ncluster,nbase] and
    cluster_cluster[nell,ncluster,ncluster], the latter exactly symmetric;
    their memory stays valid across later calls.
Model:
    Cluster-cluster (cc) and cluster-galaxy (cg) spectra use biased
    nonlinear matter power. Only cluster lensing adds the selected halo's
    own mass profile. Source spectra include the core harmonic spin factor.
    No noise, intrinsic alignment (IA), magnification, redshift-space
    distortion (RSD), non-Limber correction or estimator transform is
    included. No global state changes.
    Validate field positivity with catalog noise before Gaussian assembly.
)doc",
      // Argument names, as in the production binding.
      py::arg("ell"), py::arg("distance"),
      py::arg("dchi"), py::arg("base"),
      py::arg("window"), py::arg("bias"),
      py::arg("power"), py::arg("profile"),
      py::arg("richness"), py::arg("nlens"));

  module.def("covariance_cluster_nonlimber", [](
          const py::object& a_edges,
          const int nquad,
          const int nwindow,
          const bool include_rsd,
          const int nonlimber_lmax,
          const int nonlimber_nchi,
          const double nonlimber_chi_min) {
        const arma::Col<double> edges_input =
            notebook_input_cov<arma::Col<double>>(a_edges, 1);
        return covariance_cluster_nonlimber_cpp(
            edges_input, nquad, nwindow, include_rsd, nonlimber_lmax,
            nonlimber_nchi, nonlimber_chi_min);
      },
      CLUSTER_NONLIMBER_DOC,
      py::arg("a_edges"), py::arg("nquad"), py::arg("nwindow"),
      py::arg("include_rsd"), py::arg("nonlimber_lmax"),
      py::arg("nonlimber_nchi") = 4097,
      py::arg("nonlimber_chi_min") = 1.0e-6);

  // Number-count ingredients of the super-sample covariance (SSC).
  module.def("covariance_counts_shell", [](
          const py::object& distance,
          const py::object& density,
          const py::object& derivative,
          const double area_sr) {
        const arma::Col<double> distance_input =
            notebook_input_cov<arma::Col<double>>(distance, 1);
        const arma::Mat<double> density_input =
            notebook_input_cov<arma::Mat<double>>(density, 2);
        const arma::Mat<double> derivative_input =
            notebook_input_cov<arma::Mat<double>>(derivative, 2);

        return covariance_counts_shell_cpp(
            distance_input,
            density_input, derivative_input, area_sr);
      },
      R"doc(Convert selected abundances into count densities and responses.

Arguments (float64 arrays):
    distance: float64 [nnode], positive f_K in one chosen length unit L.
    density: float64 [ncount,nnode], selected abundance in L^-3,
        including richness probability, completeness and redshift selection.
    derivative: same shape, d(density)/d(delta_b), in L^-3, with delta_b
        the background density mode averaged over the survey. For a fixed
        selection this is the selected, bias-weighted halo abundance.
    area_sr: angular area, in steradians, inside (0,4*pi].
Returns:
    Dict with shell_density and shell_response, both [ncount,nnode] in
    L^-1, as new, self-contained NumPy arrays whose memory stays valid
    across later calls. Neither contains radial quadrature weights.
    Integrating shell_density over dchi gives the expected counts. Use
    shell_response with the same background kernel and two-point
    responses to assemble the count-count and count-two-point
    super-sample covariance (SSC).
Scope:
    No mass-selection model, Poisson noise, non-SSC cross term or radial
    integration is added. No global interface state is changed.
)doc",
      py::arg("distance"),
      py::arg("density"),
      py::arg("derivative"),
      py::arg("area_sr"));
}

} // namespace cosmolike_interface
