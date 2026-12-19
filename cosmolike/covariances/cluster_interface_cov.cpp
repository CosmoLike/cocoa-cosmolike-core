#include "dimensions_cov.hpp"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <memory>
#include <pybind11/numpy.h>
#include <spdlog/spdlog.h>
#include <vector>
#include "cluster_interface_cov.hpp"
#include "cluster_wrapper_cov.hpp"
#include "cluster_cov.h"
#include "cosmolike/halo_model/halo.h"
#include "cosmolike/cluster_data_vector/halo_cluster.h"
#include "cosmolike/cluster_data_vector/redshift_spline_cluster.h"
#include "cosmolike/structs.h"
#include "cosmolike/cluster_data_vector/structs_cluster.h"
#include "spectra_cov.h"
#include "spectra_interface_cov.hpp"
#include "gaussian_interface_cov.hpp"

// Abort on invalid input like the data-vector layer: print through
// the shared logger, then end the process. No C++ exceptions.
using spdlog::critical;
using std::exit;
namespace py = pybind11;
namespace cosmolike_interface {

// Register cluster functions only in builds with cluster support.
// The galaxy and shear registration has already created module.covariance.
void bind_covariance_cluster(py::module_& module)
{
  bind_production_cluster_cov(module);
  bind_covariance_cluster_notebook(module);
}


// ---------------------------------------------------------------------------
// Production bindings for the cluster parts of the joint covariance.
//
// original_array_cov<T> checks the caller's float64 arrays (int32
// richness indices) for dtype and C order before borrowing them;
// storage_cov rejects masked or unaligned arrays. noconvert() prevents
// implicit conversion at the binding.
//
// C reads the caller's memory without copying or modifying it. Every
// output is a NumPy array allocated here and owned by Python.
//
// Threads and lazy tables. The ordinary conversions call no BLAS
// routine; their C kernels own their OpenMP loops. The all-pairs path
// fills independent radial nodes in parallel after serial warm-up.
//
// halo_samples_cluster_cov warms the core readers it needs on the calling
// thread before its OpenMP loops. The catalog readers at the end of this
// file use serial loops; ncl_richness, bcl_richness and pcm_1h_richness
// call cluster_warmup() first.
//
// Each entry first runs storage_cov (covariances/gaussian_interface_cov.cpp)
// on its borrowed arrays: memory aligned for the element type, and no
// masked array.
// Entries that read the cosmology tables check that set_cosmology filled
// them before any lazy cluster table is built.
// ---------------------------------------------------------------------------
using cluster_cov_array = py::array_t<double, py::array::c_style>;

// ---------------------------------------------------------------------------
// Expose count-shell quantities without assigning a mass-selection model.
//
// NumPy supplies selected abundances and their derivatives with respect
// to delta_b, the background density mode averaged over the survey. C
// converts them to counts per radial distance, using the shell volume.
//
// Shape and value checks precede C; a malformed input stops the process
// (critical + exit) with a message naming it, before any partial C
// computation.
//
// Returned arrays own their data and remain valid after subsequent calls.
// No likelihood, nuisance parameter or cosmology state is read or changed.
//
// A shell of thickness dchi at transverse comoving distance f_K subtends
// the volume area_sr f_K^2 dchi, so
//
//   shell_density  dN_i/dchi = area_sr f_K^2 n_i,
//   shell_response Phi_i(chi) = area_sr f_K^2 dn_i/d(delta_b).
//
// Arrays: distance[nnode] f_K in one length unit L; density and
// derivative [ncount,nnode] in L^-3; outputs [ncount,nnode] in L^-1,
// without a dchi weight.
//
// Validation: shapes, 0 < area_sr <= 4 pi, finite positive distances,
// finite nonnegative densities, finite derivatives of either sign.
// counts_shell_cluster_cov collapses (bin, node pair) over the OpenMP
// team.
// ---------------------------------------------------------------------------
static py::dict covariance_counts_shell(
    const py::object& raw_distance, // [nnode], transverse distances
    const py::object& raw_density,  // [ncount,nnode], selected n_i
    const py::object& raw_derivative, // matching dn_i/d(delta_b)
    const double area_sr               // survey solid angle
  )
{
  const auto distance = original_array_cov<double>(raw_distance);
  const auto density = original_array_cov<double>(raw_density);
  const auto derivative = original_array_cov<double>(raw_derivative);
  storage_cov(distance, "distance");
  storage_cov(density, "density");
  storage_cov(derivative, "derivative");


  if (1 != distance.ndim()
      || distance.size() < 1
      || 2 != density.ndim()
      || 2 != derivative.ndim()
      || density.shape(0) < 1
      || density.shape(1) != distance.size()
      || derivative.shape(0) != density.shape(0)
      || derivative.shape(1) != density.shape(1)) {
    critical("{}: distance must be nonempty [nnode]; "
      "density and derivative must both have shape "
      "[ncount,nnode], with ncount > 0", "covariance_counts_shell");
    exit(1);
  }

  // The shell volume area_sr f_K^2 dchi needs a solid angle in (0,4 pi].
  if (!std::isfinite(area_sr)
      || area_sr <= 0.0
      || area_sr > 4.0*M_PI) {
    critical("{}: area_sr must be finite and in (0,4*pi]",
      "covariance_counts_shell");
    exit(1);
  }

  // A positive distance gives a physical shell volume. Zero abundances
  // are allowed where a bin's selection vanishes; signed responses permit
  // a selection model whose environmental change reduces the abundance.
  for (py::ssize_t node=0; node<distance.size(); node++) {
    if (!std::isfinite(distance.data()[node])
        || distance.data()[node] <= 0.0) {
      critical("{}: distance must be finite and positive",
        "covariance_counts_shell");
      exit(1);
    }
  }
  for (py::ssize_t entry=0; entry<density.size(); entry++) {
    if (!std::isfinite(density.data()[entry])
        || density.data()[entry] < 0.0
        || !std::isfinite(derivative.data()[entry])) {
      critical("{}: density must be finite and nonnegative; "
        "derivative must be finite and may have either "
        "sign", "covariance_counts_shell");
      exit(1);
    }
  }

  // The pointer vectors describe NumPy's rows without copying values.
  // Separate output arrays ensure that C never overwrites an input.
  // One loop iteration records the four row addresses of one count bin.
  //
  // data(bin, 0) is the address of element [bin,0] after pybind11 checks
  // the indices against the shape; mutable_data also needs a writeable
  // array and returns a non-const pointer, so C or * can store through it.
  const py::ssize_t ncount = density.shape(0);
  const py::ssize_t nnode = distance.size();
  checked_count_cov(nnode, "radial nodes");
  checked_count_cov(density.shape(0), "count bins");
  cluster_cov_array shell({ncount, nnode});
  cluster_cov_array response({ncount, nnode});
  std::vector<const double*> density_rows(ncount);
  std::vector<const double*> derivative_rows(ncount);
  std::vector<double*> shell_rows(ncount);
  std::vector<double*> response_rows(ncount);

  for (py::ssize_t bin=0; bin<ncount; bin++) {
    density_rows[bin] = density.data(bin, 0);
    derivative_rows[bin] = derivative.data(bin, 0);
    shell_rows[bin] = shell.mutable_data(bin, 0);
    response_rows[bin] = response.mutable_data(bin, 0);
  }

  counts_shell_cluster_cov(ncount, nnode, area_sr, distance.data(),
      density_rows.data(), derivative_rows.data(), shell_rows.data(),
      response_rows.data());

  py::dict result;
  result["shell_density"] = shell;
  result["shell_response"] = response;
  return result;
}


// ---------------------------------------------------------------------------
// Project supplied cluster ingredients without importing a survey model.
//
// All arrays share the same radial nodes. The caller obtains normalized
// cluster windows, selected biases and one-halo profiles from its model.
//
// This interface checks shapes before passing row pointers to C; returned
// cross and auto spectra own their data. The galaxy/shear block comes
// separately from covariance_limber_spectra.
//
// In the Limber approximation, with q_c the normalized cluster window and
// b_c its selected bias, limber_cluster_cov evaluates
//
//   C_cc'(ell) = integral dchi q_c b_c q_c' b_c' P_NL / f_K^2,
//   C_cg(ell)  = integral dchi q_c b_c W_g P_NL / f_K^2,
//   C_cs(ell)  = F_ell integral dchi q_c W_s (b_c P_NL + P_cm^1h) / f_K^2,
//
// at k=(ell+1/2)/f_K, with the core shear factor F_ell for source fields.
// P_NL is the nonlinear matter power, W_g and W_s the galaxy and source
// lensing windows, and P_cm^1h the one-halo cluster-matter power.
//
// Arrays (one length unit L):
//   ell[nell]                       multipoles >= 2
//   distance, dchi[nnode]           f_K and radial weights, in L
//   base[nbase,nnode]               nlens biased galaxy windows, then
//                                   source lensing windows, in L^-1
//   window[ncluster,nnode]          q_c in L^-1, integral q_c dchi = 1
//   bias[ncluster,nnode]            b_c, dimensionless
//   power[nell,nnode]               P_NL in L^3
//   profile[nrichness,nell,nnode]   P_cm^1h in L^3
//   richness[ncluster]              int32 row of profile for each q_c
//   cluster_base[nell,ncluster,nbase], cluster_cluster
//   [nell,ncluster,ncluster]        dimensionless outputs
//
// Validation: ranks and shapes, finite values, ell >= 2, positive distance
// and dchi, 0 <= nlens <= nbase, richness indices in [0,nrichness).
// limber_cluster_cov reads no global state or lazy table and spreads
// (ell, pair group) outputs over the OpenMP team.
// ---------------------------------------------------------------------------
static py::dict covariance_cluster_spectra(
    const py::object& raw_ell,       // [nell] multipoles
    const py::object& raw_distance,  // [nnode] transverse distances f_K
    const py::object& raw_dchi,      // [nnode] radial integration weights
    const py::object& raw_base,      // [nbase,nnode] galaxy, then lensing
    const py::object& raw_window,    // [ncluster,nnode] normalized q_c
    const py::object& raw_bias,      // [ncluster,nnode] selected b_c
    const py::object& raw_power,     // [nell,nnode] nonlinear matter P
    const py::object& raw_profile,   // [nrichness,nell,nnode] P_cm^1h
    const py::object& raw_richness, // profile map
    const int nlens                     // leading galaxy fields in base
  )
{
  const auto ell = original_array_cov<double>(raw_ell);
  const auto distance = original_array_cov<double>(raw_distance);
  const auto dchi = original_array_cov<double>(raw_dchi);
  const auto base = original_array_cov<double>(raw_base);
  const auto window = original_array_cov<double>(raw_window);
  const auto bias = original_array_cov<double>(raw_bias);
  const auto power = original_array_cov<double>(raw_power);
  const auto profile = original_array_cov<double>(raw_profile);
  const auto richness = original_array_cov<int>(raw_richness);
  storage_cov(ell, "ell");
  storage_cov(distance, "distance");
  storage_cov(dchi, "dchi");
  storage_cov(base, "base");
  storage_cov(window, "window");
  storage_cov(bias, "bias");
  storage_cov(power, "power");
  storage_cov(profile, "profile");
  storage_cov(richness, "richness");


  if (1 != ell.ndim()
      || ell.size() < 1
      || 1 != distance.ndim()
      || distance.size() < 1
      || 1 != dchi.ndim()
      || dchi.size() != distance.size()
      || 2 != base.ndim()
      || 2 != window.ndim()
      || 2 != bias.ndim()
      || 2 != power.ndim()
      || 3 != profile.ndim()
      || 1 != richness.ndim()) {
    critical("{}: ell/distance/dchi/richness must be "
      "vectors; base/window/bias/power matrices; profile a 3D "
      "array; ell/distance nonempty", "covariance_cluster_spectra");
    exit(1);
  }

  // Axis lengths, then the shapes that tie every array to them.
  const py::ssize_t nell = ell.size();
  const py::ssize_t nnode = distance.size();
  const py::ssize_t nbase = base.shape(0);
  const py::ssize_t ncluster = window.shape(0);
  const py::ssize_t nrichness = profile.shape(0);
  checked_count_cov(nell, "multipoles");
  checked_count_cov(nnode, "radial nodes");
  checked_count_cov(nbase, "base fields");
  checked_count_cov(ncluster, "cluster fields");
  checked_count_cov(nrichness, "richness bins");

  if (nbase < 1
      || ncluster < 1
      || nrichness < 1
      || nlens < 0
      || nlens > nbase
      || base.shape(1) != nnode
      || window.shape(1) != nnode
      || bias.shape(0) != ncluster
      || bias.shape(1) != nnode
      || power.shape(0) != nell
      || power.shape(1) != nnode
      || profile.shape(1) != nell
      || profile.shape(2) != nnode
      || richness.size() != ncluster) {
    critical("{}: need base[nbase,nnode], "
      "window/bias[ncluster,nnode], power[nell,nnode], "
      "profile[nrichness,nell,nnode], richness[ncluster], "
      "positive field counts and 0<=nlens<=nbase",
      "covariance_cluster_spectra");
    exit(1);
  }

  const int ncross = checked_count_cov(
      std::uint64_t(ncluster)*nbase, "cluster cross pairs");
  const int npair = checked_count_cov(
      std::uint64_t(ncross)
          +std::uint64_t(ncluster)*(std::uint64_t(ncluster)+1)/2,
      "cluster pairs");
  if (npair == INT_MAX) {
    critical("{}: cluster pair count exceeds C loop range",
      "covariance_cluster_spectra");
    exit(1);
  }

  // Reject nonfinite values before any output allocation or C operation.
  // Signed windows and profiles can be supplied; they are never clipped.
  //
  // The outer loop is a C++ range-for over a brace list of array
  // addresses: input points at each borrowed array in turn, copying none.
  for (const auto* input : {&ell, &distance, &dchi, &base, &window,
                            &bias, &power, &profile}) {
    for (py::ssize_t entry=0; entry<input->size(); entry++) {
      if (!std::isfinite(input->data()[entry])) {
        critical("{}: cluster spectrum inputs must be finite",
          "covariance_cluster_spectra");
        exit(1);
      }
    }
  }

  // limber_cluster_cov requires ell >= 2 (its header in
  // covariances/cluster_cov.c), positive distances for k=(ell+1/2)/f_K and
  // positive radial weights. The bound ell < 1e77 keeps the source spin
  // factor (ell-1) ell (ell+1) (ell+2), of order ell^4, below the largest
  // double (about 1.8e308).
  for (py::ssize_t index=0; index<nell; index++) {
    if (ell.data()[index] < 2.0 || ell.data()[index] >= 1.e77) {
      critical("{}: cluster spectrum ell must be >= 2",
        "covariance_cluster_spectra");
      exit(1);
    }
  }
  for (py::ssize_t node=0; node<nnode; node++) {
    if (distance.data()[node] <= 0.0
        || dchi.data()[node] <= 0.0) {
      critical("{}: distance and dchi must be positive",
        "covariance_cluster_spectra");
      exit(1);
    }
  }

  // Cluster field c reads profile row richness[c]; an index outside
  // [0,nrichness) would read outside the supplied cube.
  for (py::ssize_t field=0; field<ncluster; field++) {
    if (richness.data()[field] < 0
        || richness.data()[field] >= nrichness) {
      critical("{}: richness indices must be in [0,nrichness)",
        "covariance_cluster_spectra");
      exit(1);
    }
  }

  // Row-pointer vectors describe the supplied contiguous arrays without
  // copying their values. They remain alive until C finishes reading them.
  //
  // The profile cube needs two levels of addresses. profile_rows holds
  // the address of every radial row, and profile_planes[bin] points at
  // the nell row addresses of that richness bin, so C can index
  // profile[bin][index][node].
  //
  // The two const qualifiers prevent C from changing either values or row
  // addresses.
  std::vector<const double*> base_rows(nbase);
  std::vector<const double*> window_rows(ncluster);
  std::vector<const double*> bias_rows(ncluster);
  std::vector<const double*> power_rows(nell);
  const int nprofile = checked_count_cov(
      std::uint64_t(nrichness)*nell, "profile rows");
  std::vector<const double*> profile_rows(nprofile);
  std::vector<const double* const*> profile_planes(nrichness);

  for (py::ssize_t field=0; field<nbase; field++) {
    base_rows[field] = base.data(field, 0);
  }
  for (py::ssize_t field=0; field<ncluster; field++) {
    window_rows[field] = window.data(field, 0);
    bias_rows[field] = bias.data(field, 0);
  }
  for (py::ssize_t index=0; index<nell; index++) {
    power_rows[index] = power.data(index, 0);
  }

  for (py::ssize_t bin=0; bin<nrichness; bin++) {
    profile_planes[bin] = profile_rows.data()+bin*nell;
    for (py::ssize_t index=0; index<nell; index++) {
      profile_rows[bin*nell+index] = profile.data(bin, index, 0);
    }
  }

  // C writes one row per pair: first the ncluster*nbase cluster-major
  // (cluster,base) pairs, then the cluster upper triangle (0,0),(0,1),...
  // The temporary triangular array holds them until the copy below.
  cluster_cov_array triangular({py::ssize_t(npair), nell});
  std::vector<double*> output_rows(npair);
  for (py::ssize_t pair=0; pair<npair; pair++) {
    output_rows[pair] = triangular.mutable_data(pair, 0);
  }
  limber_cluster_cov(nell, ell.data(), nnode, distance.data(), dchi.data(),
      nbase, nlens, base_rows.data(), ncluster, window_rows.data(),
      bias_rows.data(), power_rows.data(), profile_planes.data(),
      richness.data(), output_rows.data());

  // Python receives explicit field axes, not the C triangular row map.
  // Copy both auto-spectrum triangles from the same integrated value.
  // pair walks the C rows in their written order: the first double loop
  // consumes the cross rows, the second the cluster upper triangle.
  cluster_cov_array cross({nell, ncluster, nbase});
  cluster_cov_array auto_spectra({nell, ncluster, ncluster});

  // Cross rows first, in cluster-major (cluster,base) order.
  py::ssize_t pair = 0;
  for (py::ssize_t field=0; field<ncluster; field++) {
    for (py::ssize_t other=0; other<nbase; other++) {
      for (py::ssize_t index=0; index<nell; index++) {
        *cross.mutable_data(index, field, other) = output_rows[pair][index];
      }
      pair++;
    }
  }

  // Then the cluster upper triangle, mirrored into both halves.
  for (py::ssize_t field=0; field<ncluster; field++) {
    for (py::ssize_t other=field; other<ncluster; other++) {
      for (py::ssize_t index=0; index<nell; index++) {
        const double value = output_rows[pair][index];
        *auto_spectra.mutable_data(index, field, other) = value;
        *auto_spectra.mutable_data(index, other, field) = value;
      }
      pair++;
    }
  }

  py::dict result;
  result["cluster_base"] = cross;
  result["cluster_cluster"] = auto_spectra;
  return result;
}


// ---------------------------------------------------------------------------
// Keep the selection and mass rule explicit at the Python boundary.
//
// weight already contains the selected abundance and mass quadrature.
// Profiles are shared by every selection at a given state, so C can reuse
// them for single and pair moments without choosing a mass function or
// reading cluster globals.
//
// Outputs expose state and selection separately; only the temporary C row
// map combines them into a flat population index.
//
// With dn S_i = weight (dlnM dn/dlnM times one membership probability)
// and p(k) = (M/rho) u(k|M), moments_cluster_cov sums over mass nodes
//
//   density = sum dn S_i,  biased_density = sum dn S_i b,
//   J01(K) = sum dn S_i p(K),  J11(K) = sum dn S_i b p(K),
//   J02(K,Q) = sum dn S_i p(K) p(Q),
//   J03_KKQ = sum dn S_i p(K)^2 p(Q),  J03_KQQ = sum dn S_i p(K) p(Q)^2.
//
// Arrays (one length unit L):
//   weight[state,selection,mass]   dn S_i in L^-3
//   bias[state,mass]               linear halo bias b
//   profile[state,k,mass]          p(k) in L^3
//   density, biased_density        outputs [state,selection] in L^-3
//   J01, J11                       outputs [state,selection,k],
//                                  dimensionless
//   J02, J03_KKQ, J03_KQQ          outputs [state,selection,kpair] in
//                                  L^3, L^6, L^6, with kpair in the order
//                                  (0,0),(0,1),...,(1,1),... of k
//
// Validation: ranks, positive counts, shared state and mass axes, finite
// values, weight >= 0. C collapses (state, selection, k or pair) over the
// OpenMP team and keeps each mass sum in increasing node order.
// ---------------------------------------------------------------------------
static py::dict covariance_cluster_moments(
    const py::object& raw_weight,  // [state,selection,mass], selected dn
    const py::object& raw_bias,    // [state,mass], linear halo bias
    const py::object& raw_profile  // [state,k,mass], (M/rho)*u(k|M)
  )
{
  const auto weight = original_array_cov<double>(raw_weight);
  const auto bias = original_array_cov<double>(raw_bias);
  const auto profile = original_array_cov<double>(raw_profile);
  storage_cov(weight, "weight");
  storage_cov(bias, "bias");
  storage_cov(profile, "profile");


  if (3 != weight.ndim()
      || 2 != bias.ndim()
      || 3 != profile.ndim()) {
    critical("{}: need weight[state,selection,mass], "
      "bias[state,mass] and "
      "profile[state,k,mass]", "covariance_cluster_moments");
    exit(1);
  }
  const py::ssize_t na = weight.shape(0); // independent radial states
  const py::ssize_t nselection = weight.shape(1); // observed categories
  const py::ssize_t nmass = weight.shape(2); // mass quadrature nodes
  const py::ssize_t nk = profile.shape(1); // profiles per radial state
  checked_count_cov(na, "states");
  checked_count_cov(nselection, "selections");
  checked_count_cov(nmass, "mass nodes");
  checked_count_cov(nk, "profile modes");

  if (na < 1
      || nselection < 1
      || nmass < 1
      || nk < 1
      || bias.shape(0) != na
      || bias.shape(1) != nmass
      || profile.shape(0) != na
      || profile.shape(2) != nmass) {
    critical("{}: all counts must be positive; weight, "
      "bias and profile must share their state and mass "
      "dimensions", "covariance_cluster_moments");
    exit(1);
  }

  // Every value enters the mass sums.
  for (const auto* input : {&weight, &bias, &profile}) {
    for (py::ssize_t entry=0; entry<input->size(); entry++) {
      if (!std::isfinite(input->data()[entry])) {
        critical("{}: cluster moment inputs must be finite",
          "covariance_cluster_moments");
        exit(1);
      }
    }
  }

  // weight is a selected abundance times a quadrature weight: never negative.
  for (py::ssize_t entry=0; entry<weight.size(); entry++) {
    if (weight.data()[entry] < 0.0) {
      critical("{}: selected mass weights must be nonnegative",
        "covariance_cluster_moments");
      exit(1);
    }
  }

  // C reads a rank-3 array through two levels of addresses: planes[state]
  // points at a list of row addresses, and planes[state][bin] points at
  // the first mass sample of one row.
  //
  // C can then index weight[state][bin][mass] directly in NumPy's memory,
  // with no copy of the numbers.
  //
  // weight_rows and profile_rows hold every row address; one iteration of
  // the state loop points weight_planes[state] and profile_planes[state]
  // at that state's block of them. In const double* const*, the first
  // const protects the samples and the second protects each row address.
  //
  // Allocate all rows first: growing weight_rows later could move its
  // storage and invalidate every plane address. The vectors own these
  // address maps until the synchronous C call ends.
  //
  // The C routine indexes the k pairs with an int. nk = 65535 is the
  // largest count whose pair count nk*(nk+1)/2 still fits INT_MAX.
  const auto nrow = checked_count_cov(
      std::uint64_t(na)*nselection, "moment rows");
  const int nprofile = checked_count_cov(
      std::uint64_t(na)*nk, "profile rows");
  if (nk > 65535) {
    critical("{}: packed mode count exceeds int range", "covariance");
    exit(1);
  }
  const int npair = checked_count_cov(
      std::uint64_t(nk)*(nk+1)/2, "mode pairs");
  std::vector<const double*> weight_rows(nrow);
  std::vector<const double* const*> weight_planes(na);
  std::vector<const double*> bias_rows(na);
  std::vector<const double*> profile_rows(nprofile);
  std::vector<const double* const*> profile_planes(na);
  for (py::ssize_t state=0; state<na; state++) {
    weight_planes[state] = weight_rows.data()+state*nselection;
    profile_planes[state] = profile_rows.data()+state*nk;
    bias_rows[state] = bias.data(state, 0);
    for (py::ssize_t bin=0; bin<nselection; bin++) {
      weight_rows[state*nselection+bin] = weight.data(state, bin, 0);
    }
    for (py::ssize_t mode=0; mode<nk; mode++) {
      profile_rows[state*nk+mode] = profile.data(state, mode, 0);
    }
  }

  // Named arrays keep the notebook API's physical axes without an
  // Armadillo allocation or a packed fourth numerical axis.
  //
  // C addresses populations by the flat row = state*nselection+selection.
  // In these C-order arrays that row is exactly element (state,selection),
  // so only the row pointers below use the flat index.
  cluster_cov_array density({na, nselection});
  cluster_cov_array biased_density({na, nselection});
  cluster_cov_array j01({na, nselection, nk});
  cluster_cov_array j11({na, nselection, nk});
  cluster_cov_array j02({na, nselection, py::ssize_t(npair)});
  cluster_cov_array j03_kkq({na, nselection, py::ssize_t(npair)});
  cluster_cov_array j03_kqq({na, nselection, py::ssize_t(npair)});
  double* density_rows[2] = {
    density.mutable_data(), biased_density.mutable_data()
  };
  cluster_cov_array* singles[2] = {&j01, &j11};
  cluster_cov_array* pairs[3] = {&j02, &j03_kkq, &j03_kqq};
  std::vector<double*> single_rows(std::uint64_t(2)*nrow);
  double** single_planes[2];
  std::vector<double*> pair_rows(std::uint64_t(3)*nrow);
  double** pair_planes[3];

  // Only addresses are copied. The NumPy values remain in their owned
  // output arrays for the entire synchronous mass integration. Roles
  // follow moments_cluster_cov: single 0,1 = J01, J11; pair 0,1,2 = J02,
  // J03_KKQ, J03_KQQ. Each role's plane holds nrow population rows.
  for (int role=0; role<3; role++) {
    pair_planes[role] = pair_rows.data()+std::uint64_t(role)*nrow;
    if (role < 2) {
      single_planes[role] = single_rows.data()+std::uint64_t(role)*nrow;
    }
    for (py::ssize_t row=0; row<nrow; row++) {
      pair_rows[std::uint64_t(role)*nrow+row] =
          pairs[role]->mutable_data()+row*npair;
      if (role < 2) {
        single_rows[std::uint64_t(role)*nrow+row] =
            singles[role]->mutable_data()+row*nk;
      }
    }
  }
  moments_cluster_cov(na, nselection, nk, nmass, weight_planes.data(),
      bias_rows.data(), profile_planes.data(), density_rows,
      single_planes, pair_planes);

  py::dict result;
  result["density"] = density;
  result["biased_density"] = biased_density;
  result["J01"] = j01;
  result["J11"] = j11;
  result["J02"] = j02;
  result["J03_KKQ"] = j03_kkq;
  result["J03_KQQ"] = j03_kqq;
  return result;
}


// ---------------------------------------------------------------------------
// Read physical halo inputs on a caller-owned covariance mass rule.
//
// This is separate from the supplied-weight moment integrator: notebooks
// can inspect the abundance/profile samples or pass an independent model
// to that integrator. All state and shape guards precede lazy core reads,
// allocation and parallel work. The output arrays own their storage.
//
// At each scale factor and mass node, halo_samples_cluster_cov returns
//
//   weight[state,lambda,mass]  = dlnM (dn/dlnM) S_lambda(M,z),
//   bias[state,mass]           = linear halo bias b_h(M,a),
//   profile[state,k,mass]      = (M/rho_m) u_NFW(k|M,a),
//
// with the halo mass function dn/dlnM of Tinker et al. (2010),
// arXiv:1001.3162, in its initialized amplitude convention, and the
// lognormal richness selection S_lambda of each richness bin.
//
// u_NFW is the normalized Fourier profile of a Navarro-Frenk-White (NFW)
// halo. No redshift-bin selection or catalog normalization is included.
//
// Units: a dimensionless; k in (c/H0)^-1; lnm = ln(M/[Msun/h]); weight in
// (c/H0)^-3; bias dimensionless; profile in (c/H0)^3.
//
// Validation:
// - shapes and finite values;
// - massless neutrinos, Omega_m > 0, the Tinker 2010 mass function and
//   NFW profiles;
// - at least one richness bin, a lognormal mass-observable relation
//   (MOR) with positive scatter and pivots, selection_model 0 and
//   hmf_alpha_mode 0 or 1;
// - limits.a_min <= a < 1; k >= 0; dlnm > 0;
// - lnm inside [ln halo_m[RANGE_MIN], ln halo_m[RANGE_MAX]], the
//   halo_model/halo.c mass range.
//
// halo_samples_cluster_cov warms the core readers it uses on the calling
// thread, then distributes (state, mass) and (state, k, mass) work over
// the OpenMP team.
// ---------------------------------------------------------------------------
static py::dict covariance_cluster_halo_samples(
    const py::object& raw_a,       // scale factors [state]
    const py::object& raw_k,       // core wavenumbers [state,k]
    const py::object& raw_lnm,     // log masses [mass]
    const py::object& raw_dlnm     // positive quadrature measures [mass]
  )
{
  const auto a = original_array_cov<double>(raw_a);
  const auto k = original_array_cov<double>(raw_k);
  const auto lnm = original_array_cov<double>(raw_lnm);
  const auto dlnm = original_array_cov<double>(raw_dlnm);
  storage_cov(a, "a");
  storage_cov(k, "k");
  storage_cov(lnm, "lnm");
  storage_cov(dlnm, "dlnm");


  if (1 != a.ndim()
      || a.size() < 1
      || 2 != k.ndim()
      || k.shape(0) != a.size()
      || k.shape(1) < 1
      || 1 != lnm.ndim()
      || lnm.size() < 1
      || 1 != dlnm.ndim()
      || dlnm.size() != lnm.size()) {
    critical("{}: need nonempty a[state], k[state,k], lnm[mass], dlnm[mass]",
      "covariance_cluster_halo_samples");
    exit(1);
  }

  // The sampler supports massless neutrinos, the Tinker 2010 mass function,
  // NFW profiles and a lognormal richness relation with positive scatter
  // and pivots, without a further selection model. Omega_m and the
  // richness parameters must be finite, and set_cosmology must have
  // filled the linear power and growth tables.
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
      "scatter and selection_model=0", "covariance_cluster_halo_samples");
    exit(1);
  }

  // hmf_alpha_mode sets the amplitude convention of the mass function.
  if (cluster.hmf_alpha_mode != CLUSTER_HMF_ALPHA_FIXED
      && cluster.hmf_alpha_mode != CLUSTER_HMF_ALPHA_NORMALIZED) {
    critical("{}: cluster hmf_alpha_mode must be 0 or 1",
      "covariance_cluster_halo_samples");
    exit(1);
  }

  // NaN passes every range comparison below, so test finiteness first.
  for (const auto* input : {&a, &k, &lnm, &dlnm}) {
    for (py::ssize_t entry=0; entry<input->size(); entry++) {
      if (!std::isfinite(input->data()[entry])) {
        critical("{}: halo sample inputs must be finite",
          "covariance_cluster_halo_samples");
        exit(1);
      }
    }
  }

  // Sample points inside the core tables: a in [a_min,1), k >= 0, and
  // mass nodes inside the halo_model/halo.c mass range with dlnm > 0.
  for (py::ssize_t state=0; state<a.size(); state++) {
    if (a.data()[state] < limits.a_min
        || a.data()[state] >= 1.0) {
      critical("{}: a must lie in [limits.a_min,1)",
        "covariance_cluster_halo_samples");
      exit(1);
    }
  }

  for (py::ssize_t entry=0; entry<k.size(); entry++) {
    if (k.data()[entry] < 0.0) {
      critical("{}: k must be nonnegative in core units",
        "covariance_cluster_halo_samples");
      exit(1);
    }
  }

  for (py::ssize_t node=0; node<lnm.size(); node++) {
    if (lnm.data()[node] < std::log(limits.halo_m[RANGE_MIN])
        || lnm.data()[node] > std::log(limits.halo_m[RANGE_MAX])
        || dlnm.data()[node] <= 0.0) {
      critical("{}: lnm must lie in the core sigma mass "
        "range; dlnm must be > 0", "covariance_cluster_halo_samples");
      exit(1);
    }
  }

  const py::ssize_t na = a.size(); // independent scale-factor states
  const py::ssize_t nk = k.shape(1); // wavenumbers per state
  const py::ssize_t nmass = lnm.size(); // mass quadrature nodes
  const py::ssize_t nrichness = cluster.richness_nbin; // selection bins
  checked_count_cov(na, "states");
  checked_count_cov(nk, "profile modes");
  checked_count_cov(nmass, "mass nodes");
  checked_count_cov(nrichness, "richness bins");
  checked_count_cov(std::uint64_t(na)+2, "work rows");
  cluster_cov_array weight({na, nrichness, nmass}); // dn S, (c/H0)^-3
  cluster_cov_array bias({na, nmass}); // dimensionless linear halo bias
  cluster_cov_array profile({na, nk, nmass}); // (M/rho_m)*u, (c/H0)^3
  std::vector<const double*> k_rows(na); // input row views
  std::vector<double*> weight_rows(na*nrichness); // output mass rows
  std::vector<double**> weight_planes(na); // state views of richness rows
  std::vector<double*> bias_rows(na); // output bias mass rows
  std::vector<double*> profile_rows(na*nk); // output profile mass rows
  std::vector<double**> profile_planes(na); // state views of k rows

  // Numerical values stay in NumPy-owned contiguous arrays. Only these
  // small pointer maps translate their axes into C's row-pointer format.
  // One iteration fills every row address of one scale-factor state.
  for (py::ssize_t state=0; state<na; state++) {
    k_rows[state] = k.data(state, 0);
    weight_planes[state] = weight_rows.data()+state*nrichness;
    bias_rows[state] = bias.mutable_data(state, 0);
    profile_planes[state] = profile_rows.data()+state*nk;
    for (py::ssize_t bin=0; bin<nrichness; bin++) {
      weight_rows[state*nrichness+bin] = weight.mutable_data(state, bin, 0);
    }
    for (py::ssize_t mode=0; mode<nk; mode++) {
      profile_rows[state*nk+mode] = profile.mutable_data(state, mode, 0);
    }
  }
  halo_samples_cluster_cov(na, a.data(), nk, k_rows.data(), nmass,
      lnm.data(), dlnm.data(), weight_planes.data(), bias_rows.data(),
      profile_planes.data());

  py::dict result;
  result["weight"] = weight;
  result["bias"] = bias;
  result["profile"] = profile;
  return result;
}


// Fill the cluster blocks of an already allocated field-ordered spectrum.
// One worker owns a radial node within each bounded multipole tile.
// Retain zero-window nodes: their model outputs are still checked for
// finiteness, as in the original Python preparation path.
static void covariance_cluster_all_pairs(
    const py::object& raw_ell,      // multipole nodes [nell]
    const py::object& raw_a,        // scale-factor integration nodes [nnode]
    const py::object& raw_distance, // transverse distances f_K [nnode]
    const py::object& raw_dchi,     // radial integration weights [nnode]
    const py::object& raw_base,     // galaxy then lensing kernels [nbase,nnode]
    const py::object& raw_window,   // cluster windows [ncluster,nnode]
    const py::object& raw_bias,     // cluster bias [ncluster,nnode]
    const py::object& raw_richness, // profile richness index per cluster field
    const int nlens,                // leading galaxy fields in base
    const py::object& raw_result    // output spectra [nell,nfield,nfield]
  )
{
  const auto ell = original_array_cov<double>(raw_ell);
  const auto a = original_array_cov<double>(raw_a);
  const auto distance = original_array_cov<double>(raw_distance);
  const auto dchi = original_array_cov<double>(raw_dchi);
  const auto base = original_array_cov<double>(raw_base);
  const auto window = original_array_cov<double>(raw_window);
  const auto bias = original_array_cov<double>(raw_bias);
  const auto richness = original_array_cov<int>(raw_richness);
  auto result = original_array_cov<double>(raw_result);
  storage_cov(ell, "ell");
  storage_cov(a, "a");
  storage_cov(distance, "distance");
  storage_cov(dchi, "dchi");
  storage_cov(base, "base");
  storage_cov(window, "window");
  storage_cov(bias, "bias");
  storage_cov(richness, "richness");
  storage_cov(result, "result");

  if (1 != ell.ndim() || 1 != a.ndim() || 1 != distance.ndim()
      || 1 != dchi.ndim() || 2 != base.ndim()
      || 2 != window.ndim() || 2 != bias.ndim()
      || 1 != richness.ndim() || 3 != result.ndim()) {
    critical("{}: invalid array ranks", "covariance_cluster_all_pairs");
    exit(1);
  }
  const int nell = checked_count_cov(ell.size(), "multipoles");
  const int nnode = checked_count_cov(a.size(), "radial nodes");
  const int nbase = checked_count_cov(base.shape(0), "base fields");
  const int ncluster = checked_count_cov(window.shape(0),
      "cluster fields");
  const int nrichness = checked_count_cov(cluster.richness_nbin,
      "richness bins");
  const int nfield = checked_count_cov(
      std::uint64_t(nbase)+ncluster, "joint fields");
  const int npair = checked_count_cov(std::uint64_t(ncluster)*nbase
      +std::uint64_t(ncluster)*(std::uint64_t(ncluster)+1)/2,
      "cluster pairs");
  if (npair == INT_MAX || nell < 1 || nnode < 1 || nbase < 1 || ncluster < 1
      || nrichness < 1 || nlens < 0 || nlens > nbase
      || distance.size() != nnode || dchi.size() != nnode
      || base.shape(1) != nnode || window.shape(1) != nnode
      || bias.shape(0) != ncluster || bias.shape(1) != nnode
      || richness.size() != ncluster
      || result.shape(0) != nell || result.shape(1) != nfield
      || result.shape(2) != nfield) {
    critical("{}: array dimensions disagree", "covariance_cluster_all_pairs");
    exit(1);
  }
  // The destination must be independent of the borrowed inputs. A
  // later tile still reads those inputs after earlier tiles have been
  // written. All arrays are contiguous, so overlap reduces to ranges.
  const auto overlap = py::module_::import("numpy").attr("may_share_memory");
  for (const auto* value : {&raw_ell, &raw_a, &raw_distance, &raw_dchi,
                            &raw_base, &raw_window, &raw_bias, &raw_richness}) {
    if (overlap(raw_result, *value).cast<bool>()) {
      critical("covariance_cluster_all_pairs: output overlaps its inputs");
      exit(1);
    }
  }
  if (!result.writeable()) {
    critical("covariance_cluster_all_pairs: output must be writable");
    exit(1);
  }
  double* const output = result.mutable_data();
  if (nullptr == cosmology.lnPL || nullptr == cosmology.lnP
      || cluster.zdist_nbin < 1) {
    critical("{}: initialize cosmology and cluster bins",
      "covariance_cluster_all_pairs");
    exit(1);
  }
  double min_shift = std::numeric_limits<double>::infinity();
  double max_shift = 0.0;
  for (int mode=0; mode<nell; mode++) {
    if (!std::isfinite(ell.data()[mode]) || ell.data()[mode] < 2.0
        || ell.data()[mode] >= 1.e77) {
      critical("{}: ell must be finite and >= 2",
        "covariance_cluster_all_pairs");
      exit(1);
    }
    min_shift = std::min(min_shift, ell.data()[mode]+0.5);
    max_shift = std::max(max_shift, ell.data()[mode]+0.5);
  }
  for (int node=0; node<nnode; node++) {
    if (!std::isfinite(a.data()[node])
        || a.data()[node] < limits.a_min || a.data()[node] >= 1.0
        || !std::isfinite(distance.data()[node])
        || distance.data()[node] <= 0.0
        || !std::isfinite(dchi.data()[node])
        || dchi.data()[node] <= 0.0) {
      critical("{}: invalid radial geometry",
        "covariance_cluster_all_pairs");
      exit(1);
    }
    // Positive division is monotone: these two extremes bound every
    // wave number before any threaded power or profile reader runs.
    const double low_wave = min_shift/distance.data()[node];
    const double high_wave = max_shift/distance.data()[node];
    if (!(low_wave > 0.0 && std::isfinite(high_wave))) {
      critical("{}: Limber wavenumbers must be positive and finite",
        "covariance_cluster_all_pairs");
      exit(1);
    }
  }
  for (const auto* input : {&base, &window, &bias}) {
    for (py::ssize_t entry=0; entry<input->size(); entry++) {
      if (!std::isfinite(input->data()[entry])) {
        critical("{}: windows and bias must be finite",
          "covariance_cluster_all_pairs");
        exit(1);
      }
    }
  }
  for (int field=0; field<ncluster; field++) {
    if (richness.data()[field] < 0
        || richness.data()[field] >= nrichness) {
      critical("{}: richness index out of range",
        "covariance_cluster_all_pairs");
      exit(1);
    }
  }

  // The shared C kernel owns tile scratch, parallel model reads,
  // Limber pair assembly, and the cluster-block scatter. This layer
  // keeps the checked borrowed arrays alive until that call returns.
  cluster_all_pairs_cov(nell, ell.data(), nnode, a.data(),
      distance.data(), dchi.data(), nbase, nlens, base.data(),
      ncluster, window.data(), bias.data(), nrichness,
      richness.data(), output);
}


// ---------------------------------------------------------------------------
// Sample existing catalog tables directly into production-owned arrays.
//
// These loops only call the public C readers; the halo integrals and
// interpolation stay in the C implementations. Every loop here is
// serial.
//
// Inputs are borrowed C-contiguous float64 vectors; outputs are arrays
// allocated here and owned by Python.
//
// ncl_richness, bcl_richness and pcm_1h_richness first call
// cluster_warmup(), which builds the lazy cluster tables on this thread,
// as the data-vector path does before its threaded loops.
//
// phi_cluster calls no warm-up: its first read builds the selection table
// on this same thread.
//
// A table that cluster_warmup skips (the one-halo table when cluster
// lensing is off) is likewise built by its first serial read. The readers
// return zero outside their tables: phi outside a bin's redshift support,
// abundance, bias and P1h outside the cluster a grid.
// ---------------------------------------------------------------------------
static void bind_production_catalog_cov(py::module_& module)
{
  // <phi_i|z>: probability that a cluster at true redshift z is assigned
  // to cluster redshift bin i. z[node] must be finite and >= 0; the
  // output [node,zbin] is dimensionless.
  module.def("phi_cluster", [](const py::object& raw_z) {
  const auto z = original_array_cov<double>(raw_z);
  storage_cov(z, "z");


    if (1 != z.ndim()
        || z.size() < 1
        || cluster.zdist_nbin < 1) {
      critical("{}: initialize cluster bins and supply z[node]",
        "phi_cluster");
      exit(1);
    }
    cluster_cov_array result({z.size(), py::ssize_t(cluster.zdist_nbin)});

    // Check every redshift before the first table read.
    for (py::ssize_t node=0; node<z.size(); node++) {
      if (!std::isfinite(z.data()[node])
          || z.data()[node] < 0.0) {
        critical("{}: cluster redshifts must be finite and >=0",
          "phi_cluster");
        exit(1);
      }
    }

    // One iteration of the outer loop reads every redshift bin at one z.
    for (py::ssize_t node=0; node<z.size(); node++) {
      for (int bin=0; bin<cluster.zdist_nbin; bin++) {
        *result.mutable_data(node, bin) = phi_cluster(z.data()[node], bin);
      }
    }
    return result;
  }, "Redshift-selection probability [node,zbin] from core C tables.",
      py::arg("z").noconvert());

  // Abundance and bias share the same (a,richness) table axes. The flag
  // selects which public C reader fills the output, without mixing them.
  //
  // The loop registers two Python functions. The capture list [bias, name]
  // copies both loop variables into each lambda, so each keeps its own flag.
  //
  // ncl_richness returns the selected comoving abundance n_lambda(a) in
  // (c/H0)^-3, bcl_richness the dimensionless selected bias b_lambda(a),
  // both [node,richness] for a[node] inside (0,1).
  for (const bool bias : {false, true}) {
    const char* name = bias ? "bcl_richness" : "ncl_richness";
    module.def(name, [bias, name](const py::object& raw_a) {
  const auto a = original_array_cov<double>(raw_a);
  storage_cov(a, "a");

      if (1 != a.ndim()
          || a.size() < 1
          || cluster.richness_nbin < 1) {
        critical("{}: initialize richness bins and supply a[node]",
          name);
        exit(1);
      }

      // Check every scale factor before the first table read.
      for (py::ssize_t node=0; node<a.size(); node++) {
        if (!std::isfinite(a.data()[node])
            || a.data()[node] <= 0.0
            || a.data()[node] >= 1.0) {
          critical("{}: cluster scale factors must lie in (0,1)",
            name);
          exit(1);
        }
      }

      // Build the lazy cluster tables on this thread, then read them.
      // They are built from the cosmology tables, which must exist.
      if (nullptr == cosmology.lnPL || nullptr == cosmology.G
          || nullptr == cosmology.chi) {
        critical("{}: initialize cosmology tables", name);
        exit(1);
      }
      cluster_cov_array result({a.size(), py::ssize_t(cluster.richness_nbin)});
      cluster_warmup();
      for (py::ssize_t node=0; node<a.size(); node++) {
        for (int bin=0; bin<cluster.richness_nbin; bin++) {
          *result.mutable_data(node, bin) = bias
              ? bcl_richness(a.data()[node], bin)
              : ncl_richness(a.data()[node], bin);
        }
      }
      return result;
    }, "Cached selected abundance or bias [a,richness] from core C readers.",
        py::arg("a").noconvert());
  }

  // P_cm^1h(k,a): the one-halo cluster-matter power of each richness bin,
  // the selected halos' own mass profile averaged within the bin, in
  // (c/H0)^3. k[nk] > 0 in (c/H0)^-1 and a[na] inside (0,1); the output
  // is [k,a,richness].
  module.def("pcm_1h_richness", [](
      const py::object& raw_k, const py::object& raw_a) {
  const auto k = original_array_cov<double>(raw_k);
  const auto a = original_array_cov<double>(raw_a);
  storage_cov(k, "k");
  storage_cov(a, "a");


    if (1 != k.ndim()
        || 1 != a.ndim()
        || k.size() < 1
        || a.size() < 1
        || cluster.richness_nbin < 1) {
      critical("{}: initialize richness bins and supply k,a vectors",
        "pcm_1h_richness");
      exit(1);
    }

    // Check every wavenumber and scale factor before the first table read.
    for (py::ssize_t mode=0; mode<k.size(); mode++) {
      if (!std::isfinite(k.data()[mode])
          || k.data()[mode] <= 0.0) {
        critical("{}: cluster profile wavenumbers must be >0",
          "pcm_1h_richness");
        exit(1);
      }
    }

    for (py::ssize_t node=0; node<a.size(); node++) {
      if (!std::isfinite(a.data()[node])
          || a.data()[node] <= 0.0
          || a.data()[node] >= 1.0) {
        critical("{}: cluster scale factors must lie in (0,1)",
          "pcm_1h_richness");
        exit(1);
      }
    }

    // Build the lazy cluster tables on this thread; the three read loops
    // then visit every (k, a, richness) combination once. The cosmology
    // tables they are built from must exist.
    if (nullptr == cosmology.lnPL || nullptr == cosmology.G
        || nullptr == cosmology.chi) {
      critical("{}: initialize cosmology tables", "pcm_1h_richness");
      exit(1);
    }
    cluster_cov_array result({k.size(), a.size(),
                              py::ssize_t(cluster.richness_nbin)});
    cluster_warmup();
    for (py::ssize_t mode=0; mode<k.size(); mode++) {
      for (py::ssize_t node=0; node<a.size(); node++) {
        for (int bin=0; bin<cluster.richness_nbin; bin++) {
          *result.mutable_data(mode, node, bin) =
              pcm_1h_richness(k.data()[mode], a.data()[node], bin);
        }
      }
    }
    return result;
  }, "Selected one-halo power [k,a,richness], in (c/H0)^3.",
      py::arg("k").noconvert(), py::arg("a").noconvert());
}

// Add the cluster bindings to the production submodule parent.covariance.
// That submodule must already exist: bind_covariance_production, called
// through bind_covariance, creates it.
//
// A project interface therefore calls bind_covariance before
// bind_covariance_cluster. Without it, the attribute lookup below raises
// AttributeError during module import.
void bind_production_cluster_cov(py::module_& parent)
{
  py::module_ module = parent.attr("covariance").cast<py::module_>();

  module.def("covariance_cluster_all_pairs",
      &covariance_cluster_all_pairs,
      "Fill cluster spectra in a caller-owned [ell,field,field] array.",
      py::arg("ell").noconvert(), py::arg("a").noconvert(),
      py::arg("distance").noconvert(), py::arg("dchi").noconvert(),
      py::arg("base").noconvert(), py::arg("window").noconvert(),
      py::arg("bias").noconvert(), py::arg("richness").noconvert(),
      py::arg("nlens"), py::arg("result").noconvert());

  // Serial readers of the cluster catalog tables (defined above).
  bind_production_catalog_cov(module);

  // Halo-model ingredients: sample the halo model on covariance nodes,
  // then integrate the selected mass moments.
  //
  // Docstrings are raw string literals, R"doc( ... )doc": the text between
  // the delimiters is kept verbatim, line breaks and quotes included.
  module.def("covariance_cluster_halo_samples",
      &covariance_cluster_halo_samples,
      R"doc(Sample the initialized halo/richness model on covariance nodes.

Arguments (contiguous float64):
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
      py::arg("a").noconvert(), py::arg("k").noconvert(),
      py::arg("lnm").noconvert(), py::arg("dlnm").noconvert());

  module.def("covariance_cluster_moments", &covariance_cluster_moments,
      R"doc(Integrate selected halo moments with supplied mass quadrature.

Arguments (contiguous float64; one consistent length unit L):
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
      py::arg("weight").noconvert(), py::arg("bias").noconvert(),
      py::arg("profile").noconvert());

  // Angular spectra: Limber cluster spectra, then their non-Limber correction.
  module.def("covariance_cluster_spectra", &covariance_cluster_spectra,
      R"doc(Project every cluster-galaxy, cluster-source and cluster pair.

Arguments (contiguous float64, except richness as int32):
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
      // Arrays are checked before borrowing; richness is int32.
      py::arg("ell").noconvert(), py::arg("distance").noconvert(),
      py::arg("dchi").noconvert(), py::arg("base").noconvert(),
      py::arg("window").noconvert(), py::arg("bias").noconvert(),
      py::arg("power").noconvert(), py::arg("profile").noconvert(),
      py::arg("richness").noconvert(), py::arg("nlens"));

  // The non-Limber correction uses the caller's scale-factor edges without
  // a notebook or Armadillo conversion. NumPy owns both output arrays.
  module.def("covariance_cluster_nonlimber", [](
          const py::object& raw_a_edges,
          const int nquad,
          const int nwindow,
          const bool include_rsd,
          const int nonlimber_lmax,
          const int nonlimber_nchi,
          const double nonlimber_chi_min) {
        const auto a_edges = original_array_cov<double>(raw_a_edges);
        storage_cov(a_edges, "a_edges");

        // The panel count a_edges.size()-1 must fit the C int argument.
        if (1 != a_edges.ndim()
            || a_edges.size() < 2
            || a_edges.size() > INT_MAX
            || nwindow < 2) {
          critical("{}: need at least two a_edges and nwindow >= 2",
            "covariance_cluster_nonlimber");
          exit(1);
        }

        // A supported Gauss-Legendre size first; radial_inputs_cov then
        // places nquad nodes in each panel, and that node count must fit
        // an int. The scale-factor edges follow the shared rule.
        quadrature_cov(nquad);
        if (a_edges.size()-1 > INT_MAX/nquad) {
          critical("{}: radial node count exceeds int range",
            "covariance_cluster_nonlimber");
          exit(1);
        }
        require_scale_edges_cov(a_edges.data(), a_edges.size(), limits.a_min,
          "covariance_cluster_nonlimber");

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
            "chi_min > 0", "covariance_cluster_nonlimber");
          exit(1);
        }

        // The windows read the distance, growth and linear power tables,
        // and every field family needs at least one bin.
        if (nullptr == cosmology.chi
            || nullptr == cosmology.G
            || nullptr == cosmology.lnPL
            || redshift.clustering_nbin < 1
            || redshift.shear_nbin < 1
            || cluster.zdist_nbin < 1
            || cluster.richness_nbin < 1) {
          critical("{}: initialize lens/source/cluster samples and "
            "set_cosmology first", "covariance_cluster_nonlimber");
          exit(1);
        }

        // The separable field D(a) delta(k,1) excludes massive neutrinos,
        // and insert_clusters (covariances/cluster_cov.c) gives the cluster
        // fields a density window only, with no magnification term.
        if (0.0 != cosmology.Omega_nu
            || 0.0 != cluster.magnification) {
          critical("{}: non-Limber requires massless neutrinos and zero "
            "cluster magnification", "covariance_cluster_nonlimber");
          exit(1);
        }

        // unique_ptr owns the radial snapshot. Its deleter, of type
        // decltype(&free_radial_cov), points at that C function, which runs
        // when the lambda returns or a NumPy allocation throws.
        // Fields: lenses, then the redshift x richness cluster categories,
        // then sources.
        std::unique_ptr<radial_cov, decltype(&free_radial_cov)> radial(
            radial_inputs_cov(
                checked_count_cov(a_edges.size()-1, "radial panels"),
                a_edges.data(), nquad,
                              nwindow, 0), &free_radial_cov);
        // Counts formed in 64 bits must fit an int (checked_count_cov).
        const int ncount = checked_count_cov(
          std::uint64_t(cluster.zdist_nbin)*cluster.richness_nbin, "ncount");
        const int nfield = checked_count_cov(
          std::uint64_t(radial->nlens)+ncount+radial->nsource, "nfield");
        const int npair = checked_count_cov(
          std::uint64_t(nfield)*(std::uint64_t(nfield)+1)/2, "npair");
        const int nell = nonlimber_lmax-1;
        cluster_cov_array triangular({npair, nell});
        std::vector<double*> rows(npair);
        for (int pair=0; pair<npair; pair++) {
          rows[pair] = triangular.mutable_data(pair, 0);
        }
        cluster_nonlimber_cov(radial.get(), a_edges.data()[0], nwindow,
            include_rsd ? 1 : 0, nonlimber_lmax, nonlimber_nchi,
            nonlimber_chi_min, rows.data());

        cluster_cov_array ell(nell);
        cluster_cov_array correction({nell, nfield, nfield});
        for (int index=0; index<nell; index++) {
          ell.mutable_data()[index] = index+2.0;
        }

        // Expand the i-major C triangle into a symmetric cube, both halves
        // from the same number.
        int pair = 0;
        for (int first=0; first<nfield; first++) {
          for (int second=first; second<nfield; second++) {
            for (int index=0; index<nell; index++) {
              *correction.mutable_data(index, first, second) =
                  *triangular.data(pair, index);
              *correction.mutable_data(index, second, first) =
                  *triangular.data(pair, index);
            }
            pair++;
          }
        }

        py::dict result;
        result["ell"] = ell;
        result["correction"] = correction;
        return result;
      },
      CLUSTER_NONLIMBER_DOC,
      py::arg("a_edges").noconvert(), py::arg("nquad"), py::arg("nwindow"),
      py::arg("include_rsd"), py::arg("nonlimber_lmax"),
      py::arg("nonlimber_nchi") = 4097,
      py::arg("nonlimber_chi_min") = 1.0e-6);

  // Number-count ingredients of the super-sample covariance (SSC).
  module.def("covariance_counts_shell", &covariance_counts_shell,
      R"doc(Convert selected abundances into count densities and responses.

Arguments (contiguous float64 arrays):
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
      py::arg("distance").noconvert(),
      py::arg("density").noconvert(),
      py::arg("derivative").noconvert(),
      py::arg("area_sr"));
}

} // namespace cosmolike_interface
