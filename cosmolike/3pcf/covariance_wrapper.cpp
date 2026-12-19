#include <algorithm>
#include <pybind11/pybind11.h>
#include "covariance_3pcf.h"
#include <cmath>
#include <cstdlib>
#include <limits>
#include <spdlog/spdlog.h>
#include "covariance_wrapper.hpp"
#include "threepcf_interface.hpp"

namespace cosmolike_interface {

// ---------------------------------------------------------------------------
// Notebook wrappers of the 3PCF covariance kernels. A notebook wrapper
// takes Armadillo-typed inputs (Armadillo is the C++ linear-algebra
// library the interactive bindings use), copies them into buffers it
// owns, calls the C kernel, and returns Armadillo containers.
//
// The wrappers keep no state between calls, so an interactive session
// can slice, move or overwrite its arrays freely between calls. The
// physics lives in covariance_3pcf.h; this file checks shapes, copies
// storage and converts axis order.
//
// GIL means Python's global interpreter lock: only the thread that
// holds it may run Python code or touch a Python object.
// covariance_physical_cpp_3pcf and covariance_halos_cpp_3pcf release
// it only around the C call, and only when the calling thread holds it.
// The C engine then reads owned Armadillo copies, never a Python object.
// ---------------------------------------------------------------------------

// The Gaussian kernel fills one covariance triangle and mirrors it, so
// it requires symmetric field correlations, K_ij = K_ji. This notebook
// check uses the same tolerance as the production check in
// covariance_interface.cpp, which explains the choice:
//
//   |K_ij - K_ji| <= 64 eps max(|K_ij|, |K_ji|),
//
// with eps the machine epsilon (the gap between 1 and the next double).
static bool symmetric_values_3pcf(
    const double first, // K_ij or its zero-separation value
    const double second // K_ji at the same separation
  )
{
  const double scale = std::max(std::abs(first), std::abs(second));
  const double tolerance = 64.0*std::numeric_limits<double>::epsilon();
  return std::abs(first-second) <= tolerance*scale;
}



// Pair correlation K_ij(r) of filtered fields; covariance_3pcf.h
// defines it as a J0 (Bessel, first kind, order zero) transform of
// the filtered angular power. The caller supplies the d ell
// quadrature weights; C inserts the factor ell/(2 pi).
//
// Returns the cube K[field, field, r], unpacked from the C order.
arma::Cube<double> filtered_pair_cpp_3pcf(
    const arma::Col<double>& ell, // [nell], angular multipoles
    const arma::Col<double>& ell_weights, // [nell], d ell weights
    const arma::Col<double>& radius, // [nr], separation in radians
    const arma::Mat<double>& filters, // [field,nell], Fourier filters
    const arma::Cube<double>& power // [field,field,nell], angular power
  )
{
  const int nell = count_3pcf(ell.n_elem, "multipole");
  const int nr = count_3pcf(radius.n_elem, "separation");
  const int nfield = count_3pcf(filters.n_rows, "field");

  // Validation: matching axes, finite entries, then the physical
  // domain (nonnegative multipoles and separations).
  if (!(ell_weights.n_elem == ell.n_elem
        && filters.n_cols == ell.n_elem
        && power.n_rows == filters.n_rows
        && power.n_cols == filters.n_rows
        && power.n_slices == ell.n_elem)) {
    spdlog::critical("3pcf notebook: filtered-pair axes disagree");
    std::exit(1);
  }

  if (!(ell.is_finite()
        && ell_weights.is_finite()
        && radius.is_finite()
        && filters.is_finite()
        && power.is_finite())) {
    spdlog::critical("3pcf notebook: filtered-pair inputs must be finite");
    std::exit(1);
  }

  if (!(0.0 <= ell.min()
        && 0.0 <= radius.min())) {
    spdlog::critical("3pcf notebook: multipoles and separations must be >=0");
    std::exit(1);
  }

  const arma::Col<double> packed_filters = pack_matrix_3pcf(filters);
  const arma::Col<double> packed_power = pack_cube_3pcf(power);
  const size_t field_count = static_cast<size_t>(nfield);
  const size_t radius_count = static_cast<size_t>(nr);
  arma::Col<double> output(checked_product_3pcf(
    {field_count, field_count, radius_count}));

  filtered_pair_3pcf(nfield, nell, nr, ell.memptr(), ell_weights.memptr(),
      radius.memptr(), packed_filters.memptr(), packed_power.memptr(),
      output.memptr());

  if (!(output.is_finite())) {
    spdlog::critical("3pcf notebook: filtered-pair result is not finite");
    std::exit(1);
  }

  return unpack_cube_3pcf(output, nfield, nfield, nr);
}


// Covariance from responses the caller evaluates on common nodes: the C
// kernel forms sum_node w H_row H_column. The caller places the entire
// physical measure in the weights; this wrapper adds no area, abundance
// or distance factor and chooses no halo model.
arma::Mat<double> connected_gram_cpp_3pcf(
    const arma::Mat<double>& responses, // [row,node], halo responses
    const arma::Col<double>& weights // [node], nonnegative weights
  )
{
  const int nrow = count_3pcf(responses.n_rows, "response row");
  const int nnode = count_3pcf(responses.n_cols, "response node");

  if (!(weights.n_elem == responses.n_cols)) {
    spdlog::critical("3pcf notebook: response-node and weight counts must "
      "agree");
    std::exit(1);
  }
  if (!(responses.is_finite()
        && weights.is_finite())) {
    spdlog::critical("3pcf notebook: response inputs must be finite");
    std::exit(1);
  }
  if (!(0.0 <= weights.min())) {
    spdlog::critical("3pcf notebook: Gram weights must be nonnegative");
    std::exit(1);
  }

  const arma::Col<double> packed_responses = pack_matrix_3pcf(responses);
  const size_t row_count = static_cast<size_t>(nrow);
  arma::Col<double> output(checked_product_3pcf(
    {row_count, row_count}));

  connected_gram_3pcf(nrow, nnode, packed_responses.memptr(),
      weights.memptr(), output.memptr());

  if (!(output.is_finite())) {
    spdlog::critical("3pcf notebook: Gram result is not finite");
    std::exit(1);
  }

  return unpack_matrix_3pcf(output, nrow, nrow);
}


// Notebook Gaussian covariance of raw cubic aperture fields. Wick's
// theorem writes a Gaussian six-field expectation as a sum of products
// of pair expectations, the Wick pairings. The C kernel keeps all
// fifteen of them (covariance_3pcf.h counts them by type).
//
// The kernel keeps the self-pair noise terms that a distinct-galaxy
// catalogue estimator drops. This wrapper checks symmetry, packs the
// Armadillo inputs into C order and returns the [row, row] matrix.
arma::Mat<double> gaussian_aperture_covariance_cpp_3pcf(
    const arma::Mat<int>& triplets, // [row,3], field labels
    const arma::Cube<double>& pair, // [field,field,r], correlations
    const arma::Mat<double>& pair_zero, // [field,field], r=0 values
    const arma::Col<double>& radial_weights // [nr], radial window measure
  )
{
  const int nrow = count_3pcf(triplets.n_rows, "triplet");
  const int nfield = count_3pcf(pair.n_rows, "field");
  const int nr = count_3pcf(pair.n_slices, "separation");

  if (!(3 == triplets.n_cols
        && pair.n_cols == pair.n_rows
        && pair_zero.n_rows == pair.n_rows
        && pair_zero.n_cols == pair.n_rows
        && radial_weights.n_elem == pair.n_slices)) {
    spdlog::critical("3pcf notebook: Gaussian covariance axes disagree");
    std::exit(1);
  }
  if (!(pair.is_finite()
        && pair_zero.is_finite()
        && radial_weights.is_finite())) {
    spdlog::critical("3pcf notebook: Gaussian inputs must be finite");
    std::exit(1);
  }
  if (!(0.0 <= radial_weights.min())) {
    spdlog::critical("3pcf notebook: radial window weights must be "
      "nonnegative");
    std::exit(1);
  }

  // Refuse asymmetric correlations before the C call: the kernel
  // mirrors one triangle (see symmetric_values_3pcf above).
  for (int first=0; first<nfield; first++) {
    for (int second=0; second<first; second++) {
      if (!(symmetric_values_3pcf(pair_zero(first, second),
            pair_zero(second, first)))) {
        spdlog::critical("3pcf notebook: pair_zero must be symmetric");
        std::exit(1);
      }
      for (int radial=0; radial<nr; radial++) {
        if (!(symmetric_values_3pcf(pair(first, second, radial),
              pair(second, first, radial)))) {
          spdlog::critical("3pcf notebook: pair must be symmetric");
          std::exit(1);
        }
      }
    }
  }

  const arma::Col<int> packed_triplets = pack_matrix_3pcf(triplets);
  const arma::Col<double> packed_pair = pack_cube_3pcf(pair);
  const arma::Col<double> packed_zero = pack_matrix_3pcf(pair_zero);
  const size_t row_count = static_cast<size_t>(nrow);
  arma::Col<double> output(checked_product_3pcf(
    {row_count, row_count}));

  gaussian_aperture_covariance_3pcf(nfield, nr, nrow,
      packed_triplets.memptr(), packed_pair.memptr(), packed_zero.memptr(),
      radial_weights.memptr(), output.memptr());

  if (!(output.is_finite())) {
    spdlog::critical("3pcf notebook: Gaussian result is not finite");
    std::exit(1);
  }

  return unpack_matrix_3pcf(output, nrow, nrow);
}

// The constructor reads each source pointer only long enough to make
// the Armadillo-owned copy. Once it returns, moving or changing the
// caller's NumPy array cannot change this notebook calculation. The
// noise matrix copies nsource*nsource entries, with nsource the
// model's full source-bin count rather than the field subset this
// request selects, so every off-diagonal source pair survives.
covariance_request_cpp_3pcf::covariance_request_cpp_3pcf(
  const covariance_input_3pcf& input, // validated arrays and scalars
  const int nsource // full physical source count, including unselected bins
) : request(input)
{
  // Each arrays[] entry is {name, {source pointer, element count}}:
  // the name keys the owned copy, and the count sizes it.
  const std::pair<const char*, std::pair<const double*, size_t>> arrays[] = {
    {"ell", {input.ell, (size_t)input.nell}},
    {"dell", {input.dell, (size_t)input.nell}},
    {"window_ell", {input.window_ell, (size_t)input.nwindow}},
    {"window_dell", {input.window_dell, (size_t)input.nwindow}},
    {"phi", {input.phi, (size_t)input.nphi}},
    {"dphi", {input.dphi, (size_t)input.nphi}},
    {"radius", {input.radius, (size_t)input.nr}},
    {"dr", {input.dr, (size_t)input.nr}},
    {"profile_radius", {input.profile_radius, (size_t)input.nprofile}},
    {"k", {input.k, (size_t)input.nk}},
    {"dk", {input.dk, (size_t)input.nk}},
    {"mass", {input.mass, (size_t)input.nmass}},
    {"dmass", {input.dmass, (size_t)input.nmass}},
    // arrays sized by the field, row and source counts
    {"field_radius", {input.field_radius, (size_t)input.nfield}},
    {"theta", {input.theta, (size_t)input.nrow*input.ntheta}},
    {"theta_weight", {input.theta_weight,
        (size_t)input.nrow*input.ntheta}},
    {"noise", {input.noise, (size_t)nsource*nsource}}
  };

  for (const auto& item : arrays) {
    const size_t count = item.second.second;
    arma::Col<double> values(count);
    std::copy_n(item.second.first, count, values.memptr());
    // std::move gives the map entry the column's buffer (tiny ones are
    // copied); map entries never move, so the memptr() pointers stay valid.
    this->real.emplace(item.first, std::move(values));
  }

  // Exact bin edges are optional in finite-band mode. Preserve absence as
  // a null pointer; do not manufacture an annulus from quadrature nodes.
  if (nullptr != input.theta_edges) {
    arma::Col<double> edges(checked_product_3pcf(
      {static_cast<size_t>(input.nrow), 2}));
    std::copy_n(input.theta_edges, edges.n_elem, edges.memptr());
    this->real.emplace("theta_edges", std::move(edges));
    this->request.theta_edges = this->real.at("theta_edges").memptr();
  }

  // The optional halo-variance snapshot holds the mass variance
  // sigma^2(M,z) and its slope d ln sigma / d ln M on fixed (z, M)
  // nodes (covariance_3pcf.h). Its arrays copy like every other
  // input, so the caller may change or discard them at once.
  if (0 < input.nhalo_z) {
    const size_t count = (size_t)input.nhalo_z*input.nmass;
    this->real.emplace("halo_z", arma::Col<double>(input.halo_z,
        input.nhalo_z));
    this->real.emplace("halo_mass", arma::Col<double>(input.halo_mass,
        input.nmass));
    this->real.emplace("halo_sigma2", arma::Col<double>(input.halo_sigma2,
        count));
    this->real.emplace("halo_dlnsigma_dlnm",
      arma::Col<double>(input.halo_dlnsigma_dlnm, count));
    this->request.halo_z = this->real.at("halo_z").memptr();
    this->request.halo_mass = this->real.at("halo_mass").memptr();
    this->request.halo_sigma2 = this->real.at("halo_sigma2").memptr();
    this->request.halo_dlnsigma_dlnm =
        this->real.at("halo_dlnsigma_dlnm").memptr();
  }

  // The integer label arrays copy the same way as the real ones.
  const std::pair<const char*, std::pair<const int*, size_t>> indices[] = {
    {"field_source", {input.field_source, (size_t)input.nfield}},
    {"row_kind", {input.row_kind, (size_t)input.nrow}},
    {"row_fields", {input.row_fields, (size_t)input.nrow*3}}
  };

  for (const auto& item : indices) {
    arma::Col<int> values(item.second.second);
    std::copy_n(item.second.first, item.second.second, values.memptr());
    this->integer.emplace(item.first, std::move(values));
  }

  // Point the C request at the owned copies. The maps hold them for
  // the lifetime of this object, so get() stays valid until then.
  this->request.ell = this->real.at("ell").memptr();
  this->request.dell = this->real.at("dell").memptr();
  this->request.window_ell = this->real.at("window_ell").memptr();
  this->request.window_dell = this->real.at("window_dell").memptr();
  this->request.phi = this->real.at("phi").memptr();
  this->request.dphi = this->real.at("dphi").memptr();
  this->request.radius = this->real.at("radius").memptr();
  this->request.dr = this->real.at("dr").memptr();
  this->request.profile_radius = this->real.at("profile_radius").memptr();
  this->request.k = this->real.at("k").memptr();
  this->request.dk = this->real.at("dk").memptr();
  this->request.mass = this->real.at("mass").memptr();
  this->request.dmass = this->real.at("dmass").memptr();
  this->request.field_radius = this->real.at("field_radius").memptr();
  this->request.theta = this->real.at("theta").memptr();
  this->request.theta_weight = this->real.at("theta_weight").memptr();
  this->request.noise = this->real.at("noise").memptr();

  this->request.field_source = this->integer.at("field_source").memptr();
  this->request.row_kind = this->integer.at("row_kind").memptr();
  this->request.row_fields = this->integer.at("row_fields").memptr();
}


// Borrow the packed C request while this object owns its arrays.
const covariance_input_3pcf& covariance_request_cpp_3pcf::get() const
{
  return this->request;
}


// ---------------------------------------------------------------------------
// Notebook covariance: the mean and the six covariance families.
//
// The C engine writes the terms as one flat [term,row,column] array;
// the loop below unpacks it into a cube indexed (row, column, term).
//
// Parameters:
//   model - borrowed immutable physical tables
//   input - privately owned quadrature arrays
//
// Returns:
//   (mean, terms): mean[nrow], and an arma::Cube indexed
//   (row, column, term) whose six slices are, in order: Gaussian,
//   bispectrum-squared (BB), power times one-halo trispectrum, power
//   times bispectrum, connected one-halo, and the chosen
//   halo-abundance response (covariance_3pcf.h).
// ---------------------------------------------------------------------------
std::pair<arma::Col<double>, arma::Cube<double>> covariance_physical_cpp_3pcf(
  const physics_model_3pcf* model, // borrowed immutable physical tables
  const covariance_request_cpp_3pcf& input // privately owned quadrature arrays
)
{
  const covariance_input_3pcf& request = input.get();
  const size_t n = request.nrow;
  arma::Col<double> mean(n);
  arma::Col<double> packed(checked_product_3pcf({6, n, n}));

  // Build the shared table of the NFW (Navarro-Frenk-White) halo
  // profile while the GIL is still held (covariance_3pcf.h), then
  // release the GIL only for the C engine, which touches no Python
  // object.
  //
  // gil_scoped_release may run only on a thread that holds the lock.
  // PyGILState_Check reports whether this thread does; a C++ caller
  // without the lock leaves release empty and calls C directly.
  covariance_nfw_warmup_3pcf();
  double* mean_data = mean.memptr();
  double* packed_data = packed.memptr();
  {
    // The unique_ptr makes the guard optional: when it holds one, leaving
    // these braces destroys the guard, which takes the GIL back.
    std::unique_ptr<pybind11::gil_scoped_release> release;
    if (PyGILState_Check()) {
      release = std::make_unique<pybind11::gil_scoped_release>();
    }
    covariance_physical_3pcf(model, &request, mean_data, packed_data);
  }

  arma::Cube<double> terms(n, n, 6);
  // The C output is [term,row,column], with columns contiguous. An
  // Armadillo matrix instead stores rows contiguously within a column.
  // Naming all three indices makes the physical term order visible.
  for (size_t term=0; 6 > term; term++) {
    for (size_t row=0; row<n; row++) {
      for (size_t column=0; column<n; column++) {
        terms(row, column, term) = packed[(term*n+row)*n+column];
      }
    }
  }

  // std::move lets the pair use the two Armadillo move constructors.
  return {
      std::move(mean),
      std::move(terms)
  };
}


// ---------------------------------------------------------------------------
// Notebook halo tables on the (z, M) grid.
//
// Parameters:
//   model     - read-only cosmology
//   input     - owned halo quadratures
//   z         - redshift grid
//   k_profile - nonnegative h/Mpc profile wavenumbers
//
// Returns:
//   five flat C-order columns: sigma2 (the mass variance), dndm (the
//   halo abundance), bias and concentration, each flattened [z,M],
//   and then the normalized NFW profile u, flattened [z,M,k].
// ---------------------------------------------------------------------------
covariance_halo_tables_cpp_3pcf covariance_halos_cpp_3pcf(
  const physics_model_3pcf* model, // read-only cosmology
  const covariance_request_cpp_3pcf& input, // owned halo quadratures
  const arma::Col<double>& z, // redshifts
  const arma::Col<double>& k_profile // nonnegative h/Mpc profile nodes
)
{
  const covariance_input_3pcf& request = input.get();
  const size_t mass_count = static_cast<size_t>(request.nmass);
  const size_t redshift_count = static_cast<size_t>(z.n_elem);
  const size_t count = checked_product_3pcf({redshift_count, mass_count});

  covariance_halo_tables_cpp_3pcf result(count, k_profile.n_elem);

  // Same GIL pattern as covariance_physical_cpp_3pcf above.
  covariance_nfw_warmup_3pcf();
  const int nz = (int)z.n_elem;
  const int nk = (int)k_profile.n_elem;
  const double* z_data = z.memptr();
  const double* k_data = k_profile.memptr();
  double* sigma2_data = result.sigma2.memptr();
  double* dndm_data = result.dndm.memptr();
  double* bias_data = result.bias.memptr();
  double* concentration_data = result.concentration.memptr();
  double* profile_data = result.profile.memptr();
  {
    std::unique_ptr<pybind11::gil_scoped_release> release;
    if (PyGILState_Check()) {
      release = std::make_unique<pybind11::gil_scoped_release>();
    }
    covariance_halos_3pcf(model, &request, nz, z_data, nk, k_data,
      sigma2_data, dndm_data, bias_data, concentration_data, profile_data);
  }

  return result;
}



}
