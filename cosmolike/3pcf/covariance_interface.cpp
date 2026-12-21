#include <climits>
#include <algorithm>
#include <pybind11/stl.h>
#include "cosmolike/basics.h"
#include "threepcf_interface.hpp"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>
#include <pybind11/numpy.h>
#include <spdlog/spdlog.h>
#include "physics_interface.hpp"
#include "covariance_3pcf.h"
#include "covariance_wrapper.hpp"

namespace py = pybind11;
namespace cosmolike_interface {

// ---------------------------------------------------------------------------
// Pybind adapters for the 3PCF covariance: Python dictionaries in,
// validated C-kernel calls out. pybind11 is the library that binds
// these C++ functions into Python.
//
//   Python dict of NumPy arrays and scalars
//     -> covariance_arguments (type, shape and domain checks)
//     -> covariance_input_3pcf (documented in covariance_3pcf.h)
//     -> covariance_physical_3pcf / covariance_halos_3pcf (the C
//        kernels)
//
// Each compute binding registers twice, with one input convention per
// submodule:
//
// - production borrows: it takes a view (an array object that shares
//   the caller's memory), so the caller must pass contiguous C-order
//   float64/int32 arrays. A Python reference keeps each buffer alive
//   for the length of the call.
// - notebook copies: it accepts sliced or strided arrays and writes
//   each one into a private buffer. The notebook request keeps owned
//   Armadillo copies while the C kernels run.
//
// The two input builders, shape_noise and covariance_inputs, register
// once on the parent module and always copy: they assemble the
// dictionary the compute bindings consume. Neither adapter changes a
// physical equation, adds a halo term, or performs a numerical
// integral.
//
// Terms this file uses:
//   GIL   - Python's global interpreter lock: only the thread that
//           holds it may run Python code or touch a Python object.
//           The production route keeps it while the physical-covariance
//           and halo-table engines read borrowed arrays, so no other
//           Python thread can change them. The notebook twins release
//           it around the C call: their inputs are owned copies.
//   CARMA - the library that converts Armadillo matrices and cubes
//           into NumPy arrays; the notebook twins return through it.
//
// Field labels name (source bin, aperture radius) pairs. Row labels
// name observables built from two or three such fields. Keeping these
// two indices separate prevents a reader from mistaking a source-noise
// matrix for a covariance matrix between measurement rows.
// ---------------------------------------------------------------------------



// The Gaussian kernel reflects one covariance triangle across the
// diagonal, which assumes K_ij = K_ji. This check accepts only
// rounding-scale differences relative to the entries themselves; an
// absolute tolerance of order one would hide real asymmetry in small
// correlations.
//
// Why 64 machine epsilons: the caller typically builds K_ij and K_ji
// by two separate floating-point sums (filtered_pair evaluates every
// ordered pair independently), so the two orderings can disagree by a
// few dozen roundings even for an exactly symmetric model. The factor
// 64 leaves that accumulation headroom while still rejecting genuine
// asymmetry, which enters at a far larger scale.
static bool symmetric_values_3pcf(
    const double first, // K_ij at a fixed separation
    const double second // K_ji at that separation
  )
{
  const double scale = std::max(std::abs(first), std::abs(second));
  const double tolerance = 64.0*std::numeric_limits<double>::epsilon();
  return std::abs(first-second) <= tolerance*scale;
}



// ---------------------------------------------------------------------------
// Filtered pair correlation of two fields. The C kernel evaluates
//
//   K_ij(r) = integral dell ell/(2 pi) U_i(ell) U_j(ell) P_ij(ell)
//             J0(ell r),
//
// where ell is the angular multipole, U_i is the Fourier filter of
// field i, P_ij is the angular power spectrum of fields i and j, r is
// the separation in radians and J0 is the cylindrical Bessel function
// of the first kind and order zero. The caller supplies the d ell
// quadrature weights; the kernel inserts the factor ell J0(ell r) and
// the 1/(2 pi).
// ---------------------------------------------------------------------------
static array_3pcf filtered_pair_production_3pcf(
    const array_3pcf& ell, // [nell], nonnegative multipoles
    const array_3pcf& ell_weights, // [nell], d ell quadrature weights
    const array_3pcf& radius, // [nr], nonnegative radians
    const array_3pcf& filters, // [field,nell], Fourier filter values
    const array_3pcf& power // [field,field,nell], angular power
  )
{
  rank_3pcf(ell, 1, "ell");
  rank_3pcf(ell_weights, 1, "ell_weights");
  rank_3pcf(radius, 1, "r");
  rank_3pcf(filters, 2, "filters");
  rank_3pcf(power, 3, "power");

  if (!(ell_weights.size() == ell.size()
        && filters.shape(1) == ell.size()
        && power.shape(0) == filters.shape(0)
        && power.shape(1) == filters.shape(0)
        && power.shape(2) == ell.size())) {
    spdlog::critical("3pcf interface: filtered-pair axes disagree");
    std::exit(1);
  }

  finite_3pcf(ell, "ell");
  finite_3pcf(ell_weights, "ell_weights");
  finite_3pcf(radius, "r");
  finite_3pcf(filters, "filters");
  finite_3pcf(power, "power");

  lower_bound_3pcf(ell, false, "ell");
  lower_bound_3pcf(radius, false, "r");

  const int nfield = static_cast<int>(filters.shape(0));
  const int nell = static_cast<int>(ell.size());
  const int nr = static_cast<int>(radius.size());

  array_3pcf output({nfield, nfield, nr});
  filtered_pair_3pcf(nfield, nell, nr, ell.data(), ell_weights.data(),
      radius.data(), filters.data(), power.data(), output.mutable_data());

  finite_3pcf(output, "filtered-pair result");

  return output;
}


// ---------------------------------------------------------------------------
// Weighted contraction of connected responses that the caller evaluates
// on common quadrature nodes:
//
//   out[row, column] = sum_node weights[node] responses[row, node]
//                      responses[column, node].
//
// The caller places the entire physical measure, any survey-area factor
// included, in the weights; the kernel adds nothing of its own.
// ---------------------------------------------------------------------------
static array_3pcf connected_gram_production_3pcf(
    const array_3pcf& responses, // [row,node], caller's halo responses
    const array_3pcf& weights // [node], nonnegative integration measure
  )
{
  rank_3pcf(responses, 2, "responses");
  rank_3pcf(weights, 1, "weights");

  if (!(responses.shape(1) == weights.size())) {
    spdlog::critical("3pcf interface: response-node and weight counts must "
      "agree");
    std::exit(1);
  }

  finite_3pcf(responses, "responses");
  finite_3pcf(weights, "weights");

  lower_bound_3pcf(weights, false, "weights");

  const int nrow = static_cast<int>(responses.shape(0));
  const int nnode = static_cast<int>(weights.size());

  array_3pcf output({nrow, nrow});
  connected_gram_3pcf(nrow, nnode, responses.data(), weights.data(),
      output.mutable_data());

  finite_3pcf(output, "Gram result");

  return output;
}


// ---------------------------------------------------------------------------
// Gaussian covariance of raw cubic aperture fields. For Gaussian
// fields, Wick's theorem splits the expectation of a product of six
// fields into products of pair expectations; these splittings are the
// Wick pairings.
//
// The C kernel keeps all fifteen pairings (covariance_3pcf.h), the
// pairs joining two fields at the same aperture center included. A
// catalogue estimator over distinct galaxies drops those self-pair
// noise terms; this kernel does not subtract them.
// ---------------------------------------------------------------------------
static array_3pcf gaussian_covariance_production_3pcf(
    const int_array_3pcf& triplets, // [row,3], zero-based field labels
    const array_3pcf& pair, // [field,field,r], symmetric correlations
    const array_3pcf& pair_zero, // [field,field], zero-separation values
    const array_3pcf& radial_weights // [nr], nonnegative window measure
  )
{
  rank_3pcf(triplets, 2, "triplets");
  rank_3pcf(pair, 3, "pair");
  rank_3pcf(pair_zero, 2, "pair_zero");
  rank_3pcf(radial_weights, 1, "radial_weights");
  aligned_3pcf(triplets, alignof(int), "triplets");

  if (!(3 == triplets.shape(1)
        && pair.shape(0) == pair.shape(1)
        && pair_zero.shape(0) == pair.shape(0)
        && pair_zero.shape(1) == pair.shape(0)
        && radial_weights.size() == pair.shape(2))) {
    spdlog::critical("3pcf interface: Gaussian covariance axes disagree");
    std::exit(1);
  }

  finite_3pcf(pair, "pair");
  finite_3pcf(pair_zero, "pair_zero");
  finite_3pcf(radial_weights, "radial_weights");

  lower_bound_3pcf(radial_weights, false, "radial_weights");

  const int nfield = static_cast<int>(pair.shape(0));
  const int nr = static_cast<int>(pair.shape(2));
  const int nrow = static_cast<int>(triplets.shape(0));

  // The C loop fills one covariance triangle and reflects it. That is
  // the same Gaussian covariance only for symmetric field correlations.
  for (int first=0; first<nfield; first++) {
    for (int second=0; second<first; second++) {
      if (!(symmetric_values_3pcf(*pair_zero.data(first, second),
            *pair_zero.data(second, first)))) {
        spdlog::critical("3pcf interface: pair_zero must be symmetric");
        std::exit(1);
      }
      for (int radial=0; radial<nr; radial++) {
        if (!(symmetric_values_3pcf(*pair.data(first, second, radial),
              *pair.data(second, first, radial)))) {
          spdlog::critical("3pcf interface: pair must be symmetric");
          std::exit(1);
        }
      }
    }
  }

  array_3pcf output({nrow, nrow});
  gaussian_aperture_covariance_3pcf(nfield, nr, nrow, triplets.data(),
      pair.data(), pair_zero.data(), radial_weights.data(),
      output.mutable_data());

  finite_3pcf(output, "Gaussian result");

  return output;
}


// ============================================================================
// [SECTION] VALIDATION HELPERS
// ============================================================================


// Stop when any element is not finite: a NaN or infinity in an input
// or output marks a broken calculation, never valid physics.
template <int Flags>
static void covariance_finite(
  const py::array_t<double, Flags>& array // real finite input or output
)
{
  for (py::ssize_t index=0; index<array.size(); index++) {
    if (!(std::isfinite(array.data()[index]))) {
      spdlog::critical("3pcf covariance interface: nonfinite numerical "
        "input or output");
      std::exit(1);
    }
  }
}



// ============================================================================
// [SECTION] ARGUMENT PARSING
// ============================================================================

// ---------------------------------------------------------------------------
// covariance_arguments: the validated inputs of one covariance call.
//
// The constructor reads the Python dictionary once, and the object
// then owns every validated view or copy. The raw pointers inside its
// public covariance_input_3pcf member (covariance_3pcf.h documents its
// fields) point into those owned arrays, so the struct stays valid
// exactly as long as this object lives.
//
// validate() checks every physical and numerical domain before any
// expensive C calculation starts.
// ---------------------------------------------------------------------------
class covariance_arguments {
 public:
  covariance_input_3pcf input = {}; // pointers into real/integer below
  int nsource = 0;                  // source-bin count of the model
  // owned real-valued views/copies, keyed by dictionary name
  std::map<std::string, py::array_t<double, py::array::c_style>> real;
  // owned integer views/copies, keyed by dictionary name
  std::map<std::string, py::array_t<int, py::array::c_style>> integer;

  covariance_arguments(
    const physics_model_3pcf* model,  // immutable physical model retained for this call
    const py::dict& values, // named input arrays and scalar settings
    const bool notebook  // true copies notebook inputs; false borrows production arrays
  )
  {
    // --- 1. KEY SETS ---
    // The sets below name every key the dictionary may carry, by type
    // and rank. real_vectors and real_matrices hold float64 arrays;
    // integer_vectors hold int32; scalars are plain Python numbers.
    // The loop handles theta_edges (optional [nrow,2] real matrix) and
    // row_fields ([nrow,3] integer matrix) by name.
    const std::set<std::string> real_vectors = {
      "ell", "dell", "window_ell", "window_dell", "phi", "dphi",
      "radius", "dr", "profile_radius", "k", "dk", "mass", "dmass",
      "field_radius"
    };
    const std::set<std::string> real_matrices = {
      "theta", "theta_weight", "noise"
    };

    // The optional halo-variance snapshot (section 5 below).
    const std::set<std::string> variance_vectors = {
      "halo_z", "halo_mass"
    };
    const std::set<std::string> variance_matrices = {
      "halo_sigma2", "halo_dlnsigma_dlnm"
    };

    const std::set<std::string> integer_vectors = {
      "field_source", "row_kind"
    };
    const std::set<std::string> scalars = {
      "area", "center_window", "large_area", "estimator", "ia_model",
      "noise_mode",
      "st_a", "st_p", "st_norm", "delta_c", "collapse_model",
      "profile_upsample",
      "concentration_a",
      "concentration_b", "concentration_c", "concentration_pivot",
      "baryon_strength", "halo_reference_rho"
    };

    // --- 2. PARSING LOOP ---
    // Walk the dictionary once. Every key must belong to one of the
    // sets above; an unknown key stops the run, so a typo cannot
    // silently leave a default in place. Array values become owned
    // views or copies, and every real array must be finite.
    for (const auto& item : values) {
      if (!(py::isinstance<py::str>(item.first))) {
        spdlog::critical("3pcf covariance interface: input dictionary keys "
          "must be strings");
        std::exit(1);
      }
      const std::string name = py::cast<std::string>(item.first);

      // Real arrays: real_vectors and variance_vectors are rank 1;
      // real_matrices, variance_matrices and theta_edges are rank 2.
      if (real_vectors.count(name)
          || real_matrices.count(name)
          || variance_vectors.count(name)
          || variance_matrices.count(name)
          || name == "theta_edges") {
        const bool is_vector = real_vectors.count(name)
          || variance_vectors.count(name);
        const int rank = is_vector ? 1 : 2;
        py::array_t<double, py::array::c_style> array =
            input_array_3pcf<double>(item.second, rank, notebook);
        covariance_finite(array);
        // emplace inserts (name, array); std::move passes the Python reference
        // on without a reference-count change and leaves array null.
        this->real.emplace(name, std::move(array));
      } else if (integer_vectors.count(name) || name == "row_fields") {
        // Integer arrays: row_fields is the one rank-2 entry.
        const int rank = name == "row_fields" ? 2 : 1;
        py::array_t<int, py::array::c_style> array =
            input_array_3pcf<int>(item.second, rank, notebook);
        this->integer.emplace(name, std::move(array));
      } else {
        // Scalars are read later (sections 5 and 7); here the name is
        // only checked against the known set.
        if (!(0 != scalars.count(name))) {
          spdlog::critical("3pcf covariance interface: unknown covariance "
            "dictionary key");
          std::exit(1);
        }
      }
    }

    // --- 3. REQUIRED KEYS ---
    // Every key of real_vectors and real_matrices is required;
    // theta_edges and the five halo-variance keys (section 5 below) are
    // optional. The survey area has no sensible default.
    for (const auto& name : real_vectors) {
      if (!(0 != this->real.count(name))) {
        spdlog::critical("3pcf covariance interface: missing real input "
          "vector");
        std::exit(1);
      }
    }
    for (const auto& name : real_matrices) {
      if (!(0 != this->real.count(name))) {
        spdlog::critical("3pcf covariance interface: missing real input "
          "matrix");
        std::exit(1);
      }
    }

    for (const auto& name : integer_vectors) {
      if (!(0 != this->integer.count(name))) {
        spdlog::critical("3pcf covariance interface: missing integer vector");
        std::exit(1);
      }
    }
    if (!(0 != this->integer.count("row_fields"))) {
      spdlog::critical("3pcf covariance interface: missing row_fields matrix");
      std::exit(1);
    }

    if (!(values.contains("area"))) {
      spdlog::critical("3pcf covariance interface: survey area is required");
      std::exit(1);
    }

    // --- 4. SOURCE COUNT FROM THE MODEL ---
    // physics_radial_3pcf returns every radial table of the prepared
    // model, but this adapter keeps only the source-bin count nsource,
    // which sizes the noise matrix below. The C engine reads the same
    // tables directly from the model during the calculation.
    int nlos;
    const double* z;
    const double* chi;
    const double* dchi;
    const double* lens;
    const double* shape;
    physics_radial_3pcf(model, &this->nsource, &nlos, &z, &chi, &dchi, &lens,
        &shape);

    // --- 5. SIZES AND SHAPES ---
    // Each grid size comes from its node array. The weight array of
    // every quadrature must match its nodes, and the labeled matrices
    // must match the field, row and source counts.
    this->input.nell = this->vector_length("ell");
    this->input.nwindow = this->vector_length("window_ell");
    this->input.nphi = this->vector_length("phi");
    this->input.nr = this->vector_length("radius");
    this->input.nprofile = this->vector_length("profile_radius");
    this->input.nk = this->vector_length("k");
    this->input.nmass = this->vector_length("mass");
    this->input.nfield = this->vector_length("field_radius");
    this->input.nrow = static_cast<int>(this->integer.at("row_kind").size());
    this->input.ntheta = static_cast<int>(this->real.at("theta").shape(1));

    this->equal_length("dell", this->input.nell);
    this->equal_length("window_dell", this->input.nwindow);
    this->equal_length("dphi", this->input.nphi);
    this->equal_length("dr", this->input.nr);
    this->equal_length("dk", this->input.nk);
    this->equal_length("dmass", this->input.nmass);

    const auto& field_source = this->integer.at("field_source");
    if (field_source.size() != this->input.nfield) {
      spdlog::critical("3pcf covariance interface: field_source and "
        "field_radius lengths disagree");
      std::exit(1);
    }
    const auto& row_fields = this->integer.at("row_fields");
    const py::ssize_t nrows = row_fields.shape(0);
    if (nrows != this->input.nrow || 3 != row_fields.shape(1)) {
      spdlog::critical("3pcf covariance interface: row_fields must have "
        "shape [nrow,3]");
      std::exit(1);
    }

    this->matrix_shape("theta", this->input.nrow, this->input.ntheta);
    this->matrix_shape("theta_weight", this->input.nrow, this->input.ntheta);
    this->matrix_shape("noise", this->nsource, this->nsource);

    if (this->real.count("theta_edges")) {
      this->matrix_shape("theta_edges", this->input.nrow, 2);
      this->input.theta_edges = this->real.at("theta_edges").data();
    }

    // An optional snapshot supplies the halo mass variance
    // sigma^2(M,z): the variance of the linear density field smoothed
    // on the scale that encloses the mass M. It also carries the slope
    // d ln sigma / d ln M and the density that defines those radii.
    //
    // Its five keys must arrive together or not at all. The snapshot
    // keeps its own mass axis although mass already appears above: the
    // C consumer compares the two before it uses these values.
    const char* variance_names[5] = {"halo_z", "halo_mass",
      "halo_sigma2", "halo_dlnsigma_dlnm", "halo_reference_rho"};
    int variance_keys = 0;
    for (const char* name : variance_names) {
      variance_keys += values.contains(name) ? 1 : 0;
    }

    if (0 != variance_keys
        && 5 != variance_keys) {
      spdlog::critical("3pcf covariance interface: supply halo_z, "
        "halo_mass, halo_sigma2, halo_dlnsigma_dlnm and "
        "halo_reference_rho together");
      std::exit(1);
    }

    // With the full snapshot present, check its shapes against the mass
    // grid, then point the C struct at its tables.
    if (5 == variance_keys) {
      this->input.nhalo_z = this->vector_length("halo_z");
      this->equal_length("halo_mass", this->input.nmass);
      this->matrix_shape("halo_sigma2", this->input.nhalo_z, this->input.nmass);
      this->matrix_shape("halo_dlnsigma_dlnm", this->input.nhalo_z,
          this->input.nmass);
      this->input.halo_z = this->real.at("halo_z").data();
      this->input.halo_mass = this->real.at("halo_mass").data();
      this->input.halo_sigma2 = this->real.at("halo_sigma2").data();
      this->input.halo_dlnsigma_dlnm =
          this->real.at("halo_dlnsigma_dlnm").data();

      this->input.halo_reference_rho =
          py::cast<double>(values["halo_reference_rho"]);
      if (!std::isfinite(this->input.halo_reference_rho)
          || 0.0 >= this->input.halo_reference_rho) {
        spdlog::critical("3pcf covariance interface: halo_reference_rho "
          "must be finite and positive");
        std::exit(1);
      }
    }

    // --- 6. POINTER WIRING ---
    // Point the C struct at the owned buffers. From here on the C
    // kernels read these arrays through covariance_input_3pcf; the
    // maps above keep them alive.
    this->input.ell = this->real.at("ell").data();
    this->input.dell = this->real.at("dell").data();
    this->input.window_ell = this->real.at("window_ell").data();
    this->input.window_dell = this->real.at("window_dell").data();
    this->input.phi = this->real.at("phi").data();
    this->input.dphi = this->real.at("dphi").data();
    this->input.radius = this->real.at("radius").data();
    this->input.dr = this->real.at("dr").data();
    this->input.profile_radius = this->real.at("profile_radius").data();
    this->input.k = this->real.at("k").data();
    this->input.dk = this->real.at("dk").data();
    this->input.mass = this->real.at("mass").data();
    this->input.dmass = this->real.at("dmass").data();

    this->input.field_source = this->integer.at("field_source").data();
    this->input.field_radius = this->real.at("field_radius").data();
    this->input.row_kind = this->integer.at("row_kind").data();
    this->input.row_fields = this->integer.at("row_fields").data();
    this->input.theta = this->real.at("theta").data();
    this->input.theta_weight = this->real.at("theta_weight").data();
    this->input.noise = this->real.at("noise").data();

    // --- 7. SCALARS AND MODEL SWITCHES ---
    // area must come from the caller (checked above); every other
    // scalar falls back to its documented default when the key is
    // absent.
    this->input.area = scalar(values, "area", 0.0);
    this->input.center_window = integer_scalar(values, "center_window", 1);
    this->input.large_area = integer_scalar(values, "large_area", 0);

    // estimator selects how the aperture statistics are measured. The
    // compiled covariance codes only the full-filter estimator
    // (estimator = 0), which averages complete filtered maps over
    // aperture centers.
    //
    // A finite side-angle-side (SAS) estimator instead selects finite
    // triangle configurations. Its covariance is not implemented, so
    // validate() refuses every other value.
    this->input.estimator = integer_scalar(values, "estimator", 0);
    this->input.ia_model = integer_scalar(values, "ia_model", 0);
    this->input.noise_mode = integer_scalar(values, "noise_mode", 0);

    // Halo mass function defaults of the ellipsoidal-collapse model of
    // Sheth & Tormen (1999), arXiv:astro-ph/9901122:
    //
    //   st_a    = 0.707  - rescales the peak height
    //   st_p    = 0.3    - shapes the low-mass tail
    //   st_norm = 0.3222 - makes the multiplicity function integrate
    //                      to one, so that all mass sits in halos
    //   delta_c = 1.686  - spherical-collapse overdensity threshold
    this->input.st_a = scalar(values, "st_a", 0.707);
    this->input.st_p = scalar(values, "st_p", 0.3);
    this->input.st_norm = scalar(values, "st_norm", 0.3222);
    this->input.delta_c = scalar(values, "delta_c", 1.686);
    this->input.collapse_model = integer_scalar(values, "collapse_model", 0);
    this->input.profile_upsample = integer_scalar(values, "profile_upsample",
        8);

    // Concentration-mass relation for M200m halos of Duffy et al.
    // (2008), arXiv:0804.2486 (full-sample fit), with the pivot mass
    // M_pivot = 2.0e12 Msun/h:
    //
    //   c = 10.14 (M/M_pivot)^-0.081 (1+z)^-1.01.
    this->input.concentration_a = scalar(values, "concentration_a", 10.14);
    this->input.concentration_b = scalar(values, "concentration_b", -0.081);
    this->input.concentration_c = scalar(values, "concentration_c", -1.01);
    this->input.concentration_pivot = scalar(values, "concentration_pivot",
        2.0e12);
    this->input.baryon_strength = scalar(values, "baryon_strength", 0.0);

    this->validate();
  }

 private:
  // Length of an owned real vector, as the C struct's int size.
  int vector_length(
    const char* name // dictionary key or array label checked here
  ) const
  {
    return static_cast<int>(this->real.at(name).size());
  }

  // A quadrature's weight array must be exactly as long as its node array.
  void equal_length(
    const char* name, // dictionary key or array label checked here
    const int expected // required array length
  ) const
  {
    if (!(this->vector_length(name) == expected)) {
      spdlog::critical("3pcf covariance interface: integration nodes and "
        "weights have different lengths");
      std::exit(1);
    }
  }

  // A labeled matrix must have the row and column counts its labels promise.
  void matrix_shape(
    const char* name, // dictionary key or array label checked here
    const int rows, // required first-axis length
    const int columns // required second-axis length
  ) const
  {
    const auto& values = this->real.at(name);
    if (!(values.shape(0) == rows && values.shape(1) == columns)) {
      spdlog::critical("3pcf covariance interface: matrix shape disagrees "
        "with physical labels");
      std::exit(1);
    }
  }

  // Real scalar with a default: an absent key falls back, a present
  // key must be a finite number.
  static double scalar(
    const py::dict& values, // named input arrays and scalar settings
    const char* name, // dictionary key or array label checked here
    const double fallback // default value when the dictionary omits this key
  )
  {
    const double result = values.contains(name)
      ? py::cast<double>(values[name]) : fallback;
    if (!(std::isfinite(result))) {
      spdlog::critical("3pcf covariance interface: scalar input is nonfinite");
      std::exit(1);
    }
    return result;
  }

  // Integer model switch with a default. Only Python integers pass:
  // a float here would hide a mis-set discrete switch. A Python bool is
  // an int, so True and False also pass, as 1 and 0; this suits the
  // on/off switches center_window and large_area.
  static int integer_scalar(
    const py::dict& values, // named input arrays and scalar settings
    const char* name, // dictionary key or array label checked here
    const int fallback // default value when the dictionary omits this key
  )
  {
    if (!values.contains(name)) {
      return fallback;
    }
    if (!(py::isinstance<py::int_>(values[name]))) {
      spdlog::critical("3pcf covariance interface: discrete model settings "
        "must be Python integers");
      std::exit(1);
    }
    return py::cast<int>(values[name]);
  }

  // Every node grid must increase strictly, from a nonnegative (or,
  // when strictly_positive, a positive) lower bound.
  static void increasing(
    const double* values, // integration nodes checked in their stored order
    const int count, // number of entries in the supplied array
    const bool strictly_positive  // require positive nodes instead of allowing zero
  )
  {
    for (int index=0; index<count; index++) {
      if (!(strictly_positive ? 0.0 < values[index]
            : 0.0 <= values[index])) {
        spdlog::critical("3pcf covariance interface: grid has an invalid "
          "lower bound");
        std::exit(1);
      }
      if (!(0 == index || values[index] > values[index - 1])) {
        spdlog::critical("3pcf covariance interface: integration grid must "
          "be strictly increasing");
        std::exit(1);
      }
    }
  }

  // Quadrature weights must be strictly positive.
  static void positive(
    const double* values, // integration weights that must be positive
    const int count // number of entries in the supplied array
  )
  {
    for (int index=0; index<count; index++) {
      if (!(0.0 < values[index])) {
        spdlog::critical("3pcf covariance interface: integration weights "
          "must be positive");
        std::exit(1);
      }
    }
  }

  // Physical and numerical domain checks, run once at the end of the
  // constructor. The order follows the input struct: grids, weights,
  // angular closure, model switches, field labels, observable rows,
  // and the noise matrix last.
  void validate() const
  {
    increasing(this->input.ell, this->input.nell, true);
    increasing(this->input.window_ell, this->input.nwindow, true);
    increasing(this->input.phi, this->input.nphi, false);
    increasing(this->input.radius, this->input.nr, false);
    increasing(this->input.profile_radius, this->input.nprofile, false);
    increasing(this->input.k, this->input.nk, true);
    increasing(this->input.mass, this->input.nmass, true);

    positive(this->input.dell, this->input.nell);
    positive(this->input.window_dell, this->input.nwindow);
    positive(this->input.dphi, this->input.nphi);
    positive(this->input.dr, this->input.nr);
    positive(this->input.dk, this->input.nk);
    positive(this->input.dmass, this->input.nmass);

    if (!(3 <= this->input.nprofile &&
          0.0 == this->input.profile_radius[0])) {
      spdlog::critical("3pcf covariance interface: profile_radius needs at "
        "least three nodes and must start at zero");
      std::exit(1);
    }
    if (!(1 <= this->input.profile_upsample
          && this->input.nprofile - 1 <= (INT_MAX -
              1)/this->input.profile_upsample)) {
      spdlog::critical("3pcf covariance interface: profile upsampling count "
        "is invalid or overflows");
      std::exit(1);
    }
    if (!(2.0*arma::datum::pi >= this->input.phi[this->input.nphi - 1])) {
      spdlog::critical("3pcf covariance interface: relative angle lies "
        "outside [0,2pi]");
      std::exit(1);
    }

    // The relative-angle weights must close the full circle: their sum
    // is the measure of [0,2pi]. The 1.0e-10 tolerance absorbs the
    // roundoff of summing many weights while rejecting a genuinely
    // truncated angular range.
    double angle_measure = 0.0;
    for (int index=0; index<this->input.nphi; index++) {
      angle_measure += this->input.dphi[index];
    }
    if (!(1.0e-10 > std::abs(angle_measure - 2.0*arma::datum::pi))) {
      spdlog::critical("3pcf covariance interface: relative-angle "
        "quadrature weights must sum to 2pi");
      std::exit(1);
    }

    // Survey footprint: a solid angle in steradians, the shape of the
    // survey window (circle or square of that area) and the large-area
    // switch.
    if (!(0.0 < this->input.area &&
          4.0*arma::datum::pi >= this->input.area)) {
      spdlog::critical("3pcf covariance interface: survey solid angle must "
        "lie in (0,4pi]");
      std::exit(1);
    }
    if (!(1 == this->input.center_window ||
          2 == this->input.center_window)) {
      spdlog::critical("3pcf covariance interface: center_window must be 1 "
        "(circle) or 2 (square)");
      std::exit(1);
    }
    if (!(0 == this->input.large_area ||
          1 == this->input.large_area)) {
      spdlog::critical("3pcf covariance interface: large_area must be zero "
        "or one");
      std::exit(1);
    }

    // Model switches. Only the full-filter estimator with pure
    // gravitational lensing (no intrinsic alignment) is coded, and the
    // analytic xi noise needs the large-area limit and the bin edges.
    if (!(0 == this->input.estimator && 0 == this->input.ia_model)) {
      spdlog::critical("3pcf covariance interface: only full-filter map "
        "products with gravitational covariance exist");
      std::exit(1);
    }
    if (!(0 == this->input.noise_mode || 1 == this->input.noise_mode)) {
      spdlog::critical("3pcf covariance interface: noise_mode must be "
        "finite-band (0) or uniform-area xi noise (1)");
      std::exit(1);
    }
    if (!(0 == this->input.noise_mode
          || (1 == this->input.large_area && nullptr !=
              this->input.theta_edges))) {
      spdlog::critical("3pcf covariance interface: analytic xi noise "
        "requires large_area=1 and theta_edges[nrow,2]");
      std::exit(1);
    }

    // Halo prescription: the Sheth-Tormen and concentration parameters
    // must keep the mass function and the profiles physical.
    if (!(0.0 < this->input.st_a && 0.0 <= this->input.st_p
          && 0.0 < this->input.st_norm && 0.0 < this->input.delta_c
          && 0.0 < this->input.concentration_a && 0.0 <
              this->input.concentration_pivot)) {
      spdlog::critical("3pcf covariance interface: invalid halo prescription");
      std::exit(1);
    }
    if (!(0 == this->input.collapse_model ||
          1 == this->input.collapse_model)) {
      spdlog::critical("3pcf covariance interface: collapse_model must "
        "select constant (0) or evolving (1) threshold");
      std::exit(1);
    }

    // Field labels: a valid source bin and a nonnegative aperture
    // radius (zero marks a bare shear leg of a xi row).
    for (int field=0; field<this->input.nfield; field++) {
      if (!(0 <= this->input.field_source[field]
            && this->input.field_source[field] < this->nsource)) {
        spdlog::critical("3pcf covariance interface: field source index is "
          "out of range");
        std::exit(1);
      }
      if (!(0.0 <= this->input.field_radius[field])) {
        spdlog::critical("3pcf covariance interface: field aperture radius "
          "must be nonnegative");
        std::exit(1);
      }
    }

    // Observable rows (0 = Map2, 1 = Map3, 2 = xi+, 3 = xi-). A Map3
    // row has three legs, the others two; Map legs need a positive
    // filter radius and xi legs the bare shear field. largest_theta
    // feeds the profile-coverage check after the loop.
    double largest_theta = 0.0;
    for (int row=0; row<this->input.nrow; row++) {
      const int kind = this->input.row_kind[row];
      if (!(0 <= kind && 3 >= kind)) {
        spdlog::critical("3pcf covariance interface: unknown observable row "
          "kind");
        std::exit(1);
      }

      const int legs = 1 == kind ? 3 : 2;
      for (int leg=0; leg<legs; leg++) {
        const int field = this->input.row_fields[static_cast<size_t>(row)*3 +
            leg];
        if (!(0 <= field && field < this->input.nfield)) {
          spdlog::critical("3pcf covariance interface: observable field "
            "index is out of range");
          std::exit(1);
        }
        if (!(2 > kind ? 0.0 < this->input.field_radius[field]
              : 0.0 == this->input.field_radius[field])) {
          spdlog::critical("3pcf covariance interface: Map rows need "
            "positive filters and xi rows need bare shear "
            "legs");
          std::exit(1);
        }
      }

      // A xi row: analytic noise requires every separation node inside
      // the row's declared bin; the bin-average weights are checked in
      // every noise mode.
      if (2 <= kind) {
        if (1 == this->input.noise_mode) {
          const double lower =
              this->input.theta_edges[static_cast<size_t>(row)*2];
          const double upper = this->input.theta_edges[
            static_cast<size_t>(row)*2 + 1];
          if (!(0.0 < lower && upper > lower)) {
            spdlog::critical("3pcf covariance interface: analytic xi noise "
              "needs positive ordered bin edges");
            std::exit(1);
          }

          for (int node=0; node<this->input.ntheta; node++) {
            const double theta = this->input.theta[
              static_cast<size_t>(row)*this->input.ntheta + node];
            if (!(theta >= lower && theta <= upper)) {
              spdlog::critical("3pcf covariance interface: xi node lies "
                "outside its declared analytic-noise bin");
              std::exit(1);
            }
          }
        }

        double normalization = 0.0;
        for (int node=0; node<this->input.ntheta; node++) {
          const size_t index = static_cast<size_t>(row)*this->input.ntheta +
              node;
          if (!(0.0 < this->input.theta[index]
                && 0.0 <= this->input.theta_weight[index])) {
            spdlog::critical("3pcf covariance interface: xi nodes must be "
              "positive and their weights nonnegative");
            std::exit(1);
          }
          largest_theta = std::max(largest_theta, this->input.theta[index]);
          normalization += this->input.theta_weight[index];
        }
        // A bin average needs weights that sum to one, or the xi value
        // would carry a spurious overall scale. 1.0e-10 forgives the
        // roundoff of accumulating ntheta weights, nothing larger.
        if (!(1.0e-10 >= std::abs(normalization - 1.0))) {
          spdlog::critical("3pcf covariance interface: xi-bin weights must "
            "sum to one");
          std::exit(1);
        }
      }
    }

    if (!(this->input.profile_radius[this->input.nprofile - 1]
          >= this->input.radius[this->input.nr - 1] + 0.5*largest_theta)) {
      spdlog::critical("3pcf covariance interface: profile grid does not "
        "cover shifted xi/shear evaluations");
      std::exit(1);
    }

    // A white-noise power matrix is a covariance between source maps.
    // Its eigenvalues must be nonnegative. A scale-relative roundoff
    // tolerance permits exact zero-noise directions without admitting
    // a negative physical variance merely because its units are small.
    arma::Mat<double> noise(this->nsource, this->nsource);
    double magnitude = 0.0;

    for (int row=0; row<this->nsource; row++) {
      for (int column=0; column<this->nsource; column++) {
        const double value =
            this->input.noise[static_cast<size_t>(row)*this->nsource
          + column];
        const double reverse =
            this->input.noise[static_cast<size_t>(column)*this->nsource
          + row];
        const double scale = std::max(std::abs(value), std::abs(reverse));
        // The two orderings of a source pair must state the same
        // covariance. Comparing against 64 machine epsilons of the
        // larger entry (machine epsilon is the gap between 1 and the
        // next double) forgives the roundoff of building the matrix in
        // Python while rejecting a transposed or corrupted input.
        if (!(std::abs(value - reverse)
              <= 64.0*std::numeric_limits<double>::epsilon()*scale)) {
          spdlog::critical("3pcf covariance interface: noise matrix is not "
            "symmetric");
          std::exit(1);
        }
        noise(row, column) = value;
        magnitude = std::max(magnitude, std::abs(value));
      }
    }

    arma::Col<double> eigenvalues;
    if (!(arma::eig_sym(eigenvalues, noise))) {
      spdlog::critical("3pcf covariance interface: noise eigenvalue check "
        "failed");
      std::exit(1);
    }
    if (!(eigenvalues.min() >= -64.0*this->nsource
          *std::numeric_limits<double>::epsilon()*magnitude)) {
      spdlog::critical("3pcf covariance interface: noise matrix is not "
        "positive semidefinite");
      std::exit(1);
    }
  }
};



// ============================================================================
// [SECTION] PYTHON BINDINGS
// ============================================================================

// ---------------------------------------------------------------------------
// Mean and covariance terms of the gravitational map products.
//
// The dictionary becomes a covariance_arguments object, the C engine
// runs (the production route keeps the GIL while it reads borrowed
// arrays), and the six covariance families come back in one
// [6,nrow,nrow] array, in the order covariance_3pcf.h documents:
//
//   Gaussian            - built from pairs of power spectra plus white
//                         noise: the full covariance a Gaussian shear
//                         field would have
//   BB                  - products of two matter bispectra
//   PT                  - a power spectrum times the one-halo
//                         trispectrum, the connected four-point
//                         correlation of matter inside a single halo
//   PB                  - a power spectrum times a matter bispectrum
//   connected one-halo  - every leg of both observables meets in the
//                         same halo
//   halo-abundance      - survey-scale density modes modulating the
//   response              halo counts in the footprint (the squeezed
//                         two-halo model, not a complete super-sample
//                         covariance)
//
// Parameters:
//   owner    - the Python object that owns the prepared physics model
//   values   - the input dictionary (arrays, scalars, model switches)
//   notebook - false borrows production buffers; true copies views
//
// Returns:
//   (mean[nrow], terms[6,nrow,nrow]) as a tuple of NumPy arrays
// ---------------------------------------------------------------------------
static py::tuple physical_covariance_binding(
  const py::handle owner, // owner of the immutable physics model (a
                          // projected grid is rejected: py::cast_error)
  const py::dict& values, // named input arrays and scalar settings
  const bool notebook  // true copies notebook inputs; false borrows production arrays
)
{
  const physics_model_3pcf* model = borrow_physics_model_3pcf(owner);
  covariance_arguments arguments(model, values, notebook);

  const int count = arguments.input.nrow;
  // The 6 counts the covariance families listed above. The call's
  // return value is discarded: it runs only to prove, before any
  // allocation, that the [6,nrow,nrow] element and byte counts fit
  // their integer types.
  input_count_3pcf({6, count, count});

  py::array_t<double> mean(count);
  const py::ssize_t row_count = static_cast<py::ssize_t>(count);
  constexpr py::ssize_t family_count = 6;
  py::array_t<double> terms({family_count, row_count, row_count});

  if (notebook) {
    const covariance_request_cpp_3pcf request(arguments.input,
      arguments.nsource);
    std::pair<arma::Col<double>, arma::Cube<double>> result;

    // The wrapper allocates under the GIL, then releases it only for C.
    result = covariance_physical_cpp_3pcf(model, request);

    // Repack the Armadillo cube, indexed (row, column, term), into the
    // C layout [term,row,column] of the NumPy output, mirroring the
    // layout note in covariance_wrapper.cpp. Naming all three indices
    // keeps the six families in their documented order.
    for (int row=0; row<count; row++) {
      mean.mutable_data()[row] = result.first(row);
      for (int column=0; column<count; column++) {
        for (int term=0; 6 > term; term++) {
          terms.mutable_data()[(static_cast<size_t>(term)*count + row)*count
            + column] = result.second(row, column, term);
        }
      }
    }
  } else {
    // Production: build the shared NFW table, then run the C engine on
    // the borrowed inputs with the GIL held, as in halos_binding below.
    covariance_nfw_warmup_3pcf();
    double* mean_data = mean.mutable_data();
    double* terms_data = terms.mutable_data();
    {
      covariance_physical_3pcf(model, &arguments.input, mean_data, terms_data);
    }
  }

  covariance_finite(mean);
  covariance_finite(terms);

  return py::make_tuple(mean, terms);
}


// ---------------------------------------------------------------------------
// Halo ingredient tables on a (redshift, mass) grid.
//
// The same validated dictionary sets the halo prescription; z and
// k_profile set the output grids. The engine fills five tables: the
// mass variance sigma^2(M,z), the halo abundance dn/dM, the linear
// halo bias and the Duffy et al. concentration, each with shape
// [z,M], and the normalized NFW Fourier profile u(k|M,z) with shape
// [z,M,k].
//
// Parameters:
//   owner       - the Python object that owns the physics model
//   values      - the covariance input dictionary
//   redshifts   - nonnegative, strictly increasing z grid
//   wavenumbers - nonnegative, strictly increasing k grid, h/Mpc
//   notebook    - false borrows production buffers; true copies views
//
// Returns:
//   (sigma2, dndm, bias, concentration, u) as NumPy arrays with the
//   shapes above
// ---------------------------------------------------------------------------
static py::tuple halos_binding(
  const py::handle owner, // owner of the immutable physics model (a
                          // projected grid is rejected: py::cast_error)
  const py::dict& values, // named input arrays and scalar settings
  const py::handle redshifts, // redshift nodes for the halo tables
  const py::handle wavenumbers, // profile wavenumbers in h/Mpc
  const bool notebook  // true copies notebook inputs; false borrows production arrays
)
{
  const physics_model_3pcf* model = borrow_physics_model_3pcf(owner);
  covariance_arguments arguments(model, values, notebook);

  const py::array_t<double, py::array::c_style> z =
      input_array_3pcf<double>(redshifts, 1, notebook);
  const py::array_t<double, py::array::c_style> k =
      input_array_3pcf<double>(wavenumbers, 1, notebook);
  covariance_finite(z);
  covariance_finite(k);

  for (py::ssize_t index=0; index<z.size(); index++) {
    if (!(0.0 <= z.data()[index]
          && (0 == index || z.data()[index] > z.data()[index - 1]))) {
      spdlog::critical("3pcf covariance interface: halo redshifts must be "
        "nonnegative and strictly increasing");
      std::exit(1);
    }
  }
  for (py::ssize_t index=0; index<k.size(); index++) {
    if (!(0.0 <= k.data()[index]
          && (0 == index || k.data()[index] > k.data()[index - 1]))) {
      spdlog::critical("3pcf covariance interface: profile wavenumbers must "
        "be nonnegative and strictly increasing");
      std::exit(1);
    }
  }

  const int mass_count = arguments.input.nmass;

  // Discard the returned count: the call runs only to prove the
  // largest output, [z,M,k], fits its integer types before any
  // allocation.
  input_count_3pcf({z.size(), mass_count, k.size()});

  // The first four outputs share the [z,M] grid: sigma2 (the mass
  // variance), dndm (the halo abundance), bias and concentration.
  // The fifth is the NFW Fourier profile u on [z,M,k].
  std::vector<py::array_t<double>> result;
  for (int index=0; 4 > index; index++) {
    result.emplace_back(std::vector<py::ssize_t>{z.size(), mass_count});
  }
  result.emplace_back(std::vector<py::ssize_t>{z.size(), mass_count, k.size()});

  if (notebook) {
    const covariance_request_cpp_3pcf request(arguments.input,
      arguments.nsource);
    const arma::Col<double> redshift(z.data(), z.size());
    const arma::Col<double> wave(k.data(), k.size());
    // The wrapper allocates under the GIL, then releases it only for C.
    covariance_halo_tables_cpp_3pcf computed =
      covariance_halos_cpp_3pcf(model, request, redshift, wave);

    // A notebook may retain these arrays until interpreter shutdown.
    // Give NumPy ownership so no Armadillo destructor needs the Python
    // allocator while the interpreter is tearing down its modules.
    //
    // The wrapper returns each table as one flat Armadillo column
    // already in C row-major order (covariance_wrapper.hpp), so a
    // plain byte copy lands every element in its [z,M] or [z,M,k]
    // slot; no column-major transpose can occur.
    std::memcpy(result[0].mutable_data(), computed.sigma2.memptr(),
      static_cast<size_t>(result[0].size())*sizeof(double));
    std::memcpy(result[1].mutable_data(), computed.dndm.memptr(),
      static_cast<size_t>(result[1].size())*sizeof(double));
    std::memcpy(result[2].mutable_data(), computed.bias.memptr(),
      static_cast<size_t>(result[2].size())*sizeof(double));
    std::memcpy(result[3].mutable_data(), computed.concentration.memptr(),
      static_cast<size_t>(result[3].size())*sizeof(double));
    std::memcpy(result[4].mutable_data(), computed.profile.memptr(),
      static_cast<size_t>(result[4].size())*sizeof(double));
  } else {
    // Production: build the shared NFW table while the GIL is held
    // (covariance_3pcf.h), read every pointer, then let the C engine
    // write straight into the NumPy outputs while retaining the GIL.
    covariance_nfw_warmup_3pcf();

    const int nz = static_cast<int>(z.size());
    const int nk = static_cast<int>(k.size());
    const double* z_data = z.data();
    const double* k_data = k.data();
    double* sigma2_data = result[0].mutable_data();
    double* dndm_data = result[1].mutable_data();
    double* bias_data = result[2].mutable_data();
    double* concentration_data = result[3].mutable_data();
    double* profile_data = result[4].mutable_data();
    {
      covariance_halos_3pcf(model, &arguments.input, nz, z_data, nk, k_data,
        sigma2_data, dndm_data, bias_data, concentration_data, profile_data);
    }
  }

  for (const auto& array : result) {
    covariance_finite(array);
  }

  return py::make_tuple(result[0], result[1], result[2], result[3], result[4]);
}


// ============================================================================
// [SECTION] INPUT BUILDERS
// ============================================================================

// ---------------------------------------------------------------------------
// White shape-noise power matrix of the source bins.
//
// Shape noise is the random part of a measured galaxy shape: the
// intrinsic ellipticity that remains after the lensing shear is taken
// out. For uncorrelated shapes it is white, the same at every
// multipole, and bin i carries the power
//
//   N_i = sigma_i^2 / n_i,
//
// with sigma_i the rms of one ellipticity component and n_i the
// effective source density per steradian. Different bins hold
// different galaxies, so the matrix is diagonal.
//
// Parameters:
//   density    - [nsource] effective sources per square arcminute
//   dispersion - [nsource] rms of one ellipticity component per bin
//
// Returns:
//   [nsource,nsource] white-noise power: the noise entry of
//   covariance_inputs
//
// Refuses mismatched lengths and nonpositive densities or dispersions.
// ---------------------------------------------------------------------------
static py::array_t<double> shape_noise_3pcf(
  const py::object& density, // effective sources per square arcminute
  const py::object& dispersion // rms of one ellipticity component
)
{
  const py::array_t<double, py::array::c_style> n =
      input_array_3pcf<double>(real_notebook_array_3pcf(density), 1, true);
  const py::array_t<double, py::array::c_style> sigma =
      input_array_3pcf<double>(real_notebook_array_3pcf(dispersion), 1, true);
  if (n.size() < 1 || sigma.size() != n.size()) {
    throw py::value_error("Shape-noise arrays must have matching source bins.");
  }

  // Start from an all-zero matrix: every off-diagonal noise power
  // vanishes, so the loop writes only the diagonal.
  const py::ssize_t bins = n.size();
  py::array_t<double> noise({bins, bins});
  std::fill_n(noise.mutable_data(), noise.size(), 0.0);

  // The caller quotes the density per square arcminute while the
  // covariance works in steradians; arcmin, one arcminute in radians,
  // converts n to a per-steradian density inside the division below.
  const double arcmin = M_PI/(180.0*60.0);
  for (int i=0; i<bins; i++) {
    if (!(std::isfinite(n.data()[i]) && n.data()[i] > 0.0
          && std::isfinite(sigma.data()[i]) && sigma.data()[i] > 0.0)) {
      throw py::value_error(
          "Density and component dispersion must be finite and positive.");
    }
    const double power = sigma.data()[i]*sigma.data()[i]
      /(n.data()[i]/(arcmin*arcmin));
    if (!std::isfinite(power)) {
      throw py::value_error("Shape-noise power must be finite.");
    }
    noise.mutable_data()[static_cast<size_t>(i)*bins+i] = power;
  }
  return noise;
}

// ---------------------------------------------------------------------------
// The validated input dictionary of physical_covariance, built from a
// per-row description of the measurement.
//
// The caller names each covariance row by its observable, its source
// bins and its angles. This builder expands that description into the
// arrays the covariance engine needs:
//
// - the six quadrature rules, with every accuracy boost applied;
// - the refined halo-profile grid;
// - the shared field labels;
// - the xi separation nodes and weights;
// - in analytic-noise mode, the exact bin edges.
//
// The result is a plain dictionary, so a notebook can inspect or
// override any entry before the covariance call; covariance_arguments
// revalidates every entry it receives.
//
// Parameters:
//   kind        - observable per row: "map3" (the third moment of the
//                 aperture mass), "xip" or "xim" (the binned shear
//                 correlations)
//   bins        - [nrow,3] source-bin index of each leg; xi rows read
//                 the first two
//   angles      - [nrow,3] radians: three aperture radii for a map3
//                 row, the lower and upper bin edge for a xi row
//   noise       - [nsource,nsource] white-noise angular power, as
//                 shape_noise builds it
//   grids       - per quadrature (ell, phi, radius, k, mass,
//                 window_ell) the bounds, count and optional
//                 logarithmic flag, plus the profile_radius nodes
//   physical    - physical covariance settings, copied into the result
//   theta_count - baseline separation quadrature order per xi row
//   pair_weight - "uniform_area", or measured [row,theta] weights
//   accuracy    - None, or global and per-stage refinement multipliers
//
// Returns:
//   the completed input dictionary of physical_covariance
//
// Refuses:
//   - a malformed row description or a missing quadrature;
//   - a non-increasing profile grid, or a boost product beyond 1024
//     profile subdivisions;
//   - a theta refinement under measured pair weights;
//   - analytic xi noise without uniform-area weights in the
//     large-area limit.
// ---------------------------------------------------------------------------
static py::dict covariance_inputs_3pcf(
  const std::vector<std::string>& kind, // measurement type per row
  const py::object& bins,  // source-bin index of each leg, [nrow,3]
  const py::object& angles, // [row,3], radians
  const py::object& noise, // [source,source], angular power
  const py::dict& grids, // baseline quadratures and profile radii
  const py::dict& physical, // physical covariance settings
  int theta_count, // baseline xi separation quadrature order
  const py::object& pair_weight, // uniform_area or measured discrete weights
  const py::object& accuracy // global and individual refinement controls
)
{
  // --- 1. ROW DESCRIPTION SHAPES ---
  // Every row brings three slots for source bins and angles, whatever
  // its observable; xi rows leave the third slot unused.
  const int nrow = kind.size();
  reject_masked_3pcf(bins);
  const py::array original_bins = py::array::ensure(bins);
  if (!original_bins) {
    throw py::type_error("Covariance bins must be integer arrays");
  }
  const py::array_t<int, py::array::c_style> indices =
      input_array_3pcf<int>(original_bins, 2, true);
  const py::array_t<double, py::array::c_style> radii =
      input_array_3pcf<double>(real_notebook_array_3pcf(angles), 2, true);
  if (indices.shape(0) != nrow || 3 != indices.shape(1)
      || radii.shape(0) != nrow || 3 != radii.shape(1) || 0 == nrow) {
    throw py::value_error("Covariance rows need [row,3] bins and angles.");
  }

  // --- 2. QUADRATURE RULES ---
  // The result starts as a copy of the caller's settings dictionary,
  // which therefore never changes. Each of the six integration grids
  // becomes a Gauss-Legendre rule (quadrature_3pcf), with its bounds
  // taken from grids and its order multiplied by the global and
  // per-stage accuracy boosts (accuracy_quadrature_3pcf).
  //
  // The window grid keys its boost as covariance_window_boost; the
  // other five follow the covariance_<name>_boost pattern.
  py::dict result = py::dict(physical.attr("copy")());
  const py::dict controls = init_accuracy_3pcf(accuracy);

  // Grid i stores its nodes under names[i] and its weights under
  // weights[i]; the two lists share one order.
  const char* names[] = {"ell", "phi", "radius", "k", "mass", "window_ell"};
  const char* weights[] = {"dell", "dphi", "dr", "dk", "dmass", "window_dell"};
  for (int i=0; i<6; i++) {
    const std::string stage = 5 == i ? "covariance_window_boost" :
      std::string("covariance_")+names[i]+"_boost";
    if (!grids.contains(names[i])) {
      throw py::value_error(std::string("Missing covariance quadrature: ") +
                            names[i]);
    }

    const py::dict settings = accuracy_quadrature_3pcf(controls,
      py::cast<py::dict>(grids[names[i]]), stage);
    const py::tuple rule = quadrature_3pcf(
        py::cast<double>(settings["lower"]),
        py::cast<double>(settings["upper"]), py::cast<int>(settings["count"]),
        settings.contains("logarithmic") &&
            py::cast<bool>(settings["logarithmic"]));
    result[names[i]] = rule[0];
    result[weights[i]] = rule[1];
  }

  // --- 3. PROFILE GRID REFINEMENT ---
  // The profile grid arrives as a node list, not as bounds and a
  // count, so boosting it means subdividing its intervals. The
  // subdivision count is the smallest power of two at or above the
  // product of the global and profile boosts, which keeps every
  // original node a node of the refined grid.
  //
  // The cap of 1024 subdivisions per interval stops a runaway boost
  // product before it allocates an enormous grid.
  if (!grids.contains("profile_radius")) {
    throw py::value_error("Missing covariance profile_radius grid.");
  }
  const auto profile =
      input_array_3pcf<double>(grids["profile_radius"], 1, true);
  covariance_finite(profile);
  if (profile.size() < 2 || 0.0 != profile.data()[0]) {
    throw py::value_error("Profile radius needs increasing nodes from zero.");
  }

  const double factor = py::cast<double>(controls["accuracy_boost"])*
    py::cast<double>(controls["profile_boost"]);
  if (!std::isfinite(factor) || factor <= 0.0
      || factor > 1024.0) {
    throw py::value_error("Profile subdivision exceeds 1024.");
  }
  const int subdivision = std::pow(2.0, std::ceil(std::log2(factor)));

  // Each input interval contributes its left node and subdivision-1
  // equally spaced interior nodes; the last node follows the loop.
  const size_t intervals = static_cast<size_t>(profile.size()-1);
  const size_t samples = checked_product_3pcf(
      {intervals, static_cast<size_t>(subdivision)});
  if (samples >= static_cast<size_t>(PY_SSIZE_T_MAX)/sizeof(double)) {
    throw py::value_error("Refined profile grid is too large");
  }
  py::array_t<double> refined(samples+1);
  for (int i=0; i<profile.size()-1; i++) {
    const double width = profile.data()[i+1]-profile.data()[i];
    if (!(std::isfinite(width) && width > 0.0)) {
      throw py::value_error("Profile radius must be finite and increasing.");
    }
    for (int j=0; j<subdivision; j++) {
      refined.mutable_data()[static_cast<size_t>(i)*subdivision+j] =
        profile.data()[i]+width*(double(j)/subdivision);
    }
  }
  // The last node is written directly from the input, so no
  // accumulated roundoff shifts the grid's upper end: the coverage
  // check in covariance_arguments compares against it exactly.
  refined.mutable_data()[refined.size()-1] = profile.data()[profile.size()-1];
  covariance_finite(refined);
  result["profile_radius"] = refined;

  // profile_upsample is a count, so its boost refines it like any
  // other sampling count (default 8 when the settings omit it).
  result["profile_upsample"] =
      accuracy_count_3pcf(controls,
                          physical.contains("profile_upsample")
                              ? py::cast<int>(physical["profile_upsample"])
                              : 8,
                          "profile_upsample_boost", false, false);

  // --- 4. NOISE AND FIELD LABELS ---
  // The noise matrix is copied through the notebook converter
  // (input_array_3pcf, 3pcf/threepcf_interface.hpp), which checks that it
  // is a rank-2 float64 array, so later changes to the caller's array
  // cannot leak into this input set.
  //
  // Each distinct (source bin, aperture radius) pair then becomes one
  // field label. The linear search reuses the first occurrence, so
  // legs that share a source and radius share a label and the engine
  // computes each filtered field once. A xi leg carries radius zero,
  // the bare (unfiltered) shear field.
  //
  // The row tables record each row's observable code (1 = Map3,
  // 2 = xi+, 3 = xi-, the codes of covariance_3pcf.h) and the field
  // labels of its legs.
  const auto noise_array = input_array_3pcf<double>(
      real_notebook_array_3pcf(noise), 2, true);
  covariance_finite(noise_array);
  result["noise"] = noise_array;

  // One pass over the rows sets each observable code and appends the
  // field labels that have not appeared yet.
  std::vector<std::pair<int,double>> fields;
  py::array_t<int> row_fields({nrow, 3}), row_kind(nrow);
  std::fill_n(row_fields.mutable_data(), row_fields.size(), 0);
  for (int row=0; row<nrow; row++) {
    const bool aperture = kind[row] == "map3";
    if (!aperture && kind[row] != "xip" && kind[row] != "xim") {
      throw py::value_error("Unsupported covariance row kind.");
    }
    int code = 1;  // Map3
    if (!aperture) {
      code = kind[row] == "xip" ? 2 : 3;
    }
    row_kind.mutable_data()[row] = code;

    // A map3 row reads three legs at their aperture radii; a xi row
    // reads two legs at radius zero.
    const int legs = aperture ? 3 : 2;
    for (int leg=0; leg<legs; leg++) {
      const size_t index = static_cast<size_t>(row)*3 + leg;
      const int source = indices.data()[index];
      const double radius = aperture ? radii.data()[index] : 0.0;
      if (source < 0 || !std::isfinite(radius)
          || (aperture && radius <= 0.0) || radius < 0.0) {
        throw py::value_error(
            "Covariance fields require nonnegative bins and finite radii.");
      }

      // std::find returns fields.end() when the pair is absent; the
      // offset found-fields.begin() is then the index push_back gives it.
      const std::pair<int,double> field(source, radius);
      const auto found = std::find(fields.begin(), fields.end(), field);
      const auto field_index = found-fields.begin();
      row_fields.mutable_data()[static_cast<size_t>(row)*3+leg] = field_index;
      if (found == fields.end()) {
        fields.push_back(field);
      }
    }
  }

  // Unpack the label list into the two field arrays of the input set.
  py::array_t<int> field_source(fields.size());
  py::array_t<double> field_radius(fields.size());
  for (size_t i=0; i<fields.size(); i++) {
    field_source.mutable_data()[i] = fields[i].first;
    field_radius.mutable_data()[i] = fields[i].second;
  }
  result["field_source"] = field_source;
  result["field_radius"] = field_radius;
  result["row_fields"] = row_fields;
  result["row_kind"] = row_kind;

  // --- 5. SEPARATION NODES AND WEIGHTS ---
  // Each xi row averages over its annulus with theta_count separation
  // nodes, boosted by xi_theta_boost. A measured pair-weight array
  // counts galaxy pairs at specific separations, so a boost that
  // changes the node count cannot reuse it: the caller must supply
  // weights measured on the refined nodes.
  const int resolved = accuracy_count_3pcf(controls, theta_count,
    "xi_theta_boost", true, false);
  if (resolved != theta_count && !py::isinstance<py::str>(pair_weight)) {
    throw py::value_error(
        "Refining theta nodes requires new measured pair weights.");
  }
  const py::tuple theta = xi_bin_weights_3pcf(kind, angles, resolved,
      pair_weight);
  result["theta"] = theta[0];
  result["theta_weight"] = theta[1];

  // --- 6. ANALYTIC-NOISE BIN EDGES ---
  // noise_mode = 1 evaluates the pure shape-noise part of the xi
  // covariance analytically over each row's exact annulus, which only
  // exists with uniform-area pair weights in the large-area limit.
  // A map3 row has no annulus and keeps zero edges.
  if (physical.contains("noise_mode") &&
      1 == py::cast<int>(physical["noise_mode"])) {
    if (!py::isinstance<py::str>(pair_weight) ||
        py::cast<std::string>(pair_weight) != "uniform_area" ||
        !physical.contains("large_area") ||
        1 != py::cast<int>(physical["large_area"])) {
      throw py::value_error(
          "Analytic xi NN requires uniform_area and large_area.");
    }

    // A xi row's first two angles are its lower and upper bin edges.
    py::array_t<double> edges({nrow,2});
    std::fill_n(edges.mutable_data(), edges.size(), 0.0);
    for (int row=0; row<nrow; row++) {
      if (kind[row] != "map3") {
        const size_t first = static_cast<size_t>(row)*3;
        edges.mutable_data()[static_cast<size_t>(2)*row] = radii.data()[first];
        edges.mutable_data()[static_cast<size_t>(2)*row+1] =
            radii.data()[first+1];
      }
    }
    result["theta_edges"] = edges;
  }
  return result;
}


// ============================================================================
// [SECTION] MODULE REGISTRATION
// ============================================================================

// ---------------------------------------------------------------------------
// Register the covariance bindings.
//
// The input builders shape_noise and covariance_inputs register once,
// on the module itself: they always copy, so no input-convention split
// applies to them.
//
// The two-pass loop then runs the same compute registrations twice:
// copying = false defines the production versions, which borrow
// contiguous buffers, and copying = true defines the notebook
// versions, which copy any view. Each lambda captures only that flag
// and forwards to its binding above, so the two submodules expose
// identical signatures with different input conventions.
//
// Parameters:
//   module - the extension module; its production and notebook
//            submodules already exist
//
// Returns:
//   nothing; the two builders appear on the module and the five
//   compute functions appear in both submodules
// ---------------------------------------------------------------------------
static void bind_threepcf_covariance_impl(py::module_& module, const bool include_production)
{
  module.def("shape_noise", &shape_noise_3pcf,
    py::arg("number_density"), py::arg("sigma_component"),
    "Diagonal white shape noise from galaxy counts per arcmin^2 and "
    "the rms of one ellipticity component in each source bin.");
  module.def("covariance_inputs", &covariance_inputs_3pcf,
    py::arg("kind"), py::arg("bins"), py::arg("angles"),
    py::arg("noise"), py::arg("grids"), py::arg("physical"),
    py::arg("theta_count"), py::arg("pair_weight"),
    py::arg("accuracy")=py::none(),
    "Resolve the angular, mass and distance quadratures for the requested "
    "xi and aperture rows. Angles are in radians and area is in sr.");
  py::module_ production;
  py::module_ notebook = module.attr("notebook").cast<py::module_>();

  if (include_production) {
    production = module.attr("production").cast<py::module_>();
    production.def("filtered_pair", &filtered_pair_production_3pcf,
        "Filtered pair correlations K[field, field, r] from the "
        "caller's angular spectra: K_ij(r) = integral dell ell/(2 pi) "
        "U_i U_j P_ij J0(ell r), with J0 the cylindrical Bessel function "
        "of the first kind and order zero. ell_weights holds the d ell "
        "quadrature; C inserts ell J0(ell r)/(2 pi).",
        py::arg("ell").noconvert(), py::arg("ell_weights").noconvert(),
        py::arg("r").noconvert(), py::arg("filters").noconvert(),
        py::arg("power").noconvert());

    production.def("connected_gram", &connected_gram_production_3pcf,
        "Connected covariance from responses on common nodes: "
        "out[row, column] = sum_node weights * responses[row] * "
        "responses[column]. The nonnegative weights carry the entire "
        "physical measure; the kernel adds no factor of its own.",
        py::arg("responses").noconvert(), py::arg("weights").noconvert());

    production.def("gaussian_aperture_covariance",
        &gaussian_covariance_production_3pcf,
        "Gaussian covariance of raw cubic aperture fields, keeping all "
        "fifteen Wick pairings: the splittings of a Gaussian six-field "
        "expectation into products of pairs. radial_weights carries the "
        "radial area and window measure. pair and pair_zero must be "
        "symmetric to 64 machine epsilons. The kernel subtracts no "
        "distinct-galaxy catalogue exclusions.",
        py::arg("triplets").noconvert(), py::arg("pair").noconvert(),
        py::arg("pair_zero").noconvert(),
        py::arg("radial_weights").noconvert());
  }

  // The notebook twins copy each input into Armadillo storage
  // (notebook_input_3pcf), run the wrapper of covariance_wrapper.cpp
  // and hand the Armadillo result to NumPy through CARMA. Each twin is a
  // lambda, an unnamed function that def stores as the Python callable.
  notebook.def("filtered_pair", [](
      const py::object& ell, // [nell], angular multipoles
      const py::object& ell_weights, // [nell], d ell quadrature
      const py::object& radius, // [nr], radians
      const py::object& filters, // [field,nell], Fourier filters
      const py::object& power // [field,field,nell], angular power
    ) {
    const arma::Col<double> ell_input =
        notebook_input_3pcf<arma::Col<double>>(ell, 1);
    const arma::Col<double> weight_input =
        notebook_input_3pcf<arma::Col<double>>(ell_weights, 1);
    const arma::Col<double> radius_input =
        notebook_input_3pcf<arma::Col<double>>(radius, 1);
    const arma::Mat<double> filters_input =
        notebook_input_3pcf<arma::Mat<double>>(filters, 2);
    const arma::Cube<double> power_input =
        notebook_input_3pcf<arma::Cube<double>>(power, 3);

    return carma::cube_to_arr(filtered_pair_cpp_3pcf(ell_input,
        weight_input, radius_input, filters_input, power_input));
  }, "Notebook twin of production.filtered_pair: copy the inputs "
      "through Armadillo, then return the filtered pair correlations "
      "[field, field, r].",
      py::arg("ell"), py::arg("ell_weights"), py::arg("r"),
      py::arg("filters"), py::arg("power"));

  notebook.def("connected_gram", [](
      const py::object& responses, // [row,node], caller's responses
      const py::object& weights // [node], nonnegative measure
    ) {
    const arma::Mat<double> response_input =
        notebook_input_3pcf<arma::Mat<double>>(responses, 2);
    const arma::Col<double> weight_input =
        notebook_input_3pcf<arma::Col<double>>(weights, 1);

    return carma::mat_to_arr(
        connected_gram_cpp_3pcf(response_input, weight_input));
  }, "Notebook twin of production.connected_gram: copy the responses "
      "and weights through Armadillo, then return the covariance "
      "[row, row].",
      py::arg("responses"), py::arg("weights"));

  notebook.def("gaussian_aperture_covariance", [](
      const py::object& triplets, // [row,3], integer field labels
      const py::object& pair, // [field,field,r], correlations
      const py::object& pair_zero, // [field,field], r=0 values
      const py::object& radial_weights // [nr], radial window measure
    ) {
    const arma::Mat<int> triplet_input =
        notebook_input_3pcf<arma::Mat<int>>(triplets, 2);
    const arma::Cube<double> pair_input =
        notebook_input_3pcf<arma::Cube<double>>(pair, 3);
    const arma::Mat<double> zero_input =
        notebook_input_3pcf<arma::Mat<double>>(pair_zero, 2);
    const arma::Col<double> weight_input =
        notebook_input_3pcf<arma::Col<double>>(radial_weights, 1);

    return carma::mat_to_arr(gaussian_aperture_covariance_cpp_3pcf(
        triplet_input, pair_input, zero_input, weight_input));
  }, "Notebook twin of production.gaussian_aperture_covariance: copy "
      "the inputs through Armadillo and keep all fifteen Wick "
      "pairings. Pair correlations must be symmetric to 64 machine "
      "epsilons.",
      py::arg("triplets"), py::arg("pair"), py::arg("pair_zero"),
      py::arg("radial_weights"));

  // One pass per input convention: false registers into production
  // (borrowing), true into notebook (copying).
  for (const bool copying : {false, true}) {
    if (!copying && !include_production) {
      continue;
    }
    py::module_ target = copying ? notebook : production;
    // [copying] captures the flag by value: each lambda keeps the value
    // it had in its own pass of the loop.
    target.def("physical_covariance",
      [copying](
        py::handle model, // immutable physical model retained for this call
        const py::dict& inputs  // covariance grids, row definitions and physical settings
      ) {
        return physical_covariance_binding(model, inputs, copying);
      }, py::arg("model"), py::arg("inputs"),
      "Inputs use area in sr, field_radius in rad, k in h/Mpc and "
      "mass in Msun/h. Return the mean[nrow] and terms[6,nrow,nrow] of "
      "the gravitational map products. The six terms are, in order: "
      "Gaussian, bispectrum-squared (BB), power times one-halo "
      "trispectrum, power times bispectrum, connected one-halo, and the "
      "selected halo-abundance response.");

    target.def("halo_tables",
      [copying](
        py::handle model, // immutable physical model retained for this call
        const py::dict& inputs,  // covariance grids, row definitions and physical settings
        py::handle z, // redshift nodes of the returned halo tables
        py::handle k_profile // profile wavenumbers in h/Mpc
      ) {
        return halos_binding(model, inputs, z, k_profile, copying);
      }, py::arg("model"), py::arg("inputs"), py::arg("z"),
      py::arg("k_profile"),
      "Halo tables on the (z, M) grid: sigma2 is the mass variance "
      "sigma^2(M,z), dndm the halo abundance dn/dM, bias the linear "
      "halo bias, and concentration the Duffy et al. c(M,z), each with "
      "shape [z,M]; the fifth output is the normalized NFW Fourier "
      "profile u(k|M,z) with shape [z,M,k].");
  }
}

void bind_threepcf_covariance(py::module_& module)
{
  bind_threepcf_covariance_impl(module, true);
}

void bind_threepcf_covariance_notebook(py::module_& module)
{
  bind_threepcf_covariance_impl(module, false);
}

}
