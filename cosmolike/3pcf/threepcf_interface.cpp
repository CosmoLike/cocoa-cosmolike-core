#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <vector>
#include <utility>
#include <string>
#include <carma.h>
#include <pybind11/stl.h>
#include <spdlog/spdlog.h>
#include "threepcf_interface.hpp"
#include "cosmolike/basics.h"
#include "cosmolike/cosmo2D_wrapper.hpp"
#include "physics_interface.hpp"
#include <map>
#include "threepcf_wrapper.hpp"
#include "physics_wrapper.hpp"
#include "threepcf.h"
#ifdef _OPENMP
#include <omp.h>
#endif

// Declared with C linkage: OpenBLAS exports the plain, unmangled C name.
extern "C" void openblas_set_num_threads(
  int nthreads // BLAS worker count; this module always requests one
);

namespace py = pybind11;
namespace cosmolike_interface {

// ---------------------------------------------------------------------------
// threepcf_interface.cpp: the pybind entry points of the aperture and
// mean stage of the shear three-point pipeline.
//
// Python supplies:
//   - aperture weights and pair correlations;
//   - natural components: the four complex three-shear correlators
//     Gamma_0..Gamma_3, which differ by which shear is complex-conjugated
//     (Gamma_0 none, Gamma_i the shear at vertex i; Schneider & Lombardi,
//     arXiv:astro-ph/0207454).
//
// It receives aperture moments (third moments of circularly filtered
// aperture fields) and bin-averaged xi means.
//
// Complex quantities travel split-complex: the real and imaginary parts
// go as two separate real arrays. The bindings name them wr/wi for the
// integration weights and gr/gi for the natural-component grid.
//
// Two routes reach the same C kernels; C++ owns no numerical integral.
//   - production: borrows C-contiguous arrays (one unbroken row-major
//     block) of float64, or int32 for indices, and allocates its own
//     NumPy results.
//   - notebook: copies every input into Armadillo, so sliced and
//     Fortran-order arrays work unchanged.
//
// On the production route, noconvert() on most arguments stops pybind
// from silently copying a different dtype or layout. xi_from_power
// instead validates through the shared adapter and copies its optional
// bins and calibration inputs on both routes.
//
// A borrowed array stays owned by the caller: the binding only holds a
// Python reference that keeps the buffer alive during the call. A
// copied array is owned by the binding and outlives the caller's buffer.
//
// Production calls keep the GIL (Python's global interpreter lock) while
// C reads borrowed arrays, so no other Python thread can write to them
// meanwhile. The OpenMP workers inside C use only native pointers.
//
// Beyond the aperture and xi kernels, this file registers:
//   - the core-struct bridge submodule (threepcf.h);
//   - the joint two-point plus three-point measurement state, with its
//     chi-squared and log-likelihood;
//   - the accuracy-resolution helpers that the native preparation
//     stages share.
//
// Cache invalidation: the aperture and xi bindings keep no array or
// model state; prepared aperture weights belong to the caller, who must
// rebuild them after changing bins or filters.
//
// The two stateful pieces guard themselves: the cached core-bridge
// model rebuilds when the bridge's two-tier guard reports a change, and
// the joint measurement singleton replaces its contents only through
// init_joint_data and reset_joint_data.
// ---------------------------------------------------------------------------



// ============================================================================
// [SECTION] VALIDATION HELPERS
// ============================================================================


// Compare the shapes of the two halves of a split-complex pair. The
// pair is consistent only when the real and imaginary arrays agree
// axis by axis.
static bool same_shape_3pcf(
    const array_3pcf& first, // first split-complex component
    const array_3pcf& second // matching split-complex component
  )
{
  if (first.ndim() != second.ndim()) {
    return false;
  }

  for (py::ssize_t axis=0; axis<first.ndim(); axis++) {
    if (first.shape(axis) != second.shape(axis)) {
      return false;
    }
  }

  return true;
}


// ============================================================================
// [SECTION] PRODUCTION ENTRY POINTS
// ============================================================================

// ---------------------------------------------------------------------------
// Finite triangle-bin aperture weights. The C kernel returns the real
// and imaginary parts of the integration weights [filter, 4, triangle]
// that contract natural components into aperture moments.
//
// A triangle's flat index orders (d2 index, d3 index, phi index), with
// phi adjacent in memory. The kernel already includes both mirrored
// triangle configurations and the final factor 1/4, so callers apply no
// extra factor.
// ---------------------------------------------------------------------------
static py::tuple aperture_weights_production_3pcf(
    const array_3pcf& d2, // [nd2], positive centers in radians
    const array_3pcf& d3, // [nd3], positive centers in radians
    const array_3pcf& phi, // [nphi], opening angles in (0,pi)
    const double dlnd, // positive logarithmic side-bin width
    const double dphi, // positive opening-angle-bin width
    const array_3pcf& filters // [nfilter,3], ordered radii in radians
  )
{
  rank_3pcf(d2, 1, "d2");
  rank_3pcf(d3, 1, "d3");
  rank_3pcf(phi, 1, "phi");
  rank_3pcf(filters, 2, "filters");

  if (!(3 == filters.shape(1))) {
    spdlog::critical("3pcf interface: filters need three columns");
    std::exit(1);
  }

  finite_3pcf(d2, "d2");
  finite_3pcf(d3, "d3");
  finite_3pcf(phi, "phi");
  finite_3pcf(filters, "filters");

  lower_bound_3pcf(d2, true, "d2");
  lower_bound_3pcf(d3, true, "d3");
  lower_bound_3pcf(filters, true, "filters");

  if (!(std::isfinite(dlnd)
        && 0.0 < dlnd
        && std::isfinite(dphi)
        && 0.0 < dphi)) {
    spdlog::critical("3pcf interface: bin widths must be finite and positive");
    std::exit(1);
  }

  for (py::ssize_t index=0; index<phi.size(); index++) {
    if (!(0.0 < phi.data()[index]
          && M_PI > phi.data()[index])) {
      spdlog::critical("3pcf interface: phi must lie strictly between zero "
        "and pi");
      std::exit(1);
    }
  }

  // C receives an int triangle count. Check before multiplying, so a
  // large request cannot wrap into a smaller allocation or loop bound.
  const int nd2 = static_cast<int>(d2.size());
  const int nd3 = static_cast<int>(d3.size());
  const int nphi = static_cast<int>(phi.size());
  const int nfilter = static_cast<int>(filters.shape(0));

  if (!(nd2 <= INT_MAX/nd3)) {
    spdlog::critical("3pcf interface: triangle count exceeds C int range");
    std::exit(1);
  }
  if (!(nd2*nd3 <= INT_MAX/nphi)) {
    spdlog::critical("3pcf interface: triangle count exceeds C int range");
    std::exit(1);
  }

  const int ntriangle = nd2*nd3*nphi;
  array_3pcf weights_real({nfilter, 4, ntriangle});
  array_3pcf weights_imag({nfilter, 4, ntriangle});

  aperture_weights_3pcf(nd2, nd3, nphi, nfilter, d2.data(), d3.data(),
      phi.data(), dlnd, dphi, filters.data(), weights_real.mutable_data(),
      weights_imag.mutable_data());

  finite_3pcf(weights_real, "result wr");
  finite_3pcf(weights_imag, "result wi");

  return py::make_tuple(weights_real, weights_imag);
}


// ---------------------------------------------------------------------------
// Contract prepared aperture weights with natural components for
// several source triplets or model samples at once. The output
// [sample, filter] holds one real aperture moment per sample and radius
// triplet.
//
// The C routine takes the real part of the product weight*gamma without
// conjugating either factor, so the caller passes both imaginary halves
// as well: the real part of a complex product mixes them with the real
// parts.
// ---------------------------------------------------------------------------
static array_3pcf aperture_apply_production_3pcf(
    const array_3pcf& weights_real, // [filter,4,triangle], real weights
    const array_3pcf& weights_imag, // matching imaginary weights
    const array_3pcf& gamma_real, // [sample,4,triangle], real components
    const array_3pcf& gamma_imag // matching imaginary components
  )
{
  rank_3pcf(weights_real, 3, "wr");
  rank_3pcf(weights_imag, 3, "wi");
  rank_3pcf(gamma_real, 3, "gr");
  rank_3pcf(gamma_imag, 3, "gi");

  if (!(same_shape_3pcf(weights_real, weights_imag)
        && same_shape_3pcf(gamma_real, gamma_imag)
        && 4 == weights_real.shape(1)
        && 4 == gamma_real.shape(1)
        && weights_real.shape(2) == gamma_real.shape(2))) {
    spdlog::critical("3pcf interface: aperture component and triangle axes "
      "disagree");
    std::exit(1);
  }

  finite_3pcf(weights_real, "wr");
  finite_3pcf(weights_imag, "wi");
  finite_3pcf(gamma_real, "gr");
  finite_3pcf(gamma_imag, "gi");

  const int nfilter = static_cast<int>(weights_real.shape(0));
  const int ntriangle = static_cast<int>(weights_real.shape(2));
  const int nsample = static_cast<int>(gamma_real.shape(0));

  array_3pcf output({nsample, nfilter});
  aperture_apply_3pcf(nfilter, ntriangle, nsample, weights_real.data(),
      weights_imag.data(), gamma_real.data(), gamma_imag.data(),
      output.mutable_data());

  finite_3pcf(output, "aperture result");

  return output;
}


// ============================================================================
// [SECTION] THREAD CONTROL
// ============================================================================

// Fix the OpenMP team size for later C calls. openblas_set_num_threads
// pins BLAS to one thread first: the C kernels parallelize their own
// loops with OpenMP, and a BLAS call that spawned its own team inside
// an OpenMP region would oversubscribe the cores: more threads than
// cores, all competing for them.
static void set_threads_3pcf(
    const int nthreads // positive requested OpenMP team size
  )
{
  if (!(0 < nthreads)) {
    spdlog::critical("3pcf interface: nthreads must be positive");
    std::exit(1);
  }

  openblas_set_num_threads(1);

#ifdef _OPENMP
  omp_set_dynamic(0);
  omp_set_num_threads(nthreads);
#else
  if (!(1 == nthreads)) {
    spdlog::critical("3pcf interface: this module was built without OpenMP");
    std::exit(1);
  }
#endif
}



// ============================================================================
// [SECTION] CORE-STRUCT BRIDGE ADAPTERS
// ============================================================================
// Python adapters of threepcf.h: the supplied-tier
// setters, the standalone-module equivalents of the core struct
// installers, the IA translation and the cached model factory. The
// adapters validate NumPy arrays with the helpers above and forward
// plain C pointers; the struct conversions and the remaining contract
// checks live in the C bridge.

// Borrow a one-dimensional contiguous float64 argument and abort on a
// wrong rank, a misaligned buffer or a nonfinite entry.
static const double* bridge_vector_3pcf(
    const array_3pcf& values, // borrowed NumPy argument
    const char* name // argument name for the diagnostic
  )
{
  rank_3pcf(values, 1, name);
  finite_3pcf(values, name);
  return values.data();
}

// ---------------------------------------------------------------------------
static std::shared_ptr<physics_owner_3pcf> cached_model_3pcf;

// The cached model owner. The C bridge owns the two-tier guard, the
// key snapshot and the assembled input; this adapter owns the
// Python-facing PhysicsModel.
//
// One shared owner is cached at file scope and handed out unchanged
// while the guard reports no change, so repeated factory calls during a
// chain never rebuild and downstream grids keep borrowing one model.
//
// When the guard reports a change, the physics_owner_3pcf constructor
// rebuilds through physics_create_3pcf, the same factory path the
// direct Python constructor uses. The previous owner lives on until its
// last Python reference drops, which keeps borrowed projections valid.
//
// Cache invalidation: threepcf_bridge_refresh decides;
// reset_threepcf_core_bridge clears its snapshot, so the first factory
// call after a reset rebuilds.
//
// The GIL (Python's global interpreter lock) is the one lock a thread
// must hold to run Python code. This factory keeps it through refresh
// and copying: the setters run under that same lock, so no Python
// thread can replace the shared power or scratch arrays halfway through
// preparation. The C OpenMP workers never touch Python objects and do
// not need the GIL.
// ---------------------------------------------------------------------------
static std::shared_ptr<physics_owner_3pcf> model_from_core_3pcf()
{
  const physics_input_3pcf* input = threepcf_bridge_refresh();
  if (NULL == input && !cached_model_3pcf) {
    // the guard snapshot exists but this adapter never built: some
    // other caller consumed a refresh without the owner this factory
    // hands out; refuse rather than return an empty owner
    spdlog::critical("3pcf interface: the bridge guard is committed "
      "but no cached model exists; model_from_core must be the only "
      "threepcf_bridge_refresh consumer in this process");
    std::exit(1);
  }
  if (NULL != input) {
    // The guard has already committed the new state, so a model that
    // fails to build here must not leave the previous one cached: later
    // calls would return it for the new inputs. Stop instead, as the C
    // code does on any failure.
    try {
      cached_model_3pcf = std::make_shared<physics_owner_3pcf>(*input);
    }
    catch (const std::exception& error) {
      spdlog::critical("3pcf interface: model_from_core could not build the "
        "model for the new core state ({})", error.what());
      std::exit(1);
    }
  }
  return cached_model_3pcf;
}

// Translate the stored nuisance IA state into the dictionary the
// model queries accept; every physics_ia_3pcf field appears, so the
// dictionary determines the parameter struct completely.
static py::dict ia_parameters_from_core_3pcf()
{
  physics_ia_3pcf parameters;
  threepcf_bridge_ia_from_core(&parameters);

  // One key per struct field, spelled as parameters_physics reads them.
  py::dict result;
  result["a1"] = parameters.a1;
  result["eta1"] = parameters.eta1;
  result["a2"] = parameters.a2;
  result["eta2"] = parameters.eta2;
  result["bta"] = parameters.bta;
  result["ct"] = parameters.ct;
  result["zpivot"] = parameters.zpivot;
  result["c1rho"] = parameters.c1rho;
  result["fb"] = parameters.fb;
  result["power_mode"] = parameters.power_mode;
  result["ct_mode"] = parameters.ct_mode;
  result["suppress_only"] = parameters.suppress_only;
  result["operator_component"] = parameters.operator_component;
  result["intrinsic_legs"] = parameters.intrinsic_legs;
  result["feedback_amplitude"] = parameters.feedback_amplitude;
  return result;
}

// Supplied sources: both None clears the override, both arrays set
// it; mixing is refused because a half-cleared override has no
// meaning.
static void bridge_sources_3pcf(
    const py::object& source_z, // [nsource] redshifts, or None
    const py::object& sources // [nbin,nsource] densities, or None
  )
{
  if (source_z.is_none() && sources.is_none()) {
    threepcf_bridge_set_sources(NULL, NULL, 0, 0);
    return;
  }

  // Validation: both arrays present, contiguous float64 and finite.
  if (source_z.is_none() || sources.is_none()) {
    spdlog::critical("3pcf interface: supplied sources need both "
      "source_z and sources, or None twice to clear");
    std::exit(1);
  }
  // check_ tests dtype and C order without converting; reinterpret_borrow
  // then wraps the same Python object, with no copy.
  if (!(array_3pcf::check_(source_z) && array_3pcf::check_(sources))) {
    spdlog::critical("3pcf interface: supplied sources must be "
      "contiguous float64 arrays");
    std::exit(1);
  }
  const array_3pcf axis = py::reinterpret_borrow<array_3pcf>(source_z);
  const array_3pcf density = py::reinterpret_borrow<array_3pcf>(sources);
  rank_3pcf(axis, 1, "source_z");
  rank_3pcf(density, 2, "sources");
  finite_3pcf(axis, "source_z");
  finite_3pcf(density, "sources");

  // Shape: one density row per bin, one column per redshift node. The
  // C bridge copies both arrays before it returns.
  if (!(density.shape(1) == axis.size())) {
    spdlog::critical("3pcf interface: sources must hold one column "
      "per source_z node");
    std::exit(1);
  }
  threepcf_bridge_set_sources(axis.data(), density.data(),
      static_cast<int>(density.shape(0)),
      static_cast<int>(axis.size()));
}

// Paired baryonic-feedback response: the hydro/DMO tables (hydro, a
// hydrodynamic simulation with baryons; DMO, its dark-matter-only
// twin) arrive under the same eight dictionary keys as the
// PhysicsModel factory uses (physics_3pcf.h documents each), with
// the shared log-response amplitude alongside. An empty dictionary
// with amplitude zero clears the stored response.
static void bridge_feedback_3pcf(
    const py::dict& feedback, // six arrays plus boost and clamp
    const double amplitude // shared log-response amplitude
  )
{
  if (feedback.empty()) {
    if (0.0 != amplitude) {
      spdlog::critical("3pcf interface: a feedback amplitude without "
        "response tables has no meaning");
      std::exit(1);
    }
    threepcf_bridge_set_feedback(NULL, 0, NULL, 0, NULL, 0, NULL, 0,
        NULL, NULL, 0, 0, 0.0);
    return;
  }

  // Validation: exactly the six table arrays plus boost and clamp, each
  // array a finite contiguous float64 vector.
  const char* names[6] = {"z", "logk", "logu", "v", "log_power",
    "log_bispectrum"};
  if (!(8 == feedback.size()
        && feedback.contains("boost") && feedback.contains("clamp"))) {
    spdlog::critical("3pcf interface: feedback requires six arrays "
      "plus boost and clamp");
    std::exit(1);
  }

  std::vector<array_3pcf> arrays;
  for (int index=0; 6 > index; index++) {
    if (!(feedback.contains(names[index])
          && array_3pcf::check_(feedback[names[index]]))) {
      spdlog::critical("3pcf interface: feedback arrays must be "
        "contiguous float64 vectors");
      std::exit(1);
    }
    arrays.push_back(py::reinterpret_borrow<array_3pcf>(
      feedback[names[index]]));
    rank_3pcf(arrays.back(), 1, names[index]);
    finite_3pcf(arrays.back(), names[index]);
  }

  // The first four arrays are the axes z, logk, logu and v.
  const size_t nz = static_cast<size_t>(arrays[0].size());
  const size_t nk = static_cast<size_t>(arrays[1].size());
  const size_t nu = static_cast<size_t>(arrays[2].size());
  const size_t nv = static_cast<size_t>(arrays[3].size());
  // one chained check, as in the model factory: every axis fits an
  // int, the products cannot wrap, and the flattened tables match
  if (!(INT_MAX >= nz && INT_MAX >= nk && INT_MAX >= nu && INT_MAX >= nv
        && nz <= SIZE_MAX/nk && nz*nk <= SIZE_MAX/nu
        && nz*nk*nu <= SIZE_MAX/nv
        && static_cast<size_t>(arrays[4].size()) == nz*nk
        && static_cast<size_t>(arrays[5].size()) == nz*nk*nu*nv)) {
    spdlog::critical("3pcf interface: flattened feedback arrays "
      "disagree with their axes");
    std::exit(1);
  }

  // The C bridge copies every table before it releases the old ones.
  threepcf_bridge_set_feedback(
      arrays[0].data(), static_cast<int>(nz),
      arrays[1].data(), static_cast<int>(nk),
      arrays[2].data(), static_cast<int>(nu),
      arrays[3].data(), static_cast<int>(nv),
      arrays[4].data(), arrays[5].data(),
      py::cast<int>(feedback["boost"]),
      py::cast<int>(feedback["clamp"]), amplitude);
}

// ---------------------------------------------------------------------------
// Supplied baseline bispectrum. The matter bispectrum
// B(k_1, k_2, k_3; z) enters the model as a table over four axes in
// the sorted-triangle convention of physics_3pcf.h. With the sides
// sorted as a <= b <= c, the axes are
//   z    - the redshift;
//   logk - log k of the middle side, k = b;
//   logu - log u of the side ratio u = a/b;
//   v    - the shape coordinate v = (c - b)/a.
//
// The dictionary carries those four axis arrays, the flattened table
// log_bispectrum, and two switches: boost (dense intervals per loaded
// interval) and clamp (1 clamps an out-of-domain evaluation to the
// table edge instead of refusing it).
//
// omega_m_z supplies the matter fraction Omega_m(z) on the core
// background redshift grid. sigma8 is the rms linear fluctuation in
// spheres of 8 Mpc/h at z = 0. Compatibility: the bridge stores sigma8
// with the table and forwards it to the model input, which never uses
// it to rescale power (physics_3pcf.h).
//
// The C bridge copies every array before returning, exactly as the
// direct model factories do, so the caller may free or reuse its NumPy
// buffers afterwards. Passing None clears only the bispectrum override:
// the background scalars of set_scalars keep their values, and model
// owners built earlier stay valid.
//
// Refuses: a dictionary without omega_m_z and sigma8, missing or
// extra dictionary keys, non-contiguous or nonfinite arrays, an axis
// with fewer than four nodes (cubic interpolation needs four), and a
// flattened table whose length is not the product of the axis
// lengths.
// ---------------------------------------------------------------------------
static void bridge_baseline_3pcf(
  const py::object& baseline, // five arrays plus boost and clamp; None clears
  const py::object& omega_m_z, // matter fraction on core background z
  const py::object& sigma8 // required positive normalization when installing
)
{
  if (baseline.is_none()) {
    threepcf_bridge_set_baseline_bispectrum(NULL, NULL, 0, 0.0);
    return;
  }

  // Installing needs a dictionary and both companion scalars.
  if (!(py::isinstance<py::dict>(baseline))) {
    throw py::value_error(
      "baseline must be a dictionary or None");
  }
  if (omega_m_z.is_none() || sigma8.is_none()) {
    throw py::value_error("baseline requires omega_m_z and sigma8");
  }

  // Exactly seven keys: the five arrays named below, boost and clamp.
  const py::dict dictionary = py::cast<py::dict>(baseline);
  const char* names[5] = {"z", "logk", "logu", "v", "log_bispectrum"};
  if (!(7 == dictionary.size())) {
    throw py::value_error(
      "baseline requires five arrays, boost and clamp");
  }
  if (!(dictionary.contains("boost"))) {
    throw py::value_error(
      "baseline boost is missing");
  }
  if (!(dictionary.contains("clamp"))) {
    throw py::value_error(
      "baseline clamp is missing");
  }

  // Validate each array in turn while accumulating the product of the
  // four axis lengths under an overflow guard: the flattened table
  // must hold exactly nz*nk*nu*nv values, and that product must fit
  // the C int storage bound before the bridge allocates anything.
  std::vector<array_3pcf> arrays;
  size_t size = 1;
  for (int axis=0; 5 > axis; axis++) {
    if (!(dictionary.contains(names[axis]))) {
      throw py::value_error(
        "baseline array is missing");
    }
    if (!(array_3pcf::check_(dictionary[names[axis]]))) {
      throw py::value_error(
        "baseline arrays must be contiguous float64 vectors");
    }
    arrays.push_back(py::reinterpret_borrow<array_3pcf>(
      dictionary[names[axis]]));
    rank_3pcf(arrays.back(), 1, names[axis]);
    finite_3pcf(arrays.back(), names[axis]);

    // Only the four axes enter the node count and the product; the
    // fifth array is the flattened table itself.
    if (4 > axis) {
      const size_t count = arrays.back().size();
      if (!(4 <= count)) {
        throw py::value_error(
          "baseline axes need four nodes");
      }
      if (!(count <= INT_MAX/size)) {
        throw py::value_error(
          "baseline dimensions exceed C storage");
      }
      size *= count;
    }
  }

  // The table length must equal the product of the four axis lengths.
  if (!(size == static_cast<size_t>(arrays[4].size()))) {
    throw py::value_error(
      "baseline values disagree with axis sizes");
  }

  // Omega_m(z) on the core background grid: one finite float64 vector.
  if (!(array_3pcf::check_(omega_m_z))) {
    throw py::value_error(
      "omega_m_z must be a contiguous float64 vector");
  }
  const array_3pcf matter_fraction =
      py::reinterpret_borrow<array_3pcf>(omega_m_z);
  const double* fractions = bridge_vector_3pcf(matter_fraction, "omega_m_z");

  // Assemble the plain C view of the validated arrays. The bridge
  // copies through this view before the call returns, so the view may
  // point at borrowed NumPy storage.
  baseline_input_3pcf input = {};
  input.nz = static_cast<int>(arrays[0].size());
  input.nk = static_cast<int>(arrays[1].size());
  input.nu = static_cast<int>(arrays[2].size());
  input.nv = static_cast<int>(arrays[3].size());
  input.z = arrays[0].data();
  input.logk = arrays[1].data();
  input.logu = arrays[2].data();
  input.v = arrays[3].data();
  input.log_bispectrum = arrays[4].data();
  input.boost = py::cast<int>(dictionary["boost"]);
  input.clamp = py::cast<int>(dictionary["clamp"]);
  threepcf_bridge_set_baseline_bispectrum(&input, fractions,
    static_cast<int>(matter_fraction.size()), py::cast<double>(sigma8));
}

// ---------------------------------------------------------------------------
// Owned variance snapshot from the installed linear power. The matter
// variance sigma^2(R,z) describes density fluctuations smoothed on
// scale R. With variance_source set to shared, Python BiHalofit uses
// the fit block below to prepare B. The C projection reads B directly.
// The caller owns each returned array, so changing cosmology cannot
// alter a snapshot the caller already holds.
//
// At each requested redshift the fit block holds
//   rnl    - R_nl, the radius where the Gaussian-smoothed variance
//            reaches one;
//   neff   - n_eff, the effective spectral slope at that radius;
//   sigma8 - the top-hat rms in spheres of 8 Mpc/h.
//
// The halo block holds, for every (z, mass) pair, the top-hat variance
// sigma^2(M) and its logarithmic slope d ln sigma / d ln M. The mass
// maps to a smoothing radius through
//
//   R^3 = 3 M / (4 pi reference_rho);
//
// a reference_rho of zero selects the core matter density, which the
// result reports as core_rho either way.
//
// This serial entry keeps the GIL: the lazy shared builders read the
// global power tables, and another Python thread must not replace
// those tables halfway through. The builders themselves still use
// their usual OpenMP workers.
//
// Parameters: on the signature below.
//
// Returns:
//   a dictionary of owned arrays - z, mass, rnl, neff, sigma8,
//   halo_sigma2, halo_dlnsigma_dlnm - plus the scalars core_rho and
//   reference_rho
//
// Refuses: non-contiguous or nonfinite inputs, a mass table that is
// not one vector, and node counts whose product exceeds INT_MAX.
// ---------------------------------------------------------------------------
static py::dict bridge_variance_snapshot_3pcf(
  const array_3pcf& z, // requested increasing redshifts [nz]
  const py::object& mass_values, // mass nodes [nmass], or None
  const double reference_rho, // reference matter density; zero selects core
  const bool include_fit // include Gaussian radius, slope and sigma8
)
{
  bridge_vector_3pcf(z, "variance redshifts");

  // Masses are optional: None leaves an empty mass vector and halo block.
  array_3pcf mass(0);
  if (!mass_values.is_none()) {
    if (!array_3pcf::check_(mass_values)) {
      spdlog::critical("3pcf variance snapshot: masses must be contiguous "
        "float64 values");
      std::exit(1);
    }
    mass = py::reinterpret_borrow<array_3pcf>(mass_values);
    if (1 != mass.ndim()
        || INT_MAX < mass.size()) {
      spdlog::critical("3pcf variance snapshot: masses must be one vector "
        "with at most INT_MAX entries");
      std::exit(1);
    }
    finite_3pcf(mass, "variance masses");
  }

  // The halo block has nz*nmass entries; that count must fit a C int.
  if (0 < mass.size()
      && INT_MAX/mass.size() < z.size()) {
    spdlog::critical("3pcf variance snapshot: redshift times mass count "
      "exceeds INT_MAX");
    std::exit(1);
  }

  // Allocate the outputs the C snapshot fills. Skipping the fit block
  // shrinks its three arrays to length zero rather than omitting
  // dictionary keys, so callers always read one fixed layout.
  const py::ssize_t fit_count = include_fit ? z.size() : 0;
  array_3pcf rnl(fit_count);
  array_3pcf neff(fit_count);
  array_3pcf sigma8(fit_count);
  array_3pcf halo_sigma2({z.size(), mass.size()});
  array_3pcf halo_slope({z.size(), mass.size()});
  const double core_rho = threepcf_core_variance_snapshot(
    static_cast<int>(z.size()), z.data(), static_cast<int>(mass.size()),
    mass.data(), reference_rho, include_fit ? 1 : 0, rnl.mutable_data(),
    neff.mutable_data(), sigma8.mutable_data(), halo_sigma2.mutable_data(),
    halo_slope.mutable_data());
  finite_3pcf(rnl, "variance nonlinear radii");
  finite_3pcf(neff, "variance effective slopes");
  finite_3pcf(sigma8, "variance sigma8");
  finite_3pcf(halo_sigma2, "halo variances");
  finite_3pcf(halo_slope, "halo logarithmic slopes");

  // Copy the request axes as well, so the returned dictionary stands
  // alone even when the caller later mutates its input arrays.
  array_3pcf owned_z(z.size());
  array_3pcf owned_mass(mass.size());
  std::copy_n(z.data(), z.size(), owned_z.mutable_data());
  std::copy_n(mass.data(), mass.size(), owned_mass.mutable_data());
  py::dict result;
  result["z"] = owned_z;
  result["mass"] = owned_mass;
  result["rnl"] = rnl;
  result["neff"] = neff;
  result["sigma8"] = sigma8;
  result["halo_sigma2"] = halo_sigma2;
  result["halo_dlnsigma_dlnm"] = halo_slope;
  result["core_rho"] = core_rho;
  result["reference_rho"] = 0.0 == reference_rho ? core_rho : reference_rho;
  return result;
}

// Register the core submodule: the bridge between Cosmolike's global
// structs and the three-point model (threepcf.h).
static void bind_threepcf_core_bridge(
  py::module_& module // Python module receiving the bindings
)
{
  py::module_ core = module.def_submodule("core",
      "Bridge between Cosmolike's global structs and the three-point "
      "model: struct installers, supplied-tier setters and the cached "
      "model_from_core factory (threepcf.h).");

  // --- shared variance tables --------------------------------------------
  core.def("variance_snapshot", &bridge_variance_snapshot_3pcf,
      py::arg("z").noconvert(), py::arg("mass") = py::none(),
      py::arg("reference_rho") = 0.0, py::arg("include_fit") = true,
      "Copy total-matter variance quantities from the installed linear "
      "power into independent arrays without changing cosmology. "
      "Python BiHalofit can use the Gaussian radius rnl and slope neff "
      "together with the top-hat sigma8. For halo quantities alone, "
      "pass mass and include_fit=False to leave those three arrays empty. "
      "reference_rho fixes R^3 = 3 M/(4 pi rho). Zero selects the core "
      "matter density. Halo slopes are d ln sigma/d ln M.");

  // A [](...) {...} argument is a lambda, an unnamed function that def
  // stores as the Python callable.
  core.def("default_variance_sampling", []() {
    const threepcf_variance_sampling sampling =
        threepcf_core_default_variance_sampling();
    py::dict result;
    result["mass_nodes"] = sampling.mass_nodes;
    result["scale_factor_nodes"] = sampling.scale_factor_nodes;
    result["gaussian_radius_nodes"] = sampling.gaussian_radius_nodes;
    result["gaussian_scale_factor_nodes"] =
        sampling.gaussian_scale_factor_nodes;
    result["gaussian_inverse_nodes"] = sampling.gaussian_inverse_nodes;
    return result;
  }, "Return the reset defaults without changing any core state.");

  core.def("variance_sampling", []() {
    const threepcf_variance_sampling sampling =
        threepcf_core_variance_sampling();
    py::dict result;
    result["mass_nodes"] = sampling.mass_nodes;
    result["scale_factor_nodes"] = sampling.scale_factor_nodes;
    result["gaussian_radius_nodes"] = sampling.gaussian_radius_nodes;
    result["gaussian_scale_factor_nodes"] =
        sampling.gaussian_scale_factor_nodes;
    result["gaussian_inverse_nodes"] = sampling.gaussian_inverse_nodes;
    return result;
  }, "Return the five current shared variance table counts. Read "
     "them once after initial_setup as the baseline, refine that "
     "baseline, and install the result with set_variance_sampling.");

  core.def("set_variance_sampling", [](
    const int mass_nodes, // top-hat ln(M) sampling
    const int scale_factor_nodes, // top-hat a sampling
    const int gaussian_radius_nodes, // Gaussian ln(R) sampling
    const int gaussian_scale_factor_nodes, // Gaussian a sampling
    const int gaussian_inverse_nodes // Gaussian inverse-table sampling
  ) {
    // Aggregate initialization fills the struct fields in declaration
    // order (threepcf.h), the order this list follows.
    const threepcf_variance_sampling sampling = {
      mass_nodes, scale_factor_nodes, gaussian_radius_nodes,
      gaussian_scale_factor_nodes, gaussian_inverse_nodes
    };
    threepcf_core_set_variance_sampling(&sampling);
  }, "Install all five shared variance node counts together; "
     "reinstalling unchanged counts keeps the caches. Derive a "
     "refinement from a saved baseline, never from an already refined "
     "result, so repeated initialization cannot compound a boost.",
      py::arg("mass_nodes").noconvert(),
      py::arg("scale_factor_nodes").noconvert(),
      py::arg("gaussian_radius_nodes").noconvert(),
      py::arg("gaussian_scale_factor_nodes").noconvert(),
      py::arg("gaussian_inverse_nodes").noconvert());

  // --- supplied tier -----------------------------------------------------
  core.def("set_scalars", &threepcf_bridge_set_scalars,
      "Supply the background scalars the global structs do not hold: "
      "the spectral index n_s, sigma8 at z = 0, and the dark-energy "
      "equation of state w(a) = w0 + wa (1 - a). Changing them "
      "invalidates a supplied baseline bispectrum, so resupply that "
      "table after a change.",
      py::arg("ns"), py::arg("sigma8"), py::arg("w0"), py::arg("wa"));

  core.def("set_los", &threepcf_bridge_set_los,
      "Supply the line-of-sight integral: los_zmin, its lower redshift "
      "end (above zero, below the last background redshift), and nlos, "
      "the order of its Gauss-Legendre rule in the scale factor (at "
      "least two). The model refuses to build before this setter has "
      "run.",
      py::arg("los_zmin"), py::arg("nlos"));

  core.def("set_resolution", &threepcf_bridge_set_resolution,
      "Supply the model preparation resolution (physics_3pcf.h); the "
      "defaults equal the PhysicsModel constructor's.",
      py::arg("kernel_nz") = 101, py::arg("source_readers") = 0,
      py::arg("table_boost") = 8);

  core.def("set_sources", &bridge_sources_3pcf,
      "Supply shifted source densities on their own redshift axis "
      "(None, None clears; the struct-read path then requires every "
      "photo-z shift to be exactly zero).",
      py::arg("source_z") = py::none(), py::arg("sources") = py::none());

  core.def("set_pixel_window", [](
    const py::object& window  // optional W(ell) at integer multipoles; None clears it
  ) {
    if (window.is_none()) {
      threepcf_bridge_set_pixel_window(NULL, 0);
      return;
    }
    if (!(array_3pcf::check_(window))) {
      spdlog::critical("3pcf interface: the pixel window must be a "
        "contiguous float64 vector");
      std::exit(1);
    }
    const array_3pcf values = py::reinterpret_borrow<array_3pcf>(window);
    threepcf_bridge_set_pixel_window(
        bridge_vector_3pcf(values, "pixel window"),
        static_cast<int>(values.size()));
  }, "Supply the angular pixel window W(ell), sampled at the integer "
     "multipoles ell = 0..n-1. None clears it; no window is a valid "
     "state.",
      py::arg("window") = py::none());

  core.def("set_feedback", &bridge_feedback_3pcf,
      "Supply the paired hydro/DMO (dark-matter-only) baryonic "
      "response tables and the shared log-response amplitude; an "
      "empty dict with amplitude 0 clears the stored response.",
      py::arg("feedback") = py::dict(), py::arg("amplitude") = 0.0);

  core.def("set_baseline_bispectrum", &bridge_baseline_3pcf,
      "Supply the absolute matter bispectrum table B(k_1, k_2, k_3; z) "
      "together with Omega_m(z) on the core background grid and "
      "sigma8. None clears only the bispectrum override; existing "
      "model owners stay valid.",
      py::arg("baseline") = py::none(),
      py::arg("omega_m_z") = py::none(),
      py::arg("sigma8") = py::none());

  core.def("set_prescriptions", &threepcf_bridge_set_prescriptions,
      "Supply the IA prescription selectors power_mode, ct_mode and "
      "suppress_only (physics_3pcf.h).",
      py::arg("power_mode") = 1, py::arg("ct_mode") = 0,
      py::arg("suppress_only") = 0);

  // --- struct installers (standalone-module equivalents) -----------------
  core.def("set_cosmological_parameters",
      &threepcf_core_set_cosmological_parameters,
      "Install Omega_m (massive neutrinos included), Omega_b, H0 in "
      "km/s/Mpc and omega_nu h^2 into the cosmology struct.",
      py::arg("omega_matter"), py::arg("omega_baryon"),
      py::arg("hubble"), py::arg("omega_nu_h2") = 0.0);

  core.def("set_distances", [](
    const array_3pcf& z, // redshift coordinates of the supplied values
    const array_3pcf& chi // comoving distances at each z, in Mpc/h
  ) {
    rank_3pcf(z, 1, "z");
    rank_3pcf(chi, 1, "chi");
    finite_3pcf(z, "z");
    finite_3pcf(chi, "chi");
    if (!(z.size() == chi.size())) {
      spdlog::critical("3pcf interface: z and chi sizes disagree");
      std::exit(1);
    }
    threepcf_core_set_distances(z.data(), chi.data(),
        static_cast<int>(z.size()));
  }, "Install chi(z) in Mpc/h into the cosmology struct.",
      py::arg("z").noconvert(), py::arg("chi").noconvert());

  core.def("set_growth", [](
    const array_3pcf& z, // redshift coordinates of the supplied values
    const array_3pcf& G // growth table G(z)=(1+z)D(z)
  ) {
    rank_3pcf(z, 1, "z");
    rank_3pcf(G, 1, "G");
    finite_3pcf(z, "z");
    finite_3pcf(G, "G");
    if (!(z.size() == G.size())) {
      spdlog::critical("3pcf interface: z and G sizes disagree");
      std::exit(1);
    }
    threepcf_core_set_growth(z.data(), G.data(),
        static_cast<int>(z.size()));
  }, "Install G(z) with D = G * a into the cosmology struct.",
      py::arg("z").noconvert(), py::arg("G").noconvert());

  // one lambda serves both power installers: same layout, same units
  const auto power_installer = [](
    const array_3pcf& log10k, // uniform log10 k coordinates, k in h/Mpc
    const array_3pcf& z, // redshift coordinates of the supplied values
    const array_3pcf& lnP, // flattened ln P [k,z], P in (Mpc/h)^3
    const bool linear  // true installs linear power; false installs nonlinear power
  ) {
    rank_3pcf(log10k, 1, "log10k");
    rank_3pcf(z, 1, "z");
    rank_3pcf(lnP, 1, "lnP");
    finite_3pcf(log10k, "log10k");
    finite_3pcf(z, "z");
    finite_3pcf(lnP, "lnP");
    if (!(lnP.size() == log10k.size()*z.size())) {
      spdlog::critical("3pcf interface: lnP must hold nk*nz entries "
        "flattened as lnP[i*nz + j]");
      std::exit(1);
    }

    // The flag alone picks the core table; layout and units agree.
    if (linear) {
      threepcf_core_set_linear_power_spectrum(log10k.data(),
          static_cast<int>(log10k.size()), z.data(),
          static_cast<int>(z.size()), lnP.data());
    }
    else {
      threepcf_core_set_non_linear_power_spectrum(log10k.data(),
          static_cast<int>(log10k.size()), z.data(),
          static_cast<int>(z.size()), lnP.data());
    }
  };

  // [power_installer] copies that local lambda into each binding, so the
  // bindings keep it after this function returns.
  core.def("set_linear_power_spectrum", [power_installer](
      const array_3pcf& log10k, // uniform log10 k coordinates, k in h/Mpc
      const array_3pcf& z, // redshift coordinates of the supplied values
      const array_3pcf& lnP // flattened ln P [k,z], P in (Mpc/h)^3
  ) {
    power_installer(log10k, z, lnP, true);
  }, "Install ln P_lin(log10 k, z), flattened as lnP[i*nz + j], into "
      "the cosmology struct (k in h/Mpc, P in (Mpc/h)^3).",
      py::arg("log10k").noconvert(), py::arg("z").noconvert(),
      py::arg("lnP").noconvert());

  core.def("set_non_linear_power_spectrum", [power_installer](
      const array_3pcf& log10k, // uniform log10 k coordinates, k in h/Mpc
      const array_3pcf& z, // redshift coordinates of the supplied values
      const array_3pcf& lnP // flattened ln P [k,z], P in (Mpc/h)^3
  ) {
    power_installer(log10k, z, lnP, false);
  }, "Install ln P_nonlin(log10 k, z), same layout and units as the "
      "linear installer.",
      py::arg("log10k").noconvert(), py::arg("z").noconvert(),
      py::arg("lnP").noconvert());

  core.def("set_source_sample_size",
      &threepcf_core_set_source_sample_size,
      "Declare the number of source tomographic bins.",
      py::arg("ntomo"));

  core.def("set_source_sample", [](
    const array_3pcf& nofz // redshift column followed by source-density columns
  ) {
    rank_3pcf(nofz, 2, "nofz");
    finite_3pcf(nofz, "nofz");
    if (!(2 <= nofz.shape(1))) {
      spdlog::critical("3pcf interface: the n(z) table needs a z "
        "column plus at least one bin column");
      std::exit(1);
    }
    threepcf_core_set_source_sample(nofz.data(),
        static_cast<int>(nofz.shape(0)),
        static_cast<int>(nofz.shape(1)) - 1);
  }, "Install the source n(z) table [nzbins, ntomo+1] (column 0 is "
      "the redshift axis) into the redshift struct.",
      py::arg("nofz").noconvert());

  core.def("set_nuisance_shear_photoz", [](
    const array_3pcf& bias // one source photo-z displacement per bin
  ) {
    threepcf_core_set_nuisance_shear_photoz(
        bridge_vector_3pcf(bias, "photo-z shifts"),
        static_cast<int>(bias.size()));
  }, "Install the per-bin source photo-z shifts.",
      py::arg("bias").noconvert());

  core.def("init_IA", [](const int ia_model,
                         const int ia_redshift_evolution,
                         const int ia_code) {
      if (0 != ia_code) {
        spdlog::critical("3pcf bridge supports only IA_code = 0 "
                         "(C-FAST-PT); got {}", ia_code);
        std::exit(1);
      }
      threepcf_core_init_ia(ia_model, ia_redshift_evolution, ia_code);
    },
      "Install the IA registry flags and C-FAST-PT backend (IA_code = 0).",
      py::arg("ia_model").none(false).noconvert(),
      py::arg("ia_redshift_evolution").none(false).noconvert(),
      py::arg("ia_code").none(false).noconvert());

  core.def("set_nuisance_ia", [](
    const array_3pcf& A1, // linear tidal-alignment parameters
    const array_3pcf& A2, // quadratic tidal-torquing parameters
    const array_3pcf& B_TA  // density-weighting parameters of the alignment model
  ) {
    rank_3pcf(A1, 1, "A1");
    rank_3pcf(A2, 1, "A2");
    rank_3pcf(B_TA, 1, "B_TA");
    finite_3pcf(A1, "A1");
    finite_3pcf(A2, "A2");
    finite_3pcf(B_TA, "B_TA");
    if (!(A1.size() == A2.size() && A1.size() == B_TA.size())) {
      spdlog::critical("3pcf interface: IA amplitude sizes disagree");
      std::exit(1);
    }
    threepcf_core_set_nuisance_ia(A1.data(), A2.data(), B_TA.data(),
        static_cast<int>(A1.size()));
  }, "Install the IA amplitudes for the active nuisance.IA mode.",
      py::arg("A1").noconvert(), py::arg("A2").noconvert(),
      py::arg("B_TA").noconvert());

  core.def("set_nuisance_ia_ct", &threepcf_core_set_nuisance_ia_ct,
      "Install the velocity-shear amplitude C_t (nuisance.ia[1][2]).",
      py::arg("ct"));

  // Both initial_setup bindings are full resets: this one also clears the
  // validated joint dataset, as the top-level initial_setup does, so a
  // notebook that resets through either can never score a new prediction
  // against the previous dataset.
  core.def("initial_setup", []() {
    threepcf_core_initial_setup();
    reset_threepcf_state();
  }, "Reset the global structs, the bridge and the joint dataset, as "
     "initial_setup does in full-core builds.");

  // --- translations and the factory --------------------------------------
  core.def("ia_parameters_from_core", &ia_parameters_from_core_3pcf,
      "Translate the stored nuisance IA state into the model's "
      "parameter dictionary (the single conversion site in "
      "threepcf.c).");

  core.def("model_from_core", &model_from_core_3pcf,
      "Return the cached PhysicsModel built from the global structs "
      "and the supplied tier; rebuilds only when the two-tier guard "
      "reports a change.");

  core.def("model_generation", []() {
    return threepcf_bridge_generation();
  }, "Return the build generation of the cached model: it starts at "
     "zero and advances on every rebuild, so a caller can observe "
     "rebuilds without comparing model objects.");
}



// ---------------------------------------------------------------------------
// symmetric_covariance_3pcf: refuse a covariance whose two triangles
// disagree, then average them.
//
// Each difference C_ij - C_ji is compared with sqrt(C_ii C_jj), the
// size of its own rows and columns: in these correlation units the test
// does not depend on the units of each observable.
//
// A tolerance in the matrix's own units would refuse an asymmetric
// matrix in one unit system and accept the same matrix after a change
// of units. Map3 (aperture third moment) entries are many orders of
// magnitude below xi entries, so one absolute scale cannot serve both.
//
// Every entry must be finite and the diagonal positive first, or that
// scale is undefined. The comparison is written as !(difference <=
// bound), so a NaN difference also fails.
//
// The dimensionless bound 1e-10 is far above the roundoff of a product
// such as T C T^T and far below any real disagreement; only differences
// within it are averaged away. The Cholesky factorization that follows
// reads one triangle, so without this test it would silently pick one
// of two different symmetric matrices.
// ---------------------------------------------------------------------------
static void symmetric_covariance_3pcf(
  arma::mat& matrix, // square, finite covariance; averaged in place
  const char* name // matrix named in the refusal
)
{
  const arma::vec diagonal = matrix.diag();
  if (!matrix.is_finite() || arma::any(diagonal <= 0.0)) {
    throw py::value_error(std::string(name) + " needs a positive diagonal.");
  }

  // Compare the lower triangle with the upper one in correlation units.
  const arma::vec scale = arma::sqrt(diagonal);
  for (arma::uword j=0; j<matrix.n_cols; j++) {
    for (arma::uword i=j+1; i<matrix.n_rows; i++) {
      if (!(std::abs(matrix(i,j) - matrix(j,i)) <= 1.e-10*scale(i)*scale(j))) {
        throw py::value_error(std::string(name) + " is not symmetric "
          "in correlation units; check its row ordering.");
      }
    }
  }
  matrix = 0.5*(matrix + matrix.t());
}



// ---------------------------------------------------------------------------
// IP3PCF: the joint measurement state for the combined two-point plus
// three-point likelihood. It follows IP, the measurement class of
// generic_interface.hpp (mask, data vector and covariance). Both are
// singletons: classes with exactly one instance per process, reached
// through get_instance(). The one dataset is replaced as a whole or not
// at all.
//
// The full vector stacks the rows as [two-point rows, three-point rows]
// in the supplied order, and the caller selects the rows that enter the
// likelihood by index.
//
// Row selection happens on both covariance axes before any inversion.
// The order matters: cutting rows and columns out of the covariance
// and then inverting gives the likelihood of the kept measurements
// alone, while cutting an already inverted matrix would condition on
// the discarded measurements instead - a different, wrong,
// distribution.
//
// After selection an optional compression matrix T maps the kept
// vector to a shorter one, with covariance T C T^T. Everything
// downstream (Cholesky, chi-squared, likelihood) sees only the
// compressed quantities.
//
// The likelihood is
//   - Gaussian when the covariance is analytic (mock_count = 0);
//   - the t-distribution of Percival et al., arXiv:2108.10402, when the
//     covariance is estimated from mock_count simulated catalogues. It
//     widens the tails to account for the noise in that estimate.
// ---------------------------------------------------------------------------
class IP3PCF
{
public:
  // Return the one process-wide instance; C++ builds it on first use.
  static IP3PCF& get_instance()
  {
    static IP3PCF instance;
    return instance;
  }

  // Forget the dataset: clear every stored array and scalar and mark the
  // state as not ready, so every query refuses until set_data runs.
  void reset()
  {
    this->ready_ = false;
    this->data_.reset();
    this->covariance_.reset();
    this->cholesky_.reset();
    this->compression_.reset();
    this->selected_.reset();
    this->mask_.reset();
    this->full_size_ = 0;
    this->mock_count_ = 0;
    this->exponent_ = 0.0;
    this->log_normalization_ = 0.0;
  }

  // Validate and install one dataset: select rows, symmetrize, apply the
  // optional compression, factor the covariance and fix the likelihood
  // normalization. A refused input leaves no dataset.
  void set_data(
    const array_3pcf& data, // measured joint vector before selection
    const array_3pcf& covariance, // full C22, C23, C32 and C33 blocks
    const int_array_3pcf& indices, // selected row indices, in requested order
    const array_3pcf& compression, // [Ncompressed,Nselected]; 0 by 0: none
    const int mock_count, // zero: Gaussian; otherwise raw sample covariance
    const int parameter_count // varied mean parameters for Percival exponent
  )
  {
    // The previous dataset is forgotten before any check: a refused
    // input then leaves no dataset at all, so a caller that catches the
    // error cannot go on scoring predictions against the old data.
    this->reset();

    if (1 != data.ndim() || 2 != covariance.ndim() || 1 != indices.ndim()
        || covariance.shape(0) != data.size()
        || covariance.shape(1) != data.size() || 0 == indices.size()) {
      throw py::value_error(
          "Joint data, covariance and selected rows disagree.");
    }
    // The typed reads below need memory aligned for each element type
    // (aligned_3pcf, 3pcf/threepcf_interface.hpp). An empty compression
    // matrix has no element to read, so only a nonempty one is checked.
    aligned_3pcf(data, alignof(double), "data");
    aligned_3pcf(covariance, alignof(double), "covariance");
    aligned_3pcf(indices, alignof(int), "indices");
    if (0 != compression.size()) {
      aligned_3pcf(compression, alignof(double), "compression");
    }
    // Row selection. unchecked<N> hands back a raw typed view without
    // per-element bounds checks; the shape guard above already proved
    // the dimensions. Each requested index must name a distinct row of
    // the full vector: the mask records membership, observed gathers
    // the kept data values, and reduced gathers the kept covariance
    // block on both axes.
    //
    // A Python-side mutation cannot reach the stored dataset: observed
    // and reduced are owned Armadillo copies.
    const auto values = data.unchecked<1>();
    const auto matrix = covariance.unchecked<2>();
    const auto rows = indices.unchecked<1>();
    arma::uvec selected(indices.size());
    arma::ivec mask(data.size(), arma::fill::zeros);
    arma::vec observed(indices.size());
    arma::mat reduced(indices.size(), indices.size());
    for (py::ssize_t i=0; i<indices.size(); i++) {
      const int row = rows(i);
      if (row < 0 || row >= data.size() || 0 != mask(row)) {
        throw py::value_error("Joint indices must be distinct valid rows.");
      }
      mask(row) = 1;
      selected(i) = row;
      observed(i) = values(row);
    }

    // Gather the kept block; it must be finite and agree with its
    // transpose before any factorization reads one triangle.
    for (arma::uword i=0; i<selected.n_elem; i++) {
      for (arma::uword j=0; j<selected.n_elem; j++) {
        reduced(i,j) = matrix(selected(i),selected(j));
      }
    }
    if (!observed.is_finite() || !reduced.is_finite()) {
      throw py::value_error("Selected joint data need finite covariance.");
    }
    symmetric_covariance_3pcf(reduced, "Selected joint covariance");

    // Optional compression. A [Ncompressed, Nselected] matrix T
    // replaces the selected vector by T d and its covariance by
    // T C T^T.
    //
    // - A 0 by 0 matrix means no compression; the likelihood sends it
    //   to keep every selected row. transform then stays empty, and
    //   select() skips the product.
    // - A 0 by n matrix is refused: T d would be an empty vector, so
    //   all selected data would be thrown away.
    // - Any other matrix needs one column per selected row.
    arma::mat transform;
    const bool uncompressed = 2 == compression.ndim() &&
        0 == compression.shape(0) && 0 == compression.shape(1);
    if (!uncompressed) {
      if (2 != compression.ndim() ||
          compression.shape(1) != indices.size()) {
        throw py::value_error("Compression columns must match selected data.");
      }
      if (0 == compression.shape(0)) {
        throw py::value_error("Compression needs at least one output row.");
      }
      const auto input = compression.unchecked<2>();
      transform.set_size(compression.shape(0), compression.shape(1));
      for (arma::uword i=0; i<transform.n_rows; i++) {
        for (arma::uword j=0; j<transform.n_cols; j++) {
          transform(i,j) = input(i,j);
        }
      }
      if (!transform.is_finite()) {
        throw py::value_error("Compression matrix must be finite.");
      }
      // Finite factors can still overflow in these products.
      observed = transform*observed;
      reduced = transform*reduced*transform.t();
      if (!observed.is_finite() || !reduced.is_finite()) {
        throw py::value_error("Compressed joint data must be finite.");
      }
      // T C T^T is symmetric only up to roundoff; a degenerate T can
      // also leave a zero diagonal, refused here before the Cholesky.
      symmetric_covariance_3pcf(reduced, "Compressed joint covariance");
    }

    // Cholesky factorization: chol finds the lower-triangular L with
    // L L^T = C. Only a positive-definite C has such a factor, so a
    // failed call doubles as the definiteness check. The chi-squared
    // later solves one triangular system with L instead of ever
    // forming C^{-1}.
    arma::mat lower;
    if (!arma::chol(lower, reduced, "lower")) {
      throw py::value_error("Selected covariance must be positive definite.");
    }

    // Likelihood normalization. The log-determinant follows from the
    // factor: |C| = |L|^2 and the determinant of a triangular matrix
    // is the product of its diagonal. The Gaussian case uses
    // -(Nd ln(2 pi) + ln|C|)/2.
    const double dimension = observed.n_elem;
    const double logdet = 2.0*arma::sum(arma::log(lower.diag()));
    const double pi = std::acos(-1.0);
    double exponent = 0.0;
    double normalization = -0.5*(dimension*std::log(2.0*pi) + logdet);

    // A covariance estimated from mock_count simulated catalogues is
    // itself noisy. Percival et al. (arXiv:2108.10402) account for
    // that noise by replacing the Gaussian with a t-distribution
    // whose power m (exponent_ here) is set by the mock, data and
    // parameter counts.
    //
    // Its normalization needs the log-Gamma function. The guards keep m
    // in the range where the density is normalizable.
    if (0 != mock_count) {
      if (mock_count <= dimension+4 || parameter_count < 1
          || parameter_count > dimension) {
        throw py::value_error("Percival needs Ns>Nd+4 and 1<=Np<=Nd.");
      }
      const double difference = mock_count-dimension;
      const double correction = (difference-2.0)/
        ((difference-1.0)*(difference-4.0));
      const double product = correction*(dimension-parameter_count);
      exponent = parameter_count+2.0+(mock_count-1.0+product)/(1.0+product);
      if (exponent <= dimension) {
        throw py::value_error(
            "Percival requires m>Nd for a normalized density.");
      }
      normalization = std::lgamma(0.5*exponent) -
        std::lgamma(0.5*(exponent-dimension)) -
        0.5*dimension*std::log(pi*(mock_count-1.0)) - 0.5*logdet;
    }

    // Publish only a fully checked replacement. The reset at the top already
    // removed the previous data, so a failed setup leaves no dataset; changing
    // any mask or compression refactors C.
    //
    // std::move lets each member take over the local array's heap buffer.
    // Small arrays stored inside the object can still be copied.
    this->full_size_ = data.size();
    this->selected_ = std::move(selected);
    this->mask_ = std::move(mask);
    this->data_ = std::move(observed);
    this->covariance_ = std::move(reduced);
    this->cholesky_ = std::move(lower);
    this->compression_ = std::move(transform);
    this->mock_count_ = mock_count;
    this->exponent_ = exponent;
    this->log_normalization_ = normalization;
    this->ready_ = true;
  }

  // Pick the selected rows of a full joint theory vector, in the stored
  // order, and apply the stored compression matrix when there is one.
  arma::vec select(
    const array_3pcf& prediction // full joint theory vector
  ) const
  {
    this->require_data();
    if (1 != prediction.ndim() ||
        prediction.size() != this->full_size_) {
      throw py::value_error("Joint theory vector has the wrong full length.");
    }
    aligned_3pcf(prediction, alignof(double), "joint theory");

    // Gather in the stored order, then compress like the data.
    const auto values = prediction.unchecked<1>();
    arma::vec selected(this->selected_.n_elem);
    for (arma::uword i=0; i<this->selected_.n_elem; i++) {
      selected(i) = values(this->selected_(i));
    }
    if (!selected.is_finite()) {
      throw py::value_error("Selected joint theory must be finite.");
    }
    if (0 != this->compression_.n_elem) {
      selected = this->compression_*selected;
      if (!selected.is_finite()) {
        throw py::value_error("Compressed joint theory must be finite.");
      }
    }
    return selected;
  }

  // Chi-squared of a selected (and compressed) mean against the stored
  // data, computed with the stored Cholesky factor.
  double get_chi2(
    const arma::vec& prediction // selected and optionally compressed mean
  ) const
  {
    this->require_data();
    if (prediction.n_elem != this->data_.n_elem ||
        !prediction.is_finite()) {
      throw py::value_error(
          "Selected mean must have the finite shape of data.");
    }
    // Whitening: solving the triangular system L y = r maps the
    // residual r to a vector y whose covariance is the identity
    // (L is the lower Cholesky factor of C), so the chi-squared
    // r^T C^{-1} r becomes the plain dot product y^T y. One
    // triangular solve replaces every explicit use of C^{-1}.
    const arma::vec residual = prediction-this->data_;
    arma::vec whitened;
    if (!arma::solve(whitened, arma::trimatl(this->cholesky_), residual,
                     arma::solve_opts::fast + arma::solve_opts::no_approx)) {
      throw py::value_error("Joint covariance solve failed.");
    }
    const double chi2 = arma::dot(whitened, whitened);
    if (!std::isfinite(chi2)) {
      throw py::value_error("Joint chi2 is not finite.");
    }
    return chi2;
  }

  // Log likelihood for one chi-squared value, with the stored
  // normalization: Gaussian, or the Percival t-distribution.
  double get_loglike(
    const double chi2 // residual contraction, without parameter priors
  ) const
  {
    this->require_data();
    // Gaussian likelihood for an analytic covariance; the Percival
    // t-distribution otherwise, whose log1p tail falls more slowly
    // than the Gaussian's -chi2/2 and so widens the posterior.
    if (0 == this->mock_count_) {
      return this->log_normalization_ - 0.5*chi2;
    }
    return this->log_normalization_ -
           0.5 * this->exponent_ * std::log1p(chi2 / (this->mock_count_ - 1.0));
  }

  // Refuse every query until set_data has installed a dataset.
  void require_data() const
  {
    if (!this->ready_) {
      throw py::value_error("Initialize joint data before chi2.");
    }
  }

  // Copy of the selected (and compressed) data vector.
  arma::vec data() const
  {
    this->require_data();
    return this->data_;
  }

  // Copy of the selected (and compressed) covariance matrix.
  arma::mat covariance() const
  {
    this->require_data();
    return this->covariance_;
  }

  // Percival exponent m; zero for an analytic covariance.
  double exponent() const
  {
    this->require_data();
    return this->exponent_;
  }

  // Log normalization constant of the likelihood.
  double normalization() const
  {
    this->require_data();
    return this->log_normalization_;
  }

private:
  // Singleton: the constructor is private and copying is deleted, so
  // get_instance() is the only way to reach the object.
  IP3PCF() = default;
  IP3PCF(const IP3PCF&) = delete;
  IP3PCF& operator=(const IP3PCF&) = delete;
  bool ready_ = false;
  py::ssize_t full_size_ = 0;
  int mock_count_ = 0;
  double exponent_ = 0.0;
  double log_normalization_ = 0.0;
  arma::uvec selected_;
  arma::ivec mask_;
  arma::vec data_;
  arma::mat covariance_;
  arma::mat cholesky_;
  arma::mat compression_;
};

// ============================================================================
// [SECTION] ACCURACY RESOLUTION
// ============================================================================
// Numerical controls are resolved here in the interface, as in the
// two-point library, so Python keeps only ordinary dictionaries.
//
// A boost is a refinement multiplier of at least one: it scales a
// sampling or integration count above its baseline without touching
// any physical range or model parameter. Each count uses
//   - one global factor: accuracy_boost for sampling grids, or
//     integration_accuracy_boost for quadratures;
//   - times one individual factor for its stage.
// The line-of-sight stage alone applies both global factors together
// with chi_boost. One knob can refine everything, while a single stage
// stays tunable on its own.
//
// Every helper below derives its count from the original baseline,
// never from an already refined count, so repeating initialization
// cannot square a boost.

// ---------------------------------------------------------------------------
// Validated accuracy dictionary. The result holds every recognized
// control with its default of 1.0, overwritten by the caller's
// entries. Starting from the complete default dictionary makes a
// typo fail loudly instead of silently leaving a stage unrefined.
//
// Returns:
//   a dictionary with one entry per control, each finite and >= 1
//
// Refuses: a non-dictionary argument, an unknown control name, and a
// boolean, nonfinite or sub-unity factor.
// ---------------------------------------------------------------------------
py::dict init_accuracy_3pcf(
  const py::object& value // optional dictionary of global and stage boosts
)
{
  py::dict result;
  const char* names[] = {
    // global factors: sampling grids and quadratures
    "accuracy_boost",
    "integration_accuracy_boost",

    // model preparation: line of sight, kernels, sources, power, feedback
    "chi_boost",
    "kernel_boost",
    "source_boost",
    "power_table_boost",
    "feedback_table_boost",
    "feedback_z_boost",
    "feedback_k_boost",
    "feedback_u_boost",
    "feedback_v_boost",

    // shared variance tables
    "variance_mass_boost",
    "variance_a_boost",
    "variance_radius_boost",
    "variance_inverse_boost",

    // projection grid
    "triangle_boost",
    "multipole_boost",
    "angular_boost",

    // transforms, profile grids, aperture and xi integrals
    "fft_boost",
    "profile_boost",
    "profile_upsample_boost",
    "aperture_ell_boost",
    "aperture_phi_boost",
    "xi_ell_boost",
    "xi_theta_boost",

    // covariance
    "covariance_ell_boost",
    "covariance_window_boost",
    "covariance_phi_boost",
    "covariance_radius_boost",
    "covariance_k_boost",
    "covariance_mass_boost"};

  // Every recognized control starts at 1.0; None keeps the defaults.
  for (const char* name : names) {
    result[name] = 1.0;
  }
  if (value.is_none()) {
    return result;
  }
  if (!py::isinstance<py::dict>(value)) {
    throw py::value_error("Accuracy controls must be a dictionary.");
  }

  // Each supplied entry must name a known control. A Python bool is
  // refused explicitly: py::cast<double> would accept True as 1.0.
  const py::dict supplied = py::cast<py::dict>(value);
  for (auto item : supplied) {
    if (!result.contains(item.first)) {
      throw py::value_error("Unknown accuracy control: " +
        py::cast<std::string>(py::str(item.first)));
    }
    const double factor = py::cast<double>(item.second);
    if (py::isinstance<py::bool_>(item.second) || !std::isfinite(factor)
        || factor < 1.0) {
      throw py::value_error(py::cast<std::string>(item.first) +
        " must be finite and >=1.");
    }
    result[item.first] = factor;
  }
  return result;
}

// ---------------------------------------------------------------------------
// One resolved count. The applied factor is the product of the
// matching global boost and the stage's individual boost. With
// endpoints = true the count describes a closed grid of N nodes and
// N - 1 intervals, so the refinement scales the intervals and adds
// the shared endpoint back: ceil((N - 1)*factor) + 1 keeps both
// edges in place. With endpoints = false the count itself scales.
//
// Returns:
//   the refined count as a C int
//
// Refuses: an unknown stage name, a baseline that is not a positive
// integer, and a resolved count beyond the C int range.
// ---------------------------------------------------------------------------
int accuracy_count_3pcf(
  const py::dict& accuracy, // global and stage multipliers
  const double baseline, // original count, before any refinement
  const std::string& stage, // individual multiplier name
  const bool integration, // choose integration rather than sampling boost
  const bool endpoints // refine N-1 intervals while retaining both endpoints
)
{
  const py::dict controls = init_accuracy_3pcf(accuracy);
  if (!controls.contains(stage.c_str())) {
    throw py::value_error("Unknown accuracy stage: " + stage);
  }
  if (!std::isfinite(baseline) || baseline < 1.0
      || std::floor(baseline) != baseline) {
    throw py::value_error("Baseline count must be a positive integer.");
  }

  // Ceiling in double first, so the range check sees the true count.
  const char* global = integration ? "integration_accuracy_boost" :
    "accuracy_boost";
  const double factor = py::cast<double>(controls[global]) *
    py::cast<double>(controls[stage.c_str()]);
  const double offset = endpoints ? 1.0 : 0.0;
  const double count = std::ceil((baseline-offset)*factor + offset);
  if (!std::isfinite(count) || count > INT_MAX) {
    throw py::value_error("Resolved count exceeds the C int range.");
  }
  return static_cast<int>(count);
}

// ---------------------------------------------------------------------------
// Resolved order of the line-of-sight integral. The model integrates
// the line of sight with a fixed Gauss-Legendre rule in the scale
// factor (physics_3pcf.h), so refinement raises the order of that
// rule, as malloc_gslint_glfixed_scaled (basics.c) does for the Limber
// integrals of cosmo2D.c:
//
//   order  = ceil(count * factor),
//   factor = accuracy_boost * integration_accuracy_boost * chi_boost.
//
// A refined rule places all its nodes anew; it does not keep the nodes
// of the baseline rule.
//
// The product is formed in double, so a large factor cannot overflow
// an int before the range check. The negated comparisons also reject
// a NaN factor, because every comparison with NaN is false.
//
// Returns:
//   the refined Gauss-Legendre order as a C int
//
// Refuses: a count that is not an integer of at least two, a factor
// that is not finite and positive, and an order beyond the C int
// range.
// ---------------------------------------------------------------------------
static int accuracy_los_3pcf(
  const py::dict& accuracy, // global and chi multipliers
  const double count // baseline Gauss-Legendre order, before refinement
)
{
  const py::dict controls = init_accuracy_3pcf(accuracy);
  if (!(std::isfinite(count) && count >= 2.0
        && std::floor(count) == count)) {
    throw py::value_error("LOS order must be an integer of at least two.");
  }

  const double factor = py::cast<double>(controls["accuracy_boost"]) *
    py::cast<double>(controls["integration_accuracy_boost"]) *
    py::cast<double>(controls["chi_boost"]);
  const double order = std::ceil(count*factor);
  if (!(factor > 0.0) || !(order <= INT_MAX)) {
    throw py::value_error("LOS order exceeds the C int range or the "
      "boost product is invalid.");
  }
  return static_cast<int>(order);
}

// ---------------------------------------------------------------------------
// Resolved model preparation settings: the two PhysicsModel
// constructor counts, each refined by its own stage. kernel_nz
// describes a closed grid, so refinement keeps both endpoints;
// table_boost is a plain ratio and scales directly.
// ---------------------------------------------------------------------------
static py::dict accuracy_model_3pcf(
  const py::dict& accuracy, // multipliers applied to the supplied baselines
  const int kernel_nz, // source-window nodes
  const int table_boost // dense-reader interpolation ratio
)
{
  py::dict result;
  result["kernel_nz"] = accuracy_count_3pcf(accuracy, kernel_nz,
    "kernel_boost", false, true);
  result["table_boost"] = accuracy_count_3pcf(accuracy, table_boost,
    "power_table_boost", false, false);
  return result;
}

// ---------------------------------------------------------------------------
// Resolved shared variance sampling. The five counts feed
// set_variance_sampling, whose tables interpolate on closed grids, so
// each count refines as
//
//   N_new = (N - 1) * multiplier + 1,
//
// with the multiplier rounded up to a power of two: original nodes
// survive at their positions, which keeps a refined table comparable to
// its baseline. The boost is capped at 16 so a mistyped global factor
// cannot allocate runaway shared tables.
//
// Refuses: a baseline without exactly the five counts, a count below
// two or non-integer, and a boost above 16.
// ---------------------------------------------------------------------------
static py::dict accuracy_variance_3pcf(
  const py::dict& accuracy, // shared variance sampling multipliers
  const py::dict& baseline // original five variance counts
)
{
  const py::dict controls = init_accuracy_3pcf(accuracy);

  // stages[i] refines names[i]; both scale-factor axes use variance_a_boost.
  const char* names[] = {"mass_nodes", "scale_factor_nodes",
    "gaussian_radius_nodes", "gaussian_scale_factor_nodes",
    "gaussian_inverse_nodes"};
  const char* stages[] = {"variance_mass_boost", "variance_a_boost",
    "variance_radius_boost", "variance_a_boost", "variance_inverse_boost"};
  if (5 != baseline.size()) {
    throw py::value_error("Variance baseline requires five sampling counts.");
  }

  py::dict result;
  for (int i=0; i<5; i++) {
    const double count = py::cast<double>(baseline[names[i]]);
    const double factor = py::cast<double>(controls["accuracy_boost"]) *
      py::cast<double>(controls[stages[i]]);
    if (!std::isfinite(count) || count < 2 || count != std::floor(count)
        || !std::isfinite(factor) || factor > 16.0) {
      throw py::value_error("Variance counts need N>=2 and boost<=16.");
    }

    // Smallest power of two at or above the factor.
    int multiplier = 1;
    while (multiplier < factor) {
      multiplier *= 2;
    }
    const double resolved = (count-1)*multiplier + 1;
    if (resolved > INT_MAX) {
      throw py::value_error("Resolved variance count exceeds the C range.");
    }
    result[names[i]] = static_cast<int>(resolved);
  }
  return result;
}

// ---------------------------------------------------------------------------
// Resolved projection-grid controls. The baseline dictionary carries
// the physical ranges untouched; only the thirteen known counts are
// refined, each through the stage that matches its role:
//   - the seven triangle-grid counts through triangle_boost;
//   - the four multipole counts through multipole_boost;
//   - the two angular-integration counts through angular_boost, an
//     integration stage, so the global integration factor applies.
// The first eleven refine as closed grids that keep both endpoints.
//
// A missing count starts from physics_grid_defaults_3pcf, and
// npsi_log = 0 is a valid switch-off that no boost may turn back on.
// ---------------------------------------------------------------------------
py::dict accuracy_projection_3pcf(
  const py::dict& accuracy, // interpolation and angular-integration multipliers
  const py::dict& baseline // original projection settings and physical ranges
)
{
  // A copy keeps the caller's dictionary and passes the ranges through.
  py::dict result(baseline.attr("copy")());
  const char* names[] = {"nr", "nu", "nv", "np", "npu_log",
    "npu_linear", "nshape", "nell", "npsi_log", "npsi_linear",
    "npsi", "nmu_log", "nmu_linear"};

  // Fallback counts for keys the baseline omits, in the order of names.
  physics_grid_settings_3pcf grid;
  physics_grid_defaults_3pcf(&grid);
  const int defaults[] = {grid.nr, grid.nu, grid.nv, grid.np,
    grid.npu_log, grid.npu_linear, grid.nshape, grid.nell, grid.npsi_log,
    grid.npsi_linear, grid.npsi, grid.nmu_log, grid.nmu_linear};

  // Position in names picks the stage: 0-6 triangle grid, 7-10
  // multipoles (8 is npsi_log), 11-12 the angular integration.
  for (int i=0; i<13; i++) {
    const double count = result.contains(names[i]) ?
      py::cast<double>(result[names[i]]) : defaults[i];
    if (8 == i && 0.0 == count) {
      continue;
    }
    const char* stage = "angular_boost";
    if (i < 7) {
      stage = "triangle_boost";
    } else if (i < 11) {
      stage = "multipole_boost";
    }
    result[names[i]] = accuracy_count_3pcf(accuracy, count, stage,
      i >= 11, i < 11);
  }
  return result;
}

// ---------------------------------------------------------------------------
// One resolved quadrature dictionary: the baseline passes through
// unchanged except for its count, which refines through the named
// stage as an integration boost. The bounds and the quadrature
// convention are physical choices, not accuracy knobs.
// ---------------------------------------------------------------------------
py::dict accuracy_quadrature_3pcf(
  const py::dict& accuracy, // integration multiplier and individual stage
  const py::dict& baseline, // original count, bounds and quadrature convention
  const std::string& stage // selected integration control
)
{
  py::dict result(baseline.attr("copy")());
  result["count"] = accuracy_count_3pcf(accuracy,
    py::cast<double>(baseline["count"]), stage, true, false);
  return result;
}

// ============================================================================
// [SECTION] MODULE REGISTRATION
// ============================================================================

// A full reset drops the cached model owner, clears every piece of
// bridge state (reset_threepcf_core_bridge, 3pcf/threepcf.h: supplied
// inputs, scratch, guard snapshot and nonce) and clears the joint data.
// Clearing just the measurement (reset_threepcf_joint_data) must leave a
// still-valid model available.
void reset_threepcf_state()
{
  cached_model_3pcf.reset();
  reset_threepcf_core_bridge();
  reset_threepcf_joint_data();
}

// Clear the joint measurement singleton. The project calls this when
// it resets native state; the reset_joint_data binding exposes the
// same entry to Python.
void reset_threepcf_joint_data()
{
  IP3PCF::get_instance().reset();
}

// ---------------------------------------------------------------------------
// Bin-averaged shear correlation functions from E/B angular spectra.
//
// For each row the C kernel integrates its spectra against a Bessel
// kernel at every separation node and averages over the bin. J0 and J4
// are Bessel functions of the first kind, and C_ell^E, C_ell^B the
// E/B-mode angular power spectra:
//   - sign +1 forms xi+ from J0 and C_ell^E + C_ell^B;
//   - sign -1 forms xi- from J4 and C_ell^E - C_ell^B.
//
// This binding validates shapes and domains; the physics lives in
// covariance_xi_from_power_3pcf.
//
// Parameters:
//   ell_object    - multipole nodes [nell], increasing and positive
//   dell_object   - dell quadrature weights [nell], positive
//   theta_object  - separation nodes [nrow,ntheta], radians
//   weight_object - bin weights [nrow,ntheta], each row sums to one
//   e_object      - E-mode spectra [nrow,nell]
//   b_object      - B-mode spectra [nrow,nell]
//   sign_object   - +1 (xi+) or -1 (xi-) per row [nrow]
//   notebook      - false borrows production buffers; true copies
//
// Returns:
//   NumPy array [nrow]: the bin-averaged xi of each row
// ---------------------------------------------------------------------------
static py::array_t<double> xi_binding(
  const py::handle ell_object, // angular-multipole quadrature nodes
  const py::handle dell_object, // weights for integration over ell
  const py::handle theta_object, // separations [row,node], in radians
  const py::handle weight_object,  // normalized separation-bin weights [row,node]
  const py::handle e_object, // E-mode angular power [row,ell]
  const py::handle b_object, // B-mode angular power [row,ell]
  const py::handle sign_object, // +1 for xi+, -1 for xi-
  const bool notebook  // true copies notebook inputs; false borrows production arrays
)
{
  const py::array_t<double, py::array::c_style> ell =
      input_array_3pcf<double>(ell_object, 1, notebook);
  const py::array_t<double, py::array::c_style> dell =
      input_array_3pcf<double>(dell_object, 1, notebook);
  const py::array_t<double, py::array::c_style> theta =
      input_array_3pcf<double>(theta_object, 2, notebook);
  const py::array_t<double, py::array::c_style> weight =
      input_array_3pcf<double>(weight_object, 2, notebook);
  const py::array_t<double, py::array::c_style> spectra_e =
      input_array_3pcf<double>(e_object, 2, notebook);
  const py::array_t<double, py::array::c_style> spectra_b =
      input_array_3pcf<double>(b_object, 2, notebook);
  const py::array_t<int, py::array::c_style> sign =
      input_array_3pcf<int>(sign_object, 1, notebook);

  finite_3pcf(ell, "ell");
  finite_3pcf(dell, "dell");
  finite_3pcf(theta, "theta");
  finite_3pcf(weight, "weight");
  finite_3pcf(spectra_e, "spectra_e");
  finite_3pcf(spectra_b, "spectra_b");

  const int nrow = static_cast<int>(theta.shape(0));
  const int ntheta = static_cast<int>(theta.shape(1));
  const int nell = static_cast<int>(ell.size());

  // One chained check compares five arrays against the reference
  // shapes of ell and theta. When it fails, compare in this order:
  // dell length vs nell; theta_weight shape vs [nrow,ntheta];
  // spectra_e shape vs [nrow,nell]; spectra_b shape vs [nrow,nell];
  // sign length vs nrow.
  if (!(dell.size() == nell && weight.shape(0) == nrow
        && weight.shape(1) == ntheta && spectra_e.shape(0) == nrow
        && spectra_e.shape(1) == nell && spectra_b.shape(0) == nrow
        && spectra_b.shape(1) == nell && sign.size() == nrow)) {
    spdlog::critical("3pcf covariance interface: xi input shapes disagree");
    std::exit(1);
  }
  for (int node=0; node<nell; node++) {
    if (!(0.0 < ell.data()[node] && 0.0 < dell.data()[node]
          && (0 == node || ell.data()[node] > ell.data()[node - 1]))) {
      spdlog::critical("3pcf covariance interface: xi Fourier nodes must "
        "increase and have positive weights");
      std::exit(1);
    }
  }

  for (int row=0; row<nrow; row++) {
    if (!(1 == sign.data()[row] || -1 == sign.data()[row])) {
      spdlog::critical("3pcf covariance interface: xi sign must be +1 or -1");
      std::exit(1);
    }

    double normalization = 0.0;
    for (int node=0; node<ntheta; node++) {
      const size_t index = static_cast<size_t>(row)*ntheta + node;
      if (!(0.0 < theta.data()[index] && 0.0 <= weight.data()[index])) {
        spdlog::critical("3pcf covariance interface: xi separation nodes "
          "must be positive and weights nonnegative");
        std::exit(1);
      }
      normalization += weight.data()[index];
    }
    // A bin average needs weights that sum to one (the same rule and
    // 1.0e-10 roundoff allowance as in covariance_arguments).
    if (!(1.0e-10 >= std::abs(normalization - 1.0))) {
      spdlog::critical("3pcf covariance interface: xi-bin weights must sum "
        "to one");
      std::exit(1);
    }
  }

  py::array_t<double> result(nrow);
  if (notebook) {
    // Armadillo keeps the physical [row,node] axes here. The notebook
    // wrapper packs its columns into the C kernel's row-major layout.
    const arma::Col<double> ell_copy(ell.data(), ell.size());
    const arma::Col<double> dell_copy(dell.data(), dell.size());
    arma::Mat<double> theta_copy(nrow, ntheta);
    arma::Mat<double> weight_copy(nrow, ntheta);
    arma::Mat<double> e_copy(nrow, nell);
    arma::Mat<double> b_copy(nrow, nell);

    for (int row=0; row<nrow; row++) {
      for (int node=0; node<ntheta; node++) {
        const size_t index = static_cast<size_t>(row)*ntheta + node;
        theta_copy(row, node) = theta.data()[index];
        weight_copy(row, node) = weight.data()[index];
      }
      for (int node=0; node<nell; node++) {
        const size_t index = static_cast<size_t>(row)*nell + node;
        e_copy(row, node) = spectra_e.data()[index];
        b_copy(row, node) = spectra_b.data()[index];
      }
    }

    const arma::Col<int> sign_copy(sign.data(), sign.size());
    const arma::Col<double> output = covariance_xi_cpp_3pcf(ell_copy,
      dell_copy, theta_copy, weight_copy, e_copy, b_copy, sign_copy);

    std::memcpy(result.mutable_data(), output.memptr(),
      static_cast<size_t>(nrow)*sizeof(double));
  } else {
    // The arrays own these buffers until the native call returns.
    const double* ell_values = ell.data();
    const double* dell_values = dell.data();
    const double* theta_values = theta.data();
    const double* weight_values = weight.data();
    const double* e_values = spectra_e.data();
    const double* b_values = spectra_b.data();
    const int* sign_values = sign.data();
    double* result_values = result.mutable_data();

    // One owned plan bounds the cache to a single quadrature. Compare all
    // geometry values on every call: shape and NumPy pointer identity do
    // not detect an in-place edit. The mutex also protects the plan's
    // lifetime if the binding's GIL behavior changes in the future.
    struct xi_cache {
      std::mutex mutex;
      std::unique_ptr<xi_kernel_plan_3pcf,
        decltype(&xi_kernel_plan_destroy_3pcf)> plan{
          nullptr, xi_kernel_plan_destroy_3pcf};
    };
    static xi_cache cache;
    std::lock_guard<std::mutex> guard(cache.mutex);
    if (!xi_kernel_plan_matches_3pcf(cache.plan.get(),
          nrow, nell, ntheta, ell_values, dell_values,
          theta_values, weight_values, sign_values)) {
      cache.plan.reset(xi_kernel_plan_create_3pcf(
        nrow, nell, ntheta, ell_values, dell_values,
        theta_values, weight_values, sign_values));
    }

    // The GIL stays held during the C call: C reads the borrowed spectra
    // in place, and no other Python thread can change them meanwhile.
    {
      xi_kernel_plan_evaluate_3pcf(cache.plan.get(), e_values, b_values,
        result_values);
    }
  }

  finite_3pcf(result, "result");

  return result;
}



// ---------------------------------------------------------------------------
// Fixed Gauss-Legendre rule, with nodes and weights supplied by GSL.
// The rule comes from GSL's fixed Legendre workspace rather than from
// glfixed_table_alloc: the latter loses about 3e-10 of the weight sum
// at order 4096 in the installed GSL, while the fixed workspace
// reproduces independent polynomial and oscillatory reference
// integrals to 2e-11.
//
// Preparation happens once per requested rule, outside any physical
// integration loop.
//
// With logarithmic = true the rule integrates uniformly in t = ln(x):
// the returned nodes are x = exp(t), and each weight absorbs the
// Jacobian dx = x dt exactly once, so a caller sums
// weight*f(node) with no further factor in either convention.
//
// Returns:
//   (nodes, weights), each of length count
//
// Refuses: nonfinite or unordered bounds, count below two, a
// logarithmic rule with a nonpositive lower bound, bounds whose
// logarithms coincide or are not finite, and a rule with a nonfinite
// node or weight.
// ---------------------------------------------------------------------------
py::tuple quadrature_3pcf(
  double lower, // integration lower endpoint
  double upper, // integration upper endpoint
  int count, // quadrature order
  bool logarithmic // integrate uniformly in ln(x)
)
{
  if (!std::isfinite(lower) || !std::isfinite(upper) || lower >= upper
      || count < 2 || (logarithmic && lower <= 0.0)) {
    throw py::value_error(
        "Quadrature requires ordered finite bounds and count>=2.");
  }

  // A logarithmic rule lives on [ln lower, ln upper] in t = ln(x). Two
  // close bounds can round to the same logarithm, so the mapped interval
  // is checked again.
  const double left = logarithmic ? std::log(lower) : lower;
  const double right = logarithmic ? std::log(upper) : upper;
  if (!std::isfinite(left) || !std::isfinite(right) || !(left < right)) {
    throw py::value_error("Quadrature transformed bounds must be ordered.");
  }

  // RAII: the unique_ptr frees the GSL workspace on every return path.
  std::unique_ptr<gsl_integration_fixed_workspace,
    decltype(&gsl_integration_fixed_free)> rule(
      gsl_integration_fixed_alloc(gsl_integration_fixed_legendre,
        count, left, right, 0.0, 0.0), &gsl_integration_fixed_free);
  if (!rule) {
    throw std::bad_alloc();
  }

  // A logarithmic rule maps each node back to x = exp(t) and folds the
  // Jacobian dx/dt = x into its weight.
  const double* rule_nodes = gsl_integration_fixed_nodes(rule.get());
  const double* rule_weights = gsl_integration_fixed_weights(rule.get());
  py::array_t<double> nodes(count), weights(count);
  for (int i=0; i<count; i++) {
    double x = rule_nodes[i];
    double w = rule_weights[i];
    if (logarithmic) {
      x = std::exp(x);
      w *= x;
    }
    nodes.mutable_data()[i] = x;
    weights.mutable_data()[i] = w;
  }

  // A weight can overflow when it absorbs the Jacobian x; refuse any
  // nonfinite node or weight before the rule reaches a caller.
  for (int i=0; i<count; i++) {
    if (!std::isfinite(nodes.data()[i])
        || !std::isfinite(weights.data()[i])) {
      throw py::value_error("Quadrature returned nonfinite nodes or weights.");
    }
  }
  return py::make_tuple(nodes, weights);
}


// ---------------------------------------------------------------------------
// Separation nodes and normalized weights for bin-averaged xi rows.
// A measured xi+ or xi- value averages the correlation function over
// its angular bin, so each row receives quadrature nodes across
// [lower, upper] and weights that perform that average.
//
// Weight choices:
//   - uniform_area: each node weighs theta dtheta, the area measure of
//     a thin annulus. Every piece of sky area in the bin then counts
//     equally, which is the average an ideal uniform catalogue measures.
//   - an explicit [row, count] table replaces the weights at those same
//     quadrature nodes, for example with weights from measured pair
//     counts.
// Either way each row's weights are renormalized to sum to one.
//
// map3 rows take part only in the combined covariance call, whose
// fixed argument layout still expects a theta row, so they carry
// dummy nodes and uniform weights that no aperture calculation ever
// reads.
//
// Returns:
//   (theta, weights), each [row, count]
//
// Refuses: edges not shaped [row, 3], count below two, an unknown
// row kind, a nonpositive lower xi edge, a pair-weight name other than
// uniform_area, explicit weights of the wrong shape or sign, and a row
// whose weights sum to zero.
// ---------------------------------------------------------------------------
py::tuple xi_bin_weights_3pcf(
  const std::vector<std::string>& kind, // xip, xim, map3 per row
  const py::array_t<double>& angles, // [row,3], xi lower/upper edges in radians
  int count, // separation quadrature order
  const py::object& pair_weight // uniform_area or [row,count] weights
)
{
  const py::array_t<double, py::array::c_style> edges =
      input_array_3pcf<double>(angles, 2, true);
  const int nrow = kind.size();
  if (count < 2 || edges.shape(0) != nrow || 3 != edges.shape(1)) {
    throw py::value_error("Xi bins require [row,3] edges and count>=2.");
  }

  // Pair weights: the name uniform_area, or an explicit table. ensure()
  // converts the object to C-order float64 (forcecast permits a dtype
  // change) and returns a null array instead of throwing on failure.
  const bool uniform = py::isinstance<py::str>(pair_weight);
  py::array_t<double, py::array::c_style|py::array::forcecast> supplied;
  if (uniform) {
    if (py::cast<std::string>(pair_weight) != "uniform_area") {
      throw py::value_error("Pair-weight name must be uniform_area.");
    }
  } else {
    supplied = decltype(supplied)::ensure(pair_weight);
    if (!supplied || 2 != supplied.ndim() || supplied.shape(0) != nrow
        || supplied.shape(1) != count) {
      throw py::value_error(
          "Explicit pair weights must have shape [row,count].");
    }
    aligned_3pcf(supplied, alignof(double), "pair weights");

    for (py::ssize_t i=0; i<supplied.size(); i++) {
      const double value = supplied.data()[i];
      if (!std::isfinite(value) || value < 0.0) {
        throw py::value_error(
            "Explicit pair weights must be finite and nonnegative.");
      }
    }
  }

  // Fill row by row: map3 rows get placeholders, xi rows get
  // Gauss-Legendre nodes across their bin with the chosen weights.
  py::array_t<double> theta({nrow, count}), weights({nrow, count});
  for (int row=0; row<nrow; row++) {
    const size_t offset = static_cast<size_t>(row)*static_cast<size_t>(count);
    if (kind[row] == "map3") {
      std::fill_n(theta.mutable_data()+offset, count, 1.0);
      std::fill_n(weights.mutable_data()+offset, count, 1.0/count);
      continue;
    }
    if (kind[row] != "xip" && kind[row] != "xim") {
      throw py::value_error("Unknown measurement row kind.");
    }
    if (!(edges.data()[static_cast<size_t>(row)*3] > 0.0)) {
      throw py::value_error("Xi bin lower angle must be positive.");
    }

    // Columns 0 and 1 of the edge row bound the xi bin.
    const py::tuple rule = quadrature_3pcf(
      edges.data()[static_cast<size_t>(row)*3],
      edges.data()[static_cast<size_t>(row)*3+1], count, false);
    const py::array_t<double> x = rule[0].cast<py::array_t<double>>();
    const py::array_t<double> w = rule[1].cast<py::array_t<double>>();
    double norm = 0.0;
    for (int i=0; i<count; i++) {
      theta.mutable_data()[offset+i] = x.data()[i];
      const double weight = uniform ? w.data()[i]*x.data()[i] :
        supplied.data()[offset+i];
      weights.mutable_data()[offset+i] = weight;
      norm += weight;
    }

    // Renormalize so the row's weights sum to one.
    if (!(norm > 0.0) || !std::isfinite(norm)) {
      throw py::value_error(
          "Xi row has zero or nonfinite pair-weight normalization.");
    }
    for (int i=0; i<count; i++) {
      weights.mutable_data()[offset+i] /= norm;
    }
  }
  return py::make_tuple(theta, weights);
}

// ---------------------------------------------------------------------------
// Shear angular power for the requested source-bin pairs. The ordinary
// two-point batch C_ss_tomo_limber_cpp evaluates every tomographic
// E/B-mode spectrum at the supplied multipoles (preparing its
// interpolation tables serially before its OpenMP read loops), and this
// binding copies out the rows the joint covariance needs.
//
// Reusing that batch keeps one TATT spectrum and one IA convention in
// the process; TATT is the tidal alignment and tidal torquing
// intrinsic-alignment model of the ordinary core. Bin pairs are
// symmetrized through (min, max) because C_ij equals C_ji for shear.
//
// Returns:
//   (E, B) spectra, each [row, ell]
//
// Refuses: multipoles that are not finite and positive, a pair table
// not shaped [row, 2] and a bin outside the current source sample.
// ---------------------------------------------------------------------------
static py::tuple shear_power_rows_3pcf(
  const py::array_t<double>& ell, // angular Fourier multipoles
  const py::array& pairs // [row,2] integer source-bin pairs
)
{
  const py::array_t<double, py::array::c_style> nodes =
      input_array_3pcf<double>(ell, 1, true);
  const py::array_t<int, py::array::c_style> bins =
      input_array_3pcf<int>(pairs, 2, true);
  if (2 != bins.shape(1)) {
    throw py::value_error("Shear pairs require a nonempty [row,2] array.");
  }
  for (py::ssize_t index=0; index<nodes.size(); index++) {
    if (!std::isfinite(nodes.data()[index]) ||
        nodes.data()[index] <= 0.) {
      throw py::value_error("Shear multipoles must be finite and positive.");
    }
  }

  // One batch call fills every tomographic spectrum; the copies are C
  // order over the axes [ell, bin, bin].
  const arma::Col<double> copied(nodes.data(), nodes.size());
  const py::tuple cubes = C_ss_tomo_limber_cpp(copied);
  const py::array_t<double, py::array::c_style> even =
      input_array_3pcf<double>(cubes[0], 3, true);
  const py::array_t<double, py::array::c_style> odd =
      input_array_3pcf<double>(cubes[1], 3, true);

  // Copy out the requested rows. The batch fills only the bin order
  // first <= second (the reversed entries stay zero), so (min, max)
  // reads the filled entry for either input order.
  const int nrow = bins.shape(0), nell = nodes.size(), nbin = even.shape(1);
  py::array_t<double> e({nrow,nell}), b({nrow,nell});
  for (int row=0; row<nrow; row++) {
    const size_t offset = static_cast<size_t>(2)*row;
    const int first = std::min(bins.data()[offset], bins.data()[offset+1]);
    const int second = std::max(bins.data()[offset], bins.data()[offset+1]);
    if (first < 0 || second >= nbin) {
      throw py::value_error(
          "Requested shear bin is outside the current sample.");
    }
    for (int l=0; l<nell; l++) {
      e.mutable_data()[static_cast<size_t>(row)*nell+l] =
          even.data()[(static_cast<size_t>(l)*nbin+first)*nbin+second];
      b.mutable_data()[static_cast<size_t>(row)*nell+l] =
          odd.data()[(static_cast<size_t>(l)*nbin+first)*nbin+second];
    }
  }
  finite_3pcf(e, "shear E power");
  finite_3pcf(b, "shear B power");
  return py::make_tuple(e,b);
}

// ---------------------------------------------------------------------------
// Isolated NLA shear power for validation notebooks. NLA, the
// nonlinear linear-alignment intrinsic-alignment model, keeps only the
// linear alignment amplitude A_1.
//
// This route evaluates that case through the same native source kernels
// the aperture-moment (Map3) pipeline uses, so a notebook can compare a
// xi built here with one built from the Map3 machinery node by node.
// Production joint TATT goes through shear_power_rows above instead.
//
// A repeated (bin, bin) pair copies the first computed row rather than
// recomputing it.
//
// Returns:
//   spectra [row, ell]
//
// Refuses: IA parameters beyond NLA (a2, bta or ct nonzero), which
// would require the CFASTPT machinery of the ordinary core; a nonzero
// baryon-feedback fraction fb, which this isolated NLA route does not
// apply; and a pair table not shaped [row, 2].
// ---------------------------------------------------------------------------
static py::array_t<double> nla_power_rows_3pcf(
  const py::object& model, // immutable physical input owner
  const py::array_t<double>& ell, // Fourier multipoles
  const py::array& pairs, // [row,2] integer source-bin pairs
  const py::dict& ia // NLA parameters; nonlinear IA requires CFASTPT
)
{
  // The isolated route covers NLA alone; refuse every other IA term.
  const physics_ia_3pcf parameters = parameters_physics(ia);
  if (0.0 != parameters.a2 || 0.0 != parameters.bta
      || 0.0 != parameters.ct || 0.0 != parameters.fb) {
    throw py::value_error("Isolated NLA xi cannot include quadratic IA or fb.");
  }

  const py::array_t<double, py::array::c_style> nodes =
      input_array_3pcf<double>(ell,1,true);
  const py::array_t<int, py::array::c_style> bins =
      input_array_3pcf<int>(pairs, 2, true);
  if (2 != bins.shape(1)) {
    throw py::value_error("NLA source pairs require [row,2].");
  }

  // previous maps each computed (min, max) pair to its first row, so a
  // repeated pair copies that row instead of recomputing it.
  const physics_model_3pcf* physical = borrow_physics_model_3pcf(model);
  const int nrow=bins.shape(0), nell=nodes.size();
  py::array_t<double> result({nrow,nell});
  std::map<std::pair<int,int>, int> previous;

  for (int row=0; row<nrow; row++) {
    const size_t offset = static_cast<size_t>(2)*row;
    const int first = std::min(bins.data()[offset], bins.data()[offset+1]);
    const int second = std::max(bins.data()[offset], bins.data()[offset+1]);
    const std::pair<int,int> pair(first,second);
    const auto found = previous.find(pair);
    if (found == previous.end()) {
      physics_nla_power_batch_3pcf(physical,&parameters,first,second,nell,
        nodes.data(),result.mutable_data()+static_cast<size_t>(row)*nell);
      previous[pair]=row;
    } else {
      std::copy_n(result.data()+static_cast<size_t>(found->second)*nell,nell,
        result.mutable_data()+static_cast<size_t>(row)*nell);
    }
  }
  finite_3pcf(result, "NLA shear power");
  return result;
}


// ---------------------------------------------------------------------------
// Register every binding of this stage. Python names repeat across
// the production and notebook submodules; only ownership and storage
// conversion differ between the two routes. Results keep the
// documented physical axes.
//
// CARMA is the library that converts Armadillo matrices to NumPy
// arrays. It can export column-major storage (first index fastest),
// while the physics adapters request C order (last index fastest). Read
// the shape and strides of each result before passing its storage to
// native code.
// ---------------------------------------------------------------------------
static void bind_threepcf_impl(py::module_& module, const bool include_production)
{
  // Shared integration rules and spectrum selectors. Each function's
  // header above documents its contract.
  module.def("quadrature", &quadrature_3pcf,
    py::arg("lower"), py::arg("upper"), py::arg("count"),
    py::arg("logarithmic")=false,
    "Return quadrature nodes and weights between the requested bounds.");
  module.def("xi_bin_weights", &xi_bin_weights_3pcf,
    py::arg("kind"), py::arg("angles"), py::arg("count"),
    py::arg("pair_weight"),
    "Separation nodes in radians and normalized pair weights per xi bin.");
  module.def("shear_power_rows", &shear_power_rows_3pcf,
    py::arg("ell"), py::arg("bins"),
    "Return E and B shear power [pair, multipole] for integer source pairs.");
  module.def("nla_power_rows", &nla_power_rows_3pcf,
    py::arg("model"), py::arg("ell"), py::arg("bins"), py::arg("ia"),
    "Return isolated NLA shear power [pair, multipole] for the model.");


  if (include_production) {
    // Joint measurement state. These bindings publish the IP3PCF
    // singleton documented above: init_joint_data installs a fully
    // validated dataset (a refused call leaves no dataset),
    // reset_joint_data clears it, and the remaining
    // entries select rows, score a theory vector and expose the stored
    // quantities.
    module.def("init_joint_data", [](const py::object& raw_data,
        const py::object& raw_covariance, const py::object& raw_indices,
        const py::object& raw_compression, const int mock_count,
        const int parameter_count) {
      IP3PCF::get_instance().reset();
      const array_3pcf data = checked_float_3pcf(raw_data);
      const array_3pcf covariance = checked_float_3pcf(raw_covariance);
      reject_masked_3pcf(raw_indices);
      const py::array indices_array = py::array::ensure(raw_indices);
      if (!indices_array) {
        throw py::type_error("Joint indices must be an integer array");
      }
      if (1 != indices_array.ndim() || 0 == indices_array.size()) {
        throw py::value_error("Joint indices need a nonempty vector");
      }
      const int_array_3pcf indices = input_array_3pcf<int>(
          indices_array, 1, true);
      const array_3pcf compression = checked_float_3pcf(raw_compression);
      IP3PCF::get_instance().set_data(data, covariance, indices, compression,
        mock_count, parameter_count);
    }, py::arg("data"), py::arg("covariance"), py::arg("indices"),
      py::arg("compression"), py::arg("mock_count") = 0,
      py::arg("parameter_count") = 0,
      "Validate and store a joint data vector, covariance, row indices and "
      "compression.");
    module.def("reset_joint_data", &reset_threepcf_joint_data,
      "Clear the stored joint data and its covariance factorization.");

    // Scoring a full prediction: select (and compress) its rows, then
    // contract the residual with the stored Cholesky factor. reshape
    // flattens CARMA's column export to a 1-D vector.
    module.def("select_joint_data_vector", [](const py::object& raw_prediction) {
      const array_3pcf prediction = checked_float_3pcf(raw_prediction);
      auto result = carma::col_to_arr(IP3PCF::get_instance().select(prediction));
      return result.reshape({result.size()});
    }, py::arg("prediction"),
      "Select and compress prediction rows in the stored joint-data order.");
    module.def("compute_joint_chi2", [](const py::object& raw_prediction) {
      const array_3pcf prediction = checked_float_3pcf(raw_prediction);
      const auto& ip = IP3PCF::get_instance();
      return ip.get_chi2(ip.select(prediction));
    }, py::arg("prediction"),
      "Return the chi-squared of a full prediction against the stored joint "
      "data.");
    module.def("compute_joint_loglike", [](const py::object& raw_prediction) {
      const array_3pcf prediction = checked_float_3pcf(raw_prediction);
      const auto& ip = IP3PCF::get_instance();
      const auto selected = ip.select(prediction);
      const double chi2 = ip.get_chi2(selected);
      return ip.get_loglike(chi2);
    }, py::arg("prediction"),
      "Return the normalized log likelihood of a full prediction.");

    // Scoring a mean that is already selected (and compressed).
    module.def("score_joint_mean", [](const py::object& raw_mean) {
      const array_3pcf mean = checked_float_3pcf(raw_mean);
      if (1 != mean.ndim()) {
        throw py::value_error("Selected mean must be one-dimensional.");
      }
      aligned_3pcf(mean, alignof(double), "selected mean");
      const arma::vec prediction(mean.data(), mean.size());
      const auto& ip = IP3PCF::get_instance();
      const double chi2 = ip.get_chi2(prediction);
      return py::make_tuple(ip.get_loglike(chi2), chi2);
    }, py::arg("mean"),
      "Return (log likelihood, chi-squared) for a selected mean vector.");

    // Independent copies of the stored quantities.
    module.def("get_joint_data", []() {
      auto result = carma::col_to_arr(IP3PCF::get_instance().data());
      return result.reshape({result.size()});
    },
      "Return an independent copy of the selected joint data vector.");
    module.def("get_joint_covariance", []() {
      return carma::mat_to_arr(IP3PCF::get_instance().covariance());
    },
      "Return an independent copy of the selected joint covariance matrix.");
    module.def("get_joint_exponent", []() {
      return IP3PCF::get_instance().exponent();
    },
      "Return the finite-sample exponent used by the joint likelihood.");
    module.def("get_joint_log_normalization", []() {
      return IP3PCF::get_instance().normalization();
    },
      "Return the stored normalization of the joint log likelihood.");
  }

  // Accuracy resolution. The helpers in the section above turn a
  // boost dictionary and a saved baseline into resolved counts that
  // Python passes on to the native setters during initialization.
  module.def("init_3pcf_accuracy", &init_accuracy_3pcf,
    py::arg("value") = py::none(),
    "Resolve and validate the requested three-point accuracy controls.");
  module.def("accuracy_count", &accuracy_count_3pcf,
    py::arg("accuracy"), py::arg("baseline"), py::arg("stage"),
    py::arg("integration") = false, py::arg("endpoints") = false,
    "Scale a baseline node count for the requested integration stage.");
  module.def("accuracy_los_count", &accuracy_los_3pcf,
    py::arg("accuracy"), py::arg("count"),
    "Resolve the line-of-sight node count from the accuracy controls.");

  // Stage resolvers: each returns the settings dictionary of one native stage.
  module.def("accuracy_model_settings", &accuracy_model_3pcf,
    py::arg("accuracy"), py::arg("kernel_nz") = 101,
    py::arg("table_boost") = 8,
    "Return resolved model-grid node counts and table boost.");
  module.def("accuracy_variance_settings", &accuracy_variance_3pcf,
    py::arg("accuracy"), py::arg("baseline"),
    "Return resolved variance-integration settings.");
  module.def("accuracy_projection_settings", &accuracy_projection_3pcf,
    py::arg("accuracy"), py::arg("baseline"),
    "Return resolved projected-bispectrum settings.");
  module.def("accuracy_quadrature_settings", &accuracy_quadrature_3pcf,
    py::arg("accuracy"), py::arg("baseline"), py::arg("stage"),
    "Return resolved quadrature settings for the stage.");

  // Triplet labels cross the Python/C boundary as 32-bit C int.
  static_assert(4 == sizeof(int), "triplets require 32-bit C int");

  // Pin BLAS to one thread at import, before any OpenMP region runs
  // (set_threads_3pcf explains why).
  openblas_set_num_threads(1);

  // Registering the same function twice makes set_omp_threads accept
  // either keyword, n or nthreads: pybind treats the second def as an
  // overload of the first.
  module.def("set_omp_threads", &set_threads_3pcf, py::arg("n"),
    "Set the OpenMP worker count and keep BLAS serial.");
  module.def("set_omp_threads", &set_threads_3pcf,
      "Set the OpenMP worker count and keep BLAS serial.",
      py::arg("nthreads"));

  module.def("get_omp_threads", []() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
  }, "Return the maximum OpenMP team size for subsequent C calls.");

  // Production route: the aperture kernels on borrowed arrays.
  py::module_ production;
  if (include_production) {
    production = module.def_submodule("production",
        "Interface for float64/int32 NumPy arrays in one unbroken C-order "
        "block; the bindings read the caller's arrays without copying.");

    production.def("aperture_weights", &aperture_weights_production_3pcf,
        "Finite triangle-bin aperture weights. The pair (wr, wi) holds "
        "the real and imaginary parts of the integration weights "
        "[filter, 4, triangle], including both mirrored triangle "
        "configurations and the factor 1/4. d2, d3, phi and the "
        "[filter, 3] aperture radii are in radians.",
        py::arg("d2").noconvert(), py::arg("d3").noconvert(),
        py::arg("phi").noconvert(), py::arg("dlnd"), py::arg("dphi"),
        py::arg("filters").noconvert());

    production.def("aperture_apply", &aperture_apply_production_3pcf,
        "Contract prepared aperture weights with natural components. wr "
        "and wi hold the real and imaginary parts of the integration "
        "weights [filter, 4, triangle]; gr and gi hold the real and "
        "imaginary parts of the natural-component grid "
        "[sample, 4, triangle]. The result [sample, filter] is the real "
        "part of the product, with neither factor conjugated.",
        py::arg("wr").noconvert(), py::arg("wi").noconvert(),
        py::arg("gr").noconvert(), py::arg("gi").noconvert());
  }

  // Notebook route: the same kernels on Armadillo copies.
  py::module_ notebook = module.def_submodule("notebook",
      "Copies every input into Armadillo, then runs the same C kernels.");

  // One lambda registers xi_from_power on both routes: copying false
  // binds the production borrow, copying true the notebook copy. Both
  // compute a signal mean, so they stay available when covariance
  // generation is compiled out.
  for (const bool copying : {false, true}) {
    if (!copying && !include_production) {
      continue;
    }
    py::module_ target = copying ? notebook : production;
    target.def("xi_from_power",
      [copying](
        py::handle ell, // angular-multipole nodes
        py::handle dell, // weights for integration over ell
        py::handle theta, // separations [row,node], in radians
        py::handle theta_weight, // normalized separation-bin weights [row,node]
        py::handle spectra_e, // E-mode angular power [row,ell]
        py::handle spectra_b, // B-mode angular power [row,ell]
        py::handle sign, // +1 for xi+, -1 for xi-
        const py::object& bins, // [row,2], needed with calibration
        const py::object& calibration // optional shear offsets
      ) {
        auto result = xi_binding(ell, dell, theta, theta_weight, spectra_e,
          spectra_b, sign, copying);
        // Multiplicative shear calibration: each xi row scales by
        // (1 + m_i)(1 + m_j), with m_i the calibration offset of each
        // of its two source bins.
        if (!calibration.is_none()) {
          // Validation: a [row,2] bin table and a finite offset vector.
          if (bins.is_none()) {
            throw py::value_error("Xi calibration requires source bins.");
          }
          const py::array_t<int, py::array::c_style> sources =
              input_array_3pcf<int>(bins, 2, true);
          const py::array_t<double, py::array::c_style> shear =
              input_array_3pcf<double>(calibration, 1, true);
          finite_3pcf(shear, "xi calibration");
          if (sources.shape(0) != result.size() ||
              2 != sources.shape(1)) {
            throw py::value_error("Xi calibration needs [row,2] source bins.");
          }

          // Scale each row; both of its bins must index the offsets.
          for (int row=0; row<result.size(); row++) {
            const int first = sources.data()[2 * row],
                      second = sources.data()[2 * row + 1];
            if (first < 0 || second < 0 || first >= shear.size() ||
                second >= shear.size()) {
              throw py::value_error("Calibration omits a xi source bin.");
            }
            result.mutable_data()[row] *=
              (1.0+shear.data()[first])*(1.0+shear.data()[second]);
          }

          finite_3pcf(result, "calibrated xi");
        }
        return result;
      }, py::arg("ell"), py::arg("dell"), py::arg("theta"),
      py::arg("theta_weight"), py::arg("spectra_e"), py::arg("spectra_b"),
      py::arg("sign"), py::arg("bins")=py::none(),
      py::arg("calibration")=py::none(),
      "Bin-averaged shear correlations from the E/B-mode angular power "
      "spectra C_ell^E and C_ell^B: sign +1 returns xi+, the J0 "
      "transform of C_ell^E + C_ell^B; sign -1 returns xi-, the J4 "
      "transform of C_ell^E - C_ell^B. J0 and J4 are Bessel functions "
      "of the first kind.");
  }


  notebook.def("aperture_weights", [](
      const py::object& d2, // [nd2], radians
      const py::object& d3, // [nd3], radians
      const py::object& phi, // [nphi], radians
      const double dlnd, // logarithmic side-bin width
      const double dphi, // opening-angle-bin width
      const py::object& filters // [filter,3], radii in radians
    ) {
    const arma::Col<double> d2_input =
        notebook_input_3pcf<arma::Col<double>>(d2, 1);
    const arma::Col<double> d3_input =
        notebook_input_3pcf<arma::Col<double>>(d3, 1);
    const arma::Col<double> phi_input =
        notebook_input_3pcf<arma::Col<double>>(phi, 1);
    const arma::Mat<double> filters_input =
        notebook_input_3pcf<arma::Mat<double>>(filters, 2);

    auto result = aperture_weights_cpp_3pcf(d2_input, d3_input, phi_input,
        dlnd, dphi, filters_input);
    // std::move lets CARMA take ownership of the two cubes. The NumPy
    // arrays keep their storage alive through Python capsules.
    auto real_arr = carma::cube_to_arr(std::move(result.real));
    auto imag_arr = carma::cube_to_arr(std::move(result.imag));
    return py::make_tuple(std::move(real_arr), std::move(imag_arr));
  }, "Notebook twin of production.aperture_weights: copy the inputs "
      "through Armadillo, then return the same weights on the "
      "production axes.",
      py::arg("d2"), py::arg("d3"), py::arg("phi"), py::arg("dlnd"),
      py::arg("dphi"), py::arg("filters"));

  notebook.def("aperture_apply", [](
      const py::object& wr, // [filter,4,triangle], real weights
      const py::object& wi, // matching imaginary weights
      const py::object& gr, // [sample,4,triangle], real components
      const py::object& gi // matching imaginary components
    ) {
    const arma::Cube<double> weights_real =
        notebook_input_3pcf<arma::Cube<double>>(wr, 3);
    const arma::Cube<double> weights_imag =
        notebook_input_3pcf<arma::Cube<double>>(wi, 3);
    const arma::Cube<double> gamma_real =
        notebook_input_3pcf<arma::Cube<double>>(gr, 3);
    const arma::Cube<double> gamma_imag =
        notebook_input_3pcf<arma::Cube<double>>(gi, 3);

    return carma::mat_to_arr(aperture_apply_cpp_3pcf(weights_real,
        weights_imag, gamma_real, gamma_imag));
  }, "Notebook twin of production.aperture_apply: copy the "
      "split-complex pairs - wr/wi, the real and imaginary parts of "
      "the integration weights, and gr/gi, the real and imaginary "
      "parts of the natural-component grid - through Armadillo, then "
      "return the real moments [sample, filter].",
      py::arg("wr"), py::arg("wi"), py::arg("gr"), py::arg("gi"));

  // The core-struct bridge registers last: its factory returns the
  // PhysicsModel owner type that bind_threepcf_physics registers at
  // import, and pybind only needs that class registered before the
  // first call, not before this def.
  if (include_production) {
    bind_threepcf_core_bridge(module);
  }
}

void bind_threepcf(py::module_& module)
{
  bind_threepcf_impl(module, true);
}

void bind_threepcf_notebook(py::module_& module)
{
  bind_threepcf_impl(module, false);
}

}
