#pragma once

#include <cstdint>
#include <cstdlib>
#include <string>
#include <limits>
#include <random>
#include <string_view>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <spdlog/spdlog.h>
#include <carma.h>
#include <armadillo>

namespace cosmolike_interface
{
// Round the requested node count up before narrowing it to the integer
// dimensions used by the C grids. Each interpolator sets its own minimum.
int checked_grid_nodes(const double requested, const int minimum);

inline constexpr std::string_view errbegins = "Begins Execution";
inline constexpr std::string_view errends = "Ends Execution";
inline constexpr std::string_view erriiwz =
    "incompatible input vector with size = ";
inline constexpr std::string_view errnanit = "NaN found on interpolation table";
inline constexpr std::string_view errnance =
    "common error if `params_values.get(p, None)` return None";
inline constexpr std::string_view errnance2 = "{}: NaN found on index {} ({}).";
inline constexpr std::string_view errorns = "{}: {}={} not supported (max={})";
inline constexpr std::string_view errorns2 = "{}: {} = {} not supported";
inline constexpr std::string_view debugsel = "{}: {} = {} selected.";
inline constexpr std::string_view errornset =
    "{}: {} not set (?ill-defined) prior to this function call";
inline constexpr std::string_view errorsz1d = "{}: {} {} (!= {})";
inline constexpr std::string_view erroric0 = "{}: {} incompatible input";

// Test switch, 0 in every build that ships. The setters skip their
// update branch when the inputs are unchanged unless this constant is 1:
// their guards read
//   if (1 == cache_update || 1 == force_cache_update_test)
// Setting it to 1 and recompiling makes every such setter take the update
// branch on each call, as if an input had changed, to test the caches.
inline constexpr int force_cache_update_test = 0;

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Struct ScopedSerialAlgebra
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Run one scope's dense Armadillo algebra on a single OpenMP thread.
//
// set_blas_single_threaded caps a pthreads OpenBLAS once and for all,
// but the OpenMP build (the one Cocoa's macOS environment pins) resizes
// its team from omp_get_max_threads() on every BLAS call made outside a
// parallel region. Its threaded factorization has produced incorrect
// inverses that only the residual guards catch, on matrices the same
// build inverts correctly on one thread.
//
// An instance of this struct caps omp_get_max_threads() at one for its
// scope and restores the entering team when the scope ends, so
// CosmoLike's own parallel loops after it keep their requested width.
// Declare one right before a factorization, inversion or decomposition,
// in a scope that closes before the next omp parallel region.
// ---------------------------------------------------------------------------
struct ScopedSerialAlgebra
{
#ifdef _OPENMP
  const int team = omp_get_max_threads();
  ScopedSerialAlgebra() {
    omp_set_num_threads(1);
  }
  ~ScopedSerialAlgebra() {
    omp_set_num_threads(this->team);
  }
#endif
  // without OpenMP the struct is empty and the guard is a no-op
};

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Class RandomNumber
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Source of the cache nonces that drive every C-side table rebuild.
//
// Cosmolike caches its expensive tables in C static variables keyed on
// the .random members of the global structs (cosmology.random,
// Ntable.random, nuisance.random_*, redshift.random_*, tomo.random_ggl,
// cmb.random, and cluster.random_* in the cluster interface). Each
// cached function stores the nonce its table was built with and starts
// by comparing (fdiff2) that copy against the current struct member:
// equal = reuse the table, different = rebuild.
//
// The physics setters write a fresh draw into the relevant member only
// when an input actually changed (most init_ functions, called once at
// setup, draw on every call), so one draw invalidates exactly the tables
// keyed on that member:
//
//   set_* sees a changed input -> X.random = RandomNumber::get()
//     -> next C call finds fdiff2(cache, X.random) -> table rebuilt
//
// A Mersenne-Twister-64 singleton seeded from std::random_device;
// draws are uniform on [1, 2^64), so a nonce is never 0 (the value of
// a zero-initialized static cache) and repeated draws collide with
// negligible probability.
// ---------------------------------------------------------------------------
class RandomNumber
{ // Singleton Class that holds a random number generator
  public:
    static RandomNumber& get_instance() {
      static RandomNumber instance;
      return instance;
    }
    uint64_t get() {
      return this->dist_(this->mt_);
    }
  protected:
    std::random_device rd_;   // seed source, read once by the constructor
    std::mt19937_64 mt_;      // 64-bit Mersenne Twister engine
    // uniform on [1, 2^64 - 1]: the lower bound 1 keeps every nonce away
    // from 0, the value of a zero-initialized cache key
    std::uniform_int_distribution<uint64_t> dist_;
  private:
    RandomNumber() :
      rd_(),
      mt_(rd_()),
      dist_(1, std::numeric_limits<uint64_t>::max()) {
    }
    RandomNumber(RandomNumber const&) = delete;
};

// ---------------------------------------------------------------------------
// Abort unless k is a positive wavenumber (the spectra tables are read
// at ln k).
//
// Parameters:
//   fname - name of the calling wrapper, for the message
//   k     - wavenumber in (c/H0)^-1
//
// Returns:
//   nothing; k <= 0 (or NaN) aborts (spdlog::critical + exit)
// ---------------------------------------------------------------------------
static inline void check_wavenumber(const char* fname, const double k)
{
  if (!(k > 0)) {
    spdlog::critical("{}: k = {} not positive", fname, k);
    exit(1);
  }
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Abort unless the k array is non-empty and every entry is positive.
//
// Parameters:
//   fname - name of the calling wrapper, for the message
//   k     - wavenumbers in (c/H0)^-1
//
// Returns:
//   nothing; an empty array or any k(i) <= 0 aborts (spdlog::critical +
//   exit)
// ---------------------------------------------------------------------------
static inline void check_wavenumbers(
    const char* fname, const arma::Col<double>& k)
{
  if (0 == k.n_elem) {
    spdlog::critical("{}: k array size = 0", fname);
    exit(1);
  }
  for (arma::uword i=0; i<k.n_elem; i++) {
    if (!(k(i) > 0)) {
      spdlog::critical("{}: k({}) = {} not positive", fname, i, k(i));
      exit(1);
    }
  }
}

// Ask the linked OpenBLAS for one thread. Explicit CosmoLike OpenMP
// loops own parallelism; this setting is not restored after inversion.
// A pthreads OpenBLAS keeps the limit; an OpenMP OpenBLAS resizes its
// team from omp_get_max_threads() at its next call (basics_interface.cpp),
// which is why the dense-algebra call sites also hold a
// ScopedSerialAlgebra guard for the factorizations themselves.
// Has no effect when the linked BLAS does not export the OpenBLAS API.
void set_blas_single_threaded();

// Read a whitespace-delimited ASCII table into a matrix, one row per
// line; lines that start with "#" are skipped. Stops the program when the
// file cannot be read or its rows differ in length; an unparsable or
// overflowing entry throws std::runtime_error.
arma::Mat<double> read_table(const std::string file_name);

// true when x and y agree to about ulp units in the last place:
// |x - y| <= DBL_EPSILON |x + y| ulp, or |x - y| < DBL_MIN (a subnormal
// difference, where the right side of the relative test underflows)
bool almost_equal(double x, double y, int ulp = 100);

} // namespace cosmolike_interface
