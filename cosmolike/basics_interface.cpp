#include "cosmolike/basics_interface.hpp"

#include <algorithm>
#include <boost/algorithm/string.hpp>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <dlfcn.h>
#include <exception>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using spdlog::critical;

namespace cosmolike_interface
{
// Round the requested node count up before narrowing it to the integer
// dimensions used by the C grids. Each interpolator sets its own minimum.
int checked_grid_nodes(
    const double requested, // requested grid size before rounding
    const int minimum       // smallest allowed node count
  )
{
  const double nodes = std::ceil(requested);
  if (!std::isfinite(nodes) || nodes < minimum ||
      nodes > std::numeric_limits<int>::max()) {
    critical("Requested grid size {} outside [{}, {}]", nodes, minimum,
             std::numeric_limits<int>::max());
    exit(1);
  }
  return static_cast<int>(nodes);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// HELPER FUNCTIONS (declared in basics_interface.hpp, except the
// file-local parse_double_or_throw)
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Ask the linked OpenBLAS to run BLAS matrix operations on one thread
// while CosmoLike's explicit OpenMP loops use the requested number of
// workers.
//
// Armadillo sends matrix products, eigenvalue calculations and inversions
// to BLAS/LAPACK. OpenBLAS can start its own workers there, independently
// of CosmoLike's parallel loops. Besides oversubscribing the machine, its
// threaded factorization has produced incorrect cluster covariance
// inverses.
//
// Set the OpenBLAS limit directly: an OpenMP build of OpenBLAS need not
// obey OPENBLAS_NUM_THREADS. How long the limit lasts depends on the
// build:
//   pthreads build - it stays at one until changed again.
//   OpenMP build   - (pinned by Cocoa's macOS conda environment) every
//     BLAS call outside a parallel region resizes the team to
//     omp_get_max_threads(), capped at the value that function had when
//     OpenBLAS was loaded (num_cpu_avail in OpenBLAS's common_thread.h).
//
// In the OpenMP build, after set_omp_threads(n) the next BLAS call
// therefore sizes its team to min(n, load-time value): BLAS stays serial
// only when OMP_NUM_THREADS was 1 at load (the Cocoa default). For that
// reason the dense algebra call sites also hold a ScopedSerialAlgebra
// guard (basics_interface.hpp), which caps omp_get_max_threads() at one
// for the factorization scope and restores the team after.
//
// dlsym finds the function in the loaded libraries without requiring an
// OpenBLAS-specific link symbol when another BLAS backend is used.
//
// Called during interface initialization, when choosing the OpenMP team,
// and before either covariance inversion. The latter call reasserts the
// limit if another library has changed it since initialization.
//
// Cache invalidation:
// the function address is looked up once; loaded BLAS libraries remain
// installed for the lifetime of the interface.
//
// Parameters / returns:
// none; changes the linked OpenBLAS thread limit, when available.
// ---------------------------------------------------------------------------
void set_blas_single_threaded()
{
  // The address returned by dlsym is callable as a function taking one
  // integer (the thread limit) and returning no value. set_threads is a
  // function-local static, so the lookup runs only at the first call.
  using blas_thread_setter = void (*)(int);
  static void* const symbol =
      dlsym(RTLD_DEFAULT, "openblas_set_num_threads");
  // dlsym returns void*; C++ needs reinterpret_cast to call it as
  // the function-pointer type declared above.
  static const blas_thread_setter set_threads =
      reinterpret_cast<blas_thread_setter>(symbol);

  // A different BLAS backend need not provide this OpenBLAS entry point.
  if (nullptr != set_threads) {
    set_threads(1);
  }
}


// ---------------------------------------------------------------------------
// Parse one trimmed token as a double: underflow is kept, overflow throws.
//
// Cosmolike covariance and data-vector tables routinely contain entries
// well below DBL_MIN (~2.2e-308), e.g. deep-tail covariance off-diagonals
// or noise-model entries pre-multiplied by tiny prefactors. Such values are
// numerically fine: they round to a subnormal or to 0.0, which is exactly
// what the downstream Cholesky / matrix-vector code expects. std::stod and
// std::stold throw std::out_of_range on any ERANGE, with no distinction
// between
//
//     (a) overflow  -> result is +/-HUGE_VAL, truly unusable, rejected here;
//     (b) underflow -> result is a finite subnormal or 0.0, perfectly safe;
//
// under which a table holding a legitimate 1e-320 aborts the run before a
// single likelihood is evaluated. std::strtod keeps the two cases apart:
// errno is set on either range error, and std::isfinite(v) is false for
// +/-HUGE_VAL and NaN but true for every normal, subnormal and zero value,
// so only the non-finite branch is treated as fatal.
//
// Implementation notes:
//   - errno must be cleared before the call. strtod sets errno on range
//     errors but never clears it, so a leftover ERANGE from an earlier
//     call elsewhere would otherwise be misattributed to this parse.
//   - end == tok.c_str() is the canonical "no digits consumed" check;
//     this catches empty tokens, pure whitespace, and garbage like "abc".
//   - Tokens like "nan" and "inf" parse without a range error, so they
//     come back as NaN or +/-inf rather than being rejected; a caller
//     that must exclude them needs its own isfinite check.
//
// Error behavior: throws std::runtime_error when the token contains no
// numeric prefix (strtod consumes zero characters) or on overflow
// (errno == ERANGE with a non-finite result).
//
// Parameters:
//   tok - the token to parse
//
// Returns:
//   the parsed double; underflowed input comes back as subnormal or 0.0
// ---------------------------------------------------------------------------
static double parse_double_or_throw(const std::string& tok) {
  errno = 0;
  char* end = nullptr;
  const double v = std::strtod(tok.c_str(), &end);

  if (end == tok.c_str() || '\0' != *end) {
    throw std::runtime_error(
      fmt::format("read_table: cannot parse '{}' as double", tok));
  }
  if (errno == ERANGE && !std::isfinite(v)) {
    throw std::runtime_error(
      fmt::format("read_table: range error parsing '{}' (non-finite)", tok));
  }
  return v;
}

// ---------------------------------------------------------------------------
// Read a whitespace-delimited numeric ASCII table into an arma matrix.
//
// Stages:
//   1. Slurp the whole file into one string (single read).
//   2. Split into lines; drop lines starting with "#".
//   3. Tokenize the first line to fix the column count, then parse the
//      remaining lines in parallel with parse_double_or_throw.
//
// Validation / error behavior: critical() + exit(1) when the file cannot be
// opened, is empty, or a row disagrees with the first-row column count;
// parse_double_or_throw throws std::runtime_error on unparsable or
// overflowing tokens (underflow to subnormal/zero is accepted). Parsing
// errors are captured per row and rethrown after the parallel region.
//
// Parameters:
//   file_name - path of the ASCII table
//
// Returns:
//   (nrows x ncols) matrix of the parsed values
// ---------------------------------------------------------------------------
arma::Mat<double> read_table(const std::string& file_name)
{
  std::ifstream input_file(file_name);
  if (!input_file.is_open()) {
    critical("{}: file {} cannot be opened", "read_table", file_name);
    exit(1);
  }

  // --------------------------------------------------------
  // Read the entire file into memory
  // --------------------------------------------------------

  std::string tmp;

  input_file.seekg(0,std::ios::end);

  const std::streampos file_size = input_file.tellg();
  if (file_size < 0) {
    critical("{}: file {} size cannot be read", "read_table", file_name);
    exit(1);
  }
  if (0 == file_size) {
    critical("{}: file {} is empty", "read_table", file_name);
    exit(1);
  }
  tmp.resize(static_cast<size_t>(file_size));

  input_file.seekg(0,std::ios::beg);

  if (!input_file.read(tmp.data(), file_size)) {
    critical("{}: incomplete read of {}", "read_table", file_name);
    exit(1);
  }
  input_file.close();

  // --------------------------------------------------------
  // Second: Split file into lines
  // --------------------------------------------------------

  std::vector<std::string> lines;
  lines.reserve(50000);

  boost::trim_if(tmp, boost::is_any_of("\t "));

  boost::trim_if(tmp, boost::is_any_of("\n"));

  boost::split(lines, tmp, boost::is_any_of("\n"), boost::token_compress_on);
  std::string().swap(tmp); // lines now owns a copy of the file text

  // The split combines consecutive newlines. The predicate trims tabs,
  // spaces and '\r' before testing for a blank or commented line.
  auto is_comment_or_empty = [](std::string& line) -> bool
  {
    boost::trim_if(line, boost::is_any_of("\t \r"));
    return line.empty() || boost::starts_with(line, "#");
  };
  // Erase-remove: std::remove_if moves the kept lines, in order, to the
  // front and returns their new end; erase then drops the leftover tail.
  const auto new_end =
      std::remove_if(lines.begin(), lines.end(), is_comment_or_empty);
  lines.erase(new_end, lines.end());
  if (lines.empty()) {
    critical("read_table: no data rows in {}", file_name);
    exit(1);
  }

  // --------------------------------------------------------
  // Third: Split line into words
  // --------------------------------------------------------

  arma::Mat<double> result;
  size_t ncols = 0;

  { // first line
    std::vector<std::string> words;
    words.reserve(100);

    boost::trim_left(lines[0]);
    boost::trim_right(lines[0]);

    boost::split(
      words,lines[0],
      boost::is_any_of(" \t"),
      boost::token_compress_on
    );

    ncols = words.size();

    result.set_size(lines.size(), ncols);

    for (size_t j=0; j<ncols; j++) {
      result(0,j) = parse_double_or_throw(words[j]);
    }
  }

  // Parse the remaining rows in parallel, one row per iteration. A row
  // writes only its own row of result and its own flag slots.
  //
  //   - bad_width[i] = 1 marks a column count that differs from the
  //     first row. It is a vector of unsigned char, not vector<bool>:
  //     vector<bool> packs eight flags into one byte, so two threads
  //     writing neighboring flags would race on the same byte.
  //   - parse_errors[i] keeps the exception of row i. An exception must
  //     not leave an OpenMP region, so the catch stores it as a
  //     std::exception_ptr and the serial loop below rethrows it.
  std::vector<unsigned char> bad_width(lines.size(), 0);
  std::vector<std::exception_ptr> parse_errors(lines.size());
  #pragma omp parallel for schedule(static)
  for (size_t i = 1; i < lines.size(); i++)
  {
    std::vector<std::string> words;
    try {
      boost::trim_left(lines[i]);
      boost::trim_right(lines[i]);
      boost::split(words, lines[i], boost::is_any_of(" \t"),
                   boost::token_compress_on);
      if (words.size() != ncols) {
        bad_width[i] = 1;
        continue;
      }
      for (size_t j = 0; j < ncols; j++) {
        result(i, j) = parse_double_or_throw(words[j]);
      }
    }
    catch (...) {
      parse_errors[i] = std::current_exception();
    }
  }

  // Report the first failing row, in row order, after the parallel
  // region: an irregular row stops the program, a parse error is
  // rethrown to the caller.
  for (size_t i = 1; i < lines.size(); i++) {
    if (bad_width[i]) {
      critical("{}: file {} is not well formatted "
               "(regular table required)", "read_table", file_name);
      exit(1);
    }
    if (parse_errors[i]) {
      std::rethrow_exception(parse_errors[i]);
    }
  }

  return result;
}

// ---------------------------------------------------------------------------
// Compare two doubles to a tolerance of about ulp units in the last place
// (ULP: the spacing between neighboring doubles at that magnitude).
//
// DBL_EPSILON (numeric_limits<double>::epsilon()) is the spacing of the
// doubles just above 1, so DBL_EPSILON |x + y| is about two ULPs of x
// when x and y are close; multiplying by ulp sets the tolerance. When
// x and y are subnormal that product underflows, so a difference below
// DBL_MIN (numeric_limits<double>::min()) also counts as equal. The
// recipe follows the epsilon example of cppreference:
// https://en.cppreference.com/w/cpp/types/numeric_limits/epsilon
//
// Returns:
//   true when |x - y| <= DBL_EPSILON |x + y| ulp or |x - y| < DBL_MIN
// ---------------------------------------------------------------------------
bool almost_equal(
    double x, // first floating-point value
    double y, // second floating-point value
    int ulp   // allowed units in last place (default 100)
  )
{
  if (!std::isfinite(x) || !std::isfinite(y)) {
    return false;
  }
  // Preserve the original |x-y| <= epsilon |x+y| ulp test. Halve
  // both arguments only if the sum or difference could overflow.
  constexpr double half_max = std::numeric_limits<double>::max()/2.0;
  if (std::fabs(x) > half_max || std::fabs(y) > half_max) {
    x *= 0.5;
    y *= 0.5;
  }
  const double difference = std::fabs(x - y);
  return difference <= std::numeric_limits<double>::epsilon()*
      std::fabs(x + y)*ulp ||
      difference < std::numeric_limits<double>::min();
}

} // namespace cosmolike_interface
