#if !defined(__APPLE__)
#include <malloc.h>
#endif
#include <stdint.h>
#include <fftw3.h>
#include <gsl/gsl_interp.h>
#include <gsl/gsl_spline.h>
#include <gsl/gsl_integration.h>
#include <gsl/gsl_matrix.h>
#include "structs.h"
#ifndef __COSMOLIKE_BASICS_H
#define __COSMOLIKE_BASICS_H
#ifdef __cplusplus
extern "C" {
#endif
#define NR_END 1
#define FREE_ARG char *

// ---------------------------------------------------------------------------
// Linear interpolation between two adjacent elements of an array.
//
// Computes arr[b] + dr * (arr[b+1] - arr[b]), where dr is the
// fractional distance in [0, 1) between indices b and b+1.
// ---------------------------------------------------------------------------
#define LERP(arr, b, dr) ((dr)*((arr)[(b)+1] - (arr)[(b)]) + (arr)[(b)])

// ---------------------------------------------------------------------------
// Portable wrapper for simultaneous sine and cosine computation.
//
// On macOS the standard sincos() is unavailable; the Apple-specific
// __sincos() is used instead. Both variants compute sin(x) and cos(x)
// in a single call, storing results through the pointers s and c.
// ---------------------------------------------------------------------------
#ifdef __APPLE__
  #define cosmo_sincos(x, s, c) __sincos((x), (s), (c))
#else
  #define cosmo_sincos(x, s, c) sincos((x), (s), (c))
#endif

// ---------------------------------------------------------------------------
// Portable alias for the restrict qualifier.
//
// C++ does not define restrict as a keyword; __restrict__ is the
// compiler-specific equivalent supported by GCC and Clang.
// ---------------------------------------------------------------------------
#ifdef __cplusplus
#define RESTRICT __restrict__
#else
#define RESTRICT restrict
#endif


// ---------------------------------------------------------------------------
// Detect contiguous segments of a sorted array that are each uniformly
// spaced to within a relative tolerance.
//
// Scans the input array x[0..n-1] and partitions it into up to max_seg
// runs where consecutive spacings differ by no more than rtol relative
// to the first spacing in each run. For each detected segment the
// function records the starting index, length, minimum value, and
// reciprocal spacing (1/dx), enabling fast index lookups via
//   i = (int)((x - xmin) * inv_dx)
// without a full binary search.
//
// Terminates the program if the array cannot be covered by max_seg
// segments (diagnostic output includes name for identification).
//
// @return  Number of uniform segments found (<= max_seg).
// ---------------------------------------------------------------------------
int detect_uniform_segments(
    const double* x,   // sorted input array of length n
    int n,             // number of elements in x
    double rtol,       // relative tolerance for spacing uniformity
    int max_seg,       // maximum number of segments allowed
    int* start,        // output array [max_seg]: starting index of each segment
    int* len,          // output array [max_seg]: number of points in each segment
    double* xmin,      // output array [max_seg]: x value at start of each segment
    double* inv_dx,    // output array [max_seg]: reciprocal spacing of each segment
    const char* name   // descriptive label used in error messages
  );

// ---------------------------------------------------------------------------
// Direct-index lookup for a piecewise-uniform 1D grid.
//
// Given a query value q and segment metadata (start[], len[], xmin[],
// inv_dx[]) for nseg piecewise-uniform segments of an underlying grid of
// total length n_total, returns the bracket index j such that
// grid[j] <= q < grid[j+1].
//
// The result is clamped to [0, n_total - 2] so the caller can safely
// access grid[j] and grid[j+1] without bounds checks.
//
// Parameters:
//   q       - query value on the grid axis
//   nseg    - number of piecewise-uniform segments
//   start   - first grid index of each segment (length nseg)
//   len     - number of grid points of each segment (length nseg; carried
//             with the other segment metadata, not read by the lookup)
//   xmin    - first grid value of each segment (length nseg)
//   inv_dx  - inverse grid spacing of each segment (length nseg)
//   n_total - total number of grid points
//
// Returns:
//   bracket index j with grid[j] <= q < grid[j+1], clamped to [0, n_total-2]
// ---------------------------------------------------------------------------
static inline int piecewise_index(
  double q, // query coordinate
  int nseg, // number of uniform pieces
  const int* start, // first node index of each piece [nseg]
  const int* len, // node counts [nseg], retained with the shared metadata
  const double* xmin, // first coordinate of each piece [nseg]
  const double* inv_dx, // inverse spacing of each piece [nseg]
  int n_total // total coordinate count
)
{
  // Pick the segment: q is in segment s if q is in [xmin[s], xmin[s+1]).
  // Linear scan is fine for nseg <= ~10 (branch-predicted, all in L1).
  int s = 0;
  while (s < nseg - 1 && q >= xmin[s+1]) s++;

  // Direct index within segment s.
  int j = start[s] + (int)((q - xmin[s]) * inv_dx[s]);

  // Clamp to valid bilinear bracket range.
  if (j < 0)             j = 0;
  if (j > n_total - 2)   j = n_total - 2;
  return j;
}

// ---------------------------------------------------------------------------
// Precomputed Legendre polynomial data at the edges of a single angular
// bin, returned by set_bin_average().
//
// Stores the cosines of the bin edges (xmin, xmax) together with the
// Legendre polynomial P_l and its derivative dP_l/dx evaluated at each
// edge, for use in the bin-averaged angular power spectrum projection.
// ---------------------------------------------------------------------------
typedef struct
{
  double xmin;   // cos(theta_min) - lower theta edge, numerically the
                 // larger cosine (the names track the theta edges)
  double xmax;   // cos(theta_max) - upper theta edge, numerically the
                 // smaller cosine
  double Pmin;   // P_l(xmin)
  double Pmax;   // P_l(xmax)
  double dPmin;  // dP_l/dx evaluated at xmin
  double dPmax;  // dP_l/dx evaluated at xmax
} bin_avg;

// ---------------------------------------------------------------------------
// Allocate a GSL interpolation object using the globally configured
// interpolation scheme.
//
// The interpolation type is selected via Ntable.photoz_interpolation_type:
//   - 0: cubic spline (gsl_interp_cspline)
//   - 1: linear (gsl_interp_linear)
//   - 2 (or any other value): Steffen monotone interpolation (gsl_interp_steffen)
//
// @param n  Number of data points the interpolation object must support.
//           Must satisfy the minimum size requirement of the chosen method
//           (e.g., >= 2 for linear, >= 3 for cubic spline).
// @return   Pointer to the newly allocated gsl_interp. Never returns NULL;
//           terminates the program on allocation failure.
// ---------------------------------------------------------------------------
gsl_interp* malloc_gsl_interp(const int n);

// ---------------------------------------------------------------------------
// Allocate a GSL spline object using the globally configured
// interpolation scheme.
//
// Behaves identically to malloc_gsl_interp() but returns a gsl_spline,
// which bundles the interpolation object together with copies of the
// data arrays for a more convenient evaluation interface.
//
// @param n  Number of data points the spline must support.
//           Must satisfy the minimum size requirement of the chosen method.
// @return   Pointer to the newly allocated gsl_spline. Never returns NULL;
//           terminates the program on allocation failure.
//
// @see malloc_gsl_interp
// ---------------------------------------------------------------------------
gsl_spline* malloc_gsl_spline(const int n);

// ---------------------------------------------------------------------------
// Allocate a Gauss-Legendre fixed-point integration table.
//
// Wraps gsl_integration_glfixed_table_alloc() with a fatal-on-failure
// guarantee, consistent with the other allocation helpers in this module.
// GSL owns node generation and table storage at every supported size.
// Release the result with gsl_integration_glfixed_table_free.
//
// @param n  Number of quadrature points (order of the integration rule).
//           Higher values increase accuracy at the cost of more function
//           evaluations per integration call.
// @return   Pointer to the newly allocated table. Never returns NULL;
//           terminates the program on allocation failure.
// ---------------------------------------------------------------------------
gsl_integration_glfixed_table* malloc_gslint_glfixed(const int n);

// ---------------------------------------------------------------------------
// Allocate a Gauss-Legendre table whose order is a base order times a
// per-probe accuracy factor.
//
// The projected probes (shear, galaxy clustering, CMB lensing, clusters)
// take a base order from their integration_accuracy ladder. The yaml
// factor integration_accuracy_<probe> then refines that one probe: the
// rule gets ceil(base_nodes*factor) nodes, at least one. For example, a
// base of 128 nodes gives 256 nodes at factor 2 and 167 at factor 1.3.
// At factor 1 the order is base_nodes exactly.
//
// A panel is one sub-interval of the line of sight that receives a full
// copy of the rule (for example the foreground panel of a magnified lens
// bin). Callers store all panels of one integral in int-indexed arrays,
// so max_panels times the nodes per panel must fit in an int. A factor
// that is not positive, or one that breaks this bound, stops the run
// with an error message that names accuracy_name.
//
// @param base_nodes    Order selected by the integration_accuracy ladder.
// @param factor        Per-probe multiplier (finite and positive).
// @param max_panels    Largest number of panels that share this rule in
//                      one integral.
// @param accuracy_name Name of the yaml setting, for the error message.
// @return   A GSL table; release with gsl_integration_glfixed_table_free.
// ---------------------------------------------------------------------------
gsl_integration_glfixed_table* malloc_gslint_glfixed_scaled(
    const int base_nodes,
    const double factor,
    const int max_panels,
    const char* accuracy_name
  );

// ---------------------------------------------------------------------------
// Sum all elements of a double array using AVX2 SIMD intrinsics (via
// SIMDe for portability).
//
// Processes eight doubles per iteration, as two 256-bit loads into two
// independent four-lane accumulators, then adds each accumulator's lanes
// in order and the remaining n % 8 elements one at a time. This order of
// the additions differs from a left-to-right loop, so the result can
// differ from it in the last bits. The input array need not be 32-byte
// aligned.
// ---------------------------------------------------------------------------
double simd_array_sum(
    const double* RESTRICT a,  // input array, length n (need not be aligned)
    const int n                // number of elements to sum
  );



// ---------------------------------------------------------------------------
// The malloc*d allocators: layout and ownership rules for all of them
//
// One block. Each allocator below makes a single posix_memalign call and
// returns the start of that block: the pointer tables (2D and higher)
// followed by the data.
//
// Padded rows. The data are stored as rows of the last index. Each row
// starts on a 64-byte boundary and is padded up to a multiple of 64 bytes:
// a row of ny doubles occupies nyp = 8*ceil(ny/8) doubles, so row i+1
// starts nyp (not ny) doubles after row i. The ny values of a row are
// contiguous; the block is not one flat array of nx*ny values. Pointer
// tables are padded as a whole, so each table and the data start on a
// 64-byte boundary. Exceptions: malloc2d_fftwp and malloc2d_ptr pad only
// the row-pointer table, and calloc1d does not round its size up.
//
// Padding stays uninitialized. posix_memalign does not zero memory, and
// zero2d/zero3d/zero4d zero only the logical values of each row, so no
// allocator or zeroing function writes the padding; code must not read
// it. A flat memset or memcpy over a 2D+ block is therefore wrong (see
// zero2d).
//
// One free. free(p) on the returned pointer releases the block, row
// pointers included. Rows are addresses inside the block, not separate
// allocations: never free a row, and free each block exactly once.
//
// Empty arrays. Counts are nonnegative. A zero outer count requests no
// rows; a zero inner count keeps the preceding pointer levels but has no
// data at that dimension. Every successful allocation returns a non-NULL
// aligned pointer that free accepts. When the total byte count is zero,
// reserve one 64-byte block without adding logical elements. This avoids
// the permitted NULL result of a zero-byte posix_memalign call and keeps
// zero-length covariance contractions safe to initialize and release.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Allocate a 1D array of int as a single 64-byte-aligned contiguous block.
//
// The total allocation is padded to a 64-byte boundary, suitable for
// SIMD and cache-friendly access patterns.
//
// The caller is responsible for freeing the returned pointer.
// ---------------------------------------------------------------------------
void* malloc1d_int(
    const int nx   // number of int elements to allocate
  );

// ---------------------------------------------------------------------------
// Allocate a 1D array of double as a single 64-byte-aligned contiguous
// block.
//
// The total allocation is padded to a 64-byte boundary, suitable for
// SIMD and cache-friendly access patterns.
//
// The caller is responsible for freeing the returned pointer.
// ---------------------------------------------------------------------------
void* malloc1d(
    const int nx   // number of double elements to allocate
  );

// ---------------------------------------------------------------------------
// Allocate a 2D array of double as a single 64-byte-aligned contiguous
// block with pointer indirection for convenient multi-index access
// (result[i][j]).
//
// Both the row-pointer array and each row's data region are padded to
// 64-byte boundaries, suitable for SIMD and cache-friendly access patterns.
//
// The caller is responsible for freeing the returned pointer (a single
// free() releases both the pointer array and the data block).
// ---------------------------------------------------------------------------
void** malloc2d(
    const int nx,  // number of rows
    const int ny   // number of columns (doubles per row, before padding)
  );

// ---------------------------------------------------------------------------
// Allocate a 2D array of int as a single 64-byte-aligned contiguous block
// with pointer indirection for convenient multi-index access (result[i][j]).
//
// Both the row-pointer array and each row's data region are padded to
// 64-byte boundaries, suitable for SIMD and cache-friendly OpenMP access.
// Row pointers are wired up in parallel.
//
// The caller is responsible for freeing the returned pointer (a single
// free() releases both the pointer array and the data block).
// ---------------------------------------------------------------------------
void** malloc2d_int(
    const int nx,  // number of rows
    const int ny   // number of columns (ints per row, before padding)
  );

// ---------------------------------------------------------------------------
// Allocate a 3D array as a single 64-byte-aligned contiguous block with
// pointer indirection for convenient multi-index access (result[i][j][k]).
//
// All internal pointer arrays and the data region are padded to 64-byte
// boundaries, suitable for SIMD and cache-friendly access patterns.
//
// The caller is responsible for freeing the returned pointer (a single
// free() releases both the pointer arrays and the data block).
// ---------------------------------------------------------------------------
void*** malloc3d(
    const int nx,  // extent of the 1st dimension
    const int ny,  // extent of the 2nd dimension
    const int nz   // extent of the 3rd dimension
  );

// ---------------------------------------------------------------------------
// Allocate a 4D array as a single 64-byte-aligned contiguous block with
// pointer indirection for convenient multi-index access
// (result[i][j][k][l]).
//
// All internal pointer arrays and the data region are padded to 64-byte
// boundaries, suitable for SIMD and cache-friendly access patterns.
//
// The caller is responsible for freeing the returned pointer (a single
// free() releases both the pointer arrays and the data block).
// ---------------------------------------------------------------------------
void**** malloc4d(
    const long nx,  // extent of the 1st dimension
    const long ny,  // extent of the 2nd dimension
    const long nz,  // extent of the 3rd dimension
    const long nw   // extent of the 4th dimension
  );

// ---------------------------------------------------------------------------
// Allocate a 2D array of fftw_complex as a single 64-byte-aligned
// contiguous block with pointer indirection for convenient multi-index
// access (result[i][j]).
//
// Both the row-pointer array and each row's data region are padded to
// 64-byte boundaries, suitable for SIMD, cache-friendly access, and
// FFTW alignment requirements.
//
// The caller is responsible for freeing the returned pointer (a single
// free() releases both the pointer array and the data block).
// ---------------------------------------------------------------------------
void** malloc2d_fftwc(
    const long nx,  // number of rows
    const long ny   // number of columns (fftw_complex per row, before padding)
  );

// ---------------------------------------------------------------------------
// Allocate a 2D array of fftw_plan as a single 64-byte-aligned contiguous
// block with pointer indirection for convenient multi-index access
// (result[i][j]).
//
// The row-pointer array is padded to a 64-byte boundary. The data region
// is not padded per-row, so plans are stored densely after the pointer
// block.
//
// The caller is responsible for freeing the returned pointer (a single
// free() releases both the pointer array and the data block). Note that
// individual fftw_plan handles may need to be destroyed with
// fftw_destroy_plan() before freeing the container.
// ---------------------------------------------------------------------------
void** malloc2d_fftwp(
    const long nx,  // number of rows
    const long ny   // number of columns (fftw_plan per row)
  );

// ---------------------------------------------------------------------------
// Allocate a 2D array of double* pointers as a single 64-byte-aligned
// contiguous block with pointer indirection for convenient multi-index
// access (result[i][j]).
//
// The row-pointer array is padded to a 64-byte boundary. Each entry
// result[i][j] is a double* that the caller can later point at an
// independently allocated data buffer.
//
// The caller is responsible for freeing the returned pointer (a single
// free() releases both the pointer array and the data block of double*
// entries). Buffers that the caller attaches to the entries are separate
// allocations, freed separately by their owner.
// ---------------------------------------------------------------------------
void*** malloc2d_ptr(
    const long nx,  // number of rows
    const long ny   // number of columns (double* pointers per row)
  );

// ---------------------------------------------------------------------------
// Allocate a 3D table of double* entries (a pointer view): the two upper
// indirection levels plus nx*ny*nz double* slots, in one 64-byte-aligned
// block, with no data region. result[i][j][k] is a slot the caller
// points at a row it owns elsewhere (a reused data pool, say).
//
// The caller is responsible for freeing the returned pointer (a single
// free() releases all three pointer levels). Buffers attached to the
// slots are separate allocations, freed by their owner.
// ---------------------------------------------------------------------------
void**** malloc3d_ptr(
    const long nx,  // extent of the 1st dimension
    const long ny,  // extent of the 2nd dimension
    const long nz   // double* slots per (i, j)
  );

// ---------------------------------------------------------------------------
// Allocate a 3D array of double complex as a single 64-byte-aligned
// contiguous block with pointer indirection for convenient multi-index
// access (result[i][j][k]).
//
// All three indirection levels (the row-pointer array, the second-level
// pointer array, and each row's data region) are independently padded to
// 64-byte boundaries, suitable for SIMD and cache-friendly access
// patterns.
//
// The caller is responsible for freeing the returned pointer (a single
// free() releases all pointer arrays and the data block).
// ---------------------------------------------------------------------------
void*** malloc3d_complex(
    const long nx,  // extent of the 1st dimension
    const long ny,  // extent of the 2nd dimension
    const long nz   // extent of the 3rd dimension (complex elements, before padding)
  );

// ---------------------------------------------------------------------------
// Allocate a 1D array of double as a single 64-byte-aligned contiguous
// block, zero-initialized.
//
// The block starts on a 64-byte boundary, but unlike malloc1d its size
// is not rounded up for positive nx: exactly nx doubles, all set to
// zero before returning. An empty array reserves one zeroed 64-byte
// block with no logical elements, following the common contract above.
//
// The caller is responsible for freeing the returned pointer.
// ---------------------------------------------------------------------------
void* calloc1d(
    const int nx   // number of double elements to allocate
  );

// ---------------------------------------------------------------------------
// Allocate a 1D array of nx elements of any type, each size bytes, as a
// single 64-byte-aligned contiguous block. Use it for element types the
// typed allocators above do not cover - size_t tables, pointer tables,
// structs - so they share the same alignment and failure handling.
//
// As in malloc1d, the total allocation is padded to a 64-byte boundary
// and the memory is left uninitialized. An element count whose byte
// size overflows size_t aborts instead of wrapping around. A
// zero-element count returns a valid 64-byte block with no readable
// elements, never NULL: posix_memalign may answer a zero-byte request
// with NULL while reporting success, and the callers read NULL as an
// allocation failure.
//
// The caller is responsible for freeing the returned pointer.
// ---------------------------------------------------------------------------
void* malloc1d_generic(
    const size_t nx,   // number of elements to allocate
    const size_t size  // size of one element in bytes, e.g. sizeof(*p)
  );

// ---------------------------------------------------------------------------
// Allocate a 1D array of nx elements of any type, each size bytes, as a
// single 64-byte-aligned contiguous block, zero-initialized: the calloc
// semantics of calloc1d for an arbitrary element type.
//
// As in calloc1d, the size is not rounded up: exactly nx*size bytes,
// all set to zero before returning. An element count whose byte size
// overflows size_t aborts instead of wrapping around. A zero-element
// count returns a valid zeroed 64-byte block with no readable
// elements, never NULL: posix_memalign may answer a zero-byte request
// with NULL while reporting success, and the callers read NULL as an
// allocation failure.
//
// The caller is responsible for freeing the returned pointer.
// ---------------------------------------------------------------------------
void* calloc1d_generic(
    const size_t nx,   // number of elements to allocate
    const size_t size  // size of one element in bytes, e.g. sizeof(*p)
  );

static inline int fdiff2(const uint64_t a, const uint64_t b)
{
  return (a == b) ? 0 : 1;
}

static inline int fdiff(const double a, const double b)
{
  return (fabs(a-b) < 1.0e-13 * fabs(a+b) || fabs(a-b) < 2.0e-38) ? 0 : 1;
}

// ---------------------------------------------------------------------------
// Return the smaller of two doubles.
// ---------------------------------------------------------------------------
double fmin(
    const double a,  // first value
    const double b   // second value
  );

// ---------------------------------------------------------------------------
// Return the larger of two doubles.
// ---------------------------------------------------------------------------
double fmax(
    const double a,  // first value
    const double b   // second value
  );

// ---------------------------------------------------------------------------
// Return precomputed Legendre polynomial values and derivatives at the
// angular bin edges for a given angular bin and multipole.
//
// On first call (or when Ntable.Ntheta or Ntable.random changes), this
// function allocates and caches Legendre polynomials P_l(x) and their
// derivatives dP_l(x)/dx evaluated at the cosines of the log-spaced
// angular bin edges [theta_min, theta_max] for all bins and multipoles
// up to Ntable.LMAX. Subsequent calls with unchanged parameters return
// cached values without recomputation.
//
// The angular bins are log-spaced between Ntable.vt[RANGE_MIN] and Ntable.vt[RANGE_MAX].
// ---------------------------------------------------------------------------
bin_avg set_bin_average(
    const int i_theta,  // angular bin index, must be in [0, Ntable.Ntheta)
    const int j_L       // multipole index, must be in [0, Ntable.LMAX]
  );

// ---------------------------------------------------------------------------
// Perform 1D linear interpolation on a uniformly spaced grid.
//
// Values outside the grid domain are handled by constant extrapolation
// (clamped to the nearest boundary value).
// ---------------------------------------------------------------------------
double interpol1d(
    const double* const f,  // data array of length n
    const int n,            // number of grid points
    const double a,         // grid lower bound (x value of f[0])
    const double b,         // grid upper bound (unused; kept for API symmetry)
    const double dx,        // uniform grid spacing
    const double x          // query point at which to interpolate
  ) __attribute__((pure));

// ---------------------------------------------------------------------------
// Perform 2D bilinear interpolation on a uniformly spaced grid.
//
// Out-of-range behavior differs by axis:
//   - x out of [ax, bx]: returns 0
//   - y below ay: the edge value f(x, ay), interpolated in x, plus
//     (y - ay): a straight line of unit slope in y, not the table's own
//     slope at the edge
//   - y above by: likewise f(x, by) + (y - by)
//
// Inside [ay, by], boundary cases where the query falls on the last grid
// index in either dimension are handled by dropping the out-of-bounds
// terms from the bilinear formula. The two y extrapolations always read
// row i+1, so they need x < bx.
// ---------------------------------------------------------------------------
double interpol2d(
    double** f,   // 2D data array of shape [nx][ny]
    int nx,       // number of grid points along x
    double ax,    // x-axis lower bound
    double bx,    // x-axis upper bound
    double dx,    // uniform x grid spacing
    double x,     // x query point
    int ny,       // number of grid points along y
    double ay,    // y-axis lower bound
    double by,    // y-axis upper bound
    double dy,    // uniform y grid spacing
    double y      // y query point
  ) __attribute__((pure));

// ---------------------------------------------------------------------------
// Safe zeroing functions for padded multi-dimensional arrays.
//
// PROBLEM:
//   malloc2d/3d/4d pad the innermost dimension to 64-byte boundaries
//   for SIMD alignment. For example, malloc3d(11, 100, 100) allocates
//   rows of 104 doubles (nzp = 104), not 100. The data layout is:
//
//     row (0,0): [100 logical doubles | 4 padding doubles]
//     row (0,1): [100 logical doubles | 4 padding doubles]
//     ...
//
//   The naive idiom
//     memset(arr[0][0], 0, nx*ny*nz*sizeof(double))
//   treats the data as a flat contiguous block of nx*ny*nz doubles.
//   But the actual stride is nzp, not nz. The flat memset zeros
//   nx*ny*nz doubles starting from arr[0][0], which undershoots the
//   true allocation (nx*ny*nzp doubles). The result:
//     - early rows: logical data and padding zeroed (the flat memset runs
//       straight through the padding between rows)
//     - late rows: logical data left uninitialized (dangerous)
//
//   Example: malloc3d(11, 100, 100), nzp = 104, rows 0-1099
//     memset zeros:  11*100*100 = 110,000 doubles
//     actual data:   11*100*104 = 114,400 doubles
//     last 4,400 doubles uninitialized: rows 1058-1099 entirely, and row
//     1057 from its value 72 on
//
//
// SOLUTION:
//   Zero through the pointer indirection, one innermost row at a time.
//   Each memset follows the actual row pointer (which accounts for
//   padding) and zeros exactly the logical element count, skipping the
//   padding (left uninitialized, so it must not be read). Safe for any
//   dimension size, regardless of 64-byte alignment.
// ---------------------------------------------------------------------------
void zero2d(double** a, const int nx, const int ny);

void zero3d(double*** a, const int nx, const int ny, const int nz);

void zero4d(double**** a, const int nx, const int ny, const int nz,
            const int nw);

// ---------------------------------------------------------------------------
// Count the lines of a text file.
//
// Counts the newline characters, empty lines included, and adds one for
// a last line without a trailing newline, provided the file contains at
// least one newline (a single line without a newline counts as 0).
// Terminates the program if the file cannot be opened.
// ---------------------------------------------------------------------------
int line_count(
    char* filename  // path to the text file
  );


// ---------------------------------------------------------------------------
// Histogram edges from left edges (convention 0) or sample centres (1).
// Centre inputs use neighbouring midpoints and half-spacing end caps.
// Left-edge inputs extend the last cell by the last supplied spacing.
// The file has no separate final edge; these are explicit conventions.
double histogram_bin_edge(
    const double* z,    // monotonically increasing coordinates
    const int nbins,    // at least two input cells
    const int k,        // requested edge, 0 .. nbins
    const int convention // 0: left edges, 1: centres
  );

// Conservative, piecewise-constant remapping onto nfine uniform cells.
// Output rows 0 .. nhist-1 are normalized densities; row nhist contains
// the nfine+1 edges. Input edges need not be uniform. See basics.c for
// the overlap integral and its limits at unaligned input edges.
void histogram_upsample_uniform(
    const double* edges,          // original cell edges, nbins+1
    const double* const* hist,    // original densities, nhist x nbins
    const int nhist,              // independent tomographic histograms
    const int nbins,              // original redshift cells
    const int nfine,              // uniform output cells
    double** table               // caller-owned [nhist+1][nfine+1]
  );

// ---------------------------------------------------------------------------
// Natural cubic spline coefficients on a uniform grid.
//
// DERIVATION:
//   A cubic spline S_i(x) = y_i + b_i·δ + c_i·δ^2 + d_i·δ^3 on each
//   interval [x_i, x_{i+1}] (where δ = x − x_i) must satisfy:
//     (1) interpolation:  S_i(x_i) = y_i,  S_i(x_{i+1}) = y_{i+1}
//     (2) C1 continuity:  S_i'(x_{i+1}) = S_{i+1}'(x_{i+1})
//     (3) C2 continuity:  S_i''(x_{i+1}) = S_{i+1}''(x_{i+1})
//
//   Conditions (1) and (3) give b_i and d_i in terms of the c's; then
//   condition (2) yields a tridiagonal system for the c_i coefficients
//   (second derivatives / 2). For general spacing h_i = x_{i+1} − x_i:
//
//     h_{i-1} c_{i-1} + 2(h_{i-1} + h_i) c_i + h_i c_{i+1}
//       = 3 [(y_{i+1} − y_i)/h_i − (y_i − y_{i-1})/h_{i-1}]
//
//   For a uniform grid (h_i = dx for all i), this simplifies to:
//
//     dx · c_{i-1} + 4·dx · c_i + dx · c_{i+1} = (3/dx)(y_{i-1} − 2y_i + y_{i+1})
//
//   Dividing through by dx gives the symmetric tridiagonal system:
//
//     [1  4  1] [c_1, ..., c_{n-2}]^T = (3/dx^2) [y_0−2y_1+y_2, ..., y_{n-3}−2y_{n-2}+y_{n-1}]^T
//
//   with natural boundary conditions c_0 = c_{n-1} = 0.
//
// ALGORITHM:
//   Thomas algorithm (forward elimination + back substitution) for
//   symmetric tridiagonal systems. Subdiagonal = superdiagonal = 1,
//   diagonal = 4. The multiplier m_i = 1/(4 − m_{i-1}) converges
//   quickly to 1/(4 − 1/(4 − ...)) ≈ 0.268 (the continued fraction).
//
//   Forward sweep:  c_i = (rhs_i − c_{i-1}) · m_i
//   Back substitution:  c_i -= m_i · c_{i+1}
//
//   Cost: O(n) time, O(n) scratch space. Called once per cache rebuild.
//
// PARAMETERS:
//   y  — function values on the uniform grid (length n)
//   n  — number of grid points
//   dx — uniform grid spacing
//   c  — output: spline coefficients (length n), with c[0] = c[n-1] = 0
// ---------------------------------------------------------------------------
void spline_coeffs_uniform(
    const double* RESTRICT y,
    const int n,
    const double dx,
    double* RESTRICT c
  );

// ---------------------------------------------------------------------------
// Preserve an Akima curve through polynomial subdivision onto a nested
// uniform grid. Coefficients multiply powers of the fractional fine-cell
// coordinate, so runtime evaluation needs no GSL search or physical dx.
// The caller owns/reuses all storage and threads independent rows.
// ---------------------------------------------------------------------------
void akima_upsample_uniform(
    const double* RESTRICT x, // coarse knots 0, 1, ..., n-1
    const double* RESTRICT y, // coarse values
    const int n,             // coarse node count
    const int refine,        // integer subdivisions per coarse interval
    gsl_spline* spline,      // caller-owned Akima workspace of size n
    double* RESTRICT out,    // fine values, (n-1)*refine+1 entries
    double** coeff           // three rows: linear, quadratic and cubic
  );

// ---------------------------------------------------------------------------
// Natural bicubic upsampling between two uniform 2D grids.
//
// The 2D version of the 1D strategy (spline_coeffs_uniform + the
// direct-index Horner evaluation): a coarse table zc, exact at its
// nxc x nyc nodes, fills a dense table zf at nxf x nyf nodes. Both
// grids are uniform along each axis and SHARE their endpoints - that
// is the contract that makes every interval lookup pure arithmetic
// (one multiply + one cast, no search).
//
// A tensor-product bicubic spline separates into two 1D passes:
//
//   pass 1 (along y): each coarse row -> 1D natural cubic spline
//     -> evaluated at the nyf fine columns -> tmp[nxc][nyf]
//   pass 2 (along x): each fine column of tmp -> 1D natural cubic
//     spline -> evaluated at the nxf fine rows -> zf[nxf][nyf]
//
// The two passes commute: in exact arithmetic the result is the
// unique tensor-product natural bicubic interpolant evaluated at the
// fine nodes, so the order is a convention.
//
// Each 1D piece is exactly the house machinery: spline_coeffs_uniform
// produces the c coefficients, and the cubic
//
//   S(x_q + dx) = y_q + b dx + c_q dx^2 + d dx^3
//     with d = (c_{q+1} - c_q) / (3 h)
//     and  b = (y_{q+1} - y_q)/h - h (c_{q+1} + 2 c_q)/3
//
// is evaluated in Horner form. The fine spacings follow from the
// shared endpoints (dxf = dxc (nxc-1)/(nxf-1)), and the interval
// index is clamped onto the last interval against a 1-ulp overshoot
// of the shared top endpoint, exactly as in the 1D consumers.
//
// Cost: O(nxc (nyc + nyf) + nyf (nxc + nxf)) time, O(nxc nyf)
// scratch. Called once per cache rebuild.
//
// PARAMETERS:
//   zc       - coarse table [nxc][nyc] (malloc2d layout)
//   nxc, nyc - coarse node counts (>= 4 each)
//   dxc, dyc - coarse grid spacings along x and y
//   zf       - output fine table [nxf][nyf] (malloc2d layout)
//   nxf, nyf - fine node counts
// ---------------------------------------------------------------------------
void spline2d_upsample_uniform(
    double** zc,
    const int nxc,
    const int nyc,
    const double dxc,
    const double dyc,
    double** zf,
    const int nxf,
    const int nyf
  );

// ---------------------------------------------------------------------------
// Compute the Hankel-transform kernel in Fourier space.
//
// Evaluates the FFTLog kernel of Hamilton (2000, Appendix B) at the
// complex argument q + ix and stores it in the caller-provided
// fftw_complex:
//
//   U_mu(q + ix) = int_0^inf t^(q + ix) J_mu(t) dt
//                = 2^(q + ix) Gamma((1+mu+q)/2 + ix/2)
//                             / Gamma((1+mu-q)/2 - ix/2),
//
// i.e. the Gamma ratio times 2^q and the phase 2^(ix) = exp(i x ln 2).
// The factor (k0 r0)^(-ix) of Hamilton's u_m is not included.
//
// The Bessel order is converted with (int)(mu + 0.1): an integer order
// stored slightly below its value maps to that integer, while a
// fractional order is truncated (1.5 -> 1).
// ---------------------------------------------------------------------------
void hankel_kernel_FT(
    double x,           // Fourier-space frequency variable
    fftw_complex* res,  // output: computed kernel value (real, imaginary)
    double* arg,        // parameter array: arg[0] = bias q, arg[1] = Bessel order mu
    int argc            // length of arg (unused, kept for callback signature)
  );

// ---------------------------------------------------------------------------
// Evaluate the complex gamma function Gamma(z) using a Lanczos-type
// rational approximation.
//
// For Re(z) >= 0 the approximation is applied directly. For Re(z) < 0
// the reflection formula
//   Gamma(z) = pi / (sin(pi*z) * Gamma(1-z))
// is used to map into the right half-plane first.
//
// The approximation coefficients are tuned for double precision and
// the method is based on the Lanczos decomposition with g ~ 7.
// ---------------------------------------------------------------------------
void cdgamma(
    fftw_complex x,     // input: complex argument z = (Re, Im)
    fftw_complex* res   // output: Gamma(z) = (Re, Im)
  );

// ---------------------------------------------------------------------------
// Compute the 3D Hankel-transform kernel in Fourier space.
//
// Identical to hankel_kernel_FT() except that the Bessel order mu is
// treated as a continuous real value rather than being converted to an
// integer. This is appropriate for 3D spherical Bessel
// transforms where half-integer orders arise naturally.
//
// @see hankel_kernel_FT
// ---------------------------------------------------------------------------
void hankel_kernel_FT_3D(
    double x,           // Fourier-space frequency variable
    fftw_complex* res,  // output: computed kernel value (real, imaginary)
    double* arg,        // parameter array: arg[0] = bias q, arg[1] = Bessel order mu (real-valued)
    int argc            // length of arg (unused, kept for callback signature)
  );

// ---------------------------------------------------------------------------
// Round a transform length up to the next FFT-friendly size.
//
// Returns the smallest m >= n whose prime factorization contains only
// 2, 3, 5 and 7, the radices with fast dedicated FFTW kernels; the
// comment above next_fft_size_scan in basics.c tells the full story.
// A caller that also needs an even length uses
// next_even_fft_size_radix7 below instead of rounding or retrying
// here. Terminates the program when n is below 1 - the scan would
// otherwise hang - or when no admissible length is representable as a
// long, rather than returning an unusable 0.
// ---------------------------------------------------------------------------
long next_fft_size(
    const long n        // minimum acceptable transform size
  );

// ---------------------------------------------------------------------------
// Round a transform length up to the next even FFT-friendly size.
//
// Returns the smallest even m >= minimum whose prime factorization
// contains only 2, 3 and 5, the radix set of the three-point FFTLog
// grids. Terminates the program when minimum is below 2 or when no
// such length is representable as an int, rather than overflow.
// ---------------------------------------------------------------------------
int next_even_fft_size(
    const int minimum   // smallest acceptable even transform length
  );

// ---------------------------------------------------------------------------
// Round a transform length up to the next even FFT-friendly size with
// 7 admitted as a radix.
//
// Returns the smallest even m >= minimum whose prime factorization
// contains only 2, 3, 5 and 7. The radix {2, 3, 5} sibling above
// serves the three-point FFTLog grids; this one serves the
// one-dimensional FFTLog convolution lengths of cfastpt.c, cosmo2D_nonlimber.c
// and cosmo2D_cluster.c, which admit 7 and need an even length
// because they reconstruct the negative-frequency coefficients by
// conjugation around the Nyquist index N/2 - the highest frequency a
// length-N grid resolves - which only an even N places on an integer
// index. Rounding the request to even does not make the RESULT even,
// and one retry past an odd result is not enough either: consecutive
// admissible lengths can share parity (the even request 242 meets
// 243 = 3^5 and then 245 = 5 * 7^2, both odd, before the even 250).
// The even-stepping scan here returns, in one call, the same length a
// retry-until-even loop would. Terminates the program when minimum is
// below 2 or when no such length is representable as a long, rather
// than overflow.
// ---------------------------------------------------------------------------
long next_even_fft_size_radix7(
    const long minimum  // smallest acceptable even transform length
  );

#ifndef __cplusplus
#include "simde/x86/avx2.h"
#include "simde/x86/fma.h"
// ---------------------------------------------------------------------------
// SIMD type aliases for readability.
//
// A v4d holds four doubles side by side, its "lanes" 0, 1, 2, 3, and one
// simde_mm256_* call applies the same operation to all four lanes at
// once (one AVX2 register on x86-64, two NEON registers on arm64). A v2d
// holds two doubles: one half of a v4d, lanes 0,1 (the low half) or
// lanes 2,3 (the high half). Vector variables carry a v prefix. In the
// halo spectra the four lanes are four consecutive mass nodes q, q+1,
// q+2, q+3 of one quadrature sum, so a v4d line does what the scalar
// path's line does for one node, four nodes at a time.
//
//
// All SIMD code goes through SIMDe (SIMD Everywhere), which provides
// portable intrinsics: native AVX2/SSE2 instructions on x86; on arm64,
// NEON instructions, a 256-bit operation running as two 128-bit halves.
// An operation without a NEON counterpart (the gather) runs as a loop
// over its lanes.
//
// The short aliases keep the vectorized code readable without repeating
// the simde__ prefix on every variable declaration.
//
//   v4d  = 4 doubles (one AVX2 register on x86, two NEON registers on
//          arm64): the lanes of limber_fill_interp and of the Fy
//          normalization in cfftlog_ells_p2
//   v2d  = 2 doubles (SSE2, one NEON register)
//   v4i  = 4 int32s (SSE2): the per-lane table indices of the gathers in
//          limber_fill_interp (i32gather_pd: one instruction on x86 AVX2)
// ---------------------------------------------------------------------------
typedef simde__m256d v4d;
typedef simde__m128d v2d;
typedef simde__m128i v4i;

// ---------------------------------------------------------------------------
// Reduce a 256-bit SIMD register containing four packed doubles to a
// single scalar sum.
//
// Performs a horizontal add across all four lanes of the input register
// and returns the result as a plain double: the lanes are stored to
// memory and added left to right, ((lane 0 + lane 1) + lane 2) + lane 3.
// ---------------------------------------------------------------------------
double simd_horizontal_sum(
    simde__m256d four_lanes  // 256-bit register holding four doubles to sum
  );

// ---------------------------------------------------------------------------
// exp(value) - 1 at full double precision for a complex exponent: the
// complex counterpart the C standard library's expm1 lacks. A small
// exponent puts exp(value) close to one, so the direct cexp(value) -
// 1.0 cancels leading digits; below a threshold magnitude the
// implementation switches to a truncated Taylor series that is exact
// to machine precision (basics.c tells the quantitative story).
//
// double _Complex is the built-in C99 spelling of double complex;
// using it keeps <complex.h>, with its one-letter macro I, out of
// every file that includes this header. The declaration is hidden
// from C++, which has no _Complex type; the callers are C files.
// ---------------------------------------------------------------------------
double _Complex expm1_complex(
    const double _Complex value  // exponent whose exp - 1 is needed
  );
#endif

#ifdef __cplusplus
}
#endif
#endif // HEADER GUARD
