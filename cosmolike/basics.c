#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <gsl/gsl_errno.h>
#include <gsl/gsl_sf_gamma.h>
#include <gsl/gsl_sf_legendre.h>
#include <gsl/gsl_interp.h>
#include <gsl/gsl_spline.h>

#include "structs.h"
#include "basics.h"

#include "log.c/src/log.h"
#include <complex.h>


// ---------------------------------------------------------------------------
// Detect uniform or piecewise-uniform structure in a 1D grid.
//
// A "segment" is a maximal contiguous range of x[] with constant spacing
// (within relative tolerance rtol). A perfectly uniform linspace gives 1
// segment; np.concatenate of two linspaces with different spacings gives 2.
//
// Returns the number of segments found (>= 1). Aborts if x is not strictly
// increasing, or if the number of segments would exceed max_seg.
//
// Caller provides 4 output arrays of length >= max_seg. On return, the first
// nseg entries describe each segment for direct-index lookup:
//
//     start[s]   = index in x[] where segment s begins
//     len[s]     = number of points in segment s
//     xmin[s]    = x[start[s]]
//     inv_dx[s]  = 1 / spacing within segment s     (multiply, don't divide)
//
// To find the bucket of a query value q in segment s:
//     idx = start[s] + (int)((q - xmin[s]) * inv_dx[s]);
// ---------------------------------------------------------------------------
int detect_uniform_segments(
    const double *x,  // sorted grid coordinates [n]
    int n,            // number of grid nodes
    double rtol,      // relative spacing tolerance
    int max_seg,      // maximum allowed segments
    int *start,       // segment starting indices
    int *len,         // segment node counts
    double *xmin,     // first coordinate per segment
    double *inv_dx,   // inverse segment spacing
    const char *name  // diagnostic label
  )
{
  if (n < 2) {
    log_fatal("%s: need at least two grid points, got n=%d", name, n);
    exit(EXIT_FAILURE);
  }

  int nseg  = 0; // number of segments closed out so far
  int begin = 0; // index where the current segment started
  
  double dx = x[1] - x[0]; // reference spacing of the current segment
  if (!(dx > 0.0) || !isfinite(dx)) {
    log_fatal("%s: invalid first grid interval", name);
    exit(EXIT_FAILURE);
  }

  // Walk pairs (x[i], x[i+1]) and close out a segment whenever the spacing
  // changes, or the scan hits the end of the array. The (i == n-1) guard
  // handles the final segment without a duplicated close-out block after
  // the loop.
  for (int i = 1; i < n; i++) {
    // At i == n-1, x[i+1] doesn't exist; reuse dx so is_break fires from
    // the end-of-array condition, not from a phantom spacing comparison.
    const double d = (i < n - 1) ? x[i+1] - x[i] : dx;

    if (!(d > 0.0) || !isfinite(d)) {
        log_fatal("%s: invalid grid interval at i=%d", name, i);
        exit(EXIT_FAILURE);
    }

    // Break the segment if (a) we've reached the end of the array, or
    // (b) the spacing has changed by more than rtol relative to the
    // segment's reference spacing dx.
    const int is_break = (i == n - 1) || (fabs(d - dx) > rtol * fabs(dx));

    if (is_break) {
      if (nseg >= max_seg) {
        log_fatal("%s: more than %d segments detected at i=%d "
                  "(d=%.6e, ref=%.6e)", name, max_seg, i, d, dx);
        exit(EXIT_FAILURE);
      }

      // Record the segment that just ended.
      // Note: when i == n-1 the segment extends through index n-1
      // (n - begin points); otherwise it stops at index i (i - begin + 1
      // points, because index i is shared with the next segment as its
      // start).
      start[nseg]  = begin;
      len[nseg]    = (i == n - 1) ? n - begin : i - begin + 1;
      xmin[nseg]   = x[begin];
      inv_dx[nseg] = 1.0 / dx;
      nseg++;

      // Begin the next segment at i, with the just-measured spacing
      // as its reference. (Irrelevant if i == n-1, harmless.)
      begin = i;
      dx    = d;
    }
  }

  return nseg;
}

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// SIMD FUNCTIONS
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// simd4.h uses native instructions when available. On older x86
// processors, SIMDe can implement the same four lanes with two SSE2
// registers. This is a supported target for these kernels.

// -----------------------------------------------------------------------------
// What is SIMD, and what is its basic building block?
// A normal double variable holds 1 number (64 bits).
// A v4d holds 4 doubles side-by-side (256 bits = 4 x 64).
//
// Think of it as a box with 4 slots ("lanes"):
//
//   v4d box = [ slot0 | slot1 | slot2 | slot3 ]
//                        64 bit  64 bit  64 bit  64 bit
//                      <----------- 256 bits ---------->
//
// Adding two such boxes adds all 4 slots in parallel:
//
//   box_a = [ 1.0 | 2.0 | 3.0 | 4.0 ]
//   box_b = [ 5.0 | 6.0 | 7.0 | 8.0 ]
//   result = [ 6.0 | 8.0 | 10.0 | 12.0 ]   (one AVX2 instruction on
//   x86-64; two NEON instructions, one per two-lane half, on arm64)
// -----------------------------------------------------------------------------
double simd_horizontal_sum(v4d four_lanes)
{ // Takes a 4-lane register and sums all 4 values into a single double
  double tmp[4]; // Store the 4 lanes into a regular C array
  // scalar: for (int l = 0; l < 4; l++) { tmp[l] = four_lanes[l]; }
  //
  // storeu writes lane l of four_lanes to tmp[l], l = 0..3 (the u means
  // tmp needs no 32-byte alignment); the return then adds the four values
  // left to right, ((tmp[0] + tmp[1]) + tmp[2]) + tmp[3]
  simde_mm256_storeu_pd(tmp, four_lanes);
  return tmp[0] + tmp[1] + tmp[2] + tmp[3];
}

// ---------------------------------------------------------------------------
// SIMD-accelerated horizontal sum of a double array (SIMDe: AVX2 on
// x86-64, NEON on arm64).
//
// Computes: result = a[0] + a[1] + ... + a[n-1]
//
// Uses two independent 256-bit accumulators (4 doubles each) to exploit
// instruction-level parallelism: the CPU can issue adds to both accumulators
// simultaneously since they have no data dependency. This halves the
// effective latency of the reduction chain compared to a single accumulator.
//
// The main loop processes 8 elements per iteration (2 x 4-wide loads).
// Then simd_horizontal_sum adds each accumulator's four lanes in lane
// order, the two partial sums are added (accum_A's first), and a scalar
// tail adds the remaining n % 8 elements one at a time. This order
// differs from a left-to-right loop over a, so the two results can
// differ in the last bits.
//
// scalar: double sum_A[4] = {0.0}, sum_B[4] = {0.0};
//         int q = 0;
//         for (; q <= n - 8; q += 8) {
//           for (int l = 0; l < 4; l++) {
//             sum_A[l] += a[q + l];      // lane l of accum_A
//             sum_B[l] += a[q + 4 + l];  // lane l of accum_B
//           }
//         }
//         double result = (((sum_A[0] + sum_A[1]) + sum_A[2]) + sum_A[3])
//                       + (((sum_B[0] + sum_B[1]) + sum_B[2]) + sum_B[3]);
//         for (; q < n; q++) { result += a[q]; }
// ---------------------------------------------------------------------------
double simd_array_sum(
    const double* restrict a,  // input array, length n (need not be aligned)
    const int n                // number of elements to sum
  )
{
  // setzero: all four lanes of accum_A start at 0.0; lane l collects
  // a[q + l] over the main-loop steps (scalar: sum_A[l] = 0.0)
  v4d accum_A = simde_mm256_setzero_pd();
  // setzero: accum_B likewise; lane l collects a[q + 4 + l]
  // (scalar: sum_B[l] = 0.0)
  v4d accum_B = simde_mm256_setzero_pd();
 
  int q = 0;
  for (; q <= n - 8; q += 8) { // Main loop: process 8 doubles per iteration
    // loadu reads a[q..q+3] into lanes 0..3 (no 32-byte alignment
    // needed; q <= n - 8 keeps this step's eight reads inside a), and
    // add_pd adds lane by lane: sum_A[l] += a[q + l], l = 0..3
    const v4d loaded_A = simde_mm256_loadu_pd(a + q);
    // Add the first four input elements to their four running lane sums.
    accum_A = simde_mm256_add_pd(accum_A, loaded_A);
    // loadu reads a[q+4..q+7]; add_pd: sum_B[l] += a[q + 4 + l]
    const v4d loaded_B = simde_mm256_loadu_pd(a + q + 4);
    // Add the next four elements to the independent second accumulator.
    accum_B = simde_mm256_add_pd(accum_B, loaded_B);
  }
  // Combine the four lane subtotals of the first accumulator.
  const double sum_A = simd_horizontal_sum(accum_A);
  // Combine the four lane subtotals of the second accumulator.
  const double sum_B = simd_horizontal_sum(accum_B);
  double result = sum_A + sum_B;
  for (; q < n; q++) { // Scalar tail: remaining 0-7 elements, one at a time
    result += a[q];
  }
  return result;
}

// ---------------------------------------------------------------------------
// Allocate a GSL interpolation object of the globally configured scheme.
//
// The interpolation type is selected via Ntable.photoz_interpolation_type:
//   - 0: cubic spline (gsl_interp_cspline)
//   - 1: linear (gsl_interp_linear)
//   - 2 (or any other value): Steffen monotone interpolation
//     (gsl_interp_steffen)
//
// @param n  Number of data points the interpolation object must support.
//           Must satisfy the minimum size requirement of the chosen method
//           (e.g., >= 2 for linear, >= 3 for cubic spline).
// @return   Pointer to the newly allocated gsl_interp. Never returns NULL;
//           terminates the program on allocation failure.
// ---------------------------------------------------------------------------
gsl_interp* malloc_gsl_interp(const int n)
{
  gsl_interp* result;
  if (0 == Ntable.photoz_interpolation_type) {
    result = gsl_interp_alloc(gsl_interp_cspline, n);
  }
  else if (1 == Ntable.photoz_interpolation_type) {
    result = gsl_interp_alloc(gsl_interp_linear, n);
  }
  else {
    result = gsl_interp_alloc(gsl_interp_steffen, n);
  }
  if (NULL == result) {
    log_fatal("array allocation failed");
    exit(1);
  }
  return result;
}

// ---------------------------------------------------------------------------
// Allocate a GSL spline object of the globally configured scheme.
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
gsl_spline* malloc_gsl_spline(const int n)
{
  gsl_spline* result;
  if (0 == Ntable.photoz_interpolation_type) {
    result = gsl_spline_alloc(gsl_interp_cspline, n);
  }
  else if (1 == Ntable.photoz_interpolation_type) {
    result = gsl_spline_alloc(gsl_interp_linear, n);
  }
  else {
    result = gsl_spline_alloc(gsl_interp_steffen, n);
  }
  if (NULL == result) {
    log_fatal("array allocation failed");
    exit(1);
  }
  return result;
}

// ---------------------------------------------------------------------------
// Allocate a Gauss-Legendre integration table using GSL.
//
// Keep node generation and table ownership inside GSL. Callers cache this
// table, so allocation is preparation work rather than part of each integral.
// The wrapper only turns allocation failure into the same fatal error used
// by the other allocation helpers in this file.
//
// @param n  Number of quadrature points over the integration interval.
// @return   A GSL table; release with gsl_integration_glfixed_table_free.
// ---------------------------------------------------------------------------
gsl_integration_glfixed_table* malloc_gslint_glfixed(const int n)
{
  gsl_integration_glfixed_table* w = gsl_integration_glfixed_table_alloc(n);
  if (NULL == w) {
    log_fatal("array allocation failed");
    exit(1);
  }

  return w;
}

// ---------------------------------------------------------------------------
// Allocate a Gauss-Legendre table with ceil(base_nodes*factor) nodes, at
// least one: the base order of a probe's integration_accuracy ladder
// refined by that probe's integration_accuracy_<probe> factor.
//
// The product is formed in double so that a large factor cannot overflow
// an int before the check. A rule shared by max_panels panels of one
// integral must keep max_panels*nodes within INT_MAX, the range of the
// int indices of the callers' node arrays. The negated comparisons also
// reject a NaN factor, because every comparison with NaN is false.
//
// @param base_nodes    Order selected by the integration_accuracy ladder.
// @param factor        Per-probe multiplier (finite and positive).
// @param max_panels    Largest number of panels that share this rule.
// @param accuracy_name Name of the yaml setting, for the error message.
// @return   A GSL table; release with gsl_integration_glfixed_table_free.
// ---------------------------------------------------------------------------
gsl_integration_glfixed_table* malloc_gslint_glfixed_scaled(
    const int base_nodes,      // base quadrature node count
    const double factor,       // quadrature refinement factor
    const int max_panels,      // maximum quadrature panels
    const char* accuracy_name  // accuracy-control label
  )
{
  const double nodes_per_panel = ceil(base_nodes*factor);
  const int max_nodes_per_panel = INT_MAX/max_panels;
  if (!(factor > 0.0) || !(nodes_per_panel <= max_nodes_per_panel)) {
    log_fatal("%s = %.17g with %d base nodes exceeds the representable "
              "order of %d nodes per panel or is invalid",
              accuracy_name, factor, base_nodes, max_nodes_per_panel);
    exit(EXIT_FAILURE);
  }
  const int nodes = (nodes_per_panel < 1.0) ? 1 : (int) nodes_per_panel;
  return malloc_gslint_glfixed(nodes);
}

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
// Allocate a 4D array as a single 64-byte-aligned contiguous block with
// pointer indirection for convenient multi-index access (result[i][j][k][l]).
//
// All internal pointer arrays and the data region are padded to 64-byte
// boundaries, suitable for SIMD and cache-friendly access patterns.
//
// The caller is responsible for freeing the returned pointer (a single
// free() releases both the pointer arrays and the data block).
// ---------------------------------------------------------------------------
// Keep every allocator product and padded byte count representable. Each
// dimension is also bounded by the int loop indices used to wire rows.
static inline void check_allocator_extents(
    const char* name, // diagnostic label
    long nx,          // first-axis extent
    long ny,          // second-axis extent
    long nz,          // third-axis extent
    long nw           // fourth-axis extent
  )
{
  const long extent[4] = {nx, ny, nz, nw};
  size_t product = 1;
  for (int i = 0; i < 4; i++) {
    if (extent[i] < 0 || extent[i] > INT_MAX ||
        product > SIZE_MAX / 256 / (size_t)(extent[i] ? extent[i] : 1)) {
      log_fatal("invalid or overflowing array dimensions in %s", name);
      exit(EXIT_FAILURE);
    }
    product *= (size_t)(extent[i] ? extent[i] : 1);
  }
}

static inline size_t pad_to_64(size_t nbytes)
{
  const size_t alignment = 64;
  return nbytes + (alignment - nbytes % alignment) % alignment;
}

static inline size_t pad_row_bytes(size_t nbytes)
{
  size_t padded = pad_to_64(nbytes);
  // Keep consecutive rows from starting at the same page offset.
  // The extra 128 bytes preserve 64-byte alignment. The pointer
  // tables and the number of physical samples do not change.
  if (4096 <= padded && 0 == padded % 4096) {
    padded += 128;
  }
  return padded;
}

void**** malloc4d(
    const long nx,  // extent of the 1st dimension
    const long ny,  // extent of the 2nd dimension
    const long nz,  // extent of the 3rd dimension
    const long nw   // extent of the 4th dimension
  )
{
  const size_t align = 64;
  check_allocator_extents("malloc4d", nx, ny, nz, nw);

  size_t nxp = (size_t)nx * sizeof(double***);
  nxp = pad_to_64(nxp);
  nxp = nxp / sizeof(double***);

  size_t nxyp = (size_t)nx * (size_t)ny * sizeof(double**);
  nxyp = pad_to_64(nxyp);
  nxyp = nxyp / sizeof(double**);

  size_t nxyzp = (size_t)nx * (size_t)ny * (size_t)nz * sizeof(double*);
  nxyzp = pad_to_64(nxyzp);
  nxyzp = nxyzp / sizeof(double*);

  // each row of nw doubles, padded
  size_t nwp = (size_t)nw * sizeof(double);
  nwp = pad_row_bytes(nwp);
  nwp = nwp / sizeof(double);

  size_t nbytes = nxp * sizeof(double***) +
                 nxyp * sizeof(double**) +
                 nxyzp * sizeof(double*) +
                 (size_t)nx * (size_t)ny * nz * nwp * sizeof(double);
  if (0 == nbytes) {
    nbytes = align;
  }
  void* raw_block = NULL;
  if (0 != posix_memalign(&raw_block, align, nbytes)) {
    log_fatal("posix_memalign failed in malloc4d");
    exit(EXIT_FAILURE);
  }

  double**** tab = (double****) raw_block;

  // Start of each region inside the block, in bytes: the first table
  // (tab, nx entries), then lvl3 ((size_t)nx*ny), then lvl2
  // ((size_t)nx*(size_t)ny*nz), and finally the rows
  // of data, each region padded to 64 bytes as computed above.
  double*** lvl3 = (double***) ((char*) raw_block +
                                nxp * sizeof(double***));
  double**  lvl2 = (double**)  ((char*) raw_block + 
                                nxp * sizeof(double***) +
                                nxyp * sizeof(double**));
  double*   data = (double*)   ((char*) raw_block +
                                nxp * sizeof(double***) +
                                nxyp * sizeof(double**) +
                                nxyzp * sizeof(double*));

  // Wire the pointer tables: tab[i] -> lvl3 row i, tab[i][j] -> lvl2 row
  // (i, j), tab[i][j][k] -> data row (i, j, k), nwp doubles apart. Each
  // i writes its own entries, so the iterations run in parallel.
  #pragma omp parallel for
  for (int i = 0; i < nx; ++i) {
    tab[i] = lvl3 + (size_t)i * ny;
    for (int j = 0; j < ny; ++j) {
      tab[i][j] = lvl2 + ((size_t)ny * i + j) * nz;
      for (int k = 0; k < nz; ++k) {
        tab[i][j][k] = data + (((size_t)ny * i + j) * nz + k) * nwp;
      }
    }
  }
  return (void****) tab;
}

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
  )
{
  const size_t align = 64;
  check_allocator_extents("malloc3d", nx, ny, nz, 1);

  // first pointer table: nx double** pointers
  size_t nxp = (size_t)nx * sizeof(double**);
  nxp = pad_to_64(nxp);
  nxp = nxp / sizeof(double**);

  // second pointer table: (size_t)nx*ny double* pointers
  size_t nxyp = (size_t)nx * (size_t)ny * sizeof(double*);
  nxyp = pad_to_64(nxyp);
  nxyp = nxyp / sizeof(double*);

  // each row of nz doubles, padded
  size_t nzp = (size_t)nz * sizeof(double);
  nzp = pad_row_bytes(nzp);
  nzp = nzp / sizeof(double);

  size_t nbytes = nxp * sizeof(double**) +
                 nxyp * sizeof(double*) +
                 (size_t)nx * (size_t)ny * nzp * sizeof(double);
  if (0 == nbytes) {
    nbytes = align;
  }
  void* raw_block = NULL;
  if (0 != posix_memalign(&raw_block, align, nbytes)) {
    log_fatal("posix_memalign failed in malloc3d");
    exit(EXIT_FAILURE);
  }

  double*** tab = (double***) raw_block;
  #pragma omp parallel for
  for (int i = 0; i < nx; ++i) {
    tab[i] = (double**) ((char*) raw_block +
             nxp * sizeof(double**)) + (size_t)ny * i;
    for (int j = 0; j < ny; ++j) {
      tab[i][j] = (double*) ((char*) raw_block +
                  nxp * sizeof(double**) +
                  nxyp * sizeof(double*)) + nzp * ((size_t)ny * i + j);
    }
  }
  return (void***) tab;
}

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
  )
{
  const size_t align = 64;
  check_allocator_extents("malloc2d_int", nx, ny, 1, 1);
  size_t nxp = (size_t)nx * sizeof(int*);
  nxp = pad_to_64(nxp);
  nxp = nxp / sizeof(int*);
  size_t nyp = (size_t)ny * sizeof(int);
  nyp = pad_to_64(nyp);
  nyp = nyp / sizeof(int);
  size_t nbytes = sizeof(int*)*nxp + sizeof(int)*(size_t)nx*nyp;
  if (0 == nbytes) {
    nbytes = align;
  }
  void* raw_block = NULL;
  if (0 != posix_memalign(&raw_block, align, nbytes)) {
    log_fatal("array allocation failed (malloc2d_int)");
    exit(EXIT_FAILURE);
  }
  int** tab = (int**) raw_block;
  #pragma omp parallel for
  for (int i = 0; i < nx; ++i) {
    // with padding, the copy needs the byte-level cast
    // (char*) raw_block + nxp*sizeof(int*) to get the exact padded offset
    tab[i] = (int*) ((char*) raw_block + nxp*sizeof(int*)) + (size_t)i * nyp;
  }
  return (void**) tab;
}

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
  )
{
  const size_t align = 64;
  check_allocator_extents("malloc2d", nx, ny, 1, 1);

  size_t nxp = (size_t)nx * sizeof(double*);
  nxp = pad_to_64(nxp);
  nxp = nxp/sizeof(double*);

  size_t nyp = (size_t)ny * sizeof(double);
  nyp = pad_row_bytes(nyp);
  nyp = nyp/sizeof(double);

  size_t nbytes = sizeof(double*)*nxp+sizeof(double)*(size_t)nx*nyp;
  if (0 == nbytes) {
    nbytes = align;
  }
  void* raw_block = NULL;
  if (0 != posix_memalign(&raw_block, align, nbytes)) {
    log_fatal("posix_memalign failed for malloc2d");
    exit(EXIT_FAILURE);
  }

  double** tab = (double**) raw_block;
  #pragma omp parallel for
  for (int i = 0; i < nx; ++i) {
    // with padding, the byte-level cast (char*) raw_block plus
    // nxp*sizeof(double*) bytes gives the exact padded start of the data
    tab[i] = (double*) ((char*) raw_block + nxp*sizeof(double*))
      + (size_t)i * nyp;
  }
  return (void**) tab;
}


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
  )
{
  const size_t align = 64;
  check_allocator_extents("malloc1d_int", nx, 1, 1, 1);
  size_t nxp = (size_t)nx * sizeof(int);
  if (0 == nxp) {
    nxp = align;
  }
  nxp = pad_to_64(nxp);
  void* vec = NULL;
  if (0 != posix_memalign(&vec, align, nxp)) {
    log_fatal("array allocation failed (malloc1d_int)");
    exit(EXIT_FAILURE);
  }
  return vec;
}

// ---------------------------------------------------------------------------
// Allocate a 1D array of double as one 64-byte-aligned contiguous block.
//
// The total allocation is padded to a 64-byte boundary, suitable for
// SIMD and cache-friendly access patterns.
//
// The caller is responsible for freeing the returned pointer.
// ---------------------------------------------------------------------------
void* malloc1d(
    const int nx   // number of double elements to allocate
  )
{
  const size_t align = 64;
  check_allocator_extents("malloc1d", nx, 1, 1, 1);
  size_t nxp = (size_t)nx * sizeof(double);
  if (0 == nxp) {
    nxp = align;
  }
  nxp = pad_to_64(nxp);
  void* vec = NULL;
  if (0 != posix_memalign(&vec, align, nxp)) {
    log_fatal("array allocation failed (malloc1d)");
    exit(EXIT_FAILURE);
  }
  return vec;
}

// ---------------------------------------------------------------------------
// Allocate a zeroed 1D double array as one 64-byte-aligned contiguous block.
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
  )
{
  check_allocator_extents("calloc1d", nx, 1, 1, 1);
  size_t nbytes = sizeof(double) * nx;
  if (0 == nbytes) {
    nbytes = 64;
  }
  void* vec = NULL;
  if (0 != posix_memalign(&vec, 64, nbytes)) {
    log_fatal("array allocation failed (calloc1d)");
    exit(EXIT_FAILURE);
  }
  memset(vec, 0, nbytes);
  return vec;
}

// ---------------------------------------------------------------------------
// Allocate a 1D array of nx elements of any type, each size bytes, as a
// single 64-byte-aligned contiguous block.
//
// As in malloc1d, the total allocation is padded to a 64-byte boundary
// and the memory is left uninitialized. An element count whose byte
// size overflows size_t aborts instead of wrapping around.
//
// The caller is responsible for freeing the returned pointer.
// ---------------------------------------------------------------------------
void* malloc1d_generic(
    const size_t nx,   // number of elements to allocate
    const size_t size  // size of one element in bytes, e.g. sizeof(*p)
  )
{
  const size_t align = 64;
  if (size > 0 && nx > (SIZE_MAX - align)/size) {
    log_fatal("array size overflow (malloc1d_generic)");
    exit(EXIT_FAILURE);
  }
  size_t nxp = nx * size;
  // posix_memalign may answer a zero-byte request with NULL and still
  // report success, and the callers here read NULL as an allocation
  // failure. A zero-element request - an empty table whose count was
  // computed at run time - therefore allocates one alignment block: a
  // valid pointer the caller can free, with no readable elements.
  if (0 == nxp) {
    nxp = align;
  }
  nxp = pad_to_64(nxp);
  void* vec = NULL;
  if (0 != posix_memalign(&vec, align, nxp)) {
    log_fatal("array allocation failed (malloc1d_generic)");
    exit(EXIT_FAILURE);
  }
  return vec;
}

// ---------------------------------------------------------------------------
// Allocate a 1D array of nx elements of any type, each size bytes, as a
// single 64-byte-aligned contiguous block, zero-initialized.
//
// As in calloc1d, the size is not rounded up: exactly nx*size bytes,
// all set to zero before returning. An element count whose byte size
// overflows size_t aborts instead of wrapping around.
//
// The caller is responsible for freeing the returned pointer.
// ---------------------------------------------------------------------------
void* calloc1d_generic(
    const size_t nx,   // number of elements to allocate
    const size_t size  // size of one element in bytes, e.g. sizeof(*p)
  )
{
  if (size > 0 && nx > SIZE_MAX/size) {
    log_fatal("array size overflow (calloc1d_generic)");
    exit(EXIT_FAILURE);
  }
  size_t total = nx * size;
  // posix_memalign may answer a zero-byte request with NULL and still
  // report success; the callers here read NULL as an allocation
  // failure, and memset on a NULL block is undefined even for zero
  // bytes. A zero-element request - ncontraction in the three-point
  // covariance assembly can legitimately count to zero - therefore
  // allocates one 64-byte block, zeroed like any other: a valid
  // pointer the caller can free, with no readable elements.
  if (0 == total) {
    total = 64;
  }
  void* vec = NULL;
  if (0 != posix_memalign(&vec, 64, total)) {
    log_fatal("array allocation failed (calloc1d_generic)");
    exit(EXIT_FAILURE);
  }
  memset(vec, 0, total);
  return vec;
}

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
  )
{
  const size_t align = 64;
  check_allocator_extents("malloc2d_fftwc", nx, ny, 1, 1);

  size_t nxp = (size_t)nx * sizeof(fftw_complex*);
  nxp = pad_to_64(nxp);
  nxp = nxp / sizeof(fftw_complex*);

  size_t nyp = (size_t)ny * sizeof(fftw_complex);
  nyp = pad_to_64(nyp);
  nyp = nyp / sizeof(fftw_complex);

  size_t nbytes = sizeof(fftw_complex*) * nxp +
                 sizeof(fftw_complex)  * (size_t)nx * nyp;
  if (0 == nbytes) {
    nbytes = align;
  }
  void* raw_block = NULL;
  if (0 != posix_memalign(&raw_block, align, nbytes)) {
    log_fatal("array allocation failed (malloc2d_fftwc)");
    exit(1);
  }

  fftw_complex** tab = (fftw_complex**) raw_block;
  fftw_complex*  data = (fftw_complex*)
    ((char*) raw_block + sizeof(fftw_complex*) * nxp);

  for (int i = 0; i < nx; i++) {
    tab[i] = data + (size_t)i * nyp;
  }
  return (void**) tab;
}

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
  )
{
  const size_t align = 64;
  check_allocator_extents("malloc2d_fftwp", nx, ny, 1, 1);

  size_t nxp = (size_t)nx * sizeof(fftw_plan*);
  nxp = pad_to_64(nxp);
  nxp = nxp / sizeof(fftw_plan*);

  size_t nbytes = sizeof(fftw_plan*) * nxp +
                 sizeof(fftw_plan)  * (size_t)nx * ny;
  if (0 == nbytes) {
    nbytes = align;
  }
  void* raw_block = NULL;
  if (0 != posix_memalign(&raw_block, align, nbytes)) {
    log_fatal("array allocation failed (malloc2d_fftwp)");
    exit(1);
  }

  fftw_plan** tab = (fftw_plan**) raw_block;
  fftw_plan*  data = (fftw_plan*)
    ((char*) raw_block + sizeof(fftw_plan*) * nxp);

  for (int i = 0; i < nx; i++) {
    tab[i] = data + (size_t)i * ny;
  }
  return (void**) tab;
}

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
  )
{
  const size_t align = 64;
  check_allocator_extents("malloc2d_ptr", nx, ny, 1, 1);

  size_t nxp = (size_t)nx * sizeof(double**);
  nxp = pad_to_64(nxp);
  nxp = nxp / sizeof(double**);

  size_t nbytes = sizeof(double**) * nxp +
                 sizeof(double*)  * (size_t)nx * ny;
  if (0 == nbytes) {
    nbytes = align;
  }
  void* raw_block = NULL;
  if (0 != posix_memalign(&raw_block, align, nbytes)) {
    log_fatal("array allocation failed (malloc2d_ptr)");
    exit(1);
  }

  double*** tab = (double***) raw_block;
  double**  data = (double**)
    ((char*) raw_block + sizeof(double**) * nxp);

  for (int i = 0; i < nx; i++) {
    tab[i] = data + (size_t)i * ny;
  }
  return (void***) tab;
}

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
  )
{
  const size_t align = 64;
  check_allocator_extents("malloc3d_ptr", nx, ny, nz, 1);

  size_t nxp = (size_t)nx * sizeof(double***);
  nxp = pad_to_64(nxp);
  nxp = nxp / sizeof(double***);

  size_t nxyp = (size_t)nx * (size_t)ny * sizeof(double**);
  nxyp = pad_to_64(nxyp);
  nxyp = nxyp / sizeof(double**);

  size_t nbytes = sizeof(double***) * nxp +
                 sizeof(double**)  * nxyp +
                 sizeof(double*)   * (size_t)nx * (size_t)ny * nz;
  if (0 == nbytes) {
    nbytes = align;
  }
  void* raw_block = NULL;
  if (0 != posix_memalign(&raw_block, align, nbytes)) {
    log_fatal("array allocation failed (malloc3d_ptr)");
    exit(1);
  }

  double**** tab = (double****) raw_block;
  double***  mid = (double***)
    ((char*) raw_block + sizeof(double***) * nxp);
  double**  slots = (double**)
    ((char*) raw_block + sizeof(double***) * nxp
                       + sizeof(double**)  * nxyp);

  for (int i = 0; i < nx; i++) {
    tab[i] = mid + (size_t)i * ny;
    for (int j = 0; j < ny; j++) {
      tab[i][j] = slots + ((size_t)i * ny + j) * nz;
    }
  }
  return (void****) tab;
}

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
    const long nz   // extent of the 3rd dimension (complex elements,
                    // before padding)
  )
{
  const size_t align = 64;
  check_allocator_extents("malloc3d_complex", nx, ny, nz, 1);

  size_t nxp = (size_t)nx * sizeof(double complex**);
  nxp = pad_to_64(nxp);
  nxp = nxp / sizeof(double complex**);

  size_t nxyp = (size_t)nx * (size_t)ny * sizeof(double complex*);
  nxyp = pad_to_64(nxyp);
  nxyp = nxyp / sizeof(double complex*);

  size_t nzp = (size_t)nz * sizeof(double complex);
  nzp = pad_to_64(nzp);
  nzp = nzp / sizeof(double complex);

  size_t nbytes = sizeof(double complex**) * nxp +
                 sizeof(double complex*)  * nxyp +
                 sizeof(double complex)   * (size_t)nx * (size_t)ny * nzp;
  if (0 == nbytes) {
    nbytes = align;
  }
  void* raw_block = NULL;
  if (0 != posix_memalign(&raw_block, align, nbytes)) {
    log_fatal("array allocation failed (malloc3d_complex)");
    exit(1);
  }

  double complex*** tab = (double complex***) raw_block;
  double complex**  lvl2 = (double complex**)
    ((char*) raw_block + sizeof(double complex**) * nxp);
  double complex*   data = (double complex*)
    ((char*) raw_block + sizeof(double complex**) * nxp +
                         sizeof(double complex*)  * nxyp);

  for (int i = 0; i < nx; i++) {
    tab[i] = lvl2 + (size_t)i * ny;
    for (int j = 0; j < ny; j++) {
      tab[i][j] = data + ((size_t)ny * i + j) * nzp;
    }
  }
  return (void***) tab;
}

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
// The angular bins are log-spaced between Ntable.vt[RANGE_MIN] and
// Ntable.vt[RANGE_MAX].
// The range is not a cache key here: init_binning_real_space
// (generic_interface.cpp) redraws Ntable.random when Ntheta or the range
// changes, which rebuilds this table and every kernel built from it.
// ---------------------------------------------------------------------------
bin_avg set_bin_average(
    const int i_theta,  // angular bin index, must be in [0, Ntable.Ntheta)
    const int j_L       // multipole index, must be in [0, Ntable.LMAX]
  )
{
  static double*** P  = NULL;
  static double** xminmax = NULL;
  static int ntheta = 0;
  static uint64_t cache [MAX_SIZE_ARRAYS];
  static int lmax = -1;

  if (i_theta < 0 || i_theta >= Ntable.Ntheta || j_L < 0 ||
      j_L > Ntable.LMAX) {
    log_fatal("set_bin_average: angular bin or multipole index out of range");
    exit(EXIT_FAILURE);
  }
  if (!(Ntable.vt[RANGE_MIN] > 0.) ||
      !(Ntable.vt[RANGE_MAX] > Ntable.vt[RANGE_MIN]) ||
      !isfinite(Ntable.vt[RANGE_MAX])) {
    log_fatal("set_bin_average: expected finite increasing positive angles");
    exit(EXIT_FAILURE);
  }
  if (NULL == P || (ntheta != Ntable.Ntheta) || (lmax != Ntable.LMAX) ||
      fdiff2(cache[0], Ntable.random))
  {
    if (NULL != P) {
      free(P);
    }
    if (NULL != xminmax) {
      free(xminmax);
    }

    // Legendre computes l=0,...,lmax (inclusive)
    P  = (double***) malloc3d(4, Ntable.Ntheta, Ntable.LMAX+1);
    double** Pmin = P[0];
    double** Pmax = P[1];
    double** dPmin = P[2];
    double** dPmax = P[3];

    xminmax = (double**) malloc2d(2, Ntable.Ntheta);

    const double logdt =
        (log(Ntable.vt[RANGE_MAX])-log(Ntable.vt[RANGE_MIN]))/ Ntable.Ntheta;
    for(int i=0; i<Ntable.Ntheta ; i++) {
      xminmax[0][i] = cos(exp(log(Ntable.vt[RANGE_MIN]) + (i + 0.)*logdt));
      xminmax[1][i] = cos(exp(log(Ntable.vt[RANGE_MIN]) + (i + 1.)*logdt));
    }

    // One angular bin per iteration: check that both edge cosines are
    // valid Legendre arguments, then let GSL fill P_l and dP_l/dx at the
    // two edges for every l = 0 .. LMAX. Each iteration writes only the
    // rows of its own bin.
    int legendre_error = 0;
    #pragma omp parallel for reduction(|:legendre_error)
    for (int i=0; i<Ntable.Ntheta; i++) {
      if (!(fabs(xminmax[0][i]) <= 1.0)) {
        legendre_error = 1;
        continue;
      }
      if (!(fabs(xminmax[1][i]) <= 1.0)) {
        legendre_error = 1;
        continue;
      }
      
      int status = 
      gsl_sf_legendre_Pl_deriv_array(
          Ntable.LMAX, xminmax[0][i], Pmin[i], dPmin[i]);
      if (status) {
        legendre_error = 1;
        continue;
      }
      status = 
      gsl_sf_legendre_Pl_deriv_array(
          Ntable.LMAX, xminmax[1][i], Pmax[i], dPmax[i]);
      if (status) {
        legendre_error = 1;
      } 
    }

    if (legendre_error) {
      log_fatal("set_bin_average: invalid Legendre argument or GSL failure");
      exit(EXIT_FAILURE);
    }

    // the cache keys of the table just built
    ntheta = Ntable.Ntheta;
    lmax = Ntable.LMAX;
    cache[0] = Ntable.random;
  }

  // validate the indices, then copy bin i_theta's cached values at L = j_L
  if (!(i_theta < Ntable.Ntheta)) {
    log_fatal("bad i_theta index");
    exit(1);
  }
  if (j_L > Ntable.LMAX) {
    log_fatal("bad j_L index");
    exit(1);
  }
  bin_avg r;
  r.xmin = xminmax[0][i_theta];
  r.xmax = xminmax[1][i_theta];
  r.Pmin = P[0][i_theta][j_L];
  r.Pmax = P[1][i_theta][j_L];
  r.dPmin = P[2][i_theta][j_L];
  r.dPmax = P[3][i_theta][j_L];
  return r;
}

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
  )
{
  if (NULL == f || n <= 0 || !isfinite(dx) || !(dx > 0.0)) {
    log_fatal("interpol1d: expected data and a positive grid spacing");
    exit(EXIT_FAILURE);
  }
  if (!isfinite(x)) {
    log_fatal("interpol1d: nonfinite query");
    exit(EXIT_FAILURE);
  }
  double ans;
  if (x < a) {  
    ans = f[0]; // constant extrapolation
  }
  else {
    const double r = (x - a) / dx;
    if (!isfinite(r)) {
      log_fatal("interpol1d: invalid grid coordinate");
      exit(EXIT_FAILURE);
    }
    if (r >= n - 1) {
      return f[n-1];
    }
    const int i = (int) floor(r);
    if (i + 1 >= n) {
      ans = f[n-1]; // constant extrapolation
    }
    else {
      ans = (r - i) * (f[i + 1] - f[i]) + f[i];
    }
  }
  return ans;
}

// The input has one coordinate per cell, not an explicit final edge.
// Infer the missing outer edge from its nearest spacing; midpoint inputs
// also need half-spacing caps at both ends.
double histogram_bin_edge(
    const double* z,    // input left edges or centres
    const int nbins,    // number of input cells
    const int k,        // requested edge, 0 .. nbins
    const int convention // 0: left edges, 1: centres
  )
{
  if (1 == convention) {
    if (0 == k) {
      return z[0] - 0.5 * (z[1] - z[0]);
    }

    if (nbins == k) {
      return z[k - 1] + 0.5 * (z[k - 1] - z[k - 2]);
    }

    return z[k - 1] + 0.5 * (z[k] - z[k - 1]);
  }

  return (k < nbins) ? z[k] : z[k - 1] + (z[k - 1] - z[k - 2]);
}

// ---------------------------------------------------------------------------
// A constant input density h_k contributes h_k times its overlap width
// to each uniform output cell J. Thus the constant density of J is
//
//   y_J = sum_k h_k * length(J intersect bin_k) / (width(J) * norm),
//   norm = sum_k h_k * width(bin_k).
//
// Summing y_J * width(J) gives one: the output cells partition exactly
// the same support. Nonnegative inputs stay nonnegative. Inside an input
// cell this just repeats its density; a crossing cell averages its pieces.
// That crossing can redistribute mass across an original edge, so only
// the total probability is exactly conserved for arbitrary input edges.
// Refinement reduces the width over which that redistribution occurs.
//
// Each thread walks one histogram from left to right; no binary search
// or temporary allocation is needed. The serial sums within each row
// keep results independent of the number of threads.
//
// A density row has nfine cells but nfine + 1 slots (the table shape
// follows the edge row nhist), so entry nfine of rows 0 .. nhist-1 is not
// written.
// ---------------------------------------------------------------------------
void histogram_upsample_uniform(
    const double* edges,          // original cell edges, nbins+1
    const double* const* hist,    // original densities, nhist x nbins
    const int nhist,              // independent tomographic histograms
    const int nbins,              // original redshift cells
    const int nfine,              // uniform output cells
    double** table               // caller-owned [nhist+1][nfine+1]
  )
{
  if (NULL == edges || NULL == hist || NULL == table ||
      nhist <= 0 || nbins <= 0 || nfine <= 0) {
    log_fatal("Histogram interpolation needs nonempty input and output grids");
    exit(1);
  }
  for (int k = 0; k < nbins; k++) {
    if (!isfinite(edges[k]) || !(edges[k + 1] > edges[k])) {
      log_fatal("n(z) edges must be finite and strictly increasing (cell %d)",
                k);
      exit(1);
    }
  }

  if (!isfinite(edges[nbins])) {
    log_fatal("n(z) final edge must be finite");
    exit(1);
  }

  const double dx = (edges[nbins] - edges[0]) / nfine;
  double* fine = table[nhist];

  for (int j = 0; j < nfine; j++) {
    fine[j] = edges[0] + j * dx;
  }

  // Copy the last edge exactly: rounding in edges[0] + nfine * dx must
  // not make the overlap walk extend beyond the original histogram.
  fine[nfine] = edges[nbins];

  int invalid_normalization = 0;
  #pragma omp parallel for schedule(static) reduction(|:invalid_normalization)
  for (int i = 0; i < nhist; i++) {
    const double* restrict h = hist[i];
    double* restrict y = table[i];

    // Normalize using the original cell widths. Interpolated sample
    // sums would give the wrong total for irregularly spaced input bins.
    double norm = 0.0;
    for (int k = 0; k < nbins; k++) {
      norm += h[k] * (edges[k + 1] - edges[k]);
    }

    if (!(norm > 0.0) || !isfinite(norm)) {
      invalid_normalization = 1;
      continue;
    }

    // Walk both ordered grids together. Keep k between output cells:
    // a narrow output cell can stay in the same original bin, while a
    // wide one collects several partial-bin areas without searching.
    int k = 0;
    for (int j = 0; j < nfine; j++) {
      double left = fine[j];
      double area = 0.0;

      while (left < fine[j + 1]) {
        while (k + 1 < nbins && edges[k + 1] <= left) {
          k++;
        }

        // Stop at whichever boundary comes first. The next iteration
        // either advances the original bin or finishes this output cell.
        const double right = fmin(edges[k + 1], fine[j + 1]);
        area += h[k] * (right - left);
        left = right;
      }

      // Store a density, not a probability: dividing by this cell
      // width makes its integral recover the collected normalized area.
      y[j] = area / ((fine[j + 1] - fine[j]) * norm);
    }
  }
  if (invalid_normalization) {
    log_fatal("zero/negative/nonfinite n(z) normalization");
    exit(EXIT_FAILURE);
  }
}

// ---------------------------------------------------------------------------
// Natural cubic spline coefficients on a uniform grid.
//
// DERIVATION:
//   A cubic spline S_i(x) = y_i + b_i*\delta + c_i*\delta^2 + d_i*\delta^3
//   on each interval [x_i, x_{i+1}] (where \delta = x - x_i) must satisfy:
//     (1) interpolation:  S_i(x_i) = y_i,  S_i(x_{i+1}) = y_{i+1}
//     (2) C1 continuity:  S_i'(x_{i+1}) = S_{i+1}'(x_{i+1})
//     (3) C2 continuity:  S_i''(x_{i+1}) = S_{i+1}''(x_{i+1})
//
//   Conditions (1) and (3) give b_i and d_i in terms of the c's; then
//   condition (2) yields a tridiagonal system for the c_i coefficients
//   (second derivatives / 2). For general spacing h_i = x_{i+1} - x_i:
//
//     h_{i-1} c_{i-1} + 2(h_{i-1} + h_i) c_i + h_i c_{i+1}
//       = 3 [(y_{i+1} - y_i)/h_i - (y_i - y_{i-1})/h_{i-1}]
//
//   For a uniform grid (h_i = dx for all i), this simplifies to:
//
//     dx * c_{i-1} + 4*dx * c_i + dx * c_{i+1}
//       = (3/dx)(y_{i-1} - 2y_i + y_{i+1})
//
//   Dividing through by dx gives the symmetric tridiagonal system:
//
//     [1  4  1] [c_1, ..., c_{n-2}]^T
//       = (3/dx^2) [y_0-2y_1+y_2, ..., y_{n-3}-2y_{n-2}+y_{n-1}]^T
//
//   with natural boundary conditions c_0 = c_{n-1} = 0.
//
// ALGORITHM:
//   Thomas algorithm (forward elimination + back substitution) for
//   symmetric tridiagonal systems. Subdiagonal = superdiagonal = 1,
//   diagonal = 4. The multiplier m_i = 1/(4 - m_{i-1}) converges
//   quickly to 1/(4 - 1/(4 - ...)) ~ 0.268 (the continued fraction).
//
//   Forward sweep:  c_i = (rhs_i - c_{i-1}) * m_i
//   Back substitution:  c_i -= m_i * c_{i+1}
//
//   Cost: O(n) time, O(n) scratch space. Called once per cache rebuild.
//
// PARAMETERS:
//   y  - function values on the uniform grid (length n)
//   n  - number of grid points
//   dx - uniform grid spacing
//   c  - output: spline coefficients (length n), with c[0] = c[n-1] = 0
// ---------------------------------------------------------------------------
void spline_coeffs_uniform(
    const double* restrict y, // sampled values on uniform grid
    const int n,              // grid node count
    const double dx,          // uniform grid spacing
    double* restrict c        // output spline coefficients
  )
{
  // Thomas algorithm on the system derived in the header: every
  // interior row reads c_{i-1} + 4 c_i + c_{i+1} = rhs_i with
  // rhs_i = (3/dx^2)(y_{i-1} - 2 y_i + y_{i+1}), and the natural
  // boundaries pin c_0 = c_{n-1} = 0.
  double* scratch = (double*) malloc1d_generic(n, sizeof(double));
  const double inv_dx2 = 3.0 / (dx * dx); // the right side's scale

  c[0] = 0.0;       // natural boundary: S'' = 0 at the first node
  scratch[0] = 0.0; // row 1 has no subdiagonal term to eliminate

  // Forward elimination. After this loop, scratch[i] holds the
  // multiplier m_i = 1/(4 - m_{i-1}) (the off-diagonals are 1, so
  // m_{i-1} is also the eliminated subdiagonal's weight), and c[i]
  // holds the partially solved value (rhs_i - c_{i-1}) m_i.
  for (int i = 1; i < n - 1; i++) {
    // second difference of y: the discrete curvature driving S''
    const double rhs = inv_dx2 * (y[i-1] - 2.0 * y[i] + y[i+1]);
    const double m = 1.0 / (4.0 - scratch[i-1]);
    c[i] = (rhs - c[i-1]) * m;
    scratch[i] = m;
  }
  c[n-1] = 0.0; // natural boundary: S'' = 0 at the last node

  // Back substitution: remove each row's superdiagonal term (weight
  // m_i after elimination), last interior row first.
  for (int i = n - 2; i > 0; i--) {
    c[i] -= scratch[i] * c[i+1];
  }

  free(scratch);
}

// ---------------------------------------------------------------------------
// Preserve an Akima curve on a nested uniform lookup grid. GSL prepares
// the slopes on knots x[k] = k. On coarse interval k, with u in [0,1],
//
//   S(u) = y[k] + B*u + C*u^2 + D*u^3,
//   B = S'(k), C = 3*(y[k+1]-y[k]) - 2*B - S'(k+1),
//   D = B + S'(k+1) - 2*(y[k+1]-y[k]).
//
// Substitute u = u0 + t/refine for each fine interval. Its coefficients
// are S(u0), S'(u0)/refine, S''(u0)/(2*refine^2), D/refine^3.
// This is the same polynomial, not a second fit: a natural-cubic refit
// would impose C2 continuity that Akima need not satisfy and can ring.
// The hot reader uses fractional fine-grid t and three Horner steps.
//
// The caller caches the GSL object and arrays, and threads independent
// rows. Only this preparation touches GSL; runtime lookup uses no search.
// ---------------------------------------------------------------------------
void akima_upsample_uniform(
    const double* restrict x, // coarse knots 0, 1, ..., n-1
    const double* restrict y, // coarse values
    const int n,             // coarse node count
    const int refine,        // integer subdivisions per coarse interval
    gsl_spline* spline,      // caller-owned Akima workspace of size n
    double* restrict out,    // fine values, (n-1)*refine+1 entries
    double** coeff           // three rows: linear, quadratic and cubic
  )
{
  if (refine < 1 || gsl_spline_init(spline, x, y, n) != GSL_SUCCESS) {
    log_fatal("Akima preparation failed (n=%d, refinement=%d)", n, refine);
    exit(1);
  }

  gsl_interp_accel accel = {0};
  const double inv = 1.0 / refine;

  // Endpoint derivatives determine each Hermite cubic. Reuse the right
  // derivative as the next interval's left derivative, avoiding a repeat
  // GSL evaluation at their shared knot.
  double left = gsl_spline_eval_deriv(spline, x[0], &accel);
  for (int k = 0; k < n - 1; k++) {
    const double right = gsl_spline_eval_deriv(spline, x[k + 1], &accel);
    const double delta = y[k + 1] - y[k];
    const double c = 3.0 * delta - 2.0 * left - right;
    const double d = left + right - 2.0 * delta;

    // Translate and rescale the same polynomial onto each fine cell.
    // These are exact coefficient transformations, not another fit.
    for (int q = 0; q < refine; q++) {
      const int j = k * refine + q;
      const double u = q * inv;

      out[j] = y[k] + u * (left + u * (c + u * d));
      coeff[0][j] = (left + u * (2.0 * c + 3.0 * u * d)) * inv;
      coeff[1][j] = (c + 3.0 * u * d) * inv * inv;
      coeff[2][j] = d * inv * inv * inv;
    }

    left = right;
  }

  // The last node supplies the final endpoint value, but starts no
  // interval. Zero its unused coefficient slots to keep storage defined.
  const int last = (n - 1) * refine;
  out[last] = y[n - 1];

  for (int p = 0; p < 3; p++) {
    coeff[p][last] = 0.0;
  }
}

// ---------------------------------------------------------------------------
// Natural bicubic upsampling between two uniform 2D grids.
//
// The 2D version of the 1D strategy (spline_coeffs_uniform + the
// direct-index Horner evaluation): a coarse table zc, exact at its
// nxc x nyc nodes, fills a dense table zf at nxf x nyf nodes. Both
// grids are uniform along each axis and share their endpoints - that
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
// The passes commute in exact arithmetic (both orders give the unique
// tensor-product interpolant), so the order is a convention. Each 1D
// piece is the house machinery: c_q = S''(x_q)/2 from the [1 4 1]
// tridiagonal system (derived and solved by forward elimination +
// back substitution in spline_coeffs_uniform's header), then the cubic
//
//   S(x_q + dx) = y_q + b dx + c_q dx^2 + d dx^3
//     with d = (c_{q+1} - c_q) / (3 h)
//     and  b = (y_{q+1} - y_q)/h - h (c_{q+1} + 2 c_q)/3
//
// in Horner form, b and d computed once per coarse interval. The fine
// spacings follow from the shared endpoints (dxf = dxc (nxc-1)/(nxf-1))
// and the interval index is clamped onto the last interval against a
// 1-ulp overshoot of the shared top endpoint, as in the 1D consumers.
//
// tmp is row-major [x][y], so the x direction is strided in memory:
// pass 2 runs row-wise, every step one contiguous loop over the nyf
// fine columns (SIMDe, 4 doubles per operation, plus a scalar tail).
//
// Cost: O(nxc (nyc + nyf) + nyf (nxc + nxf)) time; O(nxc nyf) scratch
// as one 4 x nxc x nyf block plus O(nxc + nyc + nyf) small arrays.
// Called once per cache rebuild.
//
// PARAMETERS:
//   zc       - coarse table [nxc][nyc] (malloc2d layout)
//   nxc, nyc - coarse node counts (>= 4 each)
//   dxc, dyc - coarse grid spacings along x and y
//   zf       - output fine table [nxf][nyf] (malloc2d layout)
//   nxf, nyf - fine node counts
// ---------------------------------------------------------------------------
void spline2d_upsample_uniform(
    double** zc,      // coarse grid [nxc][nyc]
    const int nxc,    // coarse x nodes
    const int nyc,    // coarse y nodes
    const double dxc, // coarse x spacing
    const double dyc, // coarse y spacing
    double** zf,      // fine grid [nxf][nyf]
    const int nxf,    // fine x nodes
    const int nyf     // fine y nodes
  )
{
  // shared endpoints fix the fine spacings: (nxf - 1) dxf = (nxc - 1) dxc
  // and likewise along y
  const double dxf = dxc * ((double) (nxc - 1)) / ((double) (nxf - 1));
  const double dyf = dyc * ((double) (nyc - 1)) / ((double) (nyf - 1));

  // four [nxc][nyf] workspaces in one block: tmp (exact in x, fine in
  // y) and the three pass-2 coefficient tables cx, bx, dx3 (below)
  double*** w = (double***) malloc3d(4, nxc, nyf);
  double** tmp = w[0];
  const int ncmax = (nxc > nyc) ? nxc : nyc;
  double* cbuf = (double*) malloc1d_generic(ncmax, sizeof(double)); // 1D spline c

  // pass 1 (along y): each coarse row onto the fine columns. Fine
  // column j has the same interval q and offset del in every row
  // (qy, ey), and b, d are per coarse interval (by, dy), so no
  // division runs per fine node.
  int* qy = (int*) malloc1d_generic(nyf, sizeof(int));
  double* ey = (double*) malloc1d_generic(nyf, sizeof(double));
  for (int j=0; j<nyf; j++) {
    // position of fine column j in coarse spacings: uniform grids with
    // shared endpoints, so the interval index is a cast - no search
    const double r = (double) j * dyf / dyc;
    int q = (int) r;      // left node of the spline interval [q, q+1]
    if (q > nyc - 2) { // shared endpoint (up to 1 ulp overshoot)
      q = nyc - 2;
    }
    qy[j] = q;
    ey[j] = (r - q) * dyc; // offset inside the interval
  }
  double* by = (double*) malloc1d_generic(nyc - 1, sizeof(double));
  double* dy = (double*) malloc1d_generic(nyc - 1, sizeof(double));
  for (int i=0; i<nxc; i++) {
    // natural cubic spline through this row: cbuf[q] = S''(y_q)/2
    spline_coeffs_uniform(zc[i], nyc, dyc, cbuf);
    const double* restrict y = zc[i];
    const double* restrict cc = cbuf;
    // cubic S(y_q + del) = y_q + b del + c_q del^2 + d del^3 with
    //   S(y_{q+1}) = y_{q+1} (interpolate the right node)  -> b
    //   S'' linear from 2 c_q to 2 c_{q+1}                 -> d
    for (int q=0; q<nyc-1; q++) {
      by[q] = (y[q+1] - y[q])/dyc - dyc*(cc[q+1] + 2.0*cc[q])/3.0;
      dy[q] = (cc[q+1] - cc[q])/(3.0*dyc);
    }
    double* restrict out = tmp[i];
    for (int j=0; j<nyf; j++) {
      const int q = qy[j];
      const double del = ey[j];
      out[j] = y[q] + del*(by[q] + del*(cc[q] + del*dy[q])); // Horner form
    }
  }
  free(dy);
  free(by);
  free(ey);
  free(qy);

  // pass 2 (along x), row-wise. Every column of tmp has the same
  // [1 4 1] system along x (spline_coeffs_uniform's header), so the
  // multipliers m_q = 1/(4 - m_{q-1}) are shared (mq) and each solve
  // step runs over whole rows, with the per-element arithmetic of a
  // per-column 1D solve. cx[q][j] = S''/2 at coarse x node q of
  // column j; bx, dx3 = per-interval b and d (rows 0 .. nxc-2 used).
  double** cx = w[1];
  double** bx = w[2];
  double** dx3 = w[3];
  double* mq = (double*) malloc1d_generic(nxc, sizeof(double));
  const double inv_dx2 = 3.0 / (dxc * dxc); // the right side's scale
  mq[0] = 0.0; // row 1 has no subdiagonal term to eliminate
  // natural boundaries: S'' = 0 at the first and last x node
  for (int j=0; j<nyf; j++) {
    cx[0][j] = 0.0;
    cx[nxc-1][j] = 0.0;
  }
  // forward elimination, row by row: c_q = (rhs_q - c_{q-1}) m_q with
  // rhs_q = (3/dxc^2)(tmp_{q-1} - 2 tmp_q + tmp_{q+1}) in each column
  for (int q=1; q<nxc-1; q++) {
    const double m = 1.0 / (4.0 - mq[q-1]);
    mq[q] = m;
    const double* restrict t0 = tmp[q-1];
    const double* restrict t1 = tmp[q];
    const double* restrict t2 = tmp[q+1];
    const double* restrict c0 = cx[q-1];
    double* restrict c1 = cx[q];
    int j = 0;
    // SIMDe body, 4 columns per operation (AVX2 on x86, two NEON
    // registers on Apple Silicon); the scalar loop after it finishes
    // the last nyf % 4 columns. Every row loop below has the same shape:
    // lane l holds column j + l, so the four lanes are four independent
    // column splines that share m and never mix.
    //
    // scalar: for (j = 0; j < nyf; j++) {
    //           const double rhs = inv_dx2*(t0[j] - 2.0*t1[j] + t2[j]);
    //           c1[j] = (rhs - c0[j])*m;
    //         }
    //
    // set1 copies one scalar into all four lanes: inv_dx2 = 3/dxc^2, the
    // constant 2.0 and this row's multiplier m = m_q
    const v4d vinv = simde_mm256_set1_pd(inv_dx2);
    // Give all four column splines the coefficient 2 in their difference.
    const v4d vtwo = simde_mm256_set1_pd(2.0);
    // Give those columns the same row multiplier m_q.
    const v4d vm = simde_mm256_set1_pd(m);
    // scalar: for lane l=0..3, compute the rhs and c1[j+l] above;
    // the following scalar loop handles nyf modulo four columns.
    for (; j <= nyf - 4; j += 4) {
      // s = (t0[j] - 2.0*t1[j]) + t2[j] for columns j..j+3 (lanes 0..3),
      // the second difference at coarse x node q. loadu reads
      // tmp[q-1][j..j+3] (t0), tmp[q][j..j+3] (t1) and tmp[q+1][j..j+3]
      // (t2) without needing 32-byte alignment; mul forms 2.0*t1 (exact),
      // sub gives t0 - 2.0*t1, and add includes t2
      const v4d vt0 = simde_mm256_loadu_pd(t0 + j);
      // Read the center row at columns j through j+3.
      const v4d vt1 = simde_mm256_loadu_pd(t1 + j);
      // Read the row after the center at those columns.
      const v4d vt2 = simde_mm256_loadu_pd(t2 + j);
      // Form twice the center-row value in each column.
      const v4d vtwot1 = simde_mm256_mul_pd(vtwo, vt1);
      // Subtract that value from the preceding-row value.
      const v4d vdelta = simde_mm256_sub_pd(vt0, vtwot1);
      // Add the following row to complete each second difference.
      const v4d s = simde_mm256_add_pd(vdelta, vt2);
      // c1[j..j+3] = (inv_dx2*s - c0[j..j+3])*m: mul forms the tail's rhs,
      // loadu reads cx[q-1][j..j+3] (c0), and sub and the second mul
      // finish the step, the same three operations as the tail's two
      // statements; storeu writes the four lanes to cx[q][j..j+3]
      const v4d vrhs = simde_mm256_mul_pd(vinv, s);
      // Read the previous spline-curvature row for these columns.
      const v4d vc0 = simde_mm256_loadu_pd(c0 + j);
      // Subtract the previous curvature from the right-hand side.
      const v4d vdiff = simde_mm256_sub_pd(vrhs, vc0);
      // Apply m_q to obtain the next curvature row.
      const v4d vc1 = simde_mm256_mul_pd(vdiff, vm);
      // Write those four curvature values to row q.
      simde_mm256_storeu_pd(c1 + j, vc1);
    }
    for (; j<nyf; j++) {
      const double rhs = inv_dx2 * (t0[j] - 2.0 * t1[j] + t2[j]);
      c1[j] = (rhs - c0[j]) * m;
    }
  }
  // back substitution, last interior row first: c_q -= m_q c_{q+1} in
  // every column (lane l holds column j + l; lanes never mix).
  //
  // scalar: for (j = 0; j < nyf; j++) { c1[j] -= m*c2[j]; }
  //
  // cosmo_fnmadd4 keeps the product unrounded until the subtraction
  // on machines with a fused multiply-add, including both NEON halves.
  for (int q=nxc-2; q>0; q--) {
    const double m = mq[q];
    const double* restrict c2 = cx[q+1];
    double* restrict c1 = cx[q];
    int j = 0;
    // set1: this row's multiplier m = m_q in all four lanes
    const v4d vm = simde_mm256_set1_pd(m);
    // scalar: c1[j+l] -= m*c2[j+l] for each lane l; leftover columns
    // use the scalar loop after this four-column block.
    for (; j <= nyf - 4; j += 4) {
      // c1[j..j+3] = -(m*c2[j..j+3]) + c1[j..j+3], rounded as the tail
      // (see above): loadu reads cx[q+1][j..j+3] (c2) and cx[q][j..j+3]
      // (c1), fnmadd forms -(a*b) + c lane by lane, and storeu writes the
      // result back to cx[q][j..j+3] (the loads complete before the store)
      const v4d vc2 = simde_mm256_loadu_pd(c2 + j);
      // Read the current row before replacing its four values.
      const v4d vc1 = simde_mm256_loadu_pd(c1 + j);
      // Subtract m_q times the following row from this row.
      const v4d updated = cosmo_fnmadd4(vm, vc2, vc1);
      // Save the back-substituted curvature values.
      simde_mm256_storeu_pd(c1 + j, updated);
    }
    for (; j<nyf; j++) {
      c1[j] -= m * c2[j];
    }
  }
  // per-interval b and d, one row per coarse x interval (the pass-1
  // formulas, across the columns)
  for (int q=0; q<nxc-1; q++) {
    const double* restrict t0 = tmp[q];
    const double* restrict t1 = tmp[q+1];
    const double* restrict c0 = cx[q];
    const double* restrict c1 = cx[q+1];
    double* restrict bq = bx[q];
    double* restrict dq = dx3[q];
    int j = 0;
    // scalar: for (j = 0; j < nyf; j++) {
    //           bq[j] = (t1[j] - t0[j])/dxc - dxc*(c1[j] + 2.0*c0[j])/3.0;
    //           dq[j] = (c1[j] - c0[j])/(3.0*dxc);
    //         }
    // Lane l holds column j + l; lanes never mix.
    //
    // set1 copies one scalar into all four lanes: dxc, 2.0, 3.0 and the
    // tail's product 3.0*dxc (computed once, the same double)
    const v4d vdx = simde_mm256_set1_pd(dxc);
    // Put the coefficient 2 in every column lane.
    const v4d vtwo = simde_mm256_set1_pd(2.0);
    // Put the divisor 3 in every column lane.
    const v4d vthree = simde_mm256_set1_pd(3.0);
    // Share the combined divisor 3*dxc across the derivative lanes.
    const v4d v3dx = simde_mm256_set1_pd(3.0*dxc);
    // scalar: compute bq[j+l] and dq[j+l] from the endpoint values;
    // the last nyf modulo four columns follow in the scalar tail.
    for (; j <= nyf - 4; j += 4) {
      // loadu reads four consecutive columns into lanes 0..3, no 32-byte
      // alignment needed: a0 = tmp[q][j..j+3], a1 = tmp[q+1][j..j+3],
      // k0 = cx[q][j..j+3], k1 = cx[q+1][j..j+3]
      const v4d a0 = simde_mm256_loadu_pd(t0 + j);
      // Read the samples at the next x node for these columns.
      const v4d a1 = simde_mm256_loadu_pd(t1 + j);
      // Read the curvature at the left x node.
      const v4d k0 = simde_mm256_loadu_pd(c0 + j);
      // Read the curvature at the right x node.
      const v4d k1 = simde_mm256_loadu_pd(c1 + j);
      // bq[j..j+3] = (a1 - a0)/dxc - (dxc*(k1 + 2.0*k0))/3.0, the tail's
      // order (C reads dxc*(..)/3.0 as (dxc*(..))/3.0): sub and div form
      // (a1 - a0)/dxc; mul gives 2.0*k0 (exact, so k1 + 2.0*k0 is the
      // same double fused or not), add k1, mul by dxc and div by 3.0 form
      // the curvature term; the outer sub combines the two, and storeu
      // writes bx[q][j..j+3]
      const v4d value_difference = simde_mm256_sub_pd(a1, a0);
      // Divide each endpoint difference by the x spacing.
      const v4d slope = simde_mm256_div_pd(value_difference, vdx);
      // Form twice the left-end curvature for each column.
      const v4d double_k0 = simde_mm256_mul_pd(vtwo, k0);
      // Add the right-end curvature to that doubled value.
      const v4d curvature_sum = simde_mm256_add_pd(k1, double_k0);
      // Scale the curvature sum by the x spacing.
      const v4d scaled_curvature = simde_mm256_mul_pd(vdx, curvature_sum);
      // Divide by three to obtain the curvature correction.
      const v4d curvature = simde_mm256_div_pd(scaled_curvature, vthree);
      // Remove that correction from the endpoint slope.
      const v4d b_value = simde_mm256_sub_pd(slope, curvature);
      // Save the linear spline coefficient at four columns.
      simde_mm256_storeu_pd(bq + j, b_value);
      // dq[j..j+3] = (k1 - k0)/(3.0*dxc): sub, then div by v3dx; storeu
      // writes dx3[q][j..j+3]
      const v4d curvature_difference = simde_mm256_sub_pd(k1, k0);
      // Divide the curvature change by 3*dxc.
      const v4d d_value = simde_mm256_div_pd(curvature_difference, v3dx);
      // Save the cubic spline coefficient at four columns.
      simde_mm256_storeu_pd(dq + j, d_value);
    }
    for (; j<nyf; j++) {
      bq[j] = (t1[j] - t0[j])/dxc - dxc*(c1[j] + 2.0*c0[j])/3.0;
      dq[j] = (c1[j] - c0[j])/(3.0*dxc);
    }
  }
  // each fine row: one interval q and offset del, then a contiguous
  // Horner evaluation over the columns
  for (int i=0; i<nxf; i++) {
    const double r = (double) i * dxf / dxc;
    int q = (int) r;      // left node of the spline interval [q, q+1]
    if (q > nxc - 2) { // shared endpoint (up to 1 ulp overshoot)
      q = nxc - 2;
    }
    const double del = (r - q) * dxc; // offset inside the interval
    const double* restrict t0 = tmp[q];
    const double* restrict c0 = cx[q];
    const double* restrict bq = bx[q];
    const double* restrict dq = dx3[q];
    double* restrict out = zf[i];
    int j = 0;
    // scalar: for (j = 0; j < nyf; j++) {
    //           out[j] = t0[j] + del*(bq[j] + del*(c0[j] + del*dq[j]));
    //         }
    // Lane l holds column j + l; lanes never mix.
    //
    // Evaluate each cubic from the highest power down. The shared
    // helper fuses each stage where the hardware permits it.
    // set1: the offset del in all four lanes
    const v4d vdel = simde_mm256_set1_pd(del);
    // scalar: evaluate out[j+l] by the cubic Horner expression above;
    // the scalar tail evaluates any remaining columns.
    for (; j <= nyf - 4; j += 4) {
      // h = del*dq[j..j+3] + c0[j..j+3]: loadu reads dx3[q][j..j+3] and
      // cx[q][j..j+3], and fmadd computes a*b + c lane by lane
      const v4d vdq = simde_mm256_loadu_pd(dq + j);
      // Read the cubic's curvature term at these columns.
      const v4d vc0 = simde_mm256_loadu_pd(c0 + j);
      // Evaluate the innermost Horner stage, del*dq + c0.
      const v4d h = cosmo_fmadd4(vdel, vdq, vc0);
      // g = del*h + bq[j..j+3]: loadu reads bx[q][j..j+3], then fmadd
      const v4d vbq = simde_mm256_loadu_pd(bq + j);
      // Include the linear coefficient in the second Horner stage.
      const v4d g = cosmo_fmadd4(vdel, h, vbq);
      // out[j..j+3] = del*g + t0[j..j+3]: loadu reads tmp[q][j..j+3],
      // fmadd completes the Horner form, and storeu writes zf[i][j..j+3]
      const v4d vt0 = simde_mm256_loadu_pd(t0 + j);
      // Add the spline's left-end sample to the final Horner stage.
      const v4d result = cosmo_fmadd4(vdel, g, vt0);
      // Store the four interpolated fine-grid values.
      simde_mm256_storeu_pd(out + j, result);
    }
    for (; j<nyf; j++) {
      out[j] = t0[j] + del*(bq[j] + del*(c0[j] + del*dq[j])); // Horner form
    }
  }
  free(mq);
  free(cbuf);
  free(w);
}



// ---------------------------------------------------------------------------
// Count the lines of a text file.
//
// Counts newline characters, including those after empty lines, and
// adds one when a nonempty final line has no trailing newline.
// Terminates the program if the file cannot be opened.
// ---------------------------------------------------------------------------
int line_count(
    const char* filename  // path to the text file
  )
{  
  FILE* fp = fopen(filename, "r");
  if (NULL == fp)
  {
    log_fatal("File not open (%s)", filename);
    exit(1);
  }
  
  int ch = 0;
  int last = EOF;
  int nlines = 0;
  while ((ch = fgetc(fp)) != EOF) {
    if ('\n' == ch) {
      nlines++;
    }
    last = ch;
  }
  fclose(fp);
  if (EOF != last && '\n' != last) {
    nlines++;
  }
  return nlines;
}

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
// terms from the bilinear formula. The y extrapolations use only the
// last row when x = bx, where row i+1 does not exist.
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
  )
{
  if (NULL == f || nx <= 0 || ny <= 0 ||
      !isfinite(dx) || !isfinite(dy) ||
      !(dx > 0.0) || !(dy > 0.0)) {
    log_fatal("interpol2d: expected data and positive grid spacings");
    exit(EXIT_FAILURE);
  }
  double t;
  double dt;
  double s;
  double ds;
  int i;
  int j;
  
  if (!isfinite(x) || !isfinite(y)) {
    log_fatal("interpol2d: nonfinite query");
    exit(EXIT_FAILURE);
  }
  if (x < ax) {
    return 0.;
  }
  if (x > bx) {
    return 0.;
  }

  t = (x - ax) / dx;
  if (!isfinite(t)) {
    log_fatal("interpol2d: invalid x grid coordinate");
    exit(EXIT_FAILURE);
  }
  i = t >= nx - 1 ? nx - 1 : (int)floor(t);
  // At the last node the right neighbor does not exist. Even a tiny
  // positive weight for that missing neighbor would attenuate the edge.
  dt = nx - 1 == i ? 0.0 : t - i;

  if (y < ay) 
  {
    if (i + 1 == nx) {
      return f[i][0] + (y - ay);
    }
    return ((1. - dt) * f[i][0] + dt * f[i + 1][0]) + (y - ay);
  } 
  else if (y > by) 
  {
    if (i + 1 == nx) {
      return f[i][ny - 1] + (y - by);
    }
    return ((1. - dt) * f[i][ny - 1] + dt * f[i + 1][ny - 1]) + (y - by);
  }
  s = (y - ay) / dy;
  if (!isfinite(s)) {
    log_fatal("interpol2d: invalid y grid coordinate");
    exit(EXIT_FAILURE);
  }
  j = s >= ny - 1 ? ny - 1 : (int)floor(s);
  ds = ny - 1 == j ? 0.0 : s - j;

  if ((i + 1 == nx) && (j + 1 == ny)) 
  {
    return (1. - dt) * (1. - ds) * f[i][j];
  }
  if (i + 1 == nx) 
  {
    return (1. - dt) * (1. - ds) * f[i][j] + (1. - dt) * ds * f[i][j + 1];
  }
  if (j + 1 == ny) 
  {
    return (1. - dt) * (1. - ds) * f[i][j] + dt * (1. - ds) * f[i + 1][j];
  }
  
  return (1. - dt) * (1. - ds) * f[i][j] + (1. - dt) * ds * f[i][j + 1] +
         dt * (1. - ds) * f[i + 1][j] + dt * ds * f[i + 1][j + 1];
}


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
//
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
void zero2d(
    double** a,   // array to clear
    const int nx, // first-axis extent
    const int ny  // second-axis extent
  )
{
  for (int i = 0; i < nx; i++) {
    memset(a[i], 0, ny * sizeof(double));
  }
}

void zero3d(
    double*** a,  // array to clear
    const int nx, // first-axis extent
    const int ny, // second-axis extent
    const int nz  // third-axis extent
  )
{
  for (int i = 0; i < nx; i++) {
    for (int j = 0; j < ny; j++) {
      memset(a[i][j], 0, nz * sizeof(double));
    }
  }
}

void zero4d(
    double**** a, // array to clear
    const int nx, // first-axis extent
    const int ny, // second-axis extent
    const int nz, // third-axis extent
    const int nw  // fourth-axis extent
  )
{
  for (int i = 0; i < nx; i++) {
    for (int j = 0; j < ny; j++) {
      for (int k = 0; k < nz; k++) {
        memset(a[i][j][k], 0, nw * sizeof(double));
      }
    }
  }
}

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
static inline void hankel_kernel_ft_order(
    double x,          // Fourier-space frequency
    fftw_complex* res, // output complex kernel
    double q,          // FFTLog bias exponent
    double mu          // Bessel order
  )
{
  fftw_complex a1, a2, g1, g2;
  a1[0] = 0.5 * (1.0 + mu + q);
  a2[0] = 0.5 * (1.0 + mu - q);
  a1[1] = 0.5 * x;
  a2[1] = -a1[1];
  // |Gamma(a + ix/2)|^2 falls roughly as exp(-pi*|x|/2). At
  // |x| = 500 even the unit-modulus ratio for q = 0 used to give
  // 0/0. Switch before the reciprocal overflows, preserving the
  // original arithmetic at ordinary FFTLog frequencies.
  if (fabs(x) > 400.0) {
    gsl_sf_result ln1, ln2, phase1, phase2;
    const int first = gsl_sf_lngamma_complex_e(a1[0], a1[1], &ln1, &phase1);
    const int second = gsl_sf_lngamma_complex_e(a2[0], a2[1], &ln2, &phase2);
    if (GSL_SUCCESS != first || GSL_SUCCESS != second) {
      log_fatal("hankel_kernel_ft_order: invalid complex Gamma ratio");
      exit(EXIT_FAILURE);
    }
    const double magnitude = exp((ln1.val - ln2.val) + q*M_LN2);
    const double phase = x*M_LN2 + (phase1.val - phase2.val);
    (*res)[0] = magnitude*cos(phase);
    (*res)[1] = magnitude*sin(phase);
    return;
  }
  cdgamma(a1, &g1);
  cdgamma(a2, &g2);

  const double xln2 = x * M_LN2;
  const double si = sin(xln2);
  const double co = cos(xln2);
  const double d1 = g1[0] * g2[0] + g1[1] * g2[1];
  const double d2 = g1[1] * g2[0] - g1[0] * g2[1];
  const double mod = g2[0] * g2[0] + g2[1] * g2[1];
  const double pref = exp(M_LN2 * q) / mod;
  (*res)[0] = pref * (co * d1 - si * d2);
  (*res)[1] = pref * (si * d1 + co * d2);
}

void hankel_kernel_FT(
    double x,          // Fourier-space frequency
    fftw_complex* res, // output complex kernel
    double* arg,       // kernel arguments
    int argc           // number of kernel arguments
  )
{
  const int mu = (int)(arg[1] + 0.1);
  hankel_kernel_ft_order(x, res, arg[0], mu);
}

// ---------------------------------------------------------------------------
// Evaluate the complex Gamma(z) with a Lanczos-type rational approximation.
//
// For Re(z) >= 0 the approximation is applied directly. For Re(z) < 0
// the reflection formula
//   Gamma(z) = pi / (sin(pi*z) * Gamma(1-z))
// is used to map into the right half-plane first.
//
// The approximation coefficients are tuned for double precision and
// the method is based on the Lanczos decomposition with g ~ 7. The
// rational approximation and its constants are those of Takuya Ooura's
// complex gamma routine, also named cdgamma.
// ---------------------------------------------------------------------------
void cdgamma(
    fftw_complex x,     // input: complex argument z = (Re, Im)
    fftw_complex* res   // output: Gamma(z) = (Re, Im)
  )
{
  double xr, xi, wr, wi, ur, ui, vr, vi, yr, yi, t;

  xr = (double) x[0];
  xi = (double) x[1];

  // 1. Reflection: for Re(z) < 0 evaluate the approximation at
  //    w = 1 - z, which has Re(w) > 1; otherwise w = z
  if (xr < 0) 
  {
    wr = 1 - xr;
    wi = -xi;
  } else 
  {
    wr = xr;
    wi = xi;
  }

  // 2. Rational part. The complex products u of shifted copies of w and
  //    the weighted partial sums y build, with t = |u|^2,
  //      v = y conj(u) + t c_0 = t (c_0 + y/u),
  //    so v/t is a rational function of w, formed without a complex
  //    division (c_0 = 0.0327673720261526849)
  ur = wr + 6.00009857740312429;
  vr = ur * (wr + 4.99999857982434025) - wi * wi;
  vi = wi * (wr + 4.99999857982434025) + ur * wi;
  yr = ur * 13.2280130755055088 + vr * 66.2756400966213521 +
       0.293729529320536228;
  yi = wi * 13.2280130755055088 + vi * 66.2756400966213521;
  ur = vr * (wr + 4.00000003016801681) - vi * wi;
  ui = vi * (wr + 4.00000003016801681) + vr * wi;
  vr = ur * (wr + 2.99999999944915534) - ui * wi;
  vi = ui * (wr + 2.99999999944915534) + ur * wi;
  yr += ur * 91.1395751189899762 + vr * 47.3821439163096063;
  yi += ui * 91.1395751189899762 + vi * 47.3821439163096063;
  ur = vr * (wr + 2.00000000000603851) - vi * wi;
  ui = vi * (wr + 2.00000000000603851) + vr * wi;
  vr = ur * (wr + 0.999999999999975753) - ui * wi;
  vi = ui * (wr + 0.999999999999975753) + ur * wi;
  yr += ur * 10.5400280458730808 + vr;
  yi += ui * 10.5400280458730808 + vi;
  ur = vr * wr - vi * wi;
  ui = vi * wr + vr * wi;
  t = ur * ur + ui * ui;
  vr = yr * ur + yi * ui + t * 0.0327673720261526849;
  vi = yi * ur - yr * ui;

  // 3. Stirling-type factor exp((w - 1/2)(ln(w + g) - 1) - C) / t, with
  //    g = 7.31790632447016203 and C = 3.48064577727581257. ur + i ui
  //    first holds ln(w + g) - 1; yr and yi then hold the modulus and the
  //    phase of the factor, and its product with v completes Gamma(w)
  yr = wr + 7.31790632447016203;
  ur = log(yr * yr + wi * wi) * 0.5 - 1;
  ui = atan2(wi, yr);
  yr = exp(ur * (wr - 0.5) - ui * wi - 3.48064577727581257) / t;
  yi = ui * (wr - 0.5) + ur * wi;
  ur = yr * cos(yi);
  ui = yr * sin(yi);
  yr = ur * vr - ui * vi;
  yi = ui * vr + ur * vi;

  // 4. Euler reflection for Re(z) < 0:
  //      Gamma(z) = pi / (sin(pi z) Gamma(1 - z))
  //               = 2 pi / (2 sin(pi z) Gamma(1 - z)).
  //    With z = a + ib, wi = exp(pi b) and vi = 1/wi, the pair (ur, ui)
  //    is 2 conj(sin(pi z)) = 2 [sin(pi a) cosh(pi b) - i cos(pi a)
  //    sinh(pi b)]; then v = 2 conj(sin(pi z) Gamma(1 - z)), and
  //    2 pi v / |v|^2 is the result
  if (xr < 0) {
    wr = xr * M_PI;
    wi = exp(xi * M_PI);
    vi = 1 / wi;
    ur = (vi + wi) * sin(wr);
    ui = (vi - wi) * cos(wr);
    vr = ur * yr + ui * yi;
    vi = ui * yr - ur * yi;
    ur = 2.0 * M_PI / (vr * vr + vi * vi);
    yr = ur * vr;
    yi = ur * vi;
  }

  (*res)[0] = yr;
  (*res)[1] = yi;
}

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
    double x,          // Fourier-space frequency
    fftw_complex* res, // output complex kernel
    double* arg,       // kernel arguments
    int argc           // number of kernel arguments
  )
{
  hankel_kernel_ft_order(x, res, arg[0], arg[1]);
}

// ---------------------------------------------------------------------------
// FFT-friendly transform lengths.
//
// An FFT computes a length-N Fourier sum in far fewer than N*N steps
// by factoring N: the Cooley-Tukey algorithm splits one length-N
// transform into many short transforms whose lengths are the prime
// factors of N. Each such factor is called a radix. FFTW ships
// hand-tuned kernels for small radices, so a length built only from
// small primes runs at full N*log(N) speed, while a large prime
// factor pushes FFTW onto slower generic machinery.
//
// The caller uses the returned value as the padded transform length.
// The cells beyond the physical grid hold zeros, so a longer length
// changes only the amount of zero padding, never the physical samples.
//
// The padded length still fixes the grid that every later digit of a
// transform depends on, so each caller keeps the radix set its
// reference results were computed with.
//
// The one-dimensional FFTLog convolutions of the Limber and cluster
// pipelines admit 7 to the radix set and take their even lengths from
// next_even_fft_size_radix7, which rounds the request up to an even
// start and scans even candidates only (its body comment shows this
// matches scanning every integer and retrying past odd results).
//
// The two-dimensional FFTLog of the three-point transform stays with 2,
// 3 and 5 and asks for an even length here, because its frequency
// bookkeeping gives the Nyquist frequency - the highest frequency a
// length-N grid resolves, at index N/2 - a single row of its own,
// which only an even N provides.
// ---------------------------------------------------------------------------

// One upward scan serves the three public entry points (next_fft_size,
// next_even_fft_size, next_even_fft_size_radix7). Starting from
// start, the scan steps by step and accepts the first candidate whose
// division by every admitted radix leaves one. bound caps the scan
// for a caller whose lengths must fit a narrower integer type than
// long; the scan returns 0 when no admissible length lies below
// bound, and the caller decides how to fail.
static long next_fft_size_scan(
    const long start, // smallest FFT length to test
    const long step,  // increment between candidates
    const long bound, // exclusive upper length bound
    const int radix7  // allow factors of seven
  )
{
  for (long candidate = start; candidate < bound; candidate += step) {
    long remainder = candidate;
    while (0 == remainder % 2) {
      remainder /= 2;
    }
    while (0 == remainder % 3) {
      remainder /= 3;
    }
    while (0 == remainder % 5) {
      remainder /= 5;
    }
    if (radix7) {
      while (0 == remainder % 7) {
        remainder /= 7;
      }
    }
    if (1 == remainder) {
      return candidate;
    }
  }
  return 0;
}

// A request below 1 is rejected: the scan's candidate would reach 0,
// which the repeated division by 2 maps back to 0, so the radix test
// would spin forever on a zero or negative request. Exhaustion - no
// admissible length between the request and the end of the long range
// - aborts as well, instead of handing the caller an unusable 0.
long next_fft_size(const long n)
{
  if (n < 1) {
    log_fatal("next_fft_size: invalid minimum FFT length %ld", n);
    exit(1);
  }
  const long found = next_fft_size_scan(n, 1, LONG_MAX, 1);
  if (0 == found) {
    log_fatal("next_fft_size: no representable FFT length at or above %ld",
              n);
    exit(1);
  }
  return found;
}

int next_even_fft_size(const int minimum)
{
  if (!(minimum >= 2 && minimum < INT_MAX-2)) {
    log_fatal("next_even_fft_size: invalid minimum FFT length");
    exit(1);
  }

  // Round the request up to an even start and test even candidates
  // only, since an odd candidate can never satisfy the evenness rule.
  const long found = next_fft_size_scan(minimum + (minimum%2), 2,
                                        (long) INT_MAX - 2, 0);
  if (0 == found) {
    log_fatal("next_even_fft_size: no representable FFT length");
    exit(1);
  }
  return (int) found;
}

long next_even_fft_size_radix7(const long minimum)
{
  if (!(minimum >= 2 && minimum < LONG_MAX - 2)) {
    log_fatal("next_even_fft_size_radix7: invalid minimum FFT length %ld",
              minimum);
    exit(1);
  }

  // Round the request up to an even start and test even candidates
  // only, since an odd candidate can never satisfy the evenness rule.
  // The even-stepping scan returns the same length as scanning every
  // integer and retrying past each odd result: both give the smallest
  // even length with admitted factors at or above the request.
  //
  // The bound sits one below LONG_MAX so the final += 2 cannot step past
  // LONG_MAX and overflow: from an even start the last candidate
  // under the bound is LONG_MAX - 3, and the next step lands exactly
  // on the bound, ending the loop. The one even value this excludes,
  // LONG_MAX - 1 = 2 * (2^62 - 1), has huge prime factors and could
  // never be returned anyway.
  const long found = next_fft_size_scan(minimum + (minimum%2), 2,
                                        LONG_MAX - 1, 1);
  if (0 == found) {
    log_fatal("next_even_fft_size_radix7: no representable FFT length "
              "at or above %ld", minimum);
    exit(1);
  }
  return found;
}


// ---------------------------------------------------------------------------
// exp(value) - 1 at full double precision for a complex exponent.
//
// The C standard library has expm1 for real arguments but no complex
// counterpart. One is needed wherever a quantity of the form
// exp(value) - 1 appears with a small exponent: exp is then close to
// one and the subtraction cancels the leading digits.
//
// At the threshold magnitude 1.0e-4 a direct cexp(value) - 1.0 keeps
// about twelve of the sixteen double-precision digits, and the loss
// grows as the exponent shrinks further. Below the threshold the
// truncated Taylor series builds the difference without any
// subtraction; its first dropped term, value^9/9!, is smaller than
// 1.0e-37 relative to the sum, so the series result is exact to machine
// precision there. Above the threshold the direct form is accurate
// enough.
// ---------------------------------------------------------------------------
double complex expm1_complex(const double complex value)
{
  if (cabs(value) < 1.0e-4) {
    double complex term = value;
    double complex sum = value;
    for (int order=2; order<=8; order++) {
      term *= value/order;
      sum += term;
    }
    return sum;
  }

  return cexp(value)-1.0;
}
