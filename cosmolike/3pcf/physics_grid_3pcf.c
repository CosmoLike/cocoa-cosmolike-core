#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "simde/x86/sse2.h"
#include "physics_grid_3pcf.h"
#include "cosmolike/basics.h"
#include "log.c/src/log.h"
#ifdef _OPENMP
#include <omp.h>
#else
// Serial build without OpenMP: one thread, never in a parallel region.
static int omp_in_parallel(void) { return 0; }
static int omp_get_max_threads(void) { return 1; }
static int omp_get_thread_num(void) { return 0; }
#endif

// ===========================================================================
// Prepared projected-bispectrum and Legendre tables
// ===========================================================================
// Direct line-of-sight evaluation is useful as a reference, but it
// repeats the same physical calculation at every point of the
// transform grid. fastnc, the Python three-point code this file ports,
// removes that cost in two stages:
//
// 1. Sample the projected bispectrum on a small triangle table and
//    interpolate that table.
// 2. Integrate the table's angular dependence into the Legendre
//    multipoles b_L(ELL,PSI) and interpolate those.
//
// This file implements both stages in C. Sources:
//
// - the MIT-licensed fastnc tatt sources (revision 7b2336ce...,
//   bispectrum.py and multipole.py);
// - the fastnc method paper, Sugiyama, Gomes and Jarvis
//   (arXiv:2407.01798);
// - the TATT three-point analysis, Gomes et al. (arXiv:2601.09133),
//   which defines the intrinsic-alignment (IA) model of these tables.
//
// Model names used below:
//
//   NLA  = nonlinear-alignment model of intrinsic alignment
//   TATT = tidal-alignment-tidal-torque model, which extends NLA
//   GGG  = pure-gravity three-shear correlation, with no IA at all
//
// Baseline table (RUV chart). The baseline stores log B on sorted
// triangles in the coordinates
//
//   r = middle side
//   u = smallest/middle
//   v = (largest - middle)/smallest.
//
// The baseline's radial weight is a product of three NLA kernels, so
// the baseline is invariant under side exchange and sorting the sides
// loses nothing.
//
// With signed_baseline = 1 the storage splits in two: a positive
// gravity-only GGG table carries the logarithmic dynamic range, and a
// separate NLA/GGG ratio carries the negative values and zero
// crossings. The split changes only the numerical representation,
// never the product of physical NLA kernels.
//
// Residual table (PUV chart). The signed TATT residual keeps its
// source-bin association, so its table uses ordered sides:
//
//   p = ell1 + ell2 + ell3 (the perimeter)
//   u = ell1/p
//   v = ell2/p.
//
// With residual_scaling = 1, preparation divides the signed value by a
// positive gravity-only equilateral B at the same perimeter before
// interpolating. This limits the radial variation each table must
// track; it changes neither the PUV shape grid nor its continuation.
//
// Rectangular continuation. The PUV table is a rectangle in (u, v), but
// only the part with u + v >= 1/2 (every side at most half the
// perimeter) holds closed triangles. Interpolation cells that straddle
// the triangle edge still read the corners outside it.
//
// puv_extension = 1 fills those corners as fastnc does: the IA vertex
// cosines are clipped to [-1, 1], and a zero closing side returns zero.
// Physical queries stay inside the triangle.
//
// Multipole stage. It samples polar coordinates of the two Fourier legs:
//
//   ELL = sqrt(ell1^2 + ell2^2), the two-leg magnitude
//   PSI = atan2(ell2, ell1), the opening angle, in [0, pi/2]
//
// PSI encodes the ratio of the two legs but is itself an angle. b_L are
// the Legendre coefficients of the projected E-mode bispectrum in mu,
// the cosine of the angle between the two legs. The mu axis stops at
// the cap mu <= 1 - epmu, which keeps the closing third side away from
// its degenerate (zero-length) limit.
//
// fastnc folds PSI to <= pi/4, which assumes symmetry under exchanging
// the legs. The TATT residual of unequal source bins has no such
// symmetry, so this file stores two independent charts over the same
// physical small-angle range:
//
//   chart 0: PSI = small_angle
//   chart 1: PSI = pi/2 - small_angle
//
// Both charts keep the ordered legs; no transpose or implicit bin swap
// creates the second residual chart.
//
// Angular coordinate. Production grids with psi_scale > 0 sample PSI
// uniformly in the mixed coordinate
//
//   x = log(PSI) + PSI/psi_scale.
//
// At small PSI the logarithm dominates and gives logarithmic
// resolution; at large PSI the linear term gives nearly uniform angular
// resolution. psi_scale = 0 samples uniformly in log(PSI).
//
// Reading modes:
//
// - reference_mode = 1 keeps fastnc's irregular sampling.
// - Production uses the uniform PSI chart and a uniform bounded-tanh
//   coordinate for the PUV shape, upsamples the tables with natural
//   cubic splines, and reads them back by linear interpolation with
//   the cell found from the uniform spacing (no search).
//
// These tables own their arrays and borrow their immutable model only
// during construction. Changing any cosmology, IA parameter, source
// distribution, source triplet, grid or interpolation choice creates a
// new table. There is no pointer-identity cache and no mutable global.
//
// The last section holds the uniform log tables that physics_3pcf.c
// reads for the baryonic-feedback responses and for the supplied matter
// bispectrum.

// Platform SIMD note
// SIMDe defines SIMDE_X86_AVX2_NATIVE when compiling for x86 with AVX2.
// One 256-bit register then holds four doubles. Apple Silicon (NEON) and
// SSE2 use two doubles per 128-bit register. Where the loops differ,
// the narrower path avoids splitting a wide vector across two registers.
// The equations, quadrature nodes and order of each sum stay the same.
// Individual floating-point operations can round differently.

// Vector arithmetic. SIMD (single instruction, multiple data) applies
// one operation to several numbers at once; each number occupies a
// vector position called a lane. v2d holds two doubles in one
// 128-bit register, and the simde_mm_* calls are the portable SIMDe
// versions of the x86 SSE2 instructions.
//
// In C, volatile marks accesses to an object as observable side
// effects that the compiler must preserve. A hardware register, whose
// value may change independently of the program, is a common example.
// Here each volatile double is a private local temporary used to
// control floating-point rounding. Volatile alone supplies no thread
// synchronization.
//
// Equal bits in vector and scalar paths. A compiler may contract
// sum += a*b into one fused multiply-add (FMA), which rounds once.
// The separate SIMD multiply and add here round twice: first the
// product, then the sum. Storing a*b in a volatile double and reading
// it back for the addition forces the product to round separately,
// preventing contraction across that store and read. This lets the
// scalar remainder round in the same way as the vector lanes.

struct physics_grid_3pcf {
  physics_grid_settings_3pcf settings; // complete construction-time copy
  int nwindow; // pixel-window samples; zero disables smoothing
  double* window; // owned [nwindow], because a grid can outlive its model
  int nr; // nodes on the RUV middle-side axis log_r
  int nu; // nodes on the RUV ratio axis log_u
  int nv; // nodes on the RUV difference axis v
  int np; // nodes on the PUV perimeter axis log_p
  int nell; // nodes on the b_L magnitude axis log_ell
  int npu; // nodes on each PUV shape axis
  int npsi; // nodes on the b_L angular axis
  int nmu; // quadrature nodes on the mu axis
  int has_residual; // false for exact pure-NLA parameter choices
  double shape_min; // smallest side/perimeter ratio of the PUV chart
  double* log_r; // [nr], log middle side of sorted RUV triangles
  double* log_u; // [nu], log of the smallest/middle side ratio
  double* v; // [nv], (largest-middle)/smallest in [0,1]
  double* log_p; // [np], log perimeter of PUV triangles
  double* pu; // [npu], physical side/perimeter shape nodes
  double* shape_coordinate; // [npu], interpolation chart of the pu nodes
  double* log_ell; // [nell], log two-leg magnitude ELL
  double* log_psi; // [npsi], physical log angles, kept for diagnostics
  double* psi_coordinate; // [npsi], interpolation chart, uniform in production
  double* mu; // [nmu], two-leg angle cosines from -1 up to 1-epmu
  double* log_baseline; // [nr,nu,nv], log NLA, or log GGG if signed_baseline
  double* baseline_ratio; // optional [nr,nu,nv], signed NLA/GGG
  double* residual; // [np,npu,npu], signed value or scaled signed ratio
  double* log_residual_scale; // optional [np], log GGG(p/3,p/3,p/3)
  // b_L[plane,L,scale,angle]. Both ordered-leg charts use the same
  // baseline (plane 0). Only a grid with residual IA needs planes 1
  // and 2, for PSI = small_angle and its mirror. The closing-side
  // window W3 enters the mu integral. W1*W2 enter after interpolation.
  double* multipoles;
};

// This owner retains geometry only: no sampled bispectrum or b_L value.
// Construction fixes its allocation dimensions. The copied axes
// and reader convention form the complete matching key for a later grid;
// comparing endpoints alone would miss a changed irregular reference axis.
// No pointer to the constructing grid, model or caller ell array survives.
struct physics_grid_query_3pcf {
  int nell; // requested Fourier values per leg, fixed for this query
  double* ell; // owned query axis; each grid supplies its own windows
  int grid_nell; // interpolation log_ELL axis size
  int grid_npsi; // angular interpolation axis size
  int lmax; // sets the physical table's L stride and output row count
  int reference_mode; // determines coordinate tolerance and cell reader
  double* log_ell; // owned complete interpolation-axis key
  double psi_scale; // selects the angular coordinate, even at equal counts
  double* log_psi; // owned complete physical-axis key
  double* psi_coordinate; // owned complete interpolation-axis key
  int* charts; // [nell,nell], which ordered-leg chart each pair reads
  size_t* cells; // [nell,nell], lower-left interpolation offsets
  double* fractions; // [nell,nell,4], ordered bilinear corner weights
};



// ============================================================================
// [SECTION] AXIS AND ALLOCATION HELPERS
// ============================================================================

// Allocate all worker storage before entering a parallel region. Each
// slice includes one cache-line gap, so adjacent workers cannot write
// the same line even when calloc's starting address is not 64-byte aligned.
static double* worker_storage(
  const size_t count, // doubles each worker needs
  size_t* stride // out: padded per-worker slice length
)
{
  if (!(count <= SIZE_MAX - 15)) {
    log_fatal("physics_grid_3pcf: worker stride overflows");
    exit(1);
  }

  *stride = ((count + 7)/8 + 1)*8;
  const size_t workers = (size_t)omp_get_max_threads();
  if (!(workers > 0
        && *stride <= (size_t)INT_MAX/workers)) {
    log_fatal("physics_grid_3pcf: worker storage size overflows");
    exit(1);
  }

  return calloc1d((int)(workers*(*stride)));
}


// Multiply three positive dimensions into a size_t element count,
// aborting on overflow before any allocation can use the product.
static size_t grid_product(
  const int first, // first dimension, positive
  const int second, // second dimension, positive
  const int third // third dimension, positive
)
{
  if (!(first > 0
        && second > 0
        && third > 0)) {
    log_fatal("physics_grid_3pcf: grid dimensions must be positive");
    exit(1);
  }
  if (!((size_t)first <= SIZE_MAX/(size_t)second
        && (size_t)third <= SIZE_MAX/((size_t)first*second))) {
    log_fatal("physics_grid_3pcf: grid dimension product overflows");
    exit(1);
  }

  return (size_t)first*second*third;
}


// ---------------------------------------------------------------------------
// Fill the settings with the fastnc reference resolution, so a default
// grid reproduces the pinned source's sampling. The groups below
// control, in order:
//
//   ell_min..epmu - the per-leg multipole range and the cap
//     mu <= 1 - epmu on the cosine between the two Fourier legs;
//   shape_stretch, psi_scale - the production coordinate charts for the
//     PUV shape axes and the opening angle PSI;
//   nr, nu, nv - the sorted-triangle RUV baseline table;
//   np, npu_log, npu_linear - the PUV residual table;
//   nell, npsi_log, npsi_linear - the b_L(ELL,PSI) multipole table;
//   nmu_log, nmu_linear - the mu quadrature feeding each b_L;
//   lmax - the largest Legendre degree kept;
//   reference_mode..residual_scaling - chart, upsampling and storage
//     switches, at the production choices.
//
// Parameters:
//   settings - the structure to fill completely
//
// Returns:
//   Nothing; every member receives a value.
// ---------------------------------------------------------------------------
void physics_grid_defaults_3pcf(
  physics_grid_settings_3pcf* settings // the structure to fill completely
)
{
  if (!(NULL != settings)) {
    log_fatal("physics_grid_3pcf: missing grid settings");
    exit(1);
  }

  settings->ell_min = 0.1;
  settings->ell_max = 1.0e5;
  settings->epmu = 1.0e-7;
  settings->shape_stretch = 3.0;
  settings->psi_scale = 0.0;
  settings->nr = 35;
  settings->nu = 35;
  settings->nv = 25;
  settings->np = 35;
  settings->npu_log = 8;
  settings->npu_linear = 22;
  settings->nell = 100;
  settings->npsi_log = 50;
  settings->npsi_linear = 80;
  settings->nmu_log = 30;
  settings->nmu_linear = 50;
  settings->lmax = 20;
  settings->reference_mode = 0;
  settings->table_boost = 2;
  settings->multipole_boost = 2;
  settings->npsi = 80;
  settings->prepare_multipoles = 1;
  settings->nshape = 80;
  settings->signed_baseline = 0;
  settings->residual_scaling = 0;
}


// Count the nodes of a dense axis that places boost subintervals inside
// each coarse interval, checking that the arithmetic fits in an int.
static int dense_grid_count(
  const int count, // coarse node count, at least 2
  const int boost // dense subintervals per coarse interval, >= 1
)
{
  if (!(count >= 2
        && boost >= 1
        && count - 1 <= (INT_MAX - 1)/boost)) {
    log_fatal("physics_grid_3pcf: dense grid count overflows");
    exit(1);
  }

  return (count - 1)*boost + 1;
}


// ---------------------------------------------------------------------------
// Upsample one uniform row through a natural cubic spline. The coarse
// nodes y_0..y_{count-1} sit one unit apart when distance is measured
// in coarse cells, so interval index i and offset t in [0,1] address
// the point i + t. On each interval the spline is the cubic
//
//   S(t) = y_i + t*(b + t*(c + t*d)),
//
// and the code names its coefficients linear (b), quadratic (c) and
// cubic (d). Writing M_i for the spline's second derivative at node i,
// continuity of value, slope and curvature at the interior nodes gives
// the tridiagonal system, in units of one coarse cell,
//
//   M_{i-1} + 4 M_i + M_{i+1} = 6*(y_{i+1} - 2 y_i + y_{i-1}),
//
// whose right-hand side is six times the second difference of the data.
// The natural boundary condition sets the curvature to zero at both
// ends, M_0 = M_{count-1} = 0.
//
// The Thomas algorithm solves this system. It is Gaussian elimination
// for a tridiagonal matrix (nonzero entries only on the diagonal and
// its two neighbors), done in two sweeps of O(count) operations:
//
// - Forward elimination subtracts from each row its share of the row
//   above, leaving the modified pivots
//   diagonal[i] = 4 - 1/diagonal[i-1] and a modified right-hand side.
// - Back substitution walks from the last interior node to the first,
//   turning that right-hand side into M_i.
//
// The caller prepares the pivots once per axis.
//
// The standard uniform-spacing identities then give the coefficients on
// interval i:
//
//   b = y_{i+1} - y_i - (M_{i+1} + 2 M_i)/6,
//   c = M_i/2,
//   d = (M_{i+1} - M_i)/6.
//
// Only preparation evaluates this cubic. Readers afterwards use
// arithmetic-index linear interpolation on the dense output, as in
// cosmo2D.c's Limber table preparation.
//
// Parameters:
//   coarse - [count], the row's coarse samples y_i
//   count - coarse node count, at least two
//   boost - dense subintervals per coarse interval
//   dense - [(count-1)*boost + 1], receives the upsampled row
//   second - [count], scratch holding the second derivatives M_i
//   diagonal - [count], prepared Thomas pivots for this count
//   offsets - [boost+1], prepared subcell coordinates t = step/boost
//
// Returns:
//   Nothing; dense holds the natural-cubic value at every dense node.
// ---------------------------------------------------------------------------
static void upsample_uniform_row(
  const double* coarse, // [count], coarse samples of one row
  const int count, // coarse node count, at least two
  const int boost, // dense subintervals per coarse interval
  double* dense, // [(count-1)*boost + 1], upsampled output
  double* second, // [count], second-derivative scratch
  const double* diagonal, // [count], prepared Thomas pivots
  const double* offsets // [boost+1], subcell coordinates t
)
{
  second[0] = 0.0;
  second[count - 1] = 0.0;

  // Forward elimination: second temporarily holds the modified
  // right-hand side, built from the second differences of the data.
  for (int index=1; index<count - 1; index++) {
    const double rhs = 6.0*(coarse[index + 1] - 2.0*coarse[index]
      + coarse[index - 1]);
    second[index] = rhs - (1 == index ? 0.0
      : second[index - 1]/diagonal[index - 1]);
  }

  // Back substitution: from the last interior node down, each division
  // by the prepared pivot turns the stored value into the curvature M_i.
  for (int index=count - 2; index>=1; index--) {
    second[index] = (second[index] - second[index + 1])/diagonal[index];
  }

  // Neighboring dense samples share one cubic's coefficients. Evaluate
  // that polynomial with the same operations, using prepared offsets.
  // Only the final interval writes its right endpoint, so the loop
  // writes every dense cell exactly once, including on a coarse grid
  // with only two nodes.
  for (int index=0; index<count - 1; index++) {
    const double linear = coarse[index + 1] - coarse[index]
      - (second[index + 1] + 2.0*second[index])/6.0;
    const double quadratic = 0.5*second[index];
    const double cubic = (second[index + 1] - second[index])/6.0;
    const int steps = index == count - 2 ? boost + 1 : boost;
    for (int step=0; step<steps; step++) {
      const double offset = offsets[step];
      dense[index*boost + step] = coarse[index]
        + offset*(linear + offset*(quadratic + offset*cubic));
    }
  }
}


// Tensor-product upsampling applies the same one-dimensional solve to
// every line of a rectangular array, one axis after another. Each worker
// owns its line and scratch. A boost of one leaves that axis unchanged,
// so the routine never interpolates across component or L labels when
// it prepares the b_L arrays.
static double* upsample_uniform_grid(
  double* input, // owned [d0,d1,d2] table; freed and replaced
  int* dimensions, // [3] counts per axis; updated to dense counts
  const int* boosts // [3] subintervals per coarse interval per axis
)
{
  for (int axis=0; axis<3; axis++) {
    const int boost = boosts[axis];
    if (1 == boost) {
      continue;
    }
    const int old_count = dimensions[axis];
    const int new_count = dense_grid_count(old_count, boost);

    size_t before = 1;
    size_t after = 1;
    for (int index=0; index<axis; index++) {
      before *= (size_t)dimensions[index];
    }
    for (int index=axis + 1; index<3; index++) {
      after *= (size_t)dimensions[index];
    }

    if (!(before <= SIZE_MAX/after
          && (size_t)new_count <= (size_t)INT_MAX/(before*after))) {
      log_fatal("physics_grid_3pcf: upsampled tensor size overflows");
      exit(1);
    }

    // The line scatter writes every element once before any read.
    // AVX2 skips zero-fill. Other builds keep the zeroed allocation.
#if defined(SIMDE_X86_AVX2_NATIVE)
    double* output = malloc1d((int)(before*after*new_count));
#else
    double* output = calloc1d((int)(before*after*new_count));
#endif

    // The natural-cubic matrix and subcell coordinates depend only on
    // this axis's count and boost. Share their exact original values
    // across all lines, before launching workers; no physical data
    // enter. diagonal[0] = 1.0 is a placeholder that keeps the array
    // fully initialized and is never read: the solve starts at the
    // first interior node, whose pivot is the constant 4.
    double* diagonal = calloc1d(old_count);
    diagonal[0] = 1.0;
    for (int index=1; index<old_count - 1; index++) {
      diagonal[index] = 4.0 - (1 == index ? 0.0 : 1.0/diagonal[index - 1]);
    }

    double* offsets = calloc1d(boost + 1);
    for (int step=0; step<=boost; step++) {
      offsets[step] = (double)step/boost;

    }
    size_t worker_stride;
    double* scratch = worker_storage((size_t)2*old_count + new_count,
      &worker_stride);

    #pragma omp parallel if(!omp_in_parallel())
    {
      double* coarse = scratch + (size_t)omp_get_thread_num()*worker_stride;
      double* fine = coarse + old_count;
      double* second = fine + new_count;
      // One iteration upsamples one line: the samples obtained by
      // fixing every other index and letting this axis run. before
      // counts the index combinations left of the axis and after those
      // right of it, so line/after and line%after recover the fixed
      // outer and inner indices.
      //
      // Each worker gathers its line into private scratch, solves the
      // one-dimensional spline there, and scatters the dense result, so
      // no two workers touch the same output element.
      #pragma omp for schedule(static)
      for (size_t line=0; line<before*after; line++) {
        const size_t outer = line/after;
        const size_t inner = line%after;
        for (int index=0; index<old_count; index++) {
          coarse[index] = input[(outer*old_count + index)*after + inner];
        }
        upsample_uniform_row(coarse, old_count, boost, fine, second,
          diagonal, offsets);
        for (int index=0; index<new_count; index++) {
          output[(outer*new_count + index)*after + inner] = fine[index];
        }
      }
    }

    free(scratch);
    free(diagonal);
    free(offsets);
    free(input);

    input = output;
    dimensions[axis] = new_count;
  }
  return input;
}


// Map a side/perimeter ratio onto the bounded-tanh interpolation chart.
// The residual varies fastest near the edges of the shape domain:
// ratios near the floor and near the equal-split value 0.5. Uniform
// samples of the coordinate t in [-1,1] therefore crowd toward both
// ends of the physical ratio in [minimum,0.5].
//
// The uniform coordinate keeps arithmetic cell indexing, with no binary
// search on irregular physical ratios. A larger stretch resolves
// smaller edge ratios at the price of more nodes for the same central
// resolution.
static double shape_to_coordinate(
  const double ratio, // side/perimeter ratio, in [minimum,0.5]
  const double minimum, // smallest ratio on the shape axis
  const double stretch // tanh stretch; larger crowds nodes at the edges
)
{
  // Pin the exact endpoints: evaluating the inverse hyperbolic tangent
  // at an argument that tanh roundoff pushed past one would amplify
  // that last-bit error into the chart.
  if (ratio <= minimum) {
    return -1.0;
  }
  if (ratio >= 0.5) {
    return 1.0;
  }

  const double normalized = 2.0*(ratio - minimum)/(0.5 - minimum) - 1.0;
  return atanh(tanh(stretch)*normalized)/stretch;
}


// Invert the bounded-tanh chart: map a coordinate in [-1,1] back to the
// physical side/perimeter ratio in [minimum, 0.5].
static double coordinate_to_shape(
  const double coordinate, // chart coordinate, in [-1,1]
  const double minimum, // smallest ratio on the shape axis
  const double stretch // tanh stretch of the chart
)
{
  if (coordinate <= -1.0) {
    return minimum;
  }
  if (coordinate >= 1.0) {
    return 0.5;
  }
  return minimum + 0.5*(0.5 - minimum)
    *(1.0 + tanh(stretch*coordinate)/tanh(stretch));
}


// Build a uniformly spaced axis and pin both endpoints to their exact
// requested values, so interval arithmetic never lands outside them.
static double* linear_axis(
  const double lower, // first node, exact
  const double upper, // last node, exact; above lower
  const int count // number of nodes, at least 2
)
{
  if (!(count >= 2
        && isfinite(lower)
        && isfinite(upper)
        && upper > lower)) {
    log_fatal("physics_grid_3pcf: invalid interpolation axis");
    exit(1);
  }

  double* result = calloc1d(count);
  for (int index=0; index<count; index++) {
    result[index] = lower + (upper - lower)*index/(count - 1);
  }

  result[0] = lower;
  result[count - 1] = upper;

  return result;
}


// Map the opening angle PSI onto the production interpolation
// coordinate. A positive scale selects x = log(PSI) + PSI/scale, which
// spaces samples logarithmically below that angle and nearly uniformly
// in angle above it; the coordinate is monotone because its derivative
// 1/PSI + 1/scale stays positive.
//
// A zero scale returns log(PSI) itself, so the coordinate rounds
// exactly as the reference arrays built from log(PSI).
static double psi_grid_coordinate(
  const double psi, // opening angle PSI, radians, positive
  const double scale // zero keeps log(PSI); positive adds PSI/scale
)
{
  const double logarithm = log(psi);
  return scale > 0.0 ? logarithm + psi/scale : logarithm;
}


// Recover the physical log-angles of a uniform coordinate axis by
// inverting x = t + exp(t)/scale for t = log(PSI), only while preparing
// the axis. Each interior node needs one root of this monotone
// function, and the known physical endpoints bracket it.
//
// The fixed count of 64 bisection steps halves the bracket more times
// than the 52 fractional mantissa bits of a double, so the result
// resolves the root to the last bit without a convergence tolerance
// that could change the sampled nodes. No root search survives into a
// production reader. The endpoints keep the exact bits the caller
// passed.
static double* physical_psi_axis(
  const double* coordinates, // [count] uniform interpolation coordinates
  const int count, // number of nodes
  const double lower, // physical log(PSI) at the first node
  const double upper, // physical log(PSI) at the last node
  const double scale // chart scale; zero copies the coordinates
)
{
  double* logarithms = calloc1d(count);

  if (0.0 == scale) {
    memcpy(logarithms, coordinates, (size_t)count*sizeof(double));
    return logarithms;
  }

  logarithms[0] = lower;
  logarithms[count - 1] = upper;

  for (int index=1; index<count - 1; index++) {
    double left = lower;
    double right = upper;
    for (int step=0; step<64; step++) {
      const double middle = left + 0.5*(right - left);
      const double value = middle + exp(middle)/scale;
      if (value < coordinates[index]) {
        left = middle;
      } else {
        right = middle;
      }
    }
    logarithms[index] = left + 0.5*(right - left);
    if (!(logarithms[index] > logarithms[index - 1])) {
      log_fatal("physics_grid_3pcf: mixed PSI chart has indistinguishable "
        "physical nodes");
      exit(1);
    }
  }

  if (!(logarithms[count - 1] > logarithms[count - 2])) {
    log_fatal("physics_grid_3pcf: mixed PSI chart has indistinguishable "
      "physical endpoints");
    exit(1);
  }

  return logarithms;
}


// Production uses a different opening-angle grid. Check the reference
// settings in both modes so switching modes cannot expose a bad axis.
// The logarithmic part disappears if the lower bound reaches the join.
static inline int loglinear_count(
  const double lower, // first node
  const double join, // first linear node when lower < join
  const double upper, // last node
  const int nlog, // requested logarithmic nodes
  const int nlinear // requested linear nodes
)
{
  if (!(lower > 0.0
        && upper > lower
        && nlog >= 0
        && nlinear >= 2)) {
    log_fatal("physics_grid_3pcf: invalid mixed logarithmic/linear axis");
    exit(1);
  }

  const int logarithmic = lower < join ? nlog : 0;
  if (!(logarithmic <= INT_MAX - nlinear)) {
    log_fatal("physics_grid_3pcf: mixed axis is too large");
    exit(1);
  }

  return logarithmic + nlinear;
}

// Build the fastnc mixed axis: a logarithmic block from lower to the
// join, continued by a linear block from the join to upper. The log
// block stops one node short of the join, which the linear block then
// supplies, so the two blocks never duplicate a node.
//
// When a narrower requested domain starts above the join, the axis
// skips the logarithmic block entirely; keeping it would produce
// duplicate or decreasing nodes at that boundary.
static double* loglinear_axis(
  const double lower, // first node, positive
  const double join, // where the log block hands over to the linear one
  const double upper, // last node, above lower
  const int nlog, // logarithmic nodes below the join
  const int nlinear, // linear nodes from the join (or lower), >= 2
  int* count // out: total node count
)
{
  *count = loglinear_count(lower, join, upper, nlog, nlinear);
  const int logarithmic = *count - nlinear;
  double* result = calloc1d(*count);
  for (int index=0; index<logarithmic; index++) {
    result[index] = exp(log(lower) + log(join/lower)*index/logarithmic);
  }

  const double start = logarithmic > 0 ? join : lower;
  for (int index=0; index<nlinear; index++) {
    result[logarithmic + index] = start + (upper - start)*index/(nlinear - 1);
  }

  result[0] = lower;
  result[*count - 1] = upper;

  return result;
}



// ============================================================================
// [SECTION] INTERPOLATION READERS
// ============================================================================

// Snap a query coordinate that falls just outside the table onto its
// nearest boundary, so that roundoff in a caller's logarithm or chart
// transform cannot abort an evaluation at the very edge of the domain.
// The tolerance exists for that snap alone; a query clearly outside the
// support still aborts below.
static double corrected_coordinate(
  const double coordinate, // query coordinate on one table axis
  const double lower, // first node of that axis
  const double upper, // last node of that axis
  const int reference_mode // nonzero: fastnc edge tolerance; 0: 64 epsilons
)
{
  // Reference branch. fastnc's edge_correction calls
  // numpy.isclose(x, bound, atol, rtol) with its local variables
  // atol = 1e-8 and rtol = 1e-5 passed positionally. numpy's signature
  // is isclose(a, b, rtol, atol), so numpy receives rtol = 1e-8 and
  // atol = 1e-5, and its test |x - bound| <= atol + rtol*|bound| becomes
  //
  //   |x - bound| <= 1e-5 + 1e-8*|bound|.
  //
  // The expressions below keep those effective values exactly.
  //
  // Production branch. It allows 64 machine epsilons, scaled by
  // 1 + |bound| so the tolerance is absolute near zero and relative at
  // large bounds, and it never extrapolates farther.
  const double lower_tolerance = reference_mode
    ? 1.0e-5 + 1.0e-8*fabs(lower) : 64.0*DBL_EPSILON*(1.0 + fabs(lower));
  const double upper_tolerance = reference_mode
    ? 1.0e-5 + 1.0e-8*fabs(upper) : 64.0*DBL_EPSILON*(1.0 + fabs(upper));

  if (coordinate < lower && lower - coordinate <= lower_tolerance) {
    return lower;
  }
  if (coordinate > upper && coordinate - upper <= upper_tolerance) {
    return upper;
  }
  if (!(isfinite(coordinate)
        && coordinate >= lower
        && coordinate <= upper)) {
    log_fatal("physics_grid_3pcf: query lies outside prepared grid support");
    exit(1);
  }

  return coordinate;
}


// Locate the interpolation interval that contains a coordinate: by
// index arithmetic on a uniform axis, by bisection on an irregular
// reference axis. The result is the left node, clamped so the right
// neighbor index + 1 stays inside the table.
static int grid_interval(
  const double* axis, // [count], increasing interpolation nodes
  const int count, // node count, at least two
  const double coordinate, // query position inside the axis span
  const int uniform // nonzero selects arithmetic indexing
)
{
  if (uniform) {
    const double position = (coordinate - axis[0])*(count - 1)
      /(axis[count - 1] - axis[0]);
    return (int)floor(fmax(0.0, fmin(count - 2.0, position)));
  }

  int lower = 0;
  int upper = count - 1;
  while (upper - lower > 1) {
    const int middle = lower + (upper - lower)/2;
    if (axis[middle] <= coordinate) {
      lower = middle;
    } else {
      upper = middle;
    }
  }

  return lower;
}


// ---------------------------------------------------------------------------
// Trilinear interpolation on a three-dimensional table. Each axis
// contributes an interval index and a fraction, the position inside
// that interval in [0,1]. The value is the weighted sum over the
// cell's eight corners.
//
// Each corner's weight is a product of one factor per axis: the
// fraction for the far face (shift 1) or one minus the fraction for the
// near face (shift 0). Those products are the volumes of the sub-boxes
// opposite each corner, so they sum to one and the interpolant
// reproduces the corner values exactly.
//
// Every coordinate first passes through corrected_coordinate, which
// snaps boundary roundoff and aborts on a genuine miss, so this reader
// never extrapolates.
//
// Parameters:
//   values - [count0,count1,count2] table in C order
//   ratios - optional signed NLA/GGG table at exactly the same nodes
//   ratio_out - receives the interpolated ratio when ratios is supplied
//   axis0, axis1, axis2 - the three node axes, each strictly increasing
//   count0, count1, count2 - node counts per axis
//   coordinate0..coordinate2 - the query position on each axis
//   reference_mode - selects fastnc tolerances and bisection reads
//
// Returns:
//   The trilinearly interpolated table value.
// ---------------------------------------------------------------------------
static double trilinear_grid(
  const double* values, // [count0,count1,count2] table in C order
  const double* ratios, // signed ratios with the same layout, or NULL
  double* ratio_out, // output for the optional second table
  const double* axis0, // [count0], strictly increasing nodes
  const int count0, // first-axis node count
  const double* axis1, // [count1], strictly increasing nodes
  const int count1, // second-axis node count
  const double* axis2, // [count2], strictly increasing nodes
  const int count2, // third-axis node count
  double coordinate0, // query position on axis0
  double coordinate1, // query position on axis1
  double coordinate2, // query position on axis2
  const int reference_mode // fastnc tolerances and bisection when set
)
{
  coordinate0 = corrected_coordinate(coordinate0, axis0[0], axis0[count0 - 1],
    reference_mode);
  coordinate1 = corrected_coordinate(coordinate1, axis1[0], axis1[count1 - 1],
    reference_mode);
  coordinate2 = corrected_coordinate(coordinate2, axis2[0], axis2[count2 - 1],
    reference_mode);

  const int index0 = grid_interval(axis0, count0, coordinate0, !reference_mode);
  const int index1 = grid_interval(axis1, count1, coordinate1, !reference_mode);
  const int index2 = grid_interval(axis2, count2, coordinate2, !reference_mode);

  const double fraction0 = (coordinate0 - axis0[index0])
    /(axis0[index0 + 1] - axis0[index0]);
  const double fraction1 = (coordinate1 - axis1[index1])
    /(axis1[index1 + 1] - axis1[index1]);
  const double fraction2 = (coordinate2 - axis2[index2])
    /(axis2[index2 + 1] - axis2[index2]);

  // GGG and NLA/GGG use the same triangle. Use each corner weight
  // twice, keeping the original summation order in both tables.
  double sum = 0.0;
  double signed_sum = 0.0;
  for (int shift0=0; shift0<2; shift0++) {
    for (int shift1=0; shift1<2; shift1++) {
      for (int shift2=0; shift2<2; shift2++) {
        const size_t index = ((size_t)(index0 + shift0)*count1
          + index1 + shift1)*count2 + index2 + shift2;
        const double weight = (shift0 ? fraction0 : 1.0 - fraction0)
          *(shift1 ? fraction1 : 1.0 - fraction1)
          *(shift2 ? fraction2 : 1.0 - fraction2);
        sum += weight*values[index];
        if (ratios) {
          signed_sum += weight*ratios[index];
        }
      }
    }
  }

  if (ratios) {
    *ratio_out = signed_sum;
  }
  return sum;
}


// ---------------------------------------------------------------------------
// Interpolate the prepared projected bispectrum at one triangle of
// Fourier multipoles. The total is the sum of two stored pieces,
//
//   B(ell1,ell2,ell3) = baseline + residual,
//
// where the baseline is the NLA part on the sorted RUV table and the
// residual is the signed TATT remainder on the PUV table; the file head
// defines both coordinate systems and the NLA, TATT and GGG terms.
//
// Baseline read (component 0 or 1). The sides sort into largest, middle
// and smallest; the table coordinates are log(middle),
// log(smallest/middle) and (largest - middle)/smallest, and the stored
// value is log B, so the read exponentiates. With signed_baseline=1 the
// log table holds positive GGG and a second table holds the signed
// NLA/GGG ratio; their product restores the signed NLA value.
//
// Residual read (component 0 or 2, when the IA parameters produce a
// residual at all). The coordinates are log(perimeter) and the two side
// fractions ell1/perimeter and ell2/perimeter, each mapped onto the
// bounded-tanh chart in production.
//
// With residual_scaling = 1 a one-dimensional positive scale table, the
// gravity-only equilateral B at the same perimeter, multiplies the
// interpolated ratio back to a physical value.
//
// Parameters:
//   grid - prepared immutable tables
//   ell1, ell2, ell3 - triangle sides, positive Fourier multipoles that
//     must satisfy the triangle inequality
//   component - total=0, NLA baseline=1, residual IA=2
//
// Returns:
//   The interpolated projected E-mode bispectrum. The pixel window is
//   not part of this value; callers that need it multiply afterwards.
// ---------------------------------------------------------------------------
double physics_grid_projected_3pcf(
  const physics_grid_3pcf* grid, // prepared immutable tables
  const double ell1, // first triangle side
  const double ell2, // second triangle side
  const double ell3, // closing third side
  const int component // total=0, NLA baseline=1, residual IA=2
)
{
  if (!(grid
        && ell1 > 0.0
        && ell2 > 0.0
        && ell3 > 0.0
        && isfinite(ell1 + ell2 + ell3)
        && component >= 0
        && component <= 2)) {
    log_fatal("physics_grid_3pcf: invalid projected-grid query");
    exit(1);
  }

  const physics_grid_settings_3pcf* settings = &grid->settings;
  if (2 != component && (NULL == grid->log_baseline
      || (settings->signed_baseline && NULL == grid->baseline_ratio))) {
    log_fatal("physics_grid_3pcf: baseline table was released");
    exit(1);
  }
  if (1 != component && grid->has_residual
      && (NULL == grid->residual
          || (settings->residual_scaling
              && NULL == grid->log_residual_scale))) {
    log_fatal("physics_grid_3pcf: residual table was released");
    exit(1);
  }
  const double maximum = fmax(ell1, fmax(ell2, ell3));
  const double minimum = fmin(ell1, fmin(ell2, ell3));
  const double perimeter = ell1 + ell2 + ell3;

  // The triangle test allows a slack of 32 machine epsilons on the
  // perimeter: quadrature callers build the closing side from the two
  // legs, and an exactly degenerate triangle would otherwise fail on
  // the last bit of that construction.
  if (!(maximum <= 0.5*perimeter*(1.0 + 32.0*DBL_EPSILON))) {
    log_fatal("physics_grid_3pcf: projected-grid query is not a triangle");
    exit(1);
  }

  double baseline = 0.0;
  double residual = 0.0;

  if (2 != component) {
    const double middle = fmax(fmin(ell1, ell2),
      fmin(fmax(ell1, ell2), ell3));
    const double ratio = minimum/middle;
    const double difference = fmax(0.0, fmin(1.0, (maximum - middle)/minimum));
    // Interpolate the positive spectrum in log units. A signed NLA
    // baseline carries the sign in NLA/GGG, outside the logarithm.
    double signed_ratio = 1.0;
    const double* ratios = settings->signed_baseline
      ? grid->baseline_ratio : NULL;
    baseline = exp(trilinear_grid(grid->log_baseline, ratios, &signed_ratio,
      grid->log_r, grid->nr, grid->log_u, grid->nu,
      grid->v, grid->nv, log(middle), log(ratio), difference,
      settings->reference_mode));
    if (settings->signed_baseline) {
      baseline *= signed_ratio;
    }
  }

  if (1 != component && grid->has_residual) {
    const double ratio1 = corrected_coordinate(ell1/perimeter,
      grid->shape_min, 0.5, settings->reference_mode);
    const double ratio2 = corrected_coordinate(ell2/perimeter,
      grid->shape_min, 0.5, settings->reference_mode);
    const double shape1 = settings->reference_mode ? ratio1
      : shape_to_coordinate(ratio1, grid->shape_min, settings->shape_stretch);
    const double shape2 = settings->reference_mode ? ratio2
      : shape_to_coordinate(ratio2, grid->shape_min, settings->shape_stretch);

    residual = trilinear_grid(grid->residual, NULL, NULL,
      grid->log_p, grid->np, grid->shape_coordinate, grid->npu,
      grid->shape_coordinate, grid->npu, log(perimeter), shape1, shape2,
      settings->reference_mode);

    if (settings->residual_scaling) {
      // The positive scale table has only a perimeter axis. This read
      // uses its current dense nodes with the same linear reader
      // convention as the ratio; the scale stays positive, so the
      // interpolated ratio alone carries the residual's sign.
      const double coordinate = corrected_coordinate(log(perimeter),
        grid->log_p[0], grid->log_p[grid->np - 1], settings->reference_mode);
      const int cell = grid_interval(grid->log_p, grid->np, coordinate,
        !settings->reference_mode);
      const double fraction = (coordinate - grid->log_p[cell])
        /(grid->log_p[cell + 1] - grid->log_p[cell]);
      const double log_scale = (1.0 - fraction)*grid->log_residual_scale[cell]
        + fraction*grid->log_residual_scale[cell + 1];
      residual *= exp(log_scale);
    }
  }

  return baseline + residual;
}



// ============================================================================
// [SECTION] MULTIPOLE PREPARATION
// ============================================================================

// ---------------------------------------------------------------------------
// Prepare the quadrature weights that turn samples of the projected
// bispectrum B(mu) into its Legendre coefficients
//
//   b_L = (2L+1)/2 * integral B(mu) P_L(mu) dmu,
//
// with mu the cosine of the angle between the two Fourier multipole
// legs. The integral runs from -1 up to the cap mu = 1 - epmu, which
// keeps the closing side away from degeneracy; the cap endpoint stays
// explicit in the last interval, and the weights invent no missing
// piece beyond it. The normalization (2L+1)/2 makes b_L the
// coefficients of the expansion B(mu) = sum_L b_L P_L(mu).
//
// The source method named 'gauss-legendre' does not sample at Gauss
// nodes: it integrates the piecewise-linear interpolant of B through
// the mu nodes exactly against P_L, and this file reproduces that
// choice. On one interval B = a*mu + b, so the interval contributes
// a*J1 + b*J0 with the two normalized interval moments
//
//   J0 = (2L+1)/2 * integral P_L(mu) dmu,
//   J1 = (2L+1)/2 * integral mu P_L(mu) dmu,
//
// both over that interval. Writing a and b in terms of the two endpoint
// values of B distributes a*J1 + b*J0 onto the endpoints once:
//
//   weight[lower] += (upper*J0 - J1)/width,
//   weight[upper] += (J1 - lower*J0)/width.
//
// The code evaluates J0 and J1 from exact Legendre identities rather
// than numerically. The identity (2L+1) integral P_L = P_{L+1} - P_{L-1}
// turns J0 into half a difference of neighboring polynomials, and
// (2L+1) mu P_L = (L+1) P_{L+1} + L P_{L-1} reduces J1 to the same
// identity applied two degrees up and down, which is why the recurrence
// below tabulates polynomials through degree lmax+2.
//
// Parameters:
//   grid - carries the mu axis and the Legendre cutoff lmax
//
// Returns:
//   Owned [lmax+1,nmu] weights; the caller frees them. Contracting
//   row L with samples B(mu[node]) yields b_L.
// ---------------------------------------------------------------------------
static double* source_legendre_weights(
  const physics_grid_3pcf* grid // carries the mu axis and the cutoff lmax
)
{
  const int lmax = grid->settings.lmax;
  const int count = grid->nmu;

  if (!((size_t)(lmax + 3)*count <= INT_MAX)) {
    log_fatal("physics_grid_3pcf: Legendre weight table exceeds the core "
      "allocator count");
    exit(1);
  }

  double* weights = calloc1d((int)((size_t)(lmax + 1)*count));
  double* polynomial = calloc1d((int)((size_t)(lmax + 3)*count));

  // Tabulate P_0..P_{lmax+2} at every mu node with the three-term
  // recurrence L P_L = (2L-1) mu P_{L-1} - (L-1) P_{L-2}; the two
  // extra degrees serve the J1 identity in the header.
  for (int node=0; node<count; node++) {
    const double coordinate = grid->mu[node];
    polynomial[node] = 1.0;
    polynomial[count + node] = coordinate;
    for (int order=2; order<=lmax + 2; order++) {
      polynomial[(size_t)order*count + node]
        = ((2.0*order - 1.0)*coordinate
        *polynomial[(size_t)(order - 1)*count + node]
        - (order - 1.0)*polynomial[(size_t)(order - 2)*count + node])/order;
    }
  }

  // Accumulate the endpoint weights. One outer iteration owns one
  // Legendre degree; the inner loop walks the mu intervals and forms
  // the moments J0 and J1 of each interval from the identities in the
  // header. It adds
  //
  //   (upper*J0 - J1)/width  to the left endpoint's weight,
  //   (J1 - lower*J0)/width  to the right endpoint's weight,
  //
  // so an interior node collects contributions from both neighboring intervals.
  //
  // Degree zero takes both moments from the explicit integrals of 1 and
  // mu, and degree one takes its first moment from the explicit integral
  // of mu^2, because the difference identities would need the
  // polynomials P_{L-1} and P_{L-2} that do not exist there.
  for (int order=0; order<=lmax; order++) {
    for (int node=0; node<count - 1; node++) {
      const double lower = grid->mu[node];
      const double upper = grid->mu[node + 1];
      double j0;
      double j1;
      if (0 == order) {
        j0 = 0.5*(upper - lower);
        j1 = 0.25*(upper*upper - lower*lower);
      } else {
        const double plus = polynomial[(size_t)(order + 1)*count + node + 1]
          - polynomial[(size_t)(order + 1)*count + node];
        const double minus = polynomial[(size_t)(order - 1)*count + node + 1]
          - polynomial[(size_t)(order - 1)*count + node];
        j0 = 0.5*(plus - minus);
        if (1 == order) {
          j1 = 0.5*(upper*upper*upper - lower*lower*lower);
        } else {
          const double central = polynomial[(size_t)order*count + node + 1]
            - polynomial[(size_t)order*count + node];
          const double high = polynomial[(size_t)(order + 2)*count + node + 1]
            - polynomial[(size_t)(order + 2)*count + node];
          const double low = polynomial[(size_t)(order - 2)*count + node + 1]
            - polynomial[(size_t)(order - 2)*count + node];
          j1 = 0.5*((order + 1.0)/(2.0*order + 3.0)*(high - central)
            + order/(2.0*order - 1.0)*(central - low));
        }
      }

      const double width = upper - lower;
      weights[(size_t)order*count + node] += (upper*j0 - j1)/width;
      weights[(size_t)order*count + node + 1] += (j1 - lower*j0)/width;
    }
  }

  free(polynomial);

  return weights;
}


// The two leg orders share the baseline. Residuals depend on the order.
static inline int multipole_planes(const physics_grid_3pcf* grid)
{
  return grid->has_residual ? 3 : 1;
}

// Only the builder writes through this index. No residual storage
// exists on pure-NLA grids.
static size_t multipole_grid_index(
  const physics_grid_3pcf* grid, // supplies lmax, nell and npsi
  const int component, // 0 = baseline, 1 = residual
  const int chart, // ordered-leg chart, 0 or 1
  const int order, // Legendre degree L, in [0,lmax]
  const int scale, // ELL node, in [0,nell)
  const int angle // PSI node, in [0,npsi)
)
{
  if (0 != component && !grid->has_residual) {
    log_fatal("physics_grid_3pcf: residual plane absent");
    exit(1);
  }
  const size_t plane = 0 == component ? 0 : (size_t)(1 + chart);
  return (((plane*(grid->settings.lmax + 1) + order)*grid->nell + scale)
    *grid->npsi + angle);
}


// Project B(mu) onto adjacent Legendre degrees. For degree L+j,
// lane j combines the quadrature weight and Legendre factor in w:
//
//   result[j] = sum_node w[node,j] B(mu[node]).
//
// The group has four degrees on AVX2 and two on 128-bit hosts. Each
// lane visits the same nodes in increasing index order. The caller
// supplies one result slot per lane and handles leftover degrees.
static inline void contract_legendre_group_3pcf(
  const double* restrict group_weights, // [count,width] Legendre weights
  const double* values, // [count] sampled projected bispectrum B(mu)
  int count, // number of mu nodes in the quadrature
  double* result // [width] independent sums, one per degree
)
{
#if defined(SIMDE_X86_AVX2_NATIVE)
  // Initialize four independent running sums.
  v4d sum = simde_mm256_setzero_pd();
  for (int node=0; node<count; node++) {
    // Load the four degrees' stored weights for this node.
    const v4d weight = simde_mm256_loadu_pd(group_weights
      + (size_t)node*4);
    // Broadcast B(mu[node]) into all four lanes.
    const v4d value = simde_mm256_set1_pd(values[node]);
    // Multiply each degree's weight by the shared sample.
    const v4d term = simde_mm256_mul_pd(weight, value);
    // Add the product to the degree's own running sum.
    sum = simde_mm256_add_pd(sum, term);
  }
  // Store the four completed sums in degree order.
  simde_mm256_storeu_pd(result, sum);
#else
  // Preserve the two-lane accumulation on NEON and SSE2.
  // Initialize the two independent running sums.
  v2d sum = simde_mm_setzero_pd();
  for (int node=0; node<count; node++) {
    // Load the adjacent degrees' weights for this node.
    const v2d weight = simde_mm_loadu_pd(group_weights
      + (size_t)node*2);
    // Broadcast B(mu[node]) into both lanes.
    const v2d value = simde_mm_set1_pd(values[node]);
    // Multiply each degree's weight by the shared sample.
    const v2d term = simde_mm_mul_pd(weight, value);
    // Add the product to the degree's own running sum.
    sum = simde_mm_add_pd(sum, term);
  }
  // Store the two completed sums in degree order.
  simde_mm_storeu_pd(result, sum);
#endif
}


// ---------------------------------------------------------------------------
// Integrate the prepared projected-bispectrum tables into the Legendre
// multipole table b_L(ELL,PSI) for both charts. At one two-leg
// magnitude ELL and opening angle PSI the legs are
//
//   ell1 = ELL cos(PSI),  ell2 = ELL sin(PSI),
//
// and the law of cosines closes the triangle at each quadrature node
// mu, the cosine of the angle between the legs. The routine samples the
// projected B on those triangles and contracts the sampled curve B(mu)
// with the weights of source_legendre_weights, which integrate the
// linear interpolant into the normalized Legendre coefficients b_L.
//
// The symmetric baseline needs just one integration and one stored
// plane. The ordered TATT residual needs one plane per chart. The
// pixel window at the closing side, W3, multiplies the samples inside
// the mu integral; the query stage applies the leg windows W1 and W2
// after interpolation.
//
// Parameters:
//   grid - carries the coarse axes and receives grid->multipoles
//
// Returns:
//   Fills grid->multipoles with one NLA plane or three TATT planes.
//   Each plane holds [lmax+1,nell,npsi] values.
// ---------------------------------------------------------------------------
static void prepare_multipole_grid(
  physics_grid_3pcf* grid // coarse axes; receives grid->multipoles
)
{
  const int count = grid->nmu;
  const int lmax = grid->settings.lmax;
  const int nell = grid->nell;
  const int npsi = grid->npsi;
  const size_t per_chart = grid_product(lmax + 1, nell, npsi);

  const int nplanes = multipole_planes(grid);
  if (!(per_chart <= (size_t)INT_MAX/nplanes)) {
    log_fatal("physics_grid_3pcf: multipole charts are too large");
    exit(1);
  }

  grid->multipoles = calloc1d((int)(nplanes*per_chart));
  double* weights = source_legendre_weights(grid);

  // Interleave adjacent Legendre degrees per node, in groups of four
  // on native AVX2 and pairs on 128-bit SIMD hosts. The mu order and
  // each weight stay unchanged. The scalar tail reads the original
  // weights when there is an incomplete group, including lmax = 0.
#if defined(SIMDE_X86_AVX2_NATIVE)
  enum { width = 4 };
#else
  enum { width = 2 };
#endif
  const int ngroup = (lmax + 1)/width;
  double* grouped_weights = NULL;
  if (ngroup > 0) {
    if (!(grid_product(ngroup, count, width) <= INT_MAX)) {
      log_fatal("physics_grid_3pcf: grouped Legendre weights exceed the "
        "core allocator count");
      exit(1);
    }
    // Every grouped weight is assigned before the contraction reads it.
    // AVX2 skips zero-fill. Other builds keep the zeroed allocation.
#if defined(SIMDE_X86_AVX2_NATIVE)
    grouped_weights = malloc1d((int)grid_product(ngroup, count, width));
#else
    grouped_weights = calloc1d((int)grid_product(ngroup, count, width));
#endif
    for (int group=0; group<ngroup; group++) {
      for (int node=0; node<count; node++) {
        const size_t target = ((size_t)group*count + node)*width;
        for (int lane=0; lane<width; lane++) {
          grouped_weights[target + lane]
            = weights[(size_t)(width*group + lane)*count + node];
        }
      }
    }
  }

  // Each chart uses the original trigonometric expressions of its
  // one-dimensional PSI axis. Compute them before the tensor product
  // with the ELL axis, without reflecting or rearranging the angles.
  const int ncharts = grid->has_residual ? 2 : 1;
  double* magnitude = malloc1d(nell);
  double* cosine = malloc1d(ncharts*npsi);
  double* sine = malloc1d(ncharts*npsi);
  for (int scale=0; scale<nell; scale++) {
    magnitude[scale] = exp(grid->log_ell[scale]);
  }
  for (int angle=0; angle<npsi; angle++) {
    const double small = exp(grid->log_psi[angle]);
    cosine[angle] = cos(small);
    sine[angle] = sin(small);
    if (2 == ncharts) {
      const double psi = M_PI_2 - small;
      cosine[npsi + angle] = cos(psi);
      sine[npsi + angle] = sin(psi);
    }
  }

  size_t worker_stride;
  double* scratch = worker_storage((size_t)2*count, &worker_stride);

  #pragma omp parallel if(!omp_in_parallel())
  {
    double* baseline = scratch + (size_t)omp_get_thread_num()*worker_stride;
    double* residual = baseline + count;

    // One iteration owns one (ELL,PSI) sample of the multipole table.
    // It builds the two legs from that polar sample, closes the
    // triangle at every mu node, reads the projected B there, and
    // contracts the sampled curve B(mu) with the prepared Legendre
    // weights; this integrates the linear interpolant into b_L for
    // every degree at once.
    //
    // Workers write disjoint (scale,angle) columns of every output
    // plane, so the loop needs no synchronization beyond its own
    // schedule.
    //
    // The vector lanes hold adjacent Legendre degrees. They reuse
    // the same B(mu) samples and accumulate independently.
    #pragma omp for collapse(2) schedule(static)
    for (int scale=0; scale<nell; scale++) {
      for (int angle=0; angle<npsi; angle++) {
        for (int chart=0; chart<ncharts; chart++) {
          const double first = magnitude[scale]*cosine[chart*npsi + angle];
          const double second = magnitude[scale]*sine[chart*npsi + angle];

          for (int node=0; node<count; node++) {
            // The closing side follows the law of cosines, rearranged as
            //
            //   ell3^2 = (ell1 - ell2)^2 + 2 ell1 ell2 (1 - mu).
            //
            // Near the cap mu -> 1 the direct form
            // ell1^2 + ell2^2 - 2 ell1 ell2 mu subtracts two nearly
            // equal numbers and loses the small closing side to
            // cancellation. The rearranged form adds two nonnegative
            // terms, and the difference of two close legs is itself
            // exact in floating point.
            const double difference = first - second;
            const double third = sqrt(difference*difference
              + 2.0*first*second*(1.0 - grid->mu[node]));
            if (0 == chart) {
              baseline[node] = physics_grid_projected_3pcf(grid,
                first, second, third, 1);
              if (grid->nwindow > 0) {
                baseline[node] *= physics_window_value_3pcf(grid->nwindow,
                  grid->window, third);
              }
            }
            if (grid->has_residual) {
              residual[node] = physics_grid_projected_3pcf(grid,
                first, second, third, 2);
              if (grid->nwindow > 0) {
                residual[node] *= physics_window_value_3pcf(grid->nwindow,
                  grid->window, third);
              }
            }
          }

          // Chart 1 contributes only the ordered residual.
          const int ncomponent = grid->has_residual ? 2 : 1;
          for (int component=chart; component<ncomponent; component++) {
            const double* values = 0 == component ? baseline : residual;
            int order = 0;

            // Each call contracts one group of adjacent degrees.
            for (; order + width - 1<=lmax; order += width) {
              const double* restrict group_weights
                = grouped_weights + (size_t)order*count;
              double result[width];
              contract_legendre_group_3pcf(group_weights, values,
                count, result);
              // Scatter the independent sums into their degree planes.
              for (int lane=0; lane<width; lane++) {
                grid->multipoles[multipole_grid_index(grid, component,
                  chart, order + lane, scale, angle)] = result[lane];
              }
            }

            for (; order<=lmax; order++) {
              double sum = 0.0;
              for (int node=0; node<count; node++) {
                // Round the product before the addition, as the vector
                // lanes do (volatile; see the note at v2d).
                // Otherwise extending lmax by one would move this
                // degree from a fused scalar tail into a separately
                // rounded vector lane and change the stored bits.
                volatile double term =
                  weights[(size_t)order*count + node]*values[node];
                sum += term;
              }
              grid->multipoles[multipole_grid_index(grid, component,
                chart, order, scale, angle)] = sum;
            }
          }
        }
      }
    }
  }

  free(scratch);
  free(grouped_weights);
  free(weights);
  free(magnitude);
  free(cosine);
  free(sine);
}



// ============================================================================
// [SECTION] GRID CONSTRUCTION AND COARSE FILL
// ============================================================================

// ---------------------------------------------------------------------------
// Validate the settings, size every axis and allocate the coarse tables.
// No physical value enters here: the caller fills the tables afterwards
// and finish_grid upsamples them.
//
// Domain bounds. The multipole stage samples triangles whose legs are
//
//   ell1 = ELL cos(PSI),  ell2 = ELL sin(PSI),
//   ell3^2 = ell1^2 + ell2^2 - 2 ell1 ell2 mu.
//
// The sampled ranges are:
//
//   ELL = two-leg magnitude, in [sqrt(2) ell_min, sqrt(2) ell_max],
//         from the equal-minimal to the equal-maximal leg pair
//   PSI = opening angle, at least psi_min = atan2(ell_min, ell_max),
//         the most unequal leg pair
//   mu  = cosine of the angle between the legs, at most
//         mu_max = 1 - epmu
//
// The RUV and PUV axes must cover the sorted sides of every such
// triangle. Each bound below is the extreme over those ranges.
//
// - rmin, the smallest middle side, arises in the mu -> 1 limit, where
//   the triangle closes onto itself with ell1 = 2 ell2 and ell3 = ell2;
//   the middle side is then ELL/sqrt(5).
//
//   The code copies the fastnc bound verbatim, including its
//   undocumented companion sqrt(1 - 2 mu_max/5). For every permitted
//   epmu (below 0.05) the companion exceeds 1/sqrt(5), so the fmin
//   always selects the closing-limit value.
//
// - rmax, the largest middle side: the longer leg at the widest
//   magnitude, ELL cos(psi_min), which the closing side can exceed
//   when mu < 0. The companion 1/sqrt(2) is the equal-leg value and is
//   only a floor, because cos(psi_min) >= cos(pi/4).
//
// - umin, the smallest smallest/middle ratio, from the two ways a
//   triangle gets squeezed: the mu cap closing an equal-leg pair gives
//   ell3/ell1 = sqrt(2 epmu), and the most unequal leg pair gives
//   ell2/ell1 = tan(psi_min).
//
// - log_p, the PUV perimeter axis, runs from rmin, a floor below any
//   sampled perimeter, to 3 rmax, the perimeter of the equilateral
//   triangle with the largest middle side, as in fastnc.
//
// - shape_min, the smallest side/perimeter fraction of the PUV chart.
//   The fastnc reference fixes it at 1e-6. Production takes the
//   smaller of 1e-6 and 0.25 ell_min/ell_max. The latter lies below
//   ell_min/(3 ell_max), the smallest fraction a triangle with all legs
//   in range can reach, so a very wide leg range extends the chart
//   below the fastnc floor.
//
// Node layouts. Three axes use fixed fastnc constants.
//
// PUV shape axis (reference mode; production replaces it with the
// uniform bounded-tanh chart), in increasing order:
//
//   1e-6              one floor node
//   1e-4 .. 3e-2      npu_log log-spaced nodes (3e-2 = 300 x 1e-4)
//   0.047 .. 0.453    npu_linear uniform nodes
//   0.5 - (log block) the mirrored log nodes, approaching 0.5
//   0.5               one node at the equal-split value
//
// mu axis (both modes): loglinear_axis applied to the variable 1 - mu,
//
//   epmu .. 0.05      logarithmic, crowding nodes against the cap
//                     mu_max, where the closing side degenerates and
//                     the integrand varies fastest
//   0.05 .. 2.0       linear; 2.0 is 1 - mu at mu = -1
//                     (anti-parallel legs)
//
// Reversing and mapping back gives mu ascending from -1 to mu_max.
//
// Opening-angle axis (reference mode; production replaces it with the
// psi_grid_coordinate chart): logarithmic from psi_min up to the join
// at 1e-3 radians, then linear up to pi/4.
//
// Parameters:
//   settings - validated and copied into the grid
//   has_residual - nonzero allocates the PUV residual storage
//
// Returns:
//   An owned grid with every axis built and every table zeroed.
// ---------------------------------------------------------------------------
static physics_grid_3pcf* allocate_grid(
  const physics_grid_settings_3pcf* settings, // validated, copied into the grid
  const int has_residual // nonzero allocates the PUV residual storage
)
{
  if (!(NULL != settings)) {
    log_fatal("physics_grid_3pcf: missing grid settings");
    exit(1);
  }
  if (!(settings->ell_min > 0.0
        && settings->ell_max > settings->ell_min
        && isfinite(settings->ell_max)
        && settings->epmu > 0.0
        && settings->epmu < 0.05
        && settings->psi_scale >= 0.0
        && isfinite(settings->psi_scale)
        && (0.0 == settings->psi_scale
            || isfinite(M_PI_4/settings->psi_scale))
        && settings->shape_stretch > 0.0
        && isfinite(settings->shape_stretch)
        && tanh(settings->shape_stretch) < 1.0
        && settings->nr >= 2
        && settings->nu >= 2
        && settings->nv >= 2
        && settings->np >= 2
        && settings->npu_log >= 2
        && settings->npu_linear >= 2
        && settings->nell >= 2
        && settings->npsi_log >= 0
        && settings->npsi_linear >= 2
        && settings->nmu_log >= 1
        && settings->nmu_linear >= 2
        && settings->lmax >= 0
        && settings->lmax < INT_MAX/4 - 1
        && settings->reference_mode >= 0
        && settings->reference_mode <= 1
        && settings->table_boost >= 1
        && settings->multipole_boost >= 1
        && settings->npsi >= 2
        && settings->nshape >= 2
        && settings->prepare_multipoles >= 0
        && settings->prepare_multipoles <= 1
        && settings->signed_baseline >= 0
        && settings->signed_baseline <= 1
        && settings->residual_scaling >= 0
        && settings->residual_scaling <= 1)) {
    log_fatal("physics_grid_3pcf: invalid interpolation settings");
    exit(1);
  }
  if (!(settings->npu_log <= (INT_MAX - settings->npu_linear - 2)/2)) {
    log_fatal("physics_grid_3pcf: PUV axis is too large");
    exit(1);
  }

  physics_grid_3pcf* grid = calloc1d_generic(1, sizeof(*grid));

  grid->settings = *settings;
  grid->has_residual = has_residual;
  grid->nr = settings->nr;
  grid->nu = settings->nu;
  grid->nv = settings->nv;
  grid->np = settings->np;
  grid->nell = settings->nell;

  // The header derives every bound and layout constant that follows.
  grid->shape_min = settings->reference_mode ? 1.0e-6
    : fmin(1.0e-6, 0.25*settings->ell_min/settings->ell_max);
  const double psi_min = atan2(settings->ell_min, settings->ell_max);
  const double magnitude_min = sqrt(2.0)*settings->ell_min;
  const double magnitude_max = sqrt(2.0)*settings->ell_max;
  const double mu_max = 1.0 - settings->epmu;
  const double rmin = magnitude_min*fmin(1.0/sqrt(5.0),
    sqrt(1.0 - mu_max*2.0/5.0));
  const double rmax = magnitude_max*fmax(1.0/sqrt(2.0), cos(psi_min));
  const double umin = fmin(sqrt(2.0*settings->epmu), tan(psi_min));
  grid->log_r = linear_axis(log(rmin), log(rmax), settings->nr);
  grid->log_u = linear_axis(log(umin), 0.0, settings->nu);
  grid->v = linear_axis(0.0, 1.0, settings->nv);
  grid->log_p = linear_axis(log(rmin), log(3.0*rmax), settings->np);

  if (settings->reference_mode) {
    grid->npu = 2*settings->npu_log + settings->npu_linear + 2;
    grid->pu = calloc1d(grid->npu);
    // The fastnc floor node of the shape fraction.
    grid->pu[0] = 1.0e-6;
    // The log block of the fastnc layout, from 1e-4 to 1e-4*300 = 3e-2,
    // and its mirror approaching the equal-split value 0.5 from below.
    for (int index=0; index<settings->npu_log; index++) {
      const double small = exp(log(1.0e-4) + log(300.0)
        *index/(settings->npu_log - 1));
      grid->pu[1 + index] = small;
      grid->pu[grid->npu - 2 - index] = 0.5 - small;
    }
    // The uniform central block of the fastnc layout.
    for (int index=0; index<settings->npu_linear; index++) {
      grid->pu[1 + settings->npu_log + index] = 0.047 + (0.453 - 0.047)
        *index/(settings->npu_linear - 1);
    }
    // The equal-split endpoint.
    grid->pu[grid->npu - 1] = 0.5;
    grid->shape_coordinate = calloc1d(grid->npu);
    memcpy(grid->shape_coordinate, grid->pu, (size_t)grid->npu*sizeof(double));
  } else {
    grid->npu = settings->nshape;
    grid->pu = calloc1d(grid->npu);
    grid->shape_coordinate = linear_axis(-1.0, 1.0, grid->npu);
    for (int index=0; index<grid->npu; index++) {
      grid->pu[index] = coordinate_to_shape(grid->shape_coordinate[index],
        grid->shape_min, settings->shape_stretch);
    }
  }

  grid->log_ell = linear_axis(log(magnitude_min), log(magnitude_max),
    settings->nell);

  if (settings->reference_mode) {
    // The upper bound pi/4 is the fold point of the opening-angle
    // chart; 1e-3 radians is the fastnc join between the logarithmic and
    // linear blocks.
    double* psi = loglinear_axis(psi_min, 1.0e-3, M_PI_4,
      settings->npsi_log, settings->npsi_linear, &grid->npsi);
    grid->log_psi = calloc1d(grid->npsi);
    for (int index=0; index<grid->npsi; index++) {
      grid->log_psi[index] = log(psi[index]);
    }
    free(psi);
    // Reference sampling keeps fastnc's irregular log-PSI intervals,
    // and setting psi_scale does not change its coordinate definition.
    grid->psi_coordinate = calloc1d(grid->npsi);
    memcpy(grid->psi_coordinate, grid->log_psi,
      (size_t)grid->npsi*sizeof(double));
  } else {
    (void) loglinear_count(psi_min, 1.0e-3, M_PI_4,
      settings->npsi_log, settings->npsi_linear);
    grid->npsi = settings->npsi;
    const double scale = settings->psi_scale;
    // pi/4 again: the production chart spans the same physical angles
    // as the reference axis above.
    const double maximum = M_PI_4;
    grid->psi_coordinate = linear_axis(
      psi_grid_coordinate(psi_min, scale),
      psi_grid_coordinate(maximum, scale), grid->npsi);
    grid->log_psi = physical_psi_axis(grid->psi_coordinate, grid->npsi,
      log(psi_min), log(maximum), scale);
  }

  // Build 1 - mu with the fastnc joins - logarithmic from epmu up to
  // 0.05, linear from 0.05 to 2.0, the anti-parallel value - and then
  // reverse into ascending mu; the header derives this layout.
  //
  // Near mu = 1 the subtraction 1 - (1 - mu) loses digits. With a very
  // small epmu or many nodes, a node can round to 1 or onto its
  // neighbor, which would leave an interval of zero width, so every
  // node must lie below 1 and above the previous one.
  double* reversed = loglinear_axis(settings->epmu, 0.05, 2.0,
    settings->nmu_log, settings->nmu_linear, &grid->nmu);
  grid->mu = calloc1d(grid->nmu);
  for (int index=0; index<grid->nmu; index++) {
    grid->mu[index] = 1.0 - reversed[grid->nmu - 1 - index];
    if (!(grid->mu[index] < 1.0
          && (0 == index || grid->mu[index] > grid->mu[index-1]))) {
      log_fatal("physics_grid_3pcf: mu nodes collapse at this resolution");
      exit(1);
    }
  }
  free(reversed);

  const size_t nbaseline = grid_product(settings->nr, settings->nu,
    settings->nv);
  const size_t nresidual = grid_product(settings->np, grid->npu, grid->npu);
  if (!(nbaseline <= INT_MAX
        && nresidual <= INT_MAX)) {
    log_fatal("physics_grid_3pcf: baseline or residual table exceeds the "
      "core allocator count");
    exit(1);
  }

  grid->log_baseline = calloc1d((int)nbaseline);
  if (settings->signed_baseline) {
    grid->baseline_ratio = calloc1d((int)nbaseline);
  }
  if (has_residual) {
    grid->residual = calloc1d((int)nresidual);
    if (settings->residual_scaling) {
      grid->log_residual_scale = calloc1d(grid->np);
    }
  }

  return grid;
}


// Complete a grid whose coarse tables are already filled: upsample
// every table with natural cubics onto dense uniform axes, rebuild the
// axis arrays at the dense counts, and prepare the b_L multipole table.
// After this step every reader uses arithmetic cell indices and linear
// interpolation only.
static void finish_grid(
  physics_grid_3pcf* grid // grid with filled coarse tables, completed here
)
{
  const physics_grid_settings_3pcf* settings = &grid->settings;

  if (!settings->reference_mode) {
    const int boost = settings->table_boost;
    const int boosts[3] = {boost, boost, boost};
    int baseline_shape[3] = {grid->nr, grid->nu, grid->nv};
    int ratio_shape[3] = {grid->nr, grid->nu, grid->nv};
    int residual_shape[3] = {grid->np, grid->npu, grid->npu};
    int scale_shape[3] = {grid->np, 1, 1};

    grid->log_baseline = upsample_uniform_grid(grid->log_baseline,
      baseline_shape, boosts);
    if (settings->signed_baseline) {
      // The upsampler modifies its shape argument. Give the ratio its
      // original coarse dimensions, not the already enlarged log shape.
      grid->baseline_ratio = upsample_uniform_grid(grid->baseline_ratio,
        ratio_shape, boosts);
    }
    if (grid->has_residual) {
      grid->residual = upsample_uniform_grid(grid->residual,
        residual_shape, boosts);
      if (settings->residual_scaling) {
        // Both arrays start from their original coarse perimeter count.
        // The singleton shape axes are labels, not interpolated axes.
        const int scale_boosts[3] = {boost, 1, 1};
        grid->log_residual_scale = upsample_uniform_grid(
          grid->log_residual_scale, scale_shape, scale_boosts);
        if (!(scale_shape[0] == residual_shape[0])) {
          log_fatal("physics_grid_3pcf: residual scale and ratio have "
            "different perimeter counts");
          exit(1);
        }
      }
    }

    double* log_r = linear_axis(grid->log_r[0], grid->log_r[grid->nr - 1],
      baseline_shape[0]);
    double* log_u = linear_axis(grid->log_u[0], grid->log_u[grid->nu - 1],
      baseline_shape[1]);
    double* v = linear_axis(0.0, 1.0, baseline_shape[2]);
    double* log_p = linear_axis(grid->log_p[0], grid->log_p[grid->np - 1],
      residual_shape[0]);

    free(grid->log_r);
    free(grid->log_u);
    free(grid->v);
    free(grid->log_p);
    free(grid->pu);
    free(grid->shape_coordinate);

    grid->log_r = log_r;
    grid->log_u = log_u;
    grid->v = v;
    grid->log_p = log_p;
    grid->nr = baseline_shape[0];
    grid->nu = baseline_shape[1];
    grid->nv = baseline_shape[2];
    grid->np = residual_shape[0];
    grid->npu = residual_shape[1];
    grid->shape_coordinate = linear_axis(-1.0, 1.0, grid->npu);
    grid->pu = calloc1d(grid->npu);
    for (int index=0; index<grid->npu; index++) {
      grid->pu[index] = coordinate_to_shape(grid->shape_coordinate[index],
        grid->shape_min, settings->shape_stretch);
    }
  }

  if (settings->prepare_multipoles) {
    prepare_multipole_grid(grid);
  }

  if (!settings->reference_mode && settings->prepare_multipoles) {
    const int boost = settings->multipole_boost;
    const int boosts[3] = {1, boost, boost};
    const int nplanes = multipole_planes(grid);
    int shape[3] = {nplanes*(settings->lmax + 1), grid->nell, grid->npsi};
    grid->multipoles = upsample_uniform_grid(grid->multipoles, shape, boosts);

    double* log_ell = linear_axis(grid->log_ell[0],
      grid->log_ell[grid->nell - 1], shape[1]);

    // Cubic preparation is uniform in the angular coordinate that
    // psi_scale selects. The code rebuilds the physical log-angles for
    // diagnostics only after creating the dense coordinate axis;
    // interpolating in physical log-PSI would mix two different
    // numerical definitions of the same table.
    double* psi_coordinate = linear_axis(grid->psi_coordinate[0],
      grid->psi_coordinate[grid->npsi - 1], shape[2]);
    double* log_psi = physical_psi_axis(psi_coordinate, shape[2],
      grid->log_psi[0], grid->log_psi[grid->npsi - 1], settings->psi_scale);

    free(grid->log_ell);
    free(grid->log_psi);
    free(grid->psi_coordinate);

    grid->log_ell = log_ell;
    grid->log_psi = log_psi;
    grid->psi_coordinate = psi_coordinate;
    grid->nell = shape[1];
    grid->npsi = shape[2];
  }
}


// ---------------------------------------------------------------------------
// Create one prepared grid per ordered source triplet, sharing every
// expensive line-of-sight evaluation across the batch. All triplets use
// the same cosmology, IA parameters and triangle geometry; only the
// radial source weights differ, so the batch contracts each sampled
// triangle's physical vertices with every triplet's weights at once.
//
// The coarse fill proceeds in three work-sharing loops: the sorted RUV
// baseline, the optional one-dimensional residual scale, and the PUV
// residual. finish_grid then upsamples each grid and prepares its b_L
// table. A pure-NLA parameter choice (a2 = bta = ct = 0, the TATT
// amplitudes all zero) produces no residual, and those grids skip the
// PUV storage entirely.
//
// The gravity-only companion. signed_baseline and residual_scaling
// both need a positive pure-gravity reference, so the batch builds a
// second set of projectors with every intrinsic-shape coefficient set
// to zero: that is GGG, the pure-gravity three-shear correlation.
//
// Cosmology, source distributions and the matter prescription stay
// identical, so each stored ratio compares two projected observables.
// The companion also holds its feedback amplitude at DMO
// (dark-matter-only, no baryon response): a changed baryon amplitude
// would otherwise change the interpolation error of the deliberately
// unchanged quadratic IA residual.
//
// Parameters:
//   model - immutable physical model, borrowed during construction
//   parameters - IA coefficients shared by every triplet
//   ntriplet - number of ordered source triplets
//   bins - [ntriplet,3], ordered source legs
//   settings - interpolation settings shared by every grid
//   out - [ntriplet], receives one owned grid per triplet
//
// Returns:
//   Nothing; the caller owns the ntriplet grids in out.
// ---------------------------------------------------------------------------
static void create_many_grids(
  const physics_model_3pcf* model, // immutable physical model, borrowed
  const physics_ia_3pcf* parameters, // IA coefficients shared by every triplet
  const int ntriplet, // number of ordered source triplets
  const int* bins, // [ntriplet,3], ordered source legs
  const physics_grid_settings_3pcf* settings, // shared by every grid
  physics_grid_3pcf** out, // [ntriplet], receives one owned grid each
  const int aperture_only // release projected tables after each b_L fill
)
{
  if (!(model
        && parameters
        && bins
        && out
        && ntriplet > 0)) {
    log_fatal("physics_grid_3pcf: missing batch grid inputs");
    exit(1);
  }
  if (!(NULL != settings)) {
    log_fatal("physics_grid_3pcf: missing batch grid settings");
    exit(1);
  }
  if (!((0 == parameters->operator_component
         && -1 == parameters->intrinsic_legs)
        || settings->signed_baseline)) {
    log_fatal("physics_grid_3pcf: component grids require signed_baseline=1 "
      "for common GGG scaling");
    exit(1);
  }

  physics_projection_3pcf** projections = calloc1d_generic(
    (size_t)ntriplet, sizeof(*projections));

  // Pure NLA omits the residual entirely, including any scale table.
  const int has_residual = 0.0 != parameters->a2
    || 0.0 != parameters->bta || 0.0 != parameters->ct;
  const int scaled_residual = settings->residual_scaling && has_residual;
  const int needs_gravity = settings->signed_baseline || scaled_residual;

  physics_projection_3pcf** gravity_projections = NULL;
  if (needs_gravity) {
    gravity_projections = calloc1d_generic((size_t)ntriplet,
      sizeof(*gravity_projections));
  }

  // Only the intrinsic-shape coefficients change for the denominator;
  // the header explains why this gravity-only companion stays at DMO.
  physics_ia_3pcf gravity_parameters = *parameters;
  gravity_parameters.a1 = 0.0;
  gravity_parameters.a2 = 0.0;
  gravity_parameters.bta = 0.0;
  gravity_parameters.ct = 0.0;
  gravity_parameters.operator_component = 0;
  gravity_parameters.intrinsic_legs = -1;
  gravity_parameters.feedback_amplitude = 0.0;

  for (int triplet=0; triplet<ntriplet; triplet++) {
    out[triplet] = allocate_grid(settings, has_residual);
    physics_grid_3pcf* grid = out[triplet];
    const double* window = physics_window_samples_3pcf(model, &grid->nwindow);
    if (grid->nwindow > 0) {
      grid->window = calloc1d(grid->nwindow);
      memcpy(grid->window, window, (size_t)grid->nwindow*sizeof(double));
    }
    projections[triplet] = physics_projector_create_3pcf(model, parameters,
      bins + (size_t)triplet*3);
    if (needs_gravity) {
      gravity_projections[triplet] = physics_projector_create_3pcf(model,
        &gravity_parameters, bins + (size_t)triplet*3);
    }
  }

  // Validate common model/IA once and copy radial weights into contiguous
  // triplet lanes. The batch borrows the first projector until destruction
  // below; workers neither allocate nor modify any shared preparation.
  physics_projection_batch_3pcf* batch = physics_projection_batch_create_3pcf(
    ntriplet, projections);
  physics_projection_batch_3pcf* gravity_batch = NULL;
  if (needs_gravity) {
    gravity_batch = physics_projection_batch_create_3pcf(ntriplet,
      gravity_projections);
  }

  const physics_grid_3pcf* first = out[0];

  // Every cell on one axis uses the same exponential. Prepare those
  // exact values once; retain all subsequent triangle-side operations.
  // These arrays belong to this call and remain read-only for workers.
  double* radii = calloc1d(first->nr);
  double* ratios = calloc1d(first->nu);
  for (int index=0; index<first->nr; index++) {
    radii[index] = exp(first->log_r[index]);
  }
  for (int index=0; index<first->nu; index++) {
    ratios[index] = exp(first->log_u[index]);
  }

  double* perimeters = NULL;
  if (has_residual) {
    perimeters = calloc1d(first->np);
    for (int index=0; index<first->np; index++) {
      perimeters[index] = exp(first->log_p[index]);
    }
  }

  const size_t nbaseline = grid_product(first->nr, first->nu, first->nv);
  const size_t nresidual = has_residual
    ? grid_product(first->np, first->npu, first->npu) : 0;
  const int nscale = scaled_residual ? first->np : 0;

  // Keep the original positive values only during coarse preparation.
  // All shape nodes at one perimeter divide by the same value, without
  // repeating an exponential or a line-of-sight integral for each shape.
  if (!(!scaled_residual
        || grid_product(nscale, ntriplet, 1) <= INT_MAX)) {
    log_fatal("physics_grid_3pcf: residual scale table exceeds the core "
      "allocator count");
    exit(1);
  }
  double* scales = scaled_residual
    ? calloc1d((int)grid_product(nscale, ntriplet, 1)) : NULL;

  // Every worker owns one geometry point and an ntriplet scratch
  // vector. The batch shares the physical bispectrum and IA vertices at
  // each redshift before the source-weight contraction, so memory grows
  // with the number of output tables, not with ntriplet times the
  // line-of-sight nodes times all sampled triangle geometries.
  size_t worker_stride;
  const size_t scratch_count = settings->signed_baseline
    ? 2*(size_t)ntriplet : (size_t)ntriplet;
  double* scratch = worker_storage(scratch_count, &worker_stride);
  const int nlos = physics_radial_count_3pcf(model);
  size_t leg_stride = 0;
  double* leg_storage = nresidual
    ? worker_storage(grid_product(first->npu, nlos, 1),
      &leg_stride) : NULL;
  int failed = 0;

  #pragma omp parallel if(!omp_in_parallel())
  {
    double* values = scratch + (size_t)omp_get_thread_num()*worker_stride;
    double* gravity = settings->signed_baseline
      ? values + (size_t)ntriplet : NULL;
    double* leg_table = leg_storage
      ? leg_storage + (size_t)omp_get_thread_num()*leg_stride : NULL;

    // Fill the sorted RUV baseline. One iteration owns one (r,u,v)
    // cell: it decodes the flattened index into the three axis indices
    // and rebuilds the sorted sides by inverting the definitions of u
    // and v,
    //
    //   largest = r (1 + u v),   middle = r,   smallest = r u.
    //
    // It then evaluates the batch there, so one line-of-sight pass
    // serves every triplet's table at that cell.
    #pragma omp for schedule(static)
    for (size_t index=0; index<nbaseline; index++) {
      const int iv = index%(size_t)first->nv;
      const int iu = (index/(size_t)first->nv)%(size_t)first->nu;
      const int ir = index/((size_t)first->nv*first->nu);
      const double radius = radii[ir];
      const double ratio = ratios[iu];

      // Sides ordered largest, middle, smallest; component 1 selects
      // the NLA baseline and puv_extension 0 keeps the triangle guard.
      physics_projection_batch_evaluate_3pcf(batch,
        radius*(1.0 + ratio*first->v[iv]), radius, radius*ratio, 1, 0,
        values);

      if (settings->signed_baseline) {
        // The same cell for the gravity-only denominator batch, with
        // the same component and extension arguments. Both batches were
        // prepared before workers began, share their own line-of-sight
        // physics across all source triplets, and write only their
        // separate private outputs.
        physics_projection_batch_evaluate_3pcf(gravity_batch,
          radius*(1.0 + ratio*first->v[iv]), radius, radius*ratio, 1, 0,
          gravity);
        for (int triplet=0; triplet<ntriplet; triplet++) {
          if (!(gravity[triplet] > 0.0
                && isfinite(gravity[triplet])
                && isfinite(values[triplet]))) {
            #pragma omp atomic write
            failed = 1;
            continue;
          }
          const double signed_ratio = values[triplet]/gravity[triplet];
          if (!(isfinite(signed_ratio))) {
            #pragma omp atomic write
            failed = 1;
            continue;
          }
          out[triplet]->log_baseline[index] = log(gravity[triplet]);
          out[triplet]->baseline_ratio[index] = signed_ratio;
        }
      } else {
        for (int triplet=0; triplet<ntriplet; triplet++) {
          if (!(values[triplet] > 0.0
                && isfinite(values[triplet]))) {
            #pragma omp atomic write
            failed = 1;
            continue;
          }
          out[triplet]->log_baseline[index] = log(values[triplet]);
        }
      }
    }

    // Tabulate the optional residual scale. One iteration owns one
    // perimeter node and evaluates the gravity-only batch on the
    // equilateral triangle with side p/3 (component 1 with
    // puv_extension 0 reads plain projected GGG there). The log of
    // each value becomes the stored scale table, and the positive
    // values stay in scales for the shape loop's division below.
    #pragma omp for schedule(static)
    for (int ip=0; ip<nscale; ip++) {
      const double side = perimeters[ip]/3.0;
      physics_projection_batch_evaluate_3pcf(gravity_batch,
        side, side, side, 1, 0, values);
      for (int triplet=0; triplet<ntriplet; triplet++) {
        if (!(values[triplet] > 0.0
              && isfinite(values[triplet]))) {
          #pragma omp atomic write
          failed = 1;
          scales[(size_t)ip*ntriplet + triplet] = 1.0;
          continue;
        }
        scales[(size_t)ip*ntriplet + triplet] = values[triplet];
        out[triplet]->log_residual_scale[ip] = log(values[triplet]);
      }
    }

    // Fill the PUV residual. One worker iteration owns a perimeter
    // slice; its table reuses each first/second leg at every radial node.
    // The inner loops keep ell1 = p*u, ell2 = p*v, ell3 = p*(1-u-v)
    // in their original arithmetic order. The preceding work-sharing
    // barrier completes every scale before a slice reads it.
    #pragma omp for schedule(static)
    for (int ip=0; ip<(nresidual ? first->np : 0); ip++) {
      const double perimeter = perimeters[ip];
      physics_projection_batch_prepare_puv_legs_3pcf(batch,
        perimeter, first->pu, first->npu, leg_table);
      for (int iu=0; iu<first->npu; iu++) {
        const double side1 = perimeter*first->pu[iu];
        const double* first_power = leg_table
          + (size_t)iu*nlos;
        for (int iv=0; iv<first->npu; iv++) {
          const size_t index = ((size_t)ip*first->npu + iu)*first->npu
            + iv;
          const double side2 = perimeter*first->pu[iv];
          const double side3 = perimeter
            *(1.0 - first->pu[iu] - first->pu[iv]);
          const double* second_power = leg_table
            + (size_t)iv*nlos;

          // The rectangular continuation and the side expressions are
          // identical to the direct evaluator. Only the first two P(k)
          // reads come from this perimeter's worker-owned table.
          physics_projection_batch_evaluate_puv_legs_3pcf(batch,
            side1, side2, side3, first_power, second_power, values);
          for (int triplet=0; triplet<ntriplet; triplet++) {
            if (!(isfinite(values[triplet]))) {
              #pragma omp atomic write
              failed = 1;
              continue;
            }
            const double residual = scaled_residual
              ? values[triplet]/scales[(size_t)ip*ntriplet + triplet]
              : values[triplet];
            if (!(isfinite(residual))) {
              #pragma omp atomic write
              failed = 1;
              continue;
            }
            out[triplet]->residual[index] = residual;
          }
        }
      }
    }
  }

  if (failed) {
    log_fatal(
        "physics_grid_3pcf: projected baseline or residual is not representable");
    exit(1);
  }

  free(leg_storage);
  free(scratch);
  free(radii);
  free(ratios);
  free(perimeters);
  free(scales);
  physics_projection_batch_destroy_3pcf(batch);
  physics_projection_batch_destroy_3pcf(gravity_batch);

  for (int triplet=0; triplet<ntriplet; triplet++) {
    physics_projector_destroy_3pcf(projections[triplet]);
    if (needs_gravity) {
      physics_projector_destroy_3pcf(gravity_projections[triplet]);
    }
    finish_grid(out[triplet]);
    if (aperture_only) {
      // A prepared aperture query reads b_L, its axes and the pixel
      // window only. These four projected tables are no longer read
      // after this triplet's multipoles have been completed.
      free(out[triplet]->log_baseline);
      free(out[triplet]->baseline_ratio);
      free(out[triplet]->residual);
      free(out[triplet]->log_residual_scale);
      out[triplet]->log_baseline = NULL;
      out[triplet]->baseline_ratio = NULL;
      out[triplet]->residual = NULL;
      out[triplet]->log_residual_scale = NULL;
    }
  }

  free(projections);
  free(gravity_projections);
}


// The general constructor retains projected tables for direct queries,
// notebook owners and component diagnostics.
void physics_grid_create_many_3pcf(
    const physics_model_3pcf* model,             // immutable physical model, borrowed
    const physics_ia_3pcf* parameters,           // IA coefficients shared by every triplet
    const int ntriplet,                          // number of ordered source triplets
    const int* bins,                             // [ntriplet,3], ordered source legs
    const physics_grid_settings_3pcf* settings,  // shared by every grid
    physics_grid_3pcf** out                      // caller owns ntriplet returned objects
  )
{
  create_many_grids(model, parameters, ntriplet, bins, settings, out, 0);
}


// The aperture transform consumes only finished b_L tables. The common
// batched LOS fill remains unchanged; finish and release proceed serially
// so at most one triplet's dense projected tables remain live at a time.
void physics_grid_create_many_aperture_3pcf(
    const physics_model_3pcf* model,             // immutable physical model, borrowed
    const physics_ia_3pcf* parameters,           // IA shared by all triplets
    const int ntriplet,                          // number of ordered source triplets
    const int* bins,                             // [ntriplet,3], ordered source legs
    const physics_grid_settings_3pcf* settings,  // must prepare multipoles
    physics_grid_3pcf** out                      // caller owns ntriplet returned objects
  )
{
  if (!(NULL != settings && settings->prepare_multipoles)) {
    log_fatal("physics_grid_3pcf: aperture-only grids require b_L");
    exit(1);
  }
  create_many_grids(model, parameters, ntriplet, bins, settings, out, 1);
}


// Create a single grid through the batched path with ntriplet = 1.
physics_grid_3pcf* physics_grid_create_3pcf(
  const physics_model_3pcf* model, // immutable physical model, borrowed
  const physics_ia_3pcf* parameters, // IA coefficients of this triplet
  const int* bins, // [3], ordered source legs
  const physics_grid_settings_3pcf* settings // interpolation settings
)
{
  physics_grid_3pcf* grid;
  physics_grid_create_many_3pcf(model, parameters, 1, bins, settings, &grid);
  return grid;
}



// ============================================================================
// [SECTION] QUERY MACHINERY
// ============================================================================

// Adapt a prepared grid to the shared aperture integrator's callback:
// read the total projected B and apply the pixel window at all three
// sides, exactly as the direct reference provider does.
static double grid_aperture_reader(
  const void* context, // the prepared physics_grid_3pcf
  const double ell1, // first triangle side, Fourier multipole
  const double ell2, // second triangle side
  const double ell3 // closing third side
)
{
  const physics_grid_3pcf* grid = context;
  double value = physics_grid_projected_3pcf(grid, ell1, ell2, ell3, 0);

  if (grid->nwindow > 0) {
    value *= physics_window_value_3pcf(grid->nwindow, grid->window, ell1)
      *physics_window_value_3pcf(grid->nwindow, grid->window, ell2)
      *physics_window_value_3pcf(grid->nwindow, grid->window, ell3);
  }

  return value;
}


// The full compensated-filter aperture statistic with this grid
// standing in for the direct bispectrum provider. The shared
// integrator physics_aperture_integrate_3pcf owns the quadrature
// measure and the filter convention, so a grid result and the direct
// reference differ by interpolation error alone; this route never
// touches the b_L table.
void physics_grid_aperture_full_3pcf(
  const physics_grid_3pcf* grid, // prepared tables replacing direct B
  const int nell, // quadrature nodes on each Fourier leg
  const double* ell, // [nell], increasing leg-magnitude nodes
  const double* dell, // [nell], leg-magnitude quadrature weights
  const int nphi, // quadrature nodes in the angle between the legs
  const double* phi, // [nphi], angles between the two legs, radians
  const double* dphi, // [nphi], angular quadrature weights
  const int nfilter, // number of aperture filter triples
  const double* filters, // [nfilter,3], radii for the ordered legs
  double* out // [nfilter], one aperture value per filter triple
)
{
  physics_aperture_integrate_3pcf(grid, grid_aperture_reader,
    nell, ell, dell, nphi, phi, dphi, nfilter, filters, out);
}


// Release a grid and every array it owns. A NULL grid does nothing,
// so callers may destroy unconditionally. The grid copied its pixel
// window at creation, so destruction never reaches back into the
// model.
void physics_grid_destroy_3pcf(
  physics_grid_3pcf* grid // owned grid; NULL is allowed
)
{
  if (NULL == grid) {
    return;
  }

  free(grid->log_r);
  free(grid->log_u);
  free(grid->v);
  free(grid->log_p);
  free(grid->pu);
  free(grid->shape_coordinate);
  free(grid->log_ell);
  free(grid->log_psi);
  free(grid->psi_coordinate);
  free(grid->mu);
  free(grid->log_baseline);
  free(grid->baseline_ratio);
  free(grid->residual);
  free(grid->log_residual_scale);
  free(grid->multipoles);
  free(grid->window);
  free(grid);
}


// ---------------------------------------------------------------------------
// Prepare the interpolation geometry for one fixed array of output
// Fourier multipoles. For every ordered leg pair (ell1,ell2) the
// evaluation reads the b_L table at the magnitude coordinate
// log(sqrt(ell1^2 + ell2^2)) and at the angular coordinate of the
// folded opening angle.
//
// This routine computes those transforms, the chart choice, the
// flattened lower-left cell and the four bilinear corner weights once,
// so the per-component evaluation later contains neither a logarithm
// nor a binary search nor repeated index arithmetic.
//
// The query owns copies of the complete interpolation axes instead of
// borrowing the grid; the header declares the matching rules that let
// one query serve many physical grids with identical geometry.
//
// Parameters:
//   grid - prepared b_L grid defining the interpolation geometry
//   nell - number of requested Fourier values on each ordered leg
//   ell - [nell], positive multipoles; copied, never kept by pointer
//
// Returns:
//   An owned query object; the caller destroys it.
// ---------------------------------------------------------------------------
physics_grid_query_3pcf* physics_grid_query_create_3pcf(
  const physics_grid_3pcf* grid, // prepared interpolation axes and L cutoff
  const int nell, // requested Fourier values per leg
  const double* ell // [nell], copied here and never kept by pointer
)
{
  if (!(grid
        && ell
        && nell > 0)) {
    log_fatal("physics_grid_3pcf: invalid multipole query geometry");
    exit(1);
  }
  if (!(grid->settings.prepare_multipoles
        && grid->multipoles)) {
    log_fatal("physics_grid_3pcf: this grid omitted b_L; recreate with "
      "prepare_multipoles=1");
    exit(1);
  }
  const int lmax = grid->settings.lmax;
  if (!(lmax >= 0
        && lmax < INT_MAX
        && grid->nell >= 2
        && grid->npsi >= 2
        && grid->log_ell
        && grid->log_psi
        && grid->psi_coordinate)) {
    log_fatal("physics_grid_3pcf: invalid prepared multipole axes");
    exit(1);
  }

  const size_t output_count = grid_product(lmax + 1, nell, nell);
  if (!(output_count <= SIZE_MAX/sizeof(double))) {
    log_fatal("physics_grid_3pcf: multipole query output size overflows");
    exit(1);
  }
  const size_t npoint = grid_product(1, nell, nell);
  if (!(npoint <= (size_t)INT_MAX/4)) {
    log_fatal("physics_grid_3pcf: multipole query weight count overflows");
    exit(1);
  }

  for (int index=0; index<nell; index++) {
    if (!(isfinite(ell[index])
          && ell[index] > 0.0)) {
      log_fatal("physics_grid_3pcf: invalid Fourier multipole");
      exit(1);
    }
  }

  physics_grid_query_3pcf* query = calloc1d_generic(1, sizeof(*query));

  query->nell = nell;
  query->ell = calloc1d(nell);
  memcpy(query->ell, ell, (size_t)nell*sizeof(double));
  query->grid_nell = grid->nell;
  query->grid_npsi = grid->npsi;
  query->lmax = lmax;
  query->reference_mode = grid->settings.reference_mode;
  query->psi_scale = grid->settings.psi_scale;
  query->log_ell = calloc1d(grid->nell);
  query->log_psi = calloc1d(grid->npsi);
  query->psi_coordinate = calloc1d(grid->npsi);
  memcpy(query->log_ell, grid->log_ell, (size_t)grid->nell*sizeof(double));
  memcpy(query->log_psi, grid->log_psi, (size_t)grid->npsi*sizeof(double));
  memcpy(query->psi_coordinate, grid->psi_coordinate,
    (size_t)grid->npsi*sizeof(double));

  query->charts = malloc1d_int((int)npoint);
  memset(query->charts, 0, sizeof(int)*npoint);
  query->cells = calloc1d_generic(npoint, sizeof(size_t));
  query->fractions = calloc1d((int)(4*npoint));
  int* charts = query->charts;
  size_t* cells = query->cells;
  double* fractions = query->fractions;

  // Every Legendre degree and both physical components share this
  // geometry, so the loop computes it once. One iteration owns one
  // ordered pair (first,second) and writes only that pair's chart,
  // cell and four weights; sharing the read-only axes across workers
  // changes neither the coordinates nor their rounding.
  #pragma omp parallel for collapse(2) if(!omp_in_parallel()) schedule(static)
  for (int first=0; first<nell; first++) {
    for (int second=0; second<nell; second++) {
      // The file head's two charts split at the fold: chart 1 is the
      // PSI = pi/2 - small_angle chart, which an ordered pair enters
      // exactly when its second leg exceeds its first.
      const int chart = ell[second] > ell[first] ? 1 : 0;
      const double small = atan2(fmin(ell[first], ell[second]),
        fmax(ell[first], ell[second]));
      const double x = corrected_coordinate(log(hypot(ell[first], ell[second])),
        grid->log_ell[0], grid->log_ell[grid->nell - 1],
        grid->settings.reference_mode);
      const double psi_scale = grid->settings.reference_mode
        ? 0.0 : grid->settings.psi_scale;
      const double y = corrected_coordinate(
        psi_grid_coordinate(small, psi_scale), grid->psi_coordinate[0],
        grid->psi_coordinate[grid->npsi - 1], grid->settings.reference_mode);
      const int ix = grid_interval(grid->log_ell, grid->nell, x,
        !grid->settings.reference_mode);
      const int iy = grid_interval(grid->psi_coordinate, grid->npsi, y,
        !grid->settings.reference_mode);
      const double fraction_x = (x - grid->log_ell[ix])
        /(grid->log_ell[ix + 1] - grid->log_ell[ix]);
      const double fraction_y = (y - grid->psi_coordinate[iy])
        /(grid->psi_coordinate[iy + 1] - grid->psi_coordinate[iy]);

      const size_t point = (size_t)first*nell + second;
      charts[point] = chart;
      cells[point] = (size_t)ix*grid->npsi + iy;
      fractions[point*4] = (1.0 - fraction_x)*(1.0 - fraction_y);
      fractions[point*4 + 1] = (1.0 - fraction_x)*fraction_y;
      fractions[point*4 + 2] = fraction_x*(1.0 - fraction_y);
      fractions[point*4 + 3] = fraction_x*fraction_y;
    }
  }

  return query;
}


// Decide whether a query's stored geometry matches a grid exactly.
// The first group compares sizes, the Legendre cutoff and the chart
// switches; the memcmp block then compares every axis value byte for
// byte.
//
// Physical values are deliberately not a key: a query exists to serve
// many physical grids of identical geometry. Any mismatch, or any NULL
// or b_L-less input, returns zero rather than aborting, so a caller can
// probe before it commits to an evaluation.
int physics_grid_query_matches_3pcf(
  const physics_grid_query_3pcf* query, // complete immutable geometry key
  const physics_grid_3pcf* grid // physical values are deliberately not a key
)
{
  if (!query || !grid || !grid->settings.prepare_multipoles
      || !grid->multipoles || !grid->log_ell || !grid->log_psi
      || !grid->psi_coordinate
      || query->grid_nell != grid->nell || query->grid_npsi != grid->npsi
      || query->lmax != grid->settings.lmax
      || query->reference_mode != grid->settings.reference_mode
      || query->psi_scale != grid->settings.psi_scale) {
    return 0;
  }

  // The constructor checked these sizes before copying the arrays.
  // Exact byte comparison includes every interior axis value and
  // distinguishes signed zero. The query's own ell coordinates cannot
  // change after construction.
  return 0 == memcmp(query->log_ell, grid->log_ell,
      (size_t)query->grid_nell*sizeof(double))
    && 0 == memcmp(query->log_psi, grid->log_psi,
      (size_t)query->grid_npsi*sizeof(double))
    && 0 == memcmp(query->psi_coordinate, grid->psi_coordinate,
      (size_t)query->grid_npsi*sizeof(double));
}


// The fixed per-leg output size of a query, for sizing caller buffers.
int physics_grid_query_nell_3pcf(
  const physics_grid_query_3pcf* query // fixed output Fourier size
)
{
  if (!(NULL != query)) {
    log_fatal("physics_grid_3pcf: missing multipole query geometry");
    exit(1);
  }

  return query->nell;
}


// The largest Legendre degree a query evaluates; its output rows run
// over L = 0..lmax.
int physics_grid_query_lmax_3pcf(
  const physics_grid_query_3pcf* query // fixed maximum Legendre degree
)
{
  if (!(NULL != query)) {
    log_fatal("physics_grid_3pcf: missing multipole query geometry");
    exit(1);
  }

  return query->lmax;
}


// ---------------------------------------------------------------------------
// Evaluate the prepared b_L interpolation for one component on a
// matching physical grid. Each output element is a four-corner
// bilinear read of one stored multipole plane,
//
//   out[L,i,j] = sum over corners of weight[i,j,corner]
//                * b_L(chart[i,j], cell[i,j] + corner offset),
//
// summed over the baseline and residual parts that the component
// selects; the total adds both. The geometry - charts, cells, weights
// - comes from the query, and the physical values come from the grid,
// whose axes must match the query's exactly.
//
// The pixel window splits across the stages: the stored table already
// carries W3, the window at the closing side, inside the mu integral,
// and the leg windows W1 and W2 multiply the output after
// interpolation, so the interpolation stencil cannot leak smoothed
// values across the window's hard upper cutoff.
//
// Parameters:
//   query - immutable interpolation geometry for one fixed ell array
//   grid - matching axes, current physical multipoles
//   component - total=0, NLA baseline=1, residual IA=2
//   out - [lmax+1,nell,nell]; must not overlap grid or query storage
//
// Returns:
//   Nothing; out holds b_L at every ordered (ell1,ell2) pair.
// ---------------------------------------------------------------------------
void physics_grid_query_evaluate_3pcf(
  const physics_grid_query_3pcf* query, // immutable geometric interpolation map
  const physics_grid_3pcf* grid, // matching axes, fresh physical multipoles
  const int component, // total=0, NLA baseline=1, residual IA=2
  double* out // [lmax+1,nell,nell], independent writable output
)
{
  if (!(query
        && grid
        && out
        && component >= 0
        && component <= 2)) {
    log_fatal("physics_grid_3pcf: invalid prepared multipole query");
    exit(1);
  }
  if (!(physics_grid_query_matches_3pcf(query, grid))) {
    log_fatal("physics_grid_3pcf: multipole query axes differ; recreate the "
      "query for this grid");
    exit(1);
  }

  const int nell = query->nell;
  const int lmax = query->lmax;
  const int* charts = query->charts;
  const size_t* cells = query->cells;
  const double* fractions = query->fractions;
  // Use +0.0 for an absent residual in both loops below. Adding +0.0
  // to a baseline result of -0.0 yields +0.0, matching the former
  // calloc-zeroed residual plane bit for bit.
  const size_t plane = (size_t)grid->nell*grid->npsi;
  const size_t offsets[4] = {0, 1, (size_t)grid->npsi,
    (size_t)grid->npsi + 1};

  // One iteration owns one (L,ell1) output row and walks the ell2
  // entries two at a time. The vector lanes hold adjacent ell2 outputs
  // of that same row: both lanes run the identical four-corner bilinear
  // sum, each with its own prepared cell and weights.
  //
  // The lanes never interact until the paired results store into the
  // contiguous row. Workers write disjoint rows, so the loop shares
  // nothing.
  #pragma omp parallel for collapse(2) if(!omp_in_parallel()) schedule(static)
  for (int order=0; order<=lmax; order++) {
    for (int first=0; first<nell; first++) {
      double* restrict output = out + ((size_t)order*nell + first)*nell;
      const double* restrict tables = grid->multipoles;
      int second = 0;

      // scalar: for one pair index p
      // (one ordered (ell1,ell2) pair):
      //
      //   double sum = 0.0;
      //   for (each part the component selects)
      //     for (int corner=0; corner<4; corner++)
      //       sum += fractions[p*4 + corner]
      //               *tables[base(part,p) + offsets[corner]];
      //   output[second] = sum;
      //
      // The vector loop evaluates this for pairs p and p + 1 at once:
      // lane 0 (low) accumulates the output at ell2[second] and lane 1
      // (high) the output at ell2[second+1].
      for (; second + 1<nell; second += 2) {
        const size_t point = (size_t)first*nell + second;
        // Zero both running sums; each lane accumulates its own output element.
        v2d sum = simde_mm_setzero_pd();
        for (int part=0; part<2; part++) {
          if ((1 == component &&
              1 == part) ||
              (2 == component &&
              0 == part)) {
            continue;
          }
          const int zero_residual = 1 == part && !grid->has_residual;
          const size_t plane0 = 0 == part ? 0 : 1 + charts[point];
          const size_t plane1 = 0 == part ? 0 : 1 + charts[point + 1];
          const size_t base0 = (plane0*(lmax + 1) + order)*plane
            + cells[point];
          const size_t base1 = (plane1*(lmax + 1) + order)*plane
            + cells[point + 1];
          for (int corner=0; corner<4; corner++) {
            // On a pure-NLA grid the absent residual substitutes 0.0
            // in both lanes instead of reading a residual plane.
            // Gather the same corner for the two prepared cells.
            // simde_mm_set_pd(high, low) places its first argument in
            // the high lane: the high lane holds the ell2[second+1]
            // cell's value tables[base1 + ...] and the low lane the
            // ell2[second] cell's value tables[base0 + ...].
            const v2d values = simde_mm_set_pd(
              zero_residual ? 0.0
                : tables[base1 + offsets[corner]],
              zero_residual ? 0.0
                : tables[base0 + offsets[corner]]);
            // The matching corner weights in the same lane order: the
            // high lane takes fractions[(point+1)*4 + corner] and the
            // low lane fractions[point*4 + corner].
            const v2d weights = simde_mm_set_pd(
              fractions[(point + 1)*4 + corner], fractions[point*4 + corner]);
            // Multiply lane by lane: one corner's bilinear
            // contribution, weight times table value, for each output.
            const v2d term = simde_mm_mul_pd(weights, values);
            // Add into the running sums; both lanes keep the same
            // part-then-corner addition order as the scalar tail.
            sum = simde_mm_add_pd(sum, term);
          }
        }

        // Store the low lane to output[second] and the high lane to
        // output[second + 1], contiguous in the C-order row; storeu
        // needs no vector-aligned address.
        simde_mm_storeu_pd(output + second, sum);
      }

      if (second < nell) {
        const size_t point = (size_t)first*nell + second;
        double sum = 0.0;
        for (int part=0; part<2; part++) {
          if ((1 == component &&
              1 == part) ||
              (2 == component &&
              0 == part)) {
            continue;
          }
          const int zero_residual = 1 == part && !grid->has_residual;
          const size_t stored_plane = 0 == part ? 0 : 1 + charts[point];
          const size_t base = (stored_plane*(lmax + 1) + order)*plane
            + cells[point];
          for (int corner=0; corner<4; corner++) {
            // Round the product before the addition, as the vector
            // lanes do (volatile; see the note at v2d); strict
            // floating-point flags alone do not forbid the fusion.
            // Otherwise a query with one more ell value would change
            // earlier outputs when a scalar tail becomes a vector lane.
            volatile double term =
              fractions[point*4 + corner]
                *(zero_residual ? 0.0
                  : tables[base + offsets[corner]]);
            sum += term;
          }
        }
        output[second] = sum;
      }

      if (grid->nwindow > 0) {
        // The leg windows W1 and W2 sit outside the mu integral, so
        // they multiply the output only after the b_L interpolation;
        // the header explains why the stencil must not cross the
        // window's hard upper cutoff. The table already carries W3.
        const double first_window = physics_window_value_3pcf(grid->nwindow,
          grid->window, query->ell[first]);
        for (int index=0; index<nell; index++) {
          output[index] *= first_window*physics_window_value_3pcf(grid->nwindow,
            grid->window, query->ell[index]);
        }
      }
    }
  }
}


// Release a query and every array it owns; NULL is allowed. A query
// never owns a physical grid, so destroying one leaves every grid it
// served untouched.
void physics_grid_query_destroy_3pcf(
  physics_grid_query_3pcf* query // owned geometry only, never a physical grid
)
{
  if (NULL == query) {
    return;
  }

  free(query->log_ell);
  free(query->log_psi);
  free(query->psi_coordinate);
  free(query->charts);
  free(query->cells);
  free(query->fractions);
  free(query->ell);
  free(query);
}


// A one-shot convenience: build the query, evaluate it and destroy it.
// A repeated caller owns one query object instead and reuses it across
// physical grids; evaluate runs the same exact matching check either
// way.
void physics_grid_multipoles_3pcf(
  const physics_grid_3pcf* grid, // prepared b_L grid
  const int nell, // requested Fourier values on each ordered leg
  const double* ell, // [nell], positive multipoles
  const int component, // total=0, NLA baseline=1, residual IA=2
  double* out // [lmax+1,nell,nell], as direct multipoles
)
{
  if (!(out
        && component >= 0
        && component <= 2)) {
    log_fatal("physics_grid_3pcf: invalid multipole table output or component");
    exit(1);
  }

  physics_grid_query_3pcf* query = physics_grid_query_create_3pcf(grid,
    nell, ell);
  physics_grid_query_evaluate_3pcf(query, grid, component, out);
  physics_grid_query_destroy_3pcf(query);
}


// Expose one actual interpolation axis for diagnostics and records;
// the header lists the axis numbering. The returned pointer borrows
// the grid's own array, so it stays valid exactly as long as the grid
// and must never be freed by the caller.
void physics_grid_axis_3pcf(
  const physics_grid_3pcf* grid, // prepared grid
  const int axis, // 0..7, in the order the header lists
  int* count, // out: node count of that axis
  const double** values // out: borrowed pointer to the axis nodes
)
{
  if (!(grid
        && axis >= 0
        && axis <= 7
        && count
        && values)) {
    log_fatal("physics_grid_3pcf: invalid grid-axis query");
    exit(1);
  }

  const int counts[8] = {grid->nr, grid->nu, grid->nv, grid->np, grid->npu,
    grid->nell, grid->npsi, grid->nmu};
  const double* axes[8] = {grid->log_r, grid->log_u, grid->v, grid->log_p,
    grid->pu, grid->log_ell, grid->log_psi, grid->mu};

  *count = counts[axis];
  *values = axes[axis];
}



// ============================================================================
// [SECTION] BARYONIC FEEDBACK AND SUPPLIED MATTER BISPECTRUM TABLES
// ============================================================================

// Baryonic feedback (gas cooling and the energetic outflows from active
// galactic nuclei and supernovae) moves matter around inside halos, so
// a hydrodynamical simulation predicts slightly different clustering
// than a dark-matter-only (DMO) simulation of the same cosmology.
//
// This section stores that difference as two response ratios:
//
//   R_P = P_hydro/P_DMO   (power spectrum response)
//   R_B = B_hydro/B_DMO   (bispectrum response)
//
// The two responses constrain different moments of the matter
// redistribution, so neither determines the other; the tables keep both
// as natural logarithms.
//
// A single amplitude A scales both responses,
//
//   R_X(A) = exp(A ln R_X),
//
// so A = 0 reproduces the DMO prediction and A = 1 the response pair
// the caller loaded. Interpolating in A between those anchors is a
// model assumption, not a new simulation calibration.
//
// The intrinsic alignment (IA) residual terms never read these tables;
// only their nonlinear-alignment baseline receives the feedback ratio.
//
// Preparation splits its independent spline lines across OpenMP workers
// and ends in one immutable response object. After creation, worker
// threads read uniform arrays through index arithmetic: no GSL calls,
// no allocations and no mutable state remain on the query path. Storage
// is flat and unpadded, in the row order the header documents.
struct feedback_3pcf {
  int count[4]; // dense node counts on the z, log(k)=log(r), log(u), v axes
  double lower[4]; // first coordinate on each axis
  double upper[4]; // final coordinate on each axis
  double inverse[4]; // one over the dense grid spacing on each axis
  double* power; // dense ln R_P [nz, nk], last index contiguous
  double* bispectrum; // dense ln R_B [nz, nk, nu, nv], last contiguous
  int clamp; // 0 refuses out-of-domain queries; 1 holds boundary values
};


// Multiply the node counts of the leading axes into one flat element
// count. The check inside the loop proves, one factor at a time, that
// the running product still fits the int element count the core
// allocator malloc1d takes, so no later allocation can silently
// truncate or wrap around.
//
// Parameters:
//   counts     - node count per axis [dimensions], each positive
//   dimensions - number of axes to multiply (2 or 4 in this file)
// Returns: the product of the counts, as a flat element count.
static size_t table_size(
  const int* counts, // node count per axis [dimensions], each positive
  const int dimensions // number of axes to multiply (2 or 4 here)
)
{
  size_t size = 1;

  for (int axis=0; axis<dimensions; axis++) {
    if (!(counts[axis] > 0
          && size <= (size_t)INT_MAX/(size_t)counts[axis])) {
      log_fatal("3pcf logarithmic table: dimensions overflow the core "
        "allocator count");
      exit(1);
    }
    size *= (size_t)counts[axis];
  }

  return size;
}


// ---------------------------------------------------------------------------
// Resample a logarithmic table onto a grid boost times denser.
//
// The query path uses multilinear interpolation, because linear
// weights are cheap and branch-free inside parallel workers. Linear
// interpolation on the loaded grid alone would lose the curvature of
// the tabulated function between nodes.
//
// This preparation recovers that curvature once, at creation: it runs a
// natural cubic spline through the loaded nodes and evaluates it on a
// grid with boost intervals per loaded interval, so the later linear
// reads follow the cubic shape.
//
// The resampling is a tensor product, taken one axis at a time. A
// line is the set of table entries that share every coordinate except
// the one on the current axis; cubic interpolation along each such
// independent line, axis after axis, defines the tensor-product
// result.
//
// Parameters:
//   source     - loaded logarithmic table, flat, last axis contiguous
//   counts     - loaded node count per axis [dimensions]
//   axes       - loaded coordinate array of each axis [dimensions]
//   dimensions - 2 for the power response, 4 for the bispectrum
//   boost      - dense intervals per loaded interval, at least 1
// Returns: a newly allocated dense table that the caller owns and
// frees; boost = 1 returns a finiteness-checked copy of the source.
// ---------------------------------------------------------------------------
static double* dense_table(
  const double* source, // logarithmic values, flat, last axis contiguous
  const int* counts, // loaded node count per axis [dimensions]
  const double* const* axes, // loaded coordinates of each axis [dimensions]
  const int dimensions, // 2 for the power response, 4 for bispectrum
  const int boost // dense intervals per loaded interval, >= 1
)
{
  // Copy only the dimensions entries that counts holds; current has
  // room for the largest table, the four-axis bispectrum.
  int current[4];
  memcpy(current, counts, (size_t)dimensions*sizeof(*current));
  const size_t size = table_size(current, dimensions);
  double* table = malloc1d((int)size);

  for (size_t index=0; index<size; index++) {
    if (!(isfinite(source[index]))) {
      log_fatal("3pcf logarithmic table: nonfinite input value");
      exit(1);
    }
    table[index] = source[index];
  }

  if (1 == boost) {
    return table;
  }

  // Loop overview: each pass densifies one axis while every other axis
  // keeps its current count. To reach every line of the current axis,
  // the pass views the flat table as [blocks][old_count][stride]:
  //
  //   stride = product of the counts of all later (faster-varying)
  //            axes, so the entries of one line sit stride apart
  //   blocks = product of the counts of all earlier axes; each block
  //            interleaves stride lines
  //
  // The two inner loops enumerate every (block, inner) pair, gather
  // that line into a contiguous buffer, spline it, and scatter the
  // dense result into the new table. The pass grows the axis count to
  // boost*(old_count - 1) + 1, and the next pass reads the denser table
  // as its input.
  //
  // Threading: inside one pass, every (block, inner) line reads only
  // the finished input table and writes only its own dense entries, so
  // the lines are shared among OpenMP workers with no locks.
  //
  // The passes depend on each other (pass a+1 reads what pass a wrote),
  // so each pass has its own parallel region, and the region's closing
  // barrier finishes every line before the table/dense swap publishes
  // the result. Each line runs the same serial arithmetic whichever
  // worker takes it, so the tables are bitwise independent of the
  // thread count.
#ifdef _OPENMP
  if (omp_in_parallel()) {
    log_fatal("3pcf logarithmic table: preparation requires a serial caller");
    exit(1);
  }
  const int workers = omp_get_max_threads();
#else
  const int workers = 1;
#endif
  for (int axis=0; axis<dimensions; axis++) {
    const int old_count = current[axis];
    const int new_count = boost*(old_count - 1) + 1;
    size_t stride = 1;
    for (int other=axis + 1; other<dimensions; other++) {
      stride *= (size_t)current[other];
    }
    const size_t old_size = table_size(current, dimensions);
    const size_t blocks = old_size/((size_t)old_count*stride);
    current[axis] = new_count;

    double* dense = malloc1d((int)table_size(current, dimensions));

    // The spline reads this axis as the ideal uniform grid between its
    // endpoints, so one spacing h serves every interval of every line.
    const double h = (axes[axis][old_count - 1] - axes[axis][0])
      /(old_count - 1);

    // Every line uses the same knots and offsets. Prepare both before
    // workers start so no spline solve allocates memory in the team.
    double* factor = malloc1d(old_count);
    spline_factors_3pcf(old_count, factor);
    double* offsets = malloc1d(boost);
    for (int step=1; step<boost; step++) {
      offsets[step] = step*h/boost;
    }
    int nonfinite = 0;

    // Each worker writes four separate spline lines. Padding keeps
    // neighboring workers from writing the same cache line.
    const size_t slot = ((size_t)old_count + 7)/8*8;
    if (slot > (size_t)INT_MAX/4/(size_t)workers) {
      log_fatal("3pcf logarithmic table: scratch dimensions overflow");
      exit(1);
    }
    double* scratch = malloc1d((int)(slot*4*(size_t)workers));
    #pragma omp parallel reduction(|:nonfinite)
    {
      int worker = 0;
#ifdef _OPENMP
      worker = omp_get_thread_num();
#endif
      double* line = scratch + (size_t)worker*4*slot;
      double* c = line + slot; // c_q = S''(x_q)/2
      double* b = c + slot;
      double* d = b + slot;
      const double* restrict input = table; // finished previous pass
      double* restrict output = dense; // this pass, disjoint lines

      // collapse(2) with a static schedule hands each worker one
      // contiguous run of (block, inner) pairs. Neighbouring inner lines
      // interleave in memory, so contiguous runs keep most cache lines
      // with a single writer.
      #pragma omp for collapse(2) schedule(static)
      for (size_t block=0; block<blocks; block++) {
        for (size_t inner=0; inner<stride; inner++) {
          for (int node=0; node<old_count; node++) {
            line[node] = input[(block*old_count + node)*stride + inner];
          }

          // Natural cubic spline through this line, in the same form as
          // spline2d_upsample_uniform (basics.c). The uniform solver
          // returns c_q, half the curvature at loaded node q. On interval
          // q the cubic is
          //
          //   S(x_q + del) = y_q + b_q del + c_q del^2 + d_q del^3,
          //
          // where b_q makes it reach y_{q+1} at the right node and d_q
          // makes the curvature change linearly from 2 c_q to 2 c_{q+1}.
          spline_line_3pcf(line, old_count, h, factor, c);
          for (int q=0; q<old_count - 1; q++) {
            b[q] = (line[q + 1] - line[q])/h - h*(c[q + 1] + 2.0*c[q])/3.0;
            d[q] = (c[q + 1] - c[q])/(3.0*h);
          }

          for (int node=0; node<new_count; node++) {
            // A dense node that falls on a loaded node copies that value
            // exactly, endpoints included: densifying never moves the
            // loaded data.
            double value;
            if (0 == node%boost) {
              value = line[node/boost];
            } else {
              // Each loaded interval holds boost dense steps, so this
              // node's interval is the integer quotient node/boost and its
              // offset inside that interval is (node % boost) h/boost:
              // arithmetic only, no search.
              //
              // Horner's scheme evaluates the cubic in the nested form
              // y + del*(b + del*(c + del*d)): three multiplications
              // and no explicit powers.
              const int q = node/boost;
              const double del = offsets[node%boost];
              value = line[q] + del*(b[q] + del*(c[q] + del*d[q])); // Horner
            }
            if (!isfinite(value)) {
              nonfinite = 1;
            }
            output[(block*new_count + node)*stride + inner] = value;
          }
        }
      }

    }
    free(scratch);
    free(offsets);
    free(factor);
    if (nonfinite) {
      log_fatal("3pcf logarithmic table: nonfinite prepared value");
      exit(1);
    }
    free(table);
    table = dense;
  }

  return table;
}


// prepare_axes validates the uniform coordinates and derives the
// per-axis constants (dense count, first and last coordinate, inverse
// spacing) that turn each later query into pure arithmetic.
//
// The paired response ratios and the supplied absolute-B baseline below
// both run their axes through this function because they share the
// same uniform-grid machinery. Each keeps its own owner object and its
// own meaning: a dimensionless ratio versus a bispectrum in (Mpc/h)^6.
static void prepare_axes(
  const int* counts, // source counts [4]
  const double* const* axes, // source coordinate vectors [4]
  const int boost, // dense intervals per original interval
  int* dense_count, // output dense counts [4]
  double* lower, // output first coordinates [4]
  double* upper, // output last coordinates [4]
  double* inverse // output inverse dense spacings [4]
)
{
  for (int axis=0; axis<4; axis++) {
    const int count = counts[axis];
    if (!(count >= 4
          && axes[axis]
          && count - 1 <= (INT_MAX - 1)/boost)) {
      log_fatal("3pcf logarithmic table: each axis needs four nodes and "
        "representable dense size");
      exit(1);
    }

    const double low = axes[axis][0];
    const double high = axes[axis][count - 1];
    if (!(isfinite(low)
          && isfinite(high)
          && high > low)) {
      log_fatal("3pcf logarithmic table: coordinates must increase");
      exit(1);
    }

    const double step = (high - low)/(count - 1);
    if (!(isfinite(step)
          && step > 0.0)) {
      log_fatal("3pcf logarithmic table: spacing is not representable");
      exit(1);
    }

    // Purpose of this uniformity check: the query path converts a
    // coordinate to a grid index by multiplying with one stored inverse
    // spacing, and that shortcut is correct only on a uniform axis.
    //
    // A file written with rounded decimals is uniform only to roundoff,
    // so the comparison allows a slack of 64 machine epsilons scaled by
    // the largest axis magnitude. Tens of last-digit rounding errors
    // pass, while a genuinely nonuniform axis, whose node offsets are
    // comparable to the spacing itself, still fails clearly.
    //
    // An accepted axis is then read as the ideal uniform grid its
    // endpoints define: the dense preparation never sees the roundoff
    // offsets of the individual loaded coordinates.
    for (int node=0; node<count; node++) {
      const double expected = low + node*step;
      if (!(isfinite(axes[axis][node])
            && (0 == node || axes[axis][node] > axes[axis][node - 1])
            && fabs(axes[axis][node] - expected)
              <= 64.0*DBL_EPSILON*fmax(1.0, fmax(fabs(low), fabs(high))))) {
        log_fatal("3pcf logarithmic table: coordinates must be uniform");
        exit(1);
      }
    }

    dense_count[axis] = boost*(count - 1) + 1;
    lower[axis] = low;
    upper[axis] = high;
    inverse[axis] = (dense_count[axis] - 1)/(high - low);
    if (!(isfinite(inverse[axis])
          && inverse[axis] > 0.0)) {
      log_fatal("3pcf logarithmic table: dense inverse spacing is not "
        "representable");
      exit(1);
    }
  }

}


// ---------------------------------------------------------------------------
// Build the immutable response object from the caller's loaded tables.
//
// Creation validates everything the query path later takes for
// granted: both log-response tables exist, every axis carries at least
// four strictly increasing uniform nodes (a cubic spline needs four),
// and the z, log(u) and v axes describe physical sorted triangles
// (z >= 0, u <= 1 so log(u) <= 0, and 0 <= v <= 1).
//
// It then densifies both tables with dense_table and stores the
// per-axis constants (dense count, first and last coordinate, inverse
// spacing) that turn each later query into pure arithmetic.
//
// Parameters:
//   input - description of the loaded tables; physics_3pcf.h defines
//           every field. This call borrows the arrays and never keeps
//           them.
// Returns: the response object for the query functions and finally
// for feedback_destroy_3pcf. A NULL input returns NULL, so a caller
// without feedback tables passes the NULL straight through; queries
// on a NULL response then require amplitude zero.
// ---------------------------------------------------------------------------
feedback_3pcf* feedback_create_3pcf(
  const feedback_input_3pcf* input // borrowed loaded tables; NULL returns NULL
)
{
  if (NULL == input) {
    return NULL;
  }
  if (!(input->boost >= 1
        && input->clamp >= 0
        && input->clamp <= 1
        && input->log_power
        && input->log_bispectrum)) {
    log_fatal("feedback_3pcf: both response tables, boost>=1 and clamp=0/1 "
      "are required");
    exit(1);
  }

  const int counts[4] = {input->nz, input->nk, input->nu, input->nv};
  const double* axes[4] = {input->z, input->logk, input->logu, input->v};

  feedback_3pcf* response = calloc1d_generic(1, sizeof(*response));
  response->clamp = input->clamp;

  prepare_axes(counts, axes, input->boost, response->count,
    response->lower, response->upper, response->inverse);

  if (!(input->z[0] >= 0.0
        && input->logu[input->nu - 1] <= 0.0
        && input->v[0] >= 0.0
        && input->v[input->nv - 1] <= 1.0)) {
    log_fatal("feedback_3pcf: response z/u/v axes must describe physical "
      "sorted triangles");
    exit(1);
  }

  response->power = dense_table(input->log_power, counts, axes, 2,
    input->boost);
  response->bispectrum = dense_table(input->log_bispectrum, counts, axes, 4,
    input->boost);

  return response;
}


// Release the dense tables and the response object itself. A NULL
// response does nothing, matching the NULL that feedback_create_3pcf
// returns for a caller without feedback tables.
void feedback_destroy_3pcf(
  feedback_3pcf* response // owned response object; NULL does nothing
)
{
  if (NULL != response) {
    free(response->power);
    free(response->bispectrum);
    free(response);
  }
}


// read_log_table reads one logarithmic value from a prepared uniform
// table by multilinear interpolation. The paired responses and the
// supplied baseline B both call it, so both walk the cell corners in
// the same order and round identically.
static double read_log_table(
  const int* count, // prepared counts [dimensions]
  const double* lower, // first coordinates [dimensions]
  const double* upper, // last coordinates [dimensions]
  const double* inverse, // inverse spacings [dimensions]
  const int clamp, // hold boundaries only when explicitly requested
  const double* table, // flat logarithmic table, last axis contiguous
  const double* coordinates, // query coordinates [dimensions]
  const int dimensions // two for power, four for bispectrum
)
{
  int cells[4];
  double fractions[4];

  for (int axis=0; axis<dimensions; axis++) {
    const double low = lower[axis];
    const double high = upper[axis];
    const double value = coordinates[axis];

    // Purpose of this domain tolerance: a caller often queries exactly
    // at a table edge, and the coordinate it computed (a log(k), for
    // example) can land a few rounding errors outside the stored
    // boundary.
    //
    // With clamp = 0 the check accepts a coordinate within 64 machine
    // epsilons (scaled by its magnitude) of the boundary and refuses a
    // query genuinely outside the domain. With clamp = 1 every finite
    // query passes, and the fmin/fmax below hold the boundary value.
    const double tolerance = 64.0*DBL_EPSILON*fmax(1.0, fabs(value));
    if (!(isfinite(value)
          && (clamp
              || (value >= low - tolerance && value <= high + tolerance)))) {
      log_fatal("3pcf logarithmic table: query exceeds its declared table "
        "domain");
      exit(1);
    }

    const double position = (fmax(low, fmin(high, value)) - low)
      *inverse[axis];
    cells[axis] = (int)fmin(count[axis] - 2, floor(position));
    fractions[axis] = position - cells[axis];
  }

  double logarithm = 0.0;

  // Loop overview: multilinear interpolation averages the values at the
  // 2^dimensions corners of the grid cell around the query point (four
  // corners in 2D, sixteen in 4D). Products of one-dimensional linear
  // weights sum to one and preserve constant ratios.
  //
  // The counter corner enumerates those corners through its binary
  // digits: bit number axis of corner says whether this corner sits at
  // the lower (0) or upper (1) node of that axis, and the expression
  // (corner >> axis)&1 extracts that digit.
  //
  // The corner's flat index accumulates digit by digit in the table's
  // row order, and its weight is the product of the per-axis linear
  // weights: the fraction for an upper node, one minus the fraction for
  // a lower node.
  for (int corner=0; corner<(1 << dimensions); corner++) {
    size_t index = 0;
    double weight = 1.0;
    for (int axis=0; axis<dimensions; axis++) {
      const int upper = (corner >> axis)&1;
      index = index*count[axis] + cells[axis] + upper;
      weight *= upper ? fractions[axis] : 1.0 - fractions[axis];
    }
    logarithm += weight*table[index];
  }

  return logarithm;
}


// ---------------------------------------------------------------------------
// Evaluate one response ratio by multilinear interpolation.
//
// The stored tables hold ln R on a uniform dense grid. A query maps
// each coordinate to a fractional grid position, interpolates ln R
// linearly along every axis between the surrounding grid nodes,
// scales the result by the amplitude and exponentiates. Interpolating
// the logarithm keeps the rebuilt ratio positive, and exp(A ln R)
// makes the amplitude A act as a power of the stored ratio.
//
// Parameters:
//   response    - the prepared tables; needed whenever amplitude != 0
//   coordinates - query point, one value per axis [dimensions]
//   dimensions  - 2 selects the power table, 4 the bispectrum table
//   amplitude   - the feedback amplitude A; A = 0 returns exactly 1
// Returns: the multiplicative ratio exp(A ln R) that the caller
// applies to its DMO prediction; finite and positive, or the program
// stops.
// ---------------------------------------------------------------------------
static double read_response(
  const feedback_3pcf* response, // prepared tables; needed if amplitude != 0
  const double* coordinates, // query point, one value per axis [dimensions]
  const int dimensions, // 2 selects the power table, 4 the bispectrum
  const double amplitude // feedback amplitude A; A = 0 returns exactly 1
)
{
  if (!(isfinite(amplitude))) {
    log_fatal("feedback_3pcf: feedback amplitude must be finite");
    exit(1);
  }
  if (0.0 == amplitude) {
    return 1.0;
  }
  if (!(NULL != response)) {
    log_fatal("feedback_3pcf: nonzero feedback needs paired tables");
    exit(1);
  }

  const double* table = 2 == dimensions
    ? response->power : response->bispectrum;
  const double logarithm = read_log_table(response->count, response->lower,
    response->upper, response->inverse, response->clamp, table, coordinates,
    dimensions);

  const double result = exp(amplitude*logarithm);
  if (!(isfinite(result)
        && result > 0.0)) {
    log_fatal("feedback_3pcf: feedback amplitude produces an "
      "unrepresentable positive ratio");
    exit(1);
  }

  return result;
}


// ---------------------------------------------------------------------------
// Power spectrum feedback ratio at one wavenumber and redshift.
//
// Parameters:
//   response  - prepared tables; NULL only works at amplitude zero
//   k         - comoving wavenumber in h/Mpc; the table axis is log(k)
//   z         - redshift
//   amplitude - the feedback amplitude A; A = 0 returns exactly 1
// Returns: the multiplicative hydro-to-DMO power ratio exp(A ln R_P)
// that the caller applies to its DMO power spectrum.
// ---------------------------------------------------------------------------
double feedback_power_3pcf(
  const feedback_3pcf* response, // prepared tables; NULL only when A = 0
  const double k, // comoving wavenumber in h/Mpc
  const double z, // redshift
  const double amplitude // feedback amplitude A; 0 returns 1
)
{
  const double coordinates[2] = {z, log(k)};
  return read_response(response, coordinates, 2, amplitude);
}


// Both table readers use the same sorted triangle. Follow the rounding
// allowance of triangle_physics for a side constructed from an angle.
static void sorted_triangle_3pcf(
  const double* sides, // three input wave numbers [h/Mpc]
  double* small,       // shortest side
  double* middle,      // median side
  double* large        // longest side
)
{
  if (!sides) {
    log_fatal("3pcf triangle query: missing sides");
    exit(1);
  }
  for (int leg=0; leg<3; leg++) {
    if (!isfinite(sides[leg]) || sides[leg] <= 0.0) {
      log_fatal("3pcf triangle query: sides must be positive and finite");
      exit(1);
    }
  }
  *small = fmin(sides[0], fmin(sides[1], sides[2]));
  *large = fmax(sides[0], fmax(sides[1], sides[2]));
  *middle = fmax(fmin(sides[0], sides[1]),
    fmin(fmax(sides[0], sides[1]), sides[2]));
  const double sum = sides[0] + sides[1] + sides[2];
  if (!isfinite(sum) || 2.0*(*large) > sum*(1.0 + 32.0*DBL_EPSILON)) {
    log_fatal("3pcf triangle query: sides violate the triangle inequality");
    exit(1);
  }
}

// ---------------------------------------------------------------------------
// Bispectrum feedback ratio for one triangle of wavenumbers.
//
// The table parametrizes the triangle shape as the header documents:
// with the sides sorted a <= b <= c, the coordinates are the middle
// side r = b, the ratio u = a/b, and the folding parameter
// v = (c - b)/a, which is 0 when the two largest sides are equal and
// 1 for a flattened triangle with c = a + b. The code below extracts
// those sorted sides from the input, which may arrive in any order.
//
// Parameters:
//   response  - prepared tables; NULL only works at amplitude zero
//   sides     - the three triangle wavenumbers in h/Mpc [3], any order
//   z         - redshift
//   amplitude - the feedback amplitude A; A = 0 returns exactly 1
// Returns: the multiplicative hydro-to-DMO bispectrum ratio
// exp(A ln R_B) that the caller applies to its DMO bispectrum.
// ---------------------------------------------------------------------------
double feedback_bispectrum_3pcf(
  const feedback_3pcf* response, // prepared tables; NULL only when A = 0
  const double* sides, // triangle wavenumbers in h/Mpc [3]
  const double z, // redshift
  const double amplitude // feedback amplitude A; 0 returns 1
)
{
  // Amplitude zero needs no tables and no triangle sorting: the
  // hydro-to-DMO ratio is exactly 1.
  if (0.0 == amplitude) {
    return 1.0;
  }

  double small, middle, large;
  sorted_triangle_3pcf(sides, &small, &middle, &large);

  // Purpose of this clip: a valid physical triangle that is nearly
  // degenerate can round to a v a few machine epsilons above 1. The
  // fmin keeps the shape coordinate inside its mathematical [0, 1]
  // range and absorbs only that roundoff.
  const double v = fmin(1.0, (large - middle)/small);

  const double coordinates[4] = {z, log(middle), log(small/middle),
    v};
  return read_response(response, coordinates, 4, amplitude);
}


// A supplied baseline stores the matter bispectrum B itself, in
// (Mpc/h)^6, where a feedback object stores the ratio B_hydro/B_DMO.
// Because B is an absolute quantity, no amplitude scales it and no
// power-response table accompanies it. Its owner copies the caller's
// input, and what it shares with the feedback objects above is the
// interpolation machinery alone.
struct baseline_3pcf {
  int count[4]; // prepared z, log(k), log(u), v counts
  double lower[4]; // first coordinate on each axis
  double upper[4]; // last coordinate on each axis
  double inverse[4]; // inverse dense spacings
  double* logarithm; // ln B [nz,nk,nu,nv], v varies fastest
  int clamp; // explicit boundary holding policy
};


// ---------------------------------------------------------------------------
// Check a supplied table without allocating or upsampling anything.
// The checks are the ones baseline_create_3pcf applies before it
// builds: a complete descriptor, uniform axes of at least four nodes,
// physical sorted-triangle ranges and a finite ln B at every node. A
// loader calls this to refuse a bad file at read time, before any
// expensive preparation runs.
//
// Parameters:
//   input - description of the loaded table; physics_3pcf.h defines
//           every field. The call borrows the arrays and keeps
//           nothing. Unlike creation, a NULL input is refused here:
//           validation is only ever asked about a table that exists.
// Returns: nothing on success; any violated requirement stops the
// program with a message naming it.
// ---------------------------------------------------------------------------
void baseline_validate_3pcf(
  const baseline_input_3pcf* input // required borrowed table
)
{
  // Refuse an incomplete descriptor before touching any array.
  if (!(NULL != input)) {
    log_fatal("baseline_3pcf: missing table");
    exit(1);
  }
  if (!(1 <= input->boost)) {
    log_fatal(
      "baseline_3pcf: boost must be >=1");
    exit(1);
  }
  if (!(0 == input->clamp
        || 1 == input->clamp)) {
    log_fatal(
      "baseline_3pcf: clamp must be 0 or 1");
    exit(1);
  }
  if (!(NULL != input->log_bispectrum)) {
    log_fatal(
      "baseline_3pcf: missing ln B table");
    exit(1);
  }

  // prepare_axes repeats the axis checks of creation - uniform,
  // strictly increasing, at least four nodes, representable dense
  // sizes. This check-only path discards its outputs, keeping the
  // dense counts just long enough to prove below that the dense table
  // would fit the core allocator.
  const int counts[4] = {input->nz, input->nk, input->nu, input->nv};
  const double* axes[4] = {input->z, input->logk, input->logu, input->v};
  int dense_count[4];
  double lower[4];
  double upper[4];
  double inverse[4];
  prepare_axes(counts, axes, input->boost, dense_count, lower, upper, inverse);

  // The physical ranges of the sorted-triangle coordinates: redshift
  // z >= 0, the side ratio u = a/b of sorted sides a <= b never
  // exceeds one so log(u) <= 0, and the folding parameter
  // v = (c - b)/a lies in [0, 1].
  if (!(0.0 <= input->z[0])) {
    log_fatal(
      "baseline_3pcf: negative redshift axis");
    exit(1);
  }
  if (!(0.0 >= input->logu[input->nu - 1])) {
    log_fatal(
      "baseline_3pcf: log(u) must be <=0");
    exit(1);
  }
  if (!(0.0 <= input->v[0])) {
    log_fatal(
      "baseline_3pcf: v must be >=0");
    exit(1);
  }
  if (!(1.0 >= input->v[input->nv - 1])) {
    log_fatal(
      "baseline_3pcf: v must be <=1");
    exit(1);
  }

  // Every loaded ln B must be finite. Creation would stop on the same
  // value inside the spline passes, but a loader wants the refusal
  // before it pays for them.
  const size_t size = table_size(counts, 4);
  (void)table_size(dense_count, 4);
  for (size_t index=0; index<size; index++) {
    if (!(isfinite(input->log_bispectrum[index]))) {
      log_fatal(
        "baseline_3pcf: ln B contains a nonfinite value");
      exit(1);
    }
  }
}


// ---------------------------------------------------------------------------
// Build the immutable baseline object from the caller's loaded table.
// Creation repeats the checks of baseline_validate_3pcf, stores the
// per-axis constants (dense count, first and last coordinate, inverse
// spacing) that turn each later query into pure arithmetic, and
// densifies ln B with dense_table, the natural-cubic resampling the
// response preparation above documents.
//
// Parameters:
//   input - description of the loaded table; physics_3pcf.h defines
//           every field. This call borrows the arrays and never keeps
//           them.
// Returns: the baseline object for baseline_bispectrum_3pcf and
// finally for baseline_destroy_3pcf. A NULL input returns NULL, so a
// caller without a supplied bispectrum passes the NULL straight
// through.
// ---------------------------------------------------------------------------
baseline_3pcf* baseline_create_3pcf(
  const baseline_input_3pcf* input // borrowed table; NULL disables
)
{
  if (NULL == input) {
    return NULL;
  }
  if (!(1 <= input->boost)) {
    log_fatal(
      "baseline_3pcf: boost must be >=1");
    exit(1);
  }
  if (!(0 == input->clamp
        || 1 == input->clamp)) {
    log_fatal(
      "baseline_3pcf: clamp must be 0 or 1");
    exit(1);
  }
  if (!(NULL != input->log_bispectrum)) {
    log_fatal(
      "baseline_3pcf: missing ln B table");
    exit(1);
  }

  // prepare_axes validates the axes and fills the owner's per-axis
  // query constants in one step.
  const int counts[4] = {input->nz, input->nk, input->nu, input->nv};
  const double* axes[4] = {input->z, input->logk, input->logu, input->v};
  baseline_3pcf* baseline = calloc1d_generic(1, sizeof(*baseline));
  prepare_axes(counts, axes, input->boost, baseline->count, baseline->lower,
    baseline->upper, baseline->inverse);

  // The same physical sorted-triangle ranges as in validation: z >= 0,
  // log(u) <= 0 and v inside [0, 1].
  if (!(0.0 <= input->z[0])) {
    log_fatal(
      "baseline_3pcf: negative redshift axis");
    exit(1);
  }
  if (!(0.0 >= input->logu[input->nu - 1])) {
    log_fatal(
      "baseline_3pcf: log(u) must be <=0");
    exit(1);
  }
  if (!(0.0 <= input->v[0])) {
    log_fatal(
      "baseline_3pcf: v must be >=0");
    exit(1);
  }
  if (!(1.0 >= input->v[input->nv - 1])) {
    log_fatal(
      "baseline_3pcf: v must be <=1");
    exit(1);
  }

  // Prove the final dense count fits before allocating any intermediate
  // spline pass. The spline code still checks each intermediate size.
  (void)table_size(baseline->count, 4);
  baseline->clamp = input->clamp;
  baseline->logarithm = dense_table(input->log_bispectrum, counts, axes, 4,
    input->boost);
  return baseline;
}


// Return 1 only if the owned dense ln B table has the supplied length
// and identical bytes; return 0 otherwise. At boost = 1 the dense and
// supplied lengths agree. A larger boost adds interpolation nodes, so
// its dense table cannot match this raw input by length alone.
int baseline_matches_logb_3pcf(
  const baseline_3pcf* owner, // owned dense baseline table
  const double* values, // supplied contiguous flat ln B values
  const int count // number of supplied double values
)
{
  if (NULL == owner || NULL == values || count < 1 ||
      (size_t) count != table_size(owner->count, 4)) {
    return 0;
  }
  return 0 == memcmp(owner->logarithm, values, (size_t)count*sizeof(double));
}

// Release the dense table and the baseline object itself. A NULL
// baseline does nothing, matching the NULL that baseline_create_3pcf
// returns for a caller without a supplied table.
void baseline_destroy_3pcf(
  baseline_3pcf* baseline // owned object; NULL does nothing
)
{
  if (NULL != baseline) {
    free(baseline->logarithm);
    free(baseline);
  }
}


// ---------------------------------------------------------------------------
// Supplied matter bispectrum B at one triangle of wavenumbers.
//
// The table lives on the sorted-triangle coordinates the header
// documents: with the sides sorted a <= b <= c, the coordinates are
// the middle side k = b, the ratio u = a/b and the folding parameter
// v = (c - b)/a. The code below extracts those sorted sides from the
// input, which may arrive in any order.
//
// Parameters:
//   baseline - the prepared table; a supplied B has no amplitude, so
//              unlike the response reads a NULL is always refused
//   sides    - the three triangle wavenumbers in h/Mpc [3], any order.
//              This read validates the triangle and table coordinates
//              through the domain policy of read_log_table
//   z        - redshift inside the declared domain
// Returns: the interpolated matter bispectrum B in (Mpc/h)^6, finite
// and strictly positive, or the program stops.
// ---------------------------------------------------------------------------
double baseline_bispectrum_3pcf(
  const baseline_3pcf* baseline, // prepared physical B table
  const double* sides, // triangle sides [3], h/Mpc, any order
  const double z // redshift
)
{
  if (!(NULL != baseline)) {
    log_fatal(
      "baseline_3pcf: missing prepared B table");
    exit(1);
  }

  double small, middle, large;
  sorted_triangle_3pcf(sides, &small, &middle, &large);

  // The fmin clips the roundoff of a nearly degenerate triangle, which
  // can push v a few machine epsilons above its mathematical upper
  // bound of 1.
  const double coordinates[4] = {z, log(middle), log(small/middle),
    fmin(1.0, (large - middle)/small)};
  const double logarithm = read_log_table(baseline->count, baseline->lower,
    baseline->upper, baseline->inverse, baseline->clamp, baseline->logarithm,
    coordinates, 4);

  // exp of a finite logarithm is positive unless it underflows to zero
  // or overflows to infinity; either extreme would poison every later
  // product, so both are refused here with the table's name attached.
  const double value = exp(logarithm);
  if (!(isfinite(value))) {
    log_fatal(
      "baseline_3pcf: B overflows floating-point storage");
    exit(1);
  }
  if (!(0.0 < value)) {
    log_fatal(
      "baseline_3pcf: B must remain strictly positive");
    exit(1);
  }
  return value;
}
