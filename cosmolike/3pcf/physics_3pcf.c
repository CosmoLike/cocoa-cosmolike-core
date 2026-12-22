#include "physics_grid_3pcf.h"
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "simde/x86/sse2.h"
#include "simde/x86/avx2.h"
#include "physics_3pcf.h"
#include "cosmolike/basics.h"
#if defined(SIMDE_X86_AVX2_NATIVE)
#include "cosmolike/exp4.h"
#endif
#include "cosmolike/structs.h"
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
// physics_3pcf.c: the physical bispectra of matter and intrinsic
// alignment, and their flat-sky Limber projection onto the observed
// angular bispectra.
// ===========================================================================
// A bispectrum measures how three Fourier amplitudes correlate when
// their wavevectors close into a triangle. Gravity couples Fourier
// modes as structure grows, so even initially Gaussian fluctuations
// develop a matter bispectrum. Intrinsic alignment (IA) adds a second
// effect: the tidal field that assembles a galaxy also aligns its
// shape, so observed shapes correlate with the matter density.
//
// The file works in three stages:
//
// - Preparation copies the physical input tables and builds fast
//   interpolation readers.
//
// - The physical bispectra: the theory-supplied matter bispectrum, and
//   the TATT (tidal alignment and tidal torquing) alignment bispectra
//   in fastnc's tensor formulation.
//
// - Projection along the line of sight (LOS). In the flat-sky Limber
//   approximation the angular bispectrum at multipoles (ell1, ell2,
//   ell3) is one integral over the comoving distance chi of three
//   radial kernels times the three-dimensional bispectrum at
//   k_i = ell_i/chi, with no +1/2 multipole shift.
//
// Provenance:
//
// - The formulas and their software expression follow Sunao Sugiyama's
//   MIT-licensed fastnc package, tatt commit
//   7b2336ce37a909bed51f07f32a2a4f096e71b6ce (halofit.py,
//   ia_bispectra.py and bispectrum.py); Rafael Gomes wrote parts of
//   the IA code.
//
// - The TATT and velocity-shear equations follow Gomes et al.
//   (arXiv:2601.09133).
//
// - The external matter provider may use BiHalofit, the fitted
//   halo-model formula for the nonlinear matter bispectrum of
//   Takahashi et al. (arXiv:1911.07886).
//
// This file evaluates fastnc's active tensor equations only, with one
// difference: ia_coefficients gives the second-order vertices the
// weights of the Gomes et al. equations, twice those of the tensor path
// at that commit. fastnc also ships direct-equation IA helpers that it
// never calls; their amplitude normalization differs from the tensor
// path, and this file does not implement them.
//
// Units:
//
//   k   = wave number, h/Mpc
//   chi = comoving distance, Mpc/h
//   P   = power spectrum, (Mpc/h)^3
//   B   = bispectrum, (Mpc/h)^6
//
// Lensing angles and the Fourier multipoles are dimensionless.
//
// Ownership. The model copies every input table at creation and never
// rescales the supplied power amplitude; afterwards it reads nothing
// from the caller. Each copy is resampled onto a fixed uniform grid, so
// a query finds its cell from the uniform spacing (no search) and
// interpolates linearly.
//
// The one exception is the source-comparison mode (source_readers = 1),
// which the caller requests explicitly. It keeps fastnc's cubic
// interpolation on the input tables, to reproduce fastnc's numbers.
//
// The model holds no file-scope mutable caches and builds nothing
// lazily, so it cannot follow a parameter change. Build a new model
// whenever the cosmology, the power spectra, the distances, the
// growth, the sources or the radial grids change. A change of IA
// parameters is cheaper: it needs only a new, small projection object.
//
// The source efficiency is the flat-space ratio (chi_s - chi)/chi_s,
// with chi_s the comoving distance to the source. The public model
// therefore requires a flat background from its provider. The C reader
// cannot infer curvature from the arrays; curved-space lensing is not
// implemented.



// ===========================================================================
// [SECTION] MODEL STORAGE AND SPLINE TABLES
// ===========================================================================

// Internal helpers for the explicit upstream-comparison reader. Callers
// validate increasing finite coordinates, finite samples and count>=2.
// Production uses basics.c uniform coefficients and arithmetic indexing.
// No helper retains state; independent models and readers may run in parallel.

static void reference_spline_coeffs_3pcf(
  const double* x, // increasing coordinates [count]
  const double* y, // finite samples [count]
  int count, // at least two nodes
  double* curvature // zero-initialized output [count], S'' convention
);

static int reference_interval_3pcf(
  const double* grid, // increasing coordinates [count]
  int count, // at least two nodes
  double coordinate // finite query; returned cell clamps to an edge
);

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
// preventing contraction across that store and read. A value then
// keeps its bits whether it falls in a vector lane or the scalar tail.

// The same segment metadata used by the core power and background tables.
// Segment boundaries preserve a producer's finer low-redshift sampling.
typedef struct {
  int count;
  int start[MAX_GRID_SEGMENTS];
  int length[MAX_GRID_SEGMENTS];
  double lower[MAX_GRID_SEGMENTS];
  double inverse[MAX_GRID_SEGMENTS];
} physics_axis;

// One owned interpolation table. Production prepares natural cubics
// on the uniform pieces declared by Cocoa, then refines each piece
// for arithmetic-index linear reads. make_reference_spline retains the upstream
// interpolation only for explicit source comparisons. Power tables store
// log P against log k, so their endpoint slopes are the power-law indices
// that read_log_power extrapolates with.
typedef struct {
  int n;                  // number of nodes
  double* x;              // node coordinates, strictly increasing [n]
  double* y;              // tabulated values at the nodes [n]
  double* second;         // second derivatives of the cubic fit [n]
  double inverse_spacing; // positive only for prepared uniform linear reads
  physics_axis axis;      // uniform or piecewise-uniform coarse coordinates
  double slope_low;       // endpoint slope dy/dx of the first interval
  double slope_high;      // endpoint slope dy/dx of the last interval
} physics_spline;

// A redshift row names the one or two P(k) tables a power query reads
// and how to combine them. prepare_power_row builds it once per LOS
// node; every triangle side and source triplet then shares it, and no
// field changes during evaluation.
typedef struct {
  const physics_spline* lower; // P(k) table at or below the query z
  const physics_spline* upper; // next table above; NULL for D^2 scaling
  double fraction;             // interpolation weight toward upper
  double growth;               // growth factor D(z), applied as D^2
} physics_power_row;

// Dimensionless factors of one triangle shape. Rescaling all three
// sides by a common factor changes the physical k values but none of
// these numbers, so a projection prepares them once per angular
// triangle and reuses them at every LOS node.
//
// Frame convention: for cyclic ordering c the output wavevector is leg
// (c+2)%3, placed on the positive x axis, and triangle closure fixes
// the unit vectors of the two input legs c and (c+1)%3 in that frame.
typedef struct {
  double sides[3];        // side lengths over a common power of two
  double gravity[3];      // F2 density kernel of input legs c, c+1
  double pair_cosine[3];  // cosine between the wavevectors c and c+1
  double first_x[3];      // x component of the unit vector of leg c
  double first_y[3];      // y component of the unit vector of leg c
  double second_x[3];     // x component of the unit vector of leg c+1
  double second_y[3];     // y component of the unit vector of leg c+1
  double dot[3];          // dot product of the two input unit vectors
  double sine_squared[3]; // squared sine between the two input legs
  // The parenthesized IA vertex shapes of the fastnc tensor equations,
  // independent of power spectrum and redshift; the IA coefficients
  // multiply them later (the tensor helpers define the helicities).
  double ia_quadratic_shape[3];    // tidal-torque vertex shape factor
  double ia_density_zero_shape[3]; // density-weighting shape, helicity 0
  double ia_density_two_shape[3];  // density-weighting shape, helicity 2
} physics_triangle_geometry;

// The TATT vertex weights at one redshift, already combined into the
// factors the tensor equations read; ia_coefficients derives them
// from the public parameters.
typedef struct {
  double c1;        // linear tidal-alignment coefficient C_1(z)
  double linear;    // 2 C_1, the weight of a linear shape on one leg
  double velocity;  // -4 C_t/5, the velocity-shear vertex weight
  double quadratic; // 2 C_2(z), the tidal-torque vertex weight
  double density;   // 2 b_TA C_1 - 4 C_2/3, the density-weighting weight
} physics_ia_coefficients;

// The immutable model. Creation fills every member; afterwards all
// calls only read. Several members below belong to the NLA
// (nonlinear alignment) model, which ties galaxy shapes linearly to
// the tidal field; its source kernel is the normalized source density
// per unit comoving distance. A model without paired feedback tables
// is dark-matter-only (DMO).
struct physics_model_3pcf {
  baseline_3pcf* baseline; // required supplied absolute matter B
  feedback_3pcf* feedback; // immutable paired matter response, NULL for DMO
  int nwindow;        // integer-ell pixel-window samples; zero disables
  double* window;     // owned integer-ell samples; NULL disables smoothing
  int nk;             // input wave-number nodes
  int nz;             // input background redshift nodes
  int nbin;           // tomographic source bins
  int nlos;           // Gauss-Legendre order of the line of sight
  int kernel_nz;      // nodes of the uniform lensing-kernel grid
  int source_readers; // 1 keeps cubic reads of the original tables
  int table_boost;    // dense-grid refinement factor of uniform readers
  int npower_z;       // stored nonlinear P(k) rows (grows with the boost)
  int nsource;        // source-distribution redshift nodes
  double zmax;        // largest tabulated redshift
  double los_zmin;    // lower redshift end of the line of sight
  double* power_z;    // redshifts of the nonlinear P(k) rows [npower_z]
  physics_axis power_axis; // direct indexing of the redshift rows
  physics_axis source_axis; // direct indexing of source redshifts
  double omega_m;     // matter density fraction today
  physics_spline linear;     // log P_linear(z=0) against log k
  physics_spline* nonlinear; // log P_nonlinear against log k [npower_z]
  physics_spline distance;   // comoving distance chi(z), Mpc/h
  physics_spline growth;     // linear growth D(z), D(0) = 1
  physics_spline dz_dchi;    // Jacobian dz/dchi (z), h/Mpc
  physics_spline omega_m_z;  // matter fraction Omega_m(z)
  double* sources;         // source densities per unit z [nbin,nsource]
  double* source_z;        // source-grid redshifts [nsource]
  double* source_chi;      // distances at the source nodes [nsource]
  double* source_jacobian; // dz/dchi at the source nodes [nsource]
  double* kernel_z;        // uniform kernel-grid redshifts [kernel_nz]
  double* kernel_chi;      // distances at the kernel nodes [kernel_nz]
  double* kernel_growth;   // growth at the kernel nodes [kernel_nz]
  double* kernel_lens;     // W_kappa / [chi (1+z)] [nbin,kernel_nz]
                           // (field_kernel_physics restores the common factor)
  double* kernel_shape; // NLA kernel over chi(1+z) [nbin,kernel_nz]
  double* los_z;        // LOS node redshifts, increasing [nlos]
  double* los_chi;      // LOS node comoving distances [nlos]
  // Only the AVX2 reader forms log(ell3) - log(chi) for groups of nodes.
#if defined(SIMDE_X86_AVX2_NATIVE)
  double* log_los_chi;  // natural log of the same immutable distances
#endif
  double* los_dchi;     // Gauss-Legendre weights in chi [nlos]
  double* los_lens;     // kernel_lens resampled on LOS nodes
                        // [nbin,nlos] (same divided convention)
  double* los_shape;    // source-grid shape kernel over chi (1+z) on the
                        // LOS nodes [nbin,nlos], for the TATT residual;
                        // the NLA baseline reads kernel_shape
  physics_power_row* los_power; // [mode,nlos], fixed redshift brackets
};

struct physics_projection_3pcf {
  const physics_model_3pcf* model; // borrowed; must outlive the projection
  physics_ia_3pcf ia;              // copied IA parameter set
  double* weights; // [8,nlos]: matter baseline and seven residual terms
  physics_ia_coefficients* coefficients; // TATT weights per LOS node [nlos]
};

// A batch stores radial weights, not triangle-dependent predictions.
// The first projector supplies the shared IA coefficients and the
// model, so its owner must outlive the batch; the batch copies every
// projector's weights. Adjacent triplets occupy adjacent doubles, so
// the evaluation loop loads a pair with one unaligned SIMD read.
struct physics_projection_batch_3pcf {
  const physics_projection_3pcf* first; // borrowed first projector
  int nprojection;                      // ordered source triplets
  double* weights; // [nlos,8,nprojection], baseline followed by seven IA terms
  double* residual; // [nlos,3,nprojection] for the all-placement IA residual
};

static physics_power_row prepare_power_row(
    const physics_model_3pcf* model,  // owner of the power tables
    double z,                         // redshift of the row
    int mode                          // 0 linear*D^2, 1 nonlinear(z=0)*D^2, 2 nonlinear(z)
  );
static void triangle_physics(
    double first,   // first wavevector length
    double second,  // second wavevector length
    double third    // third wavevector length
  );


// ---------------------------------------------------------------------------
// increasing_physics: require a finite, strictly increasing grid of
// at least two nodes; positive = 1 also requires every value to be
// positive.
static void increasing_physics(
  const double* values, // grid nodes to validate [count]
  const int count, // number of nodes, at least two
  const int positive // 1 also requires every node to be positive
)
{
  if (!(NULL != values && count >= 2)) {
    log_fatal("physics_3pcf: missing grid");
    exit(1);
  }

  for (int index=0; index<count; index++) {
    if (!(isfinite(values[index]))) {
      log_fatal("physics_3pcf: nonfinite grid value");
      exit(1);
    }
    if (!(!positive || values[index] > 0.0)) {
      log_fatal("physics_3pcf: grid must be positive");
      exit(1);
    }
    if (!(0 == index || values[index] > values[index - 1])) {
      log_fatal("physics_3pcf: grid must be strictly increasing");
      exit(1);
    }
  }
}


// ---------------------------------------------------------------------------
// make_reference_spline: copy source-comparison inputs into
// model-owned storage. The separate reference module supplies their
// not-a-knot coefficients. Production calls make_natural_spline,
// which uses the shared uniform-grid solver instead.
static physics_spline make_reference_spline(
  const double* x, // strictly increasing source coordinates [count]
  const double* y, // finite source samples [count]
  const int count // number of nodes, at least two
)
{
  physics_spline result = {0};
  increasing_physics(x, count, 0);

  result.n = count;
  result.x = calloc1d(count);
  result.y = calloc1d(count);
  result.second = calloc1d(count);
  memcpy(result.x, x, (size_t)count*sizeof(double));
  memcpy(result.y, y, (size_t)count*sizeof(double));
  result.slope_low = (y[1] - y[0])/(x[1] - x[0]);
  result.slope_high = (y[count - 1] - y[count - 2])
    /(x[count - 1] - x[count - 2]);

  for (int index=0; index<count; index++) {
    if (!(isfinite(y[index]))) {
      log_fatal("physics_3pcf: nonfinite spline data");
      exit(1);
    }
  }

  reference_spline_coeffs_3pcf(x, y, count, result.second);

  return result;
}


// ---------------------------------------------------------------------------
// destroy_spline: free the three node arrays and zero the struct.
static void destroy_spline(physics_spline* spline)
{
  free(spline->x);
  free(spline->y);
  free(spline->second);
  memset(spline, 0, sizeof(*spline));
}


// ---------------------------------------------------------------------------
// make_natural_spline: natural cubic splines on the declared uniform
// segments, one independent spline per segment. An endpoint that two
// segments share belongs to both of them, and the natural end condition
// puts a zero second derivative on either side of it.
//
// The interpolated values stay continuous at a join, because both
// segments pass through the same sample. The segments are solved
// independently, though, so nothing makes their first derivatives
// match across the join. A refinement test therefore has to include
// these joining points, not only the segment interiors.
//
// The coefficient tables live on uniform anchors, and fastnc fits them
// with a natural cubic spline. The shared solver in basics.c supplies
// c = S''/2, whereas read_spline uses S''. Multiplying its coefficients
// by two keeps that reader's convention. No irregular spline is needed
// before this uniform solve.
static physics_spline make_natural_spline(
  const double* x, // piecewise-uniform coordinates [count]
  const double* y, // finite function samples [count]
  const int count // number of nodes, at least two
)
{
  increasing_physics(x, count, 0);
  for (int index=0; index<count; index++) {
    if (!isfinite(y[index])) {
      log_fatal(
        "physics_3pcf: nonfinite uniform spline sample");
      exit(1);
    }
  }

  physics_spline result = {0};
  result.n = count;
  result.x = calloc1d(count);
  result.y = calloc1d(count);
  result.second = calloc1d(count);
  memcpy(result.x, x, (size_t)count*sizeof(double));
  memcpy(result.y, y, (size_t)count*sizeof(double));
  result.slope_low = (y[1] - y[0])/(x[1] - x[0]);
  result.slope_high = (y[count - 1] - y[count - 2])
    /(x[count - 1] - x[count - 2]);
  physics_axis* axis = &result.axis;
  axis->count = detect_uniform_segments(x, count, 1.0e-9,
    MAX_GRID_SEGMENTS, axis->start, axis->length, axis->lower,
    axis->inverse, "3pcf spline");
  for (int segment=0; segment<axis->count; segment++) {
    const int start = axis->start[segment];
    spline_coeffs_uniform(result.y + start, axis->length[segment],
      1.0/axis->inverse[segment], result.second + start);
  }
  for (int index=0; index<count; index++) {
    result.second[index] *= 2.0;
  }
  return result;
}

// ---------------------------------------------------------------------------
// The interpolating cubic is the line between two samples plus a
// correction from the endpoint curvatures. The correction vanishes at
// both knots. Use the same formula for one read and for a whole table.
static inline double cubic_value(
  const double* y, // values at the knots
  const double* second, // second derivatives at the knots
  const int index, // left knot of this interval
  const double width, // distance between the two knots
  const double right // fractional distance from the left knot
)
{
  const double left = 1.0 - right;
  return left*y[index] + right*y[index + 1]
    + width*width/6.0*((left*left*left - left)*second[index]
    + (right*right*right - right)*second[index + 1]);
}

// ---------------------------------------------------------------------------
// read_spline: evaluate one spline.
//
// - A uniform table (positive inverse_spacing) interpolates linearly
//   inside the cell found from the uniform spacing, and follows the
//   edge segments outside the grid.
// - A piecewise-uniform table first selects its segment. A coarse
//   table then evaluates the cubic second-derivative form; its refined
//   replacement has no second derivatives and interpolates linearly.
// - zero_outside = 1 instead returns zero beyond the grid; the radial
//   kernels use it so a query outside a source's support contributes
//   nothing.
static double read_spline(
  const physics_spline* spline, // prepared table to evaluate
  const double coordinate, // query position in the table's x units
  const int zero_outside // 1 returns zero beyond the grid ends
)
{
  if (zero_outside && (coordinate < spline->x[0]
      || coordinate > spline->x[spline->n - 1])) {
    return 0.0;
  }

  if (spline->inverse_spacing > 0.0) {
    const double position = (coordinate - spline->x[0])*spline->inverse_spacing;
    int index = (int)floor(fmax(0.0, fmin(spline->n - 2.0, position)));
    const double fraction = position - index;
    return LERP(spline->y, index, fraction);
  }

  // The producer declares uniform segments, so preparation and production
  // use the core's segment lookup. A source-comparison table can
  // still carry its original distance coordinates.
  int index;
  if (0 < spline->axis.count) {
    const physics_axis* axis = &spline->axis;
    const double bounded = fmax(spline->x[0],
      fmin(spline->x[spline->n - 1], coordinate));
    index = piecewise_index(bounded, axis->count, axis->start,
      axis->length, axis->lower, axis->inverse, spline->n);
  } else {
    index = reference_interval_3pcf(spline->x, spline->n, coordinate);
  }
  const double width = spline->x[index + 1] - spline->x[index];
  const double right = (coordinate - spline->x[index])/width;
  if (NULL == spline->second) {
    return LERP(spline->y, index, right);
  }
  return cubic_value(spline->y, spline->second, index, width, right);
}


// ---------------------------------------------------------------------------
// read_log_power: return log P(k) from a log P(log k) table. Outside the
// tabulated Fourier support the reader keeps fastnc's convention and
// extends each end as a power law with the stored endpoint slope.
// That is an extrapolation of the physical model, not a statement of
// accuracy: the forecast must test the tabulated support against its
// aperture and scale cuts.
static double read_log_power(
  const physics_spline* spline, // log P against log k table
  const double logk // natural log of the wave number
)
{
  const int last = spline->n - 1;
  if (logk < spline->x[0] || logk > spline->x[last]) {
    const int index = logk < spline->x[0] ? 0 : last - 1;
    const double slope = logk < spline->x[0]
      ? spline->slope_low : spline->slope_high;
    const int endpoint = 0 == index ? 0 : last;
    return spline->y[endpoint] + slope*(logk - spline->x[endpoint]);
  }

  return read_spline(spline, logk, 0);
}


// ---------------------------------------------------------------------------
// uniform_storage: allocate an empty uniform table. CosmoLike's table
// strategy separates expensive preparation from repeated reads: cubic
// interpolation fills a dense uniform grid once, and workers then
// locate a cell by (x - xmin)/dx and linearly interpolate its two
// values. Power rows use one uniform log-k segment. Redshift tables use
// uniformize_spline, which preserves every declared uniform segment.
static physics_spline uniform_storage(
  const int count, // nodes of the uniform grid, at least two
  const double lower, // first coordinate
  const double upper // last coordinate, above lower
)
{
  physics_spline result = {0};
  if (!(count >= 2 && upper > lower)) {
    log_fatal("physics_3pcf: invalid uniform table");
    exit(1);
  }

  result.n = count;
  result.x = calloc1d(count);
  result.y = calloc1d(count);
  result.inverse_spacing = (count - 1)/(upper - lower);

  for (int index=0; index<count; index++) {
    result.x[index] = lower + (upper - lower)*index/(count - 1);
  }
  result.x[count - 1] = upper;
  return result;
}


// ---------------------------------------------------------------------------
// boosted_count: the node count after refining each original interval
// into boost uniform pieces; the guard keeps the multiplication from
// overflowing int.
static int boosted_count(
    const int original,  // nodes before refinement
    const int boost      // subintervals per original interval
  )
{
  if (!(boost >= 1 && original >= 2
        && original - 1 <= (INT_MAX - 1)/boost)) {
    log_fatal("physics_3pcf: dense table count overflows");
    exit(1);
  }
  return (original - 1)*boost + 1;
}


// ---------------------------------------------------------------------------
// Refine every declared uniform segment without changing its endpoints
// or merging its spacing with another segment. This preserves the finer
// low-redshift sampling used by the other Cocoa projects.
static void refine_axis_physics(
  const double* coarse, // original coordinate nodes
  const physics_axis* original, // uniform-segment metadata of coarse
  const int boost, // subdivisions per original interval
  double* fine, // output coordinates, (ncoarse - 1)*boost + 1 entries
  physics_axis* refined // output segment metadata
)
{
  *refined = *original;
  for (int segment=0; segment<original->count; segment++) {
    const int start = original->start[segment];
    const int last = start + original->length[segment] - 1;
    const int count = boosted_count(original->length[segment], boost);
    refined->start[segment] = start*boost;
    refined->length[segment] = count;
    refined->inverse[segment] = original->inverse[segment]*boost;
    for (int index=0; index<count; index++) {
      fine[start*boost + index] = coarse[start]
        + (coarse[last] - coarse[start])*index/(count - 1);
    }
    fine[last*boost] = coarse[last];
  }
}

// Replace the coarse cubic by linear reads on a refined grid. The
// original power-law slopes still govern extrapolation at either end.
static void uniformize_spline(
  physics_spline* spline, // owned coarse cubic, replaced after preparation
  const int boost // refinement of each interval in each uniform segment
)
{
  const int count = boosted_count(spline->n, boost);
  physics_spline dense = {0};
  dense.n = count;
  dense.x = calloc1d(count);
  dense.y = calloc1d(count);
  refine_axis_physics(spline->x, &spline->axis, boost,
    dense.x, &dense.axis);
  if (1 == dense.axis.count) {
    dense.inverse_spacing = dense.axis.inverse[0];
  }
  dense.slope_low = spline->slope_low;
  dense.slope_high = spline->slope_high;

  for (int index=0; index<count; index++) {
    dense.y[index] = read_spline(spline, dense.x[index], 0);
  }

  destroy_spline(spline);
  *spline = dense;
}


// ---------------------------------------------------------------------------
// prepare_uniform_readers: convert every table to the dense uniform
// representation. The background and power splines refine in place.
//
// The nonlinear power needs more care: queries interpolate between
// redshift rows, so this routine also builds a denser uniform redshift
// axis and fills each new row by splining every fixed-k column, and
// both endpoint slopes, along redshift.
//
// The source-comparison mode returns immediately and keeps cubic reads
// of the input tables.
static void prepare_uniform_readers(physics_model_3pcf* model)
{
  if (model->source_readers) {
    return;
  }

  const int boost = model->table_boost;
  uniformize_spline(&model->linear, boost);
  uniformize_spline(&model->growth, boost);
  uniformize_spline(&model->omega_m_z, boost);
  for (int redshift=0; redshift<model->npower_z; redshift++) {
    uniformize_spline(model->nonlinear + redshift, boost);
  }

  const int old_count = model->npower_z;
  const int new_count = boosted_count(old_count, boost);
  const int nk = model->nonlinear[0].n;

  physics_spline* dense = calloc((size_t)new_count,
    sizeof(physics_spline));
  if (NULL == dense) {
    log_fatal("physics_3pcf: allocation failed");
    exit(1);
  }

  double* new_z = calloc1d(new_count);
  physics_axis new_axis;
  refine_axis_physics(model->power_z, &model->power_axis, boost,
    new_z, &new_axis);
  for (int redshift=0; redshift<new_count; redshift++) {
    dense[redshift] = uniform_storage(nk, model->nonlinear[0].x[0],
      model->nonlinear[0].x[nk - 1]);
  }

  // The same redshifts bracket every k column. Keep the actual cell
  // widths, including roundoff at a join, just as read_spline does.
  const physics_axis* axis = &model->power_axis;
  typedef struct {
    int index; // lower knot in the original redshift table
    double width; // redshift span of this cell
    double right; // distance from the lower knot in units of width
  } redshift_cell;
  redshift_cell* cells = malloc1d_generic(new_count, sizeof(redshift_cell));
  for (int row=0; row<new_count; row++) {
    const int index = piecewise_index(new_z[row], axis->count, axis->start,
      axis->length, axis->lower, axis->inverse, old_count);
    const double width = model->power_z[index + 1] - model->power_z[index];
    cells[row].index = index;
    cells[row].width = width;
    cells[row].right = (new_z[row] - model->power_z[index])/width;
  }
  double* factor = malloc1d(old_count);
  spline_factors_3pcf(old_count, factor);
  double* column = malloc1d(old_count);
  double* second = malloc1d(old_count);

  // Two extra columns carry the endpoint power-law slopes, so each
  // refined redshift row extrapolates in k with slopes interpolated
  // along redshift exactly like its interior values.
  for (int wave=0; wave<nk + 2; wave++) {
    for (int redshift=0; redshift<old_count; redshift++) {
      if (wave < nk) {
        column[redshift] = model->nonlinear[redshift].y[wave];
      } else {
        column[redshift] = wave == nk ? model->nonlinear[redshift].slope_low
          : model->nonlinear[redshift].slope_high;
      }
      if (!isfinite(column[redshift])) {
        log_fatal("physics_3pcf: nonfinite uniform spline sample");
        exit(1);
      }
    }

    // Fit each segment independently. Both solves at a shared endpoint
    // set its curvature to zero. Convert S''/2 to S'' only once per knot.
    for (int segment=0; segment<axis->count; segment++) {
      const int start = axis->start[segment];
      spline_line_3pcf(column + start, axis->length[segment],
        1.0/axis->inverse[segment], factor, second + start);
    }
    for (int row=0; row<old_count; row++) {
      second[row] *= 2.0;
    }
    for (int redshift=0; redshift<new_count; redshift++) {
      const redshift_cell cell = cells[redshift];
      const double value = cubic_value(column, second, cell.index,
        cell.width, cell.right);
      if (wave < nk) {
        dense[redshift].y[wave] = value;
      } else if (wave == nk) {
        dense[redshift].slope_low = value;
      } else {
        dense[redshift].slope_high = value;
      }
    }
  }
  free(second);
  free(factor);
  free(cells);

  for (int redshift=0; redshift<old_count; redshift++) {
    destroy_spline(model->nonlinear + redshift);
  }
  free(model->nonlinear);
  free(model->power_z);
  free(column);

  model->nonlinear = dense;
  model->power_z = new_z;
  model->power_axis = new_axis;
  model->npower_z = new_count;
}


// ---------------------------------------------------------------------------
// linear_read: linear interpolation on a piecewise-uniform grid, with zero
// outside the tabulated range. The radial preparation reads the
// source densities with it, so a node outside a source's support
// gets zero, and the linear rule matches fastnc's handling of those
// raw tables.
static double linear_read(
  const double* x, // piecewise-uniform coordinate nodes [count]
  const double* y, // samples [count]
  const int count, // node count
  const physics_axis* axis, // prepared segment metadata for x
  const double coordinate // query within the source support
)
{
  if (coordinate < x[0] || coordinate > x[count - 1]) {
    return 0.0;
  }

  const int index = piecewise_index(coordinate, axis->count, axis->start,
    axis->length, axis->lower, axis->inverse, count);
  const double fraction = (coordinate - x[index])/(x[index + 1] - x[index]);
  return LERP(y, index, fraction);
}


// ---------------------------------------------------------------------------
// trapezoid: the trapezoid rule on an irregular grid. Each interval
// contributes its width times the average of its endpoint values,
// which integrates the straight line between the two samples exactly.
static double trapezoid(
  const double* x, // increasing integration nodes [count]
  const double* y, // integrand samples [count]
  const int count // number of nodes
)
{
  double sum = 0.0;
  for (int index=0; index<count - 1; index++) {
    sum += 0.5*(x[index + 1] - x[index])*(y[index + 1] + y[index]);
  }
  return sum;
}


// ===========================================================================
// [SECTION] RADIAL KERNELS AND MODEL CONSTRUCTION
// ===========================================================================

// prepare_radial: build every radial table the Limber integrals read.
//
// Four products come out of this pass, all owned by the model:
//
//   1. kernel_lens: the lensing efficiency of every source bin on
//      the uniform kernel redshift grid, stored without the common
//      chi (1 + z) factor (next paragraphs): the stored row is the
//      Poisson prefactor (3/2) Omega_m (H0/c)^2 times the mean of the
//      source efficiency (chi_s - chi)/chi_s over the bin's
//      normalized source distribution, i.e. W_kappa / [chi (1 + z)].
//   2. kernel_shape, plus a source-grid variant: the NLA source
//      kernel, the normalized source density per unit comoving
//      distance n(z) dz/dchi, stored divided by chi (1 + z) (next
//      paragraph).
//   3. los_z, los_chi and los_dchi: the line-of-sight nodes, their
//      comoving distances and their integration weights in chi, from
//      a Gauss-Legendre rule in the scale factor (see the code below).
//   4. los_lens and los_shape: kernel_lens and the source-grid shape
//      kernel, resampled by cubic spline onto the LOS nodes.
//
// The combined lensing + alignment kernel of the NLA baseline carries
// a common factor chi (1 + z) that physically belongs to the lensing
// term alone; field_kernel_physics multiplies it onto the combined
// kernel. Dividing the shape kernel by chi (1 + z) here lets both
// terms share that later factor without changing the alignment part.
static void prepare_radial(physics_model_3pcf* model)
{
  const int nz = model->nsource;
  const int nlos = model->nlos;
  const int nkernel = model->kernel_nz;
  const double* source_z = model->source_z;
  const double* source_chi = model->source_chi;
  const double zmin = model->los_zmin;
  // Kernel and LOS support belong to the background, independently of
  // how many samples describe the source distribution within it.
  const double zmax = model->zmax;

  if (!((size_t)model->nbin*nkernel <= INT_MAX
        && (size_t)model->nbin*nlos <= INT_MAX)) {
    log_fatal("physics_3pcf: lensing kernel tables exceed the core "
      "allocator count");
    exit(1);
  }

  model->kernel_z = calloc1d(nkernel);
  model->kernel_chi = calloc1d(nkernel);
  model->kernel_growth = calloc1d(nkernel);
  model->kernel_lens = calloc1d((int)((size_t)model->nbin*nkernel));
  model->kernel_shape = calloc1d((int)((size_t)model->nbin*nkernel));
  model->los_lens = calloc1d((int)((size_t)model->nbin*nlos));
  model->los_shape = calloc1d((int)((size_t)model->nbin*nlos));
  model->los_z = calloc1d(nlos);
  model->los_chi = calloc1d(nlos);
#if defined(SIMDE_X86_AVX2_NATIVE)
  model->log_los_chi = calloc1d(nlos);
#endif
  model->los_dchi = calloc1d(nlos);
  // Sample the background once on the uniform kernel grid: redshift,
  // comoving distance and growth at every node.
  for (int node=0; node<nkernel; node++) {
    const double redshift = zmin + (zmax - zmin)*node/(nkernel - 1);
    model->kernel_z[node] = redshift;
    model->kernel_chi[node] = read_spline(&model->distance, redshift, 0);
    model->kernel_growth[node] = read_spline(&model->growth, redshift, 0);
  }
  // Line-of-sight rule. The projection integrates over comoving
  // distance chi from los_zmin to zmax. As in the Limber integrals of
  // cosmo2D.c, the integral is taken in the scale factor a = 1/(1 + z)
  // with a fixed Gauss-Legendre rule of order nlos on [amin, amax].
  //
  // The change of variable needs |dchi/da|. Since dz/da = -1/a^2,
  // |dchi/da| = 1/(a^2 dz/dchi). A node with scale factor a and
  // Gauss-Legendre weight w therefore stores
  //
  //   z = 1/a - 1,  chi(z),  dchi = w/(a^2 dz/dchi(z)),
  //
  // so a plain sum of f(chi)*dchi over the nodes is the rule applied
  // to int dchi f(chi).
  //
  // GSL returns the nodes in increasing a, which is decreasing z. Node
  // p is stored at index nlos - 1 - p, so los_z increases; the kernel
  // reads and the power rows below rely on that order, and the check
  // after the loop confirms it.
  const double amin = 1.0/(1.0 + zmax);
  const double amax = 1.0/(1.0 + zmin);
  gsl_integration_glfixed_table* rule = malloc_gslint_glfixed(nlos);
  for (int p=0; p<nlos; p++) {
    double a;
    double w;
    gsl_integration_glfixed_point(amin, amax, p, &a, &w, rule);
    const int node = nlos - 1 - p;
    const double redshift = 1.0/a - 1.0;
    model->los_z[node] = redshift;
    model->los_chi[node] = read_spline(&model->distance, redshift, 0);
    model->los_dchi[node] = w/(a*a*read_spline(&model->dz_dchi,
      redshift, 0));
    if (!(model->los_chi[node] > 0.0 && model->los_dchi[node] > 0.0)) {
      log_fatal("physics_3pcf: line-of-sight distance and weight must be "
        "positive");
      exit(1);
    }
#if defined(SIMDE_X86_AVX2_NATIVE)
    model->log_los_chi[node] = log(model->los_chi[node]);
#endif
  }
  gsl_integration_glfixed_table_free(rule);
  increasing_physics(model->los_z, nlos, 1);

  double* integrand = calloc1d(nz);
  double* source_shape = calloc1d(nz);

  // Lensing prefactor (3/2) Omega_m (H0/c)^2 of the Poisson equation.
  // cosmology.coverH0 = c/H0 in Mpc/h (structs.c), the speed of light of
  // the rest of CosmoLike, so 1/coverH0 is H0/c in h/Mpc, matching the
  // Mpc/h distances, and the prefactor carries units of (h/Mpc)^2.
  const double prefactor =
    1.5*model->omega_m/(cosmology.coverH0*cosmology.coverH0);

  // One pass per source bin: normalize the bin's source distribution,
  // build its lensing efficiency and NLA kernel on the kernel grid,
  // build the source-grid shape kernel, and resample both kernels
  // onto the LOS nodes.
  for (int bin=0; bin<model->nbin; bin++) {
    // Rows of this bin: density points at the input dn/dz, while lens
    // and nla_shape point at the bin's output rows on the kernel grid.
    const double* density = model->sources + (size_t)bin*nz;
    double* lens = model->kernel_lens + (size_t)bin*nkernel;
    double* nla_shape = model->kernel_shape + (size_t)bin*nkernel;
    // The input n(z) need not integrate to one; this norm divides it
    // out of every average below.
    const double redshift_norm = trapezoid(source_z, density, nz);
    if (!(redshift_norm > 0.0)) {
      log_fatal("physics_3pcf: empty source distribution");
      exit(1);
    }

    for (int node=0; node<nkernel; node++) {
      const double distance = model->kernel_chi[node];
      for (int source=0; source<nz; source++) {
        // Geometric lensing weight of one source at chi_s for a lens
        // at this node's distance: (chi_s - chi)/chi_s = 1 - chi/chi_s.
        // A source in front of the lens cannot be lensed by it and
        // contributes zero, which the ternary enforces.
        integrand[source] = source_chi[source] > distance
          ? density[source]*(1.0 - distance/source_chi[source]) : 0.0;
      }
      // The trapezoid integral over the sources, divided by the n(z)
      // norm, is the density-weighted mean efficiency of the bin.
      lens[node] = prefactor*trapezoid(source_z, integrand, nz)
        /redshift_norm;
      // NLA kernel sample: the source density per unit comoving
      // distance, n(z) dz/dchi, read at this kernel node's redshift.
      nla_shape[node] = linear_read(source_z, density, nz, &model->source_axis,
        model->kernel_z[node])*read_spline(&model->dz_dchi,
        model->kernel_z[node], 0);
    }

    // Normalize the NLA kernel to unit integral over chi, then remove
    // the common chi (1 + z) factor that field_kernel_physics
    // restores on the combined kernel.
    const double nla_norm = trapezoid(model->kernel_chi,
      nla_shape, nkernel);
    if (!(nla_norm > 0.0)) {
      log_fatal("physics_3pcf: empty sampled NLA source kernel");
      exit(1);
    }
    for (int node=0; node<nkernel; node++) {
      nla_shape[node] /= nla_norm*model->kernel_chi[node]
        *(1.0 + model->kernel_z[node]);
    }

    // The TATT residual reads the shape kernel on the source grid
    // itself, normalized over chi there: fastnc keeps this grid
    // separate from the kernel-grid NLA baseline, and so does this
    // port (see field_kernel_physics).
    for (int source=0; source<nz; source++) {
      integrand[source] = density[source]*model->source_jacobian[source];
    }

    const double shape_norm = trapezoid(source_chi, integrand, nz);
    if (!(shape_norm > 0.0)) {
      log_fatal("physics_3pcf: empty shape source kernel");
      exit(1);
    }

    for (int source=0; source<nz; source++) {
      // Only the actual observer sits at zero distance, where the
      // 1/chi factor would diverge; the observer hosts no sources, so
      // that endpoint stores zero. A source grid may instead begin at
      // a positive midpoint and then keeps its first density. The LOS
      // nodes themselves are strictly positive.
      source_shape[source] = 0.0 == source_chi[source] ? 0.0 : integrand[source]
        /(shape_norm*source_chi[source]*(1.0 + source_z[source]));
    }

    // Production interpolates in z, whose uniform pieces are supplied
    // explicitly. This changes only the lookup coordinate: LOS weights
    // still integrate over chi. The source-comparison mode keeps
    // fastnc's interpolation in chi; either route vanishes beyond the
    // source support.
    physics_spline lens_spline = model->source_readers
      ? make_reference_spline(model->kernel_chi, lens, nkernel)
      : make_natural_spline(model->kernel_z, lens, nkernel);
    physics_spline shape_spline = model->source_readers
      ? make_reference_spline(source_chi, source_shape, nz)
      : make_natural_spline(source_z, source_shape, nz);

    for (int node=0; node<nlos; node++) {
      const double coordinate = model->source_readers
        ? model->los_chi[node] : model->los_z[node];
      model->los_lens[(size_t)bin*nlos + node]
        = read_spline(&lens_spline, coordinate, 1);
      model->los_shape[(size_t)bin*nlos + node]
        = read_spline(&shape_spline, coordinate, 1);
    }

    destroy_spline(&lens_spline);
    destroy_spline(&shape_spline);
  }

  free(integrand);
  free(source_shape);
}


// ---------------------------------------------------------------------------
// physics_create_3pcf: validate and copy the supplied matter bispectrum,
// power, background and source arrays. The theory provider owns the matter
// prescription; this model owns the projection and alignment calculations.
// Prepare radial kernels on cubic tables, then install the dense linear
// production readers and refresh the power rows and kernel growth samples.
// Every worker subsequently reads immutable storage owned by this model.
physics_model_3pcf* physics_create_3pcf(const physics_input_3pcf* input)
{
  if (!(NULL != input)) {
    log_fatal("physics_3pcf: missing model input");
    exit(1);
  }
  if (!(input->nk >= 4 && input->nz >= 4 && input->nbin > 0
        && input->nlos >= 2 && input->kernel_nz >= 4)) {
    log_fatal("physics_3pcf: insufficient model grid dimensions");
    exit(1);
  }

  increasing_physics(input->k, input->nk, 1);
  increasing_physics(input->z, input->nz, 0);
  increasing_physics(input->chi, input->nz, 0);

  if (!(0.0 == input->z[0] && 0.0 == input->chi[0])) {
    log_fatal("physics_3pcf: background tables must start at z=chi=0");
    exit(1);
  }
  // The line of sight ends at the last background redshift. A positive
  // start keeps every node away from the observer, where the 1/chi
  // factors of the projection diverge.
  if (!(input->los_zmin > 0.0 &&
      input->los_zmin < input->z[input->nz - 1])) {
    log_fatal("physics_3pcf: los_zmin = %g must lie inside (0, %g), the "
      "supplied redshift range", input->los_zmin, input->z[input->nz - 1]);
    exit(1);
  }
  if (!(input->p_linear0 && input->p_nonlinear && input->growth
        && input->dz_dchi && input->sources)) {
    log_fatal("physics_3pcf: missing physical input table");
    exit(1);
  }
  if (!(fabs(input->growth[0] - 1.0) <= 1.0e-10)) {
    log_fatal("physics_3pcf: growth must be normalized to one at z=0");
    exit(1);
  }
  if ((NULL != input->omega_m_redshift && NULL == input->omega_m_z)
      || (NULL == input->omega_m_redshift && 0 != input->nomega)) {
    log_fatal("physics_3pcf: an independent matter-fraction axis needs "
      "both coordinates and fraction values");
    exit(1);
  }
  // The theory provider owns the full matter bispectrum and its
  // background. Missing B is an input error, never a request to fit it
  // locally from power. Linear power is still needed by the TATT vertices.
  if (NULL == input->baseline) {
    log_fatal(
      "physics_3pcf: a theory-supplied matter bispectrum is required");
    exit(1);
  }
  if (!isfinite(input->omega_m) || 0.0 >= input->omega_m) {
    log_fatal(
      "physics_3pcf: Omega_m0 must be finite and positive");
    exit(1);
  }
  if (NULL == input->omega_m_z) {
    log_fatal(
      "physics_3pcf: supplied B requires tabulated Omega_m(z)");
    exit(1);
  }

  if (!(0 == input->source_readers || 1 == input->source_readers)) {
    log_fatal("physics_3pcf: source_readers must be zero or one");
    exit(1);
  }
  if (!(NULL != input->source_z || 0 == input->nsource)) {
    log_fatal("physics_3pcf: nsource requires an independent source_z array");
    exit(1);
  }

  const int nsource = input->source_z ? input->nsource : input->nz;
  const double* source_z = input->source_z ? input->source_z : input->z;
  if (!(nsource >= 4)) {
    log_fatal("physics_3pcf: source grid needs at least four nodes");
    exit(1);
  }
  increasing_physics(source_z, nsource, 0);
  if (!(source_z[0] >= 0.0
        && source_z[nsource - 1] <= input->z[input->nz - 1])) {
    log_fatal("physics_3pcf: source grid lies outside the background range");
    exit(1);
  }

  physics_model_3pcf* model = calloc(1, sizeof(*model));
  if (NULL == model) {
    log_fatal("physics_3pcf: allocation failed");
    exit(1);
  }

  if (!(0 == input->nwindow
        || (input->nwindow >= 2 && NULL != input->window))) {
    log_fatal("physics_3pcf: pixel window needs at least two integer-ell "
      "samples or count zero");
    exit(1);
  }
  model->nwindow = input->nwindow;
  if (model->nwindow > 0) {
    model->window = calloc1d(model->nwindow);
    for (int index=0; index<model->nwindow; index++) {
      if (!(isfinite(input->window[index])
            && input->window[index] >= 0.0)) {
        log_fatal("physics_3pcf: pixel window samples must be finite and "
          "nonnegative");
        exit(1);
      }
      model->window[index] = input->window[index];
    }
  }

  model->baseline = baseline_create_3pcf(input->baseline);
  model->feedback = feedback_create_3pcf(input->feedback);
  model->nk = input->nk;
  model->nz = input->nz;
  model->nbin = input->nbin;
  model->nlos = input->nlos;
  model->los_zmin = input->los_zmin;
  model->kernel_nz = input->kernel_nz;
  model->source_readers = input->source_readers;
  model->table_boost = 0 == input->table_boost ? 8 : input->table_boost;
  if (!(model->table_boost >= 1)) {
    log_fatal("physics_3pcf: table_boost must be positive");
    exit(1);
  }
  model->npower_z = input->nz;
  model->nsource = nsource;
  model->zmax = input->z[input->nz - 1];
  model->power_z = calloc1d(input->nz);
  memcpy(model->power_z, input->z, (size_t)input->nz*sizeof(double));
  physics_axis* power_axis = &model->power_axis;
  power_axis->count = detect_uniform_segments(input->z, input->nz,
    1.0e-9, MAX_GRID_SEGMENTS, power_axis->start, power_axis->length,
    power_axis->lower, power_axis->inverse, "3pcf power redshift");
  physics_axis* source_axis = &model->source_axis;
  source_axis->count = detect_uniform_segments(source_z, nsource,
    1.0e-9, MAX_GRID_SEGMENTS, source_axis->start, source_axis->length,
    source_axis->lower, source_axis->inverse, "3pcf source redshift");
  model->omega_m = input->omega_m;

  const int nk = model->nk;
  const int nz = model->nz;
  double* logk = calloc1d(nk);
  double* logpower = calloc1d(nk);
  for (int index=0; index<nk; index++) {
    if (!(isfinite(input->p_linear0[index])
          && input->p_linear0[index] > 0.0)) {
      log_fatal("physics_3pcf: linear power must be positive");
      exit(1);
    }
    logk[index] = log(input->k[index]);
    logpower[index] = log(input->p_linear0[index]);
  }

  physics_axis wave_axis;
  wave_axis.count = detect_uniform_segments(logk, nk, 1.0e-9,
    MAX_GRID_SEGMENTS, wave_axis.start, wave_axis.length,
    wave_axis.lower, wave_axis.inverse, "3pcf log k");
  if (1 != wave_axis.count) {
    log_fatal(
      "physics_3pcf: power requires one uniform log-k segment");
    exit(1);
  }

  model->linear = model->source_readers
    ? make_reference_spline(logk, logpower, nk)
    : make_natural_spline(logk, logpower, nk);
  // Power and the supplied bispectrum describe the same cosmology.
  // Model construction never changes that spectrum's amplitude.

  model->nonlinear = calloc((size_t)nz, sizeof(physics_spline));
  if (NULL == model->nonlinear) {
    log_fatal("physics_3pcf: allocation failed");
    exit(1);
  }

  for (int redshift=0; redshift<nz; redshift++) {
    if (!(input->growth[redshift] > 0.0
          && input->dz_dchi[redshift] > 0.0)) {
      log_fatal("physics_3pcf: growth and dz/dchi must be positive");
      exit(1);
    }
    for (int index=0; index<nk; index++) {
      const double power = input->p_nonlinear[(size_t)redshift*nk + index];
      if (!(isfinite(power) && power > 0.0)) {
        log_fatal("physics_3pcf: nonlinear power must be positive");
        exit(1);
      }
      logpower[index] = log(power);
    }
    model->nonlinear[redshift] = model->source_readers
      ? make_reference_spline(logk, logpower, nk)
      : make_natural_spline(logk, logpower, nk);
  }

  if (model->source_readers) {
    model->distance = make_reference_spline(input->z, input->chi, nz);
    model->growth = make_reference_spline(input->z, input->growth, nz);
    model->dz_dchi = make_reference_spline(input->z, input->dz_dchi, nz);
  } else {
    model->distance = make_natural_spline(input->z, input->chi, nz);
    model->growth = make_natural_spline(input->z, input->growth, nz);
    model->dz_dchi = make_natural_spline(input->z, input->dz_dchi, nz);
  }

  model->source_z = calloc1d(nsource);
  model->source_chi = calloc1d(nsource);
  model->source_jacobian = calloc1d(nsource);
  memcpy(model->source_z, source_z, (size_t)nsource*sizeof(double));

  // When the source grid is the background redshift grid itself, copy
  // chi and dz/dchi directly, so the source nodes carry exactly the
  // background values. An independent source grid instead reads the
  // background splines on its nodes here, once, before any triangle or
  // covariance worker starts.
  const int same_source_grid = nsource == nz
    && 0 == memcmp(source_z, input->z, (size_t)nz*sizeof(double));
  for (int index=0; index<nsource; index++) {
    model->source_chi[index] = same_source_grid ? input->chi[index]
      : read_spline(&model->distance, source_z[index], 0);
    model->source_jacobian[index] = same_source_grid
      ? input->dz_dchi[index]
      : read_spline(&model->dz_dchi, source_z[index], 0);
    if (!(isfinite(model->source_jacobian[index])
          && model->source_jacobian[index] > 0.0)) {
      log_fatal("physics_3pcf: source background Jacobian is not positive");
      exit(1);
    }
  }

  increasing_physics(model->source_chi, nsource, 0);
  if (!(model->source_chi[0] >= 0.0)) {
    log_fatal("physics_3pcf: source distance is negative");
    exit(1);
  }
  if (!((size_t)input->nbin*nsource <= INT_MAX)) {
    log_fatal("physics_3pcf: source density table exceeds the core "
      "allocator count");
    exit(1);
  }

  model->sources = calloc1d((int)((size_t)input->nbin*nsource));
  for (size_t index=0; index<(size_t)input->nbin*nsource; index++) {
    if (!(isfinite(input->sources[index])
          && input->sources[index] >= 0.0)) {
      log_fatal("physics_3pcf: source densities must be nonnegative");
      exit(1);
    }
    model->sources[index] = input->sources[index];
  }

  for (int bin=0; bin<input->nbin; bin++) {
    if (!(0.0 != source_z[0]
          || 0.0 == model->sources[(size_t)bin*nsource])) {
      log_fatal("physics_3pcf: source density must vanish at z=0");
      exit(1);
    }
  }

  // An exact provider fraction may include non-pressureless massive
  // neutrinos. Its optional axis lets comparison inputs keep their own
  // fit anchors without changing the power/background grids.
  if (NULL != input->omega_m_z) {
    const int count = input->omega_m_redshift ? input->nomega : input->nz;
    const double* axis = input->omega_m_redshift
      ? input->omega_m_redshift : input->z;
    if (4 > count) {
      log_fatal(
        "physics_3pcf: Omega_m(z) needs at least four nodes");
      exit(1);
    }
    increasing_physics(axis, count, 0);
    if (0.0 != axis[0] || model->zmax > axis[count - 1]) {
      log_fatal(
        "physics_3pcf: Omega_m(z) must cover [0,zmax]");
      exit(1);
    }
    physics_axis segments;
    segments.count = detect_uniform_segments(axis, count, 1.0e-9,
      MAX_GRID_SEGMENTS, segments.start, segments.length, segments.lower,
      segments.inverse, "3pcf matter fraction");
    for (int node=0; node<count; node++) {
      if (!isfinite(input->omega_m_z[node])
          || 0.0 >= input->omega_m_z[node]) {
        log_fatal(
          "physics_3pcf: Omega_m(z) must be finite and positive");
        exit(1);
      }
    }
    model->omega_m_z = model->source_readers
      ? make_reference_spline(axis, input->omega_m_z, count)
      : make_natural_spline(axis, input->omega_m_z, count);
  }
  prepare_radial(model);
  prepare_uniform_readers(model);

  // The per-LOS power rows and the kernel growth samples must
  // come from the reader that production will use, so projected means
  // and covariance B queries read identical model values at an
  // identical redshift.
  model->los_power = calloc((size_t)3*model->nlos,
    sizeof(physics_power_row));
  if (NULL == model->los_power) {
    log_fatal("physics_3pcf: allocation failed");
    exit(1);
  }

  for (int node=0; node<model->nlos; node++) {
    for (int mode=0; mode<3; mode++) {
      model->los_power[(size_t)mode*model->nlos + node]
        = prepare_power_row(model, model->los_z[node], mode);
    }
  }

  for (int node=0; node<model->kernel_nz; node++) {
    model->kernel_growth[node] = read_spline(&model->growth,
      model->kernel_z[node], 0);
  }

  free(logk);
  free(logpower);

  return model;
}


// Return 1 only when the prepared model owns the same flat ln B bytes;
// return 0 for a missing model, different length or changed values. At
// boost = 1 the dense and supplied tables have equal lengths, so this
// can prove reuse without rebuilding. A boosted dense table has a
// different length and deliberately cannot match the supplied table.
int physics_matches_logb_3pcf(
  const physics_model_3pcf* owner, // prepared model owning the dense ln B table
  const double* values, // supplied contiguous flat ln B values
  const int count // number of supplied double values
)
{
  return NULL != owner &&
      baseline_matches_logb_3pcf(owner->baseline, values, count);
}

// ---------------------------------------------------------------------------
// physics_model_zmax_3pcf: the largest tabulated redshift of the model,
// the upper end of every valid redshift query; -1 for a NULL model.
double physics_model_zmax_3pcf(const physics_model_3pcf* model)
{
  return model ? model->zmax : -1.0;
}

// physics_destroy_3pcf: free every owned table; a NULL model is a no-op.
void physics_destroy_3pcf(physics_model_3pcf* model)
{
  if (NULL == model) {
    return;
  }

  destroy_spline(&model->linear);
  for (int index=0; index<model->npower_z; index++) {
    destroy_spline(model->nonlinear + index);
  }
  free(model->nonlinear);
  free(model->power_z);
  destroy_spline(&model->distance);
  destroy_spline(&model->growth);
  destroy_spline(&model->dz_dchi);
  destroy_spline(&model->omega_m_z);
  free(model->sources);
  free(model->source_z);
  free(model->source_chi);
  free(model->source_jacobian);
  free(model->kernel_z);
  free(model->kernel_chi);
  free(model->kernel_growth);
  free(model->kernel_lens);
  free(model->kernel_shape);
  free(model->los_z);
  free(model->los_chi);
#if defined(SIMDE_X86_AVX2_NATIVE)
  free(model->log_los_chi);
#endif
  free(model->los_dchi);
  free(model->los_lens);
  free(model->los_shape);
  free(model->los_power);
  baseline_destroy_3pcf(model->baseline);
  feedback_destroy_3pcf(model->feedback);
  free(model->window);
  free(model);
}


// ---------------------------------------------------------------------------
// physics_default_ia_3pcf: zero every IA parameter, then set the
// CosmoLike defaults:
//
//   zpivot         = 0.62, the pivot redshift
//   c1rho          = 0.01389, the C_1 rho_crit normalization of the
//                    tidal-alignment literature
//   power_mode     = 1, the z = 0 nonlinear power scaled by the
//                    squared growth factor D^2(z)
//   intrinsic_legs = -1, keeping every field placement
//
// All amplitudes stay zero, so the default model has no intrinsic alignment.
void physics_default_ia_3pcf(physics_ia_3pcf* parameters)
{
  if (!(NULL != parameters)) {
    log_fatal("physics_3pcf: missing alignment parameters");
    exit(1);
  }

  memset(parameters, 0, sizeof(*parameters));
  parameters->zpivot = 0.62;
  parameters->c1rho = 0.01389;
  parameters->power_mode = 1;
  parameters->intrinsic_legs = -1;
}


// ---------------------------------------------------------------------------
// physics_window_value_3pcf: read the angular pixel window at a real
// multipole. The samples sit at integer ell, so array index j holds
// ell = j and the read needs no search. Above the final sample the
// window drops to zero on purpose, even when that sample is nonzero.
// Do not interpolate that boundary into a gradual taper.
double physics_window_value_3pcf(
  const int count, // number of integer-ell samples; zero disables
  const double* window, // samples at ell = 0..count-1
  const double ell // real multipole to read
)
{
  if (!(count >= 0 && isfinite(ell) && (0 == count || NULL != window))) {
    log_fatal("physics_3pcf: window query needs finite ell and valid samples");
    exit(1);
  }
  if (0 == count) {
    return 1.0;
  }
  if (ell < 0.0) {
    return 1.0;
  }
  if (ell > count - 1) {
    return 0.0;
  }
  if (ell == count - 1) {
    return window[count - 1];
  }

  const int index = (int)ell;
  const double fraction = ell - index;
  return (1.0 - fraction)*window[index] + fraction*window[index + 1];
}


// ---------------------------------------------------------------------------
// physics_window_samples_3pcf: expose the owned window samples and
// their count; the model keeps ownership.
const double* physics_window_samples_3pcf(
  const physics_model_3pcf* model, // owner of the samples
  int* count // sample count, output
)
{
  if (!(model && count)) {
    log_fatal("physics_3pcf: missing window model or count output");
    exit(1);
  }
  *count = model->nwindow;
  return model->window;
}


// ---------------------------------------------------------------------------
// prepare_power_row: choose the P(k) tables for one power convention.
//
//   mode 0 = linear power at z = 0 scaled by the squared growth D^2(z)
//   mode 1 = nonlinear power at z = 0 scaled by D^2(z)
//   mode 2 = log P interpolated between the two nonlinear redshift
//            rows that bracket z
//
// The bracket comes from index arithmetic within the producer's uniform
// redshift segments; the source-comparison mode uses the same rule.
static physics_power_row prepare_power_row(
  const physics_model_3pcf* model, // owner of the power tables
  const double z, // redshift of the row
  const int mode // 0 linear*D^2, 1 nonlinear(z=0)*D^2, 2 nonlinear(z)
)
{
  physics_power_row row = {0};
  if (mode < 2) {
    row.lower = 0 == mode ? &model->linear : model->nonlinear;
    row.growth = read_spline(&model->growth, z, 0);
    return row;
  }

  const physics_axis* axis = &model->power_axis;
  const double bounded = fmax(model->power_z[0],
    fmin(model->power_z[model->npower_z - 1], z));
  const int index = piecewise_index(bounded, axis->count, axis->start,
    axis->length, axis->lower, axis->inverse, model->npower_z);

  row.lower = model->nonlinear + index;
  row.upper = row.lower + 1;
  row.fraction = (z - model->power_z[index])
    /(model->power_z[index + 1] - model->power_z[index]);
  row.growth = 1.0;
  return row;
}


// Interpolate the two dense uniform log-power rows. The caller has
// already checked that logk lies on their common grid. Locate its cell
// once and reuse the index and fraction in both rows.
static inline double uniform_power_row_log(
    const physics_power_row* row, const double logk
  )
{
  const physics_spline* lower = row->lower;
  const physics_spline* upper = row->upper;
  const double position = (logk - lower->x[0])*lower->inverse_spacing;
  const int index = (int)floor(fmax(0.0,
    fmin(lower->n - 2.0, position)));
  const double fraction = position - index;
  const double first = LERP(lower->y, index, fraction);
  const double second = LERP(upper->y, index, fraction);
  return first + row->fraction*(second - first);
}


// ---------------------------------------------------------------------------
// read_power_row_log: evaluate one prepared power row at log k. A
// single-table row multiplies its reader by the squared growth; a
// bracketing row interpolates log P linearly between its two redshift
// rows.
static double read_power_row_log(
  const physics_power_row* row, // prepared redshift bracket
  const double logk // natural log of the wave number
)
{
  if (NULL == row->upper) {
    return exp(read_log_power(row->lower, logk))*row->growth*row->growth;
  }

  const physics_spline* lower = row->lower;
  const physics_spline* upper = row->upper;
  if (lower->inverse_spacing > 0.0 && logk >= lower->x[0]
      && logk <= lower->x[lower->n - 1]) {
    // Both redshift rows share the same uniform log-k grid.
    return exp(uniform_power_row_log(row, logk));
  }

  // The source-comparison mode and the out-of-range endpoint power
  // laws keep this explicit scalar path; a production in-range query
  // never reaches it and never searches a grid.
  const double first = read_log_power(lower, logk);
  const double second = read_log_power(upper, logk);
  return exp(first + row->fraction*(second - first));
}


// ---------------------------------------------------------------------------
// read_power_row: the prepared-row evaluation of read_power_row_log,
// taking the wave number itself rather than its logarithm.
static double read_power_row(
    const physics_power_row* row,  // prepared spectrum at fixed redshift
    const double k                 // wavenumber in h/Mpc
  )
{
  return read_power_row_log(row, log(k));
}


// ---------------------------------------------------------------------------
// physics_power_3pcf: public power reader; mode selects the
// convention of prepare_power_row (0 linear times D^2, 1 nonlinear at
// z = 0 times D^2, 2 nonlinear interpolated in redshift).
double physics_power_3pcf(
  const physics_model_3pcf* model, // immutable physical tables
  const double k, // wave number, h/Mpc
  const double z, // redshift within the tabulated range
  const int mode // power convention of prepare_power_row
)
{
  if (!(model && isfinite(k) && k > 0.0 && isfinite(z)
        && z >= 0.0 && z <= model->zmax
        && mode >= 0 && mode <= 2)) {
    log_fatal("physics_3pcf: invalid power query");
    exit(1);
  }

  const physics_power_row row = prepare_power_row(model, z, mode);
  return read_power_row(&row, k);
}


// ---------------------------------------------------------------------------
// physics_feedback_power_3pcf: the paired baryon response ratio for
// the power spectrum; physics_grid_3pcf.c owns the physics.
double physics_feedback_power_3pcf(
  const physics_model_3pcf* model, // owner of the paired response
  const double k, // wave number, h/Mpc
  const double z, // redshift, nonnegative
  const double amplitude // shared log-response amplitude; zero is DMO
)
{
  if (!(model && isfinite(k) && k > 0.0
        && isfinite(z) && z >= 0.0)) {
    log_fatal("physics_3pcf: invalid power-response coordinates");
    exit(1);
  }

  return feedback_power_3pcf(model->feedback, k, z, amplitude);
}


// ---------------------------------------------------------------------------
// physics_feedback_bispectrum_3pcf: the paired baryon response ratio
// for the bispectrum, after validating the triangle.
double physics_feedback_bispectrum_3pcf(
  const physics_model_3pcf* model, // owner of the paired response
  const double* sides, // three wavevector lengths closing a triangle
  const double z, // redshift, nonnegative
  const double amplitude // shared log-response amplitude; zero is DMO
)
{
  if (!(model && sides && isfinite(z) && z >= 0.0)) {
    log_fatal("physics_3pcf: invalid bispectrum-response coordinates");
    exit(1);
  }

  triangle_physics(sides[0], sides[1], sides[2]);
  return feedback_bispectrum_3pcf(model->feedback, sides, z, amplitude);
}



// ===========================================================================
// [SECTION] TRIANGLE GEOMETRY AND TREE-LEVEL KERNELS
// ===========================================================================

// pair_cosine_physics: the cosine between two wavevectors whose sum
// has the third side's length. In a squeezed triangle the law of
// cosines subtracts nearly equal squares, so the code factors the
// difference of the two large squared lengths before dividing by the
// small side.
//
// For sides (epsilon, 1, 1) this keeps mu = -epsilon/2 even when
// epsilon squared falls below the precision of a number near one.
static double pair_cosine_physics(
  const double first, // length of one input side
  const double second, // length of the other input side
  const double opposite // length of the side closing the pair
)
{
  const double small = fmin(first, second);
  const double large = fmax(first, second);
  return (((opposite - large)*(opposite + large))/small - small)
    /(2.0*large);
}


// ---------------------------------------------------------------------------
// f2_physics: the second-order density kernel of standard perturbation theory,
//
//   F2(k1, k2) = 5/7 + (mu/2) (k1/k2 + k2/k1) + (2/7) mu^2,
//
// with mu the cosine between the two wavevectors (see the large-scale
// structure review of Bernardeau et al., arXiv:astro-ph/0112551). It
// weights the second-order density that gravity generates on the side
// closing the two input modes, and so drives the tree-level
// bispectrum.
static double f2_physics(
  const double first, // length of one input side
  const double second, // length of the other input side
  const double opposite // length of the side closing the pair
)
{
  const double small = fmin(first, second);
  const double large = fmax(first, second);
  const double cosine = pair_cosine_physics(small, large, opposite);

  if (cosine < -0.5) {
    // For nearly antiparallel equal sides F2 tends to zero, and its
    // usual three terms cancel at order unity. The code forms
    // one_plus = 1 + mu from another factored side difference, then
    // keeps the unequal-side correction with its physical sign; F2
    // can be negative for unequal antiparallel sides.
    const double difference = large - small;
    const double one_plus = 0.5*((opposite - difference)/small)
      *((opposite + difference)/large);
    return one_plus*(3.0 + 2.0*one_plus)/7.0
      + 0.5*cosine*(difference/small)*(difference/large);
  }

  return 5.0/7.0 + 0.5*(cosine*(small/large)
    + (cosine/small)*large) + 2.0/7.0*cosine*cosine;
}


// ---------------------------------------------------------------------------
// closing_cosine_physics: the cosine between a side and the closing
// vector, with the opposite sign convention to pair_cosine_physics.
// Either argument can be the short side, so the code chooses the
// factored subtraction accordingly to keep the squeezed-triangle
// precision.
static double closing_cosine_physics(
  const double first, // length of the input side
  const double closing, // length of the closing side
  const double opposite // length of the remaining side
)
{
  const double small = fmin(first, closing);
  const double large = fmax(first, closing);
  return (((large - opposite)*(large + opposite))/small + small)
    /(2.0*large);
}


// ---------------------------------------------------------------------------
// triangle_geometry: prepare every dimensionless factor of one
// triangle shape (see the struct comment for the frame convention).
// with_ia = 1 also fills the IA vertex shapes; the matter-only
// baseline passes 0 and skips that unused preparation.
static physics_triangle_geometry triangle_geometry(
  const double* sides, // three side lengths of one triangle
  const int with_ia // prepare IA shapes only when an IA reader will use them
)
{
  physics_triangle_geometry geometry;
  const double maximum = fmax(sides[0], fmax(sides[1], sides[2]));

  // Rescale by a power of two to prevent overflow in side products.
  // For normal, non-subnormal doubles the rescaling only shifts the
  // exponent field, so it is exact and cannot round away the small
  // difference between two nearly equal long sides.
  int exponent;
  frexp(maximum, &exponent);
  for (int leg=0; leg<3; leg++) {
    geometry.sides[leg] = scalbn(sides[leg], -exponent);
    if (!(geometry.sides[leg] > 0.0)) {
      log_fatal("physics_3pcf: triangle side ratio underflows double "
        "precision");
      exit(1);
    }
  }

  const double small = fmin(geometry.sides[0],
    fmin(geometry.sides[1], geometry.sides[2]));
  const double large = fmax(geometry.sides[0],
    fmax(geometry.sides[1], geometry.sides[2]));
  // The median uses comparisons only, so (epsilon,1,1) retains 1.
  const double middle = fmax(fmin(geometry.sides[0], geometry.sides[1]),
    fmin(fmax(geometry.sides[0], geometry.sides[1]), geometry.sides[2]));

  const double gap = large - middle;
  const int physical = gap <= small;

  double twice_area = 0.0;
  if (physical) {
    // Kahan's ordered form of Heron's formula gives 16*area squared.
    // Taking each square root separately avoids underflow from first
    // multiplying the two factors proportional to the shortest side.
    twice_area = 0.5*sqrt(large + (middle + small))*sqrt(small - gap)
      *sqrt(small + gap)*sqrt(large + (middle - small));
  }


  for (int cyclic=0; cyclic<3; cyclic++) {
    const double first = geometry.sides[cyclic];
    const double second = geometry.sides[(cyclic + 1)%3];
    const double third = geometry.sides[(cyclic + 2)%3];
    geometry.pair_cosine[cyclic]
      = pair_cosine_physics(first, second, third);
    if (physical) {
      geometry.first_x[cyclic]
        = -closing_cosine_physics(first, third, second);
      geometry.second_x[cyclic]
        = -closing_cosine_physics(second, third, first);
      geometry.first_y[cyclic] = -(twice_area/first)/third;
      geometry.second_y[cyclic] = (twice_area/second)/third;
      geometry.dot[cyclic] = geometry.pair_cosine[cyclic];
      const double sine = (twice_area/first)/second;
      geometry.sine_squared[cyclic] = sine*sine;
    } else {
      // Off-triangle sides appear while filling fastnc's rectangular
      // PUV interpolation grid: the triangle-coordinate table over
      // the perimeter p = ell1 + ell2 + ell3 and the side fractions
      // u = ell1/p, v = ell2/p, whose rectangular corners include
      // side combinations that close no triangle.
      //
      // fastnc clips the cosine to [-1, 1] and continues the vertex
      // construction (the continuation that puv_extension selects).
      // The same branch absorbs closure error within the direct
      // validator's roundoff tolerance. A valid triangle takes the
      // area branch above instead.
      const double cosine = fmax(-1.0, fmin(1.0,
        closing_cosine_physics(first, third, second)));
      geometry.first_x[cyclic] = -cosine;
      geometry.first_y[cyclic] = -sqrt(fmax(0.0, 1.0 - cosine*cosine));
      geometry.second_x[cyclic]
        = (-third - first*geometry.first_x[cyclic])/second;
      geometry.second_y[cyclic] = -first*geometry.first_y[cyclic]/second;
      geometry.dot[cyclic]
        = geometry.first_x[cyclic]*geometry.second_x[cyclic]
        + geometry.first_y[cyclic]*geometry.second_y[cyclic];
      geometry.sine_squared[cyclic]
        = 1.0 - geometry.dot[cyclic]*geometry.dot[cyclic];
    }

    geometry.gravity[cyclic] = f2_physics(first, second, third);

    geometry.ia_quadratic_shape[cyclic] = 0.0;
    geometry.ia_density_zero_shape[cyclic] = 0.0;
    geometry.ia_density_two_shape[cyclic] = 0.0;

    if (with_ia) {
      // Keep each of fastnc's parenthesized vertex expressions with
      // its original operation order; the IA coefficients multiply
      // them later. A baseline-only geometry skips this preparation
      // because nothing reads it.
      const double first_x = geometry.first_x[cyclic];
      const double first_y = geometry.first_y[cyclic];
      const double second_x = geometry.second_x[cyclic];
      const double second_y = geometry.second_y[cyclic];
      const double dot = geometry.dot[cyclic];
      geometry.ia_quadratic_shape[cyclic]
        = 0.25*(first_x*first_x - first_y*first_y
        + second_x*second_x - second_y*second_y)
        + 0.5*dot*first_x*second_x;
      geometry.ia_density_zero_shape[cyclic]
        = 2.0*first_x*first_x - first_y*first_y
        + 2.0*second_x*second_x - second_y*second_y;
      geometry.ia_density_two_shape[cyclic]
        = first_y*first_y + second_y*second_y;
    }
  }

  return geometry;
}


// ---------------------------------------------------------------------------
// tree_sum_physics: the tree-level bispectrum 2 [F2 P P + cyclic],
// arranged to stay finite in squeezed triangles. The two F2 terms
// containing the short side s can separately grow as 1/s even though
// their weighted sum stays finite, so the code combines their
// opposite large pieces before multiplying. With b, c the other two
// sides,
//
//   F2(s,b,c) = 13/28 + 2 mu_sb^2/7 + mu_sb s/(2 b)
//             + (c^2 - b^2)/(4 s^2),
//
// and the last piece multiplies the difference P(b) - P(c) directly,
// rather than two large products that a later subtraction would
// cancel. The same arrangement serves the tree-level matter
// diagnostic and the TATT vertices.
static double tree_sum_physics(
  const physics_triangle_geometry* geometry, // prepared shape factors
  const double* power // P(k) at the three side lengths [3]
)
{
  int shortest = 0;
  for (int leg=1; leg<3; leg++) {
    if (geometry->sides[leg] < geometry->sides[shortest]) {
      shortest = leg;
    }
  }

  const int next = (shortest + 1)%3;
  const int last = (shortest + 2)%3;
  const double small = geometry->sides[shortest];
  const double first = geometry->sides[next];
  const double second = geometry->sides[last];
  const double cosine1 = geometry->pair_cosine[shortest];
  const double cosine2 = geometry->pair_cosine[last];
  const double regular1 = 13.0/28.0 + 2.0*cosine1*cosine1/7.0
    + 0.5*cosine1*(small/first);
  const double regular2 = 13.0/28.0 + 2.0*cosine2*cosine2/7.0
    + 0.5*cosine2*(small/second);

  double difference = 0.0;
  if (first != second) {
    difference = 0.25*((second - first)/small)
      *(((second + first)/small)*(power[next] - power[last]));
  }

  return 2.0*(power[shortest]*(regular1*power[next]
    + regular2*power[last] + difference)
    + geometry->gravity[next]*power[next]*power[last]);
}


// ---------------------------------------------------------------------------
// triangle_physics: require three positive finite lengths that close
// into a triangle. The test allows a relative slack of 32*DBL_EPSILON
// on the triangle inequality.
//
// Callers often build the third side in floating point, for example
// from the law of cosines in the multipole integrator, and that
// construction can overshoot a degenerate triangle by a few units in
// the last place. A genuinely impossible triangle misses by far more
// than the slack.
static void triangle_physics(
  const double first, // first wavevector length
  const double second, // second wavevector length
  const double third // third wavevector length
)
{
  const double largest = fmax(first, fmax(second, third));
  const double sum = first + second + third;

  if (!(isfinite(sum) && first > 0.0 && second > 0.0
        && third > 0.0 && 2.0*largest <= sum*(1.0 + 32.0*DBL_EPSILON))) {
    log_fatal("physics_3pcf: wavevector lengths do not form a finite triangle");
    exit(1);
  }
}



// ===========================================================================
// [SECTION] MATTER BISPECTRUM (SUPPLIED TABLE, TREE LEVEL AND BARYONS)
// ===========================================================================

// baryon_physics: the baryonic correction ratio of the matter
// bispectrum. Takahashi et al. (arXiv:1911.07886) fitted the ratio of
// the bispectrum with baryons to the DMO one in the IllustrisTNG
// simulation TNG300-1. Every constant below copies that published fit,
// a function of the scale factor a = 1/(1 + z) and of log10 k on each
// leg.
//
// Per leg the ratio has three pieces:
//
// - a mild enhancement bump at intermediate k and low redshift
//   (amplitude0);
// - a Gaussian depression near k = 10 h/Mpc (amplitude1);
// - a strong power-law enhancement above the turnover scale.
//
// The simulation shows no baryon effect in the fitted range above
// z = 5, so the published ratio is one there and the function returns
// early.
//
// fb interpolates between DMO and the full fitted ratio,
//
//   return value = 1 + fb (transfer - 1),
//
// so fb = 0 keeps DMO and fb = 1 applies the complete fit.
// suppress_only = 1 caps the fitted ratio at one before scaling,
// keeping only the suppression.
static double baryon_physics(
  const double* sides, // three wave numbers, h/Mpc [3]
  const double z, // redshift; the fit sees no baryon effect above z = 5
  const double fb, // fraction of the fitted ratio to apply
  const int suppress_only // 1 caps the fitted ratio at one
)
{
  if (0.0 == fb || z >= 5.0) {
    return 1.0;
  }

  const double scale = 1.0/(1.0 + z);
  const double amplitude0 = scale > 0.5
    ? 0.068*pow(scale - 0.5, 0.47) : 0.0;
  const double mean0 = 0.018*scale + 0.837*scale*scale;
  const double width0 = 0.881*mean0;
  const double amplitude1 = scale > 0.2
    ? 1.052*pow(scale - 0.2, 1.41) : 0.0;
  const double mean1 = fabs(0.172 + 3.048*scale - 0.675*scale*scale);
  const double width1 = (0.494 - 0.039*scale)*mean1;
  const double turnover = 29.90 - 38.73*scale + 24.30*scale*scale;
  const double exponent = 0.563/(pow(scale/0.06, 0.02) + 1.0)/2.25;

  double transfer = 1.0;
  for (int leg=0; leg<3; leg++) {
    const double logk = log10(sides[leg]);
    const double scaled1 = (logk - mean1)/width1;
    transfer *= amplitude0*exp(-pow(fabs((logk - mean0)/width0), 2.346))
      - amplitude1*exp(-scaled1*scaled1)
      + pow(1.0 + pow(sides[leg]/turnover, 2.25), exponent);
  }

  if (suppress_only) {
    transfer = fmin(transfer, 1.0);
  }

  return 1.0 + fb*(transfer - 1.0);
}


// ---------------------------------------------------------------------------
// matter_prepared: read the provider's full matter bispectrum (component
// zero), or evaluate the tree-level diagnostic (component one). The latter
// uses the supplied linear power and the perturbative F2 vertex that TATT
// also needs. A full B table does not define a one-/three-halo split; that
// decomposition belongs to the theory provider, when its model has one.
static double matter_prepared(
  const physics_model_3pcf* model, // owner of B and power tables
  const double* sides, // three wave numbers [3]
  const double z, // redshift of the query
  const int component, // 0 supplied full B, 1 tree level
  const physics_power_row* prepared, // optional prepared linear row
  const physics_triangle_geometry* prepared_geometry // optional shape
)
{
  if (!(component <= 1)) {
    log_fatal(
      "physics_3pcf: supplied full B has no fitted one-/three-halo "
      "components");
    exit(1);
  }
  if (0 == component) {
    return baseline_bispectrum_3pcf(model->baseline, sides, z);
  }
  const physics_triangle_geometry geometry = prepared_geometry
    ? *prepared_geometry : triangle_geometry(sides, 0);
  const physics_power_row row = prepared ? *prepared
    : prepare_power_row(model, z, 0);
  double linear[3];
  for (int leg=0; leg<3; leg++) {
    linear[leg] = read_power_row(&row, sides[leg]);
  }
  return tree_sum_physics(&geometry, linear);
}


// ---------------------------------------------------------------------------
// physics_matter_3pcf: public matter-bispectrum query. It validates
// the triangle, reads the supplied B at z and applies
// the baryon ratio at the requested fb, with the fit's enhancement
// pieces allowed (suppress_only off).
double physics_matter_3pcf(
  const physics_model_3pcf* model, // immutable physical tables
  const double k1, // first wavevector length, h/Mpc
  const double k2, // second wavevector length, h/Mpc
  const double k3, // third wavevector length, h/Mpc
  const double z, // redshift within the tabulated range
  const int component, // 0 supplied full B, 1 tree level
  const double fb // baryon-ratio fraction; zero keeps DMO
)
{
  if (!(model && component >= 0 && component <= 3
        && isfinite(z) && z >= 0.0 && z <= model->zmax
        && isfinite(fb))) {
    log_fatal("physics_3pcf: invalid matter query");
    exit(1);
  }

  triangle_physics(k1, k2, k3);
  const double sides[3] = {k1, k2, k3};
  return matter_prepared(model, sides, z, component, NULL, NULL)
    *baryon_physics(sides, z, fb, 0);
}



// ===========================================================================
// [SECTION] TATT TENSOR ALGEBRA
// ===========================================================================

// ---------------------------------------------------------------------------
// ia_coefficients: the TATT amplitude coefficients at one redshift,
// in the conventions of Gomes et al. (arXiv:2601.09133). With the
// pivot ratio r = (1 + z)/(1 + zpivot) and the growth factor D(z),
//
//   C_1(z) = -A_1 r^eta1 (C_1 rho_crit) Omega_m / D(z),
//   C_2(z) =  A_2 r^eta2 5 (C_1 rho_crit) Omega_m / D(z)^2,
//   C_t    =  C_1(z) ct  (ct_mode 0, the fastnc convention)
//          or ct alone   (ct_mode 1).
//
// Public parameters entering these coefficients:
//
//   a1, eta1 = tidal-alignment amplitude A_1 and its redshift power
//   a2, eta2 = tidal-torque amplitude A_2 and its redshift power
//   bta      = density-weighting amplitude b_TA; C_1delta = b_TA C_1
//   ct       = velocity-shear amplitude (see C_t above)
//   c1rho    = the normalization C_1 rho_crit, 0.01389 by default
//
// Intrinsic-shape expansion. These are the coefficients of the TATT
// expansion of the intrinsic shear used by the two-point TATT spectra
// (Blazek et al. 2019, arXiv:1708.09247), so one set of amplitudes
// means the same in the two-point and three-point calculations:
//
//   gamma^I_ij = C_1 s_ij + C_1delta (delta s_ij)
//              + C_2 (s_ik s_kj - delta_ij s^2/3) + C_t t_ij.
//
// Symbols of the expansion (repeated indices are summed):
//
//   delta    = matter overdensity
//   delta_ij = Kronecker delta (identity tensor)
//   s_ij     = traceless tidal tensor; in Fourier space
//              (k_i k_j/k^2 - delta_ij/3) delta
//   s^2      = s_kl s_kl
//   t_ij     = velocity-shear tensor: the traceless part of the
//              difference between the normalized velocity divergence
//              and delta; the difference vanishes at linear order, so
//              t_ij starts at second order
//
// Vertex weights. The tensor equations read the combined weights of
// the tree-level vertex expansion of Gomes et al.:
//
//   code name  value                  paper label
//   linear     2 C_1                  c_1 (linear shape on one leg)
//   quadratic  2 C_2                  c_{2,1} + c_{2,2} (tidal torque)
//   density    2 b_TA C_1 - 4 C_2/3   c_{2,3} (density weighting)
//   velocity   -4 C_t/5               velocity-shear part of c_{2,1}
//
// The -4 C_2/3 piece of density is the density-shaped trace part of the
// tidal-torque operator.
//
// Check in the density-density-E bispectrum (ddE). Let P be the power
// selected by power_mode (linear in the paper), theta the angle between
// the density legs k_1 and k_2, and alpha_1, alpha_2 the angles of k_1
// and k_2 from the E-mode leg k_3. With
//
//   Sigma_+ = cos(2 alpha_1) + cos(2 alpha_2),
//
// the weights above give the ddE terms of Gomes et al.:
//
//   density weighting:  C_1delta Sigma_+ P(k_1) P(k_2)
//   tidal torque:       (C_2/3) Sigma_+ P(k_1) P(k_2)
//   velocity shear:     -(4 C_t/7) sin^2(theta) P(k_1) P(k_2)
//
// fastnc's tensor path, at the commit named at the top of this file,
// builds each second-order weight at half of these values. A comparison
// at equal a2, bta and ct therefore finds the second-order terms here
// twice as large, and equal ones when this code receives half of those
// three amplitudes.

static physics_ia_coefficients ia_coefficients(
  const physics_model_3pcf* model, // supplies Omega_m
  const physics_ia_3pcf* parameters, // public TATT parameters
  const double z, // redshift of the coefficients
  const double growth // growth factor D(z) at that redshift
)
{
  physics_ia_coefficients coefficients;
  const double ratio = (1.0 + z)/(1.0 + parameters->zpivot);
  const double c1 = -parameters->a1*pow(ratio, parameters->eta1)
    *parameters->c1rho*model->omega_m/growth;
  const double c2 = parameters->a2*pow(ratio, parameters->eta2)
    *5.0*parameters->c1rho*model->omega_m/(growth*growth);
  const double ct = 0 == parameters->ct_mode
    ? c1*parameters->ct : parameters->ct;
  coefficients.c1 = c1;
  coefficients.linear = 2.0*c1;
  coefficients.velocity = -4.0*ct/5.0;
  coefficients.quadratic = 2.0*c2;
  coefficients.density = 2.0*parameters->bta*c1 - 4.0*c2/3.0;

  // Diagnostics select one physical operator. The density-shaped
  // vertex contains the trace part of the tidal torque, so selecting
  // C_2 alone would assign that part to the wrong operator; the
  // tidal-torque diagnostic (3) therefore keeps -4 C_2/3 in the
  // density weight. Every residual keeps the same linear shapes on
  // its remaining intrinsic legs.
  if (0 != parameters->operator_component) {
    coefficients.velocity = 4 == parameters->operator_component
      ? -4.0*ct/5.0 : 0.0;
    coefficients.quadratic = 3 == parameters->operator_component
      ? 2.0*c2 : 0.0;
    coefficients.density = 2 == parameters->operator_component
      ? 2.0*parameters->bta*c1 : 0.0;
    if (3 == parameters->operator_component) {
      coefficients.density = -4.0*c2/3.0;
    }
  }

  return coefficients;
}


// ---------------------------------------------------------------------------
// ia_vertices: the second-order shape vertices of the three cyclic orderings.
//
// Helicity. A rank-two shape tensor splits into three helicity parts,
// labelled 0, 1 and 2 and measured about the output wavevector. The
// label plays the role of |m| in the spherical harmonics Y_2m with that
// wavevector as the pole: under a rotation by phi about it, part m
// changes by the phase exp(+-i m phi).
//
//   helicity 0 = part along the wavevector (a linear shape has only
//                this part)
//   helicity 1 = mixed part, one index along and one across
//   helicity 2 = part transverse to the wavevector
//
// Frame. For each cyclic ordering c the output wavevector sits on the
// positive x axis and triangle closure fixes the two input vectors.
// vertices[c][m] is the helicity-m second-order vertex of ordering c
// after removing the linear-alignment part.
//
// The gravity part joins a common tree sum later (ia_prepared adds it
// once at the end), which avoids cancellation between large squeezed
// cyclic terms; the tree array therefore stays zero here. Preparing
// three explicit vertices keeps each leg and orientation visible.
static void ia_vertices(
  const physics_triangle_geometry* geometry, // prepared shape factors
  const double* power, // P(k) at the three side lengths [3]
  const physics_ia_coefficients* coefficients, // vertex weights at z
  double vertices[3][3], // helicity vertices [cyclic][helicity], output
  double* tree, // gravity part per ordering, stays zero here [3]
  const int e_only // omit helicity one when only E correlators are requested
)
{
  const double root_two_thirds = sqrt(2.0/3.0);

  for (int cyclic=0; cyclic<3; cyclic++) {
    const int next = (cyclic + 1)%3;
    const double first_x = geometry->first_x[cyclic];
    const double first_y = geometry->first_y[cyclic];
    const double second_x = geometry->second_x[cyclic];
    const double second_y = geometry->second_y[cyclic];
    const double dot = geometry->dot[cyclic];
    const double pair_power = power[cyclic]*power[next];
    const double quadratic = coefficients->quadratic
      *geometry->ia_quadratic_shape[cyclic];
    const double density = 0.25*coefficients->density
      *geometry->ia_density_zero_shape[cyclic];
    const double velocity = coefficients->velocity*5.0/7.0
      *geometry->sine_squared[cyclic];
    vertices[cyclic][0] = 2.0*root_two_thirds*pair_power
      *(quadratic + density + velocity);
    if (!e_only) {
      vertices[cyclic][1] = -pair_power
        *(coefficients->quadratic + coefficients->density)
        *(first_x*first_y + second_x*second_y);
    }
    vertices[cyclic][2] = 2.0*pair_power
      *(0.5*coefficients->quadratic*dot*first_y*second_y
      + 0.25*coefficients->density
      *geometry->ia_density_two_shape[cyclic]);
    tree[cyclic] = 0.0;
  }
}


// ---------------------------------------------------------------------------
// tensor002, tensor022, tensor222: the field contractions. The digit
// labels name the fields, not their perturbation orders:
//
//   0 = scalar density
//   2 = rank-two intrinsic-shape tensor
//
// Thus 002 contains two densities and one shape, 022 one density and
// two shapes, and 222 three shapes.
//
// At tree order each contribution places one second-order vertex on a
// leg and linear fields on the remaining legs; the cyclic index tracks
// that leg placement. A helicity argument instead selects a tensor
// component relative to its wavevector and does not count perturbative
// powers.
//
// Linear shapes occupy helicity zero only, which explains the factors
// sqrt(2/3) that appear only when a helicity argument is zero.
static double tensor002(
  const double vertices[3][3], // second-order vertices [cyclic][helicity]
  const double* tree, // gravity tree part per ordering [3]
  const double linear, // linear-shape weight 2 C_1
  const int cyclic, // leg carrying the second-order vertex
  const int helicity // tensor component of the single shape leg
)
{
  return vertices[cyclic][helicity] + (0 == helicity
    ? sqrt(2.0/3.0)*linear*(tree[(cyclic + 1)%3] + tree[(cyclic + 2)%3])
    : 0.0);
}


// ---------------------------------------------------------------------------
// tensor022: one helicity component of the density-shape-shape
// bispectrum <delta gamma^I gamma^I>, the 022 term above. ia_prepared
// contracts it into dEE, EdE, EEd and their one-B partners.
//
// It is B_022^(m_2, m_3) of Gomes et al. (arXiv:2601.09133), Sec. II B
// (review of the intrinsic alignment bispectra). At tree order one leg
// carries the second-order field and the two others are linear:
//
// - second-order shape on the second shape leg (vertices[cyclic]);
// - second-order density on the density leg (tree[cyclic + 1]);
// - second-order shape on the first shape leg (vertices[cyclic + 2]).
//
// Legs. The density sits on leg cyclic, the first shape (helicity2)
// on leg cyclic + 1 and the second (helicity3) on leg cyclic + 2, all
// mod 3. vertices[c] is the vertex whose output is leg c + 2.
//
// Why sqrt(2/3). A linear shape is proportional to the unnormalized
// tensor k_i k_j/k^2 - delta_ij/3. The orthonormal helicity-zero basis
// tensor is N_0 times that tensor, with N_0 = sqrt(3/2) (Vlah, Chisari
// and Schmidt, arXiv:1910.08085, appendix on the helicity
// decomposition). A linear shape leg therefore has the component
// 1/N_0 = sqrt(2/3) times its weight linear (= 2 C_1) at helicity 0,
// and none at helicity 1 or 2. The paper writes this factor as the
// normalized Kronecker delta delta_{0,m}/N_0.
//
// ia_vertices leaves tree at zero and removes the linear-alignment
// part from the vertices, so the middle term adds nothing here;
// ia_prepared adds that part back once, after the contraction, when
// the request keeps it.
//
// Returns the component in (Mpc/h)^6. It is zero when both helicity
// arguments are nonzero.
static double tensor022(
  const double vertices[3][3], // second-order vertices [cyclic][helicity]
  const double* tree, // gravity tree part per ordering [3]
  const double linear, // linear-shape weight 2 C_1
  const int cyclic, // leg carrying the single density
  const int helicity2, // tensor component of the first shape leg
  const int helicity3 // tensor component of the second shape leg
)
{
  const double delta2 = 0 == helicity2 ? sqrt(2.0/3.0) : 0.0;
  const double delta3 = 0 == helicity3 ? sqrt(2.0/3.0) : 0.0;
  return delta2*linear*vertices[cyclic][helicity3]
    + delta2*delta3*linear*linear*tree[(cyclic + 1)%3]
    + delta3*linear*vertices[(cyclic + 2)%3][helicity2];
}


// ---------------------------------------------------------------------------
// tensor222: one helicity component of the shape-shape-shape
// bispectrum <gamma^I gamma^I gamma^I>, the 222 term above.
// ia_prepared contracts it into EEE (cyclic 0) and into EEB, BEE and
// EBE (cyclic 0, 1, 2 move the B leg).
//
// It is B_222^(m_1, m_2, m_3) of Gomes et al. (arXiv:2601.09133),
// Sec. II B, the form that corrects the index placement of Vlah et al.
// (arXiv:1910.08085). Each term puts the second-order shape vertex on
// one leg and linear shapes on the two others. Each linear leg brings
// linear = 2 C_1 and its helicity-zero weight sqrt(2/3) (see
// tensor022).
//
// Legs. helicity1, helicity2 and helicity3 sit on legs cyclic,
// cyclic + 1 and cyclic + 2, all mod 3. vertices[c] is the vertex
// whose output is leg c + 2.
//
// No leg carries a density, so there is no tree term. The
// linear-alignment part of the three vertices is the C_1^3 B_tree
// that ia_prepared adds back once to EEE when the request keeps it.
//
// Returns the component in (Mpc/h)^6. It is zero when two or more
// helicity arguments are nonzero.
static double tensor222(
  const double vertices[3][3], // second-order vertices [cyclic][helicity]
  const double linear, // linear-shape weight 2 C_1
  const int cyclic, // cyclic ordering of the three shape legs
  const int helicity1, // tensor component of the first shape leg
  const int helicity2, // tensor component of the second shape leg
  const int helicity3 // tensor component of the third shape leg
)
{
  const double delta1 = 0 == helicity1 ? sqrt(2.0/3.0) : 0.0;
  const double delta2 = 0 == helicity2 ? sqrt(2.0/3.0) : 0.0;
  const double delta3 = 0 == helicity3 ? sqrt(2.0/3.0) : 0.0;
  return linear*linear*(delta1*delta2*vertices[cyclic][helicity3]
    + delta2*delta3*vertices[(cyclic + 1)%3][helicity1]
    + delta3*delta1*vertices[(cyclic + 2)%3][helicity2]);
}


// ---------------------------------------------------------------------------
// ia_prepared: contract the tensor vertices into the 19 observable
// E/B shape components. These equations keep the source's factors of
// 1/2, sqrt(3/2) and 3/16: changing any of them changes the IA
// amplitude convention, so none of this is a speed optimization.
//
// The cyclic slot arrays below map output labels, not sorted side
// lengths; sorting only the k values would silently exchange
// source-bin kernels.
static void ia_prepared(
  const physics_model_3pcf* model, // owner of the power tables
  const physics_ia_3pcf* parameters, // public IA settings
  const physics_ia_coefficients* coefficients, // vertex weights at z
  const double* sides, // three wave numbers [3]
  const double z, // redshift of the evaluation
  const int remove_alignment, // 1 omits the linear-alignment part
  double* out, // 19 components, or the 7 all-E entries when e_only
  const physics_power_row* prepared, // optional prepared power row
  const physics_triangle_geometry* prepared_geometry, // optional shape
  const int e_only, // output[0..6] only; public API uses zero
  const double* cached_power // optional exact P(k1), P(k2) [2]
)
{
  if (0.0 == coefficients->quadratic && 0.0 == coefficients->density
      && 0.0 == coefficients->velocity
      && (remove_alignment || 0.0 == coefficients->linear)) {
    // With no quadratic shape vertex, subtracting the linear
    // alignment leaves exactly zero. This common NLA case needs no
    // power-spectrum reads.
    const int ncomponent = e_only ? 7 : 19;
    for (int index=0; index<ncomponent; index++) {
      out[index] = 0.0;
    }
    return;
  }

  const physics_power_row row = prepared ? *prepared
    : prepare_power_row(model, z, parameters->power_mode);

  double power[3];
  double vertices[3][3];
  double tree[3];
  for (int leg=0; leg<3; leg++) {
    power[leg] = cached_power && leg < 2
      ? cached_power[leg] : read_power_row(&row, sides[leg]);
  }

  // A projection owns one immutable triangle geometry for its whole
  // LOS sum and lends it here; a scalar query builds an identical
  // local one. Nothing keeps the geometry after this synchronous call
  // returns.
  physics_triangle_geometry local_geometry;
  const physics_triangle_geometry* geometry = prepared_geometry;
  if (NULL == geometry) {
    local_geometry = triangle_geometry(sides, 1);
    geometry = &local_geometry;
  }

  ia_vertices(geometry, power, coefficients, vertices, tree, e_only);
  const double linear = coefficients->linear;
  const double root_three_halves = sqrt(3.0/2.0);

  // Slot arrays map cyclic ordering c to the public 19-entry order.
  // Each label names the fields on legs 0, 1 and 2 in order (d is the
  // density, E and B are the two shape modes):
  //
  //    0 ddE    1 dEd    2 Edd    3 dEE    4 EEd    5 EdE    6 EEE
  //    7 ddB    8 dBd    9 Bdd   10 dEB   11 dBE   12 EBd   13 BEd
  //   14 BdE   15 EdB   16 EEB   17 EBE   18 BEE
  //
  // In ordering c the helicity arguments sit on legs c, c+1, c+2
  // (mod 3). Placement rules:
  //
  // - a 002 term has its single shape on leg c+2;
  // - a 022 term has its single density on leg c;
  // - the lone B of a mixed term sits on leg c+2 in the eb entries
  //   (helicities 0, 1 on legs c+1, c+2) but on leg c+1 in the be
  //   entries (helicities 1, 0).
  //
  // For example single_e = {0, 2, 1} sends c = 0, 1, 2 to ddE, Edd,
  // dEd, the entries whose E sits on leg c+2; the other arrays follow
  // the same placement rules.
  const int single_e[3] = {0, 2, 1};
  const int double_e[3] = {3, 5, 4};
  const int single_b[3] = {7, 9, 8};
  const int mixed_eb[3] = {10, 14, 12};
  const int mixed_be[3] = {11, 15, 13};
  const int double_e_b[3] = {16, 18, 17};

  for (int cyclic=0; cyclic<3; cyclic++) {
    out[single_e[cyclic]] = 0.5*(root_three_halves
      *tensor002(vertices, tree, linear, cyclic, 0)
      - tensor002(vertices, tree, linear, cyclic, 2));
    out[double_e[cyclic]] = root_three_halves/4.0
      *(root_three_halves*tensor022(vertices, tree, linear, cyclic, 0, 0)
      - tensor022(vertices, tree, linear, cyclic, 0, 2)
      - tensor022(vertices, tree, linear, cyclic, 2, 0));
    // The projection contracts only the seven all-E entries, so an
    // e_only caller skips the twelve B and mixed entries here;
    // omitting them changes no kept tensor or radial sum.
    if (!e_only) {
      out[single_b[cyclic]] = -tensor002(vertices, tree, linear, cyclic, 1);
      out[mixed_eb[cyclic]] = -sqrt(3.0/8.0)
        *tensor022(vertices, tree, linear, cyclic, 0, 1);
      out[mixed_be[cyclic]] = -sqrt(3.0/8.0)
        *tensor022(vertices, tree, linear, cyclic, 1, 0);
      out[double_e_b[cyclic]] = -3.0/8.0
        *tensor222(vertices, linear, cyclic, 0, 0, 1);
    }
  }

  out[6] = 3.0/16.0*(root_three_halves
    *tensor222(vertices, linear, 0, 0, 0, 0)
    - tensor222(vertices, linear, 0, 0, 0, 2)
    - tensor222(vertices, linear, 0, 2, 0, 0)
    - tensor222(vertices, linear, 0, 0, 2, 0));

  if (!remove_alignment && parameters->operator_component <= 1) {
    // Linear shapes carry helicity zero only, so the linear-alignment
    // contribution to an all-E correlator is C_1 to the number of
    // shape legs times B_tree. Adding it once here equals the sum of
    // its three placements. A TATT residual request
    // (remove_alignment) never subtracts these large terms because it
    // never adds them.
    const double total_tree = tree_sum_physics(geometry, power);
    const double c1 = coefficients->c1;
    for (int index=0; index<3; index++) {
      out[index] += c1*total_tree;
      out[index + 3] += c1*c1*total_tree;
    }
    out[6] += c1*c1*c1*total_tree;
  }
}


// ---------------------------------------------------------------------------
// physics_ia_bispectra_3pcf: public 19-component IA bispectrum query
// at one triangle and redshift (the header file lists the component
// order).
void physics_ia_bispectra_3pcf(
  const physics_model_3pcf* model, // immutable physical tables
  const physics_ia_3pcf* parameters, // public IA settings
  const double k1, // first wavevector length, h/Mpc
  const double k2, // second wavevector length, h/Mpc
  const double k3, // third wavevector length, h/Mpc
  const double z, // redshift within the tabulated range
  const int remove_alignment, // 1 removes C_1^p B_tree, all-E entries
  double* out // the 19 ordered components
)
{
  if (!(model && out && isfinite(z) && z >= 0.0
        && z <= model->zmax)) {
    log_fatal("physics_3pcf: invalid alignment query");
    exit(1);
  }
  // Finite IA parameters, 1 + z_pivot > 0, c1rho > 0, at most one
  // feedback model, and every mode switch in its range of
  // physics_3pcf.h (the Python adapter applies the same rule).
  if (!(parameters && isfinite(parameters->a1)
        && isfinite(parameters->eta1) && isfinite(parameters->a2)
        && isfinite(parameters->eta2) && isfinite(parameters->bta)
        && isfinite(parameters->ct) && isfinite(parameters->zpivot)
        && parameters->zpivot > -1.0 && isfinite(parameters->c1rho)
        && parameters->c1rho > 0.0 && isfinite(parameters->fb)
        && isfinite(parameters->feedback_amplitude)
        && (0.0 == parameters->fb
            || 0.0 == parameters->feedback_amplitude)
        && parameters->power_mode >= 0 && parameters->power_mode <= 2
        && parameters->ct_mode >= 0 && parameters->ct_mode <= 1
        && parameters->suppress_only >= 0 && parameters->suppress_only <= 1
        && parameters->operator_component >= 0
        && parameters->operator_component <= 4
        && parameters->intrinsic_legs >= -1
        && parameters->intrinsic_legs <= 7)) {
    log_fatal("physics_3pcf: invalid alignment or baryon parameters");
    exit(1);
  }
  triangle_physics(k1, k2, k3);

  const double sides[3] = {k1, k2, k3};
  const double growth = read_spline(&model->growth, z, 0);
  const physics_ia_coefficients coefficients = ia_coefficients(model,
    parameters, z, growth);

  ia_prepared(model, parameters, &coefficients, sides, z,
    remove_alignment, out, NULL, NULL, 0, NULL);
}


// ---------------------------------------------------------------------------
// physics_ia_same_shape_3pcf: evaluate many triangles that share one
// shape. A common shape occurs along every Limber integral and in
// scale scans of one configuration, so the function prepares the
// geometry once and validates the shape association before launching
// workers: changing one leg alone would require a different geometry.
void physics_ia_same_shape_3pcf(
  const physics_model_3pcf* model, // immutable physical tables
  const physics_ia_3pcf* parameters, // public IA settings
  const int npoint, // number of commonly scaled triangles
  const double* sides, // [npoint,3] sides sharing one shape
  const double* z, // redshift per triangle [npoint]
  const int remove_alignment, // 1 removes the linear-alignment part
  double* out // [npoint,19] components
)
{
  if (!(model && sides && z && out && npoint > 0)) {
    log_fatal("physics_3pcf: invalid common-shape IA buffers");
    exit(1);
  }
  // Finite IA parameters, 1 + z_pivot > 0, c1rho > 0, at most one
  // feedback model, and every mode switch in its range of
  // physics_3pcf.h (the Python adapter applies the same rule).
  if (!(parameters && isfinite(parameters->a1)
        && isfinite(parameters->eta1) && isfinite(parameters->a2)
        && isfinite(parameters->eta2) && isfinite(parameters->bta)
        && isfinite(parameters->ct) && isfinite(parameters->zpivot)
        && parameters->zpivot > -1.0 && isfinite(parameters->c1rho)
        && parameters->c1rho > 0.0 && isfinite(parameters->fb)
        && isfinite(parameters->feedback_amplitude)
        && (0.0 == parameters->fb
            || 0.0 == parameters->feedback_amplitude)
        && parameters->power_mode >= 0 && parameters->power_mode <= 2
        && parameters->ct_mode >= 0 && parameters->ct_mode <= 1
        && parameters->suppress_only >= 0 && parameters->suppress_only <= 1
        && parameters->operator_component >= 0
        && parameters->operator_component <= 4
        && parameters->intrinsic_legs >= -1
        && parameters->intrinsic_legs <= 7)) {
    log_fatal("physics_3pcf: invalid alignment or baryon parameters");
    exit(1);
  }

  triangle_physics(sides[0], sides[1], sides[2]);
  const physics_triangle_geometry geometry = triangle_geometry(sides, 1);

  for (int point=0; point<npoint; point++) {
    const double* triangle = sides + (size_t)point*3;
    triangle_physics(triangle[0], triangle[1], triangle[2]);
    if (!(isfinite(z[point]) && z[point] >= 0.0
          && z[point] <= model->zmax)) {
      log_fatal("physics_3pcf: invalid common-shape IA redshift");
      exit(1);
    }
    for (int leg=1; leg<3; leg++) {
      // Common-shape tolerance: every triangle must share one shape
      // for the prepared geometry to apply. Side ratios formed from a
      // common scaling agree to a few units in the last place, and
      // 64*DBL_EPSILON leaves room for a caller that scaled through
      // several rounded operations; a genuinely different shape
      // misses by far more.
      const double ratio = triangle[leg]/triangle[0];
      const double reference = sides[leg]/sides[0];
      if (!(fabs(ratio - reference)
            <= 64.0*DBL_EPSILON*fmax(fabs(reference), fabs(ratio)))) {
        log_fatal("physics_3pcf: IA same-shape inputs change a triangle "
          "side ratio");
        exit(1);
      }
    }
  }

  // Every point evaluates the same triangle shape at its own scale
  // and redshift: the workers share the one prepared geometry
  // read-only and write disjoint 19-entry output rows, so the
  // parallel loop needs no synchronization.
  #pragma omp parallel for if(!omp_in_parallel()) schedule(static)
  for (int point=0; point<npoint; point++) {
    const double growth = read_spline(&model->growth, z[point], 0);
    const physics_ia_coefficients coefficients = ia_coefficients(model,
      parameters, z[point], growth);
    ia_prepared(model, parameters, &coefficients, sides + (size_t)point*3,
      z[point], remove_alignment, out + (size_t)point*19, NULL,
      &geometry, 0, NULL);
  }
}


// ---------------------------------------------------------------------------
// field_kernel_physics: one source bin's radial kernel on the LOS
// nodes, with the common factor chi (1 + z) restored. The field
// argument selects the content, all on the same finite kernel grid:
//
//   -1 = combined G + C_1 W kernel of the NLA baseline
//    0 = lensing kernel G alone
//    1 = intrinsic kernel I = C_1 W alone
//
// G is the gravitational lensing efficiency, I the intrinsic-shape
// field, and W the normalized source density per unit distance.
//
// The NLA baseline splines G + C_1 W sampled on the lensing kernel
// grid, while the TATT residual uses the pure G and the source-grid W.
// Both represent the same continuum window, but their finite-grid
// errors differ in fastnc, and this implementation keeps that
// difference on purpose.
//
// G and I come out separately only when a placement diagnostic asks
// for one field; the ordinary total keeps the combined-kernel
// arithmetic.
static void field_kernel_physics(
  const physics_model_3pcf* model, // owner of the kernel tables
  const physics_ia_3pcf* parameters, // supplies C_1(z) for the I field
  const int bin, // source bin of the kernel
  const int field, // -1=G+I, 0=G, 1=I, on the same finite kernel grid
  double* out // kernel on the LOS nodes [nlos]
)
{
  if (!(model && out && bin >= 0 && bin < model->nbin)) {
    log_fatal("physics_3pcf: invalid source bin");
    exit(1);
  }
  // Finite IA parameters, 1 + z_pivot > 0, c1rho > 0, at most one
  // feedback model, and every mode switch in its range of
  // physics_3pcf.h (the Python adapter applies the same rule).
  if (!(parameters && isfinite(parameters->a1)
        && isfinite(parameters->eta1) && isfinite(parameters->a2)
        && isfinite(parameters->eta2) && isfinite(parameters->bta)
        && isfinite(parameters->ct) && isfinite(parameters->zpivot)
        && parameters->zpivot > -1.0 && isfinite(parameters->c1rho)
        && parameters->c1rho > 0.0 && isfinite(parameters->fb)
        && isfinite(parameters->feedback_amplitude)
        && (0.0 == parameters->fb
            || 0.0 == parameters->feedback_amplitude)
        && parameters->power_mode >= 0 && parameters->power_mode <= 2
        && parameters->ct_mode >= 0 && parameters->ct_mode <= 1
        && parameters->suppress_only >= 0 && parameters->suppress_only <= 1
        && parameters->operator_component >= 0
        && parameters->operator_component <= 4
        && parameters->intrinsic_legs >= -1
        && parameters->intrinsic_legs <= 7)) {
    log_fatal("physics_3pcf: invalid alignment or baryon parameters");
    exit(1);
  }

  const int count = model->kernel_nz;
  double* kernel = calloc1d(count);
  for (int node=0; node<count; node++) {
    const physics_ia_coefficients coefficients = ia_coefficients(model,
      parameters, model->kernel_z[node], model->kernel_growth[node]);
    const size_t index = (size_t)bin*count + node;
    kernel[node] = model->kernel_lens[index]
      + coefficients.c1*model->kernel_shape[index];
    if (0 == field) {
      kernel[node] = model->kernel_lens[index];
    } else if (1 == field) {
      kernel[node] = coefficients.c1*model->kernel_shape[index];
    }
  }

  physics_spline spline = model->source_readers
    ? make_reference_spline(model->kernel_chi, kernel, count)
    : make_natural_spline(model->kernel_z, kernel, count);
  for (int node=0; node<model->nlos; node++) {
    const double coordinate = model->source_readers
      ? model->los_chi[node] : model->los_z[node];
    out[node] = read_spline(&spline, coordinate, 1)
      *model->los_chi[node]*(1.0 + model->los_z[node]);
  }

  destroy_spline(&spline);
  free(kernel);
}


// ---------------------------------------------------------------------------
// physics_nla_kernel_3pcf: the combined NLA kernel G + C_1 W of one
// bin on the LOS nodes, with chi (1 + z) included.
void physics_nla_kernel_3pcf(
  const physics_model_3pcf* model, // immutable physical tables
  const physics_ia_3pcf* parameters, // supplies C_1(z)
  const int bin, // source bin
  double* out // combined kernel on the LOS nodes [nlos]
)
{
  field_kernel_physics(model, parameters, bin, -1, out);
}



// ===========================================================================
// [SECTION] LIMBER PROJECTION AND BATCHES
// ===========================================================================

// physics_projector_create_3pcf: precompute the radial weights of one
// ordered source-bin triplet.
//
// PHYSICAL DERIVATION & LOGIC FLOW
//   1. Target quantity: the flat-sky Limber projection of a
//      bispectrum,
//
//        b(ell1, ell2, ell3)
//          = int dchi W1(chi) W2(chi) W3(chi) / chi^4
//              * B(ell1/chi, ell2/chi, ell3/chi; z(chi)),
//
//      with W_i the radial kernel of leg i. The Gauss-Legendre weights
//      dchi turn the integral into a sum over LOS nodes, so each node
//      needs only the product weight dchi W1 W2 W3 / chi^4.
//   2. Baseline weight (weights[0..nlos-1]): the kernels from
//      field_kernel_physics already carry their chi (1 + z) factor,
//      so dchi K1 K2 K3 / chi^4 is the matter-baseline weight
//      directly.
//   3. Residual weights (seven more per node): the TATT residual
//      needs every placement of the intrinsic kernel on one, two or
//      three legs. The stored lensing and shape rows are each the
//      full kernel divided by chi (1 + z), so a product of three
//      rows is W_i W_j W_k / [chi^3 (1 + z)^3].
//
//      Multiplying by the common measure dchi (1 + z)^3 / chi cancels
//      the (1 + z) powers and completes the Limber factor 1/chi^4,
//      leaving dchi W_i W_j W_k / chi^4 for every placement. The
//      alignment amplitudes do not enter these kernels: they live in
//      the tensor values that multiply the weights at evaluation time.
//   4. The placement bitmask below gates diagnostics that keep only
//      one field placement.
physics_projection_3pcf* physics_projector_create_3pcf(
  const physics_model_3pcf* model, // borrowed; must outlive the projection
  const physics_ia_3pcf* parameters, // copied IA parameter set
  const int* bins // ordered source bins of the three legs [3]
)
{
  if (!(model && bins)) {
    log_fatal("physics_3pcf: missing projection model or bins");
    exit(1);
  }
  // Finite IA parameters, 1 + z_pivot > 0, c1rho > 0, at most one
  // feedback model, and every mode switch in its range of
  // physics_3pcf.h (the Python adapter applies the same rule).
  if (!(parameters && isfinite(parameters->a1)
        && isfinite(parameters->eta1) && isfinite(parameters->a2)
        && isfinite(parameters->eta2) && isfinite(parameters->bta)
        && isfinite(parameters->ct) && isfinite(parameters->zpivot)
        && parameters->zpivot > -1.0 && isfinite(parameters->c1rho)
        && parameters->c1rho > 0.0 && isfinite(parameters->fb)
        && isfinite(parameters->feedback_amplitude)
        && (0.0 == parameters->fb
            || 0.0 == parameters->feedback_amplitude)
        && parameters->power_mode >= 0 && parameters->power_mode <= 2
        && parameters->ct_mode >= 0 && parameters->ct_mode <= 1
        && parameters->suppress_only >= 0 && parameters->suppress_only <= 1
        && parameters->operator_component >= 0
        && parameters->operator_component <= 4
        && parameters->intrinsic_legs >= -1
        && parameters->intrinsic_legs <= 7)) {
    log_fatal("physics_3pcf: invalid alignment or baryon parameters");
    exit(1);
  }
  if (!(model->feedback || 0.0 == parameters->feedback_amplitude)) {
    log_fatal("physics_3pcf: nonzero paired feedback needs response tables "
      "in the physical model");
    exit(1);
  }
  for (int leg=0; leg<3; leg++) {
    if (!(bins[leg] >= 0 && bins[leg] < model->nbin)) {
      log_fatal("physics_3pcf: projection source bin is out of range");
      exit(1);
    }
  }

  const int count = model->nlos;
  if (!((size_t)8*count <= INT_MAX)) {
    log_fatal("physics_3pcf: projector weight tables exceed the core "
      "allocator count");
    exit(1);
  }

  physics_projection_3pcf* projection = calloc(1,
    sizeof(*projection));
  if (NULL == projection) {
    log_fatal("physics_3pcf: allocation failed");
    exit(1);
  }
  projection->model = model;
  projection->ia = *parameters;
  projection->weights = calloc1d((int)((size_t)8*count));
  projection->coefficients = calloc((size_t)count,
    sizeof(physics_ia_coefficients));
  if (NULL == projection->coefficients) {
    log_fatal("physics_3pcf: allocation failed");
    exit(1);
  }

  double* kernels = calloc1d((int)((size_t)3*count));
  for (int leg=0; leg<3; leg++) {
    const int field = parameters->intrinsic_legs < 0 ? -1
      : (parameters->intrinsic_legs >> leg)&1;
    // Spline C_1 W as a product: multiplying a splined W by C_1 at
    // the LOS node would change the established finite-grid baseline
    // convention.
    field_kernel_physics(model, parameters, bins[leg], field,
      kernels + (size_t)leg*count);
  }

  // One pass per LOS node: evaluate the IA coefficients at the node's
  // redshift, then form the baseline weight and the seven residual
  // placement weights from the stored kernel rows.
  for (int node=0; node<count; node++) {
    const double distance = model->los_chi[node];
    const double redshift = model->los_z[node];
    const double growth = read_spline(&model->growth, redshift, 0);
    projection->coefficients[node] = ia_coefficients(model,
      parameters, redshift, growth);

    double lens[3];
    double shape[3];
    for (int leg=0; leg<3; leg++) {
      lens[leg] = model->los_lens[(size_t)bins[leg]*count + node];
      shape[leg] = model->los_shape[(size_t)bins[leg]*count + node];
    }

    projection->weights[node] = model->los_dchi[node]
      *kernels[node]*kernels[count + node]*kernels[2*count + node]
      /pow(distance, 4);
    // Diagnostics that isolate a quadratic operator (2 to 4) carry no
    // matter baseline; the NLA diagnostic (1) keeps it.
    if (parameters->operator_component >= 2) {
      projection->weights[node] = 0.0;
    }

    const double measure = model->los_dchi[node]
      *pow(1.0 + redshift, 3)/distance;
    const double residual[7] = {
      lens[0]*lens[1]*shape[2],
      lens[0]*shape[1]*lens[2],
      shape[0]*lens[1]*lens[2],
      lens[0]*shape[1]*shape[2],
      shape[0]*shape[1]*lens[2],
      shape[0]*lens[1]*shape[2],
      shape[0]*shape[1]*shape[2]
    };

    for (int term=0; term<7; term++) {
      // placement[term] encodes which legs of residual[term] carry
      // the intrinsic kernel: bit j (value 2^j) is set when ordered
      // leg j+1 is intrinsic. The residual order above is
      // llI, lIl, Ill, lII, IIl, IlI, III, so the masks read
      // {4, 2, 1, 6, 3, 5, 7}, matching the intrinsic_legs convention
      // of physics_3pcf.h (4 = GGI, 3 = IIG).
      const int placement[7] = {4, 2, 1, 6, 3, 5, 7};
      projection->weights[(size_t)(term + 1)*count + node]
        = measure*residual[term];
      if (parameters->intrinsic_legs >= 0
          && parameters->intrinsic_legs != placement[term]) {
        projection->weights[(size_t)(term + 1)*count + node] = 0.0;
      }
    }
  }

  free(kernels);

  return projection;
}


// ---------------------------------------------------------------------------
// physics_projector_destroy_3pcf: free the owned weights and
// coefficients; a NULL projection is a no-op.
void physics_projector_destroy_3pcf(physics_projection_3pcf* projection)
{
  if (NULL != projection) {
    free(projection->weights);
    free(projection->coefficients);
    free(projection);
  }
}


// ---------------------------------------------------------------------------
// physics_projected_3pcf: the Limber-projected bispectrum of one
// prepared triplet at one angular triangle. component 0 returns the
// total E-mode prediction, 1 the matter baseline with NLA kernels,
// and 2 the TATT residual alone.
double physics_projected_3pcf(
  const physics_projection_3pcf* projection, // prepared radial weights
  const double ell1, // first angular Fourier side
  const double ell2, // second angular Fourier side
  const double ell3, // closing side
  const int component // 0 total E, 1 matter baseline, 2 TATT residual
)
{
  if (!(projection && component >= 0 && component <= 2)) {
    log_fatal("physics_3pcf: invalid projected component");
    exit(1);
  }

  triangle_physics(ell1, ell2, ell3);

  const physics_model_3pcf* model = projection->model;
  const int count = model->nlos;
  const double angular_sides[3] = {ell1, ell2, ell3};
  const physics_triangle_geometry geometry = triangle_geometry(angular_sides,
    1 != component);

  double baseline = 0.0;
  double residual = 0.0;
  // Walk the LOS nodes in fixed order: each node scales the angular
  // sides to k = ell/chi, evaluates the matter bispectrum with its
  // baryon and feedback ratios and the seven all-E residual terms,
  // and contracts them with the node's precomputed weights. The
  // weights carry all tomography, so one matter-bispectrum evaluation
  // and one tensor evaluation per node suffice.
  for (int node=0; node<count; node++) {
    const double distance = model->los_chi[node];
    const double redshift = model->los_z[node];
    const double sides[3] = {ell1/distance, ell2/distance, ell3/distance};

    if (2 != component) {
      baseline += projection->weights[node]*matter_prepared(model,
        sides, redshift, 0,
        model->los_power + node,
        &geometry)
        *baryon_physics(sides, redshift, projection->ia.fb,
        projection->ia.suppress_only)
        *feedback_bispectrum_3pcf(model->feedback, sides, redshift,
        projection->ia.feedback_amplitude);
    }

    if (1 != component) {
      double intrinsic[19];
      ia_prepared(model, &projection->ia, projection->coefficients + node,
        sides, redshift, 1, intrinsic, model->los_power
        + (size_t)projection->ia.power_mode*count + node,
        &geometry, 1, NULL);
      for (int term=0; term<7; term++) {
        residual += projection->weights[(size_t)(term + 1)*count + node]
          *intrinsic[term];
      }
    }
  }

  return baseline + residual;
}


// ---------------------------------------------------------------------------
// physics_projected_puv_extension_3pcf: evaluate the TATT residual
// for a corner of the rectangular PUV interpolation grid (defined at
// triangle_geometry's off-triangle branch). The rectangular grid
// contains corners that close no triangle, so this entry point skips
// the strict validator and follows the source's continuation: clipped
// vertex angles, and zero at a zero closing side.
double physics_projected_puv_extension_3pcf(
  const physics_projection_3pcf* projection, // prepared radial weights
  const double ell1, // first side of the rectangular corner
  const double ell2, // second side of the rectangular corner
  const double ell3 // closing side; zero returns zero
)
{
  if (!(projection && isfinite(ell1) && isfinite(ell2)
        && isfinite(ell3) && ell1 > 0.0 && ell2 > 0.0 && ell3 >= 0.0)) {
    log_fatal("physics_3pcf: invalid source PUV interpolation corner");
    exit(1);
  }

  if (0.0 == ell3) {
    return 0.0;
  }

  const physics_model_3pcf* model = projection->model;
  const int count = model->nlos;
  const double angular_sides[3] = {ell1, ell2, ell3};
  const physics_triangle_geometry geometry = triangle_geometry(angular_sides,
    1);

  double sum = 0.0;
  for (int node=0; node<count; node++) {
    const double distance = model->los_chi[node];
    const double sides[3] = {ell1/distance, ell2/distance, ell3/distance};
    double intrinsic[19];
    ia_prepared(model, &projection->ia, projection->coefficients + node,
      sides, model->los_z[node], 1, intrinsic, model->los_power
      + (size_t)projection->ia.power_mode*count + node,
      &geometry, 1, NULL);
    for (int term=0; term<7; term++) {
      // fastnc's IA bispectrum class passes each component through
      // numpy's nan_to_num, which replaces every non-finite entry
      // with zero. Keep that replacement for the interpolation fill
      // only: a failed direct physical evaluation must stay visible.
      if (isfinite(intrinsic[term])) {
        sum += projection->weights[(size_t)(term + 1)*count + node]
          *intrinsic[term];
      }
    }
  }

  return sum;
}


// ---------------------------------------------------------------------------
// same_ia_parameters: exact field comparison; a batch requires
// identical IA settings, not merely physically equivalent ones.
static int same_ia_parameters(
    const physics_ia_3pcf* first,  // first alignment prescription
    const physics_ia_3pcf* second  // second prescription to compare
  )
{
  return first->a1 == second->a1 && first->eta1 == second->eta1
    && first->a2 == second->a2 && first->eta2 == second->eta2
    && first->bta == second->bta && first->ct == second->ct
    && first->zpivot == second->zpivot && first->c1rho == second->c1rho
    && first->fb == second->fb && first->power_mode == second->power_mode
    && first->ct_mode == second->ct_mode
    && first->suppress_only == second->suppress_only
    && first->operator_component == second->operator_component
    && first->intrinsic_legs == second->intrinsic_legs
    && first->feedback_amplitude == second->feedback_amplitude;
}


// ---------------------------------------------------------------------------
// physics_projection_batch_create_3pcf: validate the projectors and
// repack their weights so that, at one LOS node and term, the values
// of all triplets sit in adjacent doubles. The evaluation loop then
// loads a pair of triplets with one unaligned SIMD read instead of
// gathering across the separate projector arrays.
physics_projection_batch_3pcf* physics_projection_batch_create_3pcf(
  const int nprojection, // number of ordered source-triplet outputs
  physics_projection_3pcf* const* projections // validated before any worker
)
{
  if (!(nprojection > 0 && projections && projections[0]
        && projections[0]->model)) {
    log_fatal("physics_3pcf: invalid prepared projection batch");
    exit(1);
  }

  const physics_projection_3pcf* first = projections[0];
  const int count = first->model->nlos;

  if (!(count > 0 && (size_t)count <= SIZE_MAX/8)) {
    log_fatal("physics_3pcf: prepared projection radial size overflows");
    exit(1);
  }
  const size_t rows = (size_t)count*8;
  if (!((size_t)nprojection <= SIZE_MAX/rows)) {
    log_fatal("physics_3pcf: prepared projection weight count overflows");
    exit(1);
  }
  const size_t nweight = rows*(size_t)nprojection;
  if (!(nweight <= INT_MAX)) {
    log_fatal("physics_3pcf: prepared projection weights exceed the core "
      "allocator count");
    exit(1);
  }

  for (int triplet=0; triplet<nprojection; triplet++) {
    if (!(projections[triplet]
          && projections[triplet]->model == first->model
          && same_ia_parameters(&projections[triplet]->ia, &first->ia))) {
      log_fatal("physics_3pcf: batch projections must share one model and "
        "the same IA parameters");
      exit(1);
    }
  }

  physics_projection_batch_3pcf* batch = calloc(1, sizeof(*batch));
  if (NULL == batch) {
    log_fatal("physics_3pcf: allocation failed");
    exit(1);
  }

  batch->first = first;
  batch->nprojection = nprojection;
  batch->weights = calloc1d((int)nweight);

  // Transpose the per-projector [term,node] storage into the packed
  // [node][term][triplet] order, copying every weight exactly once
  // during this serial construction.
  for (int node=0; node<count; node++) {
    for (int term=0; term<8; term++) {
      const size_t target = ((size_t)node*8 + term)*nprojection;
      for (int triplet=0; triplet<nprojection; triplet++) {
        batch->weights[target + triplet]
          = projections[triplet]->weights[(size_t)term*count + node];
      }
    }
  }

  // With the linear tree removed, each IA placement contains exactly one
  // second-order vertex. Every other intrinsic leg supplies C1. Collect
  // the weights by the location of that vertex, in ddE, dEd, Edd order.
  // In particular, dEE contributes to both ddE and dEd. A single-operator
  // or single-placement diagnostic retains its seven separate terms.
  if (0 == first->ia.operator_component && first->ia.intrinsic_legs < 0) {
    const size_t reduced_rows = (size_t)count*3;
    batch->residual = calloc1d((int)(reduced_rows*nprojection));
    for (int node=0; node<count; node++) {
      const physics_ia_coefficients* c = first->coefficients + node;
      const double a = c->c1;
      // Each contribution has at most seven factors (a weight, two
      // linear IA amplitudes, two powers, one shape and its coefficient).
      // Bounding each by 2^100 leaves over 300 binary exponents for sums.
      // Larger or nonfinite inputs use the original per-placement checks.
      if (!(fabs(a) < 0x1p100 && fabs(c->quadratic) < 0x1p100
          && fabs(c->velocity) < 0x1p100 && fabs(c->density) < 0x1p100)) {
        free(batch->residual);
        batch->residual = NULL;
        break;
      }
      double* out = batch->residual + (size_t)node*3*nprojection;
      const double* w = batch->weights + (size_t)node*8*nprojection;
      for (int i=0; i<nprojection; i++) {
        for (int term=1; term<8; term++) {
          if (!(fabs(w[term*nprojection+i]) < 0x1p100)) {
            free(batch->residual);
            batch->residual = NULL;
            return batch;
          }
        }
        const double dEE = w[4*nprojection+i];
        const double EEd = w[5*nprojection+i];
        const double EdE = w[6*nprojection+i];
        const double triple = a*a*w[7*nprojection+i];
        out[i] = w[nprojection+i] + a*(dEE+EdE) + triple;
        out[nprojection+i] = w[2*nprojection+i] + a*(dEE+EEd) + triple;
        out[2*nprojection+i] = w[3*nprojection+i] + a*(EEd+EdE) + triple;
      }
    }
  }

  return batch;
}


// ---------------------------------------------------------------------------
// physics_projection_batch_destroy_3pcf: free the packed weights; a
// NULL batch is a no-op, and the borrowed first projector and model
// stay with their owners.
void physics_projection_batch_destroy_3pcf(
  physics_projection_batch_3pcf* batch // borrowed projector/model stay owned
)
{
  if (NULL != batch) {
    free(batch->residual);
    free(batch->weights);
    free(batch);
  }
}


// ---------------------------------------------------------------------------
// projected_node_physics: the shared per-node physics of both batch
// layouts. The caller initializes intrinsic[19] and preserves the
// accumulation order; this helper changes no triangle geometry, power
// prescription, baryon convention or PUV treatment between the two
// layouts, so both produce identical per-node physics.
static double projected_node_physics(
  const physics_projection_3pcf* first, // shared coefficients and model
  const double* angular_sides, // the triangle's three multipoles [3]
  const physics_triangle_geometry* geometry, // shared prepared shape
  const int node, // LOS node index
  const int component, // 0 total, 1 baseline, 2 residual
  const int puv_extension, // nonzero zeroes non-finite residual terms
  double* intrinsic, // 19-entry scratch; the first seven are filled
  const double* cached_power // optional exact P(k1), P(k2) [2]
)
{
  const physics_model_3pcf* model = first->model;
  const int count = model->nlos;
  const double distance = model->los_chi[node];
  const double redshift = model->los_z[node];
  const double sides[3] = {angular_sides[0]/distance,
    angular_sides[1]/distance, angular_sides[2]/distance};

  double baseline = 0.0;
  if (2 != component) {
    baseline = matter_prepared(model,
      sides, redshift, 0, model->los_power + node, geometry)
      *baryon_physics(sides, redshift,
      first->ia.fb, first->ia.suppress_only)
      *feedback_bispectrum_3pcf(model->feedback, sides, redshift,
      first->ia.feedback_amplitude);
  }

  if (1 != component) {
    ia_prepared(model, &first->ia, first->coefficients + node,
      sides, redshift, 1, intrinsic, model->los_power
      + (size_t)first->ia.power_mode*count + node, geometry, 1,
      cached_power);
    if (puv_extension) {
      for (int term=0; term<7; term++) {
        if (!isfinite(intrinsic[term])) {
          intrinsic[term] = 0.0;
        }
      }
    }
  }

  return baseline;
}


// ---------------------------------------------------------------------------
// physics_projected_batch_3pcf: project one triangle for many ordered
// source triplets at once. The expensive three-dimensional physics
// depends on the triangle and redshift only, whereas tomography enters
// through the radial weights, so the function evaluates the physics
// once per LOS node and contracts it with every triplet.
//
// It keeps no array with dimensions [triangle, z, triplet, IA term]: a
// caller supplies one output vector per worker, and each output
// accumulates its LOS nodes in fixed order.
void physics_projected_batch_3pcf(
  const int nprojection,                      // ordered source triplets
  physics_projection_3pcf* const* projections, // shared model and IA
  const double ell1,                          // first Fourier side
  const double ell2,                          // second Fourier side
  const double ell3,                          // closing side
  const int component,                        // 0 total, 1 baseline, 2 IA
  const int puv_extension,                    // nonzero: PUV corner rules
  double* out                                 // [nprojection]
)
{
  if (!(nprojection > 0 && projections && out
        && component >= 0 && component <= 2)) {
    log_fatal("physics_3pcf: invalid batch projection input");
    exit(1);
  }
  const physics_projection_3pcf* first = projections[0];
  if (!(NULL != first)) {
    log_fatal("physics_3pcf: missing batch projection");
    exit(1);
  }
  if (!puv_extension) {
    triangle_physics(ell1, ell2, ell3);
  } else {
    if (!(2 == component && isfinite(ell1) && isfinite(ell2)
          && isfinite(ell3) && ell1 > 0.0 && ell2 > 0.0 && ell3 >= 0.0)) {
      log_fatal("physics_3pcf: invalid batch PUV corner");
      exit(1);
    }
  }

  for (int triplet=0; triplet<nprojection; triplet++) {
    if (!(projections[triplet]
          && projections[triplet]->model == first->model
          && same_ia_parameters(&projections[triplet]->ia, &first->ia))) {
      log_fatal("physics_3pcf: batch projections must share one model and "
        "the same IA parameters");
      exit(1);
    }
    out[triplet] = 0.0;
  }

  if (puv_extension && 0.0 == ell3) {
    return;
  }

  const physics_model_3pcf* model = first->model;
  const int count = model->nlos;
  const double angular_sides[3] = {ell1, ell2, ell3};
  const physics_triangle_geometry geometry = triangle_geometry(angular_sides,
    1 != component);
  for (int node=0; node<count; node++) {
    double intrinsic[19] = {0.0};
    const double baseline = projected_node_physics(first, angular_sides,
      &geometry, node, component, puv_extension, intrinsic, NULL);

    // Each source triplet projects the same three-dimensional matter
    // and intrinsic bispectra through its own radial kernels.
    // scalar: for one triplet at this LOS node,
    //
    //   out[triplet] += projections[triplet]->weights[node]*baseline;
    //   out[triplet] += projections[triplet]->weights[index]
    //     *intrinsic[term];
    //
    // with index = (term + 1)*count + node for each of the seven IA
    // terms. The intrinsic tensor values are shared by all triplets.
    //
    // The vector loop runs those statements for two triplets at once:
    // lane 0 holds triplet and lane 1 holds triplet + 1. The lanes
    // never mix; each continues its own radial sum in node order, and
    // the scalar branch below finishes an odd final triplet.
    int triplet = 0;
    for (; triplet + 1<nprojection; triplet += 2) {
      const double* restrict first_weights = projections[triplet]->weights;
      const double* restrict second_weights
        = projections[triplet + 1]->weights;
      // Adjacent lanes own different ordered source-triplet sums. The
      // output storage does not overlap either immutable weight array;
      // restrict states this promise for reads through the local pointers.
      // Load the two running sums out[triplet] and out[triplet + 1];
      // loadu needs no vector-aligned address.
      v2d sum = simde_mm_loadu_pd(out + triplet);
      if (2 != component) {
        // Pair the two triplets' baseline weights at this node;
        // set_pd places its first argument in the high lane, so lane 1
        // holds triplet t + 1 and lane 0 holds triplet t.
        const v2d weight = simde_mm_set_pd(second_weights[node],
          first_weights[node]);
        // Broadcast the shared matter value of this node to both lanes.
        const v2d value = simde_mm_set1_pd(baseline);
        // Multiply each triplet's weight by the matter value and add
        // the product to that triplet's running sum.
        const v2d contribution = simde_mm_mul_pd(weight, value);
        // Add each matter contribution to its own triplet's radial sum.
        sum = simde_mm_add_pd(sum, contribution);
      }
      if (1 != component) {
        for (int term=0; term<7; term++) {
          const size_t index = (size_t)(term + 1)*count + node;
          // Gather one radial weight per triplet; both share this
          // vertex. set_pd again puts triplet t + 1 in the high lane.
          const v2d weight = simde_mm_set_pd(second_weights[index],
            first_weights[index]);
          // Broadcast the shared tensor value of this term.
          const v2d value = simde_mm_set1_pd(intrinsic[term]);
          // Multiply and accumulate, preserving the scalar node/term
          // order independently in each lane.
          const v2d contribution = simde_mm_mul_pd(weight, value);
          // Add each intrinsic term to its own triplet's radial sum.
          sum = simde_mm_add_pd(sum, contribution);
        }
      }
      // Store both sums back; only these triplets own the two output cells.
      simde_mm_storeu_pd(out + triplet, sum);
    }

    if (triplet < nprojection) {
      const double* restrict weights = projections[triplet]->weights;
      if (2 != component) {
        // Round the product before the addition, as a vector lane does
        // (volatile; see the note at v2d), so adding another
        // triplet cannot change this triplet's value.
        volatile double term = weights[node]*baseline;
        out[triplet] += term;
      }
      if (1 != component) {
        for (int term=0; term<7; term++) {
          volatile double contribution =
            weights[(size_t)(term + 1)*count + node]*intrinsic[term];
          out[triplet] += contribution;
        }
      }
    }
  }
}


// The three intrinsic-alignment terms all vanish at an inactive node.
// Use the same test when preparing a group and when reading one member.
// Skipped entries in the group have no stored power.
static inline int residual_inactive(const physics_ia_coefficients* c)
{
  return 0.0 == c->quadratic && 0.0 == c->density && 0.0 == c->velocity;
}

// For each line-of-sight distance chi, the closing side samples
// P(k3,z) at k3 = ell3/chi. The grouped reader can reuse log(ell3) for
// all distances and log(chi) for all triangles. For comparison splines,
// extreme ratios and the power-law continuation, use the scalar quotient.
#if defined(SIMDE_X86_AVX2_NATIVE)
static inline int residual_uniform_logk(
    const physics_model_3pcf* model,
    const physics_power_row* row,
    const int node,
    const double log_ell3,
    double* logk
  )
{
  if (model->source_readers || NULL == row->upper) {
    return 0;
  }
  const double value = log_ell3 - model->log_los_chi[node];
  const physics_spline* lower = row->lower;
  // 0x1p-38 is 2^(-38), about 3.6e-12 in ln k. Inside this distance
  // from either endpoint, use log(ell3/chi) so a rounding difference
  // cannot switch the reader between interpolation and continuation.
  // Inside (-700,700), exp(ln k) would be a normal double. Outside
  // this range, keep the scalar quotient for extreme wavenumbers.
  // The exponential below has a separate bound on ln P.
  const double margin = 0x1p-38;
  if (!(value > -700.0 && value < 700.0
        && lower->inverse_spacing > 0.0
        && value > lower->x[0] + margin
        && value < lower->x[lower->n - 1] - margin)) {
    return 0;
  }
  *logk = value;
  return 1;
}


// Prepare four independent closing-side powers. Inactive nodes do not
// read any tables. Ineligible lanes keep the original quotient, log
// and scalar endpoint/source reader. The following residual loop still
// integrates the completed powers in increasing node order.
static inline void residual_puv_power_block(
    const physics_projection_3pcf* projection,
    const physics_power_row* rows,
    const int first,
    const double ell3,
    const double log_ell3,
    double* power
  )
{
  const physics_model_3pcf* model = projection->model;
  const int count = model->nlos - first < 4 ? model->nlos - first : 4;
  double log_power[4] = {0.0, 0.0, 0.0, 0.0};
  unsigned fast = 0;
  for (int lane=0; lane<count; lane++) {
    const int node = first + lane;
    const physics_ia_coefficients* c = projection->coefficients + node;
    if (residual_inactive(c)) {
      continue;
    }
    double logk;
    if (residual_uniform_logk(model, rows+node, node, log_ell3, &logk)) {
      log_power[lane] = uniform_power_row_log(rows+node, logk);
      // Set bit lane in the four-bit mask. Only marked entries still
      // need exp. A clear bit means an inactive node or a scalar read.
      fast |= 1U << lane;
    } else {
      power[lane] = read_power_row(rows+node, ell3/model->los_chi[node]);
    }
  }
  if (0 == fast) {
    return;
  }
  if (4 == count) {
    // scalar: power[lane] = exp(log_power[lane]) for each fast lane.
    // Inactive and scalar lanes carry harmless zero stand-ins.
    // Read four independent interpolated log powers.
    const v4d logs = simde_mm256_loadu_pd(log_power);
    // cosmolike_exp4 uses its polynomial for |ln P| <= 700 and the
    // system exp otherwise. Binary64 overflows near ln P = 709.78.
    const v4d values = cosmolike_exp4(logs);
    // Recover the independent powers in their original node order.
    double result[4];
    simde_mm256_storeu_pd(result, values);
    for (int lane=0; lane<count; lane++) {
      if (fast & (1U << lane)) {
        power[lane] = result[lane];
      }
    }
  } else {
    // A final incomplete group uses scalar exp in each eligible lane.
    for (int lane=0; lane<count; lane++) {
      if (fast & (1U << lane)) {
        power[lane] = exp(log_power[lane]);
      }
    }
  }
}
#endif


// The reader borrows the prepared redshift rows for this triangle.
// AVX2 groups four neighboring distances, each with its own P(k3,z).
// The scalar reader uses the original distance at each node.
typedef struct {
  const physics_power_row* rows;        // redshift brackets [nlos]
  double ell3;                          // closing angular multipole
#if defined(SIMDE_X86_AVX2_NATIVE)
  const physics_projection_3pcf* first; // IA weights at the radial nodes
  double log_ell3;                      // one logarithm for all groups
  double power[4];                      // active nodes of the current group
#else
  const physics_model_3pcf* model;      // line-of-sight distances
#endif
} residual_p3_reader;

// Start one line-of-sight integral. Each worker owns its own reader.
static inline void residual_p3_begin(
    residual_p3_reader* reader,
    const physics_projection_3pcf* first,
    const double ell3
  )
{
  const physics_model_3pcf* model = first->model;
  reader->rows = model->los_power + (size_t)first->ia.power_mode*model->nlos;
  reader->ell3 = ell3;
#if defined(SIMDE_X86_AVX2_NATIVE)
  reader->first = first;
  reader->log_ell3 = log(ell3);
#else
  reader->model = model;
#endif
}

// Visit every node in order and return 1 if it contributes to the sum.
// A group must be ready before testing the first node. Even if node 0
// is inactive, nodes 1 to 3 may need their entries in the same group.
static inline int residual_p3_at(
    residual_p3_reader* reader,
    const int node,
    const physics_ia_coefficients* c,
    double* p3 // P(ell3/chi,z), written only at an active node
  )
{
#if defined(SIMDE_X86_AVX2_NATIVE)
  if (0 == node%4) {
    residual_puv_power_block(reader->first, reader->rows, node,
                             reader->ell3, reader->log_ell3, reader->power);
  }
  if (residual_inactive(c)) {
    return 0;
  }
  // The remainder is the node's position within this group of four.
  *p3 = reader->power[node%4];
#else
  if (residual_inactive(c)) {
    return 0;
  }
  const physics_model_3pcf* model = reader->model;
  *p3 = read_power_row(reader->rows + node, reader->ell3/model->los_chi[node]);
#endif
  return 1;
}


// Project a TATT residual on the PUV grid, where the two input legs
// already have tabulated powers. Return 0 to repeat the triangle with
// the original seven-term corner rules if the inputs could overflow.
static int residual_puv_3pcf(
  const physics_projection_batch_3pcf* batch, // packed triplet weights
  const physics_triangle_geometry* g, // triangle shared by all distances
  const double ell3, // closing angular side, positive
  const double* p1, // power of the first side at each distance
  const double* p2, // power of the second side at each distance
  double* out // one integral per source triplet
)
{
  // The E projection is (sqrt(3/2) vertex_0 - vertex_2)/2. Insert
  // ia_vertices with tree = 0 and collect the three shape coefficients.
  // Only the power pair and the IA amplitudes vary along the line of sight.
  double tidal[3], density[3], velocity[3];
  for (int j=0; j<3; j++) {
    tidal[j] = g->ia_quadratic_shape[j]
      - 0.5*g->dot[j]*g->first_y[j]*g->second_y[j];
    density[j] = 0.25*(g->ia_density_zero_shape[j]
      - g->ia_density_two_shape[j]);
    velocity[j] = (5.0/7.0)*g->sine_squared[j];
    if (!(fabs(tidal[j]) < 0x1p100 && fabs(density[j]) < 0x1p100
        && fabs(velocity[j]) < 0x1p100)) {
      return 0;
    }
  }

  const physics_projection_3pcf* first = batch->first;
  const physics_model_3pcf* model = first->model;
  const int n = batch->nprojection;
  residual_p3_reader reader;
  residual_p3_begin(&reader, first, ell3);

  for (int node=0; node<model->nlos; node++) {
    const physics_ia_coefficients* c = first->coefficients + node;
    double p3;
    if (!residual_p3_at(&reader, node, c, &p3)) {
      continue;
    }
    if (!(fabs(p1[node]) < 0x1p100 && fabs(p2[node]) < 0x1p100
        && fabs(p3) < 0x1p100)) {
      return 0;
    }
    // The second-order leg runs over 3, 1, 2 in the cyclic order of
    // the triangle. Store it in the ddE, dEd, Edd order of the weights.
    const double power[3] = {p1[node], p2[node], p3};
    const int slot[3] = {0, 2, 1};
    double value[3];
    for (int j=0; j<3; j++) {
      value[slot[j]] = power[j]*power[(j+1)%3]
        *(c->quadratic*tidal[j] + c->density*density[j]
        + c->velocity*velocity[j]);
    }

    // scalar: out[i] += w[term*n+i]*value[term]. Four neighboring
    // triplets share the vertex but have distinct radial weights.
    const double* w = batch->residual + (size_t)node*3*n;
    int i = 0;
    for (; i <= n-4; i += 4) {
      // Read out[i..i+3] without requiring an aligned address.
      v4d sum = simde_mm256_loadu_pd(out+i);
      for (int term=0; term<3; term++) {
        // Read this placement's weights for i through i+3, unaligned.
        const v4d weight = simde_mm256_loadu_pd(w+term*n+i);
        // All four triplets see the same vertex at this radial node.
        const v4d vertex = simde_mm256_set1_pd(value[term]);
        // Weight each triplet's vertex by its own radial kernel.
        const v4d contribution = simde_mm256_mul_pd(weight, vertex);
        // Add that placement to each triplet's partial integral.
        sum = simde_mm256_add_pd(sum, contribution);
      }
      // Write out[i..i+3] back without requiring alignment.
      simde_mm256_storeu_pd(out+i, sum);
    }
    // Finish the remaining zero to three triplets in the same order.
    for (; i<n; i++) {
      for (int term=0; term<3; term++) {
        // Round the product before +=, as in the non-FMA vector loop
        // above (volatile; see the note at v2d).
        volatile double contribution = w[term*n+i]*value[term];
        out[i] += contribution;
      }
    }
  }
  return 1;
}


// ---------------------------------------------------------------------------
// physics_projection_batch_evaluate_3pcf: the packed-weight variant
// of the batch projection. The physics per node is identical to
// physics_projected_batch_3pcf; only the weight layout differs, with
// all triplets of one node and term adjacent in memory.
static void evaluate_batch_power_3pcf(
  const physics_projection_batch_3pcf* batch, // immutable packed preparation
  const double ell1, // ordered first Fourier side
  const double ell2, // ordered second Fourier side
  const double ell3, // closing side
  const int component, // total, baseline or residual
  const int puv_extension, // source continuation for residual grid corners
  double* out, // private [nprojection] output, never overlaps inputs
  const double* first_power, // cached [node] first leg, or NULL
  const double* second_power // cached [node] second leg, or NULL
)
{
  if (!(batch && out && component >= 0 && component <= 2)) {
    log_fatal("physics_3pcf: invalid prepared batch projection input");
    exit(1);
  }
  if (!puv_extension) {
    triangle_physics(ell1, ell2, ell3);
  } else {
    if (!(2 == component && isfinite(ell1) && isfinite(ell2)
          && isfinite(ell3) && ell1 > 0.0 && ell2 > 0.0 && ell3 >= 0.0)) {
      log_fatal("physics_3pcf: invalid batch PUV corner");
      exit(1);
    }
  }

  const int nprojection = batch->nprojection;
  for (int triplet=0; triplet<nprojection; triplet++) {
    out[triplet] = 0.0;
  }

  if (puv_extension && 0.0 == ell3) {
    return;
  }

  const physics_projection_3pcf* first = batch->first;
  const int count = first->model->nlos;
  const double angular_sides[3] = {ell1, ell2, ell3};
  const physics_triangle_geometry geometry = triangle_geometry(angular_sides,
    1 != component);
  if (2 == component && puv_extension && first_power && second_power
      && batch->residual) {
    if (residual_puv_3pcf(batch, &geometry, ell3,
          first_power, second_power, out)) {
      return;
    }
    // A late exceptional node invalidates the entire partial sum.
    for (int triplet=0; triplet<nprojection; triplet++) {
      out[triplet] = 0.0;
    }
  }
  for (int node=0; node<count; node++) {
    double intrinsic[19] = {0.0};
    const double cached_power[2] = {
      first_power ? first_power[node] : 0.0,
      second_power ? second_power[node] : 0.0
    };
    const double baseline = projected_node_physics(first, angular_sides,
      &geometry, node, component, puv_extension, intrinsic,
      first_power ? cached_power : NULL);

    const double* restrict weights = batch->weights
      + (size_t)node*8*nprojection;

    // Each ordered source triplet has its own radial kernel, while
    // all triplets share the bispectrum evaluated at this LOS node.
    // scalar: for one triplet,
    //
    //   out[triplet] += weights[triplet]*baseline;
    //   out[triplet] += weights[(term + 1)*nprojection + triplet]
    //     *intrinsic[term];
    //
    // where the second line repeats for each of the seven IA terms.
    //
    // Lane 0 carries triplet and lane 1 carries triplet + 1. The packed
    // [node][term][triplet] layout makes both weights adjacent, so plain
    // loads replace the gathers of the unpacked path, and the scalar
    // branch below finishes an odd final triplet.
    int triplet = 0;
    for (; triplet + 1<nprojection; triplet += 2) {
      // Each lane continues one triplet's existing sum: load
      // out[triplet] and out[triplet + 1] with one unaligned read.
      v2d sum = simde_mm_loadu_pd(out + triplet);
      if (2 != component) {
        // One contiguous load reads the two adjacent baseline weights
        // weights[triplet] and weights[triplet + 1].
        const v2d weight = simde_mm_loadu_pd(weights + triplet);
        // Broadcast the shared matter value of this node to both lanes.
        const v2d value = simde_mm_set1_pd(baseline);
        // Multiply each triplet's weight by the matter value and add
        // the product to that triplet's running sum.
        const v2d contribution = simde_mm_mul_pd(weight, value);
        // Add the two products to their respective triplet sums.
        sum = simde_mm_add_pd(sum, contribution);
      }
      if (1 != component) {
        for (int term=0; term<7; term++) {
          const size_t index = (size_t)(term + 1)*nprojection + triplet;
          // Term planes keep contiguous triplets, including in odd
          // batches, so one load reads both weights of this term.
          const v2d weight = simde_mm_loadu_pd(weights + index);
          // Broadcast the shared tensor value of this term.
          const v2d value = simde_mm_set1_pd(intrinsic[term]);
          // Multiply and accumulate without exchanging terms or nodes.
          const v2d contribution = simde_mm_mul_pd(weight, value);
          // Keep each intrinsic product in its own triplet sum.
          sum = simde_mm_add_pd(sum, contribution);
        }
      }
      // Store both updated sums back to their private output cells.
      simde_mm_storeu_pd(out + triplet, sum);
    }

    if (triplet < nprojection) {
      if (2 != component) {
        // The odd triplet rounds its product before adding, exactly as
        // the separate multiply/add SIMD instructions do for a full pair
        // (volatile; see the note at v2d).
        volatile double term = weights[triplet]*baseline;
        out[triplet] += term;
      }
      if (1 != component) {
        for (int term=0; term<7; term++) {
          volatile double contribution =
            weights[(size_t)(term + 1)*nprojection + triplet]*intrinsic[term];
          out[triplet] += contribution;
        }
      }
    }
  }
}



// The ordinary entry keeps every direct call on the original path.
void physics_projection_batch_evaluate_3pcf(
    const physics_projection_batch_3pcf* batch,  // shared immutable preparation
    const double ell1,                           // first angular Fourier side
    const double ell2,                           // second angular Fourier side
    const double ell3,                           // closing side with PUV corner handling
    const int component,                         // total=0, NLA baseline=1, residual IA=2
    const int puv_extension,                     // nonzero keeps fastnc's PUV corner continuation
    double* out                                  // [nprojection], one private buffer per caller
  )
{
  evaluate_batch_power_3pcf(batch, ell1, ell2, ell3, component,
    puv_extension, out, NULL, NULL);
}


// The grid constructor needs the number of radial samples to size
// its per-worker power rows. The underlying model remains opaque.
int physics_radial_count_3pcf(const physics_model_3pcf* model)
{
  if (NULL == model) {
    log_fatal("physics_3pcf: missing model for radial node count");
    exit(1);
  }
  return model->nlos;
}

// Fill one perimeter slice with the exact first- and second-leg power
// reads used by ia_prepared. The caller owns [npu,nlos] doubles.
void physics_projection_batch_prepare_puv_legs_3pcf(
    const physics_projection_batch_3pcf* batch,  // shared line-of-sight weights
    const double perimeter,                      // angular triangle perimeter
    const double* pu,                            // PU grid for this perimeter
    const int npu,                               // number of PU samples
    double* table                                // output power by leg and distance
  )
{
  if (!(batch && batch->first && pu && table && npu > 0
        && isfinite(perimeter) && perimeter > 0.0)) {
    log_fatal("physics_3pcf: invalid PUV leg preparation");
    exit(1);
  }
  const physics_projection_3pcf* first = batch->first;
  const physics_model_3pcf* model = first->model;
  const int count = model->nlos;
  if (!(count > 0 && (size_t)npu <= SIZE_MAX/(size_t)count)) {
    log_fatal("physics_3pcf: PUV leg table size overflows");
    exit(1);
  }
  for (int iu=0; iu<npu; iu++) {
    if (!(isfinite(pu[iu]) && pu[iu] > 0.0)) {
      log_fatal("physics_3pcf: invalid PUV leg fraction");
      exit(1);
    }
    const double angular_side = perimeter*pu[iu];
    for (int node=0; node<count; node++) {
      const physics_ia_coefficients* coefficients =
        first->coefficients + node;
      const size_t index = (size_t)iu*count + node;
      if (0.0 == coefficients->quadratic
          && 0.0 == coefficients->density
          && 0.0 == coefficients->velocity) {
        table[index] = 0.0;
        continue;
      }
      const physics_power_row row = model->los_power
        [(size_t)first->ia.power_mode*count + node];
      const double side = angular_side/model->los_chi[node];
      table[index] = read_power_row(&row, side);
    }
  }
}


// The cached rows change only where P(k1) and P(k2) come from. The
// original corner guard, third-leg read and node/term sums stay in the
// common evaluator above.
void physics_projection_batch_evaluate_puv_legs_3pcf(
    const physics_projection_batch_3pcf* batch,  // shared line-of-sight weights
    const double ell1,                           // first angular side
    const double ell2,                           // second angular side
    const double ell3,                           // closing angular side
    const double* first_power,                   // first leg power at each radial node
    const double* second_power,                  // second leg power at each radial node
    double* out                                  // one prediction per source triplet
  )
{
  if (!(first_power && second_power)) {
    log_fatal("physics_3pcf: missing prepared PUV leg powers");
    exit(1);
  }
  evaluate_batch_power_3pcf(batch, ell1, ell2, ell3, 2, 1,
    out, first_power, second_power);
}


// ===========================================================================
// [SECTION] MULTIPOLES, TABLE READERS AND NLA ANGULAR POWER
// ===========================================================================

// physics_multipoles_3pcf: the Legendre coefficients b_L of the
// projected E-mode bispectrum in mu, the cosine of the angle between
// the two Fourier multipole legs:
//
//   b_L(ell_i, ell_j) = (2L + 1)/2 int_{-1}^{1} dmu P_L(mu)
//                         * b(ell_i, ell_j, ell_3),
//   ell_3^2 = ell_i^2 + ell_j^2 - 2 ell_i ell_j mu,
//
// with no Limber +1/2 shift on any leg. Gauss-Legendre quadrature in
// mu integrates a polynomial of degree 2 nmu - 1 exactly, so nmu must
// exceed lmax. The function imposes no leg-sorting symmetry on out.
void physics_multipoles_3pcf(
  const physics_model_3pcf* model,   // immutable physical tables
  const physics_ia_3pcf* parameters, // IA and baryon settings
  const int* bins,                   // ordered source bins of the legs
  const int nell,                    // multipole nodes per leg
  const double* ell,                 // positive multipole values [nell]
  const int lmax,                    // highest Legendre order L
  const int nmu,                     // Gauss nodes in mu; nmu > lmax
  const int component,               // 0 total, 1 baseline, 2 residual
  double* out                        // b_L [lmax+1, nell, nell]
)
{
  if (!(ell && out && nell > 0 && lmax >= 0 && lmax < INT_MAX
        && nmu >= 2 && nmu > lmax && component >= 0 && component <= 2)) {
    log_fatal("physics_3pcf: invalid multipole grid or component");
    exit(1);
  }
  if (!((size_t)nell <= SIZE_MAX/(size_t)nell
        && (size_t)(lmax + 1) <= SIZE_MAX/((size_t)nell*nell)
        && (size_t)(lmax + 1)*nell*nell <= SIZE_MAX/sizeof(double))) {
    log_fatal("physics_3pcf: multipole output size overflows");
    exit(1);
  }

  for (int index=0; index<nell; index++) {
    if (!(isfinite(ell[index]) && ell[index] > 0.0)) {
      log_fatal("physics_3pcf: multipoles require positive ell");
      exit(1);
    }
  }

  physics_projection_3pcf* projection = physics_projector_create_3pcf(
    model, parameters, bins);

  if (!((size_t)(lmax + 1)*nmu <= INT_MAX)) {
    log_fatal("physics_3pcf: Legendre table exceeds the core allocator "
      "count");
    exit(1);
  }

  double* nodes = calloc1d(nmu);
  double* weights = calloc1d(nmu);
  double* legendre = calloc1d((int)((size_t)(lmax + 1)*nmu));
  // Prepare the nmu-point Gauss-Legendre rule before launching workers.
  // Copying the nodes keeps all worker reads independent of GSL storage.
  gsl_integration_glfixed_table* rule = malloc_gslint_glfixed(nmu);
  for (int node=0; node<nmu; node++) {
    gsl_integration_glfixed_point(-1.0, 1.0, node,
      &nodes[node], &weights[node], rule);
  }
  gsl_integration_glfixed_table_free(rule);

  // Tabulate the quadrature-ready Legendre factors: entry [L][node]
  // holds (L + 1/2) w_node P_L(mu_node), so each b_L below is a plain
  // dot product of a table row with the bispectrum values. The
  // three-term recurrence advances P_L at a fixed node.
  for (int node=0; node<nmu; node++) {
    double previous = 1.0;
    double value = nodes[node];
    legendre[node] = 0.5*weights[node];
    for (int order=1; order<=lmax; order++) {
      legendre[(size_t)order*nmu + node] = (order + 0.5)*weights[node]*value;
      const double next = ((2.0*order + 1.0)*nodes[node]*value
        - order*previous)/(order + 1.0);
      previous = value;
      value = next;
    }
  }

  // Independent ell pairs own disjoint output cells. Each pair
  // evaluates the costly projected bispectrum only nmu times and
  // shares those values across every order L. SIMD lanes accumulate
  // neighboring orders with the same node sequence,
  //
  //   sum_L += LegendreWeight[L,node]*B[node],
  //
  // and no reduction tree or scheduling choice changes that order.
  //
  // Each worker owns one padded slice of scratch. The stride rounds
  // nmu up to a multiple of 8 doubles (one 64-byte cache line) and
  // adds a spare line, so two workers never write the same cache line.
  //
  // Without the padding, neighboring slices would share a line and
  // every write would bounce it between cores (false sharing). The
  // allocation happens before parallel work, including for the direct
  // scientific reference path.
  const size_t worker_stride = (((size_t)nmu + 7)/8 + 1)*8;
  const size_t workers = (size_t)omp_get_max_threads();
  if (!(workers > 0 && worker_stride <= (size_t)INT_MAX/workers)) {
    log_fatal("physics_3pcf: multipole worker storage overflows");
    exit(1);
  }
  double* scratch = calloc1d((int)(worker_stride*workers));

  #pragma omp parallel if(!omp_in_parallel())
  {
    double* values = scratch + (size_t)omp_get_thread_num()*worker_stride;
    #pragma omp for collapse(2) schedule(static)
    for (int first=0; first<nell; first++) {
      for (int second=0; second<nell; second++) {
        double* restrict output = out + (size_t)first*nell + second;
        for (int node=0; node<nmu; node++) {
          const double difference = ell[first] - ell[second];
          const double third = sqrt(difference*difference
            + 2.0*ell[first]*ell[second]*(1.0 - nodes[node]));
          values[node] = physics_projected_3pcf(projection,
            ell[first], ell[second], third, component);
          if (model->nwindow > 0) {
            values[node] *= physics_window_value_3pcf(model->nwindow,
              model->window, ell[first])
              *physics_window_value_3pcf(model->nwindow,
              model->window, ell[second])
              *physics_window_value_3pcf(model->nwindow,
              model->window, third);
          }
        }
        // scalar: for each Legendre order L,
        //   b_L = sum_node legendre[L][node]*values[node].
        // The vector loop forms two orders at once - lane 0 carries L
        // and lane 1 carries L + 1, both reading the same node
        // sequence - and the scalar tail below covers the last order
        // when lmax is even (lmax + 1 orders, an odd count).
        int order = 0;
        for (; order + 1<=lmax; order += 2) {
          // Both independent L accumulators start at zero.
          v2d sum = simde_mm_setzero_pd();
          for (int node=0; node<nmu; node++) {
            // set_pd places its first argument in the higher lane.
            const v2d factor = simde_mm_set_pd(
              legendre[(size_t)(order + 1)*nmu + node],
              legendre[(size_t)order*nmu + node]);
            // Broadcast this node's bispectrum to the two L values.
            const v2d value = simde_mm_set1_pd(values[node]);
            // Multiply each Legendre weight by the shared bispectrum.
            const v2d term = simde_mm_mul_pd(factor, value);
            // Add in increasing Gauss-node order for each L.
            sum = simde_mm_add_pd(sum, term);
          }
          double pair[2];
          // Store the two lanes before scattering into separate L planes.
          simde_mm_storeu_pd(pair, sum);
          output[(size_t)order*nell*nell] = pair[0];
          output[(size_t)(order + 1)*nell*nell] = pair[1];
        }

        if (order <= lmax) {
          double sum = 0.0;
          for (int node=0; node<nmu; node++) {
            // The same L keeps its bits when a higher requested order
            // moves this scalar tail into a two-lane accumulation
            // (volatile; see the note at v2d).
            volatile double term =
              legendre[(size_t)order*nmu + node]*values[node];
            sum += term;
          }
          output[(size_t)order*nell*nell] = sum;
        }
      }
    }
  }

  free(scratch);
  free(nodes);
  free(weights);
  free(legendre);
  physics_projector_destroy_3pcf(projection);
}


// ---------------------------------------------------------------------------
// physics_radial_3pcf: expose the LOS grids and kernel rows so the
// covariance shares the same physical tables; the model keeps
// ownership for its lifetime.
void physics_radial_3pcf(
  const physics_model_3pcf* model, // owner of every exposed array
  int* nbin, // source-bin count, output
  int* nlos, // LOS node count, output
  const double** z, // borrowed LOS redshifts [nlos]
  const double** chi, // borrowed LOS distances [nlos]
  const double** dchi, // borrowed Gauss-Legendre weights in chi [nlos]
  const double** lens, // borrowed lensing kernel rows [nbin,nlos]
  const double** shape // borrowed shape kernel rows [nbin,nlos]
)
{
  if (!(model && nbin && nlos && z && chi && dchi && lens && shape)) {
    log_fatal("physics_3pcf: missing radial output pointer");
    exit(1);
  }

  *nbin = model->nbin;
  *nlos = model->nlos;
  *z = model->los_z;
  *chi = model->los_chi;
  *dchi = model->los_dchi;
  *lens = model->los_lens;
  *shape = model->los_shape;
}


// ---------------------------------------------------------------------------
// physics_omega_m_3pcf: today's matter density fraction of the model.
double physics_omega_m_3pcf(const physics_model_3pcf* model)
{
  if (!(NULL != model)) {
    log_fatal("physics_3pcf: missing model");
    exit(1);
  }
  return model->omega_m;
}


// ---------------------------------------------------------------------------
// physics_omega_m_z_3pcf: the tabulated matter fraction Omega_m(z) at
// one redshift. The halo collapse threshold of the covariance reads
// this owned provider fraction; the constructor requires the table
// and copies it, so no local reconstruction from the expansion
// history takes place here.
double physics_omega_m_z_3pcf(
  const physics_model_3pcf* model, // owner of the tabulated fraction
  const double z // redshift within the supplied background
)
{
  if (!(model && isfinite(z) && z >= 0.0)) {
    log_fatal("physics_3pcf: invalid background matter-fraction query");
    exit(1);
  }
  if (!(z <= model->zmax)) {
    log_fatal(
      "physics_3pcf: Omega_m(z) query exceeds supplied background");
    exit(1);
  }
  const double value = read_spline(&model->omega_m_z, z, 0);
  if (!isfinite(value) || 0.0 >= value) {
    log_fatal(
      "physics_3pcf: interpolated Omega_m(z) must be finite and positive");
    exit(1);
  }
  return value;
}


// ---------------------------------------------------------------------------
// nla_power_pair: read the nonlinear power at two neighboring ell
// values from one prepared redshift bracket. Both redshift rows share
// the same uniform log-k nodes, and the caller supplies the prepared
// integer cells.
//
// Gathers load the two cell endpoints; SIMD lanes represent independent
// ell values, not partial pieces of a radial sum. The source-comparison
// and endpoint extrapolation cases keep their scalar physical readers.
static v2d nla_power_pair(
  const physics_power_row* row, // bracketing nonlinear redshift rows
  const int* indices, // prepared cells; negative marks a scalar read [2]
  const double* fractions // cell fractions, or log k for a scalar read [2]
)
{
  // scalar: for each lane's prepared log-k cell, interpolate log P in
  // both redshift rows, then between rows, and exponentiate; a negative
  // index instead calls the scalar endpoint reader. Lanes 0/1 represent
  // separate ell values and this helper always has exactly two inputs.
  if (indices[0] < 0 || indices[1] < 0) {
    double values[2];
    for (int lane=0; lane<2; lane++) {
      if (indices[lane] < 0) {
        values[lane] = read_power_row_log(row, fractions[lane]);
      } else {
        const int index = indices[lane];
        const double fraction = fractions[lane];
        // This lane holds a valid cell while the other lane needs a
        // scalar read, so both take this scalar branch. The valid cell
        // must still return the bits of the vector reader below.
        //
        // Each volatile temporary rounds one subtraction, product or
        // addition on its own, as the vector instructions do, so the
        // compiler cannot fuse a product and a sum into one FMA (see
        // the note at v2d).
        volatile double lower_delta = row->lower->y[index + 1]
          - row->lower->y[index];
        volatile double upper_delta = row->upper->y[index + 1]
          - row->upper->y[index];
        volatile double lower_term = fraction*lower_delta;
        volatile double upper_term = fraction*upper_delta;
        volatile double first = row->lower->y[index] + lower_term;
        volatile double second = row->upper->y[index] + upper_term;
        volatile double redshift_delta = second - first;
        volatile double redshift_term = row->fraction*redshift_delta;
        volatile double logarithm = first + redshift_term;
        values[lane] = exp(logarithm);
      }
    }
    // The first argument goes in the high lane (ell index + 1).
    return simde_mm_set_pd(values[1], values[0]);

  }
  const int index0 = indices[0];
  const int index1 = indices[1];
  const double* lower = row->lower->y;
  const double* upper = row->upper->y;
  // scalar: for each of the two wave numbers, interpolate
  // log P first across log k in each redshift row, then across redshift:
  //   first = lower[index] + fraction*(lower[index + 1] - lower[index]);
  //   second = upper[index] + fraction*(upper[index + 1] - upper[index]);
  //   power = exp(first + row->fraction*(second - first));
  // Lane 0 uses index0 and lane 1 uses index1; neither lane is reduced.
  // This helper always has exactly two inputs, so it needs no tail loop.
  // Load the two prepared interpolation fractions contiguously.
  const v2d fraction = simde_mm_loadu_pd(fractions);
  // Place each lane's lower-row left endpoint in its own position.
  const v2d lower0 = simde_mm_set_pd(lower[index1], lower[index0]);
  // Place the lower-row right endpoints beside those left endpoints.
  const v2d lower1 = simde_mm_set_pd(lower[index1 + 1],
    lower[index0 + 1]);
  // Place each lane's upper-row left endpoint in its own position.
  const v2d upper0 = simde_mm_set_pd(upper[index1], upper[index0]);
  // Place the upper-row right endpoints beside those left endpoints.
  const v2d upper1 = simde_mm_set_pd(upper[index1 + 1],
    upper[index0 + 1]);
  // Subtract adjacent log-power values in the lower redshift row.
  const v2d lower_delta = simde_mm_sub_pd(lower1, lower0);
  // Scale each lower-row slope by its own log-k cell fraction.
  const v2d lower_term = simde_mm_mul_pd(fraction, lower_delta);
  // Add each scaled slope to its lower-row left endpoint.
  const v2d first = simde_mm_add_pd(lower0, lower_term);
  // Subtract adjacent log-power values in the upper redshift row.
  const v2d upper_delta = simde_mm_sub_pd(upper1, upper0);
  // Scale each upper-row slope by its own log-k cell fraction.
  const v2d upper_term = simde_mm_mul_pd(fraction, upper_delta);
  // Add each scaled slope to its upper-row left endpoint.
  const v2d second = simde_mm_add_pd(upper0, upper_term);
  // Both lanes share the precomputed interpolation fraction in redshift.
  const v2d redshift_fraction = simde_mm_set1_pd(row->fraction);
  // Subtract the two log-power estimates at each lane's wave number.
  const v2d redshift_delta = simde_mm_sub_pd(second, first);
  // Scale those differences by the common redshift fraction.
  const v2d redshift_term = simde_mm_mul_pd(redshift_fraction,
    redshift_delta);
  // Add the redshift correction to the lower-row log power.
  const v2d logarithm = simde_mm_add_pd(first, redshift_term);
  double values[2];
  // SSE2 has no exponential intrinsic; apply scalar exp to the two
  // independent log-P values and return them to their original lanes.
  simde_mm_storeu_pd(values, logarithm);
  const double first_power = exp(values[0]);
  const double second_power = exp(values[1]);
  // set_pd takes the upper lane first, retaining the original ell order.
  return simde_mm_set_pd(second_power, first_power);
}


// ---------------------------------------------------------------------------
// physics_nla_power_batch_3pcf: the Limber angular power spectrum of
// the combined lensing + NLA intrinsic kernel,
//
//   C(ell) = int dchi K1(chi) K2(chi) / chi^2 P(ell/chi; z(chi)),
//
// with K = G + C_1 W from physics_nla_kernel_3pcf (chi (1 + z)
// included) and P the nonlinear power interpolated in redshift (mode
// 2). The Gauss-Legendre LOS sum reuses the model's prepared power
// rows, and a nonzero feedback amplitude multiplies the power by its
// baryon response ratio per ell.
//
// The function rejects TATT loop parameters and a nonzero
// bispectrum-only fb, which could not act on a power spectrum: this
// spectrum is strictly NLA.
void physics_nla_power_batch_3pcf(
  const physics_model_3pcf* model,   // immutable physical tables
  const physics_ia_3pcf* parameters, // NLA parameters; TATT rejected
  const int bin1,                    // source bin of the first kernel
  const int bin2,                    // source bin of the second kernel
  const int nell,                    // number of multipoles
  const double* ell,                 // positive multipoles [nell]
  double* out                        // C(ell) [nell]
)
{
  // Finite IA parameters, 1 + z_pivot > 0, c1rho > 0, at most one
  // feedback model, and every mode switch in its range of
  // physics_3pcf.h (the Python adapter applies the same rule).
  if (!(parameters && isfinite(parameters->a1)
        && isfinite(parameters->eta1) && isfinite(parameters->a2)
        && isfinite(parameters->eta2) && isfinite(parameters->bta)
        && isfinite(parameters->ct) && isfinite(parameters->zpivot)
        && parameters->zpivot > -1.0 && isfinite(parameters->c1rho)
        && parameters->c1rho > 0.0 && isfinite(parameters->fb)
        && isfinite(parameters->feedback_amplitude)
        && (0.0 == parameters->fb
            || 0.0 == parameters->feedback_amplitude)
        && parameters->power_mode >= 0 && parameters->power_mode <= 2
        && parameters->ct_mode >= 0 && parameters->ct_mode <= 1
        && parameters->suppress_only >= 0 && parameters->suppress_only <= 1
        && parameters->operator_component >= 0
        && parameters->operator_component <= 4
        && parameters->intrinsic_legs >= -1
        && parameters->intrinsic_legs <= 7)) {
    log_fatal("physics_3pcf: invalid alignment or baryon parameters");
    exit(1);
  }
  if (!(model && ell && out && nell > 0)) {
    log_fatal("physics_3pcf: invalid angular power buffers");
    exit(1);
  }
  if (!(model->feedback || 0.0 == parameters->feedback_amplitude)) {
    log_fatal("physics_3pcf: nonzero paired feedback needs response tables "
      "in the physical model");
    exit(1);
  }
  if (!(0.0 == parameters->a2 && 0.0 == parameters->bta
        && 0.0 == parameters->ct && 0.0 == parameters->fb)) {
    log_fatal("physics_3pcf: NLA power rejects TATT loops and legacy "
      "bispectrum-only fb");
    exit(1);
  }

  const int count = model->nlos;
  double* first = calloc1d(count);
  double* second = calloc1d(count);
  double* radial_weight = calloc1d(count);
  double* logchi = calloc1d(count);
  double* logell = calloc1d(nell);

  physics_nla_kernel_3pcf(model, parameters, bin1, first);
  physics_nla_kernel_3pcf(model, parameters, bin2, second);

  for (int node=0; node<count; node++) {
    const double distance = model->los_chi[node];
    radial_weight[node] = model->los_dchi[node]*first[node]*second[node]
      /(distance*distance);
    logchi[node] = log(distance);
  }

  for (int index=0; index<nell; index++) {
    if (!(isfinite(ell[index]) && ell[index] > 0.0)) {
      log_fatal("physics_3pcf: angular power requires positive finite ell");
      exit(1);
    }
    logell[index] = log(ell[index]);
  }

  const int capacity = nell < 256 ? nell : 256;
  const size_t cells = (size_t)capacity*count;
  if (!(cells <= INT_MAX)) {
    log_fatal("physics_3pcf: angular power scratch exceeds the core "
      "allocator count");
    exit(1);
  }

  int* indices = malloc1d_int((int)cells);
  memset(indices, 0, sizeof(int)*cells);
  double* fractions = calloc1d((int)cells);

  for (size_t start=0; start<(size_t)nell; start += (size_t)capacity) {
    const size_t remaining = (size_t)nell - start;
    const int length = (int)(remaining < (size_t)capacity
      ? remaining : (size_t)capacity);
    // Prepare log k = log ell - log chi, then the integer cell and
    // fraction of each (ell, node) pair. The bounded tile stores only
    // this geometry; both nonlinear-redshift rows reuse its entries,
    // and the workers only read them.
    for (int node=0; node<count; node++) {
      const physics_spline* spectrum
        = model->los_power[(size_t)2*count + node].lower;
      for (int index=0; index<length; index++) {
        const size_t cell = (size_t)node*capacity + index;
        const double logk = logell[start + index] - logchi[node];
        if (model->source_readers || logk < spectrum->x[0]
            || logk > spectrum->x[spectrum->n - 1]) {
          indices[cell] = -1;
          fractions[cell] = logk;
        } else {
          const double position = (logk - spectrum->x[0])
            *spectrum->inverse_spacing;
          const int left = (int)floor(fmax(0.0,
            fmin(spectrum->n - 2.0, position)));
          indices[cell] = left;
          fractions[cell] = position - left;
        }
      }
    }

    const int pairs = length/2;
    // scalar: for one multipole the radial sum is
    //   C(ell) = sum_node radial_weight[node]*P(ell/chi_node; z_node).
    // Each worker owns one pair of multipoles: lane 0 carries the ell
    // at this pair's even index and lane 1 the next ell, both
    // visiting the radial nodes in increasing order with the same
    // prepared cells, so the thread count never changes any sum's
    // rounding. The block after the parallel loop covers an odd final
    // multipole.
    #pragma omp parallel for if(!omp_in_parallel()) schedule(static)
    for (int pair=0; pair<pairs; pair++) {
      const int index = pair*2;
      // Independent ell accumulators start at zero; each visits radial
      // nodes in increasing order, independent of the worker schedule.
      v2d sum = simde_mm_setzero_pd();
      for (int node=0; node<count; node++) {
        const size_t cell = (size_t)node*capacity + index;
        const physics_power_row* row = model->los_power + (size_t)2*count
          + node;
        // Read linear NLA power at the two prepared interpolation cells;
        // the helper returns one value per neighboring ell lane.
        v2d power = nla_power_pair(row, indices + cell,
          fractions + cell);
        if (0.0 != parameters->feedback_amplitude) {
          const double first_ratio = feedback_power_3pcf(model->feedback,
            ell[start + index]/model->los_chi[node], model->los_z[node],
            parameters->feedback_amplitude);
          const double second_ratio = feedback_power_3pcf(model->feedback,
            ell[start + index + 1]/model->los_chi[node], model->los_z[node],
            parameters->feedback_amplitude);
          // Each lane is one ell, and its own ratio modifies only the
          // NLA power; the immutable DMO rows also serve unmodified
          // IA loops. set_pd places second_ratio, the ratio of the
          // higher ell, in the high lane to match the power lanes.
          const v2d feedback_ratio = simde_mm_set_pd(second_ratio,
            first_ratio);
          // Apply each ell's feedback ratio to its own power value.
          power = simde_mm_mul_pd(power, feedback_ratio);
        }
        // Broadcast the node's radial weight: the same weight
        // multiplies both ell values.
        const v2d weight = simde_mm_set1_pd(radial_weight[node]);
        // Multiply weight times power per lane and add each product
        // to that lane's radial sum.
        const v2d contribution = simde_mm_mul_pd(weight, power);
        // Add the radial contribution to each ell's independent sum.
        sum = simde_mm_add_pd(sum, contribution);
      }
      // Store the two sums; this pair alone owns the two adjacent output cells.
      simde_mm_storeu_pd(out + start + index, sum);
    }

    if (0 != length%2) {
      const int index = length - 1;
      // scalar: integrate the one remaining ell through all radial nodes
      // in order. Both SIMD lanes duplicate it; only lane 0 is kept.
      // Duplicate the final coordinate into both lanes. Reusing the
      // prepared reader preserves its interpolation arithmetic as well
      // as its radial sum; a separate scalar spline read would differ.
      v2d sum = simde_mm_setzero_pd();
      for (int node=0; node<count; node++) {
        const size_t cell = (size_t)node*capacity + index;
        const int pair_indices[2] = {indices[cell], indices[cell]};
        const double pair_fractions[2] = {fractions[cell], fractions[cell]};
        const physics_power_row* row = model->los_power + (size_t)2*count
          + node;
        // Read the same final ell power twice so the tail follows the
        // two-lane interpolation and rounding path.
        v2d power = nla_power_pair(row, pair_indices,
          pair_fractions);
        if (0.0 != parameters->feedback_amplitude) {
          const double ratio = feedback_power_3pcf(model->feedback,
            ell[start + index]/model->los_chi[node], model->los_z[node],
            parameters->feedback_amplitude);
          // Both lanes duplicate the same final ell coordinate, so one
          // broadcast ratio multiplies them identically.
          const v2d feedback_ratio = simde_mm_set1_pd(ratio);
          // Apply the same feedback correction to both duplicate lanes.
          power = simde_mm_mul_pd(power, feedback_ratio);
        }
        // Broadcast the node's radial weight to both duplicate lanes.
        const v2d weight = simde_mm_set1_pd(radial_weight[node]);
        // Multiply and accumulate exactly as in the paired loop.
        const v2d contribution = simde_mm_mul_pd(weight, power);
        // Add the identical radial contribution to both duplicate sums.
        sum = simde_mm_add_pd(sum, contribution);
      }
      // Store both lanes and keep lane 0; lane 1 repeated the same
      // multipole and its duplicate result is discarded.
      double result[2];
      // Copy both duplicate radial sums out of the register.
      simde_mm_storeu_pd(result, sum);
      out[start + index] = result[0];
    }
  }

  free(indices);
  free(fractions);
  free(logell);
  free(logchi);
  free(radial_weight);
  free(first);
  free(second);
}


// ---------------------------------------------------------------------------
// physics_nla_power_3pcf: single-multipole convenience wrapper over
// the batch spectrum above.
double physics_nla_power_3pcf(
  const physics_model_3pcf* model, // immutable physical tables
  const physics_ia_3pcf* parameters, // NLA parameters; TATT rejected
  const int bin1, // source bin of the first kernel
  const int bin2, // source bin of the second kernel
  const double ell // single positive multipole
)
{
  double result;
  physics_nla_power_batch_3pcf(model, parameters, bin1, bin2, 1, &ell, &result);
  return result;
}



// ===========================================================================
// [SECTION] APERTURE-MASS INTEGRATION
// ===========================================================================

// aperture_filter_physics: the compensated-Gaussian aperture filter
// in Fourier space,
//
//   U(x) = (x^2/2) exp(-x^2/2),   x = ell R.
//
// The early return protects the far tail. At (ell R)^2 = 1500 the
// factor exp(-750) is near 1e-326, below the smallest normal double
// (about 2.2e-308). Such subnormal numbers carry reduced precision and
// most processors handle them slowly, all for a value that contributes
// nothing. Returning zero above the threshold keeps every operation on
// normal numbers and changes no digit of any integral.
static double aperture_filter_physics(
  const double ell, // angular multipole
  const double radius // aperture radius; the filter argument is ell*radius
)
{
  const double scaled = ell*radius;
  const double square = scaled*scaled;
  return square > 1500.0 ? 0.0 : 0.5*square*exp(-0.5*square);
}


// ---------------------------------------------------------------------------
// physics_aperture_integrate_3pcf: the third-moment aperture-mass
// statistic from a projected bispectrum.
//
// A circular aperture of radius R multiplies each Fourier field by
// the filter U(ell R). The three-point delta function removes the
// third Fourier integral, leaving d^2ell1 d^2ell2/(2 pi)^4, and
// statistical isotropy integrates the overall orientation into 2 pi,
// so the quadrature measure below is
//
//   ell1 dell1 * ell2 dell2 * dphi / (2 pi)^3,
//
// with phi the angle between the two integration legs and the
// closing leg |ell1 + ell2|. This is the full-filter statistic at one
// aperture center; a finite side-angle-side (SAS) triangle selection
// is a different estimator with different weights.
//
// Work organization. The loop stores only a bounded tile of projected
// bispectra: each triangle costs one reader call, and every filter
// triplet reuses it. Workers first own triangle values, then own
// pairs of filter outputs, so no two workers share an accumulator,
// and every output visits the triangles in the same fixed order at
// every thread count. All saved physical model arrays stay read-only.
void physics_aperture_integrate_3pcf(
  const void* context,                   // opaque reader state
  physics_projection_reader_3pcf reader, // total E-mode projected B
  const int nell,                        // radial quadrature nodes
  const double* ell,                     // increasing ell nodes [nell]
  const double* dell,                    // quadrature widths [nell]
  const int nphi,                        // angular quadrature nodes
  const double* phi,                     // angles in [0, 2 pi] [nphi]
  const double* dphi,                    // angular widths, sum 2 pi [nphi]
  const int nfilter,                     // aperture-radius triplets
  const double* filters,                 // radii [nfilter,3], ordered legs
  double* out                            // one moment per triplet [nfilter]
)
{
  if (!(context && reader && ell && dell && phi
        && dphi && filters && out && nell > 0 && nphi > 0 && nfilter > 0)) {
    log_fatal("physics_3pcf: invalid full-aperture buffers or dimensions");
    exit(1);
  }
  if (!((size_t)nell <= SIZE_MAX/(size_t)nell
        && (size_t)nphi <= SIZE_MAX/((size_t)nell*nell))) {
    log_fatal("physics_3pcf: aperture triangle count overflows");
    exit(1);
  }

  const size_t ntriangle = (size_t)nell*nell*nphi;

  for (int node=0; node<nell; node++) {
    if (!(isfinite(ell[node]) && ell[node] > 0.0
          && isfinite(dell[node]) && dell[node] > 0.0
          && (0 == node || ell[node] > ell[node - 1]))) {
      log_fatal("physics_3pcf: invalid full-aperture ell quadrature");
      exit(1);
    }
  }

  double angle_norm = 0.0;
  for (int node=0; node<nphi; node++) {
    if (!(isfinite(phi[node]) && phi[node] >= 0.0
          && phi[node] <= (2.0*M_PI)
          && isfinite(dphi[node]) && dphi[node] > 0.0
          && (0 == node || phi[node] > phi[node - 1]))) {
      log_fatal("physics_3pcf: invalid full-aperture angular quadrature");
      exit(1);
    }
    angle_norm += dphi[node];
  }

  if (!(fabs(angle_norm - (2.0*M_PI)) < 1.0e-10)) {
    log_fatal("physics_3pcf: full-aperture angular weights must sum to 2pi");
    exit(1);
  }

  for (size_t index=0; index<(size_t)nfilter*3; index++) {
    if (!(isfinite(filters[index]) && filters[index] > 0.0)) {
      log_fatal("physics_3pcf: full-aperture radii must be positive");
      exit(1);
    }
  }

  const size_t capacity = 4096;
  if (!((size_t)nfilter*nell*2 <= INT_MAX)) {
    log_fatal("physics_3pcf: full-aperture filter table exceeds the core "
      "allocator count");
    exit(1);
  }

  double* values = calloc1d((int)capacity);
  double* closure = calloc1d((int)capacity);
  double* filter_table = calloc1d((int)((size_t)nfilter*nell*2));

  for (int filter=0; filter<nfilter; filter++) {
    out[filter] = 0.0;
    for (int leg=0; leg<2; leg++) {
      for (int node=0; node<nell; node++) {
        filter_table[((size_t)filter*2 + leg)*nell + node]
          = aperture_filter_physics(ell[node], filters[(size_t)filter*3 + leg]);
      }
    }
  }

  // 1/(2 pi)^3 of the quadrature measure derived in the header.
  // Use the tabulated normalization. Evaluating the quotient at runtime
  // rounds differently in the last bit.
  static const double INV_EIGHT_PI_CUBED = 0.00403144180414993615;
  for (size_t start=0; start<ntriangle; start += capacity) {
    const size_t remaining = ntriangle - start;
    const int count = (int)(remaining < capacity ? remaining : capacity);
    // Fill one tile: each worker evaluates independent triangles,
    // decoding its flat index into (first leg, second leg, angle),
    // and writes disjoint entries of values and closure. The closing
    // side follows from the two legs and their angle, and each stored
    // value is the projected bispectrum already multiplied by its
    // quadrature measure.
    #pragma omp parallel for if(!omp_in_parallel()) schedule(static)
    for (int offset=0; offset<count; offset++) {
      const size_t triangle = start + (size_t)offset;
      const int angle = triangle%(size_t)nphi;
      const int second = (triangle/(size_t)nphi)%(size_t)nell;
      const int first = triangle/((size_t)nphi*nell);
      double third = hypot(ell[first] + ell[second]*cos(phi[angle]),
        ell[second]*sin(phi[angle]));
      // Equal legs at phi = pi close to a zero third side exactly;
      // hypot's rounded result can miss zero, so snap it within four
      // units in the last place of pi.
      if (first == second && fabs(phi[angle] - M_PI)
          <= 4.0*DBL_EPSILON*M_PI) {
        third = 0.0;
      }
      closure[offset] = third;
      // The compensation U(0) = 0 removes this isolated degenerate
      // triangle, so the reader never receives a zero closing side;
      // the bispectrum readers take three positive sides, never a zero.
      values[offset] = 0.0 == third ? 0.0
        : reader(context, ell[first], ell[second], third)
        *ell[first]*dell[first]*ell[second]*dell[second]*dphi[angle]
        *INV_EIGHT_PI_CUBED;
    }

    const int npair = nfilter/2 + nfilter%2;
    // Contract the tile with every filter triplet: each worker owns
    // two adjacent outputs, reuses the per-leg filter tables and
    // evaluates only the closing-side filter per triangle. The scalar
    // branch finishes an odd final filter with the vector path's
    // rounding.
    #pragma omp parallel for if(!omp_in_parallel()) schedule(static)
    for (int pair_index=0; pair_index<npair; pair_index++) {
      const int filter = pair_index*2;
      const double* restrict table = filter_table;
      double* restrict output = out + filter;
      // scalar: each filter triplet f accumulates, over the tile,
      //   out[f] += values[triangle]*U1_f(ell1)*U2_f(ell2)*U3_f(ell3),
      // with values already carrying the quadrature measure. Lane 0
      // holds filter f and lane 1 filter f + 1; both visit the tile's
      // triangles in the same global order and never mix.
      if (filter + 1 < nfilter) {
        // Continue the two independent filter sums from preceding tiles.
        v2d sum = simde_mm_loadu_pd(output);
        for (int offset=0; offset<count; offset++) {
          const size_t triangle = start + (size_t)offset;
          const int second = (triangle/(size_t)nphi)%(size_t)nell;
          const int first = triangle/((size_t)nphi*nell);
          const double weight0 = table[(size_t)filter*2*nell + first]
            *table[((size_t)filter*2 + 1)*nell + second]
            *aperture_filter_physics(closure[offset],
              filters[(size_t)3*filter + 2]);
          const double weight1 = table[(size_t)(filter + 1)*2*nell + first]
            *table[((size_t)(filter + 1)*2 + 1)*nell + second]
            *aperture_filter_physics(closure[offset],
              filters[(size_t)3*filter + 5]);
          // set_pd puts filter+1 in the high lane, filter in the low lane.
          const v2d weights = simde_mm_set_pd(weight1, weight0);
          // Both filters use the same projected B and integration measure.
          const v2d value = simde_mm_set1_pd(values[offset]);
          // The scalar operation is sum_f += B_measure*U1_f*U2_f*U3_f.
          const v2d term = simde_mm_mul_pd(weights, value);
          // Each lane retains increasing global triangle order.
          sum = simde_mm_add_pd(sum, term);
        }
        // Two valid adjacent output entries belong to this worker alone.
        simde_mm_storeu_pd(output, sum);
      } else {
        double sum = output[0];
        for (int offset=0; offset<count; offset++) {
          const size_t triangle = start + (size_t)offset;
          const int second = (triangle/(size_t)nphi)%(size_t)nell;
          const int first = triangle/((size_t)nphi*nell);
          const double weight = table[(size_t)filter*2*nell + first]
            *table[((size_t)filter*2 + 1)*nell + second]
            *aperture_filter_physics(closure[offset],
              filters[(size_t)3*filter + 2]);
          // Keep the vector path's separate product and addition
          // rounding when this is the last unpaired filter in the
          // request (volatile; see the note at v2d).
          volatile double term = values[offset]*weight;
          sum += term;
        }
        output[0] = sum;
      }
    }
  }

  free(values);
  free(closure);
  free(filter_table);
}


// ---------------------------------------------------------------------------
// direct_aperture_reader: adapt a projection to the integrator's
// reader callback - the total E-mode projected bispectrum with the
// pixel window applied once per leg.
static double direct_aperture_reader(
  const void* context, // a physics_projection_3pcf
  const double ell1, // first side
  const double ell2, // second side
  const double ell3 // closing side
)
{
  const physics_projection_3pcf* projection = context;
  const physics_model_3pcf* model = projection->model;
  double value = physics_projected_3pcf(context, ell1, ell2, ell3, 0);

  if (model->nwindow > 0) {
    value *= physics_window_value_3pcf(model->nwindow, model->window, ell1)
      *physics_window_value_3pcf(model->nwindow, model->window, ell2)
      *physics_window_value_3pcf(model->nwindow, model->window, ell3);
  }

  return value;
}


// ---------------------------------------------------------------------------
// physics_aperture_full_3pcf: convenience entry point - build the
// projector for one ordered bin triplet, run the shared integrator
// with the direct reader, and destroy the projector.
void physics_aperture_full_3pcf(
  const physics_model_3pcf* model,   // immutable physical tables
  const physics_ia_3pcf* parameters, // IA and baryon settings
  const int* bins,                   // ordered source bins of the legs
  const int nell,                    // radial quadrature nodes
  const double* ell,                 // increasing ell nodes [nell]
  const double* dell,                // quadrature widths [nell]
  const int nphi,                    // angular quadrature nodes
  const double* phi,                 // angles in [0, 2 pi] [nphi]
  const double* dphi,                // angular widths, sum 2 pi [nphi]
  const int nfilter,                 // aperture-radius triplets
  const double* filters,             // radii [nfilter,3], ordered legs
  double* out                        // one moment per triplet [nfilter]
)
{
  physics_projection_3pcf* projection = physics_projector_create_3pcf(
    model, parameters, bins);

  physics_aperture_integrate_3pcf(projection, direct_aperture_reader,
    nell, ell, dell, nphi, phi, dphi, nfilter, filters, out);

  physics_projector_destroy_3pcf(projection);
}



// ===========================================================================
// [SECTION] SOURCE-COMPARISON SPLINES
// ===========================================================================

// Reference interpolation for the source-comparison mode. The default
// preparation uses uniform segments and the natural-cubic solver of
// basics.c. These routines keep fastnc's not-a-knot boundary condition
// and its searches on distance coordinates, and run only when
// source_readers is selected. They own no static state and need no
// mutable GSL accelerator.

// reference_spline_coeffs_3pcf: build a not-a-knot cubic spline on an
// irregular grid.
//
// A cubic spline stores the second derivative at every node; between
// nodes the interpolant is the cubic polynomial those endpoint values
// determine. Continuity of the first derivative at each interior node
// gives one equation per interior node,
//
//   h_left M[i-1] + 2 (h_left + h_right) M[i] + h_right M[i+1]
//     = 6 (slope_right - slope_left),
//
// with M the second derivatives, h the interval widths and slope the
// finite-difference slope of each interval.
//
// Two boundary conditions close the system. The not-a-knot choice of
// scipy's InterpolatedUnivariateSpline makes the first two intervals
// share one cubic polynomial, and likewise the last two. Eliminating
// M[0] and M[n-1] folds that condition into the first and last interior
// rows and leaves a tridiagonal system: nonzero entries only on the
// diagonal and its two neighbors.
//
// The Thomas algorithm solves it. It is Gaussian elimination for a
// tridiagonal matrix: a forward sweep removes the subdiagonal row by
// row, and back substitution then finds M from the last row upward, in
// O(n) operations. The solve happens once, during preparation;
// evaluation only reads and needs no mutable GSL accelerator object.
static void reference_spline_coeffs_3pcf(
  const double* x, // validated increasing source coordinates [count]
  const double* y, // validated finite source samples [count]
  const int count, // at least two nodes
  double* curvature // caller-owned zero-initialized second derivatives
)
{
  if (2 == count) {
    return;
  }
  if (3 == count) {
    const double slope0 = (y[1] - y[0])/(x[1] - x[0]);
    const double slope1 = (y[2] - y[1])/(x[2] - x[1]);
    const double second = 2.0*(slope1 - slope0)/(x[2] - x[0]);
    for (int index=0; index<count; index++) {
      curvature[index] = second;
    }
    return;
  }

  const int interior = count - 2;
  double* diagonal = calloc1d(interior);
  double* upper = calloc1d(interior);
  double* rhs = calloc1d(interior);

  // Assemble the interior rows and eliminate on the fly: each row
  // folds its subdiagonal entry into the previous pivot, so one pass
  // both builds and forward-eliminates the tridiagonal system.
  for (int row=0; row<interior; row++) {
    const int index = row + 1;
    const double left = x[index] - x[index - 1];
    const double right = x[index + 1] - x[index];
    double lower = left;
    diagonal[row] = 2.0*(left + right);
    upper[row] = right;
    rhs[row] = 6.0*((y[index + 1] - y[index])/right
      - (y[index] - y[index - 1])/left);
    if (0 == row) {
      // First interior row: the not-a-knot condition expresses M[0]
      // through M[1] and M[2]; substituting it modifies this row's
      // diagonal and upper entries and removes its subdiagonal.
      diagonal[row] += left*(left + right)/right;
      upper[row] -= left*left/right;
      lower = 0.0;
    }
    if (row == interior - 1) {
      // Last interior row: the mirrored not-a-knot condition folds
      // M[n-1] into the two previous interior values the same way.
      diagonal[row] += right*(left + right)/left;
      lower -= right*right/left;
      upper[row] = 0.0;
    }
    if (row > 0) {
      // Forward elimination: subtract the multiple of the previous
      // row that zeroes this row's subdiagonal entry.
      const double multiplier = lower/diagonal[row - 1];
      diagonal[row] -= multiplier*upper[row - 1];
      rhs[row] -= multiplier*rhs[row - 1];
    }
  }

  // Back substitution fills interior second derivatives from the last row up.
  for (int row=interior - 1; row>=0; row--) {
    const double next = row + 1 < interior ? curvature[row + 2] : 0;
    curvature[row + 1] = (rhs[row] - upper[row]*next)/diagonal[row];
  }

  // Recover the endpoint second derivatives from the not-a-knot
  // relations the elimination removed: each endpoint extrapolates
  // linearly from its two neighboring interior values.
  const double first = x[1] - x[0];
  const double second = x[2] - x[1];
  curvature[0] = ((first + second)*curvature[1]
    - first*curvature[2])/second;
  const double last = x[count - 1] - x[count - 2];
  const double previous = x[count - 2] - x[count - 3];
  curvature[count - 1] = ((last + previous)*curvature[count - 2]
    - last*curvature[count - 3])/previous;

  free(diagonal);
  free(upper);
  free(rhs);

}

// reference_interval_3pcf: binary search for the interval index i with
// grid[i] <= coordinate < grid[i+1], clamped to the valid range.
// Only source-comparison readers call this function. Production preparation
// and evaluation find cells by arithmetic on declared uniform segments.
static int reference_interval_3pcf(
  const double* grid, // increasing node coordinates [count]
  const int count, // number of nodes
  const double coordinate // query position
)
{
  int lower = 0;
  int upper = count - 1;
  while (upper - lower > 1) {
    const int middle = lower + (upper - lower)/2;
    if (grid[middle] <= coordinate) {
      lower = middle;
    } else {
      upper = middle;
    }
  }
  return lower;
}
