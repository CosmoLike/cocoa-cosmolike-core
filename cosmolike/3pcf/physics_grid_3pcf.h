#ifndef COSMOLIKE_PHYSICS_GRID_3PCF_H
#define COSMOLIKE_PHYSICS_GRID_3PCF_H

#include "physics_3pcf.h"

#ifdef __cplusplus
extern "C" {
#endif

// Natural cubics for many rows of the same 3PCF table. The elimination
// weights depend only on the row length. A shorter uniform segment uses
// the same prefix, starting again at zero to impose its own boundary.
static inline void spline_factors_3pcf(
  const int count, // number of knots, at least two
  double* factor // caller's buffer [count], last entry unused
)
{
  factor[0] = 0.0;
  for (int node=1; node<count - 1; node++) {
    factor[node] = 1.0/(4.0 - factor[node - 1]);
  }
}

// Apply the [1,4,1] solve of basics.c's spline_coeffs_uniform with the
// prepared weights. Only the output changes, so independent lines can
// share the factors inside an OpenMP loop without allocating scratch.
static inline void spline_line_3pcf(
  const double* values, // one contiguous line [count]
  const int count, // number of knots on this uniform segment
  const double spacing, // distance between consecutive knots
  const double* factor, // elimination weights from spline_factors_3pcf
  double* curve // half the second derivative at each knot [count]
)
{
  const double scale = 3.0/(spacing*spacing);
  curve[0] = 0.0;
  for (int node=1; node<count - 1; node++) {
    const double rhs = scale*(values[node - 1] - 2.0*values[node]
      + values[node + 1]);
    curve[node] = (rhs - curve[node - 1])*factor[node];
  }
  curve[count - 1] = 0.0;
  for (int node=count - 2; node>0; node--) {
    curve[node] -= factor[node]*curve[node + 1];
  }
}

typedef struct feedback_3pcf feedback_3pcf;

// Build the immutable response object from one loaded input pair. A
// NULL input returns NULL, which the query functions accept whenever
// the amplitude is zero.
feedback_3pcf* feedback_create_3pcf(
  const feedback_input_3pcf* input // borrowed loaded tables; NULL returns NULL
);

// Release a response object; a NULL response does nothing.
void feedback_destroy_3pcf(
  feedback_3pcf* response // owned response object; NULL does nothing
);

// Multiplicative hydro-to-DMO power ratio exp(A ln R_P), which the
// caller applies to its DMO power spectrum.
double feedback_power_3pcf(
  const feedback_3pcf* response, // prepared tables; NULL only when A = 0
  double k,                      // comoving wavenumber in h/Mpc
  double z,                      // redshift
  double amplitude               // feedback amplitude A; 0 returns 1
);

// Multiplicative hydro-to-DMO bispectrum ratio exp(A ln R_B), which
// the caller applies to its DMO bispectrum.
double feedback_bispectrum_3pcf(
  const feedback_3pcf* response, // prepared tables; NULL only when A = 0
  const double* sides,           // triangle wavenumbers in h/Mpc [3]
  double z,                      // redshift
  double amplitude               // feedback amplitude A; 0 returns 1
);

typedef struct baseline_3pcf baseline_3pcf;

// Return 1 only for equal-length, byte-identical flat ln B tables; return
// 0 otherwise. A boost > 1 makes the owned dense table longer than the
// supplied raw table, so only boost = 1 can match directly.
int baseline_matches_logb_3pcf(
  const baseline_3pcf* owner, // owned dense baseline table
  const double* values, // supplied contiguous flat ln B values
  const int count // number of supplied double values
);

// Validate axes and finite logarithms without allocating or upsampling.
void baseline_validate_3pcf(
  const baseline_input_3pcf* input // required input table
);
baseline_3pcf* baseline_create_3pcf(
  const baseline_input_3pcf* input // borrowed arrays; NULL returns NULL
);
void baseline_destroy_3pcf(
  baseline_3pcf* baseline // owned object; NULL does nothing
);
double baseline_bispectrum_3pcf(
  const baseline_3pcf* baseline, // prepared physical B table
  const double* sides, // validated triangle sides [3], h/Mpc, any order
  double z // redshift inside the declared domain
);

// Every setting contributes to a prepared table's identity. The object is
// immutable: changing any setting, source bin, model or IA value requires
// a new object. Counts specify nodes, except that a log portion hands its
// last node to the linear portion that follows it, as in fastnc (the
// Python three-point code these tables port).
//
// Names used by the settings (physics_grid_3pcf.c derives the charts):
//
//   RUV  = sorted-side triangle chart of the NLA (nonlinear-alignment)
//          baseline: r = middle side, u = smallest/middle and
//          v = (largest - middle)/smallest
//   PUV  = ordered-side triangle chart of the TATT (tidal-alignment-
//          tidal-torque) residual: p = perimeter, u = ell1/p and
//          v = ell2/p
//   GGG  = pure-gravity three-shear correlation; the signed storage
//          modes use it as a positive reference
//   PSI  = opening angle arctan(ell2/ell1) of the two Fourier legs
//   mu   = cosine of the angle between those legs; the Legendre
//          multipoles b_L expand the projected bispectrum in mu
//   epmu = caps mu at 1 - epmu, which keeps the closing side of each
//          sampled triangle away from its degenerate (zero) limit
typedef struct {
  double ell_min; // smallest Fourier multipole on either leg
  double ell_max; // largest Fourier multipole on either leg
  double epmu; // caps mu, the two-leg angle cosine, at 1 - epmu
  double shape_stretch; // bounded-tanh concentration near squeezed edges
  double psi_scale; // 0=log PSI; positive=log PSI+PSI/scale in production
  int nr; // nodes in log r, the middle side of the sorted RUV table
  int nu; // nodes in log u, the smallest/middle side ratio
  int nv; // nodes in v = (largest-middle)/smallest, linear in [0,1]
  int np; // nodes in log p, the PUV residual perimeter
  int npu_log; // log-spaced PUV shape nodes beside each squeezed edge
  int npu_linear; // uniform PUV shape nodes across the central region
  int nell; // nodes in log ELL, the two-leg magnitude of the b_L table
  int npsi_log; // log-spaced PSI nodes below the 1e-3 rad join
  int npsi_linear; // uniform PSI nodes from the join up to pi/4
  int nmu_log; // log-spaced nodes in 1-mu against the epmu cap
  int nmu_linear; // uniform nodes in 1-mu over the rest of [-1,1]
  int lmax; // largest Legendre degree kept in the b_L table
  int reference_mode; // 1 preserves source irregular grids and linear reads
  int table_boost; // natural-cubic dense-grid factor for RUV/PUV tables
  int multipole_boost; // dense-grid factor for b_L(log ELL,angular chart)
  int npsi; // production node count uniform in the chosen angular chart
  int prepare_multipoles; // zero omits b_L when only full filters are needed
  int nshape; // production uniform bounded-tanh shape-coordinate count
  int signed_baseline; // 1 stores log GGG and the signed ratio NLA/GGG
  int residual_scaling; // 1 scales PUV by positive GGG at equal p/3 sides
} physics_grid_settings_3pcf;

typedef struct physics_grid_3pcf physics_grid_3pcf;
typedef struct physics_grid_query_3pcf physics_grid_query_3pcf;

// Fill the settings with the fastnc reference resolution, so a default
// grid reproduces the pinned source's sampling.
void physics_grid_defaults_3pcf(
  physics_grid_settings_3pcf* settings // the structure to fill completely
);

// Create one prepared grid for a single ordered source triplet.
physics_grid_3pcf* physics_grid_create_3pcf(
  const physics_model_3pcf* model, // immutable physical model, borrowed
  const physics_ia_3pcf* parameters, // IA coefficients of this triplet
  const int* bins, // [3], ordered source legs
  const physics_grid_settings_3pcf* settings // interpolation settings
);

// Create one grid per ordered source triplet, sharing every expensive
// line-of-sight evaluation across the batch.
void physics_grid_create_many_3pcf(
  const physics_model_3pcf* model, // immutable physical model, borrowed
  const physics_ia_3pcf* parameters, // IA coefficients shared by every triplet
  int ntriplet, // number of ordered source triplets
  const int* bins, // [ntriplet,3], ordered source legs
  const physics_grid_settings_3pcf* settings, // shared by every grid
  physics_grid_3pcf** out // caller owns ntriplet returned objects
);

// Build grids for the serial-owner aperture total only. Projected
// RUV/PUV tables are released after each grid's b_L preparation; do not
// expose these grids to direct projected-bispectrum readers.
void physics_grid_create_many_aperture_3pcf(
  const physics_model_3pcf* model, // immutable physical model, borrowed
  const physics_ia_3pcf* parameters, // IA shared by all triplets
  int ntriplet, // number of ordered source triplets
  const int* bins, // [ntriplet,3], ordered source legs
  const physics_grid_settings_3pcf* settings, // must prepare multipoles
  physics_grid_3pcf** out // caller owns ntriplet returned objects
);

// Release a grid and every array it owns; NULL is allowed.
void physics_grid_destroy_3pcf(
  physics_grid_3pcf* grid // owned grid; NULL is allowed
);

// Interpolate the projected E-mode bispectrum at one triangle of
// Fourier multipoles; callers multiply any pixel window afterwards.
double physics_grid_projected_3pcf(
  const physics_grid_3pcf* grid, // prepared immutable tables
  double ell1, // first triangle side, a positive Fourier multipole
  double ell2, // second triangle side
  double ell3, // closing third side; the three must form a triangle
  int component // total=0, NLA baseline=1, residual IA=2
);

// Full compensated-filter aperture statistic with this grid standing in
// for the direct bispectrum provider; physics_3pcf.h declares the
// quadrature measure and the filter convention.
void physics_grid_aperture_full_3pcf(
  const physics_grid_3pcf* grid, // prepared tables replacing direct B
  int nell, // quadrature nodes on each Fourier leg
  const double* ell, // [nell], increasing leg-magnitude nodes
  const double* dell, // [nell], leg-magnitude quadrature weights
  int nphi, // quadrature nodes in the angle between the legs
  const double* phi, // [nphi], angles between the two legs, radians
  const double* dphi, // [nphi], angular quadrature weights
  int nfilter, // number of aperture filter triples
  const double* filters, // [nfilter,3], radii for the ordered legs
  double* out // [nfilter], one aperture value per filter triple
);

// b_L at every ordered (ell1,ell2) pair, read from the prepared table;
// physics_multipoles_3pcf in physics_3pcf.h declares the convention.
void physics_grid_multipoles_3pcf(
  const physics_grid_3pcf* grid, // prepared b_L grid
  int nell, // requested Fourier values on each ordered leg
  const double* ell, // [nell], positive multipoles
  int component, // total=0, NLA baseline=1, residual IA=2
  double* out // [lmax+1,nell,nell], same convention as direct multipoles
);

// A query owns interpolation geometry for one fixed caller ell array.
// It borrows neither the source grid nor its physical multipoles, so the
// caller may destroy the source grid after construction.
//
// Matching compares the complete physical and chart axes, their sizes,
// L cutoff and chart choice. A changed cosmology or source triplet can
// reuse this geometry when those keys agree exactly; evaluation always
// reads fresh b_L values from the grid the caller passes. Changing the
// caller's ell values requires a new query even at the same size.
physics_grid_query_3pcf* physics_grid_query_create_3pcf(
  const physics_grid_3pcf* grid, // prepared b_L grid defining interpolation
  int nell, // number of requested Fourier values on each ordered leg
  const double* ell // [nell], positive multipoles; the query copies them
);

int physics_grid_query_matches_3pcf(
  const physics_grid_query_3pcf* query, // immutable owned geometry
  const physics_grid_3pcf* grid // returns zero for NULL or incompatible input
);

int physics_grid_query_nell_3pcf(
  const physics_grid_query_3pcf* query // requested output Fourier size
);

int physics_grid_query_lmax_3pcf(
  const physics_grid_query_3pcf* query // largest Legendre degree it keeps
);

void physics_grid_query_evaluate_3pcf(
  const physics_grid_query_3pcf* query, // immutable charts, cells and weights
  const physics_grid_3pcf* grid, // matching geometry, current physical values
  int component, // total=0, NLA baseline=1, residual IA=2
  double* out // [lmax+1,nell,nell], must not overlap grid or query storage
);

void physics_grid_query_destroy_3pcf(
  physics_grid_query_3pcf* query // release owned arrays; NULL is allowed
);

// Expose the actual interpolation coordinates for diagnostics and records.
// axis selects one coordinate:
//
//   0 = log_r          4 = pu
//   1 = log_u          5 = log_ELL
//   2 = v              6 = log_small_PSI
//   3 = log_p          7 = mu
void physics_grid_axis_3pcf(
  const physics_grid_3pcf* grid, // prepared grid
  int axis, // 0..7, in the order listed above
  int* count, // out: node count of that axis
  const double** values // out: borrowed pointer to the axis nodes
);

#ifdef __cplusplus
}
#endif
#endif
