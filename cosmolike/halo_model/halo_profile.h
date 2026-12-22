#ifndef __COSMOLIKE_HALO_PROFILE_H
#define __COSMOLIKE_HALO_PROFILE_H

#include <gsl/gsl_sf.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#include "cosmolike/basics.h"

#include "log.c/src/log.h"

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------
// The shared NFW profile table: one owner of the numerical machinery
// behind the truncated-NFW Fourier transform (the u_nfw_c header in
// halo_model/halo.c derives the formulas). The table lives in a
// caller-owned descriptor (nfw_profile below), so every consumer of these
// readers states which table it reads:
//
//   nfw_profile_prepare   builds the f, G rows into a descriptor
//   nfw_profile_slopes    adds the Hermite slope rows (the IA reader)
//   nfw_profile_reset     frees a descriptor's rows
//   nfw_pos, nfw_um,
//   nfw_um4 and helpers   the scalar and SIMD table readers
//   nfw_u                 normalized scalar profile, including q = 0
//   nfw_fg_read           f(t), g(t) by cubic Hermite (the IA kernel)
//
// Ownership: the descriptor belongs to the caller (halo.c holds the
// instance of the ordinary halo and IA code; the three-point
// covariance holds its own). Preparation and the slope build take a
// mutable descriptor; every reader takes a const one.
//
// A new descriptor must start zero-initialized - nfw_profile prof =
// {0} - so the first preparation sees NULL rows: the builders free
// whatever row pointers they find.
//
// The caller decides when to rebuild and calls nfw_profile_prepare.
// halo.c and halo_cluster.c rebuild when Ntable.random changes or when
// the stored node count differs from Ntable.halo_nfw_n; the
// three-point covariance uses a fixed node count. The table depends
// only on the node count, never on cosmology or nuisance parameters.
//
// The builders are defined inline in this header, so every target
// that compiles a consumer links without a dedicated halo_profile
// object (the standalone three-point covariance target among them);
// halo_profile.c remains the one-line home that project build files
// name.
//
// Thread safety: the builders are not thread-safe and must finish on
// one thread before any parallel region reads the descriptor (prepare,
// publish, then workers read). Every reader is thread-safe on a
// published descriptor.
//
// Units: the table axis is ln t for the dimensionless t = k r_s (and
// t = (1 + c) k r_s); f, g and u m(c) are dimensionless.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// The NFW transform table, shared by u_nfw_c, the spectrum table
// builders and the IA readers: the two smooth functions f, g of
// Abramowitz & Stegun
// 5.2.6-5.2.7 that carry the non-oscillating part of the sine and
// cosine integrals (u_nfw_c's header in halo.c derives them),
//
//   Si(t) = pi/2 - f(t) cos t - g(t) sin t,   Ci(t) = f(t) sin t - g(t) cos t
//   ->  f = Ci sin t + (pi/2 - Si) cos t,   g = -Ci cos t + (pi/2 - Si) sin t
//
// stored as f(t) and G(t) = g(t) + ln t (g ~ -ln t at t -> 0; G stays
// finite, -gamma_E there) at n_nodes nodes uniform in ln t over
// [NFW_TMIN, NFW_TASY]:
//
//   tab[0][i] = f(t_i),   tab[1][i] = G(t_i),   ln t_i = lim[0] + i lim[2]
//
// Reads (nfw_um) interpolate linearly in ln t between nodes, clamp
// below NFW_TMIN and switch to the asymptotic series above NFW_TASY.
// ---------------------------------------------------------------------------
static const double NFW_TMIN = 1e-10; // reads clamp below NFW_TMIN
static const double NFW_TASY = 50.0;  // asymptotic series above NFW_TASY

typedef struct {
  uint64_t cache;      // the caller's key of the table (Ntable.random
                       // in halo.c and halo_cluster.c; both also
                       // rebuild when n_nodes differs from
                       // Ntable.halo_nfw_n)
  int n_nodes;         // number of ln t nodes
  double lim[3];       // ln t axis: first, last, spacing
  double inv_spacing;  // 1/spacing (nfw_pos multiplies by it)
  double** tab;        // [2][n_nodes] f(t), G(t) = g(t) + ln t
  double** fg_slope;   // [2][n_nodes] Hermite rows h df/dln t and
                       // h dG/dln t of nfw_fg_read (nfw_profile_slopes;
                       // NULL until built, freed on every rebuild)
} nfw_profile;


// Build the f, G rows of prof at n_nodes ln t nodes and store key as
// its cache tag: frees any previous rows (the Hermite slope rows too,
// which derive from the table), fills the table (a parallel loop: call
// outside any parallel region) and publishes it in prof.
//
// The caller owns the rebuild condition (the file banner), hands in a
// zero-initialized descriptor on the first call, and asks for at least
// two nodes: the axis spacing divides by n_nodes - 1 and the reads clamp
// onto the cell i = n_nodes - 2, so fewer than two nodes defines no
// table (checked; a short request aborts).
static inline void nfw_profile_prepare(
    nfw_profile* prof,   // the descriptor to (re)build
    const int n_nodes,   // ln t nodes of the table, at least 2
    const uint64_t key   // the caller's cache tag, stored in prof
  )
{
  if (2 > n_nodes) {
    log_fatal("nfw_profile_prepare: n_nodes = %d < 2", n_nodes);
    exit(1);
  }

  // f(t_i), G(t_i) from GSL Si, Ci (formulas in the table banner); the
  // caller owns the rebuild condition. The slope rows derive from the
  // table, so they go with it; nfw_profile_slopes rebuilds them on
  // demand.
  if (NULL != prof->tab) {
    free(prof->tab);
  }
  if (NULL != prof->fg_slope) {
    free(prof->fg_slope);
    prof->fg_slope = NULL;
  }

  // --- 1. AXIS SETUP ---
  double** tab = (double**) malloc2d(2, n_nodes);
  double* lim  = prof->lim;
  lim[0] = log(NFW_TMIN);
  lim[1] = log(NFW_TASY);
  lim[2] = (lim[1] - lim[0])/((double) n_nodes - 1.0);

  // --- 2. TABLE FILL ---
  // PHYSICAL DERIVATION & LOGIC FLOW
  //   1. node: ln t_i = lim[0] + i lim[2],   t_i = exp(ln t_i)
  //   2. f(t) =  Ci(t) sin t + (pi/2 - Si(t)) cos t
  //   3. G(t) = -Ci(t) cos t + (pi/2 - Si(t)) sin t + ln t = g(t) + ln t
  //
  // One node per iteration: each writes tab[0][i] and tab[1][i] only.
  #pragma omp parallel for schedule(static)
  for (int i=0; i<n_nodes; i++) {
    const double lnt = lim[0] + i*lim[2];
    const double t   = exp(lnt);
    const double si  = gsl_sf_Si(t);
    const double ci  = gsl_sf_Ci(t);
    tab[0][i] = ci*sin(t) + (M_PI_2 - si)*cos(t);        // f(t)
    tab[1][i] = -ci*cos(t) + (M_PI_2 - si)*sin(t) + lnt; // G(t)
  }

  // --- 3. PUBLISH ---
  prof->n_nodes     = n_nodes;
  prof->inv_spacing = 1.0/lim[2];
  prof->tab         = tab;
  prof->cache       = key;
}


// Build the cubic Hermite slope rows of nfw_fg_read from the table of
// prof, if they are not built: at node ln t_i, h df/dln t = -h t g(t)
// and h dG/dln t = h t f(t), with g = G - ln t and h the node spacing
// (the slopes are exact: nfw_fg_read's header). nfw_profile_prepare
// frees the rows with the table, so a rebuilt table never keeps the
// slopes of the previous one. nfw_profile_prepare must have run;
// single-threaded, as the builders above.
static inline void nfw_profile_slopes(
    nfw_profile* prof    // the descriptor to add slope rows to
  )
{
  // NULL means "not built for this table" (the header above)
  if (NULL != prof->fg_slope) {
    return;
  }

  double** fg_slope = (double**) malloc2d(2, prof->n_nodes);
  for (int i=0; i<prof->n_nodes; i++) {
    const double lnt = prof->lim[0] + i*prof->lim[2];
    const double t   = exp(lnt);
    const double f_i = prof->tab[0][i];
    const double g_i = prof->tab[1][i] - lnt;
    fg_slope[0][i] = -t*g_i*prof->lim[2];
    fg_slope[1][i] = t*f_i*prof->lim[2];
  }
  prof->fg_slope = fg_slope;
}


// Free every row of prof and zero the descriptor, so a later
// nfw_profile_prepare starts from a clean state.
static inline void nfw_profile_reset(
    nfw_profile* prof    // the descriptor to release
  )
{
  if (NULL != prof->tab) {
    free(prof->tab);
  }
  if (NULL != prof->fg_slope) {
    free(prof->fg_slope);
  }
#ifdef __cplusplus
  *prof = nfw_profile{};
#else
  *prof = (nfw_profile) {0};
#endif
}


// Position of ln t on the table grid of prof: node index i and the
// fraction frac of the interval [i, i + 1], so a read is
// tab[i] + frac*(tab[i + 1] - tab[i]); f and G share the grid. Below
// NFW_TMIN the read returns tab[0]; i is clamped onto the last
// interval. nfw_profile_prepare must have run.
//
// A position that is not finite and nonnegative (ln t = +inf, for
// example) gives i = 0 and frac = NaN: the read returns NaN instead of
// an index outside the table. The clamp compares the double position
// before the cast to int, so a large ln t cannot overflow the index.
static inline int nfw_pos(
    const nfw_profile* prof, // the table descriptor
    const double lnt,        // ln t
    double* frac             // output: fraction of the interval [i, i + 1]
  )
{
  const double pos = (fmax(lnt, prof->lim[0]) - prof->lim[0])
                     *prof->inv_spacing;

  if (!(isfinite(pos) && pos >= 0.0)) {
    *frac = NAN;
    return 0;
  }
  const int i = pos >= prof->n_nodes - 2
      ? prof->n_nodes - 2 : (int)pos;

  *frac = pos - i;
  return i;
}


// u m(c) of the NFW transform for one halo at one k (u_nfw_c header),
//
//   u m(c) = [g(x) - g(xu)] + 2 g(xu) sin^2(c x/2) + [f(xu) - 1/xu] sin(c x)
//   x = k r_s,   xu = (1 + c) x
//
// with f, g read from the table of prof as f and G = g + ln t:
//
//   fu = f(xu),   Gx = G(x),   Gu = G(xu),   gu = g(xu) = Gu - ln xu,
//   g(x) - g(xu) = Gx - Gu + ln(1 + c)
//
// The caller passes lnx = ln x and ln1c = ln(1 + c) (the table axis is
// ln t) and divides by m(c). nfw_profile_prepare must have run (the
// build is not thread-safe; this read is).
static inline double nfw_um(
    const nfw_profile* prof, // the table descriptor
    const double c,          // concentration r_Delta/r_s
    const double x,          // k r_s
    const double lnx,        // ln x
    const double ln1c        // ln(1 + c)
  )
{
  const double* RESTRICT tab_f = prof->tab[0];  // f(t) on the ln t grid
  const double* RESTRICT tab_G = prof->tab[1];  // G(t) = g(t) + ln t
  const double lnxu = lnx + ln1c;       // ln xu, xu = (1 + c) x
  const double xu = (1.0 + c)*x;

  // f(xu), G(x), G(xu): table reads up to NFW_TASY, the asymptotic
  // series (A&S 5.2.34-35) above it, nested,
  //   f(t) ~ (1 - 2!/t^2 + 4!/t^4 - 6!/t^6 + 8!/t^8)/t
  //   g(t) ~ (1 - 3!/t^2 + 5!/t^4 - 7!/t^6 + 9!/t^8)/t^2
  // (2, 12, 30, 56 and 6, 20, 42, 72 are the ratios of consecutive
  // coefficients). x < xu, so x may sit in the table when xu does not.
  double fu;
  double Gx;
  double Gu;
  if (xu <= NFW_TASY) {
    double frac_u;
    double frac_x;
    // f and G share the grid
    const int iu = nfw_pos(prof, lnxu, &frac_u);
    const int ix = nfw_pos(prof, lnx, &frac_x);
    Gu = frac_u*(tab_G[iu + 1] - tab_G[iu]) + tab_G[iu];
    fu = frac_u*(tab_f[iu + 1] - tab_f[iu]) + tab_f[iu];
    Gx = frac_x*(tab_G[ix + 1] - tab_G[ix]) + tab_G[ix];
  }
  else {
    const double inv_xu2 = 1.0/(xu*xu); // series variable inv_xu2 = 1/xu^2
    fu =
        (1.0 - 2.0*inv_xu2*(1.0 - 12.0*inv_xu2
            *(1.0 - 30.0*inv_xu2*(1.0 - 56.0*inv_xu2))))/xu;
    Gu =
        inv_xu2*(1.0 - 6.0*inv_xu2*(1.0 - 20.0*inv_xu2
            *(1.0 - 42.0*inv_xu2*(1.0 - 72.0*inv_xu2)))) + lnxu;
    if (x <= NFW_TASY) {
      double frac_x;
      const int ix = nfw_pos(prof, lnx, &frac_x);
      Gx = frac_x*(tab_G[ix + 1] - tab_G[ix]) + tab_G[ix];
    }
    else {
      const double inv_x2 = 1.0/(x*x); // series variable inv_x2 = 1/x^2
      Gx =
          inv_x2*(1.0 - 6.0*inv_x2*(1.0 - 20.0*inv_x2
            *(1.0 - 42.0*inv_x2*(1.0 - 72.0*inv_x2)))) + lnx;
    }
  }

  // u m(c) = [g(x) - g(xu)] + 2 g(xu) sin^2(c x/2) + [f(xu) - 1/xu] sin(c x),
  // with g(x) - g(xu) = Gx - Gu + ln1c
  const double gu = Gu - lnxu;          // g(xu)
  const double sin_half = sin(0.5*c*x); // sin(c x/2)
  return (Gx - Gu + ln1c) + 2.0*gu*sin_half*sin_half + (fu - 1.0/xu)*sin(c*x);
}


// Normalized transform of an NFW profile truncated at the caller's radius
// r_Delta. With c = r_Delta/r_s and q = k*r_Delta, its mass integral is
//
//   u(c,q) = int_0^c dy y/(1+y)^2 sinc(q*y/c) / m(c),
//   m(c) = ln(1+c) - c/(1+c),   sinc(t) = sin(t)/t.
//
// At q = 0 every mass element has unit Fourier phase, so u = 1 exactly.
// Return that value before taking logarithms or forming radial moments.
// For 0 < q < 1e-4, expand sinc through its quadratic term. The moment
// below is int_0^c dy y^3/(1+y)^2; division by m(c) normalizes its mass
// weight. The next sinc term contributes at most q^4/120 since every
// radius is at most r_Delta. This avoids the cancellation between the
// logarithmic terms of the general expression near zero. Below c = 0.01
// the moment and m(c) themselves are summed as power series in c (the
// branch comment says why).
//
// Above that branch, nfw_um supplies the same transform multiplied by
// m(c), using the prepared f/G table. The caller supplies positive finite
// c and nonnegative finite q and prepares prof before any table read.
// This reader chooses no mass definition, concentration law or units:
// only the dimensionless product q enters it.
static inline double nfw_u(
  const nfw_profile* prof, // immutable prepared f/G table
  const double c, // concentration r_Delta/r_s
  const double q // dimensionless k*r_Delta, including zero
)
{
  if (0.0 == q) {
    return 1.0;
  }
  // Small q and small c. m(c) = ln(1+c) - c/(1+c) is about c^2/2 while
  // each term is about c, so the subtraction has a relative error near
  // 2 eps/c (eps the double precision). Expanding y/(1+y)^2 =
  // sum_n (n+1) (-y)^n y gives both integrals as series in c,
  //
  //   m(c)   = c^2 S_2,  S_2 = sum_n (-c)^n (n+1)/(n+2)
  //   moment = c^4 S_4,  S_4 = sum_n (-c)^n (n+1)/(n+4),
  //
  // summed by Horner from n = 25 down. With x = q/c the powers of c
  // cancel: x^2 moment/m(c) = q^2 S_4/S_2. At c < 0.01 the first
  // omitted term is below c^26, far under double precision.
  if (1.0e-4 > q && c < 0.01) {
    double mass_series = 0.0;
    double moment_series = 0.0;
    for (int order=25; order>=0; order--) {
      mass_series = (order+1.0)/(order+2.0) - c*mass_series;
      moment_series = (order+1.0)/(order+4.0) - c*moment_series;
    }
    return 1.0 - q*q*moment_series/(6.0*mass_series);
  }
  const double one_plus_c = 1.0 + c;
  const double ln1c = log1p(c);
  const double normalization = ln1c - c/one_plus_c;
  const double x = q/c;

  if (1.0e-4 > q) {
    const double moment =
        0.5*one_plus_c*one_plus_c - 3.0*one_plus_c
        + 3.0*log(one_plus_c) + 1.0/one_plus_c + 1.5;
    return 1.0 - x*x*moment/(6.0*normalization);
  }

  return nfw_um(prof, c, x, log(x), ln1c)/normalization;
}


// The packed readers use the C-only SIMD types and helpers of basics.h.
#ifndef __cplusplus
// ---------------------------------------------------------------------------
// SIMD path of the halo spectra: nfw_um on four mass nodes at once.
//
// The mass-node sums of p_gm and p_gg call nfw_um4, which is nfw_um
// with each of its four arguments carrying four nodes (one per lane of
// a v4d). With platform sine, each result lane is bitwise
// the scalar nfw_um. The AVX2/FMA sine calculation changes rounding.
// v4d (four doubles) and v2d (two doubles) are the SIMDe vector types
// of basics.h, which explains their lanes.
//
// The helpers below build nfw_um4, in reading order:
//
//   cosmo_fmadd4, cosmo_fnmadd4 - a*b + c and c - a*b, rounded once where
//                             the scalar path fuses them
//   nfw_pos4                - position (node index, fraction) of ln t
//                             on the table grid
//   nfw_read4               - the linear table read at that position
//   nfw_sin4 / nfw_sincos4 - scalar libm or AVX2-only reduced sin/cos
//   nfw_series_step4        - one bracket of the asymptotic series
//   nfw_G_asym4             - the asymptotic series of G(t)
//   nfw_um4                 - the kernel itself
//
// Each header says what its function computes, how the lanes map to
// nodes and why the original scalar-trig path is bitwise equal under the
// strict IEEE flags (-frounding-math -ftrapping-math):
//   - fused multiply-adds exactly where the scalar path fuses
//   - sign-bit masks instead of FP compares
//   - table indices truncated and clamped in double
//   - every helper always inlined (on arm64 a v4d is a union of two NEON
//     registers and a real call would pass it through memory)
// ---------------------------------------------------------------------------


// ---------------------------------------------------------------------------
// nfw_pos4: nfw_pos on four lanes, the position of ln t on the table
// grid of prof for four values of t at once.
//
// The table stores f and G at uniform nodes ln t_i = ln t_min +
// i spacing. A "position" is the pair (i, frac) that places ln t in the
// grid: i is the index of the node at or below ln t, and frac in [0, 1)
// is how far ln t sits into the cell [ln t_i, ln t_{i+1}], in cells:
//
//   pos  = (max(ln t, ln t_min) - ln t_min)/spacing
//   i    = min(trunc(pos), n_nodes - 2)      (clamped onto the last cell)
//   frac = pos - i
//
// Lane l of vlnt is one ln t; index[l] and lane l of the result are its
// i and frac. Below ln t_min the clamp puts the read at the first node
// (f and G are flat there, see NFW_TMIN).
//
// Why it is bitwise nfw_pos: the scalar path computes pos in double,
// converts it to int (which truncates) and clamps. Here trunc and min
// are taken in double, and both are exact for the non-negative
// positions of the grid (an integer-valued double rounds to nothing),
// so pos - i is the same double and the int conversion, done lane by
// lane, yields the same i. Compares are avoided on purpose: the strict
// IEEE flags split a vector FP compare into scalar compares per lane.
//
// Parameters:
//   prof  - the table descriptor
//   vlnt  - ln t on four lanes
//   index - output: the node index i of each lane
//
// Returns:
//   frac, the fraction of the cell [i, i + 1], on each lane
// ---------------------------------------------------------------------------
// scalar: for (j=0; j<4; j++) index[j] = nfw_pos(prof,lnt[j],&frac[j]);
// Each of these four arguments requests its own interpolation cell.
static inline __attribute__((always_inline)) v4d nfw_pos4(
    const nfw_profile* prof, // the table descriptor
    const v4d vlnt,          // ln t on four lanes
    int index[4]             // output: node index i of each lane
  )
{
  // ln t_min, the first grid node, in all four lanes (set1 copies one
  // scalar into every lane)
  const v4d vlnt_min = simde_mm256_set1_pd(prof->lim[0]);

  // 1/spacing of the grid in all four lanes
  const v4d vinv_spacing = simde_mm256_set1_pd(prof->inv_spacing);

  // n_nodes - 2, the index of the last cell, in all four lanes
  const v4d vlast_cell = simde_mm256_set1_pd((double) (prof->n_nodes - 2));

  // scalar (nfw_pos): pos = (max(ln t, ln t_min) - ln t_min)/spacing,
  // i = min(trunc(pos), n - 2), each step below on all four lanes

  // max(ln t, ln t_min): the table clamp below ln t_min
  const v4d vlnt_clamped = simde_mm256_max_pd(vlnt, vlnt_min);

  // ln t - ln t_min, the distance from the first grid node
  const v4d vlnt_offset = simde_mm256_sub_pd(vlnt_clamped, vlnt_min);

  // pos = (ln t - ln t_min)/spacing, the position in grid cells
  const v4d vpos = simde_mm256_mul_pd(vlnt_offset, vinv_spacing);

  // trunc(pos): round toward zero, the cell number as a double
  const v4d vpos_trunc = simde_mm256_round_pd(vpos, SIMDE_MM_FROUND_TO_ZERO);

  // i = min(trunc(pos), n - 2): the last-cell clamp
  const v4d vnode = simde_mm256_min_pd(vpos_trunc, vlast_cell);

  double node[4];

  // the four cell numbers to the plain double[4] (storeu writes the four
  // lanes to memory), then to int lane by lane
  simde_mm256_storeu_pd(node, vnode);
  for (int lane=0; lane<4; lane++) {
    index[lane] = (int) node[lane];
  }

  // frac = pos - i on each lane
  return simde_mm256_sub_pd(vpos, vnode);
}


// ---------------------------------------------------------------------------
// nfw_read4: the linear table read of nfw_um on four lanes.
//
// A read of the f, G table at position (i, frac) is the straight line
// between the two nodes that bracket ln t,
//
//   tab[i] + frac*(tab[i + 1] - tab[i]),
//
// frac = 0 at node i, frac = 1 at node i + 1 (nfw_pos4 gives i and
// frac). Lane l reads tab at index[l] with lane l of vfrac.
//
// Memory access: each lane needs the two neighbours tab[i], tab[i + 1],
// which sit side by side, so one 16-byte load per lane fetches both
// (a v2d pair). The four pairs are then regrouped into a v4d of left
// nodes and a v4d of right nodes. A gather instruction (four scattered
// loads in one call) would do the same, but it is slow on several x86
// cores and is lane-by-lane loads on NEON anyway.
//
// Why it is bitwise nfw_um: the scalar read is
// frac*(tab[i + 1] - tab[i]) + tab[i], which the compiler fuses into
// one multiply-add; the vector read fuses the same product through
// cosmo_fmadd4.
//
// Parameters:
//   tab   - the table row to read, f (prof->tab[0]) or G (prof->tab[1])
//   index - the node index i of each lane (from nfw_pos4)
//   vfrac - the fraction of the cell [i, i + 1] of each lane
//
// Returns:
//   the interpolated table value on each lane
// ---------------------------------------------------------------------------
// scalar: for (j=0; j<4; j++) {
//   i = index[j]; y[j] = frac[j]*(tab[i+1]-tab[i]) + tab[i];
// }
// Each lane reads the two endpoints of its own cell.
static inline __attribute__((always_inline)) v4d nfw_read4(
    const double* restrict tab,  // table row on the ln t grid: f or G
    const int index[4],          // node index i of each lane
    const v4d vfrac              // fraction of the cell of each lane
  )
{
  // the pair (tab[i], tab[i + 1]) of each lane, one two-double load each
  // (loadu reads two consecutive doubles from memory into a v2d)
  const v2d vpair0 = simde_mm_loadu_pd(tab + index[0]);  // lane 0's pair
  const v2d vpair1 = simde_mm_loadu_pd(tab + index[1]);  // lane 1's pair
  const v2d vpair2 = simde_mm_loadu_pd(tab + index[2]);  // lane 2's pair
  const v2d vpair3 = simde_mm_loadu_pd(tab + index[3]);  // lane 3's pair

  // regroup the pairs into left nodes tab[i] and right nodes tab[i + 1]:
  // unpacklo takes the first double of each pair, unpackhi the second

  // (tab[i0], tab[i1]): the left nodes of lanes 0,1
  const v2d vleft_low = simde_mm_unpacklo_pd(vpair0, vpair1);

  // (tab[i2], tab[i3]): the left nodes of lanes 2,3
  const v2d vleft_high = simde_mm_unpacklo_pd(vpair2, vpair3);

  // (tab[i0 + 1], tab[i1 + 1]): the right nodes of lanes 0,1
  const v2d vright_low = simde_mm_unpackhi_pd(vpair0, vpair1);

  // (tab[i2 + 1], tab[i3 + 1]): the right nodes of lanes 2,3
  const v2d vright_high = simde_mm_unpackhi_pd(vpair2, vpair3);

  // tab[i] on all four lanes (set_m128d joins the halves, low first)
  const v4d vleft = simde_mm256_set_m128d(vleft_high, vleft_low);

  // tab[i + 1] on all four lanes
  const v4d vright = simde_mm256_set_m128d(vright_high, vright_low);

  // tab[i + 1] - tab[i], the rise across the cell
  const v4d vrise = simde_mm256_sub_pd(vright, vleft);

  // frac*(tab[i + 1] - tab[i]) + tab[i], fused as the scalar read
  return cosmo_fmadd4(vfrac, vrise, vleft);
}


// ---------------------------------------------------------------------------
// Four-lane sine and cosine on the same half angle. The fast domain is
// |angle| <= 1e4. A two-word pi/2 and fused subtracts reduce each lane;
// Taylor polynomials through degree 19 (sine) and 20 (cosine) then
// evaluate on [-pi/4, pi/4]. Their coefficients are signed inverse
// factorials, derived directly from the sine/cosine series. The
// quadrant selection and out-of-range fallback are lane-local. This is
// an approximate libm replacement, not bitwise equivalent to nfw_sin4.
// Extreme and non-finite inputs use the platform sin/cos implementation.
// ---------------------------------------------------------------------------
// Return one bit per lane using the reduced polynomial. The caller uses
// the same mask to decide which full angles need the platform sine.
// scalar: for (j=0; j<4; j++) { s[j]=sin(angle[j]); c[j]=cos(angle[j]); }
// Each of the four mass nodes has its own angle and quadrant.
static inline __attribute__((always_inline)) int nfw_sincos4(
    const v4d angle, // four half angles in radians
    v4d* sine,       // sin(angle) per mass
    v4d* cosine      // cos(angle) per mass
  )
{
  // Ordered comparisons exclude NaNs. Keep |angle| <= 10000 so that
  // the nearest multiple of pi/2 has |q| <= 6366.
  // Lower limit of the reduction interval.
  const v4d lo = simde_mm256_set1_pd(-1.e4);
  // Upper limit of the reduction interval.
  const v4d hi = simde_mm256_set1_pd(1.e4);
  // Select arguments above the lower limit, endpoints included.
  const v4d ge = simde_mm256_cmp_pd(angle, lo, SIMDE_CMP_GE_OQ);
  // Select arguments below the upper limit, endpoints included.
  const v4d le = simde_mm256_cmp_pd(angle, hi, SIMDE_CMP_LE_OQ);
  // Both tests must pass in a lane.
  const v4d valid = simde_mm256_and_pd(ge, le);
  // Remember which lanes need libm after the reduction.
  const int valid_bits = simde_mm256_movemask_pd(valid);
  // Keep out-of-range inputs out of integer conversions.
  const v4d work = simde_mm256_and_pd(angle, valid);

  // Convert radians to quarter turns using 2/pi.
  const v4d inv_quarter = simde_mm256_set1_pd(0.63661977236758134308);
  // Each lane gives the number of quarter turns before rounding.
  const v4d turns = simde_mm256_mul_pd(work,inv_quarter);
  // The nearest integer leaves a residual of at most pi/4.
  const v4d nearest = simde_mm256_round_pd(turns,
      SIMDE_MM_FROUND_TO_NEAREST_INT | SIMDE_MM_FROUND_NO_EXC);
  // High part of pi/2, rounded to binary64.
  const v4d quarter_hi = simde_mm256_set1_pd(1.57079632679489655800);
  // Low part omitted by that rounding.
  const v4d quarter_lo = simde_mm256_set1_pd(6.12323399573676603587e-17);
  // Near a quadrant boundary the two large terms cancel. FMA retains
  // the full product until the subtraction, protecting the small residual.
  const v4d residual = cosmo_fnmadd4(nearest, quarter_hi, work);
  // Remove the low part of the same quarter turns.
  const v4d r = cosmo_fnmadd4(nearest, quarter_lo, residual);
  // Sine and cosine both advance by two powers at each polynomial step.
  const v4d z = simde_mm256_mul_pd(r, r);

  // Sine series on [-pi/4,pi/4]. The sign alternates with each
  // successive term, and the magnitude of coefficient j is 1/j!.
  // Start the sine polynomial with its degree-19 coefficient.
  v4d sp = simde_mm256_set1_pd(-8.22063524662432949554e-18);
  // Broadcast the coefficient of r^17.
  const v4d c17 = simde_mm256_set1_pd(2.81145725434552059811e-15);
  // Include the degree-17 term in the sine polynomial.
  sp = cosmo_fmadd4(sp, z, c17);
  // Broadcast the coefficient of r^15.
  const v4d c15 = simde_mm256_set1_pd(-7.64716373181981640551e-13);
  // Include the degree-15 term in the sine polynomial.
  sp = cosmo_fmadd4(sp, z, c15);
  // Broadcast the coefficient of r^13.
  const v4d c13 = simde_mm256_set1_pd(1.60590438368216133409e-10);
  // Include the degree-13 term in the sine polynomial.
  sp = cosmo_fmadd4(sp, z, c13);
  // Broadcast the coefficient of r^11.
  const v4d c11 = simde_mm256_set1_pd(-2.50521083854417202239e-08);
  // Include the degree-11 term in the sine polynomial.
  sp = cosmo_fmadd4(sp, z, c11);
  // Broadcast the coefficient of r^9.
  const v4d c9 = simde_mm256_set1_pd(2.75573192239858925110e-06);
  // Include the degree-9 term in the sine polynomial.
  sp = cosmo_fmadd4(sp, z, c9);
  // Broadcast the coefficient of r^7.
  const v4d c7 = simde_mm256_set1_pd(-1.98412698412698412526e-04);
  // Include the degree-7 term in the sine polynomial.
  sp = cosmo_fmadd4(sp, z, c7);
  // Broadcast the coefficient of r^5.
  const v4d c5 = simde_mm256_set1_pd(8.33333333333333321769e-03);
  // Include the degree-5 term in the sine polynomial.
  sp = cosmo_fmadd4(sp, z, c5);
  // Broadcast the coefficient of r^3.
  const v4d c3 = simde_mm256_set1_pd(-1.66666666666666657415e-01);
  // Include the degree-3 term in the sine polynomial.
  sp = cosmo_fmadd4(sp, z, c3);
  // Factor r^3 out of all terms after r.
  const v4d cube = simde_mm256_mul_pd(r, z);
  // Restore the leading linear term.
  const v4d sr = cosmo_fmadd4(cube, sp, r);

  // Cosine series on [-pi/4,pi/4]. The sign alternates with each
  // successive term, and the magnitude of coefficient j is 1/j!.
  // Start the cosine polynomial with its degree-20 coefficient.
  v4d cp = simde_mm256_set1_pd(4.11031762331216484407e-19);
  // Broadcast the coefficient of r^18.
  const v4d c18 = simde_mm256_set1_pd(-1.56192069685862252711e-16);
  // Include the degree-18 term in the cosine polynomial.
  cp = cosmo_fmadd4(cp, z, c18);
  // Broadcast the coefficient of r^16.
  const v4d c16 = simde_mm256_set1_pd(4.77947733238738525345e-14);
  // Include the degree-16 term in the cosine polynomial.
  cp = cosmo_fmadd4(cp, z, c16);
  // Broadcast the coefficient of r^14.
  const v4d c14 = simde_mm256_set1_pd(-1.14707455977297245073e-11);
  // Include the degree-14 term in the cosine polynomial.
  cp = cosmo_fmadd4(cp, z, c14);
  // Broadcast the coefficient of r^12.
  const v4d c12 = simde_mm256_set1_pd(2.08767569878681001866e-09);
  // Include the degree-12 term in the cosine polynomial.
  cp = cosmo_fmadd4(cp, z, c12);
  // Broadcast the coefficient of r^10.
  const v4d c10 = simde_mm256_set1_pd(-2.75573192239858882758e-07);
  // Include the degree-10 term in the cosine polynomial.
  cp = cosmo_fmadd4(cp, z, c10);
  // Broadcast the coefficient of r^8.
  const v4d c8 = simde_mm256_set1_pd(2.48015873015873015658e-05);
  // Include the degree-8 term in the cosine polynomial.
  cp = cosmo_fmadd4(cp, z, c8);
  // Broadcast the coefficient of r^6.
  const v4d c6 = simde_mm256_set1_pd(-1.38888888888888894189e-03);
  // Include the degree-6 term in the cosine polynomial.
  cp = cosmo_fmadd4(cp, z, c6);
  // Broadcast the coefficient of r^4.
  const v4d c4 = simde_mm256_set1_pd(4.16666666666666643537e-02);
  // Include the degree-4 term in the cosine polynomial.
  cp = cosmo_fmadd4(cp, z, c4);
  // First two terms of cos(r) are 1-r^2/2.
  const v4d one = simde_mm256_set1_pd(1.0);
  // Magnitude of the quadratic coefficient.
  const v4d half = simde_mm256_set1_pd(0.5);
  // Compute r^2/2 in each lane.
  const v4d quadratic = simde_mm256_mul_pd(half,z);
  // Subtract this from the constant.
  const v4d leading = simde_mm256_sub_pd(one,quadratic);
  // Factor r^4 out of the remaining terms.
  const v4d fourth = simde_mm256_mul_pd(z,z);
  // Add the higher powers to obtain cos(r).
  const v4d cr = cosmo_fmadd4(fourth,cp,leading);

  // Odd quadrants exchange sine and cosine. Bit 1 of q gives the sign
  // of sine, and bit 1 of q+1 gives the sign of cosine. Move those bits
  // to the sign position of each double, including negative quadrants.
  // q mod 4       0       1       2       3
  // sin(angle)    sr      cr     -sr     -cr
  // cos(angle)    cr     -sr     -cr      sr
  // AVX2 converts to 32-bit integers first. Sign extension preserves
  // the two low bits for negative q. Bit 0 selects the swap, and bit 1
  // selects the sign to flip with XOR after shifting it into bit 63.
  // Convert the four exact quadrant numbers to 32-bit integers.
  const simde__m128i q32 = simde_mm256_cvtpd_epi32(nearest);
  // Widen each index to the width of one double.
  const simde__m256i q = simde_mm256_cvtepi32_epi64(q32);
  // A one-quadrant shift gives the corresponding cosine signs.
  const simde__m256i step = simde_mm256_set1_epi64x(1);
  // Compute q+1 for each lane.
  const simde__m256i next = simde_mm256_add_epi64(q,step);
  // Bit 1 of a quadrant index selects the negative half cycle.
  const simde__m256i two = simde_mm256_set1_epi64x(2);
  // Move parity into bit 63, which blendv uses for its decision.
  const simde__m256i parity = simde_mm256_slli_epi64(q,63);
  // Read the parity bits as a floating-point selection mask.
  const v4d swap = simde_mm256_castsi256_pd(parity);
  // Extract the sign bits for the sine quadrants.
  const simde__m256i negative_s = simde_mm256_and_si256(q,two);
  // Extract them one quarter turn later for cosine.
  const simde__m256i negative_c = simde_mm256_and_si256(next,two);
  // Move bit 1 to the sign position of the sine.
  const simde__m256i mask_s = simde_mm256_slli_epi64(negative_s,62);
  // Do the same for the cosine.
  const simde__m256i mask_c = simde_mm256_slli_epi64(negative_c,62);
  // Reinterpret the sine mask without changing any bits.
  const v4d sign_s = simde_mm256_castsi256_pd(mask_s);
  // Reinterpret the cosine mask.
  const v4d sign_c = simde_mm256_castsi256_pd(mask_c);
  // Odd quadrants use cos(r) for the sine.
  const v4d sin_part = simde_mm256_blendv_pd(sr,cr,swap);
  // Odd quadrants use sin(r) for the cosine.
  const v4d cos_part = simde_mm256_blendv_pd(cr,sr,swap);
  // Apply the sign of sin(angle) according to the quadrant.
  *sine = simde_mm256_xor_pd(sin_part,sign_s);
  // Apply the sign of cos(angle).
  *cosine = simde_mm256_xor_pd(cos_part,sign_c);
  if (15 != valid_bits) {
    double x[4], out_s[4], out_c[4];
    // Recover the original radians, including exceptional lanes.
    simde_mm256_storeu_pd(x, angle);
    // Save the reduced sines.
    simde_mm256_storeu_pd(out_s, *sine);
    // Save the reduced cosines.
    simde_mm256_storeu_pd(out_c, *cosine);
    for (int lane=0; lane<4; lane++) {
      if (!(valid_bits & (1 << lane))) {
        cosmo_sincos(x[lane], &out_s[lane], &out_c[lane]);
      }
    }
    // Restore the four sines including platform corrections.
    *sine = simde_mm256_loadu_pd(out_s);
    // Restore the four cosines including platform corrections.
    *cosine = simde_mm256_loadu_pd(out_c);
  }
  return valid_bits;
}

// ---------------------------------------------------------------------------
// nfw_sin4: sin on each of four lanes, with the libm sin of the scalar path.
//
// nfw_um needs sin(c x/2) and sin(c x) per node, and they are about
// half of the kernel's cost. This function is the scalar libm fallback:
// nfw_sines4 calls it on every build without native AVX2 and FMA, and it
// keeps that path bitwise identical to scalar nfw_um. There is no vector
// sine here: a vector math library (SLEEF and the like) would give a
// different last bit from libm. On native AVX2 with FMA, nfw_sines4
// routes through nfw_sincos4 instead, which agrees with libm to a few
// ulp but is not bitwise identical to this path.
//
// So the four angles are written out of the v4d into a plain double[4]
// (storeu), sin is called on each one exactly as the scalar path does,
// and the four sines are read back into a v4d (loadu). Lane l of the
// result is sin of lane l of vangle.
//
// Parameters:
//   vangle - the four angles, in radians
//
// Returns:
//   sin(angle) on each lane
// ---------------------------------------------------------------------------
// scalar: for (j=0; j<4; j++) sine[j] = sin(angle[j]);
// A complete group gives exactly four scalar calls.
static inline __attribute__((always_inline)) v4d nfw_sin4(
    const v4d vangle   // the four angles
  )
{
  double angle[4];
  double sine[4];

  // the four angles to a plain double[4]
  simde_mm256_storeu_pd(angle, vangle);

  // sin of each angle, the same libm call as the scalar path
  for (int lane=0; lane<4; lane++) {
    sine[lane] = sin(angle[lane]);
  }

  // the four sines back into one v4d (loadu reads four doubles from memory)
  return simde_mm256_loadu_pd(sine);
}


// The two NFW sine terms satisfy sin(2x) = 2 sin(x) cos(x).
// Use this identity in the reduced domain on native AVX2 with FMA.
// Elsewhere evaluate the two rounded arguments directly in libm.
// scalar: for (j=0; j<4; j++) {
//   half_result[j] = sin(half_angle[j]); full_result[j] = sin(full[j]);
// }
static inline void nfw_sines4(
    v4d half_angle,    // c*x/2 in radians
    v4d full,          // c*x in radians
    v4d* half_result,  // sin(c*x/2)
    v4d* full_result   // sin(c*x)
  )
{
#if defined(SIMDE_X86_AVX2_NATIVE) && defined(SIMDE_X86_FMA_NATIVE)
  v4d vsin_half, vcos_half;
  // Evaluate both half-angle functions and flag any exceptional lanes.
  const int valid_bits = nfw_sincos4(half_angle, &vsin_half, &vcos_half);
  // One reduced angle supplies both sines on ordinary lanes. For extreme
  // lanes, use the original full-angle sin on the rounded c*x argument.
  // Factor two in the double-angle formula.
  const v4d two = simde_mm256_set1_pd(2.0);
  // Double sin(c*x/2) before multiplying by cos(c*x/2).
  const v4d twice = simde_mm256_mul_pd(two,vsin_half);
  // Recover sin(c*x) in each mass lane.
  v4d vsin_full = simde_mm256_mul_pd(twice,vcos_half);
  if (15 != valid_bits) {
    double full_angle[4], full_sine[4];
    // Save the full-angle sines before replacing exceptional lanes.
    simde_mm256_storeu_pd(full_sine, vsin_full);
    // Consult the original rounded full angle for each replacement.
    simde_mm256_storeu_pd(full_angle, full);
    for (int lane=0; lane<4; lane++) {
      if (!(valid_bits & (1 << lane))) {
        full_sine[lane] = sin(full_angle[lane]);
      }
    }
    // Collect the corrected sines in mass order.
    vsin_full = simde_mm256_loadu_pd(full_sine);
  }
  *half_result = vsin_half;
  *full_result = vsin_full;
#else
  // sin(c x/2)
  const v4d vsin_half = nfw_sin4(half_angle);

  // c x, the full angle
  const v4d vcx = full;

  // sin(c x)
  const v4d vsin_full = nfw_sin4(vcx);
  *half_result = vsin_half;
  *full_result = vsin_full;
#endif
}


// ---------------------------------------------------------------------------
// nfw_series_step4: one step of the nested asymptotic series of nfw_um,
//
//   poly -> 1 - k v poly,
//
// on four lanes, fused as the scalar 1.0 - k*v*(...) (cosmo_fnmadd4).
//
// Above the table's top (t > NFW_TASY) nfw_um evaluates f and g by their
// asymptotic series in v = 1/t^2 (A&S 5.2.34-35),
//
//   f(t) ~ (1 - 2!/t^2 + 4!/t^4 - 6!/t^6 + 8!/t^8)/t
//   g(t) ~ (1 - 3!/t^2 + 5!/t^4 - 7!/t^6 + 9!/t^8)/t^2
//
// written in nested (Horner) form, innermost bracket first:
//
//   f(t) = (1 - 2v(1 - 12v(1 - 30v(1 - 56v))))/t
//   g(t) = v(1 - 6v(1 - 20v(1 - 42v(1 - 72v))))
//
// where 2, 12, 30, 56 and 6, 20, 42, 72 are the ratios of consecutive
// coefficients (2!/0!, 4!/2!, ...). Starting from the innermost bracket
// (1 - 56v or 1 - 72v), each call of this function wraps the series in
// one more bracket: poly = 1 - 56v becomes 1 - 30v(1 - 56v), and so on
// outward, k taking the next ratio each time. nfw_um4 chains the f
// steps (30, 12, 2) and nfw_G_asym4 the g steps (42, 20, 6).
//
// Parameters:
//   k     - the coefficient ratio of this bracket
//   vv    - the series variable v = 1/t^2 on four lanes
//   vpoly - the bracket built so far on four lanes
//
// Returns:
//   1 - k v poly on each lane, rounded as cosmo_fnmadd4 rounds it
// ---------------------------------------------------------------------------
// scalar: for (j=0; j<4; j++) next[j] = 1 - coeff_ratio*v[j]*poly[j];
static inline __attribute__((always_inline)) v4d nfw_series_step4(
    const double coeff_ratio,   // coefficient ratio of this bracket
    const v4d vv,     // series variable v = 1/t^2 on four lanes
    const v4d vpoly   // the nested bracket built so far
  )
{
  // the coefficient ratio coeff_ratio in all four lanes
  const v4d vratio = simde_mm256_set1_pd(coeff_ratio);

  // coeff_ratio v on each lane
  const v4d vkv = simde_mm256_mul_pd(vratio, vv);

  // 1 in all four lanes
  const v4d vone = simde_mm256_set1_pd(1.0);

  // 1 - (coeff_ratio v) poly in one rounding; scalar: 1.0 - coeff_ratio*v*(...)
  return cosmo_fnmadd4(vkv, vpoly, vone);
}


// ---------------------------------------------------------------------------
// nfw_G_asym4: the asymptotic series of G(t) = g(t) + ln t on four lanes,
//
//   G(t) = v(1 - 6v(1 - 20v(1 - 42v(1 - 72v)))) + ln t,   v = 1/t^2,
//
// the nested form of g(t) ~ (1 - 3!/t^2 + 5!/t^4 - 7!/t^6 + 9!/t^8)/t^2
// (nfw_series_step4 explains the nesting and the ratios 6, 20, 42, 72).
//
// The f, G table stores G = g + ln t up to t = NFW_TASY; above it the
// series replaces the table, since there the dropped terms (11!/t^10
// and beyond) are below the table's accuracy while the table would need
// ever more nodes for g's slow 1/t^2 fall-off. nfw_um4 calls this for
// G(xu) and G(x) on the lanes past NFW_TASY (the other lanes get a
// finite stand-in that the caller discards).
//
// Bitwise nfw_um: the same brackets in the same order, each 1 - k v (..)
// fused (cosmo_fnmadd4), and the final v poly + ln t fused (cosmo_fmadd4),
// as the compiler fuses the scalar expression.
//
// Parameters:
//   vv   - the series variable v = 1/t^2 on four lanes
//   vlnt - ln t on four lanes
//
// Returns:
//   G(t) on each lane
// ---------------------------------------------------------------------------
// scalar: for (j=0; j<4; j++) {
//   u = v[j]; G[j] = u*(1-6*u*(1-20*u*(1-42*u*(1-72*u)))) + lnt[j];
// }
static inline __attribute__((always_inline)) v4d nfw_G_asym4(
    const v4d vv,    // series variable v = 1/t^2 on four lanes
    const v4d vlnt   // ln t on four lanes
  )
{
  // 1 in all four lanes
  const v4d vone = simde_mm256_set1_pd(1.0);

  // the innermost coefficient ratio 72 in all four lanes
  const v4d vratio72 = simde_mm256_set1_pd(72.0);

  // scalar: v*(1 - 6v(1 - 20v(1 - 42v(1 - 72v)))) + ln t, innermost first

  // 1 - 72v
  v4d vpoly = cosmo_fnmadd4(vratio72, vv, vone);

  // the outer brackets, one per step
  vpoly = nfw_series_step4(42.0, vv, vpoly);  // 1 - 42v(1 - 72v)
  vpoly = nfw_series_step4(20.0, vv, vpoly);  // 1 - 20v(...)
  vpoly = nfw_series_step4(6.0, vv, vpoly);   // 1 - 6v(...)

  // v poly + ln t, fused
  return cosmo_fmadd4(vv, vpoly, vlnt);
}


// ---------------------------------------------------------------------------
// nfw_um4: nfw_um on four mass nodes at once, the NFW transform u m(c)
// of four halos at one k (u_nfw_c header),
//
//   u m(c) = [g(x) - g(xu)] + 2 g(xu) sin^2(c x/2) + [f(xu) - 1/xu] sin(c x)
//   x = k r_s,   xu = (1 + c) x,
//
// with f and g read from the table of prof as f and G = g + ln t:
//
//   fu = f(xu),   Gx = G(x),   Gu = G(xu),   g(xu) = Gu - ln xu,
//   g(x) - g(xu) = Gx - Gu + ln(1 + c).
//
// Lanes: lane l of every argument belongs to one mass node (the callers
// pass nodes q, q+1, q+2, q+3 of a quadrature sum), and lane l of the
// result is u m(c) of that node. The callers divide by m(c) (folded into
// their weights).
//
// Algorithm, in order (the section banners in the body):
//   1. branch masks: per lane, table (t <= NFW_TASY) or asymptotic
//      series (t > NFW_TASY) for t = xu and for t = x, from the sign
//      bit of NFW_TASY - t (movemask), no FP compare;
//
//   2. table reads: the position (i, frac) of ln xu and of ln x on the
//      ln t grid (nfw_pos4), then f(xu), G(xu), G(x) by linear
//      interpolation (nfw_read4), skipped when every lane is past
//      NFW_TASY;
//
//   3. asymptotic series: f(xu), G(xu), G(x) in v = 1/t^2
//      (nfw_series_step4, nfw_G_asym4), skipped when no lane needs it;
//      per lane, blendv keeps the table value or takes the series;
//
//   4. the two sines, from nfw_sin4 or the AVX2 half-angle helper, then the
//      combination above.
//
// With platform sine, the same operations and libm sin on
// every lane retain bitwise scalar nfw_um parity. The AVX2 helper changes
// trigonometry by small roundoff and needs downstream chi2 comparison.
//
// The branch is taken per lane by masks, so a lane past NFW_TASY gets
// the series value and a lane below it the table value, as the scalar
// if/else would give. Every function here is always inlined: on arm64 a
// v4d is a union of two NEON registers and a real call would pass it
// through memory.
//
// nfw_profile_prepare must have run (the build is not thread-safe;
// this read is).
//
// Parameters:
//   prof  - the table descriptor
//   vc    - concentration c = r_Delta/r_s of the four nodes
//   vx    - x = k r_s of the four nodes
//   vlnx  - ln x of the four nodes
//   vln1c - ln(1 + c) of the four nodes
//
// Returns:
//   u m(c) of each node on its lane, dimensionless
// ---------------------------------------------------------------------------
// scalar: for (j=0; j<4; j++) {
//   value[j] = nfw_um(prof,c[j],x[j],lnx[j],ln1c[j]);
// }
// The caller supplies complete mass groups and handles the final 0..3 nodes.
static inline __attribute__((always_inline)) v4d nfw_um4(
    const nfw_profile* prof, // the table descriptor
    const v4d vc,            // concentration r_Delta/r_s on four lanes
    const v4d vx,            // k r_s on four lanes
    const v4d vlnx,          // ln x on four lanes
    const v4d vln1c          // ln(1 + c) on four lanes
  )
{
  const double* RESTRICT tab_f = prof->tab[0];  // f(t) on the ln t grid
  const double* RESTRICT tab_G = prof->tab[1];  // G(t) = g(t) + ln t

  // 1 in all four lanes
  const v4d vone = simde_mm256_set1_pd(1.0);

  // NFW_TASY, the top of the table, in all four lanes
  const v4d vtasy = simde_mm256_set1_pd(NFW_TASY);

  // scalar: lnxu = lnx + ln1c;  xu = (1.0 + c)*x

  // ln xu = ln x + ln(1 + c)
  const v4d vlnxu = simde_mm256_add_pd(vlnx, vln1c);

  // 1 + c
  const v4d vone_plus_c = simde_mm256_add_pd(vone, vc);

  // xu = (1 + c) x
  const v4d vxu = simde_mm256_mul_pd(vone_plus_c, vx);

  // --- 1. BRANCH MASKS ---
  // scalar: if (xu <= NFW_TASY) read the table, else the series; the
  // same for x. NFW_TASY - t has its sign bit set exactly where
  // t > NFW_TASY (the asymptotic series) and clear where the table is
  // read (+0 at t = NFW_TASY).
  //
  // The masks must see the rounded xu of the scalar compare:
  // xu = (1 + c) x stays unfused because it has other uses (1/xu, the
  // blend), which GCC's -ffp-contract=fast needs to leave the product
  // alone

  // NFW_TASY - xu: negative (sign bit set) on the series lanes
  const v4d vasym_u = simde_mm256_sub_pd(vtasy, vxu);

  // NFW_TASY - x
  const v4d vasym_x = simde_mm256_sub_pd(vtasy, vx);

  // movemask collects the sign bit of each lane into bit l of an int:
  // 0 = every lane reads the table, 0xF = every lane takes the series
  const int asym_u = simde_mm256_movemask_pd(vasym_u);  // for t = xu
  const int asym_x = simde_mm256_movemask_pd(vasym_x);  // for t = x

  // --- 2. TABLE READS: f(xu), G(xu), G(x) ---
  // lanes past NFW_TASY read the clamped last interval; the blend below
  // replaces them

  // (0, 0, 0, 0) until a branch fills them
  v4d vfu = simde_mm256_setzero_pd();  // f(xu)
  v4d vGu = simde_mm256_setzero_pd();  // G(xu)
  v4d vGx = simde_mm256_setzero_pd();  // G(x)

  if (0xF != asym_u) {
    int index_u[4];

    // scalar: iu = nfw_pos(prof, lnxu, &frac_u), f and G share the grid
    const v4d vfrac_u = nfw_pos4(prof, vlnxu, index_u);

    // scalar: Gu = frac_u*(tab_G[iu + 1] - tab_G[iu]) + tab_G[iu]
    vGu = nfw_read4(tab_G, index_u, vfrac_u);

    // scalar: fu = frac_u*(tab_f[iu + 1] - tab_f[iu]) + tab_f[iu]
    vfu = nfw_read4(tab_f, index_u, vfrac_u);
  }
  if (0xF != asym_x) {
    int index_x[4];

    // scalar: ix = nfw_pos(prof, lnx, &frac_x)
    const v4d vfrac_x = nfw_pos4(prof, vlnx, index_x);

    // scalar: Gx = frac_x*(tab_G[ix + 1] - tab_G[ix]) + tab_G[ix]
    vGx = nfw_read4(tab_G, index_x, vfrac_x);
  }

  // --- 3. ASYMPTOTIC SERIES (A&S 5.2.34-35, nfw_um) ---
  // lanes that read the table evaluate the series at t = NFW_TASY, a
  // finite stand-in (no 1/t^2 overflow at tiny t) that the blend discards
  if (0 != asym_u) {
    // t = xu on the series lanes, NFW_TASY on the table lanes (blendv
    // takes lane l from its second argument where bit l of the mask is
    // set, from its first argument otherwise)
    const v4d vt = simde_mm256_blendv_pd(vtasy, vxu, vasym_u);

    // t^2
    const v4d vt2 = simde_mm256_mul_pd(vt, vt);

    // scalar: v = 1.0/(xu*xu), the series variable
    const v4d vv = simde_mm256_div_pd(vone, vt2);

    // scalar: fu = (1 - 2v(1 - 12v(1 - 30v(1 - 56v))))/xu, innermost first

    // the innermost coefficient ratio 56 in all four lanes
    const v4d vratio56 = simde_mm256_set1_pd(56.0);

    // 1 - 56v
    v4d vpoly = cosmo_fnmadd4(vratio56, vv, vone);

    // the outer brackets, one per step
    vpoly = nfw_series_step4(30.0, vv, vpoly);  // 1 - 30v(1 - 56v)
    vpoly = nfw_series_step4(12.0, vv, vpoly);  // 1 - 12v(...)
    vpoly = nfw_series_step4(2.0, vv, vpoly);   // 1 - 2v(...)

    // poly/t
    const v4d vfu_asym = simde_mm256_div_pd(vpoly, vt);

    // f(xu): the series on the series lanes, the table value elsewhere
    vfu = simde_mm256_blendv_pd(vfu, vfu_asym, vasym_u);

    // scalar: Gu = v*(1 - 6v(1 - 20v(1 - 42v(1 - 72v)))) + lnxu
    const v4d vGu_asym = nfw_G_asym4(vv, vlnxu);

    // G(xu): the series on the series lanes, the table value elsewhere
    vGu = simde_mm256_blendv_pd(vGu, vGu_asym, vasym_u);
  }
  if (0 != asym_x) {
    // t = x on the series lanes, NFW_TASY on the table lanes
    const v4d vt = simde_mm256_blendv_pd(vtasy, vx, vasym_x);

    // t^2
    const v4d vt2 = simde_mm256_mul_pd(vt, vt);

    // scalar: w = 1.0/(x*x), the series variable
    const v4d vw = simde_mm256_div_pd(vone, vt2);

    // scalar: Gx = w*(1 - 6w(1 - 20w(1 - 42w(1 - 72w)))) + lnx
    const v4d vGx_asym = nfw_G_asym4(vw, vlnx);

    // G(x): the series on the series lanes, the table value elsewhere
    vGx = simde_mm256_blendv_pd(vGx, vGx_asym, vasym_x);
  }

  // --- 4. u m(c) ---
  // u m(c) = [Gx - Gu + ln(1+c)] + 2 g(xu) sin^2(c x/2)
  //          + [f(xu) - 1/xu] sin(c x),
  // g(xu) = Gu - ln xu; the scalar sum fuses both products:
  //   gu = Gu - lnxu;  sin_half = sin(0.5*c*x);
  //   (Gx - Gu + ln1c) + 2.0*gu*sin_half*sin_half + (fu - 1.0/xu)*sin(c*x)

  // 2 in all four lanes
  const v4d vtwo = simde_mm256_set1_pd(2.0);

  // gu = Gu - ln xu, that is g(xu)
  const v4d vgu = simde_mm256_sub_pd(vGu, vlnxu);

  // 2 gu
  const v4d vtwo_gu = simde_mm256_mul_pd(vtwo, vgu);

  // 0.5 in all four lanes
  const v4d vhalf = simde_mm256_set1_pd(0.5);

  // 0.5 c
  const v4d vhalf_c = simde_mm256_mul_pd(vhalf, vc);

  // 0.5 c x, the half angle
  const v4d vhalf_cx = simde_mm256_mul_pd(vhalf_c, vx);

  v4d vsin_half, vsin_full;
  // Each mass has its own full angle c*x.
  const v4d vfull_cx = simde_mm256_mul_pd(vc,vx);
  // Return both sine factors needed in the truncated halo transform.
  nfw_sines4(vhalf_cx, vfull_cx, &vsin_half, &vsin_full);

  // Gx - Gu
  const v4d vGx_minus_Gu = simde_mm256_sub_pd(vGx, vGu);

  // Gx - Gu + ln(1 + c), that is g(x) - g(xu)
  const v4d vg_diff = simde_mm256_add_pd(vGx_minus_Gu, vln1c);

  // 1/xu
  const v4d vinv_xu = simde_mm256_div_pd(vone, vxu);

  // fu - 1/xu
  const v4d vf_term = simde_mm256_sub_pd(vfu, vinv_xu);

  // 2 gu sin(c x/2)
  const v4d vtwo_gu_sin = simde_mm256_mul_pd(vtwo_gu, vsin_half);

  // (2 gu sin_half) sin_half + g_diff, fused as the scalar sum
  const v4d vsum = cosmo_fmadd4(vtwo_gu_sin, vsin_half, vg_diff);

  // (fu - 1/xu) sin(c x) + the rest, fused: u m(c) on the four lanes
  return cosmo_fmadd4(vf_term, vsin_full, vsum);
}


#endif // C-only SIMD helpers

// ---------------------------------------------------------------------------
// nfw_fg_read: f(t) and g(t), the auxiliary functions of the sine and
// cosine integrals (the table banner above), read from the table of
// prof by cubic Hermite interpolation in ln t. The IA kernel only;
// nfw_um keeps its linear read.
//
// What cubic Hermite interpolation is: between two neighbouring nodes
// it uses the cubic that matches the tabulated value and the tabulated
// slope at both nodes. With s in [0, 1] the fraction of the interval,
//
//   y(s) = h00(s) y_i + h10(s) h y'_i + h01(s) y_(i+1) + h11(s) h y'_(i+1)
//   h00 = 2s^3 - 3s^2 + 1,   h10 = s^3 - 2s^2 + s,
//   h01 = -2s^3 + 3s^2,      h11 = s^3 - s^2
//
// (h the node spacing, ' = d/dln t). Its error falls as h^4 (about
// h^4 y''''/384), where the linear read's falls as h^2 (h^2 y''/8), on
// the same table: at the table's spacing it is several orders of
// magnitude more accurate.
//
// Why the slopes are exact and free: f and g obey f' = -g and
// g' = f - 1/t (A&S 5.2.6-7), so in the table variables
//
//   df/dln t = -t g(t),   dG/dln t = t f(t)     (G = g + ln t)
//
// follow from the stored values themselves: fg_slope (built from the
// table by nfw_profile_slopes) holds h df/dln t and h dG/dln t at
// every node, no derivative is approximated.
//
// Why the IA kernel needs it: the closed form of the kernel (the header
// of the satellite kernel K_l(t) in halo_model/halo_ia.c, above
// IA_SWITCH_U_MIN) subtracts terms that can be about a million times
// larger than their sum (near the series switch, large c, l = 6).
//
// The linear read's relative error of f, g is amplified by that factor
// into percent-level errors of gamma_hat; the Hermite read keeps the
// kernel near its floating-point limit. nfw_um has no such cancellation
// and keeps the cheaper linear read.
//
// Above NFW_TASY: the asymptotic series (A&S 5.2.34-35), nested,
//
//   f(t) ~ (1 - 2!/t^2 + 4!/t^4 - ... - 14!/t^14)/t
//   g(t) ~ (1 - 3!/t^2 + 5!/t^4 - ... - 15!/t^14)/t^2
//
// three terms longer than nfw_um's, which this accuracy needs (2, 12,
// ..., 182 and 6, 20, ..., 210 are the ratios of consecutive
// coefficients). Below NFW_TMIN the read returns the first node
// (nfw_pos).
//
// Cache invalidation:
//   prof->tab: the caller's rebuild condition (the file banner);
//   prof->fg_slope: freed with the table by nfw_profile_prepare,
//   rebuilt by nfw_profile_slopes. Both builds must have run.
//
// Parameters:
//   prof   - the table descriptor, slope rows built
//   t, lnt - the argument and its log (the caller has ln t)
//   f, g   - output: f(t), g(t)
// ---------------------------------------------------------------------------
static inline void nfw_fg_read(
    const nfw_profile* prof, // the table descriptor, slope rows built
    const double t,          // argument t > 0
    const double lnt,        // ln t
    double* f,               // output: f(t)
    double* g                // output: g(t)
  )
{
  if (t <= NFW_TASY) {
    const double* RESTRICT tab_f   = prof->tab[0];       // f(t_i)
    const double* RESTRICT tab_G   = prof->tab[1];       // G(t_i)
    const double* RESTRICT slope_f = prof->fg_slope[0];  // h df/dln t
    const double* RESTRICT slope_G = prof->fg_slope[1];  // h dG/dln t

    // node i, fraction s of [i, i + 1]
    double s;
    const int i = nfw_pos(prof, lnt, &s);

    // the four Hermite basis polynomials at s
    const double s2  = s*s;
    const double s3  = s2*s;
    const double h00 = 2.0*s3 - 3.0*s2 + 1.0;
    const double h10 = s3 - 2.0*s2 + s;
    const double h01 = -2.0*s3 + 3.0*s2;
    const double h11 = s3 - s2;

    *f = h00*tab_f[i] + h10*slope_f[i] + h01*tab_f[i + 1] + h11*slope_f[i + 1];

    const double G = h00*tab_G[i] + h10*slope_G[i]
                     + h01*tab_G[i + 1] + h11*slope_G[i + 1];
    *g = G - lnt;  // g = G - ln t
  }
  else {
    const double inv_t2 = 1.0/(t*t);  // series variable inv_t2 = 1/t^2

    *f =
        (1.0 - 2.0*inv_t2*(1.0 - 12.0*inv_t2
            *(1.0 - 30.0*inv_t2*(1.0 - 56.0*inv_t2
         *(1.0 - 90.0*inv_t2*(1.0 - 132.0*inv_t2*(1.0 - 182.0*inv_t2)))))))/t;

    *g =
        inv_t2*(1.0 - 6.0*inv_t2*(1.0 - 20.0*inv_t2
            *(1.0 - 42.0*inv_t2*(1.0 - 72.0*inv_t2
         *(1.0 - 110.0*inv_t2*(1.0 - 156.0*inv_t2*(1.0 - 210.0*inv_t2)))))));
  }
}

#ifdef __cplusplus
}
#endif
#endif // HEADER GUARD
