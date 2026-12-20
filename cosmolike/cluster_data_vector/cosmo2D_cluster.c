// ============================================================================
// cosmo2D_cluster.c: ANGULAR STATISTICS AND NUMBER COUNTS OF GALAXY CLUSTERS
// ============================================================================
//
// The cluster part of the DES 4x2pt + N analysis, written on the cosmo2D.c
// design. Model: DES Y6 methods paper, arXiv 2503.13631 (the equation
// numbers below are that paper's); the Y1 switches of structs_cluster.h
// recover arXiv 2008.10757. cosmo2D_cluster.h is the contract.
//
// What this file computes:
//
//   C_cs, C_cc, C_cg   Limber angular spectra (eq 10) of cluster lensing,
//                      cluster clustering and cluster-galaxy clustering
//   w_gammat_cluster_tomo, w_cc_tomo, w_cg_tomo
//                      full-sky, angular-bin-averaged real-space statistics
//                      (eqs 11 and 12); w_cc and w_cg optionally non-Limber
//                      with redshift-space distortions below LMAX_NOLIMBER
//   N_cluster_tomo     expected number counts (eq 16)
//
// ARCHITECTURE MAP (the same chain as cosmo2D.c):
//
//   w_*_tomo                      one cached real-space block per statistic
//     -> l = 1 .. LMIN_tab - 1:   C_xx_tomo_limber_batch_rows, the exact
//                                 Limber quadrature at every integer l
//     -> l = LMIN_tab .. LMAX-1:  C_xx_tomo_limber_table (exact quadrature
//                                 on a log-l grid, cubic spline onto a
//                                 denser log-l grid) read by
//                                 limber_fill_interp (cosmo2D.c, AVX2
//                                 gathers)
//     -> limber = 0 (w_cc, w_cg): C_cluster_nonlimber_core replaces the
//        multipoles below each row's freeze point (FFTLog of the radial
//        rows through cfftlog_ells_p1/p2 of cosmo2D_nonlimber.c, FKEM split)
//     -> Legendre sum against the bin-averaged kernels
//
//   C_xx_tomo_limber_batch_rows
//     -> create_cosmo_nodes_cluster  Gauss-Legendre nodes per cluster bin
//                                    in two panels: the bin's support and
//                                    its foreground (magnification)
//     -> C_xx_tomo_limber_work       weights per node, spectra per (node,
//                                    l), one vectorized sum per (row, l)
//
// Units (the library's): chi and f_K in c/H0, k in (c/H0)^-1, P(k) in
// (c/H0)^3, cluster number densities in (c/H0)^-3, survey area in deg^2.
//
// Determinism: every lazily built table is refilled outside parallel
// regions, every output number is one serial sum inside one thread, and no
// reduction crosses threads, so no result depends on OMP_NUM_THREADS.
//
// Entry checks: the two-point entry points (C_xx_tomo_limber,
// C_xx_tomo_limber_nointerp_ells, the table getters C_xx_tomo_limber_table,
// w_gammat_cluster_tomo, w_cc_tomo, w_cg_tomo and cc_row) first call
// cluster_pair_maps_update (redshift_spline_cluster.c). It rebuilds the
// pair maps when a bin count or cluster.random_pairs changed and writes
// cluster.cs_npowerspectra, cg_npowerspectra and cc_npowerspectra, which
// the validation blocks after it read. Once the interface has warmed the
// maps serially, the call only compares keys.
//
// SIMD applies one arithmetic step to several values. SIMDe's v4d holds
// four doubles in lanes 0..3 (AVX2 on x86-64, two NEON halves on arm64).
// The loops whose loads are not contiguous use SIMDe: the spline onto
// the dense l grid (limber_table_cluster_upsample), the P1h read at the
// Limber nodes (pcm_1h_richness_fill of halo_cluster.c) and the table
// read at every integer l (limber_fill_interp of cosmo2D.c). The first
// two perform the scalar operations in the scalar order on every
// element, so they match the scalar reference bitwise. The Limber and
// cluster radial sums accumulate consecutive nodes in four SIMDe lanes
// on both x86-64 and arm64.
// They use the original quadrature, with a different addition order.
// Other targets keep the OpenMP reductions.
// ============================================================================

// <complex.h> before every header that includes <fftw3.h> (basics.h,
// cosmo2D.h): fftw_complex is then the native complex type, as in
// cosmo2D_nonlimber.c, whose FFTLog functions the non-Limber spectra call
#include <complex.h>
#include <limits.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <gsl/gsl_integration.h>

#include "cosmolike/basics.h"
#include "cosmolike/bias.h"
#include "cosmolike/cosmo3D.h"
#include "cosmolike/cosmo2D.h"
#include "cosmolike/nonlimber/cosmo2D_nonlimber.h"
#include "cosmolike/IA.h"
#include "cosmolike/halo_model/halo_profile.h"
#include "cosmolike/radial_weights.h"
#include "cosmolike/redshift_spline.h"
#include "cosmolike/structs.h"

#include "structs_cluster.h"
#include "redshift_spline_cluster.h"
#include "radial_weights_cluster.h"
#include "halo_cluster.h"
#include "cosmo2D_cluster.h"

#include "log.c/src/log.h"



// ============================================================================
// [SECTION] CONSTANTS AND SMALL HELPERS
// ============================================================================

// Lowest redshift of the foreground (magnification) panel. It is the floor
// the core puts under every line-of-sight integral that reaches the
// observer (amax_source and amax_lens in redshift_spline.c): it keeps
// a < 1, where the lensing kernels are defined.
static const double CLUSTER_FOREGROUND_ZMIN = 0.001;

// Capacity of every cache-key array of this file (each statistic uses
// at most 25 keys for real-space cg including the projection controls).
#define CLUSTER_NKEYS_MAX 26


// ---------------------------------------------------------------------------
// The bits of a double as a uint64 cache key. Two keys are equal exactly
// when the two doubles are identical, so a switch stored as a double (the
// magnification coefficient C_c, the survey area) refills a table the
// moment it changes, even if no setter drew a new random key.
// ---------------------------------------------------------------------------
static uint64_t double_bits_key(const double x)
{
  uint64_t bits;
  memcpy(&bits, &x, sizeof(bits));
  return bits;
}


// ---------------------------------------------------------------------------
// 1 when any key differs from the key the table was built with (fdiff2,
// the core's comparison of uint64 cache keys), 0 otherwise.
// ---------------------------------------------------------------------------
static int keys_changed(
    const uint64_t* cache,  // stored table keys
    const uint64_t* keys,   // current table keys
    const int nkeys         // number of keys to compare
  )
{
  int changed = 0;
  for (int k = 0; k < nkeys; k++) {
    if (fdiff2(cache[k], keys[k])) {
      changed = 1;
    }
  }
  return changed;
}


// ---------------------------------------------------------------------------
// Record the keys a table was just built with.
// ---------------------------------------------------------------------------
static void keys_stamp(
    uint64_t* cache,       // stored table keys
    const uint64_t* keys,  // current table keys
    const int nkeys        // number of keys to store
  )
{
  for (int k = 0; k < nkeys; k++) {
    cache[k] = keys[k];
  }
}


// ---------------------------------------------------------------------------
// Curved-sky (extended Limber) multipole prefactors (1812.05995 eqs
// 74-79), the formulas of cosmo2D.c. The Limber kernel is evaluated at
// k = (l + 1/2)/f_K, and each projected field carries the exact factor of
// its spin:
//
//   magnification  l (l+1)/(l+1/2)^2: the angular Laplacian eigenvalue
//                  l(l+1) over its flat-sky value (l+1/2)^2
//   shear          sqrt((l-1) l (l+1) (l+2))/(l+1/2)^2: two covariant
//                  derivatives of the lensing potential (spin 2); exactly
//                  0 at l = 1, where a spin-2 field has no multipole
//
// Both tend to 1 for l >> 1 (the flat-sky limit).
// ---------------------------------------------------------------------------
static double ell_prefactor_magnification(const double l)
{
  if (!(l >= 0.0) || !isfinite(l)) {
    log_fatal("invalid cluster multipole l = %e", l);
    exit(1);
  }
  const double ell = l + 0.5;
  return l*(l + 1.0)/(ell*ell);
}


static double ell_prefactor_shear(const double l)
{
  const double ell = l + 0.5;
  const double spin2_product = (l - 1.0)*l*(l + 1.0)*(l + 2.0);
  // the guard keeps sqrt away from a negative rounding of 0 at l = 1
  if (spin2_product > 0.0) {
    return sqrt(spin2_product)/(ell*ell);
  }
  return 0.0;
}


// The cluster statistics of this file. Each one owns a quadrature rule
// (limber_gl_table_cluster) and a per-probe accuracy factor; the
// non-Limber code reuses CLUSTER_CC and CLUSTER_CG as its stat argument.
enum {
  CLUSTER_CC = 0,  // cluster x cluster clustering, w_cc
  CLUSTER_CG,      // cluster x lens galaxies, w_cg
  CLUSTER_CS,      // cluster x shear (cluster lensing)
  CLUSTER_COUNTS,  // cluster number counts
  CLUSTER_NSTATS   // number of statistics (array size)
};

// ---------------------------------------------------------------------------
// Gauss-Legendre rule (nodes and weights per panel) of one cluster
// statistic, cached separately for each statistic.
//
// The base order comes from the integration_accuracy ladder: 128, 256
// and 512 nodes at levels 0, 1 and 2; 1024 at levels 3 and 4; then 2048,
// 4096 and 8192 at levels 5, 6 and 7 or more. The statistic's factor
// (integration_accuracy_cc, _cg, _cs or _n, set by init_accuracy_boost)
// multiplies that order, as ceil(order * factor) and never below one
// node, so a convergence study can refine one statistic at a time.
//
// The angular statistics integrate along the line of sight in up to two
// panels per cluster bin: the support of the selection kernel <phi_i|z>,
// whose erf edges (width sigma_z ~ 0.006 (1+z)) the rule must resolve,
// and the foreground panel of magnification. The counts integrate once
// in redshift per bin, in one panel, with a base order of at least 1024
// nodes: the tabulated selection changes slope at each of its redshift
// samples. max_panels lets the allocator check that panels times nodes
// still fits in an int.
//
// Parameters:
//   stat - CLUSTER_CC, CLUSTER_CG, CLUSTER_CS or CLUSTER_COUNTS
//
// Returns: the cached rule; the caller must not free it.
//
// Refresh the rule when the table stamp, integration level or local
// factor changes. Call serially before any parallel sum reads the nodes.
// ---------------------------------------------------------------------------
static const gsl_integration_glfixed_table* limber_gl_table_cluster(
    const int stat)
{
  static gsl_integration_glfixed_table* w[CLUSTER_NSTATS];
  static uint64_t cache_ntable[CLUSTER_NSTATS];
  static int cache_hdi[CLUSTER_NSTATS];
  static uint64_t cache_factor[CLUSTER_NSTATS];

  if (stat < 0 || stat >= CLUSTER_NSTATS) {
    log_fatal("invalid cluster statistic %d", stat);
    exit(1);
  }
  const int hdi = abs(Ntable.high_def_integration);
  int max_panels = 2;
  double factor;
  const char* accuracy_name;
  if (CLUSTER_CC == stat) {
    factor = cluster.integration_accuracy_cc;
    accuracy_name = "integration_accuracy_cc";
  }
  else if (CLUSTER_CG == stat) {
    factor = cluster.integration_accuracy_cg;
    accuracy_name = "integration_accuracy_cg";
  }
  else if (CLUSTER_CS == stat) {
    factor = cluster.integration_accuracy_cs;
    accuracy_name = "integration_accuracy_cs";
  }
  else {
    max_panels = 1;
    factor = cluster.integration_accuracy_n;
    accuracy_name = "integration_accuracy_n";
  }

  if (NULL == w[stat] || fdiff2(cache_ntable[stat], Ntable.random) ||
      cache_hdi[stat] != hdi ||
      cache_factor[stat] != double_bits_key(factor)) {

    // the base ladder of the angular statistics (header above)
    int nodes_per_panel;
    if (0 == hdi) {
      nodes_per_panel = 128;
    }
    else if (1 == hdi) {
      nodes_per_panel = 256;
    }
    else if (2 == hdi) {
      nodes_per_panel = 512;
    }
    else if (hdi <= 4) {
      nodes_per_panel = 1024;
    }
    else if (5 == hdi) {
      nodes_per_panel = 2048;
    }
    else if (6 == hdi) {
      nodes_per_panel = 4096;
    }
    else {
      nodes_per_panel = 8192;
    }

    if (CLUSTER_COUNTS == stat) {
      // CLUSTER_COUNTS: one panel and a 1024-node minimum, the node count
      // at which the counts integral is converged.
      if (nodes_per_panel < 1024) {
        nodes_per_panel = 1024;
      }
    }

    if (NULL != w[stat]) {
      gsl_integration_glfixed_table_free(w[stat]);
    }
    w[stat] = malloc_gslint_glfixed_scaled(
        nodes_per_panel, factor, max_panels, accuracy_name);
    cache_ntable[stat] = Ntable.random;
    cache_hdi[stat] = hdi;
    cache_factor[stat] = double_bits_key(factor);
  }
  return w[stat];
}


// ============================================================================
// [SECTION] SIMDe VECTORS AND FUSED MULTIPLY-ADDS
// ============================================================================
//
// basics.h supplies v4d/v2d and the portable four-lane FMA helpers.

// ---------------------------------------------------------------------------
// scalar: for lane m=0..3, left[m]=row[index[m]] and
// right[m]=row[index[m]+1].
// limber_load_pairs4: the two neighbours row[j], row[j+1] of four lanes,
// each lane with its own index j, regrouped into a v4d of left values
// and a v4d of right values.
//
// An interpolation between two table nodes needs both, and they sit side
// by side in memory: one 16-byte load per lane fetches the pair. The four
// pairs are then regrouped (unpacklo takes the first double of each pair,
// unpackhi the second). The memory access of halo.c's nfw_read4.
// ---------------------------------------------------------------------------
static inline __attribute__((always_inline)) void limber_load_pairs4(
    const double* restrict row,  // table row
    const int* index,            // [4] left index j of each lane
    v4d* vleft,                  // output: row[j] on each lane
    v4d* vright                  // output: row[j+1] on each lane
  )
{
  // the pair (row[j], row[j+1]) of each lane, one two-double load each
  // (loadu reads two consecutive doubles from memory into a v2d)
  const v2d vpair0 = simde_mm_loadu_pd(row + index[0]);  // lane 0's pair
  const v2d vpair1 = simde_mm_loadu_pd(row + index[1]);  // lane 1's pair
  const v2d vpair2 = simde_mm_loadu_pd(row + index[2]);  // lane 2's pair
  const v2d vpair3 = simde_mm_loadu_pd(row + index[3]);  // lane 3's pair

  // the left values row[j] of lanes 0,1
  const v2d vleft_low = simde_mm_unpacklo_pd(vpair0, vpair1);

  // the left values of lanes 2,3
  const v2d vleft_high = simde_mm_unpacklo_pd(vpair2, vpair3);

  // the right values row[j+1] of lanes 0,1
  const v2d vright_low = simde_mm_unpackhi_pd(vpair0, vpair1);

  // the right values of lanes 2,3
  const v2d vright_high = simde_mm_unpackhi_pd(vpair2, vpair3);

  // row[j] on all four lanes; set_m128d(high, low) puts vleft_low in
  // lanes 0,1 and vleft_high in lanes 2,3
  *vleft = simde_mm256_set_m128d(vleft_high, vleft_low);

  // row[j+1] on all four lanes
  *vright = simde_mm256_set_m128d(vright_high, vright_low);
}



// ============================================================================
// [SECTION] QUADRATURE NODES (PRIVATE COPY OF cosmo2D.c's cosmo_nodes)
// ============================================================================
//
// The Limber integrals run over Gauss-Legendre nodes in the scale factor.
// Everything that depends on the node alone (a, weight, f_K, D, H/H0,
// dchi/da) is computed once per node and reused for every (row, l). This
// extends cosmo2D.c's exported cosmo_nodes with two panels per cluster
// bin, so the cluster node builder stays private to this file.
//
// Two panels per cluster bin ni, concatenated into one node list:
//
//   support    [amin_cluster(ni), amax_cluster(ni)]: where <phi_ni|z> is
//              nonzero; the density terms (b W_c, W_c) live here
//   foreground [amax_cluster(ni), a(z = CLUSTER_FOREGROUND_ZMIN)]: the
//              cluster magnification kernel W_mag,c extends over the whole
//              foreground, down to the observer, not only over the bin
//
// Nodes 0 .. nsupport-1 are the support panel, the rest the foreground.
// Each panel is a full Gauss-Legendre rule on its own interval, so the
// support panel (and every density term) is the same whether or not the
// foreground is present: switching magnification off drops the foreground
// panel without moving a single support node, so C_c -> 0 is a smooth
// limit (the lens-bin range of the core, amax_lens in redshift_spline.c,
// instead jumps when b_mag crosses 0). Without magnification the
// foreground carries no signal: the density kernels vanish there and every
// integrand has a cluster leg.

typedef struct {
  int npts;       // number of nodes (support + foreground)
  int nsupport;   // nodes 0 .. nsupport-1 lie on the cluster-bin support
  double** data;  // data[CN_*][p]: node quantities (malloc2d)
} cosmo_nodes_cluster;

enum {
  CN_CLUSTER_A = 0,     // scale factor a
  CN_CLUSTER_WT,        // Gauss-Legendre weight of the node's panel
  CN_CLUSTER_FK,        // comoving distance chi(a) (= f_K, flat cosmology)
  CN_CLUSTER_GROWFAC,   // linear growth factor D(a)
  CN_CLUSTER_HOVERH0,   // H(a)/H0
  CN_CLUSTER_DCHIDA,    // dchi/da (the Limber measure dchi/da / f_K^2)
  CN_CLUSTER_NPARAMS    // number of columns
};


// scalar: lane j receives row[node+j] for j=0..3; callers process
// complete four-node groups and finish any remainder in a scalar tail.
// Read four successive radial nodes without requiring a 32-byte aligned
// address. node starts a complete four-node group checked by the caller.
static inline v4d cluster_row4(
    const double* row, // contiguous radial values
    const int node     // first of four valid node indices
  )
{
  // Lane j receives row[node+j], j = 0, 1, 2, 3.
  return simde_mm256_loadu_pd(row + node);
}


// scalar: leg[p+j] = density[p+j] + ep*magnification[p+j].
// Lane j owns radial node p+j in a complete four-node group; the caller
// uses the same expression in its tail when fewer than four remain.
static inline v4d cluster_limber_leg4(
    const double* density,        // biased radial density
    const double* magnification,  // magnification window
    const v4d ep,                 // angular prefactor, repeated
    const int p                   // first of four consecutive nodes
  )
{
  // Read magnification at radial nodes p..p+3.
  const v4d vmagnification = cluster_row4(magnification, p);
  // Multiply each node's magnification by the common angular factor.
  const v4d mag = simde_mm256_mul_pd(ep, vmagnification);
  // Read density at those same radial nodes.
  const v4d vdensity = cluster_row4(density, p);
  // Form the density-plus-magnification leg independently per node.
  const v4d leg = simde_mm256_add_pd(vdensity, mag);
  return leg;
}


// scalar: F[q+j] = d[q+j] + v[q+j] + (m*g[q+j])*iy2[q+j].
// Lane j owns reciprocal-grid sample q+j; the caller handles any final
// group shorter than four in scalar order. iy2 is 1/y_q^2 from FFTLog.
static inline v4d cluster_radial_leg4(
    const double* d, // density transfer
    const double* v, // velocity transfer
    const double* g, // magnification transfer
    const v4d m,     // angular magnification prefactor
    const v4d iy2,   // 1/y_q^2 at the four samples
    const int q      // first of four consecutive samples
  )
{
  // Read the density transfer at the four reciprocal-grid samples.
  const v4d vd = cluster_row4(d, q);
  // Read the velocity transfer at the same samples.
  const v4d vv = cluster_row4(v, q);
  // Combine density and velocity at each sample.
  const v4d local = simde_mm256_add_pd(vd, vv);
  // Read the magnification transfer at those samples.
  const v4d vg = cluster_row4(g, q);
  // Multiply its four values by the common angular factor.
  const v4d mag = simde_mm256_mul_pd(m, vg);
  // Apply the inverse square from the reciprocal grid.
  const v4d lensing = simde_mm256_mul_pd(mag, iy2);
  // Add lensing to the local transfer at each sample.
  const v4d total = simde_mm256_add_pd(local, lensing);
  return total;
}


// ---------------------------------------------------------------------------
// Fill the nodes of one Gauss-Legendre panel [amin, amax] into cn, starting
// at node index offset. Single-threaded: it performs the first (lazy)
// initialization of the chi_all, growfac and hoverh0v2 tables.
// ---------------------------------------------------------------------------
static void fill_cosmo_nodes_panel(
    cosmo_nodes_cluster* cn,                         // nodes being filled
    const int offset,                        // index of the panel's first node
    const double amin,                       // panel lower bound in a
    const double amax,                       // panel upper bound in a
    const gsl_integration_glfixed_table* w   // Gauss-Legendre rule
  )
{
  const int nodes = (int) w->n;

  for (int q = 0; q < nodes; q++) {
    const int p = offset + q;

    gsl_integration_glfixed_point(amin,
                                  amax,
                                  q,
                                  &cn->data[CN_CLUSTER_A][p],
                                  &cn->data[CN_CLUSTER_WT][p],
                                  w);

    const double a         = cn->data[CN_CLUSTER_A][p];
    const struct chis cdca = chi_all(a);

    cn->data[CN_CLUSTER_FK][p]      = cdca.chi;
    cn->data[CN_CLUSTER_GROWFAC][p] = growfac(a);
    cn->data[CN_CLUSTER_HOVERH0][p] = hoverh0v2(a, cdca.dchida);
    cn->data[CN_CLUSTER_DCHIDA][p]  = cdca.dchida;
  }
}


// ---------------------------------------------------------------------------
// Nodes of cluster bin ni: the support panel, then (with_foreground = 1)
// the foreground panel. If the support already reaches the foreground floor
// the support is clipped there and the foreground panel is dropped.
//
// Returns: the nodes; the caller releases them (free_cosmo_nodes_cluster_all)
// ---------------------------------------------------------------------------
static cosmo_nodes_cluster create_cosmo_nodes_cluster(
    const int ni,                            // cluster redshift bin
    const int with_foreground,               // 1: add the foreground panel
    const gsl_integration_glfixed_table* w   // Gauss-Legendre rule per panel
  )
{
  const double a_foreground_max = 1.0/(1.0 + CLUSTER_FOREGROUND_ZMIN);

  // support of <phi_ni|z> in scale factor: far edge, near edge
  const double a_far = amin_cluster(ni);
  double a_near      = amax_cluster(ni);

  int use_foreground = with_foreground;
  if (a_near >= a_foreground_max) {
    a_near = a_foreground_max;
    use_foreground = 0;
  }

  if (!(a_far > 0.0) || !(a_far < a_near)) {
    log_fatal("invalid support of cluster bin %d: a = [%e, %e]",
      ni, a_far, a_near);
    exit(1);
  }

  const int nodes_per_panel = (int) w->n;

  cosmo_nodes_cluster cn;
  cn.nsupport = nodes_per_panel;
  cn.npts     = nodes_per_panel;
  if (1 == use_foreground) {
    cn.npts = 2*nodes_per_panel;
  }
  cn.data = (double**) malloc2d(CN_CLUSTER_NPARAMS, cn.npts);

  fill_cosmo_nodes_panel(&cn, 0, a_far, a_near, w);

  if (1 == use_foreground) {
    fill_cosmo_nodes_panel(&cn, cn.nsupport, a_near, a_foreground_max, w);
  }
  return cn;
}


// ---------------------------------------------------------------------------
// Nodes of every cluster bin, cn_all[0 .. zdist_nbin-1]. stat selects the
// statistic's quadrature rule (limber_gl_table_cluster), so each
// statistic follows its own integration_accuracy_* factor.
//
// Returns: the largest node count over the bins (the padded size of every
// per-node array of the work functions)
// ---------------------------------------------------------------------------
static int create_cosmo_nodes_cluster_all(
    cosmo_nodes_cluster* cn_all, // out: quadrature nodes of each cluster
                                 // bin [cluster.zdist_nbin]
    const int with_foreground,   // 1: add the foreground (magnification) panel
    const int stat               // CLUSTER_CC, CLUSTER_CG or CLUSTER_CS
  )
{
  const gsl_integration_glfixed_table* w = limber_gl_table_cluster(stat);

  int npts_max = 0;
  for (int ni = 0; ni < cluster.zdist_nbin; ni++) {
    cn_all[ni] = create_cosmo_nodes_cluster(ni, with_foreground, w);
    if (cn_all[ni].npts > npts_max) {
      npts_max = cn_all[ni].npts;
    }
  }
  return npts_max;
}


static void free_cosmo_nodes_cluster_all(cosmo_nodes_cluster* cn_all)
{
  for (int ni = 0; ni < cluster.zdist_nbin; ni++) {
    free(cn_all[ni].data);
  }
}



// ============================================================================
// [SECTION] CACHE KEYS
// ============================================================================
//
// A table stores the keys it was built with and refills when any differs
// (the core's two-tier pattern: Ntable.random reallocates, the physics keys
// refill). Each statistic keys on exactly what its integrand reads.

// ---------------------------------------------------------------------------
// Keys every cluster statistic shares: cluster model, selection kernels,
// MOR, pair lists, the switches themselves (the include_HOD_GX pattern of
// cosmo2D.c: a switch flipped without a key bump still refills), and the
// halo-model choices like.halo_model[0..3] (mass function, halo bias,
// concentration, profile) that the halo_cluster.c tables read.
//
// Selection bias: the Y1 model sits inside the bias mass integral
// (halo_cluster.c), so its parameters change the spectra; the Y6 model acts
// on the data vector only (the interface), and keying on it would refill
// every cluster table at every MCMC step for nothing.
//
// Returns: the new number of keys (the position count stays fixed)
// ---------------------------------------------------------------------------
static int append_cluster_keys(
    uint64_t* keys,  // key array (CLUSTER_NKEYS_MAX)
    int nkeys        // keys already written
  )
{
  keys[nkeys++] = cluster.random_model;
  keys[nkeys++] = cluster.random_zdist;
  keys[nkeys++] = cluster.random_mor;
  keys[nkeys++] = cluster.random_pairs;
  keys[nkeys++] = (uint64_t) cluster.selection_model;
  if (CLUSTER_SELECTION_Y1 == cluster.selection_model) {
    keys[nkeys++] = cluster.random_selection;
  }
  else {
    keys[nkeys++] = 0;
  }
  keys[nkeys++] = (uint64_t) cluster.kernel_mode;
  keys[nkeys++] = (uint64_t) cluster.hmf_alpha_mode;
  keys[nkeys++] = (uint64_t) cluster.include_ia;
  keys[nkeys++] = double_bits_key(cluster.magnification);
  for (int i = 0; i < 4; i++) {
    keys[nkeys++] = (uint64_t) like.halo_model[i];
  }
  return nkeys;
}


// cluster lensing: cosmology, source n(z) and its photo-z shifts, NLA
// amplitudes, plus the cluster keys
static int cluster_keys_cs(uint64_t* keys)
{
  int nkeys = 0;
  keys[nkeys++] = Ntable.random;
  keys[nkeys++] = (uint64_t) abs(Ntable.high_def_integration);
  keys[nkeys++] = double_bits_key(cluster.integration_accuracy_cs);
  keys[nkeys++] = cosmology.random;
  keys[nkeys++] = nuisance.random_photoz_shear;
  keys[nkeys++] = nuisance.random_ia;
  keys[nkeys++] = redshift.random_shear;
  return append_cluster_keys(keys, nkeys);
}


// cluster clustering: cosmology plus the cluster keys
static int cluster_keys_cc(uint64_t* keys)
{
  int nkeys = 0;
  keys[nkeys++] = Ntable.random;
  keys[nkeys++] = (uint64_t) abs(Ntable.high_def_integration);
  keys[nkeys++] = double_bits_key(cluster.integration_accuracy_cc);
  keys[nkeys++] = cosmology.random;
  return append_cluster_keys(keys, nkeys);
}


// cluster-galaxy clustering: cosmology, lens n(z) and its photo-z
// parameters, galaxy bias and magnification, the source n(z), plus the
// cluster keys. The source n(z) enters because, with magnification bias
// on, amax_lens (redshift_spline.c) widens the lens range to the source
// z_min, and the non-Limber lens rows read that range.
static int cluster_keys_cg(uint64_t* keys)
{
  int nkeys = 0;
  keys[nkeys++] = Ntable.random;
  keys[nkeys++] = (uint64_t) abs(Ntable.high_def_integration);
  keys[nkeys++] = double_bits_key(cluster.integration_accuracy_cg);
  keys[nkeys++] = cosmology.random;
  keys[nkeys++] = nuisance.random_photoz_clustering;
  keys[nkeys++] = nuisance.random_galaxy_bias;
  keys[nkeys++] = redshift.random_clustering;
  keys[nkeys++] = redshift.random_shear;
  return append_cluster_keys(keys, nkeys);
}



// ============================================================================
// [SECTION] CACHED LOG-ELL TABLES (shared by the three statistics)
// ============================================================================
//
// One table per statistic: rows = the statistic's block (e.g. cs: (pair,
// richness)), columns = log-spaced multipoles over [LMIN_tab, LMAX + 1]
// (the range of cosmo2D.c). Two uniform grids in ln l share those ends:
//
//   exact grid  the Limber quadrature runs here:
//                 C_cs        Ntable.N_ell[NODES_COARSE] nodes (pattern P1b, as
//                             cosmo2D.c's C_gs: smooth in ln l with one
//                             broad lensing kernel; the 1-halo/2-halo
//                             transition spans about an e-fold in l)
//                 C_cc, C_cg  Ntable.N_ell[NODES_DENSE] nodes (two narrow
//                             density kernels leave BAO wiggles in l: the
//                             node count of cosmo2D.c's exact C_gg)
//   dense grid  CLUSTER_ELL_REFINEMENT (N_ell - 1) + 1 nodes, filled by the
//               house natural cubic spline in ln l (spline_coeffs_uniform +
//               Horner) through the exact nodes. The N_ell exact nodes of
//               cc and cg sit exactly on dense nodes (the x (N - 1) + 1
//               alignment rule).
//
// The real-space sums read the dense grid at every integer l through
// limber_fill_interp (linear in ln l); the scalar readers through
// interpol1d. Why the refinement: a linear read leaves an error
// (d ln l)^2/8 x (d^2 C/d ln l^2) inside every cell, and the Y transform
// of cluster lensing (eq 15) takes differences of gamma_t across
// neighbouring angular bins, which amplifies any error that is not smooth.
// Refining cuts that error by CLUSTER_ELL_REFINEMENT^2 at one Horner
// evaluation per dense node and refill; the integer-l reads cost the same
// at any table size.

// dense nodes per exact N_ell interval (see above)
static const int CLUSTER_ELL_REFINEMENT = 8;

// A statistic's exact Limber batch: C_l of every row of its block at nell
// multipoles, rows[row][i] (the *_batch_rows functions below).
typedef void (*limber_batch_rows)(const double* ells, const int nell,
  double** rows);

typedef struct
{
  // --- dense grid: what the readers see ---
  double** tab;         // [nrows][nell]: C_l at l_i = exp(lim[0] + i lim[2])
  int nrows;            // rows of the statistic's block
  int nell;             // dense nodes
  double lim[3];        // ln l_min, ln l_max, uniform spacing in ln l

  // --- exact grid: where the Limber quadrature runs ---
  int smooth_in_ln_ell; // the statistic's choice when allocated (1: cs)
  int nexact;           // exact nodes
  double dlnx;          // exact spacing in ln l
  double* lxe;          // the nexact multipoles of the exact grid
  double** tabe;        // [nrows][nexact]: exact C_l
  double** cspl;        // [nrows][nexact]: spline c coefficients
  int* qidx;            // dense node -> exact interval (left node)
  double* qdel;         // dense node -> ln l offset inside that interval

  // --- cache ---
  uint64_t cache_ntable;               // Ntable.random of the allocation
  uint64_t cache[CLUSTER_NKEYS_MAX];   // keys of the values
} limber_table_cluster;

// how the real-space functions reach a statistic's table
typedef const limber_table_cluster* (*limber_table_getter)(void);


// ---------------------------------------------------------------------------
// Release every array of a table (the struct itself is static storage).
// ---------------------------------------------------------------------------
static void limber_table_cluster_free(limber_table_cluster* T)
{
  if (NULL != T->tab) {
    free(T->tab);
    T->tab = NULL;
  }
  if (NULL != T->lxe) {
    free(T->lxe);
    T->lxe = NULL;
  }
  if (NULL != T->tabe) {
    free(T->tabe);
    T->tabe = NULL;
  }
  if (NULL != T->cspl) {
    free(T->cspl);
    T->cspl = NULL;
  }
  if (NULL != T->qidx) {
    free(T->qidx);
    T->qidx = NULL;
  }
  if (NULL != T->qdel) {
    free(T->qdel);
    T->qdel = NULL;
  }
}


// ---------------------------------------------------------------------------
// Fill the dense grid from the exact rows with the house natural cubic
// spline in ln l.
//
// On interval [x_j, x_j + h] the spline is
//
//   S(x_j + dx) = y_j + b dx + c_j dx^2 + d dx^3
//
// with c from spline_coeffs_uniform (S''/2, natural ends c = 0) and
//
//   d = (c_{j+1} - c_j)/(3 h)                        (S'' linear in the cell)
//   b = (y_{j+1} - y_j)/h - h (c_{j+1} + 2 c_j)/3    (S hits y_{j+1})
//
// evaluated in Horner form at each dense node's precomputed (j, dx).
// ---------------------------------------------------------------------------
static void limber_table_cluster_upsample(limber_table_cluster* T)
{
  const double h     = T->dlnx;
  const double inv_h = 1.0/T->dlnx;

  #pragma omp parallel for schedule(static)
  for (int row = 0; row < T->nrows; row++) {
    spline_coeffs_uniform(T->tabe[row], T->nexact, h, T->cspl[row]);
  }

  // Evaluate the cubic polynomial above at four dense nodes i, i+1,
  // i+2, i+3 per step, one per lane of a v4d.
  //
  // Each dense node uses its own source interval j = qidx[i]. The two
  // neighbours y[j], y[j+1] (and likewise c[j], c[j+1]) sit together;
  // limber_load_pairs4 reads four such pairs and groups their left and
  // right values into separate vectors. Each lane then evaluates the
  // same cubic y[j] + t*(b[j] + t*(c[j] + t*d[j])) as the scalar reader.
  //
  // One row per task (the reference collapses rows and nodes): a row is
  // the unit the vector loop walks contiguously. Each dense node is
  // computed on its own, so no value depends on the thread count.
  #pragma omp parallel for schedule(static)
  for (int row = 0; row < T->nrows; row++) {
    // Local restrict pointers: the rows are reached through
    // pointer-to-pointer indirection inside the parallel region, and
    // without them the compiler cannot prove that a store to the dense
    // row leaves the exact rows and the node map unchanged, and reloads
    // them at every step (the cosmo2D.c idiom)
    const double* restrict y    = T->tabe[row];  // exact C_l
    const double* restrict c    = T->cspl[row];  // spline c coefficients
    const int* restrict qidx    = T->qidx;       // dense node -> interval j
    const double* restrict qdel = T->qdel;       // dense node -> offset dx
    double* restrict dense      = T->tab[row];   // output: dense C_l
    const int nell              = T->nell;

    // Broadcast the exact-grid spacing to all four dense nodes.
    const v4d vh     = simde_mm256_set1_pd(h);
    // Its inverse converts the y difference into the spline slope.
    const v4d vinv_h = simde_mm256_set1_pd(inv_h);
    // Multiply each left curvature c_j by two.
    const v4d vtwo   = simde_mm256_set1_pd(2.0);
    // Divide the curvature correction by three in every lane.
    const v4d vthree = simde_mm256_set1_pd(3.0);
    // Three grid steps form the denominator of d_j.
    const v4d v3h    = simde_mm256_set1_pd(3.0*h);

    // scalar: for dense node i, j=qidx[i], t=qdel[i], compute
    //   S_i=y_j+t*(b_j+t*(c_j+t*d_j)) with b_j,d_j above.
    // Lane m owns node i+m; full groups end at nell-4 and the scalar
    // loop below handles the final nell%4 nodes.
    int i = 0;
    for (; i <= nell - 4; i += 4) {
      v4d vy0;  // y[j]   of dense nodes i..i+3
      v4d vy1;  // y[j+1]
      v4d vc0;  // c[j]
      v4d vc1;  // c[j+1]

      // Fetch y_j and y_{j+1} at each lane's own interval j=qidx[i+m].
      limber_load_pairs4(y, qidx + i, &vy0, &vy1);
      // Fetch matching left and right spline curvature at those intervals.
      limber_load_pairs4(c, qidx + i, &vc0, &vc1);

      // dx = qdel[i..i+3] (loadu reads four consecutive doubles from
      // memory into the lanes)
      const v4d vdx = simde_mm256_loadu_pd(qdel + i);

      // scalar: b = (y[j+1] - y[j])*inv_h - h*(c[j+1] + 2.0*c[j])/3.0

      // y[j+1] - y[j]
      const v4d vdy = simde_mm256_sub_pd(vy1, vy0);

      // 2 c[j]
      const v4d vtwo_c0 = simde_mm256_mul_pd(vtwo, vc0);

      // c[j+1] + 2 c[j]
      const v4d vcsum = simde_mm256_add_pd(vc1, vtwo_c0);

      // h (c[j+1] + 2 c[j])
      const v4d vh_csum = simde_mm256_mul_pd(vh, vcsum);

      // h (c[j+1] + 2 c[j])/3
      const v4d vcurv_term = simde_mm256_div_pd(vh_csum, vthree);

      // b = (y[j+1] - y[j]) inv_h - h (c[j+1] + 2 c[j])/3, the product
      // fused into the subtraction
      const v4d vb = cosmo_fmsub4(vdy, vinv_h, vcurv_term);

      // scalar: d = (c[j+1] - c[j])/(3.0*h)

      // c[j+1] - c[j]
      const v4d vdc = simde_mm256_sub_pd(vc1, vc0);

      // d
      const v4d vd = simde_mm256_div_pd(vdc, v3h);

      // scalar: y[j] + dx*(b + dx*(c[j] + dx*d)), innermost bracket
      // first, each dx*(..) + .. fused

      // c[j] + dx d
      const v4d vinner = cosmo_fmadd4(vdx, vd, vc0);

      // b + dx (c[j] + dx d)
      const v4d vouter = cosmo_fmadd4(vdx, vinner, vb);

      // y[j] + dx (b + dx (c[j] + dx d))
      const v4d vdense = cosmo_fmadd4(vdx, vouter, vy0);

      // to dense[i..i+3] (storeu writes the four lanes to memory)
      simde_mm256_storeu_pd(dense + i, vdense);
    }

    // scalar tail: the last nell % 4 dense nodes, as in the reference loop
    for (; i < nell; i++) {
      const int j     = qidx[i];
      const double dx = qdel[i];

      const double b = (y[j+1] - y[j])*inv_h - h*(c[j+1] + 2.0*c[j])/3.0;
      const double d = (c[j+1] - c[j])/(3.0*h);

      dense[i] = y[j] + dx*(b + dx*(c[j] + dx*d));
    }
  }
}


// ---------------------------------------------------------------------------
// Bring a statistic's table up to date.
//
//   1. GEOMETRY (Ntable.random, block size): both grids, the dense-node map
//      onto the exact grid, every array. Every allocation lives here; a
//      refill only fills.
//   2. VALUES (the statistic's keys): exact Limber batch on the exact grid,
//      spline onto the dense grid.
//
// Thread safety: call outside parallel regions (the batch runs its own).
// ---------------------------------------------------------------------------
static void limber_table_cluster_update(
    limber_table_cluster* T,        // the statistic's static table
    const int nrows,                // rows of the statistic's block
    const int smooth_in_ln_ell,     // 1: Ntable.N_ell[NODES_COARSE]
                                    //    exact nodes, upsampled (P1b)
    const uint64_t* keys,           // the statistic's current keys
    const int nkeys,                // number of keys
    limber_batch_rows batch_rows    // the statistic's exact Limber batch
  )
{
  int refill = 0;

  // --- 1. GEOMETRY ---
  const int nell_house = Ntable.N_ell[NODES_DENSE];
  if (nell_house < 4 ||
      nell_house - 1 > (INT_MAX - 1)/CLUSTER_ELL_REFINEMENT) {
    log_fatal("invalid Ntable.N_ell[NODES_DENSE] = %d", nell_house);
    exit(1);
  }
  const int nell = CLUSTER_ELL_REFINEMENT*(nell_house - 1) + 1;
  int nexact = nell_house;
  if (1 == smooth_in_ln_ell && Ntable.N_ell[NODES_COARSE] > 3 &&
      Ntable.N_ell[NODES_COARSE] < nell_house) {
    nexact = Ntable.N_ell[NODES_COARSE];
  }
  const double ell_min = fmax(limits.LMIN_tab, 1.0);
  const double ell_max = Ntable.LMAX + 1.0;
  if (!(ell_max > ell_min)) {
    log_fatal("invalid cluster multipole range [%g, %g]", ell_min, ell_max);
    exit(1);
  }
  const double log_min = log(ell_min);
  const double log_max = log(ell_max);
  if (NULL == T->tab ||
      fdiff2(T->cache_ntable, Ntable.random) ||
      nrows != T->nrows || nell != T->nell || nexact != T->nexact ||
      log_min != T->lim[0] || log_max != T->lim[1] ||
      smooth_in_ln_ell != T->smooth_in_ln_ell)
  {
    limber_table_cluster_free(T);

    T->nrows            = nrows;
    T->nell             = nell;
    T->nexact           = nexact;
    T->smooth_in_ln_ell = smooth_in_ln_ell;

    // same l range as cosmo2D.c: from the first multipole the real-space
    // sums read from the table to one past the last one they need
    T->lim[0] = log_min;
    T->lim[1] = log_max;
    T->lim[2] = (T->lim[1] - T->lim[0])/((double) nell - 1.0);

    T->dlnx = (T->lim[1] - T->lim[0])/((double) nexact - 1.0);

    T->lxe = (double*) malloc1d(nexact);
    for (int i = 0; i < nexact; i++) {
      T->lxe[i] = exp(T->lim[0] + i*T->dlnx);
    }

    // Where does dense node i sit on the exact grid? Both grids span the
    // same [lim[0], lim[1]] in ln l, so the map is arithmetic:
    //   r = i lim[2]/dlnx (exact spacings from the left end),
    //   j = (int) r (left node), qdel = (r - j) dlnx (offset in ln l).
    // The clamp: at the shared top end r can round one ulp above
    // nexact - 1; the last legal interval starts at nexact - 2.
    T->qidx = (int*) malloc1d_int(nell);
    T->qdel = (double*) malloc1d(nell);
    for (int i = 0; i < nell; i++) {
      const double r = (double) i*T->lim[2]/T->dlnx;
      int j = (int) r;
      if (j > nexact - 2) {
        j = nexact - 2;
      }
      T->qidx[i] = j;
      T->qdel[i] = (r - j)*T->dlnx;
    }

    T->tab  = (double**) malloc2d(nrows, nell);
    T->tabe = (double**) malloc2d(nrows, nexact);
    T->cspl = (double**) malloc2d(nrows, nexact);
    zero2d(T->tab, nrows, nell);
    zero2d(T->tabe, nrows, nexact);
    zero2d(T->cspl, nrows, nexact);

    T->cache_ntable = Ntable.random;
    refill = 1;
  }

  // --- 2. VALUES ---
  if (1 == refill || keys_changed(T->cache, keys, nkeys)) {
    batch_rows(T->lxe, T->nexact, T->tabe);
    limber_table_cluster_upsample(T);
    keys_stamp(T->cache, keys, nkeys);
  }
}


// ---------------------------------------------------------------------------
// Read row `row` of a table at multipole l (linear in ln l, the core's
// interpol1d; outside the grid it warns and extrapolates, as cosmo2D.c).
// ---------------------------------------------------------------------------
static double limber_table_cluster_read(
    const limber_table_cluster* T,  // interpolated cluster spectra
    const int row,                  // spectrum row in the table
    const double l                  // angular multipole
  )
{
  const double lnl = log(l);

  if (lnl < T->lim[0]) {
    log_warn("l = %e < lmin = %e. Extrapolation adopted", l, exp(T->lim[0]));
  }
  if (lnl > T->lim[1]) {
    log_warn("l = %e > lmax = %e. Extrapolation adopted", l, exp(T->lim[1]));
  }
  return interpol1d(T->tab[row], T->nell, T->lim[0], T->lim[1], T->lim[2],
    lnl);
}



// ============================================================================
// [SECTION] CLUSTER LEG AT THE NODES (shared by C_cs, C_cc, C_cg)
// ============================================================================

// ---------------------------------------------------------------------------
// Node quantities of the cluster field, per (cluster bin, richness bin, node):
//
//   limber_weight          w_p (dchi/da) / f_K^2    (the Limber measure)
//   cluster_kernel         W_c = n_c(z) H/H0        (W_cluster; may be NULL)
//   cluster_density        b_nl(a) W_c              (eq 21 bias x kernel)
//   cluster_magnification  C_c W_mag,c              (eqs 27-28)
//
// The density terms are evaluated on the support panel only (they vanish
// in the foreground), the magnification on both panels. The caller zeroes
// the arrays, so padding nodes (p >= cn->npts) and switched-off terms stay 0.
// ---------------------------------------------------------------------------
static void cluster_leg_at_nodes(
    const cosmo_nodes_cluster* cn_all,       // nodes per cluster bin
    const int nbin_cluster,          // cluster bins 0 .. nbin_cluster-1
    const int npts_max,              // padded node count
    double** limber_weight,          // out: Limber measure w_p (dchi/da)
                                     // / f_K^2 [nbin_cluster][npts_max]
    double*** cluster_kernel,        // out: W_c = n_c(z) H/H0, or NULL
                                     // [nbin_cluster][richness][npts_max]
    double*** cluster_density,       // out: b_nl W_c
                                     // [nbin_cluster][richness][npts_max]
    double*** cluster_magnification  // out: C_c W_mag,c
                                     // [nbin_cluster][richness][npts_max]
  )
{
  const int nbin_richness = cluster.richness_nbin;
  const double C_c        = cluster.magnification;  // eq 28: -2

  #pragma omp parallel for collapse(2) schedule(static)
  for (int ni = 0; ni < nbin_cluster; ni++) {
    for (int p = 0; p < npts_max; p++) {
      const cosmo_nodes_cluster* cn = &cn_all[ni];
      if (p >= cn->npts) {
        continue; // padding node: every array stays 0 there
      }

      const double a       = cn->data[CN_CLUSTER_A][p];
      const double wt      = cn->data[CN_CLUSTER_WT][p];
      const double fK      = cn->data[CN_CLUSTER_FK][p];
      const double hoverh0 = cn->data[CN_CLUSTER_HOVERH0][p];
      const double dchida  = cn->data[CN_CLUSTER_DCHIDA][p];

      limber_weight[ni][p] = wt*dchida/(fK*fK);

      const int on_support = (p < cn->nsupport);

      // The volume-only kernel (Y1 eq 15, the default) does not depend on
      // the richness bin: W_c and W_mag,c are evaluated once per node and
      // shared by every richness bin (the same calls with the same
      // arguments, so the values are bitwise those of a per-bin call).
      // The abundance-weighted kernel differs per bin and is evaluated
      // inside the loop.
      const int kernel_per_richness =
        (CLUSTER_KERNEL_ABUNDANCE == cluster.kernel_mode);
      double W_c_shared   = 0.0;
      double W_mag_shared = 0.0;
      if (0 == kernel_per_richness) {
        if (1 == on_support) {
          W_c_shared = W_cluster(a, ni, 0, hoverh0);
        }
        if (0.0 != C_c) {
          W_mag_shared = W_mag_cluster(a, fK, ni, 0);
        }
      }

      for (int nl = 0; nl < nbin_richness; nl++) {
        if (1 == on_support) {
          double W_c = W_c_shared;
          if (1 == kernel_per_richness) {
            W_c = W_cluster(a, ni, nl, hoverh0);
          }
          const double b_c = bcl_richness(a, nl);

          if (NULL != cluster_kernel) {
            cluster_kernel[ni][nl][p] = W_c;
          }
          cluster_density[ni][nl][p] = b_c*W_c;
        }
        if (0.0 != C_c) {
          double W_mag = W_mag_shared;
          if (1 == kernel_per_richness) {
            W_mag = W_mag_cluster(a, fK, ni, nl);
          }
          cluster_magnification[ni][nl][p] = C_c*W_mag;
        }
      }
    }
  }
}


// ---------------------------------------------------------------------------
// Maximum number of contiguous multipoles whose spectrum tables fit in the
// 1 GiB target. The matter table has one row per cluster bin and multipole;
// cluster lensing also needs one support-only row per richness bin.
// Include a conservative bound on the allocator's 64-byte row padding,
// 128-byte page-offset padding and row pointers. The pointer levels whose
// size does not depend on the multipole count are charged separately.
// Clamp to at least one column even if that column exceeds the target.
// ---------------------------------------------------------------------------
static int cluster_limber_batch_size(
    const int nbin_cluster,  // cluster redshift bins
    const int npts_max,      // maximum total nodes per cluster bin
    const int nbin_richness, // one-halo richness bins (0 for cc/cg)
    const int nsupport_max,  // maximum support-only nodes (0 for cc/cg)
    const int nell          // total multipoles
  )
{
  if (nbin_cluster < 1 || nbin_cluster > MAX_SIZE_ARRAYS ||
      npts_max < 1 || nbin_richness < 0 ||
      nbin_richness > MAX_SIZE_ARRAYS || nell < 1 ||
      nsupport_max < 0 || nsupport_max > npts_max ||
      (0 < nbin_richness && nsupport_max < 1)) {
    log_fatal("invalid dimensions for the cluster Limber spectrum batch");
    exit(1);
  }
  // Each row allows 63 bytes to reach a 64-byte boundary, 128 bytes
  // for an allocator offset, and one pointer. The fixed 2*64 bytes
  // cover top-level pointer slabs; one-halo rows need 3*64 more.
  // Subtract fixed bytes first, then divide by bins and row size to
  // bound the number of columns without multiplying large dimensions.
  const size_t padding = 63 + 128 + sizeof(double*);
  size_t row_bytes = (size_t)npts_max*sizeof(double) + padding;
  size_t fixed_bytes = 2*64 + (size_t)nbin_cluster*sizeof(double**);
  if (0 < nbin_richness) {
    row_bytes += (size_t)nbin_richness*
      ((size_t)nsupport_max*sizeof(double) + padding);
    fixed_bytes += 3*64 + (size_t)nbin_cluster*
      (sizeof(double***) + (size_t)nbin_richness*sizeof(double**));
  }
  const size_t count = ((1ULL << 30) - fixed_bytes)/nbin_cluster/row_bytes;
  if (count >= (size_t)nell) {
    return nell;
  }
  return count > 0 ? (int)count : 1;
}


// ---------------------------------------------------------------------------
// Nonlinear matter power at every (cluster bin, multipole, node), at
// the Limber wavenumber k = (l + 1/2)/f_K: the same Pdelta(k, a)
// lookup the galaxy spectra of cosmo2D.c read.
// ---------------------------------------------------------------------------
static void nonlinear_power_at_nodes(
    const cosmo_nodes_cluster* cn_all,   // nodes per cluster bin
    const int nbin_cluster,      // cluster bins 0 .. nbin_cluster-1
    const int npts_max,          // padded node count
    const double* lx,            // multipoles (length nell)
    const int nell,              // number of multipoles
    double*** p_nonlinear        // out: P_NL((l + 1/2)/f_K, a) in
                                 // (c/H0)^3 [nbin_cluster][nell][npts_max]
  )
{
  // One limber_power_row read per node reuses the redshift interpolation
  // across its multipoles, so the threads split
  // the (bin, node) pairs and each walks the multipoles of its node;
  // kn and pn are the thread's scratch for the node's wavenumbers and P.
  int nthreads = 1;
  #ifdef _OPENMP
  nthreads = omp_get_max_threads();
  #endif
  double* logell = limber_log_ell(lx, nell);
  double** KPN = (double**) malloc2d(2*nthreads, nell);
  #pragma omp parallel
  {
    int thread = 0;
    #ifdef _OPENMP
    thread = omp_get_thread_num();
    #endif
    double* kn = KPN[2*thread];
    double* pn = KPN[2*thread + 1];
    #pragma omp for collapse(2) schedule(static)
    for (int ni = 0; ni < nbin_cluster; ni++) {
      for (int p = 0; p < npts_max; p++) {
        const cosmo_nodes_cluster* cn = &cn_all[ni];
        if (p >= cn->npts) {
          continue; // padding node
        }
        const double a  = cn->data[CN_CLUSTER_A][p];
        const double fK = cn->data[CN_CLUSTER_FK][p];
        for (int i = 0; i < nell; i++) {
          kn[i] = (lx[i] + 0.5)/fK;
        }
        limber_power_row(a, kn, nell, pn,
                         logell, fK, 0);
        for (int i = 0; i < nell; i++) {
          p_nonlinear[ni][i][p] = pn[i];
        }
      }
    }
  }
  free(logell);
  free(KPN);
}


// ---------------------------------------------------------------------------
// Separable linear matter power at every (cluster bin, multipole, node), at
// the Limber wavenumber k = (l + 1/2)/f_K:
//
//   P_lin(k, a_piv) [D(a)/D(a_piv)]^2,   a_piv = apiv[cluster bin],
//
// the spectrum of the FFTLog term of the non-Limber cluster spectra, so the
// Limber term built from it cancels that term at high l (the FKEM split,
// section NON-LIMBER below). D from growfac_all, as in the radial rows.
// ---------------------------------------------------------------------------
static void linear_power_at_nodes(
    const cosmo_nodes_cluster* cn_all,   // nodes per cluster bin
    const int nbin_cluster,      // cluster bins 0 .. nbin_cluster-1
    const int npts_max,          // padded node count
    const double* lx,            // multipoles (length nell)
    const int nell,              // number of multipoles
    const double* apiv,          // growth pivot of each cluster bin
    double*** p_linear           // out: P_lin(k, a_piv) [D(a)/D(a_piv)]^2
                                 // in (c/H0)^3, k = (l + 1/2)/f_K
                                 // [nbin_cluster][nell][npts_max]
  )
{
  double inv_dpiv2[nbin_cluster];
  for (int ni = 0; ni < nbin_cluster; ni++) {
    const double dpiv = growfac(apiv[ni]);
    inv_dpiv2[ni] = 1.0/(dpiv*dpiv);
  }
  (void) p_lin(0.1, apiv[0]); // warm the table outside the parallel region

  #pragma omp parallel for collapse(2) schedule(static)
  for (int ni = 0; ni < nbin_cluster; ni++) {
    for (int p = 0; p < npts_max; p++) {
      const cosmo_nodes_cluster* cn = &cn_all[ni];
      if (p >= cn->npts) {
        continue; // padding node
      }
      const double a  = cn->data[CN_CLUSTER_A][p];
      const double fK = cn->data[CN_CLUSTER_FK][p];
      const double D  = growfac_all(a).D;
      const double growth2 = D*D*inv_dpiv2[ni];
      for (int i = 0; i < nell; i++) {
        p_linear[ni][i][p] = p_lin((lx[i] + 0.5)/fK, apiv[ni])*growth2;
      }
    }
  }
}


// ---------------------------------------------------------------------------
// Warm the cosmo2D-side readers every cluster Limber integrand calls,
// single threaded, before any parallel region: one call of W_cluster,
// W_mag_cluster, bcl_richness and Pdelta at a support node. It does not
// call cluster_warmup() - the halo_cluster.h tables are warmed by the
// outer entry points, which call cluster_warmup() first. Calling a
// _work function directly without that call leaves those tables cold
// and risks an OpenMP race on their first build.
// ---------------------------------------------------------------------------
static void warmup_cluster_leg(
    const cosmo_nodes_cluster* cn_all,  // nodes per cluster bin
    const double* lx            // multipoles (at least one)
  )
{
  const cosmo_nodes_cluster* cn = &cn_all[0];

  const double a       = cn->data[CN_CLUSTER_A][0];
  const double fK      = cn->data[CN_CLUSTER_FK][0];
  const double hoverh0 = cn->data[CN_CLUSTER_HOVERH0][0];
  const double k       = (lx[0] + 0.5)/fK;

  (void) W_cluster(a, 0, 0, hoverh0);
  (void) W_mag_cluster(a, fK, 0, 0);
  (void) bcl_richness(a, 0);
  (void) Pdelta(k, a);
}


// Each public entry checks its own inputs before the first table read.
// Cluster lensing (cs), cluster clustering (cc) and the galaxy cross (cg)
// need the same redshift and richness bins but have different pair maps.
static void validate_cluster_bins(void)
{
  if (cluster.zdist_nbin <= 0) {
    log_fatal("cluster.zdist_nbin = %d: cluster redshift bins not set",
      cluster.zdist_nbin);
    exit(1);
  }
  if (cluster.richness_nbin <= 0) {
    log_fatal("cluster.richness_nbin = %d: richness bins not set",
      cluster.richness_nbin);
    exit(1);
  }
}

static void validate_cs_state(void)
{
  validate_cluster_bins();
  if (cluster.cs_npowerspectra <= 0) {
    log_fatal("cluster lensing requested but cs_npowerspectra = %d",
      cluster.cs_npowerspectra);
    exit(1);
  }
  if (redshift.shear_nbin <= 0) {
    log_fatal("cluster lensing requested but shear_nbin = %d",
      redshift.shear_nbin);
    exit(1);
  }
  // The source alignment of cluster lensing is the NLA A_1 term alone.
  // A TATT model with nonzero A_2 or b_TA would lose those terms. The
  // power-law mode holds both amplitudes at bin 0, while the binned mode
  // holds one amplitude per source bin. Exponents do not decide this check.
  if (CLUSTER_IA_MATCH == cluster.include_ia &&
      IA_MODEL_TATT == nuisance.IA_MODEL) {
    const int namp = (IA_REDSHIFT_EVOLUTION == nuisance.IA) ? 1 :
                     redshift.shear_nbin;
    for (int i=0; i<namp; i++) {
      if (0.0 != nuisance.ia[1][i] ||
          0.0 != nuisance.ia[2][i]) {
        log_fatal("cluster lensing implements the NLA A_1 term only: set "
                  "the TATT amplitudes A_2 and b_TA to zero, or the IA "
                  "model to NLA");
        exit(1);
      }
    }
  }
}

static void validate_cc_state(void)
{
  validate_cluster_bins();
  if (cluster.cc_npowerspectra <= 0 ||
      cluster.cc_npowerspectra > cluster.zdist_nbin) {
    log_fatal("cluster clustering requested but cc_npowerspectra = %d "
      "(zdist_nbin = %d)", cluster.cc_npowerspectra, cluster.zdist_nbin);
    exit(1);
  }
}

static void validate_cg_state(void)
{
  validate_cluster_bins();
  if (cluster.cg_npowerspectra <= 0) {
    log_fatal("cluster-galaxy clustering requested but cg_npowerspectra = %d",
      cluster.cg_npowerspectra);
    exit(1);
  }
  if (redshift.clustering_nbin <= 0) {
    log_fatal("cluster-galaxy clustering requested but clustering_nbin = %d",
      redshift.clustering_nbin);
    exit(1);
  }
  // The galaxy leg carries b1 and no selection term.
  selection_unsupported("the cluster-galaxy spectra");
}

// ============================================================================
// [SECTION] CLUSTER LENSING: C_cs
// ============================================================================
//
// PHYSICAL DERIVATION & LOGIC FLOW (2503.13631 eqs 4, 10, 20-22, 27-28)
//   1. Limber (eq 10) at k = (l + 1/2)/f_K(chi):
//        C_cs(l) = ep_shear(l) int da (dchi/da)/f_K^2 [two-halo + one-halo]
//   2. two-halo (eqs 20-21, 27-28): the cluster field is b_nl delta_m plus
//      its magnification C_c kappa_c; the source field is kappa minus the
//      NLA alignment term (eq 4; the A_1 part only, IA_A1_Z1, as the gs
//      engine of cosmo2D.c builds it):
//        [W_kappa - W_source A_1] [b_nl W_c + C_c ep_mag W_mag,c] P_NL
//   3. one-halo (eq 22): the clusters' own halo profile; no bias, no
//      magnification, no alignment:
//        W_kappa W_c P1h_nl
//   4. The magnification enters with a plus sign and the coefficient C_c,
//      exactly as cosmo2D.c's galaxy term W_mag ep b_mag: C_c = -2 gives
//      b W_c - 2 W_mag,c, the geometric dilution of a flux-free sample.


// ---------------------------------------------------------------------------
// Core of every cluster-lensing C_l (the C_gs_tomo_limber_work design):
// node quantities once per (bin, node), spectra once per (bin, l, node),
// then one vectorized sum over the nodes per (row, l).
//
// Memory layout (node arrays padded to npts_max; the spectrum tables
// store only the current multipole batch, with unread padding):
//   limber_weight          [cluster bin][node]
//   cluster_kernel         [cluster bin][richness][node]   W_c
//   cluster_density        [cluster bin][richness][node]   b W_c
//   cluster_magnification  [cluster bin][richness][node]   C_c W_mag,c
//   source_kappa           [cluster bin][source bin][node] W_kappa
//   source_alignment       [cluster bin][source bin][node] W_source A_1
//   p_nonlinear            [cluster bin][batch l][node]          P_NL(k, a)
//   p_one_halo             [cluster bin][richness][batch l][node] P1h_nl(k, a)
//
// Output: table[n*richness_nbin + nl][i] for cs pair n = (ZC_cs(n),
// ZS_cs(n)), richness bin nl, multipole lx[i].
// ---------------------------------------------------------------------------
static void C_cs_tomo_limber_work(
    const cosmo_nodes_cluster* cn_all,   // nodes per cluster bin [zdist_nbin]
    const int npts_max,          // largest node count over the bins
    const double* lx,            // multipoles (length nell)
    const double* ep_mag,        // l(l+1)/(l+1/2)^2 per multipole
    const double* ep_shear,      // sqrt((l-1)l(l+1)(l+2))/(l+1/2)^2
    const int nell,              // number of multipoles
    double** table               // out: cluster-lensing C_l, row
                                 // n*richness_nbin + nl
                                 // [cs_npowerspectra*richness_nbin][nell]
  )
{
  const int nbin_cluster  = cluster.zdist_nbin;
  const int nbin_richness = cluster.richness_nbin;
  const int nbin_source   = redshift.shear_nbin;
  const int npairs        = cluster.cs_npowerspectra;
  const int nrows         = npairs*nbin_richness;
  const int include_ia    = CLUSTER_IA_NONE != cluster.include_ia;

  // --- 1. WARM-UP (single-threaded, before any parallel region) ---
  warmup_cluster_leg(cn_all, lx);
  {
    const cosmo_nodes_cluster* cn = &cn_all[0];

    const double a         = cn->data[CN_CLUSTER_A][0];
    const double fK        = cn->data[CN_CLUSTER_FK][0];
    const double hoverh0   = cn->data[CN_CLUSTER_HOVERH0][0];
    const double growfac_a = cn->data[CN_CLUSTER_GROWFAC][0];
    const double k         = (lx[0] + 0.5)/fK;

    (void) pcm_1h_richness(k, a, 0);
    (void) W_kappa(a, fK, 0);
    if (1 == include_ia) {
      (void) W_source(a, 0, hoverh0);
      (void) IA_A1_Z1(a, growfac_a, 0);
    }
  }

  // --- 2. PAIR LIST, read once outside the parallel regions ---
  int cluster_bin_of_pair[npairs];
  int source_bin_of_pair[npairs];
  for (int n = 0; n < npairs; n++) {
    cluster_bin_of_pair[n] = ZC_cs(n);
    source_bin_of_pair[n]  = ZS_cs(n);

    if (cluster_bin_of_pair[n] < 0 ||
        cluster_bin_of_pair[n] > nbin_cluster - 1 ||
        source_bin_of_pair[n] < 0 ||
        source_bin_of_pair[n] > nbin_source - 1)
    {
      log_fatal("invalid cs pair %d: (cluster, source) = (%d, %d)",
        n, cluster_bin_of_pair[n], source_bin_of_pair[n]);
      exit(1);
    }
  }

  // --- 3. ALLOCATION ---
  double** limber_weight = (double**) malloc2d(nbin_cluster, npts_max);

  // The three cluster-leg kernels share one shape, so they live in one
  // block (one allocation, one zero, one free), each named by an alias:
  //   [0] W_c, [1] b_nl W_c, [2] C_c W_mag,c  (cluster bin, richness, node)
  const int ncluster_leg = 3;
  double**** cluster_leg = (double****) malloc4d(ncluster_leg,
    nbin_cluster, nbin_richness, npts_max);
  double*** cluster_kernel        = cluster_leg[0];
  double*** cluster_density       = cluster_leg[1];
  double*** cluster_magnification = cluster_leg[2];

  // Same for the source leg:
  //   [0] W_kappa, [1] W_source x IA amplitude  (cluster bin, source, node)
  const int nsource_leg = 2;
  double**** source_leg = (double****) malloc4d(nsource_leg,
    nbin_cluster, nbin_source, npts_max);
  double*** source_kappa     = source_leg[0];
  double*** source_alignment = source_leg[1];

  // The satellite term exists only on the cluster support. Each
  // richness row is filled up to nsupport and the foreground reads
  // a literal zero, so a second panel of zeros need not be stored.
  int nsupport_max = 0;
  for (int ni = 0; ni < nbin_cluster; ni++) {
    if (cn_all[ni].nsupport > nsupport_max) {
      nsupport_max = cn_all[ni].nsupport;
    }
  }
  if (nsupport_max < 1 || nsupport_max > npts_max) {
    log_fatal("invalid cluster one-halo support length");
    exit(1);
  }
  const int width = cluster_limber_batch_size(nbin_cluster, npts_max,
    nbin_richness, nsupport_max, nell);
  double*** p_nonlinear =
    (double***) malloc3d(nbin_cluster, width, npts_max);
  double**** p_one_halo = (double****) malloc4d(
    nbin_cluster, nbin_richness, width, nsupport_max);

  zero2d(limber_weight, nbin_cluster, npts_max);
  zero4d(cluster_leg, ncluster_leg, nbin_cluster, nbin_richness, npts_max);
  zero4d(source_leg, nsource_leg, nbin_cluster, nbin_source, npts_max);

  // --- 4. NODE QUANTITIES: cluster leg, source leg ---
  cluster_leg_at_nodes(cn_all, nbin_cluster, npts_max, limber_weight,
    cluster_kernel, cluster_density, cluster_magnification);

  #pragma omp parallel for collapse(2) schedule(static)
  for (int ni = 0; ni < nbin_cluster; ni++) {
    for (int p = 0; p < npts_max; p++) {
      const cosmo_nodes_cluster* cn = &cn_all[ni];
      if (p >= cn->npts) {
        continue; // padding node
      }

      const double a         = cn->data[CN_CLUSTER_A][p];
      const double fK        = cn->data[CN_CLUSTER_FK][p];
      const double hoverh0   = cn->data[CN_CLUSTER_HOVERH0][p];
      const double growfac_a = cn->data[CN_CLUSTER_GROWFAC][p];

      for (int ns = 0; ns < nbin_source; ns++) {
        source_kappa[ni][ns][p] = W_kappa(a, fK, ns);

        // NLA contamination of the source shapes (eq 4): W_source A_1,
        // the C1 term of the cosmo2D.c gs engine
        if (1 == include_ia) {
          source_alignment[ni][ns][p] =
            W_source(a, ns, hoverh0)*IA_A1_Z1(a, growfac_a, ns);
        }
      }
    }
  }

  // --- 5. SPECTRA AT (NODE, l): P_NL everywhere, P1h on the support ---
  // One (cluster bin, l) row of support nodes per task, read by the batch
  // reader of halo_cluster.c: pcm_1h_richness_fill takes the row's nodes
  // four per SIMDe vector and every richness bin at once (a node's place
  // on the P1h table does not depend on the richness bin). Each value is
  // bitwise the scalar pcm_1h_richness call at that node, and no value
  // depends on how the threads share the rows.
  int nthreads = 1;
  #ifdef _OPENMP
  nthreads = omp_get_max_threads();
  #endif
  double** K_NODE = (double**) malloc2d(nthreads, npts_max);
  // Each valid matter and support row is overwritten before its batch
  // is summed. Padding nodes are never read, so neither spectrum table
  // needs zeroing; the foreground of P1h still contributes literal +0.
  for (int offset = 0; offset < nell;) {
    const int remaining = nell - offset;
    const int n_batch = remaining < width ? remaining : width;
    nonlinear_power_at_nodes(cn_all, nbin_cluster, npts_max, lx + offset,
      n_batch, p_nonlinear);

    #pragma omp parallel for collapse(2) schedule(static)
    for (int ni = 0; ni < nbin_cluster; ni++) {
      for (int i = 0; i < n_batch; i++) {
        const cosmo_nodes_cluster* cn = &cn_all[ni];

        // the one-halo term lives where W_c does: the support panel
        const int nsupport = cn->nsupport;

        // Local restrict pointers (the cosmo2D.c idiom): the node rows are
        // reached through pointer-to-pointer indirection inside a
        // collapse(2) region, and without them the compiler reloads the
        // row addresses at every node
        const double* restrict a_node  = cn->data[CN_CLUSTER_A];
        const double* restrict fK_node = cn->data[CN_CLUSTER_FK];

        // Limber wavenumbers of the row, k = (l + 1/2)/f_K
        int thread = 0;
        #ifdef _OPENMP
        thread = omp_get_thread_num();
        #endif
        double* k_node = K_NODE[thread];
        for (int p = 0; p < nsupport; p++) {
          k_node[p] = (lx[offset + i] + 0.5)/fK_node[p];
        }

        // the output row of each richness bin at this (cluster bin, l)
        double* p1h_rows[nbin_richness];
        for (int nl = 0; nl < nbin_richness; nl++) {
          p1h_rows[nl] = p_one_halo[ni][nl][i];
        }

        pcm_1h_richness_fill(k_node, a_node, nsupport, p1h_rows);
      }
    }

    // --- 6. LIMBER SUM: one row (pair, richness) and one l per task ---
    #pragma omp parallel for collapse(2) schedule(static)
    for (int row = 0; row < nrows; row++) {
      for (int i = 0; i < n_batch; i++) {
        const int n  = row/nbin_richness;
        const int nl = row - n*nbin_richness;
        const int ni = cluster_bin_of_pair[n];
        const int ns = source_bin_of_pair[n];

        const int npts  = cn_all[ni].npts;
        const double ep = ep_mag[offset + i];

        // Local restrict pointers: without them the compiler cannot prove
        // that rows reached through pointer-to-pointer indirection do not
        // alias inside the collapse(2) region, and it reloads every operand
        // (the cosmo2D.c idiom)
        const double* restrict weight        = limber_weight[ni];
        const double* restrict kernel        = cluster_kernel[ni][nl];
        const double* restrict density       = cluster_density[ni][nl];
        const double* restrict magnification = cluster_magnification[ni][nl];
        const double* restrict kappa         = source_kappa[ni][ns];
        const double* restrict alignment     = source_alignment[ni][ns];
        const double* restrict pnl           = p_nonlinear[ni][i];
        const double* restrict p1h           = p_one_halo[ni][nl][i];

        // Four independent radial partial sums; the scalar tail keeps its
        // original node order. P1h ends at nsupport, while the full radial
        // rule can include foreground nodes. Stage each four-node P1h row
        // through own[] so no vector read crosses that support boundary.
        const int support = cn_all[ni].nsupport;
        // scalar: for p=0..npts-1, add
        //   ((kappa[p]-alignment[p])*(density[p]+ep*magnification[p])
        //      *pnl[p] + kappa[p]*kernel[p]*own[p])*weight[p],
        // with own[p]=p1h[p] on support and zero in the foreground.
        // Lane j owns radial node p+j; full groups end at npts-4 and
        // the scalar loop below handles the final npts%4 nodes.
        // Initialize the four independent partial radial sums.
        v4d sums = simde_mm256_setzero_pd();
        // Give all four nodes the same multipole magnification factor.
        const v4d vmag_ell = simde_mm256_set1_pd(ep);
        int p = 0;
        for (; p <= npts-4; p += 4) {
          // Form density plus magnification at nodes p..p+3.
          const v4d lens = cluster_limber_leg4(density, magnification, vmag_ell, p);
          // Read the four source-convergence weights.
          const v4d convergence = cluster_row4(kappa, p);
          // Read the matching intrinsic-alignment subtraction.
          const v4d valignment = cluster_row4(alignment, p);
          // Source lensing minus intrinsic alignment per radial node.
          const v4d sources = simde_mm256_sub_pd(convergence, valignment);
          // Multiply the source and cluster legs at each node.
          const v4d pair = simde_mm256_mul_pd(sources, lens);
          // Read nonlinear matter power for these four nodes.
          const v4d vpnl = cluster_row4(pnl, p);
          // Complete the two-halo contribution per node.
          const v4d two = simde_mm256_mul_pd(pair, vpnl);
          // Read the cluster one-halo projection kernel.
          const v4d vkernel = cluster_row4(kernel, p);
          // Multiply source convergence by that cluster kernel.
          const v4d local = simde_mm256_mul_pd(convergence, vkernel);
          double own[4];
          for (int j=0; j<4; j++) {
            own[j] = p+j < support ? p1h[p+j] : 0.0;
          }
          // Read the staged support-only P1h values, including zeros.
          const v4d vown = cluster_row4(own, 0);
          // Complete the one-halo contribution per radial node.
          const v4d one = simde_mm256_mul_pd(local, vown);
          // Add one- and two-halo pieces before the radial measure.
          const v4d total = simde_mm256_add_pd(two, one);
          // Read four Gauss-Legendre weights with radial geometry.
          const v4d vweight = cluster_row4(weight, p);
          // Weight the total contribution at each radial node.
          const v4d term = simde_mm256_mul_pd(total, vweight);
          // Advance one partial sum per lane without mixing nodes.
          sums = simde_mm256_add_pd(sums, term);
        }
        // Combine the four radial streams before the scalar tail.
        double sum = cosmo_hsum4(sums);
        for (; p < npts; p++) {
          // two-halo: [W_kappa - W_source A_1][b W_c + C_c ep W_mag,c] P_NL
          const double cluster_leg = density[p] + ep*magnification[p];
          const double source_leg  = kappa[p] - alignment[p];
          const double two_halo    = source_leg*cluster_leg*pnl[p];

          // one-halo: W_kappa W_c P1h. Foreground nodes contribute zero;
          // the conditional avoids reading beyond the support-only row.
          const double own = p < cn_all[ni].nsupport ? p1h[p] : 0.0;
          const double one_halo = kappa[p]*kernel[p]*own;

          sum += (two_halo + one_halo)*weight[p];
        }
        table[row][offset + i] = ep_shear[offset + i]*sum;
      }
    }
    offset += n_batch;
  }
  free(K_NODE);

  // --- 7. RELEASE ---
  free(limber_weight);
  free(cluster_leg);
  free(source_leg);
  free(p_nonlinear);
  free(p_one_halo);
}


// ---------------------------------------------------------------------------
// Exact cluster-lensing C_l of every row (pair n, richness nl) at nell
// multipoles: nodes, prefactors, work function. rows[n*richness_nbin +
// nl][i].
// ---------------------------------------------------------------------------
static void C_cs_tomo_limber_batch_rows(
    const double* ells,  // multipoles (length nell; need not be integers)
    const int nell,      // number of multipoles
    double** rows        // out: exact cluster-lensing C_l
                         // [cs_npowerspectra*richness_nbin][nell]
  )
{
  // Validation: a nonempty batch of positive, finite multipoles. The
  // non-Limber split (cluster_limber_split_rows) calls the _work functions
  // directly and includes the monopole l = 0, so l > 0 binds only the
  // public Limber calls and the table nodes.
  {
    if (NULL == ells || NULL == rows || nell <= 0) {
      log_fatal("invalid cluster multipole batch (nell = %d)", nell);
      exit(1);
    }
  }
  for (int i = 0; i < nell; i++) {
    {
      if (!(ells[i] > 0.0) || !isfinite(ells[i])) {
        log_fatal("invalid cluster multipole l = %e", ells[i]);
        exit(1);
      }
    }
  }
  // Validation: cluster, richness and source bins and the cs pairs set,
  // and an alignment model that cluster lensing can represent.
  validate_cs_state();

  // every lazily built cluster table, before the nodes read the support
  cluster_warmup();

  const int with_foreground = (0.0 != cluster.magnification);

  cosmo_nodes_cluster cn_all[cluster.zdist_nbin];
  const int npts_max = create_cosmo_nodes_cluster_all(
      cn_all, with_foreground, CLUSTER_CS);

  double* ep_mag   = (double*) malloc1d(nell);
  double* ep_shear = (double*) malloc1d(nell);
  for (int i = 0; i < nell; i++) {
    ep_mag[i]   = ell_prefactor_magnification(ells[i]);
    ep_shear[i] = ell_prefactor_shear(ells[i]);
  }

  C_cs_tomo_limber_work(cn_all, npts_max, ells, ep_mag, ep_shear, nell, rows);

  free(ep_mag);
  free(ep_shear);
  free_cosmo_nodes_cluster_all(cn_all);
}


// ---------------------------------------------------------------------------
// Public batch: out[n][nl][i] = C_cs(ells[i]) of cs pair n = (ZC_cs(n),
// ZS_cs(n)) and richness bin nl (out: malloc3d by the caller).
// ---------------------------------------------------------------------------
void C_cs_tomo_limber_nointerp_ells(
    const double* ells,  // multipoles (length nell)
    const int nell,      // number of multipoles
    double*** out        // out: cluster-lensing C_cs(ells[i])
                         // [cs_npowerspectra][richness_nbin][nell]
  )
{
  cluster_pair_maps_update();
  // Validation: a nonempty batch (the batch_rows call checks each l)
  {
    if (NULL == ells || NULL == out || nell <= 0) {
      log_fatal("invalid cluster multipole batch (nell = %d)", nell);
      exit(1);
    }
  }
  // Validation: cluster, richness and source bins and the cs pairs set,
  // and an alignment model that cluster lensing can represent.
  validate_cs_state();

  const int nbin_richness = cluster.richness_nbin;
  const int npairs        = cluster.cs_npowerspectra;
  const int nrows         = npairs*nbin_richness;

  double** rows = (double**) malloc2d(nrows, nell);

  C_cs_tomo_limber_batch_rows(ells, nell, rows);

  for (int n = 0; n < npairs; n++) {
    for (int nl = 0; nl < nbin_richness; nl++) {
      for (int i = 0; i < nell; i++) {
        out[n][nl][i] = rows[n*nbin_richness + nl][i];
      }
    }
  }
  free(rows);
}


// ---------------------------------------------------------------------------
// The cached cluster-lensing table (exact at Ntable.N_ell[NODES_COARSE]
// nodes, spline onto the dense grid).
// ---------------------------------------------------------------------------
static const limber_table_cluster* C_cs_tomo_limber_table(void)
{
  cluster_pair_maps_update();
  static limber_table_cluster table;

  // Validation: cluster, richness and source bins and the cs pairs set,
  // and an alignment model that cluster lensing can represent.
  validate_cs_state();

  uint64_t keys[CLUSTER_NKEYS_MAX];
  const int nkeys = cluster_keys_cs(keys);

  const int nrows            = cluster.cs_npowerspectra*cluster.richness_nbin;
  const int smooth_in_ln_ell = 1; // Ntable.N_ell[NODES_COARSE] exact
                                  // nodes, spline-upsampled

  limber_table_cluster_update(&table, nrows, smooth_in_ln_ell, keys, nkeys,
    C_cs_tomo_limber_batch_rows);

  return &table;
}


// ---------------------------------------------------------------------------
// C_cs at multipole l for richness bin nl, cluster bin ni, source bin ns,
// read from the cached table. 0 for a (ni, ns) outside the pair list.
// ---------------------------------------------------------------------------
double C_cs_tomo_limber(
    const double l,  // multipole
    const int nl,    // richness bin
    const int ni,    // cluster redshift bin
    const int ns     // source redshift bin
  )
{
  cluster_pair_maps_update();
  // Validation: l > 0 and finite (the table read takes ln l)
  {
    if (!(l > 0.0) || !isfinite(l)) {
      log_fatal("invalid cluster multipole l = %e", l);
      exit(1);
    }
  }
  // Validation: cluster, richness and source bins and the cs pairs set,
  // and an alignment model that cluster lensing can represent.
  validate_cs_state();

  if (nl < 0 || nl > cluster.richness_nbin - 1 ||
      ni < 0 || ni > cluster.zdist_nbin - 1 ||
      ns < 0 || ns > redshift.shear_nbin - 1)
  {
    log_fatal("error in selecting bin number (nl, ni, ns) = (%d, %d, %d)",
      nl, ni, ns);
    exit(1);
  }

  const limber_table_cluster* T = C_cs_tomo_limber_table();

  const int n = N_cs(ni, ns);
  if (n < 0) {
    return 0.0;
  }
  const int row = n*cluster.richness_nbin + nl;
  return limber_table_cluster_read(T, row, l);
}



// ============================================================================
// [SECTION] CLUSTER CLUSTERING: C_cc
// ============================================================================
//
// PHYSICAL DERIVATION & LOGIC FLOW (2503.13631 eqs 10, 20-21, 27-28)
//   1. Each cluster field of cluster bin ni and richness bin nl is its
//      biased density plus its magnification:
//        W_nl = b_nl W_c + C_c ep_mag W_mag,c
//   2. Limber (eq 10), auto redshift bin, every richness pair nl1 <= nl2:
//        C_cc(l) = int da (dchi/da)/f_K^2 W_nl1 W_nl2 P_NL(k, a)
//   3. The block covers cluster bins 0 .. cluster.cc_npowerspectra - 1
//      (the w_cc data vector: [z][nl1 <= nl2][theta]).

// number of richness pairs nl1 <= nl2 of a cluster bin
static int cc_richness_npairs(void)
{
  return cluster.richness_nbin*(cluster.richness_nbin + 1)/2;
}


// ---------------------------------------------------------------------------
// Core of every cluster-clustering C_l (the C_gg_tomo_limber_work design).
//
// Memory layout (node arrays padded to npts_max; the spectrum tables
// store only the current multipole batch, with unread padding):
//   limber_weight          [cluster bin][node]
//   cluster_density        [cluster bin][richness][node]   b W_c
//   cluster_magnification  [cluster bin][richness][node]   C_c W_mag,c
//   p_matter               [cluster bin][batch l][node]          P_NL(k, a), or
//                          with apiv the separable linear spectrum
//                          (linear_power_at_nodes)
//
// Output: table[ni*npairs_richness + n][i] for cluster bin ni, richness
// pair n = (NL1_cc(n), NL2_cc(n)), multipole lx[i].
// ---------------------------------------------------------------------------
static void C_cc_tomo_limber_work(
    const cosmo_nodes_cluster* cn_all,   // nodes per cluster bin [zdist_nbin]
    const int npts_max,          // largest node count over the bins
    const double* lx,            // multipoles (length nell)
    const double* ep_mag,        // l(l+1)/(l+1/2)^2 per multipole
    const int nell,              // number of multipoles
    const double* apiv,          // NULL: P_NL; else the growth pivots of
                                 // the separable linear spectrum
    double** table               // out: cluster-clustering C_l, row
                                 // ni*npairs_richness + n
                                 // [cc_npowerspectra*npairs_richness][nell]
  )
{
  const int nbin_cluster     = cluster.cc_npowerspectra;
  const int nbin_richness    = cluster.richness_nbin;
  const int npairs_richness  = cc_richness_npairs();
  const int nrows            = nbin_cluster*npairs_richness;

  // --- 1. WARM-UP (single-threaded) ---
  warmup_cluster_leg(cn_all, lx);

  // --- 2. RICHNESS PAIR LIST, read once outside the parallel regions ---
  int richness1_of_pair[npairs_richness];
  int richness2_of_pair[npairs_richness];
  for (int n = 0; n < npairs_richness; n++) {
    richness1_of_pair[n] = NL1_cc(n);
    richness2_of_pair[n] = NL2_cc(n);

    if (richness1_of_pair[n] < 0 ||
        richness1_of_pair[n] > nbin_richness - 1 ||
        richness2_of_pair[n] < 0 ||
        richness2_of_pair[n] > nbin_richness - 1)
    {
      log_fatal("invalid cc richness pair %d: (%d, %d)",
        n, richness1_of_pair[n], richness2_of_pair[n]);
      exit(1);
    }
  }

  // --- 3. ALLOCATION ---
  double** limber_weight = (double**) malloc2d(nbin_cluster, npts_max);

  // One block for both cluster-leg kernels (see C_cs_tomo_limber_work):
  //   [0] b_nl W_c, [1] C_c W_mag,c  (cluster bin, richness, node)
  const int ncluster_leg = 2;
  double**** cluster_leg = (double****) malloc4d(ncluster_leg,
    nbin_cluster, nbin_richness, npts_max);
  double*** cluster_density       = cluster_leg[0];
  double*** cluster_magnification = cluster_leg[1];

  const int width = cluster_limber_batch_size(nbin_cluster, npts_max,
    0, 0, nell);
  double*** p_matter =
    (double***) malloc3d(nbin_cluster, width, npts_max);

  zero2d(limber_weight, nbin_cluster, npts_max);
  zero4d(cluster_leg, ncluster_leg, nbin_cluster, nbin_richness, npts_max);

  // --- 4. NODE QUANTITIES AND SPECTRA ---
  cluster_leg_at_nodes(cn_all, nbin_cluster, npts_max, limber_weight,
    NULL, cluster_density, cluster_magnification);

  // Reuse the matter table at each multipole batch. Both spectrum
  // readers overwrite every node used by the radial sum (p < cn->npts),
  // so no zeroing of the matter table is required.
  for (int offset = 0; offset < nell;) {
    const int remaining = nell - offset;
    const int n_batch = remaining < width ? remaining : width;
    if (NULL == apiv) {
      nonlinear_power_at_nodes(cn_all, nbin_cluster, npts_max, lx + offset,
        n_batch, p_matter);
    }
    else {
      linear_power_at_nodes(cn_all, nbin_cluster, npts_max, lx + offset,
        n_batch, apiv, p_matter);
    }

    // --- 5. LIMBER SUM: one row (cluster bin, richness pair) and one l ---
    #pragma omp parallel for collapse(2) schedule(static)
    for (int row = 0; row < nrows; row++) {
      for (int i = 0; i < n_batch; i++) {
        const int ni  = row/npairs_richness;
        const int n   = row - ni*npairs_richness;
        const int nl1 = richness1_of_pair[n];
        const int nl2 = richness2_of_pair[n];

        const int npts  = cn_all[ni].npts;
        const double ep = ep_mag[offset + i];

        // local restrict pointers (the cosmo2D.c idiom); for nl1 = nl2 two
        // of them read the same row, which restrict allows (no writes)
        const double* restrict weight         = limber_weight[ni];
        const double* restrict density1       = cluster_density[ni][nl1];
        const double* restrict density2       = cluster_density[ni][nl2];
        const double* restrict magnification1 = cluster_magnification[ni][nl1];
        const double* restrict magnification2 = cluster_magnification[ni][nl2];
        const double* restrict pnl            = p_matter[ni][i];

        // scalar: sum += (density1[p]+ep*magnification1[p])
        //   *(density2[p]+ep*magnification2[p])*pnl[p]*weight[p].
        // Lane j owns node p+j, complete groups end at npts-4, and the
        // scalar tail finishes the final npts%4 nodes.
        // Initialize one radial partial sum per lane.
        v4d sums = simde_mm256_setzero_pd();
        // Broadcast this multipole's magnification prefactor.
        const v4d vmag_ell = simde_mm256_set1_pd(ep);
        int p = 0;
        for (; p <= npts-4; p += 4) {
          // First cluster leg, density plus magnification at p..p+3.
          const v4d left = cluster_limber_leg4(density1, magnification1,
                                                  vmag_ell, p);
          // Second cluster leg at the same four radial nodes.
          const v4d right = cluster_limber_leg4(density2, magnification2,
                                                   vmag_ell, p);
          // Multiply the two cluster legs independently per node.
          const v4d pair = simde_mm256_mul_pd(left, right);
          // Read matter power at these four radial nodes.
          const v4d vpnl = cluster_row4(pnl, p);
          // Include matter power in each node's pair contribution.
          const v4d total = simde_mm256_mul_pd(pair, vpnl);
          // Read the four radial quadrature weights.
          const v4d vweight = cluster_row4(weight, p);
          // Apply the corresponding weight to each node.
          const v4d term = simde_mm256_mul_pd(total, vweight);
          // Advance the four independent radial sums.
          sums = simde_mm256_add_pd(sums, term);
        }
        // Add neighbouring lane sums before the scalar tail.
        double sum = cosmo_hsum4(sums);
        for (; p < npts; p++) {
          const double cluster_leg1 = density1[p] + ep*magnification1[p];
          const double cluster_leg2 = density2[p] + ep*magnification2[p];

          sum += cluster_leg1*cluster_leg2*pnl[p]*weight[p];
        }
        table[row][offset + i] = sum;
      }
    }
    offset += n_batch;
  }

  // --- 6. RELEASE ---
  free(limber_weight);
  free(cluster_leg);
  free(p_matter);
}


// ---------------------------------------------------------------------------
// Exact cluster-clustering C_l of every row (cluster bin ni, richness pair
// n) at nell multipoles: rows[ni*npairs_richness + n][i].
// ---------------------------------------------------------------------------
static void C_cc_tomo_limber_batch_rows(
    const double* ells,  // multipoles (length nell; need not be integers)
    const int nell,      // number of multipoles
    double** rows        // out: exact cluster-clustering C_l
                         // [cc_npowerspectra*npairs_richness][nell]
  )
{
  // Validation: a nonempty batch of positive, finite multipoles. The
  // non-Limber split (cluster_limber_split_rows) calls the _work functions
  // directly and includes the monopole l = 0, so l > 0 binds only the
  // public Limber calls and the table nodes.
  {
    if (NULL == ells || NULL == rows || nell <= 0) {
      log_fatal("invalid cluster multipole batch (nell = %d)", nell);
      exit(1);
    }
  }
  for (int i = 0; i < nell; i++) {
    {
      if (!(ells[i] > 0.0) || !isfinite(ells[i])) {
        log_fatal("invalid cluster multipole l = %e", ells[i]);
        exit(1);
      }
    }
  }
  // Validation: cluster and richness bins set, and one auto pair per
  // cluster bin at most (0 < cc_npowerspectra <= zdist_nbin).
  validate_cc_state();

  cluster_warmup();

  const int with_foreground = (0.0 != cluster.magnification);

  cosmo_nodes_cluster cn_all[cluster.zdist_nbin];
  const int npts_max = create_cosmo_nodes_cluster_all(
      cn_all, with_foreground, CLUSTER_CC);

  double* ep_mag = (double*) malloc1d(nell);
  for (int i = 0; i < nell; i++) {
    ep_mag[i] = ell_prefactor_magnification(ells[i]);
  }

  C_cc_tomo_limber_work(cn_all, npts_max, ells, ep_mag, nell, NULL, rows);

  free(ep_mag);
  free_cosmo_nodes_cluster_all(cn_all);
}


// ---------------------------------------------------------------------------
// Public batch: out[ni][n][i] = C_cc(ells[i]) of cluster bin ni and
// richness pair n = (NL1_cc(n), NL2_cc(n)) (out: malloc3d by the caller).
// ---------------------------------------------------------------------------
void C_cc_tomo_limber_nointerp_ells(
    const double* ells,  // multipoles (length nell)
    const int nell,      // number of multipoles
    double*** out        // out: cluster-clustering C_cc(ells[i])
                         // [cc_npowerspectra][npairs_richness][nell]
  )
{
  cluster_pair_maps_update();
  // Validation: a nonempty batch (the batch_rows call checks each l)
  {
    if (NULL == ells || NULL == out || nell <= 0) {
      log_fatal("invalid cluster multipole batch (nell = %d)", nell);
      exit(1);
    }
  }
  // Validation: cluster and richness bins set, and one auto pair per
  // cluster bin at most (0 < cc_npowerspectra <= zdist_nbin).
  validate_cc_state();

  const int nbin_cluster    = cluster.cc_npowerspectra;
  const int npairs_richness = cc_richness_npairs();
  const int nrows           = nbin_cluster*npairs_richness;

  double** rows = (double**) malloc2d(nrows, nell);

  C_cc_tomo_limber_batch_rows(ells, nell, rows);

  for (int ni = 0; ni < nbin_cluster; ni++) {
    for (int n = 0; n < npairs_richness; n++) {
      for (int i = 0; i < nell; i++) {
        out[ni][n][i] = rows[ni*npairs_richness + n][i];
      }
    }
  }
  free(rows);
}


// ---------------------------------------------------------------------------
// The cached cluster-clustering table (exact at N_ell nodes for the BAO
// wiggles, spline onto the dense grid).
// ---------------------------------------------------------------------------
static const limber_table_cluster* C_cc_tomo_limber_table(void)
{
  cluster_pair_maps_update();
  static limber_table_cluster table;

  // Validation: cluster and richness bins set, and one auto pair per
  // cluster bin at most (0 < cc_npowerspectra <= zdist_nbin).
  validate_cc_state();

  uint64_t keys[CLUSTER_NKEYS_MAX];
  const int nkeys = cluster_keys_cc(keys);

  const int nrows            = cluster.cc_npowerspectra*cc_richness_npairs();
  const int smooth_in_ln_ell = 0; // BAO wiggles: exact grid N_ell nodes

  limber_table_cluster_update(&table, nrows, smooth_in_ln_ell, keys, nkeys,
    C_cc_tomo_limber_batch_rows);

  return &table;
}


// ---------------------------------------------------------------------------
// Row of (cluster bin ni, richness pair nl1, nl2) in the cc block; the
// spectrum is symmetric in the richness pair, so the order is free.
// ---------------------------------------------------------------------------
static int cc_row(
    const int nl1,  // first richness bin
    const int nl2,  // second richness bin
    const int ni    // cluster redshift bin
  )
{
  cluster_pair_maps_update();
  int nl_low  = nl1;
  int nl_high = nl2;
  if (nl1 > nl2) {
    nl_low  = nl2;
    nl_high = nl1;
  }

  const int n = N_cc_richness(nl_low, nl_high);
  if (n < 0 || n > cc_richness_npairs() - 1) {
    log_fatal("(nl1, nl2) = (%d, %d) is not a cc richness pair", nl1, nl2);
    exit(1);
  }
  return ni*cc_richness_npairs() + n;
}


// ---------------------------------------------------------------------------
// C_cc at multipole l for richness bins (nl1, nl2) in cluster bin ni, read
// from the cached table.
// ---------------------------------------------------------------------------
double C_cc_tomo_limber(
    const double l,  // multipole
    const int nl1,   // first richness bin
    const int nl2,   // second richness bin
    const int ni     // cluster redshift bin (0 .. cc_npowerspectra-1)
  )
{
  cluster_pair_maps_update();
  // Validation: l > 0 and finite (the table read takes ln l)
  {
    if (!(l > 0.0) || !isfinite(l)) {
      log_fatal("invalid cluster multipole l = %e", l);
      exit(1);
    }
  }
  // Validation: cluster and richness bins set, and one auto pair per
  // cluster bin at most (0 < cc_npowerspectra <= zdist_nbin).
  validate_cc_state();

  if (nl1 < 0 || nl1 > cluster.richness_nbin - 1 ||
      nl2 < 0 || nl2 > cluster.richness_nbin - 1 ||
      ni < 0 || ni > cluster.cc_npowerspectra - 1)
  {
    log_fatal("error in selecting bin number (nl1, nl2, ni) = (%d, %d, %d)",
      nl1, nl2, ni);
    exit(1);
  }

  const limber_table_cluster* T = C_cc_tomo_limber_table();

  return limber_table_cluster_read(T, cc_row(nl1, nl2, ni), l);
}



// ============================================================================
// [SECTION] CLUSTER-GALAXY CLUSTERING: C_cg
// ============================================================================
//
// PHYSICAL DERIVATION & LOGIC FLOW (2503.13631 eqs 7, 9, 10, 20-21, 27-28)
//   1. cluster leg (bin ni, richness nl): b_nl W_c + C_c ep_mag W_mag,c
//   2. galaxy leg (lens bin ng = ZG_cg(n)), exactly cosmo2D.c's lens side:
//        b_1 W_gal + ep_mag b_mag W_mag     (gb1, gbmag, W_gal, W_mag)
//   3. Limber (eq 10):
//        C_cg(l) = int da (dchi/da)/f_K^2 [cluster leg] [galaxy leg] P_NL
//   4. Range: the cluster leg vanishes behind the cluster bin (both W_c and
//      the lensing efficiency g_c), so the cluster panels (support +
//      foreground) cover every nonzero integrand, the galaxy tails and the
//      galaxy magnification included.


// ---------------------------------------------------------------------------
// Core of every cluster-galaxy C_l.
//
// Memory layout (node arrays padded to npts_max; the spectrum tables
// store only the current multipole batch, with unread padding):
//   limber_weight          [cluster bin][node]
//   cluster_density        [cluster bin][richness][node]   b W_c
//   cluster_magnification  [cluster bin][richness][node]   C_c W_mag,c
//   galaxy_density         [cg pair][node]   b_1 W_gal     (on the nodes of
//   galaxy_magnification   [cg pair][node]   b_mag W_mag    the pair's
//                                                            cluster bin)
//   p_matter               [cluster bin][batch l][node]  P_NL(k, a), or with
//                          apiv the separable linear spectrum
//                          (linear_power_at_nodes: the FKEM split)
//
// Output: table[n*richness_nbin + nl][i] for cg pair n = (ZC_cg(n),
// ZG_cg(n)), richness bin nl, multipole lx[i].
// ---------------------------------------------------------------------------
static void C_cg_tomo_limber_work(
    const cosmo_nodes_cluster* cn_all,   // nodes per cluster bin [zdist_nbin]
    const int npts_max,          // largest node count over the bins
    const double* lx,            // multipoles (length nell)
    const double* ep_mag,        // l(l+1)/(l+1/2)^2 per multipole
    const int nell,              // number of multipoles
    const double* apiv,          // NULL: P_NL; else the growth pivots of
                                 // the separable linear spectrum
    double** table               // out: cluster-galaxy C_l, row
                                 // n*richness_nbin + nl
                                 // [cg_npowerspectra*richness_nbin][nell]
  )
{
  const int nbin_cluster  = cluster.zdist_nbin;
  const int nbin_richness = cluster.richness_nbin;
  const int nbin_lens     = redshift.clustering_nbin;
  const int npairs        = cluster.cg_npowerspectra;
  const int nrows         = npairs*nbin_richness;

  // --- 1. WARM-UP (single-threaded) ---
  warmup_cluster_leg(cn_all, lx);
  {
    const cosmo_nodes_cluster* cn = &cn_all[0];

    const double a       = cn->data[CN_CLUSTER_A][0];
    const double fK      = cn->data[CN_CLUSTER_FK][0];
    const double hoverh0 = cn->data[CN_CLUSTER_HOVERH0][0];

    (void) W_gal(a, 0, hoverh0);
    (void) W_mag(a, fK, 0);
    (void) gb1(0.1, 0);
    (void) gbmag(0.1, 0);
  }

  // --- 2. PAIR LIST, read once outside the parallel regions ---
  int cluster_bin_of_pair[npairs];
  int lens_bin_of_pair[npairs];
  for (int n = 0; n < npairs; n++) {
    cluster_bin_of_pair[n] = ZC_cg(n);
    lens_bin_of_pair[n]    = ZG_cg(n);

    if (cluster_bin_of_pair[n] < 0 ||
        cluster_bin_of_pair[n] > nbin_cluster - 1 ||
        lens_bin_of_pair[n] < 0 ||
        lens_bin_of_pair[n] > nbin_lens - 1)
    {
      log_fatal("invalid cg pair %d: (cluster, lens) = (%d, %d)",
        n, cluster_bin_of_pair[n], lens_bin_of_pair[n]);
      exit(1);
    }
  }

  // --- 3. ALLOCATION ---
  double** limber_weight = (double**) malloc2d(nbin_cluster, npts_max);

  // One block for both cluster-leg kernels (see C_cs_tomo_limber_work):
  //   [0] b_nl W_c, [1] C_c W_mag,c  (cluster bin, richness, node)
  const int ncluster_leg = 2;
  double**** cluster_leg = (double****) malloc4d(ncluster_leg,
    nbin_cluster, nbin_richness, npts_max);
  double*** cluster_density       = cluster_leg[0];
  double*** cluster_magnification = cluster_leg[1];

  // and one for the galaxy leg:
  //   [0] b1 W_gal, [1] b_mag W_mag  (cg pair, node)
  const int ngalaxy_leg = 2;
  double*** galaxy_leg =
    (double***) malloc3d(ngalaxy_leg, npairs, npts_max);
  double** galaxy_density       = galaxy_leg[0];
  double** galaxy_magnification = galaxy_leg[1];

  const int width = cluster_limber_batch_size(nbin_cluster, npts_max,
    0, 0, nell);
  double*** p_matter =
    (double***) malloc3d(nbin_cluster, width, npts_max);

  zero2d(limber_weight, nbin_cluster, npts_max);
  zero4d(cluster_leg, ncluster_leg, nbin_cluster, nbin_richness, npts_max);
  zero3d(galaxy_leg, ngalaxy_leg, npairs, npts_max);

  // --- 4. NODE QUANTITIES: cluster leg, galaxy leg ---
  cluster_leg_at_nodes(cn_all, nbin_cluster, npts_max, limber_weight,
    NULL, cluster_density, cluster_magnification);

  #pragma omp parallel for collapse(2) schedule(static)
  for (int n = 0; n < npairs; n++) {
    for (int p = 0; p < npts_max; p++) {
      const int ni = cluster_bin_of_pair[n];
      const int ng = lens_bin_of_pair[n];

      const cosmo_nodes_cluster* cn = &cn_all[ni];
      if (p >= cn->npts) {
        continue; // padding node
      }

      const double a       = cn->data[CN_CLUSTER_A][p];
      const double z       = 1.0/a - 1.0;
      const double fK      = cn->data[CN_CLUSTER_FK][p];
      const double hoverh0 = cn->data[CN_CLUSTER_HOVERH0][p];

      galaxy_density[n][p]       = W_gal(a, ng, hoverh0)*gb1(z, ng);
      galaxy_magnification[n][p] = W_mag(a, fK, ng)*gbmag(z, ng);
    }
  }

  // Reuse the matter table at each multipole batch. Both spectrum
  // readers overwrite every node used by the radial sum (p < cn->npts),
  // so no zeroing of the matter table is required.
  for (int offset = 0; offset < nell;) {
    const int remaining = nell - offset;
    const int n_batch = remaining < width ? remaining : width;
    if (NULL == apiv) {
      nonlinear_power_at_nodes(cn_all, nbin_cluster, npts_max, lx + offset,
        n_batch, p_matter);
    }
    else {
      linear_power_at_nodes(cn_all, nbin_cluster, npts_max, lx + offset,
        n_batch, apiv, p_matter);
    }

    // --- 5. LIMBER SUM: one row (pair, richness) and one l per task ---
    #pragma omp parallel for collapse(2) schedule(static)
    for (int row = 0; row < nrows; row++) {
      for (int i = 0; i < n_batch; i++) {
        const int n  = row/nbin_richness;
        const int nl = row - n*nbin_richness;
        const int ni = cluster_bin_of_pair[n];

        const int npts  = cn_all[ni].npts;
        const double ep = ep_mag[offset + i];

        // local restrict pointers (the cosmo2D.c idiom)
        const double* restrict weight        = limber_weight[ni];
        const double* restrict density       = cluster_density[ni][nl];
        const double* restrict magnification = cluster_magnification[ni][nl];
        const double* restrict gal_density   = galaxy_density[n];
        const double* restrict gal_magnif    = galaxy_magnification[n];
        const double* restrict pnl           = p_matter[ni][i];

        // scalar: sum += (density[p]+ep*magnification[p])
        //   *(gal_density[p]+ep*gal_magnif[p])*pnl[p]*weight[p].
        // Lane j owns node p+j; the vector loop takes complete groups
        // through npts-4, and the scalar tail finishes npts%4 nodes.
        // Begin the four independent radial sums at zero.
        v4d sums = simde_mm256_setzero_pd();
        // Give each radial node the same multipole magnification factor.
        const v4d vmag_ell = simde_mm256_set1_pd(ep);
        int p = 0;
        for (; p <= npts-4; p += 4) {
          // Cluster density plus magnification at four radial nodes.
          const v4d left = cluster_limber_leg4(density, magnification,
                                                  vmag_ell, p);
          // Galaxy density plus magnification at those nodes.
          const v4d right = cluster_limber_leg4(gal_density, gal_magnif,
                                                   vmag_ell, p);
          // Multiply the two tracer legs per node.
          const v4d pair = simde_mm256_mul_pd(left, right);
          // Read matter power at nodes p..p+3.
          const v4d vpnl = cluster_row4(pnl, p);
          // Apply matter power to each tracer product.
          const v4d total = simde_mm256_mul_pd(pair, vpnl);
          // Read the four radial quadrature weights.
          const v4d vweight = cluster_row4(weight, p);
          // Weight each physical contribution at its own radial node.
          const v4d term = simde_mm256_mul_pd(total, vweight);
          // Advance the four independent radial sums.
          sums = simde_mm256_add_pd(sums, term);
        }
        // Combine adjacent lane sums before the scalar tail.
        double sum = cosmo_hsum4(sums);
        for (; p < npts; p++) {
          const double cluster_leg = density[p] + ep*magnification[p];
          const double galaxy_leg  = gal_density[p] + ep*gal_magnif[p];

          sum += cluster_leg*galaxy_leg*pnl[p]*weight[p];
        }
        table[row][offset + i] = sum;
      }
    }
    offset += n_batch;
  }

  // --- 6. RELEASE ---
  free(limber_weight);
  free(cluster_leg);
  free(galaxy_leg);
  free(p_matter);
}


// ---------------------------------------------------------------------------
// Exact cluster-galaxy C_l of every row (cg pair n, richness nl) at nell
// multipoles: rows[n*richness_nbin + nl][i].
// ---------------------------------------------------------------------------
static void C_cg_tomo_limber_batch_rows(
    const double* ells,  // multipoles (length nell; need not be integers)
    const int nell,      // number of multipoles
    double** rows        // out: exact cluster-galaxy C_l
                         // [cg_npowerspectra*richness_nbin][nell]
  )
{
  // Validation: a nonempty batch of positive, finite multipoles. The
  // non-Limber split (cluster_limber_split_rows) calls the _work functions
  // directly and includes the monopole l = 0, so l > 0 binds only the
  // public Limber calls and the table nodes.
  {
    if (NULL == ells || NULL == rows || nell <= 0) {
      log_fatal("invalid cluster multipole batch (nell = %d)", nell);
      exit(1);
    }
  }
  for (int i = 0; i < nell; i++) {
    {
      if (!(ells[i] > 0.0) || !isfinite(ells[i])) {
        log_fatal("invalid cluster multipole l = %e", ells[i]);
        exit(1);
      }
    }
  }
  // Validation: cluster, richness and lens bins and the cg pairs set;
  // the galaxy leg has no selection term (selection_unsupported).
  validate_cg_state();

  cluster_warmup();

  const int with_foreground = (0.0 != cluster.magnification);

  cosmo_nodes_cluster cn_all[cluster.zdist_nbin];
  const int npts_max = create_cosmo_nodes_cluster_all(
      cn_all, with_foreground, CLUSTER_CG);

  double* ep_mag = (double*) malloc1d(nell);
  for (int i = 0; i < nell; i++) {
    ep_mag[i] = ell_prefactor_magnification(ells[i]);
  }

  C_cg_tomo_limber_work(cn_all, npts_max, ells, ep_mag, nell, NULL, rows);

  free(ep_mag);
  free_cosmo_nodes_cluster_all(cn_all);
}


// ---------------------------------------------------------------------------
// Public batch: out[n][nl][i] = C_cg(ells[i]) of cg pair n = (ZC_cg(n),
// ZG_cg(n)) and richness bin nl (out: malloc3d by the caller).
// ---------------------------------------------------------------------------
void C_cg_tomo_limber_nointerp_ells(
    const double* ells,  // multipoles (length nell)
    const int nell,      // number of multipoles
    double*** out        // out: cluster-galaxy C_cg(ells[i])
                         // [cg_npowerspectra][richness_nbin][nell]
  )
{
  cluster_pair_maps_update();
  // Validation: a nonempty batch (the batch_rows call checks each l)
  {
    if (NULL == ells || NULL == out || nell <= 0) {
      log_fatal("invalid cluster multipole batch (nell = %d)", nell);
      exit(1);
    }
  }
  // Validation: cluster, richness and lens bins and the cg pairs set;
  // the galaxy leg has no selection term (selection_unsupported).
  validate_cg_state();

  const int nbin_richness = cluster.richness_nbin;
  const int npairs        = cluster.cg_npowerspectra;
  const int nrows         = npairs*nbin_richness;

  double** rows = (double**) malloc2d(nrows, nell);

  C_cg_tomo_limber_batch_rows(ells, nell, rows);

  for (int n = 0; n < npairs; n++) {
    for (int nl = 0; nl < nbin_richness; nl++) {
      for (int i = 0; i < nell; i++) {
        out[n][nl][i] = rows[n*nbin_richness + nl][i];
      }
    }
  }
  free(rows);
}


// ---------------------------------------------------------------------------
// The cached cluster-galaxy table (exact at N_ell nodes for the BAO
// wiggles, spline onto the dense grid).
// ---------------------------------------------------------------------------
static const limber_table_cluster* C_cg_tomo_limber_table(void)
{
  cluster_pair_maps_update();
  static limber_table_cluster table;

  // Validation: cluster, richness and lens bins and the cg pairs set;
  // the galaxy leg has no selection term (selection_unsupported).
  validate_cg_state();

  uint64_t keys[CLUSTER_NKEYS_MAX];
  const int nkeys = cluster_keys_cg(keys);

  const int nrows            = cluster.cg_npowerspectra*cluster.richness_nbin;
  const int smooth_in_ln_ell = 0; // BAO wiggles: exact grid N_ell nodes

  limber_table_cluster_update(&table, nrows, smooth_in_ln_ell, keys, nkeys,
    C_cg_tomo_limber_batch_rows);

  return &table;
}


// ---------------------------------------------------------------------------
// C_cg at multipole l for richness bin nl, cluster bin ni, lens bin ng,
// read from the cached table. 0 for a (ni, ng) outside the pair list.
// ---------------------------------------------------------------------------
double C_cg_tomo_limber(
    const double l,  // multipole
    const int nl,    // richness bin
    const int ni,    // cluster redshift bin
    const int ng     // lens (galaxy) redshift bin
  )
{
  cluster_pair_maps_update();
  // Validation: l > 0 and finite (the table read takes ln l)
  {
    if (!(l > 0.0) || !isfinite(l)) {
      log_fatal("invalid cluster multipole l = %e", l);
      exit(1);
    }
  }
  // Validation: cluster, richness and lens bins and the cg pairs set;
  // the galaxy leg has no selection term (selection_unsupported).
  validate_cg_state();

  if (nl < 0 || nl > cluster.richness_nbin - 1 ||
      ni < 0 || ni > cluster.zdist_nbin - 1 ||
      ng < 0 || ng > redshift.clustering_nbin - 1)
  {
    log_fatal("error in selecting bin number (nl, ni, ng) = (%d, %d, %d)",
      nl, ni, ng);
    exit(1);
  }

  const limber_table_cluster* T = C_cg_tomo_limber_table();

  const int n = N_cg(ni, ng);
  if (n < 0) {
    return 0.0;
  }
  const int row = n*cluster.richness_nbin + nl;
  return limber_table_cluster_read(T, row, l);
}



// ============================================================================
// [SECTION] BIN-AVERAGED LEGENDRE KERNELS (private copies of cosmo2D.c's)
// ============================================================================
//
// The real-space statistics are full-sky Legendre sums, averaged over each
// angular bin (the theta binning of the galaxy statistics: Ntable.Ntheta
// log bins in [Ntable.vt[RANGE_MIN], Ntable.vt[RANGE_MAX]],
// set_bin_average of basics.c):
//
//   spin 0 (w_cc, w_cg; eq 11, the w_gg_tomo kernel):
//     w(theta_i) = sum_l Pl0[i][l] C_l
//     Pl0[i][l]  = [P_{l+1}(xmin) - P_{l+1}(xmax) - P_{l-1}(xmin)
//                   + P_{l-1}(xmax)] / (4 pi (xmin - xmax))
//     from int P_l dx = [P_{l+1} - P_{l-1}]/(2l+1): the (2l+1) of the
//     antiderivative cancels the (2l+1)/(4 pi) of the Legendre series.
//
//   spin 2 (gamma_t of clusters; eq 12, the w_gammat_tomo kernel):
//     gamma_t(theta_i) = sum_l Pl2[i][l] C_l
//     Pl2[i][l] = (2l+1)/(4 pi l(l+1)(xmin - xmax))
//                 [ (l + 2/(2l+1)) (P_{l-1}(xmin) - P_{l-1}(xmax))
//                 + (2 - l) (xmin P_l(xmin) - xmax P_l(xmax))
//                 - 2/(2l+1) (P_{l+1}(xmin) - P_{l+1}(xmax)) ]
//     the bin average of P_l^2(x) = 2x P_l'(x) - l(l+1) P_l(x) (derivation
//     in cosmo2D.c's w_gammat_tomo).
//
// xmin = cos(theta_min) > xmax = cos(theta_max) (names track theta). The
// Legendre edge values are needed at l + 1 for l up to LMAX - 1, so the
// edge arrays hold LMAX + 1 entries (l = 0 .. LMAX).

// ---------------------------------------------------------------------------
// Pl[Ntheta][LMAX] of the given spin (0 or 2), l = 0 set to 0.
//
// Cache invalidation: rebuilt when Ntable.random, Ntable.Ntheta or
// Ntable.LMAX change. Call outside parallel regions.
// ---------------------------------------------------------------------------
static double** legendre_kernel_cluster(const int spin)
{
  static double** Pl[2]            = {NULL, NULL};  // [0]: spin 0, [1]: spin 2
  static uint64_t cache_ntable[2]  = {0, 0};
  static int ntheta_built[2]       = {0, 0};
  static int lmax_built[2]         = {0, 0};

  int kind = 0;
  if (2 == spin) {
    kind = 1;
  }
  else if (0 != spin) {
    log_fatal("spin = %d not supported (0 or 2)", spin);
    exit(1);
  }

  if (NULL == Pl[kind] ||
      fdiff2(cache_ntable[kind], Ntable.random) ||
      ntheta_built[kind] != Ntable.Ntheta ||
      lmax_built[kind] != Ntable.LMAX)
  {
    const int ntheta = Ntable.Ntheta;
    const int lmax   = Ntable.LMAX;
    const int lmin   = 1;

    if (NULL != Pl[kind]) {
      free(Pl[kind]);
    }
    Pl[kind] = (double**) malloc2d(ntheta, lmax);
    double** kernel = Pl[kind];

    // Legendre polynomials at the bin edges, l = 0 .. LMAX
    double*** P = (double***) malloc3d(2, ntheta, lmax + 1);
    double** Pmin = P[0];
    double** Pmax = P[1];

    double xmin[ntheta];
    double xmax[ntheta];
    for (int i = 0; i < ntheta; i++) {
      // serial: the first call initializes set_bin_average's statics
      const bin_avg r = set_bin_average(i, 0);
      xmin[i] = r.xmin;
      xmax[i] = r.xmax;
    }

    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < ntheta; i++) {
      for (int l = 0; l < lmax + 1; l++) {
        const bin_avg r = set_bin_average(i, l);
        Pmin[i][l] = r.Pmin;
        Pmax[i][l] = r.Pmax;
      }
    }

    // no monopole in the sums
    for (int i = 0; i < ntheta; i++) {
      kernel[i][0] = 0.0;
    }

    if (0 == kind) {
      #pragma omp parallel for collapse(2) schedule(static)
      for (int i = 0; i < ntheta; i++) {
        for (int l = lmin; l < lmax; l++) {
          const double norm = (1.0/(xmin[i] - xmax[i]))*(1.0/(4.0*M_PI));
          kernel[i][l] = norm*(Pmin[i][l + 1] - Pmax[i][l + 1]
                               - Pmin[i][l - 1] + Pmax[i][l - 1]);
        }
      }
    }
    else {
      #pragma omp parallel for collapse(2) schedule(static)
      for (int i = 0; i < ntheta; i++) {
        for (int l = lmin; l < lmax; l++) {
          const double ll = (double) l;

          // (2l+1)/(4 pi l (l+1)): Legendre norm x single spin-2 field
          const double prefactor =
            (2.0*ll + 1.0)/(4.0*M_PI*ll*(ll + 1.0)*(xmin[i] - xmax[i]));

          const double term_lm1 =
            (ll + 2.0/(2.0*ll + 1.0))*(Pmin[i][l - 1] - Pmax[i][l - 1]);
          const double term_l =
            (2.0 - ll)*(xmin[i]*Pmin[i][l] - xmax[i]*Pmax[i][l]);
          const double term_lp1 =
            2.0/(2.0*ll + 1.0)*(Pmin[i][l + 1] - Pmax[i][l + 1]);

          kernel[i][l] = prefactor*(term_lm1 + term_l - term_lp1);
        }
      }
    }

    free(P);

    cache_ntable[kind] = Ntable.random;
    ntheta_built[kind] = ntheta;
    lmax_built[kind]   = lmax;
  }
  return Pl[kind];
}



// ============================================================================
// [SECTION] NON-LIMBER w_cc AND w_cg (FFTLog WITH THE FKEM SPLIT)
// ============================================================================
//
// PHYSICAL DERIVATION & LOGIC FLOW (the C_cl_tomo / C_gs_tomo design of
// cosmo2D.c; Fang, Krause, Eifler & MacCrann 2020, arXiv 1911.11947)
//   1. Below limits.LMAX_NOLIMBER the Limber spectra of this file miss two
//      effects of the cluster and galaxy fields on large angular scales:
//      the exact projection (a spherical Bessel function j_l(k chi) in
//      each leg instead of Limber's single k = (l + 1/2)/f_K) and the
//      redshift-space distortions (the Kaiser term, -f d^2 j_l/dx^2, of
//      every leg). In the Cardinal setup of the lighthouse comparison the
//      two together move w_cg and w_cc of the 0.55-0.65 bin by 45% at
//      177 arcmin; the Limber-only data vector misses them.
//   2. Radial rows on the log-chi grid of C_cl_tomo (the grid in Mpc, the
//      rows' own chi in c/H0, as there), three slots each:
//        cluster row (cluster bin ni, richness nl):
//          [0] density        chi n_c(z) D(a) (H/H0) b_nl(a)
//          [1] RSD           -chi n_c(z) D(a) (H/H0) f(a)
//          [2] magnification  W_mag,c D(a) / (f_K (c/H0)^2)
//        lens row (lens bin ng, w_cg only): the rows of C_cl_tomo,
//          with gb1 for b, W_mag and gbmag for the magnification
//      n_c = nz_cluster (the radial kernel of every cluster spectrum),
//      b_nl = bcl_richness, D and f from growfac_all.
//   3. Phase 1 (cfftlog_ells_p1) transforms every active slot once;
//      phase 2 (cfftlog_ells_p2) gives the projected slots Fy at each
//      multipole of a block of 16. Per leg
//        F = Fy[0] + Fy[1] + C l(l+1) Fy[2]/y^2,
//      C = C_c (cluster.magnification) or gbmag of the lens bin, and
//        C^fft_l = (2/pi) dlnk sum_q F_1 F_2 k^3 P_lin(k, a_piv)/D(a_piv)^2,
//      with separable growth anchored at the mean redshift of the cluster
//      kernel, a_piv = 1/(1 + zbar_ni) (cluster_pivot_a).
//   4. FKEM split: C_l = C^fft_l + C^Limber_l(P_NL) - C^Limber_l(P_lin,sep).
//      The two Limber terms are this file's Limber spectra (density and
//      magnification, no RSD) with the nonlinear and with the same
//      separable linear spectrum, so the density and magnification parts
//      of C^fft cancel against C^Limber(P_lin,sep) at high l, and the RSD
//      of step 3 is the only RSD term (as in lighthouse, whose Limber
//      cluster spectra carry no RSD either).
//   5. Early exit per output row: at the last multipole of each block,
//      once |C_l/C^Limber_l(P_NL) - 1| < tol the row keeps the Limber
//      values from the next multipole on. A row that never converges
//      switches at LMAX_NOLIMBER. tol is the gg setting Ntable.NL_tol_gg
//      (cluster_nonlimber_overwrite); tol = 0 turns the exit off.
//   Every richness pair is computed from its own rows. Lighthouse instead
//   computes the first richness pair of each redshift bin and rescales it
//   by b(nl1) b(nl2)/b(0)^2 at the bin midpoint for the others
//   (Cell_memorized in clusters_DES_nonlimber.c), so its cross-richness
//   pairs differ from these by that approximation.

// next_fft_size (basics.c) rounds the FFTLog grid length below up to
// the next number whose only prime factors are 2, 3, 5 and 7, the
// sizes FFTW transforms fastest; the call site takes its even length
// from the sibling next_even_fft_size_radix7.


// ---------------------------------------------------------------------------
// The growth pivot is the mean redshift of the first populated richness
// bin. Volume kernels are independent of richness. An abundance kernel
// can be empty, in which case both its density and magnification vanish.
// ---------------------------------------------------------------------------
static void cluster_pivot_a(
    double* apiv  // out: growth-pivot scale factor a_piv of each
                  // cluster bin [zdist_nbin]
  )
{
  const int npts = 512;
  for (int ni = 0; ni < cluster.zdist_nbin; ni++) {
    const double z0 = cluster.zdist_z[RANGE_MIN][ni];
    const double z1 = cluster.zdist_z[RANGE_MAX][ni];
    const double dz = (z1 - z0)/(npts - 1);
    int nl = 0;
    if (CLUSTER_KERNEL_ABUNDANCE == cluster.kernel_mode) {
      // At the observer g is the integral of the tabulated n(z). Test
      // that integral, not whether the coarser pivot grid hit the support.
      while (nl < cluster.richness_nbin && 0.0 == g_cluster(1.0, ni, nl)) {
        nl++;
      }
      if (nl == cluster.richness_nbin) {
        // No row in this bin contributes. Keep the power reader in range.
        apiv[ni] = 1.0/(1.0 + 0.5*(z0 + z1));
        continue;
      }
    }
    double num = 0.0;
    double den = 0.0;
    for (int j = 0; j < npts; j++) {
      const double z = (npts - 1 == j) ? z1 : z0 + j*dz;
      const double w = ((0 == j || npts - 1 == j) ? 0.5 : 1.0)*
                       nz_cluster(z, ni, nl);
      num += w*z;
      den += w;
    }
    if (!(den > 0.0) || !isfinite(den) || !isfinite(num)) {
      log_fatal("cluster bin %d: invalid growth pivot integral", ni);
      exit(1);
    }
    apiv[ni] = 1.0/(1.0 + num/den);
  }
}


// ---------------------------------------------------------------------------
// Limber terms of the FKEM split (step 4) at the multipoles ells: the full
// model with P_NL (rows_nl) and with the separable linear spectrum of the
// FFTLog term (rows_lin), rows in the order of the statistic's Limber
// table. The nodes are those of the Limber path (with the magnification
// foreground when C_c != 0), so rows_nl equals the exact Limber values.
// ---------------------------------------------------------------------------
static void cluster_limber_split_rows(
    const int stat,       // CLUSTER_CC or CLUSTER_CG
    const double* ells,   // multipoles (length nell)
    const int nell,       // number of multipoles
    const double* apiv,   // growth pivot of each cluster bin
    double** rows_nl,     // out: Limber C_l with P_NL [nrows][nell]
    double** rows_lin     // out: Limber C_l with the separable linear
                          // spectrum of the FFTLog term [nrows][nell]
  )
{
  cluster_warmup();

  const int with_foreground = (0.0 != cluster.magnification);

  cosmo_nodes_cluster cn_all[cluster.zdist_nbin];
  const int npts_max = create_cosmo_nodes_cluster_all(
      cn_all, with_foreground, stat);

  double* ep_mag = (double*) malloc1d(nell);
  for (int i = 0; i < nell; i++) {
    ep_mag[i] = ell_prefactor_magnification(ells[i]);
  }

  if (CLUSTER_CC == stat) {
    C_cc_tomo_limber_work(cn_all, npts_max, ells, ep_mag, nell, NULL, rows_nl);
    C_cc_tomo_limber_work(cn_all, npts_max, ells, ep_mag, nell, apiv, rows_lin);
  }
  else {
    C_cg_tomo_limber_work(cn_all, npts_max, ells, ep_mag, nell, NULL, rows_nl);
    C_cg_tomo_limber_work(cn_all, npts_max, ells, ep_mag, nell, apiv, rows_lin);
  }

  free(ep_mag);
  free_cosmo_nodes_cluster_all(cn_all);
}


// ---------------------------------------------------------------------------
// The FFTLog machinery of the non-Limber cluster spectra (steps 2-5 of the
// section header) for one statistic, on blocks of 16 multipoles from 0 to
// LMAX_NOLIMBER - 1.
//
// Radial rows: cluster rows ni*richness_nbin + nl for every cluster bin and
// richness bin, then one lens row per lens bin (w_cg only; inactive for
// w_cc). Output rows follow the Limber tables: w_cc row
// ni*npairs_richness + n (richness pair n = (NL1_cc(n), NL2_cc(n))), w_cg
// row n*richness_nbin + nl (cg pair n = (ZC_cg(n), ZG_cg(n))).
//
// Cache invalidation: the chi grid, the work arrays and the FFTLog
// configuration rebuild on a grid change or when more radial rows are
// needed. Only cg uses the extra galaxy rows. The smaller cc calculation
// reuses the first rows without changing their strides. Kernels and
// transforms are recomputed on every call.
//
// Parameters:
//   stat - CLUSTER_CC or CLUSTER_CG
//   Cl   - out [nrows][LMAX_NOLIMBER]: the non-Limber C_l at the multipoles
//          a row reached before converging (the others are not written)
//   LMAX - out [nrows]: the first multipole at which the row takes the
//          Limber values (LMAX_NOLIMBER if it never converged)
//   tol  - early-exit tolerance (step 5); tol <= 0 runs every block
// ---------------------------------------------------------------------------
static void C_cluster_nonlimber_core(
    const int stat,       // CLUSTER_CC or CLUSTER_CG
    double** Cl,          // out: non-Limber C_l [nrows][LMAX_NOLIMBER]
    int* LMAX,            // out: first multipole of the Limber values,
                          // per row [nrows]
    const double tol      // early-exit tolerance
  )
{
  static uint64_t cache_ntable = 0;
  static int nrad_cap = 0;
  static int nchi_built = 0;
  static int LNL_built = 0;
  static double* x = NULL;
  static double*** fx = NULL;
  static double*** y = NULL;
  static double** y_rows = NULL;
  static double** y_pool = NULL;
  static double**** Fy = NULL;
  static double**** Fy_pool = NULL;
  static cfftlog_config cfg[3];

  const int nbin_richness = cluster.richness_nbin;
  const int nbin_cluster  = cluster.zdist_nbin;
  const int with_lens     = (CLUSTER_CG == stat);
  const int nlens         = with_lens ? redshift.clustering_nbin : 0;
  const int ncluster_row  = nbin_cluster*nbin_richness;
  const int nrad          = ncluster_row + nlens;
  const int SIZE2         = 3;
  const int nchi          = Ntable.NL_Nchi;
  const int LNL           = limits.LMAX_NOLIMBER;
  const int BLOCK         = 16;
  const double C_c        = cluster.magnification;
  if (nchi < 2 || LNL < 1) {
    log_fatal("invalid cluster non-Limber grid: NL_Nchi=%d, LMAX_NOLIMBER=%d",
      nchi, LNL);
    exit(1);
  }

  const int npairs_cc = cc_richness_npairs();
  const int nrows = (CLUSTER_CC == stat) ?
    cluster.cc_npowerspectra*npairs_cc :
    cluster.cg_npowerspectra*nbin_richness;

  // --- 1. GEOMETRY: chi grid, work arrays, FFTLog configuration ---
  if (NULL == x || NULL == y || NULL == y_rows || NULL == y_pool
      || NULL == Fy || NULL == Fy_pool
      || fdiff2(cache_ntable, Ntable.random) ||
      nrad > nrad_cap ||
      nchi != nchi_built ||
      LNL != LNL_built)
  {
    if (NULL != x) {
      free(x);
    }
    x = (double*) malloc1d(nchi);
    if (NULL != fx) {
      free(fx);
    }
    fx = (double***) malloc3d(nrad, SIZE2, nchi);
    if (NULL != y) {
      free(y);
    }
    if (NULL != y_rows) {
      free(y_rows);
    }
    if (NULL != y_pool) {
      free(y_pool);
    }
    y_rows = (double**) malloc1d_generic(LNL, sizeof(*y_rows));
    y_pool = (double**) malloc2d(BLOCK, nchi);
    y = (double***) malloc1d_generic(nrad, sizeof(*y));
    for (int r = 0; r < nrad; r++) {
      y[r] = y_rows;
    }
    if (NULL != Fy) {
      free(Fy);
    }
    if (NULL != Fy_pool) {
      free(Fy_pool);
    }
    Fy_pool = (double****) malloc4d(nrad, SIZE2, BLOCK, nchi);
    Fy = (double****) malloc3d_ptr(nrad, SIZE2, LNL);
    // the three configurations of C_cl_tomo (density, RSD, magnification),
    // so the FFTW plans cached in cfftlog_ells_p1/p2 serve both files; the
    // guard band N_pad scales with nchi (see C_cl_tomo_core)
    cfg[0].nu = 1.;
    cfg[0].c_window_width = 0.25;
    cfg[0].derivative = 0;
    cfg[0].N_pad = (long) ceil(200.0*nchi/512.0);
    cfg[1].nu = 1.01;
    cfg[1].c_window_width = 0.25;
    cfg[1].derivative = 2;
    cfg[1].N_pad = (long) ceil(500.0*nchi/512.0);
    cfg[2].nu = 1.;
    cfg[2].c_window_width = 0.25;
    cfg[2].derivative = 0;
    cfg[2].N_pad = (long) ceil(500.0*nchi/512.0);
    cache_ntable = Ntable.random;
    nrad_cap = nrad;
    nchi_built = nchi;
    LNL_built = LNL;
  }

  // Chi in Mpc (real_coverH0 = c/H0 in Mpc): the z = 0.002..NL_zmax
  // window shared with C_cl_tomo. The endpoint is independent of nchi;
  // its setter changes Ntable.random so these grids and outputs rebuild.
  const double real_coverH0 = cosmology.coverH0/cosmology.h0;
  const double chi_min = chi(1./(1.0 + 0.002))*real_coverH0;
  const double chi_max = chi(1./(1.0 + Ntable.NL_zmax))*real_coverH0;
  if (!(chi_max > chi_min)) {
    log_fatal("invalid cluster non-Limber chi range: chi_min=%g, chi_max=%g",
      chi_min, chi_max);
    exit(1);
  }
  const double dlnchi  = log(chi_max/chi_min)/((double) nchi - 1.0);
  const double dlnk    = dlnchi;

  // --- 2. WARM-UP (single-threaded): every lazily built table read below ---
  cluster_warmup();
  {
    const double chi_c = chi_min/real_coverH0;
    const double a = a_chi(chi_c);
    const double z = 1./a - 1.;
    (void) growfac_all(a);
    (void) hoverh0(a);
    (void) nz_cluster(z, 0, 0);
    (void) bcl_richness(a, 0);
    if (0.0 != C_c) {
      (void) W_mag_cluster(a, chi_c, 0, 0);
    }
    for (int ng = 0; ng < nlens; ng++) {
      (void) nz_lens_photoz(z, ng);
      (void) W_mag(a, chi_c, ng);
      (void) gb1(z, ng);
      (void) gbmag(0., ng);
    }
    (void) p_lin(0.1, 1.0);
  }

  // --- 3. OUTPUT ROWS: their radial rows, magnification coefficients and
  //        cluster bin (read once, outside the parallel regions) ---
  int row_r1[nrows];
  int row_r2[nrows];
  int row_ni[nrows];
  double row_c1[nrows];
  double row_c2[nrows];
  for (int row = 0; row < nrows; row++) {
    if (CLUSTER_CC == stat) {
      const int ni = row/npairs_cc;
      const int n  = row - ni*npairs_cc;
      row_ni[row] = ni;
      row_r1[row] = ni*nbin_richness + NL1_cc(n);
      row_r2[row] = ni*nbin_richness + NL2_cc(n);
      row_c1[row] = C_c;
      row_c2[row] = C_c;
    }
    else {
      const int n  = row/nbin_richness;
      const int nl = row - n*nbin_richness;
      const int ni = ZC_cg(n);
      const int ng = ZG_cg(n);
      row_ni[row] = ni;
      row_r1[row] = ni*nbin_richness + nl;
      row_r2[row] = ncluster_row + ng;
      row_c1[row] = C_c;
      row_c2[row] = gbmag(0., ng); // per lens bin (BMAG_PER_BIN)
    }
  }

  // --- 4. GROWTH PIVOTS AND THE LIMBER TERMS OF THE SPLIT ---
  double apiv[nbin_cluster];
  double invgf2piv[nbin_cluster];
  cluster_pivot_a(apiv);
  for (int ni = 0; ni < nbin_cluster; ni++) {
    const double gfp = growfac(apiv[ni]);
    invgf2piv[ni] = 1.0/(gfp*gfp);
  }

  double* lx = (double*) malloc1d(LNL);
  for (int l = 0; l < LNL; l++) {
    lx[l] = (double) l;
  }
  double** CLnl  = (double**) malloc2d(nrows, LNL);
  double** CLlin = (double**) malloc2d(nrows, LNL);
  cluster_limber_split_rows(stat, lx, LNL, apiv, CLnl, CLlin);
  free(lx);

  // --- 5. RADIAL ROWS ON THE CHI GRID (step 2 of the section header) ---
  double zlo[nlens > 0 ? nlens : 1]; // the Limber lens range of C_cl_tomo
  double zhi[nlens > 0 ? nlens : 1];
  for (int ng = 0; ng < nlens; ng++) {
    zlo[ng] = 1./amax_lens(ng) - 1.;
    zhi[ng] = 1./amin_lens(ng) - 1.;
  }
  if (1 == with_lens) {
    // the lens row carries b1 and f, no selection term (gsel, bias.c)
    selection_unsupported("the non-Limber cluster-galaxy spectra");
  }

  #pragma omp parallel for schedule(static)
  for (int j = 0; j < nchi; j++) {
    x[j] = chi_min*exp(dlnchi*j);
    const double chi_c = x[j]/real_coverH0;
    const double a  = a_chi(chi_c);
    const double z  = 1./a - 1.;
    const double fK = chi_c;
    const double h  = hoverh0(a);
    const struct growths g = growfac_all(a);
    const double D = g.D;
    const double f = g.f;

    for (int ni = 0; ni < nbin_cluster; ni++) {
      for (int nl = 0; nl < nbin_richness; nl++) {
        const int r = ni*nbin_richness + nl;
        const double nc = nz_cluster(z, ni, nl);
        const double b  = (nc > 0.0) ? bcl_richness(a, nl) : 0.0;
        fx[r][0][j] =  chi_c*nc*D*h*b;
        fx[r][1][j] = -chi_c*nc*D*h*f;
        fx[r][2][j] = (0.0 != C_c) ?
          (W_mag_cluster(a, fK, ni, nl)/fK/(real_coverH0*real_coverH0))*D : 0.0;
      }
    }
    for (int ng = 0; ng < nlens; ng++) {
      const int r = ncluster_row + ng;
      if (0 == with_lens || z < zlo[ng] || z > zhi[ng]) {
        fx[r][0][j] = 0.;
        fx[r][1][j] = 0.;
        fx[r][2][j] = 0.;
      }
      else {
        const double pf = nz_lens_photoz(z, ng);
        fx[r][0][j] =  chi_c*pf*D*h*gb1(z, ng);
        fx[r][1][j] = -chi_c*pf*D*h*f;
        fx[r][2][j] = (W_mag(a, fK, ng)/fK/(real_coverH0*real_coverH0))*D;
      }
    }
  }

  // --- 6. PHASE 1: forward transforms of the active slots ---
  int** active = (int**) malloc2d_int(nrad, SIZE2);
  for (int r = 0; r < ncluster_row; r++) {
    active[r][0] = 1;
    active[r][1] = 1;
    active[r][2] = (0.0 != C_c) ? 1 : 0;
  }
  for (int ng = 0; ng < nlens; ng++) {
    const int r = ncluster_row + ng;
    active[r][0] = with_lens;
    active[r][1] = with_lens;
    active[r][2] = (1 == with_lens && 0.0 != gbmag(0., ng)) ? 1 : 0;
  }

  int Nmax = 0;
  int N[SIZE2][3];
  for (int s = 0; s < SIZE2; s++) {
    N[s][0] = cfg[s].N_pad;
    N[s][1] = nchi;
    // The 2L keeps the request arithmetic in long: N[s][0] and
    // N[s][1] are int, and an int product would overflow - undefined
    // behavior - before the widening assignment and before the
    // INT_MAX guard below could run.
    long raw = 2L*N[s][0] + N[s][1];
    // Even FFT-friendly size (prime factors 2, 3, 5 and 7 only); the
    // selection story lives with next_even_fft_size_radix7 in
    // basics.c. The selected length must fit the int slot N[s][2], so
    // reject a size beyond INT_MAX instead of truncating it in the
    // cast.
    long nfft = next_even_fft_size_radix7(raw);
    if (nfft > INT_MAX) {
      log_fatal("C_cluster_nonlimber_core: even FFT length %ld exceeds "
                "INT_MAX", nfft);
      exit(1);
    }
    N[s][2] = (int) nfft;
    if (N[s][2] > Nmax) {
      Nmax = N[s][2];
    }
  }

  fftw_complex** toutfwd =
    (fftw_complex**) malloc2d_fftwc(nrad*SIZE2, Nmax/2 + 1);
  double** eta_m = (double**) malloc2d(SIZE2, Nmax/2 + 1);

  cfftlog_ells_p1((double* const) x,
                  (double* const* const* const) fx,
                  nchi,
                  cfg,
                  (fftw_complex* const* const) toutfwd,
                  (double* const* const) eta_m,
                  N,
                  Nmax,
                  (const int* const* const) active,
                  nrad,
                  SIZE2);

  // --- 7. PHASE 2 AND THE ASSEMBLY, BLOCK BY BLOCK ---
  double*** PK  = (double***) malloc3d(nbin_cluster, BLOCK, nchi);
  double**  IY2 = (double**) malloc2d(BLOCK, nchi);
  int converged[nrows];
  int row_done[nrad];
  for (int row = 0; row < nrows; row++) {
    converged[row] = 0;
    LMAX[row] = LNL;
  }

  int all_done = 0;
  for (int ks = 0; ks < LNL && 0 == all_done; ks += BLOCK) {
    const int ke = (ks + BLOCK < LNL) ? ks + BLOCK : LNL;

    // a radial row is transformed while one output row still needs it
    for (int r = 0; r < nrad; r++) {
      row_done[r] = 1;
    }
    for (int row = 0; row < nrows; row++) {
      if (0 == converged[row]) {
        row_done[row_r1[row]] = 0;
        row_done[row_r2[row]] = 0;
      }
    }

    // p2 indexes absolute multipoles; only this block owns data rows.
    // Every radial row aliases the one reciprocal y grid, so p2 fills it
    // once. Fy has separate radial and component rows in a bounded pool.
    for (int ell = ks; ell < ke; ell++) {
      y_rows[ell] = y_pool[ell - ks];
    }
    for (int r = 0; r < nrad; r++) {
      for (int component = 0; component < SIZE2; component++) {
        for (int ell = ks; ell < ke; ell++) {
          Fy[r][component][ell] = Fy_pool[r][component][ell - ks];
        }
      }
    }

    cfftlog_ells_p2((double* const) x,
                    nchi,
                    cfg,
                    LNL,
                    (double* const* const* const) y,
                    (double* const* const* const* const) Fy,
                    (fftw_complex* const* const) toutfwd,
                    (double* const* const) eta_m,
                    N,
                    Nmax,
                    ks,
                    ke,
                    row_done,
                    (const int* const* const) active,
                    nrad,
                    SIZE2);

    // All radial rows read the same reciprocal grid, filled once by p2.
    #pragma omp parallel for collapse(2) schedule(static)
    for (int ell = ks; ell < ke; ell++) {
      for (int q = 0; q < nchi; q++) {
        const double ty = y[0][ell][q];
        IY2[ell - ks][q] = 1.0/(ty*ty);
      }
    }
    #pragma omp parallel for collapse(3) schedule(static)
    for (int ni = 0; ni < nbin_cluster; ni++) {
      for (int ell = ks; ell < ke; ell++) {
        for (int q = 0; q < nchi; q++) {
          const double k1cH0 = y[0][ell][q]*real_coverH0;
          PK[ni][ell - ks][q] = (k1cH0*k1cH0*k1cH0)*
                              p_lin(k1cH0, apiv[ni])*invgf2piv[ni];
        }
      }
    }

    #pragma omp parallel for collapse(2) schedule(static)
    for (int row = 0; row < nrows; row++) {
      for (int ell = ks; ell < ke; ell++) {
        if (1 == converged[row]) {
          continue;
        }
        const int r1 = row_r1[row];
        const int r2 = row_r2[row];
        const double lp = ell*(ell + 1.);
        const double m1 = row_c1[row]*lp;
        const double m2 = row_c2[row]*lp;
        const double* restrict d1  = Fy[r1][0][ell];
        const double* restrict v1  = Fy[r1][1][ell];
        const double* restrict g1  = Fy[r1][2][ell];
        const double* restrict d2  = Fy[r2][0][ell];
        const double* restrict v2  = Fy[r2][1][ell];
        const double* restrict g2  = Fy[r2][2][ell];
        const double* restrict pk  = PK[row_ni[row]][ell - ks];
        const double* restrict iy2 = IY2[ell - ks];
        // scalar: F1=d1[q]+v1[q]+(m1*g1[q])*iy2[q], and likewise F2;
        // sum += (F1*F2)*pk[q] for q=0..nchi-1.
        // Lane j owns reciprocal-grid sample q+j. Complete groups end
        // at nchi-4; the scalar tail below finishes the last nchi%4.
        // Start one partial sum for each lane.
        v4d sums = simde_mm256_setzero_pd();
        // Repeat the first tracer's angular coefficient for all four nodes.
        const v4d first = simde_mm256_set1_pd(m1);
        // Repeat the second tracer's coefficient at the same multipole.
        const v4d second = simde_mm256_set1_pd(m2);
        int q = 0;
        for (; q <= nchi-4; q += 4) {
          // Read four 1/y^2 values from the shared reciprocal grid.
          const v4d scale = cluster_row4(iy2, q);
          // Assemble the first density, velocity and lensing transfer.
          const v4d F1 = cluster_radial_leg4(d1, v1, g1, first, scale, q);
          // Assemble the second transfer at the same four samples.
          const v4d F2 = cluster_radial_leg4(d2, v2, g2, second, scale, q);
          // Correlate the two transfers at each wave number.
          const v4d pair = simde_mm256_mul_pd(F1, F2);
          // Read the four linear-power samples.
          const v4d vpk = cluster_row4(pk, q);
          // Include power at each reciprocal-grid sample.
          const v4d term = simde_mm256_mul_pd(pair, vpk);
          // Accumulate the weighted modes in their respective lanes.
          sums = simde_mm256_add_pd(sums, term);
        }
        // Combine the four streams before the scalar tail.
        double sum = cosmo_hsum4(sums);
        for (; q < nchi; q++) {
          const double F1 = d1[q] + v1[q] + m1*g1[q]*iy2[q];
          const double F2 = d2[q] + v2[q] + m2*g2[q]*iy2[q];
          sum += F1*F2*pk[q];
        }
        Cl[row][ell] = sum*dlnk*2./M_PI + CLnl[row][ell] - CLlin[row][ell];
      }
    }

    // early exit (step 5), at the block's last multipole
    for (int row = 0; row < nrows; row++) {
      if (1 == converged[row]) {
        continue;
      }
      const int L = ke - 1;
      const double denom = CLnl[row][L];
      if (fabs(denom) > 1e-300) {
        const double dev = Cl[row][L]/denom - 1.0;
        if (tol > 0.0 && isfinite(dev) && fabs(dev) < tol) {
          converged[row] = 1;
          LMAX[row] = ke;
        }
      }
    }
    all_done = 1;
    for (int row = 0; row < nrows; row++) {
      if (0 == converged[row]) {
        all_done = 0;
      }
    }
  }

  // --- 8. RELEASE ---
  free(active);
  free(toutfwd);
  free(eta_m);
  free(PK);
  free(IY2);
  free(CLnl);
  free(CLlin);
}


// ---------------------------------------------------------------------------
// Non-Limber hook of real_space_cluster_update: on entry Cl holds the Limber
// C_l of every row at every multipole; each row's multipoles 1 .. LMAX - 1
// below its freeze point are replaced by the non-Limber values.
//
// Early-exit tolerance. The tolerance is Ntable.NL_tol_gg, the gg
// setting of init_nonlimber_tolerance (yaml nonlimber_tolerance_gg,
// default 0.002), read as given: the accuracy-boost division of the
// galaxy spectra does not apply here. A row freezes at the first block
// end where its non-Limber C_l differs from the Limber C_l by less than
// this relative tolerance, and keeps the Limber values from there on.
//
// Why it is a setting: the freeze multipole is an integer that moves
// with the parameters. If two points of a Fisher finite-difference
// stencil freeze at different multipoles, the derivative sees a jump
// that is not physical, and the Fisher matrix reads it as information.
// A tolerance of 0 turns the early exit off, so every stencil point uses
// the same multipole range: non-Limber everywhere below the cap.
// ---------------------------------------------------------------------------
static void cluster_nonlimber_overwrite(
    const int stat,  // CLUSTER_CC or CLUSTER_CG
    double** Cl,     // in/out [nrows][Ntable.LMAX]
    const int nrows  // rows of the statistic
  )
{
  const double tolerance = Ntable.NL_tol_gg;
  const int LNL = limits.LMAX_NOLIMBER;
  if (LNL < 1) {
    log_fatal("LMAX_NOLIMBER = %d must be positive", LNL);
    exit(1);
  }
  double** Cnl = (double**) malloc2d(nrows, LNL);
  int LMAX[nrows];

  C_cluster_nonlimber_core(stat, Cnl, LMAX, tolerance);

  for (int row = 0; row < nrows; row++) {
    const int lend = (LMAX[row] < Ntable.LMAX) ? LMAX[row] : Ntable.LMAX;
    for (int l = 1; l < lend; l++) {
      Cl[row][l] = Cnl[row][l];
    }
  }
  free(Cnl);
}

static void cc_nonlimber_rows(
    double** Cl,     // cluster auto and cross spectra to update
    const int nrows  // number of cluster pair rows
  )
{
  cluster_nonlimber_overwrite(CLUSTER_CC, Cl, nrows);
}

static void cg_nonlimber_rows(
    double** Cl,     // cluster-galaxy spectra to update
    const int nrows  // number of cluster-galaxy pair rows
  )
{
  cluster_nonlimber_overwrite(CLUSTER_CG, Cl, nrows);
}



// ============================================================================
// [SECTION] REAL SPACE: gamma_t OF CLUSTERS, w_cc, w_cg
// ============================================================================
//
// One cached block per statistic: w_vec[row][theta] for every row of the
// statistic's Limber block. The C_l of a row at every integer l < LMAX:
//
//   l = 0                      : 0 (no monopole)
//   l = 1 .. LMIN_tab - 1      : exact Limber batch at each integer l
//   l = LMIN_tab .. LMAX - 1   : the cached log-l table, read with
//                                limber_fill_interp (cosmo2D.c)
//
// then one Legendre sum per (row, theta bin). The table's first node sits
// exactly at LMIN_tab, so the two C_l pieces join without a step.

typedef struct
{
  double** Cl;       // [nrows][LMAX]: C_l at every integer l
  double* w_vec;     // [nrows][Ntheta]: the real-space block
  double* lnell;     // [LMAX + 1]: ln l, read by limber_fill_interp
  int nrows;         // spectra before applying the mask
  int ntheta;        // angular bins per spectrum
  int lmax;          // exclusive multipole limit
  int lmin_tab;      // first multipole interpolated from the Limber table
  int dense_nodes;   // input grid sizes for Limber interpolation
  int coarse_nodes;
  uint64_t cache_ntable;              // Ntable.random of the allocation
  uint64_t cache[CLUSTER_NKEYS_MAX];  // keys of the values
} real_space_cluster;


// Non-Limber hook of real_space_cluster_update: replaces the low multipoles
// of every row (cc_nonlimber_rows, cg_nonlimber_rows)
typedef void (*nonlimber_rows)(double** Cl, const int nrows);

// ---------------------------------------------------------------------------
// Bring a real-space block up to date.
//
//   1. GEOMETRY (Ntable.random, Ntheta, LMAX, block size): allocate.
//   2. VALUES (the statistic's keys): C_l at every integer l (exact batch
//      below the table, table fill above); with a non-Limber hook, the
//      multipoles below each row's freeze point are then replaced by the
//      non-Limber values; then the Legendre sums, collapse(2) over
//      4 x 4 (row, theta) tiles with a vectorized sum over l.
//
// Thread safety: call outside parallel regions.
// ---------------------------------------------------------------------------
static void real_space_cluster_update(
    real_space_cluster* R,          // the statistic's static block
    const int nrows,                // rows of the statistic's block
    const int spin,                 // 0 (w) or 2 (gamma_t)
    const uint64_t* keys,           // the statistic's current keys
    const int nkeys,                // number of keys
    limber_table_getter get_table,  // the statistic's cached l table
    limber_batch_rows batch_rows,   // the statistic's exact Limber batch
    nonlimber_rows nonlimber        // NULL: Limber at every l
  )
{
  int refill = 0;

  // --- 1. GEOMETRY ---
  if (nrows <= 0 || Ntable.Ntheta <= 0 ||
      nrows > INT_MAX/Ntable.Ntheta) {
    log_fatal("invalid cluster real-space size: nrows=%d, Ntheta=%d",
      nrows, Ntable.Ntheta);
    exit(1);
  }
  if (NULL == R->Cl ||
      fdiff2(R->cache_ntable, Ntable.random) ||
      nrows != R->nrows ||
      Ntable.Ntheta != R->ntheta ||
      Ntable.LMAX != R->lmax ||
      limits.LMIN_tab != R->lmin_tab ||
      Ntable.N_ell[NODES_DENSE] != R->dense_nodes ||
      Ntable.N_ell[NODES_COARSE] != R->coarse_nodes)
  {
    if (Ntable.LMAX < 2 || Ntable.LMAX == INT_MAX ||
        Ntable.LMAX <= limits.LMIN_tab) {
      log_fatal("invalid cluster LMAX = %d, LMIN_tab = %d",
        Ntable.LMAX, limits.LMIN_tab);
      exit(1);
    }
    if (NULL != R->Cl) {
      free(R->Cl);
    }
    if (NULL != R->w_vec) {
      free(R->w_vec);
    }
    if (NULL != R->lnell) {
      free(R->lnell);
    }

    R->nrows  = nrows;
    R->ntheta = Ntable.Ntheta;
    R->lmax   = Ntable.LMAX;
    R->lmin_tab = limits.LMIN_tab;
    R->dense_nodes = Ntable.N_ell[NODES_DENSE];
    R->coarse_nodes = Ntable.N_ell[NODES_COARSE];

    R->lnell = (double*) malloc1d(Ntable.LMAX + 1);
    R->lnell[0] = 0.0; // never read (the fill starts at l >= 1)
    for (int l = 1; l <= Ntable.LMAX; l++) {
      R->lnell[l] = log((double) l);
    }

    R->Cl = (double**) malloc2d(nrows, Ntable.LMAX);
    zero2d(R->Cl, nrows, Ntable.LMAX);

    R->w_vec = (double*) calloc1d(nrows*Ntable.Ntheta);

    R->cache_ntable = Ntable.random;
    refill = 1;
  }

  // --- 2. VALUES ---
  if (1 == refill || keys_changed(R->cache, keys, nkeys)) {
    double** Pl = legendre_kernel_cluster(spin);
    const limber_table_cluster* T = get_table();

    const int lmax = Ntable.LMAX;

    // first multipole read from the table
    int l_table_min = limits.LMIN_tab;
    if (l_table_min < 1) {
      l_table_min = 1;
    }

    // l = 0: no monopole
    for (int row = 0; row < nrows; row++) {
      R->Cl[row][0] = 0.0;
    }

    // l = 1 .. l_table_min - 1: exact Limber quadrature at each integer l
    const int nexact = l_table_min - 1;
    if (nexact > 0) {
      double* ells = (double*) malloc1d(nexact);
      for (int i = 0; i < nexact; i++) {
        ells[i] = (double) (i + 1);
      }
      double** exact = (double**) malloc2d(nrows, nexact);

      batch_rows(ells, nexact, exact);

      for (int row = 0; row < nrows; row++) {
        for (int i = 0; i < nexact; i++) {
          R->Cl[row][i + 1] = exact[row][i];
        }
      }
      free(exact);
      free(ells);
    }

    // l = l_table_min .. LMAX - 1: the log-l table, read at every integer
    #pragma omp parallel for schedule(static)
    for (int row = 0; row < nrows; row++) {
      const double* tab[1] = { T->tab[row] };
      double* dst[1]       = { R->Cl[row] };
      limber_fill_interp(1, tab, dst, l_table_min, lmax, R->lnell,
        T->lim[0], 1.0/T->lim[2], T->nell);
    }

    if (NULL != nonlimber) {
      nonlimber(R->Cl, nrows);
    }

    legendre_sums(nrows, Ntable.Ntheta, 1, lmax, Pl, R->Cl, R->w_vec);

    keys_stamp(R->cache, keys, nkeys);
  }
}


// ---------------------------------------------------------------------------
// Cluster tangential shear gamma_t(theta_nt) of richness bin nl, cluster
// bin ni and source bin ns: full-sky, bin-averaged spin-2 Legendre sum of
// C_cs (eq 12). This is gamma_t before the Y transform (eq 15), the
// selection bias (eq 23) and the shear calibration (1 + m): the interface
// applies all three on the data vector. It is computed at every theta bin
// regardless of the mask, because the Y transform mixes neighbouring bins.
//
// Returns: gamma_t; 0 for a (ni, ns) outside the cs pair list.
// ---------------------------------------------------------------------------
double w_gammat_cluster_tomo(
    const int nt,  // theta bin
    const int nl,  // richness bin
    const int ni,  // cluster redshift bin
    const int ns   // source redshift bin
  )
{
  cluster_pair_maps_update();
  static real_space_cluster block;

  // Validation: cluster, richness and source bins and the cs pairs set,
  // and an alignment model that cluster lensing can represent.
  validate_cs_state();
  // Validation: angular bins set and nt in range.
  {
    if (Ntable.Ntheta <= 0) {
      log_fatal("Ntable.Ntheta not initialized");
      exit(1);
    }
    if (nt < 0 || nt > Ntable.Ntheta - 1) {
      log_fatal("error in selecting bin number nt = %d (max %d)",
        nt, Ntable.Ntheta);
      exit(1);
    }
  }

  if (nl < 0 || nl > cluster.richness_nbin - 1 ||
      ni < 0 || ni > cluster.zdist_nbin - 1 ||
      ns < 0 || ns > redshift.shear_nbin - 1)
  {
    log_fatal("error in selecting bin number (nl, ni, ns) = (%d, %d, %d)",
      nl, ni, ns);
    exit(1);
  }

  uint64_t keys[CLUSTER_NKEYS_MAX];
  const int nkeys = cluster_keys_cs(keys);

  const int nrows = cluster.cs_npowerspectra*cluster.richness_nbin;
  const int spin  = 2;

  real_space_cluster_update(&block, nrows, spin, keys, nkeys,
    C_cs_tomo_limber_table, C_cs_tomo_limber_batch_rows, NULL);

  const int n = N_cs(ni, ns);
  if (n < 0) {
    return 0.0;
  }
  const int row = n*cluster.richness_nbin + nl;
  return block.w_vec[row*Ntable.Ntheta + nt];
}


// ---------------------------------------------------------------------------
// Cluster-cluster angular correlation w_cc(theta_nt) of richness bins
// (nl1, nl2) in cluster bin ni: full-sky, bin-averaged spin-0 Legendre sum
// of C_cc (eq 11), before the selection bias (the interface multiplies by
// its square, eq 23). limber = 0 replaces the multipoles below
// LMAX_NOLIMBER by the non-Limber spectra with RSD (section NON-LIMBER).
// ---------------------------------------------------------------------------
double w_cc_tomo(
    const int nt,     // theta bin
    const int nl1,    // first richness bin
    const int nl2,    // second richness bin
    const int ni,     // cluster redshift bin (0 .. cc_npowerspectra-1)
    const int limber  // 1: Limber; 0: non-Limber below LMAX_NOLIMBER
  )
{
  cluster_pair_maps_update();
  static real_space_cluster block;

  if (1 != limber && 0 != limber) {
    log_fatal("w_cc_tomo: limber = %d must be 0 or 1", limber);
    exit(1);
  }

  // Validation: cluster and richness bins set, and one auto pair per
  // cluster bin at most (0 < cc_npowerspectra <= zdist_nbin).
  validate_cc_state();
  // Validation: angular bins set and nt in range.
  {
    if (Ntable.Ntheta <= 0) {
      log_fatal("Ntable.Ntheta not initialized");
      exit(1);
    }
    if (nt < 0 || nt > Ntable.Ntheta - 1) {
      log_fatal("error in selecting bin number nt = %d (max %d)",
        nt, Ntable.Ntheta);
      exit(1);
    }
  }

  if (nl1 < 0 || nl1 > cluster.richness_nbin - 1 ||
      nl2 < 0 || nl2 > cluster.richness_nbin - 1 ||
      ni < 0 || ni > cluster.cc_npowerspectra - 1)
  {
    log_fatal("error in selecting bin number (nl1, nl2, ni) = (%d, %d, %d)",
      nl1, nl2, ni);
    exit(1);
  }

  uint64_t keys[CLUSTER_NKEYS_MAX];
  int nkeys = cluster_keys_cc(keys);
  keys[nkeys++] = (uint64_t) limber; // the block holds one projection
  keys[nkeys++] = (uint64_t) (0 == limber ? limits.LMAX_NOLIMBER : 0);
  // the non-Limber rows depend on the early-exit tolerance; a Limber
  // block does not, so it keys 0 and survives a tolerance change
  keys[nkeys++] = double_bits_key(0 == limber ? Ntable.NL_tol_gg : 0.0);

  const int nrows = cluster.cc_npowerspectra*cc_richness_npairs();
  const int spin  = 0;

  real_space_cluster_update(&block, nrows, spin, keys, nkeys,
    C_cc_tomo_limber_table, C_cc_tomo_limber_batch_rows,
    (0 == limber) ? cc_nonlimber_rows : NULL);

  const int row = cc_row(nl1, nl2, ni);
  return block.w_vec[row*Ntable.Ntheta + nt];
}


// ---------------------------------------------------------------------------
// Cluster-galaxy angular correlation w_cg(theta_nt) of richness bin nl,
// cluster bin ni and lens bin ng: full-sky, bin-averaged spin-0 Legendre
// sum of C_cg (eq 11), before the selection bias (the interface, eq 23).
// limber = 0 replaces the multipoles below LMAX_NOLIMBER by the non-Limber
// spectra with RSD (section NON-LIMBER).
//
// Returns: w_cg; 0 for a (ni, ng) outside the cg pair list.
// ---------------------------------------------------------------------------
double w_cg_tomo(
    const int nt,     // theta bin
    const int nl,     // richness bin
    const int ni,     // cluster redshift bin
    const int ng,     // lens (galaxy) redshift bin
    const int limber  // 1: Limber; 0: non-Limber below LMAX_NOLIMBER
  )
{
  cluster_pair_maps_update();
  static real_space_cluster block;

  if (1 != limber && 0 != limber) {
    log_fatal("w_cg_tomo: limber = %d must be 0 or 1", limber);
    exit(1);
  }

  // Validation: cluster, richness and lens bins and the cg pairs set;
  // the galaxy leg has no selection term (selection_unsupported).
  validate_cg_state();
  // Validation: angular bins set and nt in range.
  {
    if (Ntable.Ntheta <= 0) {
      log_fatal("Ntable.Ntheta not initialized");
      exit(1);
    }
    if (nt < 0 || nt > Ntable.Ntheta - 1) {
      log_fatal("error in selecting bin number nt = %d (max %d)",
        nt, Ntable.Ntheta);
      exit(1);
    }
  }

  if (nl < 0 || nl > cluster.richness_nbin - 1 ||
      ni < 0 || ni > cluster.zdist_nbin - 1 ||
      ng < 0 || ng > redshift.clustering_nbin - 1)
  {
    log_fatal("error in selecting bin number (nl, ni, ng) = (%d, %d, %d)",
      nl, ni, ng);
    exit(1);
  }

  uint64_t keys[CLUSTER_NKEYS_MAX];
  int nkeys = cluster_keys_cg(keys);
  keys[nkeys++] = (uint64_t) limber; // the block holds one projection
  keys[nkeys++] = (uint64_t) (0 == limber ? limits.LMAX_NOLIMBER : 0);
  // the early-exit tolerance, as in w_cc_tomo (0 for a Limber block)
  keys[nkeys++] = double_bits_key(0 == limber ? Ntable.NL_tol_gg : 0.0);

  const int nrows = cluster.cg_npowerspectra*cluster.richness_nbin;
  const int spin  = 0;

  real_space_cluster_update(&block, nrows, spin, keys, nkeys,
    C_cg_tomo_limber_table, C_cg_tomo_limber_batch_rows,
    (0 == limber) ? cg_nonlimber_rows : NULL);

  const int n = N_cg(ni, ng);
  if (n < 0) {
    return 0.0;
  }
  const int row = n*cluster.richness_nbin + nl;
  return block.w_vec[row*Ntable.Ntheta + nt];
}



// ============================================================================
// [SECTION] CLUSTER NUMBER COUNTS
// ============================================================================
//
// PHYSICAL DERIVATION & LOGIC FLOW (2503.13631 eq 16)
//   1. Comoving volume per unit redshift and solid angle (flat):
//        dV/dz dOmega = f_K(chi)^2 / (H/H0)            [(c/H0)^3 / sr]
//   2. Clusters of richness bin nl per unit volume at true redshift z:
//        n_nl(z) = int dlnM (dn/dlnM) P(nl|M, z)       (ncl_richness)
//   3. Probability that such a cluster lands in redshift bin ni:
//        <phi_ni|z>                                     (phi_cluster)
//   4. N_{ni, nl} = int dz Omega_s(z) [dV/dz dOmega] <phi_ni|z> n_nl(z)
//      over the support of <phi_ni|z>. Omega_s(z) is the survey solid
//      angle at redshift z, in (pi/180)^2 sr per deg^2:
//      - no area table (cluster.area_nz = 0): Omega_s = survey.area, a
//        constant, applied once after the z integral;
//      - with a table (set_cluster_area): Omega_s(z) = area(z) at every
//        node, because a volume-limited sample loses the shallow parts of
//        the footprint at high z (Cardinal: 69% of the area left at
//        z = 0.65). In the Cardinal setup the constant area overestimates
//        the counts of the 0.55-0.65 bin by 15%.
//      The deg^2 conversion is a local constant:
//      survey.area_conversion_factor is set only by reset_survey_struct,
//      which the interface never calls, so it is 0 at run time.
//   5. Gauss-Legendre in z over the support of <phi_ni|z>, in one panel
//      per bin (limber_gl_table_cluster with CLUSTER_COUNTS). The base
//      order follows the integration_accuracy ladder but never drops
//      below 1024 nodes; the yaml factor integration_accuracy_n then
//      multiplies it. Example: at levels 0 to 4 the base is 1024 nodes,
//      so integration_accuracy_n = 2 gives 2048.

// ---------------------------------------------------------------------------
// Survey area at redshift z in deg^2: linear interpolation of
// cluster.area_table. Stops outside the table: the table must cover the
// counts integration range of every cluster bin. Binary search over the
// strictly increasing z row (one call per integration node of a counts
// fill).
// ---------------------------------------------------------------------------
static double cluster_area_deg2(
    const double z  // redshift
  )
{
  const int n = cluster.area_nz;
  if (n < 2 || NULL == cluster.area_table ||
      NULL == cluster.area_table[0] || NULL == cluster.area_table[1]) {
    log_fatal("invalid cluster area table: %d points", n);
    exit(1);
  }
  const double* zt = cluster.area_table[0];
  const double* at = cluster.area_table[1];
  if (!isfinite(z) || z < zt[0] || z > zt[n-1]) {
    log_fatal("z = %e outside the cluster area table [%e, %e]",
      z, zt[0], zt[n-1]);
    exit(1);
  }
  int lo = 0;
  int hi = n - 1;
  while (hi - lo > 1) {
    const int mid = (lo + hi)/2;
    if (zt[mid] <= z) {
      lo = mid;
    }
    else {
      hi = mid;
    }
  }
  const double t = (z - zt[lo])/(zt[hi] - zt[lo]);
  return at[lo] + t*(at[hi] - at[lo]);
}

// ---------------------------------------------------------------------------
// Fill counts[ni][nl] for every cluster bin ni and richness bin nl: the
// expected-counts integral N_{ni, nl} of step 4 above (arXiv 2503.13631).
// No OpenMP: each sum runs over the redshift nodes in one fixed order, so
// the counts do not depend on the number of threads.
// ---------------------------------------------------------------------------
static void cluster_counts_fill(
    double** counts  // out: expected cluster counts N_{ni, nl}
                     // [zdist_nbin][richness_nbin]
  )
{
  const int nbin_cluster  = cluster.zdist_nbin;
  const int nbin_richness = cluster.richness_nbin;

  const gsl_integration_glfixed_table* w =
    limber_gl_table_cluster(CLUSTER_COUNTS);
  const int nodes = (int) w->n;

  // survey solid angle in steradians
  const double deg2_to_sr = (M_PI/180.0)*(M_PI/180.0);
  const double omega_s = survey.area*deg2_to_sr;

  zero2d(counts, nbin_cluster, nbin_richness);

  for (int ni = 0; ni < nbin_cluster; ni++) {
    // support of <phi_ni|z> in redshift (the far edge in a is amin_cluster)
    double z_min       = cluster.zdist_z[RANGE_MIN][ni];
    const double z_max = cluster.zdist_z[RANGE_MAX][ni];
    if (z_min < 0.0) {
      z_min = 0.0; // a rounding of a = 1 must not reach negative z
    }
    if (!(z_min < z_max)) {
      log_fatal("invalid support of cluster bin %d: z = [%e, %e]",
        ni, z_min, z_max);
      exit(1);
    }

    for (int q = 0; q < nodes; q++) {
      double z;
      double wq;
      gsl_integration_glfixed_point(z_min, z_max, q, &z, &wq, w);

      const double a         = 1.0/(1.0 + z);
      const struct chis cdca = chi_all(a);
      const double fK        = cdca.chi;
      const double hoverh0   = hoverh0v2(a, cdca.dchida);

      // dV/dz dOmega = f_K^2 / (H/H0), and the bin's selection kernel
      const double dVdz = fK*fK/hoverh0;
      const double phi  = phi_cluster(z, ni);

      if (0 == cluster.area_nz) {
        for (int nl = 0; nl < nbin_richness; nl++) {
          counts[ni][nl] += wq*dVdz*phi*ncl_richness(a, nl);
        }
      }
      else {
        // the survey solid angle at this node, in sr
        const double omega_z = cluster_area_deg2(z)*deg2_to_sr;
        for (int nl = 0; nl < nbin_richness; nl++) {
          counts[ni][nl] += wq*omega_z*dVdz*phi*ncl_richness(a, nl);
        }
      }
    }

    if (0 == cluster.area_nz) {
      for (int nl = 0; nl < nbin_richness; nl++) {
        counts[ni][nl] *= omega_s;
      }
    }
  }
}


// ---------------------------------------------------------------------------
// Expected number of clusters in redshift bin ni and richness bin nl
// (eq 16), read from a table of every (ni, nl).
//
// Cache invalidation: Ntable.random, cosmology.random, cluster.random_model,
// cluster.random_zdist, cluster.random_mor, the survey area and the area
// table (cluster.random_area), count quadrature, halo fits and HMF alpha.
// ---------------------------------------------------------------------------
double N_cluster_tomo(
    const int nl,  // richness bin
    const int ni   // cluster redshift bin
  )
{
  static double** counts = NULL;      // [zdist_nbin][richness_nbin]
  static int nbin_cluster_built  = 0;
  static int nbin_richness_built = 0;
  static uint64_t cache[CLUSTER_NKEYS_MAX];

  validate_cluster_bins();

  if (nl < 0 || nl > cluster.richness_nbin - 1 ||
      ni < 0 || ni > cluster.zdist_nbin - 1)
  {
    log_fatal("error in selecting bin number (nl, ni) = (%d, %d)", nl, ni);
    exit(1);
  }
  if (cluster.area_nz < 0) {
    log_fatal("invalid cluster area table length %d", cluster.area_nz);
    exit(1);
  }
  if (0 == cluster.area_nz &&
      (!isfinite(survey.area) || !(survey.area > 0.0))) {
    log_fatal("survey.area = %e deg^2 not set", survey.area);
    exit(1);
  }

  uint64_t keys[CLUSTER_NKEYS_MAX];
  int nkeys = 0;
  keys[nkeys++] = Ntable.random;
  keys[nkeys++] = (uint64_t) abs(Ntable.high_def_integration);
  keys[nkeys++] = double_bits_key(cluster.integration_accuracy_n);
  keys[nkeys++] = cosmology.random;
  keys[nkeys++] = cluster.random_model;
  keys[nkeys++] = cluster.random_zdist;
  keys[nkeys++] = cluster.random_mor;
  keys[nkeys++] = double_bits_key(survey.area);
  keys[nkeys++] = cluster.random_area;
  keys[nkeys++] = (uint64_t) like.halo_model[0];
  keys[nkeys++] = (uint64_t) like.halo_model[1];
  keys[nkeys++] = (uint64_t) cluster.hmf_alpha_mode;

  int refill = 0;

  // --- 1. GEOMETRY ---
  if (NULL == counts ||
      cluster.zdist_nbin != nbin_cluster_built ||
      cluster.richness_nbin != nbin_richness_built)
  {
    if (NULL != counts) {
      free(counts);
    }
    counts = (double**) malloc2d(cluster.zdist_nbin, cluster.richness_nbin);
    nbin_cluster_built  = cluster.zdist_nbin;
    nbin_richness_built = cluster.richness_nbin;
    refill = 1;
  }

  // --- 2. VALUES ---
  if (1 == refill || keys_changed(cache, keys, nkeys)) {
    cluster_warmup();
    cluster_counts_fill(counts);
    keys_stamp(cache, keys, nkeys);
  }

  return counts[ni][nl];
}
