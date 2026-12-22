#include <complex.h>
#include <fftw3.h>
#include <math.h>
#include <limits.h>
#include <float.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "spectra_cov.h"
#include "nongaussian_cov.h"
#include "cosmolike/basics.h"
#include "cosmolike/exp4.h"
#include "cosmolike/bias.h"
#include "cosmolike/cosmo3D.h"
#include "cosmolike/IA.h"
#include "cosmolike/pt_cfastpt.h"
#include "cosmolike/radial_weights.h"
#include "cosmolike/redshift_spline.h"
#include "cosmolike/structs.h"
#include "log.c/src/log.h"
#include "simde/x86/sse2.h"
#include "simde/x86/fma.h"
#include <gsl/gsl_linalg.h>
#include <gsl/gsl_errno.h>
#include <gsl/gsl_sf_gamma.h>
#ifdef _OPENMP
#include <omp.h>
#endif


// ============================================================================
// Radial inputs and all-pairs angular spectra for the covariance
// ============================================================================
//
// A covariance needs the angular power spectrum of every pair of catalog
// fields, including pairs that the data vector never measures. This file
// prepares the radial ingredients of those spectra and the spectra
// themselves. Reading order:
//
//   1. power_rows_cov, linear_power_logk_rows_cov
//                         - matter power P(k,a) for independent rows of
//                           wavenumbers at one scale factor (physical
//                           values, or base-10 logs plus a shared shift)
//   2. lensing_efficiency_cov, fill_radial_cov
//                         - lensing efficiency g(chi) and the density,
//                           lensing/magnification and signed NLA windows
//   3. radial_inputs_cov, radial_logchi_cov
//                         - the radial snapshot on Gauss-Legendre nodes
//                           (Limber) or on uniform ln(chi) samples (FFTLog)
//   4. limber_spectra_cov - every field-pair Limber spectrum on one common
//                           radial rule
//   5. oneloop_bias_spectra_cov
//                         - the one-loop galaxy-bias terms (b2, bs2) added
//                           to every spectrum with a lens field
//   6. nonlimber_spectra_cov, nonlimber_pairs_cov, apply_nonlimber_cov
//                         - the exact projection of the linear field at
//                           low multipoles, and the hybrid spectrum
//   7. apply_svd_gg_cov   - an unequal-time galaxy-galaxy projection
//                           through a low-rank (SVD) fit of P(k,z)
//   8. fftlog_create_cov, fftlog_execute_cov, fftlog_free_cov
//                         - the spherical-Bessel FFTLog engine of 6 and 7
//   9. tatt_spectra_cov   - the intrinsic-alignment terms beyond NLA
//   also public: tree_averages_logk_cov (angle-averaged tree-level
//                F2/G2 kernels on log-k rows; F2 and G2 are the
//                second-order perturbation-theory kernels of density and
//                velocity) and free_radial_cov (the release call for
//                every heap radial snapshot)
//
// Units follow the core: distances in c/H0, wavenumbers in (c/H0)^-1,
// power in (c/H0)^3 and radial windows in (c/H0)^-1, so the spectra are
// dimensionless.
//
// Terms used throughout this file:
//
//   Limber   - the approximation that a projected spectrum at multipole
//              ell samples the 3D power only at k = (ell+1/2)/f_K(chi)
//   IA       - intrinsic alignment: galaxy shapes correlated with the
//              local tidal field, in addition to lensing
//   NLA      - the nonlinear alignment model of IA: linear tidal
//              alignment evaluated with the nonlinear matter power
//              (Bridle & King 2007, arXiv:0705.0166)
//   TATT     - tidal alignment and tidal torquing: the IA model extended
//              to second order in the tidal field (Blazek et al.,
//              arXiv:1708.09247)
//   FFTLog   - a fast transform for integrals of a function sampled
//              uniformly in ln(chi) against a Bessel function; its Mellin
//              kernel is the analytic Bessel integral of one power of chi
//   FAST-PT  - the FFT evaluation of one-loop perturbation-theory
//              integrals (McEwen et al., arXiv:1603.04826)
//   RSD      - redshift-space distortions: peculiar velocities move
//              galaxies along the line of sight in redshift space
//   E, B     - the gradient (E) and curl (B) modes of a spin-2 field such
//              as shear, which changes sign under a 90-degree rotation
//   photo-z  - photometric redshift, estimated from galaxy colors
//   SSC, cNG - the super-sample and the connected non-Gaussian covariance
//              terms (nongaussian_cov.c), which reuse the radial snapshot
// ============================================================================


// Platform SIMD note
// SIMDe defines SIMDE_X86_AVX2_NATIVE when compiling for x86 with AVX2.
// One 256-bit register then holds four doubles. Apple Silicon (NEON) and
// SSE2 use two doubles per 128-bit register. Where the loops differ,
// the narrower path avoids splitting a wide vector across two registers.
// The equations, quadrature nodes and order of each sum stay the same.
// Individual floating-point operations can round differently.

// ---------------------------------------------------------------------------
// SIMD vocabulary for every vector loop of this file.
//
// SIMD (single instruction, multiple data) applies one operation to several
// numbers at once. Two register widths appear here. A v2d holds two doubles
// side by side (one SSE2 register on x86-64, one NEON register on arm64).
// A v4d holds four doubles (one 256-bit register on x86-64 with AVX2;
// elsewhere SIMDe splits it across two narrower registers, as the Platform
// SIMD note above says). Each position is a lane, numbered from 0. SIMDe
// translates the x86-named calls to either instruction set: simde_mm_*
// acts on the two lanes of a v2d, simde_mm256_* on the four lanes of a
// v4d. Both types come from simd4.h.
//
// No SIMD call in this file moves a value from one lane to another. What
// the lanes hold differs from loop to loop:
//
//   linear_power_logk_rows_cov (v4d) - four angular samples of one row;
//                                      the tree_averages_*_logk_cov
//                                      readers share these row loops
//   ratio_group_cov            (v4d) - four K,Q pairs of one tree-average
//                                      separation group
//   limber_spectra_cov         (v4d) - four independent field-pair spectra
//   lensing_efficiency_cov     (v2d) - the two cumulative integrals A and B
//   oneloop_bias_spectra_cov   (v2d) - the even and the odd radial nodes
//                                      of one sum
//   nonlimber_pairs_cov        (v2d) - two independent field-pair spectra
//   apply_svd_gg_cov           (v2d) - the even and the odd k samples of
//                                      one sum
//   fftlog_execute_cov         (v2d) - two adjacent output wavenumbers
//   tatt_spectra_cov           (v2d) - the E-mode and B-mode integrals of
//                                      one pair
//
// Where the lanes hold parts of one sum, ordinary scalar code adds them
// after the store. Where a count is not a multiple of the lane width, a
// scalar tail finishes the loop, or the final group repeats its last
// valid element in the unused lanes and never writes those lanes back.
//
// The calls used here, without their simde_mm_ or simde_mm256_ prefix
// (the same name acts on every lane of its width):
//
//   setzero_pd()      - every lane = 0.0
//   set1_pd(x)        - every lane = x
//   set_pd(...)       - one scalar per lane, the highest lane first
//   loadu_pd(p)       - lane j = p[j]
//   add/sub/mul/div_pd - lane-by-lane arithmetic, each result rounded once
//   fmadd_pd(a, b, c) - a*b + c in each lane (see below)
//   storeu_pd(p, v)   - p[j] = lane j
//
// The u (unaligned) of loadu and storeu means p may be any address, not
// only a multiple of the register size; every p[j] read or written must
// exist.
//
// The four-lane table reader ratio_power4_cov also selects lanes without
// branching:
//
//   max/min_pd        - lane-by-lane maximum or minimum, used to clamp
//   cmp_pd(a, b, op)  - lane-by-lane comparison; a true lane has all bits
//                       set, a false lane is all zeros
//   and/andnot_pd     - bitwise masks; andnot with the sign bit gives |x|
//   movemask_pd       - collect each lane's sign bit into one integer
//   cvttpd_epi32      - truncate each lane toward zero to a 32-bit
//                       integer, four results in one 128-bit register
//
// simde_mm_fmadd_pd(a, b, c) returns a*b + c in each lane. On arm64 (NEON)
// and on x86 builds with FMA enabled it is one fused instruction: the exact
// product is added to c and the sum is rounded once. Without such an
// instruction SIMDe multiplies and then adds, rounding twice. The scalar
// examples below write this step as fma(a, b, c). The four-lane form,
// cosmo_fmadd4 (simd4.h), splits into two fused two-lane operations where
// no four-lane instruction exists. cosmolike_exp4 (exp4.h) exponentiates
// the four lanes of a v4d: on native AVX2 with a vector polynomial, off
// it with one libm exp per lane.
// ---------------------------------------------------------------------------


// ============================================================================
// [SECTION] MATTER POWER FOR INDEPENDENT WAVENUMBER ROWS
// ============================================================================


// ---------------------------------------------------------------------------
// Read matter power for independent rows of wavenumbers at one scale factor.
//
// In a trispectrum integral (the trispectrum is the connected four-point
// function of the density in Fourier space), each row represents a pair
// K,Q. Its columns contain |K+Q| at the sampled relative angles.
//
// Every sample has the same redshift, so the core reader (p_lin_at_a or
// Pdelta_at_a) locates the redshift interpolation bracket once per row.
// It then repeats only the wavenumber half of its bilinear interpolation
// for each sample. Different rows only read the initialized cosmology
// tables and write separate outputs, so different workers can own them.
//
// The existing reader still performs every interpolation. This changes
// neither the power model nor its arithmetic, and introduces no cache or
// reduction.
//
// Parameters:
//   a      - scale factor shared by every sample
//   nrow   - number of independent rows, at least 1
//   ncol   - samples per row, at least 1
//   k      - [nrow][ncol] positive wavenumbers in (c/H0)^-1
//   linear - nonzero: linear p_lin(k,a); zero: the core's run-mode
//            Pdelta(k,a), nonlinear unless the run mode is "linear"
//   power  - [nrow][ncol] caller-owned output in (c/H0)^3, not overlapping k
//
// Call outside an OpenMP region, after initializing the core power tables.
// ---------------------------------------------------------------------------
void power_rows_cov(
    const double a,                  // shared scale factor
    const int nrow,                  // independent wavenumber rows
    const int ncol,                  // samples per row
    const double* const* k,          // positive physical wavenumbers
    const int linear,               // linear or configured nonlinear power
    double* const* power            // caller-owned output rows
  )
{
  if (nrow < 1
      || ncol < 1) {
    log_fatal("power_rows_cov needs positive row and column counts");
    exit(1);
  }

  // The nonlinear reader shares the core's run-mode latch (cosmo3D.c,
  // pdelta_dispatch): a static that the first Pdelta-family call writes
  // when the run mode is "linear". On the production path this function
  // can be that first call, so touch the dispatch serially here; the
  // workers below then only read it. The linear reader is stateless, and
  // one extra sample costs nothing.
  if (linear) {
    (void) p_lin(k[0][0], a);
  } else {
    (void) Pdelta(k[0][0], a);
  }

  // One iteration fills one complete output row at the common redshift.
  // A row depends on no other row, so no synchronization is needed and no
  // value depends on the number of workers; the static schedule gives each
  // worker a contiguous block of rows.
  #pragma omp parallel for schedule(static)
  for (int row=0; row<nrow; row++) {
    if (linear) {
      p_lin_at_a(a, k[row], ncol, power[row]);
    } else {
      Pdelta_at_a(a, k[row], ncol, power[row]);
    }
  }
}


// ---------------------------------------------------------------------------
// Both readers use one immutable slice of linear power at a. The
// caller owns the interleaved log10(k), ln(P) pairs until the team joins.
// ---------------------------------------------------------------------------
static double* build_logk_slice_cov(
    const double a,           // scale factor of this shell
    const double shift,       // shift in log10 k
    double* total_shift,      // includes the conversion to h/Mpc
    const char* caller        // function reporting a bad input
  )
{
#ifdef _OPENMP
  if (omp_in_parallel()) {
    log_fatal("%s requires serial entry", caller);
    exit(1);
  }
#endif
  if (NULL == cosmology.lnPL || Ntable.lnPL_nk < 2 ||
      Ntable.lnPL_nk > INT_MAX/2 || Ntable.lnPL_nz < 2 ||
      Ntable.lnPL_z_nseg < 1 ||
      !isfinite(cosmology.lnPL_log10k_min) ||
      !isfinite(cosmology.lnPL_log10k_inv_dx) ||
      !(cosmology.lnPL_log10k_inv_dx > 0.0) ||
      !isfinite(cosmology.coverH0) || !(cosmology.coverH0 > 0.0) ||
      !(a > 0.0 && a >= limits.a_min && a < 1.0) || !isfinite(shift)) {
    log_fatal("%s needs initialized linear power, a_min <= a < 1 "
              "and a finite log shift", caller);
    exit(1);
  }

  // One scalar completes the shift: the standard reader's logarithm is
  // log10(k/coverH0) = log10k + shift - log10(coverH0).
  *total_shift = shift - log10(cosmology.coverH0);

  // The z half of the bilinear read depends only on a: one bracket and
  // one weight serve every sample, exactly as in p_lin_at_a.
  const double z = 1.0 / a - 1.0;
  const int j = piecewise_index(z, Ntable.lnPL_z_nseg,
                                Ntable.lnPL_z_seg_start,
                                Ntable.lnPL_z_seg_len,
                                cosmology.lnPL_z_seg_xmin,
                                cosmology.lnPL_z_seg_inv_dx,
                                Ntable.lnPL_nz);
  const double zj  = cosmology.lnPL[Ntable.lnPL_nk][j  ];
  const double zj1 = cosmology.lnPL[Ntable.lnPL_nk][j+1];
  const double dy = (z - zj) / (zj1 - zj);

  double* slice = (double*) malloc1d(2*Ntable.lnPL_nk);
  for (int i=0; i<Ntable.lnPL_nk; i++) {
    slice[2*i]   = cosmology.lnPL[i][Ntable.lnPL_nz];
    slice[2*i+1] = (1.0-dy) * cosmology.lnPL[i][j]
                 +      dy  * cosmology.lnPL[i][j+1];
  }
  return slice;
}

// A nonfinite input must not reach the integer cell conversion. Return
// 1 when every shifted log wavenumber is finite, else 0 at the first bad
// sample. Only the serial caller logs the error.
static inline int eval_logk_slice_row_cov(
    const double* slice,       // interleaved log10 k and ln P
    const double total_shift,  // one shift for all wavenumbers
    const double* log10k,      // input row
    const int ncol,            // samples in this row
    double* power              // output in (c/H0)^3
  )
{
  // One angular sample per lane. The last group can have 1 to 3
  // nodes, which retain scalar exp and never read past the input.
  const v4d scale = simde_mm256_set1_pd(
      cosmology.coverH0 * cosmology.coverH0 * cosmology.coverH0);
  // scalar: for each m, locate the log-k cell, interpolate ln P, then
  // power[m] = exp(ln P)/(c/H0)^3. Lane j owns column m+j; groups of
  // four use exp4 and the final 1..3 use scalar exp below.
  for (int m=0; m<ncol; ) {
    double values[4];
    const int count = ncol-m >= 4 ? 4 : 1;
    for (int lane=0; lane<count; lane++) {
      // The cell index is clamped while it is still a double: it gives
      // p_lin_at_a's index, and a sample far outside the table cannot
      // overflow the conversion to int.
      const double lg = log10k[m+lane] + total_shift;
      if (!isfinite(lg)) {
        return 0;
      }
      const double index = (lg - cosmology.lnPL_log10k_min)
                           * cosmology.lnPL_log10k_inv_dx;
      const int i = index <= 0.0 ? 0
                  : index >= Ntable.lnPL_nk - 2 ? Ntable.lnPL_nk - 2
                  : (int) index;
      // node[0], node[2]: the bracketing axis values; node[1], node[3]:
      // their z-interpolated lnP. The 1D form of the bilinear read.
      const double* node = slice + 2*i;
      const double dx = (lg - node[0]) / (node[2] - node[0]);
      const double out_lnP = (1.0-dx) * node[1]
                           +      dx  * node[3];
      values[lane] = out_lnP;
    }
    if (4 == count) {
      // Load four interpolated ln P values, one per angular sample.
      const v4d logs = simde_mm256_loadu_pd(values);
      // Exponentiate those four logarithms independently.
      const v4d exponentials = cosmolike_exp4(logs);
      // Divide each power by (c/H0)^3 to restore core units.
      const v4d converted = simde_mm256_div_pd(exponentials, scale);
      // Store the four converted angular powers.
      simde_mm256_storeu_pd(power+m, converted);
      m += 4;
      continue;
    }
    power[m] = exp(values[0])
                        / (cosmology.coverH0
                           * cosmology.coverH0
                           * cosmology.coverH0);
    ++m;
  }
  return 1;
}

// The ratio path precomputes each cell's slope
//   slope[i] = (lnP[i+1]-lnP[i])/(log10k[i+1]-log10k[i]).
// Then lnP(q) = lnP[i] + (q-log10k[i])*slope[i] needs only a multiply
// per sample, while one inverse volume replaces a division after exp.
// This regroups arithmetic; the unrestricted absolute-log reader above
// retains its original interpolation. A full group calls the shared exp4
// leaf, and a short tail evaluates scalar exp without reading past ncol.
static inline int eval_logk_slope_row_cov(
    const double* slice,       // interleaved log10 k and ln P at this shell
    const double* slope,       // [lnPL_nk-1], precomputed cell slopes
    const double inverse_volume, // (c/H0)^-3
    const double total_shift,  // shared log10 wavenumber shift
    const double* log10k,      // [ncol], input log modes
    const int ncol,            // input and output samples
    double* power             // [ncol], P in (c/H0)^3
  )
{
  // One angular sample per lane. The last group can have 1 to 3
  // nodes, which retain scalar exp and never read past the input.
  const v4d scale = simde_mm256_set1_pd(
      inverse_volume);
  // scalar: for each m, use its precomputed cell slope to form ln P,
  // then power[m] = exp(ln P)*inverse_volume. Lane j owns column m+j;
  // the final 1..3 columns use the scalar tail below.
  for (int m=0; m<ncol; ) {
    double values[4];
    const int count = ncol-m >= 4 ? 4 : 1;
    for (int lane=0; lane<count; lane++) {
      const double lg = log10k[m+lane] + total_shift;
      if (!isfinite(lg)) {
        return 0;
      }
      const double index = (lg-cosmology.lnPL_log10k_min)
                           * cosmology.lnPL_log10k_inv_dx;
      const int i = index <= 0.0 ? 0
                  : index >= Ntable.lnPL_nk-2 ? Ntable.lnPL_nk-2
                  : (int) index;
      const double* node = slice+2*i;
      const double out_lnP = node[1]+(lg-node[0])*slope[i];
      values[lane] = out_lnP;
    }
    if (4 == count) {
      // Load four interpolated ln P values, one per angular sample.
      const v4d logs = simde_mm256_loadu_pd(values);
      // Exponentiate those four logarithms independently.
      const v4d exponentials = cosmolike_exp4(logs);
      // Multiply by the inverse volume to restore core units.
      const v4d converted = simde_mm256_mul_pd(exponentials, scale);
      // Store the four converted angular powers.
      simde_mm256_storeu_pd(power+m, converted);
      m += 4;
      continue;
    }
    power[m] = exp(values[0])*inverse_volume;
    ++m;
  }
  return 1;
}

// ---------------------------------------------------------------------------
// Read linear matter power for rows of base-10 log wavenumbers plus a shift.
//
// The connected-covariance angle integrals read P_lin at the internal
// momentum |K+Q| for every (pair, angle) sample. Under Limber that grid is
// the same at every radial shell up to one overall factor. The wavenumber
// of sample m at a shell with transverse distance f_K is
//
//   k[m] = magnitude[m]/f_K,
//
// with magnitude fixed in multipole units.
//
// The standard reader (p_lin_at_a, cosmo3D.c) computes log10(k/coverH0)
// for every sample. That logarithm heads each sample's dependency chain:
// its result is the table index, so the four table loads and everything
// after them wait on it. On the shared grid the logarithm is
// shift-invariant,
//
//   log10(magnitude/f_K/coverH0) = log10(magnitude)
//                                  - log10(f_K) - log10(coverH0),
//
// so the caller takes log10(magnitude) once for the whole run and this
// reader adds one scalar per call. Removing the per-sample log10 roughly
// halves the read on the production |K+Q| grid. Restoring P from ln P can still dominate on
// x86, where four adjacent samples share the exponential calculation.
//
// The z half of the bilinear read is also a call constant: one bracket j
// and one weight dy serve every sample. Collapsing it once per call gives
// a slice,
//
//   lnP_a[i] = (1-dy) lnPL[i][j] + dy lnPL[i][j+1].
//
// Each sample's read then needs four loads of 32 contiguous bytes of a
// small array, instead of six loads spread over two rows of the large
// lnPL table (four lnP corners plus the two stored axis values).
//
// The slice interleaves each column's axis value and z-interpolated lnP.
// It holds 2 * lnPL_nk doubles, about 190 KB at the production refinement,
// and stays cache resident across the millions of samples of one call.
//
// Three deviations from p_lin_at_a's arithmetic, none bitwise:
//
//   1. the sum log10k + shift is not the single rounded log10(k/coverH0),
//      so the weight dx (and, within one ulp of a cell edge, the index i)
//      can differ in the last bits; an ulp (unit in the last place) is
//      the spacing between adjacent doubles;
//   2. the slice regroups the bilinear combination,
//        (1-dx)[(1-dy) t00 + dy t01] + dx[(1-dy) t10 + dy t11],
//      instead of the four-term sum, which rounds differently in the last
//      bits;
//   3. on native AVX2, each full group of four samples restores P from
//      ln P with cosmolike_exp4 (exp4.h): a Cody-Waite range reduction
//      and a degree-14 Taylor polynomial, not the libm exp p_lin_at_a
//      calls, so those lanes differ from it in the last bits. Off native
//      AVX2 cosmolike_exp4 itself calls libm exp per lane, and the final
//      1 to 3 samples of a row use scalar libm exp on every platform.
//
// A caller that requires bitwise agreement with p_lin_at_a keeps the
// standard reader. The clamp and the unit factor are p_lin_at_a's. The
// linear table is stateless (no lazy first-call build), so the parallel
// rows only read initialized memory.
//
// Parameters:
//   a      - scale factor shared by every sample
//   nrow   - number of independent rows, at least 1
//   ncol   - samples per row, at least 1
//   log10k - [nrow][ncol] base-10 log wavenumbers before the shift
//   shift  - common addend: the physical wavenumber of sample m is
//            10^(log10k[m]+shift) in (c/H0)^-1, so a caller holding
//            log10(magnitude) passes -log10(f_K)
//   power  - [nrow][ncol] caller-owned output in (c/H0)^3, not
//            overlapping log10k
//
// Call outside an OpenMP region, after initializing the linear power
// table. Rows are divided among OpenMP workers; samples within a row are
// read in order by one worker.
// ---------------------------------------------------------------------------
void linear_power_logk_rows_cov(
    const double a,                  // shared scale factor
    const int nrow,                  // independent log-wavenumber rows
    const int ncol,                  // samples per row
    const double* const* log10k,     // base-10 logs before the shift
    const double shift,              // common addend to every sample
    double* const* power            // caller-owned output rows
  )
{
  if (nrow < 1
      || ncol < 1) {
    log_fatal("linear_power_logk_rows_cov needs positive row and column "
              "counts");
    exit(1);
  }

  double total_shift;
  double* slice = build_logk_slice_cov(a, shift, &total_shift, __func__);
  int invalid = 0;
  #pragma omp parallel for schedule(static) reduction(|:invalid)
  for (int row=0; row<nrow; row++) {
    invalid |= !eval_logk_slice_row_cov(slice, total_shift, log10k[row],
                                       ncol, power[row]);
  }
  free(slice);
  if (invalid) {
    log_fatal("%s: nonfinite shifted log wavenumber", __func__);
    exit(1);
  }
}


// ---------------------------------------------------------------------------
// Power lookup and tree averages for one radial shell. The same z slice
// serves every pair. Each worker owns its output rows. For absolute logs,
// the slice reader and shared SIMD kernel preserve the separate
// power-reader and tree-calculation arithmetic bitwise. For ratio logs the
// shell's slope table and optional pretabulated F2 coefficients remove
// per-angle divisions while preserving the geometry and integration order.
// Validation matches tree_averages_cov and runs once before the team.
// ---------------------------------------------------------------------------
void tree_averages_scaled_logk_cov(
    const int npair, // number of external (K,Q) pairs
    const int nangle, // angular samples per pair
    const double* const* k, // [2][npair], inverse length
    const double* const* pk, // [2][npair], linear power
    const double* corner, // [nangle], stable 1+cos(theta)
    const double* weight, // [nangle], normalized dtheta/pi
    const double a, // shell scale factor
    const double* const* log10s, // [npair][nangle], absolute log10|K+Q|
                                // or relative log10(|K+Q|/K) rows
    const double shift, // shared log10 wavenumber offset
    const struct tree_ratio_rows_cov* ratio_rows, // NULL for absolute logs
    double* const* average // [3][npair], AvgP/B/T
  )
{
  const char* caller = NULL != ratio_rows ? "tree_averages_ratio_cov"
                                          : "tree_averages_logk_cov";
  validate_tree_rule_cov(npair, nangle, k, corner, weight, caller);
  int threads = 1;
#ifdef _OPENMP
  threads = omp_get_max_threads();
#endif
  const int width = 4;
  if (threads > INT_MAX/width) {
    log_fatal("%s: too many worker rows", caller);
    exit(1);
  }
  double total_shift;
  double* slice = build_logk_slice_cov(a, shift, &total_shift, caller);

  double* slope = NULL;
  double inverse_volume = 0.0;
  if (NULL != ratio_rows) {
    slope = (double*) malloc1d(Ntable.lnPL_nk-1);
    for (int i=0; i<Ntable.lnPL_nk-1; i++) {
      const double* node = slice+2*i;
      slope[i] = (node[3]-node[1])/(node[2]-node[0]);
    }
    inverse_volume = 1.0/(cosmology.coverH0*cosmology.coverH0*cosmology.coverH0);
  }

  // Both absolute and relative kernels use four independent pair lanes.
  // A short final group leaves unused rows untouched; the pair kernel
  // duplicates only its safe reads and writes the valid pairs.
  double** ps = (double**) malloc2d(width*threads, nangle);
  int invalid = 0;
  const int groups = npair/width + (npair%width != 0);
  #pragma omp parallel for schedule(static) reduction(|:invalid)
  for (int group=0; group<groups; group++) {
    const int pair = width*group;
    const int count = npair-pair < width ? npair-pair : width;
    int worker = 0;
#ifdef _OPENMP
    worker = omp_get_thread_num();
#endif
    double** power_rows = ps+width*worker;
    for (int row=0; row<count; row++) {
      if (NULL != ratio_rows) {
        const double shift_row = total_shift+ratio_rows->log10k[pair+row];
        // Use the precomputed log-k slope and inverse volume for one
        // relative-momentum angular-power row.
        invalid |= !eval_logk_slope_row_cov(slice, slope, inverse_volume,
                      shift_row, log10s[pair+row], nangle, power_rows[row]);
      } else {
        // Read the absolute log momenta with the original cell
        // interpolation before converting them to physical power.
        invalid |= !eval_logk_slice_row_cov(slice, total_shift,
                      log10s[pair+row], nangle, power_rows[row]);
      }
    }
    if (invalid) {
      continue;
    }
    // Views start at this pair, so the shared kernel sees a local
    // group and writes back at the original pair indices.
    const double* k_rows[2] = {k[0]+pair, k[1]+pair};
    const double* pk_rows[2] = {pk[0]+pair, pk[1]+pair};
    const double* const* ps_rows = (const double* const*) power_rows;
    double* average_rows[3] = {average[0]+pair, average[1]+pair,
                               average[2]+pair};
    // The shifted views make the first local pair index zero.
    if (NULL != ratio_rows && NULL != ratio_rows->ratio) {
      // Use the ratio and F2 rows shared by pairs with the same
      // separation on the uniform logarithmic grid.
      tree_averages_ratio_pair_cov(count, nangle, pk_rows, weight,
          ps_rows, ratio_rows->ratio+pair, ratio_rows->coeff_a+pair,
          ratio_rows->coeff_sum+pair, average_rows);
    } else {
      // Average the supplied K,Q pair's internal power over all angles;
      // the helper writes only valid lanes of a short final group.
      tree_averages_pair_cov(count, nangle, k_rows, pk_rows, corner, weight,
                            ps_rows, average_rows, 0);
    }
  }
  free(ps);
  free(slope);
  free(slice);
  if (invalid) {
    log_fatal("%s: nonfinite shifted log wavenumber", caller);
    exit(1);
  }
}

void tree_averages_logk_cov(
    const int npair, // number of external (K,Q) pairs
    const int nangle, // angular samples per pair
    const double* const* k, // [2][npair], inverse length
    const double* const* pk, // [2][npair], linear power
    const double* corner, // [nangle], stable 1+cos(theta)
    const double* weight, // [nangle], normalized dtheta/pi
    const double a, // shell scale factor
    const double* const* log10s, // [npair][nangle], log10 |K+Q|
    const double shift, // shared log10 wavenumber offset
    double* const* average // [3][npair], AvgP/B/T
  )
{
  tree_averages_scaled_logk_cov(npair, nangle, k, pk, corner, weight,
                               a, log10s, shift, NULL, average);
}


// The compressed ratio grid has one angular row per mode separation.
// Its hot power table stores each interpolation cell in one cache-local
// record. Three doubles per cell cover both the base value and slope.
typedef struct {
  double x0, p0, slope;
} logk_cell_cov;

typedef struct {
  logk_cell_cov* cells;
  const double* log_y0;  // cold side array for the original exp fallback
  double total_shift, inverse_volume;
} tree_ratio_shell_cov;

typedef struct {
  int sep, first, count;
} tree_ratio_group_cov;

// Prepare read-only shell data. Unlike the historical absolute reader's
// build_logk_slice_cov, this helper is safe inside a batch's parallel
// setup because it reads immutable cosmology tables and owns its memory.
// Report failure to the serial caller.
static int prepare_ratio_shell_cov(
    double a, double shift, tree_ratio_shell_cov* shell
  )
{
  shell->cells = NULL;
  if (NULL == cosmology.lnPL || Ntable.lnPL_nk < 2 ||
      Ntable.lnPL_nk > INT_MAX/2 || Ntable.lnPL_nz < 2 ||
      Ntable.lnPL_z_nseg < 1 ||
      !isfinite(cosmology.lnPL_log10k_min) ||
      !isfinite(cosmology.lnPL_log10k_inv_dx) ||
      !(cosmology.lnPL_log10k_inv_dx > 0.0) ||
      !isfinite(cosmology.coverH0) || !(cosmology.coverH0 > 0.0) ||
      !(a > 0.0 && a >= limits.a_min && a < 1.0) || !isfinite(shift)) {
    return 0;
  }
  shell->total_shift = shift-log10(cosmology.coverH0);
  shell->inverse_volume = 1.0/
      (cosmology.coverH0*cosmology.coverH0*cosmology.coverH0);
  if (!isfinite(shell->total_shift)) return 0;

  const size_t ncells = (size_t)Ntable.lnPL_nk-1;
  if (ncells > SIZE_MAX/(sizeof(logk_cell_cov)+sizeof(double))) return 0;
  void* memory = NULL;
  // The fallback log powers live immediately after the aligned hot
  // cells in one allocation, preserving the shell's single free().
  if (posix_memalign(&memory, 64, ncells*(sizeof(logk_cell_cov)+sizeof(double)))
      != 0) return 0;
  shell->cells = memory;
  double* log_y0 = (double*)(shell->cells+ncells);
  shell->log_y0 = log_y0;
  const double z = 1.0/a-1.0;
  const int j = piecewise_index(z, Ntable.lnPL_z_nseg,
      Ntable.lnPL_z_seg_start, Ntable.lnPL_z_seg_len,
      cosmology.lnPL_z_seg_xmin, cosmology.lnPL_z_seg_inv_dx, Ntable.lnPL_nz);
  const double zj = cosmology.lnPL[Ntable.lnPL_nk][j];
  const double zj1 = cosmology.lnPL[Ntable.lnPL_nk][j+1];
  const double dy = (z-zj)/(zj1-zj);

  // Retain the precise z interpolation and slope of the original
  // slice reader. The previous upper node becomes this cell's lower
  // node, eliminating the separate interleaved slice allocation.
  double x0 = cosmology.lnPL[0][Ntable.lnPL_nz];
  double y0 = (1.0-dy)*cosmology.lnPL[0][j]
                  + dy*cosmology.lnPL[0][j+1];
  for (size_t i = 0; i < ncells; i++) {
    const double x1 = cosmology.lnPL[i+1][Ntable.lnPL_nz];
    const double y1 = (1.0-dy)*cosmology.lnPL[i+1][j]
                       + dy*cosmology.lnPL[i+1][j+1];
    log_y0[i] = y0;
    // P0 includes the same inverse-volume factor as the full exp read.
    // Keep extreme exponent/scale combinations on the original path:
    // the factorized product could avoid an overflow or prematurely
    // underflow where exp(y0+delta)*inverse_volume would not.
    double p0 = NAN;
    if (fabs(y0) <= 700.0) {
      const double candidate = exp(y0)*shell->inverse_volume;
      if (candidate >= 2.0*DBL_MIN && candidate <= DBL_MAX/2.0) p0 = candidate;
    }
    shell->cells[i] = (logk_cell_cov){
        .x0 = x0, .p0 = p0, .slope = (y1-y0)/(x1-x0)
    };
    x0 = x1;
    y0 = y1;
  }
  return 1;
}

// Validate the shared relative-log geometry just once. The finite range
// bounds allow every later shifted sample to bypass a finiteness branch.
static int validate_ratio_logs_cov(
    int nk, int nangle, const double* const* logs, double* bound
  )
{
  if (nk < 1 || nangle < 1 || !logs) return 0;
  *bound = 0.0;
  for (int sep = 0; sep < nk; sep++) {
    if (!logs[sep]) return 0;
    for (int node = 0; node < nangle; node++) {
      const double value = logs[sep][node];
      if (!isfinite(value)) return 0;
      *bound = fmax(*bound, fabs(value));
    }
  }
  return 1;
}

static int validate_ratio_shift_cov(
    int nk, int nangle, const double* mode_log10k,
    const double* const* logs, double total_shift, double bound
  )
{
  if (!mode_log10k || !isfinite(total_shift)) return 0;
  double shifted_bound = 0.0;
  for (int first = 0; first < nk; first++) {
    const double shifted = total_shift+mode_log10k[first];
    if (!isfinite(shifted)) return 0;
    shifted_bound = fmax(shifted_bound, fabs(shifted));
  }
  if (bound <= DBL_MAX-shifted_bound) return 1;
  // Rare extreme logs of opposite signs may still produce finite
  // sums. Check the original pair/angle additions once outside the
  // kernel rather than rejecting a valid cancellation.
  for (int sep = 0; sep < nk; sep++) {
    for (int first = 0; first < nk-sep; first++) {
      const double shifted = total_shift+mode_log10k[first];
      for (int node = 0; node < nangle; node++) {
        if (!isfinite(logs[sep][node]+shifted)) return 0;
      }
    }
  }
  return 1;
}

// Flatten the triangular separation schedule into groups of four
// consecutive first-mode indices, so a static OpenMP distribution
// balances groups rather than increasingly short diagonals.
static tree_ratio_group_cov* make_ratio_groups_cov(int nk, int* ngroups)
{
  if (nk < 1) return NULL;
  size_t count = 0;
  for (int sep = 0; sep < nk; sep++) {
    count+=(size_t)(nk-sep)/4+((nk-sep)%4 != 0);
  }
  if (count > INT_MAX || count > SIZE_MAX/sizeof(tree_ratio_group_cov)) return NULL;
  tree_ratio_group_cov* groups = malloc(count*sizeof(*groups));
  if (!groups) return NULL;
  int group = 0;
  for (int sep = 0; sep < nk; sep++) {
    for (int first = 0; first < nk-sep; ) {
      const int width = nk-sep-first < 4 ? nk-sep-first : 4;
      groups[group++] = (tree_ratio_group_cov){sep, first, width};
      first+=width;
    }
  }
  *ngroups = group;
  return groups;
}

static inline size_t ratio_pair_index_cov(int nk, int first, int sep)
{
  return (size_t)first*nk-(size_t)first*(first-1)/2+sep;
}

// The Taylor series for exp(delta) on |delta| <= 0.05, degree eight.
// Its absolute remainder is bounded by exp(0.05)*0.05^9/9!.
// scalar: e = 1 + delta*(1 + delta*(1/2! + ... + delta/8!)).
// Each lane is a different power interpolation; no range reduction
// or shared reduction of the four independent values is needed.
static inline v4d ratio_exp_small4_cov(v4d delta)
{
  // Start at the highest Taylor coefficient, 1/8!.
  v4d result = simde_mm256_set1_pd(1.0/40320.0);
  // Advance the Horner sum through 1/7! ... 1/2!.
  result = cosmo_fmadd4(result, delta, simde_mm256_set1_pd(1.0/5040.0));
  result = cosmo_fmadd4(result, delta, simde_mm256_set1_pd(1.0/720.0));
  result = cosmo_fmadd4(result, delta, simde_mm256_set1_pd(1.0/120.0));
  result = cosmo_fmadd4(result, delta, simde_mm256_set1_pd(1.0/24.0));
  result = cosmo_fmadd4(result, delta, simde_mm256_set1_pd(1.0/6.0));
  result = cosmo_fmadd4(result, delta, simde_mm256_set1_pd(0.5));
  // Restore the linear and constant terms, both with coefficient one.
  const v4d one = simde_mm256_set1_pd(1.0);
  result = cosmo_fmadd4(result, delta, one);
  return cosmo_fmadd4(result, delta, one);
}

// scalar: each lane locates a clamped cell and computes
//   power=exp(y0+(lg-x0)*slope)*inverse_volume.
// Unlike the old angular-row reader, the four lanes now walk four
// neighboring modes at a common angle. Preserve scalar exp on the final
// 1..3 angular nodes of the original angle-row loop.
static inline v4d ratio_power4_cov(
    const tree_ratio_shell_cov* shell, v4d lg, int vector_exp
  )
{
  // Form the four positions on the uniform log-k index grid.
  const v4d offset = simde_mm256_sub_pd(lg,
      simde_mm256_set1_pd(cosmology.lnPL_log10k_min));
  const v4d index = simde_mm256_mul_pd(offset,
      simde_mm256_set1_pd(cosmology.lnPL_log10k_inv_dx));
  // Clamp while still in doubles, including finite lg whose index
  // overflows. The original clamped edge cell extrapolates from lg.
  const v4d lower = simde_mm256_max_pd(index, simde_mm256_setzero_pd());
  const v4d clamped = simde_mm256_min_pd(lower,
      simde_mm256_set1_pd(Ntable.lnPL_nk-2));
  // Convert only the clamped positions to four cell indices.
  const simde__m128i indices = simde_mm256_cvttpd_epi32(clamped);
  int32_t cell[4];
  simde_mm_storeu_si128((simde__m128i*)cell, indices);

  // Read the three fields of each chosen cell together. Four scalar
  // indexed reads feed the independent lanes without AVX-only gathers.
  const logk_cell_cov* c0 = shell->cells+cell[0];
  const logk_cell_cov* c1 = shell->cells+cell[1];
  const logk_cell_cov* c2 = shell->cells+cell[2];
  const logk_cell_cov* c3 = shell->cells+cell[3];
  // Pack the lower cell coordinates.
  const v4d x0 = simde_mm256_set_pd(c3->x0, c2->x0, c1->x0, c0->x0);
  // Pack the precomputed exp(y0)*inverse_volume values.
  const v4d p0 = simde_mm256_set_pd(c3->p0, c2->p0, c1->p0, c0->p0);
  // Pack the matching cell slopes.
  const v4d slope = simde_mm256_set_pd(c3->slope, c2->slope, c1->slope, c0->slope);
  // Offset inside each cell, or beyond the edge for extrapolation.
  const v4d dx = simde_mm256_sub_pd(lg, x0);
  // The small exponent correction within each interpolation cell.
  const v4d delta = simde_mm256_mul_pd(dx, slope);
  // Test |delta| against the polynomial's convergence interval.
  const v4d magnitude = simde_mm256_andnot_pd(simde_mm256_set1_pd(-0.0), delta);
  const v4d small = simde_mm256_cmp_pd(magnitude, simde_mm256_set1_pd(0.05),
      SIMDE_CMP_LE_OQ);
  // An exceptional cell is marked NaN rather than storing an invalid
  // precomputed p0. The ordered comparison rejects such lanes.
  const v4d normal = simde_mm256_cmp_pd(p0, simde_mm256_set1_pd(2.0*DBL_MIN),
      SIMDE_CMP_GE_OQ);
  const int fast = simde_mm256_movemask_pd(simde_mm256_and_pd(small, normal));
  if (vector_exp && fast == 15) {
    // exp(y0+delta)*inverse_volume = p0*exp(delta).
    const v4d exponential = ratio_exp_small4_cov(delta);
    // Fold the cell's precomputed amplitude into its small exponential.
    return simde_mm256_mul_pd(p0, exponential);
  }

  // Outside the polynomial interval, on extreme cells or on the
  // original scalar angular tail, retain the full original log reader.
  // Pack the four cold log powers only on this fallback.
  const double* logs0 = shell->log_y0;
  const v4d y0 = simde_mm256_set_pd(logs0[cell[3]], logs0[cell[2]],
      logs0[cell[1]], logs0[cell[0]]);
  // Preserve the original fused slope interpolation, including its
  // rounding, instead of adding the separately rounded delta.
  const v4d logs = cosmo_fmadd4(dx, slope, y0);
  v4d exponential;
  if (vector_exp) {
    // Exponentiate the four complete logarithms.
    exponential = cosmolike_exp4(logs);
  } else {
    double values[4];
    // Preserve scalar exp at the original angular remainder.
    simde_mm256_storeu_pd(values, logs);
    for (int lane = 0; lane < 4; lane++) values[lane] = exp(values[lane]);
    exponential = simde_mm256_loadu_pd(values);
  }
  // Convert the fallback powers to the same core units.
  return simde_mm256_mul_pd(exponential, simde_mm256_set1_pd(shell->inverse_volume));
}

// Evaluate one separation group with common angle coefficients and no
// intermediate angular-power rows. Pair powers can be either arbitrary
// [npair] inputs (single-shell API) or one compact [nk] mode row
// (pk_second == NULL, for a batched shell).
static void ratio_group_cov(
    const tree_ratio_shell_cov* shell, int nk, int nangle,
    const tree_ratio_group_cov* group,
    const double* mode_log10k, const double* pk_first, const double* pk_second,
    const double* weight, const double* const* log10s,
    const double* const* coeff_a, const double* const* coeff_sum,
    const double* f3_first, const double* f3_second, double* const* average
  )
{
  const int sep = group->sep;
  const double* angle_log = log10s[sep];
  const double* row_a = coeff_a[sep];
  const double* row_sum = coeff_sum[sep];
  double low[4], high[4], shift[4];
  size_t pairs[4];
  for (int lane = 0; lane < 4; lane++) {
    // Missing lanes duplicate the final valid pair, as in the old
    // ratio kernel. No output is written for those extra lanes.
    const int first = group->first+(lane < group->count ? lane : group->count-1);
    pairs[lane] = ratio_pair_index_cov(nk, first, sep);
    low[lane] = pk_second ? pk_first[pairs[lane]] : pk_first[first];
    high[lane] = pk_second ? pk_second[pairs[lane]] : pk_first[first+sep];
    // Retain the original addition order total_shift + log10(K).
    shift[lane] = shell->total_shift+mode_log10k[first];
  }

  // Pack the external powers and the four constant shifts once.
  const v4d vpk = simde_mm256_loadu_pd(low);
  const v4d vpq = simde_mm256_loadu_pd(high);
  const v4d vshift = simde_mm256_loadu_pd(shift);
  // Difference P_Q-P_K for the stable two-kernel combination.
  const v4d difference = simde_mm256_sub_pd(vpq, vpk);
  // Initialize each lane's three independent angular integrals.
  v4d integral_p = simde_mm256_setzero_pd();
  v4d integral_b = simde_mm256_setzero_pd();
  v4d integral_t = simde_mm256_setzero_pd();
  const int vector_end = nangle-(nangle%4);

  // scalar: at every angle add w*P_s, w*P_s*G and w*P_s*G^2 in
  // increasing node order for each pair. The four lanes never mix.
  for (int node = 0; node < nangle; node++) {
    // The shared relative log magnitude plus four shifted log modes.
    const v4d lg = simde_mm256_add_pd(simde_mm256_set1_pd(angle_log[node]), vshift);
    // Read the four internal linear powers without storing an angle row.
    const v4d power = ratio_power4_cov(shell, lg, node < vector_end);
    // Broadcast the two common F2 coefficients for this separation.
    const v4d va = simde_mm256_set1_pd(row_a[node]);
    const v4d vsum = simde_mm256_set1_pd(row_sum[node]);
    // G = A*(P_Q-P_K)+(A+B)*P_K, in the original order.
    const v4d vsum_pk = simde_mm256_mul_pd(vsum, vpk);
    const v4d vg = cosmo_fmadd4(va, difference, vsum_pk);
    // Weight each power at the current common angular node.
    const v4d vw = simde_mm256_set1_pd(weight[node]);
    const v4d weighted = simde_mm256_mul_pd(vw, power);
    // Square the combined kernel in the trispectrum term.
    const v4d vg2 = simde_mm256_mul_pd(vg, vg);
    // Accumulate in the original increasing angular order.
    integral_p = simde_mm256_add_pd(integral_p, weighted);
    integral_b = cosmo_fmadd4(weighted, vg, integral_b);
    integral_t = cosmo_fmadd4(weighted, vg2, integral_t);
  }

  double sums[3][4];
  // Restore the three sums to each pair's original upper-triangle slot.
  simde_mm256_storeu_pd(sums[0], integral_p);
  simde_mm256_storeu_pd(sums[1], integral_b);
  simde_mm256_storeu_pd(sums[2], integral_t);
  const double first_f3 = f3_first[sep];
  const double second_f3 = f3_second[sep];
  for (int lane = 0; lane < group->count; lane++) {
    const double p = low[lane];
    const double q = high[lane];
    const size_t pair = pairs[lane];
    average[0][pair] = sums[0][lane];
    average[1][pair] = (12.0/7.0)*p*q+2.0*sums[1][lane];
    average[2][pair] = 12.0*first_f3*p*p*q+12.0*second_f3*q*q*p
        +8.0*sums[2][lane];
  }
}

// Own one independently interpolated linear table per shell, then
// schedule the Cartesian product of shells and the separation groups.
// The group kernel and its increasing angle-node sum are the same as
// for the original single-shell ratio reader.
static void tree_averages_ratio_shells_cov(
    int na, int nk, int nangle,
    const double* a,  // [na]
    const double* const* mode_log10k,  // [na][nk]
    const double* const* pk_first,  // [na][nk] if pk_second is NULL
    const double* const* pk_second,  // otherwise two [na][npair] rows
    const double* const* pair_k,  // original single-shell [2][npair], or NULL
    const double* corner, const double* weight,
    const double* const* log10s, double shift,
    const double* ratios, const double* const* coeff_a,
    const double* const* coeff_sum,
    double* const* average,  // [3*na][npair]
    const char* caller
  )
{
#ifdef _OPENMP
  if (omp_in_parallel()) {
    log_fatal("%s requires serial entry",caller);
    exit(1);
  }
#endif
  if (na < 1 || nk < 1 || (uint64_t)nk*((uint64_t)nk+1)/2 > INT_MAX
      || !a || !mode_log10k || !pk_first || !average
      || !ratios || !coeff_a || !coeff_sum) {
    log_fatal("%s: invalid shell or mode dimensions",caller);
    exit(1);
  }
  const int npair = (int)((uint64_t)nk*((uint64_t)nk+1)/2);
  if (pair_k) {
    validate_tree_rule_cov(npair, nangle, pair_k, corner, weight, caller);
  } else {
    validate_tree_angle_rule_cov(nangle, corner, weight, caller);
  }

  double bound;
  if (!validate_ratio_logs_cov(nk, nangle, log10s, &bound)) {
    log_fatal("%s: invalid relative log wavenumbers",caller);
    exit(1);
  }

  // C++ validates the geometry matrices once. Also reject missing
  // rows or nonfinite ratio scalars from direct C callers.
  for (int sep = 0; sep < nk; sep++) {
    if (!isfinite(ratios[sep]) || !(ratios[sep] >= 1.0)
        || !coeff_a[sep] || !coeff_sum[sep]) {
      log_fatal("%s: invalid ratio geometry",caller);
      exit(1);
    }
  }
  for (int shell = 0; shell < na; shell++) {
    if (!mode_log10k[shell] || !pk_first[shell]
        || (pk_second && !pk_second[shell])
        || !average[(size_t)3*shell] || !average[(size_t)3*shell+1]
        || !average[(size_t)3*shell+2]) {
      log_fatal("%s: missing shell row",caller);
      exit(1);
    }
  }

  int ngroups = 0;
  tree_ratio_group_cov* groups = make_ratio_groups_cov(nk, &ngroups);
  double* f3 = malloc(2*(size_t)nk*sizeof(double));
  tree_ratio_shell_cov* shells = calloc((size_t)na, sizeof(*shells));
  int* valid = calloc((size_t)na, sizeof(*valid));
  if (!groups || !f3 || !shells || !valid ||
      (size_t)na > SIZE_MAX/(size_t)ngroups) {
    free(groups);
    free(f3);
    free(shells);
    free(valid);
    log_fatal("%s: allocation or task count failure",caller);
    exit(1);
  }
  for (int sep = 0; sep < nk; sep++) {
    // Every shell uses the same analytic F3 coefficients.
    f3[sep] = paired_f3_cov(1.0, ratios[sep]);
    f3[nk+sep] = paired_f3_cov(ratios[sep], 1.0);
  }

  // For the existing one-shell API, prepare the table before starting
  // the team, as before. Several shells can prepare concurrently.
  int invalid = 0;
  if (1 == na) {
    valid[0] = prepare_ratio_shell_cov(a[0], shift, &shells[0])
      && validate_ratio_shift_cov(nk, nangle, mode_log10k[0], log10s,
                                  shells[0].total_shift, bound);
    invalid = !valid[0];
  }
  const size_t ntasks = (size_t)na*(size_t)ngroups;
  #pragma omp parallel reduction(|:invalid)
  {
    if (na > 1) {
      #pragma omp for schedule(static)
      for (int shell = 0; shell < na; shell++) {
        // Prepare z-interpolated cells from this shell's actual a.
        // Each worker owns the allocation and one validity flag.
        valid[shell] = prepare_ratio_shell_cov(a[shell], shift, &shells[shell])
          && validate_ratio_shift_cov(nk, nangle, mode_log10k[shell], log10s,
                                      shells[shell].total_shift, bound);
        invalid|=!valid[shell];
      }
      // The for barrier publishes all tables and flags to every worker.
    }
    // A worker owns one shell and separation group through all angle nodes.
    // Groups contain one to four pairs, and invalid shells skip the work.
    // The AVX2 branch gives workers more groups as their queues empty.
#if defined(SIMDE_X86_AVX2_NATIVE)
    #pragma omp for schedule(guided)
#else
    #pragma omp for schedule(static)
#endif
    for (size_t task = 0; task < ntasks; task++) {
      const int shell = (int)(task/(size_t)ngroups);
      const int group = (int)(task%(size_t)ngroups);
      if (!valid[shell]) continue;
      ratio_group_cov(&shells[shell], nk, nangle, groups+group,
          mode_log10k[shell], pk_first[shell],
          pk_second ? pk_second[shell] : NULL,
          weight, log10s, coeff_a, coeff_sum, f3, f3+nk, average+(size_t)3*shell);
    }
  }
  for (int shell = 0; shell < na; shell++) free(shells[shell].cells);
  free(valid);
  free(shells);
  free(f3);
  free(groups);
  if (invalid) {
    log_fatal("%s: invalid linear table, shell or shifted log wavenumbers",caller);
    exit(1);
  }
}

// Preserve the arbitrary per-pair powers accepted by the single-shell
// API, including values that are not repeated on a mode axis.
void tree_averages_ratio_grouped_cov(
    int nk, int nangle, const double* const* k, const double* const* pk,
    const double* corner, const double* weight, double a,
    const double* mode_log10k, const double* const* log10s, double shift,
    const double* ratios, const double* const* coeff_a,
    const double* const* coeff_sum, double* const* average
  )
{
  if (!pk || !k) {
    log_fatal("%s: missing pair inputs",__func__);
    exit(1);
  }
  const double* mode_rows[1] = {mode_log10k};
  const double* pk_first[1] = {pk[0]};
  const double* pk_second[1] = {pk[1]};
  tree_averages_ratio_shells_cov(1, nk, nangle, &a, mode_rows, pk_first, pk_second, k,
      corner, weight, log10s, shift, ratios, coeff_a, coeff_sum, average, __func__);
}

// Compact powers and log-mode rows for several shells, with no repeated
// pair arrays. All outputs are assigned at their original triangle index.
void tree_averages_ratio_batch_cov(
    int na, int nk, int nangle, const double* a,
    const double* const* mode_log10k, const double* const* pk,
    const double* corner, const double* weight, const double* const* log10s,
    double shift, const double* ratios, const double* const* coeff_a,
    const double* const* coeff_sum, double* const* average
  )
{
  tree_averages_ratio_shells_cov(na, nk, nangle, a, mode_log10k, pk, NULL, NULL,
      corner, weight, log10s, shift, ratios, coeff_a, coeff_sum, average, __func__);
}


// ============================================================================
// [SECTION] RADIAL SNAPSHOT: LENSING EFFICIENCY AND FIELD WINDOWS
// ============================================================================


// ---------------------------------------------------------------------------
// Integrate each catalog's lensing efficiency on a covariance-owned grid.
//
// In a flat universe a foreground shell at chi lenses a source at chi'
// with efficiency (1-chi/chi'). Average over the normalized source density:
//
//   g(chi) = integral_chi^infinity dchi' n_chi(chi') (1-chi/chi')
//          = A(chi) - chi B(chi),
//   A = integral_amin^a da' n_z(z(a'))/a'^2,
//   B = integral_amin^a da' n_z(z(a'))/[a'^2 chi(a')].
//
// Here n_chi dchi' = n_z dz' and |dz'/da'| = 1/a'^2. A source behind the
// shell (chi' > chi) has a' < a, so "behind" becomes the interval from the
// far end amin up to the shell's own a.
//
// The two cumulative integrals avoid a separate nested integral for every
// foreground shell. This is the same factorization as g_tomo/g_lens in
// redshift_spline.c, with a covariance-owned grid and no foreground cut.
// Sources beyond amin are not counted, so amin must enclose every
// catalog's redshift support.
//
// The upper endpoint is the observer, a=1, where chi=0 and the B integrand
// n_z/(a^2 chi) is undefined. This implementation assumes n_z/chi tends to
// zero at the observer, as for a catalog with a positive lower-redshift
// cutoff, and assigns that limit explicitly.
//
// Checking n_z(0)=0 below is a necessary endpoint check; it does not
// establish the limiting behavior. Assigning a finite value avoids the NaN
// that 0/0 would produce. That value enters only B at the final node,
// where B is multiplied by chi=0, so g at the observer is A(a=1) whatever
// finite value is assigned.
//
// Parameters:
//   amin    - far end of the integration volume, 0 < amin < 1
//   nwindow - number of uniform-a samples from amin to 1, at least 2
//   nlens   - number of lens catalogs; fields 0..nlens-1 use the lens n(z)
//   nfield  - total number of catalogs, lenses followed by sources
//
// Returns [field][nwindow] g (dimensionless) on the uniform grid
// a = amin + node*da, allocated by malloc2d; the caller frees it. Linear
// interpolation of g uses direct arithmetic on this uniform grid.
// The two SIMD lanes are A and B, not parts of one sum: cumulative order
// is preserved. Each worker owns one field. No core table is changed.
// ---------------------------------------------------------------------------
static double** lensing_efficiency_cov(
    const double amin, // far endpoint of the supplied radial volume
    const int nwindow, // covariance grid size
    const int nlens,   // number of lens catalogs
    const int nfield   // total number of catalogs
  )
{
  const double da = (1.0-amin)/(nwindow-1);

  // geometry[0][node] and geometry[1][node] hold a and chi(a) on the
  // uniform grid; they are shared across fields. Each efficiency row
  // belongs to one field.
  double** geometry = (double**) malloc2d(2, nwindow);
  double** efficiency = (double**) malloc2d(nfield, nwindow);

  // Sample a uniformly from the far end to the observer. The last sample is
  // set to a=1 exactly, because amin+(nwindow-1)*da can miss 1 by rounding.
  // chi(a) is read from the core distance table, in c/H0.
  for (int node=0; node<nwindow; node++) {
    const double a = node == nwindow-1 ? 1.0 : amin+node*da;
    geometry[0][node] = a;
    geometry[1][node] = chi(a);
  }

  // The observer's distance is set to exactly 0, rather than the table's
  // interpolated value. It is never used as a divisor below.
  geometry[1][nwindow-1] = 0.0;

  // Matter at distance chi lenses only galaxies farther away, at chi'>chi.
  // Each such galaxy contributes the geometric factor 1-chi/chi'. Averaging
  // this factor over a catalog gives two simpler integrals: A is the
  // fraction of galaxies behind chi; B is that same fraction weighted by
  // 1/chi'. Their combination A-chi*B is the lensing efficiency g(chi).
  //
  // The grid begins at the far boundary and moves toward the observer as a
  // increases. Each step includes another slice of galaxies in A and B.
  // Keeping the accumulated values avoids reintegrating all the farther
  // slices at every distance.
  //
  // One loop iteration constructs this whole g row for one catalog, so
  // different OpenMP workers can own different catalogs independently.
  // SIMD lane 0 accumulates A and lane 1 accumulates B: both use the same
  // integration steps, but their integrands differ by the factor 1/chi'.
  int bad_field = nfield;
  #pragma omp parallel for schedule(static) reduction(min:bad_field)
  for (int field=0; field<nfield; field++) {
    // row is this catalog's output. restrict promises the compiler that no
    // other pointer used in this loop writes the same memory.
    double* restrict row = efficiency[field];

    // scalar: the same row with ordinary doubles, starting from
    // A = B = previous_A = previous_B = 0,
    //
    //   for (int node=0; node<nwindow; node++) {
    //     current_A = density;                   // n_z/a^2
    //     current_B = density*inverse_distance;  // n_z/(a^2 chi)
    //     if (node > 0) {
    //       A = fma(da/2, previous_A+current_A, A);
    //       B = fma(da/2, previous_B+current_B, B);
    //     }
    //     row[node] = A-distance*B;
    //     previous_A = current_A;
    //     previous_B = current_B;
    //   }
    //
    // density, inverse_distance and distance are the per-node values formed
    // at the top of the loop below. A counts the sources behind the shell;
    // B weights the same sources by 1/chi'. In the vector code lane 0 holds
    // every A quantity and lane 1 the matching B quantity: the lanes share
    // da/2 and the node order but are never added together.

    // vprevious = [previous_A, previous_B] = [0, 0] (setzero sets both lanes
    // to 0.0). These are the integrands n_z/a^2 and n_z/(a^2 chi) at the
    // preceding node; node 0 has no preceding node and does not use them.
    v2d vprevious = simde_mm_setzero_pd();

    // vintegral = [A, B] = [0, 0]: both cumulative integrals start at zero
    // at the far boundary a = amin, where no source has been counted yet.
    v2d vintegral = simde_mm_setzero_pd();

    // vhalf_step = [da/2, da/2]: set1 copies the scalar da/2 into both
    // lanes. A trapezoid is half the step size times the sum of the
    // integrand at its two endpoints.
    const v2d vhalf_step = simde_mm_set1_pd(da/2.0);

    // Moving to the next a sample adds the galaxies in one new radial slice.
    // Its contribution to A is the integral of n_z/a^2 across that interval;
    // for B the integrand is n_z/(a^2*chi). The 1/a^2 converts the catalog's
    // density per unit redshift into a density per unit scale factor.
    //
    // Each integrand is approximated as a straight line between its two
    // endpoint samples. The area below that line is the trapezoidal rule:
    //
    //   da*(previous+current)/2.
    //
    // The first node has no preceding interval, so both integrals remain
    // zero there. Later nodes add one such area per lane; SIMD applies the
    // same rule to A and B together without mixing them. At each node,
    // A-chi*B then gives g for matter at that node's distance.
    for (int node=0; node<nwindow; node++) {
      const double a = geometry[0][node];
      const double distance = geometry[1][node];
      const double z = 1.0/a-1.0;
      double density;

      // n_z is the catalog's normalized redshift distribution, read through
      // the core photo-z reader. Change variables from redshift to scale
      // factor: |dz/da| = 1/a^2.
      if (field < nlens) {
        density = nz_lens_photoz(z, field)/(a*a);
      } else {
        density = nz_source_photoz(z, field-nlens)/(a*a);
      }

      // At the observer chi=0, direct division would give 0/0 (or x/0 for a
      // catalog with sources at z=0). Use the assumed zero limit of n_z/chi
      // there, and reject a nonzero endpoint density (see the header).
      double inverse_distance = 0.0;
      if (node < nwindow-1) {
        inverse_distance = 1.0/distance;
      } else if (0.0 != density) {
        if (field < bad_field) {
          bad_field = field;
        }
        break;
      }

      // vcurrent = [current_A, current_B] = [n_z/a^2, n_z/(a^2 chi)], i.e.
      // [density, density*inverse_distance]. set_pd takes lane 1 first and
      // lane 0 last, so density lands in lane 0.
      const v2d vcurrent = simde_mm_set_pd(density*inverse_distance,
                                         density);

      if (node > 0) {
        // Add the two endpoint values separately for A and B; the lanes
        // do not add the two physical integrals to each other.
        const v2d vendpoints = simde_mm_add_pd(vprevious, vcurrent);

        // Append da*(previous+current)/2 to each cumulative integral.
        vintegral = simde_mm_fmadd_pd(vhalf_step, vendpoints, vintegral);
      }

      double integral[2];

      // integral[0..1] = [A, B]: storeu writes lane 0 to integral[0] and
      // lane 1 to integral[1]. This ordinary stack array needs no special
      // vector alignment.
      simde_mm_storeu_pd(integral, vintegral);

      // scalar: row[node] = A-distance*B, the lensing efficiency g for
      // matter at this node's distance.
      row[node] = integral[0]-distance*integral[1];

      // The current integrands become the next trapezoid's old endpoints.
      vprevious = vcurrent;
    }
  }

  if (bad_field < nfield) {
    log_fatal("lensing_efficiency_cov needs n(z=0)=0 in field %d", bad_field);
    exit(1);
  }

  // geometry was scratch for this function; efficiency belongs to the caller.
  free(geometry);
  return efficiency;
}


// ---------------------------------------------------------------------------
// Fill the distances and field windows of a snapshot at its radial samples.
//
// Both radial builders call this helper: radial_inputs_cov with
// Gauss-Legendre nodes for Limber quadrature, radial_logchi_cov with
// uniform ln(chi) samples for FFTLog. Their sample positions differ, but
// the efficiency interpolation and catalog conventions must not differ, so
// one function forms every window.
//
// On entry geometry[0] holds each sample's scale factor a and geometry[3]
// its quadrature weight in a (zero for the FFTLog samples, which carry no
// weight). The helper then writes, in c/H0 units,
//
//   geometry[1] = chi(a),  geometry[2] = f_K(chi),  geometry[3] *= |dchi/da|,
//
// so the last row becomes a positive distance weight. For each catalog it
// writes the windows, all in (c/H0)^-1:
//
//   lens:    window[0] = b1(z) n_l(z) H/H0                  galaxy density
//            window[1] = b_mag (3/2) Omega_m (f_K/a) g_l    magnification
//            window[3] = b2(z) n_l(z) H/H0                  quadratic bias
//            window[4] = bs2(z) n_l(z) H/H0                 tidal bias
//   source:  window[0] = n_s(z) H/H0                        source density
//            window[1] = (3/2) Omega_m (f_K/a) g_s          lensing W_kappa
//            window[2] = -C1(z) n_s(z) H/H0                 signed NLA
//
// H/H0 = dz/dchi in these units converts a density per unit redshift into
// a density per unit distance, and g is the efficiency of
// lensing_efficiency_cov. The NLA amplitude is
//
//   C1 = IA_A1_Z1 = A1(z) Omega_m c1rhocrit_ia/D(a),
//
// with A1 the alignment amplitude, c1rhocrit_ia the conventional
// alignment normalization constant and D the linear growth factor.
//
// C1 is positive for a positive A1. With the minus sign in the window, a
// positive amplitude gives a negative GI correlation (the lensing shear G
// of one source correlated with the intrinsic alignment I of another).
// Source window[2] stays zero unless include_ia is 1; lens window[2] is
// always zero.
//
// b2 and bs2 are the core's quadratic and tidal galaxy biases (gb2, gbs2
// of bias.c), in the normalization of the galaxy overdensity
// delta_g = b1 delta + (b2/2) delta^2 + (bs2/2) s^2, with s^2 the square
// of the tidal field. Windows 3 and 4 are zero when those biases are zero,
// and only oneloop_bias_spectra_cov reads them: every other consumer of
// the snapshot keeps the linear-bias model of window[0].
//
// Parameters:
//   radial     - snapshot with nnode, nlens, nsource, geometry[0] and
//                geometry[3] set; its other rows are overwritten
//   amin       - far end of the efficiency grid; amin <= a < 1 at every
//                sample
//   nwindow    - uniform-a samples of the cumulative efficiencies
//   include_ia - 1 adds the signed NLA window; 0 leaves window[2] zero
//
// The efficiency table is a temporary owned and freed here. Lazy core
// readers are warmed serially before the OpenMP loops.
// ---------------------------------------------------------------------------
static void fill_radial_cov(
    struct radial_cov* radial, // owner of geometry and window arrays
    const double amin,         // far edge for cumulative efficiencies
    const int nwindow,         // uniform-a efficiency samples
    const int include_ia       // include the signed linear alignment field
  )
{
  const int nfield = radial->nlens+radial->nsource;

  // the lens windows carry b1 and no selection term (gsel, bias.c)
  selection_unsupported("the covariance spectra (fill_radial_cov)");

  // --- 1. WARM THE CORE READERS BEFORE PARALLEL SAMPLING ---

  // Some core readers build lazy tables on their first call (the photo-z
  // n(z) readers, for example). Call each one once here, serially, so the
  // OpenMP workers below only read finished tables.
  //
  // The first sample's distance, H/H0 and growth only supply arguments for
  // those calls: chi_all, hoverh0v2 and growfac keep no static state.
  const double a_first = radial->geometry[0][0];
  const struct chis distance = chi_all(a_first);
  const double hubble_first = hoverh0v2(a_first, distance.dchida);
  const double growth_first = growfac(a_first);

  // Visit each catalog once to trigger any lazy core table construction.
  // This serial pass prepares the density, bias and IA readers for the
  // parallel loops: the n(z) readers behind W_gal and W_source are also the
  // ones that lensing_efficiency_cov calls from its workers. It does not
  // compute the covariance windows yet.
  for (int field=0; field<nfield; field++) {
    if (field < radial->nlens) {
      (void) W_gal(a_first, field, hubble_first);
      (void) gb1(1.0/a_first-1.0, field);
      (void) gb2(1.0/a_first-1.0, field);
      (void) gbs2(1.0/a_first-1.0, field);
      (void) gbmag(0.0, field);
    } else {
      const int source = field-radial->nlens;
      (void) W_source(a_first, source, hubble_first);
      if (include_ia) {
        (void) IA_A1_Z1(a_first, growth_first, source);
      }
    }
  }

  // --- 2. TABULATE THE LENSING EFFICIENCY ON A UNIFORM a GRID ---

  // g(chi) is needed at every radial sample, but its cumulative integrals
  // are cheapest on their own uniform grid in a: one ordered pass builds a
  // whole row, and the two grid points that bracket any a follow from one
  // multiplication by inv_da, with no search. The samples themselves are
  // the caller's (Gauss-Legendre nodes or uniform ln(chi) points).
  double** efficiency = lensing_efficiency_cov(amin, nwindow,
                                               radial->nlens, nfield);
  const double inv_da = (nwindow-1)/(1.0-amin);

  // --- 3. CONVERT THE MEASURE AND SAMPLE EACH FIELD WINDOW ---

  // Projected correlations add contributions along the line of sight,
  // weighted by how strongly each catalog responds at that distance. These
  // windows include local galaxy density, lensing by foreground matter, and
  // intrinsic alignment. They must refer to the same shells so their
  // products later describe correlations of the same matter.
  //
  // One iteration is one radial sample: its worker fills the geometry and
  // every catalog's windows there, so no two workers write the same entry.
  // Convert the sample's da weight with |dchi/da|: increasing a moves
  // toward the observer, but the physical integration measure must remain
  // a positive distance interval.
  int bad_node = radial->nnode;
  #pragma omp parallel for schedule(static) reduction(min:bad_node)
  for (int node=0; node<radial->nnode; node++) {
    const double a = radial->geometry[0][node];
    const double z = 1.0/a-1.0;
    const struct chis distance = chi_all(a);
    const double fk = f_K(distance.chi);

    // f_K must be positive (a sample at the observer would give 0), and so
    // must |dchi/da| (a nonpositive value means a broken distance table).
    // The negated comparisons !(x > 0) also reject NaN, for which every
    // comparison is false.
    if (!(fk > 0.0)
        || !(distance.dchida > 0.0)) {
      if (node < bad_node) {
        bad_node = node;
      }
      continue;
    }

    // H/H0 = 1/(a^2 |dchi/da|) from the same table lookup, and the growth
    // factor D(a), normalized to D(1)=1, for the NLA amplitude.
    const double hubble = hoverh0v2(a, distance.dchida);
    const double growth = growfac(a);

    // chi_all returns the positive magnitude |dchi/da|. Thus multiplying
    // the positive Gaussian da weight gives a positive dchi measure (an
    // FFTLog sample's zero weight stays zero).
    radial->geometry[1][node] = distance.chi;
    radial->geometry[2][node] = fk;
    radial->geometry[3][node] *= distance.dchida;

    // Direct indexing on the uniform efficiency grid: position counts grid
    // steps from amin, its integer part selects the left grid point and the
    // fraction blends the two neighbours. Rounding can place the last
    // query at nwindow-1; use the last cell and its right endpoint there.
    //
    // prefactor = 1.5 Omega_m f_K/a is the lensing-kernel factor
    // (3/2) Omega_m (H0/c)^2 f_K/a in c/H0 units; times g it gives a
    // lensing window in (c/H0)^-1.
    const double position = (a-amin)*inv_da;
    const int left = (int) fmin(nwindow-2, fmax(0.0, position));
    const double fraction = fmin(1.0, fmax(0.0, position-left));
    const double prefactor = 1.5*cosmology.Omega_m*fk/a;

    // At this fixed distance, interpolate each catalog's efficiency and
    // form its physical windows (table in the header). Store contributions
    // separately because their ell-dependent factors are supplied later, by
    // limber_spectra_cov or by the FFTLog kernels.
    for (int field=0; field<nfield; field++) {
      // Interpolate g between its two bracketing uniform-a samples.
      const double g = (1.0-fraction)*efficiency[field][left]
                       +fraction*efficiency[field][left+1];

      if (field < radial->nlens) {
        // Galaxy density b1 n_l H/H0 and magnification b_mag W_mag have
        // different ell factors; keep their radial windows separate until
        // the spectrum stage. The quadratic and tidal bias densities
        // b2 n_l H/H0 and bs2 n_l H/H0 share the same n_l H/H0; they
        // multiply one-loop templates instead of the matter power.
        const double density = W_gal(a, field, hubble);
        radial->window[0][field][node] = gb1(z, field)*density;
        radial->window[1][field][node] = gbmag(z, field)
                                       *prefactor*g;
        radial->window[3][field][node] = gb2(z, field)*density;
        radial->window[4][field][node] = gbs2(z, field)*density;
      } else {
        // Store the source density n_s H/H0 (the radial weight of the TATT
        // terms in tatt_spectra_cov, also exported for audits), the lensing
        // window W_kappa, and the signed NLA term -C1 n_s H/H0 in its own
        // role.
        const int source = field-radial->nlens;
        radial->window[0][field][node] = W_source(a, source, hubble);
        radial->window[1][field][node] = prefactor*g;
        if (include_ia) {
          radial->window[2][field][node] = -W_source(a, source, hubble)
                                         *IA_A1_Z1(a, growth, source);
        }
      }
    }
  }

  if (bad_node < radial->nnode) {
    log_fatal("radial_inputs_cov: nonpositive distance or measure at "
              "a=%g; check the distance table and panel endpoints",
              radial->geometry[0][bad_node]);
    exit(1);
  }
  free(efficiency);
}


// ---------------------------------------------------------------------------
// Sample the radial windows on a common, positive quadrature rule.
//
// A projected field is A(n) = integral dchi W_A(chi) delta(chi*n).
// In the Limber approximation its cross spectrum with B is
//
//   C_AB(ell) = integral dchi W_A W_B P((ell+1/2)/f_K, a)/f_K^2.
//
// See the Limber projection of Krause & Eifler, arXiv:1601.05779. Their
// flat-sky expression uses k = ell/chi; the core and this file use the
// extended Limber wavenumber (ell+1/2)/f_K (LoVerde & Afshordi,
// arXiv:0809.5112), and limber_spectra_cov below adds the core's spin and
// magnification transfer factors.
//
// Use the same chi nodes for every pair, including pairs absent from the
// measured data vector. At each node W_A W_B is an outer product. With
// positive integration weights and P >= 0, their sum is a positive
// semidefinite field matrix. A negative cross spectrum is allowed: two
// windows can have opposite signs because of magnification or alignment.
//
// The input intervals are in scale factor, which runs in the opposite
// direction to distance. geometry[3] stores da * |dchi/da|, a positive
// distance measure. It does not contain f_K^-2: SSC and cNG need different
// distance powers and reuse this same geometry.
//
// Separate window contributions have distinct multipole dependence:
//
//   lens:   window[0] = b1 n_l(z) H/H0; window[1] = b_mag W_mag;
//   source: window[0] = n_s(z) H/H0, the unbiased source density;
//           window[1] = W_kappa; window[2] = -C1 n_s(z) H/H0.
//
// The NLA contribution already includes the source density in window[2].
// Higher-order TATT terms use window[0] directly as their radial weight.
// All windows have units of inverse distance.
//
// The field windows here are linear in the matter density. Two other
// contributions are added later:
//
//   - TATT terms beyond NLA are quadratic in the tidal and density fields,
//     so a single deterministic field window cannot represent them;
//     tatt_spectra_cov adds them;
//   - one-loop galaxy-bias terms are added by oneloop_bias_spectra_cov,
//     from the bias windows 3 and 4.
//
// Parameters and ownership:
//   npanel, a_edges - common integration intervals, strictly inside (0,1)
//   nquad - Gauss-Legendre nodes per interval, one of the tabulated sizes
//           64, 96, 128, 256, 512, 1024, 2048, 4096, 8192
//   nwindow - number of uniform-a samples for cumulative efficiencies
//   include_ia - include the core's NLA amplitude when 1; otherwise omit IA
// Returns a heap-owned snapshot; release it with free_radial_cov.
//
// There is no persistent covariance cache. Recreate the snapshot after a
// cosmology, photo-z, bias, IA or redshift-distribution change. Some core
// readers build lazy tables on first use; fill_radial_cov calls them
// serially before its parallel loops. Call this entry outside any OpenMP
// region.
// ---------------------------------------------------------------------------
struct radial_cov* radial_inputs_cov(
    const int npanel,       // number of common integration panels
    const double* a_edges,  // increasing scale-factor edges
    const int nquad,        // tabulated nodes per panel
    const int nwindow,      // cumulative lensing-efficiency grid size
    const int include_ia    // whether to include NLA
  )
{
  // Reject unsupported inputs before allocating anything. The efficiency
  // factor 1-chi/chi' holds only in flat space; Gauss-Legendre rules exist
  // only at the tabulated sizes; the IA window here is the linear (NLA)
  // part shared by NLA and TATT; and the panel edges must increase
  // strictly inside (0,1), so that every node lies between the far end and
  // the observer.
  if (npanel < 1
      || nwindow < 2
      || redshift.clustering_nbin < 1
      || redshift.shear_nbin < 1
      || (0 != include_ia
          && 1 != include_ia)) {
    log_fatal("radial_inputs_cov needs panels, nwindow >= 2, bins, "
              "and include_ia = 0 or 1");
    exit(1);
  }
  if (fabs(cosmology.Omega_m+cosmology.Omega_v-1.0) > 1.e-10) {
    log_fatal("radial_inputs_cov lensing efficiency requires flat geometry");
    exit(1);
  }
  if (64 != nquad
      && 96 != nquad
      && 128 != nquad
      && 256 != nquad
      && 512 != nquad
      && 1024 != nquad
      && 2048 != nquad
      && 4096 != nquad
      && 8192 != nquad) {
    log_fatal("radial_inputs_cov: nquad=%d is not a supported "
              "fixed rule (64,96,128,256,512,1024,2048,4096,8192)", nquad);
    exit(1);
  }
  if (include_ia
      && nuisance.IA_MODEL != IA_MODEL_NLA
      && nuisance.IA_MODEL != IA_MODEL_TATT) {
    log_fatal("radial_inputs_cov supports NLA/TATT linear windows; IA_MODEL=%d",
              nuisance.IA_MODEL);
    exit(1);
  }
  for (int edge=0; edge<=npanel; edge++) {
    if (!isfinite(a_edges[edge])
        || a_edges[edge] <= 0.0
        || a_edges[edge] >= 1.0
        || (edge > 0
            && a_edges[edge] <= a_edges[edge-1])) {
      log_fatal("radial_inputs_cov: edge %d = %g; supply strictly "
                "increasing scale factors inside (0,1)",
                edge, a_edges[edge]);
      exit(1);
    }
  }

  // --- 1. ALLOCATE THE SHARED RADIAL SNAPSHOT ---

  // Allocate by physical role, rather than one allocation per field.
  // malloc2d/malloc3d (basics.c) return one block whose rows each start at
  // a 64-byte boundary, so a few unused padding doubles can sit between
  // rows. Free each parent once, and never treat the block as one flat
  // array for memset or memcpy (zero3d skips the padding).
  struct radial_cov* radial = malloc(sizeof(*radial));
  if (NULL == radial) {
    log_fatal("radial_inputs_cov: cannot allocate the snapshot");
    exit(1);
  }

  radial->nnode = npanel*nquad;
  radial->nlens = redshift.clustering_nbin;
  radial->nsource = redshift.shear_nbin;
  const int nfield = radial->nlens + radial->nsource;

  // geometry[4][node]: a, chi, f_K and dchi weight. window[5][field][node]:
  // density, lensing/magnification, signed intrinsic alignment, and the
  // quadratic- and tidal-bias densities (spectra_cov.h). Roles a field does
  // not use (lens window[2], source window[2] without IA, source windows 3
  // and 4) stay zero.
  radial->geometry = (double**) malloc2d(4, radial->nnode);
  radial->window = (double***) malloc3d(5, nfield, radial->nnode);
  zero3d(radial->window, 5, nfield, radial->nnode);

  // --- 2. MAP THE GAUSS-LEGENDRE RULE ONTO EVERY PANEL ---

  // An n-node Gauss-Legendre rule integrates polynomials of degree 2n-1
  // exactly on one interval. Mapping the tabulated rule onto each panel
  // [a_edges[p], a_edges[p+1]] gives nodes strictly inside the panel and
  // positive weights that already include the panel half-width.
  gsl_integration_glfixed_table* rule = malloc_gslint_glfixed(nquad);

  // Map the Gaussian rule onto each scale-factor panel, then concatenate
  // its samples into geometry's common a and da-weight rows.
  for (int panel=0; panel<npanel; panel++) {
    // One node supplies an a value and its positive integration weight;
    // its global index identifies the same shell in every field window.
    for (int node=0; node<nquad; node++) {
      const int index = panel*nquad+node;
      double a;       // quadrature abscissa in this scale-factor interval
      double weight;  // positive quadrature weight, including interval width

      gsl_integration_glfixed_point(a_edges[panel], a_edges[panel+1],
                                    node, &a, &weight, rule);

      // Retain the da weight here; the next stage multiplies by |dchi/da|.
      radial->geometry[0][index] = a;
      radial->geometry[3][index] = weight;
    }
  }

  gsl_integration_glfixed_table_free(rule);

  // --- 3. CONVERT THE WEIGHTS AND FILL THE FIELD WINDOWS ---

  // a_edges[0] is the far end of the volume, so it also starts the
  // cumulative efficiency grid.
  fill_radial_cov(radial, a_edges[0], nwindow, include_ia);
  return radial;
}


// ---------------------------------------------------------------------------
// Sample the same field windows uniformly in ln(chi) for FFTLog.
//
// FFTLog transforms a function sampled at equal steps in ln(chi):
//
//   chi_n = chi_min exp(n*step),  step = ln(chi_max/chi_min)/(nchi-1),
//
// with chi_max = chi(amin) and n = 0..nchi-1. The lower distance is
// positive because ln(0) is undefined. Its omitted foreground must be
// tested by lowering chi_min; it is not the zero padding of the FFT. The
// far distance corresponds to amin, which must enclose every catalog.
//
// Multiplying the number of intervals nchi-1 by an integer keeps every
// old node. The shared fill keeps the Limber and non-Limber window models
// identical.
//
// These samples carry no quadrature weight: FFTLog supplies its own
// dln(chi) measure, so geometry[3] is zero.
//
// Parameters:
//   amin       - scale factor at the far boundary
//   chi_min    - near distance in c/H0, 0 < chi_min < chi(amin)
//   nchi       - samples including both endpoints, at least 3
//   nwindow    - uniform-a samples of the cumulative efficiencies, >= 2
//   include_ia - 1 adds the signed NLA source window
// Returns a heap-owned snapshot; release it with free_radial_cov. Call
// outside OpenMP, after radial_inputs_cov has validated the cosmology and
// catalog setup; this builder checks only its own grid.
// ---------------------------------------------------------------------------
struct radial_cov* radial_logchi_cov(
    const double amin,      // far boundary in scale factor
    const double chi_min,   // positive near distance, in c/H0
    const int nchi,         // physical samples, including both endpoints
    const int nwindow,      // uniform-a efficiency grid
    const int include_ia    // signed NLA source contribution
  )
{
  // The far boundary sets the largest distance. Reject fewer than 3
  // samples, a nonpositive near distance (ln(0) is undefined), a near
  // distance at or beyond the far one, and fewer than 2 efficiency samples.
  const double chi_max = chi(amin);
  if (nchi < 3
      || chi_min <= 0.0
      || chi_min >= chi_max
      || nwindow < 2) {
    log_fatal("radial_logchi_cov: invalid distance or window grid");
    exit(1);
  }

  // This discarded call only evaluates a(chi_min); a_chi keeps no static
  // state (cosmo3D.c), so it prepares nothing for the serial loop below.
  (void) a_chi(chi_min);

  // Same grouped layout as radial_inputs_cov: geometry[4][node] and
  // window[5][field][node], with unused roles left at zero.
  struct radial_cov* radial = malloc(sizeof(*radial));
  if (NULL == radial) {
    log_fatal("radial_logchi_cov: workspace allocation failed");
    exit(1);
  }
  radial->nnode = nchi;
  radial->nlens = redshift.clustering_nbin;
  radial->nsource = redshift.shear_nbin;
  const int nfield = radial->nlens+radial->nsource;
  radial->geometry = (double**) malloc2d(4, nchi);
  radial->window = (double***) malloc3d(5, nfield, nchi);
  zero3d(radial->window, 5, nfield, nchi);

  // Logarithmic step between neighbouring samples.
  const double step = log(chi_max/chi_min)/(nchi-1);

  // FFTLog integrates in log distance itself, so these samples carry no
  // Gaussian da measure. Store zero in that unused row explicitly.
  // The far node takes amin exactly, rather than the a_chi inversion of
  // chi_min*exp((nchi-1)*step), which can differ from amin by rounding;
  // the far sample then coincides with the first efficiency grid point.
  for (int node=0; node<nchi; node++) {
    const double distance = chi_min*exp(node*step);
    radial->geometry[0][node] = node == nchi-1 ? amin : a_chi(distance);
    radial->geometry[3][node] = 0.0;
  }

  // Distances, measure conversion and windows, as for the Limber nodes.
  fill_radial_cov(radial, amin, nwindow, include_ia);
  return radial;
}


// Release the grouped arrays and their owner. Each grouped array is one
// malloc2d/malloc3d block, so one free releases all its rows; no other
// object owns a row. A NULL argument returns at once, as free(NULL) does.
void free_radial_cov(struct radial_cov* radial)
{
  if (NULL == radial) {
    return;
  }
  free(radial->window);
  free(radial->geometry);
  free(radial);
}


// ============================================================================
// [SECTION] ALL-PAIRS LIMBER SPECTRA
// ============================================================================


// Limit temporary power, window and loop tables to this many multipoles.
// Each block uses all radial nodes and writes the original output indices.
enum { LIMBER_ELL_BLOCK = 256 };

// ---------------------------------------------------------------------------
// Build all Limber field spectra, with common windows and radial nodes.
//
// For fields A and B with complete windows W_A, W_B at multipole ell,
//
//   C_AB(ell) = integral dchi W_A W_B P(k,a)/f_K^2,  k = (ell+1/2)/f_K,
//
// which on the snapshot's radial rule becomes, for each output,
//
//   C_AB = sum_p [dchi_p P_p/f_K,p^2] W_A,p W_B,p,
//
// with p the radial node and dchi_p = geometry[3][p].
//
// First precompute the spectrum and complete field windows. This hoists
// power-spectrum reads and RSD evaluations out of the field-pair loop.
// Then integrate pairs in groups of two. The two SIMD lanes accumulate
// two different spectra, each in increasing radial-node order. Threads
// own different (ell, pair-group) outputs; there is no cross-thread sum.
//
// The complete windows multiply the base windows by angular factors:
//
//   lens:   W = b1 n_l H/H0 + [ell(ell+1)/(ell+1/2)^2] b_mag W_mag
//               (+ the RSD window when requested)
//   source: W = [sqrt((ell-1) ell (ell+1) (ell+2))/(ell+1/2)^2]
//               (W_kappa - C1 n_s H/H0)
//
// Magnification and shear come from angular derivatives of the lensing
// potential. W_kappa assumes the flat-sky value (k f_K)^2 = (ell+1/2)^2
// for those derivatives, which cancels the 1/k^2 of the Poisson equation.
//
// On the sphere the convergence that magnifies lens counts carries the
// Laplacian eigenvalue ell(ell+1), and the shear carries the spin-2 factor
// sqrt((ell+2)!/(ell-2)!). The ratios above restore them and tend to 1 at
// high ell. The core applies the shear factor to the NLA term too, since
// the alignment is also a spin-2 field.
//
// If requested, the same RSD window is added to each lens wherever that
// field appears, including lens-source pairs. Using RSD for gg
// (galaxy-galaxy) but not gs (galaxy-shear) would describe two different
// random fields with the same name and would lose the positive-semidefinite
// construction.
//
// The source rows already are spectra of the observed shear: the factor
// sqrt[(ell-1) ell (ell+1) (ell+2)]/(ell+1/2)^2 above is its spin-2 factor.
// Use them unchanged with the standard kernels d^ell_(2,+-2), d^ell_(2,0).
//
// The real-space kernels of cosmo2D.c contain one more factor per source
// leg, R_ell = sqrt[(ell-1)(ell+2)/(ell(ell+1))] (gaussian_cov.c). Multiply
// by R_ell only to reproduce those kernels, never for white shape noise.
//
// Parameters:
//   radial - current snapshot from radial_inputs_cov
//   nell, ell - caller's multipole grid, finite and >= 1 (does not alter
//               Ntable)
//   linear - power model: 0 = the core's run-mode Pdelta(k,a);
//            1 = p_lin(k,a); 2 = D(a)^2 p_lin(k,1), the separable linear
//            field that the non-Limber correction subtracts
//   include_rsd - one common lens-field choice, 0 or 1
//   spectra - caller-owned triangular pair rows, each of length nell
//
// Output and inputs must not overlap. Array entries are overwritten.
// Scratch is grouped by role and released before return. This function
// reads the current core P tables, so the snapshot and core must describe
// the same cosmology. There is no covariance cache or hidden boost.
// ---------------------------------------------------------------------------
void limber_spectra_cov(
    const struct radial_cov* radial, // shared radial rule and base windows
    const int nell,                 // number of multipole nodes
    const double* ell,              // supplied multipoles
    const int linear,               // power mode 0, 1 or 2 (see above)
    const int include_rsd,          // common lens RSD choice
    double* const* spectra          // out: Limber C_ell per field pair
  )
{
  // Reject an empty grid, an unknown power or RSD mode, and multipoles
  // below 1, where the spin-2 factor would take the square root of a
  // negative number.
  if (nell < 1
      || (0 != linear
          && 1 != linear
          && 2 != linear)
      || (0 != include_rsd
          && 1 != include_rsd)) {
    log_fatal("limber_spectra_cov needs nell > 0, power mode 0..2 and RSD 0/1");
    exit(1);
  }
  // the covariance's RSD fields carry no redshift-space counterterm
  if (1 == include_rsd) {
    for (int i=0; i<redshift.clustering_nbin; i++) {
      if (0.0 != galpha2(i)) {
        log_fatal("limber_spectra_cov: alpha_2 = %g in lens bin %d, but the "
                  "covariance omits the alpha_2 counterterm: set alpha_2 = 0 "
                  "or turn RSD off for the covariance", galpha2(i), i);
        exit(1);
      }
    }
  }
  for (int index=0; index<nell; index++) {
    if (!isfinite(ell[index])
        || ell[index] < 1.0) {
      log_fatal("limber_spectra_cov: ell[%d]=%g; need finite ell >= 1",
                index, ell[index]);
      exit(1);
    }
  }

  // nnode radial nodes; nfield fields, lenses first; npair unordered pairs
  // (A,B) with A <= B, the triangle of the symmetric field matrix.
  const int nnode = radial->nnode;
  const int nfield = radial->nlens+radial->nsource;
  const int npair = nfield*(nfield+1)/2;

  // --- 1. ENUMERATE ALL FIELD PAIRS AND PREPARE SHARED READERS ---

  // Include pairs excluded from the data vector: the Wick contractions of
  // retained observables can still need those cross spectra. Wick's
  // theorem writes a Gaussian four-point function as the sum, over the
  // three ways to pair the four fields, of products of two-point functions.
  //
  // pairs[0] and pairs[1] hold the two field indices of each output row,
  // in the i-major order (0,0),(0,1),...,(0,n-1),(1,1),... of
  // spectra_cov.h.
  int** pairs = (int**) malloc2d_int(2, npair);
  int pair = 0;

  for (int first=0; first<nfield; first++) {
    for (int second=first; second<nfield; second++) {
      pairs[0][pair] = first;
      pairs[1][pair] = second;
      pair++;
    }
  }

  // The two power roles hold k and P at each node of one multipole
  // tile. After the batched power read, role 0 stores dchi*P/f_K^2.
  // Transpose that role once into ell-major radial rows for the
  // pair integrations. Complete windows remain ell-major as before:
  // in particular shear still multiplies each source window before
  // either pair product, preserving the original rounding.
  const int capacity = nell < LIMBER_ELL_BLOCK
      ? nell : LIMBER_ELL_BLOCK;
  double*** power = (double***)malloc3d(2, nnode, capacity);
  double** power_t = (double**)malloc2d(capacity, nnode);
  double*** window = (double***)malloc3d(capacity, nfield, nnode);
  // Only RSD needs the second scale factor shared by all lens fields.
  double** shifted_a = include_rsd ? (double**)malloc2d(capacity, nnode) : NULL;

  // Touch shared core state serially before the workers read it. The
  // Pdelta call writes the run-mode latch when the run mode is "linear"
  // (see power_rows_cov); p_lin keeps no state, so its call is only a
  // harmless read. W_RSD reads the lens n(z), whose reader can build lazy
  // tables on first use; a_chi keeps no static state.
  if (linear) {
    (void) p_lin(1.0, radial->geometry[0][0]);
  } else {
    (void) Pdelta(1.0, radial->geometry[0][0]);
  }
  if (include_rsd) {
    const double a = radial->geometry[0][0];
    (void) a_chi(radial->geometry[1][0]);
    (void) W_RSD(ell[0]+0.5, a, a, 0);
  }

  // Largest tabulated distance, converted from Mpc/h to c/H0. The shifted
  // RSD shell below must stay inside the table.
  const double chi_max = cosmology.chi[1][Ntable.chi_nz-1]
                         /cosmology.coverH0;

  // --- 2. READ AND TRANSPOSE ONE MULTIPOLE TILE AT A TIME ---
  //
  // Every tile retains the full quadrature rule. The scalar arbitrary-k
  // power readers evaluate each sample using the same expressions
  // regardless of the length of the input row.

  double outside = 0.0;
  const int ngroup = npair/4+(npair%4 != 0);
  for (int ell_start = 0; ell_start < nell; ) {
    const int count_ell = nell-ell_start < capacity ? nell-ell_start : capacity;
    const double* tile = ell+ell_start;

    // The power reader consumes contiguous multipole rows at each node.
    #pragma omp parallel for schedule(static)
    for (int node=0; node<nnode; node++) {
      const double a = radial->geometry[0][node];
      const double fk = radial->geometry[2][node];
      double* restrict k = power[0][node];
      double* restrict pk = power[1][node];

      for (int index = 0; index < count_ell; index++) {
        k[index] = (tile[index]+0.5)/fk;
      }
      if (2 == linear) {
        // Matched separable field: read the a=1 anchor, then apply
        // exactly the supplied growth squared.
        p_lin_at_a(1.0, k, count_ell, pk);
        const double growth = growfac(a);
        for (int index = 0; index < count_ell; index++) {
          pk[index]*=growth*growth;
        }
      } else if (linear) {
        p_lin_at_a(a, k, count_ell, pk);
      } else {
        Pdelta_at_a(a, k, count_ell, pk);
      }
      for (int index = 0; index < count_ell; index++) {
        k[index] = radial->geometry[3][node]*pk[index]/(fk*fk);
      }
    }

    // Prepare complete windows for each local ell and transpose its
    // common power measure. Each field's radial row is contiguous.
    #pragma omp parallel for schedule(static) reduction(max:outside)
    for (int index = 0; index < count_ell; index++) {
      const double l = tile[index];
      const double ell_shift = l+0.5;
      const double magnification = l*(l+1.0)/(ell_shift*ell_shift);
      const double shear = sqrt((l-1.0)*l*(l+1.0)*(l+2.0))
          /(ell_shift*ell_shift);

      int invalid = 0;
      for (int node=0; node<nnode; node++) {
        // Copy the already rounded measure; this changes only its layout.
        power_t[index][node] = power[0][node][index];
        if (include_rsd) {
          // W_RSD shares the same shifted shell across the lenses.
          const double chi_shift = radial->geometry[1][node]
              *(ell_shift+1.0)/ell_shift;
          if (chi_shift > chi_max) {
            if (chi_shift > outside) outside = chi_shift;
            invalid = 1;
            continue;
          }
          shifted_a[index][node] = a_chi(chi_shift);
        }
      }
      // A bad RSD shell is reported serially after visiting all tiles.
      // Its field windows must never enter an integral.
      if (invalid) continue;
      for (int field=0; field<nfield; field++) {
        double* target = window[index][field];
        if (field < radial->nlens) {
          for (int node = 0; node < nnode; node++) {
            double value = radial->window[0][field][node]
                +magnification*radial->window[1][field][node];
            if (include_rsd) {
              value+=W_RSD(ell_shift, radial->geometry[0][node],
                  shifted_a[index][node], field);
            }
            target[node] = value;
          }
        } else {
          for (int node = 0; node < nnode; node++) {
            target[node] = shear*(radial->window[1][field][node]
                +radial->window[2][field][node]);
          }
        }
      }
    }

    // Preserve the original fatal RSD check and its maximum over the
    // entire requested grid, even if an earlier tile had an invalid shell.
    if (outside > chi_max) {
      ell_start+=count_ell;
      continue;
    }

    // --- 3. INTEGRATE EACH FIELD PAIR ON THE SAME RADIAL RULE ---

    // In Limber, a shared shell contributes W_A*W_B*P*dchi/f_K^2 to C_AB.
    // Multiplying the two windows selects matter to which both fields
    // respond; summing over shells gives their projected cross spectrum.
    // Use the same positive integration rule for every pair so this remains
    // a consistent matrix of field correlations, including unmeasured pairs
    // needed by the covariance.
    //
    // collapse(2) lets OpenMP divide the combined (ell, pair-group)
    // iterations among workers. Each group holds four pairs on every target.
    // SIMD shares the matter power and radial weight, but each lane keeps
    // its own pair of windows and its own complete spectrum through storage.
    // Scalar equivalent for each pair: C_AB(ell) is the node-order sum of
    // W_A(node)*W_B(node)*[dchi P/f_K^2](node,ell). Each lane holds one
    // such sum; four lanes change neither the radial nodes nor their order.
    // Duplicate the last valid pair in unused lanes of the final group.
    // scalar: for each ell and pair p, add
    // W_A[p,node]*W_B[p,node]*dchi*P/f_K^2 in radial-node order.
    // Lane j owns pair 4*group+j; an incomplete final group repeats safe
    // window pointers but writes only its real pair count.
    #pragma omp parallel for collapse(2) schedule(static)
    for (int index = 0; index < count_ell; index++) {
      for (int group = 0; group < ngroup; group++) {
        const int first = 4*group;
        const int count = npair-first < 4 ? npair-first : 4;
        const double* left[4];
        const double* right[4];
        for (int lane = 0; lane < 4; lane++) {
          const int pair = lane < count ? first+lane : npair-1;
          left[lane] = window[index][pairs[0][pair]];
          right[lane] = window[index][pairs[1][pair]];
        }
        // Start four independent field-pair radial sums at zero.
        v4d total = simde_mm256_setzero_pd();
        for (int node = 0; node < nnode; node++) {
          // Load the first field window of each pair into its own lane.
          const v4d a = simde_mm256_set_pd(left[3][node], left[2][node],
                                           left[1][node], left[0][node]);
          // Load the matching second field windows in the same pair order.
          const v4d b = simde_mm256_set_pd(right[3][node], right[2][node],
                                           right[1][node], right[0][node]);
          // Share this shell's dchi*P/f_K^2 weight across the four pairs.
          const v4d measure = simde_mm256_set1_pd(power_t[index][node]);
          // Multiply the two windows of each field pair in its own lane.
          const v4d window_product = simde_mm256_mul_pd(a, b);
          // Add this radial node's weighted power to each pair's sum.
          total = cosmo_fmadd4(window_product, measure, total);
        }
        double result[4];
        // Copy the four independent radial sums into their pair slots.
        simde_mm256_storeu_pd(result, total);
        for (int lane = 0; lane < count; lane++) {
          spectra[first+lane][ell_start+index] = result[lane];
        }
      }
    }
    ell_start+=count_ell;
  }

  if (outside > chi_max) {
    log_fatal("limber_spectra_cov: RSD distance %g exceeds %g; "
              "extend the distance table",outside,chi_max);
    exit(1);
  }
  free(shifted_a);
  free(power_t);
  free(window);
  free(power);
  free(pairs);
}


// ============================================================================
// [SECTION] ONE-LOOP GALAXY BIAS IN THE LENS SPECTRA
// ============================================================================


// ---------------------------------------------------------------------------
// Add the one-loop galaxy-bias terms to every spectrum with a lens field.
//
// PHYSICAL MODEL
//
// Beyond linear order a galaxy sample responds to the matter density
// delta through more than its linear bias b1. The real-space expansion of
// the data vector (cosmo2D.c), in the normalization of Saito et al.,
// arXiv:1405.1447, is
//
//   delta_g = b1 delta + (b2/2) delta^2 + (bs2/2) s^2,
//
// with these symbols:
//
//   b2    = quadratic bias
//   bs2   = tidal bias
//   s_ij  = (k_i k_j/k^2 - delta_ij/3) delta, the trace-free tidal field
//           in Fourier space
//   s^2   = s_ij s_ij, its square
//
// The third-order bias b3 and the k^2 counterterm bK are not included
// here; the function stops if either is nonzero.
//
// Two such fields correlate through b1 b1 P, already in the spectra of
// limber_spectra_cov, and through one-loop correlators of the operators.
// FAST-PT computes those at a = 1 from the linear power:
//
//   P_d1d2 = <delta delta^2>,      P_d2d2 = <delta^2 delta^2>,
//   P_d1s2 = <delta s^2>,          P_d2s2 = <delta^2 s^2>,
//   P_s2s2 = <s^2 s^2>.
//
// Each correlator contains two linear spectra, so at scale factor a it is
// D(a)^4 times the a = 1 table; D is the linear growth with D(1) = 1.
//
// The three quadratic correlators tend to constants as k -> 0. The core
// subtracts those limits, 2 sigma4, (4/3) sigma4 and (8/9) sigma4 with
// sigma4 = P_d2d2(k_min)/2, so that the bias operators add no constant,
// shot-noise-like power on large scales (cosmo2D.c explains the limits).
//
// Collecting the coefficients of delta_g, the one-loop part of the cross
// power of galaxy bins i and j is
//
//   P_ij^loop = D^4 [ (1/2)(b1_i b2_j + b2_i b1_j) P_d1d2
//                     + (1/4) b2_i b2_j P_d2d2
//                     + (1/2)(b1_i bs2_j + bs2_i b1_j) P_d1s2
//                     + (1/4)(b2_i bs2_j + bs2_i b2_j) P_d2s2
//                     + (1/4) bs2_i bs2_j P_s2s2 ],
//
// the spectrum of the data vector's gg cross pairs
// (C_gg_cross_tomo_limber_work); i = j gives its auto spectrum. A galaxy
// bin and the matter density correlate through
//
//   P_im^loop = D^4 [ (1/2) b2_i P_d1d2 + (1/2) bs2_i P_d1s2 ],
//
// the one-loop galaxy term of the data vector's galaxy-shear integrand.
//
// LIMBER PROJECTION
//
// Write the lens windows of the snapshot as
//
//   u1 = b1 n_l H/H0    (window 0),
//   u2 = b2 n_l H/H0    (window 3),
//   u3 = bs2 n_l H/H0   (window 4),
//
// with n_l the lens redshift distribution and H/H0 = dz/dchi. At one
// radial node the gg one-loop integrand is then the quadratic form
// u_i^T Q u_j, with the symmetric matrix
//
//   Q = w |    0        P_d1d2/2   P_d1s2/2 |
//         | P_d1d2/2    P_d2d2/4   P_d2s2/4 |,    w = D^4 dchi/f_K^2,
//         | P_d1s2/2    P_d2s2/4   P_s2s2/4 |
//
// whose rows and columns are the three operators delta, delta^2 and s^2,
// all read at the Limber wavenumber k = (ell+1/2)/f_K. The (1,1) entry is
// zero because b1 b1 P is already in the input spectra. Summed over the
// radial nodes p,
//
//   lens-lens:    dC_ij = sum_p u_i^T Q u_j,
//   lens-source:  dC_ij = shear(ell) sum_p (Q_12 u2_i + Q_13 u3_i) S_j,
//
// with the complete source window (windows 1 + 2) and the spin-2 factor
// of limber_spectra_cov,
//
//   S_j        = W_kappa - C1 n_s H/H0,
//   shear(ell) = sqrt((ell-1) ell (ell+1) (ell+2))/(ell+1/2)^2.
//
// The loop terms multiply only the lens density windows u2 and u3. The
// magnification and RSD parts of a lens field keep the matter spectrum
// and linear bias of the input spectra, without these galaxy-bias loop
// correlators; the data vector makes the same choice. Linear bias does
// not imply linear power: linear = 0 selects the run-mode P_delta, which
// can be nonlinear.
//
// That restriction is a modeling choice, not an identity: density
// operators do correlate with lensing and velocity fields, and the
// one-loop corrections to those legs are of the same order in P_lin.
// This routine does not evaluate them. Source-source spectra are
// unchanged.
//
// NUMERICAL CHOICES
//
// The five templates are the FAST-PT bias tables FPTbias.tab
// (pt_cfastpt.c) that the data vector reads. They match the data vector
// in every numerical choice: the same table, the same linear reader in
// ln k (interpol1d), the same sigma4 subtractions and zero outside the
// table's k range.
//
// FPT_bias_tables (pt_cfastpt.c) selects the table as the data vector
// does; tatt_spectra_cov below selects the IA table the same way:
// - nuisance.IA_code = 0: get_FPT_bias builds the C-FAST-PT tables for
//   the current cosmology, or reuses them while nothing has changed;
// - nuisance.IA_code = 1: the table installed from Python by
//   set_bias_PS is read; if a C-FAST-PT rebuild replaced it, the call
//   stops and names that setter.
//
// Step 2 below tabulates the five independent entries of Q, including w,
// at every (ell, node). Step 4 integrates each pair; one OpenMP iteration
// is one complete (ell, pair) output, and its two SIMD lanes hold two
// adjacent radial nodes of that same sum.
//
// Parameters:
//   radial  - snapshot from radial_inputs_cov (Gauss-Legendre nodes)
//   nell    - number of multipoles, at least 1
//   ell     - multipoles >= 1, the grid limber_spectra_cov used
//   spectra - [npair][nell] rows of limber_spectra_cov (linear = 0) on the
//             same snapshot, i-major order; the terms are added in place
//
// Call serially: the FAST-PT tables are prepared before the OpenMP loops,
// and every output belongs to one worker, with no cross-thread sum. SSC
// and cNG never read these terms.
// ---------------------------------------------------------------------------
void oneloop_bias_spectra_cov(
    const struct radial_cov* radial, // common rule and bias windows
    const int nell,                 // multipole samples
    const double* ell,              // multipoles >= 1
    double* const* spectra          // Limber input, one-loop output
  )
{
  // Reject an empty multipole grid before any allocation.
  if (nell < 1) {
    log_fatal("oneloop_bias_spectra_cov needs at least one multipole");
    exit(1);
  }

  // nnode radial nodes; nfield fields, lenses first; npair unordered pairs
  // (A,B) with A <= B, the rows of spectra.
  const int nlens = radial->nlens;
  const int nsource = radial->nsource;
  const int nfield = nlens+nsource;
  const int npair = nfield*(nfield+1)/2;
  const int nnode = radial->nnode;

  // --- 1. CHECK THE BIAS MODEL AND SELECT THE FAST-PT TABLES ---

  // Only b1, b2 and bs2 have terms here. A nonzero third-order bias b3 or
  // k^2 counterterm bK at any node of any lens bin would otherwise be
  // dropped without notice, so it stops the calculation. gb3 and gbK
  // (bias.c) keep no lazy state.
  for (int field=0; field<nlens; field++) {
    for (int node=0; node<nnode; node++) {
      const double z = 1.0/radial->geometry[0][node]-1.0;
      const double b3 = gb3(z, field);
      const double bk = gbK(z, field);
      if (0.0 != b3
          || 0.0 != bk) {
        log_fatal("oneloop_bias_spectra_cov models b2 and bs2 only; lens "
                  "bin %d has b3 = %g and bK = %g", field, b3, bk);
        exit(1);
      }
    }
  }

  // Select the same C or Python FAST-PT table as the data vector before
  // worker threads read FPTbias.tab (see NUMERICAL CHOICES above).
  FPT_bias_tables();

  // The tables sample ln k uniformly: FPTbias.N samples from ln k_min,
  // with lnk_max one step beyond the last sample. lnk_step is the spacing
  // interpol1d needs, defined exactly as in cosmo2D.c.
  const double lnk_min = log(FPTbias.krange[RANGE_MIN]);
  const double lnk_max = log(FPTbias.krange[RANGE_MAX]);
  const double lnk_step = (lnk_max-lnk_min)/FPTbias.N;
  const int ntable = FPTbias.N;
  const double sigma4 = FPTbias.sigma4;

  // weight[node] = w = D^4 dchi/f_K^2, the growth of a one-loop template
  // times the Limber measure; source_window[source][node] = S_j, the
  // complete source window W_kappa - C1 n_s H/H0 before its ell factor.
  // Neither depends on the multipole.
  double* weight = (double*) malloc1d(nnode);
  double** source_window = (double**) malloc2d(nsource, nnode);

  // One iteration is one radial node; it writes only that node's entries.
  // growfac(a) is D(a) with D(1) = 1, the growth the data vector applies
  // to the same tables, and it keeps no static state.
  #pragma omp parallel for schedule(static)
  for (int node=0; node<nnode; node++) {
    const double growth = growfac(radial->geometry[0][node]);
    const double growth4 = growth*growth*growth*growth;
    const double distance = radial->geometry[2][node];
    weight[node] = growth4*radial->geometry[3][node]/(distance*distance);

    for (int source=0; source<nsource; source++) {
      source_window[source][node] = radial->window[1][nlens+source][node]
                                  +radial->window[2][nlens+source][node];
    }
  }

  // Store one tile of the five one-loop operator powers. Radial
  // nodes remain innermost, in the original two-lane integration order.
  const int capacity = nell < LIMBER_ELL_BLOCK
      ? nell : LIMBER_ELL_BLOCK;
  double*** operator_power = (double***)malloc3d(capacity, 5, nnode);

  // --- 2. LIST THE OUTPUT ROWS THAT CONTAIN A LENS FIELD ---

  // rows[0][n], rows[1][n] and rows[2][n] are the output row and the two
  // field indices (first <= second) of the n-th such pair, in the i-major
  // order of limber_spectra_cov: (0,0),(0,1),...,(0,nfield-1),(1,1),...
  // The first field of every listed pair is a lens; source-source rows
  // receive no one-loop term and are not listed.
  const int nloop = nlens*(nlens+1)/2+nlens*nsource;
  int** rows = (int**) malloc2d_int(3, nloop);
  int pair = 0;
  int listed = 0;

  for (int first=0; first<nfield; first++) {
    for (int second=first; second<nfield; second++) {
      if (first < nlens) {
        rows[0][listed] = pair;
        rows[1][listed] = first;
        rows[2][listed] = second;
        listed++;
      }
      pair++;
    }
  }

  if (pair != npair
      || listed != nloop) {
    log_fatal("oneloop_bias_spectra_cov: pair bookkeeping failed");
    exit(1);
  }

  // --- 3. BUILD AND INTEGRATE EACH INDEPENDENT MULTIPOLE TILE ---
  for (int ell_start = 0; ell_start < nell; ) {
    const int count_ell = nell-ell_start < capacity ? nell-ell_start : capacity;
    const double* tile = ell+ell_start;

    // One iteration is one multipole: it interpolates the five tables at
    // the Limber wavenumber of every node and writes only that multipole's
    // rows. interpol1d (basics.c) is a pure function of the shared table.
    #pragma omp parallel for schedule(static)
    for (int index = 0; index < count_ell; index++) {
      for (int node=0; node<nnode; node++) {
        const double lnk = log((tile[index]+0.5)/radial->geometry[2][node]);

        // Outside the table's k range every one-loop template is zero, as
        // in cosmo2D.c; nothing is extrapolated.
        double d1d2 = 0.0;
        double d2d2 = 0.0;
        double d1s2 = 0.0;
        double d2s2 = 0.0;
        double s2s2 = 0.0;
        if (lnk >= lnk_min
            && lnk <= lnk_max) {
          // Quadratic-bias terms P_d1d2, P_d2d2, P_d1s2, P_d2s2 and
          // P_s2s2 at a = 1. The raw tables carry the k -> 0 constants;
          // the subtractions below remove them, the same expressions the
          // gg integrand of cosmo2D.c applies to the same rows.
          d1d2 = interpol1d(FPTbias.tab[FPTBIAS_D1D2], ntable, lnk_min, lnk_max,
                            lnk_step, lnk);
          d2d2 = interpol1d(FPTbias.tab[FPTBIAS_D2D2], ntable, lnk_min, lnk_max,
                            lnk_step, lnk) - 2.*sigma4;
          d1s2 = interpol1d(FPTbias.tab[FPTBIAS_D1S2], ntable, lnk_min, lnk_max,
                            lnk_step, lnk);
          d2s2 = interpol1d(FPTbias.tab[FPTBIAS_D2S2], ntable, lnk_min, lnk_max,
                            lnk_step, lnk) - 4./3.*sigma4;
          s2s2 = interpol1d(FPTbias.tab[FPTBIAS_S2S2], ntable, lnk_min, lnk_max,
                            lnk_step, lnk) - 8./9.*sigma4;
        }

        // The factors 1/2 and 1/4 are the operator normalizations of
        // delta_g: one quadratic operator meets b1 delta with weight 1/2,
        // two quadratic operators meet with weight (1/2)(1/2) = 1/4.
        const double w = weight[node];
        operator_power[index][0][node] = 0.5*w*d1d2;
        operator_power[index][1][node] = 0.25*w*d2d2;
        operator_power[index][2][node] = 0.5*w*d1s2;
        operator_power[index][3][node] = 0.25*w*d2s2;
        operator_power[index][4][node] = 0.25*w*s2s2;
      }
    }

    // INTEGRATE EVERY LENS PAIR ON THE COMMON RADIAL RULE

    // A Limber spectrum adds the integrand of each shared radial shell, so
    // the one-loop increment of a pair is a sum over nodes of the bilinear
    // form of the header. collapse(2) lets OpenMP divide the combined
    // (ell, pair) iterations among workers; one iteration is one multipole
    // and one pair, a complete output that only this worker writes.
    //
    // The two SIMD lanes hold two adjacent radial nodes of that one sum:
    // lane 0 adds the even nodes 0, 2, 4, ... and lane 1 the odd nodes
    // 1, 3, 5, ...; the two partial sums are added at the end. That order is
    // fixed by nnode, so the result does not depend on the thread count.
    #pragma omp parallel for collapse(2) schedule(static)
    for (int index = 0; index < count_ell; index++) {
      for (int loop = 0; loop < nloop; loop++) {
        const int row = rows[0][loop];
        const int first = rows[1][loop];
        const int second = rows[2][loop];

        // The five entries of Q at this multipole, one value per node.
        // restrict promises that no store in this loop changes these rows.
        const double* restrict q12 = operator_power[index][0];
        const double* restrict q22 = operator_power[index][1];
        const double* restrict q13 = operator_power[index][2];
        const double* restrict q23 = operator_power[index][3];
        const double* restrict q33 = operator_power[index][4];

        // The first field is a lens: its operator windows u1, u2, u3 are
        // the density windows of b1 delta, b2 delta^2 and bs2 s^2.
        const double* restrict u1_i = radial->window[0][first];
        const double* restrict u2_i = radial->window[3][first];
        const double* restrict u3_i = radial->window[4][first];

        // vtotal = [sum over even nodes, sum over odd nodes] = [0, 0]
        // (setzero sets both lanes to 0.0).
        v2d vtotal = simde_mm_setzero_pd();
        double total = 0.0;
        int node = 0;

        if (second < nlens) {
          // --- lens-lens: dC_ij = sum_p u_i^T Q u_j ---
          const double* restrict u1_j = radial->window[0][second];
          const double* restrict u2_j = radial->window[3][second];
          const double* restrict u3_j = radial->window[4][second];

          // scalar: at each node p, first the vector v = Q u_j, the response
          // of the three operators of bin i to bin j, then u_i . v:
          //   v1 = fma(q12[p], u2_j[p], q13[p]*u3_j[p]);
          //   v2 = fma(q12[p], u1_j[p], fma(q22[p], u2_j[p], q23[p]*u3_j[p]));
          //   v3 = fma(q13[p], u1_j[p], fma(q23[p], u2_j[p], q33[p]*u3_j[p]));
          //   total = fma(u3_i[p], v3, fma(u2_i[p], v2,
          //               fma(u1_i[p], v1, total)));
          // v1 has no Q_11 term: b1 b1 P is already in the input spectrum.
          // Lanes 0 and 1 below are the nodes p and p+1 of this same pair.
          for (; node+1 < nnode; node+=2) {
            // loadu reads entries [node] and [node+1] of a row into lanes 0
            // and 1; the address needs no vector alignment. These six loads
            // give the operator windows of bin j and then of bin i.
            const v2d vu1j = simde_mm_loadu_pd(u1_j+node);
            // Read bin j's quadratic-bias window at both radial nodes.
            const v2d vu2j = simde_mm_loadu_pd(u2_j+node);
            // Read bin j's tidal-bias window at both nodes.
            const v2d vu3j = simde_mm_loadu_pd(u3_j+node);
            // Read bin i's linear-bias window at both nodes.
            const v2d vu1i = simde_mm_loadu_pd(u1_i+node);
            // Read bin i's quadratic-bias window at both nodes.
            const v2d vu2i = simde_mm_loadu_pd(u2_i+node);
            // Read bin i's tidal-bias window at both nodes.
            const v2d vu3i = simde_mm_loadu_pd(u3_i+node);

            // loadu again: the five entries of Q at the same two nodes.
            const v2d vq12 = simde_mm_loadu_pd(q12+node);
            // Read the quadratic-quadratic power entry at both nodes.
            const v2d vq22 = simde_mm_loadu_pd(q22+node);
            // Read the linear-tidal power entry at both nodes.
            const v2d vq13 = simde_mm_loadu_pd(q13+node);
            // Read the quadratic-tidal power entry at both nodes.
            const v2d vq23 = simde_mm_loadu_pd(q23+node);
            // Read the tidal-tidal power entry at both nodes.
            const v2d vq33 = simde_mm_loadu_pd(q33+node);

            // scalar: v1 = fma(q12, u2_j, q13*u3_j). mul gives q13*u3_j in
            // each lane, rounded once; fmadd then adds q12*u2_j with one
            // rounding where the processor has a fused instruction.
            v2d vv1 = simde_mm_mul_pd(vq13, vu3j);
            // Add the linear-quadratic contribution to v1 per node.
            vv1 = simde_mm_fmadd_pd(vq12, vu2j, vv1);

            // scalar: v2 = fma(q12, u1_j, fma(q22, u2_j, q23*u3_j)). mul
            // starts from q23*u3_j; the first fmadd adds q22*u2_j and the
            // second q12*u1_j, lane by lane.
            v2d vv2 = simde_mm_mul_pd(vq23, vu3j);
            // Add the quadratic-quadratic contribution to v2.
            vv2 = simde_mm_fmadd_pd(vq22, vu2j, vv2);
            // Add the linear-quadratic contribution to v2.
            vv2 = simde_mm_fmadd_pd(vq12, vu1j, vv2);

            // scalar: v3 = fma(q13, u1_j, fma(q23, u2_j, q33*u3_j)), in the
            // same three steps as v2.
            v2d vv3 = simde_mm_mul_pd(vq33, vu3j);
            // Add the quadratic-tidal contribution to v3.
            vv3 = simde_mm_fmadd_pd(vq23, vu2j, vv3);
            // Add the linear-tidal contribution to v3.
            vv3 = simde_mm_fmadd_pd(vq13, vu1j, vv3);

            // scalar: total = fma(u1_i, v1, total), then the same for u2_i v2
            // and u3_i v3. Each fmadd adds one operator's contribution to
            // the lane's own partial sum; lanes never mix.
            vtotal = simde_mm_fmadd_pd(vu1i, vv1, vtotal);
            // Add bin i's quadratic window times the corresponding v2.
            vtotal = simde_mm_fmadd_pd(vu2i, vv2, vtotal);
            // Add bin i's tidal window times the corresponding v3.
            vtotal = simde_mm_fmadd_pd(vu3i, vv3, vtotal);
          }

          // An odd node count leaves one node: the scalar form of the same
          // steps, added after the two lane sums below.
          for (; node < nnode; node++) {
            const double v1 = fma(q12[node], u2_j[node], q13[node]*u3_j[node]);
            const double v2 = fma(q12[node], u1_j[node],
                                  fma(q22[node], u2_j[node],
                                      q23[node]*u3_j[node]));
            const double v3 = fma(q13[node], u1_j[node],
                                  fma(q23[node], u2_j[node],
                                      q33[node]*u3_j[node]));
            total = fma(u3_i[node], v3,
                        fma(u2_i[node], v2, fma(u1_i[node], v1, total)));
          }
        } else {
          // --- lens-source: dC_ij = shear(ell) sum_p (Q_12 u2_i
          //                                  + Q_13 u3_i) S_j ---
          const double* restrict window_j = source_window[second-nlens];

          // scalar: at each node p,
          //   total = fma(fma(q12[p], u2_i[p], q13[p]*u3_i[p]),
          //               window_j[p], total);
          // the one-loop galaxy-matter power of bin i times the source
          // window. Lanes 0 and 1 are the nodes p and p+1 of this pair.
          for (; node+1 < nnode; node+=2) {
            // loadu reads entries [node] and [node+1] into lanes 0 and 1:
            // the two bias windows of the lens, the two entries of Q that
            // couple delta^2 and s^2 to the matter, and the source window.
            const v2d vu2i = simde_mm_loadu_pd(u2_i+node);
            // Read the lens tidal-bias window at both radial nodes.
            const v2d vu3i = simde_mm_loadu_pd(u3_i+node);
            // Read the linear-quadratic power at both nodes.
            const v2d vq12 = simde_mm_loadu_pd(q12+node);
            // Read the linear-tidal power at both nodes.
            const v2d vq13 = simde_mm_loadu_pd(q13+node);
            // Read the source window at both nodes.
            const v2d vsource = simde_mm_loadu_pd(window_j+node);

            // scalar: m = fma(q12, u2_i, q13*u3_i), the lens one-loop
            // matter cross power with its weight w. mul rounds q13*u3_i
            // once per lane; fmadd adds q12*u2_i.
            v2d vmatter = simde_mm_mul_pd(vq13, vu3i);
            // Add the linear-quadratic lens contribution to each node.
            vmatter = simde_mm_fmadd_pd(vq12, vu2i, vmatter);

            // scalar: total = fma(m, window_j, total): fmadd adds this
            // node's product to the lane's own partial sum.
            vtotal = simde_mm_fmadd_pd(vmatter, vsource, vtotal);
          }

          // The scalar remainder of an odd node count, as above.
          for (; node < nnode; node++) {
            const double matter = fma(q12[node], u2_i[node],
                                      q13[node]*u3_i[node]);
            total = fma(matter, window_j[node], total);
          }
        }

        double lanes[2];

        // lanes[0..1] = [even-node sum, odd-node sum]: storeu writes lane 0
        // to lanes[0] and lane 1 to lanes[1]. This ordinary stack array
        // needs no vector alignment.
        simde_mm_storeu_pd(lanes, vtotal);

        // The complete radial sum: the even-node lane, then the odd-node
        // lane, then the scalar remainder (zero for an even node count).
        double increment = (lanes[0]+lanes[1])+total;

        // A source leg carries the spin-2 factor of limber_spectra_cov;
        // l >= 1 keeps the square root real.
        if (second >= nlens) {
          const double l = tile[index];
          const double ell_shift = l+0.5;
          increment *= sqrt((l-1.0)*l*(l+1.0)*(l+2.0))
                       /(ell_shift*ell_shift);
        }
        spectra[row][ell_start+index] += increment;
      }
    }

    ell_start+=count_ell;
  }

  // Release the scratch: one free per grouped array.
  free(rows);
  free(operator_power);
  free(source_window);
  free(weight);
}


// ============================================================================
// [SECTION] NON-LIMBER PROJECTION OF THE LINEAR FIELD
// ============================================================================

// -----------------------------------------------------------------------
// Project one common separable linear field without the Limber shortcut.
//
// Write delta(k,a) = D(a) delta(k,1), with D(1)=1 (growfac). Every catalog
// then has a transfer F, and its cross spectrum is
//
//   C_AB(l) = (2/pi) integral dlnk k^3 P(k,1) F_A(l,k) F_B(l,k).
//
// Two kinds of transfer enter, with j_l the spherical Bessel function:
//
//   - density: integrate chi W_density D against j_l(k chi) in dlnchi,
//     that is integral dchi W_density D j_l(k chi);
//   - lensing/IA: integrate chi (W_lensing + W_IA) D against
//     j_l(k chi)/(k chi)^2, then multiply by an angular derivative
//     factor: l(l+1) for galaxy magnification and sqrt((l-1)l(l+1)(l+2))
//     for shear.
//
// Windows include all bias and IA amplitudes.
//
// The caller forms the hybrid spectrum of Fang, Krause, Eifler & MacCrann
// (arXiv:1911.11947), called FKEM after its authors:
//
//   nonlinear Limber + exact separable linear - matched linear Limber.
//
// Both linear terms must use P(k,1) and the same D(a). Using the supplied
// p_lin(k,a) only in the subtraction would spoil cancellation whenever
// those tables have scale-dependent growth. This prescription does not
// implement general unequal-time massive-neutrino evolution.
//
// PHYSICAL DERIVATION & LOGIC FLOW
// 1. A projected field is A(n) = integral dchi W_A(chi) delta(chi n, a).
//    The plane-wave expansion
//      exp(i k.x) = 4 pi sum_lm i^l j_l(k chi) Y*_lm(k/|k|) Y_lm(n)
//    gives its multipoles
//      a_lm = 4 pi i^l integral d^3k/(2 pi)^3 delta(k,1) Y*_lm(k/|k|)
//             F_A(l,k),    F_A(l,k) = integral dchi W_A D j_l(k chi).
// 2. Statistical isotropy, <delta(k,1) delta*(k',1)> = (2 pi)^3
//    delta_D(k-k') P(k,1), and the orthonormal Y_lm leave the factor
//    (4 pi)^2/(2 pi)^3 = 2/pi of C_AB above.
// 3. Magnification, shear and the NLA tidal field are angular second
//    derivatives of the potential. Poisson's 1/k^2, paired with the chi^2
//    of the projection geometry, gives the kernel j_l(k chi)/(k chi)^2;
//    the derivatives on the sphere give l(l+1) (magnification) or
//    sqrt((l+2)!/(l-2)!) (spin-2 E mode), applied after the transform.
// 4. Limber limit: j_l(x) ~ sqrt(pi/(2l+1)) delta_D(l+1/2-x) reduces C_AB
//    to integral dchi W_A W_B D^2 P((l+1/2)/chi,1)/chi^2, each lensing
//    leg keeping its angular factor of item 3 times 1/(l+1/2)^2.
//    limber_spectra_cov(linear=2) is that matched term, so exact-matched
//    tends to zero at high l and keeps the low-l correction to Limber of
//    the linear field.
// Code map (stages 1-3 in nonlimber_pairs_cov):
//    stage 1  matched = limber_spectra_cov(..., 2, limber_rsd, ...);
//             radial inputs chi*W*D on the ln(chi) grid; forward FFTs
//             saved once
//    stage 2  per block of 16 multipoles: component transfers
//             (fftlog_execute_cov), the k weights (2/pi) dlnk k^3 P(k,1)
//             and the observed-field transfers with their angular factors
//    stage 3  exact[p][l-2] = sum_k weight F_A F_B for every pair p
//    caller   spectra += exact - matched (apply_nonlimber_cov)
//
// One common k measure keeps every exact linear pair part of a Gram
// matrix: a matrix whose entries are weighted dot products,
//
//   G_AB = sum_k w_k F_A(k) F_B(k),  w_k >= 0,
//
// which is positive semidefinite for any set of vectors F. The matrix
// includes crossed bins absent from the measured data vector.
//
// Positivity of this linear matrix does not prove positivity of a hybrid
// matrix; the latter must be checked after its Limber residual is added.
//
// Supported model: flat geometry, zero massive neutrinos, and these fields:
//
//   - lens density and magnification;
//   - source lensing with the linear (NLA) alignment;
//   - with include_rsd, the lens redshift-distortion transfer (the j_l''
//     kernel): the linear term f mu^2 delta of the redshift-space density
//     alone, with f the growth rate dln D/dln a and mu the cosine of the
//     angle to the line of sight. There is no counterpart of the core's
//     alpha_2 counterterm (galpha2, bias.c).
//
// The cluster forecast adds the same transfer to its lenses and clusters
// through nonlimber_pairs_cov below. This routine also returns the
// shear-shear (ss) spectra as a diagnostic; callers choosing gg/gs
// corrections may leave their shear-shear model Limber. SSC and cNG never
// call this routine.
//
// Parameters:
//   radial     - quadrature snapshot from radial_inputs_cov; supplies the
//                matched Limber term and the lens/source counts
//   amin       - far boundary of the ln(chi) grid: the far edge a_edges[0]
//                used to build radial, enclosing both catalogs
//   nwindow    - uniform-a efficiency samples, as used for radial
//   include_ia - 1 adds the signed NLA window to the source fields, as
//                used for radial
//   include_rsd - 1 adds the redshift-distortion transfer to every lens
//                field, and the matching distortion window to the
//                matched Limber subtraction
//   lmax       - last integer multipole; outputs cover l = 2..lmax
//   nchi       - ln(chi) samples including both ends, 2^n+1 >= 65
//   chi_min    - near boundary in c/H0; the exact term omits closer
//                shells, so lower it to test that foreground
//   exact, matched - caller-owned rows [npair][lmax-1], overwritten, in
//                the i-major triangular pair order of spectra_cov.h
// Every temporary (ln(chi) snapshot, FFTLog workspace, transfers and k
// rows) is created and released here. Call outside OpenMP regions: the
// loops start their own teams. Each output is summed by one worker in a
// fixed order, so the result does not depend on the thread count.
// -----------------------------------------------------------------------
void nonlimber_spectra_cov(
    const struct radial_cov* radial, // shared quadrature and windows
    const double amin,              // far radial boundary
    const int nwindow,               // efficiency samples
    const int include_ia,            // include linear alignment
    const int include_rsd,           // include redshift distortions
    const int lmax,                  // last integer multipole
    const int nchi,                  // physical logarithmic samples
    const double chi_min,            // near radial boundary in c/H0
    double* const* exact,            // exact-linear triangular rows
    double* const* matched           // matched-Limber triangular rows
  )
{
  // Unsupported models stop here; none is approximated.
  //
  //   - Flat geometry: f_K(chi) = chi, and j_l(k chi) are the radial modes
  //     of flat space (curved space needs hyperspherical Bessel functions).
  //   - Massless neutrinos: massive ones make the linear growth scale
  //     dependent, which D(a) delta(k,1) cannot represent.
  //   - intervals = nchi-1 a power of two, at least 64: doubling it keeps
  //     the old nodes, the FFT length 4*intervals has only the factor 2,
  //     and the reciprocal extension intervals/4 is a whole number of
  //     samples.
  const int intervals = nchi > 0 ? nchi-1 : 0;
  if (lmax < 2
      || lmax > INT_MAX-16
      || intervals < 64
      || intervals > INT_MAX/4
      || 0 != (intervals & (intervals-1))
      || !isfinite(chi_min)
      || chi_min <= 0.0
      || 0.0 != cosmology.Omega_nu
      || fabs(cosmology.Omega_m+cosmology.Omega_v-1.0) > 1.e-10) {
    log_fatal("nonlimber_spectra_cov needs flat massless cosmology, "
              "lmax >= 2, nchi=2^n+1 >= 65 and positive chi_min");
    exit(1);
  }
  // the covariance's RSD fields carry no redshift-space counterterm
  if (include_rsd) {
    for (int i=0; i<redshift.clustering_nbin; i++) {
      if (0.0 != galpha2(i)) {
        log_fatal("nonlimber_spectra_cov: alpha_2 = %g in lens bin %d, but "
                  "the covariance omits the alpha_2 counterterm: set "
                  "alpha_2 = 0 or turn RSD off for the covariance",
                  galpha2(i), i);
        exit(1);
      }
    }
  }

  // Same windows at chi_i = chi_min*exp(i*dlnchi), i = 0..nchi-1, to chi(amin).
  struct radial_cov* logarithmic = radial_logchi_cov(
      amin, chi_min, nchi, nwindow, include_ia);

  // With distortions, the redshift-space input of lens f is the unbiased
  // galaxy weight W_gal per unit distance at each logarithmic node: no b1,
  // because the velocity field traces matter. nonlimber_pairs_cov
  // multiplies it by f(a) D(a) and subtracts its j_l'' transfer, from the
  // plane-parallel delta_s = (b + f mu^2) delta.
  //
  // The galaxy forecast's Limber spectra carry the Limber distortion
  // window, so the matched term receives it too (limber_rsd = include_rsd).
  // Filled serially: W_gal's photo-z reader builds a lazy table on first
  // use.
  double** rsd = NULL;
  if (include_rsd) {
    rsd = (double**) malloc2d(radial->nlens, nchi);
    for (int field=0; field<radial->nlens; field++) {
      for (int node=0; node<nchi; node++) {
        const double a = logarithmic->geometry[0][node];
        rsd[field][node] = W_gal(a, field, hoverh0(a));
      }
    }
  }
  nonlimber_pairs_cov(radial, logarithmic, (const double* const*) rsd,
      include_rsd, amin, lmax, nchi, chi_min, exact, matched);
  free(rsd);
  free_radial_cov(logarithmic);
}


// -----------------------------------------------------------------------
// The exact and matched spectra of nonlimber_spectra_cov for two snapshots
// the caller supplies, with an optional redshift-space term.
//
// radial is the Limber quadrature snapshot and logarithmic the same fields
// on the ln(chi) grid chi_min*exp(i*dlnchi), i = 0..nchi-1, up to
// chi(amin). They come from radial_inputs_cov and radial_logchi_cov, or
// from extensions of them with more lens-type fields (cluster_cov.c
// inserts the selected cluster catalogs).
//
// A lens-type field is any field with index below nlens: a density
// window[0] (bias included) and a magnification window[1], which may be
// zero.
//
// rsd = NULL leaves out redshift-space distortions. Otherwise rsd[f][i]
// is the unbiased density per unit distance of lens-type field f at
// logarithmic node i, and each lens-type transfer gains the Kaiser term
// (the linear redshift-space distortion of a density field),
//
//   F_f += -integral dchi rsd_f f(a) D(a) j_l''(k chi),
//
// with f(a) = dln D/dln a (f_growth). Each field keeps one transfer in
// every pair, so the exact spectra remain a Gram matrix.
//
// limber_rsd selects the matched Limber term, which must project the same
// field as the caller's Limber spectra:
//
//   1 - the galaxy forecasts with include_rsd: the matched term carries
//       the Limber distortion window of limber_spectra_cov, as their
//       Limber spectra do;
//   0 - the cluster forecast, and every call without rsd: the matched
//       term stays without RSD, so below lmax the hybrid spectrum contains
//       the exact RSD contribution and above it none, as in the
//       likelihood's non-Limber clustering spectra (cosmo2D_cluster.c,
//       section NON-LIMBER).
//
// The caller has validated the model (nonlimber_spectra_cov's checks).
// Call outside OpenMP regions; outputs as in nonlimber_spectra_cov.
// -----------------------------------------------------------------------
void nonlimber_pairs_cov(
    const struct radial_cov* radial,      // quadrature snapshot
    const struct radial_cov* logarithmic, // same fields on ln(chi)
    const double* const* rsd,             // [lens-type field][nchi] or NULL
    const int limber_rsd,                 // matched term with Limber RSD
    const double amin,                    // far radial boundary
    const int lmax,                       // last integer multipole
    const int nchi,                       // physical logarithmic samples
    const double chi_min,                 // near radial boundary in c/H0
    double* const* exact,                 // exact-linear triangular rows
    double* const* matched                // matched-Limber triangular rows
  )
{
  const int intervals = nchi > 0 ? nchi-1 : 0;
  if (logarithmic->nnode != nchi
      || logarithmic->nlens != radial->nlens
      || logarithmic->nsource != radial->nsource) {
    log_fatal("nonlimber_pairs_cov: the two snapshots hold different fields");
    exit(1);
  }

  // --- 1. PREPARE THE MATCHING LINEAR FIELD ON TWO RADIAL GRIDS ---

  // The quadrature grid supplies the Limber subtraction. FFTLog samples
  // the same physical windows on log distance, independently of that
  // integration rule. Forward transforms are computed only once below.
  //
  //   nfield     = observed fields, lenses then sources
  //   ncomponent = radial inputs: one density per lens, one spin input per
  //                field and, with rsd, one redshift-space input per lens
  //                appended after the spin inputs
  //   npair      = unordered field pairs, crosses included
  const int nfield = radial->nlens+radial->nsource;
  const int nrsd = NULL == rsd ? 0 : radial->nlens;
  const int ncomponent = radial->nlens+nfield+nrsd;
  const int npair = nfield*(nfield+1)/2;

  // matched[p][l-2]: the Limber projection at l = 2..lmax of the same
  // separable field, power mode 2 = D(a)^2 p_lin(k,1), with the Limber
  // distortion window when limber_rsd is 1 (see the header above).
  double* multipoles = (double*) malloc1d(lmax-1);
  for (int index=0; index<lmax-1; index++) {
    multipoles[index] = index+2.0;
  }
  limber_spectra_cov(radial, lmax-1, multipoles, 2, limber_rsd, matched);
  free(multipoles);

  // dlnchi is the step radial_logchi_cov used for the logarithmic nodes.
  // inputs[component][node] receives chi*W*D and powers[component] the
  // kernel selector: 0 (density), 2 (spin) or FFTLOG_RSD_COV
  // (redshift space).
  const double dlnchi = log(chi(amin)/chi_min)/intervals;
  double** inputs = (double**) malloc2d(ncomponent, nchi);
  int* powers = (int*) malloc1d_int(ncomponent);

  // Touch the linear power reader serially, before workers read it in
  // the block loop below. The covariance code builds any table a shared
  // reader might create on first use outside OpenMP; the current p_lin
  // only reads the tables installed by the cosmology interface, so this
  // call is a safeguard rather than a required initialization.
  (void) p_lin(1.0, 1.0);

  // Radial inputs, by component index c:
  //
  //   c < nlens              - density of lens c, window[0]
  //   c = nlens + f          - spin input of field f: magnification for a
  //                            lens, lensing+IA for a source
  //   c = nlens + nfield + f - with rsd, the redshift-space input of lens
  //                            f, rsd_f f(a)
  //
  // Multiplying by chi converts dchi to FFTLog's dlnchi measure. D(a)
  // carries the time dependence of the separable field, so the k integral
  // later needs only the a=1 power. One iteration fills one component's
  // radial input; components are independent.
  #pragma omp parallel for schedule(static)
  for (int component=0; component<ncomponent; component++) {
    const int density = component < radial->nlens;
    const int redshift_space = component >= radial->nlens+nfield;
    int field = density ? component : component-radial->nlens;
    powers[component] = density ? 0 : 2;
    if (redshift_space) {
      field = component-radial->nlens-nfield;
      powers[component] = FFTLOG_RSD_COV;
    }
    for (int node=0; node<nchi; node++) {
      const double a = logarithmic->geometry[0][node];
      const double distance = chi_min*exp(node*dlnchi);

      // window[0]: b1 times the lens distribution per unit distance.
      // window[1]+window[2]: the lensing window (times b_mag for a lens)
      // plus the signed NLA term, which is zero for lenses. rsd: the
      // unbiased distribution times the growth rate f(z).
      double window = logarithmic->window[0][field][node];
      if (redshift_space) {
        window = rsd[field][node]*f_growth(1.0/a-1.0);
      } else if (!density) {
        window = logarithmic->window[1][field][node]
                 +logarithmic->window[2][field][node];
      }
      inputs[component][node] = distance*window*growfac(a);
    }
  }

  // A zero guard is a run of zero samples that keeps apart the periodic
  // copies of the input implied by the FFT. The guard below chi_min is as
  // wide in ln(chi) as the physical interval (padding = intervals samples).
  // The FFT length 4*intervals leaves 2*intervals-1 zero samples above
  // chi_max, so each guard spans at least that width.
  //
  // Reading extra = intervals/4 samples, a quarter of the physical log
  // width, at each reciprocal end retains low-k power that a grid
  // beginning at (ell+1)/chi_max would otherwise miss, and part of the
  // high-k tail beyond (ell+1)/chi_min.
  //
  // These physical widths stay fixed when the interval count doubles, and
  // so does the Fourier period 4*intervals*dlnchi = 4 ln(chi_max/chi_min):
  // refinement adds nodes without moving the old ones.
  const int padding = intervals;
  const int extra = intervals/4;
  const int nk = nchi+2*extra;

  // The workspace copies inputs and saves their forward transforms, so
  // the radial inputs can be released at once.
  struct fftlog_workspace_cov* work = fftlog_create_cov(
      nchi, padding, 4*intervals, extra, chi_min, dlnchi,
      ncomponent, powers, (const double* const*) inputs);
  free(inputs);
  free(powers);

  // --- 2. TRANSFORM BOUNDED MULTIPOLE BLOCKS AND COMBINE FIELD PARTS ---

  // A block supplies enough independent transforms for eight workers
  // without retaining an ell-by-field-by-k cube for the entire survey.
  // Geometry and matter power are shared by every pair at this ell.
  // Work arrays for one block of at most 16 multipoles, index = l-first:
  //   transfer[index][component][node] - F_l(k) of each radial component;
  //       after the combination step, rows 0..nfield-1 hold the complete
  //       transfers of the observed fields
  //   waves[0][index][node] - the reciprocal grid k of that multipole
  //   waves[1][index][node] - the k weight (2/pi) dlnk k^3 P(k,1)
  //   pairs[0][p], pairs[1][p] - the two fields of pair p
  double*** transfer = (double***) malloc3d(16, ncomponent, nk);
  double*** waves = (double***) malloc3d(2, 16, nk);
  int** pairs = (int**) malloc2d_int(2, npair);

  // Unordered pairs left <= right in i-major triangular order,
  // (0,0),(0,1),...,(1,1),..., the row order of exact and matched.
  int pair = 0;
  for (int left=0; left<nfield; left++) {
    for (int right=left; right<nfield; right++) {
      pairs[0][pair] = left;
      pairs[1][pair] = right;
      pair++;
    }
  }

  // Each block covers up to 16 consecutive multipoles, the capacity of
  // the workspace's Mellin-kernel table. Per block: transform every
  // component (all share one k grid per multipole), attach the k weights,
  // assemble the observed-field transfers, then sum every pair. The
  // forward FFTs of stage 1 serve every block; count is 16 except
  // possibly in the last block.
  for (int first=2; first<=lmax; first+=16) {
    const int count = lmax-first+1 < 16 ? lmax-first+1 : 16;
    fftlog_execute_cov(work, first, count, waves[0], transfer);

    // Each worker completes an ell. Combining components in increasing
    // field order safely reuses the first nfield transfer rows: every
    // overwritten component has already been consumed at that point.
    // One iteration first forms the k weights of this multipole, then
    // assembles its observed-field transfers. Multipoles are independent.
    #pragma omp parallel for schedule(static)
    for (int index=0; index<count; index++) {
      const double ell = first+index;

      // The pair integral (2/pi) integral dlnk k^3 P(k,1) F_A F_B uses the
      // reciprocal nodes themselves. Their log step equals dlnchi, so the
      // trapezoid rule weights node q by dlnchi, halved at the two ends
      // (the area under a straight line between neighbouring samples).
      //
      // waves[1] holds P(k,1) times that complete weight, shared by every
      // pair at this multipole. P is the a=1 anchor of the separable field;
      // the growth D(a) already sits in the transfers.
      p_lin_at_a(1.0, waves[0][index], nk, waves[1][index]);
      for (int node=0; node<nk; node++) {
        const double k = waves[0][index][node];
        double measure = (2.0/M_PI)*dlnchi*k*k*k;
        if (0 == node
            || node == nk-1) {
          measure *= 0.5;
        }
        waves[1][index][node] *= measure;
      }

      // Combine the parts of each observed field before pairing fields, so
      // density-magnification and lensing-IA cross terms are kept:
      //
      //   lens f:   F = F_density + l(l+1) F_magnification [- F_rsd],
      //   source f: F = sqrt((l-1)l(l+1)(l+2)) F_lensing+IA.
      //
      // Field f's result overwrites row f, which is safe in every case:
      //
      //   - row f < nlens is lens f's own density, read and replaced node
      //     by node;
      //   - row f >= nlens is the spin input of field f-nlens, already
      //     used at iteration f-nlens < f;
      //   - the spin input read at this step, row nlens+f > f, is not
      //     overwritten yet, and the redshift-space rows, nlens+nfield+f,
      //     never are.
      //
      // The strict inequalities assume nlens >= 1. With nlens = 0, row f is
      // field f's own spin input, read and replaced node by node like a
      // lens density row.
      for (int field=0; field<nfield; field++) {
        const double* spin = transfer[index][radial->nlens+field];
        double* output = transfer[index][field];
        double factor = ell*(ell+1.0);
        if (field >= radial->nlens) {
          factor = sqrt((ell-1.0)*ell*(ell+1.0)*(ell+2.0));
        }

        // With rsd, a lens field also receives its j_l'' transfer, at
        // unit weight: that kernel already carries every angular factor.
        // The minus sign follows the plane-parallel expansion
        // delta_s = (b + f mu^2) delta, whose mu^2 projection brings -j_l''.
        //
        // This loop overwrites only rows 0..nfield-1, and every
        // redshift-space row index nlens+nfield+field is at least
        // nlens+nfield, so the row read here is still intact. Without rsd
        // a field keeps the two-part density-plus-spin sum.
        if (nrsd > 0
            && field < radial->nlens) {
          const double* redshift = transfer[index][radial->nlens+nfield+field];
          for (int node=0; node<nk; node++) {
            output[node] = output[node]+factor*spin[node]-redshift[node];
          }
        } else {
          for (int node=0; node<nk; node++) {
            const double density = field < radial->nlens ? output[node] : 0;
            output[node] = density+factor*spin[node];
          }
        }
      }
    }

    // --- 3. CONTRACT ALL PAIRS WITH A SHARED POSITIVE K MEASURE ---

    // The exact spectrum of pair (A,B) is the k integral of its two
    // transfers, C = sum_k measure[k]*F_A[k]*F_B[k], where measure[k] =
    // (2/pi) dlnk k^3 P(k,1) is the same for every pair. Since it is
    // non-negative and common, the spectra at one l form F W F^T, a Gram
    // matrix: positive semidefinite, crossed bins included.
    //
    // One task is one multipole and two consecutive pairs. Two SIMD lanes
    // accumulate different pairs, in the same k order: lane 0 carries pair
    // and lane 1 next, and the lanes are never added together. Collapsing
    // ell and pair tasks keeps small-bin surveys parallel too.
    //
    // scalar, for one pair p with fields A = pairs[0][p], B = pairs[1][p]:
    //   double sum = 0.0;
    //   for (int node=0; node<nk; node++) {
    //     const double product = transfer[index][A][node]
    //                            *transfer[index][B][node];
    //     sum = fma(waves[1][index][node], product, sum);
    //   }
    //   exact[p][first+index-2] = sum;
    // Lane 0 computes this for p = pair and lane 1 for p = next.
    #pragma omp parallel for collapse(2) schedule(static)
    for (int index=0; index<count; index++) {
      for (int pair=0; pair<npair; pair+=2) {
        // Two pairs per task. For an odd npair the final task repeats
        // pair in lane 1 (next = pair); that duplicate is discarded below.
        const int next = pair+1 < npair ? pair+1 : pair;

        // setzero starts both independent spectrum sums at zero:
        // lane 0 for pair, lane 1 for next.
        v2d total = simde_mm_setzero_pd();

        // Each step adds the trapezoid term of one k node to both sums.
        for (int node=0; node<nk; node++) {
          // set_pd takes the high lane first. Lane 0 gets pair's left
          // transfer; lane 1 gets next's left transfer at the same k.
          // These are F_A(k) of the two pairs, from two transfer rows.
          const v2d left = simde_mm_set_pd(
              transfer[index][pairs[0][next]][node],
              transfer[index][pairs[0][pair]][node]);

          // Keep the right transfer in the same pair order as the left:
          // set_pd again puts its last argument, F_B(k) of pair, in lane
          // 0 and F_B(k) of next in lane 1.
          const v2d right = simde_mm_set_pd(
              transfer[index][pairs[1][next]][node],
              transfer[index][pairs[1][pair]][node]);

          // set1 copies the shared dlnk*k^3*P*2/pi measure to both lanes:
          // waves[1][index][node], trapezoid weight included.
          const v2d weight = simde_mm_set1_pd(waves[1][index][node]);

          // mul forms F_A*F_B independently for the two catalog pairs,
          // each product rounded once; no product crosses lanes.
          const v2d product = simde_mm_mul_pd(left, right);

          // fmadd accumulates each weighted product without mixing pairs:
          // total = weight*product + total in each lane, the scalar
          // sum = fma(weight, product, sum), fused where FMA is native
          // (see the SIMD note at the top of this file).
          total = simde_mm_fmadd_pd(weight, product, total);
        }

        double values[2];

        // storeu copies the lane sums to an ordinary, unaligned array:
        // values[0] = lane 0 (pair), values[1] = lane 1 (next).
        simde_mm_storeu_pd(values, total);

        // Store pair's spectrum at l = first+index, row offset l-2.
        // Store next's only when it is a real pair, discarding the
        // duplicate lane of an odd final task.
        exact[pair][first+index-2] = values[0];
        if (pair+1 < npair) {
          exact[next][first+index-2] = values[1];
        }
      }
    }
  }

  fftlog_free_cov(work);
  free(pairs);
  free(waves);
  free(transfer);
}


// -----------------------------------------------------------------------
// Turn nonlinear Limber spectra into the hybrid spectra, in place:
//
//   C_hybrid = C_Limber,nonlin + C_exact,lin - C_Limber,matched-lin.
//
// The two linear terms project the same separable field, so where Limber
// is accurate (high l) they cancel and C_hybrid -> C_Limber,nonlin. At
// low l the exact term replaces the Limber projection of the linear
// part, while the nonlinear excess over linear power stays Limber.
//
// Keep the hybrid addition shared between production and notebook APIs.
// Its inputs have already been validated by their public boundary:
// integer ell inside [2,lmax], nchi = 2^n+1 >= 65, chi_min > 0 and
// massless neutrinos. Parameters as in nonlimber_spectra_cov, plus
// the caller's nell multipoles ell[nell] and spectra[npair][nell], the
// nonlinear Limber input that becomes the hybrid output for gg and gs.
// -----------------------------------------------------------------------
void apply_nonlimber_cov(
    const struct radial_cov* radial, // existing quadrature snapshot
    const double amin,              // far radial boundary
    const int nwindow,               // lensing-efficiency samples
    const int include_ia,            // signed linear alignment
    const int include_rsd,           // lens redshift distortions
    const int lmax,                  // correction cutoff
    const int nchi,                  // logarithmic radial samples
    const double chi_min,            // near distance in c/H0
    const int nell,                  // requested output multipoles
    const double* ell,               // requested integer ell below cutoff
    double* const* spectra           // nonlinear Limber input, hybrid output
  )
{
  // correction[0][pair][l-2] = exact and correction[1][pair][l-2] =
  // matched, for l = 2..lmax, in the same pair order as spectra.
  const int nfield = radial->nlens+radial->nsource;
  const int npair = nfield*(nfield+1)/2;
  double*** correction = (double***) malloc3d(2, npair, lmax-1);
  nonlimber_spectra_cov(radial, amin, nwindow, include_ia, include_rsd,
      lmax, nchi, chi_min, correction[0], correction[1]);

  // Only a pair with at least one galaxy (lens) field receives the
  // correction. Retain the caller's shear-shear spectra, including IA.
  // Lens fields come first, so a pair holds a lens exactly when its first
  // field is a lens. The counter pair walks the triangular order of the
  // spectra rows. For a requested ell inside [2,lmax], an integer here,
  // offset = ell-2 selects the correction at that multipole.
  int pair = 0;
  for (int first=0; first<nfield; first++) {
    for (int second=first; second<nfield; second++) {
      if (first < radial->nlens) {
        for (int index=0; index<nell; index++) {
          const double value = ell[index];
          if (value >= 2.0
              && value <= lmax) {
            const int offset = (int) value-2;
            spectra[pair][index] += correction[0][pair][offset]
                                   -correction[1][pair][offset];
          }
        }
      }
      pair++;
    }
  }
  free(correction);
}


// ============================================================================
// [SECTION] NONLINEAR GALAXY CLUSTERING AT UNEQUAL TIMES (LOW-RANK FIT)
// ============================================================================
//
// The galaxy window already carries the signed linear bias b_i(z).
// Approximate the unequal-time power by sqrt(P(k,z) P(k,z')). For each
// lens bin, fit the square root of nonlinear matter power in the form
//
//   sqrt(P(k,z)) = sqrt(P(k,z_i)) sum_r K_ir(k) Z_ir(z).
//
// z_i is a fixed pivot inside the bin. Factoring out its spectrum keeps
// the high-amplitude part of P from dominating the fit. The remaining
// matrix has one column per redshift, weighted by sqrt(n_i/max n_i).
//
// The weights divide back out of Z; they never replace the physical
// density in the projection. With scale-independent growth this ratio
// separates exactly at rank one.
//
// The baseline FKEM correction (the hybrid of nonlimber_spectra_cov)
// stays in every galaxy-shear spectrum. All galaxy pairs, including
// unobserved cross-bin pairs, get the same low-rank treatment. This is a
// model for unequal times. Increasing the rank tests the numerical
// factorization, not the geometric-mean model.
//
// PHYSICAL DERIVATION & LOGIC FLOW
// 1. For lens bin i, let z_i be the peak of its redshift density n_i(z).
//    Define R_i(k,z) = sqrt(P(k,z)/P(k,z_i)). Then the unequal-time
//    geometric-mean model is sqrt(P(k,z) P(k,z')) =
//    sqrt(P(k,z_i) P(k,z_j)) R_i(k,z) R_j(k,z').
// 2. Fit R_i by a singular-value decomposition of the matrix
//    M_i(k,z) = sqrt(max(n_i(z),0)/max(n_i) + 1e-10) R_i(k,z).
//    Divide the fitted redshift vectors by the same weight. The result
//    is R_i(k,z) ~= sum_r K_ir(k) Z_ir(z), with rank controlling only
//    the accuracy of this separation.
// 3. FFTLog integrates each Z_ir through the signed lens window:
//    F_ir(l,k) = integral dchi W_i(chi) Z_ir(z) j_l(k chi).
//    The input uses chi W_i Z_ir because FFTLog integrates dln(chi).
// 4. At each k, sum the retained modes before forming field pairs:
//    T_i(l,k) = sqrt(P(k,z_i)) sum_r K_ir(k) F_ir(l,k).
//    C_ij(l) = (2/pi) integral dln(k) k^3 T_i(l,k) T_j(l,k).
//    Multiply each T by the square root of the trapezoidal weight,
//    so their dot product gives the quadrature and remains a Gram matrix.
// ---------------------------------------------------------------------------
enum { SVD_NZ_COV = 128, SVD_NK_COV = 1024 };

// Linear interpolation on a unit-spaced grid, including the endpoints.
// Tiny tails outside the fitted redshift interval use the endpoint ratio.
static inline double svd_sample_cov(
    const double* table,          // sample_count values in grid order
    const int sample_count,       // number of samples
    const double grid_position    // coordinate in grid intervals
  )
{
  if (grid_position <= 0.0) {
    return table[0];
  }
  if (grid_position >= sample_count-1) {
    return table[sample_count-1];
  }
  const int lower_index = (int) grid_position;
  return table[lower_index]
      +(grid_position-lower_index)
          *(table[lower_index+1]-table[lower_index]);
}


// Fit one bin. Each caller owns its GSL work arrays. The output rows
// begin at this lens's first retained mode, indexed locally from zero.
static int svd_lens_cov(
    const struct radial_cov* grid, // log-distance snapshot
    const int lens,                // galaxy field index
    const int rank,                // retained singular modes
    const double* wavenumbers,    // [SVD_NK_COV] in H0/c
    const double chi_min,          // first distance in c/H0
    const double step,             // spacing in ln chi
    double* pivot,                 // output scale factor at peak n(z)
    double** factors,              // [rank][SVD_NK_COV] output K
    double** inputs                // [rank][nchi] FFTLog inputs
  )
{
  // The SVD fits only the redshifts with lens support. The small floor
  // keeps low-density tails from dividing the fitted Z modes by zero.
  const int distance_count = grid->nnode;
  const double* scale_factors = grid->geometry[0];
  const double* window = grid->window[0][lens];
  double maximum = 0.0;
  int peak = 0;
  for (int sample_index=0; sample_index<distance_count; sample_index++) {
    const double value = nz_lens_photoz(
        1.0/scale_factors[sample_index]-1.0, lens);
    if (value > maximum) {
      maximum = value;
      peak = sample_index;
    }
  }
  if (!(maximum > 0.0)) {
    return GSL_EDOM;
  }
  const double floor_n = maximum*1.e-10;
  int first = 0;
  int last = distance_count-1;
  while (first < peak
      && nz_lens_photoz(1.0/scale_factors[first]-1.0, lens) < floor_n) {
    first++;
  }
  while (last > peak
      && nz_lens_photoz(1.0/scale_factors[last]-1.0, lens) < floor_n) {
    last--;
  }
  if (first >= last) {
    return GSL_EDOM;
  }

  const double zmin = 1.0/scale_factors[first]-1.0;
  const double dz = (1.0/scale_factors[last]
      -1.0/scale_factors[first])/(SVD_NZ_COV-1);
  *pivot = scale_factors[peak];
  double reference[SVD_NK_COV];
  double weight[SVD_NZ_COV];
  Pdelta_at_a(*pivot, wavenumbers, SVD_NK_COV, reference);
  for (int wavenumber_index=0;
       wavenumber_index<SVD_NK_COV; wavenumber_index++) {
    if (!isfinite(reference[wavenumber_index])
        || reference[wavenumber_index] <= 0.0) {
      return GSL_EDOM;
    }
  }

  gsl_matrix* left_singular_vectors = gsl_matrix_alloc(SVD_NK_COV, SVD_NZ_COV);
  gsl_matrix* right_singular_vectors = gsl_matrix_alloc(SVD_NZ_COV, SVD_NZ_COV);
  gsl_vector* sigma = gsl_vector_alloc(SVD_NZ_COV);
  gsl_vector* scratch = gsl_vector_alloc(SVD_NZ_COV);
  int status = GSL_ENOMEM;
  if (!left_singular_vectors
      || !right_singular_vectors
      || !sigma
      || !scratch) {
    goto release;
  }

  for (int sample_index=0; sample_index<SVD_NZ_COV; sample_index++) {
    const double redshift = zmin+sample_index*dz;
    const double density = nz_lens_photoz(redshift, lens);
    weight[sample_index] = sqrt(fmax(density, 0.0)/maximum+1.e-10);
    double power[SVD_NK_COV];
    Pdelta_at_a(1.0/(1.0+redshift), wavenumbers, SVD_NK_COV, power);
    for (int wavenumber_index=0;
         wavenumber_index<SVD_NK_COV; wavenumber_index++) {
      if (!isfinite(power[wavenumber_index])
          || power[wavenumber_index] < 0.0) {
        status = GSL_EDOM;
        goto release;
      }
      gsl_matrix_set(left_singular_vectors, wavenumber_index,
          sample_index, weight[sample_index]
              *sqrt(power[wavenumber_index]
                  /reference[wavenumber_index]));
    }
  }
  status = gsl_linalg_SV_decomp(left_singular_vectors,
      right_singular_vectors, sigma, scratch);
  if (status != GSL_SUCCESS) {
    goto release;
  }
  for (int mode_index=0; mode_index<rank; mode_index++) {
    double zfactor[SVD_NZ_COV];
    for (int sample_index=0; sample_index<SVD_NZ_COV; sample_index++) {
      zfactor[sample_index] = gsl_matrix_get(right_singular_vectors,
          sample_index, mode_index)/weight[sample_index];
    }
    for (int wavenumber_index=0;
         wavenumber_index<SVD_NK_COV; wavenumber_index++) {
      factors[mode_index][wavenumber_index] = gsl_matrix_get(
          left_singular_vectors, wavenumber_index, mode_index)
          *gsl_vector_get(sigma, mode_index);
    }
    // dchi = chi dlnchi. Do not multiply by linear growth again.
    for (int sample_index=0; sample_index<distance_count; sample_index++) {
      const double redshift_grid_position =
          (1.0/scale_factors[sample_index]-1.0-zmin)/dz;
      const double distance = chi_min*exp(sample_index*step);
      inputs[mode_index][sample_index] = distance*window[sample_index]
          *svd_sample_cov(zfactor, SVD_NZ_COV,
              redshift_grid_position);
    }
  }

release:
  if (scratch) {
    gsl_vector_free(scratch);
  }
  if (sigma) {
    gsl_vector_free(sigma);
  }
  if (right_singular_vectors) {
    gsl_matrix_free(right_singular_vectors);
  }
  if (left_singular_vectors) {
    gsl_matrix_free(left_singular_vectors);
  }
  return status;
}


// FFTLog projects each retained Z with the physical lens window. Combine
// modes at fixed k before multiplying two fields. An outer product then
// includes all cross-mode terms even if the bins use different bases.
//
//   T_i(l,k) = sqrt(P(k,z_i)) sum_r K_ir(k) int dchi W_i Z_ir j_l(k chi)
//   C_ij(l)  = (2/pi) int dlnk k^3 T_i(l,k) T_j(l,k)
//
// Absorb the square root of the positive trapezoidal measure into both
// transfers. Each integer multipole is a Gram matrix of all lens fields.
// The mixed shear and lens covariance still needs its own positivity test.
void apply_svd_gg_cov(
    const struct radial_cov* radial, // field order of spectra
    const double amin,              // far boundary in scale factor
    const int nwindow,              // window interpolation samples
    const int lmax,                 // last corrected integer multipole
    const int nchi,                 // number of log-distance samples
    const double chi_min,           // lower integration distance
    const int rank,                 // singular modes per lens
    const int nell,                 // requested multipoles
    const double* ell,              // [nell] in original order
    double* const* spectra          // [triangular pair][nell] in/out
  )
{
  const int nlens = radial->nlens;
  const int nfield = nlens+radial->nsource;
  const int intervals = nchi > 0 ? nchi-1 : 0;
  if (rank < 1
      || rank > 16
      || lmax < 2
      || lmax > INT_MAX-16
      || intervals > INT_MAX/4
      || nlens < 1
      || intervals < 64
      || 0 != (intervals & (intervals-1))
      || !isfinite(chi_min)
      || chi_min <= 0.0) {
    log_fatal("Invalid density SVD rank, multipoles or distance grid");
    exit(1);
  }
  const int extra = intervals/4;
  const int nk = nchi+2*extra;
  const int nmode = nlens*rank;
  const double chi_max = chi(amin);
  const double step = log(chi_max/chi_min)/intervals;
  // Include the FFTLog guards at both ends of the union of k grids.
  const double lo = log(3.0/chi_max)-extra*step;
  const double hi = log((lmax+1.0)/chi_min)+extra*step;
  const double dk = (hi-lo)/(SVD_NK_COV-1);
  double wavenumbers[SVD_NK_COV];
  for (int wavenumber_index=0;
       wavenumber_index<SVD_NK_COV; wavenumber_index++) {
    wavenumbers[wavenumber_index] = exp(lo+wavenumber_index*dk);
  }

  struct radial_cov* grid = radial_logchi_cov(
      amin, chi_min, nchi, nwindow, 0);
  double** inputs = (double**) malloc2d(nmode, nchi);
  double** factors = (double**) malloc2d(nmode, SVD_NK_COV);
  double* pivot = (double*) malloc1d(nlens);
  int* status = (int*) malloc1d_int(nlens);
  // Initialize lazy core readers serially before assigning independent
  // lens bins to threads. Restore the GSL handler after all workers exit.
  (void) Pdelta(1.0, 0.9);
  for (int lens_index=0; lens_index<nlens; lens_index++) {
    (void) nz_lens_photoz(0.5, lens_index);
  }
  gsl_error_handler_t* previous = gsl_set_error_handler_off();
  // Each thread fits one lens's redshift dependence. The bins share
  // only the read-only distance and k grids; output rows do not overlap.
  #pragma omp parallel for schedule(static)
  for (int lens_index=0; lens_index<nlens; lens_index++) {
    status[lens_index] = svd_lens_cov(grid, lens_index, rank,
        wavenumbers, chi_min, step, pivot+lens_index,
        factors+lens_index*rank, inputs+lens_index*rank);
  }
  gsl_set_error_handler(previous);
  free_radial_cov(grid);
  for (int lens_index=0; lens_index<nlens; lens_index++) {
    if (status[lens_index] != GSL_SUCCESS) {
      log_fatal("Density SVD failed for lens %d: %s", lens_index,
                gsl_strerror(status[lens_index]));
      exit(1);
    }
  }
  free(status);

  int* powers = (int*) malloc1d_int(nmode);
  for (int mode_row=0; mode_row<nmode; mode_row++) {
    powers[mode_row] = 0;
  }
  struct fftlog_workspace_cov* work = fftlog_create_cov(
      nchi, intervals, 4*intervals, extra, chi_min, step,
      nmode, powers, (const double* const*) inputs);
  free(inputs);
  free(powers);

  // Sixteen multipoles bound the large radial workspaces independently
  // of the cap. The small C_l table allows repeated or unordered requests.
  double** wave = (double**) malloc2d(16, nk);
  double*** transfer = (double***) malloc3d(16, nmode, nk);
  double*** field = (double***) malloc3d(16, nlens, nk);
  double** cells = (double**) malloc2d(nlens*(nlens+1)/2, lmax-1);
  for (int first=2; first<=lmax; first+=16) {
    const int count = lmax-first+1 < 16 ? lmax-first+1 : 16;
    fftlog_execute_cov(work, first, count, wave, transfer);
    // A thread handles one multipole and lens. At each k it combines
    // that lens's SVD modes before multiplying by the square root of
    // pivot power and the positive k quadrature weight.
    #pragma omp parallel for collapse(2) schedule(static)
    for (int multipole_offset=0; multipole_offset<count; multipole_offset++) {
      for (int lens_index=0; lens_index<nlens; lens_index++) {
        double* restrict result = field[multipole_offset][lens_index];
        Pdelta_at_a(pivot[lens_index], wave[multipole_offset], nk, result);
        const double power_grid_start =
            (log(wave[multipole_offset][0])-lo)/dk;
        for (int wavenumber_index=0; wavenumber_index<nk; wavenumber_index++) {
          const double power_grid_position =
              power_grid_start+wavenumber_index*(step/dk);
          double sum = 0.0;
          for (int mode_index=0; mode_index<rank; mode_index++) {
            const int row = lens_index*rank+mode_index;
            const double factor = svd_sample_cov(factors[row],
                SVD_NK_COV, power_grid_position);
            sum += transfer[multipole_offset][row][wavenumber_index]*factor;
          }
          const double wavenumber = wave[multipole_offset][wavenumber_index];
          const double endpoint = 0 == wavenumber_index
              || wavenumber_index == nk-1 ? 0.5 : 1.0;
          result[wavenumber_index] = sum
              *sqrt(result[wavenumber_index]*endpoint*(2.0/M_PI)
                  *step*wavenumber*wavenumber*wavenumber);
        }
      }
    }
    // A thread forms one multipole and first-lens row of the Gram
    // matrix. Its two lanes accumulate adjacent k samples of the same
    // pair, then join the unpaired final sample in scalar arithmetic.
    #pragma omp parallel for collapse(2) schedule(static)
    for (int multipole_offset=0; multipole_offset<count; multipole_offset++) {
      for (int lens_index=0; lens_index<nlens; lens_index++) {
        const double* restrict left = field[multipole_offset][lens_index];
        for (int other_lens_index=lens_index;
             other_lens_index<nlens; other_lens_index++) {
          const double* restrict right =
              field[multipole_offset][other_lens_index];
          // Unlike the two-pair Limber loop, both lanes contribute to
          // this same spectrum. For one k the scalar update would be
          //   dot = fma(left[sample], right[sample], dot);
          // The vector uses separate sums for even and odd k samples.
          // Their final addition changes reduction order, not the
          // dot-product formula.
          // The lane accumulators start at zero for this field pair.
          v2d pair = simde_mm_setzero_pd();
          // nchi = intervals + 1 is odd: intervals is a power of two.
          // extra = intervals/4, so nk = nchi + 2*extra is also odd.
          // Every iteration consumes two samples; nk-1 remains unpaired.
          // scalar: add left[k]*right[k] for k=0..nk-2 to the Gram
          // product; lane 0 holds even k and lane 1 holds odd k.
          for (int wave_pair_index=0;
               wave_pair_index<nk-1; wave_pair_index+=2) {
            // Load the two adjacent k values for the first lens.
            // loadu needs no alignment, but both array entries must exist.
            const v2d left_pair = simde_mm_loadu_pd(left+wave_pair_index);
            // Load the same two k values for the second lens.
            const v2d right_pair = simde_mm_loadu_pd(right+wave_pair_index);
            // Multiply the two fields and accumulate in the same lane.
            // A native fused multiply-add rounds the sum only once.
            pair = simde_mm_fmadd_pd(left_pair, right_pair, pair);
          }
          double lanes[2];
          // Store even-k sum in lanes[0] and odd-k sum in lanes[1].
          // The destination holds both values and needs no alignment.
          simde_mm_storeu_pd(lanes, pair);
          const int row = lens_index*nlens
              -lens_index*(lens_index+1)/2+other_lens_index;
          cells[row][first+multipole_offset-2] = lanes[0]+lanes[1]
              +left[nk-1]*right[nk-1];
        }
      }
    }
  }
  for (int lens_index=0; lens_index<nlens; lens_index++) {
    for (int other_lens_index=lens_index;
         other_lens_index<nlens; other_lens_index++) {
      const int from = lens_index*nlens
          -lens_index*(lens_index+1)/2+other_lens_index;
      const int to = lens_index*nfield
          -lens_index*(lens_index+1)/2+other_lens_index;
      for (int multipole_offset=0; multipole_offset<nell; multipole_offset++) {
        if (ell[multipole_offset] >= 2.0
            && ell[multipole_offset] <= lmax) {
          spectra[to][multipole_offset] =
              cells[from][(int) ell[multipole_offset]-2];
        }
      }
    }
  }
  fftlog_free_cov(work);
  free(cells);
  free(field);
  free(transfer);
  free(wave);
  free(factors);
  free(pivot);
}


// ============================================================================
// [SECTION] SPHERICAL-BESSEL FFTLOG ENGINE
// ============================================================================
//
// At the top of this file <complex.h> is included before <fftw3.h> on
// purpose: FFTW then defines fftw_complex as the C99 double complex type,
// so the Fourier coefficients below are multiplied, divided and conjugated
// with ordinary complex arithmetic (*=, conj) instead of re/im array pairs.

// A recipe is an FFTW plan: FFTW's precomputed sequence of steps for one
// transform length and memory layout. Executing an existing plan on new
// arrays is thread safe; creating or destroying one is not.
//
// The caller owns one recipe and one set of radial Fourier coefficients.
// Workers borrow that recipe, but only write their own scratch rows,
// indexed by OpenMP thread number.
//
// A real input of length nfft has nfreq = nfft/2+1 independent Fourier
// coefficients, frequencies 0..nfft/2; the negative frequencies are their
// complex conjugates.
struct fftlog_workspace_cov {
  int nchi;                    // number of physical distance samples
  int padding;                 // zero guard before the physical interval
  int nfft;                    // full, padded transform length
  int extra;                   // extra reciprocal-grid samples per end
  int nfield;                  // number of radial functions
  int nthreads;                // allocated worker count
  int* inverse_power;          // [field], kernel selector: density 0,
                               // lensing 2, redshift distortions FFTLOG_RSD_COV
  double chi_min;              // first physical distance
  double dlnchi;               // uniform logarithmic spacing
  double** real;               // [thread][nfft], input or inverse output
  fftw_complex** scratch;      // [thread][nfft/2+1], inverse coefficients
  fftw_complex** forward;      // [field][nfft/2+1], reusable forward FFT
  fftw_complex** kernel;       // [ell in block][frequency], density Mellin
  fftw_plan inverse;           // single shared complex-to-real recipe
};

// -----------------------------------------------------------------------
// Prepare the ell-independent part of a spherical-Bessel projection.
//
// A projected field contains integral dlnchi f(chi) j_l(k chi). FFTLog
// represents f as complex powers of chi, whose Bessel integrals are
// known analytically. The powers come from an ordinary discrete Fourier
// transform in ln(chi): on a uniform ln(chi) grid the Fourier mode
// exp(i eta ln chi) is the power chi^(i eta).
//
// The FFTLog bias nu = 1 is a power-law tilt, unrelated to galaxy bias:
// the code Fourier transforms f(chi)/chi, so each mode of f is
// chi^(1+i eta), and restores the removed power through the Mellin kernel
// and 1/k (fftlog_execute_cov). This is the single-Bessel construction of
// Fang et al. (arXiv:1911.11947).
//
// A Mellin integral is the integral over t > 0 of t^(s-1) times the
// kernel. Those of the three kernels converge in these strips:
//
//   density, j_l                -l  < Re(s) < 2
//   lensing, j_l(t)/t^2         2-l < Re(s) < 4
//   redshift distortions, j_l'' 2-l < Re(s) < 2 (its tail falls as 1/t)
//
// Re(s) = nu = 1 lies inside all three for every l >= 2.
//
// Array layout: real[m] = f(chi_m)/chi_m, with
//
//   chi_m = chi_min*exp((m-padding)*dlnchi),  m = 0..nfft-1.
//
// The physical interval occupies indices padding..padding+nchi-1.
// Everything else is zero: those empty samples separate periodic copies
// of the input, rather than extrapolating the survey to other distances.
//
// A frequency taper suppresses the highest quarter of Fourier modes to
// reduce ringing at interval edges. Radial support and taper accuracy
// must still be tested against direct integrals for each survey.
//
// Only two plans are made, serially, because FFTW's planner is not thread
// safe. FFTW_ESTIMATE picks each recipe by heuristics, without trial
// transforms, so planning neither overwrites the arrays nor depends on
// timing measurements.
//
// Every field uses the same forward recipe with new arrays; it is
// destroyed after the coefficients are saved. The inverse recipe survives
// for every later multipole block.
//
// The worker scratch rows match row 0, on which the plans were made, in
// dimensions and alignment. New-array execution needs the planned length,
// the same out-of-place layout and the same alignment, and the grouped
// allocations give every row the 64-byte alignment of row 0.
//
// Parameters (see spectra_cov.h for the grid contract):
//   nchi, chi_min, dlnchi - physical samples chi_min*exp(i*dlnchi)
//   padding, nfft         - zero guard below chi_min; padded FFT length
//   extra                 - reciprocal samples read beyond each end
//   nfield, inverse_power - number of inputs; kernel selector 0, 2 or
//                           FFTLOG_RSD_COV each (spectra_cov.h)
//   radial                - [field][nchi] values f = chi*W, copied
// Returns a heap-owned workspace; release it with fftlog_free_cov.
// -----------------------------------------------------------------------
struct fftlog_workspace_cov* fftlog_create_cov(
    const int nchi,                  // radial samples before padding
    const int padding,               // lower zero guard
    const int nfft,                  // padded transform length
    const int extra,                 // output extension in log k
    const double chi_min,            // positive minimum distance
    const double dlnchi,             // positive log-distance interval
    const int nfield,                // independent radial inputs
    const int* inverse_power,        // kernel choice for each input
    const double* const* radial      // [field][nchi] signed radial values
  )
{
  if (nchi < 3
      || padding < 1
      || nfft < 8
      || nfft < nchi+2*padding
      || 0 != nfft%2
      || extra < 0
      || extra > padding
      || nfield < 1
      || !isfinite(chi_min)
      || chi_min <= 0.0
      || !isfinite(dlnchi)
      || dlnchi <= 0.0) {
    log_fatal("fftlog_create_cov: invalid radial grid or FFT shape");
    exit(1);
  }

  // FFTW splits these lengths into short transforms of 2, 3, 5 or 7
  // samples. The factor of a short transform is called its radix: a length
  // N = 2^a 3^b 5^c 7^d is a chain of radix-2, 3, 5 and 7 steps, each done
  // by a small, hard-coded FFTW kernel. A length with a large prime factor
  // needs a different, more expensive decomposition.
  //
  // The caller rounds its base size once and doubles it with refinement so
  // the Fourier period remains fixed. The loop below divides out each
  // allowed factor as often as it divides; any remainder above 1 is a
  // larger prime factor, which is rejected.
  int remaining = nfft;
  const int factors[4] = {2, 3, 5, 7};
  for (int factor=0; factor<4; factor++) {
    while (0 == remaining%factors[factor]) {
      remaining /= factors[factor];
    }
  }
  if (1 != remaining) {
    log_fatal("fftlog_create_cov: FFT length needs only 2/3/5/7 factors");
    exit(1);
  }

  struct fftlog_workspace_cov* work = malloc(sizeof(*work));
  if (NULL == work) {
    log_fatal("fftlog_create_cov: workspace allocation failed");
    exit(1);
  }
  work->nchi = nchi;
  work->padding = padding;
  work->nfft = nfft;
  work->extra = extra;
  work->nfield = nfield;
  work->chi_min = chi_min;
  work->dlnchi = dlnchi;

  // Worker rows are indexed by omp_get_thread_num(), so allocate one for
  // every thread of the largest team a later parallel region can start.
  work->nthreads = 1;
#ifdef _OPENMP
  work->nthreads = omp_get_max_threads();
#endif

  // Group arrays by role: a real row and a complex scratch row for each
  // worker, the nfreq saved forward coefficients of every field, and the
  // Mellin kernels of at most 16 multipoles, one block of the caller.
  const int nfreq = nfft/2+1;
  work->inverse_power = (int*) malloc1d_int(nfield);
  work->real = (double**) malloc2d(work->nthreads, nfft);
  work->scratch = (fftw_complex**)
      malloc2d_fftwc(work->nthreads, nfreq);
  work->forward = (fftw_complex**) malloc2d_fftwc(nfield, nfreq);
  work->kernel = (fftw_complex**) malloc2d_fftwc(16, nfreq);

  // Plan serially on worker row 0. The real-to-complex (r2c) recipe maps
  // nfft doubles to nfreq coefficients; the complex-to-real (c2r) recipe
  // maps them back. FFTW lets a c2r transform overwrite its complex input,
  // so the inverse only ever reads a worker's scratch copy, never the
  // saved forward coefficients (fftlog_execute_cov).
  fftw_plan forward = fftw_plan_dft_r2c_1d(nfft, work->real[0],
      work->scratch[0], FFTW_ESTIMATE);
  work->inverse = fftw_plan_dft_c2r_1d(nfft, work->scratch[0],
      work->real[0], FFTW_ESTIMATE);
  if (NULL == forward
      || NULL == work->inverse) {
    log_fatal("fftlog_create_cov: FFTW plan creation failed");
    exit(1);
  }

  // Each field has its own radial selection. Save its forward transform
  // once: changing ell later changes only the Bessel integration kernel.
  //
  // One iteration prepares one field on one worker: it lays out f/chi on
  // the padded ln(chi) array, expands it in Fourier modes (the powers of
  // chi of the header) and tapers the highest frequencies. Fields are
  // independent, and each writes only its own coefficient row. A worker
  // fully clears its row before inserting the physical samples, including
  // the unused tail left by rounding the FFT size upward.
  for (int field=0; field<nfield; field++) {
    if (0 != inverse_power[field]
        && 2 != inverse_power[field]
        && inverse_power[field] != FFTLOG_RSD_COV) {
      log_fatal(
          "fftlog_create_cov: kernel must be power 0, 2 or FFTLOG_RSD_COV");
      exit(1);
    }
    for (int node=0; node<nchi; node++) {
      if (!isfinite(radial[field][node])) {
        log_fatal("fftlog_create_cov: radial input must be finite");
        exit(1);
      }
    }
  }
  #pragma omp parallel for schedule(static)
  for (int field=0; field<nfield; field++) {
    int id = 0;
#ifdef _OPENMP
    id = omp_get_thread_num();
#endif
    work->inverse_power[field] = inverse_power[field];
    for (int node=0; node<nfft; node++) {
      work->real[id][node] = 0.0;
    }

    // Physical sample node sits at chi = chi_min*exp(node*dlnchi), array
    // index padding+node. Dividing f by chi applies the FFTLog bias nu = 1
    // (the power-law tilt, not a galaxy bias).
    for (int node=0; node<nchi; node++) {
      const double chi = chi_min*exp(node*dlnchi);
      work->real[id][padding+node] = radial[field][node]/chi;
    }

    // New-array execution shares the recipe, not its original buffers.
    // Each field writes separate coefficients; a later inverse cannot
    // overwrite them because it uses the worker's scratch allocation.
    // FFTW's forward sign: X_j = sum_m real[m]*exp(-2 pi i j m/nfft),
    // stored for j = 0..nfft/2.
    fftw_execute_dft_r2c(forward, work->real[id], work->forward[field]);

    // Taper the top quarter of the stored frequencies: width = nfft/8 of
    // the nfft/2 frequency steps (the FAST-PT window of McEwen et al.,
    // arXiv:1603.04826, appendix on edge effects). x = position falls from
    // 1 at the first tapered node to 0 at the Nyquist frequency nfft/2, the
    // highest frequency the grid represents. The taper is
    //
    //   W(x) = x - sin(2 pi x)/(2 pi),  W' = 1 - cos(2 pi x).
    //
    // W, W' and W'' join the untouched modes (W = 1) continuously and all
    // vanish at the Nyquist end. W = 0 there also removes the Nyquist
    // coefficient, whose frequency +nfft/2 is the same discrete mode as
    // -nfft/2; once multiplied by a complex kernel, its imaginary part
    // would be discarded by FFTW's c2r inverse.
    const int width = nfft/8;
    for (int node=nfreq-1-width; node<nfreq; node++) {
      const double position = (double) (nfreq-1-node)/width;
      const double taper = position-sin(2.0*M_PI*position)/(2.0*M_PI);
      work->forward[field][node] *= taper;
    }
  }

  // Every field's coefficients are saved; the forward recipe is no longer
  // needed. The inverse recipe stays in the workspace.
  fftw_destroy_plan(forward);
  return work;
}

// Why guard scalar math with AVX2? On x86, GCC can call __muldc3 and
// __divdc3 for C99 complex products and quotients. Writing out their real
// and imaginary parts keeps the arithmetic inside the frequency loop.
// Other targets use the C99 operations directly.
#if defined(SIMDE_X86_AVX2_NATIVE)
// Pack the two components without evaluating real + I*imag. That
// expression can change signed zero or introduce NaN for infinite inputs.
// C99 stores a complex number as two consecutive reals, real part first.
static inline double complex fftlog_complex_cov(double real, double imag)
{
#if HEDLEY_HAS_BUILTIN(__builtin_complex)
  return __builtin_complex(real, imag);
#else
  const double parts[2] = {real, imag};
  double complex value;
  memcpy(&value, parts, sizeof(value));
  return value;
#endif
}

// Round each multiplication before the addition or subtraction. Fusing
// them can shift the FFTLog phase over its 64-node recurrence. A local
// barrier keeps GCC's optimization options the same as the calling loop.
// always_inline puts this arithmetic at each call site in the node loop.
static inline __attribute__((always_inline)) double fftlog_multiply_cov(
    double x, double y
  )
{
#if defined(__clang__)
  // Clang's local pragma prevents contraction of this product with its sum.
  #pragma clang fp contract(off)
  return x*y;
#elif HEDLEY_HAS_BUILTIN(__builtin_assoc_barrier)
  // Hedley probes whether the compiler has this builtin. The barrier
  // rounds x*y before a caller adds or subtracts it, preventing an FMA.
  return __builtin_assoc_barrier(x*y);
#else
  // Without the builtin, volatile forces a store of the rounded product
  // before the caller can use it in an addition or subtraction.
  const volatile double product = x*y;
  return product;
#endif
}

// (a + i b)(c + i d) = (ac - bd) + i(ad + bc).
// always_inline keeps these four products inside the frequency loop.
static inline __attribute__((always_inline)) double complex fftlog_product_cov(
    double complex x, double complex y
  )
{
  const double real = fftlog_multiply_cov(creal(x), creal(y))
                    - fftlog_multiply_cov(cimag(x), cimag(y));
  const double imag = fftlog_multiply_cov(creal(x), cimag(y))
                    + fftlog_multiply_cov(cimag(x), creal(y));
  return fftlog_complex_cov(real, imag);
}

// For s=1+i eta, (ell+s-2)(ell+3-s) = a+i b, where
// a=(ell-1)(ell+2)+eta^2 and b=3 eta. At ell>=2, a>=4+eta^2>|b|.
// For kernel = u+i v, Smith's division uses r=b/a, with |r|<1:
//   (u+i v)/(a+i b) = [(u+v*r)+i(v-u*r)]/(a+b*r).
// The ratio avoids the larger squares in the direct conjugate formula.
static inline double complex fftlog_lensing_kernel_cov(
    double complex kernel, double ell, double eta
  )
{
  const double a = (ell-1.0)*(ell+2.0) + eta*eta;
  const double b = 3.0*eta;
  const double ratio = b/a;
  const double denominator = a + b*ratio;
  const double real = (creal(kernel) + cimag(kernel)*ratio)/denominator;
  const double imag = (cimag(kernel) - creal(kernel)*ratio)/denominator;
  return fftlog_complex_cov(real, imag);
}
#endif

// -----------------------------------------------------------------------
// Integrate each radial Fourier mode against a spherical Bessel function.
//
// One FFTLog transform has three steps: expand the radial input in
// powers of distance (the forward FFT saved by fftlog_create_cov),
// integrate each power against the Bessel kernel analytically (multiply
// its coefficient by a Mellin kernel), and add the integrated powers at
// every output k (one inverse FFT per field and multipole).
//
// A Fourier mode of f/chi becomes chi^s in f, where s = 1 + i eta.
// Substitution t = k chi gives k^-s times the Mellin integral
//
//   M_l(s) = integral_0^infinity dt t^(s-1) j_l(t)
//          = sqrt(pi) 2^(s-2) Gamma((l+s)/2)/Gamma((l+3-s)/2).
//
// Multiplying the Fourier coefficients by M_l performs this integral
// for all modes; the inverse FFT adds their contributions at each k.
//
// Compute gamma ratios for the first even and odd ell only. The identity
// Gamma(z+1) = z Gamma(z) advances each sequence by two multipoles:
//
//   M_(l+2)(s) = (l+s)/(l+3-s) M_l(s).
//
// For lensing, the radial input stays f = chi*W, as for density: the
// 1/(k chi)^2 stays inside the Bessel kernel, j_l(t)/t^2, instead of an
// external k^-2 with the input divided by chi^2. Its Mellin kernel is
//
//   M_l(s-2) = M_l(s)/[(l+s-2)(l+3-s)],
//
// again from Gamma(z+1) = z Gamma(z). This avoids amplifying the observer
// endpoint by chi^-2, as in the N5K non-Limber comparison of Leonard et
// al., arXiv:2212.04291.
//
// For redshift space the kernel is j_l''(t). Integrating by parts twice
// (both boundary terms vanish inside the convergence strip),
//
//   integral dt t^(s-1) j_l''(t) = (s-1)(s-2) integral dt t^(s-3) j_l(t)
//                                = (s-1)(s-2) M_l(s-2),
//
// the lensing kernel times (s-1)(s-2). The radial input is again f = chi*W.
//
// The two padded origins set the Fourier phase. FFT index padding is
// anchored at k0 = (ell+1)/chi_max; reading extra earlier/later indices
// extends the integration range without changing that phase anchor.
//
// PHYSICAL DERIVATION & LOGIC FLOW
// Notation: N = nfft, L = N*dlnchi (the ln(chi) period of the array),
// eta_j = 2 pi j/L, s_j = 1 + i eta_j, p = inverse_power (0 or 2).
//
// 1. Expansion (fftlog_create_cov). Array index m holds
//      chi_m = chi_origin*exp(m*dlnchi),
//      chi_origin = chi_min*exp(-padding*dlnchi),
//    and X_j = sum_m [f/chi](chi_m) exp(-2 pi i j m/N). Inverting,
//      f(chi) = (1/N) sum_j X_j chi_origin^(-i eta_j) chi^(s_j),
//    where a negative j carries the complex conjugate of X_|j|.
// 2. Bessel integral of one power, with t = k chi:
//      integral dlnchi chi^s j_l(k chi)/(k chi)^p = k^(-s) M_l(s-p).
// 3. Sum over powers:
//      F_l(k) = (1/(N k)) sum_j X_j M_l(s_j-p) (chi_origin k)^(-i eta_j).
// 4. Output grid. Inverse index n holds k_n = k_origin*exp(n*dlnchi),
//      k_origin = k0*exp(-padding*dlnchi),
//    so index padding holds k0 = (l+1)/chi_max. Then
//      (chi_origin k_n)^(-i eta_j) = phase_j exp(-2 pi i j n/N),
//      phase_j = (chi_origin k_origin)^(-i eta_j),
//    and chi_origin*k_origin = origin*k0 in the code: the product of the
//    two padded origins.
// 5. Sign. FFTW's c2r inverse sums exp(+2 pi i j n/N). The sum of step 4
//    is real, so it equals the FFTW inverse of conjugated coefficients:
//      scratch_j = conj(X_j * kernel_j * phase_j),
//    kernel_j = M_l(s_j) for p = 0, M_l(s_j-2) for p = 2 and
//    (s_j-1)(s_j-2) M_l(s_j-2) for FFTLOG_RSD_COV.
// 6. Normalization: transfer = inverse/(N k). FFTW does not divide by
//    N, and 1/k = k^(-Re s) is the non-oscillating factor of k^(-s); its
//    oscillating factor k^(-i eta) went into the phase of step 4.
//
// Parameters (see spectra_cov.h): work, the prepared workspace, of which
// only the worker rows and the kernel table are written; the block
// first, ..., first+nell-1; outputs wave[nell][nk] and
// transfer[nell][field][nk], nk = nchi+2*extra.
// -----------------------------------------------------------------------
void fftlog_execute_cov(
    struct fftlog_workspace_cov* work, // owned transform preparation
    const int first,                  // first ell in this block
    const int nell,                   // block count, at most 16
    double* const* wave,              // [nell][nchi+2*extra]
    double** const* transfer          // [nell][field][nchi+2*extra]
  )
{
  // The kernel table holds 16 multipoles. l >= 2: the lensing integral
  // of j_l(t)/t^2 converges at Re(s) = 1 only for l >= 2, and spin-2
  // fields have no l < 2 modes.
  if (first < 2
      || nell < 1
      || nell > 16) {
    log_fatal("fftlog_execute_cov needs ell >= 2 and 1..16 multipoles");
    exit(1);
  }

  // Worker rows are indexed by thread number: a team larger than the one
  // counted at creation would index past the allocated rows.
#ifdef _OPENMP
  if (omp_get_max_threads() > work->nthreads) {
    log_fatal("fftlog_execute_cov: recreate workspace for a larger team");
    exit(1);
  }
#endif

  // nfreq stored frequencies and nk output samples per transform. The
  // array period L = nfft*dlnchi in ln(chi) sets eta_j = 2 pi j/L.
  // chi_max is the last physical sample. origin*k0 = chi_origin*k_origin
  // is the product of the two padded origins of the derivation (step 4),
  // each padding samples below its first physical value.
  const int nfreq = work->nfft/2+1;
  const int nk = work->nchi+2*work->extra;
  const double period = work->nfft*work->dlnchi;
  const double chi_max = work->chi_min
                         *exp((work->nchi-1)*work->dlnchi);
  const double origin = work->chi_min
                        *exp(-2*work->padding*work->dlnchi);

  // Tabulate the density kernels M_l(s_j) of the whole block; every field
  // shares them. At one frequency the even and the odd multipoles form two
  // independent recurrences, so one task is a (parity, frequency) pair: it
  // evaluates M_l exactly for the first multipole of its parity and steps
  // up by two.
  //
  // Distributing frequencies as well as parity lets the table use the
  // whole team: 2*nfreq tasks, whatever the field count. Workers store
  // disjoint kernels; no Fourier sum is split among them.
  int* gamma_status = malloc(2*(size_t) nfreq*sizeof(int));
  if (NULL == gamma_status) {
    log_fatal("fftlog_execute_cov cannot allocate gamma status rows");
    exit(1);
  }
  gsl_error_handler_t* previous_handler = gsl_set_error_handler_off();
  #pragma omp parallel for collapse(2) schedule(static)
  for (int parity=0; parity<2; parity++) {
    for (int node=0; node<nfreq; node++) {
      const double eta = 2.0*M_PI*node/period;
      const double complex s = 1.0+I*eta;

      // Seed l = first+parity from log-gamma: Gamma((l+1)/2) alone
      // overflows a double above l ~ 342, and |Gamma| underflows at large
      // eta (it decays like exp(-pi |eta|/4)), while the ratio of the two
      // Gammas stays moderate. GSL returns ln Gamma(z) = ln|Gamma(z)| +
      // i arg Gamma(z) as two results, for z = (l+s)/2 = (l+1)/2 + i eta/2
      // and z = (l+3-s)/2 = (l+2)/2 - i eta/2.
      gsl_sf_result numerator;       // logarithmic gamma amplitude
      gsl_sf_result numerator_phase; // gamma phase in radians
      gsl_sf_result denominator;     // logarithmic gamma amplitude
      gsl_sf_result denominator_phase; // gamma phase in radians
      const int numerator_status = gsl_sf_lngamma_complex_e(
          (first+parity+1.0)/2.0, eta/2.0,
          &numerator, &numerator_phase);
      const int denominator_status = gsl_sf_lngamma_complex_e(
          (first+parity+2.0)/2.0, -eta/2.0,
          &denominator, &denominator_phase);
      gamma_status[(size_t) parity*nfreq+node] =
          GSL_SUCCESS != numerator_status
              ? numerator_status : denominator_status;
      if (GSL_SUCCESS != gamma_status[(size_t) parity*nfreq+node]) {
        continue;
      }

      // M_l(s) = sqrt(pi) 2^(s-2) Gamma((l+s)/2)/Gamma((l+3-s)/2), with
      // 2^(s-2) = (1/2) exp(i eta ln 2): sqrt(pi)/2 is the real prefactor,
      // eta ln 2 joins the gamma phases, and the amplitudes subtract.
      double complex mellin = sqrt(M_PI)/2.0
          *cexp(numerator.val-denominator.val
                +I*(eta*log(2.0)+numerator_phase.val
                    -denominator_phase.val));

      // Store M_l for each multipole of this parity in the block, then
      // advance to l+2 with M_(l+2)(s) = (l+s)/(l+3-s) M_l(s). A block of
      // 16 takes at most seven steps from the exact seed.
      for (int index=parity; index<nell; index+=2) {
        const double ell = first+index;
        work->kernel[index][node] = mellin;
        mellin *= (ell+s)/(ell+3.0-s);
      }
    }
  }
  gsl_set_error_handler(previous_handler);
  for (size_t task=0; task<2*(size_t) nfreq; task++) {
    if (GSL_SUCCESS != gamma_status[task]) {
      log_fatal("fftlog_execute_cov gamma seed failed at parity %zu, "
                "frequency %zu: %s", task/nfreq, task%nfreq,
                gsl_strerror(gamma_status[task]));
      exit(1);
    }
  }
  free(gamma_status);

  // The reciprocal grid of each multipole. FFTLog's output has the same
  // logarithmic step as its input: k_q = k0*exp((q-extra)*dlnchi). Node
  // extra holds k0 = (l+1)/chi_max. Below k0 even the farthest shell has
  // k chi < l+1, before the first peak of j_l, which falls toward zero
  // like (k chi)^l there; node nk-1-extra holds (l+1)/chi_min. The extra
  // nodes at each end extend the k range beyond these two anchors.
  for (int index=0; index<nell; index++) {
    const double k0 = (first+index+1.0)/chi_max;
    for (int node=0; node<nk; node++) {
      wave[index][node] = k0*exp((node-work->extra)*work->dlnchi);
    }
  }

  // A transform belongs to one field and one ell: it applies steps 3-6
  // of the derivation to that field's saved coefficients. Collapse both
  // axes so the number of parallel tasks is not limited by the catalog
  // count. Each task writes its entire transfer row and borrows one
  // worker's scratch. The saved forward coefficients and plan remain
  // read-only.
  #pragma omp parallel for collapse(2) schedule(static)
  for (int index=0; index<nell; index++) {
    for (int field=0; field<work->nfield; field++) {
      int id = 0;
#ifdef _OPENMP
      id = omp_get_thread_num();
#endif
      // phase_j = (origin*k0)^(-i eta_j) = exp(i j phase_step), with
      // phase_step = -2 pi ln(origin*k0)/L (step 4 of the derivation).
      // rotation = exp(i phase_step) turns phase_j into phase_(j+1).
      const double ell = first+index;
      const double k0 = (ell+1.0)/chi_max;
      const double phase_step = -2.0*M_PI*log(origin*k0)/period;
      const double complex rotation = cexp(I*phase_step);
      double complex phase = 1.0;

      // Successive Fourier frequencies differ by a constant. Rotate the
      // phase rather than recomputing trigonometry for every coefficient;
      // reset it every 64 nodes to bound roundoff in that recurrence.
      // One iteration prepares the inverse coefficient of frequency node.
      for (int node=0; node<nfreq; node++) {
        if (0 == node%64) {
          phase = cexp(I*(node*phase_step));
        }

        // Density (p = 0) uses M_l(s) from the shared table. Lensing
        // (p = 2) divides by (l+s-2)(l+3-s), which turns it into
        // M_l(s-2), the Mellin integral of j_l(t)/t^2.
        //
        // Redshift distortions (FFTLOG_RSD_COV) need the second-derivative
        // kernel. Integrating by parts twice, with boundary terms that
        // vanish inside the Mellin convergence strip,
        //
        //   integral dt t^(s-1) j_l''(t) = (s-1)(s-2) M_l(s-2),
        //
        // so the distortion kernel is the lensing kernel times
        // (s-1)(s-2), the same factors the data-vector FFTLog carries in
        // its derivative-2 configuration.
        //
        // Step 5. Both paths form conj(forward[node]*kernel*phase), then
        // rotate phase for the next frequency. Conjugation lets FFTW's
        // exp(+i...) inverse evaluate the exp(-i...) sum of step 4.
        double complex kernel = work->kernel[index][node];
#if defined(SIMDE_X86_AVX2_NATIVE)
        if (0 != work->inverse_power[field]) {
          const double eta = 2.0*M_PI*node/period;
          kernel = fftlog_lensing_kernel_cov(kernel, ell, eta);
          if (work->inverse_power[field] == FFTLOG_RSD_COV) {
            // (s-1)(s-2) = -eta^2 - i eta.
            kernel = fftlog_product_cov(
                kernel, fftlog_complex_cov(-eta*eta, -eta));
          }
        }

        const double complex filtered =
            fftlog_product_cov(work->forward[field][node], kernel);
        work->scratch[id][node] = conj(fftlog_product_cov(filtered, phase));
        phase = fftlog_product_cov(phase, rotation);
#else
        if (0 != work->inverse_power[field]) {
          const double complex s = 1.0+I*(2.0*M_PI*node/period);
          kernel /= (ell+s-2.0)*(ell+3.0-s);
          if (work->inverse_power[field] == FFTLOG_RSD_COV) {
            kernel *= (s-1.0)*(s-2.0);
          }
        }

        work->scratch[id][node] =
            conj(work->forward[field][node]*kernel*phase);
        phase *= rotation;
#endif
      }

      // New-array execution of the shared inverse recipe: it reads this
      // worker's scratch row, which a c2r transform may overwrite, and
      // writes the worker's real row: real[n] = sum over frequencies.
      fftw_execute_dft_c2r(work->inverse, work->scratch[id], work->real[id]);

      // Step 6: normalize and store F_l(k).
      //
      // The transfer at output node q is the inverse sum at index
      // padding-extra+q divided by N*k_q. N supplies the 1/N that FFTW's
      // unnormalized inverse omits; 1/k is the k^(-1) left by the FFTLog
      // bias nu=1. Output node extra is inverse index padding, the anchor
      // k0.
      //
      // The two lanes hold two adjacent output nodes, q and q+1, of the
      // same field and multipole. Nothing is summed across lanes, and each
      // lane performs the scalar operations below (one multiply and one
      // divide, each rounded once), so SIMD and scalar results are bitwise
      // equal.
      //
      // scalar:
      //   for (int node=0; node<nk; node++) {
      //     output[node] = input[node]/(work->nfft*wave[index][node]);
      //   }
      const double* input = work->real[id]+work->padding-work->extra;
      double* output = transfer[index][field];

      // set1 duplicates N = nfft, converted to double, into both lanes so
      // both samples use the same normalization.
      const v2d vlength = simde_mm_set1_pd(work->nfft);

      // Two output nodes per step while node and node+1 are both valid;
      // an odd nk leaves the last node to the scalar statement below.
      int node = 0;
      for (; node+1<nk; node+=2) {
        // loadu reads input[node], input[node+1], the unnormalized
        // inverse sums at k[node] and k[node+1], into lanes 0 and 1; it
        // does not require the shifted physical interval to start at a
        // 16-byte aligned address.
        const v2d vinput = simde_mm_loadu_pd(input+node);

        // loadu reads wave[index][node], wave[index][node+1], the two
        // wavenumbers, into lanes 0 and 1, matching vinput lane by lane.
        const v2d vwave = simde_mm_loadu_pd(wave[index]+node);

        // mul forms N*k separately for the two wavenumbers:
        // scalar nfft*wave[index][q], rounded once.
        const v2d vscale = simde_mm_mul_pd(vlength, vwave);

        // div applies the normalization independently in both lanes:
        // input[q]/(N*k_q), rounded once, the transfer F_l(k_q).
        const v2d vvalue = simde_mm_div_pd(vinput, vscale);

        // storeu writes both results to ordinary adjacent output doubles,
        // output[node] and output[node+1], i.e. transfer[index][field]
        // [node..node+1]; both exist since node+1 < nk, and no alignment
        // is required.
        simde_mm_storeu_pd(output+node, vvalue);
      }

      // Scalar remainder: the last node when nk is odd (always so for the
      // grids of this file, nk = nchi+2*extra with nchi odd).
      if (node < nk) {
        output[node] = input[node]/(work->nfft*wave[index][node]);
      }
    }
  }
}


// Release serially after all executions finish. No output borrows storage
// from the workspace, so returned transfer arrays remain valid afterwards.
// Each grouped array is one allocation, so one free releases it; the plan
// is released through FFTW. A NULL argument returns at once.
void fftlog_free_cov(struct fftlog_workspace_cov* work)
{
  if (NULL == work) {
    return;
  }
  fftw_destroy_plan(work->inverse);
  free(work->inverse_power);
  free(work->real);
  free(work->scratch);
  free(work->forward);
  free(work->kernel);
  free(work);
}


// ============================================================================
// [SECTION] TIDAL ALIGNMENT AND TIDAL TORQUING SPECTRA
// ============================================================================

// ---------------------------------------------------------------------------
// Complete the Gaussian spectra with tidal alignment and tidal torquing.
//
// The tidal alignment and tidal torquing model (TATT; Blazek et al.,
// arXiv:1708.09247) expands the intrinsic shape of a source in the tidal
// field s_ij, the matter density delta and their products. With the core's
// positive amplitudes (IA.c)
//
//   C1   = IA_A1_Z1  = A1(z) Omega_m c1rhocrit_ia/D(a),
//   C2   = IA_A2_Z1  = A2(z) Omega_m c1rhocrit_ia/D(a)^2,
//   b_TA = IA_BTA_Z1,
//
// the intrinsic shape field correlated here is
//
//   I = -[C1 s + C1 b_TA (delta s) - 5 C2 (s s)],
//
// where (delta s) is the density-weighted tidal field and (s s) the
// trace-free quadratic tidal field; their E and B projections on the sky
// enter the spectra. C1 is positive for a positive A1, so the overall
// minus sign enters every matter-intrinsic correlation once and cancels in
// II. C2 here omits the conventional factor 5 of Blazek et al., supplied
// explicitly below (25 where two quadratic fields meet).
//
// NLA already contributes GG, GI+IG and II through the signed source
// window W_kappa - C1 n_s H/H0 of fill_radial_cov. Here G is the lensing
// shear and I the intrinsic alignment, so GI is lensing-alignment and II
// alignment-alignment.
//
// This function adds only the higher-order pieces, using the core FAST-PT
// kernels and amplitude convention also used in cosmo2D.c. Their auto and
// cross powers create both E modes (the gradient part of the shape field)
// and B modes (its curl part).
//
// Parity forbids gB and EB, so only source-source pairs have nonzero BB.
// Shot/shape noise is not part of these spectra and must not receive an
// IA or spin factor.
//
// FAST-PT one-loop rows (FPTIA.tab at z=0, in (c/H0)^3):
//   0/1: (s s) auto power, E/B        2+3: delta with (delta s), E
//   4/5: (delta s) auto power, E/B    6+7: delta with (s s), E
//   8/9: (delta s) with (s s), E/B
// The E part of the linear tidal field is proportional to delta in
// Fourier space, so rows 2+3 and 6+7 also give the s x (delta s) and
// s x (s s) terms of II.
//
// Limber associates k = (ell+1/2)/f_K with a radial shell; f_K = chi in
// the flat geometry the radial builder requires. Compute the ten one-loop
// kernels once per (ell, shell), then reuse them for all pairs.
//
// By default the core fills its table by cubic-spline upsampling from a
// coarser convolution grid (pt_cfastpt.c, fpt_regrid); the hot lookup
// here is direct-index linear interpolation in ln k on that table, as in
// cosmo2D.c.
//
// The z=0 kernels evolve with D^4, because each loop contains two linear
// powers. The growth growfac(a), with D(1)=1, is the one used for the
// amplitudes and by the data-vector TATT path. Outside the table's k
// support the one-loop terms are zero, as in the core; the NLA matter
// power remains.
//
// Parameters:
//   radial - snapshot from radial_inputs_cov: lens windows, source density
//            window[0], lensing window[1], f_K and dchi weights
//   nell   - number of multipoles, at least 1
//   ell    - multipoles >= 1, the grid limber_spectra_cov already checked
//   ee     - [npair][nell] E spectra from limber_spectra_cov on the same
//            snapshot with include_ia = 1; the corrections are added in
//            place
//   bb     - [npair][nell] B spectra, overwritten; zero for every pair
//            with a lens field
//
// The lens leg is density plus magnification with linear bias. RSD is not
// included, and both C++ entries reject TATT with RSD before calling this
// function. Call serially: FAST-PT is prepared before the OpenMP loops,
// and each (ell, pair) output belongs to one worker, with no cross-thread
// sum. No SSC/cNG response or halo approximation is changed by this
// function.
// ---------------------------------------------------------------------------
void tatt_spectra_cov(
    const struct radial_cov* radial, // common rule and NLA window snapshot
    const int nell,                 // multipole samples
    const double* ell,              // multipoles >= 1
    double* const* ee,              // NLA E input, TATT E output
    double* const* bb               // TATT B output
  )
{
  // Only TATT has terms beyond NLA; reject any other model, and an empty
  // multipole grid. The amplitude mode nuisance.IA must be NO_IA,
  // IA_REDSHIFT_BINNING or IA_REDSHIFT_EVOLUTION: IA_NLA_LF has no
  // tidal-torquing amplitude (IA.c).
  if ((nuisance.IA != NO_IA
       && nuisance.IA != IA_REDSHIFT_BINNING
       && nuisance.IA != IA_REDSHIFT_EVOLUTION)
      || nuisance.IA_MODEL != IA_MODEL_TATT
      || nell < 1) {
    log_fatal("tatt_spectra_cov requires TATT and at least one multipole");
    exit(1);
  }
  const int nlens = radial->nlens;
  const int nsource = radial->nsource;
  const int nfield = nlens+nsource;
  const int npair = nfield*(nfield+1)/2;
  const int nnode = radial->nnode;

  // TATT terms need at least one source catalog and one radial node;
  // the amplitude check below reads node 0.
  if (nnode < 1 || nsource < 1) {
    log_fatal("tatt_spectra_cov requires source and radial nodes");
    exit(1);
  }

  // Shared source amplitudes and growth, then one tile of ten
  // contiguous FAST-PT entries per radial node. The flat workspace
  // avoids padding each ten-entry row to sixteen doubles; its values
  // retain the original role order.
  double*** amplitude = (double***)malloc3d(3, nsource, nnode);
  double* growth4_node = (double*)malloc1d(nnode);
  const int capacity = nell < LIMBER_ELL_BLOCK
      ? nell : LIMBER_ELL_BLOCK;
  if ((size_t)nnode > SIZE_MAX/sizeof(double)/10/(size_t)capacity) {
    log_fatal("tatt_spectra_cov: tile allocation size overflow");
    exit(1);
  }
  double* loop = malloc((size_t)capacity*nnode*10*sizeof(double));
  if (!loop) {
    log_fatal("tatt_spectra_cov: tile allocation failed");
    exit(1);
  }

  // Store each unordered field pair once. Symmetric spectra need the
  // same physical integral for (A,B) and (B,A), including unmeasured pairs.
  // The i-major order matches the ee and bb rows of limber_spectra_cov.
  int** pairs = (int**) malloc2d_int(2, npair);
  int pair = 0;
  for (int first=0; first<nfield; first++) {
    for (int second=first; second<nfield; second++) {
      pairs[0][pair] = first;
      pairs[1][pair] = second;
      pair++;
    }
  }

  // --- 1. SHARE THE AMPLITUDES AND ONE-LOOP POWER AT EACH SHELL ---

  // Select the same C or Python FAST-PT table as the data vector before
  // worker threads read FPTIA.tab.
  FPT_IA_tables();

  // Evaluate the three amplitudes of every source once at the first
  // node, on the calling thread, and discard the values. IA_A1_Z1,
  // IA_A2_Z1 and IA_BTA_Z1 (IA.c) check the IA mode, the source bin, a
  // and D(a), and stop the process on a bad value; such a stop then
  // happens here, before any OpenMP worker starts.
  const double first_a = radial->geometry[0][0];
  const double first_growth = growfac(first_a);
  for (int source=0; source<nsource; source++) {
    IA_A1_Z1(first_a, first_growth, source);
    IA_A2_Z1(first_a, first_growth, source);
    IA_BTA_Z1(first_a, first_growth, source);
  }

  // The table samples ln k uniformly: sample i (0 <= i < N) sits at
  // lnk_min + i*(lnk_max-lnk_min)/N, so lnk_max lies one step beyond the
  // last sample. inv_step converts a distance in ln k into table steps.
  const double lnk_min = log(FPTIA.krange[RANGE_MIN]);
  const double lnk_max = log(FPTIA.krange[RANGE_MAX]);
  const double inv_step = FPTIA.N/(lnk_max-lnk_min);

  // Shared source amplitudes and growth are independent of multipole.
  // Form the exact same growth product once at each radial node.
  #pragma omp parallel for schedule(static)
  for (int node=0; node<nnode; node++) {
    const double a = radial->geometry[0][node];

    // growfac(a) is D(a) with D(1)=1. The table was computed from
    // p_lin(k, a=1); each one-loop term is quadratic in the linear power,
    // so it scales as D^4.
    const double growth = growfac(a);
    growth4_node[node] = growth*growth*growth*growth;

    // C1, C2 and b_TA of every source catalog at this shell (IA.c).
    for (int source=0; source<nsource; source++) {
      amplitude[0][source][node] = IA_A1_Z1(a, growth, source);
      amplitude[1][source][node] = IA_A2_Z1(a, growth, source);
      amplitude[2][source][node] = IA_BTA_Z1(a, growth, source);
    }

  }

  for (int ell_start = 0; ell_start < nell; ) {
    const int count_ell = nell-ell_start < capacity ? nell-ell_start : capacity;
    const double* tile = ell+ell_start;
    // Interpolate a multipole's ten powers in consecutive node
    // records. No power grid is reduced or interpolated in ell.
    #pragma omp parallel for schedule(static)
    for (int index = 0; index < count_ell; index++) {
      for (int node=0; node<nnode; node++) {
        const double growth4 = growth4_node[node];
        double* power = loop+((size_t)index*nnode+node)*10;
        const double lnk = log((tile[index]+0.5)/radial->geometry[2][node]);

        // Match the core's finite FAST-PT support: outside [lnk_min, lnk_max]
        // no one-loop term is extrapolated, and all ten entries stay zero.
        // The NLA matter power in ee is unaffected.
        for (int role=0; role<10; role++) {
          power[role] = 0.0;
        }
        if (lnk >= lnk_min
            && lnk <= lnk_max) {
          // position counts table steps from lnk_min; its integer part is
          // the left sample and its fraction the interpolation weight.
          const double position = (lnk-lnk_min)*inv_step;
          int left = (int) position;
          double fraction = position-left;

          // The core convention places its final support edge one cell
          // beyond the table's samples. For lnk in that last cell, from the
          // final sample up to lnk_max, left+1 would step past the table;
          // like cosmo2D.c's hold-last-node clamp, use left = N-2 with zero
          // fraction there, which reads the penultimate sample. Retain this
          // explicit convention for model agreement.
          if (left+1 >= FPTIA.N) {
            left = FPTIA.N-2;
            fraction = 0.0;
          }

          // Linear interpolation in ln k, times D^4. The core's LERP writes
          // the same straight line as values[left] + fraction*(values[left+1]
          // - values[left]), so the two agree up to rounding.
          for (int role = 0; role < 10; role++) {
            const double* values = FPTIA.tab[role];
            power[role] = growth4
                *((1.0-fraction)*values[left]+fraction*values[left+1]);
          }
        }
      }
    }

    // --- 2. PROJECT gI, GI/IG AND II CORRECTIONS FOR EVERY FIELD PAIR ---

    // PHYSICAL DERIVATION & LOGIC FLOW
    //   1. Observed fields: a lens is b1 delta plus magnification; a source
    //      E mode is the lensing shear G plus the alignment I of the header;
    //      a source B mode is I alone, since lensing makes no B mode here.
    //   2. At one shell a Limber spectrum adds W_X W_Y P_XY dchi/f_K^2. Lens
    //      and lensing windows respond to delta; the alignment of a source
    //      enters through its density window n_s and its amplitudes. In the
    //      formulas below n_s is shorthand for the radial window
    //      n_s(z) H/H0 of the function header. With
    //      gi = C1 b_TA (rows 2+3) - 5 C2 (rows 6+7), the delta-I power
    //      beyond NLA is -gi.
    //   3. Corrections beyond NLA at one shell, before dchi/f_K^2:
    //        lens-source    dE = -spin W_g n_s2 gi_2
    //        source-source  dE = spin^2 (-n_s1 W_kappa2 gi_1
    //                                    -n_s2 W_kappa1 gi_2 + n_s1 n_s2 ii_E)
    //                       dB = spin^2 n_s1 n_s2 ii_B
    //      with W_g = b1 n_l H/H0 + [ell(ell+1)/(ell+1/2)^2] b_mag W_mag and
    //      spin = sqrt((ell-1) ell (ell+1) (ell+2))/(ell+1/2)^2, one factor
    //      per source leg.
    //   4. Sum over shells, add E to the NLA input and store B. Lens-lens
    //      pairs receive nothing.
    //
    // Retain all crosses, even if a data-vector pair map excludes them.
    // collapse(2) lets OpenMP divide the combined (ell, pair) iterations
    // among workers; each iteration owns one complete output pair at one
    // ell. SIMD lanes keep E and B integrals separate while sharing their
    // shell weight; neither parity channel can leak into the other.
    #pragma omp parallel for collapse(2) schedule(static)
    for (int index = 0; index < count_ell; index++) {
      for (int pair = 0; pair < npair; pair++) {
        // first <= second are the two fields of this output row; indices
        // below nlens are lenses.
        const int first = pairs[0][pair];
        const int second = pairs[1][pair];

        // B starts from zero for every pair. A lens-lens pair has no source
        // leg, so its E row stays the NLA input and its B row stays zero.
        bb[pair][ell_start+index] = 0.0;
        if (second < nlens) {
          continue;
        }

        // Angular factors: shift2 = (ell+1/2)^2 and the spin-2 factor of one
        // source leg (ell >= 1 keeps the square root real).
        const double l = tile[index];
        const double shift2 = (l+0.5)*(l+0.5);
        const double spin = sqrt((l-1)*l*(l+1)*(l+2))/shift2;
        const int source2 = second-nlens;

        // scalar: for this pair, starting from E = B = 0,
        //   for (int node=0; node<nnode; node++) {
        //     ... delta_e and delta_b of the node, as computed below ...
        //     E = fma(measure, delta_e, E);
        //     B = fma(measure, delta_b, B);
        //   }
        //   ee[pair][ell_start+index] += E;
        //   bb[pair][ell_start+index] = B;
        // measure = dchi/f_K^2 = geometry[3][node]/geometry[2][node]^2. The
        // vector code keeps E in lane 0 and B in lane 1; it never adds them.

        // integral = [E, B] = [0, 0] (setzero sets both lanes to 0.0).
        v2d integral = simde_mm_setzero_pd();

        // Each shell contributes its local shape correlations, weighted by
        // the number of sources there and by lensing geometry (step 3 of the
        // derivation). The two SIMD sums integrate E and B over exactly the
        // same shells, in increasing node order.
        for (int node = 0; node < nnode; node++) {
          const double* power = loop+((size_t)index*nnode+node)*10;

          // The interpolated table keeps the FPTIA row order. The rows
          // already contain D^4. Add the two E terms for each cross power
          // before applying the source-bin amplitudes.
          const double ta_delta = power[FPTIA_TA_DE1] + power[FPTIA_TA_DE2];
          const double mix_delta = power[FPTIA_MIX_A] + power[FPTIA_MIX_B];

          // The second field is always a source here. c12, c22 and b2 are its
          // C1, C2 and b_TA (b2 is not a galaxy bias); n2 is its density
          // window n_s2 (the radial n_s(z) H/H0); gi2 = C1 b_TA
          // (rows 2+3) - 5 C2 (rows 6+7) is its
          // delta-I power beyond NLA, without the minus sign.
          const double c12 = amplitude[0][source2][node];
          const double c22 = amplitude[1][source2][node];
          const double b2 = amplitude[2][source2][node];
          const double n2 = radial->window[0][second][node];
          const double gi2 = c12*b2*ta_delta-5.0*c22*mix_delta;

          // Shell weight dchi/f_K^2: geometry[2] holds f_K and geometry[3]
          // the positive dchi weight.
          const double distance = radial->geometry[2][node];
          const double measure = radial->geometry[3][node]/(distance*distance);
          double delta_e;
          double delta_b = 0.0;

          if (first < nlens) {
            // gI correlates the lens density/magnification with the source
            // alignment. galaxy is W_g of step 3, with the magnification
            // factor ell(ell+1)/(ell+1/2)^2. The minus sign follows the
            // positive-C1 convention; one source leg gives one spin factor.
            const double galaxy = radial->window[0][first][node]
                +l*(l+1)/shift2*radial->window[1][first][node];
            delta_e = -spin*galaxy*n2*gi2;
          } else {
            // Source-source: c11, c21 and b1 are C1, C2 and b_TA of the first
            // source (b1 is not a galaxy bias); n1 is its density window,
            // lens1 and lens2 are the two lensing windows W_kappa, and gi1 is
            // the first source's delta-I power beyond NLA.
            const int source1 = first-nlens;
            const double c11 = amplitude[0][source1][node];
            const double c21 = amplitude[1][source1][node];
            const double b1 = amplitude[2][source1][node];
            const double n1 = radial->window[0][first][node];
            const double lens1 = radial->window[1][first][node];
            const double lens2 = radial->window[1][second][node];
            const double gi1 = c11*b1*ta_delta-5.0*c21*mix_delta;

            // II combines density-weighted alignment, linear/quadratic
            // cross terms and quadratic auto power. The E expression
            // excludes C11*C12*P, already present in the NLA input. The two
            // -[...] brackets of I multiply to a plus sign; -5 and 25 carry
            // the quadratic-field normalization.
            const double ii_e = c11*c12
                *(b1*b2*power[FPTIA_TA_0E0E]+(b1+b2)*ta_delta)
                -5.0*(c11*c22+c12*c21)*mix_delta
                -5.0*(c11*b1*c22+c12*b2*c21)*power[FPTIA_MIX_DEE]
                +25.0*c21*c22*power[FPTIA_TT_E];
            // B has no linear term: the linear tidal field has no B mode.
            const double ii_b = c11*c12*b1*b2*power[FPTIA_TA_0B0B]
                -5.0*(c11*b1*c22+c12*b2*c21)*power[FPTIA_MIX_DBB]
                +25.0*c21*c22*power[FPTIA_TT_B];

            // GI and IG each pair one source's lensing with the other's
            // alignment, with the minus sign of the positive-C1 convention;
            // two source legs give spin^2.
            delta_e = spin*spin
                *(-n1*lens2*gi1-n2*lens1*gi2+n1*n2*ii_e);
            delta_b = spin*spin*n1*n2*ii_b;
          }

          // values = [delta_e, delta_b]: set_pd takes lane 1 first and lane 0
          // last. These are different parity channels, not bins.
          const v2d values = simde_mm_set_pd(delta_b, delta_e);

          // weight = [measure, measure]: set1 copies dchi/f_K^2 to both lanes.
          const v2d weight = simde_mm_set1_pd(measure);

          // scalar: E = fma(measure, delta_e, E); B = fma(measure, delta_b, B).
          // fmadd computes weight*values + integral in each lane, appending
          // one weighted shell to each channel independently, with one
          // rounding per lane where the processor has a fused instruction.
          integral = simde_mm_fmadd_pd(weight, values, integral);
        }

        double values[2];

        // values[0..1] = [E, B]: storeu writes lane 0 to values[0] and lane 1
        // to values[1]. This ordinary two-double array needs no special
        // vector alignment; it is a different variable from the vector
        // values inside the node loop, whose scope ended with that loop.
        simde_mm_storeu_pd(values, integral);

        // scalar: ee[pair][ell_start+index] += E; bb[pair][ell_start+index] = B.
        ee[pair][ell_start+index] += values[0];
        bb[pair][ell_start+index] = values[1];
      }
    }

    ell_start+=count_ell;
  }

  // Release the scratch: one free per grouped array.
  free(pairs);
  free(loop);
  free(growth4_node);
  free(amplitude);
}
