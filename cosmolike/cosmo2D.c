#define _GNU_SOURCE
#include <assert.h>
#include <complex.h>
#include <fftw3.h>
#include <gsl/gsl_sum.h>
#include <gsl/gsl_integration.h>
#include <gsl/gsl_linalg.h>
#include <gsl/gsl_spline.h>
#include <gsl/gsl_math.h>
#include <gsl/gsl_sf.h>
#include <limits.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "bias.h"
#include "basics.h"
#include "cfastpt/cfastpt.h"
#include "cosmo3D.h"
#include "cosmo2D.h"
#include "halo.h"
#include "IA.h"
#include "pt_cfastpt.h"
#include "radial_weights.h"
#include "redshift_spline.h"
#include "structs.h"
#include "log.c/src/log.h"

#include "simde/x86/avx2.h"
#include "simde/x86/fma.h"

// ---------------------------------------------------------------------------
// cosmo2D.c: the projected two-point statistics of every probe - the
// angular power spectra C_l and their real-space transforms.
//
// How an observed angular spectrum emerges from this file, before any
// switch is read:
//
//   1. Radial weights. A probe sees the three-dimensional fields
//      through a kernel W(chi) along the line of sight, chi the
//      comoving distance. The normalized redshift distribution n(z)
//      becomes W_gal = n(z) dz/dchi for galaxy density, and lensing
//      gives the broad efficiency kernels W_kappa and W_mag
//      (radial_weights.c - whose headers also say which factors, such
//      as galaxy bias or the magnification amplitude, are applied by
//      the callers rather than inside the kernel).
//
//   2. Limber projection. At high multipole l, the spectrum of two
//      probes collapses to a single line-of-sight integral of their
//      two kernels against the 3D power spectrum evaluated at
//      k = (l + 1/2)/chi: the C_*_tomo_limber* families (ss, gs, gg,
//      gk, ks, kk), with *_nointerp the direct quadratures and the
//      plain names their interpolation tables.
//
//   3. Non-Limber correction. For the narrow galaxy kernels the
//      Limber collapse fails at low l, so the gg and gs spectra keep
//      the full double-Bessel radial projection there, evaluated with
//      FFTLog - C_cl_tomo and C_cl_tomo_lowrank for gg, C_gs_tomo for
//      gs - each spliced to the Limber value above its switch
//      multipole.
//
//   4. Entry points. The Fourier data vectors call C_gg_tomo_ells,
//      C_gs_tomo_ells and the *_nointerp_ells batches at their band
//      centers; the real-space observables (w_gg_tomo, w_gammat_tomo,
//      xi_pm_tomo, w_gk_tomo, w_ks_tomo) run Legendre sums over
//      tabulated C_l.
//
// The switches below select the model inside this fixed route; each
// one's comment says what it changes and where.
// ---------------------------------------------------------------------------

// Physics gates for the Limber integrands (0 or 1). include_HOD_GX is
// runtime-switchable (set_include_HOD_GX); the RSD gates are
// compile-time.
//
//   include_HOD_GX    = halo-model (HOD) galaxy power in the galaxy
//                       probes: gg reads p_gg/p_gm and gs reads p_gm
//                       from halo.c (Limber-only; no RSD, no one-loop
//                       bias; gs is NLA-only); the gk batched path
//                       aborts. 0 by default.
//   include_halo_IA   = halo-model intrinsic alignments (Fortuna et al.
//                       2021; halo.c ia_* readers) in the Limber ss and
//                       gs engines: NLA 2-halo for red centrals times
//                       f_rc(a) and the k window, plus the satellite
//                       1-halo terms. NLA only, perturbative-bias
//                       galaxies only; ks, non-Limber gs and the
//                       scale-cut responses abort. Runtime
//                       (set_include_halo_IA); 0 by default.
//   include_RSD_GS/GK = add the W_RSD (redshift-space distortion)
//                       kernel to that probe's Limber integrand; GS
//                       also gates the RSD row of the non-Limber
//                       C_gs_tomo
//   include_RSD_GG    = same gate for gg, in the Limber C_gg and in
//                       the RSD row of the non-Limber C_cl_tomo (the
//                       FKEM pair cancels at high l only when both
//                       carry the term); 1 by default
//   include_RSD_GY    = never read (no gy probe in this file)
static int include_HOD_GX = 0; // 0 or 1
static int include_halo_IA = 0; // 0 or 1
static int include_RSD_GS = 0; // 0 or 1
static int include_RSD_GG = 1; // 0 or 1
static int include_RSD_GK = 0; // 0 or 1
static int include_RSD_GY = 0; // 0 or 1

// Low-rank non-Limber galaxy clustering (default off: the FKEM path,
// bit for bit). FKEM hands everything nonlinear to
// a Limber term, whose error shrinks with the width of the radial
// kernel - so for a very thin lens bin the split stays wrong far past
// the switch multipole, exactly where non-Limber accuracy was the goal.
// The low-rank path (C_cl_tomo_lowrank) instead SVD-factorizes
// sqrt(P_g(k, z)) per lens bin and projects each rank with its own
// FFTLog row, so the density-density term needs no Limber hand-off at
// any multipole below the path's cap lowrank_DD_GG_lmax (above it the
// spectrum is Limber throughout); RSD and magnification keep FKEM
// (velocities do not
// grow like densities nonlinearly, and the broad magnification kernel
// is Limber-safe).
//
//   use_lowrank_DD_GG   = the runtime switch, 0 or 1; the w_gg_tomo
//                         non-Limber path and the Fourier-space
//                         C_gg_tomo_ells both dispatch on it
//   lowrank_DD_GG_nrank = SVD ranks kept per lens bin (1..16; the rank
//                         sweep of the validation battery)
//   lowrank_DD_GG_lmax  = the multipole where the low-rank path splices
//                         to the Limber table: its own cap, not
//                         limits.LMAX_NOLIMBER - that shared limit also
//                         sizes the gs non-Limber arrays, and the point
//                         of the low-rank path is to raise the gg cap
//                         without touching gs
static int use_lowrank_DD_GG = 0;    // 0 or 1
// nrank default 5: on the lsst_y1 frozen 3x2pt fiducial the gg-block
// delta^T C^-1 delta against nrank = 16 falls 1.2e-2 -> 1.6e-5 ->
// 4.8e-10 -> 4.1e-14 at nrank 1 -> 2 -> 4 -> 8, so five ranks leave
// the truncation below 1e-10 - far under the 0.002 early-exit
// tolerance - while costing three fewer FFTLog rows per bin than 8
static int lowrank_DD_GG_nrank = 5;  // 1..16
static int lowrank_DD_GG_lmax = 150; // 32..Ntable.LMAX

// Nonlinear Kaiser (default off: the linear Kaiser terms, bit for bit).
// The RSD rows of the non-Limber gg engines take the one-loop velocity
// spectra of standard perturbation theory, P_delta_Theta and
// P_Theta_Theta at unequal times, instead of their linear limits.
// Theta = -div v/(a H), so its linear part is f delta_L. Galaxies keep
// linear bias in these rows and the redshift-space map stays linear.
// The loop pieces ride extra FFTLog rows (D^2 and D^3 kernels) against
// the templates of get_FPT_kaiser (pt_cfastpt.c), and the Limber linear
// term subtracts their Limber limit, so they cancel at high l.
static int use_nonlinear_kaiser_GG = 0; // 0 or 1

// ---------------------------------------------------------------------------
// The k window of the gg engines: off unless the scale-cut driver of
// cosmo2D_scuts.c turns it on (set_gg_kwindow), so every data-vector
// evaluation runs without it. The window diagnoses which band powers
// a cut keeps; the analysis then fixes the selected data and
// covariance rows downstream and evaluates the full, unwindowed
// theory on them. It is never applied to the observed catalogue.
//
// The UV-fraction scale cut (arXiv:2603.13031) splits each C_l into
// the part sourced by modes below a cut, k <= k_max/D(z), and the
// rest: the IR and UV parts. D is the linear growth factor with
// D(0) = 1, so the cut grows with redshift - the adopted growth-scaled
// prescription for where the bias model degrades, not a derived law of
// the nonlinear scale. The split multiplies the 3D power spectrum by a step
// function, so every gg engine applies the step where its integrand
// meets P(k).
//
// Where the step goes, and which threshold it uses:
//
//   Limber sums      - at each line-of-sight node, that node's own
//                      k_max/D(a)
//   non-Limber sums  - in the final sum over the FFTLog wavenumbers,
//                      one threshold per lens bin (per pair for the
//                      crosses): k_max/D at the bin's mean redshift
//
// Why one threshold per bin there: by the final sum the radial integral
// has already run, so the integrand no longer knows the redshift of its
// modes. Across a thin bin D barely changes; across a wide bin the
// Limber sums, which dominate there, keep the exact per-node step.
//
// Inside a non-Limber core, the Limber terms that cancel the FFTLog sum
// at high l must see the same per-bin threshold as that sum (per_bin =
// 1), or the cancellation fails. The Limber value at the band centers,
// computed outside the cores, keeps the per-node threshold (per_bin =
// 0).
//
// The same window serves the cosmic-shear and galaxy-galaxy lensing
// engines (the gg_ prefix of its names is historical): the Limber works
// C_ss_tomo_limber_work and C_gs_tomo_limber_work step every 3D spectrum
// of their integrands per node, and the FKEM core C_gs_tomo_core steps
// its final FFTLog sum at the lens bin's threshold Kbin, bracketing its
// own Limber terms with per_bin = 1. Shear has no non-Limber engine, so
// its threshold is always the node's own. The step acts at the evaluated
// wavenumber; the internal loop momenta of a one-loop kernel (bias or
// TATT) are not re-cut.
//
// Fields:
//   active  - 0 = no window, 1 = window on
//   keep_ir - 1 = keep k <= K (the IR part), 0 = keep k > K (UV)
//   kmax    - the cut at z = 0, in h/Mpc
//   per_bin - Limber nodes: 0 = node threshold, 1 = bin (pair) one
//   Kbin    - threshold of each lens bin, in h/Mpc
//   Kpair   - threshold of each gg cross pair (npairs entries)
//   nonce   - changes at every set and unset; keys the cross-pair stash
// ---------------------------------------------------------------------------
static struct {
  int active;
  int keep_ir;
  double kmax;
  int per_bin;
  double Kbin[MAX_SIZE_ARRAYS];
  double* Kpair;
  int npairs;
  uint64_t nonce;
} gg_kwin = {0};

// 1.0 when a mode passes the window, 0.0 when the step removes it.
// The engines measure k in units of H0/c (k times c/H0); the thresholds
// are in h/Mpc, and cosmology.coverH0 = c/H0 in Mpc/h converts them.
static inline double gg_kwin_pass(
    const double k,   // wavenumber times c/H0
    const double K    // threshold in h/Mpc
  )
{
  const int below = (k <= K*cosmology.coverH0);
  return (below == gg_kwin.keep_ir) ? 1.0 : 0.0;
}

// ---------------------------------------------------------------------------
// Runtime switch of include_HOD_GX (generic_interface.cpp
// init_include_HOD_GX; the likelihoods read the yaml key of the same
// name). The C_l^gg and C_l^gs interpolation tables key their caches on
// the flag, so flipping it rebuilds them on the next read. The real-space
// projections key on nuisance.random_galaxy_bias instead, which
// init_include_HOD_GX redraws on a flip.
// ---------------------------------------------------------------------------
void set_include_HOD_GX(const int flag)
{
  if (flag != 0 && flag != 1) {
    log_fatal("invalid include_HOD_GX = %d (0 or 1)", flag);
    exit(1);
  }
  // the reverse order of the include_HOD_GX = 0 checks in
  // set_lowrank_DD_GG and set_nonlinear_kaiser_GG: an incompatibility
  // must be refused whichever flag arrives second. Without this check,
  // switching HOD galaxies on under a running engine passed, and the
  // nlk gate of the non-Limber cores then dropped the nonlinear Kaiser
  // rows from the next data vector without a message.
  if (1 == flag && 1 == use_lowrank_DD_GG) {
    log_fatal("include_HOD_GX = 1 requires use_lowrank_DD_GG = 0");
    exit(1);
  }
  if (1 == flag && 1 == use_nonlinear_kaiser_GG) {
    log_fatal("include_HOD_GX = 1 requires use_nonlinear_kaiser_GG = 0");
    exit(1);
  }
  include_HOD_GX = flag;
}

int get_include_HOD_GX(void)
{
  return include_HOD_GX;
}

// ---------------------------------------------------------------------------
// Runtime switch of include_halo_IA (generic_interface.cpp
// init_include_halo_IA; yaml key of the same name). The C_ss and C_gs
// interpolation tables key their caches on the flag and on
// nuisance.random_ia_halo.
// ---------------------------------------------------------------------------
void set_include_halo_IA(const int flag)
{
  if (flag != 0 && flag != 1) {
    log_fatal("invalid include_halo_IA = %d (0 or 1)", flag);
    exit(1);
  }
  include_halo_IA = flag;
}

int get_include_halo_IA(void)
{
  return include_halo_IA;
}

// ---------------------------------------------------------------------------
// Runtime switch and knobs of the low-rank non-Limber
// galaxy clustering (generic_interface.cpp init_lowrank_nonlimber_gg;
// the likelihoods read the yaml keys nonlimber_lowrank_gg,
// nonlimber_lowrank_rank and nonlimber_lowrank_lmax). w_gg_tomo keys its
// cache on all three values, so one process can flip the flag and get
// back the FKEM data vector bitwise (the projects' round-trip test).
//
// Validation:
//   flag  - 0 or 1; 1 refuses include_HOD_GX = 1 (the HOD galaxies have
//           no perturbative sqrt(P_g) to factorize, and no non-Limber
//           path at all);
//   nrank - 1..16, the range the rank-convergence sweep of the
//           validation battery exercises; the truncation error falls
//           below the non-Limber early-exit tolerance well inside it;
//   lmax  - 32..Ntable.LMAX: at least two FFTLog blocks of 16, and the
//           Limber splice at lmax needs the interpolation table that
//           covers limits.LMIN_tab (= 20) to Ntable.LMAX.
// ---------------------------------------------------------------------------
void set_lowrank_DD_GG(const int flag, const int nrank, const int lmax)
{
  if (flag != 0 && flag != 1) {
    log_fatal("invalid use_lowrank_DD_GG = %d (0 or 1)", flag);
    exit(1);
  }
  if (nrank < 1 || nrank > 16) {
    log_fatal("invalid lowrank_DD_GG_nrank = %d (1..16)", nrank);
    exit(1);
  }
  if (lmax < 32 || lmax > Ntable.LMAX) {
    log_fatal("invalid lowrank_DD_GG_lmax = %d (32..Ntable.LMAX = %d)",
              lmax, Ntable.LMAX);
    exit(1);
  }
  if (1 == flag && 1 == include_HOD_GX) {
    log_fatal("use_lowrank_DD_GG = 1 requires include_HOD_GX = 0");
    exit(1);
  }
  use_lowrank_DD_GG = flag;
  lowrank_DD_GG_nrank = nrank;
  lowrank_DD_GG_lmax = lmax;
}

int get_use_lowrank_DD_GG(void)
{
  return use_lowrank_DD_GG;
}

int get_lowrank_DD_GG_nrank(void)
{
  return lowrank_DD_GG_nrank;
}

int get_lowrank_DD_GG_lmax(void)
{
  return lowrank_DD_GG_lmax;
}

// ---------------------------------------------------------------------------
// Runtime switch of the nonlinear Kaiser terms (generic_interface.cpp
// init_nonlinear_kaiser_gg; yaml key nonlinear_kaiser). w_gg_tomo keys
// its cache on the flag, so one process can flip it and get each vector
// back bitwise. flag = 1 refuses include_HOD_GX = 1 (no RSD rows there).
// ---------------------------------------------------------------------------
void set_nonlinear_kaiser_GG(const int flag)
{
  if (flag != 0 && flag != 1) {
    log_fatal("invalid use_nonlinear_kaiser_GG = %d (0 or 1)", flag);
    exit(1);
  }
  if (1 == flag && 1 == include_HOD_GX) {
    log_fatal("use_nonlinear_kaiser_GG = 1 requires include_HOD_GX = 0");
    exit(1);
  }
  use_nonlinear_kaiser_GG = flag;
}

int get_use_nonlinear_kaiser_GG(void)
{
  return use_nonlinear_kaiser_GG;
}

// ---------------------------------------------------------------------------
// The early-exit tolerances the real-space non-Limber C_l use: the settings
// of init_nonlimber_tolerance (Ntable.NL_tol_gg for w_gg_tomo,
// Ntable.NL_tol_gs for w_gammat_tomo), divided by 1 + 2 (AB - 1) when the
// global accuracy boost AB = Ntable.accuracy_boost of init_accuracy_boost
// exceeds 1: AB = 2 gives a third, AB = 3 a fifth. A higher boost then
// also shrinks the switching step the early exit leaves in the model. At
// AB <= 1 the setting is used unchanged, and a setting of 0 (no early
// exit) stays 0 at every boost. Both callers key their caches on the
// value returned here; init_accuracy_boost also bumps Ntable.random.
// ---------------------------------------------------------------------------
static double nonlimber_tolerance_boosted(const double tolerance)
{
  if (Ntable.accuracy_boost > 1.0) {
    return tolerance/(1.0 + 2.0*(Ntable.accuracy_boost - 1.0));
  }
  return tolerance;
}

double nonlimber_tolerance_gg(void)
{
  return nonlimber_tolerance_boosted(Ntable.NL_tol_gg);
}

double nonlimber_tolerance_gs(void)
{
  return nonlimber_tolerance_boosted(Ntable.NL_tol_gs);
}

// The Limber limit of the nonlinear Kaiser loop parts at one node: equal
// times, so every growth ordering of get_FPT_kaiser's spectra is D^4,
//
//   tdt = D^4 (P22_dt + A_t + A_d)   (density x velocity, per f)
//   ttt = D^4 (P22_tt + 2 A_t)       (velocity x velocity, per f^2),
//
// at k in H0/c units; zero outside the FPTkaiser table. The Limber
// linear terms subtract them (with the W_RSD kernel, which carries f),
// so the FFTLog loop rows cancel at high l exactly as the linear
// Kaiser rows do. With N[.] the exact FFTLog projection and L[.] the
// engine's Limber sum, the flag therefore turns
//
//   C = N[lin] + L[halofit] - L[lin]          (flag 0)
// into
//   C = N[lin + loop] + L[halofit] - L[lin + loop],
//
// and the FKEM hand-off of the RSD rows - L[halofit] minus the linear
// Limber term - stays in place, neither dropped nor counted twice.
// get_FPT_kaiser must have run (serially) for this cosmology.
static inline void nl_kaiser_limber(
    const double k,      // Limber wavenumber, H0/c units
    const double D,      // growth factor at the node
    double* const tdt,   // out: density x velocity loop
    double* const ttt    // out: velocity x velocity loop
  )
{
  const double lnkmin = log(FPTkaiser.krange[RANGE_MIN]);
  const double lnkmax = log(FPTkaiser.krange[RANGE_MAX]);
  const double dlnk   = (lnkmax - lnkmin)/FPTkaiser.N;
  const double lnk    = log(k);
  if (lnk < lnkmin || lnk > lnkmax) {
    *tdt = 0.0;
    *ttt = 0.0;
    return;
  }
  const int N = FPTkaiser.N;
  double t[4]; // P22_dt, P22_tt, A_d, A_t
  for (int m=0; m<4; m++) {
    t[m] = interpol1d(FPTkaiser.tab[m], N, lnkmin, lnkmax, dlnk, lnk);
  }
  const double D4 = D*D*D*D;
  *tdt = D4*(t[0] + t[3] + t[2]);
  *ttt = D4*(t[1] + 2.0*t[3]);
}

// refuse a path that has no halo-model IA implementation
static void halo_IA_unsupported(const char* where)
{
  if (1 == include_halo_IA) {
    log_fatal("include_halo_IA = 1 is not implemented in %s", where);
    exit(1);
  }
}

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// BASIC DEFINITIONS & DECLARATIONS
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------

// ----------------------------------------------------------------------------
// ARCHITECTURE MAP: how a data-vector entry is computed.
//
// The probes are xy = ss (shear-shear), gs (galaxy-shear), gg (clustering),
// gk (galaxy x CMB lensing), ks (CMB lensing x shear), kk (CMB lensing auto).
//
// Real space (the public entry points the data vector calls):
//
//   xi_pm_tomo / w_gammat_tomo / w_gg_tomo / w_gk_tomo / w_ks_tomo
//     -> l = 1..LMIN_tab-1:      C_xy_tomo_limber_nointerp_batch
//                                (exact quadrature per integer multipole)
//     -> l = LMIN_tab..LMAX-1:   C_xy_tomo_limber builds the log-spaced
//                                C_l table (optionally: exact quadrature
//                                on a coarse grid -> cubic-spline
//                                upsampling onto the dense table)
//                                -> C_xy_tomo_limber_fill reads the
//                                table at every integer l (AVX2 batch)
//     -> Legendre sum over l = 1..LMAX-1 against the bin-averaged kernels
//
// Limber engines (one chain per probe):
//
//   C_xy_tomo_limber_nointerp_ells
//     -> create_cosmo_nodes      (chi, D, H/H0, dchi/da at the
//                                Gauss-Legendre nodes; ell
//                                independent, computed once per call:
//                                one node set for ss, one per bin for
//                                gs, gg, gk, ks; the lens bins of gs,
//                                gg, gk go through
//                                create_cosmo_nodes_lens, one rule on
//                                the n(z) support and one on the
//                                magnification foreground)
//     -> C_xy_tomo_limber_work   (precompute weights + kernels per node
//                                -> SIMD quadrature per (ell, pair))
//
// Non-Limber (gg and gs, l < LMAX_NOLIMBER, FKEM split):
//
//   C_cl_tomo / C_gs_tomo
//     -> radial kernels on the log-chi grid
//     -> cfftlog_ells_p1         (ell-independent forward FFT, once)
//     -> cfftlog_ells_p2         (ell-dependent inverse transform,
//                                blocks of 16 multipoles)
//     -> C_l = C^fftlog(P_lin) + C^Limber(P_NL) - C^Limber(P_lin)
//     -> early exit per bin/pair once the ratio to Limber converges;
//        the remaining multipoles take the Limber-path values
// ----------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// CMB beam transfer function (Gaussian approximation).
//
// Models the smoothing of the CMB convergence map by the instrument beam
// as a Gaussian in harmonic space:
//   B_l = exp(-l*(l+1)*sigma^2)
// where sigma = FWHM / sqrt(16*ln(2)) converts the beam full-width at
// half-maximum to the Gaussian width parameter.
//
// Where the sqrt(16 ln 2) comes from: a real-space Gaussian beam
// exp(-theta^2/(2 sigma_b^2)) falls to half its peak at theta = FWHM/2,
//   exp(-(FWHM/2)^2 / (2 sigma_b^2)) = 1/2  ->  sigma_b = FWHM/sqrt(8 ln 2),
// and its harmonic transform is B_l = exp(-l(l+1) sigma_b^2 / 2). The
// code folds that 1/2 into the width: sigma^2 = sigma_b^2/2, i.e.
// sigma = FWHM/sqrt(16 ln 2).
//
// Parameters:
//   l - multipole moment
//
// Returns:
//   B_l for l inside [cmb.lk_wxk[RANGE_MIN], cmb.lk_wxk[RANGE_MAX]], the
//   multipole range of the real-space CMB-lensing cross-correlation sums
//   (gk, ks); 0 outside it
// ---------------------------------------------------------------------------
double beam_cmb(
    const int l  // multipole moment
  )
{
  const double s = cmb.fwhm/sqrt(16.0*log(2.0));
  return ((l<cmb.lk_wxk[RANGE_MIN]) || (l>cmb.lk_wxk[RANGE_MAX])) ? 0.0 : exp(-l*(l+1.0)*s*s);
}

// ---------------------------------------------------------------------------
// HEALPix pixel window function.
//
// Returns the precomputed HEALPix pixel window function at multipole l,
// which accounts for the finite pixel size of the CMB convergence map.
// The window function is loaded at initialization into cmb.healpixwin[]
// with cmb.healpixwin_ncls entries (typically lmax+1).
//
// Parameters:
//   l - multipole moment
//
// Returns:
//   cmb.healpixwin[l] for l < cmb.healpixwin_ncls; 0 beyond the
//   precomputed range
// ---------------------------------------------------------------------------
double w_pixel(
    const int l  // multipole moment
  )
{
  if (0 == cmb.healpixwin_ncls) {
    log_fatal("cmb.healpixwin_ncls not initialized"); exit(1);
  }
  return (l < cmb.healpixwin_ncls) ? cmb.healpixwin[l] : 0.0;
}

// ---------------------------------------------------------------------------
// Check whether any lens bin has nonzero second-order galaxy bias (b2).
//
// Used to guard the allocation and computation of FPTbias one-loop kernels
// (d1d2, d1s2, d1p3) and the higher-derivative counterterm (bk*k^2*PK) in
// the GS, GG and GK probes.
//
// Returns:
//   1 if one-loop galaxy bias corrections should be computed (at least
//   one bin has nuisance.gb[1][i] != 0), 0 otherwise
// ---------------------------------------------------------------------------
static int has_b2_galaxies(void) {
  int res = 0;
  for (int i=0; i<redshift.clustering_nbin; i++) 
    if (nuisance.gb[1][i])
      res = 1;
  return res;
}

// ---------------------------------------------------------------------------
// Check whether any lens bin has a nonzero redshift-space counterterm
// alpha_2 (galpha2 in bias.c, which states the convention of Maus et
// al. 2024, arXiv:2404.07312: the term adds
// (b1 + f mu^2) f alpha_2 mu^2 k^2 P_lin to the redshift-space galaxy
// power).
//
// The projection reuses the two transfers the Kaiser term already
// builds for lens bin i. With W_i the radial kernel of the bin, D the
// growth factor, f the growth rate and j_l the spherical Bessel
// function,
//
//   Delta1_i(k) = INT dchi W_i D [b1 j_l(k chi) - f j_l''(k chi)],
//   R_i(k)      = - INT dchi W_i D f j_l''(k chi).
//
// Delta1 is the whole linear redshift-space kernel of the bin, and R
// its RSD part alone: each factor mu^2 of the flat-sky spectrum
// becomes a -j_l'' in the exact projection.
//
// The counterterm field of bin i then has the transfer
// (alpha_2,i/2) k^2 R_i, and its cross with the linear field of bin j
// adds
//
//   C_l^ij += (2/pi) INT dk k^2 [k^2 P_lin(k)]
//             * [(alpha_2,j/2) Delta1_i R_j + (alpha_2,i/2) R_i Delta1_j],
//
// so an auto spectrum gains alpha_2 k^2 Delta1 R under the integral.
// The term is linear in alpha_2. Magnification is not part of Delta1:
// the counterterm belongs to the galaxy field, not to the lensing of
// its foreground.
//
// No new transform is needed. In the FFTLog sums, Delta1 is the
// density row plus the RSD row (Fy slots 0 and 1) and R the RSD row.
// In the Limber sums the same roles go to the kernels W_gal b1 + W_RSD
// and W_RSD, the Limber treatment of the Kaiser term.
//
// The FKEM split treats the term like every other row. The FFTLog sum
// uses the separable linear spectrum; the Limber full model uses the
// linear spectrum P_lin(k, a) itself; the linear Limber term uses the
// separable one again, so the split still cancels at high l.
//
// The term multiplies the RSD row, so it exists only where that row
// does. With HOD galaxies (no RSD row), or the RSD gate off, a nonzero
// alpha_2 would vanish without a trace: that combination is fatal.
//
// Returns:
//   1 if at least one bin has alpha_2 != 0, 0 otherwise
// ---------------------------------------------------------------------------
static int has_alpha2_galaxies(void) {
  int res = 0;
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (0.0 != nuisance.gb[6][i]) {
      res = 1;
    }
  }
  if (1 == res && (0 == include_RSD_GG || 1 == include_HOD_GX)) {
    log_fatal("alpha_2 != 0 needs the RSD row of the galaxy kernel "
              "(include_RSD_GG = 1 and include_HOD_GX = 0)");
    exit(1);
  }
  return res;
}

// ---------------------------------------------------------------------------
// Check whether any lens bin has a nonzero orientation-dependent
// selection coefficient A_sel (gsel in bias.c, the convention of
// Hirata 2009, arXiv:0903.4929: the selected density gains
// A_sel (mu^2 - 1/3) delta_m).
//
// The projection reuses the two rows of the Kaiser term. A mu^2 factor
// becomes -j_l'' in the exact projection, so with W_i the radial
// kernel of bin i and D the growth factor the selection transfer is
//
//   Delta_sel,i(k) = - A_sel,i INT dchi W_i D [j_l''(k chi)
//                                              + j_l(k chi)/3].
//
// No new transform is needed: the RSD row takes f + A_sel in place of
// f, and the density row b1 - A_sel/3 in place of b1. The stored b1 is
// never changed, so the one-loop bias terms keep it. In the Limber
// sums the same roles go to W_RSD + A_sel W_RSD_unit and
// W_gal (b1 - A_sel/3), so the FKEM pair still cancels at high l. Both
// legs of every gg spectrum carry the term, autos and cross pairs.
//
// The low-rank engine keeps b1 - A_sel/3 in its density part (the
// linear-bias term of the factorized P_g and the DD references), the
// one-loop terms on b1.
//
// The term needs the RSD row: with HOD galaxies or the RSD gate off it
// would vanish without a trace, so that combination is fatal. The
// one-loop velocity rows (use_nonlinear_kaiser_GG) and the alpha_2
// counterterm read the same two rows; carrying A_sel into them is not
// part of this model, so a nonzero A_sel with either is fatal too.
//
// Returns:
//   1 if at least one bin has A_sel != 0, 0 otherwise
// ---------------------------------------------------------------------------
static int has_selection_galaxies(void) {
  int res = 0;
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (0.0 != nuisance.gb[7][i]) {
      res = 1;
    }
  }
  if (1 == res && (0 == include_RSD_GG || 1 == include_HOD_GX)) {
    log_fatal("A_sel != 0 needs the RSD row of the galaxy kernel "
              "(include_RSD_GG = 1 and include_HOD_GX = 0)");
    exit(1);
  }
  if (1 == res && 1 == use_nonlinear_kaiser_GG) {
    log_fatal("A_sel != 0 is not implemented with the nonlinear Kaiser "
              "rows: set nonlinear_kaiser = 0 or A_sel = 0");
    exit(1);
  }
  for (int i=0; i<redshift.clustering_nbin; i++) {
    if (1 == res && 0.0 != nuisance.gb[6][i]) {
      log_fatal("A_sel != 0 is not implemented with the alpha_2 "
                "counterterm (bin %d): set alpha_2 = 0 or A_sel = 0", i);
      exit(1);
    }
  }
  return res;
}

// ---------------------------------------------------------------------------
// SIMD type aliases for readability.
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
//   v2d  = 2 doubles (SSE2, one NEON register); not used in this file
//   v4i  = 4 int32s (SSE2): the per-lane table indices of the gathers in
//          limber_fill_interp (i32gather_pd: one instruction on x86 AVX2)
// ---------------------------------------------------------------------------
typedef simde__m256d v4d;   // 4 doubles, AVX2-width
typedef simde__m128d v2d;   // 2 doubles (SSE2)
typedef simde__m128i v4i;   // 4 int32s (SSE2) - used for SIMD gather indices

// ---------------------------------------------------------------------------
// Generic Limber table interpolation with SIMDe vector arithmetic.
//
// Interpolates ntab precomputed C_l tables simultaneously at multipoles
// l = lmin..lmax-1, sharing the index arithmetic (log-space position,
// clamping, fractional offset) across all tables.
//
// The tables are log-spaced grids: tab[q][i] = C_l at l_i = exp(a + i*dx),
// where a = lim[0], dx = lim[2], and n = nell grid points. Given ln(l),
// the interpolation finds the enclosing grid cell and does linear interp:
//   r = (ln_ell[l] - a) * inv_dx       (fractional grid position)
//   ic = clamp(floor(r), 0, n-2)       (grid index, clamped to valid range)
//   t = r - ic                          (fractional offset within cell)
//   out[q][l] = tab[q][ic] + t * (tab[q][ic+1] - tab[q][ic])
//
// SIMD path (AVX2):
//   Processes 4 ells per iteration using 256-bit vector arithmetic.
//   The table access uses i32gather_pd (AVX2 gather instruction) because
//   the grid indices ic are data-dependent - different ells map to
//   different table positions, so contiguous vector loads are not
//   possible. GCC cannot auto-vectorize this pattern, which is why the
//   loop uses explicit intrinsics. A scalar tail handles the remaining
//   (lmax - lmin) % 4 multipoles.
//
// The inner loop over q (number of tables) is unrolled by the compiler
// when ntab is a compile-time constant at the call site:
//   ntab = 1: GGL (C_gs), GG (C_gg), GK (C_gk), KS (C_ks)
//   ntab = 2: SS (C_ss, EE + BB simultaneously)
//
// Parameters:
//   ntab   - number of tables to interpolate simultaneously
//   tab    - input tables tab[ntab][n], precomputed C_l on log-spaced grid
//   out    - output arrays out[ntab][>=lmax], written at indices lmin..lmax-1
//   lmin   - first multipole to fill (inclusive)
//   lmax   - last multipole to fill (exclusive)
//   ln_ell - precomputed log(l) array, indexed by l (ln_ell[l] = log(l))
//   a      - log(l_min) of the interpolation grid (= lim[0])
//   inv_dx - reciprocal of grid spacing (= 1/lim[2])
//   n      - number of grid points in the interpolation table (= nell)
//
// Returns:
//   nothing; the interpolated values are written into
//   out[q][lmin..lmax-1] for every table q
// ---------------------------------------------------------------------------
void limber_fill_interp(
    const int ntab,                    // number of tables (1 or 2)
    const double** restrict tab,       // input tables [ntab][n]
    double** restrict out,             // output arrays [ntab][>=lmax]
    const int lmin,                    // first multipole (inclusive)
    const int lmax,                    // last multipole (exclusive)
    const double* restrict ln_ell,     // log(l) array, indexed by l
    const double a,                    // log(l_min) of the grid
    const double inv_dx,               // 1 / grid spacing in log(l)
    const int n                        // number of grid points
  )
{
  // Vector constants: one copy of each scalar, broadcast to all 4 lanes
  // of a 256-bit register (a v4d holds 4 doubles side by side)
  const v4d va       = simde_mm256_set1_pd(a);       // ln(l_min) of the grid
  const v4d vinv_dx  = simde_mm256_set1_pd(inv_dx);  // 1 / grid spacing
  const v4d vzero    = simde_mm256_setzero_pd();     // lower index clamp: 0
  const v4d vmax_idx = simde_mm256_set1_pd((double)(n - 2)); // upper clamp
  const v4i vone     = simde_mm_set1_epi32(1);       // to form ic + 1
  // Why the clamp is n - 2 and not n - 1: linear interpolation reads the
  // pair (tab[ic], tab[ic + 1]), so a grid with n points has only n - 1
  // segments (slopes) between them, and the last valid left index is
  // ic = n - 2. Clamping to it makes a multipole beyond the grid follow
  // the last segment (edge extrapolation) instead of reading past the
  // end of the table.

  // scalar: for every multipole l = lmin..lmax-1 and every table q,
  //   r  = (ln_ell[l] - a)*inv_dx;
  //   ic = min(max(floor(r), 0), n - 2);
  //   t  = r - ic;
  //   out[q][l] = tab[q][ic] + t*(tab[q][ic + 1] - tab[q][ic]);
  // The vector loop runs these statements on four multipoles per pass
  // (lane j of every v4d below holds multipole l + j); the scalar loop
  // after it runs them on the last (lmax - lmin) % 4 multipoles.
  int l = lmin;
  for (; l <= lmax - 4; l += 4) { // 4 multipoles per iteration (AVX2 width)
    // load ln(l), ln(l+1), ln(l+2), ln(l+3) with one contiguous load
    v4d vlnell = simde_mm256_loadu_pd(ln_ell + l);
    // fractional grid position r = (ln_ell[l + j] - a)*inv_dx on lane j:
    // sub forms ln(l + j) - a, mul scales it by 1/dx (the scalar order)
    v4d vr = simde_mm256_mul_pd(simde_mm256_sub_pd(vlnell, va), vinv_dx);
    // i = floor(r): the grid cell each of the 4 multipoles falls into
    v4d vi = simde_mm256_floor_pd(vr);
    // clamp i to [0, n - 2] (see above); the clamp stays in double
    // precision because the min/max instructions act on doubles here
    v4d vicdb = simde_mm256_min_pd(simde_mm256_max_pd(vi, vzero), vmax_idx);
    // t = r - ic: fractional position inside the cell, in [0, 1) on the
    // interior; for a clamped index t leaves that range and the formula
    // below extrapolates the edge segment
    v4d vt = simde_mm256_sub_pd(vr, vicdb);
    // the 4 left indices as 32-bit integers (truncation is exact
    // because vicdb already holds whole numbers), and the 4 right
    // indices ic + 1
    v4i vic = simde_mm256_cvttpd_epi32(vicdb);
    v4i vicp1 = simde_mm_add_epi32(vic, vone);
    for (int q = 0; q < ntab; q++) {
      // fetch tab[q][ic] and tab[q][ic + 1] for the 4 lanes: the indices
      // differ per lane, so these are gather loads (the 8 is the index
      // scale, sizeof(double)), not contiguous vector loads
      v4d v0 = simde_mm256_i32gather_pd(tab[q], vic, 8);
      v4d v1 = simde_mm256_i32gather_pd(tab[q], vicp1, 8);
      // linear interpolation out[q][l + j] = v0 + t*(v1 - v0) on lane j:
      // sub forms v1 - v0, fmadd forms t*(v1 - v0) + v0, storeu writes
      // out[q][l..l+3]. This 256-bit fmadd is one fused rounding only on
      // x86 built with FMA; elsewhere (arm64, x86 without FMA) SIMDe
      // composes it from a multiply and an add intrinsic, two roundings
      // the compiler does not contract. On arm64 the compiler does fuse
      // the scalar tail's expression into one fma, so there the tail and
      // the lanes can differ in the last bit.
      simde_mm256_storeu_pd(out[q] + l,
        simde_mm256_fmadd_pd(vt, simde_mm256_sub_pd(v1, v0), v0));
    }
  }
  for (; l < lmax; l++) { // scalar tail: the last (lmax - lmin) % 4
                          // multipoles (the vector loop starts at lmin)
    const double r = (ln_ell[l] - a) * inv_dx;
    const int i = (int) floor(r);
    const int ic = i < 0 ? 0 : (i >= n - 1 ? n - 2 : i);
    const double t = r - ic;
    for (int q = 0; q < ntab; q++) {
      out[q][l] = tab[q][ic] + t * (tab[q][ic + 1] - tab[q][ic]);
    }
  }
}

// ---------------------------------------------------------------------------
// Index mappings from FPTIA/FPTbias internal table ordering to the KIA
// precomputed array ordering used by the vectorized inner loops.
//
// FPTIA.tab stores 10 one-loop IA kernels computed by C-FAST-PT in a fixed
// order that reflects the mathematical structure of the perturbative expansion.
// The KIA arrays reorder these for cache-friendly access per probe.
//
// SS (shear-shear): KIA[0..9] maps all 10 FPTIA kernels
//   KIA[0]  <- FPTIA.tab[0]  tt      (tidal-tidal, EE)
//   KIA[1]  <- FPTIA.tab[2]  ta_dE1  (tidal-density E-mode 1, EE)
//   KIA[2]  <- FPTIA.tab[3]  ta_dE2  (tidal-density E-mode 2, EE)
//   KIA[3]  <- FPTIA.tab[4]  ta      (tidal-alignment, EE)
//   KIA[4]  <- FPTIA.tab[6]  mixA    (mixed A, EE)
//   KIA[5]  <- FPTIA.tab[7]  mixB    (mixed B, EE)
//   KIA[6]  <- FPTIA.tab[8]  mixEE   (mixed EE)
//   KIA[7]  <- FPTIA.tab[1]  tt      (tidal-tidal, BB)
//   KIA[8]  <- FPTIA.tab[5]  ta      (tidal-alignment, BB)
//   KIA[9]  <- FPTIA.tab[9]  mix     (mixed, BB)
//
// GS (galaxy-shear): KIA[2..5] maps the 4 FPTIA kernels needed for GGL
//   KIA[2]  <- FPTIA.tab[6]  mixA    (mixed A)
//   KIA[3]  <- FPTIA.tab[7]  mixB    (mixed B)
//   KIA[4]  <- FPTIA.tab[2]  ta_dE1  (tidal-density 1)
//   KIA[5]  <- FPTIA.tab[3]  ta_dE2  (tidal-density 2)
//   (GS has no BB mode - galaxy density is spin-0)
//
// GS_BIAS (galaxy-shear one-loop bias): KIA[6..8] maps FPTbias correlators
//   KIA[6]  <- FPTbias.tab[0]  d1d2  (delta x delta_2 correlator)
//   KIA[7]  <- FPTbias.tab[2]  d1s2  (delta x s_2 correlator)
//   KIA[8]  <- FPTbias.tab[5]  d1p3  (delta x psi_3 correlator)
//
// These mappings are used with the LERP macro in the precompute loops
// (the ss form; the gs loops store KIA[offset+m][zl][i][p] without g4
// and apply g4 in the main loop):
//   for (int m = 0; m < N; m++)
//     KIA[offset+m][i][p] = g4 * LERP(FPTIA.tab[SRC[m]], idx, dr);
// ---------------------------------------------------------------------------
static const int SS_IA_SRC[] = {0, 2, 3, 4, 6, 7, 8, 1, 5, 9}; 
static const int GS_IA_SRC[] = {6, 7, 2, 3}; // KIA[2..5] <- FPTIA.tab
static const int GS_BIAS_SRC[] = {0, 2, 5};  // KIA[6..8] <- FPTbias.tab

// -------------------------------------------------------------------------
// Forward declarations of the per-probe batch table readers (defined next
// to their probes below). The real-space functions above the definitions
// (xi_pm_tomo, w_gammat_tomo, ...) call them to fill C_l at every integer
// multipole from the cached interpolation tables.
// -------------------------------------------------------------------------

void C_ss_tomo_limber_fill(
    const int nz,                       // tomographic pair index (0..shear_Npowerspectra-1)
    const int lmin,                     // first multipole to fill (inclusive)
    const int lmax,                     // last multipole to fill (exclusive)
    const double* restrict ln_ell,      // precomputed log(l) array, indexed by l
    double* restrict out_EE,            // output EE C_l array, indexed by l
    double* restrict out_BB             // output BB C_l array, indexed by l
  );

void C_gs_tomo_limber_fill(
    const int nz,
    const int lmin,
    const int lmax,
    const double* RESTRICT ln_ell,
    double* RESTRICT out
  );

void C_gg_tomo_limber_fill(
    const int nz,
    const int lmin,
    const int lmax,
    const double* RESTRICT ln_ell,
    double* RESTRICT out
  );

void C_gk_tomo_limber_fill(
    const int nz,
    const int lmin,
    const int lmax,
    const double* RESTRICT ln_ell,
    double* RESTRICT out
  );

void C_ks_tomo_limber_fill(
    const int nz,
    const int lmin,
    const int lmax,
    const double* RESTRICT ln_ell,
    double* RESTRICT out
  );

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// Correlation Functions (real Space) - Full Sky - bin average
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Legendre sums of the real-space functions below, for every spectrum nz
// and every theta bin i:
//
//   w_vec[nz*ntheta + i] = sum_{l=lmin}^{lmax-1} Pl[i][l] * Cl[nz][l]
//
// The only sum is over l: every (nz, i) has its own.
//
// Why a scalar one-output loop is slow: at LMAX = 75000 a
// C_l array and a kernel array are 600 kB each, far more than the L1 cache
// holds. The reference loop makes one full pass over l per (nz, i), so it
// reads the whole of Cl[nz] again for every theta bin and the whole of
// Pl[i] again for every spectrum: two values fetched from memory per
// multiply-add, and the loop waits on memory, not on arithmetic.
//
// The loop below takes 4 spectra and 4 theta bins in one pass over l: 8
// values fetched per 16 multiply-adds, each Cl[nz] read ntheta/4 times and
// each Pl[i] read NSIZE/4 times. Each of the 16 sums adds the same products
// in the same order as the reference loop does for that (nz, i), so the
// results are bitwise those of the reference.
//
// Why 4 x 4: the 16 sums and the 8 fetched values must stay in the CPU's
// vector registers; a larger group spills them to memory.
//
// Thread safety: call outside parallel regions.
//
// Parameters:
//   NSIZE  - number of spectra (rows of Cl)
//   ntheta - number of theta bins (rows of Pl)
//   lmin   - first multipole of the sums
//   lmax   - one past the last multipole of the sums
//   Pl     - [ntheta][lmax] bin-averaged Legendre kernel
//   Cl     - [NSIZE][lmax] C_l at every integer l
//   w_vec  - output [NSIZE*ntheta], indexed nz*ntheta + i
// ---------------------------------------------------------------------------
void legendre_sums(
    const int NSIZE,
    const int ntheta,
    const int lmin,
    const int lmax,
    double** Pl,
    double** Cl,
    double* w_vec
  )
{
  // nz and i are the first spectrum and the first theta bin of the group,
  // which covers spectra nz .. nz+3 and theta bins i .. i+3
  #pragma omp parallel for collapse(2) schedule(static)
  for (int nz=0; nz<NSIZE; nz+=4) {
    for (int i=0; i<ntheta; i+=4) {
      // Past the end (NSIZE or ntheta not a multiple of 4) the extra slots
      // point at the last valid spectrum / theta bin: the loop below always
      // reads valid memory, and those repeats are computed but never stored
      const int nz1 = (nz + 1 < NSIZE) ? nz + 1 : NSIZE - 1;
      const int nz2 = (nz + 2 < NSIZE) ? nz + 2 : NSIZE - 1;
      const int nz3 = (nz + 3 < NSIZE) ? nz + 3 : NSIZE - 1;
      const int i1  = (i + 1 < ntheta) ? i + 1 : ntheta - 1;
      const int i2  = (i + 2 < ntheta) ? i + 2 : ntheta - 1;
      const int i3  = (i + 3 < ntheta) ? i + 3 : ntheta - 1;

      const double* restrict cl0 = Cl[nz];   // C_l of spectra nz .. nz+3
      const double* restrict cl1 = Cl[nz1];
      const double* restrict cl2 = Cl[nz2];
      const double* restrict cl3 = Cl[nz3];
      const double* restrict pl0 = Pl[i];    // kernel of theta bins i .. i+3
      const double* restrict pl1 = Pl[i1];
      const double* restrict pl2 = Pl[i2];
      const double* restrict pl3 = Pl[i3];

      // sum<a><b>: the sum of spectrum nz + a and theta bin i + b. Sixteen
      // separate sums over l; nothing is added across spectra or bins,
      // they only share the reads of cl and pl
      double sum00 = 0.0, sum01 = 0.0, sum02 = 0.0, sum03 = 0.0;
      double sum10 = 0.0, sum11 = 0.0, sum12 = 0.0, sum13 = 0.0;
      double sum20 = 0.0, sum21 = 0.0, sum22 = 0.0, sum23 = 0.0;
      double sum30 = 0.0, sum31 = 0.0, sum32 = 0.0, sum33 = 0.0;

      #pragma omp simd reduction(+:sum00,sum01,sum02,sum03,\
                                   sum10,sum11,sum12,sum13,\
                                   sum20,sum21,sum22,sum23,\
                                   sum30,sum31,sum32,sum33)
      for (int l=lmin; l<lmax; l++) {
        sum00 += pl0[l] * cl0[l];
        sum01 += pl1[l] * cl0[l];
        sum02 += pl2[l] * cl0[l];
        sum03 += pl3[l] * cl0[l];

        sum10 += pl0[l] * cl1[l];
        sum11 += pl1[l] * cl1[l];
        sum12 += pl2[l] * cl1[l];
        sum13 += pl3[l] * cl1[l];

        sum20 += pl0[l] * cl2[l];
        sum21 += pl1[l] * cl2[l];
        sum22 += pl2[l] * cl2[l];
        sum23 += pl3[l] * cl2[l];

        sum30 += pl0[l] * cl3[l];
        sum31 += pl1[l] * cl3[l];
        sum32 += pl2[l] * cl3[l];
        sum33 += pl3[l] * cl3[l];
      }

      // store the sums of the spectra and theta bins that exist
      const double sum[4][4] = {{sum00, sum01, sum02, sum03},
                                {sum10, sum11, sum12, sum13},
                                {sum20, sum21, sum22, sum23},
                                {sum30, sum31, sum32, sum33}};
      for (int a=0; a<4; a++) {
        for (int b=0; b<4; b++) {
          if (nz + a < NSIZE && i + b < ntheta) {
            w_vec[(nz + a)*ntheta + (i + b)] = sum[a][b];
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Legendre sums of xi_pm_tomo, for every shear pair nz and theta bin i:
//
//   xip[nz*ntheta + i] = sum_l Glp[i][l] * (Cl_EE[nz][l] + Cl_BB[nz][l])
//   xim[nz*ntheta + i] = sum_l Glm[i][l] * (Cl_EE[nz][l] - Cl_BB[nz][l])
//
// Same idea as legendre_sums (see the note there): the reference loop
// makes one full pass over l per (nz, i), fetching
// four values (EE, BB, Gl+, Gl-) for two multiply-adds and recomputing
// EE + BB and EE - BB for every theta bin. The loop below takes 2 pairs
// and 4 theta bins in one pass: 12 values fetched per 16 multiply-adds,
// and EE +- BB computed once per pair. Each sum adds the same products in
// the same order as the reference, so the results are bitwise identical.
//
// Why 2 x 4: each pair brings two C_l arrays and each theta bin two
// kernels, so 2 x 4 already holds 16 sums, 12 fetched values and 4
// temporaries in the vector registers. Measured against 1x4, 2x2 and 4x2
// at 10 to 55 pairs: the fastest or within noise of it at 4 threads.
//
// Thread safety: call outside parallel regions.
//
// Parameters:
//   NSIZE  - number of shear pairs (rows of Cl_EE, Cl_BB)
//   ntheta - number of theta bins (rows of Glp, Glm)
//   lmin   - first multipole of the sums
//   lmax   - one past the last multipole of the sums
//   Glp    - [ntheta][lmax] bin-averaged kernel of xi_+
//   Glm    - [ntheta][lmax] bin-averaged kernel of xi_-
//   Cl_EE  - [NSIZE][lmax] E-mode C_l at every integer l
//   Cl_BB  - [NSIZE][lmax] B-mode C_l at every integer l
//   xip    - output [NSIZE*ntheta], indexed nz*ntheta + i
//   xim    - output [NSIZE*ntheta], indexed nz*ntheta + i
// ---------------------------------------------------------------------------
void legendre_sums_xipm(
    const int NSIZE,
    const int ntheta,
    const int lmin,
    const int lmax,
    double** Glp,
    double** Glm,
    double** Cl_EE,
    double** Cl_BB,
    double* xip,
    double* xim
  )
{
  // nz and i are the first pair and the first theta bin of the group,
  // which covers pairs nz, nz+1 and theta bins i .. i+3
  #pragma omp parallel for collapse(2) schedule(static)
  for (int nz=0; nz<NSIZE; nz+=2) {
    for (int i=0; i<ntheta; i+=4) {
      // past the end: repeats of the last valid pair / theta bin,
      // computed but never stored (see legendre_sums)
      const int nz1 = (nz + 1 < NSIZE) ? nz + 1 : NSIZE - 1;
      const int i1  = (i + 1 < ntheta) ? i + 1 : ntheta - 1;
      const int i2  = (i + 2 < ntheta) ? i + 2 : ntheta - 1;
      const int i3  = (i + 3 < ntheta) ? i + 3 : ntheta - 1;

      const double* restrict ee0 = Cl_EE[nz];   // pair nz
      const double* restrict bb0 = Cl_BB[nz];
      const double* restrict ee1 = Cl_EE[nz1];  // pair nz+1
      const double* restrict bb1 = Cl_BB[nz1];
      const double* restrict gp0 = Glp[i];      // Gl+ of theta bins i .. i+3
      const double* restrict gp1 = Glp[i1];
      const double* restrict gp2 = Glp[i2];
      const double* restrict gp3 = Glp[i3];
      const double* restrict gm0 = Glm[i];      // Gl- of theta bins i .. i+3
      const double* restrict gm1 = Glm[i1];
      const double* restrict gm2 = Glm[i2];
      const double* restrict gm3 = Glm[i3];

      // xip<a><b>, xim<a><b>: the sums of pair nz + a and theta bin i + b.
      // Sixteen separate sums over l; nothing is added across pairs or bins
      double xip00 = 0.0, xip01 = 0.0, xip02 = 0.0, xip03 = 0.0;
      double xip10 = 0.0, xip11 = 0.0, xip12 = 0.0, xip13 = 0.0;
      double xim00 = 0.0, xim01 = 0.0, xim02 = 0.0, xim03 = 0.0;
      double xim10 = 0.0, xim11 = 0.0, xim12 = 0.0, xim13 = 0.0;

      #pragma omp simd reduction(+:xip00,xip01,xip02,xip03,\
                                   xip10,xip11,xip12,xip13,\
                                   xim00,xim01,xim02,xim03,\
                                   xim10,xim11,xim12,xim13)
      for (int l=lmin; l<lmax; l++) {
        const double sum_eb0 = ee0[l] + bb0[l];  // EE + BB of pair nz
        const double dif_eb0 = ee0[l] - bb0[l];  // EE - BB of pair nz
        const double sum_eb1 = ee1[l] + bb1[l];  // EE + BB of pair nz+1
        const double dif_eb1 = ee1[l] - bb1[l];  // EE - BB of pair nz+1

        xip00 += gp0[l] * sum_eb0;
        xip01 += gp1[l] * sum_eb0;
        xip02 += gp2[l] * sum_eb0;
        xip03 += gp3[l] * sum_eb0;

        xip10 += gp0[l] * sum_eb1;
        xip11 += gp1[l] * sum_eb1;
        xip12 += gp2[l] * sum_eb1;
        xip13 += gp3[l] * sum_eb1;

        xim00 += gm0[l] * dif_eb0;
        xim01 += gm1[l] * dif_eb0;
        xim02 += gm2[l] * dif_eb0;
        xim03 += gm3[l] * dif_eb0;

        xim10 += gm0[l] * dif_eb1;
        xim11 += gm1[l] * dif_eb1;
        xim12 += gm2[l] * dif_eb1;
        xim13 += gm3[l] * dif_eb1;
      }

      // store the sums of the pairs and theta bins that exist
      const double sp[2][4] = {{xip00, xip01, xip02, xip03},
                               {xip10, xip11, xip12, xip13}};
      const double sm[2][4] = {{xim00, xim01, xim02, xim03},
                               {xim10, xim11, xim12, xim13}};
      for (int a=0; a<2; a++) {
        for (int b=0; b<4; b++) {
          if (nz + a < NSIZE && i + b < ntheta) {
            xip[(nz + a)*ntheta + (i + b)] = sp[a][b];
            xim[(nz + a)*ntheta + (i + b)] = sm[a][b];
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Shear-shear real-space two-point correlation functions xi_+(theta) and
// xi_-(theta) with bin-averaged Hankel transform.
//
// Computes xi_pm by summing the angular power spectrum C_l against
// bin-averaged Legendre polynomial kernels Gl_pm:
//
//   xi_+(theta_i) = sum_l Gl_+(i,l) * [C_l^EE + C_l^BB]
//   xi_-(theta_i) = sum_l Gl_-(i,l) * [C_l^EE - C_l^BB]
//
// The Gl_pm kernels are precomputed from the Legendre polynomials P_l and
// their derivatives P_l' (Pmin, Pmax, dPmin, dPmax) evaluated at the
// angular bin edges (xmin = cos(theta_min), xmax = cos(theta_max),
// following set_bin_average in basics.c: the min/max names track the
// theta edges, so xmin > xmax numerically). This replaces the naive
// point-evaluation J_0/J_4 Hankel transform with an exact bin average
// (the closed forms of Friedrich et al. 2021, arXiv:2012.08568, appendix
// on bin averaging).
//
// The C_l array is filled in two stages:
//   1. Low-ell (l = 1..LMIN_tab-1): batch quadrature via
//      C_ss_tomo_limber_nointerp_batch
//   2. High-ell (l = LMIN_tab..LMAX-1): fast interpolation from the cached
//      log-spaced table via C_ss_tomo_limber_fill with AVX2 gather
//
// The final Hankel sum over ~100k multipoles is legendre_sums_xipm (above):
// 2 pairs x 4 theta bins per pass over l, SIMD-vectorized via #pragma omp
// simd with one reduction accumulator per (pair, theta bin, +/-).
//
// Cache invalidation:
// recomputes when cosmology, shear photo-z, IA, shear
// redshift distribution, or Ntable settings change. The Gl_pm kernels only
// depend on angular binning (Ntable.Ntheta, Ntable.LMAX) and are rebuilt
// when Ntable.random changes.
//
// Parameters:
//   pm     - 1 for xi_+, 0 for xi_-
//   nt     - angular bin index (0..Ntable.Ntheta-1)
//   ni     - first source redshift bin
//   nj     - second source redshift bin
//   limber - 1 for full Limber (only supported option; 0 exits with error)
//
// Returns:
//   xi_+(theta_nt) or xi_-(theta_nt) for the (ni, nj) tomographic pair
// ---------------------------------------------------------------------------
double xi_pm_tomo(
    const int pm,     // 1 = xi_+, 0 = xi_-
    const int nt,     // angular bin index (0..Ntheta-1)
    const int ni,     // first source redshift bin
    const int nj,     // second source redshift bin
    const int limber  // 1 = Limber (required), 0 = not implemented
  )
{  
  static double*** Glpm = NULL; //Glpm[0] = Gl+, Glpm[1] = Gl-
  static double** xipm = NULL;  //xipm[0] = xi+, xipm[1] = xi-
  static double*** Cl = NULL;
  static double* lnell = NULL;
  static uint64_t cache[MAX_SIZE_ARRAYS];

  if (0 == Ntable.Ntheta) {
    log_fatal("Ntable.Ntheta not initialized"); exit(1);
  }

  const int NSIZE = tomo.shear_Npowerspectra;
  if (NSIZE <= 0) {
    log_fatal("cosmic shear requested but tomo.shear_Npowerspectra = %d", NSIZE);
    exit(1);
  }

  // -------------------------------------------------------------------------
  // The cache mechanism (every cached function in this file follows it).
  //
  // Each parameter group in structs.h (cosmology, nuisance.*, redshift.*,
  // Ntable, cmb) carries a uint64 tag named random/random_*. The set_*
  // functions of the C++ interface (generic_interface) draw a fresh
  // random uint64 into the tag whenever they change that group. A cached
  // function keeps the tags it last computed with in a static uint64
  // cache[] and compares with fdiff2 (plain uint64 inequality): any
  // mismatch means that group changed after the cached values were built.
  //
  // Static storage zero-initializes cache[] and the table pointers, so
  // the first call always rebuilds (NULL pointers) and refills.
  //
  // Two tiers, one per if-block below:
  //   geometry tier - allocations and the Gl kernels, which depend only
  //     on the angular binning and Ntable.LMAX: rebuilt when a pointer
  //     is NULL or Ntable.random changed;
  //   physics tier - the C_l values and their Legendre sums: refilled
  //     when any physics tag (cosmology, photo-z, IA, n(z)) or
  //     Ntable.random changed.
  // -------------------------------------------------------------------------
  // one row per shear pair: cache[5] holds the pair count the tables were
  // sized and filled with. No setter of the samples bumps Ntable.random,
  // so a changed count is compared directly, in both tiers.
  if (NULL == Glpm || 
      NULL == xipm || 
      NULL == Cl || 
      fdiff2(cache[4], Ntable.random) ||
      cache[5] != (uint64_t) NSIZE)
  {
    if (lnell != NULL) {
      free(lnell);
    }
    lnell = (double*) malloc1d(Ntable.LMAX + 1);
    for (int l =1; l <= Ntable.LMAX; l++) {
      lnell[l] = log((double) l);
    }

    if (Glpm != NULL) {
      free(Glpm);
    }
    Glpm = (double***) malloc3d(2, Ntable.Ntheta, Ntable.LMAX);
    if (xipm != NULL) {
      free(xipm);
    }
    xipm = (double**) malloc2d(2, NSIZE*Ntable.Ntheta);
    
    double*** P = (double***) malloc3d(4, Ntable.Ntheta, Ntable.LMAX + 1);
    double** Pmin  = P[0]; double** Pmax  = P[1];
    double** dPmin = P[2]; double** dPmax = P[3];

    double xmin[Ntable.Ntheta];
    double xmax[Ntable.Ntheta];
    for (int i=0; i<Ntable.Ntheta; i++)
    { // Cocoa: dont thread (init of static variables inside set_bin_average)
      bin_avg r = set_bin_average(i, 0);
      xmin[i] = r.xmin;
      xmax[i] = r.xmax;
    }

    #pragma omp parallel for collapse(2) schedule(static)
    for (int i=0; i<Ntable.Ntheta; i++) {
      for (int l=0; l<(Ntable.LMAX+1); l++) {
        bin_avg r   = set_bin_average(i, l);
        Pmin[i][l]  = r.Pmin;
        Pmax[i][l]  = r.Pmax;
        dPmin[i][l] = r.dPmin;
        dPmax[i][l] = r.dPmax;
      }
    }

    const int lmin = 1;
    for (int i=0; i<Ntable.Ntheta; i++) {
      for (int l=0; l<lmin; l++) {
        Glpm[0][i][l] = 0.0;
        Glpm[1][i][l] = 0.0;
      }
    }
    // -----------------------------------------------------------------------
    // Bin-averaged Hankel transform kernels Gl_pm for xi_+(theta), xi_-(theta).
    //
    // MOTIVATION:
    //   The standard shear 2pt functions are defined at a single angle:
    //     xi_+(theta) = sum_l (2l+1)/(4pi) * C_l * d^l_{2,2}(cos(theta))
    //     xi_-(theta) = sum_l (2l+1)/(4pi) * C_l * d^l_{2,-2}(cos(theta))
    //   where d^l_{2,m'} are reduced Wigner d-matrix elements for spin-2
    //   fields. In practice, data is binned in angular bins [theta_min, theta_max].
    //   Using a point evaluation at the bin center introduces discretization
    //   error. The bin-averaged kernel integrates the exact kernel over the bin:
    //
    //     Gl_pm(i,l) = integral_{theta_min}^{theta_max} kernel_l_pm(theta) sin(theta) dtheta
    //                  ---------------------------------------------------------------
    //                  integral_{theta_min}^{theta_max} sin(theta) dtheta
    //
    //   Substituting x = cos(theta), dx = -sin(theta) dtheta, and noting
    //   xmin = cos(theta_min), xmax = cos(theta_max) (set_bin_average's
    //   convention: the names track the theta edges, and cosine reverses
    //   order, so xmin > xmax numerically):
    //
    //     Gl_pm(i,l) = 1/(xmin - xmax) * integral_{xmax}^{xmin} kernel_l_pm(x) dx
    //
    // THE KERNEL:
    //   The Wigner d-matrices for spin-2 fields can be decomposed into
    //   Legendre polynomials P_l(x) and their derivatives dP_l/dx.
    //   The code multiplies the bracket below by
    //
    //     prefactor = (2l+1) / (2*pi * l^2 * (l+1)^2)
    //               = [(2l+1)/(4*pi)] * [2/(l(l+1))^2]
    //
    //   The un-integrated kernel (what the big bracket below is the
    //   antiderivative of; upper signs xi_+, lower signs xi_-):
    //
    //     G_l^{+/-}(x) = l^2 (l^2-1)/2 * P_l(x)
    //                    - l (l-1) * x P_l'(x)
    //                    + (4-l) * P_l''(x)
    //                    + (l+2) * x P_{l-1}''(x)
    //                    +/- 2 [ (l-1) x P_l''(x) - (l+2) P_{l-1}''(x) ]
    //
    //   and it satisfies (checked term by term at l = 2 and l = 3)
    //
    //     G_l^{+/-}(x) = (1/2) * [(l+2)!/(l-2)!] * d^l_{2,+/-2}(x),
    //
    //   so prefactor * G_l^{+/-} = [(2l+1)/(4 pi)] * d^l_{2,+/-2} times
    //   (l+2)!/(l-2)! / [l(l+1)]^2 = (l-1)(l+2)/[l(l+1)], which -> 1 at
    //   large l. The C_l^EE, C_l^BB summed against this kernel come from
    //   C_ss_tomo_limber_work, whose ell_pf applies
    //   sqrt((l-1)l(l+1)(l+2))/(l+1/2)^2 per source leg: relative to the
    //   d^l_{2,+/-2} sum, the code applies both factors.
    //
    // ANALYTIC BIN INTEGRATION:
    //   Every term of G_l^{+/-} has a closed-form antiderivative via the
    //   Legendre identities
    //
    //     integral P_l(x) dx = [P_{l+1}(x) - P_{l-1}(x)] / (2l+1)
    //     integral x*P_l'(x) dx = x*P_l(x) - integral P_l(x) dx
    //     integral P_l''(x) dx = P_l'(x)
    //     integral x*P_l''(x) dx = x*P_l'(x) - P_l(x)
    //
    //   Term -> antiderivative map onto the seven coefficient lines of
    //   the code below (line n = n-th summand inside the bracket):
    //
    //     l^2(l^2-1)/2 P_l - l(l-1) x P_l'  ->  lines 1-3: integrate with
    //       the first two identities, then regroup with the recurrence
    //       x*P_l = [(l+1)*P_{l+1} + l*P_{l-1}]/(2l+1) into the
    //       P_{l-1} / x*P_l / P_{l+1} split the code uses (the split is
    //       not unique; any regrouping differs by that recurrence)
    //     (4-l)   P_l''            ->  line 4:  (4-l)   * dP_l
    //     (l+2)   x P_{l-1}''      ->  line 5:  (l+2)*(x dP_{l-1} - P_{l-1})
    //     +/-2(l-1) x P_l''        ->  line 6:  +/-2(l-1) * (x dP_l - P_l)
    //     -/+2(l+2) P_{l-1}''      ->  line 7:  -/+2(l+2) * dP_{l-1}
    //
    //   So the bin-averaged kernel evaluates as differences of P_l and dP_l
    //   at the two bin edges, which is what the precomputed arrays provide:
    //     Pmin[i][l]  = P_l(xmin[i])       Pmax[i][l]  = P_l(xmax[i])
    //     dPmin[i][l] = P_l'(xmin[i])      dPmax[i][l] = P_l'(xmax[i])
    //
    // XI_+ vs XI_-:
    //   The two kernels differ only in the sign of the last two terms,
    //   corresponding to the difference between d^l_{2,+2} and d^l_{2,-2}:
    //     Gl_+: ... +2*(l-1)*(x*dP_l - P_l) - 2*(l+2)*dP_{l-1}
    //     Gl_-: ... -2*(l-1)*(x*dP_l - P_l) + 2*(l+2)*dP_{l-1}
    //   Physically, xi_+ = <E*E> + <B*B> and xi_- = <E*E> - <B*B>, so the
    //   sign flip selects additive vs subtractive mixing of E/B modes.
    //
    // NOTATION in the code below:
    //   Pmin[i][l+/-1], Pmax[i][l+/-1] = P_{l+/-1} at bin edges
    //   dPmin[i][l], dPmax[i][l]     = P_l' at bin edges
    //   xmin[i], xmax[i]             = cos(theta_min), cos(theta_max)
    //   (xmin - xmax) in denominator = bin width in cos(theta), positive
    // -----------------------------------------------------------------------
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i=0; i<Ntable.Ntheta; i++) {
      for (int l=lmin; l<Ntable.LMAX; l++) {
        Glpm[0][i][l] = (2.*l+1)/(2.*M_PI*l*l*(l+1)*(l+1))*(
          -l*(l-1.)/2*(l+2./(2*l+1)) * (Pmin[i][l-1]-Pmax[i][l-1])
          -l*(l-1.)*(2.-l)/2 * (xmin[i]*Pmin[i][l]-xmax[i]*Pmax[i][l])
          +l*(l-1.)/(2.*l+1) * (Pmin[i][l+1]-Pmax[i][l+1])
          +(4-l)*(dPmin[i][l]-dPmax[i][l])
          +(l+2)*(xmin[i]*dPmin[i][l-1] - xmax[i]*dPmax[i][l-1] - Pmin[i][l-1] + Pmax[i][l-1])
          +2*(l-1)*(xmin[i]*dPmin[i][l] - xmax[i]*dPmax[i][l] - Pmin[i][l] + Pmax[i][l])
          -2*(l+2)*(dPmin[i][l-1]-dPmax[i][l-1])
        )/(xmin[i]-xmax[i]);

        Glpm[1][i][l] = (2.*l+1)/(2.*M_PI*l*l*(l+1)*(l+1))*(
          -l*(l-1.)/2*(l+2./(2*l+1)) * (Pmin[i][l-1]-Pmax[i][l-1])
          -l*(l-1.)*(2.-l)/2 * (xmin[i]*Pmin[i][l]-xmax[i]*Pmax[i][l])
          +l*(l-1.)/(2.*l+1)* (Pmin[i][l+1]-Pmax[i][l+1])
          +(4-l)*(dPmin[i][l]-dPmax[i][l])
          +(l+2)*(xmin[i]*dPmin[i][l-1] - xmax[i]*dPmax[i][l-1] - Pmin[i][l-1] + Pmax[i][l-1])
          -2*(l-1)*(xmin[i]*dPmin[i][l] - xmax[i]*dPmax[i][l] - Pmin[i][l] + Pmax[i][l])
          +2*(l+2)*(dPmin[i][l-1]-dPmax[i][l-1])
          )/(xmin[i]-xmax[i]);
      }
    }
    free(P);

    if (Cl != NULL) {
      free(Cl);
    }
    Cl = (double***) malloc3d(2, NSIZE, Ntable.LMAX); // Cl_EE=Cl[0], Cl_BB=Cl[1]
  }

  if (fdiff2(cache[0], cosmology.random) ||
      fdiff2(cache[1], nuisance.random_photoz_shear) ||
      fdiff2(cache[2], nuisance.random_ia) ||
      fdiff2(cache[3], redshift.random_shear) ||
      fdiff2(cache[4], Ntable.random) ||
      cache[5] != (uint64_t) NSIZE)
  {
    const int lmin = 1;
    for (int i=0; i<NSIZE; i++) {
      for (int l=0; l<lmin; l++) {
        Cl[0][i][l] = 0.0;
        Cl[1][i][l] = 0.0;
      }
    }

    // init static vars. Z1(nz)/Z2(nz) (redshift_spline.c) map the flat
    // shear pair index nz = 0..shear_Npowerspectra-1 to its two source
    // bins; N_shear(ni, nj) below is the inverse map.
    (void) C_ss_tomo_limber((double) limits.LMIN_tab+1, Z1(0), Z2(0), 1);
    
    if (1 == limber) {
      C_ss_tomo_limber_nointerp_batch(lmin, limits.LMIN_tab, NSIZE, Cl);
      #pragma omp parallel for schedule(static)
      for (int nz = 0; nz < NSIZE; nz++) {
        C_ss_tomo_limber_fill(nz, limits.LMIN_tab, Ntable.LMAX,
                              lnell, Cl[0][nz], Cl[1][nz]);
      }
    }
    else {
      log_fatal("NonLimber not implemented"); exit(1);
    }
    legendre_sums_xipm(NSIZE, Ntable.Ntheta, lmin, Ntable.LMAX,
                       Glpm[0], Glpm[1], Cl[0], Cl[1], xipm[0], xipm[1]);
    cache[0] = cosmology.random;
    cache[1] = nuisance.random_photoz_shear;
    cache[2] = nuisance.random_ia;
    cache[3] = redshift.random_shear;
    cache[4] = Ntable.random;
    cache[5] = (uint64_t) NSIZE;
  }
  if (nt < 0 || nt > Ntable.Ntheta - 1) {
    log_fatal("error in selecting bin number nt = %d", nt); exit(1); 
  }
  if (ni < 0 || ni > redshift.shear_nbin - 1 || 
      nj < 0 || nj > redshift.shear_nbin - 1) {
    log_fatal("error in selecting bin number (ni,nj) = [%d,%d]",ni,nj); exit(1);
  }
  const int ntomo = N_shear(ni, nj); // flat pair index of (ni, nj)
  const int q = ntomo*Ntable.Ntheta + nt;
  if (q < 0 || q > NSIZE*Ntable.Ntheta - 1) {
    log_fatal("internal logic error in selecting bin number"); exit(1);
  }
  return (pm > 0) ? xipm[0][q] : xipm[1][q];
}

// ---------------------------------------------------------------------------
// Galaxy-shear (tangential shear) real-space two-point correlation function
// gamma_t(theta) with bin-averaged Hankel transform.
//
// Computes gamma_t by summing the galaxy-shear angular power spectrum C_l^gs
// against a bin-averaged Legendre polynomial kernel Pl:
//
//   gamma_t(theta_i) = sum_l Pl(i,l) * C_l^gs
//
// The kernel Pl is the bin average of the associated Legendre polynomial
// P_l^2(cos(theta)) (spin-2 field x spin-0 field), in closed form from
// the Legendre polynomials P_{l-1}, P_l, P_{l+1} at the bin edges
// (Friedrich et al. 2021, arXiv:2012.08568, appendix on bin averaging).
//
// The C_l array is filled via two paths depending on the limber flag:
//   limber = 1: full Limber approximation
//     1. Low-ell (l = 1..LMIN_tab-1): batch quadrature via
//        C_gs_tomo_limber_nointerp_batch
//     2. High-ell (l = LMIN_tab..LMAX-1): interpolation of the cached
//        log-spaced table via C_gs_tomo_limber_fill (AVX2 gather)
//   limber = 0: the non-Limber C_gs_tomo for l < LMAX_NOLIMBER (it already
//     continues converged pairs with the Limber values), then
//     C_gs_tomo_limber_fill for l = LMAX_NOLIMBER..LMAX-1
// The data vector selects the path with like.adopt_limber[LIMBER_GS] (yaml key
// adopt_limber_gs; 1 by default).
//
// The final Hankel sum is SIMD-vectorized via #pragma omp simd.
//
// Only lens-source pairs with redshift overlap contribute (test_zoverlap);
// non-overlapping pairs return 0.
//
// Cache invalidation:
// recomputes when cosmology, photo-z (shear or clustering),
// IA, redshift distributions, Ntable, galaxy bias parameters, the limber
// flag or the early-exit tolerance nonlimber_tolerance_gs() change. The
// flag and the tolerance are part of the cache key so that one process
// can switch between the two paths and between tolerances (the
// projects' tests/data_vector/test_nonlimber_ggl.py and
// test_nonlimber_tolerance.py do).
//
// Parameters:
//   nt     - angular bin index (0..Ntable.Ntheta-1)
//   ni     - lens redshift bin
//   nj     - source redshift bin
//   limber - 1 for full Limber; 0 for non-Limber below LMAX_NOLIMBER
//
// Returns:
//   gamma_t(theta_nt) for the (ni, nj) pair; 0 for a pair excluded by
//   test_zoverlap
// ---------------------------------------------------------------------------
double w_gammat_tomo(
    const int nt,     // angular bin index (0..Ntheta-1)
    const int ni,     // lens redshift bin
    const int nj,     // source redshift bin
    const int limber  // 1 = full Limber, 0 = non-Limber FFTLog + Limber hybrid
  )
{
  static double** Pl = NULL;
  static double* w_vec = NULL;
  static double** Cl = NULL;
  static double* lnell = NULL;
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static int cache_limber = -1; // limber flag the cached w_vec was built with
  static double cache_tol = -1.0; // early-exit tolerance the cached w_vec
                                  // was built with (-1 = none yet; a valid
                                  // tolerance is >= 0)

  if (0 == Ntable.Ntheta) {
    log_fatal("Ntable.Ntheta not initialized");
    exit(1);
  }

  const int NSIZE = tomo.ggl_Npowerspectra;
  if (NSIZE <= 0) {
    log_fatal("ggl requested but tomo.ggl_Npowerspectra == %d", NSIZE);
    exit(1);
  }

  // one row per ggl pair: cache[8] holds the pair count of the tables
  if (NULL == Pl || 
      NULL == w_vec || 
      NULL == Cl || 
      fdiff2(cache[6], Ntable.random) ||
      cache[8] != (uint64_t) NSIZE)
  {
    const int lmin = 1;

    if (lnell != NULL) {
      free(lnell);
    }
    lnell = (double*) malloc1d(Ntable.LMAX + 1);
    for (int l = 1; l <= Ntable.LMAX; l++) {
      lnell[l] = log((double) l);
    }

    if (Pl != NULL) {
      free(Pl);
    }
    Pl = (double**) malloc2d(Ntable.Ntheta, Ntable.LMAX);
    
    if (w_vec != NULL) {
      free(w_vec);
    }
    w_vec = (double*) calloc1d(NSIZE*Ntable.Ntheta);

    double*** P = (double***) malloc3d(2, Ntable.Ntheta, Ntable.LMAX + 1);
    double** Pmin  = P[0]; double** Pmax  = P[1];

    double xmin[Ntable.Ntheta];
    double xmax[Ntable.Ntheta];
    for (int i=0; i<Ntable.Ntheta; i++)
    { // Cocoa: dont thread (init of static variables inside set_bin_average)
      bin_avg r = set_bin_average(i,0);
      xmin[i] = r.xmin;
      xmax[i] = r.xmax;
    }

    #pragma omp parallel for collapse(2) schedule(static)
    for (int i=0; i<Ntable.Ntheta; i ++) {
      for (int l=0; l<(Ntable.LMAX+1); l++) {
        bin_avg r = set_bin_average(i, l);
        Pmin[i][l] = r.Pmin;
        Pmax[i][l] = r.Pmax;
      }
    }
    for (int i=0; i<Ntable.Ntheta; i++) {
      for (int l=0; l<lmin; l++) {
        Pl[i][l] = 0.0;
      }
    }
    // -----------------------------------------------------------------------
    // Bin-averaged Hankel transform kernel Pl for gamma_t(theta)
    // (tangential shear).
    //
    // MOTIVATION:
    //   The code evaluates the galaxy-shear (GGL) correlation function as
    //     gamma_t(theta) = sum_l (2l+1)/(4pi*l*(l+1)) * C_l^gs
    //                      * P_l^2(cos(theta))
    //   where P_l^2(x) is the associated Legendre polynomial of degree l,
    //   order 2. With P_l^2 = sqrt((l+2)!/(l-2)!) d^l_{20}, this kernel is
    //   (2l+1)/(4pi) d^l_{20} times sqrt((l-1)(l+2)/[l(l+1)]), which -> 1
    //   at large l. The C_l^gs summed against it carries
    //   sqrt((l-1)l(l+1)(l+2)) on its source leg (over (l+1/2)^2 in the
    //   ell_prefactor2 of C_gs_tomo_limber_work, over k^2 in the F_src of
    //   C_gs_tomo): relative to the d^l_{20} sum, the code applies both.
    //
    //   As with xi_pm, the kernel is bin-averaged over [theta_min, theta_max]:
    //
    //     Pl(i,l) = 1/(xmin - xmax) * integral_{xmax}^{xmin} kernel_l(x) dx
    //
    //   where xmin = cos(theta_min), xmax = cos(theta_max)
    //   (set_bin_average's convention: min/max track the theta edges,
    //   so xmin > xmax numerically).
    //
    // ANALYTIC BIN INTEGRATION:
    //   The associated Legendre polynomial of order 2 is
    //     P_l^2(x) = (1-x^2) * P_l''(x),
    //   and Legendre's differential equation turns that into first
    //   derivatives and below:
    //     (1-x^2) P_l''(x) = 2x P_l'(x) - l(l+1) P_l(x).
    //   Integrating with
    //     integral x*P_l'(x) dx = x*P_l - integral P_l dx
    //     integral P_l(x) dx    = [P_{l+1} - P_{l-1}] / (2l+1)
    //   and regrouping with (2l+1)*x*P_l = (l+1)*P_{l+1} + l*P_{l-1}
    //   gives the antiderivative in the form the code uses:
    //
    //     integral P_l^2(x) dx = (l+2/(2l+1)) * P_{l-1}(x)
    //                          + (2-l) * x * P_l(x)
    //                          - 2/(2l+1) * P_{l+1}(x)
    //
    //   The bin-averaged kernel is then the difference of these
    //   antiderivatives evaluated at the two bin edges, divided by
    //   (xmin - xmax).
    //
    // NOTATION:
    //   Pmin[i][l] = P_l(xmin[i])       Pmax[i][l] = P_l(xmax[i])
    //   xmin[i] = cos(theta_min)        xmax[i] = cos(theta_max)
    //   (xmin - xmax) in denominator = bin width in cos(theta), positive
    //
    // PREFACTOR:
    //   (2l+1) / (4*pi*l*(l+1))
    //   = [(2l+1)/(4*pi)] * [1/(l*(l+1))]
    //     ~~~~~~~~~~~~~~~~   ~~~~~~~~~~~~~~
    //     Legendre norm       1/[l(l+1)] (see MOTIVATION)
    // -----------------------------------------------------------------------
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i=0; i<Ntable.Ntheta; i++) {
      for (int l=lmin; l<Ntable.LMAX; l++) {
        Pl[i][l] = (2.*l+1)/(4.*M_PI*l*(l+1)*(xmin[i]-xmax[i]))
          *((l+2./(2*l+1.))*(Pmin[i][l-1]-Pmax[i][l-1])
          +(2-l)*(xmin[i]*Pmin[i][l]-xmax[i]*Pmax[i][l])
          -2./(2*l+1.)*(Pmin[i][l+1]-Pmax[i][l+1]));
      }
    }

    free(P);
    if (Cl != NULL) free(Cl);
    Cl = (double**) malloc2d(NSIZE, Ntable.LMAX);
  }

  if (fdiff2(cache[0], cosmology.random) ||
      fdiff2(cache[1], nuisance.random_photoz_shear) ||
      fdiff2(cache[2], nuisance.random_photoz_clustering) ||
      fdiff2(cache[3], nuisance.random_ia) ||
      fdiff2(cache[4], redshift.random_shear) ||
      fdiff2(cache[5], redshift.random_clustering) ||
      fdiff2(cache[6], Ntable.random) ||
      fdiff2(cache[7], nuisance.random_galaxy_bias) ||
      cache_limber != limber ||
      // the early-exit tolerance by value: setting it and setting it
      // back must rebuild w_vec both times (init_nonlimber_tolerance)
      cache_tol != nonlimber_tolerance_gs() ||
      cache[8] != (uint64_t) NSIZE ||
      // the (lens, source) pair behind each spectrum index: a new
      // pair list of the same length moves every entry
      fdiff2(cache[9], tomo.random_ggl))
  {
    const int lmin = 1;
    for (int i=0; i<NSIZE; i++) {
      for (int l=0; l<lmin; l++) {
        Cl[i][l] = 0.0;
      }
    }

    // init static vars. ZL(nz)/ZS(nz) (redshift_spline.c) map the flat
    // ggl pair index nz = 0..ggl_Npowerspectra-1 to its lens and source
    // bins; N_ggl(ni, nj) below is the inverse map (-1 for pairs the
    // data vector excludes).
    (void) C_gs_tomo_limber((double) limits.LMIN_tab + 1, ZL(0), ZS(0));
    if (1 == limber) {
      C_gs_tomo_limber_nointerp_batch(lmin, limits.LMIN_tab, NSIZE, Cl);
      #pragma omp parallel for schedule(static)
      for (int nz = 0; nz < NSIZE; nz++) {
        C_gs_tomo_limber_fill(nz, limits.LMIN_tab, Ntable.LMAX, lnell, Cl[nz]);
      }
    }
    else {
      // Switch-to-Limber tolerance of the non-Limber gs path
      // (nonlimber_tolerance_gs(): 0.01 by default, divided above
      // accuracy boost 1; init_nonlimber_tolerance).
      // A pair whose C_l agrees with Limber within it at the last
      // multipole of a block of 16 takes the Limber values from there.
      // The switch multipole is an integer that moves with the
      // parameters, so a finite-difference derivative can see a step;
      // 0 disables the switch (every pair is non-Limber up to the cap).
      const double tolerance = nonlimber_tolerance_gs();
      C_gs_tomo(Cl, tolerance);
      #pragma omp parallel for schedule(static)
      for (int nz = 0; nz < NSIZE; nz++) { // LIMBER PART
        C_gs_tomo_limber_fill(nz, limits.LMAX_NOLIMBER, Ntable.LMAX, lnell, Cl[nz]);
      }
    }
    legendre_sums(NSIZE, Ntable.Ntheta, lmin, Ntable.LMAX, Pl, Cl, w_vec);
    cache[0] = cosmology.random;
    cache[1] = nuisance.random_photoz_shear;
    cache[2] = nuisance.random_photoz_clustering;
    cache[3] = nuisance.random_ia;
    cache[4] = redshift.random_shear;
    cache[5] = redshift.random_clustering;
    cache[6] = Ntable.random;
    cache[7] = nuisance.random_galaxy_bias;
    cache[8] = (uint64_t) NSIZE;
    cache[9] = tomo.random_ggl;
    cache_limber = limber;
    cache_tol = nonlimber_tolerance_gs();
  }
  // ---------------------------------------------------------------------------
  if (nt < 0 || nt > Ntable.Ntheta - 1) {
    log_fatal("error in selecting bin number nt = %d (max %d)", nt, Ntable.Ntheta);
    exit(1); 
  }
  if (ni < 0 || 
      ni > redshift.clustering_nbin - 1 || 
      nj < 0 || 
      nj > redshift.shear_nbin - 1) {
    log_fatal("error in selecting bin number (ni, nj) = [%d,%d]", ni, nj);
    exit(1);
  }
  
  if (test_zoverlap(ni,nj)) {
    const int q = N_ggl(ni,nj)*Ntable.Ntheta + nt;
    if (q < 0 || q > NSIZE*Ntable.Ntheta - 1) {
      log_fatal("internal logic error in selecting bin number");
      exit(1);
    }
    return w_vec[q];
  }
  else {
    return 0.0;
  }
}

// ---------------------------------------------------------------------------
// Galaxy clustering real-space two-point correlation function w(theta) with
// bin-averaged Hankel transform.
//
// Computes w(theta) by summing the galaxy clustering angular power spectrum
// C_l^gg against a bin-averaged Legendre polynomial kernel Pl:
//
//   w(theta_i) = sum_l Pl(i,l) * C_l^gg
//
// The kernel Pl encodes the bin-averaged P_l(cos(theta)) projection
// (spin-0 x spin-0), computed from Legendre polynomials at the bin edges.
//
// The C_l array is filled via two paths depending on the limber flag:
//   limber = 1: full Limber approximation
//     1. Low-ell (l = 1..LMIN_tab-1): batch quadrature via
//        C_gg_tomo_limber_nointerp_batch
//     2. High-ell (l = LMIN_tab..LMAX-1): C_gg_tomo_limber_fill
//   limber = 0: non-Limber FFTLog (C_cl_tomo) for l < LMAX_NOLIMBER,
//     then Limber fill for l >= LMAX_NOLIMBER; with use_lowrank_DD_GG = 1
//     the low-rank path (C_cl_tomo_lowrank) replaces
//     C_cl_tomo, with its own cap lowrank_DD_GG_lmax in place of
//     LMAX_NOLIMBER
// The data vector selects the path with like.adopt_limber[LIMBER_GG] (yaml key
// adopt_limber_gg; 0 by default in the real-space projects).
//
// Only auto-correlations (ni = nj) are supported.
//
// Cache invalidation:
// recomputes when cosmology, clustering photo-z,
// clustering redshift distribution, Ntable, galaxy bias, the source
// n(z) (with magnification it sets the lens range), the limber
// flag, the low-rank DD settings (flag, nrank, lmax), the nonlinear
// Kaiser flag or the early-exit tolerance nonlimber_tolerance_gg()
// change. The flags and the tolerance are part of the cache key so that
// one process can switch between the paths and get each bitwise back
// (the projects' tests/data_vector/test_nonlimber_gg.py and
// test_nonlimber_tolerance.py do).
//
// Parameters:
//   nt     - angular bin index (0..Ntable.Ntheta-1)
//   ni     - first lens redshift bin
//   nj     - second lens redshift bin (must equal ni)
//   limber - 1 for full Limber; 0 for non-Limber below LMAX_NOLIMBER
//
// Returns:
//   w(theta_nt) for the auto pair (ni, ni)
// ---------------------------------------------------------------------------
double w_gg_tomo(
    const int nt,     // angular bin index (0..Ntheta-1)
    const int ni,     // first lens redshift bin
    const int nj,     // second lens redshift bin (must equal ni)
    const int limber  // 1 = full Limber, 0 = non-Limber FFTLog + Limber hybrid
  )
{
  static double** Pl = NULL;
  static double* w_vec = NULL;
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static double** Cl = NULL;
  static double* lnell = NULL;
  static int cache_limber = -1; // limber flag the cached w_vec was built with
  static uint64_t cache_ggdd = UINT64_MAX; // low-rank DD settings the cached
                                // w_vec was built with, packed flag/nrank/
                                // lmax (see below); the all-ones sentinel
                                // never equals a packed value
  static double cache_tol = -1.0; // early-exit tolerance the cached w_vec
                                  // was built with (-1 = none yet; a valid
                                  // tolerance is >= 0)

  if (0 == Ntable.Ntheta) {
    log_fatal("Ntable.Ntheta not initialized");
    exit(1);
  }

  const int NSIZE = tomo.clustering_Npowerspectra;
  if (NSIZE <= 0) {
    log_fatal("wgg requested but tomo.clustering_Npowerspectra = %d", NSIZE);
    exit(1);
  }
  // tomo.clustering_Npowerspectra is a derived count that only
  // init_ntomo_powerspectra refreshes. The rows below are sized by that
  // pair count, while the non-Limber core writes one row per lens bin:
  // after a lens-bin change without the recount the two disagree, and
  // the core would write rows these tables never allocated
  if (NSIZE != redshift.clustering_nbin) {
    log_fatal("tomo.clustering_Npowerspectra = %d != clustering_nbin = %d: "
              "call init_ntomo_powerspectra after changing the lens bins",
              NSIZE, redshift.clustering_nbin);
    exit(1);
  }

  // one row per clustering pair: cache[6] holds the pair count of the tables
  if (NULL == Pl || 
      NULL == w_vec || 
      NULL == Cl || 
      fdiff2(cache[3], Ntable.random) ||
      cache[6] != (uint64_t) NSIZE)
  {
    const int lmin = 1;

    if (lnell != NULL) {
      free(lnell);
    }
    lnell = (double*) malloc1d(Ntable.LMAX + 1);
    for (int l = 1; l <= Ntable.LMAX; l++) {
      lnell[l] = log((double) l);
    }

    if (Pl != NULL) {
      free(Pl);
    }
    Pl = (double**) malloc2d(Ntable.Ntheta, Ntable.LMAX);
    if (w_vec != NULL) {
      free(w_vec);
    }
    w_vec = (double*) calloc1d(NSIZE*Ntable.Ntheta);

    double*** P = (double***) malloc3d(2, Ntable.Ntheta, Ntable.LMAX + 1);
    double** Pmin  = P[0]; double** Pmax  = P[1];

    double xmin[Ntable.Ntheta];
    double xmax[Ntable.Ntheta];
    for (int i=0; i<Ntable.Ntheta; i ++)
    { // Cocoa: dont thread (init of static variables inside set_bin_average)
      bin_avg r = set_bin_average(i,0);
      xmin[i] = r.xmin;
      xmax[i] = r.xmax;
    }

    #pragma omp parallel for collapse(2) schedule(static)
    for (int i=0; i<Ntable.Ntheta; i++) {
      for (int l=0; l<(Ntable.LMAX+1); l++) {
        bin_avg r = set_bin_average(i,l);
        Pmin[i][l] = r.Pmin;
        Pmax[i][l] = r.Pmax;
      }
    }

    for (int i=0; i<Ntable.Ntheta; i++) {
      for (int l=0; l<lmin; l++) {
        Pl[i][l] = 0.0;
      }
    }
    // -----------------------------------------------------------------------
    // Bin-averaged Hankel transform kernel Pl for w(theta) (galaxy clustering).
    //
    // MOTIVATION:
    //   The galaxy clustering correlation function is:
    //     w(theta) = sum_l (2l+1)/(4*pi) * C_l^gg * P_l(cos(theta))
    //   where P_l(x) is the ordinary Legendre polynomial (spin-0 x spin-0,
    //   no 1/[l(l+1)] prefactor unlike the shear probes).
    //
    //   Bin-averaging over [theta_min, theta_max]:
    //
    //     Pbar(i,l) = 1/(xmin - xmax) * integral_{xmax}^{xmin} P_l(x) dx
    //
    // ANALYTIC BIN INTEGRATION:
    //   The Legendre recurrence relation gives a closed-form antiderivative:
    //
    //     integral P_l(x) dx = [P_{l+1}(x) - P_{l-1}(x)] / (2l+1)
    //
    //   The averaged polynomial is the difference at the two bin edges:
    //
    //     Pbar(i,l) = [ P_{l+1}(xmin) - P_{l+1}(xmax)
    //                   - P_{l-1}(xmin) + P_{l-1}(xmax) ]
    //                 / [(2l+1) * (xmin - xmax)]
    //
    //   The stored kernel also carries the (2l+1)/(4*pi) prefactor of the
    //   Legendre expansion, so the header sum w(theta_i) = sum_l Pl(i,l)
    //   * C_l needs no further factor:
    //
    //     Pl(i,l) = (2l+1)/(4*pi) * Pbar(i,l)
    //             = [ P_{l+1}(xmin) - P_{l+1}(xmax)
    //                 - P_{l-1}(xmin) + P_{l-1}(xmax) ]
    //               / [4*pi * (xmin - xmax)]
    //
    //   The (2l+1) from the antiderivative cancels against the expansion
    //   prefactor, leaving just 1/(4*pi) as the overall normalization.
    //
    // NOTATION:
    //   Pmin[i][l] = P_l(xmin[i])       Pmax[i][l] = P_l(xmax[i])
    //   xmin[i] = cos(theta_min)        xmax[i] = cos(theta_max)
    //   (xmin - xmax) in denominator = bin width in cos(theta), positive
    // -----------------------------------------------------------------------
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i=0; i<Ntable.Ntheta; i++) {
      for (int l=lmin; l<Ntable.LMAX; l++) { 
        const double tmp = (1.0/(xmin[i] - xmax[i]))*(1. / (4.0 * M_PI));
        Pl[i][l] = tmp*(Pmin[i][l + 1] - Pmax[i][l + 1] 
                        - Pmin[i][l - 1] + Pmax[i][l - 1]);
      }
    }

    free(P);

    if (Cl != NULL) {
      free(Cl);
    }
    Cl = (double**) malloc2d(NSIZE, Ntable.LMAX);
  }

  // the low-rank DD settings, packed collision-free into one 64-bit
  // key: a flip of the flag or either knob must invalidate the cached
  // w_vec, and the round-trip test (flag on, then off, in one process)
  // must get the FKEM vector back bitwise. Disjoint bit fields, not
  // decimal multipliers: lmax may reach Ntable.LMAX (~1e5, far past a
  // 1000-wide decimal slot), so decimal packing would alias settings -
  // (nrank 9, lmax 1000) and (nrank 8, lmax 2000) pack identically -
  // and silently serve an out-of-date data vector; lmax < 2^24 and
  // nrank < 2^16 can never cross their fields. The nonlinear Kaiser
  // flag takes its own bit above them.
  const uint64_t ggdd = ((uint64_t) use_nonlinear_kaiser_GG << 48) |
                        ((uint64_t) use_lowrank_DD_GG << 40) |
                        ((uint64_t) lowrank_DD_GG_nrank << 24) |
                        (uint64_t) lowrank_DD_GG_lmax;

  if (fdiff2(cache[0], cosmology.random) ||
      fdiff2(cache[1], nuisance.random_photoz_clustering) ||
      fdiff2(cache[2], redshift.random_clustering) ||
      fdiff2(cache[3], Ntable.random) ||
      fdiff2(cache[4], nuisance.random_galaxy_bias) ||
      // redshift.random_shear: with magnification bias on, amax_lens
      // (redshift_spline.c) ends the lens range at the source z_min,
      // so a new source n(z) alone moves these integrals
      fdiff2(cache[5], redshift.random_shear) ||
      cache_limber != limber ||
      cache_ggdd != ggdd ||
      // the early-exit tolerance by value: setting it and setting it
      // back must rebuild w_vec both times (init_nonlimber_tolerance)
      cache_tol != nonlimber_tolerance_gg() ||
      cache[6] != (uint64_t) NSIZE)
  {
    const int lmin = 1;
    for (int i=0; i<NSIZE; i++) {
      for (int l=0; l<lmin; l++) {
        Cl[i][l] = 0.0;
      }
    }               
    (void) C_gg_tomo_limber((double) limits.LMIN_tab + 1, 0, 0); // init static vars
    if (1 == limber) {
      C_gg_tomo_limber_nointerp_batch(lmin, limits.LMIN_tab, NSIZE, Cl);
      #pragma omp parallel for schedule(static)
      for (int nz = 0; nz < NSIZE; nz++) {
        C_gg_tomo_limber_fill(nz, limits.LMIN_tab, Ntable.LMAX, lnell, Cl[nz]);
      }
    }
    else {
      // Switch-to-Limber tolerance of the non-Limber gg path
      // (nonlimber_tolerance_gg(): 0.002 by default, divided above
      // accuracy boost 1; init_nonlimber_tolerance).
      // The per-bin early exit of C_cl_tomo hands the multipoles above
      // its switch point l_s to the Limber table while the exact C_l
      // still differs from Limber by up to the tolerance. That
      // difference is real beyond-Limber and RSD power (it scales as
      // the extended-Limber correction (chi0/sigma_chi)^2/(l + 0.5)^2
      // of each lens kernel, where chi0 is the comoving distance to
      // the center of the lens bin and sigma_chi the radial width of
      // its kernel), so the tolerance bounds a physical
      // modeling step at l_s, not a numerical one: at 0.01 the step
      // reaches 0.25-0.96% of C_l at l_s = 32-80 (lsst_y1) and
      // l_s = 32-112 (des_y3). The default 0.002 keeps the step at the
      // size of the residual the split itself leaves at l = 149, at
      // roughly twice the FFTLog cost of 0.01.
      //
      // l_s is a multiple of 16 that moves with the parameters, so a
      // finite-difference derivative whose stencil points straddle a
      // switch sees a step in the model. A tolerance of 0 disables the
      // switch: every bin is non-Limber up to the cap, which the Fisher
      // evaluations use.
      const double tolerance = nonlimber_tolerance_gg();
      if (1 == use_lowrank_DD_GG) {
        // the low-rank DD path, with its own cap: the
        // non-Limber C_l run up to lowrank_DD_GG_lmax, the Limber fill
        // from there (the setter guarantees lmax in [32, Ntable.LMAX],
        // above the interpolation table's first multipole LMIN_tab)
        C_cl_tomo_lowrank(Cl, tolerance);
        #pragma omp parallel for schedule(static)
        for (int nz=0; nz<NSIZE; nz++) { // LIMBER PART
          C_gg_tomo_limber_fill(nz, lowrank_DD_GG_lmax, Ntable.LMAX,
                                lnell, Cl[nz]);
        }
      }
      else {
        C_cl_tomo(Cl, tolerance);
        #pragma omp parallel for schedule(static)
        for (int nz=0; nz<NSIZE; nz++) { // LIMBER PART
          C_gg_tomo_limber_fill(nz, limits.LMAX_NOLIMBER, Ntable.LMAX,
                                lnell, Cl[nz]);
        }
      }
    }
    legendre_sums(NSIZE, Ntable.Ntheta, lmin, Ntable.LMAX, Pl, Cl, w_vec);
    cache[0] = cosmology.random;
    cache[1] = nuisance.random_photoz_clustering;
    cache[2] = redshift.random_clustering;
    cache[3] = Ntable.random;
    cache[4] = nuisance.random_galaxy_bias;
    cache[5] = redshift.random_shear;
    cache[6] = (uint64_t) NSIZE;
    cache_limber = limber;
    cache_ggdd = ggdd;
    cache_tol = nonlimber_tolerance_gg();
  }

  if (nt < 0 || nt > Ntable.Ntheta - 1) {
    log_fatal("error in selecting bin number nt = %d (max %d)", nt, Ntable.Ntheta);
    exit(1); 
  }
  if (ni < 0 || 
      ni > redshift.clustering_nbin - 1 || 
      nj < 0 || 
      nj > redshift.clustering_nbin - 1)
  {
    log_fatal("error in selecting bin number (ni,nj) = [%d,%d]",ni,nj); exit(1);
  }
  if (ni != nj) {
    log_fatal("ni != nj tomography not supported"); exit(1);
  }
  const int q = ni * Ntable.Ntheta + nt;
  if (q  < 0 || q > NSIZE*Ntable.Ntheta - 1) {
    log_fatal("internal logic error in selecting bin number");
    exit(1);
  }  
  return w_vec[q];
}

// ---------------------------------------------------------------------------
// Galaxy-CMB lensing real-space two-point correlation function with
// bin-averaged Hankel transform.
//
// Computes the cross-correlation between the galaxy density field and the
// CMB convergence map by summing C_l^gk against a bin-averaged Legendre
// polynomial kernel (same kernel as w_gg - spin-0 x spin-0):
//
//   w_gk(theta_i) = sum_l Pl(i,l) * C_l^gk
//
// The C_l array is filled in two stages:
//   1. Low-ell (l = 1..LMIN_tab-1): batch quadrature via
//      C_gk_tomo_limber_nointerp_batch
//   2. High-ell (l = LMIN_tab..LMAX-1): interpolation of the cached
//      log-spaced table via C_gk_tomo_limber_fill (AVX2 gather)
// and then multiplied by the CMB filter cmbf[l] = beam_cmb(l), times
// w_pixel(l) when cmb.healpixwin_ncls > 0.
//
// No intrinsic alignment contribution: neither field is a galaxy shape
// (galaxy density x CMB convergence). One lens bin index only (no source
// bin - the CMB is a single source plane).
//
// Cache invalidation:
// recomputes when cosmology, clustering photo-z,
// clustering redshift distribution, Ntable, galaxy bias, the source
// n(z) (with magnification it sets the lens range), or the CMB
// configuration (cmb.random) change.
//
// Parameters:
//   nt     - angular bin index (0..Ntable.Ntheta-1)
//   ni     - lens redshift bin
//   limber - 1 for full Limber (only supported option; 0 exits with error)
//
// Returns:
//   w_gk(theta_nt) for lens bin ni
// ---------------------------------------------------------------------------
double w_gk_tomo(
    const int nt,     // angular bin index (0..Ntheta-1)
    const int ni,     // lens redshift bin
    const int limber  // 1 = Limber (required), 0 = not implemented
  )
{
  static double** Pl = NULL;
  static double* w_vec = NULL;
  static double** Cl = NULL; 
  static double* cmbf = NULL; // CMB filter
  static double* lnell = NULL;
  static uint64_t cache[MAX_SIZE_ARRAYS];
  
  if (0 == Ntable.Ntheta) {
    log_fatal("Ntable.Ntheta not initialized");
    exit(1);
  }

  const int NSIZE = redshift.clustering_nbin;
  if (NSIZE <= 0) {
    log_fatal("wgk requested but redshift.clustering_nbin = %d", NSIZE);
    exit(1);
  }

  // one row per lens bin: cache[7] holds the bin count of the tables
  if (NULL == Pl ||
      NULL == w_vec || 
      NULL == Cl || 
      fdiff2(cache[3], Ntable.random) ||
      cache[7] != (uint64_t) NSIZE)
  {
    if (Pl != NULL) free(Pl);
    Pl = (double**) malloc2d(Ntable.Ntheta, Ntable.LMAX);

    if (w_vec != NULL) free(w_vec);
    w_vec = calloc1d(NSIZE*Ntable.Ntheta);

    if (cmbf != NULL) free(cmbf);
    cmbf = (double*) malloc1d(Ntable.LMAX); // CMB filter

    if (lnell != NULL) {
      free(lnell);
    }
    lnell = (double*) malloc1d(Ntable.LMAX + 1);
    for (int l = 1; l <= Ntable.LMAX; l++) {
      lnell[l] = log((double) l);
    }

    double*** P = (double***) malloc3d(2, Ntable.Ntheta, Ntable.LMAX+1);
    double** Pmin  = P[0]; double** Pmax  = P[1];

    double xmin[Ntable.Ntheta];
    double xmax[Ntable.Ntheta];
    for (int i=0; i<Ntable.Ntheta; i++)
    { // Cocoa: dont thread (init of static variables inside set_bin_average)
      bin_avg r = set_bin_average(i,0);
      xmin[i] = r.xmin;
      xmax[i] = r.xmax;
    }

    #pragma omp parallel for collapse(2) schedule(static)
    for (int i=0; i<Ntable.Ntheta; i++) {
      for (int l=0; l<(Ntable.LMAX+1); l++) {
        bin_avg r = set_bin_average(i,l);
        Pmin[i][l] = r.Pmin;
        Pmax[i][l] = r.Pmax;
      }
    }

    const int lmin = 1;
    for (int i=0; i<Ntable.Ntheta; i++) {
      for (int l=0; l<lmin; l++) {
        Pl[i][l] = 0.0;
      }
    }
    // -----------------------------------------------------------------------
    // Bin-averaged Hankel transform kernel Pl for w_gk(theta)
    // (galaxy-CMB lensing).
    //
    // MOTIVATION:
    //   Galaxy density and CMB convergence are both spin-0 fields, so the
    //   cross-correlation function has the same Legendre expansion as
    //   galaxy clustering:
    //     w_gk(theta) = sum_l (2l+1)/(4*pi) * C_l^gk * P_l(cos(theta))
    //   where P_l(x) is the ordinary Legendre polynomial (spin-0 x spin-0,
    //   no 1/[l(l+1)] spin factor). Only the C_l summed against differs
    //   (C_l^gk instead of C_l^gg).
    //
    //   Bin-averaging over [theta_min, theta_max]:
    //
    //     Pbar(i,l) = 1/(xmin - xmax) * integral_{xmax}^{xmin} P_l(x) dx
    //
    //   with x = cos(theta), so xmin = cos(theta_min), xmax = cos(theta_max)
    //   (set_bin_average's convention: the min/max names track the theta
    //   edges, so xmin > xmax numerically).
    //
    // ANALYTIC BIN INTEGRATION:
    //   The Legendre recurrence relation gives a closed-form antiderivative:
    //
    //     integral P_l(x) dx = [P_{l+1}(x) - P_{l-1}(x)] / (2l+1)
    //
    //   The averaged polynomial is the difference at the two bin edges:
    //
    //     Pbar(i,l) = [ P_{l+1}(xmin) - P_{l+1}(xmax)
    //                   - P_{l-1}(xmin) + P_{l-1}(xmax) ]
    //                 / [(2l+1) * (xmin - xmax)]
    //
    //   The stored kernel also carries the (2l+1)/(4*pi) prefactor of the
    //   Legendre expansion, so the header sum w(theta_i) = sum_l Pl(i,l)
    //   * C_l needs no further factor:
    //
    //     Pl(i,l) = (2l+1)/(4*pi) * Pbar(i,l)
    //             = [ P_{l+1}(xmin) - P_{l+1}(xmax)
    //                 - P_{l-1}(xmin) + P_{l-1}(xmax) ]
    //               / [4*pi * (xmin - xmax)]
    //
    //   The (2l+1) from the antiderivative cancels against the expansion
    //   prefactor, leaving just 1/(4*pi) as the overall normalization.
    //
    // NOTATION:
    //   Pmin[i][l] = P_l(xmin[i])       Pmax[i][l] = P_l(xmax[i])
    //   xmin[i] = cos(theta_min)        xmax[i] = cos(theta_max)
    //   (xmin - xmax) in denominator = bin width in cos(theta), positive
    // -----------------------------------------------------------------------
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i=0; i<Ntable.Ntheta; i++) {
      for (int l=lmin; l<Ntable.LMAX; l++) {
        const double tmp = (1.0/(xmin[i] - xmax[i]))*(1.0 / (4.0 * M_PI));
        Pl[i][l] = tmp*(Pmin[i][l + 1] - Pmax[i][l + 1] - Pmin[i][l - 1] + Pmax[i][l - 1]);
      }
    }
    free(P);

    if (Cl != NULL) {
      free(Cl);
    }
    Cl = (double**) malloc2d(NSIZE, Ntable.LMAX);
  }

  if (fdiff2(cache[0], cosmology.random) ||
      fdiff2(cache[1], nuisance.random_photoz_clustering) ||
      fdiff2(cache[2], redshift.random_clustering) ||
      fdiff2(cache[3], Ntable.random) ||
      fdiff2(cache[4], nuisance.random_galaxy_bias) ||
      fdiff2(cache[5], cmb.random) ||
      // redshift.random_shear: with magnification bias on, amax_lens
      // (redshift_spline.c) ends the lens range at the source z_min,
      // so a new source n(z) alone moves these integrals
      fdiff2(cache[6], redshift.random_shear) ||
      cache[7] != (uint64_t) NSIZE)
  { 
    #pragma omp parallel for
    for (int l=0; l<Ntable.LMAX; l++) {
      double f = beam_cmb(l);
      if (cmb.healpixwin_ncls > 0) {
        f *= w_pixel(l);
      }
      cmbf[l] = f;
    }
    const int lmin = 1;
    for (int i=0; i<NSIZE; i++) {
      for (int l=0; l<lmin; l++) {
        Cl[i][l] = 0.0;
      }
    } 
    (void) C_gk_tomo_limber((double) limits.LMIN_tab + 1, 0); // init static vars
    if (1 == limber) {
      C_gk_tomo_limber_nointerp_batch(lmin, limits.LMIN_tab, NSIZE, Cl);
      #pragma omp parallel for schedule(static)
      for (int nz=0; nz<NSIZE; nz++) {
        C_gk_tomo_limber_fill(nz, limits.LMIN_tab, Ntable.LMAX, lnell, Cl[nz]);
      }
      #pragma omp parallel for collapse(2) schedule(static)
      for (int nz=0; nz<NSIZE; nz++) {
        for (int l=lmin; l<Ntable.LMAX; l++) {
          Cl[nz][l] *= cmbf[l]; // multiply by CMB beam filter
        }
      }
    }
    else {
      log_fatal("NonLimber not implemented");
      exit(1);
    }
    legendre_sums(NSIZE, Ntable.Ntheta, lmin, Ntable.LMAX, Pl, Cl, w_vec);
    cache[0] = cosmology.random;
    cache[1] = nuisance.random_photoz_clustering;
    cache[2] = redshift.random_clustering;
    cache[3] = Ntable.random;
    cache[4] = nuisance.random_galaxy_bias;
    cache[5] = cmb.random;
    cache[6] = redshift.random_shear;
    cache[7] = (uint64_t) NSIZE;
  }
  if (ni < 0 || ni > redshift.clustering_nbin-1) {
    log_fatal("error in selecting bin number ni = %d (max %d)", ni, redshift.clustering_nbin);
    exit(1); 
  }
  if (nt < 0 || nt > Ntable.Ntheta - 1) {
    log_fatal("error in selecting bin number nt = %d (max %d)", nt, Ntable.Ntheta);
    exit(1); 
  }
  const int q = ni * Ntable.Ntheta + nt;
  if (q < 0 || q > NSIZE*Ntable.Ntheta - 1) {
    log_fatal("internal logic error in selecting bin number");
    exit(1);
  }
  return w_vec[q];
}

// ---------------------------------------------------------------------------
// CMB lensing-shear real-space two-point correlation function with
// bin-averaged Hankel transform.
//
// Computes the cross-correlation between the CMB convergence map and the
// shear field by summing C_l^ks against a bin-averaged Legendre polynomial
// kernel (same spin-2 kernel as gamma_t):
//
//   w_ks(theta_i) = sum_l Pl(i,l) * C_l^ks
//
// The C_l array is filled in two stages:
//   1. Low-ell (l = 1..LMIN_tab-1): batch quadrature via
//      C_ks_tomo_limber_nointerp_batch
//   2. High-ell (l = LMIN_tab..LMAX-1): interpolation of the cached
//      log-spaced table via C_ks_tomo_limber_fill (AVX2 gather)
// and then multiplied by the CMB filter cmbf[l] = beam_cmb(l), times
// w_pixel(l) when cmb.healpixwin_ncls > 0.
//
// Includes the NLA intrinsic alignment contribution (C1 * W_source x
// W_k_cmb). One source bin index only (the CMB is a single source plane).
//
// Cache invalidation:
// recomputes when cosmology, shear photo-z, IA,
// shear redshift distribution, Ntable, or the CMB configuration
// (cmb.random) change.
//
// Parameters:
//   nt     - angular bin index (0..Ntable.Ntheta-1)
//   ni     - source redshift bin
//   limber - 1 for full Limber (only supported option; 0 exits with error)
//
// Returns:
//   w_ks(theta_nt) for source bin ni
// ---------------------------------------------------------------------------
double w_ks_tomo(
    const int nt,     // angular bin index (0..Ntheta-1)
    const int ni,     // source redshift bin
    const int limber  // 1 = Limber (required), 0 = not implemented
  )
{
  static double** Pl = NULL;
  static double* w_vec = NULL;
  static double** Cl = NULL; 
  static double* cmbf = NULL; // CMB filter
  static double* lnell = NULL;
  static uint64_t cache[MAX_SIZE_ARRAYS];
  
  if (0 == Ntable.Ntheta) {
    log_fatal("Ntable.Ntheta not initialized"); exit(1);
  }

  const int NSIZE = redshift.shear_nbin;
  if (NSIZE <= 0) {
    log_fatal("wks requested but redshift.shear_nbin = %d", NSIZE);
    exit(1);
  }

  // one row per source bin: cache[6] holds the bin count of the tables
  if (Pl == NULL || 
      w_vec == NULL || 
      NULL == Cl || 
      fdiff2(cache[4], Ntable.random) ||
      cache[6] != (uint64_t) NSIZE)
  {
    if (Pl != NULL) free(Pl);
    Pl = (double**) malloc2d(Ntable.Ntheta, Ntable.LMAX);

    if (w_vec != NULL) free(w_vec);
    w_vec = calloc1d(NSIZE*Ntable.Ntheta);

    if (cmbf != NULL) free(cmbf);
    cmbf = (double*) malloc1d(Ntable.LMAX); // CMB filter

    if (lnell != NULL) {
      free(lnell);
    }
    lnell = (double*) malloc1d(Ntable.LMAX + 1);
    for (int l = 1; l <= Ntable.LMAX; l++) {
      lnell[l] = log((double) l);
    }

    double*** P = (double***) malloc3d(2, Ntable.Ntheta, Ntable.LMAX + 1);
    double** Pmin  = P[0]; double** Pmax  = P[1];

    double xmin[Ntable.Ntheta];
    double xmax[Ntable.Ntheta];
    for (int i=0; i<Ntable.Ntheta; i++)
    { // Cocoa: dont thread (init of static variables inside set_bin_average)
      bin_avg r = set_bin_average(i,0);
      xmin[i] = r.xmin;
      xmax[i] = r.xmax;
    }

    #pragma omp parallel for collapse(2) schedule(static)
    for (int i=0; i<Ntable.Ntheta; i++) {
      for (int l=0; l<(Ntable.LMAX+1); l++) {
        bin_avg r = set_bin_average(i,l);
        Pmin[i][l] = r.Pmin;
        Pmax[i][l] = r.Pmax;
      }
    }

    const int lmin = 1;
    for (int i=0; i<Ntable.Ntheta; i++) {
      for (int l=0; l<lmin; l++) {
        Pl[i][l] = 0.0;
      }
    }

    // -----------------------------------------------------------------------
    // Bin-averaged Hankel transform kernel Pl for w_ks(theta)
    // (CMB lensing-shear).
    //
    // MOTIVATION:
    //   The CMB convergence (spin-0) crossed with the shear field (spin-2)
    //   uses the same harmonic expansion as galaxy-shear gamma_t(theta):
    //     w_ks(theta) = sum_l (2l+1)/(4*pi*l*(l+1)) * C_l^ks
    //                   * P_l^2(cos(theta))
    //   where P_l^2(x) is the associated Legendre polynomial of degree l,
    //   order 2; as in w_gammat_tomo, this kernel is (2l+1)/(4pi) d^l_{20}
    //   times sqrt((l-1)(l+2)/[l(l+1)]). The C_l^ks summed against it
    //   carries sqrt((l-1)l(l+1)(l+2))/(l+1/2)^2 on its source leg and
    //   l(l+1)/(l+1/2)^2 on its CMB leg (C_ks_tomo_limber_work): relative
    //   to the d^l_{20} sum, the code applies both shear factors.
    //   Only the C_l summed against differs (C_l^ks instead of C_l^gs).
    //
    //   Bin-averaging the kernel over [theta_min, theta_max]:
    //
    //     Pl(i,l) = 1/(xmin - xmax) * integral_{xmax}^{xmin} kernel_l(x) dx
    //
    //   with x = cos(theta), so xmin = cos(theta_min), xmax = cos(theta_max)
    //   (set_bin_average's convention: the min/max names track the theta
    //   edges, so xmin > xmax numerically).
    //
    // ANALYTIC BIN INTEGRATION:
    //   Same kernel and antiderivative as w_gammat_tomo (the derivation
    //   lives there: P_l^2 = (1-x^2) P_l'', reduced with Legendre's
    //   differential equation and integrated by parts):
    //
    //     integral P_l^2(x) dx = (l+2/(2l+1)) * P_{l-1}(x)
    //                          + (2-l) * x * P_l(x)
    //                          - 2/(2l+1) * P_{l+1}(x)
    //
    //   The bin-averaged kernel is the difference of these
    //   antiderivatives evaluated at the bin edges, divided by
    //   (xmin - xmax).
    //
    // NOTATION:
    //   Pmin[i][l] = P_l(xmin[i])       Pmax[i][l] = P_l(xmax[i])
    //   xmin[i] = cos(theta_min)        xmax[i] = cos(theta_max)
    //   (xmin - xmax) in denominator = bin width in cos(theta), positive
    //
    // PREFACTOR:
    //   (2l+1) / (4*pi*l*(l+1))
    //   = [(2l+1)/(4*pi)] * [1/(l*(l+1))]
    //     ~~~~~~~~~~~~~~~~   ~~~~~~~~~~~~~~
    //     Legendre norm       1/[l(l+1)] (see MOTIVATION)
    // -----------------------------------------------------------------------
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i=0; i<Ntable.Ntheta; i++) {
      for (int l=lmin; l<Ntable.LMAX; l++) {
        Pl[i][l] = (2.*l+1)/(4.*M_PI*l*(l+1)*(xmin[i]-xmax[i]))
          *((l+2./(2*l+1.))*(Pmin[i][l-1]-Pmax[i][l-1])
          +(2-l)*(xmin[i]*Pmin[i][l]-xmax[i]*Pmax[i][l])
          -2./(2*l+1.)*(Pmin[i][l+1]-Pmax[i][l+1]));
      }
    }
    free(P);
    if (Cl != NULL) {
      free(Cl);
    }
    Cl = (double**) malloc2d(NSIZE, Ntable.LMAX);
  }

  if (fdiff2(cache[0], cosmology.random) ||
      fdiff2(cache[1], nuisance.random_photoz_shear) ||
      fdiff2(cache[2], nuisance.random_ia) ||
      fdiff2(cache[3], redshift.random_shear) || 
      fdiff2(cache[4], Ntable.random) ||
      fdiff2(cache[5], cmb.random) ||
      cache[6] != (uint64_t) NSIZE)
  {
    #pragma omp parallel for
    for (int l=0; l<Ntable.LMAX; l++) {
      double f = beam_cmb(l);
      if (cmb.healpixwin_ncls > 0) {
        f *= w_pixel(l);
      }
      cmbf[l] = f;
    }
    const int lmin = 1;
    for (int i=0; i<NSIZE; i++) {
      for (int l=0; l<lmin; l++) {
        Cl[i][l] = 0.0;
      }
    } 
    (void) C_ks_tomo_limber((double) limits.LMIN_tab + 1, 0); // init static vars
    if (1 == limber) {
      C_ks_tomo_limber_nointerp_batch(lmin, limits.LMIN_tab, NSIZE, Cl);
      #pragma omp parallel for schedule(static)
      for (int nz=0; nz<NSIZE; nz++) {
        C_ks_tomo_limber_fill(nz, limits.LMIN_tab, Ntable.LMAX, lnell, Cl[nz]);
      }
      #pragma omp parallel for collapse(2) schedule(static)
      for (int nz=0; nz<NSIZE; nz++) {
        for (int l=lmin; l<Ntable.LMAX; l++) {
          Cl[nz][l] *= cmbf[l]; // multiply by CMB beam filter
        }
      }
    }
    else {
      log_fatal("NonLimber not implemented");
      exit(1);
    }
    legendre_sums(NSIZE, Ntable.Ntheta, lmin, Ntable.LMAX, Pl, Cl, w_vec);
    cache[0] = cosmology.random;
    cache[1] = nuisance.random_photoz_shear;
    cache[2] = nuisance.random_ia;
    cache[3] = redshift.random_shear; 
    cache[4] = Ntable.random;
    cache[5] = cmb.random;
    cache[6] = (uint64_t) NSIZE;
  }
  if (nt < 0 || nt > Ntable.Ntheta - 1) {
    log_fatal("error in selecting bin number nt = %d (max %d)", nt, Ntable.Ntheta);
    exit(1); 
  }
  if (ni < 0 || ni > redshift.shear_nbin - 1) {
    log_fatal("error in selecting bin number ni = %d (max %d)", ni, redshift.shear_nbin);
    exit(1);
  }
  const int q = ni * Ntable.Ntheta + nt;
  if (q  < 0 || q > NSIZE*Ntable.Ntheta - 1) {
    log_fatal("internal logic error in selecting bin number");
    exit(1);
  }  
  return w_vec[q];
}

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// Limber Approximation (Angular Power Spectrum)
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
//  create_cosmo_nodes once: chi, G, f_K, hoverh0 at all quadrature nodes
//                           These are independent of ell and tomo bins.
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Precomputed cosmological quantities at Gauss-Legendre quadrature nodes.
//
// The Limber integral for angular power spectra is evaluated as a weighted
// sum over quadrature points in scale factor a. Each point requires several
// expensive cosmological functions (comoving distance, growth factor,
// Hubble rate). Since these depend only on a (not on multipole l or
// tomographic bin), they can be computed once and reused across all
// (ell, bin-pair) combinations.
//
// This is the core data structure enabling the loop-inversion optimization
// of the Limber _work engines (ss, gs, gg, gk, ks): instead of recomputing
// chi(a), D(a), H(a)/H0 inside every per-ell integrand call, the engines
// evaluate them once at all quadrature nodes and pass flat arrays to the
// vectorized inner loops.
//
// Memory layout: data[CN_NPARAMS][npts], one malloc2d block (each row
// is padded to a 64-byte cache-line boundary, so consecutive rows are
// not strictly back to back).
// ---------------------------------------------------------------------------
typedef struct {
  int npts;       // number of Gauss-Legendre quadrature points (= w->n;
                  // 2 w->n for a lens bin split by create_cosmo_nodes_lens)
  double** data;  // data[param][p]: cosmological quantities at each node
} cosmo_nodes;

// ---------------------------------------------------------------------------
// Column indices into cosmo_nodes.data[param][p].
// CN_NPARAMS is not a real parameter - it exploits enum auto-increment to
// give the total number of columns, used to size the malloc2d allocation.
// ---------------------------------------------------------------------------
enum {
  CN_A = 0,     // scale factor a (quadrature abscissa in [amin, amax])
  CN_WT,        // Gauss-Legendre quadrature weight
  CN_FK,        // comoving distance chi(a) (= f_K for flat cosmology)
  CN_GROWFAC,   // linear growth factor D(a) = growfac(a)
  CN_HOVERH0,   // H(a)/H0 computed via hoverh0v2(a, dchi/da)
  CN_DCHIDA,    // dchi/da from chi_all(a) - used in the Limber prefactor dchi/da / fK^2
  CN_NPARAMS    // total number of columns (auto-set by enum)
};

// ---------------------------------------------------------------------------
// Create cosmo_nodes by evaluating cosmological functions at all Gauss-Legendre
// quadrature points in the scale factor range [amin, amax].
//
// The quadrature points and weights come from the GSL fixed-order table w,
// which is shared with the Limber integration routines. The number of points
// is set by the caller in two steps: the yaml integration_accuracy
// (Ntable.high_def_integration) picks a base order from the probe's
// ladder, and the probe's multiplier (Ntable.integration_accuracy_ss,
// _gs, _gg, ...) scales it (malloc_gslint_glfixed_scaled). Both refine
// the integral while keeping its physical support [amin, amax] fixed.
//
// Thread safety: the loop over nodes runs single-threaded, so it safely
// performs the first (lazy) initialization of the static interpolation
// tables inside chi_all, growfac and hoverh0v2 when needed.
//
// Parameters:
//   amin - minimum scale factor (integration lower bound)
//   amax - maximum scale factor (integration upper bound)
//   w    - GSL Gauss-Legendre table (provides nodes and weights)
//
// Returns:
//   a cosmo_nodes whose data[CN_NPARAMS][npts] is filled at every node;
//   the caller releases it with free_cosmo_nodes
// ---------------------------------------------------------------------------
cosmo_nodes create_cosmo_nodes(
    const double amin,                      // minimum scale factor (integration lower bound)
    const double amax,                      // maximum scale factor (integration upper bound)
    const gsl_integration_glfixed_table* w  // GSL Gauss-Legendre table (provides nodes and weights)
  )
{
  cosmo_nodes cn;
  cn.npts = (int) w->n;
  cn.data = (double**) malloc2d(CN_NPARAMS, cn.npts);

  for (int p = 0; p < cn.npts; p++) {
    gsl_integration_glfixed_point(amin, 
                                  amax, 
                                  p, 
                                  &cn.data[CN_A][p], 
                                  &cn.data[CN_WT][p], 
                                  w);
    const double a      = cn.data[CN_A][p];
    struct chis chidchi = chi_all(a);
    cn.data[CN_FK][p]   = chidchi.chi;
    cn.data[CN_GROWFAC][p] = growfac(a);
    cn.data[CN_HOVERH0][p] = hoverh0v2(a, chidchi.dchida);
    cn.data[CN_DCHIDA][p]  = chidchi.dchida;
  }
  return cn;
}

// ---------------------------------------------------------------------------
// Release the data block of a cosmo_nodes created by create_cosmo_nodes.
// The struct itself is caller-owned storage; only data is heap allocated
// (one malloc2d block, so a single free releases it).
//
// Parameters:
//   cn - the cosmo_nodes whose data block to release
//
// Returns:
//   nothing
// ---------------------------------------------------------------------------
void free_cosmo_nodes(cosmo_nodes* cn) {
  free(cn->data);
}

// ---------------------------------------------------------------------------
// Near edge (largest scale factor) of the photo-z padded n(z) support of
// lens bin ni:
//
//   zmin = (zdist_zmin[ni] - zmean[ni]) * sigma_ni + zmean[ni]
//   a_nz = 1 / (1 + max(zmin - 2*|dz_ni|, 0.001))
//
// with sigma_ni = nuisance.photoz[1][1][ni] (stretch) and
// dz_ni = nuisance.photoz[1][0][ni] (shift): the stretched table edge,
// padded by one |dz_ni| for either sign of the shift and one more as
// margin. This is the bound amax_lens (redshift_spline.c) returns for a
// bin without magnification, written with the same operations in the
// same order, so the two are the same double: keep them in step. With
// magnification amax_lens moves past a_nz to the lower edge of the source
// sample, and a_nz stays the near edge of the padded lens n(z), the
// support of the density kernel W_gal.
//
// Parameters:
//   ni - lens tomographic bin index (0 .. clustering_nbin-1)
//
// Returns:
//   the largest scale factor of the bin's padded n(z) support
// ---------------------------------------------------------------------------
static double amax_lens_nz(const int ni)
{
  // the redshift floor of amax_lens: it keeps a < 1, where the kernels
  // are defined
  const double z_floor = 0.001;

  const double zmin =
    (redshift.clustering_zdist_z[RANGE_MIN][ni]
      - redshift.clustering_zdist_z[ZDIST_MEAN][ni])*nuisance.photoz[1][1][ni]
      + redshift.clustering_zdist_z[ZDIST_MEAN][ni];
  return 1. / (1 + fmax(zmin -2.*fabs(nuisance.photoz[1][0][ni]), z_floor));
}

// ---------------------------------------------------------------------------
// Gauss-Legendre nodes of lens bin ni on its Limber range [amin_lens(ni),
// amax_lens(ni)]: the nodes of the C_gs, C_gg and C_gk Limber integrals,
// and so of the Limber terms the non-Limber C_cl_tomo and C_gs_tomo
// subtract.
//
// Why the range is split. Without magnification the range is the bin's
// photo-z padded n(z) support, and one rule w covers it. With
// magnification (gbmag(0, ni) != 0) amax_lens widens the range down to the
// lower edge of the source sample, because the magnification kernel W_mag
// has support in front of the lens galaxies. One rule on the widened range
// spreads its nodes over the whole foreground and leaves fewer on the
// narrow density kernel W_gal: the density terms then depend on how far
// the range stretches, and b_mag = 0 against any b_mag != 0 changes the
// resolution of the density terms, not only the physics. The widened range
// is therefore split at a_nz = amax_lens_nz(ni), the near edge of the
// padded n(z) support, into two panels, each a full rule w on its own
// interval:
//
//   n(z) panel        [amin_lens, a_nz]: node for node the rule of the bin
//                     without magnification; every density term lives here
//   foreground panel  [a_nz, amax_lens]: in front of the padded n(z)
//                     support, where the magnification kernel carries the
//                     signal
//
// Each panel is a full copy of the probe's rule w, with the order that
// its integration_accuracy ladder and integration_accuracy_<probe>
// multiplier give. The resolution of the density kernel therefore does
// not depend on the extent of the foreground. This split is why the
// callers allocate w for up to two panels.
//
// Nodes 0 .. w->n - 1 are the n(z) panel and the rest the foreground (the
// layout of the cluster bins in cosmo2D_cluster.c). A Limber sum runs over
// all cn.npts nodes of its bin, so the consumers need only the count,
// which is larger for a bin with the foreground panel.
//
// One rule over the whole range (create_cosmo_nodes) remains when
//   - the bin has no magnification: amax_lens = a_nz, nothing to split,
//     and the nodes are bitwise those of the unsplit design;
//   - the foreground is empty: the source sample starts behind a_nz, so
//     amax_lens is the nearer bound;
//   - COSMO2D_LENS_SINGLE_RULE is defined: every bin, the reference for
//     debugging the split.
//
// Thread safety: call it outside parallel regions; like create_cosmo_nodes
// it performs the lazy initialization of chi_all, growfac and hoverh0v2.
//
// Parameters:
//   ni - lens tomographic bin index (0 .. clustering_nbin-1)
//   w  - Gauss-Legendre rule of each panel
//
// Returns:
//   a cosmo_nodes the caller releases with free_cosmo_nodes
// ---------------------------------------------------------------------------
static cosmo_nodes create_cosmo_nodes_lens(
    const int ni,                            // lens tomographic bin
    const gsl_integration_glfixed_table* w   // Gauss-Legendre rule per panel
  )
{
  // --- 1. THE LIMBER RANGE AND THE NEAR EDGE OF THE N(Z) SUPPORT ---
  const double amin = amin_lens(ni);
  const double amax = amax_lens(ni);
  const double a_nz = amax_lens_nz(ni);

  const int has_magnification = (gbmag(0.0, ni) != 0);
  const int has_foreground    = (a_nz < amax);
  const int has_nz_panel      = (amin < a_nz);

  int split = 0;
  if (has_magnification && has_foreground && has_nz_panel) {
    split = 1;
  }
#ifdef COSMO2D_LENS_SINGLE_RULE
  split = 0; // the reference: one rule on every bin
#endif

  if (0 == split) {
    return create_cosmo_nodes(amin, amax, w);
  }

  // --- 2. TWO PANELS, ONE RULE EACH, CONCATENATED (N(Z) PANEL FIRST) ---
  const int nodes_per_panel = (int) w->n;

  const double panel_lower[2] = {amin, a_nz};  // n(z) panel, foreground
  const double panel_upper[2] = {a_nz, amax};

  cosmo_nodes cn;
  cn.npts = 2*nodes_per_panel;
  cn.data = (double**) malloc2d(CN_NPARAMS, cn.npts);

  for (int panel = 0; panel < 2; panel++) {
    for (int q = 0; q < nodes_per_panel; q++) {
      const int p = panel*nodes_per_panel + q;

      // node q of the rule, mapped onto the panel's interval
      gsl_integration_glfixed_point(panel_lower[panel],
                                    panel_upper[panel],
                                    q,
                                    &cn.data[CN_A][p],
                                    &cn.data[CN_WT][p],
                                    w);

      // the cosmology at the node, as in create_cosmo_nodes
      const double a      = cn.data[CN_A][p];
      struct chis chidchi = chi_all(a);
      cn.data[CN_FK][p]      = chidchi.chi;
      cn.data[CN_GROWFAC][p] = growfac(a);
      cn.data[CN_HOVERH0][p] = hoverh0v2(a, chidchi.dchida);
      cn.data[CN_DCHIDA][p]  = chidchi.dchida;
    }
  }
  return cn;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// SS = SHEAR SHEAR
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// TATT shear-shear EE integrand core.
// Pure arithmetic on preloaded scalars for vectorization.
//
// Extends NLA with tidal torquing (C2), density weighting (bta) and
// one-loop IA kernels (tt, ta, ta_dE, mix). The structure is the
// expanded product
//   (WK1 - WS1*IA1) * (WK2 - WS2*IA2)
// with the linear piece IA_i = C1i*PK. In the terms beyond linear
// order the one-loop spectra stand in the place of PK - they are
// complete correlators, not factors that multiply PK: C1*bta picks
// the density-weighted kernels ta_dE and ta, 5*C2 the mixed kernels
// mixA+mixB and mixEE, and 25*C2*C2 the tidal-tidal kernel tt (the 5
// and 25 are explained below).
//
// Where the factors 5 and 25 come from: Blazek et al. 2019
// (arXiv:1708.09247) define the tidal-torquing amplitude as
//   C2 = 5 * A2 * Cbar1 * rho_crit * Omega_m^2 / (Omega_m,fid * D(z)^2)
// while IA_A2_Z1 (IA.c) returns A2 * Omega_m * c1rhocrit_ia / D^2: one
// power of Omega_m (the DES Y1 scaling of Troxel et al. 2018, noted by
// Blazek et al. 2019) and the 5 left out. The 5 is applied here instead,
// one per power of the quadratic field in each correlator: 5*C2 in the
// terms linear in C2, 25 = 5^2 in the C2*C2 (tt) term.
//
// Parameters:
//   PK     - P_delta(k, a): nonlinear matter power spectrum
//   WK1    - W_kappa(a, fK, n1): lensing convergence kernel, bin 1
//   WK2    - W_kappa(a, fK, n2): lensing convergence kernel, bin 2
//   WS1    - W_source(a, n1, h/h0): source distribution, bin 1
//   WS2    - W_source(a, n2, h/h0): source distribution, bin 2
//   C11    - IA_A1(a, D, n1): linear tidal alignment amplitude, bin 1
//   C12    - IA_A1(a, D, n2): linear tidal alignment amplitude, bin 2
//   C21    - IA_A2(a, D, n1): quadratic tidal alignment amplitude, bin 1
//   C22    - IA_A2(a, D, n2): quadratic tidal alignment amplitude, bin 2
//   bta1   - IA_BTA(a, D, n1): density weighting of tidal field, bin 1
//   bta2   - IA_BTA(a, D, n2): density weighting of tidal field, bin 2
//   tt     - g4 * P_tt(k): tidal-tidal one-loop kernel (FPTIA.tab[0])
//   ta_dE1 - g4 * P_ta_dE1(k): tidal-density E-mode kernel (FPTIA.tab[2])
//   ta_dE2 - g4 * P_ta_dE2(k): tidal-density E-mode kernel (FPTIA.tab[3])
//   ta     - g4 * P_ta(k): tidal-alignment one-loop kernel (FPTIA.tab[4])
//   mixA   - g4 * P_mixA(k): mixed A one-loop kernel (FPTIA.tab[6])
//   mixB   - g4 * P_mixB(k): mixed B one-loop kernel (FPTIA.tab[7])
//   mixEE  - g4 * P_mixEE(k): mixed EE one-loop kernel (FPTIA.tab[8])
//
// Returns:
//   the EE integrand value at one quadrature node (no dchida/fK^2
//   amplitude and no quadrature weight - the caller applies both)
// ---------------------------------------------------------------------------
static inline double int_for_C_ss_tomo_limber_tatt_EE_core(
    const double PK,     // P_delta(k, a): nonlinear matter power spectrum
    const double WK1,    // W_kappa(a, fK, n1): lensing convergence kernel, bin 1
    const double WK2,    // W_kappa(a, fK, n2): lensing convergence kernel, bin 2
    const double WS1,    // W_source(a, n1, h/h0): source distribution, bin 1
    const double WS2,    // W_source(a, n2, h/h0): source distribution, bin 2
    const double C11,    // IA_A1(a, D, n1): linear tidal alignment amplitude, bin 1
    const double C12,    // IA_A1(a, D, n2): linear tidal alignment amplitude, bin 2
    const double C21,    // IA_A2(a, D, n1): quadratic tidal alignment amplitude, bin 1
    const double C22,    // IA_A2(a, D, n2): quadratic tidal alignment amplitude, bin 2
    const double bta1,   // IA_BTA(a, D, n1): density weighting of tidal field, bin 1
    const double bta2,   // IA_BTA(a, D, n2): density weighting of tidal field, bin 2
    const double tt,     // g4 * P_tt(k): tidal-tidal one-loop kernel (FPTIA.tab[0])
    const double ta_dE1, // g4 * P_ta_dE1(k): tidal-density E-mode kernel (FPTIA.tab[2])
    const double ta_dE2, // g4 * P_ta_dE2(k): tidal-density E-mode kernel (FPTIA.tab[3])
    const double ta,     // g4 * P_ta(k): tidal-alignment one-loop kernel (FPTIA.tab[4])
    const double mixA,   // g4 * P_mixA(k): mixed A one-loop kernel (FPTIA.tab[6])
    const double mixB,   // g4 * P_mixB(k): mixed B one-loop kernel (FPTIA.tab[7])
    const double mixEE   // g4 * P_mixEE(k): mixed EE one-loop kernel (FPTIA.tab[8])
  ) // inline necessary for vectorization
{
  const double ans = WK1*WK2*PK 
              - WS1*WK2*(C11*PK + C11*bta1*(ta_dE1+ta_dE2) - 5*C21*(mixA+mixB))
              - WS2*WK1*(C12*PK + C12*bta2*(ta_dE1+ta_dE2) - 5*C22*(mixA+mixB))
              + WS1*WS2*(C11*C12*PK 
                         + C11*C12*(bta1*bta2*ta + (bta1+bta2)*(ta_dE1+ta_dE2))
                         - 5.*(C11*C22 + C12*C21)*(mixA+mixB)
                         - 5.*(C11*bta1*C22+C12*bta2*C21)*mixEE
                         + 25.*C21*C22*tt);
  return ans;
}

// ---------------------------------------------------------------------------
// TATT shear-shear BB integrand core.
// Pure arithmetic on preloaded scalars for vectorization.
//
// BB modes arise only from the IA terms quadratic in the fields (density
// weighting, bta, and tidal torquing, C2).
// There is no tree-level BB contribution, so WK does not appear:
//   BB = WS1*WS2 * (C11*C12*bta1*bta2*ta
//                    - 5*(C11*bta1*C22 + C12*bta2*C21)*mix
//                    + 25*C21*C22*tt)
// For NLA the one-loop kernels (tt, ta, mix) are zero, so BB = 0
// identically, whatever C2 and bta are.
// The 5/25 factors are the Blazek et al. 2019 C2 normalization, applied
// once per power of the quadratic field (see the EE core above).
//
// Parameters:
//   PK   - P_delta(k, a): NL MPS (unused but kept for API consistency)
//   WK1  - W_kappa(a, fK, n1): convergence kernel (unused, no tree level)
//   WK2  - W_kappa(a, fK, n2): convergence kernel (unused, no tree level)
//   WS1  - W_source(a, n1, h/h0): source distribution, bin 1
//   WS2  - W_source(a, n2, h/h0): source distribution, bin 2
//   C11  - IA_A1(a, D, n1): linear tidal alignment amplitude, bin 1
//   C12  - IA_A1(a, D, n2): linear tidal alignment amplitude, bin 2
//   C21  - IA_A2(a, D, n1): quadratic tidal alignment amplitude, bin 1
//   C22  - IA_A2(a, D, n2): quadratic tidal alignment amplitude, bin 2
//   bta1 - IA_BTA(a, D, n1): density weighting of tidal field, bin 1
//   bta2 - IA_BTA(a, D, n2): density weighting of tidal field, bin 2
//   tt   - g4 * P_tt_BB(k): tidal-tidal BB one-loop kernel (FPTIA.tab[1])
//   ta   - g4 * P_ta_BB(k): tidal-alignment BB kernel (FPTIA.tab[5])
//   mix  - g4 * P_mix_BB(k): mixed BB one-loop kernel (FPTIA.tab[9])
//
// Returns:
//   the BB integrand value at one quadrature node (no dchida/fK^2
//   amplitude and no quadrature weight - the caller applies both)
// ---------------------------------------------------------------------------
static inline double int_for_C_ss_tomo_limber_tatt_BB_core(
    const double PK,   // P_delta(k, a): NL MPS (unused but kept for API consistency)
    const double WK1,  // W_kappa(a, fK, n1): convergence kernel (unused, BB has no tree level)
    const double WK2,  // W_kappa(a, fK, n2): convergence kernel (unused, BB has no tree level)
    const double WS1,  // W_source(a, n1, h/h0): source distribution, bin 1
    const double WS2,  // W_source(a, n2, h/h0): source distribution, bin 2
    const double C11,  // IA_A1(a, D, n1): linear tidal alignment amplitude, bin 1
    const double C12,  // IA_A1(a, D, n2): linear tidal alignment amplitude, bin 2
    const double C21,  // IA_A2(a, D, n1): quadratic tidal alignment amplitude, bin 1
    const double C22,  // IA_A2(a, D, n2): quadratic tidal alignment amplitude, bin 2
    const double bta1, // IA_BTA(a, D, n1): density weighting of tidal field, bin 1
    const double bta2, // IA_BTA(a, D, n2): density weighting of tidal field, bin 2
    const double tt,   // g4 * P_tt_BB(k): tidal-tidal BB one-loop kernel (FPTIA.tab[1])
    const double ta,   // g4 * P_ta_BB(k): tidal-alignment BB one-loop kernel (FPTIA.tab[5])
    const double mix   // g4 * P_mix_BB(k): mixed BB one-loop kernel (FPTIA.tab[9])
  ) // inline necessary for vectorization 
{
  const double ans = WS1*WS2*(C11*C12*bta1*bta2*ta 
                       - 5.*(C11*bta1*C22+C12*bta2*C21)*mix 
                       + 25.*C21*C22*tt);
  return ans;
}

// ---------------------------------------------------------------------------
// Single-ell shear-shear C_l: a point diagnostic on the batch engine.
//
// Runs one C_ss_tomo_limber_nointerp_ells call at a single multipole and
// reads one entry, so it pays the whole-tomography batch cost per call
// (every enumerated Z1 <= Z2 pair is computed even though one number is
// returned). Never loop this over (l, ni, nj): call
// C_ss_tomo_limber_nointerp_ells once and index the result instead.
//
// Kept in the API as the exact per-multipole entry point a future
// non-Limber computation needs (the non-Limber pipelines evaluate the
// Limber part per integer multipole; C_cl_tomo and C_gs_tomo take it from
// their batch engines).
//
// Parameters:
//   l    - multipole moment
//   ni   - first source redshift bin index
//   nj   - second source redshift bin index
//   EE   - 1 for E-mode power spectrum, 0 for B-mode
//
// Returns:
//   C_l^EE (EE = 1) or C_l^BB (EE = 0) of the (ni, nj) pair with the full
//   Limber model (nonlinear P_delta, the configured IA model)
// ---------------------------------------------------------------------------
double C_ss_tomo_limber_nointerp(
    const double l,
    const int ni,
    const int nj,
    const int EE
  ) // slow (whole-tomography batch per call) - use the batch version
{
  if (ni < 0 || ni > redshift.shear_nbin -1 ||
      nj < 0 || nj > redshift.shear_nbin -1) {
    log_fatal("invalid bin input (ni, nj) = (%d, %d)", ni, nj); exit(1);
  }
  const int NSIZE = tomo.shear_Npowerspectra;
  double** tmp_EE = (double**) malloc2d(NSIZE, 1);
  double** tmp_BB = (double**) malloc2d(NSIZE, 1);
  const double ell = l;

  C_ss_tomo_limber_nointerp_ells(&ell, 1, NSIZE, tmp_EE, tmp_BB);

  // N_shear is symmetric in (ni, nj), so no bin ordering is needed
  const int nz = N_shear(ni, nj);
  const double res = (1 == EE) ? tmp_EE[nz][0] : tmp_BB[nz][0];
  free(tmp_EE);
  free(tmp_BB);
  return res;
}

// ---------------------------------------------------------------------------
// Core workhorse for all shear-shear C_l computations (both the interp table
// in C_ss_tomo_limber and the low-ell batch in C_ss_tomo_limber_nointerp_batch).
//
// Precomputes all expensive quantities (radial weights, IA amplitudes, matter
// power spectrum, TATT one-loop kernels) on a fixed grid of quadrature points,
// then evaluates the Limber integral for every (ell, tomo-pair) combination.
//
// The key optimization is the loop nesting: precompute all quadrature
// points, resolve the IA model once, then run a SIMD loop per ell. A
// per-ell scalar quadrature would re-evaluate every kernel and branch on
// the IA model inside the innermost loop; here the IA model branch sits
// outside, and the inner loop is pure arithmetic on contiguous arrays -
// vectorizable with AVX2.
//
// Memory layout:
//   WC[5][shear_nbin][npts]:  radial weight functions and IA amplitudes
//     WC[0] = W_kappa    (lensing convergence kernel)
//     WC[1] = W_source   (source galaxy distribution)
//     WC[2] = IA_A1      (linear tidal alignment amplitude, C1)
//     WC[3] = IA_A2      (quadratic tidal alignment amplitude, C2)
//     WC[4] = IA_BTA     (density weighting of tidal field)
//   KIA[11][nell][npts]:  power spectrum and one-loop IA kernels
//     KIA[0..9] = TATT one-loop kernels (see SS_IA_SRC mapping), zero for NLA
//     KIA[10]   = P_delta(k, a), the nonlinear matter power spectrum
//
// Cache invalidation:
// none here - every input arrives precomputed; the
// warm-up prelude initializes the lazily-built statics of the kernel and
// power-spectrum functions single-threaded before the parallel regions.
//
// Parameters:
//   cn     - precomputed cosmological quantities at quadrature nodes
//            (scale factor, comoving distance, growth factor, dchi/da, weights)
//   lx     - array of multipole values, length nell
//            (log-spaced for C_ss_tomo_limber, integer-spaced for batch)
//   nell   - number of multipole values
//   NSIZE  - number of tomographic shear power spectra (= shear_nbin*(shear_nbin+1)/2)
//   table  - output array [2][NSIZE][nell]: table[0] = EE, table[1] = BB
//
// Returns:
//   nothing; the result is written into table
// ---------------------------------------------------------------------------
static void C_ss_tomo_limber_work(
    const cosmo_nodes* cn,  // quadrature nodes with precomputed cosmo quantities
    const double* lx,       // multipole values (length nell)
    const int nell,         // number of multipole values
    const int NSIZE,        // number of tomo shear power spectra
    double*** table        // output [2][NSIZE][nell]: EE and BB
  )
{
  // -----------------------------------------------------------------------
  // Warm up all functions that lazily initialize internal static tables.
  // Must be called single-threaded before any parallel region touches them.
  // -----------------------------------------------------------------------
  // halo-model IA (include_halo_IA; Fortuna et al. 2021): the IA leg of
  // each source bin becomes f_rc(a) C1 P_delta f_2h + P_1h,dI and the
  // IA-IA term f_rc^2 C1 C1' P_delta f_2h + P_1h,II (halo.c readers)
  const int halo_ia = include_halo_IA;
  if (1 == halo_ia && nuisance.IA_MODEL == IA_MODEL_TATT) {
    log_fatal("include_halo_IA supports the NLA model only");
    exit(1);
  }
  // the 1-halo IA spectra (KHI) do not pass through the window's step
  if (1 == gg_kwin.active) {
    if (1 == halo_ia) {
      log_fatal("the k window of the scale cuts needs include_halo_IA = 0");
      exit(1);
    }
  }
  {
    const double a    = cn->data[CN_A][0];
    const double fK   = cn->data[CN_FK][0];
    const double hoh0 = cn->data[CN_HOVERH0][0];
    const double gf   = cn->data[CN_GROWFAC][0];
    const double ell  = lx[0] + 0.5;
    if (1 == halo_ia) {
      // halo.c builds its IA tables in its own OpenMP regions: trigger
      // them here, before this function's parallel regions
      (void) ia_f_red_central(a);
      (void) ia_p1h_dI(ell/fK, a);
      (void) ia_p1h_II(ell/fK, a);
    }
    (void) W_kappa(a, fK, 0);
    (void) W_source(a, 0, hoh0);
    (void) IA_A1_Z1(a, gf, 0);
    (void) IA_A2_Z1(a, gf, 0);
    (void) IA_BTA_Z1(a, gf, 0);
    (void) Pdelta(ell/fK, a);
    (void) Z1(0);
    (void) Z2(0);
    if (nuisance.IA_MODEL == IA_MODEL_TATT) {
      FPT_IA_tables();
    }
  }

  // -----------------------------------------------------------------------
  // Allocate precomputed arrays
  // -----------------------------------------------------------------------
  double*** WC = (double***) malloc3d(5, redshift.shear_nbin, cn->npts);
  double*** KIA = (double***) malloc3d(11, nell, cn->npts);
  zero3d(KIA, 11, nell, cn->npts);

  // halo IA at the nodes: KHI[0] = P_delta f_2h, KHI[1] = P_1h,dI,
  // KHI[2] = P_1h,II; FRC = f_rc(a)
  double*** KHI = NULL;
  double* FRC = NULL;
  if (1 == halo_ia) {
    KHI = (double***) malloc3d(3, nell, cn->npts);
    FRC = (double*) malloc1d(cn->npts);
  }

  double limTATT[3];
  if (nuisance.IA_MODEL == IA_MODEL_TATT) {
    FPT_IA_tables();
    limTATT[0] = log(FPTIA.krange[RANGE_MIN]);
    limTATT[1] = log(FPTIA.krange[RANGE_MAX]);
    limTATT[2] = (limTATT[1] - limTATT[0])/FPTIA.N;
  }
  // -----------------------------------------------------------------------
  // Precompute: radial weights per (bin, quadrature point) and
  //             P(k,a) + TATT kernels per (ell, quadrature point)
  // -----------------------------------------------------------------------
  // per-thread scratch of the batched P reads (Pdelta_at_a: one call per
  // node, the z half of the table read once per node instead of once per
  // multipole): KPN[2t] = the node's Limber wavenumbers, KPN[2t+1] = P
  double** KPN = (double**) malloc2d(2*omp_get_max_threads(), nell);
  #pragma omp parallel for schedule(static)
  for (int p = 0; p < cn->npts; p++) {
    const double a    = cn->data[CN_A][p];
    const double fK   = cn->data[CN_FK][p];
    const double hoh0 = cn->data[CN_HOVERH0][p];
    const double gf   = cn->data[CN_GROWFAC][p];
    const double g4   = gf*gf*gf*gf;
    for (int b = 0; b < redshift.shear_nbin; b++) {
      WC[0][b][p] = W_kappa(a, fK, b);
      WC[1][b][p] = W_source(a, b, hoh0);
      WC[2][b][p] = IA_A1_Z1(a, gf, b);
      WC[3][b][p] = IA_A2_Z1(a, gf, b);
      WC[4][b][p] = IA_BTA_Z1(a, gf, b);
    }
    double* restrict kn = KPN[2*omp_get_thread_num()];
    double* restrict pn = KPN[2*omp_get_thread_num() + 1];
    for (int i = 0; i<nell; i++) {
      kn[i] = (lx[i] + 0.5) / fK;
    }
    Pdelta_at_a(a, kn, nell, pn);
    for (int i = 0; i<nell; i++) {
      const double ell = lx[i] + 0.5;
      const double k = ell / fK;
      const double lnk = log(k);
      KIA[10][i][p] = pn[i];
      if (nuisance.IA_MODEL == IA_MODEL_TATT) {
        // Top-of-table clamp (the idiom of every FPTIA/FPTbias LERP
        // read in this file): the table spacing is limTATT[2] =
        // range/FPTIA.N, so the gated k range's top lies up to one
        // spacing beyond the last node and b can reach FPTIA.N. When
        // b+1 would step past the table, the read clamps to
        // idx = N - 2 with dr = 0: it returns the penultimate sample
        // tab[N - 2] (not the last node tab[N - 1]) instead of
        // indexing out of bounds.
        if (lnk >= limTATT[0] && lnk <= limTATT[1]) {
          const double r = (lnk - limTATT[0]) / limTATT[2];
          const int b = (int) floor(r);
          const double dr = (b+1 >= FPTIA.N) ? 0.0 : r - b;
          const int idx = (b+1 >= FPTIA.N) ? FPTIA.N - 2 : b;
          for (int m = 0; m < 10; m++) {
            KIA[m][i][p] = g4*LERP(FPTIA.tab[SS_IA_SRC[m]], idx, dr);
          }
        }
      }
    }
  }
  // -----------------------------------------------------------------------
  // The k window of the scale cuts (see gg_kwin): one step per (ell,
  // node) on every 3D spectrum of the integrand - P_delta (KIA[10]) and,
  // under TATT, the one-loop IA kernels (KIA[0..9]; zero under NLA). The
  // GG, GI and II terms all multiply these slots, so one step splits them
  // coherently. The threshold is always the node's own k_max/D(a): shear
  // has no non-Limber engine, so no core ever asks for the per-bin
  // threshold (gg_kwin.per_bin) here. In its own loop, so the precompute
  // above stays as it is without a window.
  // -----------------------------------------------------------------------
  if (1 == gg_kwin.active) {
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < nell; i++) {
      for (int p = 0; p < cn->npts; p++) {
        const double k = (lx[i] + 0.5) / cn->data[CN_FK][p];
        const double K = gg_kwin.kmax/cn->data[CN_GROWFAC][p];
        const double pass = gg_kwin_pass(k, K);
        for (int m = 0; m < 11; m++) {
          KIA[m][i][p] *= pass;
        }
      }
    }
  }
  // -----------------------------------------------------------------------
  // Precompute (halo-model IA only): its own loop nests, after P_delta is
  // in place, so the flag is tested once and the table reads thread over
  // every (node, ell) pair
  // -----------------------------------------------------------------------
  if (1 == halo_ia) {
    #pragma omp parallel for schedule(static)
    for (int p = 0; p < cn->npts; p++) {
      FRC[p] = ia_f_red_central(cn->data[CN_A][p]);
    }

    #pragma omp parallel for collapse(2) schedule(static)
    for (int p = 0; p < cn->npts; p++) {
      for (int i = 0; i < nell; i++) {
        const double a = cn->data[CN_A][p];
        const double k = (lx[i] + 0.5)/cn->data[CN_FK][p];

        KHI[0][i][p] = KIA[10][i][p]*ia_window_2h(k); // P_delta f_2h
        KHI[1][i][p] = ia_p1h_dI(k, a);               // satellites' dI
        KHI[2][i][p] = ia_p1h_II(k, a);               // satellites' II
      }
    }
  }

  // -----------------------------------------------------------------------
  // Main integration loop.
  // Always uses the TATT core function, which reduces identically to NLA
  // when the one-loop kernels KIA[0..9] are zero: every C2 and bta term
  // multiplies one of them, and they keep their zero3d initialization
  // unless the IA model is TATT.
  // This avoids the IA model switch inside the loop, so the SIMD reduction
  // over quadrature points (p) sees only pure arithmetic - no branches.
  // The row pointers are hoisted before the p-loop, so the p index
  // walks each row contiguously (vector loads instead of gathers).
  // restrict adds a separate promise: no store through one pointer
  // changes data read through another, so the compiler skips
  // conservative reload checks. On auto spectra (Z1NZ == Z2NZ) some
  // rows alias; that stays within the C99 restrict rules because the
  // aliased rows are const and only read.
  //
  // Ell prefactor (1812.05995 eqs 74-79): two spin-2 shear fields, each
  // carrying the curved-sky factor sqrt((l-1)*l*(l+1)*(l+2))/(l+0.5)^2,
  // so
  //   ell_pf = [sqrt((l-1)*l*(l+1)*(l+2))/(l+0.5)^2]^2
  //          = l*(l-1)*(l+1)*(l+2)/(l+0.5)^4
  // xi_pm_tomo's bin-averaged kernel applies a further (l-1)(l+2)/[l(l+1)]
  // relative to the d^l_{2,+/-2} sum (see the note there).
  // -----------------------------------------------------------------------
  #pragma omp parallel for collapse(2) schedule(static)
  for (int i = 0; i < nell; i++) {
    for (int k = 0; k < NSIZE; k++) {
      const int Z1NZ = Z1(k);
      const int Z2NZ = Z2(k);
      const double* restrict fK     = cn->data[CN_FK];
      const double* restrict dchida = cn->data[CN_DCHIDA];
      const double* restrict wt     = cn->data[CN_WT];
      const double* restrict PK     = KIA[10][i];
      const double* restrict WK1    = WC[0][Z1NZ];
      const double* restrict WK2    = WC[0][Z2NZ];
      const double* restrict WS1    = WC[1][Z1NZ];
      const double* restrict WS2    = WC[1][Z2NZ];
      const double* restrict C11    = WC[2][Z1NZ];
      const double* restrict C12    = WC[2][Z2NZ];
      const double* restrict C21    = WC[3][Z1NZ];
      const double* restrict C22    = WC[3][Z2NZ];
      const double* restrict bta1   = WC[4][Z1NZ];
      const double* restrict bta2   = WC[4][Z2NZ];
      const double* restrict tt     = KIA[0][i];
      const double* restrict ta_dE1 = KIA[1][i];
      const double* restrict ta_dE2 = KIA[2][i];
      const double* restrict ta     = KIA[3][i];
      const double* restrict mixA   = KIA[4][i];
      const double* restrict mixB   = KIA[5][i];
      const double* restrict mixEE  = KIA[6][i];
      const double* restrict ttbb   = KIA[7][i];
      const double* restrict tabb   = KIA[8][i];
      const double* restrict mixbb  = KIA[9][i];
      const double l = lx[i];
      const double ell = l + 0.5;
      const double ell4 = ell*ell*ell*ell;
      const double ell_pf = l*(l-1.)*(l+1.)*(l+2.)/ell4;
      double sEE = 0.0, sBB = 0.0;
      if (1 == halo_ia) {
        /* PHYSICAL DERIVATION & LOGIC FLOW (Fortuna et al. 2021)
           1. IA leg of bin j: f_rc C1_j P f_2h + P_1h,dI  (red centrals'
              NLA, windowed, plus the satellites' 1-halo term)
           2. EE = WK1 WK2 P - WS1 WK2 leg_1 - WS2 WK1 leg_2
                   + WS1 WS2 (f_rc^2 C1_1 C1_2 P f_2h + P_1h,II)
           3. BB = 0 (neither term sources B modes)                    */
        const double* restrict PKT  = KHI[0][i];
        const double* restrict P1DI = KHI[1][i];
        const double* restrict P1II = KHI[2][i];
        const double* restrict frc  = FRC;
        #pragma omp simd reduction(+:sEE)
        for (int p = 0; p < cn->npts; p++) {
          const double amp  = (dchida[p]/(fK[p]*fK[p]))*ell_pf;
          const double leg1 = frc[p]*C11[p]*PKT[p] + P1DI[p];
          const double leg2 = frc[p]*C12[p]*PKT[p] + P1DI[p];
          const double ii   = frc[p]*frc[p]*C11[p]*C12[p]*PKT[p] + P1II[p];
          const double ee   = WK1[p]*WK2[p]*PK[p]
                              - WS1[p]*WK2[p]*leg1
                              - WS2[p]*WK1[p]*leg2
                              + WS1[p]*WS2[p]*ii;
          sEE += ee*amp*wt[p];
        }
        table[0][k][i] = sEE;
        table[1][k][i] = 0.0;
        continue;
      }
      #pragma omp simd reduction(+:sEE, sBB)
      for (int p = 0; p < cn->npts; p++) {
        const double amp = (dchida[p]/(fK[p]*fK[p]))*ell_pf;
        sEE += int_for_C_ss_tomo_limber_tatt_EE_core(
                 PK[p],WK1[p],WK2[p],WS1[p],WS2[p],
                 C11[p],C12[p],C21[p],C22[p],bta1[p],bta2[p],
                 tt[p],ta_dE1[p],ta_dE2[p],ta[p],
                 mixA[p],mixB[p],mixEE[p]) * amp * wt[p];
        sBB += int_for_C_ss_tomo_limber_tatt_BB_core(
                 PK[p],WK1[p],WK2[p],WS1[p],WS2[p],
                 C11[p],C12[p],C21[p],C22[p],bta1[p],bta2[p],
                 ttbb[p],tabb[p],mixbb[p]) * amp * wt[p];
      }
      table[0][k][i] = sEE;
      table[1][k][i] = sBB;
    }
  }
  free(WC);
  free(KIA);
  free(KPN);
  if (KHI != NULL) {
    free(KHI);
    free(FRC);
  }
}

// ---------------------------------------------------------------------------
// Batch computation of shear-shear C_l at arbitrary multipole values.
//
// Unlike C_ss_tomo_limber_nointerp_batch (which takes a contiguous integer
// range lmin..lmax-1 and writes into Cl[k][l] indexed by multipole), this
// version takes an arbitrary array of ell values and writes results into
// output arrays indexed 0..nell-1: entry i belongs to ells[i], with no
// multipole-to-index correspondence, so the ell values need not be
// integers, contiguous, or start anywhere in particular.
//
// Designed for the fourier-space likelihood (roman_fourier) which evaluates
// C_l at a sparse set of ell values (like.ell[]).
//
// Cache invalidation:
// the static Gauss-Legendre table w, whose size is selected by
// abs(Ntable.high_def_integration) and Ntable.integration_accuracy_ss,
// rebuilds when Ntable.random changes (init_accuracy_boost sets both and
// draws a new Ntable.random); the cosmo_nodes are rebuilt on every call
// (they depend on the current cosmology).
//
// Parameters:
//   ells    - array of multipole values, length nell (need not be integers)
//   nell    - number of multipole values
//   NSIZE   - number of tomographic shear power spectra (= shear_Npowerspectra)
//   out_EE  - output array [NSIZE][nell], indexed as out_EE[nz][i]
//   out_BB  - output array [NSIZE][nell], indexed as out_BB[nz][i]
//
// Returns:
//   nothing; the results are written into out_EE and out_BB
// ---------------------------------------------------------------------------
void C_ss_tomo_limber_nointerp_ells(
    const double* ells,   // array of multipole values (length nell)
    const int nell,       // number of multipole values
    const int NSIZE,      // number of tomo shear power spectra
    double** out_EE,      // output EE [NSIZE][nell]
    double** out_BB      // output BB [NSIZE][nell]
  )
{
  static gsl_integration_glfixed_table* w = NULL;
  static uint64_t cache[MAX_SIZE_ARRAYS];
  if (NULL == w || fdiff2(cache[0], Ntable.random)) 
  {
    // Ntable.high_def_integration is the quadrature-accuracy knob the
    // interface writes from the yaml integration_accuracy key
    // (init_accuracy_boost). Its magnitude picks the fixed
    // Gauss-Legendre order in the ladder below; only abs() is ever
    // read - here and in every other ladder of this form.
    //
    // The probe multiplier then refines that order for this probe alone:
    // malloc_gslint_glfixed_scaled allocates ceil(szint*factor) nodes,
    // with factor = Ntable.integration_accuracy_ss (1 keeps szint). Its
    // third argument is the number of panels that share the rule in one
    // integral, here 1: shear integrates each source range with a single
    // rule. Every other ladder of this form calls it the same way, with
    // its own probe's factor and panel count.
    const int hdi = abs(Ntable.high_def_integration);
    const int szint = (0 == hdi) ? 96 :
                         (1 == hdi) ? 128 :
                         (2 == hdi) ? 256 : 
                         (3 == hdi) ? 512 :
                         (4 == hdi) ? 1024 :
                         (5 == hdi) ? 2048 :
                         (6 == hdi) ? 4096 : 8192;
    if (w != NULL) gsl_integration_glfixed_table_free(w);
    w = malloc_gslint_glfixed_scaled(szint, Ntable.integration_accuracy_ss,
        1, "integration_accuracy_ss");
    cache[0] = Ntable.random;
  }

  const double amin = 1./(zmax_ss_limber() + 1.);
  const double amax = 1./(1.+fmax(redshift.shear_zdist_zall[RANGE_MIN],1e-6));

  cosmo_nodes cn = create_cosmo_nodes(amin, amax, w);

  if (nell <= 0) {
    log_fatal("nell = %d <= 0", nell);
    exit(1);
  }

  double*** tmp = (double***) malloc3d(2, NSIZE, nell);
  zero3d(tmp, 2, NSIZE, nell);

  C_ss_tomo_limber_work(&cn, ells, nell, NSIZE, tmp);

  for (int k = 0; k < NSIZE; k++) {
    for (int i = 0; i < nell; i++) {
      out_EE[k][i] = tmp[0][k][i];
      out_BB[k][i] = tmp[1][k][i];
    }
  }

  free(tmp); free_cosmo_nodes(&cn);
}

// ---------------------------------------------------------------------------
// Batch shear-shear Limber C_l at the integer multipoles l = lmin..lmax-1,
// written at their own index: Cl[0][nz][l] (EE) and Cl[1][nz][l] (BB).
// Thin wrapper around C_ss_tomo_limber_nointerp_ells.
//
// Example: xi_pm_tomo calls it with lmin = 1 and lmax = limits.LMIN_tab
// for the multipoles below the interpolation table; Cl[0/1][nz][0] is
// left untouched.
//
// Parameters:
//   lmin  - first multipole (inclusive)
//   lmax  - last multipole (exclusive)
//   NSIZE - number of tomo shear power spectra (= shear_Npowerspectra)
//   Cl    - output [2][NSIZE][>= lmax], indexed Cl[0/1][nz][l] (EE/BB)
//
// Returns:
//   nothing; the result is written into Cl
// ---------------------------------------------------------------------------
void C_ss_tomo_limber_nointerp_batch(
    const int lmin,
    const int lmax,
    const int NSIZE,
    double*** Cl
  )
{
  const int nell = lmax - lmin;
  if (nell <= 0) {
    log_fatal("lmax = %d <= lmin = %d", lmax, lmin);
    exit(1);
  }
  double* lx = (double*) malloc1d(nell);
  for (int i = 0; i < nell; i++) {
    lx[i] = (double)(lmin + i);
  }
  double** tmp_EE = (double**) malloc2d(NSIZE, nell);
  double** tmp_BB = (double**) malloc2d(NSIZE, nell);

  C_ss_tomo_limber_nointerp_ells(lx, nell, NSIZE, tmp_EE, tmp_BB);

  for (int k = 0; k < NSIZE; k++) {
    for (int i = 0; i < nell; i++) {
      Cl[0][k][lmin+i] = tmp_EE[k][i];
      Cl[1][k][lmin+i] = tmp_BB[k][i];
    }
  }

  free(tmp_EE);
  free(tmp_BB);
  free(lx);
}

// ---------------------------------------------------------------------------
// Batch computation of the scale-cut derivative dC_ss/dlnk on a
// (ln k, ell) grid. It feeds the k_max scale-cut criterion of
// arXiv:2011.06469, which keeps a multipole when a chosen fraction (0.95
// there) of the integral of |dln C_l/dln k| over ln k comes from k below
// k_max.
//
// In the Limber integral each scale factor maps one-to-one onto
// k = (l + 1/2)/chi(a), so dC_ss/dlnk at a given (k, ell) is the per-chi
// C_ss integrand core/fK^2 evaluated at the single node with
// chi(a) = (l + 1/2)/k, times |dchi/dlnk| = chi: the per-node amplitude
// is 1/fK. Equivalently, it is the quadrature's per-a amplitude
// dchida/fK^2 times |da/dlnk| = fK/dchida - the dchida cancels. There is
// no quadrature sum here - every (k, ell, tomo pair) output is one core
// evaluation.
//
// Same design as C_ss_tomo_limber_work: precompute every expensive
// quantity per node - the nodes are the nlnk*nell grid points, flattened
// as p = f*nell + i so each fixed f is one contiguous stretch - then fill
// every (tomo pair, node) output with the always-TATT cores, which reduce
// identically to NLA when the KIA kernels stay zero. A node whose scale
// factor falls outside the source support (a outside (amin, amax)) keeps
// AMP = 0 and zeroed kernels, so its outputs are exactly 0.
//
// With normalize = 0 the output is dC_ss/dlnk itself - what the real-space
// dlnxi machinery needs, since it Legendre-sums dC over ell before
// normalizing by xi(theta). With normalize = 1 the function also computes
// C_ss(ell, pair) - the same quadrature machinery as C_ss_tomo_limber_work
// -and writes dlnC_ss/dlnk = dC/C: one thread team computes the C_ss rows
// and then fills the dC rows, dividing each one right after filling it,
// while it is still cache-hot. No separate C_ss batch call, no
// intermediate dC table, no second pass over the output.
//
// Cache invalidation:
// none - no static state; every call recomputes
// from its arguments after its own single-threaded warm-up.
//
// Parameters:
//   lnkx      - ln k grid values (length nlnk), k in (Mpc/h)^-1
//   nlnk      - number of ln k grid values
//   lx        - multipole values (length nell)
//   nell      - number of multipole values
//   NSIZE     - number of tomo shear power spectra (= shear_Npowerspectra)
//   normalize - 1: write dlnC = dC/C_ss; 0: write dC
//   table     - output [2][NSIZE][nlnk][nell]: EE and BB
//
// Returns:
//   nothing; the result is written into table
// ---------------------------------------------------------------------------
void dC_ss_dlnk_tomo_limber_work(
    const double* lnkx,  // ln k grid values (length nlnk), k in (Mpc/h)^-1
    const int nlnk,      // number of ln k grid values
    const double* lx,    // multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of tomo shear power spectra
    const int normalize, // 1: write dlnC = dC/C_ss; 0: write dC
    double**** table     // output [2][NSIZE][nlnk][nell]: EE and BB
  )
{
  halo_IA_unsupported("dC_ss_dlnk_tomo_limber_work");
  const double amin = 1./(zmax_source_photoz() + 1.); // shifted support
  const double amax = 1./(1. + fmax(redshift.shear_zdist_zall[RANGE_MIN], 1e-6));

  // -----------------------------------------------------------------------
  // Warm up all functions that lazily initialize internal static tables.
  // Must be called single-threaded before any parallel region touches them.
  // -----------------------------------------------------------------------
  {
    const double a = 0.5*(amin + amax); // inside the source support
    struct chis chidchi = chi_all(a);
    const double fK   = chidchi.chi;
    const double hoh0 = hoverh0v2(a, chidchi.dchida);
    const double gf   = growfac(a);
    const double ell  = lx[0] + 0.5;
    (void) a_chi(fK);
    (void) f_K(fK);
    (void) W_kappa(a, fK, 0);
    (void) W_source(a, 0, hoh0);
    (void) IA_A1_Z1(a, gf, 0);
    (void) IA_A2_Z1(a, gf, 0);
    (void) IA_BTA_Z1(a, gf, 0);
    (void) Pdelta(ell/fK, a);
    (void) Z1(0);
    (void) Z2(0);
    if (nuisance.IA_MODEL == IA_MODEL_TATT) {
      FPT_IA_tables();
    }
  }

  if (nlnk <= 0 || nell <= 0) {
    log_fatal("nlnk = %d and nell = %d must be positive", nlnk, nell);
    exit(1);
  }

  // -----------------------------------------------------------------------
  // Allocate precomputed arrays (one entry per node p = f*nell + i)
  // -----------------------------------------------------------------------
  const int npts = nlnk*nell;

  double* AMP = (double*) malloc1d(npts);
  double*** WC = (double***) malloc3d(5, redshift.shear_nbin, npts);
  zero3d(WC, 5, redshift.shear_nbin, npts);
  double** KIA = (double**) malloc2d(11, npts);
  zero2d(KIA, 11, npts);

  double limTATT[3];
  if (nuisance.IA_MODEL == IA_MODEL_TATT) {
    FPT_IA_tables();
    limTATT[0] = log(FPTIA.krange[RANGE_MIN]);
    limTATT[1] = log(FPTIA.krange[RANGE_MAX]);
    limTATT[2] = (limTATT[1] - limTATT[0])/FPTIA.N;
  }

  // -----------------------------------------------------------------------
  // Quadrature-side precompute (only when normalizing): C_ss needs its own
  // Gauss-Legendre node set along the line of sight, because the C_ell sum
  // runs over quadrature nodes, not (k, ell) grid nodes. Same machinery
  // and layouts as C_ss_tomo_limber_work: radial weights and IA amplitudes
  // per (source bin, node) in WCq, P_delta plus TATT kernels per
  // (ell, node) in KIAq (there k = (l + 1/2)/chi varies with ell at fixed
  // node, so KIAq keeps the ell dimension the grid-side KIA does not need)
  // -----------------------------------------------------------------------
  gsl_integration_glfixed_table* w = NULL;
  cosmo_nodes cn;
  double*** WCq = NULL;
  double*** KIAq = NULL;
  double** CEE = NULL;
  double** CBB = NULL;
  if (1 == normalize) {
    // the rule of C_ss_tomo_limber_work: the shear ladder times
    // integration_accuracy_ss, one panel
    const int hdi = abs(Ntable.high_def_integration);
    const int szint = (0 == hdi) ? 96 :
                         (1 == hdi) ? 128 :
                         (2 == hdi) ? 256 :
                         (3 == hdi) ? 512 :
                         (4 == hdi) ? 1024 :
                         (5 == hdi) ? 2048 :
                         (6 == hdi) ? 4096 : 8192;
    w = malloc_gslint_glfixed_scaled(szint, Ntable.integration_accuracy_ss,
        1, "integration_accuracy_ss");
    // Only the normalizing C_ss uses the aligned quadrature. Keep the
    // full source range for the individual (k, ell) samples below.
    const double amin_ss = 1./(zmax_ss_limber() + 1.);
    cn = create_cosmo_nodes(amin_ss, amax, w);
    WCq = (double***) malloc3d(5, redshift.shear_nbin, cn.npts);
    KIAq = (double***) malloc3d(11, nell, cn.npts);
    zero3d(KIAq, 11, nell, cn.npts);
    CEE = (double**) malloc2d(NSIZE, nell);
    CBB = (double**) malloc2d(NSIZE, nell);
    #pragma omp parallel for schedule(static)
    for (int p = 0; p < cn.npts; p++) {
      const double a    = cn.data[CN_A][p];
      const double fK   = cn.data[CN_FK][p];
      const double hoh0 = cn.data[CN_HOVERH0][p];
      const double gf   = cn.data[CN_GROWFAC][p];
      const double g4   = gf*gf*gf*gf;
      for (int b = 0; b < redshift.shear_nbin; b++) {
        WCq[0][b][p] = W_kappa(a, fK, b);
        WCq[1][b][p] = W_source(a, b, hoh0);
        WCq[2][b][p] = IA_A1_Z1(a, gf, b);
        WCq[3][b][p] = IA_A2_Z1(a, gf, b);
        WCq[4][b][p] = IA_BTA_Z1(a, gf, b);
      }
      for (int i = 0; i < nell; i++) {
        const double ell = lx[i] + 0.5;
        const double k = ell / fK;
        const double lnk = log(k);
        KIAq[10][i][p] = Pdelta(k, a);
        if (nuisance.IA_MODEL == IA_MODEL_TATT) {
          if (lnk >= limTATT[0] && lnk <= limTATT[1]) {
            const double r = (lnk - limTATT[0]) / limTATT[2];
            const int b = (int) floor(r);
            const double dr = (b+1 >= FPTIA.N) ? 0.0 : r - b;
            const int idx = (b+1 >= FPTIA.N) ? FPTIA.N - 2 : b;
            for (int m = 0; m < 10; m++) {
              KIAq[m][i][p] = g4*LERP(FPTIA.tab[SS_IA_SRC[m]], idx, dr);
            }
          }
        }
      }
    }
  }

  // -----------------------------------------------------------------------
  // Precompute per node: the dlnk amplitude, radial weights and IA
  // amplitudes per source bin (WC, same layout as C_ss_tomo_limber_work),
  // and P_delta plus the TATT one-loop kernels (KIA; each node has a
  // single k, so KIA needs no separate ell dimension here)
  // -----------------------------------------------------------------------
  #pragma omp parallel for collapse(2) schedule(static)
  for (int f = 0; f < nlnk; f++) {
    for (int i = 0; i < nell; i++) {
      const int p = f*nell + i;
      const double l = lx[i];
      const double ell = l + 0.5;
      // the (k, ell) pair selects one Limber node: chi(a) = ell/k, with k
      // converted from h/Mpc to the code's units of H0/c (times
      // cosmology.coverH0 = c/H0 in Mpc/h)
      const double a = a_chi(f_K(ell/(exp(lnkx[f])*cosmology.coverH0)));
      if (!(a > amin && a < amax)) {
        AMP[p] = 0.0;
        continue;
      }
      struct chis chidchi = chi_all(a);
      const double growfac_a = growfac(a);
      const double hoverh0 = hoverh0v2(a, chidchi.dchida);
      const double fK = chidchi.chi;
      const double k = ell/fK;
      const double g4 = growfac_a*growfac_a*growfac_a*growfac_a;
      const double ell4 = ell*ell*ell*ell;
      // two spin-2 shear prefactors, as in C_ss_tomo_limber_work
      const double ell_prefactor = l*(l - 1.)*(l + 1.)*(l + 2.)/ell4;
      AMP[p] = ell_prefactor/fK;
      for (int b = 0; b < redshift.shear_nbin; b++) {
        WC[0][b][p] = W_kappa(a, fK, b);
        WC[1][b][p] = W_source(a, b, hoverh0);
        WC[2][b][p] = IA_A1_Z1(a, growfac_a, b);
        WC[3][b][p] = IA_A2_Z1(a, growfac_a, b);
        WC[4][b][p] = IA_BTA_Z1(a, growfac_a, b);
      }
      KIA[10][p] = Pdelta(k, a);
      if (nuisance.IA_MODEL == IA_MODEL_TATT) {
        const double lnk = log(k);
        if (lnk >= limTATT[0] && lnk <= limTATT[1]) {
          const double r = (lnk - limTATT[0]) / limTATT[2];
          const int b = (int) floor(r);
          const double dr = (b+1 >= FPTIA.N) ? 0.0 : r - b;
          const int idx = (b+1 >= FPTIA.N) ? FPTIA.N - 2 : b;
          for (int m = 0; m < 10; m++) {
            KIA[m][p] = g4*LERP(FPTIA.tab[SS_IA_SRC[m]], idx, dr);
          }
        }
      }
    }
  }

  // -----------------------------------------------------------------------
  // Main fill loop.
  //
  // Where the derivative differs from C_ss: in C_ss_tomo_limber_work each
  // output is a quadrature sum over the line of sight,
  //
  //   C_ss(l) = sum_p core(p) * (dchida[p]/fK[p]^2) * ell_prefactor * wt[p],
  //
  // because every scale factor contributes to one C_ell. Here each output
  // is one core evaluation with no reduction,
  //
  //   dC_ss/dlnk(k, l) = core(p(k, l)) * (1/fK) * ell_prefactor,
  //
  // because at fixed ell the Limber relation k = (l + 1/2)/chi picks a
  // single node p(k, l), and changing variables from a to ln k multiplies
  // the per-a integrand core * (dchida/fK^2) by |da/dlnk| = fK/dchida:
  // the dchida cancels and one power of 1/fK survives (2011.06469 eq 17).
  // AMP carries that per-node amplitude, with AMP = 0 marking nodes
  // outside the source support. The core functions and their inputs
  // (WC, KIA) are exactly the ones the C_ell sum uses: only the amplitude
  // and the absence of the sum differ.
  //
  // When normalizing, one thread team does everything: its first loop
  // computes the C_ss rows (the quadrature sum below, one row per tomo
  // pair - C_ss does not depend on k, so each row serves every f), and
  // after the loop's implicit barrier the same team fills the dC rows and
  // divides each one to dlnC = dC/C while it is still cache-hot. No
  // intermediate dC table exists and no pass re-reads the output.
  //
  // Always uses the TATT core function, which reduces identically to NLA
  // when the one-loop kernels (KIA[0..9], KIAq[0..9]) keep their zero
  // initialization, i.e. unless the IA model is TATT: every C2 and bta
  // term multiplies one of them.
  // This avoids the IA model switch inside the loop, so the SIMD body over
  // the nell contiguous nodes of each f sees only pure arithmetic.
  // The row pointers are hoisted before the inner loops, so the inner
  // index walks each row contiguously (vector loads instead of
  // gathers); restrict separately promises no aliasing between rows
  // written and rows read, so the compiler skips conservative reload
  // checks. Rows that may legally alias are const and only read.
  // -----------------------------------------------------------------------
  #pragma omp parallel
  {
  if (1 == normalize) { // C_ss rows first: the division below reads them
    #pragma omp for collapse(2) schedule(static)
    for (int nz = 0; nz < NSIZE; nz++) {
      for (int i = 0; i < nell; i++) {
        const int Z1NZ = Z1(nz);
        const int Z2NZ = Z2(nz);
        const double* restrict fKq    = cn.data[CN_FK];
        const double* restrict dchida = cn.data[CN_DCHIDA];
        const double* restrict wt     = cn.data[CN_WT];
        const double* restrict PK     = KIAq[10][i];
        const double* restrict tt     = KIAq[0][i];
        const double* restrict ta_dE1 = KIAq[1][i];
        const double* restrict ta_dE2 = KIAq[2][i];
        const double* restrict ta     = KIAq[3][i];
        const double* restrict mixA   = KIAq[4][i];
        const double* restrict mixB   = KIAq[5][i];
        const double* restrict mixEE  = KIAq[6][i];
        const double* restrict ttbb   = KIAq[7][i];
        const double* restrict tabb   = KIAq[8][i];
        const double* restrict mixbb  = KIAq[9][i];
        const double* restrict WK1    = WCq[0][Z1NZ];
        const double* restrict WK2    = WCq[0][Z2NZ];
        const double* restrict WS1    = WCq[1][Z1NZ];
        const double* restrict WS2    = WCq[1][Z2NZ];
        const double* restrict C11    = WCq[2][Z1NZ];
        const double* restrict C12    = WCq[2][Z2NZ];
        const double* restrict C21    = WCq[3][Z1NZ];
        const double* restrict C22    = WCq[3][Z2NZ];
        const double* restrict bta1   = WCq[4][Z1NZ];
        const double* restrict bta2   = WCq[4][Z2NZ];
        const double l = lx[i];
        const double ell = l + 0.5;
        const double ell4 = ell*ell*ell*ell;
        const double ell_pf = l*(l - 1.)*(l + 1.)*(l + 2.)/ell4;
        double sEE = 0.0;
        double sBB = 0.0;
        #pragma omp simd reduction(+:sEE, sBB)
        for (int p = 0; p < cn.npts; p++) {
          const double ampq = (dchida[p]/(fKq[p]*fKq[p]))*ell_pf;
          sEE += int_for_C_ss_tomo_limber_tatt_EE_core(
                   PK[p],WK1[p],WK2[p],WS1[p],WS2[p],
                   C11[p],C12[p],C21[p],C22[p],bta1[p],bta2[p],
                   tt[p],ta_dE1[p],ta_dE2[p],ta[p],
                   mixA[p],mixB[p],mixEE[p]) * ampq * wt[p];
          sBB += int_for_C_ss_tomo_limber_tatt_BB_core(
                   PK[p],WK1[p],WK2[p],WS1[p],WS2[p],
                   C11[p],C12[p],C21[p],C22[p],bta1[p],bta2[p],
                   ttbb[p],tabb[p],mixbb[p]) * ampq * wt[p];
        }
        CEE[nz][i] = sEE;
        CBB[nz][i] = sBB;
      }
    } // implicit barrier: C_ss rows complete before any division below
  }
  #pragma omp for collapse(2) schedule(static)
  for (int nz = 0; nz < NSIZE; nz++) {
    for (int f = 0; f < nlnk; f++) {
      const int Z1NZ = Z1(nz);
      const int Z2NZ = Z2(nz);
      const double* restrict amp    = &AMP[f*nell];
      const double* restrict PK     = &KIA[10][f*nell];
      const double* restrict tt     = &KIA[0][f*nell];
      const double* restrict ta_dE1 = &KIA[1][f*nell];
      const double* restrict ta_dE2 = &KIA[2][f*nell];
      const double* restrict ta     = &KIA[3][f*nell];
      const double* restrict mixA   = &KIA[4][f*nell];
      const double* restrict mixB   = &KIA[5][f*nell];
      const double* restrict mixEE  = &KIA[6][f*nell];
      const double* restrict ttbb   = &KIA[7][f*nell];
      const double* restrict tabb   = &KIA[8][f*nell];
      const double* restrict mixbb  = &KIA[9][f*nell];
      const double* restrict WK1    = &WC[0][Z1NZ][f*nell];
      const double* restrict WK2    = &WC[0][Z2NZ][f*nell];
      const double* restrict WS1    = &WC[1][Z1NZ][f*nell];
      const double* restrict WS2    = &WC[1][Z2NZ][f*nell];
      const double* restrict C11    = &WC[2][Z1NZ][f*nell];
      const double* restrict C12    = &WC[2][Z2NZ][f*nell];
      const double* restrict C21    = &WC[3][Z1NZ][f*nell];
      const double* restrict C22    = &WC[3][Z2NZ][f*nell];
      const double* restrict bta1   = &WC[4][Z1NZ][f*nell];
      const double* restrict bta2   = &WC[4][Z2NZ][f*nell];
      double* restrict outEE = table[0][nz][f];
      double* restrict outBB = table[1][nz][f];
      #pragma omp simd
      for (int i = 0; i < nell; i++) {
        outEE[i] = int_for_C_ss_tomo_limber_tatt_EE_core(
                     PK[i],WK1[i],WK2[i],WS1[i],WS2[i],
                     C11[i],C12[i],C21[i],C22[i],bta1[i],bta2[i],
                     tt[i],ta_dE1[i],ta_dE2[i],ta[i],
                     mixA[i],mixB[i],mixEE[i]) * amp[i];
        outBB[i] = int_for_C_ss_tomo_limber_tatt_BB_core(
                     PK[i],WK1[i],WK2[i],WS1[i],WS2[i],
                     C11[i],C12[i],C21[i],C22[i],bta1[i],bta2[i],
                     ttbb[i],tabb[i],mixbb[i]) * amp[i];
      }
      if (1 == normalize) { // dlnC = dC/C, dividing while the row is
        // cache-hot; a near-zero dC passes through and a near-zero C gives
        // 0, so the ratio never blows up where the spectra vanish
        const double* restrict cee = CEE[nz];
        const double* restrict cbb = CBB[nz];
        #pragma omp simd
        for (int i = 0; i < nell; i++) {
          const double dCEE = outEE[i];
          const double CEEv = (fabs(dCEE) > 1e-30) ? cee[i] : 1.0;
          outEE[i] = (fabs(CEEv) > 1e-30) ? dCEE/CEEv : 0.0;
          const double dCBB = outBB[i];
          const double CBBv = (fabs(dCBB) > 1e-30) ? cbb[i] : 1.0;
          outBB[i] = (fabs(CBBv) > 1e-30) ? dCBB/CBBv : 0.0;
        }
      }
    }
  }
  } // end of the parallel region
  free(AMP);
  free(WC);
  free(KIA);
  if (1 == normalize) {
    free(CEE);
    free(CBB);
    free(WCq);
    free(KIAq);
    free_cosmo_nodes(&cn);
    gsl_integration_glfixed_table_free(w);
  }
}

// ---------------------------------------------------------------------------
// Shared state between C_ss_tomo_limber (which builds the interpolation table)
// and C_ss_tomo_limber_fill (which reads it to fill Cl arrays at ~100k ell
// values for real-space correlation functions).
//
// This avoids passing the table through function arguments, since both
// functions are called independently from different places (C_ss_tomo_limber
// from direct C_l queries, C_ss_tomo_limber_fill from xi_pm_tomo).
//
//   tab     - pointer to the cached table[2][shear_Npowerspectra][nell]
//             tab[0] = EE, tab[1] = BB (owned by C_ss_tomo_limber's static)
//   lim[0]  - log(l_min) of the interpolation grid
//   lim[1]  - log(l_max) of the interpolation grid
//   lim[2]  - uniform spacing in log(l): (lim[1] - lim[0]) / (nell - 1)
//   nell    - number of grid points in the interpolation table
// ---------------------------------------------------------------------------
static struct { double*** tab; double lim[3]; int nell; } ss_ = {0};

// ---------------------------------------------------------------------------
// Shear-shear angular power spectrum C_l^EE or C_l^BB with interpolation.
//
// On first call (or when cosmology/nuisance parameters change), builds a
// log-spaced interpolation table covering l = LMIN_tab..LMAX using
// C_ss_tomo_limber_work, then caches it for subsequent lookups. Returns
// the interpolated value at the requested l via interpol1d.
//
// When Ntable.N_ell[NODES_COARSE] is active, the exact quadrature instead
// runs on the internal coarse grid and the house cubic spline
// upsamples onto the unchanged N_ell nodes (the strategy block inside
// explains why this wins).
//
// Why the table is shared through the ss_ static struct: the
// real-space projection (xi_pm_tomo) needs C_l at every integer
// multipole up to Ntable.LMAX ~ 1e5, for every tomographic pair,
// inside its Legendre/Hankel sums - millions of table reads per
// likelihood evaluation. Only the vectorized batch reader
// (C_ss_tomo_limber_fill, which runs the interpol1d linear read four
// multipoles at a time through AVX2 gathers) sustains that rate;
// calling this function one multipole at a time would dominate the
// whole evaluation.
//
// The struct is how the table travels between the two functions.
// The builder (this function) and the reader (the _fill) never call
// each other - the real-space projection calls the builder once to
// refresh the table and then the reader, the C_ell paths call only the
// builder - so no argument list connects them. Instead the
// builder publishes the table pointer and the grid geometry (the
// ln(ell) limits, spacing and node count) in the file-scope struct,
// and the reader picks them up there.
//
// Cache invalidation:
// recomputes when any of these change:
//   cosmology.random, nuisance.random_photoz_shear, nuisance.random_ia,
//   redshift.random_shear, Ntable.random, include_halo_IA,
//   nuisance.random_ia_halo
//
// Parameters:
//   l  - multipole moment (continuous, interpolated from the cached table)
//   ni - first source redshift bin index
//   nj - second source redshift bin index
//   EE - 1 for E-mode, 0 for B-mode
//
// Returns:
//   C_l^EE (EE=1) or C_l^BB (EE=0) for the (ni, nj) bin pair
// ---------------------------------------------------------------------------
double C_ss_tomo_limber(
    const double l,  // multipole moment (continuous)
    const int ni,    // first source redshift bin
    const int nj,    // second source redshift bin
    const int EE     // 1 = E-mode, 0 = B-mode
  )
{
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static double*** table = NULL;
  static double lim[3];
  static int nell;
  static gsl_integration_glfixed_table* w = NULL;
  static double* lx = NULL;
  static int ncoarse = 0;  // active internal coarse grid size (0 = off)
  static double dlnc = 0.; // coarse grid spacing in ln(ell)
  static double* lxc = NULL;    // coarse ell nodes
  static int* qidx = NULL;      // fine node -> coarse interval (uniform
  static double* qdel = NULL;   //   grids: precomputed, no search)
  static double*** tabc = NULL; // coarse C_ell values
  static double*** cspl = NULL; // natural-cubic-spline c coefficients
  // the k window serves the Fourier scale cuts only; this cached table
  // feeds every real-space xi_pm and must never store windowed spectra
  if (1 == gg_kwin.active) {
    log_fatal("%s: the k window is on (Fourier scale cuts only)", __func__);
    exit(1);
  }

  // one row per shear pair: cache[7] holds the pair count of the tables
  if (NULL == table ||
      fdiff2(cache[4], Ntable.random) ||
      cache[7] != (uint64_t) tomo.shear_Npowerspectra)
  {
    nell = Ntable.N_ell[NODES_DENSE];
    lim[0] = log(fmax(limits.LMIN_tab - 1., 1.0));
    lim[1] = log(Ntable.LMAX + 1);
    lim[2] = (lim[1] - lim[0]) / ((double) nell - 1.);
    
    if (table != NULL) free(table);
    table = (double***) malloc3d(2, tomo.shear_Npowerspectra, nell);
    zero3d(table, 2, tomo.shear_Npowerspectra, nell);

    ss_.tab = table; 
    ss_.lim[0] = lim[0]; 
    ss_.lim[1] = lim[1]; 
    ss_.lim[2] = lim[2]; 
    ss_.nell = nell;  

    // the shear rule: ladder order times integration_accuracy_ss, one
    // panel (as in C_ss_tomo_limber_nointerp_ells)
    const int hdi = abs(Ntable.high_def_integration);
    const int szint = (0 == hdi) ? 96 :
                         (1 == hdi) ? 128 :
                         (2 == hdi) ? 256 : 
                         (3 == hdi) ? 512 :
                         (4 == hdi) ? 1024 :
                         (5 == hdi) ? 2048 :
                         (6 == hdi) ? 4096 : 8192;
    if (w != NULL) gsl_integration_glfixed_table_free(w);
    w = malloc_gslint_glfixed_scaled(szint, Ntable.integration_accuracy_ss,
        1, "integration_accuracy_ss");

    if (lx != NULL) free(lx);
    lx = (double*) malloc1d(nell);
    for (int i = 0; i < nell; i++) {
      lx[i] = exp(lim[0] + i * lim[2]);
    }

    // Coarse-grid workspace (the strategy is explained where the grid
    // is used, in the refill block below): every allocation lives
    // here, in the Ntable rebuild block; the per-cosmology refill only
    // fills. The pieces are:
    //   lxc        - the ncoarse ell nodes, log-spaced over the same
    //                [lim[0], lim[1]] range as the fine table
    //   tabc, cspl - the coarse C_ell values and their cubic-spline
    //                coefficients, one row per (EE/BB, bin pair)
    //   qidx, qdel - for each fine node, the coarse interval it falls
    //                in and its ln(ell) offset from that interval's
    //                left node: both grids are uniform in ln(ell) with
    //                shared endpoints, so this is pure grid geometry,
    //                computed once - no search of any kind at refill
    if (lxc  != NULL) { free(lxc);  lxc  = NULL; }
    if (qidx != NULL) { free(qidx); qidx = NULL; }
    if (qdel != NULL) { free(qdel); qdel = NULL; }
    if (tabc != NULL) { free(tabc); tabc = NULL; }
    if (cspl != NULL) { free(cspl); cspl = NULL; }
    const int nc = Ntable.N_ell[NODES_COARSE];
    ncoarse = (nc > 3 && nc < nell) ? nc : 0;
    if (ncoarse > 0) {
      dlnc = (lim[1] - lim[0]) / ((double) ncoarse - 1.0);
      lxc = (double*) malloc1d(ncoarse);
      for (int i=0; i<ncoarse; i++) {
        lxc[i] = exp(lim[0] + i*dlnc);
      }
      qidx = (int*) malloc(sizeof(int) * nell);
      qdel = (double*) malloc1d(nell);
      for (int i=0; i<nell; i++) {
        // Where does fine node i sit on the coarse grid? Both grids
        // run over the same [lim[0], lim[1]] in ln(ell), so the map
        // is pure arithmetic:
        //
        //   fine node i -> ln(ell) = lim[0] + i*lim[2]
        //               -> r = i*lim[2]/dlnc   (coarse spacings in)
        //               -> j = (int) r         (interval's left node)
        //               -> qdel = (r - j)*dlnc (offset inside it)
        //
        // The spline evaluates on interval [j, j+1], so the largest
        // legal j is ncoarse-2, the left node of the last interval.
        //
        // Why the clamp: at the shared top endpoint, i*lim[2] and
        // (ncoarse-1)*dlnc are two floating-point roundings of the
        // same length lim[1] - lim[0]. r can therefore land one ulp
        // above ncoarse-1 and truncate to j = ncoarse-1 - one past
        // the last interval. The clamp moves that node back onto the
        // last interval, where it evaluates at (at most one ulp
        // past) the interval's right endpoint.
        const double r = (double) i * lim[2] / dlnc;
        int j = (int) r;
        if (j > ncoarse - 2) {
          j = ncoarse - 2;
        }
        qidx[i] = j;
        qdel[i] = (r - j) * dlnc; // offset from node j, in ln(ell)
      }
      tabc = (double***) malloc3d(2, tomo.shear_Npowerspectra, ncoarse);
      cspl = (double***) malloc3d(2, tomo.shear_Npowerspectra, ncoarse);
    }
  }

  if (fdiff2(cache[0], cosmology.random) ||
      fdiff2(cache[1], nuisance.random_photoz_shear) ||
      fdiff2(cache[2], nuisance.random_ia) ||
      fdiff2(cache[3], redshift.random_shear) ||
      fdiff2(cache[4], Ntable.random) ||
      fdiff2(cache[5], (uint64_t) include_halo_IA) ||
      fdiff2(cache[6], nuisance.random_ia_halo) ||
      cache[7] != (uint64_t) tomo.shear_Npowerspectra)
  {
    const double amin = 1./(zmax_ss_limber() + 1.);
    const double amax = 1./(1.+fmax(redshift.shear_zdist_zall[RANGE_MIN],1e-6));
    
    cosmo_nodes cn = create_cosmo_nodes(amin, amax, w);

    if (ncoarse > 0) {
      // ---------------------------------------------------------------
      // The internal coarse grid: general strategy.
      //
      // The real-space projections (xi_pm_tomo, via the shared ss_
      // struct and C_ss_tomo_limber_fill) read this table at every
      // integer ell up to Ntable.LMAX inside their Legendre
      // sums. At that call rate only the optimized, vectorized linear
      // read is affordable: a cubic-spline lookup per ell would
      // dominate the whole evaluation.
      //
      // A linear read, however, is only accurate on a dense table -
      // and each dense-table node costs one exact Limber
      // quadrature, which is the expensive part.
      //
      // The coarse grid splits the difference: a cubic spline carries
      // far more accuracy per node than a linear segment, so the
      // expensive quadratures run on few nodes and a cheap cubic
      // upsampling fills the dense table:
      //
      //   exact Limber quadrature on ncoarse nodes
      //     -> spline_coeffs_uniform: one tridiagonal solve per row
      //     -> Horner evaluation at the precomputed fine offsets
      //     -> the unchanged dense table
      //     -> the same fast linear reads by every consumer
      //
      // This is safe because
      // C_ss is smooth in ln(ell); C_gg keeps the exact grid - its
      // BAO wiggles would be undersampled (see its header).
      // ---------------------------------------------------------------
      zero3d(tabc, 2, tomo.shear_Npowerspectra, ncoarse);

      C_ss_tomo_limber_work(&cn, lxc, ncoarse, tomo.shear_Npowerspectra,
                            tabc);

      const double hc = dlnc;
      const double inv_hc = 1.0/dlnc;
      #pragma omp parallel for collapse(2) schedule(static)
      for (int c=0; c<2; c++) {
        for (int nz=0; nz<tomo.shear_Npowerspectra; nz++) {
          spline_coeffs_uniform(tabc[c][nz], ncoarse, hc, cspl[c][nz]);
        }
      }
      // Upsampling. On interval [x_j, x_j + h] the house spline
      // (spline_coeffs_uniform) is the cubic
      //
      //   S(x_j + dx) = y_j + b dx + c_j dx^2 + d dx^3
      //
      // where c is the coefficient array the tridiagonal solve above
      // produced: the spline's second derivative / 2, with natural
      // boundaries c_0 = c_{n-1} = 0.
      //
      // The other two coefficients follow from two conditions:
      //
      //   S'' runs linearly from 2 c_j to 2 c_{j+1}
      //     -> d = (c_{j+1} - c_j) / (3 h)
      //
      //   S(x_{j+1}) = y_{j+1}, interpolate the right node
      //     -> b = (y_{j+1} - y_j)/h - h (c_{j+1} + 2 c_j)/3
      //
      // The polynomial is evaluated in Horner form; qidx/qdel hold
      // each fine node's precomputed interval j and offset dx.
      #pragma omp parallel for collapse(3) schedule(static)
      for (int c=0; c<2; c++) {
        for (int nz=0; nz<tomo.shear_Npowerspectra; nz++) {
          for (int i=0; i<nell; i++) {
            const double* restrict y = tabc[c][nz];
            const double* restrict cc = cspl[c][nz];
            const int j = qidx[i];
            const double b = (y[j+1] - y[j])*inv_hc
                             - hc*(cc[j+1] + 2.0*cc[j])/3.0;
            const double d = (cc[j+1] - cc[j])/(3.0*hc);
            table[c][nz][i] =
                y[j] + qdel[i]*(b + qdel[i]*(cc[j] + qdel[i]*d));
          }
        }
      }
    }
    else {
      C_ss_tomo_limber_work(&cn, lx, nell, tomo.shear_Npowerspectra, table);
    }

    free_cosmo_nodes(&cn);

    cache[0] = cosmology.random;
    cache[1] = nuisance.random_photoz_shear;
    cache[2] = nuisance.random_ia;
    cache[3] = redshift.random_shear;
    cache[4] = Ntable.random;
    cache[5] = (uint64_t) include_halo_IA;
    cache[6] = nuisance.random_ia_halo;
    cache[7] = (uint64_t) tomo.shear_Npowerspectra;
  }

  if (ni < 0 || ni > redshift.shear_nbin - 1 || 
      nj < 0 || nj > redshift.shear_nbin - 1) {
    log_fatal("error in selecting bin number (ni,nj) = [%d,%d]", ni, nj);
    exit(1);
  }
  const double lnl = log(l);
  if (lnl < lim[0]) {
    log_warn("l = %e < lmin = %e. Extrapolation adopted", l, exp(lim[0]));
  }
  if (lnl > lim[1]) {
    log_warn("l = %e > lmax = %e. Extrapolation adopted", l, exp(lim[1]));
  }
  const int q = N_shear(ni, nj);
  if (q < 0 || q > tomo.shear_Npowerspectra - 1) {
    log_fatal("internal logic error in selecting bin number");
    exit(1);
  }
  return interpol1d((1==EE)?table[0][q]:table[1][q],nell,lim[0],lim[1],lim[2],lnl);
}

// ---------------------------------------------------------------------------
// Fast batch interpolation of the shear-shear C_l table at integer multipoles.
//
// Called by xi_pm_tomo to fill ~100k ell values for the Hankel transform
// C_l -> xi_pm(theta). Reading the ss_ table one ell at a time via interpol1d
// would be too slow; this function processes 4 ells per iteration using AVX2
// gather instructions (i32gather_pd) through limber_fill_interp.
//
// The EE and BB tables are interpolated simultaneously, sharing the index
// arithmetic (log-space position, clamping, fractional offset) across both.
//
// Requires C_ss_tomo_limber to have been called first to populate ss_.tab.
//
// Parameters:
//   nz     - tomographic pair index (0..shear_Npowerspectra-1)
//   lmin   - first ell to fill (inclusive)
//   lmax   - last ell to fill (exclusive)
//   ln_ell - precomputed log(l) array, indexed as ln_ell[l]
//   out_EE - output array for E-mode C_l, indexed as out_EE[l]
//   out_BB - output array for B-mode C_l, indexed as out_BB[l]
//
// Returns:
//   nothing; the interpolated C_l are written into out_EE and out_BB at
//   indices lmin..lmax-1
// ---------------------------------------------------------------------------
void C_ss_tomo_limber_fill(
    const int nz,                       // tomographic pair index (0..shear_Npowerspectra-1)
    const int lmin,                     // first multipole to fill (inclusive)
    const int lmax,                     // last multipole to fill (exclusive)
    const double* restrict ln_ell,      // precomputed log(l) array, indexed by l
    double* restrict out_EE,            // output EE C_l array, indexed by l
    double* restrict out_BB             // output BB C_l array, indexed by l
  )
{
  const double* tab[2] = { ss_.tab[0][nz], ss_.tab[1][nz] };
  double* dst[2] = { out_EE, out_BB };
  limber_fill_interp(2, tab, dst, lmin, lmax, ln_ell,
                     ss_.lim[0], 1.0/ss_.lim[2], ss_.nell);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// GS = GALAXY SHEAR (GGL)
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// One-loop galaxy bias correction to the galaxy-matter cross spectrum.
// Pure arithmetic on preloaded scalars for SIMD vectorization.
//
// Computes: 0.5 * g4 * (b2*d1d2 + bs2*d1s2 + b3*d1p3) + bk*k^2*PK
//
// The 1/2: the galaxy density is expanded as
//   delta_g = b1*d + (b2/2)*d^2 + (bs2/2)*s^2 + (b3/2)*psi3 + ...
// so in the galaxy-matter cross each second-order operator carries its
// 1/2 into the correlator (the gg auto squares the expansion instead:
// 1/4 on operator autos, 1/2 on the b2-bs2 cross, 1 on operator-matter
// crosses - see C_gg_tomo_limber_work).
//
// The first three terms are the standard one-loop SPT contributions from
// second-order (b2), tidal (bs2), and third-order (b3) galaxy bias operators
// convolved with the corresponding matter field correlators (d1d2, d1s2, d1p3).
// The last term (bk*k^2*PK) is the higher-derivative counterterm that absorbs
// sensitivity to small-scale modes beyond the perturbative regime.
//
// This function returns the one-loop piece only - it does not include
// the tree-level b1*PK contribution, which is handled separately in the
// calling TATT core functions (they reduce to NLA when the one-loop IA
// kernels vanish) to enforce one-loop consistency (oneloop x linear IA
// only, avoiding two-loop cross terms).
//
// Parameters:
//   k    - wavenumber k = (l+0.5) / fK
//   PK   - P_delta(k, a): nonlinear matter power spectrum
//   g4   - D(a)^4: fourth power of the linear growth factor
//   b2   - gb2(z, nl): second-order galaxy bias
//   bs2  - gbs2(z, nl): tidal (s^2) galaxy bias
//   b3   - gb3(z, nl): third-order galaxy bias
//   bk   - gbK(z, nl): higher-derivative bias coefficient
//   d1d2 - P_{delta,delta2}(k): one-loop matter-b2 correlator
//   d1s2 - P_{delta,s2}(k): one-loop matter-tidal correlator
//   d1p3 - P_{delta,psi3}(k): one-loop matter-b3 correlator
//
// Returns:
//   the one-loop galaxy bias correction at one quadrature node
// ---------------------------------------------------------------------------
static inline double int_for_C_gs_tomo_limber_bias_oneloop_core(
    const double k,    // wavenumber k = (l+0.5) / fK
    const double PK,   // P_delta(k, a): nonlinear matter power spectrum
    const double g4,   // D(a)^4: fourth power of the linear growth factor
    const double b2,   // gb2(z, nl): second-order galaxy bias
    const double bs2,  // gbs2(z, nl): tidal (s^2) galaxy bias
    const double b3,   // gb3(z, nl): third-order galaxy bias
    const double bk,   // gbK(z, nl): higher-derivative bias coefficient
    const double d1d2, // P_{delta,delta2}(k): one-loop matter-b2 correlator
                       // (growth not applied; the g4 factor applies it here)
    const double d1s2, // P_{delta,s2}(k): one-loop matter-tidal correlator
                       // (growth not applied, as d1d2)
    const double d1p3  // P_{delta,psi3}(k): one-loop matter-b3 correlator
                       // (growth not applied, as d1d2)
  ) // inline necessary for vectorization
{
   return 0.5*g4*(b2*d1d2 + bs2*d1s2 + b3*d1p3) + (bk * k * k * PK);
}

// ---------------------------------------------------------------------------
// TATT galaxy-shear (galaxy-galaxy lensing) Limber integrand core.
// Pure arithmetic on preloaded scalars for SIMD vectorization.
//
// Extends the NLA model with tidal torquing (C2), density weighting
// (BTA) and one-loop IA kernels.
// The intrinsic alignment field is:
//   IA = C1*PK + IATATT
// where IATATT = C1*BTA*(ta_dE1 + ta_dE2) - 5*C2*(mixA + mixB) collects
// the density-weighted tidal alignment and quadratic tidal torquing terms.
// The 5 is the Blazek et al. 2019 C2 normalization that IA_A2_Z1 leaves
// out, one factor per power of the quadratic field (see the ss EE core);
// gs correlators are linear in C2, so no 25 appears here.
//
// Three physical contributions to <delta_g, kappa + IA>:
//
//   ft (galaxy density):  WGAL * [b1*(WK*PK - WS*IA) + oneloop*(WK - WS*C1)]
//   st (RSD):             WRSD * (WK*PK - WS*IA)
//   tt (magnification):   WMAG * bmag * ell_pf * (WK*PK - WS*IA)
//
// One-loop consistency: the TATT terms (C2, BTA, ta_dE, mix) are already
// one-loop order in the perturbative fields (products of two first-order
// tidal/density fields). Crossing them with the one-loop galaxy bias would
// produce two-loop contributions. Therefore:
//   - Tree-level galaxy (b1*PK) multiplies the full IA (C1*PK + IATATT)
//   - One-loop galaxy (oneloop) multiplies only linear IA (WK - WS*C1)
//   - RSD and magnification are tree-level, so they get the full IA
//
// Reduces to the NLA product (WGAL*b1 + WMAG*ep*bmag + WRSD) *
// (WK - WS*C1) * PK when the TATT kernels (ta_dE1, ta_dE2, mixA, mixB)
// and oneloop are zero: every C2 and BTA term multiplies a kernel, and
// the caller's kernel table keeps its zero4d initialization unless the
// IA model is TATT.
//
// Parameters:
//   PK      - P_delta(k, a): nonlinear matter power spectrum
//   WK      - W_kappa(a, fK, ns): lensing convergence kernel
//   WS      - W_source(a, ns, h/h0): source galaxy distribution
//   WGAL    - W_gal(a, nl, h/h0): lens galaxy distribution
//   WMAG    - W_mag(a, fK, nl): magnification lensing kernel
//   WRSD    - W_RSD(ell, a0, a1, nl): RSD kernel (0 if disabled)
//   C1      - IA_A1(a, D, ns): linear tidal alignment amplitude
//   C2      - IA_A2(a, D, ns): quadratic tidal alignment amplitude
//   BTA     - IA_BTA(a, D, ns): density weighting of tidal field
//   ta_dE1  - g4 * P_ta_dE1(k): tidal-density kernel (FPTIA.tab[2])
//   ta_dE2  - g4 * P_ta_dE2(k): tidal-density kernel (FPTIA.tab[3])
//   mixA    - g4 * P_mixA(k): mixed A kernel (FPTIA.tab[6])
//   mixB    - g4 * P_mixB(k): mixed B kernel (FPTIA.tab[7])
//   b1      - gb1(z, nl): linear galaxy bias
//   bmag    - gbmag(z, nl): magnification bias coefficient
//   oneloop - one-loop galaxy bias correction (from bias_oneloop_core)
//   bmag_ell_prefactor - l*(l+1)/(l+0.5)^2: magnification ell prefactor
//
// Returns:
//   the integrand value at one quadrature node (no dchida/fK^2 amplitude
//   and no quadrature weight - the caller applies both)
// ---------------------------------------------------------------------------
static inline double int_for_C_gs_tomo_limber_tatt_core(
    const double PK,                // P_delta(k, a): nonlinear matter power spectrum
    const double WK,                // W_kappa(a, fK, ns): lensing convergence kernel
    const double WS,                // W_source(a, ns, h/h0): source galaxy distribution
    const double WGAL,              // W_gal(a, nl, h/h0): lens galaxy distribution
    const double WMAG,              // W_mag(a, fK, nl): magnification lensing kernel
    const double WRSD,              // W_RSD(ell, a0, a1, nl): RSD kernel (0 if disabled)
    const double C1,                // IA_A1(a, D, ns): linear tidal alignment amplitude
    const double C2,                // IA_A2(a, D, ns): quadratic tidal alignment amplitude
    const double BTA,               // IA_BTA(a, D, ns): density weighting of tidal field
    const double ta_dE1,            // g4 * P_ta_dE1(k): tidal-density kernel (FPTIA.tab[2])
    const double ta_dE2,            // g4 * P_ta_dE2(k): tidal-density kernel (FPTIA.tab[3])
    const double mixA,              // g4 * P_mixA(k): mixed A kernel (FPTIA.tab[6])
    const double mixB,              // g4 * P_mixB(k): mixed B kernel (FPTIA.tab[7])
    const double b1,                // gb1(z, nl): linear galaxy bias
    const double bmag,              // gbmag(z, nl): magnification bias coefficient
    const double oneloop,           // one-loop galaxy bias correction (from bias_oneloop_core)
    const double bmag_ell_prefactor // l*(l+1)/(l+0.5)^2: magnification ell prefactor
  ) // inline necessary for vectorization
{
  // First term: delta_g_D x (delta_kappa + delta_IA)
  //             Here one-loop bias should only multiply
  //             linear part of IA (otherwise it is 2-loop)
  // Second Term: delta_RSD x (delta_kappa + delta_IA) (RSD)
  // Third Term:  delta_mu  x (delta_kappa + delta_IA) (magnification)
  // Where galaxy bias shows up? delta_g_D = b(z) x delta_m
  // For RSD delta_RSD \propto velocity divergence (not galaxy)
  // For delta_mu - magnification depends on matter
  const double IATATT = C1*BTA*(ta_dE1 + ta_dE2) - 5.0*C2*(mixA + mixB);
  const double IA = C1*PK + IATATT;
  const double ft = WGAL*b1*(WK*PK - WS*IA) + WGAL*oneloop*(WK - WS*C1); 
  const double st = WRSD*(WK*PK - WS*IA);
  const double tt = (WMAG*bmag_ell_prefactor*bmag)*(WK*PK - WS*IA);
  return ft + st + tt;
}

// ---------------------------------------------------------------------------
// Single-ell galaxy-galaxy lensing C_l: a point diagnostic on the batch
// engine.
//
// Runs one C_gs_tomo_limber_nointerp_ells call at a single multipole and
// reads one entry, so it pays the whole-tomography batch cost per call
// (every enumerated lens-source pair is computed even though one number is
// returned). Never loop this over (l, nl, ns): call
// C_gs_tomo_limber_nointerp_ells once and index the result instead.
//
// Kept in the API as the exact per-multipole entry point of the probe (the
// C_ss_tomo_limber_nointerp pattern): notebooks evaluate single points
// here, and a per-integer-multipole Limber value is what a non-Limber
// pipeline consumes (C_gs_tomo backfills from the batch, not from this
// wrapper).
//
// Parameters:
//   l    - multipole moment
//   nl   - lens redshift bin index (0..redshift.clustering_nbin-1)
//   ns   - source redshift bin index (0..redshift.shear_nbin-1); (nl, ns)
//          must be an enumerated ggl pair (test_zoverlap true), the pairs
//          the data vector carries
//
// Returns:
//   C_l^gs of the (nl, ns) pair with the full Limber model (nonlinear
//   P_delta, one-loop bias when enabled, the configured IA model)
// ---------------------------------------------------------------------------
double C_gs_tomo_limber_nointerp(
    const double l,
    const int nl,
    const int ns
  ) // slow (whole-tomography batch per call) - use the batch version
{
  if (nl < 0 || nl > redshift.clustering_nbin - 1 ||
      ns < 0 || ns > redshift.shear_nbin - 1) {
    log_fatal("invalid bin input (nl, ns) = (%d, %d)", nl, ns); exit(1);
  }
  const int nz = N_ggl(nl, ns);
  if (nz < 0) {
    log_fatal("(nl, ns) = (%d, %d) is not an enumerated ggl pair", nl, ns);
    exit(1);
  }
  const int NSIZE = tomo.ggl_Npowerspectra;
  double** tmp = (double**) malloc2d(NSIZE, 1);
  const double ell = l;

  C_gs_tomo_limber_nointerp_ells(&ell, 1, NSIZE, tmp);

  const double res = tmp[nz][0];
  free(tmp);
  return res;
}

// ---------------------------------------------------------------------------
// Core workhorse for all galaxy-shear C_l computations (both the interpolation
// table in C_gs_tomo_limber and the low-ell batch in C_gs_tomo_limber_nointerp_batch).
//
// Same design philosophy as C_ss_tomo_limber_work: precomputes all expensive
// quantities on a fixed grid of quadrature points, then evaluates the Limber
// integral for every (ell, tomo-pair) combination with SIMD-vectorized inner loops.
//
// Key difference from SS: galaxy-shear has different integration limits per
// lens bin (amin_lens, amax_lens vary with nl), so cosmo_nodes are created
// per lens bin (cn_all[clustering_nbin]) rather than a single global cn.
// The node count may differ between lens bins as well (cn_all[zl].npts):
// every per-node array below is padded to the largest count, npts_max,
// the precompute loops skip a bin's padding nodes, and each pair's sum
// runs over the nodes of its own lens bin only.
//
// Memory layout (npts = npts_max, the largest node count over the bins):
//   WB[10][clustering_nbin][npts]: lens weights and galaxy bias parameters
//     WB[0] = W_gal      (lens galaxy radial kernel)
//     WB[1] = W_mag       (magnification lensing kernel)
//     WB[2] = b1          (linear galaxy bias)
//     WB[3] = bmag        (magnification bias coefficient)
//     WB[4] = b2          (second-order galaxy bias, 0 if no oneloop)
//     WB[5] = bs2         (tidal galaxy bias, 0 if no oneloop)
//     WB[6] = b3          (third-order galaxy bias, 0 if no oneloop)
//     WB[7] = bK          (higher-derivative bias, 0 if no oneloop)
//     WB[8..9] = unused spare slots (malloc3d pads the rows itself)
//   WC[5][clustering_nbin][shear_nbin][npts]: source weights and IA amplitudes
//     WC[0] = W_kappa     (lensing convergence kernel)
//     WC[1] = W_source    (source galaxy distribution)
//     WC[2] = IA_A1       (linear tidal alignment, C1)
//     WC[3] = IA_A2       (quadratic tidal alignment, C2)
//     WC[4] = IA_BTA      (density weighting of tidal field)
//   KIA[10][clustering_nbin][nell][npts]: power spectrum, RSD, IA and bias kernels
//     KIA[0]   = P_delta(k, a)
//     KIA[1]   = W_RSD(ell, a0, a1, nl) (0 if RSD disabled)
//     KIA[2..5] = TATT IA kernels (mixA, mixB, ta_dE1, ta_dE2), via GS_IA_SRC
//     KIA[6..8] = one-loop bias kernels (d1d2, d1s2, d1p3), via GS_BIAS_SRC
//     KIA[9]   = the separable P_lin of the linear term (table_lin)
//
// One-loop consistency: the inner loop calls _tatt_core which ensures
//   - tree-level galaxy (b1*PK) multiplies the full IA (C1*PK + TATT terms)
//   - one-loop galaxy (b1l from _bias_oneloop_core) multiplies only linear IA
//   (the TATT kernels and the one-loop bias are each already one-loop
//   order, so their cross terms would be two-loop and are dropped)
//
// Cache invalidation:
// none here - every input arrives precomputed; the
// warm-up prelude initializes the lazily-built statics of the kernel and
// power-spectrum functions single-threaded before the parallel regions.
//
// Parameters:
//   cn_all - array of cosmo_nodes, one per lens bin [clustering_nbin]
//   lx     - array of multipole values, length nell
//   ell_prefactor  - l*(l+1)/(l+0.5)^2 per ell (magnification)
//   ell_prefactor2 - sqrt(l*(l-1)*(l+1)*(l+2))/(l+0.5)^2 per ell (shear)
//   nell   - number of multipole values
//   table  - output array [ggl_Npowerspectra][nell], the full model
//            (Limber path; NULL: not computed)
//   table_lin - output array [ggl_Npowerspectra][nell], the linear
//            counterpart of the FFTLog term of C_gs_tomo ((D(a)/D(a_piv))^2
//            P_lin(k, a_piv) per lens bin, no one-loop bias, IA through C1
//            only; NULL: not computed)
//
// Why one call can fill both: the non-Limber C_gs_tomo needs both terms
// at the same multipoles. The nodes, the lens and source weights, the IA
// amplitudes and the RSD kernel are computed once; the sum runs once per
// output, the linear one reading the one-loop bias and TATT inputs at
// zero (their values in a linear-only call), so filling both at once is
// bitwise two separate calls.
//
// Returns:
//   nothing; the results are written into table and table_lin
// ---------------------------------------------------------------------------
static void C_gs_tomo_limber_work(
    const cosmo_nodes* cn_all,  // quadrature nodes per lens bin [clustering_nbin]
    const double* lx,           // multipole values (length nell)
    const double* ell_prefactor,  // l*(l+1)/(l+0.5)^2 per ell (magnification)
    const double* ell_prefactor2, // sqrt(l*(l-1)*(l+1)*(l+2))/(l+0.5)^2 per ell
    const int nell,             // number of multipole values
    double** table,             // output [ggl_Npowerspectra][nell], full model (or NULL)
    double** table_lin          // output [ggl_Npowerspectra][nell], linear term (or NULL)
  )
{
  // the lens kernel has no selection term (has_selection_galaxies)
  selection_unsupported("the gs spectra (C_gs_tomo_limber_work)");
  // -----------------------------------------------------------------------
  // Warm up all functions that lazily initialize internal static tables.
  // Must be called single-threaded before any parallel region touches them.
  // -----------------------------------------------------------------------
  // The linear term (table_lin) reads the one-loop bias and the TATT
  // kernels at zero (ZERO below), so the cores reduce to b1*P_lin times
  // (WK - WS*C1): exactly the physics of the FFTLog term.
  // -------------------------------------------------------------------------
  // HOD mode (include_HOD_GX = 1): the lens galaxies are the halo-model
  // occupation field. The density leg's power with matter is p_gm, and
  // its cross with the NLA alignment field is C1 p_gm (delta_I = C1
  // times the linear tidal field, so <delta_g delta_I> = C1 <delta_g
  // delta_m>); magnification traces matter and keeps the standard
  // term. Per quadrature node:
  //
  //   [ W_gal p_gm(k, a, zl) + W_mag ep b_mag P_delta ] (W_K - W_S C1)
  //
  // TATT crosses the density with one-loop tidal operators, which has
  // no HOD counterpart: TATT + HOD aborts (NLA only). RSD and the
  // one-loop bias are off in this mode, and HOD C_l^gs is Limber-only
  // (the FFTLog linear term aborts): run with adopt_limber_gs = 1.
  // -------------------------------------------------------------------------
  const int hod = include_HOD_GX;
  // halo-model IA (include_halo_IA): the source IA leg becomes f_rc C1
  // P_delta f_2h + P_1h,dI (see C_ss_tomo_limber_work); Limber, NLA and
  // perturbative-bias galaxies only
  const int halo_ia = include_halo_IA;
  if (1 == halo_ia && (1 == hod || NULL != table_lin)) {
    log_fatal("include_halo_IA: needs include_HOD_GX = 0 and the "
              "Limber gs (adopt_limber_gs = 1)");
    exit(1);
  }
  if (1 == hod && NULL != table_lin) {
    log_fatal("HOD C_l^gs is Limber-only: set adopt_limber_gs = 1");
    exit(1);
  }
  // the HOD sums (p_gm) and the 1-halo IA spectra (KHI) do not pass
  // through the window's step
  if (1 == gg_kwin.active) {
    if (1 == hod) {
      log_fatal("the k window of the scale cuts needs include_HOD_GX = 0");
      exit(1);
    }
    if (1 == halo_ia) {
      log_fatal("the k window of the scale cuts needs include_halo_IA = 0");
      exit(1);
    }
  }

  int nonlinear_bias = 0;
  if (NULL != table && 0 == hod) {
    nonlinear_bias = has_b2_galaxies();
  }

  // RSD is not part of the HOD model (see the note above)
  int rsd = 0;
  if (1 == include_RSD_GS && 0 == hod) {
    rsd = 1;
  }
  {
    const cosmo_nodes* cn = &cn_all[0];
    const double a    = cn->data[CN_A][0];
    const double fK   = cn->data[CN_FK][0];
    const double hoh0 = cn->data[CN_HOVERH0][0];
    const double gf   = cn->data[CN_GROWFAC][0];
    const double ell  = lx[0] + 0.5;
    (void) W_gal(a, 0, hoh0);
    (void) W_mag(a, fK, 0);
    (void) W_kappa(a, fK, 0);
    (void) W_source(a, 0, hoh0);
    (void) IA_A1_Z1(a, gf, 0);
    (void) IA_A2_Z1(a, gf, 0);
    (void) IA_BTA_Z1(a, gf, 0);
    (void) Pdelta(ell/fK, a);
    if (NULL != table_lin) {
      (void) p_lin(ell/fK, a);
    }
    (void) gb1(0.1, 0);
    (void) gbmag(0.1, 0);
    (void) ZL(0);
    (void) ZS(0);
    if (1 == hod) {
      // halo.c builds its (a, ln k) tables inside its own OpenMP
      // regions; trigger them before this function's parallel regions
      (void) p_gm(ell/fK, a, 0);
    }
    if (1 == halo_ia) {
      (void) ia_f_red_central(a);
      (void) ia_p1h_dI(ell/fK, a);
    }
    if (1 == nonlinear_bias) {
      (void) gb2(0.1, 0);
      (void) gbs2(0.1, 0);
      (void) gb3(0.1, 0);
      (void) gbK(0.1, 0);
    }
    if (1 == rsd) {
      (void) a_chi(0.9);
      (void) W_RSD(100, 0.9, 0.95, 0);
    }
    if (nuisance.IA_MODEL == IA_MODEL_TATT && NULL != table) {
      FPT_IA_tables();
    }
    if (1 == nonlinear_bias) {
      FPT_bias_tables();
    }
  }

  // -----------------------------------------------------------------------
  // Allocate precomputed arrays, padded to the largest node count over the
  // lens bins (the bins' counts may differ; see the header)
  // -----------------------------------------------------------------------
  int npts_max = 0;
  for (int zl = 0; zl < redshift.clustering_nbin; zl++) {
    if (cn_all[zl].npts > npts_max) {
      npts_max = cn_all[zl].npts;
    }
  }

  double*** WB = (double***) malloc3d(10, redshift.clustering_nbin, npts_max);
  zero3d(WB, 10, redshift.clustering_nbin, npts_max);

  double**** WC = (double****) malloc4d(5, 
                                        redshift.clustering_nbin,
                                        redshift.shear_nbin, 
                                        npts_max);
  zero4d(WC, 5, redshift.clustering_nbin, redshift.shear_nbin, npts_max);

  double**** KIA = (double****) malloc4d(10, 
                                         redshift.clustering_nbin, 
                                         nell, 
                                         npts_max);
  zero4d(KIA, 10, redshift.clustering_nbin, nell, npts_max);

  // HOD galaxy-matter spectrum at the nodes: KH[0] = p_gm(k, a, zl)
  double**** KH = NULL;
  if (1 == hod) {
    KH = (double****) malloc4d(1, redshift.clustering_nbin, nell, npts_max);
  }

  // halo IA at the nodes: KHI[0] = P_delta f_2h, KHI[1] = P_1h,dI;
  // FRC = f_rc(a) per lens-bin node
  double**** KHI = NULL;
  double** FRC = NULL;
  if (1 == halo_ia) {
    KHI = (double****) malloc4d(2, redshift.clustering_nbin, nell, npts_max);
    FRC = (double**) malloc2d(redshift.clustering_nbin, npts_max);
  }

  double limTATT[3];
  double limbias[3];
  const int tatt = (nuisance.IA_MODEL == IA_MODEL_TATT && NULL != table);
  if (1 == halo_ia && 1 == tatt) {
    log_fatal("include_halo_IA supports the NLA model only");
    exit(1);
  }
  if (1 == hod && 1 == tatt) {
    log_fatal("TATT with HOD has no tree-level density leg: "
              "HOD C_l^gs supports NLA only");
    exit(1);
  }
  if (tatt) {
    FPT_IA_tables();
    limTATT[0] = log(FPTIA.krange[RANGE_MIN]);
    limTATT[1] = log(FPTIA.krange[RANGE_MAX]);
    limTATT[2] = (limTATT[1] - limTATT[0])/FPTIA.N;
  }
  if (1 == nonlinear_bias) {
    FPT_bias_tables();
    limbias[0] = log(FPTbias.krange[RANGE_MIN]);
    limbias[1] = log(FPTbias.krange[RANGE_MAX]);
    limbias[2] = (limbias[1] - limbias[0])/FPTbias.N;
  }
  
  // FKEM pivot per lens bin, as in C_cl_tomo (see the note there);
  // COSMO2D_FKEM_PIVOT_Z0 selects the z = 0 anchor instead.
  double apivw[MAX_SIZE_ARRAYS];
  double invgf2w[MAX_SIZE_ARRAYS];
  if (NULL != table_lin) {
    for (int i=0; i<redshift.clustering_nbin; i++) {
#ifdef COSMO2D_FKEM_PIVOT_Z0
      apivw[i] = 1.0;
#else
      apivw[i] = 1.0/(1.0 + zmean(i));
#endif
      const double gfp = growfac(apivw[i]);
      invgf2w[i] = 1.0/(gfp*gfp);
    }
  }

  // per-thread scratch of the batched P reads (Pdelta_at_a: one call per
  // node, the z half of the table read once per node instead of once per
  // multipole): KPN[3t] = the node's Limber wavenumbers, KPN[3t+1] =
  // P_delta, KPN[3t+2] = P_lin(k, a_piv) of the linear term
  double** KPN = (double**) malloc2d(3*omp_get_max_threads(), nell);
  // the one-loop bias and TATT inputs of the linear term's sum: zero, as
  // in a linear-only call
  double* ZERO = (double*) malloc1d(npts_max);
  for (int p=0; p<npts_max; p++) {
    ZERO[p] = 0.0;
  }
  #pragma omp parallel
  {
    // -----------------------------------------------------------------------
    // Precompute: lens weights, galaxy biases, source weights, IA amplitudes
    // -----------------------------------------------------------------------
    #pragma omp for collapse(2) schedule(static) nowait
    for (int zl = 0; zl < redshift.clustering_nbin; zl++) {
      for (int p = 0; p < npts_max; p++) {
        const cosmo_nodes* cn = &cn_all[zl];
        if (p >= cn->npts) {
          continue; // padding node: bin zl has fewer nodes
        }
        const double a  = cn->data[CN_A][p];
        const double z  = 1.0/a - 1.0;
        const double growfac_a = cn->data[CN_GROWFAC][p];
        WB[0][zl][p] = W_gal(cn->data[CN_A][p], zl, cn->data[CN_HOVERH0][p]);
        WB[1][zl][p] = W_mag(cn->data[CN_A][p], cn->data[CN_FK][p], zl);
        WB[2][zl][p] = gb1(z, zl);
        WB[3][zl][p] = gbmag(z, zl);
        if (1 == nonlinear_bias) {
          WB[4][zl][p] = gb2(z, zl);
          WB[5][zl][p] = gbs2(z, zl);
          WB[6][zl][p] = gb3(z, zl);
          WB[7][zl][p] = gbK(z, zl);
        }
        for (int zs = 0; zs < redshift.shear_nbin; zs++) {
          WC[0][zl][zs][p] = W_kappa(cn->data[CN_A][p], cn->data[CN_FK][p], zs);
          WC[1][zl][zs][p] = W_source(cn->data[CN_A][p], zs, cn->data[CN_HOVERH0][p]);
          WC[2][zl][zs][p] = IA_A1_Z1(a, growfac_a, zs);
          WC[3][zl][zs][p] = IA_A2_Z1(a, growfac_a, zs);
          WC[4][zl][zs][p] = IA_BTA_Z1(a, growfac_a, zs);
        }
      }
    }
    // -----------------------------------------------------------------------
    // Precompute: P(k,a), RSD, TATT kernels, one-loop bias kernels
    //
    // Threaded over (bin, node), the multipoles in the inner loop: one
    // batched P read per node (see KPN).
    // -----------------------------------------------------------------------
    #pragma omp for collapse(2) schedule(static)
    for (int zl = 0; zl < redshift.clustering_nbin; zl++) {
      for (int p = 0; p < npts_max; p++) {
        const cosmo_nodes* cn = &cn_all[zl];
        if (p >= cn->npts) {
          continue; // padding node: bin zl has fewer nodes
        }
        // P_delta, and the P_lin(k, a_piv) of the separable linear term
        double* restrict kn = KPN[3*omp_get_thread_num()];
        double* restrict pn = KPN[3*omp_get_thread_num() + 1];
        double* restrict pl = KPN[3*omp_get_thread_num() + 2];
        for (int i = 0; i < nell; i++) {
          kn[i] = (lx[i] + 0.5) / cn->data[CN_FK][p];
        }
        if (NULL != table) {
          Pdelta_at_a(cn->data[CN_A][p], kn, nell, pn);
        }
        if (NULL != table_lin) {
          p_lin_at_a(apivw[zl], kn, nell, pl);
        }
        for (int i = 0; i < nell; i++) {
          const double a  = cn->data[CN_A][p];
          const double fK = cn->data[CN_FK][p];
          const double ell = lx[i] + 0.5;
          const double k = ell / fK;
          const double lnk = log(k);
          // Linear term: the separable spectrum of the FFTLog term,
          // (D(a)/D(a_piv))^2 * P_lin(k, a_piv) anchored per lens bin,
          // never p_lin(k,a): only an identical separable form on both
          // sides lets the FFTLog/Limber pair cancel at high l.
          //
          // CAMB's growth is scale dependent (massive neutrinos); the
          // scale-dependent part lives in the Limber P_delta term,
          // where the FKEM split puts it.
          const double gf = cn->data[CN_GROWFAC][p];
          if (NULL != table) {
            KIA[0][zl][i][p] = pn[i];
          }
          if (NULL != table_lin) {
            KIA[9][zl][i][p] = gf*gf*invgf2w[zl]*pl[i];
          }
          if (1 == hod) {
            KH[0][zl][i][p] = p_gm(k, a, zl);
          }
          // RSD in Limber samples the kernel at two radii: the j_l''
          // of the exact velocity term couples neighboring Bessel
          // orders, so the extended-Limber W_RSD (radial_weights.c)
          // combines n(z)*H*f at the j_l peak chi_0 = (l+1/2)/k and at
          // the j_{l+1} peak chi_1 = (l+3/2)/k (here ell = l + 1/2,
          // so chi_0 = ell/k and chi_1 = (ell+1)/k). The gg and gk
          // copies of this recipe add a reach mask (see
          // C_gg_tomo_limber_work).
          if (1 == rsd) {
            const double chi_0 = ell/k;
            const double chi_1 = (ell + 1.0)/k;
            const double a_0 = a_chi(chi_0);
            const double a_1 = a_chi(chi_1);
            KIA[1][zl][i][p] = W_RSD(ell, a_0, a_1, zl);
          }
          if (tatt) {
            if (lnk >= limTATT[0] && lnk <= limTATT[1]) {
              const double r = (lnk - limTATT[0]) / limTATT[2];
              const int b = (int) floor(r);
              const double dr = (b+1 >= FPTIA.N) ? 0.0 : r - b;
              const int idx = (b+1 >= FPTIA.N) ? FPTIA.N - 2 : b;
              for (int m = 0; m < 4; m++) {
                KIA[2+m][zl][i][p] = LERP(FPTIA.tab[GS_IA_SRC[m]], idx, dr);
              }
            }
          }
          if (1 == nonlinear_bias) {
            if (lnk >= limbias[0] && lnk <= limbias[1]) {
              const double r = (lnk - limbias[0]) / limbias[2];
              const int b = (int) floor(r);
              const double dr = (b+1 >= FPTbias.N) ? 0.0 : r - b;
              const int idx = (b+1 >= FPTbias.N) ? FPTbias.N - 2 : b;
              for (int m = 0; m < 3; m++) {
                KIA[6+m][zl][i][p] = LERP(FPTbias.tab[GS_BIAS_SRC[m]], idx, dr);
              }
            }
          }
        }
      }
    }
  }

  // -----------------------------------------------------------------------
  // The k window of the scale cuts (see gg_kwin): one step per (lens bin,
  // ell, node) on every 3D spectrum of the integrand - P_delta (KIA[0]),
  // the TATT kernels (KIA[2..5]), the one-loop bias kernels (KIA[6..8])
  // and the separable P_lin of the linear term (KIA[9]). Every term of the
  // cores (linear bias, RSD, magnification, IA, one-loop bias, the b_K
  // k^2 P term) multiplies one of these, so the step masks the whole
  // node; the RSD kernel KIA[1] is a radial weight and keeps its value.
  // The threshold is the node's own k_max/D(a), or the lens bin's
  // (gg_kwin.Kbin) when C_gs_tomo_core asks for the Limber terms that
  // must cancel its FFTLog sum (per_bin = 1). In its own loop, so the
  // precompute above stays as it is without a window.
  // -----------------------------------------------------------------------
  if (1 == gg_kwin.active) {
    #pragma omp parallel for collapse(3) schedule(static)
    for (int zl = 0; zl < redshift.clustering_nbin; zl++) {
      for (int i = 0; i < nell; i++) {
        for (int p = 0; p < npts_max; p++) {
          const cosmo_nodes* cn = &cn_all[zl];
          if (p >= cn->npts) {
            continue; // padding node: bin zl has fewer nodes
          }
          const double k = (lx[i] + 0.5) / cn->data[CN_FK][p];
          const double K = (1 == gg_kwin.per_bin) ?
                           gg_kwin.Kbin[zl] :
                           gg_kwin.kmax/cn->data[CN_GROWFAC][p];
          const double pass = gg_kwin_pass(k, K);
          KIA[0][zl][i][p] *= pass;
          for (int m = 2; m < 10; m++) {
            KIA[m][zl][i][p] *= pass;
          }
        }
      }
    }
  }

  // -----------------------------------------------------------------------
  // Precompute (halo-model IA only): its own loop nests over every (lens
  // bin, ell, node), after P_delta is in place (as in C_ss_tomo_limber_work)
  // -----------------------------------------------------------------------
  if (1 == halo_ia) {
    #pragma omp parallel for collapse(2) schedule(static)
    for (int zl = 0; zl < redshift.clustering_nbin; zl++) {
      for (int p = 0; p < npts_max; p++) {
        if (p >= cn_all[zl].npts) {
          continue; // padding node: bin zl has fewer nodes
        }
        FRC[zl][p] = ia_f_red_central(cn_all[zl].data[CN_A][p]);
      }
    }

    #pragma omp parallel for collapse(3) schedule(static)
    for (int zl = 0; zl < redshift.clustering_nbin; zl++) {
      for (int i = 0; i < nell; i++) {
        for (int p = 0; p < npts_max; p++) {
          if (p >= cn_all[zl].npts) {
            continue; // padding node: bin zl has fewer nodes
          }
          const double a = cn_all[zl].data[CN_A][p];
          const double k = (lx[i] + 0.5)/cn_all[zl].data[CN_FK][p];

          KHI[0][zl][i][p] = KIA[0][zl][i][p]*ia_window_2h(k); // P f_2h
          KHI[1][zl][i][p] = ia_p1h_dI(k, a);                  // sats' dI
        }
      }
    }
  }

  // -----------------------------------------------------------------------
  // Main integration loop.
  // Always calls _tatt_core (it reduces to NLA when the TATT kernels
  // KIA[2..5] keep their zero4d initialization, i.e. without TATT).
  // Row pointers hoisted so loads are contiguous; restrict promises
  // no aliasing, which removes conservative reload checks.
  //
  // Ell prefactors (1812.05995 eqs 74-79):
  //   ell_prefactor  = l*(l+1)/(l+0.5)^2       (magnification)
  //   ell_prefactor2 = sqrt(l*(l-1)*(l+1)*(l+2))/(l+0.5)^2  (shear field)
  // w_gammat_tomo's bin-averaged kernel applies a further
  // sqrt((l-1)(l+2)/[l(l+1)]) relative to the d^l_{20} sum (see there).
  // -----------------------------------------------------------------------
  #pragma omp parallel for collapse(2) schedule(static)
  for (int j = 0; j < tomo.ggl_Npowerspectra; j++) {
    for (int i = 0; i < nell; i++) {
      const int ZLNZ = ZL(j);
      const int ZSNZ = ZS(j);
      const cosmo_nodes* cn = &cn_all[ZLNZ];
      const int npts = cn->npts; // the nodes of this pair's lens bin

      const double ell = lx[i] + 0.5;
      const double ep  = ell_prefactor[i];
      const double ep2 = ell_prefactor2[i];

      const double* restrict fK      = cn->data[CN_FK];
      const double* restrict growfac = cn->data[CN_GROWFAC];
      const double* restrict dchida  = cn->data[CN_DCHIDA];
      const double* restrict wt      = cn->data[CN_WT];

      const double* restrict WK      = WC[0][ZLNZ][ZSNZ];
      const double* restrict WS      = WC[1][ZLNZ][ZSNZ];
      const double* restrict C1      = WC[2][ZLNZ][ZSNZ];
      const double* restrict C2      = WC[3][ZLNZ][ZSNZ];
      const double* restrict BTA     = WC[4][ZLNZ][ZSNZ];

      const double* restrict WRSD    = KIA[1][ZLNZ][i];
      const double* restrict WGAL    = WB[0][ZLNZ];
      const double* restrict WMAG    = WB[1][ZLNZ];
      const double* restrict b1      = WB[2][ZLNZ];
      const double* restrict bmag    = WB[3][ZLNZ];

      // o = 0: the full model into table; o = 1: the linear term into
      // table_lin (PK = the separable P_lin, the one-loop bias and TATT
      // inputs at zero; no HOD and no halo IA, so always the plain sum)
      for (int o=0; o<2; o++) {
        double** out = (0 == o) ? table : table_lin;
        if (NULL == out) {
          continue;
        }
        const double* restrict b2      = (0 == o) ? WB[4][ZLNZ] : ZERO;
        const double* restrict bs2     = (0 == o) ? WB[5][ZLNZ] : ZERO;
        const double* restrict b3      = (0 == o) ? WB[6][ZLNZ] : ZERO;
        const double* restrict bk      = (0 == o) ? WB[7][ZLNZ] : ZERO;

        const double* restrict PK      = (0 == o) ? KIA[0][ZLNZ][i] : KIA[9][ZLNZ][i];
        const double* restrict mixA    = (0 == o) ? KIA[2][ZLNZ][i] : ZERO;
        const double* restrict mixB    = (0 == o) ? KIA[3][ZLNZ][i] : ZERO;
        const double* restrict ta_dE1  = (0 == o) ? KIA[4][ZLNZ][i] : ZERO;
        const double* restrict ta_dE2  = (0 == o) ? KIA[5][ZLNZ][i] : ZERO;
        const double* restrict d1d2    = (0 == o) ? KIA[6][ZLNZ][i] : ZERO;
        const double* restrict d1s2    = (0 == o) ? KIA[7][ZLNZ][i] : ZERO;
        const double* restrict d1p3    = (0 == o) ? KIA[8][ZLNZ][i] : ZERO;

        double sum = 0.0;
        if (0 == o && 1 == hod) {
          /* PHYSICAL DERIVATION & LOGIC FLOW
             1. lens leg = W_gal p_gm + W_mag ell_prefactor b_mag P_delta
                (bias inside p_gm; magnification traces matter)
             2. source leg = W_kappa - W_source C1           (NLA only)
             3. C_l^gs = sum_p lens x source x (dchi/da) ep2 w_p / f_K^2 */
          const double* restrict PGM = KH[0][ZLNZ][i];
          #pragma omp simd reduction(+:sum)
          for (int p = 0; p < npts; p++) {
            const double amp  = (dchida[p]/(fK[p]*fK[p]))*ep2;
            const double lens = WGAL[p]*PGM[p] + WMAG[p]*ep*bmag[p]*PK[p];
            const double ans  = lens*(WK[p] - WS[p]*C1[p]);
            sum += ans*amp*wt[p];
          }
        }
        else if (0 == o && 1 == halo_ia) {
          /* PHYSICAL DERIVATION & LOGIC FLOW (Fortuna et al. 2021)
             1. lens leg = WGAL b1 + WMAG ep bmag + WRSD (perturbative)
             2. source leg = WK P - WS (f_rc C1 P f_2h + P_1h,dI)
             3. C_l^gs = sum_p [lens x source + WGAL oneloop (WK - WS f_rc
                C1)] (dchi/da) ep2 w_p / f_K^2 - the one-loop bias meets
                the tree-level IA only, as in the NLA case               */
          const double* restrict PKT  = KHI[0][ZLNZ][i];
          const double* restrict P1DI = KHI[1][ZLNZ][i];
          const double* restrict frc  = FRC[ZLNZ];
          #pragma omp simd reduction(+:sum)
          for (int p = 0; p < npts; p++) {
            const double g4  = growfac[p]*growfac[p]*growfac[p]*growfac[p];
            const double k   = ell / fK[p];
            const double amp = (dchida[p]/(fK[p]*fK[p]))*ep2;
            const double b1l =
                int_for_C_gs_tomo_limber_bias_oneloop_core(k,PK[p],g4,
                  b2[p],bs2[p],b3[p],bk[p],d1d2[p],d1s2[p],d1p3[p]);
            const double ia     = frc[p]*C1[p]*PKT[p] + P1DI[p];
            const double lens   = WGAL[p]*b1[p] + WMAG[p]*ep*bmag[p] + WRSD[p];
            const double source = WK[p]*PK[p] - WS[p]*ia;
            const double ans    = lens*source
                                  + WGAL[p]*b1l*(WK[p] - WS[p]*frc[p]*C1[p]);
            sum += ans*amp*wt[p];
          }
        }
        else {
          #pragma omp simd reduction(+:sum)
          for (int p = 0; p < npts; p++) {
            const double g4 = growfac[p]*growfac[p]*growfac[p]*growfac[p];
            const double k = ell / fK[p];
            const double amp = (dchida[p]/(fK[p]*fK[p]))*ep2;
            const double b1l =
                int_for_C_gs_tomo_limber_bias_oneloop_core(k,PK[p],g4,
                  b2[p],bs2[p],b3[p],bk[p],d1d2[p],d1s2[p],d1p3[p]);
            const double ans =
                int_for_C_gs_tomo_limber_tatt_core(PK[p],WK[p],WS[p],
                  WGAL[p],WMAG[p],WRSD[p],C1[p],C2[p],BTA[p],
                  g4*ta_dE1[p],g4*ta_dE2[p],g4*mixA[p],g4*mixB[p],
                  b1[p],bmag[p],b1l,ep);
            sum += ans*amp*wt[p];
          }
        }
        out[j][i] = sum;
      }
    }
  }
  free(WB); free(WC); free(KIA); free(KPN); free(ZERO);
  if (KH != NULL) {
    free(KH);
  }
  if (KHI != NULL) {
    free(KHI);
    free(FRC);
  }
}

// ---------------------------------------------------------------------------
// Batch galaxy-shear Limber C_l^gs at arbitrary multipole values, for every
// ggl pair: the entry point of C_gs_tomo_limber_work.
//
// Builds the Gauss-Legendre quadrature nodes of each lens bin on its Limber
// range [amin_lens, amax_lens], with resolution selected by
// Ntable.high_def_integration and refined by
// Ntable.integration_accuracy_gs. Magnification extends the support: those
// bins get a separate foreground rule (see create_cosmo_nodes_lens).
// Also builds the ell prefactors
//
//   ell_prefactor  = l (l+1) / (l + 1/2)^2                  (magnification)
//   ell_prefactor2 = sqrt((l-1) l (l+1) (l+2)) / (l + 1/2)^2 (spin-2 shear)
//
// and hands everything to C_gs_tomo_limber_work.
//
// Two outputs, either may be NULL:
//   out     - the full model (P_delta, one-loop galaxy bias, NLA or TATT):
//             the Limber C_l of the likelihood
//             (C_gs_tomo_limber_nointerp_ells);
//   out_lin - the linear term that the non-Limber C_gs_tomo subtracts:
//             (D(a)/D(a_piv))^2 * P_lin(k, a_piv) per lens bin, b1 only,
//             IA through C1 only (the exact content of the FFTLog term).
// With both, one pass shares the nodes, the weights and the RSD kernel
// between them (see C_gs_tomo_limber_work), bitwise two separate calls.
//
// Example: w_gammat_tomo with like.adopt_limber[LIMBER_GS] = 0 calls C_gs_tomo,
// which calls this function once with ells = 0, 1, ..., 149 and both
// outputs to get both Limber terms of the non-Limber split at once.
//
// Cache invalidation:
// the static Gauss-Legendre table w, whose size is selected by
// abs(Ntable.high_def_integration) and Ntable.integration_accuracy_gs,
// rebuilds when Ntable.random changes; the per-lens-bin cosmo_nodes are
// rebuilt on every call (they depend on the current cosmology).
//
// Parameters:
//   ells  - multipole values, length nell (need not be integers)
//   nell  - number of multipole values
//   NSIZE - number of ggl power spectra (= tomo.ggl_Npowerspectra)
//   out     - output [NSIZE][nell], the full model, indexed out[nz][i];
//             pair nz is (ZL(nz), ZS(nz)) (NULL: not computed)
//   out_lin - output [NSIZE][nell], the linear term (NULL: not computed)
//
// Returns:
//   nothing; the results are written into out and out_lin
// ---------------------------------------------------------------------------
void C_gs_tomo_limber_nl_lin_nointerp_ells(
    const double* ells,      // array of multipole values (length nell)
    const int nell,          // number of multipole values
    const int NSIZE,         // number of ggl power spectra
    double** out,            // output [NSIZE][nell], full model (or NULL)
    double** out_lin         // output [NSIZE][nell], linear term (or NULL)
  )
{
  static gsl_integration_glfixed_table* w = NULL;
  static uint64_t cache[MAX_SIZE_ARRAYS];
  if (NULL == w || fdiff2(cache[0], Ntable.random)) {
    // ladder order times integration_accuracy_gs; up to two panels per
    // lens bin, the n(z) panel and the magnification foreground
    // (create_cosmo_nodes_lens)
    const int hdi = abs(Ntable.high_def_integration);
    const int szint = (0 == hdi) ? 64 :
                         (1 == hdi) ? 128 :
                         (2 == hdi) ? 256 : 
                         (3 == hdi) ? 512 :
                         (4 == hdi) ? 1024 :
                         (5 == hdi) ? 2048 :
                         (6 == hdi) ? 4096 : 8192;
    if (w != NULL) gsl_integration_glfixed_table_free(w);
    w = malloc_gslint_glfixed_scaled(szint, Ntable.integration_accuracy_gs,
        2, "integration_accuracy_gs");
    cache[0] = Ntable.random;
  }

  cosmo_nodes cn_all[redshift.clustering_nbin];
  for (int zl = 0; zl<redshift.clustering_nbin; zl++) {
    cn_all[zl] = create_cosmo_nodes_lens(zl, w);
  }
  if (nell <= 0) {
    log_fatal("nell = %d <= 0", nell); exit(1);
  }
  if (NULL == out && NULL == out_lin) {
    log_fatal("no output requested"); exit(1);
  }

  double** tmp_table = NULL;
  if (NULL != out) {
    tmp_table = (double**) malloc2d(NSIZE, nell);
    zero2d(tmp_table, NSIZE, nell);
  }
  double** tmp_lin = NULL;
  if (NULL != out_lin) {
    tmp_lin = (double**) malloc2d(NSIZE, nell);
    zero2d(tmp_lin, NSIZE, nell);
  }

  double* ep1  = (double*) malloc1d(nell);
  double* ep2 = (double*) malloc1d(nell);
  for (int i=0; i<nell; i++) {
    ep1[i] = ells[i]*(ells[i] + 1.)/((ells[i] + 0.5)*(ells[i] + 0.5));
    
    const double tmp = (ells[i] - 1.)*ells[i]*(ells[i] + 1.)*(ells[i] + 2.);
    ep2[i] = (tmp > 0) ? sqrt(tmp)/((ells[i] + 0.5)*(ells[i] + 0.5)) : 0.0;
  }

  C_gs_tomo_limber_work(cn_all, ells, ep1, ep2, nell, tmp_table, tmp_lin);

  for (int k = 0; k < NSIZE; k++) {
    for (int i = 0; i < nell; i++) {
      if (NULL != out) {
        out[k][i] = tmp_table[k][i];
      }
      if (NULL != out_lin) {
        out_lin[k][i] = tmp_lin[k][i];
      }
    }
  }

  if (NULL != tmp_table) {
    free(tmp_table);
  }
  if (NULL != tmp_lin) {
    free(tmp_lin);
  }
  free(ep1); free(ep2);

  for (int zl = 0; zl < redshift.clustering_nbin; zl++) {
    free_cosmo_nodes(&cn_all[zl]);
  }

  return;
}

// ---------------------------------------------------------------------------
// One of the two outputs of C_gs_tomo_limber_nl_lin_nointerp_ells:
// use_linear_ps = 0 the full model, 1 the linear term of the non-Limber
// split.
//
// Parameters:
//   ells  - multipole values, length nell (need not be integers)
//   nell  - number of multipole values
//   NSIZE - number of ggl power spectra (= tomo.ggl_Npowerspectra)
//   use_linear_ps - 1 = linear term of the non-Limber split, 0 = full model
//   out   - output [NSIZE][nell], indexed out[nz][i]
//
// Returns:
//   nothing; the result is written into out
// ---------------------------------------------------------------------------
void C_gs_tomo_limber_linpsopt_nointerp_ells(
    const double* ells,      // array of multipole values (length nell)
    const int nell,          // number of multipole values
    const int NSIZE,         // number of ggl power spectra
    const int use_linear_ps, // 1 = P_lin + linear kernels, 0 = full model
    double** out             // output [NSIZE][nell]
  )
{
  if (0 == use_linear_ps) {
    C_gs_tomo_limber_nl_lin_nointerp_ells(ells, nell, NSIZE, out, NULL);
  }
  else {
    C_gs_tomo_limber_nl_lin_nointerp_ells(ells, nell, NSIZE, NULL, out);
  }
}

// ---------------------------------------------------------------------------
// Batch galaxy-shear Limber C_l^gs (full model) at arbitrary multipole
// values: C_gs_tomo_limber_linpsopt_nointerp_ells with use_linear_ps = 0.
// Used by the Fourier-space data vectors (Limber case), the notebook
// wrapper C_gs_tomo_limber_cpp, and C_gs_tomo_limber_nointerp_batch.
//
// Parameters:
//   ells  - multipole values, length nell (need not be integers)
//   nell  - number of multipole values
//   NSIZE - number of ggl power spectra (= tomo.ggl_Npowerspectra)
//   out   - output [NSIZE][nell], indexed out[nz][i]
//
// Returns:
//   nothing; the result is written into out
// ---------------------------------------------------------------------------
void C_gs_tomo_limber_nointerp_ells(
    const double* ells,  // array of multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of ggl power spectra
    double** out         // output [NSIZE][nell]
  )
{
  C_gs_tomo_limber_linpsopt_nointerp_ells(ells, nell, NSIZE, 0, out);
}

// ---------------------------------------------------------------------------
// Batch galaxy-shear Limber C_l at the integer multipoles l = lmin..lmax-1,
// written at their own index: Cl[nz][l]. Thin wrapper around
// C_gs_tomo_limber_nointerp_ells.
//
// Example: w_gammat_tomo calls it with lmin = 1 and lmax = limits.LMIN_tab
// for the multipoles below the interpolation table; Cl[nz][0] is left
// untouched.
//
// Parameters:
//   lmin  - first multipole (inclusive)
//   lmax  - last multipole (exclusive)
//   NSIZE - number of ggl power spectra (= tomo.ggl_Npowerspectra)
//   Cl    - output [NSIZE][>= lmax], indexed Cl[nz][l]
//
// Returns:
//   nothing; the result is written into Cl
// ---------------------------------------------------------------------------
void C_gs_tomo_limber_nointerp_batch(
    const int lmin,
    const int lmax,
    const int NSIZE,
    double** Cl
  )
{
  const int nell = lmax - lmin;
  if (nell <= 0) {
    log_fatal("lmax = %d <= lmin = %d", lmax, lmin);
    exit(1);
  }
  double* lx = (double*) malloc1d(nell);
  for (int i=0; i<nell; i++) {
    lx[i] = (double)(lmin + i);
  }

  double** tmp = (double**) malloc2d(NSIZE, nell);

  C_gs_tomo_limber_nointerp_ells(lx, nell, NSIZE, tmp);

  for (int k = 0; k < NSIZE; k++) {
    for (int i = 0; i < nell; i++) {
      Cl[k][lmin+i] = tmp[k][i];
    }
  }

  free(tmp); free(lx);
}

// ---------------------------------------------------------------------------
// Shared state between C_gs_tomo_limber (which builds the interpolation table)
// and C_gs_tomo_limber_fill (which reads it to fill Cl arrays at ~100k ell
// values for real-space correlation functions).
//
//   tab     - pointer to the cached table[ggl_Npowerspectra][nell]
//             (owned by C_gs_tomo_limber's static)
//   lim[0]  - log(l_min) of the interpolation grid
//   lim[1]  - log(l_max) of the interpolation grid
//   lim[2]  - uniform spacing in log(l): (lim[1] - lim[0]) / (nell - 1)
//   nell    - number of grid points in the interpolation table
// ---------------------------------------------------------------------------
static struct { double** tab; double lim[3]; int nell; } gs_ = {0};

// ---------------------------------------------------------------------------
// Galaxy-shear angular power spectrum C_l^gs with interpolation.
//
// On first call (or when cosmology/nuisance parameters change), builds a
// log-spaced interpolation table covering l = LMIN_tab..LMAX
// (Ntable.N_ell[NODES_DENSE] points) using C_gs_tomo_limber_work with
// per-lens-bin cosmo_nodes and precomputed ell prefactors, then caches
// it for subsequent lookups.
// Returns the interpolated value at the requested l via interpol1d.
//
// When Ntable.N_ell[NODES_COARSE] is active, the exact quadrature instead
// runs on the internal coarse grid and the house cubic spline
// upsamples onto the unchanged N_ell nodes (the strategy block inside
// explains why this wins).
//
// Why the table is shared through the gs_ static struct: the
// real-space projection (w_gammat_tomo) needs C_l at every integer
// multipole up to Ntable.LMAX ~ 1e5, for every tomographic pair,
// inside its Legendre/Hankel sums - millions of table reads per
// likelihood evaluation. Only the vectorized batch reader
// (C_gs_tomo_limber_fill, which runs the interpol1d linear read four
// multipoles at a time through AVX2 gathers) sustains that rate;
// calling this function one multipole at a time would dominate the
// whole evaluation.
//
// The struct is how the table travels between the two functions.
// The builder (this function) and the reader (the _fill) never call
// each other - the real-space projection calls the builder once to
// refresh the table and then the reader, the C_ell paths call only the
// builder - so no argument list connects them. Instead the
// builder publishes the table pointer and the grid geometry (the
// ln(ell) limits, spacing and node count) in the file-scope struct,
// and the reader picks them up there.
//
// Only lens-source pairs with redshift overlap contribute (test_zoverlap).
//
// Cache invalidation:
// the static table, grid limits, Gauss-Legendre table (ladder order times
// Ntable.integration_accuracy_gs)
// and ell arrays rebuild when the table is NULL or Ntable.random changes;
// the values refill when any of these change:
//   cosmology.random, nuisance.random_photoz_shear,
//   nuisance.random_photoz_clustering, nuisance.random_ia,
//   redshift.random_shear, redshift.random_clustering,
//   Ntable.random, nuisance.random_galaxy_bias, include_HOD_GX,
//   include_halo_IA, nuisance.random_ia_halo
//
// Parameters:
//   l  - multipole moment (continuous; outside the grid the lookup warns
//        and extrapolates)
//   ni - lens redshift bin
//   nj - source redshift bin
//
// Returns:
//   C_l^gs of the (ni, nj) pair; 0 for a pair excluded by test_zoverlap
// ---------------------------------------------------------------------------
double C_gs_tomo_limber(
    const double l,   // multipole moment (continuous, interpolated)
    const int ni,     // lens redshift bin
    const int nj      // source redshift bin
  )
{
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static double** table = NULL;
  static int nell;
  static double lim[3];
  static gsl_integration_glfixed_table* w = NULL;
  static double* lx = NULL;
  static double* ep = NULL;
  static double* ep2 = NULL;
  static int ncoarse = 0;  // active internal coarse grid size (0 = off)
  static double dlnc = 0.; // coarse grid spacing in ln(ell)
  static double* lxc = NULL;   // coarse ell nodes
  static double* epc = NULL;   // coarse ell prefactors (as ep/ep2)
  static double* ep2c = NULL;
  static int* qidx = NULL;     // fine node -> coarse interval (uniform
  static double* qdel = NULL;  //   grids: precomputed, no search)
  static double** tabc = NULL; // coarse C_ell values
  static double** cspl = NULL; // natural-cubic-spline c coefficients
  // the k window serves the Fourier scale cuts only; this cached table
  // feeds every real-space gamma_t and must never store windowed spectra
  if (1 == gg_kwin.active) {
    log_fatal("%s: the k window is on (Fourier scale cuts only)", __func__);
    exit(1);
  }

  // one row per ggl pair: cache[11] holds the pair count of the tables
  if (NULL == table ||
      fdiff2(cache[6], Ntable.random) ||
      cache[11] != (uint64_t) tomo.ggl_Npowerspectra) {
    nell   = Ntable.N_ell[NODES_DENSE];
    lim[0] = log(fmax(limits.LMIN_tab, 1.0));
    lim[1] = log(Ntable.LMAX + 1);
    lim[2] = (lim[1] - lim[0]) / ((double) nell - 1.0);

    if (table != NULL) free(table);
    table = (double**) malloc2d(tomo.ggl_Npowerspectra, nell);
    zero2d(table, tomo.ggl_Npowerspectra, nell);

    gs_.tab    = table;
    gs_.lim[0] = lim[0];
    gs_.lim[1] = lim[1];
    gs_.lim[2] = lim[2];
    gs_.nell   = nell;

    // the gs rule: ladder order times integration_accuracy_gs, up to two
    // panels per lens bin (create_cosmo_nodes_lens)
    const int hdi = abs(Ntable.high_def_integration);
    const int szint = (0 == hdi) ? 64 :
                         (1 == hdi) ? 128 :
                         (2 == hdi) ? 256 : 
                         (3 == hdi) ? 512 :
                         (4 == hdi) ? 1024 :
                         (5 == hdi) ? 2048 :
                         (6 == hdi) ? 4096 : 8192;
    if (w != NULL) gsl_integration_glfixed_table_free(w);
    w = malloc_gslint_glfixed_scaled(szint, Ntable.integration_accuracy_gs,
        2, "integration_accuracy_gs");

    if (lx != NULL) free(lx);
    lx = (double*) malloc1d(nell);
    if (ep != NULL) free(ep);
    ep = (double*) malloc1d(nell);
    if (ep2 != NULL) free(ep2);
    ep2 = (double*) malloc1d(nell);

    // Curved-sky (extended Limber) ell prefactors, tabulated per node
    // (1812.05995 eqs 74-79). The Limber kernel is evaluated at
    // k = (l + 1/2)/chi, and each projected field carries the
    // prefactor of its spin:
    //
    //   ep  = l(l+1)/(l+1/2)^2                  magnification (the
    //         angular Laplacian eigenvalue l(l+1) over the flat-sky
    //         (l+1/2)^2)
    //
    //   ep2 = sqrt((l-1)l(l+1)(l+2))/(l+1/2)^2  shear (the spin-2
    //         factor sqrt((l+2)!/(l-2)!) from two covariant
    //         derivatives acting on the lensing potential)
    //
    // Both approach 1 for l >> 1 (the flat-sky limit). At l = 1 the
    // (l-1) factor makes ep2 exactly zero - a spin-2 field has no
    // l < 2 multipoles - which the (tmp > 0) guard implements without
    // taking the sqrt of a negative rounding.
    for (int i = 0; i < nell; i++) {
      lx[i] = exp(lim[0] + i * lim[2]);
      const double ell = lx[i] + 0.5;
      ep[i] = lx[i]*(lx[i]+1.)/(ell*ell);
      const double tmp = (lx[i]-1.)*lx[i]*(lx[i]+1.)*(lx[i]+2.);
      ep2[i] = (tmp > 0) ? sqrt(tmp)/(ell*ell) : 0.0;
    }

    // Coarse-grid workspace (the strategy is explained where the grid
    // is used, in the refill block below): every allocation lives
    // here, in the Ntable rebuild block; the per-cosmology refill only
    // fills. The pieces are:
    //   lxc, epc, ep2c - the ncoarse ell nodes, log-spaced over the
    //                same [lim[0], lim[1]] range as the fine table,
    //                and their curved-sky prefactors: the same
    //                formulas tabulated for the fine grid above,
    //                evaluated on the coarse nodes
    //   tabc, cspl - the coarse C_ell values and their cubic-spline
    //                coefficients, one row per (lens, source) pair
    //   qidx, qdel - for each fine node, the coarse interval it falls
    //                in and its ln(ell) offset from that interval's
    //                left node: both grids are uniform in ln(ell) with
    //                shared endpoints, so this is pure grid geometry,
    //                computed once - no search of any kind at refill
    if (lxc  != NULL) { free(lxc);  lxc  = NULL; }
    if (epc  != NULL) { free(epc);  epc  = NULL; }
    if (ep2c != NULL) { free(ep2c); ep2c = NULL; }
    if (qidx != NULL) { free(qidx); qidx = NULL; }
    if (qdel != NULL) { free(qdel); qdel = NULL; }
    if (tabc != NULL) { free(tabc); tabc = NULL; }
    if (cspl != NULL) { free(cspl); cspl = NULL; }
    const int nc = Ntable.N_ell[NODES_COARSE];
    ncoarse = (nc > 3 && nc < nell) ? nc : 0;
    if (ncoarse > 0) {
      dlnc = (lim[1] - lim[0]) / ((double) ncoarse - 1.0);
      lxc  = (double*) malloc1d(ncoarse);
      epc  = (double*) malloc1d(ncoarse);
      ep2c = (double*) malloc1d(ncoarse);
      for (int i=0; i<ncoarse; i++) {
        lxc[i] = exp(lim[0] + i*dlnc);
        const double ell = lxc[i] + 0.5;
        epc[i] = lxc[i]*(lxc[i]+1.)/(ell*ell);
        const double tmp = (lxc[i]-1.)*lxc[i]*(lxc[i]+1.)*(lxc[i]+2.);
        ep2c[i] = (tmp > 0) ? sqrt(tmp)/(ell*ell) : 0.0;
      }
      qidx = (int*) malloc(sizeof(int) * nell);
      qdel = (double*) malloc1d(nell);
      for (int i=0; i<nell; i++) {
        // Where does fine node i sit on the coarse grid? Both grids
        // run over the same [lim[0], lim[1]] in ln(ell), so the map
        // is pure arithmetic:
        //
        //   fine node i -> ln(ell) = lim[0] + i*lim[2]
        //               -> r = i*lim[2]/dlnc   (coarse spacings in)
        //               -> j = (int) r         (interval's left node)
        //               -> qdel = (r - j)*dlnc (offset inside it)
        //
        // The spline evaluates on interval [j, j+1], so the largest
        // legal j is ncoarse-2, the left node of the last interval.
        //
        // Why the clamp: at the shared top endpoint, i*lim[2] and
        // (ncoarse-1)*dlnc are two floating-point roundings of the
        // same length lim[1] - lim[0]. r can therefore land one ulp
        // above ncoarse-1 and truncate to j = ncoarse-1 - one past
        // the last interval. The clamp moves that node back onto the
        // last interval, where it evaluates at (at most one ulp
        // past) the interval's right endpoint.
        const double r = (double) i * lim[2] / dlnc;
        int j = (int) r;
        if (j > ncoarse - 2) {
          j = ncoarse - 2;
        }
        qidx[i] = j;
        qdel[i] = (r - j) * dlnc; // offset from node j, in ln(ell)
      }
      tabc = (double**) malloc2d(tomo.ggl_Npowerspectra, ncoarse);
      cspl = (double**) malloc2d(tomo.ggl_Npowerspectra, ncoarse);
    }
  }

  if (fdiff2(cache[0], cosmology.random) ||
      fdiff2(cache[1], nuisance.random_photoz_shear) ||
      fdiff2(cache[2], nuisance.random_photoz_clustering) ||
      fdiff2(cache[3], nuisance.random_ia) ||
      fdiff2(cache[4], redshift.random_shear) ||
      fdiff2(cache[5], redshift.random_clustering) ||
      fdiff2(cache[6], Ntable.random) ||
      fdiff2(cache[7], nuisance.random_galaxy_bias) ||
      fdiff2(cache[8], (uint64_t) include_HOD_GX) ||
      fdiff2(cache[9], (uint64_t) include_halo_IA) ||
      fdiff2(cache[10], nuisance.random_ia_halo) ||
      cache[11] != (uint64_t) tomo.ggl_Npowerspectra ||
      // the (lens, source) pair behind each table row: a new pair
      // list of the same length moves every row
      fdiff2(cache[12], tomo.random_ggl))
  {
    // per-lens-bin nodes (split rule with magnification, see
    // create_cosmo_nodes_lens)
    cosmo_nodes cn_all[redshift.clustering_nbin];
    for (int zl = 0; zl < redshift.clustering_nbin; zl++) {
      cn_all[zl] = create_cosmo_nodes_lens(zl, w);
    }

    if (ncoarse > 0) {
      // ---------------------------------------------------------------
      // The internal coarse grid: general strategy.
      //
      // The real-space projections (w_gammat_tomo, via the shared gs_
      // struct and C_gs_tomo_limber_fill) read this table at every
      // integer ell up to Ntable.LMAX inside their Legendre
      // sums. At that call rate only the optimized, vectorized linear
      // read is affordable: a cubic-spline lookup per ell would
      // dominate the whole evaluation.
      //
      // A linear read, however, is only accurate on a dense table -
      // and each dense-table node costs one exact Limber
      // quadrature, which is the expensive part.
      //
      // The coarse grid splits the difference: a cubic spline carries
      // far more accuracy per node than a linear segment, so the
      // expensive quadratures run on few nodes and a cheap cubic
      // upsampling fills the dense table:
      //
      //   exact Limber quadrature on ncoarse nodes
      //     -> spline_coeffs_uniform: one tridiagonal solve per row
      //     -> Horner evaluation at the precomputed fine offsets
      //     -> the unchanged dense table
      //     -> the same fast linear reads by every consumer
      //
      // This is safe because
      // C_gs is smooth in ln(ell); C_gg keeps the exact grid - its
      // BAO wiggles would be undersampled (see its header).
      // ---------------------------------------------------------------
      zero2d(tabc, tomo.ggl_Npowerspectra, ncoarse);

      C_gs_tomo_limber_work(cn_all, lxc, epc, ep2c, ncoarse, tabc, NULL);

      const double hc = dlnc;
      const double inv_hc = 1.0/dlnc;
      #pragma omp parallel for schedule(static)
      for (int nz=0; nz<tomo.ggl_Npowerspectra; nz++) {
        spline_coeffs_uniform(tabc[nz], ncoarse, hc, cspl[nz]);
      }
      // Upsampling. On interval [x_j, x_j + h] the house spline
      // (spline_coeffs_uniform) is the cubic
      //
      //   S(x_j + dx) = y_j + b dx + c_j dx^2 + d dx^3
      //
      // where c is the coefficient array the tridiagonal solve above
      // produced: the spline's second derivative / 2, with natural
      // boundaries c_0 = c_{n-1} = 0.
      //
      // The other two coefficients follow from two conditions:
      //
      //   S'' runs linearly from 2 c_j to 2 c_{j+1}
      //     -> d = (c_{j+1} - c_j) / (3 h)
      //
      //   S(x_{j+1}) = y_{j+1}, interpolate the right node
      //     -> b = (y_{j+1} - y_j)/h - h (c_{j+1} + 2 c_j)/3
      //
      // The polynomial is evaluated in Horner form; qidx/qdel hold
      // each fine node's precomputed interval j and offset dx.
      #pragma omp parallel for collapse(2) schedule(static)
      for (int nz=0; nz<tomo.ggl_Npowerspectra; nz++) {
        for (int i=0; i<nell; i++) {
          const double* restrict y = tabc[nz];
          const double* restrict cc = cspl[nz];
          const int j = qidx[i];
          const double b = (y[j+1] - y[j])*inv_hc
                           - hc*(cc[j+1] + 2.0*cc[j])/3.0;
          const double d = (cc[j+1] - cc[j])/(3.0*hc);
          table[nz][i] = y[j] + qdel[i]*(b + qdel[i]*(cc[j] + qdel[i]*d));
        }
      }
    }
    else {
      C_gs_tomo_limber_work(cn_all, lx, ep, ep2, nell, table, NULL);
    }

    for (int zl = 0; zl < redshift.clustering_nbin; zl++) {
      free_cosmo_nodes(&cn_all[zl]);
    }

    cache[0] = cosmology.random;
    cache[1] = nuisance.random_photoz_shear;
    cache[2] = nuisance.random_photoz_clustering;
    cache[3] = nuisance.random_ia;
    cache[4] = redshift.random_shear;
    cache[5] = redshift.random_clustering;
    cache[6] = Ntable.random;
    cache[7] = nuisance.random_galaxy_bias;
    cache[8] = (uint64_t) include_HOD_GX;
    cache[9] = (uint64_t) include_halo_IA;
    cache[10] = nuisance.random_ia_halo;
    cache[11] = (uint64_t) tomo.ggl_Npowerspectra;
    cache[12] = tomo.random_ggl;
  }

  if (ni < 0 || ni > redshift.clustering_nbin - 1 ||
      nj < 0 || nj > redshift.shear_nbin - 1) {
    log_fatal("error in selecting bin number (ni, nj) = [%d,%d]", ni, nj);
    exit(1);
  }
  double res = 0.0;
  if (test_zoverlap(ni, nj)) {
    const double lnl = log(l);
    if (lnl < lim[0]) {
      log_warn("l = %e < lmin = %e. Extrapolation adopted", l, exp(lim[0]));
    }
    if (lnl > lim[1]) {
      log_warn("l = %e > lmax = %e. Extrapolation adopted", l, exp(lim[1]));
    }
    const int q = N_ggl(ni, nj);
    if (q < 0 || q > tomo.ggl_Npowerspectra - 1) {
      log_fatal("internal logic error in selecting bin number");
      exit(1);
    }
    res = interpol1d(table[q], nell, lim[0], lim[1], lim[2], lnl);
  }
  return res;
}

// ---------------------------------------------------------------------------
// Fast batch interpolation of the galaxy-shear C_l table at integer multipoles.
//
// Called by w_gammat_tomo to fill ~100k ell values for the Hankel transform
// C_l -> gamma_t(theta). Uses limber_fill_interp which processes 4 ells per
// iteration via AVX2 gather instructions (i32gather_pd).
//
// Requires C_gs_tomo_limber to have been called first to populate gs_.tab.
//
// Parameters:
//   nz     - tomographic pair index (0..ggl_Npowerspectra-1)
//   lmin   - first multipole to fill (inclusive)
//   lmax   - last multipole to fill (exclusive)
//   ln_ell - precomputed log(l) array, indexed by l
//   out    - output C_l array, indexed by l
//
// Returns:
//   nothing; the interpolated C_l are written into out at indices
//   lmin..lmax-1
// ---------------------------------------------------------------------------
void C_gs_tomo_limber_fill(
    const int nz,                    // tomographic pair index (0..ggl_Npowerspectra-1)
    const int lmin,                  // first multipole to fill (inclusive)
    const int lmax,                  // last multipole to fill (exclusive)
    const double* restrict ln_ell,   // precomputed log(l) array, indexed by l
    double* restrict out             // output C_l array, indexed by l
  )
{
  const double* tab[1] = { gs_.tab[nz] };
  double* dst[1] = { out };
  limber_fill_interp(1, tab, dst, lmin, lmax, ln_ell,
                     gs_.lim[0], 1.0/gs_.lim[2], gs_.nell);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// GG = GALAXY CLUSTERING
// ---------------------------------------------------------------------------
// GG opens the four remaining probe families (GG, GK, KS, KK). Their
// spectrum counts differ from SS (nbin*(nbin+1)/2 bin pairs) and GS
// (tomo.ggl_Npowerspectra overlapping lens-source pairs): GG keeps
// auto-correlations only and GK and KS carry one spectrum per bin
// (Npowerspectra = nbin for each of the three). GG, GK and KS
// use the same _work batch design as SS and GS (cosmo_nodes, precomputed
// radial weights and kernels, SIMD-vectorized quadrature); KK uses a
// scalar GSL quadrature per multipole (a single spectrum, no tomography).
//
// The vectorized _fill functions (C_gg_tomo_limber_fill, etc.) are used
// for the real-space Hankel transforms, sharing limber_fill_interp with
// the SS and GS probes.
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Single-ell galaxy clustering C_l with the linear-spectrum switch: a point
// diagnostic on the batch engine.
//
// Runs one C_gg_tomo_limber_linpsopt_nointerp_ells call at a single
// multipole and reads one entry, so it pays the whole-tomography batch cost
// per call (every lens bin is computed even though one number is returned).
// Never loop this over (l, ni): call the batch once and index the result
// instead.
//
// Kept in the API as the exact per-multipole entry point of the probe (the
// C_ss_tomo_limber_nointerp pattern): notebooks evaluate single points
// here, and validation scripts compare the two use_linear_ps contents at
// one multipole (C_cl_tomo backfills from the batch, not from this
// wrapper).
//
// Parameters:
//   l             - multipole moment
//   ni            - lens redshift bin index (0..redshift.clustering_nbin-1)
//   nj            - second lens redshift bin index; must equal ni (the data
//                   vector carries clustering auto spectra only)
//   use_linear_ps - 1: separable linear spectrum
//                   (D(a)/D(a_piv))^2 P_lin(k, a_piv) per lens bin, no
//                   one-loop bias (the linear term C_cl_tomo subtracts);
//                   0: the full model
//
// Returns:
//   C_l^gg of lens bin ni with the selected power-spectrum content
// ---------------------------------------------------------------------------
double C_gg_tomo_limber_linpsopt_nointerp(
    const double l,
    const int ni,
    const int nj,
    const int use_linear_ps
  ) // slow (whole-tomography batch per call) - use the batch version
{
  if (ni < 0 || ni > redshift.clustering_nbin - 1 ||
      nj < 0 || nj > redshift.clustering_nbin - 1) {
    log_fatal("error in selecting bin number (ni, nj) = [%d,%d]", ni, nj);
    exit(1);
  }
  if (ni != nj) {
    log_fatal("cross-tomography (ni,nj) = (%d,%d) bins not supported", ni, nj);
    exit(1);
  }
  const int NSIZE = redshift.clustering_nbin;
  double** tmp = (double**) malloc2d(NSIZE, 1);
  const double ell = l;

  C_gg_tomo_limber_linpsopt_nointerp_ells(&ell, 1, NSIZE, use_linear_ps, tmp);

  const double res = tmp[ni][0];
  free(tmp);
  return res;
}

// ---------------------------------------------------------------------------
// Single-ell galaxy clustering C_l using the nonlinear power spectrum.
//
// Convenience wrapper around C_gg_tomo_limber_linpsopt_nointerp with
// use_linear_ps = 0, matching the API pattern of the other probes
// (C_ss_tomo_limber_nointerp, C_gs_tomo_limber_nointerp): the same
// whole-tomography batch cost per call applies.
//
// Parameters:
//   l    - multipole moment
//   ni   - lens redshift bin index (0..redshift.clustering_nbin-1)
//   nj   - second lens redshift bin index; must equal ni (the data vector
//          carries clustering auto spectra only)
//
// Returns:
//   C_l^gg of lens bin ni with the full Limber model (nonlinear P_delta,
//   one-loop bias when enabled)
// ---------------------------------------------------------------------------
double C_gg_tomo_limber_nointerp(
    const double l,
    const int ni,
    const int nj
  ) // slow (whole-tomography batch per call) - use the batch version
{
  return C_gg_tomo_limber_linpsopt_nointerp(l, ni, nj, 0);
}

// ---------------------------------------------------------------------------
// Batched galaxy-clustering Limber C_l^gg (auto spectra, ni = nj): the core
// of the gg batch API. Callers: the interpolation table of C_gg_tomo_limber,
// the low-ell loop of w_gg_tomo (through C_gg_tomo_limber_nointerp_batch),
// the two Limber terms of the non-Limber C_cl_tomo, the Fourier-space data
// vectors, and the notebook wrapper C_gg_tomo_limber_cpp.
//
// Computes, for every lens bin and every multipole in lx,
//
//   C_l = SUM_p wt_p * mask_p * [ (WGAL*b1 + WMAG*ep*bmag + WRSD)^2 * PK
//                                 + oneloop + ct ] * (dchi/da) / fK^2
//
// over the Gauss-Legendre nodes p of the bin (cn_all[bin], cn_all[bin].npts
// of them; the count may differ between bins), with
//   WGAL    = W_gal(a, bin) = n_i(z) dz/dchi = n_i(z) H/H0, the radial
//             density kernel, and WMAG = W_mag the magnification kernel
//             (radial_weights.c; chi in c/H0 units)
//   ep      = l (l+1) / (l + 1/2)^2           (magnification ell prefactor)
//   PK      = P_delta(k, a) for table, or (D(a)/D(a_piv))^2 *
//             P_lin(k, a_piv) per lens bin for the linear term table_lin,
//             at the Limber wavenumber k = (l + 1/2)/fK
//   WRSD    = W_RSD(l + 1/2, a_0, a_1, bin), chi_0 = fK, chi_1 = (l + 3/2)/k
//             (zero unless include_RSD_GG)
//   oneloop = WGAL^2 * [ D^4 (b1 b2 P_d1d2 + b2^2/4 P_d2d2 + b1 bs2 P_d1s2
//             + b2 bs2/2 P_d2s2 + bs2^2/4 P_s2s2 + b1 b3 P_d1p3)
//             + 2 b1 bK k^2 PK ]   (one-loop bias on, use_linear_ps = 0)
//   ct      = alpha_2 k^2 (WGAL*b1 + WRSD) * WRSD * PL, the redshift-space
//             counterterm (has_alpha2_galaxies; alpha_2 != 0 only), with
//             PL = P_lin(k, a) in table and the separable linear spectrum
//             in table_lin; the DD outputs never carry it
//   mask_p  = 0 where the RSD kernel would reach beyond chi(limits.a_min)
//             (chi_1 > chi(a_min)), 1 elsewhere.
// With a nonzero selection coefficient (has_selection_galaxies), b1
// becomes b1 - A_sel/3 in WGAL*b1 (the DD outputs included) and WRSD
// becomes W_RSD + A_sel W_RSD_unit; the one-loop terms keep b1.
// The scalar C_gg_tomo_limber_linpsopt_nointerp reads one entry of one
// batch call, so scalar and batch agree exactly by construction.
//
// The functions of the node alone (W_gal, W_mag, b1, bmag, b2, bs2, b3,
// bK) are evaluated once per node, and only P(k,a), W_RSD and the one-loop
// tables once per (node, ell); the sum over nodes is a vectorized loop.
// W_RSD and P_delta dominate the cost (lsst_y1, 1750 ells x 5 bins, one
// thread: 33 ms).
//
// Memory layout (npts = npts_max, the largest node count over the bins;
// the precompute loops skip a bin's padding nodes and its sum never reads
// them):
//   WB[4][nbin][npts]        W_gal, W_mag, b1, bmag
//   WO[4][nbin][npts]        b2, bs2, b3, bK            (one-loop bias only)
//   KG[5][nbin][nell][npts]  P_delta, W_RSD, mask, separable P_lin
//                            (slot 3 only with a linear-term output),
//                            P_lin(k, a) (slot 4 only with the
//                            counterterm on)
//   KB[6][nbin][nell][npts]  P_d1d2, P_d2d2 - 2 sigma4, P_d1s2,
//                            P_d2s2 - 4/3 sigma4, P_s2s2 - 8/9 sigma4, P_d1p3
//                            (one-loop bias only; zero outside the FPTbias
//                            k range, as in the scalar integrand); with
//                            table_dd a seventh slot, 1 inside that range
//                            and 0 outside (the DD term's sigma4 constant)
//
// Cache invalidation:
// none here - every input arrives precomputed; the
// warm-up prelude initializes the lazily-built statics of the kernel and
// power-spectrum functions single-threaded before the parallel regions.
//
// Parameters:
//   cn_all        - quadrature nodes per lens bin [clustering_nbin]
//   lx            - multipole values (length nell)
//   ell_prefactor - l (l+1)/(l + 1/2)^2 per multipole
//   nell          - number of multipole values
//   table         - output [clustering_nbin][nell], the full model
//                   (NULL: not computed)
//   table_lin     - output [clustering_nbin][nell], the subtraction
//                   template the non-Limber splice subtracts
//                   (C_cl_tomo): the separable linear spectrum, no
//                   one-loop galaxy bias. Its content follows the
//                   flags: it carries the counterterm ct when alpha_2
//                   is on, and the Limber limit of the loop velocity
//                   rows when use_nonlinear_kaiser_GG is on (the nlk
//                   gate below) - always exactly what the FFTLog term
//                   carries, so the pair cancels at high l (NULL: not
//                   computed)
//   table_dd      - output [clustering_nbin][nell], the density-density
//                   part of the full model alone: W_dd = W_gal*b1 against
//                   P_delta plus the one-loop bias terms, no
//                   magnification, no RSD (NULL: not computed); its
//                   one-loop templates keep their low-k constants (no
//                   sigma4 subtraction), to match the low-rank
//                   factorization (C_gg_lowrank_decomp_work) - so it
//                   differs from the density part of table by that
//                   constant (the DD branch below writes out the sign)
//   table_dd_lin  - output [clustering_nbin][nell], the density-density
//                   part of the linear term: W_dd against the separable
//                   linear spectrum, b1 only (NULL: not computed)
//
// Why one call can fill several: the non-Limber split needs every term
// at the same multipoles, and they differ only in PK, in the one-loop
// galaxy-bias templates (which only the full and DD outputs carry; the
// enabled counterterm and velocity-loop pieces of the ledger above
// ride separate sums below) and in which kernel rows the
// squared weight keeps. The nodes, the radial weights and the RSD kernel
// with its mask - the a_chi and W_RSD lookups that dominate the cost -
// are computed once and summed once per requested output. Each output's
// sum is the same code it would be alone, so filling several at once is
// bitwise the separate calls.
//
// Why the DD outputs live here and not in a separate quadrature: the
// integrand squares the summed kernel (W_gal*b1 + W_mag*ep*bmag + W_RSD),
// so the rows mix - the density-density part of C_l cannot be read off
// the full output after the fact. The low-rank non-Limber split
// (C_cl_tomo_lowrank) replaces only that DD part and must subtract it
// with the same nodes, the same mask and the same summation order as the
// full term, or the four-term combination stops cancelling at high l at
// machine precision. A caller that passes NULL for both DD outputs
// skips every DD branch and gets the plain full-plus-linear fill.
//
// Returns:
//   nothing; the results are written into the non-NULL outputs
// ---------------------------------------------------------------------------
static void C_gg_tomo_limber_work(
    const cosmo_nodes* cn_all,    // quadrature nodes per lens bin [clustering_nbin]
    const double* lx,             // multipole values (length nell)
    const double* ell_prefactor,  // l*(l+1)/(l+0.5)^2 per ell (magnification)
    const int nell,               // number of multipole values
    double** table,               // output [clustering_nbin][nell], full model (or NULL)
    double** table_lin,           // output [clustering_nbin][nell], linear term (or NULL)
    double** table_dd,            // DD part of the full model (or NULL)
    double** table_dd_lin         // DD part of the linear term (or NULL)
  )
{
  // -------------------------------------------------------------------------
  // HOD mode (include_HOD_GX = 1): the galaxies are the halo-model
  // occupation field, so the density weight is W_gal alone
  // (n_i(z) H/H0; no bias factor - the bias lives inside
  // the HOD spectra) and the power comes from halo.c:
  //
  //   density-density         W_gal^2                  p_gg(k, a, zl, zl)
  //   density-magnification   2 W_gal W_mag ep b_mag   p_gm(k, a, zl)
  //   magnification-magnif.   (W_mag ep b_mag)^2       P_delta(k, a)
  //
  // The one-loop bias expansion and the RSD term have no HOD
  // counterpart; both are off in this mode. HOD C_l^gg is Limber-only,
  // so the linear term of the non-Limber split aborts: run with
  // adopt_limber_gg = 1.
  // -------------------------------------------------------------------------
  const int hod = include_HOD_GX;
  if (1 == hod && NULL != table_lin) {
    log_fatal("HOD C_l^gg is Limber-only: set adopt_limber_gg = 1");
    exit(1);
  }
  // The DD outputs exist for the low-rank non-Limber split, and the HOD
  // galaxies have no non-Limber path at all (the check above): a DD
  // request under HOD is a wiring error, not a model choice.
  if (1 == hod && (NULL != table_dd || NULL != table_dd_lin)) {
    log_fatal("HOD C_l^gg has no DD split: set nonlimber_lowrank_gg = 0");
    exit(1);
  }
  // the HOD sums carry no node mask, so the k window cannot reach them
  if (1 == hod && 1 == gg_kwin.active) {
    log_fatal("the k window of the scale cuts needs include_HOD_GX = 0");
    exit(1);
  }

  const int nbin = redshift.clustering_nbin;

  // per-node arrays are padded to the largest node count over the bins
  int npts_max = 0;
  for (int zl=0; zl<nbin; zl++) {
    if (cn_all[zl].npts > npts_max) {
      npts_max = cn_all[zl].npts;
    }
  }

  int nonlinear_bias = 0;
  if ((NULL != table || NULL != table_dd) && 0 == hod) {
    nonlinear_bias = has_b2_galaxies();
  }

  // RSD is not part of the HOD model (see the note above)
  int rsd = 0;
  if (1 == include_RSD_GG && 0 == hod) {
    rsd = 1;
  }
  // the redshift-space counterterm enters the full model and the linear
  // term, never the DD outputs (has_alpha2_galaxies)
  int alpha2 = 0;
  if (NULL != table || NULL != table_lin) {
    alpha2 = has_alpha2_galaxies();
  }
  // the nonlinear Kaiser loops enter the linear term alone, the Limber
  // limit of the non-Limber loop rows (nl_kaiser_limber)
  int nlk = 0;
  if (NULL != table_lin && 1 == rsd && 1 == use_nonlinear_kaiser_GG) {
    nlk = 1;
  }
  // the selection term enters every output (has_selection_galaxies)
  const int sel = has_selection_galaxies();
  // -----------------------------------------------------------------------
  // Warm up all functions that lazily initialize internal static tables.
  // Must be called single-threaded before any parallel region touches them.
  // -----------------------------------------------------------------------
  {
    const cosmo_nodes* cn = &cn_all[0];
    const double a    = cn->data[CN_A][0];
    const double fK   = cn->data[CN_FK][0];
    const double hoh0 = cn->data[CN_HOVERH0][0];
    const double ell  = lx[0] + 0.5;
    (void) W_gal(a, 0, hoh0);
    (void) W_mag(a, fK, 0);
    (void) Pdelta(ell/fK, a);
    if (NULL != table_lin || NULL != table_dd_lin || 1 == alpha2) {
      (void) p_lin(ell/fK, a);
    }
    (void) gb1(0.1, 0);
    (void) gbmag(0.1, 0);
    if (1 == hod) {
      // halo.c builds its (a, ln k) tables inside its own OpenMP
      // regions; trigger the builds here, before this function's
      // parallel regions (one call fills every lens bin)
      (void) p_gg(ell/fK, a, 0, 0);
      (void) p_gm(ell/fK, a, 0);
    }
    if (1 == rsd) {
      (void) chi(limits.a_min);
      (void) a_chi(0.9);
      (void) W_RSD(100, 0.9, 0.95, 0);
    }
    if (1 == nonlinear_bias) {
      (void) gb2(0.1, 0);
      (void) gbs2(0.1, 0);
      (void) gb3(0.1, 0);
      (void) gbK(0.1, 0);
      FPT_bias_tables();
    }
    if (1 == nlk) {
      get_FPT_kaiser();
    }
  }
  const double chi_a_min = (1 == rsd) ? chi(limits.a_min) : 0.0;
  double limbias[3] = {0.0, 0.0, 0.0};
  double s4 = 0.0;
  if (1 == nonlinear_bias) {
    limbias[0] = log(FPTbias.krange[RANGE_MIN]);
    limbias[1] = log(FPTbias.krange[RANGE_MAX]);
    limbias[2] = (limbias[1] - limbias[0])/FPTbias.N;
    s4 = FPTbias.sigma4;
  }

  // -----------------------------------------------------------------------
  // Allocate precomputed arrays (padded to npts_max)
  // -----------------------------------------------------------------------
  // WB[4], the density coefficient b1 - A_sel/3, only with the selection
  // term on
  double*** WB  = (double***) malloc3d((1 == sel) ? 5 : 4, nbin, npts_max);
  // KG[3], the separable linear spectrum, exists only when a linear-term
  // output asked for it; KG[4], the linear spectrum P_lin(k, a) of the
  // counterterm in the full model, only when alpha_2 is on
  int nKG = (NULL != table_lin || NULL != table_dd_lin) ? 4 : 3;
  if (1 == alpha2) {
    nKG = 5;
  }
  double**** KG = (double****) malloc4d(nKG, nbin, nell, npts_max);
  // HOD spectra at the nodes: KH[0] = p_gg(k, a, zl, zl),
  // KH[1] = p_gm(k, a, zl)
  double**** KH = NULL;
  if (1 == hod) {
    KH = (double****) malloc4d(2, nbin, nell, npts_max);
  }
  double*** WO  = NULL;
  double**** KB = NULL;
  // the nonlinear Kaiser loops at every node: KN[0] = D^4 (P22_dt + A_t
  // + A_d), KN[1] = D^4 (P22_tt + 2 A_t) (nl_kaiser_limber)
  double**** KN = NULL;
  if (1 == nlk) {
    KN = (double****) malloc4d(2, nbin, nell, npts_max);
  }
  if (1 == nonlinear_bias) {
    WO = (double***) malloc3d(4, nbin, npts_max);
    // slot 6, with table_dd only: 1 where the FPT tables cover k, the
    // range in which the DD term adds back the sigma4 constant
    KB = (double****) malloc4d((NULL != table_dd) ? 7 : 6,
                               nbin, nell, npts_max);
  }

  // FKEM pivot per lens bin, as in C_cl_tomo (see the note there);
  // COSMO2D_FKEM_PIVOT_Z0 selects the z = 0 anchor instead.
  double apivw[MAX_SIZE_ARRAYS];
  double invgf2w[MAX_SIZE_ARRAYS];
  if (NULL != table_lin || NULL != table_dd_lin) {
    for (int i=0; i<nbin; i++) {
#ifdef COSMO2D_FKEM_PIVOT_Z0
      apivw[i] = 1.0;
#else
      apivw[i] = 1.0/(1.0 + zmean(i));
#endif
      const double gfp = growfac(apivw[i]);
      invgf2w[i] = 1.0/(gfp*gfp);
    }
  }

  // per-thread scratch of the batched P reads (Pdelta_at_a: one call per
  // node, the z half of the table read once per node instead of once per
  // multipole): KPN[2t] = the node's Limber wavenumbers, KPN[2t+1] = P
  double** KPN = (double**) malloc2d(2*omp_get_max_threads(), nell);
  #pragma omp parallel
  {
    // -----------------------------------------------------------------------
    // Precompute: lens weights and galaxy biases
    // -----------------------------------------------------------------------
    #pragma omp for collapse(2) schedule(static) nowait
    for (int zl=0; zl<nbin; zl++) {
      for (int p=0; p<npts_max; p++) {
        const cosmo_nodes* cn = &cn_all[zl];
        if (p >= cn->npts) {
          continue; // padding node: bin zl has fewer nodes
        }
        const double a = cn->data[CN_A][p];
        const double z = 1.0/a - 1.0;
        WB[0][zl][p] = W_gal(a, zl, cn->data[CN_HOVERH0][p]);
        WB[1][zl][p] = W_mag(a, cn->data[CN_FK][p], zl);
        WB[2][zl][p] = gb1(z, zl);
        WB[3][zl][p] = gbmag(z, zl);
        if (1 == sel) {
          WB[4][zl][p] = WB[2][zl][p] - gsel(zl)/3.0;
        }
        if (1 == nonlinear_bias) {
          WO[0][zl][p] = gb2(z, zl);
          WO[1][zl][p] = gbs2(z, zl);
          WO[2][zl][p] = gb3(z, zl);
          WO[3][zl][p] = gbK(z, zl);
        }
      }
    }
    // -----------------------------------------------------------------------
    // Precompute: P(k,a) of every node at every multipole, one batched read
    // per node (see KPN). Its own loop over (bin, node), since the fill
    // below runs over (bin, ell, node); nowait, because the two write
    // disjoint slots: a thread done here starts on the fill at once.
    // -----------------------------------------------------------------------
    #pragma omp for collapse(2) schedule(static) nowait
    for (int zl=0; zl<nbin; zl++) {
      for (int p=0; p<npts_max; p++) {
        const cosmo_nodes* cn = &cn_all[zl];
        if (p >= cn->npts) {
          continue; // padding node: bin zl has fewer nodes
        }
        double* restrict kn = KPN[2*omp_get_thread_num()];
        double* restrict pn = KPN[2*omp_get_thread_num() + 1];
        for (int i=0; i<nell; i++) {
          kn[i] = (lx[i] + 0.5)/cn->data[CN_FK][p];
        }
        if (NULL != table || NULL != table_dd) {
          Pdelta_at_a(cn->data[CN_A][p], kn, nell, pn);
          for (int i=0; i<nell; i++) {
            KG[0][zl][i][p] = pn[i];
          }
        }
        if (NULL != table_lin || NULL != table_dd_lin) {
          // Linear term: the separable spectrum of the FFTLog term of
          // C_cl_tomo, (D(a)/D(a_piv))^2 * P_lin(k, a_piv) anchored per
          // lens bin, never p_lin(k,a): only an identical separable
          // form on both sides lets the FFTLog/Limber pair cancel at
          // high l.
          //
          // CAMB's growth is scale dependent (massive neutrinos); the
          // scale-dependent part lives in the Limber P_delta term,
          // where the FKEM split puts it.
          const double gf = cn->data[CN_GROWFAC][p];
          p_lin_at_a(apivw[zl], kn, nell, pn);
          for (int i=0; i<nell; i++) {
            KG[3][zl][i][p] = gf*gf*invgf2w[zl]*pn[i];
          }
        }
        if (1 == alpha2 && NULL != table) {
          // the counterterm multiplies the linear spectrum at the node's
          // own scale factor, P_lin(k, a), in the full model
          p_lin_at_a(cn->data[CN_A][p], kn, nell, pn);
          for (int i=0; i<nell; i++) {
            KG[4][zl][i][p] = pn[i];
          }
        }
      }
    }
    // -----------------------------------------------------------------------
    // Precompute: RSD kernel and its support, one-loop kernels
    //
    // schedule(dynamic): the iterations cost very different amounts - a
    // padding node returns at once, a node the RSD mask drops skips
    // a_chi and W_RSD, a full node pays for all of them - so a static
    // split leaves threads idle at this loop's barrier (~4% of all cycles
    // of a des_cluster 6x2pt+N evaluation), and one thread preempted by
    // another process stalls the whole team.
    // Each iteration writes only its own (bin, ell, node) slots, so the
    // order the chunks run in cannot change a bit of the result. A chunk
    // of 128 iterations is ~50 us of work, far above the cost of taking
    // it from the shared counter.
    // -----------------------------------------------------------------------
    #pragma omp for collapse(3) schedule(dynamic, 128)
    for (int zl=0; zl<nbin; zl++) {
      for (int i=0; i<nell; i++) {
        for (int p=0; p<npts_max; p++) {
          const cosmo_nodes* cn = &cn_all[zl];
          if (p >= cn->npts) {
            continue; // padding node: bin zl has fewer nodes
          }
          const double a   = cn->data[CN_A][p];
          const double fK  = cn->data[CN_FK][p];
          const double ell = lx[i] + 0.5;
          const double k   = ell/fK;
          KG[1][zl][i][p] = 0.0;
          KG[2][zl][i][p] = 1.0;
          if (1 == hod) {
            KH[0][zl][i][p] = p_gg(k, a, zl, zl);
            KH[1][zl][i][p] = p_gm(k, a, zl);
          }
          if (1 == rsd) {
            // two-radius sampling: see the W_RSD note in
            // C_gs_tomo_limber_work. The mask: the distance tables
            // cover a >= limits.a_min, i.e. chi <= chi(a_min); a node
            // whose second radius chi_1 reaches beyond that cannot be
            // converted by a_chi, so the whole node is masked to zero
            // instead of extrapolated.
            const double chi_0 = ell/k;
            const double chi_1 = (ell + 1.0)/k;
            if (chi_1 > chi_a_min) {
              KG[2][zl][i][p] = 0.0;
            }
            else {
              const double a_0 = a_chi(chi_0);
              const double a_1 = a_chi(chi_1);
              KG[1][zl][i][p] = W_RSD(ell, a_0, a_1, zl);
              if (1 == sel) {
                // the selection's mu^2 part rides the RSD kernel
                KG[1][zl][i][p] += gsel(zl)*W_RSD_unit(ell, a_0, a_1, zl);
              }
            }
          }
          if (1 == gg_kwin.active) {
            // the k window rides the node mask, which every non-HOD sum
            // below multiplies: the node threshold k_max/D(a), or the
            // bin's own inside a non-Limber core (see gg_kwin)
            const double K = (1 == gg_kwin.per_bin) ?
                             gg_kwin.Kbin[zl] :
                             gg_kwin.kmax/cn->data[CN_GROWFAC][p];
            KG[2][zl][i][p] *= gg_kwin_pass(k, K);
          }
          if (1 == nlk) {
            nl_kaiser_limber(k, cn->data[CN_GROWFAC][p],
                             &KN[0][zl][i][p], &KN[1][zl][i][p]);
          }
          if (1 == nonlinear_bias) {
            const double lnk = log(k);
            const int in = (lnk >= limbias[0] && lnk <= limbias[1]);
            const double* lb = limbias;
            const int N = FPTbias.N;
            // sigma4 subtractions: the quadratic-operator spectra tend
            // to constants as k -> 0 (two Wick contractions of two
            // P_lin factors; each s^2 leg contributes the k -> 0 limit
            // of the tidal kernel, S2(q, -q) = 2/3):
            //   P_d2d2 -> 2*sigma4
            //   P_d2s2 -> (2/3)*2*sigma4  = 4/3*sigma4
            //   P_s2s2 -> (2/3)^2*2*sigma4 = 8/9*sigma4
            // with sigma4 = P_d2d2(k_min)/2 (pt_cfastpt.c). Subtracting
            // exactly these limits renormalizes the operators so every
            // one-loop correlator vanishes at large scales instead of
            // adding a constant, shot-noise-like power.
            KB[0][zl][i][p] = in ?
              interpol1d(FPTbias.tab[0], N, lb[0], lb[1], lb[2], lnk) : 0.0;
            KB[1][zl][i][p] = in ?
              interpol1d(FPTbias.tab[1], N, lb[0], lb[1], lb[2], lnk) - 2.*s4 : 0.0;
            KB[2][zl][i][p] = in ?
              interpol1d(FPTbias.tab[2], N, lb[0], lb[1], lb[2], lnk) : 0.0;
            KB[3][zl][i][p] = in ?
              interpol1d(FPTbias.tab[3], N, lb[0], lb[1], lb[2], lnk) - 4./3.*s4 : 0.0;
            KB[4][zl][i][p] = in ?
              interpol1d(FPTbias.tab[4], N, lb[0], lb[1], lb[2], lnk) - 8./9.*s4 : 0.0;
            KB[5][zl][i][p] = in ?
              interpol1d(FPTbias.tab[5], N, lb[0], lb[1], lb[2], lnk) : 0.0;
            if (NULL != table_dd) {
              KB[6][zl][i][p] = in ? 1.0 : 0.0;
            }
          }
        }
      }
    }
  }

  // -----------------------------------------------------------------------
  // Main integration loop. Row pointers are hoisted so the inner index
  // walks contiguous rows; restrict promises no aliasing (no reload
  // checks).
  // -----------------------------------------------------------------------
  #pragma omp parallel for collapse(2) schedule(static)
  for (int zl=0; zl<nbin; zl++) {
    for (int i=0; i<nell; i++) {
      const cosmo_nodes* cn = &cn_all[zl];
      const int npts = cn->npts; // the nodes of bin zl
      const double ell = lx[i] + 0.5;
      const double ep  = ell_prefactor[i];

      const double* restrict fK     = cn->data[CN_FK];
      const double* restrict dchida = cn->data[CN_DCHIDA];
      const double* restrict wt     = cn->data[CN_WT];
      const double* restrict WGAL   = WB[0][zl];
      const double* restrict WMAG   = WB[1][zl];
      const double* restrict b1     = WB[2][zl];
      const double* restrict bmag   = WB[3][zl];
      const double* restrict WRSD   = KG[1][zl][i];
      const double* restrict mask   = KG[2][zl][i];
      // the density coefficient of the linear rows: b1 - A_sel/3 with the
      // selection term on, b1 itself otherwise (the one-loop terms keep
      // b1 either way)
      const double* restrict b1e    = (1 == sel) ? WB[4][zl] : WB[2][zl];

      // o = 0: the full model into table (PK = P_delta);
      // o = 1: the linear term into table_lin (PK = the separable P_lin;
      //        no HOD and no one-loop galaxy bias, so its base is the
      //        plain sum - the enabled counterterm and velocity-loop
      //        additions follow in their own sums below);
      // o = 2: the DD part of the full model into table_dd (PK =
      //        P_delta, kernel W_gal*b1 alone, one-loop terms kept);
      // o = 3: the DD part of the linear term into table_dd_lin (PK =
      //        the separable P_lin, kernel W_gal*b1 alone).
      // The DD sums keep the RSD reach mask of the full sums: the pair
      // (full - DD) must recover the magnification and RSD rows plus
      // the intended density residual (the constant of the DD branch
      // below) and nothing else, so both sides drop the same masked
      // nodes.
      for (int o=0; o<4; o++) {
        double** out = (0 == o) ? table :
                       (1 == o) ? table_lin :
                       (2 == o) ? table_dd : table_dd_lin;
        if (NULL == out) {
          continue;
        }
        const double* restrict PK =
            (0 == o || 2 == o) ? KG[0][zl][i] : KG[3][zl][i];

        double sum = 0.0;
        if (0 == o && 1 == hod) {
          /* PHYSICAL DERIVATION & LOGIC FLOW
             1. galaxy density weight  W_d = W_gal    (no bias factor)
             2. magnification weight   W_m = W_mag ell_prefactor b_mag
             3. Limber sum over the nodes p:
                C_l^gg += [W_d^2 p_gg + 2 W_d W_m p_gm + W_m^2 P_delta]
                          (dchi/da) w_p / f_K^2                          */
          const double* restrict PGG = KH[0][zl][i];
          const double* restrict PGM = KH[1][zl][i];
          #pragma omp simd reduction(+:sum)
          for (int p=0; p<npts; p++) {
            const double Wd = WGAL[p];
            const double Wm = WMAG[p]*ep*bmag[p];
            const double P2 = Wd*Wd*PGG[p] + 2.0*Wd*Wm*PGM[p] + Wm*Wm*PK[p];
            sum += (P2*dchida[p]/(fK[p]*fK[p]))*wt[p];
          }
        }
        else if (0 == o && 1 == nonlinear_bias) {
          const double* restrict growfac = cn->data[CN_GROWFAC];
          const double* restrict b2   = WO[0][zl];
          const double* restrict bs2  = WO[1][zl];
          const double* restrict b3   = WO[2][zl];
          const double* restrict bk   = WO[3][zl];
          const double* restrict d1d2 = KB[0][zl][i];
          const double* restrict d2d2 = KB[1][zl][i];
          const double* restrict d1s2 = KB[2][zl][i];
          const double* restrict d2s2 = KB[3][zl][i];
          const double* restrict s2s2 = KB[4][zl][i];
          const double* restrict d1p3 = KB[5][zl][i];
          // One-loop coefficients from squaring
          //   delta_g = b1 d + (b2/2) d^2 + (bs2/2) s^2 + (b3/2) psi3:
          // operator autos get (1/2)^2 = 1/4, the b2-bs2 cross gets
          // 2*(1/2)*(1/2) = 1/2, operator-b1 crosses get 2*(1/2) = 1.
          #pragma omp simd reduction(+:sum)
          for (int p=0; p<npts; p++) {
            const double W = WGAL[p]*b1e[p] + WMAG[p]*ep*bmag[p] + WRSD[p];
            const double k = ell/fK[p];
            const double g4 = growfac[p]*growfac[p]*growfac[p]*growfac[p];
            const double oneloop = (WGAL[p]*WGAL[p])*
              (g4*(b1[p]*b2[p]*d1d2[p] + 0.25*b2[p]*b2[p]*d2d2[p] +
                   b1[p]*bs2[p]*d1s2[p] + 0.5*b2[p]*bs2[p]*d2s2[p] +
                   0.25*bs2[p]*bs2[p]*s2s2[p] + b1[p]*b3[p]*d1p3[p]) +
               (2*b1[p]*bk[p]*k*k*PK[p]));
            sum += mask[p]*((W*W*PK[p] + oneloop)*dchida[p]/(fK[p]*fK[p]))*wt[p];
          }
        }
        else if (2 == o && 1 == nonlinear_bias) {
          // The DD twin of the one-loop body above: the squared kernel
          // keeps the density row W_gal*b1 alone (no magnification, no
          // RSD), while the one-loop terms stay - they are density
          // correlators, so they belong entirely to the DD part. Same
          // mask, same node order.
          //
          // One difference: this term uses the templates without the
          // sigma4 subtractions. Only the low-rank split asks for it,
          // and it must match that split's factorization, which drops
          // the subtractions so sqrt(P_g) exists (see
          // C_gg_lowrank_decomp_work). Writing the bookkeeping out,
          // with A = (sigma4/2) D^4 (b2 + 2 bs2/3)^2 >= 0 on the FPT
          // k range (KB slot 6 marks it; A = 0 outside):
          //
          //   P_unsub = P_sub + A.
          //
          // The full output sums the subtracted P_sub and this DD
          // output the unsubtracted P_unsub, so C_l(full) - C_l(DD) is
          // the magnification and RSD rows minus the Limber projection
          // of A - minus, not plus, because the add-back sits here.
          // The restored term is P_wn = -A: a deterministic
          // renormalization constant, not a catalogue shot-noise
          // variance. In this auto formula A >= 0; the cross-pair
          // counterpart carries one c from each bin and can take
          // either sign (C_gg_cross_tomo_limber_work). A constant's
          // Limber and non-Limber projections agree for the full k
          // integral (Bessel closure), which is what lets the splice
          // restore it through its Limber terms; the IR k window
          // breaks that identity, and C_gg_kwindow_white_noise_ells
          // repairs it.
          const double* restrict growfac = cn->data[CN_GROWFAC];
          const double* restrict b2   = WO[0][zl];
          const double* restrict bs2  = WO[1][zl];
          const double* restrict b3   = WO[2][zl];
          const double* restrict bk   = WO[3][zl];
          const double* restrict d1d2 = KB[0][zl][i];
          const double* restrict d2d2 = KB[1][zl][i];
          const double* restrict d1s2 = KB[2][zl][i];
          const double* restrict d2s2 = KB[3][zl][i];
          const double* restrict s2s2 = KB[4][zl][i];
          const double* restrict d1p3 = KB[5][zl][i];
          const double* restrict inr  = KB[6][zl][i];
          #pragma omp simd reduction(+:sum)
          for (int p=0; p<npts; p++) {
            const double Wdd = WGAL[p]*b1e[p];
            const double k = ell/fK[p];
            const double g4 = growfac[p]*growfac[p]*growfac[p]*growfac[p];
            const double c2 = b2[p] + (2.0/3.0)*bs2[p];
            const double oneloop = (WGAL[p]*WGAL[p])*
              (g4*(b1[p]*b2[p]*d1d2[p] + 0.25*b2[p]*b2[p]*d2d2[p] +
                   b1[p]*bs2[p]*d1s2[p] + 0.5*b2[p]*bs2[p]*d2s2[p] +
                   0.25*bs2[p]*bs2[p]*s2s2[p] + b1[p]*b3[p]*d1p3[p] +
                   inr[p]*0.5*s4*c2*c2) +
               (2*b1[p]*bk[p]*k*k*PK[p]));
            sum += mask[p]*
              ((Wdd*Wdd*PK[p] + oneloop)*dchida[p]/(fK[p]*fK[p]))*wt[p];
          }
        }
        else if (o < 2) {
          #pragma omp simd reduction(+:sum)
          for (int p=0; p<npts; p++) {
            const double W = WGAL[p]*b1e[p] + WMAG[p]*ep*bmag[p] + WRSD[p];
            sum += mask[p]*((W*W*PK[p])*dchida[p]/(fK[p]*fK[p]))*wt[p];
          }
        }
        else {
          // DD part without one-loop bias (o = 2 with linear-only
          // galaxies, and always o = 3): the density row alone against
          // this output's PK, under the same mask.
          #pragma omp simd reduction(+:sum)
          for (int p=0; p<npts; p++) {
            const double Wdd = WGAL[p]*b1e[p];
            sum += mask[p]*((Wdd*Wdd*PK[p])*dchida[p]/(fK[p]*fK[p]))*wt[p];
          }
        }
        // The redshift-space counterterm of the full model (o = 0) and
        // of the linear term (o = 1), see has_alpha2_galaxies: the
        // linear kernel W_gal*b1 + W_RSD times the RSD kernel, against
        // k^2 P_lin, with the bin's alpha_2 applied to the finished sum.
        // A separate sum, so the terms above keep their exact order.
        if (1 == alpha2 && o < 2) {
          const double* restrict PL =
              (0 == o) ? KG[4][zl][i] : KG[3][zl][i];
          double sum_ct = 0.0;
          #pragma omp simd reduction(+:sum_ct)
          for (int p=0; p<npts; p++) {
            const double k = ell/fK[p];
            const double delta1 = WGAL[p]*b1[p] + WRSD[p];
            const double ct = k*k*delta1*WRSD[p]*PL[p];
            sum_ct += mask[p]*(ct*dchida[p]/(fK[p]*fK[p]))*wt[p];
          }
          sum += galpha2(zl)*sum_ct;
        }
        // The nonlinear Kaiser loops of the linear term (o = 1): the
        // density x RSD and RSD x RSD rows against the loop spectra, in a
        // separate sum so the terms above keep their exact order
        if (1 == nlk && 1 == o) {
          const double* restrict ldt = KN[0][zl][i];
          const double* restrict ltt = KN[1][zl][i];
          double sum_nlk = 0.0;
          for (int p=0; p<npts; p++) {
            const double Wdd  = WGAL[p]*b1[p];
            const double loop = 2.0*Wdd*WRSD[p]*ldt[p] +
                                WRSD[p]*WRSD[p]*ltt[p];
            sum_nlk += mask[p]*(loop*dchida[p]/(fK[p]*fK[p]))*wt[p];
          }
          sum += sum_nlk;
        }
        out[zl][i] = sum;
      }
    }
  }
  free(WB); free(KG); free(KPN);
  if (WO != NULL) free(WO);
  if (KB != NULL) free(KB);
  if (KH != NULL) {
    free(KH);
  }
  if (KN != NULL) {
    free(KN);
  }
}

// ---------------------------------------------------------------------------
// Batch galaxy-clustering Limber C_l^gg (auto spectra) at arbitrary
// multipole values: the entry point of C_gg_tomo_limber_work.
//
// Builds the Gauss-Legendre nodes of each lens bin on [amin_lens,
// amax_lens], with resolution selected by Ntable.high_def_integration
// and refined by Ntable.integration_accuracy_gg.
// Magnification extends the support: those bins get a separate rule on
// the foreground (see create_cosmo_nodes_lens). Also builds the prefactor
// l (l+1)/(l + 1/2)^2, then calls C_gg_tomo_limber_work.
//
// Four outputs, each may be NULL:
//   out        - the full model (P_delta, one-loop galaxy bias);
//   out_lin    - the linear term that the non-Limber C_cl_tomo subtracts,
//                (D(a)/D(a_piv))^2 * P_lin(k, a_piv) per lens bin, b1 only;
//   out_dd     - the density-density part of the full model (kernel
//                W_gal*b1 alone, one-loop terms kept);
//   out_dd_lin - the density-density part of the linear term.
// With several, one pass shares the nodes, the radial weights and the RSD
// kernel between them (see C_gg_tomo_limber_work), bitwise the separate
// calls. The DD outputs exist for the low-rank non-Limber split
// (C_cl_tomo_lowrank), which replaces only the density-density part of
// the FKEM combination and must subtract Limber DD terms built from the
// same quadrature.
//
// Example: C_cl_tomo_lowrank calls it once with ells = 0, 1, ...,
// lowrank_lmax - 1 to get all four Limber terms of its split for every
// lens bin at once; C_cl_tomo gets its two through the thin wrapper
// below.
//
// Cache invalidation:
// the static Gauss-Legendre table w, whose size is selected by
// abs(Ntable.high_def_integration) and Ntable.integration_accuracy_gg,
// rebuilds when Ntable.random changes; the per-lens-bin cosmo_nodes are
// rebuilt on every call (they depend on the current cosmology).
//
// Parameters:
//   ells  - multipole values, length nell (need not be integers)
//   nell  - number of multipole values
//   NSIZE - number of gg power spectra; must equal redshift.clustering_nbin
//           (auto spectra only)
//   out        - output [NSIZE][nell], the full model, indexed out[nz][i]
//                (NULL: not computed)
//   out_lin    - output [NSIZE][nell], the linear term (NULL: not computed)
//   out_dd     - output [NSIZE][nell], the DD part of the full model
//                (NULL: not computed)
//   out_dd_lin - output [NSIZE][nell], the DD part of the linear term
//                (NULL: not computed)
//
// Returns:
//   nothing; the results are written into the non-NULL outputs
// ---------------------------------------------------------------------------
void C_gg_tomo_limber_nl_lin_dd_nointerp_ells(
    const double* ells,      // array of multipole values (length nell)
    const int nell,          // number of multipole values
    const int NSIZE,         // number of gg power spectra
    double** out,            // output [NSIZE][nell], full model (or NULL)
    double** out_lin,        // output [NSIZE][nell], linear term (or NULL)
    double** out_dd,         // [NSIZE][nell], DD of the full model (or NULL)
    double** out_dd_lin      // [NSIZE][nell], DD of the linear term (or NULL)
  )
{
  static gsl_integration_glfixed_table* w = NULL;
  static uint64_t cache[MAX_SIZE_ARRAYS];
  if (NULL == w || fdiff2(cache[0], Ntable.random)) {
    // ladder order times integration_accuracy_gg; up to two panels per
    // lens bin (create_cosmo_nodes_lens)
    const int hdi = abs(Ntable.high_def_integration);
    const int szint = (0 == hdi) ? 128 :
                         (1 == hdi) ? 256 :
                         (2 == hdi) ? 512 :
                         (hdi <= 4) ? 1024 :
                         (5 == hdi) ? 2048 :
                         (6 == hdi) ? 4096 : 8192;
    if (w != NULL) gsl_integration_glfixed_table_free(w);
    w = malloc_gslint_glfixed_scaled(szint, Ntable.integration_accuracy_gg,
        2, "integration_accuracy_gg");
    cache[0] = Ntable.random;
  }
  if (NSIZE != redshift.clustering_nbin) {
    log_fatal("NSIZE = %d != clustering_nbin = %d (auto spectra only)",
              NSIZE, redshift.clustering_nbin);
    exit(1);
  }
  if (nell <= 0) {
    log_fatal("nell = %d <= 0", nell); exit(1);
  }
  if (NULL == out && NULL == out_lin &&
      NULL == out_dd && NULL == out_dd_lin) {
    log_fatal("no output requested"); exit(1);
  }

  cosmo_nodes cn_all[redshift.clustering_nbin];
  for (int zl=0; zl<redshift.clustering_nbin; zl++) {
    const double amin = amin_lens(zl);
    const double amax = amax_lens(zl);
    if (!(amin>0) || !(amin<1) || !(amax>0) || !(amax<1)) {
      log_fatal("0 < amin/amax < 1 not true"); exit(1);
    }
    if (!(amin < amax)) {
      log_fatal("amin < amax not true"); exit(1);
    }
    cn_all[zl] = create_cosmo_nodes_lens(zl, w);
  }

  double* ep = (double*) malloc1d(nell);
  for (int i=0; i<nell; i++) {
    ep[i] = ells[i]*(ells[i] + 1.)/((ells[i] + 0.5)*(ells[i] + 0.5));
  }

  C_gg_tomo_limber_work(cn_all, ells, ep, nell,
                        out, out_lin, out_dd, out_dd_lin);

  free(ep);
  for (int zl=0; zl<redshift.clustering_nbin; zl++) {
    free_cosmo_nodes(&cn_all[zl]);
  }
}

// ---------------------------------------------------------------------------
// The two FKEM outputs of C_gg_tomo_limber_nl_lin_dd_nointerp_ells:
// full model and linear term, no DD split. This wrapper passes NULL
// for both DD outputs, so the engine skips every DD branch.
// ---------------------------------------------------------------------------
void C_gg_tomo_limber_nl_lin_nointerp_ells(
    const double* ells,      // array of multipole values (length nell)
    const int nell,          // number of multipole values
    const int NSIZE,         // number of gg power spectra
    double** out,            // output [NSIZE][nell], full model (or NULL)
    double** out_lin         // output [NSIZE][nell], linear term (or NULL)
  )
{
  C_gg_tomo_limber_nl_lin_dd_nointerp_ells(ells, nell, NSIZE,
                                           out, out_lin, NULL, NULL);
}

// ---------------------------------------------------------------------------
// One of the two outputs of C_gg_tomo_limber_nl_lin_nointerp_ells:
// use_linear_ps = 0 the full model, 1 the linear term of the non-Limber
// split.
//
// Parameters:
//   ells  - multipole values, length nell (need not be integers)
//   nell  - number of multipole values
//   NSIZE - number of gg power spectra (= redshift.clustering_nbin)
//   use_linear_ps - 1 = linear term of the non-Limber split, 0 = full model
//   out   - output [NSIZE][nell], indexed out[nz][i]
//
// Returns:
//   nothing; the result is written into out
// ---------------------------------------------------------------------------
void C_gg_tomo_limber_linpsopt_nointerp_ells(
    const double* ells,      // array of multipole values (length nell)
    const int nell,          // number of multipole values
    const int NSIZE,         // number of gg power spectra
    const int use_linear_ps, // 1 = P_lin, no one-loop bias; 0 = full model
    double** out             // output [NSIZE][nell]
  )
{
  if (0 == use_linear_ps) {
    C_gg_tomo_limber_nl_lin_nointerp_ells(ells, nell, NSIZE, out, NULL);
  }
  else {
    C_gg_tomo_limber_nl_lin_nointerp_ells(ells, nell, NSIZE, NULL, out);
  }
}

// ---------------------------------------------------------------------------
// Batch galaxy-clustering Limber C_l^gg (full model) at arbitrary multipole
// values: C_gg_tomo_limber_linpsopt_nointerp_ells with use_linear_ps = 0.
// Used by the interpolation table of C_gg_tomo_limber, the Fourier-space
// data vectors, the notebook wrapper C_gg_tomo_limber_cpp, and
// C_gg_tomo_limber_nointerp_batch.
//
// Parameters:
//   ells  - multipole values, length nell (need not be integers)
//   nell  - number of multipole values
//   NSIZE - number of gg power spectra (= redshift.clustering_nbin)
//   out   - output [NSIZE][nell], indexed out[nz][i]
//
// Returns:
//   nothing; the result is written into out
// ---------------------------------------------------------------------------
void C_gg_tomo_limber_nointerp_ells(
    const double* ells,  // array of multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of gg power spectra
    double** out         // output [NSIZE][nell]
  )
{
  C_gg_tomo_limber_linpsopt_nointerp_ells(ells, nell, NSIZE, 0, out);
}

// ---------------------------------------------------------------------------
// Batch galaxy-clustering Limber C_l^gg at the integer multipoles
// l = lmin, ..., lmax-1, written at their own index: Cl[nz][l].
// Thin wrapper around C_gg_tomo_limber_nointerp_ells.
//
// Example: w_gg_tomo (like.adopt_limber[LIMBER_GG] = 1) calls it with lmin = 1 and
// lmax = limits.LMIN_tab = 20 for the multipoles below the interpolation
// table; Cl[nz][0] is left untouched.
//
// Parameters:
//   lmin  - first multipole (inclusive)
//   lmax  - last multipole (exclusive)
//   NSIZE - number of gg power spectra (= redshift.clustering_nbin)
//   Cl    - output [NSIZE][>= lmax], indexed Cl[nz][l]
//
// Returns:
//   nothing; the result is written into Cl
// ---------------------------------------------------------------------------
void C_gg_tomo_limber_nointerp_batch(
    const int lmin,   // first multipole (inclusive)
    const int lmax,   // last multipole (exclusive)
    const int NSIZE,  // number of gg power spectra (= clustering_nbin)
    double** Cl       // output [NSIZE][>=lmax], indexed as Cl[nz][l]
  )
{
  const int nell = lmax - lmin;
  if (nell <= 0) {
    log_fatal("lmax = %d <= lmin = %d", lmax, lmin);
    exit(1);
  }
  double* lx = (double*) malloc1d(nell);
  for (int i=0; i<nell; i++) {
    lx[i] = (double)(lmin + i);
  }
  double** tmp = (double**) malloc2d(NSIZE, nell);

  C_gg_tomo_limber_nointerp_ells(lx, nell, NSIZE, tmp);

  for (int k=0; k<NSIZE; k++) {
    for (int i=0; i<nell; i++) {
      Cl[k][lmin+i] = tmp[k][i];
    }
  }
  free(tmp); free(lx);
}

// ---------------------------------------------------------------------------
// Shared state between C_gg_tomo_limber (which builds the interpolation table)
// and C_gg_tomo_limber_fill (which reads it to fill Cl arrays at ~100k ell
// values for real-space correlation functions).
//
//   tab     - pointer to the cached table[clustering_nbin][nell]
//             (owned by C_gg_tomo_limber's static, auto-correlations only)
//   lim[0]  - log(l_min) of the interpolation grid
//   lim[1]  - log(l_max) of the interpolation grid
//   lim[2]  - uniform spacing in log(l): (lim[1] - lim[0]) / (nell - 1)
//   nell    - number of grid points in the interpolation table
// ---------------------------------------------------------------------------
static struct { double** tab; double lim[3]; int nell; } gg_ = {0};

// ---------------------------------------------------------------------------
// Galaxy clustering angular power spectrum C_l^gg with interpolation
// (auto spectra only: ni must equal nj).
//
// Builds the (lens bin, log ell) table with one
// C_gg_tomo_limber_nointerp_ells call (log-spaced grid,
// Ntable.N_ell[NODES_DENSE] points covering l = LMIN_tab..LMAX), then
// caches it for subsequent lookups. Returns the interpolated value at
// the requested l via interpol1d.
//
// Why the table is shared through the gg_ static struct: the
// real-space projection (w_gg_tomo) needs C_l at every integer
// multipole up to Ntable.LMAX ~ 1e5, for every tomographic pair,
// inside its Legendre/Hankel sums - millions of table reads per
// likelihood evaluation. Only the vectorized batch reader
// (C_gg_tomo_limber_fill, which runs the interpol1d linear read four
// multipoles at a time through AVX2 gathers) sustains that rate;
// calling this function one multipole at a time would dominate the
// whole evaluation.
//
// The struct is how the table travels between the two functions.
// The builder (this function) and the reader (the _fill) never call
// each other - the real-space projection calls the builder once to
// refresh the table and then the reader, the C_ell paths call only the
// builder - so no argument list connects them. Instead the
// builder publishes the table pointer and the grid geometry (the
// ln(ell) limits, spacing and node count) in the file-scope struct,
// and the reader picks them up there.
//
// The table keeps the exact per-node quadrature at every one of its
// N_ell nodes: do not apply the internal coarse-grid upsampling of the
// ss/gs tables here (Ntable.N_ell[NODES_COARSE]) - the clustering auto
// spectra carry BAO wiggles in exactly the ell range the spline would
// smooth over.
//
// Cache invalidation:
// the static table and grid limits rebuild when the
// table is NULL or Ntable.random changes; the values refill when any of
// cosmology.random, nuisance.random_photoz_clustering,
// redshift.random_clustering, Ntable.random,
// nuisance.random_galaxy_bias, include_HOD_GX, or redshift.random_shear
// (with magnification the source n(z) sets the lens range) change.
//
// Parameters:
//   l  - multipole moment (continuous; outside the grid the lookup warns
//        and extrapolates)
//   ni - first lens redshift bin
//   nj - second lens redshift bin (must equal ni)
//
// Returns:
//   C_l^gg of lens bin ni (auto spectrum)
// ---------------------------------------------------------------------------
double C_gg_tomo_limber(
    const double l,   // multipole moment (continuous, interpolated)
    const int ni,     // first lens redshift bin
    const int nj      // second lens redshift bin (must equal ni)
  )
{ // cross redshift bin not supported
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static double** table = NULL;
  static int nell;
  static int NSIZE;
  static double lim[3];
  // the k window serves the Fourier scale cuts only; this cached
  // real-space table must never store windowed spectra
  if (1 == gg_kwin.active) {
    log_fatal("%s: the k window is on (Fourier scale cuts only)", __func__);
    exit(1);
  }

  // one row per lens bin: cache[7] holds the bin count of the tables
  if (NULL == table ||
      fdiff2(cache[3], Ntable.random) ||
      cache[7] != (uint64_t) redshift.clustering_nbin) {
    nell   = Ntable.N_ell[NODES_DENSE];
    NSIZE  = redshift.clustering_nbin;
    lim[0] = log(fmax(limits.LMIN_tab, 1.0));
    lim[1] = log(Ntable.LMAX + 1);
    lim[2] = (lim[1] - lim[0]) / ((double) nell - 1.0);
    if (table != NULL) free(table);
    table = (double**) malloc2d(NSIZE, nell);
    
    gg_.tab    = table;
    gg_.lim[0] = lim[0];
    gg_.lim[1] = lim[1];
    gg_.lim[2] = lim[2];
    gg_.nell   = nell;
  }

  if (fdiff2(cache[0], cosmology.random) ||
      fdiff2(cache[1], nuisance.random_photoz_clustering) ||
      fdiff2(cache[2], redshift.random_clustering) ||
      fdiff2(cache[3], Ntable.random) ||
      fdiff2(cache[4], nuisance.random_galaxy_bias) ||
      fdiff2(cache[5], (uint64_t) include_HOD_GX) ||
      // redshift.random_shear: with magnification bias on, amax_lens
      // (redshift_spline.c) ends the lens range at the source z_min,
      // so a new source n(z) alone moves these integrals
      fdiff2(cache[6], redshift.random_shear) ||
      cache[7] != (uint64_t) redshift.clustering_nbin)
  {
    double* lx = (double*) malloc1d(nell);
    for (int i=0; i<nell; i++) {
      lx[i] = exp(lim[0] + i*lim[2]);
    }
    C_gg_tomo_limber_nointerp_ells(lx, nell, NSIZE, table);
    free(lx);
    cache[0] = cosmology.random;
    cache[1] = nuisance.random_photoz_clustering;
    cache[2] = redshift.random_clustering;
    cache[3] = Ntable.random;
    cache[4] = nuisance.random_galaxy_bias;
    cache[5] = (uint64_t) include_HOD_GX;
    cache[6] = redshift.random_shear;
    cache[7] = (uint64_t) redshift.clustering_nbin;
  }

  if (ni < 0 || ni > redshift.clustering_nbin - 1 || 
      nj < 0 || nj > redshift.clustering_nbin - 1) {
    log_fatal("error in selecting bin number (ni,nj) = [%d,%d]",ni,nj); exit(1);
  }
  if (ni != nj) {
    log_fatal("cross-tomography not supported"); exit(1);
  }
  const double lnl = log(l);
  if (lnl < lim[0]) {
    log_warn("l = %e < lmin = %e. Extrapolation adopted", l, exp(lim[0]));
  }
  if (lnl > lim[1]) {
    log_warn("l = %e > lmax = %e. Extrapolation adopted", l, exp(lim[1]));
  }
  const int q = ni; // cross redshift bin not supported; not using N_CL(ni, nj)
  if (q < 0 || q > NSIZE - 1) {
    log_fatal("internal logic error in selecting bin number");
    exit(1);
  }  
  return interpol1d(table[q], nell, lim[0], lim[1], lim[2], lnl);
}

// ---------------------------------------------------------------------------
// Fast batch interpolation of the galaxy clustering C_l table at integer
// multipoles. Called by w_gg_tomo to fill ~100k ell values for the Hankel
// transform C_l -> w(theta). Uses limber_fill_interp which processes 4 ells
// per iteration via AVX2 gather instructions (i32gather_pd).
//
// Requires C_gg_tomo_limber to have been called first to populate gg_.tab.
//
// Parameters:
//   nz     - lens bin index (0..clustering_nbin-1)
//   lmin   - first multipole to fill (inclusive)
//   lmax   - last multipole to fill (exclusive)
//   ln_ell - precomputed log(l) array, indexed by l
//   out    - output C_l array, indexed by l
//
// Returns:
//   nothing; the interpolated C_l are written into out at indices
//   lmin..lmax-1
// ---------------------------------------------------------------------------
void C_gg_tomo_limber_fill(
    const int nz,                    // lens bin index (0..clustering_nbin-1)
    const int lmin,                  // first multipole to fill (inclusive)
    const int lmax,                  // last multipole to fill (exclusive)
    const double* restrict ln_ell,   // precomputed log(l) array, indexed by l
    double* restrict out             // output C_l array, indexed by l
  )
{
  const double* tab[1] = { gg_.tab[nz] };
  double* dst[1] = { out };
  limber_fill_interp(1, tab, dst, lmin, lmax, ln_ell,
                     gg_.lim[0], 1.0/gg_.lim[2], gg_.nell);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// GK = GALAXY x CMB LENSING
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Core workhorse for all galaxy x CMB-lensing C_l computations (the interp
// table in C_gk_tomo_limber and the low-ell batch in
// C_gk_tomo_limber_nointerp_batch).
//
// Same design as C_gg_tomo_limber_work with one galaxy leg replaced by the
// CMB convergence kernel: precompute all expensive quantities on a fixed
// grid of quadrature points, then evaluate the Limber integral for every
// (ell, lens bin) combination with SIMD-vectorized inner loops.
//
// Computes, per lens bin and multipole l, with ep = l(l+1)/(l+0.5)^2 and
// k = (l + 1/2)/fK(a):
//
//   C_l^gk = ep * int da (dchida/fK^2) W_k *
//            [ (W_gal b1 + W_mag ep bmag + W_RSD) P_delta
//              + W_gal (D^4 (b2/2 P_d1d2 + bs2/2 P_d1s2 + b3/2 P_d1p3)
//                       + bK k^2 P_delta) ]
//
// The one-loop bias terms (second line) enter only when has_b2_galaxies()
// and read the FPTbias tables (zero outside their k range, as in the gg
// batch). RSD is gated on the file-scope include_RSD_GK with the same
// reach mask as the gg batch. HOD is not implemented here (log_fatal),
// unlike the gg batch, which has an HOD branch.
//
// Memory layout (npts = npts_max, the largest node count over the lens
// bins, as in the gg batch: each bin's sum runs over its own nodes):
//   WB[5][clustering_nbin][npts]        W_gal, W_mag, b1, bmag, W_k
//   WO[4][clustering_nbin][npts]        b2, bs2, b3, bK    (one-loop only)
//   KG[3][clustering_nbin][nell][npts]  PK, W_RSD, mask
//   KB[3][clustering_nbin][nell][npts]  P_d1d2, P_d1s2, P_d1p3
//                                       (one-loop only; zero outside the
//                                       FPTbias k range)
//
// Cache invalidation:
// none here - every input arrives precomputed; the
// warm-up prelude initializes the lazily-built statics of the kernel and
// power-spectrum functions single-threaded before the parallel regions.
//
// Parameters:
//   cn_all        - quadrature nodes per lens bin [clustering_nbin]
//   lx            - multipole values (length nell)
//   ell_prefactor - l*(l+1)/(l+0.5)^2 per multipole (length nell)
//   nell          - number of multipole values
//   table         - output [clustering_nbin][nell]
//
// Returns:
//   nothing; the result is written into table
// ---------------------------------------------------------------------------
static void C_gk_tomo_limber_work(
    const cosmo_nodes* cn_all,    // quadrature nodes per lens bin
    const double* lx,             // multipole values (length nell)
    const double* ell_prefactor,  // l*(l+1)/(l+0.5)^2 per ell
    const int nell,               // number of multipole values
    double** table                // output [clustering_nbin][nell]
  )
{
  // the lens kernel has no selection term (has_selection_galaxies)
  selection_unsupported("the gk spectra (C_gk_tomo_limber_work)");
  if (1 == include_HOD_GX) {
    log_fatal("HOD not implemented in the batched gk path"); exit(1);
  }
  const int nbin = redshift.clustering_nbin;
  const int nonlinear_bias = has_b2_galaxies();

  // per-node arrays are padded to the largest node count over the bins
  int npts_max = 0;
  for (int zl=0; zl<nbin; zl++) {
    if (cn_all[zl].npts > npts_max) {
      npts_max = cn_all[zl].npts;
    }
  }
  // -----------------------------------------------------------------------
  // Warm up all functions that lazily initialize internal static tables.
  // Must be called single-threaded before any parallel region touches them.
  // -----------------------------------------------------------------------
  {
    const cosmo_nodes* cn = &cn_all[0];
    const double a    = cn->data[CN_A][0];
    const double fK   = cn->data[CN_FK][0];
    const double hoh0 = cn->data[CN_HOVERH0][0];
    const double ell  = lx[0] + 0.5;
    (void) W_gal(a, 0, hoh0);
    (void) W_mag(a, fK, 0);
    (void) W_k(a, fK);
    (void) Pdelta(ell/fK, a);
    (void) gb1(0.1, 0);
    (void) gbmag(0.1, 0);
    if (1 == include_RSD_GK) {
      (void) chi(limits.a_min);
      (void) a_chi(0.9);
      (void) W_RSD(100, 0.9, 0.95, 0);
    }
    if (1 == nonlinear_bias) {
      (void) gb2(0.1, 0);
      (void) gbs2(0.1, 0);
      (void) gb3(0.1, 0);
      (void) gbK(0.1, 0);
      FPT_bias_tables();
    }
  }
  const double chi_a_min = (1 == include_RSD_GK) ? chi(limits.a_min) : 0.0;
  double limbias[3] = {0.0, 0.0, 0.0};
  if (1 == nonlinear_bias) {
    limbias[0] = log(FPTbias.krange[RANGE_MIN]);
    limbias[1] = log(FPTbias.krange[RANGE_MAX]);
    limbias[2] = (limbias[1] - limbias[0])/FPTbias.N;
  }

  // -----------------------------------------------------------------------
  // Allocate precomputed arrays (padded to npts_max)
  // -----------------------------------------------------------------------
  double*** WB  = (double***) malloc3d(5, nbin, npts_max);
  double**** KG = (double****) malloc4d(3, nbin, nell, npts_max);
  double*** WO  = NULL;
  double**** KB = NULL;
  if (1 == nonlinear_bias) {
    WO = (double***) malloc3d(4, nbin, npts_max);
    KB = (double****) malloc4d(3, nbin, nell, npts_max);
  }

  // per-thread scratch of the batched P reads (Pdelta_at_a: one call per
  // node, the z half of the table read once per node instead of once per
  // multipole): KPN[2t] = the node's Limber wavenumbers, KPN[2t+1] = P
  double** KPN = (double**) malloc2d(2*omp_get_max_threads(), nell);
  #pragma omp parallel
  {
    // ---------------------------------------------------------------------
    // Precompute: lens weights, galaxy biases, CMB convergence kernel
    // ---------------------------------------------------------------------
    #pragma omp for collapse(2) schedule(static) nowait
    for (int zl=0; zl<nbin; zl++) {
      for (int p=0; p<npts_max; p++) {
        const cosmo_nodes* cn = &cn_all[zl];
        if (p >= cn->npts) {
          continue; // padding node: bin zl has fewer nodes
        }
        const double a  = cn->data[CN_A][p];
        const double fK = cn->data[CN_FK][p];
        const double z  = 1.0/a - 1.0;
        WB[0][zl][p] = W_gal(a, zl, cn->data[CN_HOVERH0][p]);
        WB[1][zl][p] = W_mag(a, fK, zl);
        WB[2][zl][p] = gb1(z, zl);
        WB[3][zl][p] = gbmag(z, zl);
        WB[4][zl][p] = W_k(a, fK);
        if (1 == nonlinear_bias) {
          WO[0][zl][p] = gb2(z, zl);
          WO[1][zl][p] = gbs2(z, zl);
          WO[2][zl][p] = gb3(z, zl);
          WO[3][zl][p] = gbK(z, zl);
        }
      }
    }
    // ---------------------------------------------------------------------
    // Precompute: P_delta of every node at every multipole, one batched
    // read per node (see KPN). Its own loop over (bin, node), since the
    // fill below runs over (bin, ell, node); nowait, because the two write
    // disjoint slots.
    // ---------------------------------------------------------------------
    #pragma omp for collapse(2) schedule(static) nowait
    for (int zl=0; zl<nbin; zl++) {
      for (int p=0; p<npts_max; p++) {
        const cosmo_nodes* cn = &cn_all[zl];
        if (p >= cn->npts) {
          continue; // padding node: bin zl has fewer nodes
        }
        double* restrict kn = KPN[2*omp_get_thread_num()];
        double* restrict pn = KPN[2*omp_get_thread_num() + 1];
        for (int i=0; i<nell; i++) {
          kn[i] = (lx[i] + 0.5)/cn->data[CN_FK][p];
        }
        Pdelta_at_a(cn->data[CN_A][p], kn, nell, pn);
        for (int i=0; i<nell; i++) {
          KG[0][zl][i][p] = pn[i];
        }
      }
    }
    // ---------------------------------------------------------------------
    // Precompute: RSD kernel and its support, one-loop kernels
    // ---------------------------------------------------------------------
    #pragma omp for collapse(3) schedule(static)
    for (int zl=0; zl<nbin; zl++) {
      for (int i=0; i<nell; i++) {
        for (int p=0; p<npts_max; p++) {
          const cosmo_nodes* cn = &cn_all[zl];
          if (p >= cn->npts) {
            continue; // padding node: bin zl has fewer nodes
          }
          const double fK  = cn->data[CN_FK][p];
          const double ell = lx[i] + 0.5;
          const double k   = ell/fK;
          KG[1][zl][i][p] = 0.0;
          KG[2][zl][i][p] = 1.0;
          if (1 == include_RSD_GK) {
            const double chi_0 = ell/k;
            const double chi_1 = (ell + 1.0)/k;
            if (chi_1 > chi_a_min) {
              KG[2][zl][i][p] = 0.0;
            }
            else {
              const double a_0 = a_chi(chi_0);
              const double a_1 = a_chi(chi_1);
              KG[1][zl][i][p] = W_RSD(ell, a_0, a_1, zl);
            }
          }
          if (1 == nonlinear_bias) {
            const double lnk = log(k);
            const int in = (lnk >= limbias[0] && lnk <= limbias[1]);
            const double* lb = limbias;
            const int N = FPTbias.N;
            KB[0][zl][i][p] = in ?
              interpol1d(FPTbias.tab[0], N, lb[0], lb[1], lb[2], lnk) : 0.0;
            KB[1][zl][i][p] = in ?
              interpol1d(FPTbias.tab[2], N, lb[0], lb[1], lb[2], lnk) : 0.0;
            KB[2][zl][i][p] = in ?
              interpol1d(FPTbias.tab[5], N, lb[0], lb[1], lb[2], lnk) : 0.0;
          }
        }
      }
    }
  }

  // -----------------------------------------------------------------------
  // Main integration loop. Row pointers are hoisted so the inner index
  // walks contiguous rows; restrict promises no aliasing (no reload
  // checks).
  // -----------------------------------------------------------------------
  #pragma omp parallel for collapse(2) schedule(static)
  for (int zl=0; zl<nbin; zl++) {
    for (int i=0; i<nell; i++) {
      const cosmo_nodes* cn = &cn_all[zl];
      const int npts = cn->npts; // the nodes of bin zl
      const double ell = lx[i] + 0.5;
      const double ep  = ell_prefactor[i];

      const double* restrict fK     = cn->data[CN_FK];
      const double* restrict dchida = cn->data[CN_DCHIDA];
      const double* restrict wt     = cn->data[CN_WT];
      const double* restrict WGAL   = WB[0][zl];
      const double* restrict WMAG   = WB[1][zl];
      const double* restrict b1     = WB[2][zl];
      const double* restrict bmag   = WB[3][zl];
      const double* restrict WKC    = WB[4][zl];
      const double* restrict PK     = KG[0][zl][i];
      const double* restrict WRSD   = KG[1][zl][i];
      const double* restrict mask   = KG[2][zl][i];

      double sum = 0.0;
      if (1 == nonlinear_bias) {
        const double* restrict growfac = cn->data[CN_GROWFAC];
        const double* restrict b2   = WO[0][zl];
        const double* restrict bs2  = WO[1][zl];
        const double* restrict b3   = WO[2][zl];
        const double* restrict bk   = WO[3][zl];
        const double* restrict d1d2 = KB[0][zl][i];
        const double* restrict d1s2 = KB[1][zl][i];
        const double* restrict d1p3 = KB[2][zl][i];
        #pragma omp simd reduction(+:sum)
        for (int p=0; p<npts; p++) {
          const double W = WGAL[p]*b1[p] + WMAG[p]*ep*bmag[p] + WRSD[p];
          const double k = ell/fK[p];
          const double g4 = growfac[p]*growfac[p]*growfac[p]*growfac[p];
          const double oneloop = WGAL[p]*
            (g4*(0.5*b2[p]*d1d2[p] + 0.5*bs2[p]*d1s2[p] + 0.5*b3[p]*d1p3[p]) +
             (bk[p]*k*k*PK[p]));
          sum += mask[p]*WKC[p]*((W*PK[p] + oneloop)*dchida[p]/(fK[p]*fK[p]))*wt[p];
        }
      }
      else {
        #pragma omp simd reduction(+:sum)
        for (int p=0; p<npts; p++) {
          const double W = WGAL[p]*b1[p] + WMAG[p]*ep*bmag[p] + WRSD[p];
          sum += mask[p]*WKC[p]*((W*PK[p])*dchida[p]/(fK[p]*fK[p]))*wt[p];
        }
      }
      table[zl][i] = sum*ep;
    }
  }
  free(WB); free(KG); free(KPN);
  if (WO != NULL) free(WO);
  if (KB != NULL) free(KB);
}

// ---------------------------------------------------------------------------
// Batch computation of galaxy x CMB-lensing C_l at arbitrary multipole
// values: the entry point of C_gk_tomo_limber_work.
//
// Builds the Gauss-Legendre nodes of each lens bin on [amin_lens,
// amax_lens], with resolution selected by Ntable.high_def_integration
// and refined by Ntable.integration_accuracy_gk.
// Magnification extends the support: those bins get a separate rule on
// the foreground (see create_cosmo_nodes_lens). Also builds the spin-0 factor
// l*(l+1)/(l + 1/2)^2 per multipole, then calls C_gk_tomo_limber_work.
//
// Cache invalidation:
// the static Gauss-Legendre table (ladder order times
// Ntable.integration_accuracy_gk, up to two panels per lens bin) rebuilds
// when Ntable.random changes; the quadrature nodes are rebuilt on every call
// (they depend on the current cosmology through create_cosmo_nodes_lens).
//
// Parameters:
//   ells  - multipole values, length nell (need not be integers)
//   nell  - number of multipole values
//   NSIZE - number of lens tomographic bins; must equal
//           redshift.clustering_nbin (one spectrum per lens bin - the
//           CMB is a single source plane)
//   out   - output [NSIZE][nell], indexed as out[nz][i]
//
// Returns:
//   nothing; the result is written into out
// ---------------------------------------------------------------------------
void C_gk_tomo_limber_nointerp_ells(
    const double* ells,  // array of multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of lens tomographic bins
    double** out         // output [NSIZE][nell], indexed as out[nz][i]
  )
{
  static gsl_integration_glfixed_table* w = NULL;
  static uint64_t cache[MAX_SIZE_ARRAYS];
  if (NULL == w || fdiff2(cache[0], Ntable.random)) {
    const int hdi = abs(Ntable.high_def_integration);
    const int szint = (0 == hdi) ? 64 :
                         (1 == hdi) ? 128 :
                         (2 == hdi) ? 256 :
                         (3 == hdi) ? 512 :
                         (4 == hdi) ? 1024 :
                         (5 == hdi) ? 2048 :
                         (6 == hdi) ? 4096 : 8192;
    if (w != NULL) gsl_integration_glfixed_table_free(w);
    w = malloc_gslint_glfixed_scaled(szint, Ntable.integration_accuracy_gk,
        2, "integration_accuracy_gk");
    cache[0] = Ntable.random;
  }

  if (NSIZE != redshift.clustering_nbin) {
    log_fatal("NSIZE = %d != clustering_nbin = %d", NSIZE,
              redshift.clustering_nbin);
    exit(1);
  }
  if (nell <= 0) {
    log_fatal("nell = %d <= 0", nell); exit(1);
  }

  cosmo_nodes cn_all[redshift.clustering_nbin];
  for (int b = 0; b < redshift.clustering_nbin; b++) {
    const double amin = amin_lens(b);
    const double amax = amax_lens(b);
    if (!(amin>0) || !(amin<1) || !(amax>0) || !(amax<1)) {
      log_fatal("0 < amin/amax < 1 not true"); exit(1);
    }
    cn_all[b] = create_cosmo_nodes_lens(b, w);
  }

  double* epf = (double*) malloc1d(nell);
  for (int i=0; i<nell; i++) {
    const double l = ells[i];
    const double ell = l + 0.5;
    epf[i] = l*(l + 1.0)/(ell*ell);
  }

  C_gk_tomo_limber_work(cn_all, ells, epf, nell, out);

  free(epf);
  for (int b = 0; b < redshift.clustering_nbin; b++) {
    free_cosmo_nodes(&cn_all[b]);
  }
}

// ---------------------------------------------------------------------------
// Batch computation of galaxy x CMB-lensing C_l at the integer multipoles
// lmin..lmax-1: a thin wrapper around C_gk_tomo_limber_nointerp_ells.
//
// Builds the integer multipole list, runs one batch call, and scatters the
// results into Cl at their own multipole indices (Cl[nz][l], not packed
// from zero) - the layout the low-ell loop of w_gk_tomo consumes.
//
// Parameters:
//   lmin  - first multipole (inclusive)
//   lmax  - last multipole (exclusive)
//   NSIZE - number of lens tomographic bins (= redshift.clustering_nbin)
//   Cl    - output [NSIZE][>=lmax], written at indices lmin..lmax-1
//
// Returns:
//   nothing; the result is written into Cl
// ---------------------------------------------------------------------------
void C_gk_tomo_limber_nointerp_batch(
    const int lmin,   // first multipole (inclusive)
    const int lmax,   // last multipole (exclusive)
    const int NSIZE,  // number of lens tomographic bins (= clustering_nbin)
    double** Cl       // output [NSIZE][>=lmax], indexed as Cl[nz][l]
  )
{
  const int nell = lmax - lmin;
  if (nell <= 0) {
    log_fatal("lmax = %d <= lmin = %d", lmax, lmin);
    exit(1);
  }
  double* lx = (double*) malloc1d(nell);
  for (int i=0; i<nell; i++) {
    lx[i] = (double)(lmin + i);
  }

  double** tmp = (double**) malloc2d(NSIZE, nell);

  C_gk_tomo_limber_nointerp_ells(lx, nell, NSIZE, tmp);

  for (int k = 0; k < NSIZE; k++) {
    for (int i = 0; i < nell; i++) {
      Cl[k][lmin+i] = tmp[k][i];
    }
  }

  free(tmp); free(lx);
}

// ---------------------------------------------------------------------------
// Single-ell galaxy x CMB-lensing C_l: a point diagnostic on the batch
// engine.
//
// Runs one C_gk_tomo_limber_nointerp_ells call at a single multipole and
// reads one entry, so it pays the whole-tomography batch cost per call
// (every lens bin is computed even though one number is returned). Never
// loop this over (l, ni): call C_gk_tomo_limber_nointerp_ells once and
// index the result instead.
//
// Kept in the API as the exact per-multipole entry point of the probe (the
// C_ss_tomo_limber_nointerp pattern): notebooks evaluate single points
// here, and a per-integer-multipole Limber value is what a non-Limber
// pipeline consumes.
//
// Parameters:
//   l    - multipole moment
//   ni   - lens redshift bin index (0..redshift.clustering_nbin-1)
//
// Returns:
//   C_l^gk of lens bin ni with the full Limber model (nonlinear P_delta,
//   one-loop bias when enabled)
// ---------------------------------------------------------------------------
double C_gk_tomo_limber_nointerp(
    const double l,
    const int ni
  ) // slow (whole-tomography batch per call) - use the batch version
{
  if (ni < 0 || ni > redshift.clustering_nbin - 1) {
    log_fatal("invalid bin input ni = %d", ni); exit(1);
  }
  const int NSIZE = redshift.clustering_nbin;
  double** tmp = (double**) malloc2d(NSIZE, 1);
  const double ell = l;

  C_gk_tomo_limber_nointerp_ells(&ell, 1, NSIZE, tmp);

  const double res = tmp[ni][0];
  free(tmp);
  return res;
}

// ---------------------------------------------------------------------------
// Shared state between C_gk_tomo_limber (which builds the interpolation table)
// and C_gk_tomo_limber_fill (which reads it to fill Cl arrays at ~100k ell
// values for real-space correlation functions).
//
//   tab     - pointer to the cached table[clustering_nbin][nell]
//             (owned by C_gk_tomo_limber's static)
//   lim[0]  - log(l_min) of the interpolation grid
//   lim[1]  - log(l_max) of the interpolation grid
//   lim[2]  - uniform spacing in log(l): (lim[1] - lim[0]) / (nell - 1)
//   nell    - number of grid points in the interpolation table
// ---------------------------------------------------------------------------
static struct { double** tab; double lim[3]; int nell; } gk_ = {0};

// ---------------------------------------------------------------------------
// Galaxy x CMB-lensing angular power spectrum C_l^gk with interpolation.
//
// Builds the (lens bin, log ell) table with one
// C_gk_tomo_limber_nointerp_ells call (log-spaced grid,
// Ntable.N_ell[NODES_DENSE] points covering l = LMIN_tab..LMAX), then
// caches it for subsequent lookups. Returns the interpolated value at
// the requested l via interpol1d.
//
// Why the table is shared through the gk_ static struct: the
// real-space projection (w_gk_tomo) needs C_l at every integer
// multipole up to Ntable.LMAX ~ 1e5, for every tomographic pair,
// inside its Legendre/Hankel sums - millions of table reads per
// likelihood evaluation. Only the vectorized batch reader
// (C_gk_tomo_limber_fill, which runs the interpol1d linear read four
// multipoles at a time through AVX2 gathers) sustains that rate;
// calling this function one multipole at a time would dominate the
// whole evaluation.
//
// The struct is how the table travels between the two functions.
// The builder (this function) and the reader (the _fill) never call
// each other - the real-space projection calls the builder once to
// refresh the table and then the reader, the C_ell paths call only the
// builder - so no argument list connects them. Instead the
// builder publishes the table pointer and the grid geometry (the
// ln(ell) limits, spacing and node count) in the file-scope struct,
// and the reader picks them up there.
//
// Stored values carry no CMB beam or pixel window; w_gk_tomo
// multiplies its own copy by the beam_cmb/w_pixel filter.
//
// When Ntable.N_ell[NODES_COARSE] is active, the exact quadrature instead
// runs on the internal coarse grid and the house cubic spline
// upsamples onto the unchanged N_ell nodes (the strategy block inside
// explains why this wins).
//
// Cache invalidation:
// the static table and grid limits rebuild when the
// table is NULL or Ntable.random changes; the values refill when any of
// cosmology.random, nuisance.random_photoz_clustering,
// redshift.random_clustering, Ntable.random,
// nuisance.random_galaxy_bias, or redshift.random_shear (with
// magnification the source n(z) sets the lens range) change.
//
// Parameters:
//   l  - multipole moment (continuous; outside the grid the lookup warns
//        and extrapolates)
//   ni - lens redshift bin (the CMB is a single source plane, so there
//        is no second bin index)
//
// Returns:
//   C_l^gk of lens bin ni
// ---------------------------------------------------------------------------
double C_gk_tomo_limber(const double l, const int ni)
{
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static double** table = NULL;
  static int nell;
  static double lim[3];
  static double* lx = NULL;
  static int ncoarse = 0;  // active internal coarse grid size (0 = off)
  static double dlnc = 0.; // coarse grid spacing in ln(ell)
  static double* lxc = NULL;   // coarse ell nodes
  static int* qidx = NULL;     // fine node -> coarse interval (uniform
  static double* qdel = NULL;  //   grids: precomputed, no search)
  static double** tabc = NULL; // coarse C_ell values
  static double** cspl = NULL; // natural-cubic-spline c coefficients

  // one row per lens bin: cache[6] holds the bin count of the tables
  if (NULL == table ||
      fdiff2(cache[3], Ntable.random) ||
      cache[6] != (uint64_t) redshift.clustering_nbin) {
    nell = Ntable.N_ell[NODES_DENSE];
    lim[0] = log(fmax(limits.LMIN_tab, 1.0));
    lim[1] = log(Ntable.LMAX + 1);
    lim[2] = (lim[1] - lim[0])/((double) Ntable.N_ell[NODES_DENSE] - 1.0);
    if (table != NULL) free(table);
    table = (double**) malloc2d(redshift.clustering_nbin, Ntable.N_ell[NODES_DENSE]);

    gk_.tab    = table;
    gk_.lim[0] = lim[0];
    gk_.lim[1] = lim[1];
    gk_.lim[2] = lim[2];
    gk_.nell   = nell;

    if (lx != NULL) free(lx);
    lx = (double*) malloc1d(nell);
    for (int i=0; i<nell; i++) {
      lx[i] = exp(lim[0] + i*lim[2]);
    }

    // Coarse-grid workspace (the strategy is explained where the grid
    // is used, in the refill block below): every allocation lives
    // here, in the Ntable rebuild block; the per-cosmology refill only
    // fills. The pieces are:
    //   lxc        - the ncoarse ell nodes, log-spaced over the same
    //                [lim[0], lim[1]] range as the fine table
    //   tabc, cspl - the coarse C_ell values and their cubic-spline
    //                coefficients, one row per lens (clustering) bin
    //   qidx, qdel - for each fine node, the coarse interval it falls
    //                in and its ln(ell) offset from that interval's
    //                left node: both grids are uniform in ln(ell) with
    //                shared endpoints, so this is pure grid geometry,
    //                computed once - no search of any kind at refill
    if (lxc  != NULL) { free(lxc);  lxc  = NULL; }
    if (qidx != NULL) { free(qidx); qidx = NULL; }
    if (qdel != NULL) { free(qdel); qdel = NULL; }
    if (tabc != NULL) { free(tabc); tabc = NULL; }
    if (cspl != NULL) { free(cspl); cspl = NULL; }
    const int nc = Ntable.N_ell[NODES_COARSE];
    ncoarse = (nc > 3 && nc < nell) ? nc : 0;
    if (ncoarse > 0) {
      dlnc = (lim[1] - lim[0]) / ((double) ncoarse - 1.0);
      lxc = (double*) malloc1d(ncoarse);
      for (int i=0; i<ncoarse; i++) {
        lxc[i] = exp(lim[0] + i*dlnc);
      }
      qidx = (int*) malloc(sizeof(int) * nell);
      qdel = (double*) malloc1d(nell);
      for (int i=0; i<nell; i++) {
        // Where does fine node i sit on the coarse grid? Both grids
        // run over the same [lim[0], lim[1]] in ln(ell), so the map
        // is pure arithmetic:
        //
        //   fine node i -> ln(ell) = lim[0] + i*lim[2]
        //               -> r = i*lim[2]/dlnc   (coarse spacings in)
        //               -> j = (int) r         (interval's left node)
        //               -> qdel = (r - j)*dlnc (offset inside it)
        //
        // The spline evaluates on interval [j, j+1], so the largest
        // legal j is ncoarse-2, the left node of the last interval.
        //
        // Why the clamp: at the shared top endpoint, i*lim[2] and
        // (ncoarse-1)*dlnc are two floating-point roundings of the
        // same length lim[1] - lim[0]. r can therefore land one ulp
        // above ncoarse-1 and truncate to j = ncoarse-1 - one past
        // the last interval. The clamp moves that node back onto the
        // last interval, where it evaluates at (at most one ulp
        // past) the interval's right endpoint.
        const double r = (double) i * lim[2] / dlnc;
        int j = (int) r;
        if (j > ncoarse - 2) {
          j = ncoarse - 2;
        }
        qidx[i] = j;
        qdel[i] = (r - j) * dlnc; // offset from node j, in ln(ell)
      }
      tabc = (double**) malloc2d(redshift.clustering_nbin, ncoarse);
      cspl = (double**) malloc2d(redshift.clustering_nbin, ncoarse);
    }
  }

  if (fdiff2(cache[0], cosmology.random) ||
      fdiff2(cache[1], nuisance.random_photoz_clustering) ||
      fdiff2(cache[2], redshift.random_clustering) ||
      fdiff2(cache[3], Ntable.random) ||
      fdiff2(cache[4], nuisance.random_galaxy_bias) ||
      // redshift.random_shear: with magnification bias on, amax_lens
      // (redshift_spline.c) ends the lens range at the source z_min,
      // so a new source n(z) alone moves these integrals
      fdiff2(cache[5], redshift.random_shear) ||
      cache[6] != (uint64_t) redshift.clustering_nbin)
  {
    if (ncoarse > 0) {
      // ---------------------------------------------------------------
      // The internal coarse grid: general strategy.
      //
      // The real-space projection (w_gk_tomo, via the shared gk_
      // struct and C_gk_tomo_limber_fill) reads this table at every
      // integer ell up to Ntable.LMAX inside its Legendre
      // sums. At that call rate only the optimized, vectorized linear
      // read is affordable: a cubic-spline lookup per ell would
      // dominate the whole evaluation.
      //
      // A linear read, however, is only accurate on a dense table -
      // and each dense-table node costs one exact Limber
      // quadrature, which is the expensive part.
      //
      // The coarse grid splits the difference: a cubic spline carries
      // far more accuracy per node than a linear segment, so the
      // expensive quadratures run on few nodes and a cheap cubic
      // upsampling fills the dense table:
      //
      //   exact Limber quadrature on ncoarse nodes
      //     -> spline_coeffs_uniform: one tridiagonal solve per row
      //     -> Horner evaluation at the precomputed fine offsets
      //     -> the unchanged dense table
      //     -> the same fast linear reads by every consumer
      //
      // This is safe because the cross-spectrum's BAO features are
      // mild; C_gg - the auto-spectrum, where the wiggles are
      // strongest - keeps the exact grid (see its header).
      // ---------------------------------------------------------------
      C_gk_tomo_limber_nointerp_ells(lxc, ncoarse, redshift.clustering_nbin, tabc);

      const double hc = dlnc;
      const double inv_hc = 1.0/dlnc;
      #pragma omp parallel for schedule(static)
      for (int nz=0; nz<redshift.clustering_nbin; nz++) {
        spline_coeffs_uniform(tabc[nz], ncoarse, hc, cspl[nz]);
      }
      // Upsampling. On interval [x_j, x_j + h] the house spline
      // (spline_coeffs_uniform) is the cubic
      //
      //   S(x_j + dx) = y_j + b dx + c_j dx^2 + d dx^3
      //
      // where c is the coefficient array the tridiagonal solve above
      // produced: the spline's second derivative / 2, with natural
      // boundaries c_0 = c_{n-1} = 0.
      //
      // The other two coefficients follow from two conditions:
      //
      //   S'' runs linearly from 2 c_j to 2 c_{j+1}
      //     -> d = (c_{j+1} - c_j) / (3 h)
      //
      //   S(x_{j+1}) = y_{j+1}, interpolate the right node
      //     -> b = (y_{j+1} - y_j)/h - h (c_{j+1} + 2 c_j)/3
      //
      // The polynomial is evaluated in Horner form; qidx/qdel hold
      // each fine node's precomputed interval j and offset dx.
      #pragma omp parallel for collapse(2) schedule(static)
      for (int nz=0; nz<redshift.clustering_nbin; nz++) {
        for (int i=0; i<nell; i++) {
          const double* restrict y = tabc[nz];
          const double* restrict cc = cspl[nz];
          const int j = qidx[i];
          const double b = (y[j+1] - y[j])*inv_hc
                           - hc*(cc[j+1] + 2.0*cc[j])/3.0;
          const double d = (cc[j+1] - cc[j])/(3.0*hc);
          table[nz][i] = y[j] + qdel[i]*(b + qdel[i]*(cc[j] + qdel[i]*d));
        }
      }
    }
    else {
      C_gk_tomo_limber_nointerp_ells(lx, nell, redshift.clustering_nbin, table);
    }
    cache[0] = cosmology.random;
    cache[1] = nuisance.random_photoz_clustering;
    cache[2] = redshift.random_clustering;
    cache[3] = Ntable.random;
    cache[4] = nuisance.random_galaxy_bias;
    cache[5] = redshift.random_shear;
    cache[6] = (uint64_t) redshift.clustering_nbin;
  }
  
  if (ni < 0 || ni > redshift.clustering_nbin - 1) {
    log_fatal("error in selecting bin number ni = %d", ni);
    exit(1);
  }
  const double lnl = log(l);
  if (lnl < lim[0]) {
    log_warn("l = %e < lmin = %e. Extrapolation adopted", l, exp(lim[0]));
  }
  if (lnl > lim[1]) {
    log_warn("l = %e > lmax = %e. Extrapolation adopted", l, exp(lim[1]));
  }
  const int q =  ni; 
  if (q < 0 || q > redshift.clustering_nbin - 1) {
    log_fatal("internal logic error in selecting bin number");
    exit(1);
  }
  return interpol1d(table[q], nell, lim[0], lim[1], lim[2], lnl);
}

// ---------------------------------------------------------------------------
// Fast batch interpolation of the galaxy x CMB-lensing C_l table at
// integer multipoles. Called by w_gk_tomo to fill ~100k ell values for the
// Hankel transform C_l -> w_gk(theta): the vectorized fill is faster than
// per-ell lookups, and GCC cannot auto-vectorize the indirect (gather)
// table access, so limber_fill_interp provides the explicit AVX2 path
// (i32gather_pd, 4 ells per iteration).
//
// Requires C_gk_tomo_limber to have been called first to populate gk_.tab.
// The output carries no CMB beam or pixel window (w_gk_tomo applies it).
//
// Parameters:
//   nz     - lens bin index (0..clustering_nbin-1)
//   lmin   - first multipole to fill (inclusive)
//   lmax   - last multipole to fill (exclusive)
//   ln_ell - precomputed log(l) array, indexed by l
//   out    - output C_l array, indexed by l
//
// Returns:
//   nothing; the interpolated C_l are written into out at indices
//   lmin..lmax-1
// ---------------------------------------------------------------------------
void C_gk_tomo_limber_fill(
    const int nz, const int lmin, const int lmax,
    const double* restrict ln_ell, double* restrict out)
{
  const double* tab[1] = { gk_.tab[nz] };
  double* dst[1] = { out };
  limber_fill_interp(1, tab, dst, lmin, lmax, ln_ell,
                     gk_.lim[0], 1.0/gk_.lim[2], gk_.nell);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// KS = CMB LENSING x SHEAR
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// CMB-lensing x shear integrand core.
// Pure arithmetic on preloaded scalars - no branches, no table lookups -
// so GCC can vectorize the calling loop with #pragma omp simd.
//
// The IA contribution is the linear alignment term only (C1 of the
// source bin) under every IA model: the TATT one-loop terms, which
// C_gs_tomo_limber_work includes for the galaxy density leg, are not
// implemented for the CMB convergence leg.
//
// Computes: (WK1 - WS1) * WKC * PK
//
// Parameters:
//   PK  - P_delta(k, a): nonlinear matter power spectrum
//   WK1 - W_kappa(a, fK, ni): lensing convergence kernel, source bin
//   WKC - W_k(a, fK): CMB lensing convergence kernel
//   WS1 - W_source(a, ni, h/h0) * IA_A1(a, D, ni): IA-weighted source
//         distribution
//
// Returns:
//   the integrand value at one quadrature node (no dchida/fK^2 amplitude
//   and no quadrature weight - the caller applies both)
// ---------------------------------------------------------------------------
static inline double int_for_C_ks_tomo_limber_core(
    const double PK,   // P_delta(k, a): nonlinear matter power spectrum
    const double WK1,  // W_kappa(a, fK, ni): lensing convergence kernel, source bin
    const double WKC,  // W_k(a, fK): CMB lensing convergence kernel
    const double WS1   // W_source(a, ni, h/h0) * IA_A1(a, D, ni): IA-weighted source distribution
  ) // inline necessary for vectorization
{
  return (WK1 - WS1)*WKC*PK;
}

// ---------------------------------------------------------------------------
// Single-ell CMB-lensing x shear C_l: a point diagnostic on the batch
// engine.
//
// Runs one C_ks_tomo_limber_nointerp_ells call at a single multipole and
// reads one entry, so it pays the whole-tomography batch cost per call
// (every source bin is computed even though one number is returned). Never
// loop this over (l, ns): call C_ks_tomo_limber_nointerp_ells once and
// index the result instead.
//
// Kept in the API as the exact per-multipole entry point of the probe (the
// C_ss_tomo_limber_nointerp pattern): notebooks evaluate single points
// here, and a per-integer-multipole Limber value is what a non-Limber
// pipeline consumes.
//
// Parameters:
//   l    - multipole moment
//   ns   - source redshift bin index (0..redshift.shear_nbin-1)
//
// Returns:
//   C_l^ks of source bin ns with the full Limber model (nonlinear P_delta;
//   the NLA intrinsic-alignment term under every IA model)
// ---------------------------------------------------------------------------
double C_ks_tomo_limber_nointerp(
    const double l,
    const int ns
  ) // slow (whole-tomography batch per call) - use the batch version
{
  if (ns < 0 || ns > redshift.shear_nbin - 1) {
    log_fatal("invalid bin input ns = %d", ns); exit(1);
  }
  const int NSIZE = redshift.shear_nbin;
  double** tmp = (double**) malloc2d(NSIZE, 1);
  const double ell = l;

  C_ks_tomo_limber_nointerp_ells(&ell, 1, NSIZE, tmp);

  const double res = tmp[ns][0];
  free(tmp);
  return res;
}

// ---------------------------------------------------------------------------
// Core workhorse for all CMB-lensing x shear C_l computations (the interp
// table in C_ks_tomo_limber and the low-ell batch in
// C_ks_tomo_limber_nointerp_batch).
//
// Same design as C_ss_tomo_limber_work: precompute all expensive quantities
// (radial weights, IA amplitude, matter power spectrum) on a fixed grid of
// quadrature points, then evaluate the Limber integral for every
// (ell, source bin) combination with SIMD-vectorized inner loops.
//
// Key difference from SS (shared with GS): the integration limits differ
// per source bin (amin_source, amax_source vary with ni), so cosmo_nodes
// are created per source bin (cn_all[shear_nbin]) rather than a single
// global cn.
//
// Memory layout:
//   WC[3][shear_nbin][npts]: radial weights at each bin's quadrature nodes
//     WC[0] = W_kappa           (lensing convergence kernel, source bin)
//     WC[1] = W_source * IA_A1  (IA-weighted source galaxy distribution;
//                                only this product enters the ks integrand,
//                                see int_for_C_ks_tomo_limber_core)
//     WC[2] = W_k               (CMB lensing convergence kernel)
//   KP[shear_nbin][nell][npts]: P_delta(k, a) at k = (l + 1/2)/chi(a)
//
// Ell prefactor: [l*(l+1)/(l+0.5)^2] * [sqrt((l-1)*l*(l+1)*(l+2))/(l+0.5)^2]
//   = product of the convergence (spin-0) and shear (spin-2) field
//     prefactors (1812.05995 eqs 74-79)
//
// Cache invalidation:
// none here - every input arrives precomputed; the
// warm-up prelude initializes the lazily-built statics of the kernel and
// power-spectrum functions single-threaded before the parallel regions.
//
// Parameters:
//   cn_all - quadrature nodes per source bin [shear_nbin] with precomputed
//            cosmological quantities (scale factor, chi, D, H/H0, dchi/da)
//   lx     - array of multipole values, length nell
//   nell   - number of multipole values
//   table  - output array [shear_nbin][nell]
//
// Returns:
//   nothing; the result is written into table
// ---------------------------------------------------------------------------
static void C_ks_tomo_limber_work(
    const cosmo_nodes* cn_all,  // quadrature nodes per source bin [shear_nbin]
    const double* lx,           // multipole values (length nell)
    const int nell,             // number of multipole values
    double** table              // output [shear_nbin][nell]
  )
{
  halo_IA_unsupported("C_ks_tomo_limber_work");
  // -----------------------------------------------------------------------
  // Warm up all functions that lazily initialize internal static tables.
  // Must be called single-threaded before any parallel region touches them.
  // -----------------------------------------------------------------------
  {
    const cosmo_nodes* cn = &cn_all[0];
    const double a    = cn->data[CN_A][0];
    const double fK   = cn->data[CN_FK][0];
    const double hoh0 = cn->data[CN_HOVERH0][0];
    const double gf   = cn->data[CN_GROWFAC][0];
    const double ell  = lx[0] + 0.5;
    (void) W_kappa(a, fK, 0);
    (void) W_source(a, 0, hoh0);
    (void) IA_A1_Z1(a, gf, 0);
    (void) W_k(a, fK);
    (void) Pdelta(ell/fK, a);
  }

  const int npts = cn_all[0].npts;

  double*** WC = (double***) malloc3d(3, redshift.shear_nbin, npts);
  double*** KP = (double***) malloc3d(redshift.shear_nbin, nell, npts);

  #pragma omp parallel
  {
    // -----------------------------------------------------------------------
    // Precompute: radial weights and IA amplitude per (bin, quadrature point)
    // -----------------------------------------------------------------------
    #pragma omp for collapse(2) schedule(static) nowait
    for (int b = 0; b < redshift.shear_nbin; b++) {
      for (int p = 0; p < npts; p++) {
        const cosmo_nodes* cn = &cn_all[b];
        const double a    = cn->data[CN_A][p];
        const double fK   = cn->data[CN_FK][p];
        const double hoh0 = cn->data[CN_HOVERH0][p];
        const double gf   = cn->data[CN_GROWFAC][p];
        WC[0][b][p] = W_kappa(a, fK, b);
        WC[1][b][p] = W_source(a, b, hoh0)*IA_A1_Z1(a, gf, b);
        WC[2][b][p] = W_k(a, fK);
      }
    }
    // -----------------------------------------------------------------------
    // Precompute: P(k, a) per (bin, ell, quadrature point). The bin index
    // matters because each bin has its own quadrature nodes.
    // -----------------------------------------------------------------------
    #pragma omp for collapse(3) schedule(static)
    for (int b = 0; b < redshift.shear_nbin; b++) {
      for (int i = 0; i < nell; i++) {
        for (int p = 0; p < npts; p++) {
          const cosmo_nodes* cn = &cn_all[b];
          const double a   = cn->data[CN_A][p];
          const double fK  = cn->data[CN_FK][p];
          const double ell = lx[i] + 0.5;
          KP[b][i][p] = Pdelta(ell/fK, a);
        }
      }
    }
  }

  // -----------------------------------------------------------------------
  // Main integration loop.
  // The row pointers are hoisted before the p-loop, so the p index
  // walks each row contiguously (vector loads instead of gathers);
  // restrict separately promises no aliasing between rows written and
  // rows read, so the compiler skips conservative reload checks.
  // -----------------------------------------------------------------------
  #pragma omp parallel for collapse(2) schedule(static)
  for (int i = 0; i < nell; i++) {
    for (int b = 0; b < redshift.shear_nbin; b++) {
      const double* restrict fK     = cn_all[b].data[CN_FK];
      const double* restrict dchida = cn_all[b].data[CN_DCHIDA];
      const double* restrict wt     = cn_all[b].data[CN_WT];
      const double* restrict PK     = KP[b][i];
      const double* restrict WK1    = WC[0][b];
      const double* restrict WS1    = WC[1][b];
      const double* restrict WKC    = WC[2][b];
      const double l = lx[i];
      const double ell = l + 0.5;
      const double ell2 = ell*ell;
      const double ell_pf1 = l*(l + 1.)/ell2;
      const double tmp = (l - 1.)*l*(l + 1.)*(l + 2.);
      const double ell_pf2 = (tmp > 0) ? sqrt(tmp)/ell2 : 0.0;
      const double ell_pf = ell_pf1*ell_pf2;
      double sum = 0.0;
      #pragma omp simd reduction(+:sum)
      for (int p = 0; p < npts; p++) {
        const double amp = (dchida[p]/(fK[p]*fK[p]))*ell_pf;
        sum += int_for_C_ks_tomo_limber_core(PK[p],
                                             WK1[p],
                                             WKC[p],
                                             WS1[p]) * amp * wt[p];
      }
      table[b][i] = sum;
    }
  }
  free(WC);
  free(KP);
}

// ---------------------------------------------------------------------------
// Batch computation of CMB-lensing x shear C_l at arbitrary multipole
// values. Same design as C_ss_tomo_limber_nointerp_ells: takes an
// arbitrary array of ell values and writes results indexed 0..nell-1.
//
// Cache invalidation:
// the static Gauss-Legendre table w, whose size is selected by
// abs(Ntable.high_def_integration) and Ntable.integration_accuracy_ks
// (one panel per source bin), rebuilds when Ntable.random changes; the
// per-bin cosmo_nodes are rebuilt on every call (they depend on the
// current cosmology).
//
// Parameters:
//   ells    - array of multipole values, length nell (need not be integers)
//   nell    - number of multipole values
//   NSIZE   - number of source tomographic bins (= redshift.shear_nbin;
//             the CMB is a single source plane, so one spectrum per bin)
//   out     - output array [NSIZE][nell], indexed as out[nz][i]
//
// Returns:
//   nothing; the result is written into out
// ---------------------------------------------------------------------------
void C_ks_tomo_limber_nointerp_ells(
    const double* ells,  // array of multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of source tomographic bins (= shear_nbin)
    double** out         // output [NSIZE][nell], indexed as out[nz][i]
  )
{
  static gsl_integration_glfixed_table* w = NULL;
  static uint64_t cache[MAX_SIZE_ARRAYS];
  if (NULL == w || fdiff2(cache[0], Ntable.random)) {
    const int hdi = abs(Ntable.high_def_integration);
    const int szint = (0 == hdi) ? 64 :
                         (1 == hdi) ? 128 :
                         (2 == hdi) ? 256 :
                         (3 == hdi) ? 512 :
                         (4 == hdi) ? 1024 :
                         (5 == hdi) ? 2048 :
                         (6 == hdi) ? 4096 : 8192;
    if (w != NULL) gsl_integration_glfixed_table_free(w);
    w = malloc_gslint_glfixed_scaled(szint, Ntable.integration_accuracy_ks,
        1, "integration_accuracy_ks");
    cache[0] = Ntable.random;
  }

  if (NSIZE != redshift.shear_nbin) {
    log_fatal("NSIZE = %d != shear_nbin = %d", NSIZE, redshift.shear_nbin);
    exit(1);
  }
  if (nell <= 0) {
    log_fatal("nell = %d <= 0", nell); exit(1);
  }

  cosmo_nodes cn_all[redshift.shear_nbin];
  for (int b = 0; b < redshift.shear_nbin; b++) {
    const double amin = amin_source(b);
    const double amax = amax_source(b);
    if (!(amin>0) || !(amin<1) || !(amax>0) || !(amax<1)) {
      log_fatal("0 < amin/amax < 1 not true"); exit(1);
    }
    cn_all[b] = create_cosmo_nodes(amin, amax, w);
  }
  for (int q = 1; q < redshift.shear_nbin; q++) {
    if (cn_all[q].npts != cn_all[0].npts) {
      log_fatal("inconsistent quadrature size"); exit(1);
    }
  }

  C_ks_tomo_limber_work(cn_all, ells, nell, out);

  for (int b = 0; b < redshift.shear_nbin; b++) {
    free_cosmo_nodes(&cn_all[b]);
  }
}

// ---------------------------------------------------------------------------
// Batch CMB-lensing x shear Limber C_l at the integer multipoles
// l = lmin..lmax-1, written at their own index: Cl[nz][l]. Thin wrapper
// around C_ks_tomo_limber_nointerp_ells.
//
// Example: w_ks_tomo calls it with lmin = 1 and lmax = limits.LMIN_tab
// for the multipoles below the interpolation table; Cl[nz][0] is left
// untouched. The output carries no CMB beam or pixel window (w_ks_tomo
// applies it).
//
// Parameters:
//   lmin  - first multipole (inclusive)
//   lmax  - last multipole (exclusive)
//   NSIZE - number of source tomographic bins (= shear_nbin)
//   Cl    - output [NSIZE][>= lmax], indexed Cl[nz][l]
//
// Returns:
//   nothing; the result is written into Cl
// ---------------------------------------------------------------------------
void C_ks_tomo_limber_nointerp_batch(
    const int lmin,   // first multipole (inclusive)
    const int lmax,   // last multipole (exclusive)
    const int NSIZE,  // number of source tomographic bins (= shear_nbin)
    double** Cl       // output [NSIZE][>=lmax], indexed as Cl[nz][l]
  )
{
  const int nell = lmax - lmin;
  if (nell <= 0) {
    log_fatal("lmax = %d <= lmin = %d", lmax, lmin);
    exit(1);
  }
  double* lx = (double*) malloc1d(nell);
  for (int i=0; i<nell; i++) {
    lx[i] = (double)(lmin + i);
  }

  double** tmp = (double**) malloc2d(NSIZE, nell);

  C_ks_tomo_limber_nointerp_ells(lx, nell, NSIZE, tmp);

  for (int k = 0; k < NSIZE; k++) {
    for (int i = 0; i < nell; i++) {
      Cl[k][lmin+i] = tmp[k][i];
    }
  }

  free(tmp); free(lx);
}

// ---------------------------------------------------------------------------
// Batch computation of the scale-cut derivative dC_ks/dlnk on a
// (ln k, ell) grid, the input of the k_max scale-cut criterion of
// arXiv:2011.06469 (see dC_ss_dlnk_tomo_limber_work).
//
// In the Limber integral each scale factor maps one-to-one onto
// k = (l + 1/2)/chi(a), so dC_ks/dlnk at a given (k, ell) is the per-chi
// C_ks integrand core/fK^2 evaluated at the single node with
// chi(a) = (l + 1/2)/k, times |dchi/dlnk| = chi: the per-node amplitude
// is 1/fK. Equivalently, it is the quadrature's per-a amplitude
// dchida/fK^2 times |da/dlnk| = fK/dchida - the dchida cancels. There is
// no quadrature sum here - every (k, ell, source bin) output is one core
// evaluation.
//
// Same integrand as C_ks_tomo_limber_work: (W_kappa - W_source*IA_A1) *
// W_k * P_delta with the spin-0 x spin-2 ell prefactor pf1*pf2
// (1812.05995 eqs 74-79). The ks cross keeps the NLA term under every IA
// model, so there is no EE/BB split and no TATT kernel table - one
// component per source bin. Unlike ss, the source support differs per
// bin (amin_source, amax_source vary with b), so the kernels are gated
// per (bin, node): a node whose scale factor falls outside bin b's
// support keeps that bin's kernels zero, and its output is exactly 0.
//
// With normalize = 0 the output is dC_ks/dlnk itself - what the
// real-space dlnw_ks machinery needs, since it Legendre-sums dC over ell
// before normalizing by w_ks(theta). With normalize = 1 the function
// also computes C_ks(ell, bin) - the same per-bin Gauss-Legendre
// quadrature as C_ks_tomo_limber_work - and writes dlnC_ks/dlnk = dC/C:
// one thread team computes the C_ks rows and then fills the dC rows,
// dividing each one right after filling it, while it is still cache-hot.
//
// Cache invalidation:
// none - no static state; every call recomputes
// from its arguments after its own single-threaded warm-up.
//
// Parameters:
//   lnkx      - ln k grid values (length nlnk), k in (Mpc/h)^-1
//   nlnk      - number of ln k grid values
//   lx        - multipole values (length nell)
//   nell      - number of multipole values
//   NSIZE     - number of source tomographic bins (= shear_nbin)
//   normalize - 1: write dlnC = dC/C_ks; 0: write dC
//   table     - output [NSIZE][nlnk][nell]
//
// Returns:
//   nothing; the result is written into table
// ---------------------------------------------------------------------------
void dC_ks_dlnk_tomo_limber_work(
    const double* lnkx,  // ln k grid values (length nlnk), k in (Mpc/h)^-1
    const int nlnk,      // number of ln k grid values
    const double* lx,    // multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of source tomographic bins (= shear_nbin)
    const int normalize, // 1: write dlnC = dC/C_ks; 0: write dC
    double*** table      // output [NSIZE][nlnk][nell]
  )
{
  halo_IA_unsupported("dC_ks_dlnk_tomo_limber_work");
  if (NSIZE != redshift.shear_nbin) {
    log_fatal("NSIZE = %d != shear_nbin = %d", NSIZE, redshift.shear_nbin);
    exit(1);
  }
  if (nlnk <= 0 || nell <= 0) {
    log_fatal("nlnk = %d and nell = %d must be positive", nlnk, nell);
    exit(1);
  }

  // per-bin source support, plus the union window that gates whether a
  // node is worth computing at all (outside it no bin contributes)
  double aminb[redshift.shear_nbin];
  double amaxb[redshift.shear_nbin];
  double aminw = 1.0;
  double amaxw = 0.0;
  for (int b = 0; b < redshift.shear_nbin; b++) {
    aminb[b] = amin_source(b);
    amaxb[b] = amax_source(b);
    if (!(aminb[b]>0) || !(aminb[b]<1) || !(amaxb[b]>0) || !(amaxb[b]<1)) {
      log_fatal("0 < amin/amax < 1 not true"); exit(1);
    }
    aminw = fmin(aminw, aminb[b]);
    amaxw = fmax(amaxw, amaxb[b]);
  }

  // -----------------------------------------------------------------------
  // Warm up all functions that lazily initialize internal static tables.
  // Must be called single-threaded before any parallel region touches them.
  // -----------------------------------------------------------------------
  {
    const double a = 0.5*(aminw + amaxw); // inside the source support
    struct chis chidchi = chi_all(a);
    const double fK   = chidchi.chi;
    const double hoh0 = hoverh0v2(a, chidchi.dchida);
    const double gf   = growfac(a);
    const double ell  = lx[0] + 0.5;
    (void) a_chi(fK);
    (void) f_K(fK);
    (void) W_kappa(a, fK, 0);
    (void) W_source(a, 0, hoh0);
    (void) IA_A1_Z1(a, gf, 0);
    (void) W_k(a, fK);
    (void) Pdelta(ell/fK, a);
  }

  // -----------------------------------------------------------------------
  // Allocate precomputed arrays (one entry per node p = f*nell + i)
  // -----------------------------------------------------------------------
  const int npts = nlnk*nell;

  double* AMP = (double*) malloc1d(npts);
  double* PKn = (double*) malloc1d(npts);
  double*** WC = (double***) malloc3d(3, redshift.shear_nbin, npts);
  zero3d(WC, 3, redshift.shear_nbin, npts);

  // -----------------------------------------------------------------------
  // Quadrature-side precompute (only when normalizing): C_ks needs its own
  // Gauss-Legendre node set along the line of sight, because the C_ell sum
  // runs over quadrature nodes, not (k, ell) grid nodes. Same machinery
  // and layouts as C_ks_tomo_limber_work: per-bin cosmo_nodes (the
  // integration limits differ per source bin), radial weights per
  // (source bin, node) in WCq, P_delta per (bin, ell, node) in KPq
  // (there k = (l + 1/2)/chi varies with ell at fixed node, so KPq keeps
  // the ell dimension the grid-side PKn does not need)
  // -----------------------------------------------------------------------
  gsl_integration_glfixed_table* w = NULL;
  cosmo_nodes cn_all[redshift.shear_nbin];
  int cnpts = 0;
  double*** WCq = NULL;
  double*** KPq = NULL;
  double** CKS = NULL;
  if (1 == normalize) {
    // the rule of C_ks_tomo_limber_work: the ladder times
    // integration_accuracy_ks, one panel per source bin
    const int hdi = abs(Ntable.high_def_integration);
    const int szint = (0 == hdi) ? 64 :
                         (1 == hdi) ? 128 :
                         (2 == hdi) ? 256 :
                         (3 == hdi) ? 512 :
                         (4 == hdi) ? 1024 :
                         (5 == hdi) ? 2048 :
                         (6 == hdi) ? 4096 : 8192;
    w = malloc_gslint_glfixed_scaled(szint, Ntable.integration_accuracy_ks,
        1, "integration_accuracy_ks");
    for (int b = 0; b < redshift.shear_nbin; b++) {
      cn_all[b] = create_cosmo_nodes(aminb[b], amaxb[b], w);
    }
    for (int q = 1; q < redshift.shear_nbin; q++) {
      if (cn_all[q].npts != cn_all[0].npts) {
        log_fatal("inconsistent quadrature size"); exit(1);
      }
    }
    cnpts = cn_all[0].npts;
    WCq = (double***) malloc3d(3, redshift.shear_nbin, cnpts);
    KPq = (double***) malloc3d(redshift.shear_nbin, nell, cnpts);
    CKS = (double**) malloc2d(NSIZE, nell);
    #pragma omp parallel
    {
      #pragma omp for collapse(2) schedule(static) nowait
      for (int b = 0; b < redshift.shear_nbin; b++) {
        for (int p = 0; p < cnpts; p++) {
          const cosmo_nodes* cn = &cn_all[b];
          const double a    = cn->data[CN_A][p];
          const double fK   = cn->data[CN_FK][p];
          const double hoh0 = cn->data[CN_HOVERH0][p];
          const double gf   = cn->data[CN_GROWFAC][p];
          WCq[0][b][p] = W_kappa(a, fK, b);
          WCq[1][b][p] = W_source(a, b, hoh0)*IA_A1_Z1(a, gf, b);
          WCq[2][b][p] = W_k(a, fK);
        }
      }
      #pragma omp for collapse(3) schedule(static)
      for (int b = 0; b < redshift.shear_nbin; b++) {
        for (int i = 0; i < nell; i++) {
          for (int p = 0; p < cnpts; p++) {
            const cosmo_nodes* cn = &cn_all[b];
            const double a   = cn->data[CN_A][p];
            const double fK  = cn->data[CN_FK][p];
            const double ell = lx[i] + 0.5;
            KPq[b][i][p] = Pdelta(ell/fK, a);
          }
        }
      }
    }
  }

  // -----------------------------------------------------------------------
  // Precompute per node: the dlnk amplitude, P_delta, and the radial
  // weights per source bin (WC, same layout as C_ks_tomo_limber_work;
  // each node has a single k, so P_delta needs no separate ell dimension
  // here). WC entries stay zero for the bins whose source support does
  // not contain the node's scale factor.
  // -----------------------------------------------------------------------
  #pragma omp parallel for collapse(2) schedule(static)
  for (int f = 0; f < nlnk; f++) {
    for (int i = 0; i < nell; i++) {
      const int p = f*nell + i;
      const double l = lx[i];
      const double ell = l + 0.5;
      // the (k, ell) pair selects one Limber node: chi(a) = ell/k, with k
      // converted from h/Mpc to the code's units of H0/c (times
      // cosmology.coverH0 = c/H0 in Mpc/h)
      const double a = a_chi(f_K(ell/(exp(lnkx[f])*cosmology.coverH0)));
      if (!(a > aminw && a < amaxw)) {
        AMP[p] = 0.0;
        PKn[p] = 0.0;
        continue;
      }
      struct chis chidchi = chi_all(a);
      const double growfac_a = growfac(a);
      const double hoverh0 = hoverh0v2(a, chidchi.dchida);
      const double fK = chidchi.chi;
      const double k = ell/fK;
      const double ell2 = ell*ell;
      const double ell_pf1 = l*(l + 1.)/ell2;
      const double tmp = (l - 1.)*l*(l + 1.)*(l + 2.);
      const double ell_pf2 = (tmp > 0) ? sqrt(tmp)/ell2 : 0.0;
      AMP[p] = (ell_pf1*ell_pf2)/fK;
      for (int b = 0; b < redshift.shear_nbin; b++) {
        if (!(a > aminb[b] && a < amaxb[b])) {
          continue; // outside bin b's source support: kernels stay 0
        }
        WC[0][b][p] = W_kappa(a, fK, b);
        WC[1][b][p] = W_source(a, b, hoverh0)*IA_A1_Z1(a, growfac_a, b);
        WC[2][b][p] = W_k(a, fK);
      }
      PKn[p] = Pdelta(k, a);
    }
  }

  // -----------------------------------------------------------------------
  // Main fill loop.
  //
  // Where the derivative differs from C_ks: in C_ks_tomo_limber_work each
  // output is a quadrature sum over the line of sight,
  //
  //   C_ks(l) = sum_p core(p) * (dchida[p]/fK[p]^2) * ell_prefactor * wt[p],
  //
  // because every scale factor contributes to one C_ell. Here each output
  // is one core evaluation with no reduction,
  //
  //   dC_ks/dlnk(k, l) = core(p(k, l)) * ell_prefactor / fK,
  //
  // because at fixed ell the Limber relation k = (l + 1/2)/chi picks a
  // single node p(k, l), and changing variables from a to ln k multiplies
  // the per-a integrand core * (dchida/fK^2) by |da/dlnk| = fK/dchida:
  // the dchida cancels and one power of 1/fK survives (2011.06469 eq 17).
  // AMP carries that per-node amplitude,
  // with AMP = 0 marking nodes outside every bin's source support and
  // zeroed WC kernels marking the per-bin exclusions. The core function
  // and its inputs (WC, PKn) are exactly the ones the C_ell sum uses:
  // only the amplitude and the absence of the sum differ.
  //
  // When normalizing, one thread team does everything: its first loop
  // computes the C_ks rows (the quadrature sum below, one row per source
  // bin - C_ks does not depend on k, so each row serves every f), and
  // after the loop's implicit barrier the same team fills the dC rows and
  // divides each one to dlnC = dC/C while it is still cache-hot. No
  // intermediate dC table exists and no pass re-reads the output.
  // The row pointers are hoisted before the inner loops, so the inner
  // index walks each row contiguously (vector loads instead of
  // gathers); restrict separately promises no aliasing between rows
  // written and rows read, so the compiler skips conservative reload
  // checks. Rows that may legally alias are const and only read.
  // -----------------------------------------------------------------------
  #pragma omp parallel
  {
  if (1 == normalize) { // C_ks rows first: the division below reads them
    #pragma omp for collapse(2) schedule(static)
    for (int b = 0; b < NSIZE; b++) {
      for (int i = 0; i < nell; i++) {
        const double* restrict fKq    = cn_all[b].data[CN_FK];
        const double* restrict dchida = cn_all[b].data[CN_DCHIDA];
        const double* restrict wtq    = cn_all[b].data[CN_WT];
        const double* restrict PKq    = KPq[b][i];
        const double* restrict WK1q   = WCq[0][b];
        const double* restrict WS1q   = WCq[1][b];
        const double* restrict WKCq   = WCq[2][b];
        const double l = lx[i];
        const double ell = l + 0.5;
        const double ell2 = ell*ell;
        const double ell_pf1 = l*(l + 1.)/ell2;
        const double tmp = (l - 1.)*l*(l + 1.)*(l + 2.);
        const double ell_pf2 = (tmp > 0) ? sqrt(tmp)/ell2 : 0.0;
        const double ell_pf = ell_pf1*ell_pf2;
        double sum = 0.0;
        #pragma omp simd reduction(+:sum)
        for (int p = 0; p < cnpts; p++) {
          const double ampq = (dchida[p]/(fKq[p]*fKq[p]))*ell_pf;
          sum += int_for_C_ks_tomo_limber_core(PKq[p],
                                               WK1q[p],
                                               WKCq[p],
                                               WS1q[p]) * ampq * wtq[p];
        }
        CKS[b][i] = sum;
      }
    } // implicit barrier: C_ks rows complete before any division below
  }
  #pragma omp for collapse(2) schedule(static)
  for (int b = 0; b < NSIZE; b++) {
    for (int f = 0; f < nlnk; f++) {
      const double* restrict amp = &AMP[f*nell];
      const double* restrict PK  = &PKn[f*nell];
      const double* restrict WK1 = &WC[0][b][f*nell];
      const double* restrict WS1 = &WC[1][b][f*nell];
      const double* restrict WKC = &WC[2][b][f*nell];
      double* restrict out = table[b][f];
      #pragma omp simd
      for (int i = 0; i < nell; i++) {
        out[i] = int_for_C_ks_tomo_limber_core(PK[i],
                                               WK1[i],
                                               WKC[i],
                                               WS1[i]) * amp[i];
      }
      if (1 == normalize) { // dlnC = dC/C, dividing while the row is
        // cache-hot; a near-zero dC passes through and a near-zero C gives
        // 0, so the ratio never blows up where the spectrum vanishes
        const double* restrict cks = CKS[b];
        #pragma omp simd
        for (int i = 0; i < nell; i++) {
          const double dCKS = out[i];
          const double CKSv = (fabs(dCKS) > 1e-30) ? cks[i] : 1.0;
          out[i] = (fabs(CKSv) > 1e-30) ? dCKS/CKSv : 0.0;
        }
      }
    }
  }
  } // end of the parallel region
  free(AMP);
  free(PKn);
  free(WC);
  if (1 == normalize) {
    free(CKS);
    free(WCq);
    free(KPq);
    for (int b = 0; b < redshift.shear_nbin; b++) {
      free_cosmo_nodes(&cn_all[b]);
    }
    gsl_integration_glfixed_table_free(w);
  }
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Shared state between C_ks_tomo_limber (which builds the interpolation table)
// and C_ks_tomo_limber_fill (which reads it to fill Cl arrays at ~100k ell
// values for real-space correlation functions).
//
//   tab     - pointer to the cached table[shear_nbin][nell]
//             (owned by C_ks_tomo_limber's static)
//   lim[0]  - log(l_min) of the interpolation grid
//   lim[1]  - log(l_max) of the interpolation grid
//   lim[2]  - uniform spacing in log(l): (lim[1] - lim[0]) / (nell - 1)
//   nell    - number of grid points in the interpolation table
// ---------------------------------------------------------------------------
static struct { double** tab; double lim[3]; int nell; } ks_ = {0};

// ---------------------------------------------------------------------------
// CMB-lensing x shear angular power spectrum C_l with interpolation.
// Builds the (source bin, log ell) table with one
// C_ks_tomo_limber_nointerp_ells call, then caches it for subsequent
// lookups. Returns the interpolated value at the requested l via
// interpol1d.
//
// Why the table is shared through the ks_ static struct: the
// real-space projection (w_ks_tomo) needs C_l at every integer
// multipole up to Ntable.LMAX ~ 1e5, for every tomographic pair,
// inside its Legendre/Hankel sums - millions of table reads per
// likelihood evaluation. Only the vectorized batch reader
// (C_ks_tomo_limber_fill, which runs the interpol1d linear read four
// multipoles at a time through AVX2 gathers) sustains that rate;
// calling this function one multipole at a time would dominate the
// whole evaluation.
//
// The struct is how the table travels between the two functions.
// The builder (this function) and the reader (the _fill) never call
// each other - the real-space projection calls the builder once to
// refresh the table and then the reader, the C_ell paths call only the
// builder - so no argument list connects them. Instead the
// builder publishes the table pointer and the grid geometry (the
// ln(ell) limits, spacing and node count) in the file-scope struct,
// and the reader picks them up there.
//
// When Ntable.N_ell[NODES_COARSE] is active, the exact quadrature instead
// runs on the internal coarse grid and the house cubic spline
// upsamples onto the unchanged N_ell nodes (the strategy block inside
// explains why this wins).
//
// Cache invalidation:
// recomputes when any of these change:
//   cosmology.random, nuisance.random_photoz_shear, nuisance.random_ia,
//   redshift.random_shear, Ntable.random
// Stored values carry no CMB beam or pixel window; w_ks_tomo multiplies
// its own copy by the beam_cmb/w_pixel filter.
//
// Parameters:
//   l  - multipole moment (continuous; outside the grid the lookup warns
//        and extrapolates)
//   ni - source redshift bin (the CMB is a single source plane, so there
//        is no second bin index)
//
// Returns:
//   C_l^ks of source bin ni
// ---------------------------------------------------------------------------
double C_ks_tomo_limber(
    const double l,  // multipole moment (continuous)
    const int ni     // source redshift bin
  )
{
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static double** table = NULL;
  static int nell;
  static double lim[3];
  static double* lx = NULL;
  static int ncoarse = 0;  // active internal coarse grid size (0 = off)
  static double dlnc = 0.; // coarse grid spacing in ln(ell)
  static double* lxc = NULL;   // coarse ell nodes
  static int* qidx = NULL;     // fine node -> coarse interval (uniform
  static double* qdel = NULL;  //   grids: precomputed, no search)
  static double** tabc = NULL; // coarse C_ell values
  static double** cspl = NULL; // natural-cubic-spline c coefficients

  // the tables have one row per source bin: cache[5] holds the bin count
  // they were sized and filled with
  if (NULL == table ||
      fdiff2(cache[4], Ntable.random) ||
      cache[5] != (uint64_t) redshift.shear_nbin) {
    nell = Ntable.N_ell[NODES_DENSE];
    lim[0] = log(fmax(limits.LMIN_tab, 1.0));
    lim[1] = log(Ntable.LMAX + 1);
    lim[2] = (lim[1] - lim[0])/((double) Ntable.N_ell[NODES_DENSE] - 1.0);

    if (table != NULL) free(table);
    table = (double**) malloc2d(redshift.shear_nbin, Ntable.N_ell[NODES_DENSE]);

    ks_.tab    = table;
    ks_.lim[0] = lim[0];
    ks_.lim[1] = lim[1];
    ks_.lim[2] = lim[2];
    ks_.nell   = nell;

    if (lx != NULL) free(lx);
    lx = (double*) malloc1d(nell);
    for (int i = 0; i < nell; i++) {
      lx[i] = exp(lim[0] + i*lim[2]);
    }

    // Coarse-grid workspace (the strategy is explained where the grid
    // is used, in the refill block below): every allocation lives
    // here, in the Ntable rebuild block; the per-cosmology refill only
    // fills. The pieces are:
    //   lxc        - the ncoarse ell nodes, log-spaced over the same
    //                [lim[0], lim[1]] range as the fine table
    //   tabc, cspl - the coarse C_ell values and their cubic-spline
    //                coefficients, one row per source bin
    //   qidx, qdel - for each fine node, the coarse interval it falls
    //                in and its ln(ell) offset from that interval's
    //                left node: both grids are uniform in ln(ell) with
    //                shared endpoints, so this is pure grid geometry,
    //                computed once - no search of any kind at refill
    if (lxc  != NULL) { free(lxc);  lxc  = NULL; }
    if (qidx != NULL) { free(qidx); qidx = NULL; }
    if (qdel != NULL) { free(qdel); qdel = NULL; }
    if (tabc != NULL) { free(tabc); tabc = NULL; }
    if (cspl != NULL) { free(cspl); cspl = NULL; }
    const int nc = Ntable.N_ell[NODES_COARSE];
    ncoarse = (nc > 3 && nc < nell) ? nc : 0;
    if (ncoarse > 0) {
      dlnc = (lim[1] - lim[0]) / ((double) ncoarse - 1.0);
      lxc = (double*) malloc1d(ncoarse);
      for (int i=0; i<ncoarse; i++) {
        lxc[i] = exp(lim[0] + i*dlnc);
      }
      qidx = (int*) malloc(sizeof(int) * nell);
      qdel = (double*) malloc1d(nell);
      for (int i=0; i<nell; i++) {
        // Where does fine node i sit on the coarse grid? Both grids
        // run over the same [lim[0], lim[1]] in ln(ell), so the map
        // is pure arithmetic:
        //
        //   fine node i -> ln(ell) = lim[0] + i*lim[2]
        //               -> r = i*lim[2]/dlnc   (coarse spacings in)
        //               -> j = (int) r         (interval's left node)
        //               -> qdel = (r - j)*dlnc (offset inside it)
        //
        // The spline evaluates on interval [j, j+1], so the largest
        // legal j is ncoarse-2, the left node of the last interval.
        //
        // Why the clamp: at the shared top endpoint, i*lim[2] and
        // (ncoarse-1)*dlnc are two floating-point roundings of the
        // same length lim[1] - lim[0]. r can therefore land one ulp
        // above ncoarse-1 and truncate to j = ncoarse-1 - one past
        // the last interval. The clamp moves that node back onto the
        // last interval, where it evaluates at (at most one ulp
        // past) the interval's right endpoint.
        const double r = (double) i * lim[2] / dlnc;
        int j = (int) r;
        if (j > ncoarse - 2) {
          j = ncoarse - 2;
        }
        qidx[i] = j;
        qdel[i] = (r - j) * dlnc; // offset from node j, in ln(ell)
      }
      tabc = (double**) malloc2d(redshift.shear_nbin, ncoarse);
      cspl = (double**) malloc2d(redshift.shear_nbin, ncoarse);
    }
  }

  if (fdiff2(cache[0], cosmology.random) ||
      fdiff2(cache[1], nuisance.random_photoz_shear) ||
      fdiff2(cache[2], nuisance.random_ia) ||
      fdiff2(cache[3], redshift.random_shear) ||
      fdiff2(cache[4], Ntable.random) ||
      cache[5] != (uint64_t) redshift.shear_nbin)
  {
    if (ncoarse > 0) {
      // ---------------------------------------------------------------
      // The internal coarse grid: general strategy.
      //
      // The real-space projection (w_ks_tomo, via the shared ks_
      // struct and C_ks_tomo_limber_fill) reads this table at every
      // integer ell up to Ntable.LMAX inside its Legendre
      // sums. At that call rate only the optimized, vectorized linear
      // read is affordable: a cubic-spline lookup per ell would
      // dominate the whole evaluation.
      //
      // A linear read, however, is only accurate on a dense table -
      // and each dense-table node costs one exact Limber
      // quadrature, which is the expensive part.
      //
      // The coarse grid splits the difference: a cubic spline carries
      // far more accuracy per node than a linear segment, so the
      // expensive quadratures run on few nodes and a cheap cubic
      // upsampling fills the dense table:
      //
      //   exact Limber quadrature on ncoarse nodes
      //     -> spline_coeffs_uniform: one tridiagonal solve per row
      //     -> Horner evaluation at the precomputed fine offsets
      //     -> the unchanged dense table
      //     -> the same fast linear reads by every consumer
      //
      // This is safe because C_ks is smooth in ln(ell) - both
      // fields are lensing kernels, no galaxy density enters; C_gg
      // keeps the exact grid (see its header).
      // ---------------------------------------------------------------
      C_ks_tomo_limber_nointerp_ells(lxc, ncoarse, redshift.shear_nbin, tabc);

      const double hc = dlnc;
      const double inv_hc = 1.0/dlnc;
      #pragma omp parallel for schedule(static)
      for (int nz=0; nz<redshift.shear_nbin; nz++) {
        spline_coeffs_uniform(tabc[nz], ncoarse, hc, cspl[nz]);
      }
      // Upsampling. On interval [x_j, x_j + h] the house spline
      // (spline_coeffs_uniform) is the cubic
      //
      //   S(x_j + dx) = y_j + b dx + c_j dx^2 + d dx^3
      //
      // where c is the coefficient array the tridiagonal solve above
      // produced: the spline's second derivative / 2, with natural
      // boundaries c_0 = c_{n-1} = 0.
      //
      // The other two coefficients follow from two conditions:
      //
      //   S'' runs linearly from 2 c_j to 2 c_{j+1}
      //     -> d = (c_{j+1} - c_j) / (3 h)
      //
      //   S(x_{j+1}) = y_{j+1}, interpolate the right node
      //     -> b = (y_{j+1} - y_j)/h - h (c_{j+1} + 2 c_j)/3
      //
      // The polynomial is evaluated in Horner form; qidx/qdel hold
      // each fine node's precomputed interval j and offset dx.
      #pragma omp parallel for collapse(2) schedule(static)
      for (int nz=0; nz<redshift.shear_nbin; nz++) {
        for (int i=0; i<nell; i++) {
          const double* restrict y = tabc[nz];
          const double* restrict cc = cspl[nz];
          const int j = qidx[i];
          const double b = (y[j+1] - y[j])*inv_hc
                           - hc*(cc[j+1] + 2.0*cc[j])/3.0;
          const double d = (cc[j+1] - cc[j])/(3.0*hc);
          table[nz][i] = y[j] + qdel[i]*(b + qdel[i]*(cc[j] + qdel[i]*d));
        }
      }
    }
    else {
      C_ks_tomo_limber_nointerp_ells(lx, nell, redshift.shear_nbin, table);
    }

    cache[0] = cosmology.random;
    cache[1] = nuisance.random_photoz_shear;
    cache[2] = nuisance.random_ia;
    cache[3] = redshift.random_shear;
    cache[4] = Ntable.random;
    cache[5] = (uint64_t) redshift.shear_nbin;
  }
  
  if (ni < 0 || ni > redshift.shear_nbin - 1) {
    log_fatal("error in selecting bin number ni = %d", ni); exit(1);
  }
  const double lnl = log(l);
  if (lnl < lim[0]) {
    log_warn("l = %e < lmin = %e. Extrapolation adopted", l, exp(lim[0]));
  }
  if (lnl > lim[1]) {
    log_warn("l = %e > lmax = %e. Extrapolation adopted", l, exp(lim[1]));
  }
  const int q =  ni; 
  if (q < 0 || q > redshift.shear_nbin - 1) {
    log_fatal("internal logic error in selecting bin number");
    exit(1);
  }
  return interpol1d(table[q], Ntable.N_ell[NODES_DENSE], lim[0], lim[1], lim[2], lnl);
}

// ---------------------------------------------------------------------------
// Fast batch interpolation of the CMB-lensing x shear C_l table at
// integer multipoles. Called by w_ks_tomo to fill ~100k ell values for the
// Hankel transform C_l -> w_ks(theta): the vectorized fill is faster than
// per-ell lookups, and GCC cannot auto-vectorize the indirect (gather)
// table access, so limber_fill_interp provides the explicit AVX2 path
// (i32gather_pd, 4 ells per iteration).
//
// Requires C_ks_tomo_limber to have been called first to populate ks_.tab.
// The output carries no CMB beam or pixel window (w_ks_tomo applies it).
//
// Parameters:
//   nz     - source bin index (0..shear_nbin-1)
//   lmin   - first multipole to fill (inclusive)
//   lmax   - last multipole to fill (exclusive)
//   ln_ell - precomputed log(l) array, indexed by l
//   out    - output C_l array, indexed by l
//
// Returns:
//   nothing; the interpolated C_l are written into out at indices
//   lmin..lmax-1
// ---------------------------------------------------------------------------
void C_ks_tomo_limber_fill(
    const int nz, const int lmin, const int lmax,
    const double* restrict ln_ell, double* restrict out)
{
  if (NULL == ks_.tab) {
    log_fatal("the ks table is not built: call C_ks_tomo_limber first");
    exit(1);
  }
  const double* tab[1] = { ks_.tab[nz] };
  double* dst[1] = { out };
  limber_fill_interp(1, tab, dst, lmin, lmax, ln_ell,
                     ks_.lim[0], 1.0/ks_.lim[2], ks_.nell);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// KK = CMB LENSING AUTO
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Scalar integrand for C_kk (CMB lensing convergence auto spectrum).
//
// At the Limber wavenumber k = (l + 1/2)/fK:
//
//   integrand(a) = W_k(a, fK)^2 * P_delta(k, a) * (dchi/da / fK^2)
//                  * [l*(l+1)/(l+0.5)^2]^2
//
// with two powers of the spin-0 convergence ell prefactor, one per
// convergence field (1812.05995 eqs 74-79). The CMB is a single source
// plane, so there is no tomographic bin index, and no CMB beam or pixel
// window enters here.
//
// Parameters:
//   a      - scale factor (integration variable; must satisfy 0 < a < 1)
//   params - double[1]: ar[0] = l, the multipole moment
//
// Returns:
//   the Limber integrand at scale factor a (GSL integrand interface)
// ---------------------------------------------------------------------------
double int_for_C_kk_limber(double a, void* params)
{
  if (!(a>0) || !(a<1)) {
    log_fatal("a>0 and a<1 not true"); exit(1);
  }
  
  double* ar = (double*) params;
  const double l = ar[0];
  
  struct chis chidchi = chi_all(a);
  const double ell = l + 0.5;
  const double fK = chidchi.chi;
  const double k = ell/fK;
  const double WK = W_k(a, fK);
  const double PK = Pdelta(k,a);
  
  const double ell_prefactor = l*(l + 1.0)/(ell*ell); // 1812.05995 eqs 74-79

  return WK*WK*PK*(chidchi.dchida/(fK*fK))*ell_prefactor*ell_prefactor;
}

// ---------------------------------------------------------------------------
// Single-ell CMB lensing convergence auto C_l via GSL fixed-order
// Gauss-Legendre quadrature of int_for_C_kk_limber over the scale factor
// range [limits.a_min*(1 + 1e-5), 0.99999]: the full line of sight, since
// the CMB is a single source plane with no per-bin integration range.
//
// With init = 1 the integrand is evaluated once at amin instead, warming
// the statics inside the distance, lensing kernel and power spectrum
// functions so later calls can run inside parallel regions (C_kk_limber
// does this before its parallel table fill).
//
// Cache invalidation:
// the static GSL table w, whose size is selected by
// abs(Ntable.high_def_integration) and Ntable.integration_accuracy_kk
// (one panel: the whole line of sight), rebuilds when Ntable.random
// changes.
//
// Parameters:
//   l    - multipole moment
//   init - 1 = warm up statics only, 0 = compute
//
// Returns:
//   C_l^kk (integrand value at amin when init = 1); no CMB beam or pixel
//   window is applied
// ---------------------------------------------------------------------------
double C_kk_limber_nointerp(const double l, const int init)
{
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static gsl_integration_glfixed_table* w = NULL;
  
  if (NULL == w || fdiff2(cache[0], Ntable.random)) {
    const int hdi = abs(Ntable.high_def_integration);
    const int szint = (0 == hdi) ? 64 :
                         (1 == hdi) ? 128 : 
                         (2 == hdi) ? 256 : 
                         (3 == hdi) ? 512 :
                         (4 == hdi) ? 1024 :
                         (5 == hdi) ? 2048 :
                         (6 == hdi) ? 4096 : 8192;
    if (w != NULL) {
      gsl_integration_glfixed_table_free(w);
    }
    w = malloc_gslint_glfixed_scaled(szint, Ntable.integration_accuracy_kk,
        1, "integration_accuracy_kk");
    cache[0] = Ntable.random;
  }

  double ar[1] = {l};
  // Endpoints nudged off the exact limits: the distance/growth tables
  // cover [limits.a_min, 1] and the integrand requires a strictly
  // inside (0, 1) - at a = 1, chi -> 0 and the Limber wavenumber
  // k = (l + 1/2)/chi diverges. The relative 1e-5 and the 0.99999 keep
  // every quadrature node inside both domains.
  const double amin = limits.a_min*(1. + 1.e-5);
  const double amax = 0.99999;
  
  double res = 0.0;
  if (init == 1) {
    res = int_for_C_kk_limber(amin, (void*) ar);
  }
  else {
    gsl_function F;
    F.params = (void*) ar;
    F.function = int_for_C_kk_limber;
    res = gsl_integration_glfixed(&F, amin, amax, w);
  }
  return res;
}

// ---------------------------------------------------------------------------
// CMB lensing convergence auto power spectrum C_l^kk with interpolation.
//
// Builds a single log-spaced table (Ntable.N_ell[NODES_DENSE] points covering
// l = LMIN_tab..LMAX) filled per ell by C_kk_limber_nointerp inside an
// OpenMP loop, after one single-threaded init call warms the statics.
// There is no tomography, so the table is one-dimensional.
//
// Cache invalidation:
// the table allocation and grid limits rebuild when
// the table is NULL or Ntable.random changes; the values refill when
// cosmology.random or Ntable.random change.
//
// Parameters:
//   l - multipole moment (continuous; outside the grid the lookup warns
//       and extrapolates)
//
// Returns:
//   C_l^kk, interpolated from the cached table via interpol1d; no CMB
//   beam or pixel window is applied
// ---------------------------------------------------------------------------
double C_kk_limber(const double l)
{
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static double* table = NULL;
  static double lim[3];

  if (NULL == table || fdiff2(cache[1], Ntable.random)) {
    lim[0] = log(fmax(limits.LMIN_tab, 1.0));
    lim[1] = log(Ntable.LMAX + 1);
    lim[2] = (lim[1] - lim[0])/((double) Ntable.N_ell[NODES_DENSE] - 1.0);
    if (table != NULL) free(table);
    table = (double*) malloc1d(Ntable.N_ell[NODES_DENSE]);
  }
  if (fdiff2(cache[0], cosmology.random) || fdiff2(cache[1], Ntable.random)) {
    (void) C_kk_limber_nointerp(exp(lim[0]), 1); // init static vars    
    #pragma omp parallel for schedule(static)
    for (int i=0; i<Ntable.N_ell[NODES_DENSE]; i++) {
      const double lx = exp(lim[0] + i*lim[2]);
      table[i] = C_kk_limber_nointerp(lx, 0);
    }
    cache[0] = cosmology.random;
    cache[1] = Ntable.random;
  }

  const double lnl = log(l);
  if (lnl < lim[0]) {
    log_warn("l = %e < lmin = %e. Extrapolation adopted", l, exp(lim[0]));
  }
  if (lnl > lim[1]) {
    log_warn("l = %e > lmax = %e. Extrapolation adopted", l, exp(lim[1]));
  }
  return interpol1d(table, Ntable.N_ell[NODES_DENSE], lim[0], lim[1], lim[2], lnl);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// Non-Limber (Angular Power Spectrum)
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------

// ----------------------------------------------------------------------------
// The non-Limber pipeline (C_cl_tomo for gg, C_gs_tomo for gs):
//
//   radial kernels fx on the log-chi grid
//     -> cfftlog_ells_p1   ell-independent forward FFT of every active
//                          (bin, component) row, done once per call
//     -> cfftlog_ells_p2   ell-dependent inverse transform, blocks of
//                          16 multipoles: Gamma kernel x forward
//                          coefficients -> inverse FFT -> Fy
//     -> assemble          per pair: sum_q F_1 F_2 k^3 P_lin dlnk
//                          gives C^fftlog(P_lin)
//     -> combine           C_l = C^fftlog(P_lin) + C^Limber(P_NL)
//                                - C^Limber(P_lin)  (FKEM split)
//     -> converge          after each block, a bin/pair whose C_l
//                          matches its Limber value within tol freezes;
//                          its remaining multipoles take the
//                          Limber-path values
// ----------------------------------------------------------------------------

// next_fft_size (basics.c) rounds every FFTLog grid length here up to
// the next number whose only prime factors are 2, 3, 5 and 7, the
// radices FFTW transforms fastest; the call sites take their even
// lengths from the sibling next_even_fft_size_radix7.

// The FFTLog configuration of one radial component (cosmo2D.h,
// cfftlog_config); config is this file's short name for it.
typedef cfftlog_config config;

// ---------------------------------------------------------------------------
// Non-Limber projection via FFTLog: Phase 1 (ell-independent forward
// transform). Shared by C_cl_tomo (gg) and C_gs_tomo (gs).
//
// The non-Limber angular power spectra use the FFTLog algorithm
// to evaluate the Hankel-like integral that replaces the Limber approximation
// at low multipoles (l < LMAX_NOLIMBER). The computation is split into two
// phases to avoid redundant work:
//
//   Phase 1 (this function): forward FFT of the radial weight functions.
//     The input functions fx[i][j][q] - galaxy density (j=0), RSD velocity
//     (j=1), and optionally magnification (j=2) - are biased by x^(-nu),
//     zero-padded to an FFT-friendly size N[j][2], and forward-transformed.
//     None of this depends on multipole l, so it is done once.
//
//   Phase 2 (cfftlog_ells_p2): ell-dependent inverse transform.
//     For each multipole l, computes the Gamma-function kernel g_l(z),
//     multiplies it against the forward-transformed data, and inverse-FFTs
//     to obtain the projected functions Fy[i][j][k][q]. This is called
//     repeatedly in blocks of BLOCK ells with early termination when the
//     non-Limber result converges to the Limber result.
//
// The split saves ~30-50% of total FFTLog time because the forward FFT
// (dominated by FFTW + windowing) is O(nbins * SIZE2 * N*logN), while
// the inverse transform is O(nbins * SIZE2 * BLOCK * N*logN) and runs
// many times as ells are processed in blocks.
//
// Memory layout:
//   fx[SIZE1][SIZE2][Nx]:  input radial weight functions on the chi grid
//     fx[i][0] = chi * n(z) * D(a) * (H/H0) * b1(z)    (galaxy density)
//     fx[i][1] = -chi * n(z) * D(a) * (H/H0) * f(a)    (RSD velocity)
//     fx[i][2] = (W_mag / fK / real_coverH0^2) * D(a)   (magnification,
//                optional; real_coverH0 = c/H0 in Mpc)
//     (rows are lens bins in C_cl_tomo; C_gs_tomo appends source rows
//     whose slot 2 carries the lensing + IA kernel instead)
//   toutfwd[SIZE1*SIZE2][Nmax/2+1]: output forward FFT coefficients
//     indexed as toutfwd[i*SIZE2+j] for bin i, component j
//   eta_m[SIZE2][Nmax/2+1]: output Fourier-space frequencies
//     eta_m[j][q] = 2*pi*q / (dlnx * N[j][2])
//
// The c-window - a C^1 smoothed-step taper in Fourier space,
// W(t) = t - sin(2 pi t)/(2 pi), the normalized integral of a raised
// cosine - is applied after the forward FFT to suppress ringing from
// the finite chi range (the formula and its properties are derived at
// the taper table below). The width of the tapered band is controlled
// by cfg[j].c_window_width (typically 0.25).
//
// Cache invalidation:
// the static FFTW forward plans (planf) and the
// c-window tables (W_table, W_kmax) rebuild only when SIZE2 or any
// N[j][2] changes (i.e., when Ntable settings change, not on every
// cosmology evaluation).
//
// Parameters:
//   x       - chi grid values, length Nx (log-spaced)
//   fx      - input functions fx[SIZE1][SIZE2][Nx]
//   Nx      - number of chi grid points
//   cfg     - FFTLog config per component (nu, c_window_width, N_pad)
//   toutfwd - output forward FFT coefficients [SIZE1*SIZE2][Nmax/2+1]
//   eta_m   - output Fourier frequencies [SIZE2][Nmax/2+1]
//   N       - per-component sizes: N[j][0] = N_pad, N[j][1] = Nx,
//             N[j][2] = FFT size
//   Nmax    - max(N[j][2]) across all components
//   active  - per-(row, component) activity mask [SIZE1][SIZE2], or NULL
//             for all active: an inactive (i, j) slot skips its forward
//             FFT and writes zero coefficients (callers whose slots hold
//             identically zero kernels save the transform)
//   SIZE1   - number of radial rows (bins)
//   SIZE2   - number of radial components per row (2 or 3)
//
// Returns:
//   nothing; toutfwd and eta_m are filled
// ---------------------------------------------------------------------------
void cfftlog_ells_p1(
    double* const x,                        // chi grid values, length Nx (log-spaced)
    double* const* const* const fx,         // input functions fx[SIZE1][SIZE2][Nx]
    int const Nx,                           // number of chi grid points
    config* const cfg,                      // FFTLog config per component (nu, c_window_width, derivative, N_pad)
    fftw_complex* const* const toutfwd,     // output forward FFT coefficients [SIZE1*SIZE2][Nmax/2+1]
    double* const* const eta_m,             // output Fourier frequencies [SIZE2][Nmax/2+1]
    int N[][3],                             // per-component sizes: N[j][0]=N_pad, N[j][1]=Nx, N[j][2]=FFT size
    int const Nmax,                         // max(N[j][2]) across all components
    const int* const* const active,         // activity mask [SIZE1][SIZE2]; NULL = all active
    int const SIZE1,                        // number of radial rows (bins)
    int const SIZE2                         // number of radial components (2 without magnification, 3 with)
  )
{
  static int cache[MAX_SIZE_ARRAYS];
  static int cached_N2[MAX_SIZE_ARRAYS];
  static fftw_plan* planf = NULL;
  static double** W_table = NULL;
  static int* W_kmax = NULL;

  int rebuild = (planf == NULL || SIZE2 != cache[0]);
  for (int j = 0; j < SIZE2 && !rebuild; j++) {
    if (cached_N2[j] != N[j][2]) rebuild = 1;
  }

  // Bias each active row by x^-nu and zero-pad it into fb: N[j][0]
  // guard zeros, the Nx biased samples, then zeros up to the FFT size.
  double*** fb = (double***) malloc3d(SIZE1, SIZE2, Nmax); // biased input func
  #pragma omp parallel for collapse(2) schedule(static)
  for(int i=0; i<SIZE1; i++) {
    for(int j=0; j<SIZE2; j++) {
      if (active != NULL && !active[i][j]) {
        continue; // slot skipped: fb never read (the FFT below skips too)
      }
      for(int k=0; k<N[j][0]; k++) {
        fb[i][j][k] = 0.; // padding
      }
      for(int k=N[j][0]; k<N[j][0]+N[j][1]; k++) {
        const int q = k - N[j][0];
        if (q < 0 || q > Nx-1) {
          log_fatal("logical error on the array indexes"); exit(1);
        }
        fb[i][j][k] = fx[i][j][q] / pow(x[q], cfg[j].nu) ;
      }
      for(int k=N[j][0]+N[j][1]; k<N[j][2]; k++) {
        fb[i][j][k] = 0.; // padding
      }
    }
  }

  // FFTW forward plans and the c-window taper table: rebuilt only when
  // SIZE2 or an FFT size changed, never per cosmology.
  if (rebuild) {
    if (planf != NULL) {
      for (int j = 0; j < cache[0]; j++) {
        fftw_destroy_plan(planf[j]);
      }
      free(planf);
    }
    planf = (fftw_plan*) malloc(sizeof(fftw_plan) * SIZE2);
    for (int j=0; j<SIZE2; j++) {
      planf[j] = fftw_plan_dft_r2c_1d(N[j][2], 
                                      fb[0][j], 
                                      toutfwd[0*SIZE2+j],
                                      FFTW_ESTIMATE);
      cached_N2[j] = N[j][2];
    }
    cache[0] = SIZE2; 

    if (W_table != NULL) {
        free(W_table);
    }
    W_table = (double**) malloc2d(SIZE2, Nmax/2 + 1);
    if (W_kmax != NULL) {
      free(W_kmax);
    }
    W_kmax  = (int*) malloc(sizeof(int) * SIZE2);

    // The taper table. With t = k/kmax in [0, 1],
    //
    //   W(t) = t - sin(2 pi t)/(2 pi)
    //
    // is the normalized integral of the raised cosine 1 - cos(2 pi t):
    // W(0) = 0, W(1) = 1, and W'(0) = W'(1) = 0, so the taper joins
    // both ends with continuous slope (C^1) and adds no ringing of its
    // own. It is applied below from the Nyquist entry downward over
    // the top c_window_width fraction of the stored spectrum, running
    // from W = 1 (interior untouched) to W = 0 at Nyquist.
    const double inv_2pi = 1.0 / (2.0 * M_PI);
    for (int j=0; j<SIZE2; j++) {
      const double cww = cfg[j].c_window_width;
      if (!(cww > 0) || !(cww < 1)) {
          log_fatal("improper window width"); exit(1);
      }
      const int halfN = N[j][2] / 2;
      const int kmax = (int)(halfN * cww);
      if (kmax <= 0) {
          log_fatal("kmax <= 0 in c-window"); exit(1);
      }
      W_kmax[j] = kmax;
      for (int k = 0; k < kmax + 1; k++) {
        W_table[j][k] = (double)k / kmax - sin(2.0 * M_PI * k / kmax) * inv_2pi;
      }
    }   
  }

  #pragma omp parallel for collapse(2) schedule(static)
  for(int i=0; i<SIZE1; i++) {
    for(int j=0; j<SIZE2; j++) {
      if (active != NULL && !active[i][j]) { // zero coefficients, no FFT
        for (int q=0; q<Nmax/2+1; q++) {
          toutfwd[i*SIZE2+j][q] = 0.0;
        }
        continue;
      }
      fftw_execute_dft_r2c(planf[j], fb[i][j], toutfwd[i*SIZE2+j]);
      // Apply the c-window taper: entry halfN - k is scaled by W[k],
      // so the highest |m| modes - the ones carrying the finite-range
      // ringing - are suppressed down to zero at Nyquist, while the
      // low-|m| modes, which hold the smooth physical kernel, pass
      // untouched. The r2c layout stores only m = 0..N/2 of the real
      // input, so this top-of-spectrum sweep is the whole taper.
      const int halfN = N[j][2]/2;
      const int kmax = W_kmax[j];
      const double* const W = W_table[j];
      for(int k=0; k<(kmax+1); k++) { // window for right-side
        toutfwd[i*SIZE2+j][halfN-k] *= W[k];
      }
    }
  }

  // Fourier-space frequencies of the log grid, per component:
  // eta_m[j][q] = 2 pi q / (dlnx * N[j][2]).
  const double dlnx = log(x[1]/x[0]);
  for(int j=0; j<SIZE2; j++) {
    const double scale = (2.0*M_PI/(dlnx * N[j][2]));
    for(int q=0; q<N[j][2]/2+1; q++) {
      eta_m[j][q] = scale * q;  
    }
  }

  free((void*) fb);
}

// ---------------------------------------------------------------------------
// Non-Limber projection via FFTLog: Phase 2 (ell-dependent inverse
// transform). Shared by C_cl_tomo (gg) and C_gs_tomo (gs).
//
// Processes a block of multipoles l = ks..ke-1, computing the projected
// radial functions Fy[i][j][k][q] and wavenumber grid y[i][k][q] for each
// radial row i, radial component j, multipole k, and chi-node q.
//
// Called from C_cl_tomo_core and C_gs_tomo_core in a loop over runs of
// at most BLOCK = 16 multipoles, with early termination when the
// non-Limber result converges to the Limber result (rows whose spectra
// have all converged are skipped via the converged array).
//
// Algorithmic steps for each block:
//
//   1. Wavenumber grid: y[i][k][q] = (k+1) / x[Nx-1-q]
//      The output wavenumber at each chi-node, reversed relative to x.
//
//   2. Gamma-function kernel gl[j][k][q]:
//      The Bessel-function transform kernel in Fourier space, computed via
//      the Lanczos approximation to ln(Gamma). Depends on cfg[j].derivative:
//        case 0: gl = exp(z*ln2) * Gamma((k+z)/2) / Gamma((3+k-z)/2)
//        case 1: gl = -(z-1) * exp((z-1)*ln2) * Gamma((k+z-1)/2) / Gamma((4+k-z)/2)
//        case 2: gl = (z-1)(z-2) * exp((z-2)*ln2) * Gamma((k+z-2)/2) / Gamma((5+k-z)/2)
//      where z = nu + i*eta_m[j][q] is the complex biasing parameter.
//
//      Optimization: only the first two ells (ks, ks+1) are computed from
//      the full Lanczos formula. Subsequent ells use the Gamma recurrence
//      relation Gamma(a+1) = a*Gamma(a), which gives:
//        gl[k+2] = gl[k] * (k + z - d) / (k + 3 - z + d)
//      with d = cfg[j].derivative (the case blocks below spell out each).
//      This reduces O(BLOCK * N/2) Lanczos evaluations to O(2 * N/2)
//      plus O(BLOCK * N/2) complex multiplies - a major speedup since
//      each lnGamma costs 8 complex divisions and 2 clog (plus a csin and
//      a clog on the reflection branch), and each gl two lnGamma and a
//      cexp.
//
//   3. Inverse FFT: for each (bin i, component j, multipole k):
//      - Multiply forward FFT coefficients (from p1) by the phase shift
//        exp(-i * eta_m[q] * ln(base_j * y[i][k][0])) and by gl[j][k][q]
//      - Conjugate the result
//      - Inverse FFT via FFTW (c2r) using per-thread buffers
//      - Extract the unpadded region and normalize:
//        Fy[i][j][k][q] = outbcw[N_pad + q] * sqrt(pi) / (4*N * y^nu)
//
//      Phase rotation optimization: instead of computing
//      cos/sin per q, uses a rotating phasor (complex multiply per step)
//      with periodic exact recomputation every 1024 steps to prevent drift.
//
//      SIMD optimization for Fy normalization: the y^(-nu) factor is
//      rewritten using y = (k+1)/x[Nx-1-q], precomputing x^nu once in
//      x_pow_nu[j][q]. The inner loop then uses AVX2 vector multiply
//      instead of per-element pow().
//
// Thread safety: each OpenMP thread uses its own outfwd[id] and outbcw[id]
// buffers with fftw_execute_dft_c2r (new-array interface), avoiding races
// on shared FFTW arrays.
//
// Cache invalidation:
// the static FFTW inverse plans (planb), the gl
// kernel array, the per-thread outfwd/outbcw buffers and base_j rebuild
// when NTHREADS, Nmax or SIZE2 change, when any N[j][2] changes, or when
// the block size ke - ks exceeds the cached one - not on every cosmology
// evaluation (the base_j values themselves are recomputed every call:
// x depends on the cosmology through chi_min/chi_max).
//
// Parameters:
//   x         - chi grid values, length Nx (log-spaced, as passed to p1)
//   Nx        - number of chi grid points
//   cfg       - FFTLog config per component (nu, derivative, N_pad)
//   LMAX      - highest multipole the y/Fy arrays hold (clips ke)
//   y         - output wavenumber grid y[SIZE1][LMAX][Nx]
//   Fy        - output projected functions Fy[SIZE1][SIZE2][LMAX][Nx]
//   toutfwd   - forward FFT coefficients from p1 [SIZE1*SIZE2][Nmax/2+1]
//   eta_m     - Fourier frequencies from p1 [SIZE2][Nmax/2+1]
//   N         - per-component sizes: N[j][0] = N_pad, N[j][1] = Nx,
//               N[j][2] = FFT size
//   Nmax      - max(N[j][2]) across all components
//   ks        - first multipole in this block (inclusive)
//   ke        - last multipole in this block (exclusive)
//   converged - per-row skip flags [SIZE1]: row i is skipped when
//               converged[i] = 1
//   active    - per-(row, component) activity mask [SIZE1][SIZE2], or
//               NULL for all active: an inactive (i, j) slot skips its
//               inverse FFTs and zero-fills Fy[i][j] for the block
//   SIZE1     - number of radial rows (bins)
//   SIZE2     - number of radial components per row (2 or 3)
//
// Returns:
//   nothing; y and Fy are filled for the block's multipoles
// ---------------------------------------------------------------------------
void cfftlog_ells_p2(
    double* const x,                        // chi grid values, length Nx (log-spaced, from p1)
    int const Nx,                           // number of chi grid points
    config* const cfg,                      // FFTLog config per component (nu, derivative, N_pad)
    int const LMAX,                         // maximum multipole for convergence clipping
    double* const* const* const y,          // output wavenumber grid y[SIZE1][LMAX][Nx]
    double* const* const* const* const Fy,  // output projected functions Fy[SIZE1][SIZE2][LMAX][Nx]
    fftw_complex* const* const toutfwd,     // forward FFT coefficients from p1 [SIZE1*SIZE2][Nmax/2+1]
    double* const* const eta_m,             // Fourier frequencies from p1 [SIZE2][Nmax/2+1]
    int  N[][3],                            // per-component sizes: N[j][0]=N_pad, N[j][1]=Nx, N[j][2]=FFT size
    int const Nmax,                         // max(N[j][2]) across all components
    int const ks,                           // first multipole in this block (inclusive)
    int const ke,                           // last multipole in this block (exclusive)
    const int* const converged,             // per-row skip flags [SIZE1]; 1 = skip row i
    const int* const* const active,         // activity mask [SIZE1][SIZE2]; NULL = all active
    int const SIZE1,                        // number of radial rows (bins)
    int const SIZE2                         // number of radial components (2 or 3)
  )
{
  static int cache[MAX_SIZE_ARRAYS];
  static int cached_N2[MAX_SIZE_ARRAYS]; // track N[j][2] for FFTW plan validity
  static fftw_complex** outfwd = NULL;
  static double** outbcw = NULL;
  static double complex*** gl = NULL;
  static fftw_plan* planb = NULL;
  static double* base_j = NULL;
  // Lanczos approximation to lnGamma, the standard g = 7, n = 9
  // coefficient set: with t = a + 6.5, i.e. t = (a-1) + g + 1/2,
  //
  //   lnGamma(a) = ln sqrt(2 pi) + (a - 1/2)*ln(t) - t
  //                + ln[ pfac[0] + sum_{w=1..8} pfac[w]/((a-1) + w) ]
  //
  // accurate to ~1e-15 for Re(a) >= 1/2; arguments left of that strip
  // go through the reflection formula instead (see the branch pair in
  // the cases below).
  static double pfac[] = {0.99999999999980993227684700473478,
                           676.520368121885098567009190444019,
                          -1259.13921672240287047156078755283,
                           771.3234287776530788486528258894,
                          -176.61502916214059906584551354,
                           12.507343278686904814458936853,
                          -0.13857109526572011689554707,
                           9.984369578019570859563e-6,
                           1.50563273514931155834e-7};

  if (SIZE1 < 1 || SIZE2 < 1) {
    log_fatal("SIZE1 and SIZE2 must be >= 1"); exit(1);
  }

  const int kmax = (ke < LMAX) ? ke : LMAX;
  const int BLOCK = ke - ks;
  #ifdef _OPENMP
  const int NTHREADS = omp_get_max_threads();
  #else
  const int NTHREADS = 1;
  #endif
  const double sqrtpi = sqrt(M_PI);
  const double ln2 = log(2.);
  const double x0   = x[0];
  const double dlnx = log(x[1]/x[0]);
  const double complex clogpi = clog(M_PI);
  const double ln2pio2 = 0.5*log(2*M_PI);

  int rebuild = (outfwd == NULL   || 
      NTHREADS != cache[0] ||
      Nmax != cache[1] || 
      BLOCK > cache[2] || 
      SIZE2 != cache[3]);
  for (int j=0; j<SIZE2 && !rebuild; j++) {
    if (cached_N2[j] != N[j][2]) rebuild = 1;
  }

  if (rebuild) 
  {
    if (gl != NULL) free((void*) gl);
    gl = (double complex***) malloc3d_complex(SIZE2, BLOCK, Nmax/2+1);
    
    if (outfwd != NULL) free((void*) outfwd);
    outfwd = (fftw_complex**) malloc2d_fftwc(NTHREADS, Nmax/2+1);
    
    if (outbcw != NULL) free((void*) outbcw);
    outbcw = (double**) malloc2d(NTHREADS, Nmax);

    if (planb != NULL) {
      for (int j=0; j<cache[3]; j++) fftw_destroy_plan(planb[j]);
      free(planb);
    }
    planb = (fftw_plan*) malloc(sizeof(fftw_plan)*SIZE2);
    for(int j=0; j<SIZE2; j++) {
      planb[j] = fftw_plan_dft_c2r_1d(N[j][2],
                                      outfwd[0], 
                                      outbcw[0], 
                                      FFTW_ESTIMATE);
    }

    if (base_j != NULL) free((void*) base_j);
    base_j = (double*) malloc(sizeof(double) * SIZE2);

    cache[0] = NTHREADS;
    cache[1] = Nmax;
    cache[2] = BLOCK; 
    cache[3] = SIZE2;
    for (int j=0; j<SIZE2; j++) {
      cached_N2[j] = N[j][2];
    }
  }

  // base_j = the log-grid origin shifted down by the two N_pad guard
  // bands: x0 * exp(-2 * N_pad * dlnx). It enters only through the
  // phase exp(-i * eta_m * ln(base_j * y0)) applied to the forward
  // coefficients below, which rotates the circular convolution so the
  // physical (unpadded) window of the output lands at indices
  // N_pad..N_pad+Nx-1, where Fy is read. Recomputed every call: x
  // depends on the cosmology through chi_min/chi_max.
  for(int j=0; j<SIZE2; j++) {
    base_j[j] = x0 / exp(2 * N[j][0] * dlnx); // x depends on cosmo (chi_min/max)
  }

  // Output wavenumber grid, log-spaced like x but reversed relative to
  // it: y[i][k][q] = (k+1)/x[Nx-1-q], so q runs from
  // (k+1)/x_max up to (k+1)/x_min. The FFTLog convolution naturally
  // produces the transform on this reciprocal grid; (k+1) rescales it
  // per multipole.
  //
  // The grid depends only on (k, q), never on the row i: every row
  // holds the same numbers. A caller may therefore alias every y[i] to
  // one shared row table instead of storing SIZE1 identical copies
  // (C_cl_tomo_lowrank_core does: at its 456 rows and a boosted chi
  // grid, distinct copies would be tens of GB and every copy a
  // duplicate write; that caller enters through the engine's lowrank
  // twin, cfftlog_ells_p2_lowrank, which keeps this guard identical).
  // The aliasing is detected by pointer identity of the first two
  // rows, and the shared table is then filled once, through row 0, so
  // no two threads ever write the same entry. Only two layouts are
  // supported - every row aliased to row 0's table, or every row
  // distinct - so the y[1] == y[0] test decides completely; a
  // partially aliased y would be a caller bug this guard cannot see.
  // A caller with distinct rows has y[1] != y[0] and takes
  // n_y_rows = SIZE1: every row is filled independently.
  const int n_y_rows = (SIZE1 > 1 && y[1] == y[0]) ? 1 : SIZE1;
  #pragma omp parallel for collapse(2) schedule(static)
  for(int i=0; i<n_y_rows; i++) {
    for(int q=0; q<Nx; q++) { // q < Nx
      for (int k=ks; k<kmax; k++) {
        y[i][k][q] = (k + 1.) / x[Nx -1 -q];
      }
    }
  } 

  // ---------------------------------------------------------------------------
  // Gamma function recurrence Gamma(a+1) = a*Gamma(a)
  //   For case 0:
  //     gl[k] = exp(z*ln2) * Gamma((k+z)/2) / Gamma((3+k-z)/2)
  //     When k -> k+2, both arguments shift by 1:
  //     Gamma((k+2+z)/2) = Gamma((k+z)/2 + 1) = (k+z)/2 * Gamma((k+z)/2)
  //     Gamma((5+k-z)/2) = Gamma((3+k-z)/2 + 1) = (3+k-z)/2 * Gamma((3+k-z)/2)
  //   So:
  //     gl[k+2] / gl[k] = ((k+z)/2) / ((3+k-z)/2) = (k+z) / (k+3-z)
  for(int j=0; j<SIZE2; j++) {
    const double nu = cfg[j].nu;
    switch(cfg[j].derivative) 
    { 
      case 0: 
      {
        const int ks2 = (ks + 2 < ke) ? ks + 2 : ke;

        #pragma omp parallel for collapse(2) schedule(static)
        for (int k=ks; k<ks2; k++) {
          for(int q=0; q<N[j][2]/2+1; q++) 
          {
            const double complex z = nu + I*eta_m[j][q];
            double complex part1; // lnGamma((k+z)/2)
            {
              const double complex a = 0.5*(k + z);
              // Re(a) < 1/2: reflection Gamma(a)*Gamma(1-a) =
              // pi/sin(pi a) in log form,
              //   lnGamma(a) = ln(pi) - ln(sin(pi a)) - lnGamma(1-a),
              // with lnGamma(1-a) from the direct Lanczos expression
              // below at argument 1-a (so (a-1) -> -a, t = -a + 7.5).
              if(creal(a) < 0.5) {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((-a) + w);
                const double complex t = (-a) + 7.5;
                part1 = clogpi - clog(csin(M_PI*a)) - 
                        (ln2pio2 + ((-a) + 0.5)*clog(t) - t + clog(tmp));
              }
              // Re(a) >= 1/2: direct Lanczos,
              //   lnGamma(a) = ln sqrt(2 pi) + (a-1/2)*ln(t) - t
              //                + ln(series), t = (a-1) + 7.5
              // (the coefficient set is documented at pfac above; the
              // same two branches repeat for every part1/part2 pair in
              // the cases below).
              else {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((a-1) + w);
                const double complex t = (a-1) + 7.5;
                part1 = ln2pio2 + ((a-1) + 0.5)*clog(t) - t + clog(tmp);
              }
            }
            double complex part2; // lnGamma((3+k-z)/2), same branches
            {
              const double complex a = 0.5*(3 + k - z);
              if(creal(a) < 0.5) {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((-a) + w);
                const double complex t = (-a) + 7.5;
                part2 = clogpi - clog(csin(M_PI*a)) - 
                        (ln2pio2 + ((-a) + 0.5)*clog(t) - t + clog(tmp));
              }
              else {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((a-1) + w);
                const double complex t = (a-1) + 7.5;
                part2 = ln2pio2 + ((a-1) + 0.5)*clog(t) - t + clog(tmp);
              }
            }
            gl[j][k-ks][q] = cexp(z*ln2 + part1 - part2); 
          }
        }
        #pragma omp parallel for schedule(static)
        for (int q = 0; q < N[j][2]/2+1; q++) {
          const double complex z = nu + I * eta_m[j][q];
          for (int k=ks+2; k < ke; k++) {
            gl[j][k-ks][q] = gl[j][k-ks-2][q] * (k-2+z) / (k + 1 - z);
          }
        }
        break;
      }
      case 1: 
      {
        const int ks2 = (ks + 2 < ke) ? ks + 2 : ke;
        #pragma omp parallel for collapse(2) schedule(static)
        for (int k = ks; k < ks2; k++) {
          for(int q=0; q<N[j][2]/2+1; q++) {
            const double complex z = nu + I*eta_m[j][q];
            double complex part1;
            {
              const double complex a = 0.5*(k + z - 1.);
              if(creal(a) < 0.5) {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((-a) + w);
                const double complex t = (-a) + 7.5;
                part1 = clogpi - clog(csin(M_PI*a)) - 
                        (ln2pio2 + ((-a) + 0.5)*clog(t) - t + clog(tmp));
              }
              else {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((a-1) + w);
                const double complex t = (a-1) + 7.5;
                part1 = ln2pio2 + ((a-1) + 0.5)*clog(t) - t + clog(tmp);
              }
            }
            double complex part2;
            {
              const double complex a = 0.5*(4 + k - z);
              if(creal(a) < 0.5) {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((-a) + w);
                const double complex t = (-a) + 7.5;
                part2 = clogpi - clog(csin(M_PI*a)) - 
                        (ln2pio2 + ((-a) + 0.5)*clog(t) - t + clog(tmp));
              }
              else {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((a-1) + w);
                const double complex t = (a-1) + 7.5;
                part2 = ln2pio2 + ((a-1) + 0.5)*clog(t) - t + clog(tmp);
              }
            }
            gl[j][k-ks][q] = -(z-1)*cexp((z-1)*ln2 + part1 - part2);
          }
        }
        // the case-0 kernel with z -> z-1, so the same
        // Gamma(a+1) = a*Gamma(a) step gives
        // gl[k]/gl[k-2] = (k-3+z)/(k+2-z)
        #pragma omp parallel for schedule(static)
        for (int q = 0; q < N[j][2]/2+1; q++) {
          for (int k = ks + 2; k < ke; k++) {
            const double complex z = nu + I * eta_m[j][q];
            gl[j][k-ks][q] = gl[j][k-ks-2][q] * (k - 3 + z) / (k + 2 - z);
          }
        }
        break;
      }
      case 2: 
      {
        const int ks2 = (ks + 2 < ke) ? ks + 2 : ke;
        #pragma omp parallel for collapse(2) schedule(static)
        for (int k=ks; k<ks2; k++) {
          for(int q=0; q<N[j][2]/2+1; q++) {
            const double complex z = nu + I*eta_m[j][q];
            double complex part1;
            {
              const double complex a = 0.5*(k + z - 2);
              if(creal(a) < 0.5) {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((-a) + w);
                const double complex t = (-a) + 7.5;
                part1 = clogpi - clog(csin(M_PI*a)) - 
                        (ln2pio2 + ((-a) + 0.5)*clog(t) - t + clog(tmp));
              }
              else {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((a-1) + w);
                const double complex t = (a-1) + 7.5;
                part1 = ln2pio2 + ((a-1) + 0.5)*clog(t) - t + clog(tmp);
              }
            }
            double complex part2;
            {
              const double complex a = 0.5*(5 + k - z);
              if(creal(a) < 0.5) {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((-a) + w);
                const double complex t = (-a) + 7.5;
                part2 = clogpi - clog(csin(M_PI*a)) - 
                        (ln2pio2 + ((-a) + 0.5)*clog(t) - t + clog(tmp));
              }
              else {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((a-1) + w);
                const double complex t = (a-1) + 7.5;
                part2 = ln2pio2 + ((a-1) + 0.5)*clog(t) - t + clog(tmp);
              }
            }
            gl[j][k-ks][q] = (z-1)*(z-2)*cexp((z-2)*ln2+part1-part2);
          }
        }
        // the case-0 kernel with z -> z-2, so the same
        // Gamma(a+1) = a*Gamma(a) step gives
        // gl[k]/gl[k-2] = (k-4+z)/(k+3-z)
        #pragma omp parallel for schedule(static)
        for (int q = 0; q < N[j][2]/2+1; q++) {
          for (int k = ks + 2; k < ke; k++) {  
            const double complex z = nu + I * eta_m[j][q];
            gl[j][k-ks][q] = gl[j][k-ks-2][q] * (k - 4 + z) / (k + 3 - z);
          }
        }
        break;
      }
      default:
      {
        log_fatal("unsupported derivative = %d", cfg[j].derivative);
        exit(1);
      }
    }
  } 
  // Per-component table of x^nu on the reversed grid, precomputed so
  // the SIMD normalization below multiplies instead of calling pow()
  // per element (y^-nu = x^nu / (k+1)^nu on this grid).
  double** x_pow_nu = (double**) malloc2d(SIZE2, Nx);
  #pragma omp parallel for collapse(2) schedule(static)
  for (int j=0; j<SIZE2; j++) {
    for (int q=0; q<Nx; q++) {
      const double xr = x[Nx - 1 - q];
      x_pow_nu[j][q] = (cfg[j].nu == 1.0) ? xr : pow(xr, cfg[j].nu);
    }
  }

  for(int i=0; i<SIZE1; i++) {
    if (converged[i]) continue;
    #pragma omp parallel for collapse(2) schedule(static)
    for(int j=0; j<SIZE2; j++) {
      for (int k=ks; k<kmax; k++) { 
        if (active != NULL && !active[i][j]) { // zero kernel: no inverse FFT
          for (int q=0; q<Nx; q++) {
            Fy[i][j][k][q] = 0.0;
          }
          continue;
        }
#ifdef _OPENMP
        const int id = omp_get_thread_num(); 
#else
        const int id = 0;
#endif 
        const double lnbase = log(base_j[j] * y[i][k][0]);    
        // Exploit the fact that the phase eta_m[j][q] is linear in q
        const double delta_phase = -eta_m[j][1] * lnbase;
        double step_re, step_im;
        cosmo_sincos(delta_phase, &step_im, &step_re);
        double phasor_re = 1.0; // Phasor starts at exp(i * 0) = 1 + 0i.
        double phasor_im = 0.0; // Phasor starts at exp(i * 0) = 1 + 0i.
        for(int q=0; q<(N[j][2]/2+1); q++) {
          fftw_complex val = toutfwd[i*SIZE2+j][q];
          if (q > 0 && (q % 1024) == 0) {
            // recompute the phasor exactly every 1024 steps, bounding the
            // rounding drift of the repeated complex multiply; at the
            // default grid sizes N/2 + 1 < 1024, so only boosted grids
            // reach this branch
            const double exact_phase = -eta_m[j][q] * lnbase;
            cosmo_sincos(exact_phase, &phasor_im, &phasor_re);
          }
          val *= phasor_re + I * phasor_im;
          // Rotate phasor by one step: phasor *= step.
          const double new_re = phasor_re*step_re - phasor_im*step_im;
          const double new_im = phasor_re*step_im + phasor_im*step_re;
          phasor_re = new_re;
          phasor_im = new_im;
          val *= gl[j][k-ks][q];
          outfwd[id][q] = conj(val);
        }

        // FFTW's new-array execute interface: The plan was created with
        // outfwd[0]/outbcw[0], but each OpenMP thread executes it on its 
        // own buffers outfwd[id]/outbcw[id]. Do not replace this with
        // fftw_execute(planb[j]), which would use the plan's original arrays.
        fftw_execute_dft_c2r(planb[j], outfwd[id], outbcw[id]);

        // Normalization sqrt(pi)/4: the Mellin transform of the
        // spherical Bessel kernel is
        //
        //   integral_0^inf t^(z-1) j_l(t) dt
        //     = (sqrt(pi)/4) * 2^z * Gamma((l+z)/2) / Gamma((l+3-z)/2)
        //
        // (check l = 0, z = 1: integral j_0 = pi/2 = (sqrt(pi)/4)*2*
        // Gamma(1/2)). The 2^z * Gamma/Gamma part is carried by gl
        // above; the constant sqrt(pi)/4 is applied here. The
        // 1/N[j][2] normalizes FFTW's unnormalized c2r, and y^-nu
        // undoes the x^nu bias applied in p1. The output is read at
        // offset N[j][0], past the front guard band (see base_j).
        // Using the fact that y[i][k][q] = (k + 1.) / x[Nx -1 -q];
        const double prefactor = 
                    sqrtpi / (4.0 * N[j][2] * pow((double)(k + 1), cfg[j].nu));
        
        double* RESTRICT Fy_ijk = Fy[i][j][k];
        const double* RESTRICT ob = outbcw[id] + N[j][0];
        const double* RESTRICT xnu = x_pow_nu[j];
        
        // scalar:
        //   for (int q = 0; q < Nx; q++) {
        //     Fy_ijk[q] = ob[q] * prefactor * xnu[q];
        //   }
        // ob[q] is the unnormalized inverse transform at chi node q (past
        // the front guard band) and xnu[q] = x[Nx-1-q]^nu, so
        // prefactor*xnu[q] = sqrt(pi)/(4 N[j][2]) y^-nu. The vector loop
        // takes nodes q..q+3 per pass (lane m holds node q + m) and
        // multiplies in the scalar order, (ob*prefactor)*xnu, so every
        // lane equals the scalar result bitwise; the scalar tail finishes
        // the last Nx % 4 nodes.
        //
        // prefactor in all four lanes (set1 copies one scalar into every
        // lane)
        v4d vpre = simde_mm256_set1_pd(prefactor); // [pf | pf | pf | pf]
        
        int q = 0;
        for (; q <= Nx - 4; q += 4) {
          // ob[q..q+3]: the transform at chi nodes q..q+3 (loadu reads
          // four consecutive doubles; no vector-aligned address needed)
          v4d vob  = simde_mm256_loadu_pd(ob + q);  // ob[q..q+3]
          // xnu[q..q+3]: x^nu at the same four chi nodes
          v4d vxnu = simde_mm256_loadu_pd(xnu + q); // xnu[q..q+3]
          // first multiply, lane m = ob[q+m]*prefactor:
          //   vtmp = [ ob[q]*pf | ob[q+1]*pf | ob[q+2]*pf | ob[q+3]*pf ]
          v4d vtmp = simde_mm256_mul_pd(vob, vpre);
          // second multiply, lane m = (ob[q+m]*prefactor)*xnu[q+m]:
          //   vres = [ vtmp[0]*xnu[q] | ... | vtmp[3]*xnu[q+3] ]
          v4d vres = simde_mm256_mul_pd(vtmp, vxnu);
          // Store 4 results back to Fy_ijk[q..q+3]
          simde_mm256_storeu_pd(Fy_ijk + q, vres);
        }
        for (; q < Nx; q++) { // Scalar tail
          Fy_ijk[q] = ob[q] * prefactor * xnu[q];
        }    
      }
    }
  }
  free((void*) x_pow_nu);
  return;
}

// ---------------------------------------------------------------------------
// The nonlinear Kaiser rows (use_nonlinear_kaiser_GG): the loop part of
// the RSD terms of one bin pair (a, b) at one FFTLog wavenumber.
//
// Orders and symbols, so the row map below stands on its own. The
// density and velocity fields expand in powers of the initial
// fluctuation, delta = sum_n D^n delta_n, with D the linear growth
// factor and delta_n built from n powers of the linear field.
// Theta = -div v/(a H) is the velocity divergence, f = dln D/dln a the
// growth rate, and theta = Theta/f. A 22 spectrum correlates two
// second-order fields; a 13 spectrum correlates a first-order with a
// third-order field, and its two orderings (which leg carries the
// third-order piece) are the separate templates A_d and A_t of
// get_FPT_kaiser (pt_cfastpt.c), kept apart because their unequal-time
// growth factors differ.
//
// va and vb hold a bin's transformed kernels {g1, R1, g2, R2, g3, R3}:
// g_m the density kernel and R_m the RSD kernel carrying D^m (m = 1, the
// linear rows; m = 2, 3, the loop rows of nl_kaiser_rows). t holds the
// four a = 1 templates of FPTkaiser.tab, {P22_dt, P22_tt, A_d, A_t},
// which are theta = Theta/f spectra: each R row already carries one
// factor of -f in its kernel, so f enters exactly once per velocity leg
// and the loop terms add with the signs of the linear Kaiser product.
// Every term of get_FPT_kaiser's unequal-time spectra appears once with
// each bin in each role:
//
//   density x velocity: P22_dt g2 R2' + A_t g1 R3' + A_d g3 R1'
//   velocity x velocity: P22_tt R2 R2' + A_t (R1 R3' + R3 R1')
//
// (primes on bin b), plus the velocity x density mirror, so both growth
// orderings of the propagator (P13) terms, D1 D2^3 and D1^3 D2, are
// present. For an auto spectrum va = vb. The caller multiplies by k^3.
// ---------------------------------------------------------------------------
static inline double nl_kaiser_loop(
    const double* const va,  // bin a: {g1, R1, g2, R2, g3, R3}
    const double* const vb,  // bin b: {g1, R1, g2, R2, g3, R3}
    const double* const t    // {P22_dt, P22_tt, A_d, A_t} at k
  )
{
  const double dt = t[0]*(va[2]*vb[3] + va[3]*vb[2]) +
                    t[3]*(va[0]*vb[5] + va[5]*vb[0]) +
                    t[2]*(va[4]*vb[1] + va[1]*vb[4]);
  const double tt = t[1]*va[3]*vb[3] +
                    t[3]*(va[1]*vb[5] + va[5]*vb[1]);
  return dt + tt;
}

// The four FPTkaiser templates at the FFTLog wavenumbers of one block
// of multipoles. Axes of the output, with ell the multipole (the loop
// index k below) and q the node of the reciprocal (wavenumber) grid:
//
//   tmpl[m][ell - ks][q],  m one of {P22_dt, P22_tt, A_d, A_t},
//
// evaluated at the physical wavenumber yk[ell][q] in 1/Mpc, which
// times real_coverH0 = c/H0 in Mpc becomes the dimensionless internal
// wavenumber of the table's ln k axis. The templates keep the table's
// power-spectrum units, (c/H0)^3 at a = 1, and are zero outside its k
// range. The wavenumber grid does not depend on the bin, so one block
// serves all. get_FPT_kaiser must have run (serially) for this
// cosmology.
static void nl_kaiser_templates_block(
    double* const* const yk,    // wavenumbers [k][q] in 1/Mpc
    const int ks,               // first multipole of the block
    const int ke,               // one past the last
    const int nchi,             // chi (and wavenumber) nodes
    const double real_coverH0,  // c/H0 in Mpc
    double*** const tmpl        // out [4][>= ke - ks][nchi]
  )
{
  const double lnkmin = log(FPTkaiser.krange[RANGE_MIN]);
  const double lnkmax = log(FPTkaiser.krange[RANGE_MAX]);
  const double dlnk   = (lnkmax - lnkmin)/FPTkaiser.N;
  #pragma omp parallel for collapse(2) schedule(static)
  for (int k=ks; k<ke; k++) {
    for (int q=0; q<nchi; q++) {
      const double lnk = log(yk[k][q]*real_coverH0);
      const int in = (lnk >= lnkmin && lnk <= lnkmax);
      for (int m=0; m<4; m++) {
        tmpl[m][k - ks][q] = in ? interpol1d(FPTkaiser.tab[m], FPTkaiser.N,
                                             lnkmin, lnkmax, dlnk, lnk) : 0.0;
      }
    }
  }
}

// The loop rows' kernels at one chi node j: rows r2 and r3 take bin i's
// density and RSD kernels times D and D^2 (so D^2 and D^3 in all), the
// magnification slot zero. The slots are the three FFTLog configs:
// 0 = density (plain j_l transform), 1 = RSD (transformed with the
// second Bessel derivative j_l''(k chi), differentiated with respect
// to the whole argument; the RSD minus sign rides the kernel),
// 2 = magnification. D is the linear growth factor at the node.
// Shared by the three gg engines.
static inline void nl_kaiser_rows(
    double*** const fx,              // kernels [rows][3][nchi]
    const int i,                     // the bin (its linear row)
    const int r2,                    // its D^2 row
    const int r3,                    // its D^3 row
    const int j,                     // the chi node
    const double D                   // the growth factor there
  )
{
  fx[r2][0][j] = D*fx[i][0][j];
  fx[r2][1][j] = D*fx[i][1][j];
  fx[r2][2][j] = 0.0;
  fx[r3][0][j] = D*D*fx[i][0][j];
  fx[r3][1][j] = D*D*fx[i][1][j];
  fx[r3][2][j] = 0.0;
}

// ---------------------------------------------------------------------------
// Non-Limber galaxy clustering C_l via the FFTLog algorithm: C_cl_tomo,
// defined after its worker C_cl_tomo_core (whose header follows this one).
//
// At low multipoles (l < LMAX_NOLIMBER), the Limber approximation breaks
// down for galaxy clustering because the lens galaxy redshift distributions
// are narrow and the radial kernels oscillate on scales comparable to the
// kernel width. This function computes the exact (non-Limber) projection
// integral using FFTLog, which recasts the double-Bessel integral as a
// convolution evaluable via FFT.
//
// The result is combined with the Limber C_l. With N[X] the FFTLog
// (non-Limber) projection of a contribution X and L[X] its Limber
// projection, the default (use_nonlinear_kaiser_GG = 0) combination is
//
//   Cl[i][l] = N[lin] + L[halofit] - L[lin].
//
// The last two terms correct for the difference between the linear
// power spectrum used in FFTLog and the nonlinear power spectrum used
// in the Limber integral; the subtracted L[lin] cancels N[lin] at high
// l, leaving the nonlinear Limber value. With the nonlinear Kaiser
// flag on, the FFTLog term also carries the one-loop velocity rows and
// the subtracted linear term their Limber limit, so the combination
// becomes N[lin + loop] + L[halofit] - L[lin + loop]
// (nl_kaiser_limber derives it) while the inherited L[halofit]
// baseline stays - the specified velocity-spectrum extension, not a
// full nonlinear redshift-space model. Both Limber terms come from one
// batched call (C_gg_tomo_limber_nl_lin_nointerp_ells at
// l = 0..LMAX_NOLIMBER-1).
//
// The FFTLog term needs separable growth, P(k; z1, z2) = D(z1)*D(z2)*
// P_lin(k, a_piv)/D(a_piv)^2 anchored per lens bin at
// a_piv = 1/(1 + zmean(bin)), so the subtracted Limber term uses the
// identical separable form; with P_lin(k, a) in the subtracted term the
// pair never cancels at high l. The scale-dependent part of the growth
// is carried by the Limber P_delta term.
//
// Size of the non-separability: CAMB's P_lin(k, a) has scale-dependent
// growth (massive neutrinos), and D^2 ratios differ from
// P_lin(k, a)/P_lin(k, a_piv) by 0.7% to 1.6% at z = 0.3 to 1 for the
// wavenumbers of l ~ 100.
//
// Algorithm overview:
//   1. Build the log-spaced chi grid (chi_min..chi_max, in Mpc)
//   2. Evaluate the three radial weight functions per lens bin:
//        fx[i][0] = chi * n(z) * D(a) * (H/H0) * b1   (galaxy density)
//        fx[i][1] = -chi * n(z) * D(a) * (H/H0) * f    (RSD velocity)
//        fx[i][2] = (W_mag / fK / real_coverH0^2) * D   (magnification)
//      The magnification component is skipped when bmag = 0 for all bins.
//      The RSD component is zero unless include_RSD_GG = 1 and the HOD is
//      off, the gate of the Limber terms it is paired with.
//      A nonzero selection coefficient turns b1 into b1 - A_sel/3 and f
//      into f + A_sel (has_selection_galaxies).
//      All three are nonzero on the Limber integration range of the lens
//      bin, z in [1/amax_lens - 1, 1/amin_lens - 1], the range of the two
//      Limber terms of step 6. With bmag != 0 that range reaches down to
//      the lowest source redshift, because W_mag has support in front of
//      the lens galaxies. On the n(z) support alone the FFTLog term would
//      miss the foreground magnification x magnification power that the
//      linear Limber term keeps, and the pair would not cancel at high l
//      (C_gs_tomo uses the same range for its lens rows).
//   3. Phase 1 (cfftlog_ells_p1): forward FFT of the radial functions
//      (ell-independent, done once)
//   4. Phase 2 (cfftlog_ells_p2): ell-dependent inverse transform,
//      called in blocks of BLOCK=16 multipoles with early termination
//   5. For each block, assemble the integrand:
//        F = Fy_density + Fy_RSD + bmag * l*(l+1) * Fy_mag / y^2
//      and integrate:
//        Cl_fftlog = (2/pi) * dlnk * sum_q[ F^2 * (k*c/H0)^3
//                                           * P_lin(k, a_piv) / D(a_piv)^2 ]
//      with a_piv the bin's pivot scale factor (1/(1 + zmean), or 1
//      when the separable anchor is off): the kernels carry D(a), so
//      the separable linear spectrum is anchored at a_piv and divided
//      by D(a_piv)^2.
//      With a nonzero redshift-space counterterm alpha_2, F^2 gains
//      alpha_2 k^2 (Fy_density + Fy_RSD) Fy_RSD (has_alpha2_galaxies).
//      With the nonlinear Kaiser flag on, the sum also gains the loop
//      velocity terms of nl_kaiser_loop, built from the extra D^2 and
//      D^3 rows of nl_kaiser_rows.
//   6. Combine: Cl = Cl_fftlog + Cl_limber(P_NL) - Cl_limber(P_lin),
//      the flag-dependent combination written above (with the flag on,
//      steps 5 and 6 carry the loop rows and their Limber limit).
//   7. Early exit: after each block, check |Cl_nolimber/Cl_limber - 1| < tol
//      at the block's last multipole. tol tests agreement with the
//      Limber continuation at that one multipole; it is not a
//      quadrature error estimate. Once a bin agrees, fill its
//      remaining multipoles below LMAX_NOLIMBER with the Limber values
//      (the batch below LMIN_tab, the table C_gg_tomo_limber above).
//      The Fourier entry C_gg_tomo_ells disables this exit (tol = 0).
//
// Only auto-correlations (ni = nj) are supported.
//
// Cache invalidation:
// the static work arrays of C_cl_tomo_core (x, fx, y, Fy, vres,
// CLnl, CLlin, lx) and the FFTLog configuration cfg rebuild when any of
// them is NULL or Ntable.random changes. Kernels and transforms are
// recomputed at every call (the caller caches the output instead).
//
// Parameters:
//   Cl  - output array Cl[nbins][LMAX_NOLIMBER]: non-Limber C_l per lens bin
//   tol - convergence tolerance for switching to Limber (w_gg_tomo passes
//         nonlimber_tolerance_gg(), 0.002 by default); tol <= 0 disables
//         the exit
//
// Returns:
//   nothing; the result is written into Cl
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// The FFTLog machinery of C_cl_tomo on runs of integer multipoles: run r
// covers l = runs[2r] .. runs[2r+1] - 1, the runs ascend, and none is longer
// than the block of 16. The early-exit test runs at the last multipole of
// each run, per lens bin, and the loop stops once every bin has converged.
//
// C_cl_tomo hands it blocks of 16 from 0 to LMAX_NOLIMBER - 1; the
// Fourier-space C_gg_tomo_ells only the integers next to its band centers,
// so the Limber terms, the inverse transforms and the y-sums run at those
// few multipoles instead of all of them.
//
// Parameters:
//   Cl    - output [clustering_nbin][>= LMAX_NOLIMBER]: the non-Limber C_l
//           at the run multipoles a bin reached before converging
//   LMAX  - output [clustering_nbin]: the end of the run in which the bin
//           converged (its freeze point), LMAX_NOLIMBER if it never did
//   tol   - early-exit tolerance on |C_l / C_l^limber(P_delta) - 1|;
//           tol <= 0 disables the exit (every run is computed)
//   runs  - the runs, [2*nruns] (see above)
//   nruns - number of runs
//
// Returns:
//   CLnl, the Limber C_l(P_delta) at the run multipoles, indexed
//   CLnl[i][l] (static: valid until the next call)
// ---------------------------------------------------------------------------
static double** C_cl_tomo_core(
    double* const* const Cl,  // output [nbins][>= LMAX_NOLIMBER]
    int* const LMAX,          // output [nbins], the freeze points
    const double tol,         // early-exit tolerance
    const int* const runs,    // runs of multipoles [2*nruns]
    const int nruns           // number of runs
  )
{
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static double* x = NULL;
  static double*** fx= NULL;
  static double*** y = NULL;
  static double**** Fy = NULL;
  static double*** vres = NULL;
  static double** CLnl = NULL;
  static double** CLlin = NULL;
  static double* lx = NULL;
  static config cfg[3];
  
  const int nbins = redshift.clustering_nbin; 
  const int nchi  = Ntable.NL_Nchi;
  // the nonlinear Kaiser rows (nl_kaiser_rows): bin i's D^2 row is
  // nbins + i, its D^3 row 2 nbins + i; they need the RSD row, so they
  // follow its gate (below)
  const int nlk = (1 == use_nonlinear_kaiser_GG &&
                   1 == include_RSD_GG &&
                   0 == include_HOD_GX) ? 1 : 0;
  const int SIZE1 = (1 == nlk) ? 3*nbins : nbins; // radial rows
  
  // the pools below have one row per lens bin (nbins) or per radial row
  // (SIZE1): the sizes their allocations use, compared directly
  if (NULL == x ||  
      NULL == y || 
      NULL == Fy || 
      NULL == fx ||
      fdiff2(cache[0], Ntable.random) ||
      cache[1] != (uint64_t) nbins ||
      cache[2] != (uint64_t) SIZE1)
  {
    if (x != NULL) free((void*) x);
    x =  (double*) malloc1d(nchi);
    if (y != NULL) free((void*) y);
    y  = (double***) malloc3d(SIZE1, limits.LMAX_NOLIMBER, nchi);
    if (Fy != NULL) free((void*) Fy);
    Fy = (double****) malloc4d(SIZE1, 3, limits.LMAX_NOLIMBER, nchi);
    if (fx != NULL) free((void*) fx);
    fx = (double***) malloc3d(SIZE1,3,nchi); 
    if (vres != NULL) free((void*) vres);
    vres = (double***) malloc3d(nbins, limits.LMAX_NOLIMBER, nchi); 
    if (CLnl != NULL) free((void*) CLnl);
    CLnl = (double**) malloc2d(nbins, limits.LMAX_NOLIMBER);
    if (CLlin != NULL) free((void*) CLlin);
    CLlin = (double**) malloc2d(nbins, limits.LMAX_NOLIMBER);
    if (lx != NULL) free((void*) lx);
    lx = (double*) malloc1d(limits.LMAX_NOLIMBER);
    // FFTLog computes the Bessel convolution of these integrals with a
    // circular FFT, and a circular FFT is periodic: whatever leaks past
    // one end of the chi array re-enters at the other (wrap-around
    // aliasing). The zero-padding N_pad is the guard band that absorbs
    // that leakage. What protects the integral is the guard band's
    // log-length N_pad*dlnchi, not its point count: the chi range is
    // fixed, so dlnchi shrinks like 1/nchi when the accuracy boost
    // raises nchi = Ntable.NL_Nchi, and a constant N_pad would shrink
    // the guard band until the long low-ell kernel tails wrap into the
    // non-Limber C_gg (measured on a 6x2pt data vector: chi2 shifts of
    // +27 at accuracy boost 5). Scaling N_pad with nchi keeps the guard
    // band at the log-length these constants give at the unboosted
    // grid, nchi = 512, where the formulas return exactly 200 and 500.
    cfg[0].nu = 1.;
    cfg[0].c_window_width = 0.25;
    cfg[0].derivative = 0;
    cfg[0].N_pad = (long) ceil(200.0*nchi/512.0);
    // RSD
    cfg[1].nu = 1.01;
    cfg[1].c_window_width = 0.25;
    cfg[1].derivative = 2;
    cfg[1].N_pad = (long) ceil(500.0*nchi/512.0);
    // MAG
    cfg[2].nu = 1.;
    cfg[2].c_window_width = 0.25;
    cfg[2].derivative = 0;
    cfg[2].N_pad = (long) ceil(500.0*nchi/512.0);
    cache[0] = Ntable.random;
    cache[1] = (uint64_t) nbins;
    cache[2] = (uint64_t) SIZE1;
  }
  // chi() returns comoving distance in c/H0 units and real_coverH0 =
  // coverH0/h0 = 2997.92458/h0 is c/H0 in Mpc, so chi_min/chi_max are
  // in Mpc (matching the [Mpc^-2] kernels below). The configured
  // z = 0.002..NL_zmax window defines the log-spaced FFTLog chi grid; it
  // covers the radial kernels' support from z ~ 0 up to the highest
  // lens redshifts.
  const double real_coverH0 = cosmology.coverH0/cosmology.h0;
  const double chi_min = chi(1./(1.0 + 0.002))*real_coverH0; // Mpc
  const double chi_max =
    chi(1./(1.0 + Ntable.NL_zmax))*real_coverH0; // Mpc
  const double dlnchi  = log(chi_max/chi_min) / ((double) nchi - 1.0);
  const double dlnk    = dlnchi;
  { // INIT: make sure static init variables inside the funcs are defined
    const double chi = chi_min/real_coverH0;
    const double a   = a_chi(chi);
    const double z   = 1. / a - 1.;
    const double fK = chi;
    (void) growfac_all(a);
    (void) hoverh0(a);
    for (int i=0; i<nbins; i++) {
      (void) nz_lens_photoz(z,i);
      (void) W_mag(a,fK,i);
      (void) gb1(z,i);
    }
    (void) gbmag(0.,0); (void) p_lin(0.1, 1.0);
    if (1 == nlk) {
      get_FPT_kaiser();
    }
  }

  // the runs, validated before they index lx and the pools
  const int BLOCK = 16;
  for (int r=0; r<nruns; r++) {
    if (runs[2*r] < 0 || runs[2*r+1] > limits.LMAX_NOLIMBER ||
        runs[2*r+1] <= runs[2*r] || runs[2*r+1] - runs[2*r] > BLOCK ||
        (r > 0 && runs[2*r] < runs[2*r-1])) {
      log_fatal("bad multipole run %d: [%d, %d)", r, runs[2*r], runs[2*r+1]);
      exit(1);
    }
  }

  // Limber terms at the multipoles of the runs, batched in one pass: full
  // model (P_delta) and the linear counterpart of the FFTLog term. They
  // share the nodes, the radial weights and the RSD kernel (the a_chi and
  // W_RSD lookups that dominate the cost), which one call computes once
  // for both. Indexed CLnl[i][l], CLlin[i][l] (entries of other l are not
  // written).
  int nlx = 0;
  for (int r=0; r<nruns; r++) {
    for (int l=runs[2*r]; l<runs[2*r+1]; l++) {
      lx[nlx++] = (double) l;
    }
  }
  {
    double** tnl  = (double**) malloc2d(nbins, nlx);
    double** tlin = (double**) malloc2d(nbins, nlx);
    gg_kwin.per_bin = 1; // the bin's step, as the FFTLog sum (gg_kwin)
    C_gg_tomo_limber_nl_lin_nointerp_ells(lx, nlx, nbins, tnl, tlin);
    gg_kwin.per_bin = 0;
    for (int i=0; i<nbins; i++) {
      for (int m=0; m<nlx; m++) {
        const int l = (int) lx[m];
        CLnl[i][l]  = tnl[i][m];
        CLlin[i][l] = tlin[i][m];
      }
    }
    free((void*) tnl);
    free((void*) tlin);
  }

  double zlo[nbins]; // Limber lens range (see the header comment)
  double zhi[nbins];
  for (int i=0; i<nbins; i++) {
    zlo[i] = 1./amax_lens(i) - 1.;
    zhi[i] = 1./amin_lens(i) - 1.;
  }
  // The RSD slot follows the gate of the two Limber terms it is paired
  // with (C_gg_tomo_limber_linpsopt_nointerp_ells: include_RSD_GG and no
  // HOD); an RSD row the Limber terms lack would not cancel at high l
  const int rsd = (1 == include_RSD_GG && 0 == include_HOD_GX) ? 1 : 0;
  // the redshift-space counterterm and each bin's alpha_2
  // (has_alpha2_galaxies)
  const int alpha2 = has_alpha2_galaxies();
  double alpha2_bin[nbins];
  for (int i=0; i<nbins; i++) {
    alpha2_bin[i] = (1 == alpha2) ? galpha2(i) : 0.0;
  }
  // the selection term and each bin's A_sel (has_selection_galaxies)
  const int sel = has_selection_galaxies();
  double sel_bin[nbins];
  for (int i=0; i<nbins; i++) {
    sel_bin[i] = (1 == sel) ? gsel(i) : 0.0;
  }

  #pragma omp parallel for schedule(static)
  for (int j=0; j<nchi; j++) {
    x[j] = chi_min * exp(dlnchi * j);
    const double chi = x[j]/real_coverH0;
    const double a   = a_chi(chi);
    const double z   = 1. / a - 1.;
    const double hoverh0_a = hoverh0(a);
    const double fK = chi;
    struct growths growfac_a = growfac_all(a);
    const double D = growfac_a.D;
    const double f = growfac_a.f;
    for (int i=0; i<nbins; i++) {  
      if (z < zlo[i] || z > zhi[i]) {
        fx[i][0][j] = 0.;
        fx[i][1][j] = 0.;
        fx[i][2][j] = 0.;
      }
      else {
        const double pf = nz_lens_photoz(z,i);
        const double WM = W_mag(a, fK, i);
        if (1 == sel) {
          // the selection term (has_selection_galaxies): b1 - A_sel/3 in
          // the density row, f + A_sel in the RSD row
          fx[i][0][j] =  chi*pf*D*hoverh0_a*(gb1(z,i) - sel_bin[i]/3.0);
          fx[i][1][j] = -chi*pf*D*hoverh0_a*(f + sel_bin[i]);
        }
        else {
          fx[i][0][j] =  chi*pf*D*hoverh0_a*gb1(z,i);
          fx[i][1][j] = (1 == rsd) ? -chi*pf*D*hoverh0_a*f : 0.0;
        }
        fx[i][2][j] = (WM/fK/(real_coverH0*real_coverH0))*D; // [Mpc^-2]
      }
      if (1 == nlk) {
        nl_kaiser_rows(fx, i, nbins + i, 2*nbins + i, j, D);
      }
    }
  }

  int is_bmag_zero = 1;
  for (int i=0; i<nbins; i++) {
    if (fabs(gbmag(0.,i)) > 1.e-12) {
      is_bmag_zero = 0;
    }    
  }

  const int SIZE2 = (is_bmag_zero == 0) ? 3 : 2;
  int Nmax = 0;
  int N[SIZE2][3];
  for(int j=0; j<SIZE2; j++) {
    N[j][0] = cfg[j].N_pad;
    N[j][1] = nchi;
    // -------------------------------------------------------------------------
    // Round up to the next FFT-friendly even size whose only prime factors
    // are 2, 3, 5, or 7.  The extra elements are zero-padded in cfftlog_ells_p1
    // and do not affect the convolution result; the selection story lives
    // with next_even_fft_size_radix7 in basics.c. The selected length
    // must fit the int slot N[j][2], so reject a size beyond INT_MAX
    // instead of truncating it in the cast. The 2L keeps the request
    // arithmetic in long: N[j][0] and N[j][1] are int, and an int
    // product would overflow - undefined behavior - before the
    // widening assignment and before the INT_MAX guard could run.
    // -------------------------------------------------------------------------
    long raw = 2L*N[j][0] + N[j][1];
    long nfft = next_even_fft_size_radix7(raw);
    if (nfft > INT_MAX) {
      log_fatal("C_cl_tomo_core: even FFT length %ld exceeds INT_MAX", nfft);
      exit(1);
    }
    N[j][2] = (int) nfft;
    if (N[j][2] > Nmax)
      Nmax = N[j][2];
  }

  fftw_complex** toutfwd = (fftw_complex**) malloc2d_fftwc(SIZE1*SIZE2, Nmax/2+1);
  
  double** eta_m = (double**) malloc2d(SIZE2, Nmax/2+1);

  // FKEM pivot: the separable linear spectrum is anchored per lens bin at
  // a_piv = 1/(1 + zmean(bin)), where the separable form is exact; the
  // residual of the separable-growth approximation then grows only across
  // the bin width instead of from z = 0 (it matters when growth is scale
  // dependent: massive neutrinos). growfac(1) = 1, so the
  // COSMO2D_FKEM_PIVOT_Z0 fallback reproduces the z = 0 anchor exactly.
  double apiv[nbins];
  double invgf2piv[nbins];
  for (int i=0; i<nbins; i++) {
#ifdef COSMO2D_FKEM_PIVOT_Z0
    apiv[i] = 1.0;
#else
    apiv[i] = 1.0/(1.0 + zmean(i));
#endif
    const double gfp = growfac(apiv[i]);
    invgf2piv[i] = 1.0/(gfp*gfp);
  }

  // the loop rows have no magnification slot; without them every slot
  // is active (SIZE2 already drops the mag slot when bmag = 0)
  int** active = NULL;
  double*** tmpl = NULL; // the loop templates of a block [4][BLOCK][nchi]
  if (1 == nlk) {
    active = (int**) malloc2d_int(SIZE1, SIZE2);
    for (int i=0; i<SIZE1; i++) {
      for (int jj=0; jj<SIZE2; jj++) {
        active[i][jj] = (i < nbins || jj < 2) ? 1 : 0;
      }
    }
    tmpl = (double***) malloc3d(4, BLOCK, nchi);
  }

  cfftlog_ells_p1((double* const) x, 
                  (double* const* const* const) fx, 
                  nchi, 
                  cfg, 
                  (fftw_complex* const* const) toutfwd,
                  (double* const* const) eta_m, 
                  N, 
                  Nmax, 
                  (const int* const* const) active,
                  SIZE1, 
                  SIZE2);

  int converged[nbins];
  for (int i=0; i<nbins; i++) {
    converged[i] = 0;
    LMAX[i] = limits.LMAX_NOLIMBER;
  } 
  int all_done = 0;
  int row_done[SIZE1]; // per radial row: the loop rows follow their bin

  for (int r=0; r<nruns && !all_done; r++)
  {
    const int ks = runs[2*r];
    const int ke = runs[2*r+1];

    for (int i=0; i<SIZE1; i++) {
      row_done[i] = converged[i % nbins];
    }
    cfftlog_ells_p2((double* const) x,
                     nchi, 
                     cfg, 
                     limits.LMAX_NOLIMBER, 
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
                     SIZE1, 
                     SIZE2);
    if (1 == nlk) {
      nl_kaiser_templates_block(y[0], ks, ke, nchi, real_coverH0, tmpl);
    }
    // With SIZE2 = 2 (every |gbmag| below the 1e-12 threshold) p2
    // never writes the magnification slot, so the static Fy[i][2]
    // still holds a previous SIZE2 = 3 call's values or
    // fresh-allocation garbage. The assembly below reads Fy[i][2]
    // unconditionally, and bmag can be tiny but nonzero, so the slot
    // is zeroed explicitly.
    if (0 != is_bmag_zero) {
      for (int i=0; i<nbins; i++) { 
        const int kk = (ke < LMAX[i]) ? ke : LMAX[i];
        for (int k=ks; k<kk; k++) {
          for (int q=0; q<nchi; q++) {
            Fy[i][2][k][q] = 0.0;
          }
        }
      }
    }
    
    for (int i=0; i<nbins; i++) {
      if (converged[i] || ks >= LMAX[i]) continue;
      const int kk = (ke < LMAX[i]) ? ke : LMAX[i];

      #pragma omp parallel for collapse(2) schedule(static)
      for (int k=ks; k<kk; k++) {
        for (int q=0; q<nchi; q++) {
          const double ell_prefactor = k * (k + 1.);
          const double ty    = y[i][k][q];
          const double k1cH0 = ty*real_coverH0;
          // bmag is per-bin only (BMAG_PER_BIN is the one supported
          // model, and gbmag ignores its z argument there), so the
          // z = 0 evaluation is exact at every chi node
          const double bmag = gbmag(0.,i);
          const double F = Fy[i][0][k][q] + Fy[i][1][k][q] + 
                           bmag*ell_prefactor*Fy[i][2][k][q]/(ty*ty);
          const double plin = p_lin(k1cH0, apiv[i]);
          vres[i][k][q] = F*F*(k1cH0*k1cH0*k1cH0)*plin*invgf2piv[i];
          if (1 == alpha2) {
            // the counterterm (has_alpha2_galaxies): alpha_2 k^2 times
            // the linear transfer Delta1 (density + RSD rows) times the
            // RSD row R, on the same separable spectrum
            const double R = Fy[i][1][k][q];
            const double delta1 = Fy[i][0][k][q] + R;
            const double ct = alpha2_bin[i]*k1cH0*k1cH0*delta1*R;
            vres[i][k][q] += ct*(k1cH0*k1cH0*k1cH0)*plin*invgf2piv[i];
          }
          if (1 == nlk) {
            // the one-loop velocity spectra (nl_kaiser_loop)
            const double v[6] = {Fy[i][0][k][q], Fy[i][1][k][q],
                                 Fy[nbins + i][0][k][q],
                                 Fy[nbins + i][1][k][q],
                                 Fy[2*nbins + i][0][k][q],
                                 Fy[2*nbins + i][1][k][q]};
            const double t[4] = {tmpl[0][k - ks][q], tmpl[1][k - ks][q],
                                 tmpl[2][k - ks][q], tmpl[3][k - ks][q]};
            vres[i][k][q] += nl_kaiser_loop(v, v, t)*(k1cH0*k1cH0*k1cH0);
          }
          if (1 == gg_kwin.active) { // the bin's step (see gg_kwin)
            vres[i][k][q] *= gg_kwin_pass(k1cH0, gg_kwin.Kbin[i]);
          }
        }
      }
      #pragma omp parallel for
      for (int k=ks; k<kk; k++) {  
        const double tcl = simd_array_sum(vres[i][k], nchi);
        Cl[i][k] = tcl * dlnk * 2. / M_PI + CLnl[i][k] - CLlin[i][k];
      }
      const int L = kk - 1; // check convergence
      
      const double denom = CLnl[i][L];
      if (fabs(denom) > 1e-300) {
        const double dev = Cl[i][L] / denom - 1.0;
        if (isfinite(dev) && fabs(dev) < tol) {
          converged[i] = 1;
          LMAX[i] = kk;
        }
      }
    }

    all_done = 1;
    for (int i=0; i <nbins; i++) {
      if (!converged[i]) all_done = 0;
    }
  }

  free((void*) toutfwd);
  free((void*) eta_m);
  if (NULL != active) {
    free((void*) active);
  }
  if (NULL != tmpl) {
    free((void*) tmpl);
  }
  return CLnl;
}

// ---------------------------------------------------------------------------
void C_cl_tomo(
    double* const* const Cl,
    double tol
  )
{
  // the k window serves the Fourier scale cuts only; the real-space
  // projection never runs under it
  if (1 == gg_kwin.active) {
    log_fatal("%s: the k window is on (Fourier scale cuts only)", __func__);
    exit(1);
  }
  const int LNL   = limits.LMAX_NOLIMBER;
  const int nbins = redshift.clustering_nbin;
  const int BLOCK = 16; // C_cl_tomo_core's per-block arrays
  const int nruns = (LNL + BLOCK - 1)/BLOCK;
  int runs[2*nruns];
  for (int r=0; r<nruns; r++) {
    runs[2*r]   = r*BLOCK;
    runs[2*r+1] = ((r + 1)*BLOCK < LNL) ? (r + 1)*BLOCK : LNL;
  }
  int LMAX[nbins];
  double** CLnl = C_cl_tomo_core(Cl, LMAX, tol, runs, nruns);

  // Limber continuation of converged bins: the Limber-path values (the
  // batch up to LMIN_tab, the interpolation table above)
  for (int i=0; i<nbins; i++) {
    for (int k=LMAX[i]; k<LNL; k++) {
      Cl[i][k] = (k > limits.LMIN_tab) ? C_gg_tomo_limber(k, i, i) : CLnl[i][k];
    }
  }
}

// ---------------------------------------------------------------------------
// The thin-bin machinery lives in its own sections at the end of this
// file (search for LOW-RANK THIN-BIN and CROSS-BIN), so the long-standing
// ordering of cosmo2D.c stays familiar. C_gg_tomo_ells below dispatches
// into two of its twins - the low-rank engine, and FKEM with cross
// pairs - hence these forward declarations.
// ---------------------------------------------------------------------------
static void C_gg_tomo_lowrank_ells(const double* ells, const int nell,
                                   const int NSIZE, double** out);

static void C_gg_tomo_fkem_pairs_ells(const double* ells, const int nell,
                                      const int NSIZE, double** out);

// ---------------------------------------------------------------------------
// Galaxy clustering C_l^gg (auto spectra) at arbitrary multipoles, with
// the non-Limber correction below the active engine's cap. The
// Fourier-space data vectors call it (generic_interface.hpp,
// like.adopt_limber[LIMBER_GG] = 0): their multipoles like.ell are band
// centers, not integers. The gg counterpart of C_gs_tomo_ells.
//
// The function dispatches first - the low-rank twin, or the FKEM twin
// with cross pairs, both at the end of the file - and the twins document
// only their differences. The protocol all three share: at a band center
// l the result is the exact Limber value at l plus the non-Limber
// correction interpolated linearly between the two integers around l,
//
//   C(l)  = C^limber(l) + (1 - t)*dC(l0) + t*dC(l0 + 1)
//   dC(n) = C^nonlimber(n) - C^limber(n),   l0 = floor(l),  t = l - l0.
//
// Everything is computed at the multipoles it is needed, never
// tabulated: C^limber at the band centers
// (C_gg_tomo_limber_nointerp_ells), and C^nonlimber and C^limber at the
// integers l0, l0 + 1 only, through the non-Limber core (its Limber
// P_delta values there are exact too).
//
// No early exit: the core runs with tol = 0, so every bin gets its exact
// dC at every needed integer. The real-space early exit (freeze a bin
// once |dC/C^limber| < tol and take Limber from there) is a truncation
// error of that size, and at the band centers it is visible: with
// tol = 0.01 it moved the roman_kl 3x2pt chi2 by 1.9 and roman_fourier's
// by 0.10 (delta^T C^-1 delta). With ~2 integers per band center below
// the cap, computing them all costs little.
//
// Band centers with l < 1 or l >= cap - 1 keep the Limber value (the
// cap: limits.LMAX_NOLIMBER here, lowrank_DD_GG_lmax in the low-rank
// twin).
//
// Parameters:
//   ells  - multipole values, length nell (band centers; need not be
//           integers)
//   nell  - number of multipole values
//   NSIZE - number of gg power spectra (= clustering_nbin)
//   out   - output [NSIZE][nell], indexed out[nz][i]
//
// Returns:
//   nothing; the result is written into out
// ---------------------------------------------------------------------------
void C_gg_tomo_ells(
    const double* ells,  // array of multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of gg power spectra (= clustering_nbin)
    double** out         // output [NSIZE][nell]
  )
{
  // the low-rank DD path, with its own cap (the twin lives
  // in the LOW-RANK THIN-BIN section at the end of the file)
  if (1 == use_lowrank_DD_GG) {
    C_gg_tomo_lowrank_ells(ells, nell, NSIZE, out);
    return;
  }
  // installed cross pairs: the FKEM twin that also computes the pairs,
  // in the CROSS-BIN section (a project without pairs never leaves
  // this function)
  if (get_gg_cross_npairs() > 0) {
    C_gg_tomo_fkem_pairs_ells(ells, nell, NSIZE, out);
    return;
  }
  const int LNL   = limits.LMAX_NOLIMBER;
  const int BLOCK = 16; // C_cl_tomo_core's per-block arrays
  C_gg_tomo_limber_nointerp_ells(ells, nell, NSIZE, out);

  // the integers next to every corrected band center, as runs of
  // consecutive multipoles no longer than a block
  int need[LNL];
  for (int l=0; l<LNL; l++) {
    need[l] = 0;
  }
  for (int i=0; i<nell; i++) {
    if (ells[i] >= 1.0 && ells[i] < LNL - 1.0) {
      const int l0 = (int) floor(ells[i]);
      need[l0] = 1;
      need[l0 + 1] = 1;
    }
  }
  int runs[2*LNL];
  int nruns = 0;
  for (int l=0; l<LNL; l++) {
    if (!need[l]) continue;
    if (nruns > 0 && runs[2*nruns-1] == l &&
        runs[2*nruns-1] - runs[2*nruns-2] < BLOCK) {
      runs[2*nruns-1] = l + 1;  // extends the open run
    }
    else {
      runs[2*nruns]   = l;
      runs[2*nruns+1] = l + 1;
      nruns++;
    }
  }
  if (0 == nruns) {
    return;
  }

  double** Cnl = (double**) malloc2d(NSIZE, LNL);
  int LMAX[NSIZE];
  double** CLnl = C_cl_tomo_core(Cnl, LMAX, 0.0, runs, nruns);

  for (int nz=0; nz<NSIZE; nz++) {
    for (int i=0; i<nell; i++) {
      if (ells[i] >= 1.0 && ells[i] < LNL - 1.0) {
        const int l0 = (int) floor(ells[i]);
        const double t = ells[i] - l0;
        // (tol = 0: no bin freezes, LMAX[nz] = LMAX_NOLIMBER)
        const double d0 = (l0 < LMAX[nz]) ?
          Cnl[nz][l0] - CLnl[nz][l0] : 0.0;
        const double d1 = (l0 + 1 < LMAX[nz]) ?
          Cnl[nz][l0 + 1] - CLnl[nz][l0 + 1] : 0.0;
        out[nz][i] += (1.0 - t)*d0 + t*d1;
      }
    }
  }
  free((void*) Cnl);
}

// ---------------------------------------------------------------------------
// Non-Limber galaxy-galaxy lensing angular power spectrum C_l^gs at every
// integer multipole l < limits.LMAX_NOLIMBER, for every lens-source pair.
//
// The Limber approximation replaces the product of two spherical Bessel
// functions in the exact projection by a delta function at k*chi = l + 1/2.
// It fails at low l when the lens and source kernels overlap in redshift:
// the pairs with lens bin = source bin, and the pairs whose source bin lies
// in front of the lens bin (their signal is the intrinsic alignment of the
// sources times the lens density, two narrow kernels, as in C_gg). The
// exact projection uses the split of Fang, Krause, Eifler & MacCrann
// (arXiv:1911.11947, Sec. 4.2):
//
//   C_l = C_l^fftlog(P_lin) + C_l^limber(P_delta) - C_l^limber(P_lin)
//
// The first term is the exact projection of the linear power spectrum with
// separable growth, P(k; z1, z2) = D(z1)*D(z2)/D(z_piv)^2 *
// P_lin(k, z_piv) anchored per lens bin at z_piv = zmean(bin). The last two
// terms add in Limber what linear theory misses (nonlinear P_delta, one-loop
// galaxy bias, TATT terms beyond the linear amplitude C1). The third term
// uses the same separable spectrum as the first, so at high l the two
// converge to the same number and cancel, and C_l returns to the Limber
// C_l^limber(P_delta).
//
// EXACT (FFTLOG) TERM:
//
//   C_l^fftlog = (2/pi) * INT dlnk k^3 P_lin(k, a_piv)/D(a_piv)^2 *
//                F_lens(k) * F_src(k)
//
//   F_lens(k) = INT dlnchi fx_dens(chi) j_l(k chi)
//             + INT dlnchi fx_rsd(chi) j_l''(k chi)
//             + bmag * l(l+1)/k^2 * INT dlnchi fx_mag(chi) j_l(k chi)
//   F_src(k)  = sqrt((l-1) l (l+1) (l+2))/k^2
//               * INT dlnchi fx_src(chi) j_l(k chi)
//
//   with the radial kernels (chi in c/H0 units, W_* from radial_weights.c;
//   k in 1/Mpc on the FFTLog grid, so fx_mag and fx_src carry
//   1/real_coverH0^2, real_coverH0 = c/H0 in Mpc, and are in Mpc^-2)
//     fx_dens =  chi * n_lens(z) * D * (H/H0) * b1
//     fx_rsd  = -chi * n_lens(z) * D * (H/H0) * f
//               (zero unless include_RSD_GS)
//     fx_mag  = (W_mag / chi) * D / real_coverH0^2
//     fx_src  = ((W_kappa - W_source*C1) / chi) * D / real_coverH0^2
//
//   Lensing and the linear (NLA) intrinsic alignment share the spin-2 radial
//   structure j_l(k chi)/(k chi)^2, so one source kernel carries both: the
//   exact counterpart of the (WK - WS*C1) factor of the NLA integrand core.
//   The IA piece does not grow with D because C1 carries 1/D. Replacing j_l
//   in F_src by the Limber delta function gives back the Limber prefactor
//   sqrt((l-1) l (l+1) (l+2))/(l + 1/2)^2.
//
// ALGORITHM:
//   1. Radial kernels on a log-spaced chi grid (z = 0.002 to
//      Ntable.NL_zmax, Ntable.NL_Nchi
//      points). Rows 0..nlens-1 are the lens bins (slots density, RSD,
//      magnification, as in C_cl_tomo); rows nlens..nlens+nsrc-1 are the
//      source bins (slot 2 only; slots 0 and 1 stay zero).
//   2. The two Limber terms at l = 0..LMAX_NOLIMBER-1 with the batched
//      integrator of the Limber path, one pass for both
//      (C_gs_tomo_limber_nl_lin_nointerp_ells: P_delta and the separable
//      linear spectrum). The P_delta term is therefore bit-identical to what
//      w_gammat_tomo uses when like.adopt_limber[LIMBER_GS] = 1.
//   3. cfftlog_ells_p1: forward FFT of every row (independent of l, done once).
//   4. Blocks of BLOCK = 16 multipoles: cfftlog_ells_p2 computes the Hankel
//      transforms of every active row; k^3 P_lin(k) and 1/y^2 are tabulated
//      once per (l, y) and shared by all pairs (y is the same for every row);
//      each pair sums F_lens*F_src*k^3*P_lin over the y grid.
//   5. Early exit: at the last multipole L of each block, a pair with
//      |C_L / C_L^limber(P_delta) - 1| < tol is frozen. A radial row is
//      skipped in later blocks once every pair that uses it is frozen.
//   6. The multipoles of a frozen pair, from its freeze point up to
//      LMAX_NOLIMBER - 1, take the Limber-path values: the batch below
//      LMIN_tab, the interpolation table (C_gs_tomo_limber_fill) above.
//
//   Steps 1-5 live in C_gs_tomo_core, which works on runs of integer
//   multipoles: C_gs_tomo (defined after it, below) hands it blocks of
//   16 from 0 to LMAX_NOLIMBER - 1, the Fourier-space C_gs_tomo_ells
//   only the integers next to its band centers.
//
//   Example (lsst_y1 3x2pt fiducial, 25 pairs, tol = 0.01): the 10 pairs with
//   the lens bin in front of the source bin freeze at l = 16 or 32; the 5
//   pairs with lens bin = source bin freeze between l = 32 and l = 128; 8 of
//   the 10 pairs with the source bin in front never freeze and run to
//   l = 149.
//
// DIFFERENCES FROM C_cl_tomo (the galaxy clustering counterpart):
//   - Lens rows are nonzero on the Limber integration range of the lens bin,
//     z in [1/amax_lens - 1, 1/amin_lens - 1], as in C_cl_tomo. With
//     bmag != 0 this range reaches down to the lowest source redshift. On
//     the n(z) support alone the magnification row would miss the
//     foreground that the Limber terms keep, and the pair would never
//     cancel.
//   - Convergence is tested per lens-source pair, not per bin.
//   - SIZE2 = 3 always: the broad source kernel uses slot 2, which has the
//     wide N_pad guard band. When C_cl_tomo runs in the same evaluation with
//     SIZE2 = 2 (all bmag = 0), the FFTW plans cached inside
//     cfftlog_ells_p1/p2 are rebuilt at each switch between the two calls.
//
// The projects' data-vector tests (tests/data_vector/test_nonlimber_ggl.py;
// test_nonlimber.py in des_y6) compare the data vectors with and without
// this function.
//
// Cache invalidation:
// the chi grid, work arrays and FFT configuration are
// static and rebuilt when Ntable.random, the number of radial rows
// (nlens + nsrc), or tomo.ggl_Npowerspectra change. Kernels and transforms
// are recomputed at every call (the caller, w_gammat_tomo, caches its
// output instead).
//
// Parameters:
//   Cl  - output [ggl_Npowerspectra][>= LMAX_NOLIMBER], indexed Cl[nz][l];
//         pair nz is (ZL(nz), ZS(nz)); Cl[nz][0] = Cl[nz][1] = 0 (spin 2)
//   tol - early-exit tolerance (w_gammat_tomo passes
//         nonlimber_tolerance_gs(), 0.01 by default); tol <= 0
//         disables the exit, so every pair runs through LMAX_NOLIMBER - 1
//         (the reference path for debugging)
//
// Returns:
//   nothing; the result is written into Cl
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// The FFTLog machinery of C_gs_tomo (steps 1-5 of its header) on runs of
// integer multipoles: run r covers l = runs[2r] .. runs[2r+1] - 1, the runs
// ascend, and none is longer than the block of 16 the per-block arrays
// hold. The early-exit test runs at the last multipole of each run, and the
// loop stops once every pair has converged.
//
// C_gs_tomo hands it blocks of 16 from 0 to LMAX_NOLIMBER - 1; the
// Fourier-space C_gs_tomo_ells only the integers next to its band centers,
// so the Limber terms, the inverse transforms and the y-sums run at those
// few multipoles instead of all of them.
//
// Parameters:
//   Cl    - output [ggl_Npowerspectra][>= LMAX_NOLIMBER]: the non-Limber C_l
//           at the run multipoles a pair reached before converging
//   LMAX  - output [ggl_Npowerspectra]: the end of the run in which the pair
//           converged (its freeze point), LMAX_NOLIMBER if it never did
//   tol   - early-exit tolerance on |C_l / C_l^limber(P_delta) - 1|;
//           tol <= 0 disables the exit (every run is computed)
//   runs  - the runs, [2*nruns] (see above)
//   nruns - number of runs
//
// Returns:
//   CLnl, the Limber C_l(P_delta) at the run multipoles, indexed
//   CLnl[nz][l] (static: valid until the next call)
// ---------------------------------------------------------------------------
static double** C_gs_tomo_core(
    double* const* const Cl,  // output [NSIZE][>= LMAX_NOLIMBER]
    int* const LMAX,          // output [NSIZE], the freeze points
    const double tol,         // early-exit tolerance
    const int* const runs,    // runs of multipoles [2*nruns]
    const int nruns           // number of runs
  )
{
  // the lens rows have no selection term (has_selection_galaxies)
  selection_unsupported("the non-Limber gs spectra (C_gs_tomo)");
  halo_IA_unsupported("C_gs_tomo");
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static double* x = NULL;
  static double*** fx = NULL;
  static double*** y = NULL;
  static double**** Fy = NULL;
  static double** CLnl = NULL;
  static double** CLlin = NULL;
  static double* lx = NULL;
  static config cfg[3];

  const int nlens = redshift.clustering_nbin;
  const int nsrc  = redshift.shear_nbin;
  const int SIZE1 = nlens + nsrc;
  const int SIZE2 = 3;
  const int NSIZE = tomo.ggl_Npowerspectra;
  const int nchi  = Ntable.NL_Nchi;
  const int LNL   = limits.LMAX_NOLIMBER;

  if (NSIZE <= 0) {
    log_fatal("ggl requested but tomo.ggl_Npowerspectra == %d", NSIZE);
    exit(1);
  }
  if (NULL == x ||
      NULL == y ||
      NULL == Fy ||
      NULL == fx ||
      fdiff2(cache[0], Ntable.random) ||
      cache[1] != (uint64_t) SIZE1 ||
      cache[2] != (uint64_t) NSIZE)
  {
    if (x != NULL) free((void*) x);
    x = (double*) malloc1d(nchi);
    if (y != NULL) free((void*) y);
    y = (double***) malloc3d(SIZE1, LNL, nchi);
    if (Fy != NULL) free((void*) Fy);
    Fy = (double****) malloc4d(SIZE1, SIZE2, LNL, nchi);
    if (fx != NULL) free((void*) fx);
    fx = (double***) malloc3d(SIZE1, SIZE2, nchi);
    if (CLnl != NULL) free((void*) CLnl);
    CLnl = (double**) malloc2d(NSIZE, LNL);
    if (CLlin != NULL) free((void*) CLlin);
    CLlin = (double**) malloc2d(NSIZE, LNL);
    if (lx != NULL) free((void*) lx);
    lx = (double*) malloc1d(LNL);
    // The same three configurations as C_cl_tomo, so the p1/p2 plan
    // caches are shared with the gg calls. N_pad scales with nchi because
    // the circular FFT is periodic and the zero-padded guard band absorbs
    // its wrap-around leakage; what protects the integral is the band's
    // log-length N_pad*dlnchi. The chi range is fixed, so dlnchi shrinks
    // like 1/nchi when the accuracy boost raises nchi = Ntable.NL_Nchi,
    // and a constant N_pad would shrink the band until the long low-ell
    // kernel tails wrap into the output. These constants reproduce the
    // guard band of the unboosted grid, nchi = 512.
    cfg[0].nu = 1.;
    cfg[0].c_window_width = 0.25;
    cfg[0].derivative = 0;
    cfg[0].N_pad = (long) ceil(200.0*nchi/512.0);
    // RSD
    cfg[1].nu = 1.01;
    cfg[1].c_window_width = 0.25;
    cfg[1].derivative = 2;
    cfg[1].N_pad = (long) ceil(500.0*nchi/512.0);
    // MAG (lens rows) and lensing + IA (source rows)
    cfg[2].nu = 1.;
    cfg[2].c_window_width = 0.25;
    cfg[2].derivative = 0;
    cfg[2].N_pad = (long) ceil(500.0*nchi/512.0);
    cache[0] = Ntable.random;
    cache[1] = (uint64_t) SIZE1;
    cache[2] = (uint64_t) NSIZE;
  }
  // chi in c/H0 units times real_coverH0 = c/H0 in Mpc gives Mpc; the
  // z = 0.002..NL_zmax window is the same FFTLog chi grid as C_cl_tomo
  // (the units note lives there).
  const double real_coverH0 = cosmology.coverH0/cosmology.h0;
  const double chi_min = chi(1./(1.0 + 0.002))*real_coverH0; // Mpc
  const double chi_max =
    chi(1./(1.0 + Ntable.NL_zmax))*real_coverH0; // Mpc
  const double dlnchi  = log(chi_max/chi_min) / ((double) nchi - 1.0);
  const double dlnk    = dlnchi;
  { // INIT: make sure static init variables inside the funcs are defined
    const double chi = chi_min/real_coverH0;
    const double a   = a_chi(chi);
    const double z   = 1. / a - 1.;
    const double fK  = chi;
    const double hoh0 = hoverh0(a);
    const double D   = growfac_all(a).D;
    for (int i=0; i<nlens; i++) {
      (void) nz_lens_photoz(z,i);
      (void) W_mag(a,fK,i);
      (void) gb1(z,i);
      (void) gbmag(0.,i);
    }
    for (int j=0; j<nsrc; j++) {
      (void) W_kappa(a, fK, j);
      (void) W_source(a, j, hoh0);
      (void) IA_A1_Z1(a, D, j);
    }
    (void) p_lin(0.1, 1.0);
    (void) ZL(0);
    (void) ZS(0);
  }

  // the runs, validated before they index lx and the pools
  const int BLOCK = 16;
  for (int r=0; r<nruns; r++) {
    if (runs[2*r] < 0 || runs[2*r+1] > LNL || runs[2*r+1] <= runs[2*r] ||
        runs[2*r+1] - runs[2*r] > BLOCK ||
        (r > 0 && runs[2*r] < runs[2*r-1])) {
      log_fatal("bad multipole run %d: [%d, %d)", r, runs[2*r], runs[2*r+1]);
      exit(1);
    }
  }

  // Limber terms at the multipoles of the runs, in one pass: full model
  // (P_delta) and the linear counterpart of the FFTLog term (P_lin), which
  // share the nodes, the weights and the RSD kernel. Indexed CLnl[nz][l],
  // CLlin[nz][l] (entries of other l are not written).
  int nlx = 0;
  for (int r=0; r<nruns; r++) {
    for (int l=runs[2*r]; l<runs[2*r+1]; l++) {
      lx[nlx++] = (double) l;
    }
  }
  {
    double** tnl  = (double**) malloc2d(NSIZE, nlx);
    double** tlin = (double**) malloc2d(NSIZE, nlx);
    // under the k window these Limber terms take the lens bin's step,
    // as the FFTLog sum below, so the two still cancel at high l
    if (1 == gg_kwin.active) {
      gg_kwin.per_bin = 1;
    }
    C_gs_tomo_limber_nl_lin_nointerp_ells(lx, nlx, NSIZE, tnl, tlin);
    if (1 == gg_kwin.active) {
      gg_kwin.per_bin = 0;
    }
    for (int nz=0; nz<NSIZE; nz++) {
      for (int m=0; m<nlx; m++) {
        const int l = (int) lx[m];
        CLnl[nz][l]  = tnl[nz][m];
        CLlin[nz][l] = tlin[nz][m];
      }
    }
    free((void*) tnl);
    free((void*) tlin);
  }

  double zlo[nlens]; // Limber lens range (see the header comment)
  double zhi[nlens];
  for (int i=0; i<nlens; i++) {
    zlo[i] = 1./amax_lens(i) - 1.;
    zhi[i] = 1./amin_lens(i) - 1.;
  }

  #pragma omp parallel for schedule(static)
  for (int j=0; j<nchi; j++) {
    x[j] = chi_min * exp(dlnchi * j);
    const double chi = x[j]/real_coverH0;
    const double a   = a_chi(chi);
    const double z   = 1. / a - 1.;
    const double hoverh0_a = hoverh0(a);
    const double fK = chi;
    struct growths growfac_a = growfac_all(a);
    const double D = growfac_a.D;
    const double f = growfac_a.f;
    for (int i=0; i<nlens; i++) {
      if (z < zlo[i] || z > zhi[i]) {
        fx[i][0][j] = 0.;
        fx[i][1][j] = 0.;
        fx[i][2][j] = 0.;
      }
      else {
        const double pf = nz_lens_photoz(z,i);
        const double WM = W_mag(a, fK, i);
        fx[i][0][j] = chi*pf*D*hoverh0_a*gb1(z,i);
        fx[i][1][j] = (1 == include_RSD_GS) ? -chi*pf*D*hoverh0_a*f : 0.0;
        fx[i][2][j] = (WM/fK/(real_coverH0*real_coverH0))*D; // [Mpc^-2]
      }
    }
    for (int js=0; js<nsrc; js++) {
      const int i = nlens + js;
      const double WK = W_kappa(a, fK, js);
      const double WS = W_source(a, js, hoverh0_a);
      const double C1 = IA_A1_Z1(a, D, js);
      fx[i][0][j] = 0.;
      fx[i][1][j] = 0.;
      fx[i][2][j] = ((WK - WS*C1)/fK/(real_coverH0*real_coverH0))*D; // [Mpc^-2]
    }
  }

  int Nmax = 0;
  int N[SIZE2][3];
  for(int j=0; j<SIZE2; j++) {
    N[j][0] = cfg[j].N_pad;
    N[j][1] = nchi;
    // FFT-friendly even size: only prime factors 2, 3, 5, 7, so FFTW
    // uses its fast small-radix codelets; the extra elements are
    // zero-padded in cfftlog_ells_p1 and do not affect the result.
    // Reject a length beyond INT_MAX instead of truncating it in the
    // int slot N[j][2]; C_cl_tomo_core tells the story
    long raw = 2L*N[j][0] + N[j][1];
    long nfft = next_even_fft_size_radix7(raw);
    if (nfft > INT_MAX) {
      log_fatal("C_gs_tomo_core: even FFT length %ld exceeds INT_MAX", nfft);
      exit(1);
    }
    N[j][2] = (int) nfft;
    if (N[j][2] > Nmax)
      Nmax = N[j][2];
  }

  // Per-(row, slot) activity mask: most slots hold identically zero
  // kernels (see the fx assembly above), and cfftlog would transform
  // zeros. Lens rows: density always; RSD only when include_RSD_GS;
  // magnification only when some gbmag != 0 (the kernel is nonzero
  // either way, but the Cl sum multiplies it by bmag). Source rows:
  // the combined lensing + IA kernel lives in slot 2 alone.
  int gs_bmag_zero = 1;
  for (int i=0; i<nlens; i++) {
    if (gbmag(0., i) != 0) {
      gs_bmag_zero = 0;
    }
  }
  int** active = (int**) malloc2d_int(SIZE1, SIZE2);
  for (int i=0; i<nlens; i++) {
    active[i][0] = 1;
    active[i][1] = (1 == include_RSD_GS) ? 1 : 0;
    active[i][2] = (0 == gs_bmag_zero) ? 1 : 0;
  }
  for (int js=0; js<nsrc; js++) {
    active[nlens + js][0] = 0;
    active[nlens + js][1] = 0;
    active[nlens + js][2] = 1;
  }

  fftw_complex** toutfwd = (fftw_complex**) malloc2d_fftwc(SIZE1*SIZE2, Nmax/2+1);

  double** eta_m = (double**) malloc2d(SIZE2, Nmax/2+1);

  cfftlog_ells_p1((double* const) x,
                  (double* const* const* const) fx,
                  nchi,
                  cfg,
                  (fftw_complex* const* const) toutfwd,
                  (double* const* const) eta_m,
                  N,
                  Nmax,
                  (const int* const* const) active,
                  SIZE1,
                  SIZE2);

  double*** PK = (double***) malloc3d(redshift.clustering_nbin, BLOCK,
                                      nchi); // per lens bin (pivot spectrum)
  // FKEM pivot per lens bin, as in C_cl_tomo (see the note there);
  // COSMO2D_FKEM_PIVOT_Z0 selects the z = 0 anchor instead.
  double apivL[redshift.clustering_nbin];
  double invgf2L[redshift.clustering_nbin];
  for (int i=0; i<redshift.clustering_nbin; i++) {
#ifdef COSMO2D_FKEM_PIVOT_Z0
    apivL[i] = 1.0;
#else
    apivL[i] = 1.0/(1.0 + zmean(i));
#endif
    const double gfp = growfac(apivL[i]);
    invgf2L[i] = 1.0/(gfp*gfp);
  }
  double** IY2 = (double**) malloc2d(BLOCK, nchi); // 1/y^2
  int converged[NSIZE]; // per lens-source pair
  int row_done[SIZE1];  // per radial row: every pair using it converged
  for (int nz=0; nz<NSIZE; nz++) {
    converged[nz] = 0;
    LMAX[nz] = LNL;
  }
  int all_done = 0;

  for (int r=0; r<nruns && !all_done; r++)
  {
    const int ks = runs[2*r];
    const int ke = runs[2*r+1];

    for (int i=0; i<SIZE1; i++) {
      row_done[i] = 1;
    }
    for (int nz=0; nz<NSIZE; nz++) {
      if (!converged[nz]) {
        row_done[ZL(nz)] = 0;
        row_done[nlens + ZS(nz)] = 0;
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
                     SIZE1,
                     SIZE2);

    // y does not depend on the row, so P_lin is evaluated once per
    // (lens bin, l, q) and shared by every source pair of that lens bin
    // (the pivot spectrum differs per lens bin).
    #pragma omp parallel for collapse(2) schedule(static)
    for (int k=ks; k<ke; k++) {
      for (int q=0; q<nchi; q++) {
        const double ty = y[0][k][q];
        IY2[k-ks][q] = 1.0/(ty*ty);
      }
    }
    #pragma omp parallel for collapse(3) schedule(static)
    for (int zl=0; zl<redshift.clustering_nbin; zl++) {
      for (int k=ks; k<ke; k++) {
        for (int q=0; q<nchi; q++) {
          const double k1cH0 = y[0][k][q]*real_coverH0;
          PK[zl][k-ks][q] = (k1cH0*k1cH0*k1cH0)*
                            p_lin(k1cH0, apivL[zl])*invgf2L[zl];
        }
      }
    }
    // the lens bin's step (see gg_kwin), in its own loop so the fill
    // above stays as it is without a window. One threshold per lens bin,
    // k_max/D at its mean redshift (the redshift of the FKEM pivot), which
    // every source bin of the pair inherits: the FFTLog sum corrects
    // Limber where the narrow lens kernel makes it fail
    if (1 == gg_kwin.active) {
      #pragma omp parallel for collapse(3) schedule(static)
      for (int zl=0; zl<redshift.clustering_nbin; zl++) {
        for (int k=ks; k<ke; k++) {
          for (int q=0; q<nchi; q++) {
            const double k1cH0 = y[0][k][q]*real_coverH0;
            PK[zl][k-ks][q] *= gg_kwin_pass(k1cH0, gg_kwin.Kbin[zl]);
          }
        }
      }
    }

    #pragma omp parallel for collapse(2) schedule(static)
    for (int nz=0; nz<NSIZE; nz++) {
      for (int k=ks; k<ke; k++) {
        if (converged[nz]) continue;
        if (k < 2) { // spin-2: C_gs(l < 2) = 0
          Cl[nz][k] = 0.0;
          continue;
        }
        const int zl = ZL(nz);
        const int zs = ZS(nz);
        const double bmag = gbmag(0.,zl);
        const double lp   = k*(k + 1.);
        const double ep2x = sqrt((k - 1.)*k*(k + 1.)*(k + 2.));
        const double* restrict fd  = Fy[zl][0][k];
        const double* restrict fr  = Fy[zl][1][k];
        const double* restrict fm  = Fy[zl][2][k];
        const double* restrict fs  = Fy[nlens + zs][2][k];
        const double* restrict pk  = PK[zl][k-ks];
        const double* restrict iy2 = IY2[k-ks];
        double sum = 0.0;
        #pragma omp simd reduction(+:sum)
        for (int q=0; q<nchi; q++) {
          const double FL = fd[q] + fr[q] + bmag*lp*fm[q]*iy2[q];
          sum += FL*fs[q]*iy2[q]*pk[q];
        }
        Cl[nz][k] = ep2x*sum*dlnk*2./M_PI + CLnl[nz][k] - CLlin[nz][k];
      }
    }

    for (int nz=0; nz<NSIZE; nz++) { // check convergence
      if (converged[nz]) continue;
      const int L = ke - 1;
      const double denom = CLnl[nz][L];
      if (fabs(denom) > 1e-300) {
        const double dev = Cl[nz][L] / denom - 1.0;
        if (isfinite(dev) && fabs(dev) < tol) {
          converged[nz] = 1;
          LMAX[nz] = ke;
        }
      }
    }

    all_done = 1;
    for (int nz=0; nz<NSIZE; nz++) {
      if (!converged[nz]) all_done = 0;
    }
  }

  free((void*) active);
  free((void*) toutfwd);
  free((void*) eta_m);
  free((void*) PK);
  free((void*) IY2);
  return CLnl;
}

// ---------------------------------------------------------------------------
void C_gs_tomo(
    double* const* const Cl,
    double tol
  )
{
  // the k window serves the Fourier scale cuts only; the real-space
  // projection continues converged pairs from the shared gs table and
  // never runs under it
  if (1 == gg_kwin.active) {
    log_fatal("%s: the k window is on (Fourier scale cuts only)", __func__);
    exit(1);
  }
  const int LNL   = limits.LMAX_NOLIMBER;
  const int NSIZE = tomo.ggl_Npowerspectra;
  const int BLOCK = 16; // C_gs_tomo_core's per-block arrays
  static double* lnell = NULL;
  static int lnell_n = 0;
  if (NULL == lnell || lnell_n != LNL) {
    if (lnell != NULL) free((void*) lnell);
    lnell = (double*) malloc1d(LNL);
    for (int l=0; l<LNL; l++) {
      lnell[l] = (l > 0) ? log((double) l) : 0.0;
    }
    lnell_n = LNL;
  }
  const int nruns = (LNL + BLOCK - 1)/BLOCK;
  int runs[2*nruns];
  for (int r=0; r<nruns; r++) {
    runs[2*r]   = r*BLOCK;
    runs[2*r+1] = ((r + 1)*BLOCK < LNL) ? (r + 1)*BLOCK : LNL;
  }
  int LMAX[NSIZE];
  double** CLnl = C_gs_tomo_core(Cl, LMAX, tol, runs, nruns);

  // Limber continuation of converged pairs: the same values the Limber path
  // of w_gammat_tomo writes (batch below LMIN_tab, table above). The
  // table is built here, single-threaded, before the parallel region reads
  // it.
  (void) C_gs_tomo_limber((double) limits.LMIN_tab + 1, ZL(0), ZS(0));
  #pragma omp parallel for schedule(static)
  for (int nz=0; nz<NSIZE; nz++) {
    const int lo = (LMAX[nz] > limits.LMIN_tab) ? LMAX[nz] : limits.LMIN_tab;
    for (int k=LMAX[nz]; k<lo && k<LNL; k++) {
      Cl[nz][k] = CLnl[nz][k];
    }
    if (lo < LNL) {
      C_gs_tomo_limber_fill(nz, lo, LNL, lnell, Cl[nz]);
    }
  }
}

// ---------------------------------------------------------------------------
// Galaxy-galaxy lensing C_l^gs at arbitrary multipoles, with the non-Limber
// correction below limits.LMAX_NOLIMBER. The Fourier-space data vectors call
// it (generic_interface.hpp, like.adopt_limber[LIMBER_GS] = 0): their
// multipoles like.ell are band centers, not integers.
//
// At a band center l this function returns the exact Limber value at l plus
// the non-Limber correction interpolated linearly between the two integers
// around l:
//
//   C(l)  = C^limber(l) + (1 - t)*dC(l0) + t*dC(l0 + 1)
//   dC(n) = C^nonlimber(n) - C^limber(n),   l0 = floor(l),  t = l - l0
//
// Everything is computed at the multipoles it is needed, never tabulated:
// C^limber at the band centers (C_gs_tomo_limber_nointerp_ells), and
// C^nonlimber and C^limber at the integers l0, l0 + 1 only, through
// C_gs_tomo_core (its Limber P_delta values there are exact too).
//
// No early exit: the core runs with tol = 0, so every pair gets its exact
// dC at every needed integer (see C_gg_tomo_ells's protocol header for
// why: the real-space early exit is a truncation error that the band
// centers see).
//
// Example: l = 35.4 gives l0 = 35, t = 0.4 and
//   C(35.4) = C^limber(35.4) + 0.6*dC(35) + 0.4*dC(36).
//
// Band centers with l < 2 (C^gs vanishes at l = 0, 1 for a spin-2 field)
// or l >= LMAX_NOLIMBER - 1 keep the Limber value.
//
// Parameters:
//   ells  - multipole values, length nell (band centers; need not be integers)
//   nell  - number of multipole values
//   NSIZE - number of ggl power spectra (= tomo.ggl_Npowerspectra)
//   out   - output [NSIZE][nell], indexed out[nz][i]; pair nz is (ZL(nz), ZS(nz))
//
// Returns:
//   nothing; the result is written into out
// ---------------------------------------------------------------------------
void C_gs_tomo_ells(
    const double* ells,  // array of multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of ggl power spectra
    double** out         // output [NSIZE][nell]
  )
{
  const int LNL   = limits.LMAX_NOLIMBER;
  const int BLOCK = 16; // C_gs_tomo_core's per-block arrays
  C_gs_tomo_limber_nointerp_ells(ells, nell, NSIZE, out);

  // the integers next to every corrected band center, as runs of
  // consecutive multipoles no longer than a block
  int need[LNL];
  for (int l=0; l<LNL; l++) {
    need[l] = 0;
  }
  for (int i=0; i<nell; i++) {
    if (ells[i] >= 2.0 && ells[i] < LNL - 1.0) {
      const int l0 = (int) floor(ells[i]);
      need[l0] = 1;
      need[l0 + 1] = 1;
    }
  }
  int runs[2*LNL];
  int nruns = 0;
  for (int l=0; l<LNL; l++) {
    if (!need[l]) continue;
    if (nruns > 0 && runs[2*nruns-1] == l &&
        runs[2*nruns-1] - runs[2*nruns-2] < BLOCK) {
      runs[2*nruns-1] = l + 1;  // extends the open run
    }
    else {
      runs[2*nruns]   = l;
      runs[2*nruns+1] = l + 1;
      nruns++;
    }
  }
  if (0 == nruns) {
    return;
  }

  double** Cnl = (double**) malloc2d(NSIZE, LNL);
  int LMAX[NSIZE];
  double** CLnl = C_gs_tomo_core(Cnl, LMAX, 0.0, runs, nruns);

  for (int nz=0; nz<NSIZE; nz++) {
    for (int i=0; i<nell; i++) {
      if (ells[i] >= 2.0 && ells[i] < LNL - 1.0) {
        const int l0 = (int) floor(ells[i]);
        const double t = ells[i] - l0;
        // (tol = 0: no pair freezes, LMAX[nz] = LMAX_NOLIMBER)
        const double d0 = (l0 < LMAX[nz]) ?
          Cnl[nz][l0] - CLnl[nz][l0] : 0.0;
        const double d1 = (l0 + 1 < LMAX[nz]) ?
          Cnl[nz][l0 + 1] - CLnl[nz][l0 + 1] : 0.0;
        out[nz][i] += (1.0 - t)*d0 + t*d1;
      }
    }
  }
  free((void*) Cnl);
}

// ============================================================================
// ============================================================================
// ============================================================================
// ============================================================================
// ============================================================================
// ============================================================================
//
// [SECTION] LOW-RANK THIN-BIN NON-LIMBER GALAXY CLUSTERING
//
// ============================================================================
// ============================================================================
// ============================================================================
// ============================================================================
// ============================================================================
// ============================================================================
// The low-rank density-density method for thin spectroscopic lens
// bins (use_lowrank_DD_GG = 1).
//
// Everything specific to the method lives here, at the end of the
// file, so the classic ordering of cosmo2D.c above stays as human
// readers know it.
//
// Reading order = dependency order:
//
//   C_gg_lowrank_decomp_work   the per-bin SVD factor tables
//   cfftlog_ells_p2_lowrank    this path's own transform scheduler
//   C_cl_tomo_lowrank_core     the four-term non-Limber assembly
//   C_cl_tomo_lowrank          the real-space entry (w_gg_tomo)
//   ggx_stash_store            the pair-correction hand-off to the
//                              Fourier cross entry
//   C_gg_tomo_lowrank_ells     the Fourier entry (C_gg_tomo_ells)
// ============================================================================

// number of redshift nodes per lens bin in the low-rank decomposition
// below: the SVD is O(NK*NZ^2) per bin, and 128 nodes resolve any n(z)
// the photo-z machinery can produce while keeping every decomposition
// far cheaper than one FFTLog block
#define GG_LOWRANK_NZ 128

// ---------------------------------------------------------------------------
// The per-lens-bin low-rank decomposition of sqrt(P_g(k, z)): the
// factor tables that C_cl_tomo_lowrank turns into rank kernels.
//
// Why a decomposition at all:
//
// The non-Limber projection needs the galaxy spectrum at unequal
// times, P_g(k; z1, z2).
//
// FFTLog can only project a factorized z-dependence: one k-function
// times one z-function per transform row.
//
// FKEM factorizes by construction. It projects the separable linear
// spectrum D(z1) D(z2) P_lin(k) and pushes everything nonlinear into
// a Limber term.
//
// Limber's error shrinks with the width of the radial kernel. For a
// very thin lens bin, that hand-off stays wrong far past the switch
// multipole: the split fails exactly where accuracy was the goal.
//
// The fix: stop demanding one separable term. An SVD writes the full
// nonlinear sqrt(P_g) as a short sum of separable terms,
//
//   sqrt(P_g(k, z)) ~ sum_r sqrtPg_kfactor_r(k) * sqrtPg_zfactor_r(z),
//
// and each term costs one extra FFTLog row.
//
// The unequal-time spectrum is then the geometric mean,
//
//   P_g(k; z1, z2) ~ sqrt(P_g(k, z1)) * sqrt(P_g(k, z2)).
//
// The geometric mean is exact at equal times for a single tracer: at
// z1 = z2 the product is the bin's own P_g. At unequal times it
// assumes the two tracer fields are fully correlated - the method's
// own physical approximation, and the reason the flag is off by
// default.
//
// For a pair of different bins there is a second gap: the declared
// cross spectrum is bilinear in the two bins' bias vectors (the
// cross-pair header, C_gg_cross_tomo_limber_work), which the product
// of two auto square roots does not reproduce. The pair's Limber
// splice restores that difference; raising the rank improves the
// geometric-mean projection, it does not change this model choice.
//
// With it, the projected density-density C_l becomes the square of
// the rank sum, with no Limber hand-off at any multipole below the
// engine's cap (lowrank_DD_GG_lmax).
//
// The weighted matrix:
//
// Per lens bin, on a (k, z) grid, the SVD factorizes
//
//   M[ik][iz] = sqrt(nz_weight(z)) * sqrt(P_g(k, z)) / sqrtPg_zref(k)
//
// into M = U Sigma V^T (gsl_linalg_SV_decomp). Keeping the first
// nrank terms is the best rank-nrank fit to M in least squares
// (Eckart-Young). In terms of S = sqrt(P_g), that means minimizing
// the weighted grid sum
//
//   sum over (k, z) of  w(z) [S(k,z) - S_R(k,z)]^2 / sqrtPg_zref(k)^2,
//
// with S_R the kept rank-nrank sum: both extra factors enter the
// norm. The truncation is optimal for this weighted fit of S on the
// grid; it is not by itself a bound on the error of a C_l or of a
// likelihood built from it (the nrank convergence sweep measures
// those).
//
// The two extra factors steer where the truncation error lands.
//
// nz_weight = n(z)/max n(z) + 1e-10. It cancels in the
// reconstruction: sqrt(w) enters M's columns and divides back out of
// sqrtPg_zfactor below.
//
// Its only job is to tell the SVD which redshifts matter. The fit
// then spends its ranks where n(z) is large, pushing the truncation
// error toward redshifts with few galaxies - favoring, not
// guaranteeing: a finite-rank fit can keep some error where the
// galaxies are. The 1e-10 floor keeps the division finite at the
// support edges.
//
// sqrtPg_zref(k) = |b1(zmean)| * sqrt(Pdelta(k, a_ref)) is a fixed,
// k-only normalization: the same anchor idea as the FKEM pivot (see
// C_cl_tomo).
//
// Dividing each row by it turns the matrix entries into the ratio of
// sqrt(P_g) at z to sqrt(P_g) at the reference. If growth were
// scale-independent, that ratio would not depend on k at all: every
// column of M would be proportional to the same vector, and M would
// be exactly rank 1 - the FKEM separable baseline.
//
// So every higher rank measures a genuine departure from
// separability: massive-neutrino scale-dependent growth, nonlinear
// evolution, the one-loop bias terms.
//
// FKEM picks its pivot to minimize a residual it then ignores. The
// SVD measures that residual and corrects it rank by rank. That is
// why the choice of z_ref barely matters: a different baseline moves
// power between ranks 1 and 2, and the truncated sum compensates. At
// finite rank a residual dependence on the baseline shape and the
// weights remains - part of what the nrank sweep measures.
//
// a_ref follows the same macro as the FKEM pivot
// (COSMO2D_FKEM_PIVOT_Z0 selects z = 0), so one build flag moves
// both baselines consistently.
//
// The b1 factor stays at zmean in both cases. z = 0 can sit outside
// the evolving-bias support, and the factor is an overall per-bin
// k-shape that is multiplied back exactly in sqrtPg_kfactor: it
// conditions the SVD, never the result.
//
// The tracer spectrum:
//
// P_g(k, z) is the one-loop galaxy power spectrum of the Limber gg
// integrand - the same P_gg that C_gg_tomo_limber_work sums, with the
// same per-bin biases and the FPT tables zeroed outside their k range
// - minus one constant.
//
// The Limber integrand subtracts the low-k limits of the quadratic
// templates (the sigma4 terms), so its loop sum vanishes as k -> 0. As
// k -> infinity, where the templates decay, the same subtraction
// leaves the constant
//
//   P_inf = -(sigma4/2) D^4 (b2 + 2 bs2/3)^2  <= 0,
//
// D the growth factor. For a strongly biased sample (|b2| of order
// one) P_inf exceeds b1^2 P_delta above k ~ 0.3 h/Mpc: P_g turns
// negative and sqrt(P_g) stops existing.
//
// So the decomposition factorizes P_g - P_inf, the spectrum with the
// unsubtracted templates. Removing the subtraction is what makes the
// square-root representation possible; the clamp below guards the
// cases where one-loop terms still turn it negative. A constant power
// has equal Limber and non-Limber projections for the full k integral
// (the closure relation of the spherical Bessel functions), so P_inf
// needs no non-Limber term: the full Limber term carries it, and the
// DD term the splice subtracts uses the unsubtracted templates too.
// (The IR k window breaks the closure identity;
// C_gg_kwindow_white_noise_ells restores it.) C_l is then the
// declared one-loop model - geometric-mean unequal times - evaluated
// at finite rank on the numerical grids; the rank truncation is an
// accuracy control on top of that model, not part of it.
//
// The clamp P_g = fmax(P_g, 1e-15 b1^2 Pdelta) is that guard (large
// negative b1 b2 crosses can reach it); when it fires it changes the
// represented spectrum, and its count is log_debug'd per build.
//
// The grids:
//
// k: NK points, uniform in ln k over [lnk0, lnk0 + (NK-1)*dlnkT],
// handed in by the caller. The caller derives the range from its
// FFTLog chi grid and multipole cap, so every one of its queries is
// interior to the table - no extrapolation by construction.
//
// z: GG_LOWRANK_NZ points, uniform over the bin's n(z) support - the
// range where n > 1e-8 max(n) inside the Limber lens range. The
// factors are zero outside; zsupport reports the range so the
// caller's kernels cut the same way.
//
// Parameters:
//   nrank          - SVD ranks kept per lens bin (1..16, validated by
//                    the setter)
//   NK             - number of ln k grid points; NK >= GG_LOWRANK_NZ is
//                    required because the k nodes are the matrix rows
//                    and gsl_linalg_SV_decomp only accepts matrices
//                    with at least as many rows as columns (a
//                    wider-than-tall SVD exists mathematically; GSL
//                    simply does not implement it)
//   lnk0           - ln of the first k grid point, k in units of H0/c
//   dlnkT          - uniform ln k grid spacing
//   sqrtPg_kfactor - output [nbins][nrank][NK]: T_r(k) =
//                    sqrtPg_zref(k) * sigma_r * U[ik][r]
//   sqrtPg_zfactor - output [nbins][nrank][NZ]: Z_r(z) =
//                    V[iz][r] / sqrt(nz_weight(z))
//   zsupport       - output [nbins][2]: the z range of the factors
//
// Returns:
//   nothing; the factor tables and supports are written
// ---------------------------------------------------------------------------
static void C_gg_lowrank_decomp_work(
    const int nrank,          // SVD ranks kept per lens bin
    const int NK,             // number of ln k grid points
    const double lnk0,        // ln k of the first grid point (k in H0/c units)
    const double dlnkT,       // uniform ln k spacing
    double*** sqrtPg_kfactor, // output [nbins][nrank][NK]
    double*** sqrtPg_zfactor, // output [nbins][nrank][GG_LOWRANK_NZ]
    double** zsupport         // output [nbins][2], the z range of the factors
  )
{
  const int nbins = redshift.clustering_nbin;
  const int NZ = GG_LOWRANK_NZ;

  if (NK < NZ) {
    log_fatal("NK = %d < NZ = %d: gsl_linalg_SV_decomp needs rows >= columns",
              NK, NZ);
    exit(1);
  }
  if (nbins <= 0 || nbins > MAX_SIZE_ARRAYS) {
    log_fatal("invalid clustering_nbin = %d", nbins);
    exit(1);
  }

  // -------------------------------------------------------------------------
  // One SVD workspace per bin. The decomposition of the weighted
  // matrix M (NK rows in k, NZ columns in z) is
  //
  //   M = U Sigma V^T.
  //
  // U is NK x NZ: its column r is the k-shape of rank r.
  // Sigma holds the singular values sigma_r: the weight of rank r,
  // sorted largest first - truncation keeps the biggest ones.
  // V is NZ x NZ: its column r is the z-shape of rank r.
  //
  // Rank r contributes sigma_r * U(:,r) * V(:,r)^T: one k-function
  // times one z-function, exactly the separable form FFTLog needs.
  //
  // gsl_linalg_SV_decomp overwrites its input with U, so
  // svd_matrix[bin] holds M before the call and U after it.
  // -------------------------------------------------------------------------
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static gsl_matrix*** svd_mats = NULL; // [2][nbins]: slot 0 holds M
                                        // (U in place after the SVD),
                                        // slot 1 holds V
  static gsl_vector*** svd_vecs = NULL; // [2][nbins]: slot 0 the
                                        // singular values, slot 1 the
                                        // GSL scratch
  static double** kgrid = NULL;          // [1][NK]: one ln k grid, every bin
  static double** zgrid = NULL;          // [nbins][NZ]
  static double** nz_weight = NULL;      // [nbins][NZ]
  static double** sqrtPg_zref = NULL;    // [nbins][NK]

  if (NULL == svd_mats ||
      fdiff2(cache[0], Ntable.random) ||
      cache[1] != (uint64_t) nbins ||
      cache[2] != (uint64_t) nrank ||
      cache[3] != (uint64_t) NK)
  {
    if (svd_mats != NULL) {
      for (int bin=0; bin<(int) cache[1]; bin++) {
        gsl_matrix_free(svd_mats[0][bin]);
        gsl_matrix_free(svd_mats[1][bin]);
        gsl_vector_free(svd_vecs[0][bin]);
        gsl_vector_free(svd_vecs[1][bin]);
      }
      free(svd_mats);
      free(svd_vecs);
      free(kgrid);
      free(zgrid);
      free(nz_weight);
      free(sqrtPg_zref);
    }
    // one block per tree: two top pointers, then the 2*nbins leaf
    // pointers they index (the pointer-view idiom of this section)
    svd_mats = (gsl_matrix***) malloc(2*sizeof(gsl_matrix**)
                                      + 2*(size_t)nbins*sizeof(gsl_matrix*));
    svd_vecs = (gsl_vector***) malloc(2*sizeof(gsl_vector**)
                                      + 2*(size_t)nbins*sizeof(gsl_vector*));
    if (NULL == svd_mats || NULL == svd_vecs) {
      log_fatal("array allocation failed");
      exit(1);
    }
    svd_mats[0] = (gsl_matrix**) (svd_mats + 2);
    svd_mats[1] = svd_mats[0] + nbins;
    svd_vecs[0] = (gsl_vector**) (svd_vecs + 2);
    svd_vecs[1] = svd_vecs[0] + nbins;
    for (int bin=0; bin<nbins; bin++) {
      svd_mats[0][bin] = gsl_matrix_alloc(NK, NZ);
      svd_mats[1][bin] = gsl_matrix_alloc(NZ, NZ);
      svd_vecs[0][bin] = gsl_vector_alloc(NZ);
      svd_vecs[1][bin] = gsl_vector_alloc(NZ);
      if (NULL == svd_mats[0][bin] ||
          NULL == svd_mats[1][bin] ||
          NULL == svd_vecs[0][bin] ||
          NULL == svd_vecs[1][bin]) {
        log_fatal("GSL SVD workspace allocation failed");
        exit(1);
      }
    }
    kgrid       = (double**) malloc2d(1, NK);
    zgrid       = (double**) malloc2d(nbins, NZ);
    nz_weight   = (double**) malloc2d(nbins, NZ);
    sqrtPg_zref = (double**) malloc2d(nbins, NK);
    cache[0] = Ntable.random;
    cache[1] = (uint64_t) nbins;
    cache[2] = (uint64_t) nrank;
    cache[3] = (uint64_t) NK;
  }

  // readable names for the grouped workspaces (the banner above says
  // what each one is)
  gsl_matrix** const svd_matrix = svd_mats[0]; // M, then U in place
  gsl_matrix** const svd_V      = svd_mats[1]; // V (NZ x NZ)
  gsl_vector** const sigma_r    = svd_vecs[0]; // singular values
  gsl_vector** const svd_work   = svd_vecs[1]; // GSL scratch

  const int nonlinear_bias = has_b2_galaxies();
  // the selection term moves the linear-bias part of P_g to
  // b1 - A_sel/3 (has_selection_galaxies); the one-loop terms keep b1
  const int sel = has_selection_galaxies();

  // -------------------------------------------------------------------------
  // Warm up all functions that lazily initialize internal static tables.
  // Must be called single-threaded before any parallel region touches
  // them (the C_gg_tomo_limber_work prelude, trimmed to this function's
  // needs). The tables are process-global, so one outer evaluation at
  // a time owns them (the ownership note at C_cl_tomo_lowrank_core).
  // -------------------------------------------------------------------------
  {
    (void) Pdelta(0.1, 0.9);
    (void) growfac(0.9);
    for (int bin=0; bin<nbins; bin++) {
      (void) nz_lens_photoz(0.5, bin);
      (void) gb1(0.5, bin);
      (void) zmean(bin);
    }
    if (1 == nonlinear_bias) {
      (void) gb2(0.5, 0);
      (void) gbs2(0.5, 0);
      (void) gb3(0.5, 0);
      (void) gbK(0.5, 0);
      FPT_bias_tables();
    }
  }
  // the ln k grid of the FPT tables (no sigma4: this spectrum keeps
  // the templates unsubtracted, see the header comment)
  double limbias[3] = {0.0, 0.0, 0.0};
  if (1 == nonlinear_bias) {
    limbias[0] = log(FPTbias.krange[RANGE_MIN]);
    limbias[1] = log(FPTbias.krange[RANGE_MAX]);
    limbias[2] = (limbias[1] - limbias[0])/FPTbias.N;
  }

  // the uniform ln k grid, shared by every bin
  for (int ik=0; ik<NK; ik++) {
    kgrid[0][ik] = exp(lnk0 + ik*dlnkT);
  }

  // -------------------------------------------------------------------------
  // Where does each bin's z grid live? On the bin's n(z) support, not
  // on the full Limber lens range.
  //
  // The SVD has NZ redshift columns to spend. Spread over the full
  // lens range they would mostly sample redshifts where the bin has
  // no galaxies; a thin bin would keep only a handful of useful
  // columns and the factors would be badly resolved exactly where
  // n(z) lives.
  //
  // So first find the support: sample n(z) on a fine uniform grid
  // (4096 points) across the bin's Limber lens range, record the
  // maximum, and walk inward from both ends until n(z) first exceeds
  // 1e-8 of that maximum. Those two crossing points become
  // zsupport[bin], and the NZ-point uniform z grid is laid between
  // them.
  //
  // The same sweep fills nz_weight = n/max(n) + 1e-10 on that grid:
  // the weight that tells the SVD which redshifts matter (see the
  // header).
  // -------------------------------------------------------------------------
  for (int bin=0; bin<nbins; bin++) {
    const double z_lo_lim = 1.0/amax_lens(bin) - 1.0;
    const double z_hi_lim = 1.0/amin_lens(bin) - 1.0;
    const int nscan = 4096;
    double nscan_val[4096];
    const double dzs = (z_hi_lim - z_lo_lim)/((double) nscan - 1.0);
    double nmax = 0.0;
    for (int m=0; m<nscan; m++) {
      nscan_val[m] = nz_lens_photoz(z_lo_lim + m*dzs, bin);
      if (nscan_val[m] > nmax) {
        nmax = nscan_val[m];
      }
    }
    if (!(nmax > 0.0)) {
      log_fatal("n(z) of lens bin %d vanishes on its Limber range", bin);
      exit(1);
    }
    const double ncut = 1.0e-8*nmax;
    int mlo = 0;
    while (mlo < nscan - 1 && nscan_val[mlo] < ncut) {
      mlo++;
    }
    int mhi = nscan - 1;
    while (mhi > 0 && nscan_val[mhi] < ncut) {
      mhi--;
    }
    if (mhi <= mlo) {
      log_fatal("empty n(z) support of lens bin %d", bin);
      exit(1);
    }
    zsupport[bin][0] = z_lo_lim + mlo*dzs;
    zsupport[bin][1] = z_lo_lim + mhi*dzs;
    const double dz = (zsupport[bin][1] - zsupport[bin][0])/((double) NZ - 1.0);
    for (int iz=0; iz<NZ; iz++) {
      const double z = zsupport[bin][0] + iz*dz;
      zgrid[bin][iz] = z;
      // The cubic-spline n(z) reconstruction can undershoot to small
      // negative values near sharp histogram edges (dips of order
      // -1e-5 of max n happen inside real supports).
      //
      // sqrt of a negative weight is NaN, and one bad z node poisons
      // the whole SVD of its bin.
      //
      // The weight only tells the SVD which redshifts matter, and it
      // cancels in the reconstruction - so the undershoot is clamped
      // to zero before the floor is added.
      //
      // The kernels keep the raw spline, exactly as the FKEM density
      // row does.
      const double nz_at_node = nz_lens_photoz(z, bin);
      nz_weight[bin][iz] = fmax(nz_at_node, 0.0)/nmax + 1.0e-10;
    }
  }

  // the k-only normalization sqrtPg_zref (see the header comment): the
  // reference scale factor follows the FKEM pivot macro, the b1 factor
  // stays at zmean (it is multiplied back exactly in sqrtPg_kfactor)
  double apivd[MAX_SIZE_ARRAYS];
  double b1ref[MAX_SIZE_ARRAYS];
  for (int bin=0; bin<nbins; bin++) {
#ifdef COSMO2D_FKEM_PIVOT_Z0
    apivd[bin] = 1.0;
#else
    apivd[bin] = 1.0/(1.0 + zmean(bin));
#endif
    b1ref[bin] = fabs(gb1(zmean(bin), bin));
    // print the offending value: a zero means the bias never reached
    // the C side (the carma list-to-arma conversion silently zero-fills
    // sequences longer than Armadillo's 16-element preallocation - pass
    // numpy arrays, never plain lists, for > 16 bins), and a NaN means
    // the caller's bias evolution produced one
    if (!(b1ref[bin] > 0.0)) {
      log_fatal("gb1(zmean, bin = %d) = %e: sqrtPg_zref would vanish",
                bin, gb1(zmean(bin), bin));
      exit(1);
    }
  }
  #pragma omp parallel for collapse(2) schedule(static)
  for (int bin=0; bin<nbins; bin++) {
    for (int ik=0; ik<NK; ik++) {
      sqrtPg_zref[bin][ik] = b1ref[bin]*sqrt(Pdelta(kgrid[0][ik], apivd[bin]));
    }
  }

  // -------------------------------------------------------------------------
  // Fill M[ik][iz] = sqrt(w) sqrt(P_g) / zref - the dominant cost of
  // the build (nbins * NK * NZ one-loop P_g evaluations).
  //
  // Parallel over (bin, k-row): the FPT kernels depend on k alone, so
  // one interpolation per row serves the whole z column. Each
  // iteration writes its own row - thread count cannot change a bit.
  // -------------------------------------------------------------------------
  long nclamp = 0;
  #pragma omp parallel for collapse(2) schedule(static) reduction(+:nclamp)
  for (int bin=0; bin<nbins; bin++) {
    for (int ik=0; ik<NK; ik++) {
      const double lnk = lnk0 + ik*dlnkT;
      const double k = kgrid[0][ik];
      double fpt[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
      if (1 == nonlinear_bias &&
          lnk >= limbias[0] &&
          lnk <= limbias[1]) {
        const double* lb = limbias;
        const int N = FPTbias.N;
        // The templates without the sigma4 subtractions of the Limber gg
        // integrand: this factorizes P_g - P_inf, where P_inf is the
        // constant those subtractions add (see the header comment). The
        // Limber DD term the splice subtracts uses the same unsubtracted
        // templates, and the full Limber term keeps the subtracted ones,
        // so P_inf reaches C_l through Limber - exact for a constant
        // power over the full k integral; under the IR k window
        // C_gg_kwindow_white_noise_ells supplies the finite-k repair.
        fpt[0] = interpol1d(FPTbias.tab[0], N, lb[0], lb[1], lb[2], lnk);
        fpt[1] = interpol1d(FPTbias.tab[1], N, lb[0], lb[1], lb[2], lnk);
        fpt[2] = interpol1d(FPTbias.tab[2], N, lb[0], lb[1], lb[2], lnk);
        fpt[3] = interpol1d(FPTbias.tab[3], N, lb[0], lb[1], lb[2], lnk);
        fpt[4] = interpol1d(FPTbias.tab[4], N, lb[0], lb[1], lb[2], lnk);
        fpt[5] = interpol1d(FPTbias.tab[5], N, lb[0], lb[1], lb[2], lnk);
      }
      gsl_matrix* M = svd_matrix[bin];
      const double* restrict zg = zgrid[bin];
      const double* restrict wg = nz_weight[bin];
      const double zref = sqrtPg_zref[bin][ik];
      for (int iz=0; iz<NZ; iz++) {
        const double z = zg[iz];
        const double a = 1.0/(1.0 + z);
        const double PK = Pdelta(k, a);
        const double b1 = gb1(z, bin);
        const double b1e = (1 == sel) ? b1 - gsel(bin)/3.0 : b1;
        double Pg = b1e*b1e*PK;
        if (1 == nonlinear_bias) {
          const double gf = growfac(a);
          const double g4 = gf*gf*gf*gf;
          const double b2  = gb2(z, bin);
          const double bs2 = gbs2(z, bin);
          const double b3  = gb3(z, bin);
          const double bk  = gbK(z, bin);
          Pg += g4*(b1*b2*fpt[0] + 0.25*b2*b2*fpt[1] + b1*bs2*fpt[2] +
                    0.5*b2*bs2*fpt[3] + 0.25*bs2*bs2*fpt[4] + b1*b3*fpt[5]) +
                2.0*b1*bk*k*k*PK;
        }
        // sqrt(P_g) must exist: one-loop terms can drive P_g negative at
        // high k and large |b2| (see the header comment)
        const double floorPg = 1.0e-15*b1*b1*PK;
        if (Pg < floorPg) {
          Pg = floorPg;
          nclamp++;
        }
        gsl_matrix_set(M, ik, iz, sqrt(wg[iz])*sqrt(Pg)/zref);
      }
    }
  }
  if (nclamp > 0) {
    log_debug("C_gg_lowrank_decomp_work: %ld of %d sqrt(P_g) entries clamped "
              "to the 1e-15 b1^2 Pdelta floor", nclamp, nbins*NK*NZ);
  }

  // -------------------------------------------------------------------------
  // One SVD per bin, in a parallel-for over bins.
  //
  // GSL's default error handler aborts on the spot - inside the
  // region, before any status could be read. So it is turned off
  // around the loop, failures come back as status codes, and the
  // codes are checked after the region, where log_fatal is safe.
  //
  // The handler is process-global state: while it is off, no
  // concurrent caller may rely on it - covered by the one-evaluation
  // ownership rule (C_cl_tomo_lowrank_core).
  // -------------------------------------------------------------------------
  gsl_error_handler_t* gsl_handler_saved = gsl_set_error_handler_off();
  int status[MAX_SIZE_ARRAYS];
  #pragma omp parallel for schedule(static)
  for (int bin=0; bin<nbins; bin++) {
    status[bin] = gsl_linalg_SV_decomp(svd_matrix[bin], svd_V[bin],
                                       sigma_r[bin], svd_work[bin]);
  }
  gsl_set_error_handler(gsl_handler_saved);
  for (int bin=0; bin<nbins; bin++) {
    if (0 != status[bin]) {
      log_fatal("gsl_linalg_SV_decomp failed on lens bin %d (status %d)",
                bin, status[bin]);
      exit(1);
    }
  }
  // -------------------------------------------------------------------------
  // Unpack the truncated factorization:
  //
  //   sqrtPg_kfactor[bin][r](k) = sqrtPg_zref(k) * sigma_r * U[ik][r]
  //   sqrtPg_zfactor[bin][r](z) = V[iz][r] / sqrt(nz_weight(z))
  //
  // The zref division and the sqrt(w) weighting of M both undo here, so
  // the product of the two factors reconstructs sqrt(P_g) itself: with
  // all ranks kept, exactly, on the supplied grid; truncated, the best
  // approximation in the weighted norm of the header (nz_weight and
  // the zref shape both enter it). The SVD fixes each pair (u_r, v_r)
  // only up to a common sign; the product is sign-invariant, so C_l
  // cannot depend on it.
  // -------------------------------------------------------------------------
  #pragma omp parallel for collapse(2) schedule(static)
  for (int bin=0; bin<nbins; bin++) {
    for (int r=0; r<nrank; r++) {
      const double sr = gsl_vector_get(sigma_r[bin], r);
      for (int ik=0; ik<NK; ik++) {
        sqrtPg_kfactor[bin][r][ik] =
            sqrtPg_zref[bin][ik]*sr*gsl_matrix_get(svd_matrix[bin], ik, r);
      }
      for (int iz=0; iz<NZ; iz++) {
        sqrtPg_zfactor[bin][r][iz] =
            gsl_matrix_get(svd_V[bin], iz, r)/sqrt(nz_weight[bin][iz]);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// cfftlog_ells_p2_lowrank: the thin-bin copy of cfftlog_ells_p2, used
// by both thin-bin gg cores (the low-rank engine and the FKEM twin with
// cross pairs).
//
// The mathematics, the per-(row, slot, multipole) arithmetic and
// therefore the outputs are identical to the shared engine's.
//
// What changes is the parallel layout. With narrow bins the radial rows
// (nbins in the FKEM twin, nbins*(1+nrank) in the low-rank engine) can
// reach the hundreds, and there the serial per-row loop with one small
// parallel region each wastes threads; it becomes one flattened
// worklist region per block (the scheduling banner in the body). With
// the handful of wide bins of a photometric survey the layout matters
// little either way.
//
// The shared engine stays untouched, so every other project keeps its
// exact code path. Keep the two bodies in sync when the transform
// mathematics changes.
//
// Everything else - the wavenumber grid, the Bessel kernel and its
// Gamma recurrence, the inverse FFT and its normalization, the
// thread safety, the cache invalidation and the full parameter
// list - is documented at cfftlog_ells_p2, which this copy matches
// argument for argument. The shared aliased-y fill (the y-grid
// comment below) is in both bodies; the one difference documented
// here is the per-row parallel regions becoming one flattened
// worklist region per block (the scheduling banner below).
// ---------------------------------------------------------------------------
void cfftlog_ells_p2_lowrank(
    double* const x,                        // chi grid, length Nx, from p1
    int const Nx,                           // number of chi grid points
    config* const cfg,                      // FFTLog config per component
    int const LMAX,                         // max multipole; clips ke
    double* const* const* const y,          // out: y[SIZE1][LMAX][Nx]
    double* const* const* const* const Fy,  // out: Fy[SIZE1][SIZE2][LMAX][Nx]
    fftw_complex* const* const toutfwd,     // from p1 [SIZE1*SIZE2][Nmax/2+1]
    double* const* const eta_m,             // from p1 [SIZE2][Nmax/2+1]
    int  N[][3],                            // N[j] = {N_pad, Nx, FFT size}
    int const Nmax,                         // max N[j][2] over components
    int const ks,                           // first multipole (inclusive)
    int const ke,                           // last multipole (exclusive)
    const int* const converged,             // [SIZE1]; 1 = skip row i
    const int* const* const active,         // [SIZE1][SIZE2]; NULL = all on
    int const SIZE1,                        // number of radial rows (bins)
    int const SIZE2                         // radial components (2 or 3)
  )
{
  static int cache[MAX_SIZE_ARRAYS];
  static int cached_N2[MAX_SIZE_ARRAYS]; // track N[j][2] for FFTW plan validity
  static fftw_complex** outfwd = NULL;
  static double** outbcw = NULL;
  static double complex*** gl = NULL;
  static fftw_plan* planb = NULL;
  static double* base_j = NULL;
  static double pfac[] = {0.99999999999980993227684700473478,
                           676.520368121885098567009190444019,
                          -1259.13921672240287047156078755283,
                           771.3234287776530788486528258894,
                          -176.61502916214059906584551354,
                           12.507343278686904814458936853,
                          -0.13857109526572011689554707,
                           9.984369578019570859563e-6,
                           1.50563273514931155834e-7};

  if (SIZE1 < 1 || SIZE2 < 1) {
    log_fatal("SIZE1 and SIZE2 must be >= 1"); exit(1);
  }

  const int kmax = (ke < LMAX) ? ke : LMAX;
  const int BLOCK = ke - ks;
  #ifdef _OPENMP
  const int NTHREADS = omp_get_max_threads();
  #else
  const int NTHREADS = 1;
  #endif
  const double sqrtpi = sqrt(M_PI);
  const double ln2 = log(2.);
  const double x0   = x[0];
  const double dlnx = log(x[1]/x[0]);
  const double complex clogpi = clog(M_PI);
  const double ln2pio2 = 0.5*log(2*M_PI);

  int rebuild = (outfwd == NULL   || 
      NTHREADS != cache[0] ||
      Nmax != cache[1] || 
      BLOCK > cache[2] || 
      SIZE2 != cache[3]);
  for (int j=0; j<SIZE2 && !rebuild; j++) {
    if (cached_N2[j] != N[j][2]) rebuild = 1;
  }

  if (rebuild) 
  {
    if (gl != NULL) free((void*) gl);
    gl = (double complex***) malloc3d_complex(SIZE2, BLOCK, Nmax/2+1);
    
    if (outfwd != NULL) free((void*) outfwd);
    outfwd = (fftw_complex**) malloc2d_fftwc(NTHREADS, Nmax/2+1);
    
    if (outbcw != NULL) free((void*) outbcw);
    outbcw = (double**) malloc2d(NTHREADS, Nmax);

    if (planb != NULL) {
      for (int j=0; j<cache[3]; j++) fftw_destroy_plan(planb[j]);
      free(planb);
    }
    planb = (fftw_plan*) malloc(sizeof(fftw_plan)*SIZE2);
    for(int j=0; j<SIZE2; j++) {
      planb[j] = fftw_plan_dft_c2r_1d(N[j][2],
                                      outfwd[0], 
                                      outbcw[0], 
                                      FFTW_ESTIMATE);
    }

    if (base_j != NULL) free((void*) base_j);
    base_j = (double*) malloc(sizeof(double) * SIZE2);

    cache[0] = NTHREADS;
    cache[1] = Nmax;
    cache[2] = BLOCK; 
    cache[3] = SIZE2;
    for (int j=0; j<SIZE2; j++) {
      cached_N2[j] = N[j][2];
    }
  }

  for(int j=0; j<SIZE2; j++) {
    base_j[j] = x0 / exp(2 * N[j][0] * dlnx); // x depends on cosmo (chi_min/max)
  }

  // Output wavenumber grid, log-spaced like x but reversed relative
  // to it: y[i][k][q] = (k+1)/x[Nx-1-q], so q runs from (k+1)/x_max
  // up to (k+1)/x_min.
  //
  // The FFTLog convolution naturally produces the transform on this
  // reciprocal grid; (k+1) rescales it per multipole.
  //
  // The grid depends only on (k, q), never on the row i: every row
  // holds the same numbers. A caller may therefore alias every y[i]
  // to one shared row table instead of storing SIZE1 identical
  // copies.
  //
  // Both thin-bin gg cores do exactly that: with many rows the distinct
  // copies would multiply one table by the row count, and every copy
  // would be a duplicate write.
  //
  // The aliasing is detected by pointer identity of the first two
  // rows, and the shared table is then filled once, through row 0, so
  // no two threads ever write the same entry.
  //
  // Only two layouts are supported - every row aliased to row 0's
  // table, or every row distinct - so the y[1] == y[0] test decides
  // completely. A partially aliased y would be a caller bug this
  // guard cannot see.
  //
  // A caller with distinct rows has y[1] != y[0], takes
  // n_y_rows = SIZE1, and this loop is unchanged.
  const int n_y_rows = (SIZE1 > 1 && y[1] == y[0]) ? 1 : SIZE1;
  #pragma omp parallel for collapse(2) schedule(static)
  for(int i=0; i<n_y_rows; i++) {
    for(int q=0; q<Nx; q++) { // q < Nx
      for (int k=ks; k<kmax; k++) {
        y[i][k][q] = (k + 1.) / x[Nx -1 -q];
      }
    }
  } 

  for(int j=0; j<SIZE2; j++) {
    const double nu = cfg[j].nu;
    switch(cfg[j].derivative) 
    { 
      case 0: 
      {
        const int ks2 = (ks + 2 < ke) ? ks + 2 : ke;

        #pragma omp parallel for collapse(2) schedule(static)
        for (int k=ks; k<ks2; k++) {
          for(int q=0; q<N[j][2]/2+1; q++) 
          {
            const double complex z = nu + I*eta_m[j][q];
            double complex part1; // lnGamma((k+z)/2)
            {
              const double complex a = 0.5*(k + z);
              if(creal(a) < 0.5) {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((-a) + w);
                const double complex t = (-a) + 7.5;
                part1 = clogpi - clog(csin(M_PI*a)) - 
                        (ln2pio2 + ((-a) + 0.5)*clog(t) - t + clog(tmp));
              }
              else {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((a-1) + w);
                const double complex t = (a-1) + 7.5;
                part1 = ln2pio2 + ((a-1) + 0.5)*clog(t) - t + clog(tmp);
              }
            }
            double complex part2; // lnGamma((3+k-z)/2), same branches
            {
              const double complex a = 0.5*(3 + k - z);
              if(creal(a) < 0.5) {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((-a) + w);
                const double complex t = (-a) + 7.5;
                part2 = clogpi - clog(csin(M_PI*a)) - 
                        (ln2pio2 + ((-a) + 0.5)*clog(t) - t + clog(tmp));
              }
              else {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((a-1) + w);
                const double complex t = (a-1) + 7.5;
                part2 = ln2pio2 + ((a-1) + 0.5)*clog(t) - t + clog(tmp);
              }
            }
            gl[j][k-ks][q] = cexp(z*ln2 + part1 - part2); 
          }
        }
        #pragma omp parallel for schedule(static)
        for (int q = 0; q < N[j][2]/2+1; q++) {
          const double complex z = nu + I * eta_m[j][q];
          for (int k=ks+2; k < ke; k++) {
            gl[j][k-ks][q] = gl[j][k-ks-2][q] * (k-2+z) / (k + 1 - z);
          }
        }
        break;
      }
      case 1: 
      {
        const int ks2 = (ks + 2 < ke) ? ks + 2 : ke;
        #pragma omp parallel for collapse(2) schedule(static)
        for (int k = ks; k < ks2; k++) {
          for(int q=0; q<N[j][2]/2+1; q++) {
            const double complex z = nu + I*eta_m[j][q];
            double complex part1;
            {
              const double complex a = 0.5*(k + z - 1.);
              if(creal(a) < 0.5) {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((-a) + w);
                const double complex t = (-a) + 7.5;
                part1 = clogpi - clog(csin(M_PI*a)) - 
                        (ln2pio2 + ((-a) + 0.5)*clog(t) - t + clog(tmp));
              }
              else {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((a-1) + w);
                const double complex t = (a-1) + 7.5;
                part1 = ln2pio2 + ((a-1) + 0.5)*clog(t) - t + clog(tmp);
              }
            }
            double complex part2;
            {
              const double complex a = 0.5*(4 + k - z);
              if(creal(a) < 0.5) {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((-a) + w);
                const double complex t = (-a) + 7.5;
                part2 = clogpi - clog(csin(M_PI*a)) - 
                        (ln2pio2 + ((-a) + 0.5)*clog(t) - t + clog(tmp));
              }
              else {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((a-1) + w);
                const double complex t = (a-1) + 7.5;
                part2 = ln2pio2 + ((a-1) + 0.5)*clog(t) - t + clog(tmp);
              }
            }
            gl[j][k-ks][q] = -(z-1)*cexp((z-1)*ln2 + part1 - part2);
          }
        }
        #pragma omp parallel for schedule(static)
        for (int q = 0; q < N[j][2]/2+1; q++) {
          for (int k = ks + 2; k < ke; k++) {
            const double complex z = nu + I * eta_m[j][q];
            gl[j][k-ks][q] = gl[j][k-ks-2][q] * (k - 3 + z) / (k + 2 - z);
          }
        }
        break;
      }
      case 2: 
      {
        const int ks2 = (ks + 2 < ke) ? ks + 2 : ke;
        #pragma omp parallel for collapse(2) schedule(static)
        for (int k=ks; k<ks2; k++) {
          for(int q=0; q<N[j][2]/2+1; q++) {
            const double complex z = nu + I*eta_m[j][q];
            double complex part1;
            {
              const double complex a = 0.5*(k + z - 2);
              if(creal(a) < 0.5) {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((-a) + w);
                const double complex t = (-a) + 7.5;
                part1 = clogpi - clog(csin(M_PI*a)) - 
                        (ln2pio2 + ((-a) + 0.5)*clog(t) - t + clog(tmp));
              }
              else {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((a-1) + w);
                const double complex t = (a-1) + 7.5;
                part1 = ln2pio2 + ((a-1) + 0.5)*clog(t) - t + clog(tmp);
              }
            }
            double complex part2;
            {
              const double complex a = 0.5*(5 + k - z);
              if(creal(a) < 0.5) {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((-a) + w);
                const double complex t = (-a) + 7.5;
                part2 = clogpi - clog(csin(M_PI*a)) - 
                        (ln2pio2 + ((-a) + 0.5)*clog(t) - t + clog(tmp));
              }
              else {
                double complex tmp = pfac[0];
                for(int w=1; w<9; w++) tmp += pfac[w] / ((a-1) + w);
                const double complex t = (a-1) + 7.5;
                part2 = ln2pio2 + ((a-1) + 0.5)*clog(t) - t + clog(tmp);
              }
            }
            gl[j][k-ks][q] = (z-1)*(z-2)*cexp((z-2)*ln2+part1-part2);
          }
        }
        #pragma omp parallel for schedule(static)
        for (int q = 0; q < N[j][2]/2+1; q++) {
          for (int k = ks + 2; k < ke; k++) {  
            const double complex z = nu + I * eta_m[j][q];
            gl[j][k-ks][q] = gl[j][k-ks-2][q] * (k - 4 + z) / (k + 3 - z);
          }
        }
        break;
      }
      default:
      {
        log_fatal("unsupported derivative = %d", cfg[j].derivative);
        exit(1);
      }
    }
  } 
  double** x_pow_nu = (double**) malloc2d(SIZE2, Nx);
  #pragma omp parallel for collapse(2) schedule(static)
  for (int j=0; j<SIZE2; j++) {
    for (int q=0; q<Nx; q++) {
      const double xr = x[Nx - 1 - q];
      x_pow_nu[j][q] = (cfg[j].nu == 1.0) ? xr : pow(xr, cfg[j].nu);
    }
  }

  // ---- flattened transform scheduling (the lowrank specialization) ----
  //
  // The shared engine (cfftlog_ells_p2) opens one parallel region per
  // radial row. That is fine for its callers' handful of rows.
  //
  // The lowrank gg path can bring hundreds of rows per 16-multipole
  // block when the bins are narrow (many bins times many ranks):
  // thousands of tiny regions per evaluation, whose static chunks mix
  // inverse FFTs of two different lengths with skipped slots.
  // Profiles of that layout show threads parked at each region's
  // barrier, waiting behind its slowest chunk. (With the handful of
  // wide bins of a photometric survey the row count is small and this
  // rescheduling buys little - it exists for the thin-bin regime.)
  //
  // Here every (row, slot) pair that has transforms to run becomes
  // one work item first, and one parallel region per block executes
  // all (item, multipole) pairs under a dynamic schedule: a thread
  // that finishes early takes the next pair instead of idling.
  //
  // Each iteration writes only its own Fy[i][j][k] row through its
  // own per-thread FFT buffers, so the assignment of items to threads
  // cannot change a bit of the output.
  int nwork = 0; // (row, slot) pairs that run inverse FFTs
  int nzero = 0; // active-mask holes to zero-fill instead
  int* work_ij = (int*) malloc(sizeof(int)*2*SIZE1*SIZE2);
  int* zero_ij = (int*) malloc(sizeof(int)*2*SIZE1*SIZE2);
  if (NULL == work_ij || NULL == zero_ij) {
    log_fatal("array allocation failed"); exit(1);
  }
  for (int i=0; i<SIZE1; i++) {
    if (converged[i]) {
      continue;
    }
    for (int j=0; j<SIZE2; j++) {
      if (active != NULL && !active[i][j]) {
        zero_ij[2*nzero] = i;
        zero_ij[2*nzero + 1] = j;
        nzero++;
      }
      else {
        work_ij[2*nwork] = i;
        work_ij[2*nwork + 1] = j;
        nwork++;
      }
    }
  }

  // zero kernels: their block rows are zero-filled, never transformed
  // (bitwise what transforming the zero kernel would store)
  #pragma omp parallel for collapse(2) schedule(static)
  for (int w=0; w<nzero; w++) {
    for (int k=ks; k<kmax; k++) {
      const int i = zero_ij[2*w];
      const int j = zero_ij[2*w + 1];
      for (int q=0; q<Nx; q++) {
        Fy[i][j][k][q] = 0.0;
      }
    }
  }

  // The one transform region of the block (the scheduling banner
  // above). An iteration is work item w at multipole k: rotate row
  // w's forward coefficients by the base phase, apply the Bessel
  // kernel gl, inverse-FFT through this thread's own buffers, and
  // normalize the unpadded window into Fy[i][j][k].
  //
  // Every pair writes only that row, so the dynamic schedule changes
  // which thread computes a pair, never its value.
  //
  // Chunk size 1: one inverse FFT dwarfs the scheduling overhead, and
  // the pairs cost unevenly (the slots mix two FFT lengths), which is
  // the reason for self-scheduling.
  #pragma omp parallel for collapse(2) schedule(dynamic, 1)
  for (int w=0; w<nwork; w++) {
    for (int k=ks; k<kmax; k++) {
      const int i = work_ij[2*w];
      const int j = work_ij[2*w + 1];
#ifdef _OPENMP
      const int id = omp_get_thread_num(); 
#else
      const int id = 0;
#endif 
      const double lnbase = log(base_j[j] * y[i][k][0]);    
      const double delta_phase = -eta_m[j][1] * lnbase;
      double step_re, step_im;
      cosmo_sincos(delta_phase, &step_im, &step_re);
      double phasor_re = 1.0; // Phasor starts at exp(i * 0) = 1 + 0i.
      double phasor_im = 0.0; // Phasor starts at exp(i * 0) = 1 + 0i.
      for(int q=0; q<(N[j][2]/2+1); q++) {
        fftw_complex val = toutfwd[i*SIZE2+j][q];
        if (q > 0 && (q % 1024) == 0) {
          const double exact_phase = -eta_m[j][q] * lnbase;
          cosmo_sincos(exact_phase, &phasor_im, &phasor_re);
        }
        val *= phasor_re + I * phasor_im;
        const double new_re = phasor_re*step_re - phasor_im*step_im;
        const double new_im = phasor_re*step_im + phasor_im*step_re;
        phasor_re = new_re;
        phasor_im = new_im;
        val *= gl[j][k-ks][q];
        outfwd[id][q] = conj(val);
      }

      fftw_execute_dft_c2r(planb[j], outfwd[id], outbcw[id]);

      const double prefactor = 
                  sqrtpi / (4.0 * N[j][2] * pow((double)(k + 1), cfg[j].nu));
      
      double* RESTRICT Fy_ijk = Fy[i][j][k];
      const double* RESTRICT ob = outbcw[id] + N[j][0];
      const double* RESTRICT xnu = x_pow_nu[j];
      
      v4d vpre = simde_mm256_set1_pd(prefactor); // [pf | pf | pf | pf]
      
      int q = 0;
      for (; q <= Nx - 4; q += 4) {
        v4d vob  = simde_mm256_loadu_pd(ob + q);  // ob[q..q+3]
        v4d vxnu = simde_mm256_loadu_pd(xnu + q); // xnu[q..q+3]
        v4d vtmp = simde_mm256_mul_pd(vob, vpre);
        v4d vres = simde_mm256_mul_pd(vtmp, vxnu);
        simde_mm256_storeu_pd(Fy_ijk + q, vres);
      }
      for (; q < Nx; q++) { // Scalar tail
        Fy_ijk[q] = ob[q] * prefactor * xnu[q];
      }    
    }
  }
  free((void*) work_ij);
  free((void*) zero_ij);
  free((void*) x_pow_nu);
  return;
}

// ---------------------------------------------------------------------------
// Non-Limber galaxy clustering C_l with the low-rank
// density-density term: C_cl_tomo_lowrank, defined after its worker
// C_cl_tomo_lowrank_core.
//
// Structural twin of C_cl_tomo/C_cl_tomo_core (same variable names
// where the role is the same, so the diffs align); w_gg_tomo
// dispatches between the two on use_lowrank_DD_GG.
//
// What changes relative to FKEM:
//
// FKEM computes
//
//   Cl = FFT(F^2) + CLnl - CLlin,     F = density + RSD + mag rows,
//
// where the FFTLog term carries the separable linear spectrum and the
// Limber pair (CLnl - CLlin) swaps it for the full nonlinear one.
//
// For a thin lens bin the Limber terms stay wrong far past the switch
// multipole: the hand-off fails exactly where non-Limber accuracy was
// the goal.
//
// The low-rank path removes the hand-off for the DD term only:
//
//   Cl[i][l] = FFT(F^2 - F0^2)                        FKEM rows minus DD
//            + (2/pi) sum_q dlnk k^3 G^2              low-rank DD
//            + (CLnl - CLdd_nl) - (CLlin - CLdd_lin)  Limber corr.
//                                                     (content below)
//
// with F0 the density slot alone, G = sum_r sqrtPg_kfactor_r(k) * I_lr
// and I_lr the FFTLog transform of the rank-r kernel (the
// decomposition lives in C_gg_lowrank_decomp_work above).
//
// The Limber correction is not purely non-density. Besides the RSD
// and magnification rows it restores the density pieces the DD
// reference leaves over: the sigma4 constant of the subtractions
// (the CLdd tables use the unsubtracted templates; the DD branch of
// C_gg_tomo_limber_work writes out the sign) and, in the pair pass
// below, the bilinear-minus-geometric-mean density residual.
//
// The low-rank DD carries the complete one-loop P_g at every
// multipole below the cap - no Limber DD hand-off at any ell there.
//
// Why do RSD and magnification keep FKEM? The velocity field does
// not grow like the density field (the one-loop P_g says nothing
// about velocities), so pushing sqrt(P_g) through the RSD rows would
// be wrong physics. And the magnification kernel is broad - exactly
// where Limber is accurate.
//
// The redshift-space counterterm alpha_2 (has_alpha2_galaxies) is a
// linear-theory term built from the density and RSD rows, so it
// keeps FKEM too: pass 1 adds it, and the pair pass its pair form.
//
// With use_nonlinear_kaiser_GG on, pass 1 also adds the loop velocity
// terms (nl_kaiser_loop) and the subtraction template CLlin their
// Limber limit, exactly as in C_cl_tomo_core: the "linear" tables'
// content is flag-dependent (the nl_kaiser_rows note below).
//
// At high l, term 1 tends to CLlin - CLdd_lin and term 2 to CLdd_nl,
// so Cl -> CLnl up to the rank truncation: the twin's convergence
// test and Limber splice work unchanged.
//
// The nrank rank kernels of every bin ride p1/p2 as extra rows (to
// the transforms a row is just a radial kernel - nothing in them
// knows about lens bins):
//
//   row i                  (i <  nbins)  FKEM rows of bin i, slots 0/1/2
//                                        = density / RSD / magnification
//   row nbins + i*nrank+r  (r < nrank)   rank kernel r of bin i in
//                                        slot 0 (the density cfg);
//                                        slots 1,2 masked off (active)
//
// Keeping SIZE2 = 3 keeps the p1/p2 configs byte-identical to the
// FKEM gg and gs ones, so their shared static caches never rebuild.
//
// Convergence stays per lens bin: when bin i converges, its FKEM row
// and its nrank rank rows freeze together.
//
// Cache invalidation:
// the static work arrays and the decomposition factor tables rebuild
// when NULL or when (Ntable.random, nbins, nrank, lmax, SIZE1)
// change; SIZE1 adds two rows per bin when use_nonlinear_kaiser_GG is
// on, so a flip of that flag also rebuilds. The cross-pair storage
// keeps its own keys (npairs, Ntable.random, nbins, nchi, lmax), and
// an auto-only caller never allocates it. The
// contents, kernels and transforms are recomputed at every call (the
// caller caches the output instead). Three separate layers: the
// buffers persist across calls, the physical contents are recomputed
// every call, and the finished output is cached by the caller.
//
// Ownership: the OpenMP safety documented in the passes below is
// internal - each worker writes only its own rows of state this
// function owns. The shared pieces are process-global: the static
// workspaces here and in C_gg_lowrank_decomp_work, the lazily built
// kernel and power tables, the gg_kwin.per_bin flag, the GSL error
// handler, and the cross-pair stash. One outer evaluation owns them
// from entry to return; internal worker safety does not make two
// simultaneous outer evaluations safe (callers wanting concurrency
// isolate processes instead).
//
// Parameters:
//   Cl    - output [clustering_nbin][>= lowrank_DD_GG_lmax]: the
//           non-Limber C_l at the run multipoles a bin reached before
//           converging
//   LMAX  - output [clustering_nbin]: the end of the run in which the
//           bin converged (its freeze point), lowrank_DD_GG_lmax if it
//           never did
//   tol   - early-exit tolerance on |C_l / C_l^limber(P_delta) - 1|;
//           tol <= 0 disables the exit (every run is computed)
//   runs  - the runs, [2*nruns]: run r covers l = runs[2r]..runs[2r+1]-1,
//           ascending, none longer than the block of 16
//   nruns - number of runs
//   npairs - cross pairs to correct (0 = autos only)
//   pair_i - first bin of each pair [npairs]
//   pair_j - second bin of each pair [npairs]
//   Clx    - cross output [npairs][>= lowrank_DD_GG_lmax], or NULL:
//            the non-Limber correction of each pair (the cross-bin
//            section below has the contract)
//
// Returns:
//   CLnl, the Limber C_l(P_delta) at the run multipoles, indexed
//   CLnl[i][l] (static: valid until the next call)
// ---------------------------------------------------------------------------
// the cross-pair rule, quadrature nodes and Limber batch live in the
// cross-bin section further down this file; the core above them needs
// all three
static const gsl_integration_glfixed_table* gg_pair_glrule(void);

static cosmo_nodes create_cosmo_nodes_lens_pair(
    const int ni,                           // first lens bin
    const int nj,                           // second lens bin
    const gsl_integration_glfixed_table* w  // rule per panel
  );

static void C_gg_cross_tomo_limber_work(
    const cosmo_nodes* cn_all,    // nodes per pair [gg_cross_npairs]
    const double* lx,             // multipole values (length nell)
    const int nell,               // number of multipole values
    double** table,               // full model  [npairs][nell] (or NULL)
    double** table_lin,           // linear term [npairs][nell] (or NULL)
    double** table_dd,            // DD of the full model (or NULL)
    double** table_dd_lin         // DD of the linear term (or NULL)
  );

static double** C_cl_tomo_lowrank_core(
    double* const* const Cl,  // output [nbins][>= lowrank_DD_GG_lmax]
    int* const LMAX,          // output [nbins], the freeze points
    const double tol,         // early-exit tolerance
    const int* const runs,    // runs of multipoles [2*nruns]
    const int nruns,          // number of runs
    const int npairs,         // cross pairs to correct (0 = autos only)
    const int* const pair_i,  // first bin of each pair [npairs]
    const int* const pair_j,  // second bin of each pair [npairs]
    double* const* const Clx  // cross output [npairs][>= cap] (or NULL)
  )
{
  if (1 == include_HOD_GX) {
    log_fatal("use_lowrank_DD_GG = 1 requires include_HOD_GX = 0");
    exit(1);
  }
  // The cross correction shares every transform of the auto run, so it
  // rides the same block loop - but the per-bin early exit would need
  // per-pair freeze logic the Fourier caller never exercises (it runs
  // tol = 0, every multipole of every run). Refuse the combination
  // instead of half-supporting it.
  if (npairs > 0 && tol > 0) {
    log_fatal("cross pairs need tol = 0 (the Fourier path): no "
              "per-pair early-exit logic exists");
    exit(1);
  }
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static double* x = NULL;
  static double*** fx= NULL;
  // Pointer views over reused data pools
  //
  // The twin (C_cl_tomo_core) stores its transforms in plain arrays,
  //
  //   y    [SIZE1][LNL][nchi]         wavenumber grids
  //   Fy   [SIZE1][SIZE2][LNL][nchi]  transformed kernels
  //   vres [nbins][LNL][nchi]         integrands
  //
  // every row and every multipole up to the cap allocated in full.
  // With a handful of rows and a low cap, that is cheap and simple.
  //
  // This path cannot follow it: narrow bins mean many rows (nbins
  // FKEM rows plus nbins*nrank rank rows) and a high cap, and the
  // product rows x cap x chi nodes explodes. Almost none of it is
  // ever alive at once, for two reasons:
  //
  //   - a multipole's data lives only inside its own 16-multipole
  //     convergence block: p2 fills it, the passes read it, the Cl
  //     sum closes it, and no later block looks back;
  //   - the wavenumber grid y[i][k][q] = (k+1)/x[Nx-1-q] does not
  //     depend on the row i: all SIZE1 copies would hold the same
  //     numbers.
  //
  // The fix shrinks the storage to what is alive without touching the
  // pass loops or the engine. A "4D array" from malloc4d is a tree of
  // pointers, not one slab - only the last level, Fy[i][j][k], points
  // at numbers - and every access walks the tree. So the caller may
  // rewire the map from indices to storage, as long as each row an
  // access reaches holds the right numbers at that moment.
  //
  // The sketch (indexing unchanged everywhere):
  //
  //   y    - every y[i] points at one shared table y_rows[LNL][nchi];
  //          the engine detects the aliasing by pointer identity and
  //          fills the table once, through row 0;
  //
  //   Fy   - all LNL pointer slots exist, so consumers index by
  //          absolute k, but only BLOCK rows of numbers per
  //          (row, slot): each block repoints slots ks..ke-1 at the
  //          same pool rows (Fy_pool);
  //
  //   vres - same block lifetime, same rewiring (vres_pool).
  //
  // The numbers, their order and their values are untouched - only
  // the addresses changed - so the outputs are bitwise those of the
  // plain layout, at BLOCK/cap of its footprint.
  static double*** y = NULL;        // row view: y[i] == y_rows for all i
  static double** y_rows = NULL;    // shared wavenumber grid [LNL][nchi]
  static double**** Fy = NULL;      // view [SIZE1][SIZE2][LNL] -> pool rows
  static double**** Fy_pool = NULL; // data [SIZE1][SIZE2][BLOCK][nchi]
  static double*** vres = NULL;     // view [nbins][LNL] -> pool rows
  static double*** vres_pool = NULL;// data [nbins][BLOCK][nchi]
  static double*** CL4 = NULL; // [4][nbins][LNL]: the four Limber
                               // tables of the combination - full,
                               // separable linear, and the DD part of
                               // each (aliases defined after the
                               // rebuild guards)
  // the cross-pair machinery, allocated only when npairs > 0:
  // G_block keeps every bin's rank sum of the block, because a pair
  // multiplies two bins' sums, so they must outlive the bin loop (the
  // auto pass squares the same storage); vresx_pool holds the pair
  // integrands; CLx4 the four pair Limber tables
  static double*** G_block = NULL;   // [nbins][BLOCK][nchi]
  static double*** vresx_pool = NULL;// [npairs][BLOCK][nchi]
  static double*** CLx4 = NULL;      // [4][npairs][LNL]: the pair
                                     // twin of CL4, same four tables
  static double* lx = NULL;
  static config cfg[3];
  // the decomposition factor tables (filled by C_gg_lowrank_decomp_work
  // at every call; statics so the GSL workspaces behind them persist)
  static double*** sqrtPg_kfactor = NULL; // [nbins][nrank][NK]
  static double*** sqrtPg_zfactor = NULL; // [nbins][nrank][GG_LOWRANK_NZ]
  static double** zsupport = NULL;        // [nbins][2]

  const int nbins = redshift.clustering_nbin;
  const int nchi  = Ntable.NL_Nchi;
  const int nrank = lowrank_DD_GG_nrank;
  const int LNL   = lowrank_DD_GG_lmax; // the path's own cap (see the setter)
  // NK = number of ln k nodes of the sqrt(P_g) decomposition: the k
  // axis of the sqrtPg_kfactor tables, the row count of every per-bin
  // SVD matrix, and the grid the rank assembly (pass 2 below)
  // interpolates.
  //
  // It is nchi with the nonlimber accuracy boost divided back out
  // (Ntable.NL_Nchi_boost, already multiplied into nchi).
  //
  // Why divide it out? That boost exists to refine the FFTLog chi
  // grid that samples narrow radial kernels. sqrt(P_g(k, z)) is
  // smooth in ln k, so the decomposition gains nothing from riding
  // the refinement - while the SVD cost grows linearly with NK,
  // enough to dominate the whole evaluation at large boosts.
  //
  // What remains is NK = baseline x global accuracy boost: identical
  // to nchi when no nonlimber boost is set.
  const int NK = (int) ceil(((double) nchi)/Ntable.NL_Nchi_boost);
  // The nonlinear Kaiser rows (nl_kaiser_rows) after the rank rows: bin
  // i's D^2 row is NLK0 + i, its D^3 row NLK0 + nbins + i; they need the
  // RSD row, so they follow its gate. They stay outside the SVD: the
  // decomposition exists for the one-loop density spectrum, whose
  // scale-dependent growth does not separate, while the loop velocity
  // spectra are exactly separable (fixed k-templates times powers of D
  // per leg), so they ride plain FFTLog rows and inherit none of the
  // geometric-mean unequal-time convention of the rank rows.
  const int nlk = (1 == use_nonlinear_kaiser_GG &&
                   1 == include_RSD_GG) ? 1 : 0;
  const int NLK0 = nbins + nbins*nrank;
  // FKEM rows + rank rows (+ the loop rows)
  const int SIZE1 = (1 == nlk) ? NLK0 + 2*nbins : NLK0;
  const int SIZE2 = 3; // always 3 (see the header comment): the mag slot
                       // is masked off per row instead of dropped, so the
                       // p1/p2 plan caches never rebuild on a bmag flip
  const int BLOCK = 16; // multipoles per convergence block: the k extent
                        // of the Fy/vres pools, and the largest run the
                        // caller may pass (validated below)

  if (NULL == x ||
      NULL == y ||
      NULL == Fy ||
      NULL == fx ||
      fdiff2(cache[0], Ntable.random) ||
      cache[1] != (uint64_t) nbins ||
      cache[2] != (uint64_t) nrank ||
      cache[3] != (uint64_t) LNL ||
      cache[9] != (uint64_t) SIZE1)
  {
    if (x != NULL) free((void*) x);
    x =  (double*) malloc1d(nchi);

    // ---- y: one shared wavenumber table behind SIZE1 aliased rows ----
    // The engine writes the row-independent grid once (it detects the
    // aliasing by pointer identity; see the y fill in
    // cfftlog_ells_p2_lowrank) and the pass loops read y[i][k] through
    // any row alias.
    if (y_rows != NULL) free((void*) y_rows);
    y_rows = (double**) malloc2d(LNL, nchi);
    if (y != NULL) free((void*) y);
    y = (double***) malloc(sizeof(double**) * SIZE1);
    if (NULL == y) {
      log_fatal("array allocation failed"); exit(1);
    }
    for (int i=0; i<SIZE1; i++) {
      y[i] = y_rows;
    }

    // ---- Fy: absolute-k pointer view over the per-block data pool ----
    // The view (malloc3d_ptr) holds pointer levels only, no data: the
    // k slots are rewired to Fy_pool rows before every block's p2
    // call, so freeing the view is one free and never touches the
    // pool.
    if (Fy_pool != NULL) free((void*) Fy_pool);
    Fy_pool = (double****) malloc4d(SIZE1, SIZE2, BLOCK, nchi);
    if (Fy != NULL) free((void*) Fy);
    Fy = (double****) malloc3d_ptr(SIZE1, SIZE2, LNL);

    if (fx != NULL) free((void*) fx);
    fx = (double***) malloc3d(SIZE1, SIZE2, nchi);

    // ---- vres: the same view-over-pool construction as Fy ----
    if (vres_pool != NULL) free((void*) vres_pool);
    vres_pool = (double***) malloc3d(nbins, BLOCK, nchi);
    if (vres != NULL) free((void*) vres);
    vres = (double***) malloc2d_ptr(nbins, LNL);
    if (CL4 != NULL) free((void*) CL4);
    CL4 = (double***) malloc3d(4, nbins, LNL);
    if (lx != NULL) free((void*) lx);
    lx = (double*) malloc1d(LNL);
    if (sqrtPg_kfactor != NULL) free((void*) sqrtPg_kfactor);
    sqrtPg_kfactor = (double***) malloc3d(nbins, nrank, NK);
    if (sqrtPg_zfactor != NULL) free((void*) sqrtPg_zfactor);
    sqrtPg_zfactor = (double***) malloc3d(nbins, nrank, GG_LOWRANK_NZ);
    if (zsupport != NULL) free((void*) zsupport);
    zsupport = (double**) malloc2d(nbins, 2);
    // The same three configurations as C_cl_tomo and C_gs_tomo, so
    // the shared p1 caches never rebuild when those engines and this
    // one alternate; the p2 twin below keeps its own static caches,
    // which the fixed SIZE2 = 3 keeps equally stable (the N_pad
    // scaling note lives in C_cl_tomo_core). The rank rows ride slot
    // 0: a rank kernel is smooth and compactly supported like a
    // density kernel, so the density transform is the right one for
    // it.
    cfg[0].nu = 1.;
    cfg[0].c_window_width = 0.25;
    cfg[0].derivative = 0;
    cfg[0].N_pad = (long) ceil(200.0*nchi/512.0);
    // RSD
    cfg[1].nu = 1.01;
    cfg[1].c_window_width = 0.25;
    cfg[1].derivative = 2;
    cfg[1].N_pad = (long) ceil(500.0*nchi/512.0);
    // MAG
    cfg[2].nu = 1.;
    cfg[2].c_window_width = 0.25;
    cfg[2].derivative = 0;
    cfg[2].N_pad = (long) ceil(500.0*nchi/512.0);
    cache[0] = Ntable.random;
    cache[1] = (uint64_t) nbins;
    cache[2] = (uint64_t) nrank;
    cache[3] = (uint64_t) LNL;
    cache[9] = (uint64_t) SIZE1;
  }

  // ---- the cross-pair storage, rebuilt when any of its sizes changes ----
  // (its own cache slots: an auto-only caller never allocates any of it)
  //
  // Every size the three allocations use is a key: npairs, nbins, nchi
  // and LNL. set_lowrank_DD_GG does not bump Ntable.random, so a cap
  // raised in one process (a notebook rerun at a larger lmax) must be
  // caught here, or CLx4 keeps rows of the old length.
  if (npairs > 0 &&
      (NULL == G_block ||
       cache[4] != (uint64_t) npairs ||
       fdiff2(cache[5], Ntable.random) ||
       cache[6] != (uint64_t) nbins ||
       cache[7] != (uint64_t) nchi ||
       cache[8] != (uint64_t) LNL))
  {
    if (G_block != NULL) free((void*) G_block);
    G_block = (double***) malloc3d(nbins, BLOCK, nchi);
    if (vresx_pool != NULL) free((void*) vresx_pool);
    vresx_pool = (double***) malloc3d(npairs, BLOCK, nchi);
    if (CLx4 != NULL) free((void*) CLx4);
    CLx4 = (double***) malloc3d(4, npairs, LNL);
    cache[4] = (uint64_t) npairs;
    cache[5] = Ntable.random;
    cache[6] = (uint64_t) nbins;
    cache[7] = (uint64_t) nchi;
    cache[8] = (uint64_t) LNL;
  }
  // readable names for the grouped Limber tables
  double** const CLnl     = CL4[0]; // full model
  double** const CLlin    = CL4[1]; // the subtraction template: separable
                                    // linear base plus enabled extras
                                    // (C_gg_tomo_limber_work's ledger)
  double** const CLdd_nl  = CL4[2]; // DD reference of the full model
  double** const CLdd_lin = CL4[3]; // DD reference of the linear model
  double** const CLnlx     = (npairs > 0) ? CLx4[0] : NULL;
  double** const CLlinx    = (npairs > 0) ? CLx4[1] : NULL;
  double** const CLdd_nlx  = (npairs > 0) ? CLx4[2] : NULL;
  double** const CLdd_linx = (npairs > 0) ? CLx4[3] : NULL;

  // The chi grid in Mpc, as in C_cl_tomo_core (the units note lives
  // there). A local dictionary for this core, with L = c/H0 in Mpc
  // (real_coverH0):
  //
  //   x       physical comoving distance in Mpc (the FFTLog grid)
  //   chi     x/L, the internal dimensionless distance
  //   y, ty   wavenumbers in 1/Mpc (the transforms' reciprocal grid)
  //   k1cH0   y*L, the internal dimensionless wavenumber
  //
  // The power readers return P/L^3, so a product like k1cH0^3 * P is
  // dimensionless, as C_l must be. The logarithmic grids carry the
  // measures: dchi = chi dlnchi puts one factor of distance into each
  // radial kernel, and k^2 dk = k^3 dlnk gives the k^3 of the final
  // sums. The integer loop variable k below labels the multipole,
  // never a wavenumber.
  const double real_coverH0 = cosmology.coverH0/cosmology.h0;
  const double chi_min = chi(1./(1.0 + 0.002))*real_coverH0; // Mpc
  const double chi_max =
    chi(1./(1.0 + Ntable.NL_zmax))*real_coverH0; // Mpc
  const double dlnchi  = log(chi_max/chi_min) / ((double) nchi - 1.0);
  const double dlnk    = dlnchi;

  // Warm the lazily built static tables (a_chi, growfac_all, hoverh0,
  // the n(z) splines, W_mag, the bias and power readers) with one
  // serial call each: the kernel fill below calls them inside a
  // parallel region, and a first call there would race on the table
  // build.
  { // INIT: make sure static init variables inside the funcs are defined
    const double chi = chi_min/real_coverH0;
    const double a   = a_chi(chi);
    const double z   = 1. / a - 1.;
    const double fK = chi;
    (void) growfac_all(a);
    (void) hoverh0(a);
    for (int i=0; i<nbins; i++) {
      (void) nz_lens_photoz(z,i);
      (void) W_mag(a,fK,i);
      (void) gb1(z,i);
    }
    (void) gbmag(0.,0); (void) p_lin(0.1, 1.0);
    if (1 == nlk) {
      get_FPT_kaiser();
    }
  }

  // the runs, validated before they index lx and the pools
  for (int r=0; r<nruns; r++) {
    if (runs[2*r] < 0 ||
        runs[2*r+1] > LNL ||
        runs[2*r+1] <= runs[2*r] ||
        runs[2*r+1] - runs[2*r] > BLOCK ||
        (r > 0 && runs[2*r] < runs[2*r-1])) {
      log_fatal("bad multipole run %d: [%d, %d)", r, runs[2*r], runs[2*r+1]);
      exit(1);
    }
  }

  // Limber terms at the multipoles of the runs, batched in one pass:
  // the two FKEM terms and the DD part of each, from the four-output
  // batch engine C_gg_tomo_limber_nl_lin_dd_nointerp_ells.
  //
  // All four share the nodes, the radial weights and the RSD kernel.
  // That is deliberate: the four-term combination below cancels at
  // high l only if the DD terms come from the same quadrature, mask
  // and summation order as the full ones.
  //
  // Indexed CLnl[i][l] etc. (entries of other l are not written).
  int nlx = 0;
  for (int r=0; r<nruns; r++) {
    for (int l=runs[2*r]; l<runs[2*r+1]; l++) {
      lx[nlx++] = (double) l;
    }
  }
  {
    double*** t4 = (double***) malloc3d(4, nbins, nlx);
    // the bin's step, as the FFTLog sum (gg_kwin); per_bin is global
    // state the one running evaluation owns (the ownership note above)
    gg_kwin.per_bin = 1;
    C_gg_tomo_limber_nl_lin_dd_nointerp_ells(lx, nlx, nbins,
                                             t4[0], t4[1], t4[2], t4[3]);
    gg_kwin.per_bin = 0;
    for (int i=0; i<nbins; i++) {
      for (int m=0; m<nlx; m++) {
        const int l = (int) lx[m];
        CLnl[i][l]     = t4[0][i][m];
        CLlin[i][l]    = t4[1][i][m];
        CLdd_nl[i][l]  = t4[2][i][m];
        CLdd_lin[i][l] = t4[3][i][m];
      }
    }
    free((void*) t4);
  }

  // ---- the same four Limber terms for every cross pair ----
  // From the pair batch (C_gg_cross_tomo_limber_work): the pair twin
  // of the auto batch above, on panel nodes over each pair's union
  // support.
  //
  // Its separable-linear pivot is the pair midpoint pivot. The FFTLog
  // cross term below must use the same one, or the pair's four-term
  // combination stops cancelling at high l (the same consistency rule
  // the auto terms obey per bin).
  if (npairs > 0) {
    // the pair panels' Gauss-Legendre rule (gg_pair_glrule: cached,
    // owned there, never freed here)
    const gsl_integration_glfixed_table* w = gg_pair_glrule();
    cosmo_nodes* cnx = (cosmo_nodes*) malloc(sizeof(cosmo_nodes)*npairs);
    if (NULL == cnx) {
      log_fatal("array allocation failed");
      exit(1);
    }
    for (int n=0; n<npairs; n++) {
      cnx[n] = create_cosmo_nodes_lens_pair(pair_i[n], pair_j[n], w);
    }
    double*** t4x = (double***) malloc3d(4, npairs, nlx);
    gg_kwin.per_bin = 1; // the pair's step, as the FFTLog sum (gg_kwin)
    C_gg_cross_tomo_limber_work(cnx, lx, nlx,
                                t4x[0], t4x[1], t4x[2], t4x[3]);
    gg_kwin.per_bin = 0;
    for (int n=0; n<npairs; n++) {
      for (int m=0; m<nlx; m++) {
        const int l = (int) lx[m];
        CLnlx[n][l]     = t4x[0][n][m];
        CLlinx[n][l]    = t4x[1][n][m];
        CLdd_nlx[n][l]  = t4x[2][n][m];
        CLdd_linx[n][l] = t4x[3][n][m];
      }
    }
    free((void*) t4x);
    for (int n=0; n<npairs; n++) {
      free_cosmo_nodes(&cnx[n]);
    }
    free(cnx);
  }

  // The decomposition of sqrt(P_g) per lens bin: after the Limber
  // block (whose warm-up leaves the FPT one-loop tables current) and
  // before the kernel fill that consumes sqrtPg_zfactor.
  //
  // The ln k grid is derived from the chi grid and the cap, so every
  // assembly query k = (l+1)/chi, l+1 in [1, LNL], chi in
  // [chi_min, chi_max] (internal units), is interior to the factor
  // tables - no extrapolation by construction.
  const double chi_min_cH0 = chi_min/real_coverH0;
  const double chi_max_cH0 = chi_max/real_coverH0;
  const double lnkT0 = log(0.5/chi_max_cH0);
  const double lnkT1 = log(((double) LNL + 1.0)/chi_min_cH0);
  const double dlnkT = (lnkT1 - lnkT0)/((double) NK - 1.0);
  C_gg_lowrank_decomp_work(nrank, NK, lnkT0, dlnkT,
                           sqrtPg_kfactor, sqrtPg_zfactor, zsupport);

  double zlo[nbins]; // Limber lens range (see the C_cl_tomo header)
  double zhi[nbins];
  for (int i=0; i<nbins; i++) {
    zlo[i] = 1./amax_lens(i) - 1.;
    zhi[i] = 1./amin_lens(i) - 1.;
  }
  // The RSD slot follows the gate of the Limber terms it is paired with,
  // as in C_cl_tomo_core (an RSD row the Limber terms lack would not
  // cancel at high l). HOD is refused above.
  const int rsd = (1 == include_RSD_GG) ? 1 : 0;
  // the redshift-space counterterm and each bin's alpha_2
  // (has_alpha2_galaxies); it rides the FKEM rows, as the RSD terms do
  const int alpha2 = has_alpha2_galaxies();
  double alpha2_bin[nbins];
  for (int i=0; i<nbins; i++) {
    alpha2_bin[i] = (1 == alpha2) ? galpha2(i) : 0.0;
  }
  // the selection term and each bin's A_sel (has_selection_galaxies)
  const int sel = has_selection_galaxies();
  double sel_bin[nbins];
  for (int i=0; i<nbins; i++) {
    sel_bin[i] = (1 == sel) ? gsel(i) : 0.0;
  }

  // The FFTLog inputs: every radial kernel sampled on the log-spaced
  // chi grid. One iteration owns one chi node j, so the background
  // quantities (a, z, H(a)/H0, the growth D and f) are computed once
  // and shared by every bin at that node.
  //
  // The FKEM rows take the same kernels as C_cl_tomo_core - density
  // chi n(z) (H/H0) D b1, RSD, magnification; forms and units are
  // documented there. The rank rows take the sqrtPg_zfactor kernels
  // explained below.
  //
  // Each node writes only its own fx[.][.][j] entries, so the
  // parallel fill is deterministic at any thread count.
  #pragma omp parallel for schedule(static)
  for (int j=0; j<nchi; j++) {
    x[j] = chi_min * exp(dlnchi * j);
    const double chi = x[j]/real_coverH0;
    const double a   = a_chi(chi);
    const double z   = 1. / a - 1.;
    const double hoverh0_a = hoverh0(a);
    const double fK = chi;
    struct growths growfac_a = growfac_all(a);
    const double D = growfac_a.D;
    const double f = growfac_a.f;
    for (int i=0; i<nbins; i++) {
      if (z < zlo[i] || z > zhi[i]) {
        fx[i][0][j] = 0.;
        fx[i][1][j] = 0.;
        fx[i][2][j] = 0.;
      }
      else {
        const double pf = nz_lens_photoz(z,i);
        const double WM = W_mag(a, fK, i);
        if (1 == sel) {
          // the selection term (has_selection_galaxies): b1 - A_sel/3 in
          // the density row, f + A_sel in the RSD row
          fx[i][0][j] =  chi*pf*D*hoverh0_a*(gb1(z,i) - sel_bin[i]/3.0);
          fx[i][1][j] = -chi*pf*D*hoverh0_a*(f + sel_bin[i]);
        }
        else {
          fx[i][0][j] =  chi*pf*D*hoverh0_a*gb1(z,i);
          fx[i][1][j] = (1 == rsd) ? -chi*pf*D*hoverh0_a*f : 0.0;
        }
        fx[i][2][j] = (WM/fK/(real_coverH0*real_coverH0))*D; // [Mpc^-2]
      }
      if (1 == nlk) {
        nl_kaiser_rows(fx, i, NLK0 + i, NLK0 + nbins + i, j, D);
      }
    }
    // The rank rows: kernel chi * n(z) * (H/H0) * sqrtPg_zfactor_r(z)
    // in slot 0, zero outside the n(z) support the decomposition was
    // built on.
    //
    // No growth factor D and no bias gb1 here: every bit of the DD
    // term's z-dependence - growth, bias evolution, nonlinear
    // evolution, the one-loop terms - already lives inside
    // sqrtPg_zfactor (that is what the SVD factorized). Multiplying
    // either in would double count it.
    //
    // Slots 1 and 2 are dead (masked off below); they are zeroed once
    // here so no code path can ever read garbage from them.
    for (int i=0; i<nbins; i++) {
      const int row0 = nbins + i*nrank;
      if (z < zsupport[i][0] || z > zsupport[i][1]) {
        for (int rr=0; rr<nrank; rr++) {
          fx[row0 + rr][0][j] = 0.0;
          fx[row0 + rr][1][j] = 0.0;
          fx[row0 + rr][2][j] = 0.0;
        }
      }
      else {
        const double pf = nz_lens_photoz(z,i);
        const double dzf = (zsupport[i][1] - zsupport[i][0]) /
                           ((double) GG_LOWRANK_NZ - 1.0);
        for (int rr=0; rr<nrank; rr++) {
          fx[row0 + rr][0][j] = chi*pf*hoverh0_a*
              interpol1d(sqrtPg_zfactor[i][rr], GG_LOWRANK_NZ,
                         zsupport[i][0], zsupport[i][1], dzf, z);
          fx[row0 + rr][1][j] = 0.0;
          fx[row0 + rr][2][j] = 0.0;
        }
      }
    }
  }

  int is_bmag_zero = 1;
  for (int i=0; i<nbins; i++) {
    if (fabs(gbmag(0.,i)) > 1.e-12) {
      is_bmag_zero = 0;
    }
  }

  int Nmax = 0;
  int N[SIZE2][3];
  for(int j=0; j<SIZE2; j++) {
    N[j][0] = cfg[j].N_pad;
    N[j][1] = nchi;
    // FFT-friendly even size (only prime factors 2, 3, 5, 7); the
    // derivation lives in C_cl_tomo_core. Reject a length beyond
    // INT_MAX instead of truncating it in the int slot N[j][2]
    long raw = 2L*N[j][0] + N[j][1];
    long nfft = next_even_fft_size_radix7(raw);
    if (nfft > INT_MAX) {
      log_fatal("C_cl_tomo_lowrank_core: even FFT length %ld exceeds "
                "INT_MAX", nfft);
      exit(1);
    }
    N[j][2] = (int) nfft;
    if (N[j][2] > Nmax)
      Nmax = N[j][2];
  }

  // Per-(row, slot) activity mask (the C_gs_tomo_core idiom).
  //
  // FKEM rows: density always; RSD only when the gate is on;
  // magnification only when some bmag is nonzero. Rank rows: slot 0
  // alone.
  //
  // Why a mask and not a smaller SIZE2? C_cl_tomo drops the mag slot
  // (SIZE2 = 2), which rebuilds the p1/p2 plan caches on every switch
  // against the gs core's SIZE2 = 3. The mask keeps SIZE2 fixed and
  // avoids both rebuilds.
  //
  // An inactive slot skips its transforms and zero-fills its Fy,
  // bitwise what transforming its zero kernel would produce.
  int** active = (int**) malloc2d_int(SIZE1, SIZE2);
  for (int i=0; i<nbins; i++) {
    active[i][0] = 1;
    active[i][1] = (1 == rsd) ? 1 : 0;
    active[i][2] = (0 == is_bmag_zero) ? 1 : 0;
  }
  for (int i=0; i<nbins; i++) {
    for (int rr=0; rr<nrank; rr++) {
      active[nbins + i*nrank + rr][0] = 1;
      active[nbins + i*nrank + rr][1] = 0;
      active[nbins + i*nrank + rr][2] = 0;
    }
  }
  // the loop rows: density and RSD slots, no magnification
  for (int i=NLK0; i<SIZE1; i++) {
    active[i][0] = 1;
    active[i][1] = 1;
    active[i][2] = 0;
  }

  fftw_complex** toutfwd =
      (fftw_complex**) malloc2d_fftwc(SIZE1*SIZE2, Nmax/2+1);

  double** eta_m = (double**) malloc2d(SIZE2, Nmax/2+1);

  // FKEM pivot per lens bin, as in C_cl_tomo (see the note there);
  // COSMO2D_FKEM_PIVOT_Z0 selects the z = 0 anchor instead - the same
  // macro also moves the decomposition's sqrtPg_zref baseline, so the
  // two anchors stay consistent under one build flag.
  double apiv[nbins];
  double invgf2piv[nbins];
  for (int i=0; i<nbins; i++) {
#ifdef COSMO2D_FKEM_PIVOT_Z0
    apiv[i] = 1.0;
#else
    apiv[i] = 1.0/(1.0 + zmean(i));
#endif
    const double gfp = growfac(apiv[i]);
    invgf2piv[i] = 1.0/(gfp*gfp);
  }

  // The pair pivot of the cross FFTLog term: the midpoint of the two
  // bins' mean redshifts - the same formula
  // C_gg_cross_tomo_limber_work uses for its separable-linear term.
  // The four-term combination cancels at high l only when both sides
  // share one pivot (keep the two formulas in step).
  double apivx[(npairs > 0) ? npairs : 1];
  double invgf2x[(npairs > 0) ? npairs : 1];
  for (int n=0; n<npairs; n++) {
#ifdef COSMO2D_FKEM_PIVOT_Z0
    apivx[n] = 1.0;
#else
    apivx[n] = 1.0/(1.0 + 0.5*(zmean(pair_i[n]) + zmean(pair_j[n])));
#endif
    const double gfp = growfac(apivx[n]);
    invgf2x[n] = 1.0/(gfp*gfp);
  }

  cfftlog_ells_p1((double* const) x,
                  (double* const* const* const) fx,
                  nchi,
                  cfg,
                  (fftw_complex* const* const) toutfwd,
                  (double* const* const) eta_m,
                  N,
                  Nmax,
                  (const int* const* const) active,
                  SIZE1,
                  SIZE2);

  // Scratch for the rank sum G(k_q) of pass 2 below.
  //
  // Each multipole accumulates its G over the ranks before squaring,
  // so it needs a full row of chi nodes as a running sum. Threads
  // work on different multipoles at the same time: give each thread
  // its own row (GQ[its thread id]) and no write can race, with no
  // reduction needed.
  //
  // (With cross pairs the sums move to G_block instead - every bin's
  // G must survive the bin loop so a pair can multiply two of them -
  // and GQ goes unused; pass 2 picks the storage.)
  double** GQ = (double**) malloc2d(omp_get_max_threads(), nchi);

  // ln k at the chi nodes of each multipole in the current block.
  //
  // Pass 2 interpolates the k-factor tables, which live on a uniform
  // ln k grid, so it needs ln k at every (multipole, chi node). The
  // wavenumber grid y[i][k][q] = (k+1)/x[Nx-1-q] does not depend on
  // the bin - so neither does its logarithm. Taking the logs inside
  // the bin loop would recompute identical values once per bin; this
  // table takes them once per block instead.
  double** lnk_block = (double**) malloc2d(BLOCK, nchi);
  // the loop templates of a block [4][BLOCK][nchi] (nonlinear Kaiser)
  double*** tmpl = (1 == nlk) ? (double***) malloc3d(4, BLOCK, nchi) : NULL;
  int converged[nbins]; // per lens bin
  int row_done[SIZE1];  // per radial row: a bin freezes all its rows
  for (int i=0; i<nbins; i++) {
    converged[i] = 0;
    LMAX[i] = LNL;
  }
  int all_done = 0;

  for (int r=0; r<nruns && !all_done; r++)
  {
    const int ks = runs[2*r];
    const int ke = runs[2*r+1];

    // the bin-to-rows duty (C_gs_tomo_core's row_done, with
    // bin -> {FKEM row i, rank rows nbins + i*nrank + 0..nrank-1} in
    // place of pair -> {lens row, source row}): p2 skips per row, and a
    // converged bin must freeze its rank rows with it or they would be
    // transformed for nothing
    for (int i=0; i<SIZE1; i++) {
      row_done[i] = 1;
    }
    for (int i=0; i<nbins; i++) {
      if (!converged[i]) {
        row_done[i] = 0;
        for (int rr=0; rr<nrank; rr++) {
          row_done[nbins + i*nrank + rr] = 0;
        }
        if (1 == nlk) {
          row_done[NLK0 + i] = 0;
          row_done[NLK0 + nbins + i] = 0;
        }
      }
    }

    // Point this block's absolute-k view slots into the reused pools:
    // p2 then writes Fy[i][j][k] (k in [ks, ke)) into pool row k - ks,
    // and pass 1/2 below read the same pointers. Slots of other
    // multipoles keep the pointers of earlier blocks, which nothing
    // reads: every consumer loop in this function is bounded to
    // [ks, ke).
    for (int i=0; i<SIZE1; i++) {
      for (int j=0; j<SIZE2; j++) {
        for (int k=ks; k<ke; k++) {
          Fy[i][j][k] = Fy_pool[i][j][k - ks];
        }
      }
    }
    for (int i=0; i<nbins; i++) {
      for (int k=ks; k<ke; k++) {
        vres[i][k] = vres_pool[i][k - ks];
      }
    }

    cfftlog_ells_p2_lowrank((double* const) x,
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
                     SIZE1,
                     SIZE2);

    // ln k at this block's chi nodes, once per block (see lnk_block).
    // p2 has just filled the shared wavenumber rows y_rows[k] of this
    // block; real_coverH0 rescales them from 1/Mpc to the internal
    // H0/c units of the decomposition's ln k axis.
    #pragma omp parallel for schedule(static)
    for (int k=ks; k<ke; k++) {
      double* restrict lnk_row = lnk_block[k - ks];
      const double* restrict ty = y_rows[k];
      for (int q=0; q<nchi; q++) {
        lnk_row[q] = log(ty[q]*real_coverH0);
      }
    }
    if (1 == nlk) {
      nl_kaiser_templates_block(y_rows, ks, ke, nchi, real_coverH0, tmpl);
    }

    for (int i=0; i<nbins; i++) {
      if (converged[i] || ks >= LMAX[i]) continue;
      const int kk = (ke < LMAX[i]) ? ke : LMAX[i];

      // Pass 1 - the FKEM rows minus their own DD: F is the full FKEM
      // integrand (density + RSD + magnification, as in
      // C_cl_tomo_core) and F0 the density slot alone.
      //
      // F^2 - F0^2 keeps exactly the terms that involve RSD or
      // magnification, riding the separable linear spectrum as FKEM's
      // do. (With bmag = 0 the mag slot is inactive and p2
      // zero-filled Fy[i][2]: the unconditional read is zeros.)
      #pragma omp parallel for collapse(2) schedule(static)
      for (int k=ks; k<kk; k++) {
        for (int q=0; q<nchi; q++) {
          const double ell_prefactor = k * (k + 1.);
          const double ty    = y[i][k][q];
          const double k1cH0 = ty*real_coverH0;
          // bmag is per-bin only (BMAG_PER_BIN is the one supported
          // model, and gbmag ignores its z argument there), so the
          // z = 0 evaluation is exact at every chi node
          const double bmag = gbmag(0.,i);
          const double F = Fy[i][0][k][q] + Fy[i][1][k][q] +
                           bmag*ell_prefactor*Fy[i][2][k][q]/(ty*ty);
          const double F0 = Fy[i][0][k][q];
          const double plin = p_lin(k1cH0, apiv[i]);
          vres[i][k][q] = (F*F - F0*F0)*plin*invgf2piv[i];
          if (1 == alpha2) {
            // the counterterm (has_alpha2_galaxies): alpha_2 k^2 times
            // the linear transfer Delta1 = F0 + R times the RSD row R,
            // on the separable spectrum (pass 2 multiplies in k^3)
            const double R = Fy[i][1][k][q];
            const double ct = alpha2_bin[i]*k1cH0*k1cH0*(F0 + R)*R;
            vres[i][k][q] += ct*plin*invgf2piv[i];
          }
          if (1 == nlk) {
            // the one-loop velocity spectra (nl_kaiser_loop; pass 2
            // multiplies in k^3)
            const double v[6] = {Fy[i][0][k][q], Fy[i][1][k][q],
                                 Fy[NLK0 + i][0][k][q],
                                 Fy[NLK0 + i][1][k][q],
                                 Fy[NLK0 + nbins + i][0][k][q],
                                 Fy[NLK0 + nbins + i][1][k][q]};
            const double t[4] = {tmpl[0][k - ks][q], tmpl[1][k - ks][q],
                                 tmpl[2][k - ks][q], tmpl[3][k - ks][q]};
            vres[i][k][q] += nl_kaiser_loop(v, v, t);
          }
        }
      }
      // Pass 2 - the low-rank DD, then the common k^3. Per multipole:
      //
      //   G(k_q) = sum_r sqrtPg_kfactor[i][r](k_q) * Fy[rank row r][0]
      //
      // (one sum over ranks; its square G^2 expands into the full
      // double sum over rank pairs (r, r') that the geometric-mean
      // P_g(k; z1, z2) produces, so no pair term is ever formed
      // explicitly), then
      //
      //   vres = (vres + G^2) * k^3.
      //
      // G^2 carries its own power spectrum - sqrtPg_kfactor is
      // sqrt(P)-valued - so unlike the FKEM term there is no p_lin
      // factor here. The rank tables are hoisted as restrict locals;
      // ln k at the chi nodes comes from the per-block table
      // lnk_block (bin-independent; filled right after p2 above).
      // Deterministic at any thread count: each (k, q) is written by
      // one thread, the rank sum runs in a fixed order.
      #pragma omp parallel for schedule(static)
      for (int k=ks; k<kk; k++) {
        // with cross pairs the rank sum G is kept per (bin, multipole)
        // of the block - the cross pass below multiplies two bins'
        // sums - instead of living in per-thread scratch; the
        // accumulation is identical either way, only the storage moves
        double* restrict gq = (npairs > 0) ?
            G_block[i][k - ks] : GQ[omp_get_thread_num()];
        const double* restrict lnkq = lnk_block[k - ks];
        const double* restrict ty = y[i][k];
        for (int q=0; q<nchi; q++) {
          gq[q] = 0.0;
        }
        for (int rr=0; rr<nrank; rr++) {
          const double* restrict kfr = sqrtPg_kfactor[i][rr];
          const double* restrict fyr = Fy[nbins + i*nrank + rr][0][k];
          for (int q=0; q<nchi; q++) {
            gq[q] += interpol1d(kfr, NK, lnkT0, lnkT1, dlnkT, lnkq[q])*fyr[q];
          }
        }
        double* restrict vr = vres[i][k];
        for (int q=0; q<nchi; q++) {
          const double k1cH0 = ty[q]*real_coverH0;
          vr[q] = (vr[q] + gq[q]*gq[q])*(k1cH0*k1cH0*k1cH0);
        }
        // the bin's step (see gg_kwin), in its own loop so the
        // arithmetic loop above stays as it is without a window
        if (1 == gg_kwin.active) {
          for (int q=0; q<nchi; q++) {
            vr[q] *= gg_kwin_pass(ty[q]*real_coverH0, gg_kwin.Kbin[i]);
          }
        }
      }
      // The four-term Limber combination: the Limber pair corrects the
      // rows the FFTLog term still carries (RSD, magnification) and
      // restores the sigma4 constant the DD reference adds back (the
      // header's note on the correction's content). At
      // high l, pass 1 tends to CLlin - CLdd_lin and pass 2 to CLdd_nl,
      // so Cl -> CLnl up to the rank truncation: the convergence test
      // below is the same test the twin runs.
      #pragma omp parallel for
      for (int k=ks; k<kk; k++) {
        const double tcl = simd_array_sum(vres[i][k], nchi);
        Cl[i][k] = tcl * dlnk * 2. / M_PI
                   + (CLnl[i][k] - CLdd_nl[i][k])
                   - (CLlin[i][k] - CLdd_lin[i][k]);
      }
      const int L = kk - 1; // check convergence

      const double denom = CLnl[i][L];
      if (fabs(denom) > 1e-300) {
        const double dev = Cl[i][L] / denom - 1.0;
        if (isfinite(dev) && fabs(dev) < tol) {
          converged[i] = 1;
          LMAX[i] = kk;
        }
      }
    }

    // ---- the cross pairs of this block ----
    // Runs after the bin loop, so every bin's rank sum of the block
    // (G_block, filled by pass 2 above) is in place.
    //
    // Per pair (i, j) and multipole, the integrand is the pair
    // analogue of the auto passes, with the squared one-bin kernel
    // replaced by the product of the two bins':
    //
    //   vresx = [ (F_i F_j - F0_i F0_j) * p_lin(k, apivx) / D(apivx)^2
    //             + G_i G_j ] * k^3.
    //
    // F_b assembles bin b's FKEM rows exactly as pass 1 does.
    //
    // G_i G_j expands into the geometric-mean unequal-time
    // P_g(k; z1, z2) = sqrt(P_g(k, z1)) sqrt(P_g(k, z2)), each factor
    // carrying its own bin's bias through its decomposition.
    //
    // That product is the pair's density reference, not its declared
    // bilinear density spectrum: the pair's four-term Limber
    // combination restores the difference (the cross-pair header,
    // step 5, has the algebra).
    //
    // The sum over the wavenumber grid and the Limber tables of the
    // pair batch above close the non-Limber correction of the pair,
    // not its full C_l: unlike the auto combination, the line below
    // adds no CLnlx term, so Clx stores Delta C_l = C_l - C_l^limber
    // and the Fourier splice adds the pair Limber value back later.
    //
    // Deterministic: every (pair, multipole) writes only its own
    // vresx_pool row and Clx entry.
    if (npairs > 0) {
      #pragma omp parallel for collapse(2) schedule(static)
      for (int n=0; n<npairs; n++) {
        for (int k=ks; k<ke; k++) {
          const int bi = pair_i[n];
          const int bj = pair_j[n];
          const double ell_prefactor = k * (k + 1.);
          const double bmag_i = gbmag(0., bi);
          const double bmag_j = gbmag(0., bj);
          const double* restrict ty = y[bi][k]; // rows shared across bins
          const double* restrict gi = G_block[bi][k - ks];
          const double* restrict gj = G_block[bj][k - ks];
          double* restrict vrx = vresx_pool[n][k - ks];
          for (int q=0; q<nchi; q++) {
            const double tyq = ty[q];
            const double k1cH0 = tyq*real_coverH0;
            const double F_i = Fy[bi][0][k][q] + Fy[bi][1][k][q] +
                bmag_i*ell_prefactor*Fy[bi][2][k][q]/(tyq*tyq);
            const double F_j = Fy[bj][0][k][q] + Fy[bj][1][k][q] +
                bmag_j*ell_prefactor*Fy[bj][2][k][q]/(tyq*tyq);
            const double F0_i = Fy[bi][0][k][q];
            const double F0_j = Fy[bj][0][k][q];
            const double plin = p_lin(k1cH0, apivx[n]);
            vrx[q] = ((F_i*F_j - F0_i*F0_j)*plin*invgf2x[n]
                      + gi[q]*gj[q])*(k1cH0*k1cH0*k1cH0);
            if (1 == alpha2) {
              // the counterterm of the pair (has_alpha2_galaxies): each
              // bin's RSD row R against the other's linear transfer
              // Delta1 = F0 + R, half from each side
              const double R_i = Fy[bi][1][k][q];
              const double R_j = Fy[bj][1][k][q];
              const double ct = 0.5*k1cH0*k1cH0*
                  (alpha2_bin[bj]*(F0_i + R_i)*R_j +
                   alpha2_bin[bi]*R_i*(F0_j + R_j));
              vrx[q] += ct*plin*invgf2x[n]*(k1cH0*k1cH0*k1cH0);
            }
            if (1 == nlk) {
              // the pair's one-loop velocity spectra (nl_kaiser_loop)
              const double vi[6] = {Fy[bi][0][k][q], Fy[bi][1][k][q],
                                    Fy[NLK0 + bi][0][k][q],
                                    Fy[NLK0 + bi][1][k][q],
                                    Fy[NLK0 + nbins + bi][0][k][q],
                                    Fy[NLK0 + nbins + bi][1][k][q]};
              const double vj[6] = {Fy[bj][0][k][q], Fy[bj][1][k][q],
                                    Fy[NLK0 + bj][0][k][q],
                                    Fy[NLK0 + bj][1][k][q],
                                    Fy[NLK0 + nbins + bj][0][k][q],
                                    Fy[NLK0 + nbins + bj][1][k][q]};
              const double t[4] = {tmpl[0][k - ks][q], tmpl[1][k - ks][q],
                                   tmpl[2][k - ks][q], tmpl[3][k - ks][q]};
              vrx[q] += nl_kaiser_loop(vi, vj, t)*(k1cH0*k1cH0*k1cH0);
            }
            if (1 == gg_kwin.active) { // the pair's step (see gg_kwin)
              vrx[q] *= gg_kwin_pass(k1cH0, gg_kwin.Kpair[n]);
            }
          }
          // Clx holds the non-Limber correction of the pair (the full
          // four-term C_l minus the Limber C_l, i.e. the FFT sum minus
          // the pair's DD and separable-linear Limber pieces): the
          // Fourier splice adds it on top of the pair Limber value at
          // each band center, exactly as the auto splice adds
          // Cnl - CLnl.
          const double tclx = simd_array_sum(vrx, nchi);
          Clx[n][k] = tclx * dlnk * 2. / M_PI
                      - CLdd_nlx[n][k]
                      - (CLlinx[n][k] - CLdd_linx[n][k]);
        }
      }
    }

    all_done = 1;
    for (int i=0; i <nbins; i++) {
      if (!converged[i]) all_done = 0;
    }
  }

  // an under-ranked bin may never fire the early exit: the evaluation
  // still completes every multipole up to the cap and splices to
  // Limber there, but the agreement test was never met - the log line
  // records that - and the bin pays full-cap FFTLog cost. Worth
  // knowing when tuning nrank; completing the range is not evidence
  // that the chosen rank suffices.
  for (int i=0; i<nbins; i++) {
    if (!converged[i] && tol > 0) {
      log_debug("lowrank gg: bin %d reached the cap l = %d unconverged "
                "(|Cl/CLnl - 1| >= %e)", i, LNL, tol);
    }
  }

  free((void*) GQ);
  free((void*) lnk_block);
  if (NULL != tmpl) {
    free((void*) tmpl);
  }
  free((void*) active);
  free((void*) toutfwd);
  free((void*) eta_m);
  return CLnl;
}

// ---------------------------------------------------------------------------
// The low-rank counterpart of C_cl_tomo: blocks of 16 multipoles up to
// the path's own cap lowrank_DD_GG_lmax (not limits.LMAX_NOLIMBER), the
// per-bin early exit, and the Limber continuation of converged bins.
// w_gg_tomo dispatches here when use_lowrank_DD_GG = 1.
// ---------------------------------------------------------------------------
void C_cl_tomo_lowrank(
    double* const* const Cl,
    double tol
  )
{
  // the k window serves the Fourier scale cuts only; the real-space
  // projection never runs under it
  if (1 == gg_kwin.active) {
    log_fatal("%s: the k window is on (Fourier scale cuts only)", __func__);
    exit(1);
  }
  const int LNL   = lowrank_DD_GG_lmax;
  // the setter checked lmax against Ntable.LMAX, but Ntable may have
  // been re-initialized since: the caller's Cl rows are Ntable.LMAX
  // long and this function writes [0, lmax), so a cap beyond the table
  // would write past the rows
  if (LNL > Ntable.LMAX) {
    log_fatal("lowrank_DD_GG_lmax = %d > Ntable.LMAX = %d",
              LNL, Ntable.LMAX);
    exit(1);
  }
  const int nbins = redshift.clustering_nbin;
  const int BLOCK = 16; // C_cl_tomo_lowrank_core's per-block arrays
  const int nruns = (LNL + BLOCK - 1)/BLOCK;
  int runs[2*nruns];
  for (int r=0; r<nruns; r++) {
    runs[2*r]   = r*BLOCK;
    runs[2*r+1] = ((r + 1)*BLOCK < LNL) ? (r + 1)*BLOCK : LNL;
  }
  int LMAX[nbins];
  double** CLnl = C_cl_tomo_lowrank_core(Cl, LMAX, tol, runs, nruns,
                                         0, NULL, NULL, NULL);

  // Limber continuation of converged bins, as in C_cl_tomo: above its
  // freeze point LMAX[i] a bin takes the Limber values - the exact
  // batched CLnl up to l = LMIN_tab (where the interpolation table has
  // no nodes yet) and the C_gg_tomo_limber table above that.
  //
  // The C_gg_tomo_limber read interpolates its l table. That is fine
  // here and only here: this function serves real space, where these
  // C_l enter Legendre sums over thousands of multipoles and the
  // table is how every probe evaluates them. A Fourier data vector
  // never sees this loop - C_gg_tomo_lowrank_ells below evaluates its
  // Limber base exactly at the band centers (the nointerp batch), so
  // no table interpolation touches a measured ell.
  for (int i=0; i<nbins; i++) {
    for (int k=LMAX[i]; k<LNL; k++) {
      Cl[i][k] = (k > limits.LMIN_tab) ? C_gg_tomo_limber(k, i, i) : CLnl[i][k];
    }
  }
}

// ---------------------------------------------------------------------------
// C_gg_tomo_lowrank_ells: the low-rank twin of C_gg_tomo_ells, the
// Fourier band-center entry. The mechanics - Limber base everywhere,
// the non-Limber difference dC computed at the two integers around
// each band center and interpolated between them - are documented
// there.
//
// What differs: dC comes from C_cl_tomo_lowrank_core, under the
// path's own cap lowrank_DD_GG_lmax, and with tol = 0 - the early
// exit is a real-space optimization whose truncation step the band
// centers would see directly in chi2.
//
// The steps, in order:
//
//   1. the Limber base, evaluated exactly at every band center
//      (C_gg_tomo_limber_nointerp_ells - no table interpolation on a
//      measured ell);
//   2. mark the integer multipoles the splice needs: dC is computed
//      at the two integers around each band center, floor(ell) and
//      floor(ell) + 1, and interpolated linearly between them;
//   3. pack the marked integers into runs (below), call the core once
//      for all bins and runs;
//   4. splice: out += (1 - t) dC(l0) + t dC(l0 + 1), t the fractional
//      part of the band center;
//   5. with cross pairs installed, stash their band-center
//      corrections for C_gg_cross_tomo_ells (same evaluation).
// ---------------------------------------------------------------------------

// The cross-pair corrections of one evaluation, stashed between the
// two Fourier entry points.
//
// Why a stash? The pair corrections come out of the same core run as
// the autos - the transforms are shared, and a second run would
// double the dominant cost. So the Fourier auto fill (the low-rank
// C_gg_tomo_lowrank_ells or the FKEM C_gg_tomo_fkem_pairs_ells,
// whichever path is active; the data-vector assembly calls it first)
// leaves the band-center corrections here, and C_gg_cross_tomo_ells
// consumes them.
//
// The supported sequence is a caller obligation: the auto entry
// first, then the pair entry, in the same evaluation, with identical
// band centers and unchanged pair list, model and window state, and
// the stash consumed once. The keys (nonces, sizes, flags) plus the
// fresh flag reject the mismatches they record - a changed cosmology,
// table set, pair count, band count, window setting or Kaiser flag -
// and any such call order is fatal. They do not compare the
// band-center values themselves or every model input, so matching
// those stays part of the obligation, not something the keys check.
static double** ggx_stash = NULL;   // [npairs][nell] corrections
static uint64_t ggx_stash_key[6];   // nonces, npairs, nell, window and
                                    // nonlinear Kaiser flag at fill time
static int ggx_stash_fresh = 0;     // 1 = filled and not yet consumed

// Fill the stash from one core run's pair corrections Clx[n][l], given
// at the integer multipoles below the engine's cap LNL: the same
// band-center interpolation as the auto splice, then the keys that tie
// the stash to this evaluation.
//
// Clx = NULL stores zeros: no band center fell below the cap, so every
// pair stays Limber.
//
// Both engines with pairs call it: the low-rank C_gg_tomo_lowrank_ells
// and the FKEM twin C_gg_tomo_fkem_pairs_ells.
static void ggx_stash_store(
    const double* ells,           // band centers (length nell)
    const int nell,               // number of band centers
    const int LNL,                // the engine's multipole cap
    const int npairs,             // number of installed pairs
    double* const* const Clx      // pair corrections [npairs][LNL] (or NULL)
  )
{
  if (ggx_stash == NULL ||
      ggx_stash_key[2] != (uint64_t) npairs ||
      ggx_stash_key[3] != (uint64_t) nell) {
    if (ggx_stash != NULL) {
      free((void*) ggx_stash);
    }
    ggx_stash = (double**) malloc2d(npairs, nell);
  }
  // every (pair, band center) writes only its own entry; both engines
  // run tol = 0, so no pair ever freezes below the cap
  #pragma omp parallel for collapse(2) schedule(static)
  for (int n=0; n<npairs; n++) {
    for (int i=0; i<nell; i++) {
      ggx_stash[n][i] = 0.0;
      if (NULL != Clx && ells[i] >= 1.0 && ells[i] < LNL - 1.0) {
        const int l0 = (int) floor(ells[i]);
        const double t = ells[i] - l0;
        const double d0 = Clx[n][l0];
        const double d1 = (l0 + 1 < LNL) ? Clx[n][l0 + 1] : 0.0;
        ggx_stash[n][i] = (1.0 - t)*d0 + t*d1;
      }
    }
  }
  ggx_stash_key[0] = cosmology.random;
  ggx_stash_key[1] = Ntable.random;
  ggx_stash_key[2] = (uint64_t) npairs;
  ggx_stash_key[3] = (uint64_t) nell;
  ggx_stash_key[4] = gg_kwin.nonce; // a stash serves one window setting
  ggx_stash_key[5] = (uint64_t) use_nonlinear_kaiser_GG;
  ggx_stash_fresh = 1;
}

static void C_gg_tomo_lowrank_ells(
    const double* ells,  // array of multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of gg power spectra (= clustering_nbin)
    double** out         // output [NSIZE][nell]
  )
{
  const int LNL   = lowrank_DD_GG_lmax;
  const int BLOCK = 16; // C_cl_tomo_lowrank_core's per-block arrays
  C_gg_tomo_limber_nointerp_ells(ells, nell, NSIZE, out);

  // Step 2: need[l] = 1 exactly where the splice will read dC - the
  // two integers around each band center. Everything else stays 0 and
  // is never computed.
  int need[LNL];
  for (int l=0; l<LNL; l++) {
    need[l] = 0;
  }
  for (int i=0; i<nell; i++) {
    if (ells[i] >= 1.0 && ells[i] < LNL - 1.0) {
      const int l0 = (int) floor(ells[i]);
      need[l0] = 1;
      need[l0 + 1] = 1;
    }
  }
  // Step 3: pack the marked integers into runs - half-open intervals
  // [runs[2r], runs[2r+1]) of consecutive multipoles, each at most
  // BLOCK long, the unit the core's convergence blocks process.
  //
  // Walking l upward: when l is marked and the last run ends exactly
  // at l with room to spare, extend that run by one; otherwise open a
  // new run [l, l+1). Band centers usually sit far apart, so most
  // runs hold just the two integers of one band center.
  int runs[2*LNL];
  int nruns = 0;
  for (int l=0; l<LNL; l++) {
    if (!need[l]) {
      continue;
    }
    if (nruns > 0 &&
        runs[2*nruns-1] == l &&
        runs[2*nruns-1] - runs[2*nruns-2] < BLOCK) {
      runs[2*nruns-1] = l + 1;  // extend the open run
    }
    else {
      runs[2*nruns]   = l;
      runs[2*nruns+1] = l + 1;
      nruns++;
    }
  }
  if (0 == nruns) {
    // no band center below the cap: everything stays Limber, and the
    // pairs get zero corrections
    if (get_gg_cross_npairs() > 0) {
      ggx_stash_store(ells, nell, LNL, get_gg_cross_npairs(), NULL);
    }
    return;
  }

  double** Cnl = (double**) malloc2d(NSIZE, LNL);
  int LMAX[NSIZE];
  const int npairs = get_gg_cross_npairs();
  const int* pbi = (npairs > 0) ? get_gg_cross_bins_i() : NULL;
  const int* pbj = (npairs > 0) ? get_gg_cross_bins_j() : NULL;
  double** Clx = (npairs > 0) ? (double**) malloc2d(npairs, LNL) : NULL;
  double** CLnl = C_cl_tomo_lowrank_core(Cnl, LMAX, 0.0, runs, nruns,
                                         npairs, pbi, pbj, Clx);

  // Step 4: the splice. Each (bin, band center) writes only its own
  // out entry, so the parallel fill is deterministic. (The loop is
  // tiny next to the core call above; the pragma is for uniformity,
  // not speed.)
  #pragma omp parallel for collapse(2) schedule(static)
  for (int nz=0; nz<NSIZE; nz++) {
    for (int i=0; i<nell; i++) {
      if (ells[i] >= 1.0 && ells[i] < LNL - 1.0) {
        const int l0 = (int) floor(ells[i]);
        const double t = ells[i] - l0;
        // (tol = 0: no bin freezes, LMAX[nz] = lowrank_DD_GG_lmax)
        const double d0 = (l0 < LMAX[nz]) ?
          Cnl[nz][l0] - CLnl[nz][l0] : 0.0;
        const double d1 = (l0 + 1 < LMAX[nz]) ?
          Cnl[nz][l0 + 1] - CLnl[nz][l0 + 1] : 0.0;
        out[nz][i] += (1.0 - t)*d0 + t*d1;
      }
    }
  }

  // Step 5: the cross corrections at the band centers, stashed for
  // C_gg_cross_tomo_ells (the one-evaluation contract at ggx_stash)
  if (npairs > 0) {
    ggx_stash_store(ells, nell, LNL, npairs, Clx);
    free((void*) Clx);
  }
  free((void*) Cnl);
}

// ============================================================================
// [SECTION] CROSS-BIN GALAXY CLUSTERING FOR THIN BINS (gg pairs)
// ============================================================================
// Thin-bin spectroscopic analyses measure C_l^gg between different
// lens bins: adjacent pairs within a sample, whose n(z) tails overlap
// (the Fingers of God, the redshift-space smearing by virial motions,
// leak each bin's selection into its neighbors), and same-redshift
// pairs of different samples, whose kernels overlap fully.
//
// The gg machinery above is auto-spectrum only (one
// spectrum per bin, ni = nj everywhere), so everything the pairs need
// lives here: the pair list set by the project, a pair-aware
// quadrature node builder, the batched pair Limber integrals, and the
// Fourier-space entry point the extended data vector calls.
//
// Without an installed pair list none of this section runs:
// C_gg_tomo_ells dispatches to the FKEM twin of this section only
// when the project sets a pair list.
//
// The pair list is data, not a rule: the measured pairs come from
// redshift proximity (adjacent thin bins, and same-z bins of
// different samples far apart in the global bin index), so the
// project reads them from its dataset files and hands them over
// as-is.
// ============================================================================

// upper bound on the installed pair list: measured pair sets are
// nearly diagonal in the bin index, so a few hundred covers any
// thin-bin survey without sizing arrays off the full upper triangle
#define GG_CROSS_MAX_PAIRS 512

// the measured cross pairs (set_gg_cross_pairs): bin indices with
// pair_i < pair_j, in the data-vector's gg-cross block order
static int gg_cross_npairs = 0;
static int gg_cross_i[GG_CROSS_MAX_PAIRS];
static int gg_cross_j[GG_CROSS_MAX_PAIRS];

// ---------------------------------------------------------------------------
// Install the gg cross-pair list. Pair (bi[n], bj[n]) becomes
// spectrum n of the gg-cross block: the layout, the mask and the
// covariance of the extended data vector all count on that order, so
// the caller passes the same sorted list it wrote into its dataset
// files.
//
// Re-installing replaces the list; npairs = 0 restores the auto-only
// behavior.
//
// Validation: 0 <= bi < bj < clustering_nbin for every pair, npairs
// within GG_CROSS_MAX_PAIRS; violations are fatal (a wrong pair list
// would silently scramble the data-vector layout).
//
// Cache invalidation:
// none here - the C++ wrapper (init_gg_cross_pairs) bumps
// Ntable.random after this call, the convention of every setter pair
// in this file.
// ---------------------------------------------------------------------------
void set_gg_cross_pairs(
    const int* bi,     // first bin of each pair [npairs]
    const int* bj,     // second bin of each pair [npairs]
    const int npairs   // number of pairs (0 clears the list)
  )
{
  if (npairs < 0 || npairs > GG_CROSS_MAX_PAIRS) {
    log_fatal("invalid gg cross pair count %d (max %d)",
              npairs, GG_CROSS_MAX_PAIRS);
    exit(1);
  }
  // the k window holds one threshold per pair (gg_kwin.Kpair): a new list
  // would leave its consumers reading the old one
  if (1 == gg_kwin.active &&
      npairs > 0) {
    log_fatal("the gg cross pairs cannot change while the k window is on "
              "(unset_gg_kwindow first)");
    exit(1);
  }
  for (int n=0; n<npairs; n++) {
    if (bi[n] < 0 ||
        bj[n] <= bi[n] ||
        bj[n] >= redshift.clustering_nbin) {
      log_fatal("invalid gg cross pair %d: (%d, %d) with "
                "clustering_nbin = %d", n, bi[n], bj[n],
                redshift.clustering_nbin);
      exit(1);
    }
    gg_cross_i[n] = bi[n];
    gg_cross_j[n] = bj[n];
  }
  gg_cross_npairs = npairs;
}

int get_gg_cross_npairs(void)
{
  return gg_cross_npairs;
}

const int* get_gg_cross_bins_i(void)
{
  return gg_cross_i;
}

const int* get_gg_cross_bins_j(void)
{
  return gg_cross_j;
}

// ---------------------------------------------------------------------------
// Turn the k window of the gg engines on (see gg_kwin at the top of this
// file). Each lens bin gets the threshold k_max/D at its mean redshift,
// and each cross pair the one at the midpoint of its two means - the
// redshifts the FKEM pivots use; the Limber nodes compute their own.
//
// The thresholds read the growth factor of the current cosmology, so
// the call belongs right before the spectra it windows. Call outside
// parallel regions; unset_gg_kwindow turns the window off again.
//
// Validation: kmax > 0 (h/Mpc), keep_ir 0 or 1, clustering_nbin within
// MAX_SIZE_ARRAYS; violations are fatal.
// ---------------------------------------------------------------------------
void set_gg_kwindow(
    const double kmax,   // the cut at z = 0, in h/Mpc
    const int keep_ir    // 1 = keep k <= kmax/D(z), 0 = keep k > kmax/D(z)
  )
{
  if (!(kmax > 0.0)) {
    log_fatal("invalid k window kmax = %e (h/Mpc, must be > 0)", kmax);
    exit(1);
  }
  if (keep_ir != 0 && keep_ir != 1) {
    log_fatal("invalid k window keep_ir = %d (0 or 1)", keep_ir);
    exit(1);
  }
  const int nbins = redshift.clustering_nbin;
  if (nbins > MAX_SIZE_ARRAYS) {
    log_fatal("clustering_nbin = %d > MAX_SIZE_ARRAYS = %d",
              nbins, MAX_SIZE_ARRAYS);
    exit(1);
  }
  for (int i=0; i<nbins; i++) {
    gg_kwin.Kbin[i] = kmax/growfac(1.0/(1.0 + zmean(i)));
  }
  if (gg_kwin.Kpair != NULL) {
    free(gg_kwin.Kpair);
    gg_kwin.Kpair = NULL;
  }
  if (gg_cross_npairs > 0) {
    gg_kwin.Kpair = (double*) malloc1d(gg_cross_npairs);
    for (int n=0; n<gg_cross_npairs; n++) {
      const double zmid = 0.5*(zmean(gg_cross_i[n]) + zmean(gg_cross_j[n]));
      gg_kwin.Kpair[n] = kmax/growfac(1.0/(1.0 + zmid));
    }
  }
  gg_kwin.npairs = gg_cross_npairs;
  gg_kwin.kmax = kmax;
  gg_kwin.keep_ir = keep_ir;
  gg_kwin.per_bin = 0;
  gg_kwin.active = 1;
  gg_kwin.nonce++;
}

void unset_gg_kwindow(void)
{
  if (gg_kwin.Kpair != NULL) {
    free(gg_kwin.Kpair);
    gg_kwin.Kpair = NULL;
  }
  gg_kwin.npairs = 0;
  gg_kwin.per_bin = 0;
  gg_kwin.active = 0;
  gg_kwin.nonce++;
}

// ---------------------------------------------------------------------------
// The white-noise constant of the one-loop galaxy spectrum under the
// IR k window.
//
// White noise here names a power that is constant in k, introduced by
// renormalizing the quadratic bias operators: a signed, deterministic
// model term, not the catalogue's Poisson shot noise and not a fitted
// stochastic amplitude.
//
// CosmoLike renormalizes the one-loop galaxy spectrum by subtracting
// the k -> 0 limits of the quadratic-operator templates (the sigma4
// subtractions of C_gg_tomo_limber_work). The subtracted spectrum is
// therefore the raw (unsubtracted) loop sum plus one constant power
// per bin pair,
//
//   P_wn = -(sigma4/2) c_i c_j D^2(z_i) D^2(z_j),  c = b2 + (2/3) bs2,
//
// where b2 and bs2 are the quadratic and tidal galaxy biases, D is the
// linear growth factor with D(0) = 1, and sigma4 is half the k -> 0
// plateau of P_d2d2 (pt_cfastpt.c). For an auto spectrum c_i = c_j,
// so P_wn <= 0; a cross pair's product c_i c_j can take either sign,
// and the algebra below is signed throughout. The raw loop sum
// carries a white-noise plateau of exactly -P_wn at low k, so in 3D
// the two cancel and the subtracted spectrum vanishes as k -> 0.
//
// The low-rank engine cannot project the subtracted spectrum: its
// factorization needs sqrt(P_gg), and the subtraction can drive the
// subtracted spectrum negative - per bin c_i = c_j gives P_wn < 0,
// so a strongly biased sample crosses zero at high k. Removing the
// subtraction makes the raw sum positive in far more cases; it is not
// a guarantee, and the decomposition's floor guards the remainder
// (C_gg_lowrank_decomp_work). The engine therefore projects the raw
// sum non-Limber and restores P_wn through its Limber splice. Without a window, restoring this one
// k-independent term through Limber is exact, because a constant
// power projects locally: by the closure relation of the spherical
// Bessel functions,
//
//   int_0^inf dk k^2 j_l(k chi1) j_l(k chi2)
//     = pi/(2 chi1^2) delta(chi1 - chi2),
//
// the non-Limber and Limber projections of a constant are equal. The
// identity covers the constant alone; it says nothing about the rest
// of the unequal-time galaxy model.
//
// The IR k window cuts the k integral at K = kmax/D(zbar) and breaks
// that equality. The raw sum is windowed inside the FFTLog sum, which
// keeps only the finite-k part of its plateau. The constant rides the
// Limber terms of the splice, whose node step keeps all (on a kept
// band of a thin bin) or nearly all of its local projection. The two
// plateau pieces then no longer cancel. With P_wn < 0 (every auto),
// C_l^IR comes out too negative and C_l^UV = full - IR too positive,
// each by the plateau fraction the finite-k kernel leaves above the
// cut; a cross pair with c_i c_j < 0 flips both signs, and the signed
// correction below covers either case.
//
// This function restores the cancellation. Per spectrum it replaces
// the Limber-step IR projection of P_wn (called L_K below) by the
// finite-k projection N_K with the same threshold the FFTLog sum uses
// - Kbin for an auto, Kpair for a pair - by adding N_K - L_K to the IR
// spectra in place. N_K is the windowed non-Limber projection of the
// constant,
//
//   N_K = -(sigma4/2) (2/pi) int_0^K dk k^2 Delta_i(k) Delta_j(k),
//
// where Delta_b(k) = int dchi f_b(chi) j_l(k chi) and f_b = W_gal D^2
// c_b collects bin b's radial kernel with the growth and bias factors
// of the constant. The k integral has a closed form per node pair
// (a, b) of the chi grid,
//
//   int_0^K dk k^2 j_l(ka) j_l(kb)
//     = K^2 [b j_l(Ka) j_{l-1}(Kb) - a j_{l-1}(Ka) j_l(Kb)]/(a^2 - b^2)
//
// and (K^3/2) [j_l(Ka)^2 - j_{l-1}(Ka) j_{l+1}(Ka)] at a = b, so N_K
// reduces to a double sum over the grid with no k integration left.
// L_K is the same constant through the Limber integrand of
// C_gg_tomo_limber_work / C_gg_cross_tomo_limber_work: f_i f_j / chi^2
// under the per-node step k <= kmax/D(a), the FPT k range and the RSD
// reach mask. Evaluating N_K and L_K on one shared chi grid lets their
// common full-projection part cancel node by node, so the small
// difference is far better converged than either term alone.
//
// The correction touches exactly the band centers the low-rank splice
// corrects, 1 <= ell < lowrank_DD_GG_lmax - 1, with N_K interpolated
// linearly between the two integers around each band center, as the
// splice interpolates its non-Limber difference. Above the cap the
// spectrum is Limber throughout, plateau and constant through the same
// node step, which is already consistent.
//
// Runs only under the IR window (set_gg_kwindow(kmax, 1); fatal
// otherwise) and only when the low-rank engine computes one-loop
// galaxies (use_lowrank_DD_GG and has_b2_galaxies); with either off
// there is no spliced constant to fix and it returns at once.
//
// Parameters:
//   ells - band centers (length nell)
//   nell - number of band centers
//   out  - autos [clustering_nbin][nell], corrected in place
//   outx - pairs [gg_cross_npairs][nell], corrected in place (NULL
//          without pairs)
// ---------------------------------------------------------------------------
void C_gg_kwindow_white_noise_ells(
    const double* ells,   // band centers (length nell)
    const int nell,       // number of band centers
    double** out,         // autos [clustering_nbin][nell]
    double** outx         // pairs [gg_cross_npairs][nell] (or NULL)
  )
{
  if (1 != gg_kwin.active || 1 != gg_kwin.keep_ir) {
    log_fatal("C_gg_kwindow_white_noise_ells needs the IR k window "
              "(set_gg_kwindow(kmax, 1))");
    exit(1);
  }
  if (1 != use_lowrank_DD_GG || 0 == has_b2_galaxies()) {
    return;
  }
  const int nbins  = redshift.clustering_nbin;
  const int npairs = gg_cross_npairs;
  if (npairs > 0 && NULL == outx) {
    log_fatal("C_gg_kwindow_white_noise_ells: %d cross pairs and no "
              "output", npairs);
    exit(1);
  }
  const int LNL = lowrank_DD_GG_lmax;

  // Collect the integer multipoles N_K must be computed at: the splice
  // interpolates between l0 = floor(ell) and l0 + 1 around every band
  // center in [1, LNL - 1), so only those integers are needed. ls packs
  // them in ascending order; lidx maps an integer back to its slot.
  int* need = (int*) calloc(LNL + 2, sizeof(int));
  if (NULL == need) {
    log_fatal("array allocation failed");
    exit(1);
  }
  int lmax_need = 0;
  for (int i=0; i<nell; i++) {
    if (ells[i] >= 1.0 && ells[i] < LNL - 1.0) {
      const int l0 = (int) floor(ells[i]);
      need[l0] = 1;
      need[l0 + 1] = 1;
      if (l0 + 1 > lmax_need) {
        lmax_need = l0 + 1;
      }
    }
  }
  if (0 == lmax_need) {
    free(need);
    return;
  }
  int nls = 0;
  for (int l=1; l<=lmax_need; l++) {
    nls += need[l];
  }
  int* ls = (int*) malloc(sizeof(int)*nls);
  int* lidx = (int*) malloc(sizeof(int)*(lmax_need + 1));
  if (NULL == ls || NULL == lidx) {
    log_fatal("array allocation failed");
    exit(1);
  }
  {
    int m = 0;
    for (int l=0; l<=lmax_need; l++) {
      lidx[l] = -1;
      if (l >= 1 && 1 == need[l]) {
        lidx[l] = m;
        ls[m++] = l;
      }
    }
  }
  free(need);
  // Bessel orders 0 .. JROWS - 1 are tabulated: the closed form reads
  // j_{l-1}, and on the diagonal a = b also j_{l+1}, so the table goes
  // one order above the largest multipole needed
  const int JROWS = lmax_need + 2;

  // The FPT one-loop tables supply sigma4 and the k range they cover.
  // The Limber sums zero every one-loop entry outside that range,
  // constant included, and the RSD rows mask nodes whose second radius
  // (ell + 1)/k lies beyond the distance tables; L_K below must apply
  // the same masks, or the correction would move power the Limber terms
  // never carried. Serial warm-up, before the parallel loops (the FPT
  // tables are owned elsewhere when IA_code != 0).
  //
  // N_K's k integral starts at zero, not at the tables' k_min where
  // the constant really begins: each j_l rises from zero as
  // (k chi)^l, so the piece below k_min is many orders below the
  // correction itself, and cutting it would cost a second Bessel
  // table (the closed form at k_min as well as at K).
  FPT_bias_tables();
  const double s4 = FPTbias.sigma4;
  const double lnkmin = log(FPTbias.krange[RANGE_MIN]);
  const double lnkmax = log(FPTbias.krange[RANGE_MAX]);
  const int rsd = (1 == include_RSD_GG) ? 1 : 0;
  const double chi_a_min = (1 == rsd) ? chi(limits.a_min) : 0.0;

  // One uniform chi grid serves every bin: a step of 0.5 Mpc/h (in
  // c/H0 units here), halved per level of integration_accuracy
  // (Ntable.high_def_integration) up to level 2, then divided by
  // integration_accuracy_gg. At factor 1 the step is 0.5, 0.25 and
  // 0.125 Mpc/h at levels 0, 1 and 2 and above; factor 2 halves each.
  //
  // A shared grid matters for two reasons. Two bins' nodes coincide on
  // their support overlap, so the a = b closed-form limit applies there
  // instead of the 0/0 of the general form; and N_K and L_K below are
  // discretized on the same nodes, so the part they share cancels node
  // by node in the difference.
  const int hdi = abs(Ntable.high_def_integration);
  const int halvings = (hdi < 2) ? hdi : 2;
  const double h = (0.5/cosmology.coverH0)/((double) (1 << halvings))/
                   Ntable.integration_accuracy_gg;
  if (!(h > 0.0) || !isfinite(h)) {
    log_fatal("integration_accuracy_gg = %.17g gives an invalid chi step",
      Ntable.integration_accuracy_gg);
    exit(EXIT_FAILURE);
  }

  // Sample f_b = W_gal D^2 (b2 + (2/3) bs2) on each bin's support: the
  // radial kernel of the constant, one factor D^2 c per side of the
  // projection. gfb keeps D alone for the per-node Limber threshold
  // kmax/D(a) of L_K. Serial on purpose: W_gal, growfac and the bias
  // readers build lazy tables, and lazy builds from a parallel region
  // race. Nodes where |f| < 1e-12 max |f| (the zero-padded tails of the
  // n(z) histogram) are trimmed off: they contribute nothing and the
  // double sum below is quadratic in the node count.
  int q0[MAX_SIZE_ARRAYS];
  int nq[MAX_SIZE_ARRAYS];
  double* fb[MAX_SIZE_ARRAYS];
  double* gfb[MAX_SIZE_ARRAYS];
  for (int b=0; b<nbins; b++) {
    // the chi = 0 node carries no volume, and its Bessel recurrence would
    // divide by x = 0: the grid starts at node 1 at the latest
    const double qa_lens = ceil(chi(amax_lens(b))/h);
    const double qb_lens = floor(chi(amin_lens(b))/h);
    // The node indices chi/h are rounded in double and converted to int
    // only after this check: a large integration_accuracy_gg makes h
    // small and chi/h may exceed the int range, where the conversion is
    // undefined. The strict bound < INT_MAX also keeps qb + 1, the end
    // of the index range in the node count n below, representable.
    if (!(qa_lens >= INT_MIN && qa_lens < INT_MAX &&
          qb_lens >= INT_MIN && qb_lens < INT_MAX)) {
      log_fatal("integration_accuracy_gg = %.17g gives unrepresentable "
                "white-noise chi indices [%.17g, %.17g] for lens bin %d",
                Ntable.integration_accuracy_gg, qa_lens, qb_lens, b);
      exit(EXIT_FAILURE);
    }
    const int qa = (qa_lens < 1.0) ? 1 : (int) qa_lens;
    const int qb = (int) qb_lens;
    const int n  = (qb >= qa) ? qb - qa + 1 : 0;
    double* f  = (double*) malloc(sizeof(double)*((n > 0) ? n : 1));
    double* gf = (double*) malloc(sizeof(double)*((n > 0) ? n : 1));
    if (NULL == f || NULL == gf) {
      log_fatal("array allocation failed");
      exit(1);
    }
    double fmax = 0.0;
    for (int q=0; q<n; q++) {
      const double x = (qa + q)*h;
      const double a = a_chi(x);
      const double z = 1.0/a - 1.0;
      const double D = growfac(a);
      f[q]  = W_gal(a, b, hoverh0(a))*D*D*(gb2(z, b) + (2.0/3.0)*gbs2(z, b));
      gf[q] = D;
      if (fabs(f[q]) > fmax) {
        fmax = fabs(f[q]);
      }
    }
    int lo = 0;
    int hi = n - 1;
    if (fmax > 0.0) {
      while (lo < n && fabs(f[lo]) <= 1.0e-12*fmax) lo++;
      while (hi > lo && fabs(f[hi]) <= 1.0e-12*fmax) hi--;
    }
    if (fmax > 0.0 && lo <= hi) {
      q0[b] = qa + lo;
      nq[b] = hi - lo + 1;
      memmove(f, f + lo, sizeof(double)*nq[b]);
      memmove(gf, gf + lo, sizeof(double)*nq[b]);
    }
    else {
      q0[b] = 0;
      nq[b] = 0;
    }
    fb[b]  = f;
    gfb[b] = gf;
  }

  const int nspec = nbins + npairs;
  double** dN = (double**) malloc2d(nspec, nls); // N_K at the integers

  // the GSL error handler aborts the process by default; the Bessel
  // calls below check their status codes instead (handler restored
  // after the loop)
  gsl_error_handler_t* gsl_handler_saved = gsl_set_error_handler_off();
  int bessel_failed = 0;

  // One iteration computes N_K for one spectrum s - an auto (s < nbins)
  // or a cross pair - at every needed integer multipole: it tabulates
  // the spherical Bessel functions at that spectrum's own threshold K,
  // then runs the closed-form double sum over the two kernels' nodes.
  // Spectra are independent and their supports differ widely in size,
  // so the dynamic schedule balances the load; bessel_failed collects
  // the GSL status across threads through the OR reduction.
  #pragma omp parallel for schedule(dynamic, 1) reduction(|:bessel_failed)
  for (int s=0; s<nspec; s++) {
    const int bi = (s < nbins) ? s : gg_cross_i[s - nbins];
    const int bj = (s < nbins) ? s : gg_cross_j[s - nbins];
    const double K = ((s < nbins) ? gg_kwin.Kbin[s] :
                      gg_kwin.Kpair[s - nbins])*cosmology.coverH0;
    for (int m=0; m<nls; m++) {
      dN[s][m] = 0.0;
    }
    if (0 == nq[bi] || 0 == nq[bj]) {
      continue;
    }
    // Tabulate j_l(K chi) for l = 0 .. JROWS - 1 at every node of the
    // two bins, stored by order (J[l][q], contiguous in q so the double
    // sum below reads rows). Below the turning point in order (l < x)
    // the analytic j0 and j1 seed upward recurrence. Otherwise seed
    // downward recurrence with two GSL values. Orders above the Airy
    // tail cutoff leff remain zero.
    const int same = (bi == bj);
    double** Jt[2] = {NULL, NULL};
    for (int side=0; side<(same ? 1 : 2); side++) {
      const int b = (0 == side) ? bi : bj;
      double** J = (double**) malloc2d(JROWS, nq[b]);
      double* col = (double*) malloc(sizeof(double)*JROWS);
      if (NULL == col) {
        log_fatal("array allocation failed");
        exit(1);
      }
      for (int q=0; q<nq[b]; q++) {
        const double x = K*(q0[b] + q)*h;
        if (!(x > 0.0) || !isfinite(x)) {
          log_fatal("invalid white-noise Bessel argument %.17g", x);
          exit(EXIT_FAILURE);
        }
        // Clip the order while it is still a double. A finite k cut
        // can put the argument above the representable integer range.
        const double tail = floor(x + 20.0*cbrt(0.5*x) + 20.0);
        const int leff = (int) fmin(JROWS - 1.0, tail);
        for (int l=0; l<JROWS; l++) {
          col[l] = 0.0;
        }
        if (x > leff + 1.0) {
          // All retained orders are in the oscillatory region. Starting
          // from the analytic j0 and j1 avoids GSL's high-x iteration
          // failure when seeding its high-order continued fraction.
          col[0] = sin(x)/x;
          if (leff >= 1) {
            col[1] = (col[0] - cos(x))/x;
          }
          for (int l=1; l<leff; l++) {
            col[l + 1] = ((2.0*l + 1.0)/x)*col[l] - col[l - 1];
          }
        } else {
          // Near the turning point and in the decaying tail, use the
          // stable downward recursion from the two GSL seeds.
          gsl_sf_result r1;
          gsl_sf_result r0;
          const int st1 = gsl_sf_bessel_jl_e(leff + 1, x, &r1);
          const int st0 = gsl_sf_bessel_jl_e(leff, x, &r0);
          if (st0 != GSL_SUCCESS || st1 != GSL_SUCCESS) {
            bessel_failed = 1;
          }
          double jp = r1.val;
          double jc = r0.val;
          col[leff] = jc;
          for (int l=leff; l>=1; l--) {
            const double jm = (2.0*l + 1.0)/x*jc - jp;
            jp = jc;
            jc = jm;
            col[l - 1] = jm;
          }
        }
        for (int l=0; l<JROWS; l++) {
          J[l][q] = col[l];
        }
      }
      free(col);
      Jt[side] = J;
    }
    double** Ji = Jt[0];
    double** Jj = same ? Jt[0] : Jt[1];
    const double* restrict fi = fb[bi];
    const double* restrict fj = fb[bj];

    // The closed form turns N_K into a double sum over node pairs,
    //
    //   N_K = -(sigma4/2) (2/pi) K^2 h^2 sum_{a,b} f_i(a) f_j(b)
    //         I_l(x_a, x_b),
    //
    // where x = chi at the node and K^2 I_l is the k integral of
    // k^2 j_l(k x_a) j_l(k x_b) up to K. One m iteration evaluates one
    // integer multipole l; the inner pair of loops walks bin i's nodes
    // against bin j's. Hoisting the row pointers (order l and its two
    // neighbors, for both bins) lets the innermost loop read the
    // Bessel tables contiguously; restrict promises they do not alias
    // the output rows, so the compiler skips reload checks.
    for (int m=0; m<nls; m++) {
      const int l = ls[m];
      const double* restrict jla  = Ji[l];
      const double* restrict jlma = Ji[l - 1];
      const double* restrict jlpa = Ji[l + 1];
      const double* restrict jlb  = Jj[l];
      const double* restrict jlmb = Jj[l - 1];
      double S = 0.0;
      for (int a=0; a<nq[bi]; a++) {
        const int qa = q0[bi] + a;
        const double xa = qa*h;
        const double Aa = jla[a];
        const double Ba = jlma[a];
        // The general closed form is 0/0 at equal radii. On the shared
        // grid an equal radius can only be bin j's node with the same
        // grid index qa; that node (bd, when it lies inside bin j's
        // support) is skipped below and added through the a = b limit.
        const int bd = qa - q0[bj];
        double row = 0.0;
        // An auto pairs a kernel with itself: I_l(x_a, x_b) and
        // f_i f_j are both symmetric under a <-> b, so only the nodes
        // above the diagonal are summed and the row is doubled.
        const int b0 = same ? a + 1 : 0;
        for (int b=b0; b<nq[bj]; b++) {
          if (b == bd) {
            continue;
          }
          // the off-diagonal closed form, without the K^2 prefactor:
          // I_l = [x_b j_l(Kx_a) j_{l-1}(Kx_b)
          //        - x_a j_{l-1}(Kx_a) j_l(Kx_b)]/(x_a^2 - x_b^2)
          const double xb = (q0[bj] + b)*h;
          row += fj[b]*(xb*Aa*jlmb[b] - xa*Ba*jlb[b])/(xa*xa - xb*xb);
        }
        if (same) {
          row *= 2.0;
        }
        if (bd >= 0 && bd < nq[bj]) {
          // the a = b limit, again without the K^2 prefactor:
          // I_l = (K/2) [j_l(Kx_a)^2 - j_{l-1}(Kx_a) j_{l+1}(Kx_a)]
          row += fj[bd]*0.5*K*(Aa*Aa - Ba*jlpa[a]);
        }
        S += fi[a]*row;
      }
      // assemble N_K: the amplitude -(sigma4/2) of the constant (its
      // c_i c_j D^4 factors already live in f_i f_j), the (2/pi) of the
      // non-Limber measure, the K^2 common to both closed forms, and
      // one grid step h per chi integral
      dN[s][m] = -0.5*s4*(2.0/M_PI)*K*K*h*h*S;
    }
    free(Jt[0]);
    if (!same) {
      free(Jt[1]);
    }
  }
  gsl_set_error_handler(gsl_handler_saved);
  if (bessel_failed) {
    log_fatal("C_gg_kwindow_white_noise_ells: a spherical Bessel "
              "evaluation failed");
    exit(1);
  }

  // Apply the correction. One iteration finishes one (spectrum, band
  // center) pair: N_K at the band center, interpolated linearly between
  // the two integers exactly as the splice interpolates its non-Limber
  // difference, minus L_K - the Limber-step projection the IR spectra
  // already carry, so what the splice put in is what comes out. L_K is
  // rebuilt here rather than read from the engine: it is a plain 1D
  // integral, and on this same grid its full-projection part cancels
  // against N_K's. Its integrand mirrors the Limber workers': the node
  // step k <= kmax/D(a), the FPT k range and the RSD reach mask, so no
  // node contributes here that did not contribute there.
  #pragma omp parallel for collapse(2) schedule(static)
  for (int s=0; s<nspec; s++) {
    for (int i=0; i<nell; i++) {
      if (!(ells[i] >= 1.0 && ells[i] < LNL - 1.0)) {
        continue;
      }
      const int bi = (s < nbins) ? s : gg_cross_i[s - nbins];
      const int bj = (s < nbins) ? s : gg_cross_j[s - nbins];
      const int l0 = (int) floor(ells[i]);
      const double t = ells[i] - l0;
      const double NK = (1.0 - t)*dN[s][lidx[l0]] + t*dN[s][lidx[l0 + 1]];
      // the Limber integrand f_i f_j / chi^2 lives on the overlap of
      // the two trimmed supports, in shared-grid indices
      const int qlo = (q0[bi] > q0[bj]) ? q0[bi] : q0[bj];
      const int qe_i = q0[bi] + nq[bi];
      const int qe_j = q0[bj] + nq[bj];
      const int qhi = (qe_i < qe_j) ? qe_i : qe_j;
      const double ell = ells[i] + 0.5;
      double LK = 0.0;
      for (int q=qlo; q<qhi; q++) {
        const double x = q*h;
        const double k = ell/x; // the Limber wavenumber of this node
        const double lnk = log(k);
        // outside the FPT k range the Limber sums zero their one-loop
        // entries, the constant among them
        if (lnk < lnkmin || lnk > lnkmax) {
          continue;
        }
        // the RSD rows mask the whole node when the second sampling
        // radius (ell + 1)/k reaches beyond the distance tables
        if (1 == rsd && (ell + 1.0)/k > chi_a_min) {
          continue;
        }
        // the per-node window step: D depends on chi alone, so either
        // bin's growth table serves; the threshold kmax/D(a) is in
        // h/Mpc and coverH0 converts it to the engines' k units
        const double D = gfb[bi][q - q0[bi]];
        if (k > gg_kwin.kmax/D*cosmology.coverH0) {
          continue;
        }
        LK += fb[bi][q - q0[bi]]*fb[bj][q - q0[bj]]/(x*x);
      }
      // the amplitude -(sigma4/2) and one grid step h; the c_i c_j D^4
      // factors of the constant already live in f_i f_j
      LK *= -0.5*s4*h;
      const double delta = NK - LK;
      if (s < nbins) {
        out[s][i] += delta;
      }
      else {
        outx[s - nbins][i] += delta;
      }
    }
  }

  free(dN);
  for (int b=0; b<nbins; b++) {
    free(fb[b]);
    free(gfb[b]);
  }
  free(ls);
  free(lidx);
}

// The Gauss-Legendre rule of every pair panel, shared by the three pair
// integrals: the pair Limber batch, its FKEM twin and the low-rank core.
//
// The auto batches double their rule with each level of
// integration_accuracy (128, 256, 512, ...). The pair rule grows by 64
// nodes per level instead (128, 192, 256, ...). A pair's line of sight
// is already cut into panels at the edges of the two n(z) supports
// (create_cosmo_nodes_lens_pair), so each rule integrates one short,
// smooth stretch, and the narrow overlap of two thin bins has a panel of
// its own rather than needing more nodes.
//
// A unit test of the pair quadrature sweeps this ladder against a
// converged reference on thin- and wide-bin layouts; the default level
// keeps the pair spectra far inside the accuracy an MCMC needs, and a
// Fisher run raises integration_accuracy.
//
// As in every other ladder, only the magnitude of the level is read.
// The rule is rebuilt when Ntable.random changes (init_accuracy_boost
// bumps it whenever an accuracy knob moves, integration_accuracy
// included). The lazy static rebuild is not synchronized, so call this
// outside parallel regions, like the other cached rules of this file;
// the caller must not free the returned table.
static const gsl_integration_glfixed_table* gg_pair_glrule(void)
{
  static gsl_integration_glfixed_table* w = NULL;
  static uint64_t cache[MAX_SIZE_ARRAYS];
  if (NULL == w || fdiff2(cache[0], Ntable.random)) {
    const int hdi = abs(Ntable.high_def_integration);
    // The base ladder reaches 8192 nodes per panel at level 126.
    // integration_accuracy_gg then scales it (ceil(order*factor)). A
    // pair has up to four panels (three support panels and the
    // magnification foreground, create_cosmo_nodes_lens_pair), so the
    // scaled order times four must fit an int.
    const int nsize_integration = (hdi < 126) ? 128 + 64*hdi : 8192;
    if (w != NULL) gsl_integration_glfixed_table_free(w);
    w = malloc_gslint_glfixed_scaled(nsize_integration,
        Ntable.integration_accuracy_gg, 4, "integration_accuracy_gg");
    cache[0] = Ntable.random;
  }
  return w;
}

// ---------------------------------------------------------------------------
// Gauss-Legendre nodes of the pair (ni, nj) Limber integrals.
//
// The pair integrand multiplies both bins' kernels at the same
// comoving distance, so it lives on the union of the two Limber
// ranges.
//
// But its density-density part lives only on the overlap of the two
// n(z) supports - for two adjacent thin bins, a sliver of that union
// (the FoG-smeared tails).
//
// One quadrature rule across the union would spend almost all its
// nodes where one kernel vanishes, and leave the sliver unresolved.
//
// So the union is split into panels at every interior support edge
// (the sorted distinct values of the four bounds amin/amax of the two
// bins), one full rule per panel. The overlap panel then gets the
// same node density as any other, however narrow it is.
//
// This is the same panel reasoning create_cosmo_nodes_lens applies to
// the magnification foreground.
//
// Magnification. The edges above are the padded n(z) supports
// (amax_lens_nz, the near edge a bin has without magnification), so
// the panels of the density terms never depend on b_mag.
//
// Two of the magnification terms already live on these panels: each
// bin's density against the other bin's magnification kernel W_mag is
// cut off by the density factor, so it sits on that bin's own n(z)
// support. Only magnification x magnification reaches further: both
// W_mag cover the whole foreground in front of the nearer bin.
//
// So when both bins have b_mag != 0, one more panel covers that
// foreground: from the near edge of the nearer bin's support to
// amax_lens, which for a magnified bin is the source-sample edge.
// When either bin has b_mag = 0 the term vanishes, and no panel is
// added.
//
// With b_mag = 0 on both bins the edges equal amax_lens(ni) and
// amax_lens(nj) double for double (the comment of amax_lens_nz), so
// the nodes are bitwise those of the build without magnification.
//
// Thread safety: call outside parallel regions (lazy chi/growth init).
//
// Parameters:
//   ni, nj - the two lens bins (ni < nj)
//   w      - Gauss-Legendre rule of each panel
//
// Returns:
//   a cosmo_nodes the caller releases with free_cosmo_nodes
// ---------------------------------------------------------------------------
static cosmo_nodes create_cosmo_nodes_lens_pair(
    const int ni,                           // first lens bin
    const int nj,                           // second lens bin
    const gsl_integration_glfixed_table* w  // rule per panel
  )
{
  // --- 1. the panel edges: every distinct support bound, sorted ---
  double edge[4] = {amin_lens(ni), amax_lens_nz(ni),
                    amin_lens(nj), amax_lens_nz(nj)};
  for (int pass=0; pass<3; pass++) {       // tiny fixed-size sort
    for (int m=0; m<3-pass; m++) {
      if (edge[m] > edge[m+1]) {
        const double tmp = edge[m];
        edge[m] = edge[m+1];
        edge[m+1] = tmp;
      }
    }
  }

  int npanel = 0;
  double panel_lower[4];                   // up to 3 support panels plus
  double panel_upper[4];                   // the foreground panel below
  for (int m=0; m<3; m++) {
    if (edge[m+1] > edge[m]) {             // skip zero-width panels
      panel_lower[npanel] = edge[m];
      panel_upper[npanel] = edge[m+1];
      npanel++;
    }
  }

  // the foreground panel of the magnification x magnification term:
  // edge[3] is the support edge nearest the observer (largest a), and
  // amax_lens of a magnified bin is the source-sample edge in front of it
  const int both_magnified = (gbmag(0.0, ni) != 0 && gbmag(0.0, nj) != 0);
  if (both_magnified) {
    const double a_front = amax_lens(ni);  // = amax_lens(nj) here
    // a source sample starting behind every support edge leaves no
    // foreground, and no panel is added
    if (a_front > edge[3]) {
      panel_lower[npanel] = edge[3];
      panel_upper[npanel] = a_front;
      npanel++;
    }
  }
  if (0 == npanel) {
    log_fatal("gg cross pair (%d, %d): empty Limber range", ni, nj);
    exit(1);
  }

  // --- 2. one rule per panel, concatenated ---
  const int nodes_per_panel = (int) w->n;

  cosmo_nodes cn;
  cn.npts = npanel*nodes_per_panel;
  cn.data = (double**) malloc2d(CN_NPARAMS, cn.npts);

  for (int panel=0; panel<npanel; panel++) {
    for (int q=0; q<nodes_per_panel; q++) {
      const int p = panel*nodes_per_panel + q;
      gsl_integration_glfixed_point(panel_lower[panel],
                                    panel_upper[panel],
                                    q,
                                    &cn.data[CN_A][p],
                                    &cn.data[CN_WT][p],
                                    w);
      const double a      = cn.data[CN_A][p];
      struct chis chidchi = chi_all(a);
      cn.data[CN_FK][p]      = chidchi.chi;
      cn.data[CN_GROWFAC][p] = growfac(a);
      cn.data[CN_HOVERH0][p] = hoverh0v2(a, chidchi.dchida);
      cn.data[CN_DCHIDA][p]  = chidchi.dchida;
    }
  }
  return cn;
}

// ---------------------------------------------------------------------------
// Batched cross-pair Limber C_l^gg: the pair twin of
// C_gg_tomo_limber_work, with the squared one-bin kernel replaced by
// the product of the two bins' kernels.
//
// Physical derivation and logic flow:
//
// 1. The Limber C_l between lens bins i and j multiplies both radial
//    kernels at the same comoving distance:
//
//      C_l^(ij) = integral da (dchi/da) / fK^2
//                 * K_i(l, a) * K_j(l, a) * P(k, a),
//      k = (l + 1/2)/fK,
//      K_b(l, a) = W_gal(a, b)*b1_b(z) + W_RSD(l + 1/2, a; b)
//                  + W_mag(a, b)*ep_l*b_mag,b.
//
//    For the auto spectrum (i = j) this square is what
//    C_gg_tomo_limber_work sums; here the two factors differ.
//
//    The last row is lensing magnification: lensing by the matter in
//    front of bin b changes its observed counts by b_mag,b times the
//    convergence, and W_mag is the convergence kernel of bin b's
//    galaxies. ep_l = l(l+1)/(l+1/2)^2 is the exact multipole factor of
//    the convergence, the same factor the auto work applies.
//
//    The product K_i K_j then holds every pair of rows. The largest
//    magnification term is the density of the nearer bin against the
//    magnification of the farther one: the two density kernels need
//    not overlap at all, because the farther bin's W_mag covers the
//    whole foreground.
//
//    With b_mag = 0 on every bin of the pair list the magnification
//    row is never formed (the flag mag below), and every output is
//    the build without it, bit for bit.
//
// 2. The linear-term output replaces P(k, a) by the separable model
//    (D(a)/D(a_piv))^2 P_lin(k, a_piv), the same growth factor on
//    both kernels, with one pivot per pair.
//
//    The separable model is pivot-independent for scale-independent
//    growth, and using the same pivot in the FFTLog term and in this
//    Limber term is what lets the non-Limber split cancel at high l.
//
// 3. The DD outputs keep only the density parts W_gal*b1 of both
//    kernels: the low-rank non-Limber split replaces exactly that
//    product, and must subtract it with the same nodes, the same mask
//    and the same summation order (the C_gg_tomo_limber_work rule).
//
// 4. One-loop bias (b2, the tidal bs2, b3 and the k^2 term bK) adds
//    the pair's one-loop spectrum to the full output.
//
//    It is the auto's one-loop sum with each product of two biases
//    shared between the bins. For example, b1 b2 P_d1d2 of the auto
//    becomes (b1_i b2_j + b2_i b1_j)/2 P_d1d2, so a pair of a bin
//    with itself would reproduce the auto exactly.
//
//    This model places its additional galaxy-bias loop terms in the
//    density-density block alone: they multiply the density weights
//    W_gal of both bins and never the RSD rows. That is a
//    prescription, not a property of density operators - density
//    operators do correlate with velocity fields, and the
//    magnification comment in the loop below makes the same point for
//    the lensing rows. Both bins' biases are read at the same node,
//    because Limber evaluates both kernels at one comoving distance.
//
// 5. With one-loop bias, the DD output is not the full sum with the
//    RSD rows dropped. It is W_gal_i W_gal_j sqrt(P_g,i P_g,j), where
//    P_g,b is bin b's own one-loop galaxy spectrum.
//
//    The reason is the low-rank non-Limber pair term this output is
//    subtracted from. That term multiplies the two bins'
//    factorizations of sqrt(P_g), so at high l it tends to exactly
//    this geometric mean. Any other DD form would leave a residual
//    that never cancels.
//
//    Each bin's P_g here is the factorization's spectrum: the one-loop
//    templates without their sigma4 subtractions, which helps keep it
//    positive without guaranteeing it (C_gg_lowrank_decomp_work
//    explains why). The same floor, max(P_g, 1e-15 b1^2 P_delta),
//    guarantees the numerical square root; when it fires it changes
//    the represented spectrum.
//
//    The full output keeps the physical bilinear spectrum with the
//    subtractions. The Limber splice adds the difference back: the
//    bilinear-minus-geometric-mean residual, second order in the two
//    bins' bias differences, and the white-noise constant of the
//    subtractions, -(sigma4/2) D^4 (b2_i + 2 bs2_i/3)(b2_j + 2 bs2_j/3),
//    which Limber projects exactly over the full k integral (under
//    the IR k window, C_gg_kwindow_white_noise_ells repairs it).
//
//    The linear-term outputs never carry the one-loop galaxy-bias
//    templates, as in the auto. With use_nonlinear_kaiser_GG on they
//    do carry the Limber limit of the loop velocity rows (the nlk
//    gate below), again as in the auto. With linear-only galaxies and
//    that flag off, every output is exactly the linear-bias sum, with
//    no extra terms.
//
// Computes, for every pair n = (i, j) of the installed list and every
// multipole in lx,
//
//   C_l = sum_p wt_p * mask_p * K_i * K_j * PK * (dchi/da) / fK^2
//
// over the pair's panel nodes (cn_all[n]), with
//   mask_p = 0 where either bin's RSD kernel would reach beyond
//            chi(limits.a_min), 1 elsewhere (the auto work's reach
//            mask, applied per bin and combined)
//
// With one-loop bias, the full output adds W_gal_i W_gal_j times the
// pair's one-loop spectrum to K_i K_j PK (step 4), and the DD output
// is the geometric mean of step 5.
//
// With a nonzero redshift-space counterterm (has_alpha2_galaxies), the
// full and linear outputs add
//
//   (k^2/2) [alpha_2,j K_i W_RSD,j + alpha_2,i W_RSD,i K_j] * PL,
//
// with PL = P_lin(k, a) in the full output and the separable linear
// spectrum in the linear one; the DD outputs never carry it. Here K is
// the linear kernel W_gal*b1 + W_RSD without the magnification row, as
// in the auto work and in the FFTLog counterterm (F0 + R).
//
// With a nonzero selection coefficient (has_selection_galaxies), each
// bin's W_gal*b1 becomes W_gal (b1 - A_sel/3), in the DD outputs and in
// the geometric mean's linear-bias part too, and its W_RSD becomes
// W_RSD + A_sel W_RSD_unit; the one-loop terms keep b1.
//
// Parameters:
//   cn_all        - quadrature nodes per pair [gg_cross_npairs]
//   lx            - multipole values (length nell)
//   nell          - number of multipole values
//   table         - output [npairs][nell], the full model  (or NULL)
//   table_lin     - output [npairs][nell], the Limber splice reference
//                   the non-Limber pair term subtracts: the separable
//                   linear base plus the enabled alpha_2 and
//                   nonlinear-Kaiser pieces (or NULL)
//   table_dd      - output [npairs][nell], the geometric-mean density
//                   reference of the low-rank subtraction (step 5) -
//                   not the density-only part of table (or NULL)
//   table_dd_lin  - output [npairs][nell], its separable density
//                   reference: the density kernels alone against the
//                   separable linear spectrum (or NULL)
// ---------------------------------------------------------------------------
static void C_gg_cross_tomo_limber_work(
    const cosmo_nodes* cn_all,    // nodes per pair [gg_cross_npairs]
    const double* lx,             // multipole values (length nell)
    const int nell,               // number of multipole values
    double** table,               // full model  [npairs][nell] (or NULL)
    double** table_lin,           // linear term [npairs][nell] (or NULL)
    double** table_dd,            // DD of the full model (or NULL)
    double** table_dd_lin         // DD of the linear term (or NULL)
  )
{
  const int npairs = gg_cross_npairs;
  if (npairs <= 0) {
    log_fatal("C_gg_cross_tomo_limber_work called with no pair list");
    exit(1);
  }
  if (1 == include_HOD_GX) {
    log_fatal("gg cross pairs have no HOD implementation");
    exit(1);
  }
  // the one-loop galaxy-bias templates enter only the outputs of the
  // full model (steps 4 and 5 above); a call that asks for the linear
  // terms alone skips them (the loop velocity terms of the nlk gate
  // below are separate)
  int nonlinear_bias = 0;
  if (NULL != table || NULL != table_dd) {
    nonlinear_bias = has_b2_galaxies();
  }

  // per-node arrays are padded to the largest node count over the pairs
  int npts_max = 0;
  for (int n=0; n<npairs; n++) {
    if (cn_all[n].npts > npts_max) {
      npts_max = cn_all[n].npts;
    }
  }

  const int rsd = (1 == include_RSD_GG) ? 1 : 0;

  // the redshift-space counterterm enters the full model and the linear
  // term, never the DD outputs (has_alpha2_galaxies)
  int alpha2 = 0;
  if (NULL != table || NULL != table_lin) {
    alpha2 = has_alpha2_galaxies();
  }
  // the nonlinear Kaiser loops enter the linear term alone, the Limber
  // limit of the non-Limber loop rows (nl_kaiser_limber)
  int nlk = 0;
  if (NULL != table_lin && 1 == rsd && 1 == use_nonlinear_kaiser_GG) {
    nlk = 1;
  }
  // the selection term enters every output (has_selection_galaxies)
  const int sel = has_selection_galaxies();

  // the magnification row is formed when any bin of the pair list has
  // b_mag != 0; it then exists for every pair (a bin with b_mag = 0
  // contributes a zero row), and only the full and linear outputs
  // carry it - the DD outputs are the density rows alone
  int mag = 0;
  if (NULL != table || NULL != table_lin) {
    for (int n=0; n<npairs; n++) {
      if (gbmag(0.0, gg_cross_i[n]) != 0 || gbmag(0.0, gg_cross_j[n]) != 0) {
        mag = 1;
      }
    }
  }

  // -------------------------------------------------------------------------
  // Warm up every lazily initialized table single-threaded, before the
  // parallel regions below touch them (the auto work's prelude).
  // -------------------------------------------------------------------------
  {
    const cosmo_nodes* cn = &cn_all[0];
    const double a    = cn->data[CN_A][0];
    const double fK   = cn->data[CN_FK][0];
    const double hoh0 = cn->data[CN_HOVERH0][0];
    const double ell  = lx[0] + 0.5;
    (void) W_gal(a, gg_cross_i[0], hoh0);
    (void) Pdelta(ell/fK, a);
    if (NULL != table_lin || NULL != table_dd_lin || 1 == alpha2) {
      (void) p_lin(ell/fK, a);
    }
    (void) gb1(0.1, 0);
    if (1 == mag) {
      // g_lens builds the efficiency table of every lens bin on its
      // first call, so one call here keeps that build out of the
      // parallel region
      (void) W_mag(a, fK, gg_cross_i[0]);
      (void) gbmag(0.1, 0);
    }
    if (1 == rsd) {
      (void) chi(limits.a_min);
      (void) a_chi(0.9);
      (void) W_RSD(100, 0.9, 0.95, 0);
    }
    if (1 == nonlinear_bias) {
      // the auto work's one-loop warm-up, so the FPT tables are current
      // for this cosmology before the parallel reads below
      (void) gb2(0.1, 0);
      (void) gbs2(0.1, 0);
      (void) gb3(0.1, 0);
      (void) gbK(0.1, 0);
      FPT_bias_tables();
    }
    if (1 == nlk) {
      get_FPT_kaiser();
    }
  }
  const double chi_a_min = (1 == rsd) ? chi(limits.a_min) : 0.0;

  // the ln k grid of the FPT tables and their white-noise constant
  // sigma4, read exactly as the auto work reads them
  double limbias[3] = {0.0, 0.0, 0.0};
  double s4 = 0.0;
  if (1 == nonlinear_bias) {
    limbias[0] = log(FPTbias.krange[RANGE_MIN]);
    limbias[1] = log(FPTbias.krange[RANGE_MAX]);
    limbias[2] = (limbias[1] - limbias[0])/FPTbias.N;
    s4 = FPTbias.sigma4;
  }

  // -------------------------------------------------------------------------
  // Precomputed tables. One kernel row per pair side: side 0 holds
  // bin i's values at the pair's nodes, side 1 bin j's.
  //
  // The per-(ell, node) table KG packs, per side, the RSD kernel; the
  // power spectrum and the separable linear spectrum are
  // side-independent.
  //
  //   WB[2 or 4][side][pair][node]   W_gal, b1; with the magnification
  //                                  row also W_mag, b_mag (rows 2, 3)
  //   WO[4][side][pair][node]        b2, bs2, b3, bK   (one-loop only)
  //   KG[side][pair][ell][node]      W_RSD (zero when rsd = 0)
  //   KP[pair][ell][node]            P_delta(k, a)
  //   KL[pair][ell][node]            separable linear spectrum
  //   KPL[pair][ell][node]           P_lin(k, a), the counterterm's
  //                                  spectrum in the full model
  //                                  (alpha_2 on only)
  //   MASKP[pair][ell][node]         the combined RSD reach mask
  //
  // The one-loop templates are not tabulated: stage 3 reads them once
  // per (pair, multipole, node), the same count a table would cost,
  // and the memory stays that of the linear model.
  // -------------------------------------------------------------------------
  double**** WB = (double****) malloc4d((1 == mag) ? 4 : 2, 2, npairs,
                                        npts_max);
  double**** WO = NULL;
  if (1 == nonlinear_bias) {
    WO = (double****) malloc4d(4, 2, npairs, npts_max);
  }
  double**** KG = NULL;
  if (1 == rsd) {
    KG = (double****) malloc4d(2, npairs, nell, npts_max);
  }
  double*** KP = (double***) malloc3d(npairs, nell, npts_max);
  double*** KL = NULL;
  if (NULL != table_lin || NULL != table_dd_lin) {
    KL = (double***) malloc3d(npairs, nell, npts_max);
  }
  double*** KPL = NULL;
  if (1 == alpha2 && NULL != table) {
    KPL = (double***) malloc3d(npairs, nell, npts_max);
  }
  double*** MASKP = (double***) malloc3d(npairs, nell, npts_max);

  // the pair pivot of the separable linear model (see the derivation)
  double apivw[GG_CROSS_MAX_PAIRS];
  double invgf2w[GG_CROSS_MAX_PAIRS];
  if (NULL != table_lin || NULL != table_dd_lin) {
    for (int n=0; n<npairs; n++) {
#ifdef COSMO2D_FKEM_PIVOT_Z0
      apivw[n] = 1.0;
#else
      apivw[n] = 1.0/(1.0 + 0.5*(zmean(gg_cross_i[n])
                                 + zmean(gg_cross_j[n])));
#endif
      const double gfp = growfac(apivw[n]);
      invgf2w[n] = 1.0/(gfp*gfp);
    }
  }

  #pragma omp parallel
  {
    // --- 1. lens weights and biases of both sides at the pair nodes ---
    // nowait: stage 2 writes disjoint tables and reads nothing this
    // stage writes, so a thread done here starts on it at once; the
    // barrier at the end of stage 2 protects stage 3, which reads both.
    #pragma omp for collapse(2) schedule(static) nowait
    for (int n=0; n<npairs; n++) {
      for (int p=0; p<npts_max; p++) {
        const cosmo_nodes* cn = &cn_all[n];
        if (p >= cn->npts) {
          continue; // padding node: this pair has fewer nodes
        }
        const double a = cn->data[CN_A][p];
        const double z = 1.0/a - 1.0;
        const double hoh0 = cn->data[CN_HOVERH0][p];
        const int bins[2] = {gg_cross_i[n], gg_cross_j[n]};
        for (int side=0; side<2; side++) {
          WB[0][side][n][p] = W_gal(a, bins[side], hoh0);
          WB[1][side][n][p] = gb1(z, bins[side]);
          if (1 == mag) {
            WB[2][side][n][p] = W_mag(a, cn->data[CN_FK][p], bins[side]);
            WB[3][side][n][p] = gbmag(z, bins[side]);
          }
          if (1 == nonlinear_bias) {
            WO[0][side][n][p] = gb2(z, bins[side]);
            WO[1][side][n][p] = gbs2(z, bins[side]);
            WO[2][side][n][p] = gb3(z, bins[side]);
            WO[3][side][n][p] = gbK(z, bins[side]);
          }
        }
      }
    }

    // --- 2. P(k, a), the linear model, RSD and the reach mask ---
    // One iteration = one (pair, multipole): it walks the pair's nodes,
    // reads the power spectra at the Limber wavenumber k = ell/fK, and
    // evaluates both bins' RSD kernels at the two radii the extended-
    // Limber recipe samples (chi_0 = fK, chi_1 = (l + 3/2)/k; the
    // physics note lives at the auto work function). The mask kills a
    // node when either bin's chi_1 would leave the distance table.
    #pragma omp for collapse(2) schedule(static)
    for (int n=0; n<npairs; n++) {
      for (int i=0; i<nell; i++) {
        const cosmo_nodes* cn = &cn_all[n];
        const double ell = lx[i] + 0.5;
        for (int p=0; p<cn->npts; p++) {
          const double a  = cn->data[CN_A][p];
          const double fK = cn->data[CN_FK][p];
          const double k  = ell/fK;
          KP[n][i][p] = Pdelta(k, a);
          if (NULL != KL) {
            const double gf = cn->data[CN_GROWFAC][p];
            KL[n][i][p] = gf*gf*invgf2w[n]*p_lin(k, apivw[n]);
          }
          if (NULL != KPL) {
            KPL[n][i][p] = p_lin(k, a);
          }
          double maskp = 1.0;
          if (1 == rsd) {
            const double chi_0 = fK;
            const double chi_1 = (ell + 1.0)/k;
            // stage 3 reads KG at every node and multiplies it by the
            // mask, so even a masked node must hold a defined value:
            // zero both kernels first (as the auto work function does)
            // instead of leaving freshly allocated memory unwritten
            KG[0][n][i][p] = 0.0;
            KG[1][n][i][p] = 0.0;
            if (chi_1 > chi_a_min) {
              maskp = 0.0;
            }
            else {
              const double a_0 = a_chi(chi_0);
              const double a_1 = a_chi(chi_1);
              KG[0][n][i][p] = W_RSD(ell, a_0, a_1, gg_cross_i[n]);
              KG[1][n][i][p] = W_RSD(ell, a_0, a_1, gg_cross_j[n]);
              if (1 == sel) {
                // the selection's mu^2 part rides each RSD kernel
                KG[0][n][i][p] += gsel(gg_cross_i[n])*
                    W_RSD_unit(ell, a_0, a_1, gg_cross_i[n]);
                KG[1][n][i][p] += gsel(gg_cross_j[n])*
                    W_RSD_unit(ell, a_0, a_1, gg_cross_j[n]);
              }
            }
          }
          if (1 == gg_kwin.active) {
            // the k window, as in the auto work function: the node
            // threshold, or the pair's own inside a non-Limber core
            const double K = (1 == gg_kwin.per_bin) ?
                             gg_kwin.Kpair[n] :
                             gg_kwin.kmax/cn->data[CN_GROWFAC][p];
            maskp *= gg_kwin_pass(k, K);
          }
          MASKP[n][i][p] = maskp;
        }
      }
    }

    // --- 3. the pair Limber sums ---
    // One iteration owns one (pair, multipole) entry of every output
    // table, so no two threads ever write the same entry, and the sum
    // over the pair's quadrature nodes runs serially in node order -
    // the floating-point additions happen in the same order at any
    // thread count (the determinism rule of the auto work). Stages 1
    // and 2 tabulated the linear model; this loop reads those tables,
    // looks up the one-loop templates when they are on, and
    // accumulates.
    #pragma omp for collapse(2) schedule(static)
    for (int n=0; n<npairs; n++) {
      for (int i=0; i<nell; i++) {
        const cosmo_nodes* cn = &cn_all[n];
        const double ell = lx[i] + 0.5; // Limber: k = (l + 1/2)/fK
        // the multipole factor of the convergence, l(l+1)/(l+1/2)^2:
        // the angular Laplacian's l(l+1) over the Limber (l+1/2)^2,
        // built per ell as the auto work's callers build it
        const double ep = lx[i]*(lx[i] + 1.)/(ell*ell);
        // the four requested integrals of this (pair, multipole); an
        // output passed as NULL is never accumulated or stored
        double sum    = 0.0; // full kernels     x nonlinear P_delta
        double sumlin = 0.0; // full kernels     x separable linear P
        double sumdd  = 0.0; // density kernels  x nonlinear P_delta
        double sumddl = 0.0; // density kernels  x separable linear P
        // the counterterm of the full model (x P_lin(k, a)) and of the
        // linear term (x the separable P_lin), in sums of their own so
        // the four above keep their exact order
        double sumct    = 0.0;
        double sumctlin = 0.0;
        // the nonlinear Kaiser loops of the linear term, likewise
        double sumnlk   = 0.0;
        const double alpha2_i = (1 == alpha2) ? galpha2(gg_cross_i[n]) : 0.0;
        const double alpha2_j = (1 == alpha2) ? galpha2(gg_cross_j[n]) : 0.0;
        // each side's A_sel/3, the selection's shift of b1
        const double dsel_i = (1 == sel) ? gsel(gg_cross_i[n])/3.0 : 0.0;
        const double dsel_j = (1 == sel) ? gsel(gg_cross_j[n])/3.0 : 0.0;
        for (int p=0; p<cn->npts; p++) {
          // the Limber measure at this node: the Gauss-Legendre weight
          // (already scaled to its panel by the node builder) times
          // dchi/da over fK^2 - the "da (dchi/da) / fK^2" prefactor of
          // the derivation at the top of this function
          const double fK = cn->data[CN_FK][p];
          const double wt = cn->data[CN_WT][p]*cn->data[CN_DCHIDA][p]/
                            (fK*fK);
          // 0 where either bin's extended-Limber RSD evaluation would
          // leave the distance table (set by stage 2), 1 elsewhere;
          // multiplying by it keeps the node count and summation order
          // fixed instead of branching per node
          const double maskp = MASKP[n][i][p];
          // each side's density coefficient: b1 (WB row 1), or
          // b1 - A_sel/3 with the selection term on - side 0 is bin i,
          // side 1 is bin j, each with its own bias
          const double b1e_i = (1 == sel) ?
            WB[1][0][n][p] - dsel_i : WB[1][0][n][p];
          const double b1e_j = (1 == sel) ?
            WB[1][1][n][p] - dsel_j : WB[1][1][n][p];
          // each side's density kernel: the lens weight W_gal (WB row
          // 0) times that coefficient
          const double dd_i = WB[0][0][n][p]*b1e_i;
          const double dd_j = WB[0][1][n][p]*b1e_j;
          // each side's RSD kernel, tabulated by stage 2; with RSD off
          // KG is NULL, and the ternary keeps the read unreachable
          const double rsd_i = (1 == rsd) ? KG[0][n][i][p] : 0.0;
          const double rsd_j = (1 == rsd) ? KG[1][n][i][p] : 0.0;
          // the full kernel of each bin; the auto work squares one
          // such kernel, a pair multiplies two different ones
          const double K_i = dd_i + rsd_i;
          const double K_j = dd_j + rsd_j;
          // each side's magnification row W_mag*ep*b_mag (WB rows 2 and
          // 3), added to its kernel for the full and linear sums only.
          // With mag = 0 the kernels stay K_i, K_j as they were, so the
          // sums below are the build without magnification bit for bit.
          const double KM_i = (1 == mag) ?
            K_i + WB[2][0][n][p]*ep*WB[3][0][n][p] : K_i;
          const double KM_j = (1 == mag) ?
            K_j + WB[2][1][n][p]*ep*WB[3][1][n][p] : K_j;
          // the redshift-space counterterm (has_alpha2_galaxies): each
          // bin's RSD kernel against the other bin's linear kernel
          // K = W_gal*b1 + W_RSD, half from each side, times k^2
          if (1 == alpha2) {
            const double k  = ell/fK;
            const double ct = 0.5*k*k*(alpha2_j*K_i*rsd_j +
                                       alpha2_i*rsd_i*K_j);
            if (NULL != table) {
              sumct    += wt*maskp*ct*KPL[n][i][p];
            }
            if (NULL != table_lin) {
              sumctlin += wt*maskp*ct*KL[n][i][p];
            }
          }
          // the nonlinear Kaiser loops (nl_kaiser_limber): each bin's
          // density row against the other's RSD row, and the two RSD rows
          if (1 == nlk) {
            double tdt;
            double ttt;
            nl_kaiser_limber(ell/fK, cn->data[CN_GROWFAC][p], &tdt, &ttt);
            const double loop = (dd_i*rsd_j + rsd_i*dd_j)*tdt +
                                rsd_i*rsd_j*ttt;
            sumnlk += wt*maskp*loop;
          }
          // full or density-only kernels, against the nonlinear
          // spectrum (KP) or the separable linear model (KL): the
          // non-Limber split subtracts these tables, so they must
          // come from exactly these nodes, this mask and this
          // summation order for its high-l cancellation to hold
          if (0 == nonlinear_bias) {
            if (NULL != table) {
              sum    += wt*maskp*KM_i*KM_j*KP[n][i][p];
            }
            if (NULL != table_lin) {
              sumlin += wt*maskp*KM_i*KM_j*KL[n][i][p];
            }
            if (NULL != table_dd) {
              sumdd  += wt*maskp*dd_i*dd_j*KP[n][i][p];
            }
            if (NULL != table_dd_lin) {
              sumddl += wt*maskp*dd_i*dd_j*KL[n][i][p];
            }
            continue;
          }

          // --- one-loop bias (steps 4 and 5 of the derivation) ---
          // The six FPT templates at the Limber wavenumber, with the
          // auto work's sigma4 subtractions (the derivation of those
          // constants lives there). Outside the tables' k range a
          // template is zero, as in the auto work.
          const double PK  = KP[n][i][p];
          const double k   = ell/fK;
          const double lnk = log(k);
          const int in = (lnk >= limbias[0] && lnk <= limbias[1]);
          const int N  = FPTbias.N;
          const double* lb = limbias;
          const double d1d2 = in ?
            interpol1d(FPTbias.tab[0], N, lb[0], lb[1], lb[2], lnk) : 0.0;
          const double d2d2 = in ?
            interpol1d(FPTbias.tab[1], N, lb[0], lb[1], lb[2], lnk)
              - 2.*s4 : 0.0;
          const double d1s2 = in ?
            interpol1d(FPTbias.tab[2], N, lb[0], lb[1], lb[2], lnk) : 0.0;
          const double d2s2 = in ?
            interpol1d(FPTbias.tab[3], N, lb[0], lb[1], lb[2], lnk)
              - 4./3.*s4 : 0.0;
          const double s2s2 = in ?
            interpol1d(FPTbias.tab[4], N, lb[0], lb[1], lb[2], lnk)
              - 8./9.*s4 : 0.0;
          const double d1p3 = in ?
            interpol1d(FPTbias.tab[5], N, lb[0], lb[1], lb[2], lnk) : 0.0;

          // every loop term grows as D^4, D the growth factor at the node
          const double gf = cn->data[CN_GROWFAC][p];
          const double g4 = gf*gf*gf*gf;

          // each side's biases: b1 (WB row 1), then b2, bs2, b3, bK
          const double b1i = WB[1][0][n][p];
          const double b1j = WB[1][1][n][p];
          const double b2i = WO[0][0][n][p];
          const double b2j = WO[0][1][n][p];
          const double bsi = WO[1][0][n][p];
          const double bsj = WO[1][1][n][p];
          const double b3i = WO[2][0][n][p];
          const double b3j = WO[2][1][n][p];
          const double bki = WO[3][0][n][p];
          const double bkj = WO[3][1][n][p];

          // the density weights alone, which the loop terms multiply
          const double wg_i = WB[0][0][n][p];
          const double wg_j = WB[0][1][n][p];

          if (NULL != table) {
            // the pair's one-loop spectrum: each auto coefficient with
            // its two biases shared between the bins (step 4)
            const double loop_ij =
              g4*(0.5*(b1i*b2j + b2i*b1j)*d1d2 + 0.25*b2i*b2j*d2d2 +
                  0.5*(b1i*bsj + bsi*b1j)*d1s2 +
                  0.25*(b2i*bsj + bsi*b2j)*d2s2 + 0.25*bsi*bsj*s2s2 +
                  0.5*(b1i*b3j + b3i*b1j)*d1p3) +
              (b1i*bkj + bki*b1j)*k*k*PK;
            // Magnification keeps the adopted tree-level prescription
            // (the auto work's convention): the galaxy-matter spectrum
            // entering the lensing rows is b1 P_delta, so magnification
            // appears in the KM_i KM_j PK product alone and the loop
            // terms multiply only the density weights. One-loop bias
            // corrections to galaxy-matter also exist at the retained
            // order P_lin^2 - projecting along the line of sight does
            // not raise their perturbative order - but this model does
            // not evaluate them. A modeling choice, not a consequence
            // of order counting.
            sum += wt*maskp*(KM_i*KM_j*PK + wg_i*wg_j*loop_ij);
          }
          if (NULL != table_lin) {
            sumlin += wt*maskp*KM_i*KM_j*KL[n][i][p];
          }
          if (NULL != table_dd) {
            // each bin's own P_g, term by term the spectrum the low-rank
            // factorization builds (step 5): the templates without the
            // sigma4 subtractions, i.e. the subtracted sum plus
            // (sigma4/2) D^4 (b2 + 2 bs2/3)^2 inside the FPT k range,
            // with the factorization's floor as a guard
            const double ci = b2i + (2.0/3.0)*bsi;
            const double cj = b2j + (2.0/3.0)*bsj;
            const double loop_ii =
              g4*(b1i*b2i*d1d2 + 0.25*b2i*b2i*d2d2 + b1i*bsi*d1s2 +
                  0.5*b2i*bsi*d2s2 + 0.25*bsi*bsi*s2s2 + b1i*b3i*d1p3 +
                  (in ? 0.5*s4*ci*ci : 0.0)) +
              2.0*b1i*bki*k*k*PK;
            const double loop_jj =
              g4*(b1j*b2j*d1d2 + 0.25*b2j*b2j*d2d2 + b1j*bsj*d1s2 +
                  0.5*b2j*bsj*d2s2 + 0.25*bsj*bsj*s2s2 + b1j*b3j*d1p3 +
                  (in ? 0.5*s4*cj*cj : 0.0)) +
              2.0*b1j*bkj*k*k*PK;
            const double Pg_i = fmax(b1e_i*b1e_i*PK + loop_ii,
                                     1.0e-15*b1i*b1i*PK);
            const double Pg_j = fmax(b1e_j*b1e_j*PK + loop_jj,
                                     1.0e-15*b1j*b1j*PK);
            sumdd += wt*maskp*wg_i*wg_j*sqrt(Pg_i*Pg_j);
          }
          if (NULL != table_dd_lin) {
            sumddl += wt*maskp*dd_i*dd_j*KL[n][i][p];
          }
        }
        if (1 == alpha2) {
          sum    += sumct;
          sumlin += sumctlin;
        }
        if (1 == nlk) {
          sumlin += sumnlk;
        }
        if (NULL != table) {
          table[n][i] = sum;
        }
        if (NULL != table_lin) {
          table_lin[n][i] = sumlin;
        }
        if (NULL != table_dd) {
          table_dd[n][i] = sumdd;
        }
        if (NULL != table_dd_lin) {
          table_dd_lin[n][i] = sumddl;
        }
      }
    }
  }

  free((void*) WB);
  if (NULL != WO) {
    free((void*) WO);
  }
  if (NULL != KG) {
    free((void*) KG);
  }
  free((void*) KP);
  if (NULL != KL) {
    free((void*) KL);
  }
  if (NULL != KPL) {
    free((void*) KPL);
  }
  free((void*) MASKP);
}

// ---------------------------------------------------------------------------
// Cross-pair Limber C_l^gg at explicit multipoles: builds the pair
// nodes, runs the batch above for the full model alone, and releases
// the nodes. The node build is a few thousand chi/growth reads per
// pair - no caching, so there is no invalidation state to maintain.
//
// Parameters:
//   ells - multipole values (length nell)
//   nell - number of multipole values
//   out  - output [gg_cross_npairs][nell]
// ---------------------------------------------------------------------------
static void C_gg_cross_tomo_limber_nointerp_ells(
    const double* ells,  // multipole values (length nell)
    const int nell,      // number of multipole values
    double** out         // output [gg_cross_npairs][nell]
  )
{
  const int npairs = gg_cross_npairs;
  // the pair panels' Gauss-Legendre rule (gg_pair_glrule: cached,
  // owned there, never freed here)
  const gsl_integration_glfixed_table* w = gg_pair_glrule();

  cosmo_nodes* cn_all =
      (cosmo_nodes*) malloc(sizeof(cosmo_nodes)*npairs);
  if (NULL == cn_all) {
    log_fatal("array allocation failed");
    exit(1);
  }
  for (int n=0; n<npairs; n++) {
    cn_all[n] = create_cosmo_nodes_lens_pair(gg_cross_i[n],
                                             gg_cross_j[n], w);
  }

  C_gg_cross_tomo_limber_work(cn_all, ells, nell, out,
                              NULL, NULL, NULL);

  for (int n=0; n<npairs; n++) {
    free_cosmo_nodes(&cn_all[n]);
  }
  free(cn_all);
}

// ============================================================================
// FKEM WITH CROSS PAIRS: the thin-bin twin of C_cl_tomo_core
// ============================================================================
// With a pair list installed and the low-rank path off, C_gg_tomo_ells
// dispatches here. The twin computes, in one run of transforms:
//
//   - the autos: C_cl_tomo_core's FKEM split, bitwise;
//   - every installed pair: the same split with the two bins' kernels.
//
// Why a twin rather than an extension of C_cl_tomo_core: every project
// without pairs keeps its exact code path and array sizes, and the
// thin-bin needs live next to the low-rank engine that shares them.
//
// What differs from C_cl_tomo_core (its header documents the rest):
//
//   - Fourier only, tol = 0: no early exit, no freeze points;
//   - pooled storage (C_cl_tomo_lowrank_core's storage comment): memory
//     grows with one block of 16 multipoles, not with the cap times the
//     chi grid, so the cap can rise on a refined grid;
//   - the clustering transform copy cfftlog_ells_p2_lowrank (flattened
//     scheduling for many bins; identical arithmetic);
//   - the pair pass after each block's autos.
//
// Per pair (i, j), the auto's squared kernel becomes the product of the
// two bins' kernels:
//
//   Clx = (2/pi) dlnk sum_q F_i F_j k^3 P_lin(k, a_pair)/D(a_pair)^2
//         - C_l^limber(i, j; separable linear).
//
// That is the pair's non-Limber correction: the Fourier entry stashes
// it, and C_gg_cross_tomo_ells adds it to the pair Limber value, as the
// auto splice adds Cl - CLnl.
//
// The pair pivot a_pair is the midpoint of the two bins' mean redshifts,
// the pivot of the pair Limber batch, so the split cancels at high l
// (the rule the autos obey per bin).
// ============================================================================

// ---------------------------------------------------------------------------
// The twin core (the section comment above says what differs from
// C_cl_tomo_core).
//
// Parameters:
//   Cl    - output [clustering_nbin][>= LMAX_NOLIMBER]: the FKEM C_l of
//           every bin at the run multipoles
//   Clx   - output [gg_cross_npairs][>= LMAX_NOLIMBER]: the pair
//           corrections at the run multipoles
//   runs  - runs of integer multipoles [2*nruns], as for C_cl_tomo_core
//   nruns - number of runs
//
// Returns:
//   CLnl, the auto Limber C_l(P_delta) at the run multipoles, indexed
//   CLnl[i][l] (static: valid until the next call)
// ---------------------------------------------------------------------------
static double** C_cl_tomo_fkem_pairs_core(
    double* const* const Cl,    // output [nbins][>= LMAX_NOLIMBER]
    double* const* const Clx,   // output [npairs][>= LMAX_NOLIMBER]
    const int* const runs,      // runs of multipoles [2*nruns]
    const int nruns             // number of runs
  )
{
  static uint64_t cache[MAX_SIZE_ARRAYS];
  static double* x = NULL;
  static double*** fx = NULL;         // radial kernels [SIZE1][3][nchi]
  static double*** y = NULL;          // row view: y[i] == y_rows for all i
  static double** y_rows = NULL;      // shared wavenumber grid [LNL][nchi]
  static double**** Fy = NULL;        // view [SIZE1][3][LNL] -> pool rows
  static double**** Fy_pool = NULL;   // data [SIZE1][3][BLOCK][nchi]
  static double*** vres_pool = NULL;  // auto integrands [nbins][BLOCK][nchi]
  static double*** vresx_pool = NULL; // pair integrands [npairs][BLOCK][nchi]
  static double** CLnl = NULL;        // auto Limber, full model [nbins][LNL]
  static double** CLlin = NULL;       // auto Limber splice reference
                                      // (separable base + enabled extras)
  static double** CLlinx = NULL;      // pair Limber splice reference
  static double* lx = NULL;
  static config cfg[3];

  const int nbins  = redshift.clustering_nbin;
  const int npairs = gg_cross_npairs;
  const int nchi   = Ntable.NL_Nchi;
  const int LNL    = limits.LMAX_NOLIMBER;
  const int BLOCK  = 16; // multipoles per block: the l extent of the pools
                         // and the longest run the caller may pass
  // the nonlinear Kaiser rows (nl_kaiser_rows): bin i's D^2 row is
  // nbins + i, its D^3 row 2 nbins + i; they need the RSD row, so they
  // follow its gate
  const int nlk = (1 == use_nonlinear_kaiser_GG &&
                   1 == include_RSD_GG &&
                   0 == include_HOD_GX) ? 1 : 0;
  const int SIZE1 = (1 == nlk) ? 3*nbins : nbins; // radial rows

  if (npairs <= 0) {
    log_fatal("C_cl_tomo_fkem_pairs_core called with no pair list");
    exit(1);
  }
  if (NULL == x ||
      fdiff2(cache[0], Ntable.random) ||
      cache[1] != (uint64_t) nbins ||
      cache[2] != (uint64_t) LNL ||
      cache[3] != (uint64_t) npairs ||
      cache[4] != (uint64_t) SIZE1)
  {
    if (x != NULL) free((void*) x);
    x = (double*) malloc1d(nchi);
    if (fx != NULL) free((void*) fx);
    fx = (double***) malloc3d(SIZE1, 3, nchi);
    // y: the grid (k+1)/x is the same for every bin, so every row aliases
    // one shared table, which the transform fills once
    if (y_rows != NULL) free((void*) y_rows);
    y_rows = (double**) malloc2d(LNL, nchi);
    if (y != NULL) free((void*) y);
    y = (double***) malloc(sizeof(double**) * SIZE1);
    if (NULL == y) {
      log_fatal("array allocation failed"); exit(1);
    }
    for (int i=0; i<SIZE1; i++) {
      y[i] = y_rows;
    }
    // Fy: an absolute-l pointer view (no data) over a one-block pool; the
    // l slots are rewired to pool rows before every block
    if (Fy_pool != NULL) free((void*) Fy_pool);
    Fy_pool = (double****) malloc4d(SIZE1, 3, BLOCK, nchi);
    if (Fy != NULL) free((void*) Fy);
    Fy = (double****) malloc3d_ptr(SIZE1, 3, LNL);
    if (vres_pool != NULL) free((void*) vres_pool);
    vres_pool = (double***) malloc3d(nbins, BLOCK, nchi);
    if (vresx_pool != NULL) free((void*) vresx_pool);
    vresx_pool = (double***) malloc3d(npairs, BLOCK, nchi);
    if (CLnl != NULL) free((void*) CLnl);
    CLnl = (double**) malloc2d(nbins, LNL);
    if (CLlin != NULL) free((void*) CLlin);
    CLlin = (double**) malloc2d(nbins, LNL);
    if (CLlinx != NULL) free((void*) CLlinx);
    CLlinx = (double**) malloc2d(npairs, LNL);
    if (lx != NULL) free((void*) lx);
    lx = (double*) malloc1d(LNL);
    // C_cl_tomo_core's FFTLog configurations (its comment explains why
    // N_pad scales with nchi): density, RSD, magnification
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
    cache[0] = Ntable.random;
    cache[1] = (uint64_t) nbins;
    cache[2] = (uint64_t) LNL;
    cache[3] = (uint64_t) npairs;
    cache[4] = (uint64_t) SIZE1;
  }

  // The chi grid of C_cl_tomo_core: z = 0.002 to NL_zmax, log-spaced, in Mpc.
  const double real_coverH0 = cosmology.coverH0/cosmology.h0;
  const double chi_min = chi(1./(1.0 + 0.002))*real_coverH0; // Mpc
  const double chi_max =
    chi(1./(1.0 + Ntable.NL_zmax))*real_coverH0; // Mpc
  const double dlnchi  = log(chi_max/chi_min) / ((double) nchi - 1.0);
  const double dlnk    = dlnchi;
  { // INIT: make sure static init variables inside the funcs are defined
    const double chi = chi_min/real_coverH0;
    const double a   = a_chi(chi);
    const double z   = 1. / a - 1.;
    const double fK = chi;
    (void) growfac_all(a);
    (void) hoverh0(a);
    for (int i=0; i<nbins; i++) {
      (void) nz_lens_photoz(z,i);
      (void) W_mag(a,fK,i);
      (void) gb1(z,i);
    }
    (void) gbmag(0.,0); (void) p_lin(0.1, 1.0);
    if (1 == nlk) {
      get_FPT_kaiser();
    }
  }

  // the run multipoles, validated first: ascending, inside the cap, none
  // longer than the pools
  int nlx = 0;
  for (int r=0; r<nruns; r++) {
    if (runs[2*r] < 0 ||
        runs[2*r+1] > LNL ||
        runs[2*r+1] <= runs[2*r] ||
        runs[2*r+1] - runs[2*r] > BLOCK ||
        (r > 0 && runs[2*r] < runs[2*r-1])) {
      log_fatal("bad multipole run %d: [%d, %d)", r, runs[2*r], runs[2*r+1]);
      exit(1);
    }
    for (int l=runs[2*r]; l<runs[2*r+1]; l++) {
      lx[nlx++] = (double) l;
    }
  }

  // The Limber terms at the run multipoles, indexed by integer l: the
  // autos' full model and separable-linear counterpart (C_cl_tomo_core's
  // batch), then the pairs' separable-linear term (the pair batch, on
  // panel nodes over each pair's union support).
  {
    double** tnl  = (double**) malloc2d(nbins, nlx);
    double** tlin = (double**) malloc2d(nbins, nlx);
    gg_kwin.per_bin = 1; // the bin's step, as the FFTLog sum (gg_kwin)
    C_gg_tomo_limber_nl_lin_nointerp_ells(lx, nlx, nbins, tnl, tlin);
    gg_kwin.per_bin = 0;
    for (int i=0; i<nbins; i++) {
      for (int m=0; m<nlx; m++) {
        const int l = (int) lx[m];
        CLnl[i][l]  = tnl[i][m];
        CLlin[i][l] = tlin[i][m];
      }
    }
    free((void*) tnl);
    free((void*) tlin);
  }
  {
    // the pair panels' Gauss-Legendre rule (gg_pair_glrule: cached,
    // owned there, never freed here)
    const gsl_integration_glfixed_table* w = gg_pair_glrule();
    cosmo_nodes* cnx = (cosmo_nodes*) malloc(sizeof(cosmo_nodes)*npairs);
    if (NULL == cnx) {
      log_fatal("array allocation failed");
      exit(1);
    }
    for (int n=0; n<npairs; n++) {
      cnx[n] = create_cosmo_nodes_lens_pair(gg_cross_i[n], gg_cross_j[n], w);
    }
    double** tlinx = (double**) malloc2d(npairs, nlx);
    gg_kwin.per_bin = 1; // the pair's step, as the FFTLog sum (gg_kwin)
    C_gg_cross_tomo_limber_work(cnx, lx, nlx, NULL, tlinx, NULL, NULL);
    gg_kwin.per_bin = 0;
    for (int n=0; n<npairs; n++) {
      for (int m=0; m<nlx; m++) {
        CLlinx[n][(int) lx[m]] = tlinx[n][m];
      }
    }
    free((void*) tlinx);
    for (int n=0; n<npairs; n++) {
      free_cosmo_nodes(&cnx[n]);
    }
    free(cnx);
  }

  // The radial kernels of C_cl_tomo_core (its header defines the three
  // slots and the Limber lens range they live on).
  double zlo[nbins];
  double zhi[nbins];
  for (int i=0; i<nbins; i++) {
    zlo[i] = 1./amax_lens(i) - 1.;
    zhi[i] = 1./amin_lens(i) - 1.;
  }
  const int rsd = (1 == include_RSD_GG && 0 == include_HOD_GX) ? 1 : 0;
  // the redshift-space counterterm and each bin's alpha_2
  // (has_alpha2_galaxies)
  const int alpha2 = has_alpha2_galaxies();
  double alpha2_bin[nbins];
  for (int i=0; i<nbins; i++) {
    alpha2_bin[i] = (1 == alpha2) ? galpha2(i) : 0.0;
  }
  // the selection term and each bin's A_sel (has_selection_galaxies)
  const int sel = has_selection_galaxies();
  double sel_bin[nbins];
  for (int i=0; i<nbins; i++) {
    sel_bin[i] = (1 == sel) ? gsel(i) : 0.0;
  }

  #pragma omp parallel for schedule(static)
  for (int j=0; j<nchi; j++) {
    x[j] = chi_min * exp(dlnchi * j);
    const double chi = x[j]/real_coverH0;
    const double a   = a_chi(chi);
    const double z   = 1. / a - 1.;
    const double hoverh0_a = hoverh0(a);
    const double fK = chi;
    struct growths growfac_a = growfac_all(a);
    const double D = growfac_a.D;
    const double f = growfac_a.f;
    for (int i=0; i<nbins; i++) {
      if (z < zlo[i] || z > zhi[i]) {
        fx[i][0][j] = 0.;
        fx[i][1][j] = 0.;
        fx[i][2][j] = 0.;
      }
      else {
        const double pf = nz_lens_photoz(z,i);
        const double WM = W_mag(a, fK, i);
        if (1 == sel) {
          // the selection term (has_selection_galaxies): b1 - A_sel/3 in
          // the density row, f + A_sel in the RSD row
          fx[i][0][j] =  chi*pf*D*hoverh0_a*(gb1(z,i) - sel_bin[i]/3.0);
          fx[i][1][j] = -chi*pf*D*hoverh0_a*(f + sel_bin[i]);
        }
        else {
          fx[i][0][j] =  chi*pf*D*hoverh0_a*gb1(z,i);
          fx[i][1][j] = (1 == rsd) ? -chi*pf*D*hoverh0_a*f : 0.0;
        }
        fx[i][2][j] = (WM/fK/(real_coverH0*real_coverH0))*D; // [Mpc^-2]
      }
      if (1 == nlk) {
        nl_kaiser_rows(fx, i, nbins + i, 2*nbins + i, j, D);
      }
    }
  }

  int is_bmag_zero = 1;
  for (int i=0; i<nbins; i++) {
    if (fabs(gbmag(0.,i)) > 1.e-12) {
      is_bmag_zero = 0;
    }
  }

  // FFT sizes per slot, as in C_cl_tomo_core: padded length rounded up
  // to an even size with only the prime factors 2, 3, 5 and 7, with a
  // length beyond INT_MAX rejected instead of truncated in the int
  // slot; C_cl_tomo_core tells the story
  const int SIZE2 = (is_bmag_zero == 0) ? 3 : 2;
  int Nmax = 0;
  int N[SIZE2][3];
  for(int j=0; j<SIZE2; j++) {
    N[j][0] = cfg[j].N_pad;
    N[j][1] = nchi;
    long raw = 2L*N[j][0] + N[j][1];
    long nfft = next_even_fft_size_radix7(raw);
    if (nfft > INT_MAX) {
      log_fatal("C_cl_tomo_fkem_pairs_core: even FFT length %ld exceeds "
                "INT_MAX", nfft);
      exit(1);
    }
    N[j][2] = (int) nfft;
    if (N[j][2] > Nmax)
      Nmax = N[j][2];
  }

  fftw_complex** toutfwd = (fftw_complex**) malloc2d_fftwc(SIZE1*SIZE2,
                                                           Nmax/2+1);
  double** eta_m = (double**) malloc2d(SIZE2, Nmax/2+1);

  // the FKEM pivots: per bin at its mean redshift (C_cl_tomo_core), per
  // pair at the midpoint of the two means (the pair Limber batch's
  // formula; keep the two in step)
  double apiv[nbins];
  double invgf2piv[nbins];
  for (int i=0; i<nbins; i++) {
#ifdef COSMO2D_FKEM_PIVOT_Z0
    apiv[i] = 1.0;
#else
    apiv[i] = 1.0/(1.0 + zmean(i));
#endif
    const double gfp = growfac(apiv[i]);
    invgf2piv[i] = 1.0/(gfp*gfp);
  }
  double apivx[npairs];
  double invgf2x[npairs];
  for (int n=0; n<npairs; n++) {
#ifdef COSMO2D_FKEM_PIVOT_Z0
    apivx[n] = 1.0;
#else
    apivx[n] = 1.0/(1.0 + 0.5*(zmean(gg_cross_i[n]) + zmean(gg_cross_j[n])));
#endif
    const double gfp = growfac(apivx[n]);
    invgf2x[n] = 1.0/(gfp*gfp);
  }

  // the loop rows have no magnification slot; without them every slot
  // is active (SIZE2 already drops the mag slot when bmag = 0)
  int** active = NULL;
  double*** tmpl = NULL; // the loop templates of a block [4][BLOCK][nchi]
  if (1 == nlk) {
    active = (int**) malloc2d_int(SIZE1, SIZE2);
    for (int i=0; i<SIZE1; i++) {
      for (int jj=0; jj<SIZE2; jj++) {
        active[i][jj] = (i < nbins || jj < 2) ? 1 : 0;
      }
    }
    tmpl = (double***) malloc3d(4, BLOCK, nchi);
  }

  cfftlog_ells_p1((double* const) x,
                  (double* const* const* const) fx,
                  nchi,
                  cfg,
                  (fftw_complex* const* const) toutfwd,
                  (double* const* const) eta_m,
                  N,
                  Nmax,
                  (const int* const* const) active,
                  SIZE1,
                  SIZE2);

  // the transform's row-skip flags: tol = 0, so no row is ever skipped
  int converged[SIZE1];
  for (int i=0; i<SIZE1; i++) {
    converged[i] = 0;
  }

  for (int r=0; r<nruns; r++)
  {
    const int ks = runs[2*r];
    const int ke = runs[2*r+1];

    // Point this block's l slots into the pool: the transform writes
    // Fy[i][j][k] (k in [ks, ke)) into pool row k - ks, and the loops
    // below read the same pointers. All three slots are wired: the
    // magnification slot is zeroed below when the transform skips it.
    for (int i=0; i<SIZE1; i++) {
      for (int j=0; j<3; j++) {
        for (int k=ks; k<ke; k++) {
          Fy[i][j][k] = Fy_pool[i][j][k - ks];
        }
      }
    }

    cfftlog_ells_p2_lowrank((double* const) x,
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
                            converged,
                            (const int* const* const) active,
                            SIZE1,
                            SIZE2);
    if (1 == nlk) {
      nl_kaiser_templates_block(y_rows, ks, ke, nchi, real_coverH0, tmpl);
    }
    // with SIZE2 = 2 the transform never writes the magnification slot,
    // and its pool rows hold an earlier block's numbers: zero them, as
    // C_cl_tomo_core does (the assembly reads the slot unconditionally)
    if (0 != is_bmag_zero) {
      for (int i=0; i<nbins; i++) {
        for (int k=ks; k<ke; k++) {
          for (int q=0; q<nchi; q++) {
            Fy[i][2][k][q] = 0.0;
          }
        }
      }
    }

    // the autos: C_cl_tomo_core's integrand and sum, line for line
    for (int i=0; i<nbins; i++) {
      #pragma omp parallel for collapse(2) schedule(static)
      for (int k=ks; k<ke; k++) {
        for (int q=0; q<nchi; q++) {
          const double ell_prefactor = k * (k + 1.);
          const double ty    = y_rows[k][q];
          const double k1cH0 = ty*real_coverH0;
          const double bmag = gbmag(0.,i);
          const double F = Fy[i][0][k][q] + Fy[i][1][k][q] +
                           bmag*ell_prefactor*Fy[i][2][k][q]/(ty*ty);
          const double plin = p_lin(k1cH0, apiv[i]);
          vres_pool[i][k - ks][q] = F*F*(k1cH0*k1cH0*k1cH0)*
                                    plin*invgf2piv[i];
          if (1 == alpha2) {
            // the counterterm, as in C_cl_tomo_core
            const double R = Fy[i][1][k][q];
            const double delta1 = Fy[i][0][k][q] + R;
            const double ct = alpha2_bin[i]*k1cH0*k1cH0*delta1*R;
            vres_pool[i][k - ks][q] += ct*(k1cH0*k1cH0*k1cH0)*
                                       plin*invgf2piv[i];
          }
          if (1 == nlk) {
            // the one-loop velocity spectra (nl_kaiser_loop)
            const double v[6] = {Fy[i][0][k][q], Fy[i][1][k][q],
                                 Fy[nbins + i][0][k][q],
                                 Fy[nbins + i][1][k][q],
                                 Fy[2*nbins + i][0][k][q],
                                 Fy[2*nbins + i][1][k][q]};
            const double t[4] = {tmpl[0][k - ks][q], tmpl[1][k - ks][q],
                                 tmpl[2][k - ks][q], tmpl[3][k - ks][q]};
            vres_pool[i][k - ks][q] += nl_kaiser_loop(v, v, t)*
                                       (k1cH0*k1cH0*k1cH0);
          }
          if (1 == gg_kwin.active) { // the bin's step (see gg_kwin)
            vres_pool[i][k - ks][q] *= gg_kwin_pass(k1cH0, gg_kwin.Kbin[i]);
          }
        }
      }
      #pragma omp parallel for
      for (int k=ks; k<ke; k++) {
        const double tcl = simd_array_sum(vres_pool[i][k - ks], nchi);
        Cl[i][k] = tcl * dlnk * 2. / M_PI + CLnl[i][k] - CLlin[i][k];
      }
    }

    // the pairs (the Clx formula of the section comment). F_b assembles
    // bin b's kernel exactly as the auto loop does; each (pair,
    // multipole) writes only its own pool row and Clx entry, so the
    // parallel loop is deterministic.
    #pragma omp parallel for collapse(2) schedule(static)
    for (int n=0; n<npairs; n++) {
      for (int k=ks; k<ke; k++) {
        const int bi = gg_cross_i[n];
        const int bj = gg_cross_j[n];
        const double ell_prefactor = k * (k + 1.);
        const double bmag_i = gbmag(0., bi);
        const double bmag_j = gbmag(0., bj);
        const double* restrict ty = y_rows[k];
        double* restrict vrx = vresx_pool[n][k - ks];
        for (int q=0; q<nchi; q++) {
          const double tyq = ty[q];
          const double k1cH0 = tyq*real_coverH0;
          const double F_i = Fy[bi][0][k][q] + Fy[bi][1][k][q] +
              bmag_i*ell_prefactor*Fy[bi][2][k][q]/(tyq*tyq);
          const double F_j = Fy[bj][0][k][q] + Fy[bj][1][k][q] +
              bmag_j*ell_prefactor*Fy[bj][2][k][q]/(tyq*tyq);
          const double plin = p_lin(k1cH0, apivx[n]);
          vrx[q] = F_i*F_j*(k1cH0*k1cH0*k1cH0)*plin*invgf2x[n];
          if (1 == alpha2) {
            // the counterterm of the pair, as in the low-rank pair pass
            const double R_i = Fy[bi][1][k][q];
            const double R_j = Fy[bj][1][k][q];
            const double delta1_i = Fy[bi][0][k][q] + R_i;
            const double delta1_j = Fy[bj][0][k][q] + R_j;
            const double ct = 0.5*k1cH0*k1cH0*
                (alpha2_bin[bj]*delta1_i*R_j + alpha2_bin[bi]*R_i*delta1_j);
            vrx[q] += ct*(k1cH0*k1cH0*k1cH0)*plin*invgf2x[n];
          }
          if (1 == nlk) {
            // the pair's one-loop velocity spectra (nl_kaiser_loop)
            const double vi[6] = {Fy[bi][0][k][q], Fy[bi][1][k][q],
                                  Fy[nbins + bi][0][k][q],
                                  Fy[nbins + bi][1][k][q],
                                  Fy[2*nbins + bi][0][k][q],
                                  Fy[2*nbins + bi][1][k][q]};
            const double vj[6] = {Fy[bj][0][k][q], Fy[bj][1][k][q],
                                  Fy[nbins + bj][0][k][q],
                                  Fy[nbins + bj][1][k][q],
                                  Fy[2*nbins + bj][0][k][q],
                                  Fy[2*nbins + bj][1][k][q]};
            const double t[4] = {tmpl[0][k - ks][q], tmpl[1][k - ks][q],
                                 tmpl[2][k - ks][q], tmpl[3][k - ks][q]};
            vrx[q] += nl_kaiser_loop(vi, vj, t)*(k1cH0*k1cH0*k1cH0);
          }
          if (1 == gg_kwin.active) { // the pair's step (see gg_kwin)
            vrx[q] *= gg_kwin_pass(k1cH0, gg_kwin.Kpair[n]);
          }
        }
        const double tclx = simd_array_sum(vrx, nchi);
        Clx[n][k] = tclx * dlnk * 2. / M_PI - CLlinx[n][k];
      }
    }
  }

  free((void*) toutfwd);
  free((void*) eta_m);
  if (NULL != active) {
    free((void*) active);
  }
  if (NULL != tmpl) {
    free((void*) tmpl);
  }
  return CLnl;
}

// ---------------------------------------------------------------------------
// C_gg_tomo_fkem_pairs_ells: C_gg_tomo_ells with a pair list installed
// (it dispatches here). The mechanics - the Limber base at every band
// center, the non-Limber difference at the two integers around each
// center, the linear splice - are C_gg_tomo_ells's. What differs: the
// core is the twin above, and the pairs' band-center corrections go to
// the stash for C_gg_cross_tomo_ells (the contract at ggx_stash).
// ---------------------------------------------------------------------------
static void C_gg_tomo_fkem_pairs_ells(
    const double* ells,  // array of multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of gg power spectra (= clustering_nbin)
    double** out         // output [NSIZE][nell]
  )
{
  const int LNL    = limits.LMAX_NOLIMBER;
  const int BLOCK  = 16; // the twin core's pools
  const int npairs = gg_cross_npairs;
  C_gg_tomo_limber_nointerp_ells(ells, nell, NSIZE, out);

  // the integers next to every corrected band center, packed into runs of
  // consecutive multipoles no longer than a block (C_gg_tomo_ells's
  // packing)
  int need[LNL];
  for (int l=0; l<LNL; l++) {
    need[l] = 0;
  }
  for (int i=0; i<nell; i++) {
    if (ells[i] >= 1.0 && ells[i] < LNL - 1.0) {
      const int l0 = (int) floor(ells[i]);
      need[l0] = 1;
      need[l0 + 1] = 1;
    }
  }
  int runs[2*LNL];
  int nruns = 0;
  for (int l=0; l<LNL; l++) {
    if (!need[l]) continue;
    if (nruns > 0 &&
        runs[2*nruns-1] == l &&
        runs[2*nruns-1] - runs[2*nruns-2] < BLOCK) {
      runs[2*nruns-1] = l + 1;  // extends the open run
    }
    else {
      runs[2*nruns]   = l;
      runs[2*nruns+1] = l + 1;
      nruns++;
    }
  }
  if (0 == nruns) {
    // no band center below the cap: everything stays Limber, and the
    // pairs get zero corrections
    ggx_stash_store(ells, nell, LNL, npairs, NULL);
    return;
  }

  double** Cnl = (double**) malloc2d(NSIZE, LNL);
  double** Clx = (double**) malloc2d(npairs, LNL);
  double** CLnl = C_cl_tomo_fkem_pairs_core(Cnl, Clx, runs, nruns);

  // the auto splice: each (bin, band center) writes only its own entry
  #pragma omp parallel for collapse(2) schedule(static)
  for (int nz=0; nz<NSIZE; nz++) {
    for (int i=0; i<nell; i++) {
      if (ells[i] >= 1.0 && ells[i] < LNL - 1.0) {
        const int l0 = (int) floor(ells[i]);
        const double t = ells[i] - l0;
        const double d0 = Cnl[nz][l0] - CLnl[nz][l0];
        const double d1 = Cnl[nz][l0 + 1] - CLnl[nz][l0 + 1];
        out[nz][i] += (1.0 - t)*d0 + t*d1;
      }
    }
  }

  ggx_stash_store(ells, nell, LNL, npairs, Clx);
  free((void*) Clx);
  free((void*) Cnl);
}

// ---------------------------------------------------------------------------
// The Fourier-space gg cross block: one spectrum per installed pair
// at the band centers of the data vector.
//
// With non-Limber autos (adopt_limber_gg = 0), each pair is the Limber
// base computed here plus the stashed correction of this evaluation's
// core run: the pair pass of C_cl_tomo_lowrank_core with the low-rank
// path on, of the FKEM twin C_cl_tomo_fkem_pairs_core with it off. Each
// cuts off where its autos do.
//
// With Limber autos (adopt_limber_gg = 1, where no non-Limber core
// runs), the pairs are Limber at every multipole - consistent with the
// autos.
//
// Parameters:
//   ells - band centers (length nell)
//   nell - number of band centers
//   out  - output [gg_cross_npairs][nell]
// ---------------------------------------------------------------------------
void C_gg_cross_tomo_ells(
    const double* ells,  // band centers (length nell)
    const int nell,      // number of band centers
    double** out         // output [gg_cross_npairs][nell]
  )
{
  if (gg_cross_npairs <= 0) {
    log_fatal("C_gg_cross_tomo_ells: no pair list installed "
              "(set_gg_cross_pairs)");
    exit(1);
  }
  // the Limber value of every pair at every band center: the base the
  // non-Limber correction (when the low-rank path is on) sits on
  C_gg_cross_tomo_limber_nointerp_ells(ells, nell, out);

  // The correction exists whenever the autos ran a non-Limber core this
  // evaluation (FKEM or low-rank); with Limber autos the Limber base
  // alone is the consistent prediction.
  if (0 == like.adopt_limber[LIMBER_GG]) {
    // The corrections were computed in the same core run as the auto
    // spectra and stashed by the Fourier auto entry (the low-rank or the
    // FKEM twin; the contract at ggx_stash). A missing or out-of-date
    // stash is a call order this path does not support - stopped, never
    // papered over with a silent recomputation. The keys compare the
    // recorded nonces, sizes and flags, not the band-center values:
    // passing the same ells as the auto call is the caller's
    // obligation (ggx_stash).
    if (0 == ggx_stash_fresh ||
        fdiff2(ggx_stash_key[0], cosmology.random) ||
        fdiff2(ggx_stash_key[1], Ntable.random) ||
        ggx_stash_key[2] != (uint64_t) gg_cross_npairs ||
        ggx_stash_key[3] != (uint64_t) nell ||
        ggx_stash_key[4] != gg_kwin.nonce ||
        ggx_stash_key[5] != (uint64_t) use_nonlinear_kaiser_GG) {
      log_fatal("C_gg_cross_tomo_ells: no fresh cross corrections for "
                "this evaluation - the auto gg block must be computed "
                "first, in the same evaluation (the data-vector "
                "assembly does this)");
      exit(1);
    }
    for (int n=0; n<gg_cross_npairs; n++) {
      for (int i=0; i<nell; i++) {
        out[n][i] += ggx_stash[n][i];
      }
    }
    ggx_stash_fresh = 0; // consumed: one stash serves one evaluation
  }
}
