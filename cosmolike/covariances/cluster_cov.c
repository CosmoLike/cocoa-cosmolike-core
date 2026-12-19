#include <limits.h>
#include <stdint.h>
#include <math.h>
#include <stdlib.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "cluster_cov.h"
#include "log.c/src/log.h"
#include "simde/x86/sse2.h"
#include "cosmolike/basics.h"
#include "cosmolike/cosmo3D.h"
#include "cosmolike/halo_model/halo.h"
#include "cosmolike/cluster_data_vector/halo_cluster.h"
#include "cosmolike/structs.h"
#include "cosmolike/cluster_data_vector/structs_cluster.h"
#include "simde/x86/fma.h"
#include "spectra_cov.h"
#include "cosmolike/bias.h"
#include "cosmolike/radial_weights.h"
#include "cosmolike/cluster_data_vector/redshift_spline_cluster.h"


// ---------------------------------------------------------------------------
// SIMD vocabulary for every vector loop of this file.
//
// SIMD (single instruction, multiple data) applies one arithmetic
// instruction to several numbers at once. A v2d, SIMDe's simde__m128d,
// holds two doubles; each position is called a lane, lane 0 the low and
// lane 1 the high double. No SIMD call here moves a value between lanes.
//
// What the two lanes hold in each function:
//
//   counts_shell_cluster_cov - two adjacent radial shells, node and node+1
//   halo_samples_cluster_cov - two adjacent mass nodes, node and node+1
//   moments_cluster_cov      - two separate integrals: n_i and its
//                              response, two wavenumbers, or two (K,Q)
//                              pairs
//   limber_cluster_cov       - two adjacent shells (the q_c b_c loop),
//                              then two different field pairs (the
//                              projection loop)
//
// Where the lanes hold adjacent shells or masses, only multiplications
// occur, so each lane equals its scalar result bitwise. Where they hold
// separate integrals, each lane adds its masses or shells in increasing
// order, so the OpenMP thread count cannot change that order.
//
// simde_mm_fmadd_pd(a, b, c) returns a*b + c in each lane. With an FMA
// instruction (x86 built with FMA support, or arm64 NEON) the product is
// kept exact and only the sum is rounded, like the C function
// fma(a, b, c). Without one, SIMDe's portable code rounds the product and
// the sum separately. mul_pd and add_pd round each lane's result once.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Construct the mean count density and its long-mode response.
//
// Let n_i(chi) be the comoving abundance selected into observed bin i.
// It includes richness scatter, completeness and the redshift selection.
// At comoving distance chi, one radian on the sky spans the transverse
// comoving length f_K(chi), which equals chi only in a flat universe.
// A shell of thickness dchi over the solid angle Omega_s therefore has
// comoving volume dV = Omega_s f_K(chi)^2 dchi, and its expected count is
//
//   dN_i = Omega_s f_K^2 n_i dchi.
//
// Now place the shell in a coherent background overdensity delta_b.
// Write its selected abundance as n_i + B_i delta_b to first order.
// For a fixed selection, B_i is the mass integral of abundance times
// halo bias times selection probability.
//
// A selection that itself responds to environment needs that extra
// derivative in B_i as well. Therefore this routine accepts B_i
// explicitly instead of guessing it from a bias fitted to a different
// observable, such as cluster lensing.
//
// The two returned shell quantities are
//
//   dN_i/dchi = Omega_s f_K^2 n_i,
//   Phi_i(chi) = Omega_s f_K^2 B_i.
//
// Mean counts follow from integral dchi (dN_i/dchi). Their super-sample
// covariance (SSC), the covariance caused by density modes longer than
// the survey, is integral dchi sigma_b^2 Phi_i Phi_j in the long-mode
// Limber model. That model replaces the background correlation between
// two shells by
//
//   <delta_b(chi) delta_b(chi')> = delta_D(chi-chi') sigma_b^2(chi).
//
// The Dirac delta has units 1/length, so sigma_b^2 has units of length;
// it is not the dimensionless variance of a finite shell. Both
// dN_i/dchi and Phi_i have units 1/length, so this covariance has
// the units of a squared count, as required.
//
// Counts are absolute numbers, not density contrasts divided by an
// observed catalog mean. Phi_i therefore contains no observed-mean
// subtraction.
//
// Distinct observed bins are exclusive: each halo receives at most one
// observed label, drawn independently of other halos given its mass and
// redshift. Splitting a Poisson population by independent labels gives
// independent Poisson populations, so the shot-noise covariance is
// diagonal, delta_ij N_i, even when two bins overlap in true mass or true
// redshift.
//
// Their SSC term is still nonzero: both bins respond to the same delta_b
// at every shell where both have halos.
//
// Use this same Phi with the two-point shell response for count-spectrum
// SSC. Its local term contains W_A W_B/f_K^2 times D = dP/d(delta_b).
// The f_K^2 here cancels that denominator in the local contribution:
//
//   Phi_i W_A W_B D/f_K^2 = Omega_s B_i W_A W_B D.
//
// Omitting the denominator would leave two unwanted powers of distance
// and make the result depend on the chosen length unit. The two-point
// response keeps its own observed-mean term, -(U_A+U_B) C_AB; only the
// count response lacks one. Angular transforms add no radial factors.
//
// References:
//
//   - Takada & Spergel (2014), arXiv:1307.4399, derive the light-cone
//     count covariance and its cross-covariance with lensing.
//   - Schaan, Takada & Spergel (2014), arXiv:1406.3330, write the count
//     covariance as a diagonal Poisson term plus
//
//       Omega_s^2 integral dchi n_i n_j b_i b_j chi^4 dsigma^2(chi),
//
//     that is integral dchi sigma_b^2 Phi_i Phi_j with B = b n.
//   - The last term of their count-lensing covariance,
//     Omega_s integral dchi q^2 (sum_i n_i b_i) D dsigma^2, with q their
//     lensing weight, is the count-lensing SSC: q^2 appears with no power
//     of distance, the cancellation above.
//
// Their dsigma^2 is the sigma_b^2 used here. Both papers take a flat
// universe, chi = f_K.
//
// This function supplies responses only. The Poisson count term and the
// non-SSC count-spectrum correlation (the first line of that
// count-lensing covariance) must be assembled separately.
//
// Parameters:
//   ncount           - number of observed count bins i, >= 1
//   nnode            - number of common radial nodes chi_j, >= 1
//   area_sr          - survey solid angle Omega_s in steradians,
//                      0 < area_sr <= 4 pi
//   distance         - [nnode] f_K(chi_j), positive, in length unit L
//   density          - [ncount][nnode] n_i(chi_j) in L^-3, nonnegative
//   density_response - [ncount][nnode] B_i(chi_j) in L^-3, either sign
//
// Outputs (every entry is written):
//   shell            - [ncount][nnode] dN_i/dchi at chi_j, in L^-1
//   response         - [ncount][nnode] Phi_i(chi_j), in L^-1 per unit
//                      delta_b
//
// Input and ownership contract:
// All arrays are finite. One consistent length unit is used throughout.
// The caller owns both outputs and ensures that their rows do not overlap
// each other or any input. No allocation, global state, cache or
// cosmology mutation.
// ---------------------------------------------------------------------------
void counts_shell_cluster_cov(
    const int ncount,                       // observed count bins
    const int nnode,                        // common radial nodes
    const double area_sr,                  // angular survey area
    const double* distance,                // transverse distances
    const double* const* density,          // selected abundance
    const double* const* density_response, // abundance response
    double* const* shell,                   // count density output
    double* const* response                 // count response output
  )
{
  if (ncount < 1
      || nnode < 1
      || !isfinite(area_sr)
      || area_sr <= 0.0
      || area_sr > 4.0*M_PI) {
    log_fatal("counts_shell_cluster_cov needs positive sizes and "
              "0 < area_sr <= 4 pi");
    exit(1);
  }

  // Every radial node must be a shell beyond the observer, where f_K > 0.
  // A zero or negative value means a node at the observer or a corrupted
  // distance array, so the function stops instead of converting it. The
  // two-point response paired with Phi divides by f_K^2 at the same nodes.
  for (int node=0; node<nnode; node++) {
    if (!isfinite(distance[node])
        || distance[node] <= 0.0) {
      log_fatal("counts_shell_cluster_cov: f_K[%d] = %g must be "
                "finite and positive", node, distance[node]);
      exit(1);
    }
  }

  // One iteration converts the selected abundance n_i and its response
  // B_i of one observed bin at two adjacent radial nodes into dN_i/dchi
  // and Phi_i. An observed bin receives halos from every true redshift
  // its selection allows, so each node uses its own shell volume
  // Omega_s f_K^2; no bin-midpoint or non-overlap cut replaces this.
  //
  // node advances by two: SIMD lane 0 holds shell node and lane 1 shell
  // node+1. The lanes are never added; each fills its own output entry.
  // When nnode is odd, the final iteration has one node left and takes
  // the scalar branch. Collapse both indices so even one count bin can
  // occupy eight workers. Each (bin, node pair) writes distinct entries
  // and nothing is summed, so the result does not depend on the threads.
  #pragma omp parallel for collapse(2) schedule(static)
  for (int bin=0; bin<ncount; bin++) {
    for (int node=0; node<nnode; node+=2) {
      // These local pointers describe separate input and output rows.
      // restrict lets the compiler keep a read value in a register:
      // storing an output cannot change a later read from an input.
      const double* restrict number = density[bin];
      const double* restrict change = density_response[bin];
      double* restrict count_shell = shell[bin];
      double* restrict count_response = response[bin];

      // scalar: for each of the two shells j = node and j = node+1,
      //   volume = area_sr*(distance[j]*distance[j]);
      //   count_shell[j] = volume*number[j];
      //   count_response[j] = volume*change[j];
      // The shell volume converts number per comoving volume into dN/dchi;
      // the same factor converts its density response into dN/dchi/delta_b.
      // The SIMD block evaluates these three lines at both shells together,
      // with the same multiplications in the same order. Each product is
      // rounded once, so every lane equals its scalar result bitwise.
      if (node+1 < nnode) {
        // scalar: volume = area_sr*(distance[j]*distance[j])

        // loadu puts f_K[node] = distance[node] in lane 0 and f_K[node+1]
        // = distance[node+1] in lane 1. It accepts an ordinary double
        // array without special alignment.
        const v2d vdistance = simde_mm_loadu_pd(distance+node);

        // mul_pd multiplies lane by lane: f_K[node]^2 in lane 0 and
        // f_K[node+1]^2 in lane 1. Each shell's comoving volume per
        // steradian per dchi is its own f_K^2.
        const v2d vdistance2 = simde_mm_mul_pd(vdistance, vdistance);

        // set1 copies the footprint area Omega_s = area_sr into both
        // lanes; it is common to the two shells.
        const v2d varea = simde_mm_set1_pd(area_sr);

        // mul_pd: Omega_s f_K^2 in each lane, the comoving volume per unit
        // distance dV/dchi of shell node (lane 0) and node+1 (lane 1).
        const v2d vvolume = simde_mm_mul_pd(varea, vdistance2);

        // scalar: count_shell[j] = volume*number[j];
        //         count_response[j] = volume*change[j]

        // loadu puts number[node] = n_i(chi_node) in lane 0 and
        // number[node+1] in lane 1. It requires two valid adjacent
        // doubles but no vector-aligned address.
        const v2d vnumber = simde_mm_loadu_pd(number+node);

        // loadu puts change[node] = B_i(chi_node) = dn_i/d(delta_b) in
        // lane 0 and change[node+1] in lane 1, with the same rule.
        const v2d vchange = simde_mm_loadu_pd(change+node);

        // mul_pd: dV/dchi times n_i in each lane, the shell's expected
        // count per unit distance dN_i/dchi.
        const v2d vcount = simde_mm_mul_pd(vvolume, vnumber);

        // mul_pd: dV/dchi times B_i in each lane, the shell's count
        // response Phi_i to delta_b, with no observed-mean subtraction.
        const v2d vresponse = simde_mm_mul_pd(vvolume, vchange);

        // storeu writes lane 0 to count_shell[node] and lane 1 to
        // count_shell[node+1]. It needs no special alignment, but both
        // elements must exist, which node+1 < nnode guarantees.
        simde_mm_storeu_pd(count_shell+node, vcount);

        // storeu writes the two responses to count_response[node] (lane
        // 0) and count_response[node+1] (lane 1), under the same rule.
        simde_mm_storeu_pd(count_response+node, vresponse);
      } else {
        // An odd final node (node = nnode-1) has no partner. Use the
        // identical sequence of multiplications without reading beyond
        // any array boundary.
        const double volume = area_sr*(distance[node]*distance[node]);
        count_shell[node] = volume*number[node];
        count_response[node] = volume*change[node];
      }
    }
  }
}


// ---------------------------------------------------------------------------
// Prepare selected halo measures for cluster covariance mass integrals.
//
// A richness catalog selects a halo with probability S_lambda(M,z).
// Its expected abundance in a logarithmic mass interval is
//
//   dn_selected = dlnM (rho_cb/M) f(nu,a) nu (dlnnu/dlnM) S_lambda,
//   nu = 1.686/sigma_cb(M,a),
//
// where nu is the peak height, sigma_cb(M,a) the rms linear density
// contrast of cold matter (CDM plus baryons) in a sphere of mass M, and
// f(nu,a) the multiplicity function of the halo mass function (HMF).
//
// A matter-density leg contributes the halo's mass-weighted Fourier profile,
//
//   p(k|M) = (M/rho_m) u_NFW(k|M),
//
// with u_NFW the Fourier transform of the Navarro-Frenk-White (NFW)
// density profile, normalized to 1 at k = 0. p is the profile output
// below.
//
// Multiplying dn_selected by p, b_h*p or several p factors gives the
// selected moments used by cluster lensing, count cross covariance and
// SSC; b_h is the linear halo bias.
//
// For example, an overdensity changes the abundance by b_h times that
// overdensity. Its one-profile response therefore contains
// integral dn_selected b_h p, whereas the mean uses integral dn_selected p.
// moments_cluster_cov forms both from these same samples.
//
// This entry point requires massless neutrinos, so rho_cb = rho_m. It
// reads sigma_cb, the linear halo bias, concentration and NFW profile
// through public core functions. The initialized lognormal richness
// relation supplies S_lambda; no new fit or mass-observable convention is
// chosen.
//
// The selection is fixed at given M,z under a background perturbation. An
// environmental selection response needs extra physics, not a change to
// the quadrature weights. Photo-z membership is also a separate input.
//
// References: Tinker et al. (2010), arXiv:1001.3162, for the halo bias,
// the normalization of the multiplicity and its redshift evolution; To et
// al. (2021), arXiv:2008.10757, for the selected one-halo cluster-matter
// power.
//
// The HMF amplitude alpha follows the initialized cluster convention
// (cluster.hmf_alpha_mode). The Tinker multiplicity is
//
//   f(nu) = alpha [1 + (beta nu)^(-2 phi)] nu^(2 eta) exp(-gamma nu^2/2).
//
// The two modes differ only in alpha:
//
//   - fixed (CLUSTER_HMF_ALPHA_FIXED, the DES convention): alpha = 0.368,
//     the z = 0 value tabulated by Tinker et al. for Delta = 200, at every
//     redshift;
//   - normalized (CLUSTER_HMF_ALPHA_NORMALIZED): alpha(a) is the value
//     that halo.c's fnu uses, set at each redshift by the normalization
//     integral b(nu) f(nu) dnu = 1 (0.3684 at z = 0, falling with z).
//
// Both modes share beta, gamma, phi and eta, so the two f(nu) differ only
// by the constant factor 0.368/alpha(a) at each scale factor. That factor
// is evaluated once per scale factor at nu = 1, and every mass then uses
// the public fnu reader times it; no duplicate mass-dependent fit is
// needed.
//
// This identity holds only for the Tinker et al. (2010) fit in halo.c's
// fnu; the binding requires HMF_TINKER_2010. The amplitude changes the
// abundance and its moments, but not abundance-weighted averages such as
// the selected bias.
//
// There is no low-mass completion for an observed cluster catalog.
// The caller supplies the mass quadrature, keeping covariance resolution
// independent of data-vector tables. Results retain the mass axis so the
// existing selected-moment integrator can be checked or reused directly.
//
// Calculation:
// 1. Warm lazy core readers serially; prepare mass-only quantities.
// 2. Read abundance, halo bias and concentration once at each (a,M).
//    Apply richness selection once to the abundance, using two mass lanes.
// 3. Reuse concentration for all k; multiply each NFW value by its halo
//    volume with SIMDe. All three independent indices are OpenMP work.
// No worker performs a shared reduction or initializes a core table.
//
// Parameters (core units: M in Msun/h, lengths in c/H0):
//   na       - number of scale factors (states), >= 1
//   a        - [na] scale factors, limits.a_min <= a < 1
//   nk       - number of wavenumbers per state, >= 1
//   k        - [na][nk] wavenumbers in (c/H0)^-1, k >= 0
//   nmass    - number of mass quadrature nodes, >= 1
//   lnm      - [nmass] ln(M/[Msun/h]) inside the core sigma mass range
//   dlnm     - [nmass] positive quadrature weights in ln M
//
// Outputs (caller-owned; every entry is written):
//   weight   - [na][cluster.richness_nbin][nmass] selected dn =
//              dlnM (dn/dlnM) S_lambda, in (c/H0)^-3
//   bias     - [na][nmass] linear halo bias b_h(nu), dimensionless
//   profile  - [na][nk][nmass] p(k|M) = (M/rho_m) u_NFW(k|M), in
//              (c/H0)^3
//
// Cache ownership: the core variance, alpha(a) and NFW tables are owned
// by the core and only warmed here. Two scratch arrays, work and
// amplitude, are allocated and freed within the call.
// ---------------------------------------------------------------------------
void halo_samples_cluster_cov(
    const int na,                      // independent scale factors
    const double* a,                   // scale factors
    const int nk,                      // wavenumbers per scale factor
    const double* const* k,            // wavenumber rows
    const int nmass,                   // logarithmic mass nodes
    const double* lnm,                 // logarithmic masses
    const double* dlnm,                // positive integration measures
    double** const* weight,            // selected abundance measures
    double* const* bias,               // linear halo bias
    double** const* profile            // volume-weighted profiles
  )
{
  // --- 1. SERIAL READER WARMUP AND SHARED MASS QUANTITIES ---

  if (na < 1 || na > INT_MAX-2 || nk < 1 || nmass < 1
      || NULL == a || NULL == k || NULL == lnm || NULL == dlnm
      || NULL == weight || NULL == bias || NULL == profile) {
    log_fatal("halo_samples_cluster_cov needs positive axes and input arrays");
    exit(1);
  }

  // rho_m = rho_crit Omega_m, in (Msun/h) per (c/H0)^3; massless
  // neutrinos make it the rho_cb of the mass function as well. first_mass
  // is only a valid sample point for the warm calls below.
  const double rho = cosmology.rho_crit*cosmology.Omega_m;
  const double first_mass = exp(lnm[0]);
  const int nrichness = cluster.richness_nbin;

  // Several core readers build a lazy table on their first call, or after
  // a change of the settings that table depends on, and that build is not
  // thread-safe. Each call below runs on this single thread, before any
  // OpenMP region, so the parallel loops only read finished tables. The
  // returned values are discarded.
  //   sigma2      builds the cold variance and mass-slope table shared by
  //               sigma2, dlognudlogm and conc (conc reads it at a and at
  //               a = 1);
  //   dlognudlogm reads that same table;
  //   fnu         builds the alpha(a) table of the Tinker normalization;
  //   hb1nu       has no table; the call checks the halo-bias model once;
  //   u_nfw_c     builds the NFW f, G table, which depends on neither mass
  //               nor concentration; its argument conc(first_mass, a[0])
  //               checks the concentration model once;
  //   prob_richness_bin_given_m has no table; the call validates the
  //               lognormal richness model once.
  // An unsupported model setting therefore stops here, on one thread.
  (void) sigma2(first_mass, a[0]);
  (void) dlognudlogm(first_mass, a[0]);
  (void) fnu(1.0, a[0]);
  (void) hb1nu(1.0, a[0]);
  (void) u_nfw_c(conc(first_mass, a[0]), 1.0, first_mass, a[0]);
  (void) prob_richness_bin_given_m(lnm[0], 1.0/a[0]-1.0, 0);

  // The first two rows hold M and M/rho_m; row 2+state holds c(M,a) of
  // that state, filled in stage 2. One allocation owns their common mass
  // axis and call lifetime.
  double** work = (double**) malloc2d(2+na, nmass);
  for (int node=0; node<nmass; node++) {
    work[0][node] = exp(lnm[node]);
    work[1][node] = work[0][node]/rho;
  }

  // Only the fixed-amplitude convention needs a correction to fnu. At
  // nu = 1 every power of nu is one, so eta drops out and
  //
  //   f(1) = alpha [1 + beta^(-2 phi)] exp(-gamma/2).
  //
  // beta, gamma and phi follow Tinker's redshift evolution at
  // aa = max(a, 0.25): the fit is held at its z = 3 values beyond its
  // fitted range, as in halo.c.
  //
  // fixed is f(1) with alpha = 0.368, and fnu(1, a) is f(1) with halo.c's
  // alpha(a), so their ratio is 0.368/alpha(a). In normalized mode the
  // factor stays 1.
  double* amplitude = (double*) malloc1d(na);
  for (int state=0; state<na; state++) {
    amplitude[state] = 1.0;
    if (cluster.hmf_alpha_mode == CLUSTER_HMF_ALPHA_FIXED) {
      const double aa = fmax(a[state], 0.25);
      const double beta = 0.589*pow(aa, -0.2);
      const double gamma = 0.864*pow(aa, 0.01);
      const double phi = -0.729*pow(aa, 0.08);
      const double fixed = 0.368*(1.0+pow(beta, -2.0*phi))*exp(-gamma/2.0);
      amplitude[state] = fixed/fnu(1.0, a[state]);
    }
  }

  // --- 2. SELECTED ABUNDANCE, BIAS AND CONCENTRATION ---

  // The expensive halo quantities depend on a and M but not k. Every
  // richness category reuses them.
  //
  // One iteration handles two adjacent mass nodes, node and node+1, at one
  // scale factor: it reads their unselected abundance, bias and
  // concentration, then multiplies the abundance by each richness
  // category's probability, with SIMD lane 0 holding node and lane 1
  // node+1.
  //
  // node advances by two; when nmass is odd the last iteration has
  // count = 1 and uses the scalar branch. Every iteration writes distinct
  // entries, so collapsing state and mass pairs keeps (nmass+1)/2
  // independent items per state even when na=1.
  #pragma omp parallel for collapse(2) schedule(static)
  for (int state=0; state<na; state++) {
    for (int node=0; node<nmass; node+=2) {
      const double* restrict mass = work[0];
      const double* restrict volume = work[1];
      double* restrict concentration = work[2+state];
      double* restrict halo_bias = bias[state];
      double number[2] = {0.0, 0.0}; // dn before the richness selection
      const int count = node+1 < nmass ? 2 : 1;

      // Scalar public readers supply each mass's fit values. They read
      // already-warmed tables; the independent weights use SIMD below.
      // With nu = delta_c/sigma_cb(M,a), delta_c = 1.686 the linear
      // collapse threshold, the unselected abundance of this mass node is
      //
      //   number = dlnM (rho_m/M) f(nu) amplitude nu dln nu/dln M,
      //
      // where fnu(nu, a)*amplitude is f(nu) in the chosen alpha mode.
      // hb1nu gives the linear bias b_h(nu) and conc the concentration,
      // stored for the profile stage.
      for (int lane=0; lane<count; lane++) {
        const int index = node+lane;
        const double nu = 1.686/sqrt(sigma2(mass[index], a[state]));
        number[lane] = dlnm[index]/volume[index]*fnu(nu, a[state])
                       *amplitude[state]*nu
                       *dlognudlogm(mass[index], a[state]);
        halo_bias[index] = hb1nu(nu, a[state]);
        concentration[index] = conc(mass[index], a[state]);
      }

      // Assigning a halo to a richness category multiplies its number
      // measure by one probability, S_lambda = P(bin|M, z) at z = 1/a-1.
      // Do not square this probability when several later covariance
      // legs belong to that same halo: its membership indicator obeys
      // I^2 = I.
      for (int bin=0; bin<nrichness; bin++) {
        double* restrict selected = weight[state][bin];
        const double first = prob_richness_bin_given_m(
            lnm[node], 1.0/a[state]-1.0, bin);
        if (2 == count) {
          const double second = prob_richness_bin_given_m(
              lnm[node+1], 1.0/a[state]-1.0, bin);

          // scalar: for the two adjacent mass samples,
          //   selected[node] = number[0]*first;
          //   selected[node+1] = number[1]*second;
          // Each membership probability selects objects from its own mass
          // interval. SIMD performs these two multiplications together;
          // it does not combine probabilities from different masses.
          //
          // loadu puts number[0], the unselected dn of mass node, in lane
          // 0 and number[1], that of node+1, in lane 1. The two-element
          // stack array needs no alignment.
          const v2d vnumber = simde_mm_loadu_pd(number);

          // set_pd(high, low) lists the high lane first: lane 0 gets
          // first = P(bin|M_node) and lane 1 second = P(bin|M_node+1),
          // each probability next to its own mass's number measure.
          const v2d vselection = simde_mm_set_pd(second, first);

          // mul_pd, lane by lane: dn S_lambda, each mass's abundance times
          // its own category probability, rounded once.
          const v2d vweight = simde_mm_mul_pd(vnumber, vselection);

          // storeu writes lane 0 to selected[node] and lane 1 to
          // selected[node+1]. The output need not have a vector-aligned
          // address; both elements exist because count == 2.
          simde_mm_storeu_pd(selected+node, vweight);
        } else {
          // Unpaired last mass node (odd nmass): the same single product.
          selected[node] = number[0]*first;
        }
      }
    }
  }

  // --- 3. MASS-WEIGHTED PROFILES SHARED BY ALL RICHNESS CATEGORIES ---

  // A profile sample depends on a, k and M. The matter leg of one halo is
  // p(k|M) = (M/rho_m) u(k|M): its mass in units of the mean density (a
  // volume) times its normalized Fourier profile.
  //
  // One iteration fills two adjacent mass nodes, node (SIMD lane 0) and
  // node+1 (lane 1), at one (a, k); an odd final node uses the scalar
  // branch. Distribute all three axes so small batches can use eight or
  // ten workers, while retaining contiguous pairs of masses. No
  // integration or thread-dependent summation occurs.
  #pragma omp parallel for collapse(3) schedule(static)
  for (int state=0; state<na; state++) {
    for (int mode=0; mode<nk; mode++) {
      for (int node=0; node<nmass; node+=2) {
        const double* restrict mass = work[0];
        const double* restrict volume = work[1];
        const double* restrict concentration = work[2+state];
        double* restrict output = profile[state][mode];

        // At k=0 the Fourier phase exp(i k.r) is one at every radius, so
        // u(0|M) is the mass inside r_Delta divided by M: exactly one for
        // the truncated NFW profile, and the sample is M/rho_m. u_nfw_c is
        // read only for positive k: it takes ln(k r_s), which diverges at
        // k = 0 and would give NaN there.
        if (0.0 == k[state][mode]) {
          output[node] = volume[node];
          if (node+1 < nmass) {
            output[node+1] = volume[node+1];
          }
          continue;
        }

        // u_nfw_c returns the normalized NFW transform u(k|M) of each
        // mass at this k, using the concentration stored in stage 2.
        const double first = u_nfw_c(concentration[node], k[state][mode],
                                     mass[node], a[state]);
        if (node+1 < nmass) {
          const double second = u_nfw_c(concentration[node+1],
              k[state][mode], mass[node+1], a[state]);

          // scalar: for the two adjacent mass samples,
          //   output[node] = volume[node]*first;
          //   output[node+1] = volume[node+1]*second;
          // Here volume=M/rho and first/second are normalized NFW profiles
          // at those masses. Each product is one halo's density factor.
          // SIMD evaluates both products with one mass in each lane.
          //
          // loadu puts volume[node] = M_node/rho_m in lane 0 and
          // volume[node+1] in lane 1. These halo volumes convert the
          // normalized u into a density leg. No alignment is required, and
          // both elements exist because node+1 < nmass.
          const v2d vvolume = simde_mm_loadu_pd(volume+node);

          // set_pd(high, low) takes the high lane first: lane 0 gets first
          // = u(k|M_node) and lane 1 second = u(k|M_node+1), matching the
          // volumes.
          const v2d vprofile = simde_mm_set_pd(second, first);

          // mul_pd, lane by lane: each lane becomes its own
          // (M/rho)*u(k|M), with units L^3, rounded once.
          const v2d vweighted = simde_mm_mul_pd(vvolume, vprofile);

          // storeu writes lane 0 to output[node] and lane 1 to
          // output[node+1] in the caller-owned mass row, without an
          // alignment requirement.
          simde_mm_storeu_pd(output+node, vweighted);
        } else {
          // Unpaired last mass node (odd nmass): the same single product.
          output[node] = volume[node]*first;
        }
      }
    }
  }

  free(amplitude);
  free(work);
}


// ---------------------------------------------------------------------------
// Integrate the halo population selected into an observed cluster category.
//
// A mass bin contributes dn = (dn/dlnM) dlnM halos per comoving volume.
// Let S_i(M,a) be the probability that a halo enters observed category i.
// The caller supplies weight = dn*S_i at each quadrature node, including
// richness scatter, completeness and any redshift selection being used.
//
// Summing weight gives the selected abundance n_i. Multiplying by the
// linear halo bias b before summing gives dn_i/d(delta_b), provided S_i
// itself is held fixed in the background overdensity delta_b.
//
// A halo also contributes p(k|M) = (M/rho)*u(k|M) to the matter field.
// Here u is its dimensionless Fourier profile; p has units of volume.
// One matter leg requires one p, two legs require two p factors, etc.
// In J_beta_mu, beta says whether halo bias is present and mu counts the
// matter-profile factors. The routine returns the unnormalized selected
// integrals
//
//   J01(K)     = integral dn S_i p(K),
//   J11(K)     = integral dn S_i b p(K),
//   J02(K,Q)   = integral dn S_i p(K) p(Q),
//   J03(K,K,Q) = integral dn S_i p(K)^2 p(Q),
//   J03(K,Q,Q) = integral dn S_i p(K) p(Q)^2.
//
// Their uses explain why these moments share one profile table:
// - J01/n_i is the one-halo cluster-matter power of To et al. (2021),
//   arXiv:2008.10757. J11/n_i supplies its abundance response, before any
//   observed-mean subtraction for a measured two-point function. This is
//   the abundance contribution only: a changing halo profile or the
//   growth/dilation of different-halo clustering needs separate terms.
// - J02(K,K) + 2 P_lin(K) I11(K) J11(K) is the non-SSC count-matter-power
//   kernel of the count-lensing covariance of Schaan, Takada & Spergel
//   (2014), arXiv:1406.3330. Their one-halo sum n_i p_i^1h is J02(K,K),
//   and their two-halo sum 2 n_i n_j p_ij^2h, with i selected and j any
//   halo, is the second term.
// - I11(K) = integral dn b p(K) runs over all halos, without S_i; it is
//   not a selected J11.
// - J02 and J03 supply same-halo terms with respectively two or one
//   cluster legs in the connected cluster-lensing covariance. Each cluster
//   leg's abundance normalization belongs to the later assembly.
//
// An observed cluster is assigned to one category. Its membership
// indicator obeys I_i^2 = I_i, so the same-halo expectation contains S_i
// once, not S_i^2.
//
// Two different exclusive categories cannot receive the same halo even if
// their true-mass distributions overlap (I_i I_j = 0 for i != j). Do not
// multiply their selection probabilities to construct that same-halo cross
// term. Correlations of different halos and their SSC are not excluded by
// this rule; those cross-category contributions must be retained
// separately.
//
// This routine chooses no abundance, bias, profile or selection model.
// There is no low-mass completion: an unresolved matter contribution does
// not represent additional detected clusters. An environmental selection
// derivative needs an additional supplied model, outside this fixed-S
// interpretation. No survey mask, shot noise, catalog-mean subtraction,
// SSC or full trispectrum is assembled here.
//
// The three stages below compute abundances, single-profile moments, then
// pair moments. All k pairs share the supplied profiles; none is evaluated
// again inside a mass integral. Every output owns its increasing-mass sum.
// OpenMP collapses independent state, selection and k/pair indices so a
// small number of categories does not limit the available workers.
//
// Parameters (length unit L throughout):
//   na         - number of independent states (scale factors), >= 1
//   nselection - number of observed categories i, >= 1
//   nk         - number of wavenumbers per state, >= 1
//   nmass      - number of mass quadrature nodes, >= 1
//   weight     - [na][nselection][nmass] dn S_i = dlnM (dn/dlnM) S_i,
//                in L^-3, nonnegative
//   bias       - [na][nmass] linear halo bias b(M)
//   profile    - [na][nk][nmass] p(k|M) = (M/rho) u(k|M), in L^3
//
// Outputs (row = state*nselection + selection; every entry is written):
//   density    - [2][row]: n_i and dn_i/d(delta_b), in L^-3
//   single     - [2][row][nk]: J01(k) and J11(k), dimensionless
//   pair       - [3][row][nk(nk+1)/2]: J02(K,Q) in L^3, J03(K,K,Q) and
//                J03(K,Q,Q) in L^6, for each upper-triangle pair of
//                wavenumber indices, index(K) <= index(Q)
// ---------------------------------------------------------------------------
void moments_cluster_cov(
    const int na,                      // independent radial states
    const int nselection,              // observed selection categories
    const int nk,                      // profile samples per state
    const int nmass,                   // common mass-node count
    const double* const* const* weight, // selected mass measures
    const double* const* bias,         // linear halo bias at mass nodes
    const double* const* const* profile, // mass-weighted Fourier profiles
    double* const* density,             // two abundance moments
    double** const* single,             // two one-profile moments
    double** const* pair                // three two/three-profile moments
  )
{
  if (na < 1
      || nselection < 1
      || nk < 1
      || nmass < 1) {
    log_fatal("moments_cluster_cov needs positive state, selection, "
              "profile and mass counts");
    exit(1);
  }

  const uint64_t nrow = (uint64_t) na*nselection;
  const uint64_t npair = (uint64_t) nk*((uint64_t) nk+1)/2;
  if (nrow > INT_MAX || npair > INT_MAX) {
    log_fatal("moments_cluster_cov row or pair count exceeds int range");
    exit(1);
  }

  // --- 1. ABUNDANCE AND ITS FIXED-SELECTION RESPONSE ---

  // Integrate every selected population independently. One iteration
  // handles one population, a (state, selection) row, over all masses in
  // increasing order. Lane 0 counts its halos, n_i = integral dn S_i,
  // while lane 1 weights those same halos by their linear response to
  // delta_b, dn_i/d(delta_b) = integral dn S_i b. The two lanes stay
  // separate sums; keeping them together reuses the selection read.
  #pragma omp parallel for collapse(2) schedule(static)
  for (int state=0; state<na; state++) {
    for (int bin=0; bin<nselection; bin++) {
      const int row = state*nselection+bin; // flattened output population
      const double* restrict measure = weight[state][bin]; // dn*S_i
      const double* restrict halo_bias = bias[state]; // b(M) at this a

      // scalar: with number = response = 0 initially,
      //   for (int mass=0; mass<nmass; mass++) {
      //     number = fma(measure[mass], 1.0, number);
      //     response = fma(measure[mass], halo_bias[mass], response);
      //   }
      // The first sum counts the selected halos per volume; bias weights
      // how their abundance changes with background density. SIMD assigns
      // one lane to number and one to response, not to different masses.
      // fma(x, 1.0, s) is s + x rounded once, an ordinary addition,
      // because x*1.0 is exact.
      //
      // setzero sets both lanes to 0.0: lane 0 starts n_i and lane 1
      // dn_i/d(delta_b); no mass node has contributed yet.
      v2d sum = simde_mm_setzero_pd();

      // Adding each mass node counts the objects it contributes and the
      // change of that contribution under a unit background overdensity.
      for (int mass=0; mass<nmass; mass++) {
        // set1 copies measure[mass] = dn S_i at this mass node into both
        // lanes: both integrals use the same selected number measure.
        const v2d vweight = simde_mm_set1_pd(measure[mass]);

        // set_pd(high, low) lists the high lane first: lane 0 gets 1.0,
        // which counts the halos, and lane 1 gets halo_bias[mass] = b(M),
        // which weights them by their response.
        const v2d factor = simde_mm_set_pd(halo_bias[mass], 1.0);

        // fmadd: lane 0 becomes fma(measure[mass], 1.0, number) and lane 1
        // fma(measure[mass], halo_bias[mass], response), each rounded once
        // with an FMA instruction (see the note at v2d).
        sum = simde_mm_fmadd_pd(vweight, factor, sum);
      }
      double result[2]; // n_i and its abundance response, both in L^-3

      // storeu writes lane 0, n_i, to result[0] and lane 1,
      // dn_i/d(delta_b), to result[1]. The ordinary stack array needs no
      // vector alignment.
      simde_mm_storeu_pd(result, sum);
      density[0][row] = result[0];
      density[1][row] = result[1];
    }
  }

  // --- 2. SINGLE-PROFILE MOMENTS ---

  // A selected halo contributes p(k) to its surrounding matter field.
  // Integrate it once with the abundance weight and once with the biased
  // abundance weight. Each SIMD lane owns a different k; the two moments
  // use separate accumulators so a response never mixes with a mean.
  //
  // One iteration integrates the wavenumbers mode (lane 0) and next
  // (lane 1) of one population over all masses in increasing order. mode
  // advances by two. When nk is odd, the last iteration repeats mode in
  // lane 1 (next = mode), and that duplicate is discarded when storing.
  // Every iteration writes distinct output entries.
  #pragma omp parallel for collapse(3) schedule(static)
  for (int state=0; state<na; state++) {
    for (int bin=0; bin<nselection; bin++) {
      for (int mode=0; mode<nk; mode+=2) {
        const int next = mode+1 < nk ? mode+1 : mode; // valid second lane
        const int row = state*nselection+bin; // flattened population
        const double* restrict measure = weight[state][bin]; // dn*S_i
        const double* restrict halo_bias = bias[state]; // b(M)
        const double* restrict first = profile[state][mode]; // p(K|M)
        const double* restrict second = profile[state][next]; // p(Q|M)

        // scalar: for either mode j = mode, next,
        //   mean = 0;
        //   response = 0;
        //   for (int mass=0; mass<nmass; mass++) {
        //     p = profile[state][j][mass];
        //     mean = fma(measure[mass], p, mean);
        //     response = fma(measure[mass]*halo_bias[mass], p, response);
        //   }
        // The profile gives the matter associated with each selected halo;
        // bias weights the change in their abundance. SIMD keeps one mode
        // per lane and separate accumulators for the mean and its response.
        // In the response line, measure*halo_bias is rounded before the fma.
        //
        // setzero sets both lanes of mean to 0.0: lane 0 will hold J01 at
        // K = k_mode and lane 1 at Q = k_next; neither has a mass yet.
        v2d mean = simde_mm_setzero_pd();

        // setzero starts the bias-weighted integrals J11 at k_mode (lane
        // 0) and k_next (lane 1) at 0.0 too.
        v2d response = simde_mm_setzero_pd();

        // Reuse each selected mass weight for both k values. Profiles were
        // evaluated by the caller, so this loop only multiplies and sums.
        for (int mass=0; mass<nmass; mass++) {
          // set_pd(high, low) lists the high lane first: lane 0 gets
          // first[mass] = p(k_mode|M) and lane 1 second[mass] =
          // p(k_next|M), the halo's mass-weighted profile at both k.
          const v2d p = simde_mm_set_pd(second[mass], first[mass]);

          // set1 copies measure[mass] = dn S_i into both lanes: both
          // wavenumbers see the same selected halo population.
          const v2d w = simde_mm_set1_pd(measure[mass]);

          // set1 copies the scalar product measure[mass]*halo_bias[mass]
          // = dn S_i b, rounded once before the copy, into both lanes:
          // the linear abundance response, shared by both k.
          const v2d wb = simde_mm_set1_pd(measure[mass]*halo_bias[mass]);

          // fmadd: lane s becomes fma(measure[mass], p_s, mean_s), adding
          // this mass node's selected matter contribution to J01 at its
          // own wavenumber; one rounding with an FMA instruction.
          mean = simde_mm_fmadd_pd(w, p, mean);

          // fmadd_pd: lane s becomes fma(measure[mass]*halo_bias[mass],
          // p_s, response_s), the change of that contribution, added to
          // J11 at the same wavenumber; one rounding.
          response = simde_mm_fmadd_pd(wb, p, response);
        }
        double result[2][2]; // [mean/response][K/Q], dimensionless

        // storeu writes lane 0, J01 at k_mode, to result[0][0] and lane 1,
        // J01 at k_next, to result[0][1]. The stack array needs no vector
        // alignment.
        simde_mm_storeu_pd(result[0], mean);

        // storeu writes the J11 lanes to result[1][0] (k_mode) and
        // result[1][1] (k_next), in the same order.
        simde_mm_storeu_pd(result[1], response);

        // Write mode's moments, and next's only when it is a distinct
        // wavenumber: for odd nk the final group repeated mode in lane 1,
        // and that duplicate is discarded here.
        single[0][row][mode] = result[0][0];
        single[1][row][mode] = result[1][0];
        if (mode+1 < nk) {
          single[0][row][next] = result[0][1];
          single[1][row][next] = result[1][1];
        }
      }
    }
  }

  // --- 3. TWO- AND THREE-PROFILE MOMENTS ---

  const int pair_count = (int) npair; // checked above
  int** modes = (int**) malloc2d_int(2, pair_count); // each pair's K and Q IDs
  int index = 0; // next triangular output index

  // The upper triangle avoids evaluating symmetric pairs twice. The
  // two J03 outputs retain which member of that pair appears twice.
  for (int first=0; first<nk; first++) {
    for (int second=first; second<nk; second++) {
      modes[0][index] = first;
      modes[1][index] = second;
      index++;
    }
  }

  // Same-halo correlations contain products of its profiles at K and Q.
  // Evaluate three products with shared reads: pK*pQ, pK^2*pQ, pK*pQ^2.
  // The lanes own different (K,Q) pairs, so every population and pair can
  // be assigned to a worker without changing a mass-sum order.
  //
  // One iteration integrates the wavenumber pairs item (lane 0) and next
  // (lane 1) of one population over all masses in increasing order. item
  // advances by two. When pair_count is odd, the last iteration repeats item
  // in lane 1 (next = item), and that duplicate is discarded when storing.
  #pragma omp parallel for collapse(3) schedule(static)
  for (int state=0; state<na; state++) {
    for (int bin=0; bin<nselection; bin++) {
      for (int item=0; item<pair_count; item+=2) {
        const int next = item+1 < pair_count ? item+1 : item; // valid lane 1
        const int row = state*nselection+bin; // flattened population
        const double* restrict measure = weight[state][bin]; // dn*S_i

        // Profile rows over mass: k0 and q0 hold the profiles at the
        // wavenumbers K and Q of pair item (lane 0), k1 and q1 those of
        // pair next (lane 1).
        const double* restrict k0 = profile[state][modes[0][item]];
        const double* restrict q0 = profile[state][modes[1][item]];
        const double* restrict k1 = profile[state][modes[0][next]];
        const double* restrict q1 = profile[state][modes[1][next]];

        // scalar: at mass m, for either pair j = item, next,
        //   k = profile[state][modes[0][j]][m];
        //   q = profile[state][modes[1][j]][m];
        //   product = k*q;
        //   sum2 = fma(measure[m], product, sum2);
        //   sum3k = fma(measure[m], product*k, sum3k);
        //   sum3q = fma(measure[m], product*q, sum3q);
        // Start these three sums at zero and integrate all masses in order.
        // Each product is rounded once before its fma.
        //
        // The profiles describe several matter legs in one selected halo,
        // so its membership probability appears only once in measure[m].
        // SIMD evaluates two complete pairs without mixing their profiles.
        //
        // setzero sets both lanes of sum2 to 0.0: lane 0 will hold J02 of
        // pair item and lane 1 of pair next; no mass has contributed yet.
        v2d sum2 = simde_mm_setzero_pd();

        // setzero starts sum3k, the J03(K,K,Q) of the two pairs, at 0.0.
        v2d sum3k = simde_mm_setzero_pd();

        // setzero starts sum3q, the J03(K,Q,Q) of the two pairs, at 0.0.
        v2d sum3q = simde_mm_setzero_pd();

        // One selected halo supplies all legs of a same-halo moment, so
        // its probability occurs once in every product, never squared.
        // One iteration adds one mass node to all six sums.
        for (int mass=0; mass<nmass; mass++) {
          // scalar: k = p(K|M), q = p(Q|M) of each lane's pair

          // set_pd(high, low) lists the high lane first: lane 0 gets
          // k0[mass] = p(K|M) of pair item, lane 1 k1[mass] of pair next.
          const v2d k = simde_mm_set_pd(k1[mass], k0[mass]);

          // set_pd(high, low): lane 0 gets q0[mass] = p(Q|M) of pair
          // item, lane 1 q1[mass] of pair next, matching the K lanes.
          const v2d q = simde_mm_set_pd(q1[mass], q0[mass]);

          // set1 copies measure[mass] = dn S_i into both lanes; both pair
          // integrals run over the same selected halos.
          const v2d w = simde_mm_set1_pd(measure[mass]);

          // scalar: product = k*q

          // mul_pd, lane by lane: p(K|M) p(Q|M) of each pair, rounded
          // once. Profiles are multiplied within a pair, never across
          // SIMD lanes.
          const v2d product2 = simde_mm_mul_pd(k, q);

          // scalar: sum2 = fma(measure[m], product, sum2)

          // fmadd: lane s becomes fma(measure[mass], product_s, sum2_s),
          // adding dn S_i p(K) p(Q) to that pair's J02; one rounding with
          // an FMA instruction.
          sum2 = simde_mm_fmadd_pd(w, product2, sum2);

          // scalar: sum3k = fma(measure[m], product*k, sum3k)

          // mul_pd: a third matter leg at K multiplies each pair by its
          // own p(K), giving p(K)^2 p(Q), rounded once.
          const v2d product3k = simde_mm_mul_pd(product2, k);

          // fmadd_pd: lane s becomes fma(measure[mass], product3k_s,
          // sum3k_s), the J03(K,K,Q) term of that pair; one rounding.
          sum3k = simde_mm_fmadd_pd(w, product3k, sum3k);

          // scalar: sum3q = fma(measure[m], product*q, sum3q)

          // mul_pd: a third leg at Q instead multiplies each pair by its
          // own p(Q), giving p(K) p(Q)^2, rounded once.
          const v2d product3q = simde_mm_mul_pd(product2, q);

          // fmadd_pd: lane s becomes fma(measure[mass], product3q_s,
          // sum3q_s), the J03(K,Q,Q) term in its separate accumulator;
          // one rounding.
          sum3q = simde_mm_fmadd_pd(w, product3q, sum3q);
        }
        double result[3][2]; // [J02/J03KKQ/J03KQQ][pair 0/pair 1]

        // storeu writes lane 0, J02 of pair item, to result[0][0] and
        // lane 1, J02 of pair next, to result[0][1]. The ordinary stack
        // array needs no vector alignment.
        simde_mm_storeu_pd(result[0], sum2);

        // storeu writes the J03(K,K,Q) lanes to result[1][0] (item) and
        // result[1][1] (next).
        simde_mm_storeu_pd(result[1], sum3k);

        // storeu writes the J03(K,Q,Q) lanes to result[2][0] (item) and
        // result[2][1] (next).
        simde_mm_storeu_pd(result[2], sum3q);

        // An odd final pair was duplicated into the spare SIMD lane.
        // Discard that lane rather than writing beyond the output row.
        for (int role=0; role<3; role++) {
          pair[role][row][item] = result[role][0];
          if (item+1 < pair_count) {
            pair[role][row][next] = result[role][1];
          }
        }
      }
    }
  }

  free(modes);
}


// ---------------------------------------------------------------------------
// Add all cluster spectra to a galaxy/shear covariance calculation.
//
// A normalized cluster window q_c obeys integral q_c dchi = 1. For an
// abundance-selected catalog, q_c is proportional to f_K^2 phi_c n_c:
// shell volume times selection probability times comoving abundance.
// It does not include the cluster bias b_c. Keeping those factors
// separate is essential because a cluster's own mass profile is not
// multiplied by its large-scale bias.
//
// The supported three-dimensional mean model is
//
//   P_cc' = b_c b_c' P_NL,
//   P_cg  = b_c b_g P_NL,
//   P_cm  = b_c P_NL + P_cm^1h,
//
// with c, c' cluster categories, g a galaxy sample, m the matter, b_g the
// galaxy bias and P_NL the nonlinear matter power.
//
// P_cm^1h is the matter of the selected halos themselves: the mean of
// (M/rho_m) u(k|M) over the halos selected into one richness category,
// J01/n of moments_cluster_cov above. It is the cluster's own mass, not
// matter correlated with it through large-scale structure, so it carries
// no halo bias (To et al. (2021), arXiv:2008.10757).
//
// The galaxy model is linear bias on these scales; it has no additional
// cluster-galaxy one-halo term. No claim of a complete joint halo model
// follows from using this mean-spectrum approximation.
//
// Limber projection converts these spectra into angular correlations.
// Only structures at the same distance correlate, and the shell at chi
// supplies each P at k = (ell+1/2)/f_K(chi) and that shell's redshift:
//
//   C_cc' = integral dchi q_c q_c' b_c b_c' P_NL / f_K^2,
//   C_cg  = integral dchi q_c b_c W_g P_NL / f_K^2,
//   C_cs  = F_ell integral dchi q_c W_s (b_c P_NL + P_cm^1h)/f_K^2.
//
// Here W_g already contains galaxy bias and W_s is the lensing window.
// F_ell is the core harmonic shear convention,
//
//   F_ell = sqrt[(ell-1) ell (ell+1) (ell+2)]/(ell+1/2)^2:
//
// the spin-2 factor that turns the lensing potential into shear, divided
// by the (ell+1/2)^2 with which the Limber window W_s turns that potential
// into convergence. F_ell tends to 1 at large ell.
//
// Real-space operators need the same extra source conversion as the
// galaxy/shear covariance. Noise is separate.
//
// This boundary takes supplied arrays so selection and numerical tables
// are explicit. It assumes zero intrinsic alignment (IA), magnification
// and redshift-space distortions (RSD); adding any of them requires
// separate field contributions, not merely changing W_s.
//
// No data-vector pair cut is imposed. Gaussian covariance can require
// cross-redshift and crossed cluster-source spectra absent from the mean.
// Two exclusive observed categories c != c' still have a nonzero signal
// C_cc' wherever their true-redshift windows overlap, because both trace
// the same matter.
//
// Their catalog noise, added elsewhere, is diagonal: 1/nbar_c per
// steradian for c = c' only, since no cluster carries two labels. The
// caller must check the noise-inclusive field matrix and final total
// covariance for positivity; this routine never repairs a negative mode.
//
// The calculation has two stages. First enumerate pairs and combine
// q_c with b_c once per shell. Then distribute (ell,pair-group) outputs
// over OpenMP workers. SIMDe integrates two different spectra together,
// sharing matter power and radial measure without changing either sum's
// order. Scratch is grouped, caller inputs are immutable, and no global
// state or lazy table is accessed. Calls at this entry point are serial.
//
// Parameters (length unit L throughout):
//   nell     - number of multipoles, >= 1
//   ell      - [nell] multipoles, ell >= 2 so that F_ell is real
//   nnode    - number of common radial nodes chi_j, >= 1
//   distance - [nnode] f_K(chi_j) in L, positive
//   dchi     - [nnode] radial quadrature weights in L, positive
//   nbase    - number of galaxy plus source fields
//   nlens    - base fields 0..nlens-1 are galaxies, the rest sources
//   base     - [nbase][nnode] W_g (bias included) or W_s, in L^-1
//   ncluster - number of observed cluster categories c
//   window   - [ncluster][nnode] normalized q_c, in L^-1
//   bias     - [ncluster][nnode] selected cluster bias b_c
//   power    - [nell][nnode] P_NL at ((ell+1/2)/f_K, z(chi_j)), in L^3
//   p1h      - [nrichness][nell][nnode] P_cm^1h at the same points, L^3
//   richness - [ncluster] p1h row of each cluster category
//
// Output (every entry is written; no catalog noise is included):
//   spectra  - [npair][nell] dimensionless C_ell. Rows
//              0..ncluster*nbase-1 hold (cluster, base) pairs,
//              cluster-major. The remaining ncluster*(ncluster+1)/2 rows
//              hold the cluster upper triangle (0,0),(0,1),...,(1,1),...
// ---------------------------------------------------------------------------
void limber_cluster_cov(
    const int nell,                   // multipole count
    const double* ell,                // multipoles
    const int nnode,                  // radial-node count
    const double* distance,           // transverse distances
    const double* dchi,               // radial quadrature weights
    const int nbase,                  // galaxy and source fields
    const int nlens,                  // number of galaxy fields
    const double* const* base,        // galaxy/lensing windows
    const int ncluster,               // cluster categories
    const double* const* window,      // normalized cluster windows
    const double* const* bias,        // selected cluster biases
    const double* const* power,       // common nonlinear matter powers
    const double* const* const* p1h,  // selected one-halo profiles
    const int* richness,              // profile index per cluster field
    double* const* spectra            // all requested pair spectra
  )
{
  if (nell < 1
      || nnode < 1
      || nbase < 1
      || ncluster < 1
      || nlens < 0
      || nlens > nbase) {
    log_fatal("limber_cluster_cov needs positive sizes and "
              "0 <= nlens <= nbase");
    exit(1);
  }

  // --- 1. PAIR MAP AND BIASED CLUSTER WINDOWS ---

  const uint64_t cross_count = (uint64_t) ncluster*nbase;
  const uint64_t pair_count = cross_count
      +(uint64_t) ncluster*((uint64_t) ncluster+1)/2;
  // The pair loop advances by two in int, including its last increment.
  if (pair_count >= INT_MAX) {
    log_fatal("limber_cluster_cov pair count exceeds int range");
    exit(1);
  }
  const int ncross = (int) cross_count;
  const int npair = (int) pair_count;
  int** pairs = (int**) malloc2d_int(2, npair);
  double** weighted = (double**) malloc2d(ncluster+1, nnode);

  // The last row holds dchi/f_K^2, common to every spectrum. The other
  // rows hold q_c b_c. These arrays have different physical roles but
  // the same node axis, so one allocation owns their scratch storage.
  double* restrict measure = weighted[ncluster];
  for (int node=0; node<nnode; node++) {
    measure[node] = dchi[node]/(distance[node]*distance[node]);
  }

  // A matter perturbation delta_m changes the selected cluster density
  // by b_c delta_m, so the large-scale cluster window is q_c b_c.
  // Precompute it because every multipole and every partner field reuses
  // it.
  //
  // One iteration forms q_c b_c of one category at two adjacent shells:
  // SIMD lane 0 holds node and lane 1 node+1, never added. node advances
  // by two; an odd final node takes the scalar branch. Every (cluster,
  // node pair) writes its own entries, so the work is independent across
  // workers.
  #pragma omp parallel for collapse(2) schedule(static)
  for (int cluster=0; cluster<ncluster; cluster++) {
    for (int node=0; node<nnode; node+=2) {
      const double* restrict q = window[cluster];
      const double* restrict b = bias[cluster];
      double* restrict qb = weighted[cluster];

      // scalar: for the two shells j = node and j = node+1,
      //   qb[j] = q[j]*b[j];
      // The radial probability q places the catalog in distance; bias b
      // sets its response to matter. SIMD retains one shell in each lane
      // and performs the same single rounded product, so each lane equals
      // the scalar result bitwise.
      if (node+1 < nnode) {
        // loadu puts q[node] = q_c(chi_node) in lane 0 and q[node+1] in
        // lane 1. It requires no vector-aligned address, but both
        // elements must exist, which node+1 < nnode guarantees.
        const v2d vwindow = simde_mm_loadu_pd(q+node);

        // loadu puts b[node] = b_c(chi_node) in lane 0 and b[node+1] in
        // lane 1: the bias at the same shells, in the same lane order.
        const v2d vbias = simde_mm_loadu_pd(b+node);

        // mul_pd multiplies lane by lane: q_c b_c at shell node (lane 0)
        // and at node+1 (lane 1). No product mixes two shells.
        const v2d vweighted = simde_mm_mul_pd(vwindow, vbias);

        // storeu writes lane 0 to qb[node] and lane 1 to qb[node+1] in
        // the scratch row weighted[cluster]; no alignment is required.
        simde_mm_storeu_pd(qb+node, vweighted);
      } else {
        // Unmatched final shell (node = nnode-1): the same single product.
        qb[node] = q[node]*b[node];
      }
    }
  }

  // Every cluster is paired with every galaxy and source. Indexing the
  // right side by nbase+cluster distinguishes cluster-cluster pairs.
  // pairs[0][p] is the left cluster category of output row p, and
  // pairs[1][p] its partner: a base field below nbase, or nbase plus a
  // cluster category. The order is the output row order of the header.
  int pair = 0;
  for (int cluster=0; cluster<ncluster; cluster++) {
    for (int field=0; field<nbase; field++) {
      pairs[0][pair] = cluster;
      pairs[1][pair] = field;
      pair++;
    }
  }
  for (int first=0; first<ncluster; first++) {
    for (int second=first; second<ncluster; second++) {
      pairs[0][pair] = first;
      pairs[1][pair] = nbase+second;
      pair++;
    }
  }

  // --- 2. COMMON-SHELL INTEGRALS FOR EVERY PAIR AND MULTIPOLE ---

  // In Limber's approximation each shell supplies correlations of
  // structures at the same distance: the shell at chi contributes its
  // two field windows times the 3D power at k = (ell+1/2)/f_K(chi),
  // weighted by the measure dchi/f_K^2. The large-scale term uses
  // q_c b_c P for every pair. Only a source partner receives the
  // cluster's own mass-profile term q_c P_cm^1h.
  //
  // One iteration computes the spectra of two consecutive pairs at one
  // multipole: first_pair in SIMD lane 0 and next_pair in lane 1. Each
  // lane is a complete radial sum over all nodes in increasing order; the
  // two lanes are never added.
  //
  // first_pair advances by two. When npair is odd, the last iteration
  // repeats pair npair-1 in lane 1, and that duplicate is discarded when
  // storing. Collapse both output indices so a short multipole array still
  // offers enough independent spectra for eight workers. Neither threads
  // nor lanes share a reduction, so the result does not depend on the
  // thread count.
  #pragma omp parallel for collapse(2) schedule(static)
  for (int index=0; index<nell; index++) {
    for (int first_pair=0; first_pair<npair; first_pair+=2) {
      // Lane 1's pair: the next row, or a repeat of the last row when
      // first_pair is already the final pair of an odd npair.
      const int next_pair = first_pair+1 < npair ? first_pair+1 : npair-1;
      const int pair_id[2] = {first_pair, next_pair};
      const double* q[2];      // unbiased left cluster windows
      const double* qb[2];     // biased left cluster windows
      const double* right[2];  // partner windows, including its bias
      const double* own[2];    // one-halo profile, or NULL for density
      double factor[2];        // shear transfer, or unity for density
      const double* restrict pk = power[index];

      // Fix each lane's physical role before visiting shells. A cluster
      // partner (field >= nbase) reads q_c' b_c'; a galaxy reads its
      // biased W_g; a source (nlens <= field < nbase) reads W_s and
      // also receives the selected halo's profile P_cm^1h of the
      // left cluster's richness row and the shear factor F_ell.
      for (int lane=0; lane<2; lane++) {
        const int left = pairs[0][pair_id[lane]];
        const int field = pairs[1][pair_id[lane]];
        q[lane] = window[left];
        qb[lane] = weighted[left];
        own[lane] = NULL;
        factor[lane] = 1.0;
        if (field >= nbase) {
          right[lane] = weighted[field-nbase];
        } else {
          right[lane] = base[field];
          if (field >= nlens) {
            const double l = ell[index];
            const double shifted = l+0.5;
            own[lane] = p1h[richness[left]][index];
            factor[lane] = sqrt((l-1.0)*l*(l+1.0)*(l+2.0))
                           /(shifted*shifted);
          }
        }
      }

      // Explicit row pointers keep the node loop free of pointer-array
      // lookups. restrict promises that no pointer used in this iteration
      // modifies these rows. The node loop only reads them; the single
      // write per lane, to the output after the loop, touches disjoint
      // memory.
      const double* restrict q0 = q[0];
      const double* restrict q1 = q[1];
      const double* restrict qb0 = qb[0];
      const double* restrict qb1 = qb[1];
      const double* restrict right0 = right[0];
      const double* restrict right1 = right[1];
      const double* restrict own0 = own[0];
      const double* restrict own1 = own[1];

      // scalar: for either pair lane s = 0, 1 (each line rounds once;
      // only the fma is fused),
      //   total = 0;
      //   for (int node=0; node<nnode; node++) {
      //     halo = own[s] == NULL ? 0 : own[s][node];
      //     large = qb[s][node]*pk[node];
      //     one_halo = q[s][node]*halo;
      //     left = large+one_halo;
      //     product = left*right[s][node];
      //     total = fma(product, measure[node], total);
      //   }
      //   spectra[pair_id[s]][index] = factor[s]*total;
      //
      // The halo's own mass contributes only for source partners. Its
      // weight is q, while the correlated matter term has weight q*b.
      // SIMD carries the two projected spectra in distinct lanes; the
      // shear conversion factor is applied when storing the results.
      //
      // setzero sets both lanes to 0.0: lane 0 starts the integral of
      // first_pair and lane 1 that of next_pair. It does not mix lanes.
      v2d vtotal = simde_mm_setzero_pd();

      // One node adds one shell's contribution, multiplied by its measure
      // dchi/f_K^2, to each lane's sum. Radial order is fixed for each
      // sum, so changing the thread count cannot change the order of
      // floating-point additions.
      for (int node=0; node<nnode; node++) {
        // scalar: halo = own[s] == NULL ? 0 : own[s][node]. A density
        // partner has no own-profile term; a source partner reads
        // P_cm^1h of its lane's cluster category at this shell.
        const double halo0 = NULL == own0 ? 0.0 : own0[node];
        const double halo1 = NULL == own1 ? 0.0 : own1[node];

        // scalar: large = qb[s][node]*pk[node]

        // set_pd(high, low) takes the high lane first: lane 0 gets
        // qb0[node], the q_c b_c of first_pair's cluster at this shell,
        // and lane 1 gets qb1[node], that of next_pair's cluster.
        const v2d vbiased = simde_mm_set_pd(qb1[node], qb0[node]);

        // set1 copies pk[node] = P_NL((ell+1/2)/f_K, z) of this shell
        // into both lanes: both pairs sample the same matter power.
        const v2d vpower = simde_mm_set1_pd(pk[node]);

        // mul_pd, lane by lane: q_c b_c P_NL, the large-scale cluster
        // amplitude of each pair, rounded once.
        const v2d vlarge = simde_mm_mul_pd(vbiased, vpower);

        // scalar: one_halo = q[s][node]*halo

        // set_pd(high, low): lane 0 gets q0[node] and lane 1 q1[node],
        // the unbiased windows q_c of the two pairs' clusters.
        const v2d vwindow = simde_mm_set_pd(q1[node], q0[node]);

        // set_pd(high, low): lane 0 gets halo0 and lane 1 halo1. Density
        // partners have zero here. Source partners receive their selected
        // richness profile, which can differ between the lanes.
        const v2d vprofile = simde_mm_set_pd(halo1, halo0);

        // mul_pd, lane by lane: q_c P_cm^1h. The cluster's own mass is
        // weighted by q_c, without b_c; it is zero for density partners.
        const v2d vhalo = simde_mm_mul_pd(vwindow, vprofile);

        // scalar: left = large+one_halo

        // add_pd, lane by lane: q_c (b_c P_NL + P_cm^1h), the one-halo
        // and biased matter terms of each pair added within that pair
        // only, rounded once.
        const v2d vleft = simde_mm_add_pd(vlarge, vhalo);

        // scalar: product = left*right[s][node]

        // set_pd(high, low): lane 0 gets right0[node] and lane 1
        // right1[node], each pair's partner window at this shell:
        // q_c' b_c' for a cluster, W_g for a galaxy, W_s for a source.
        // There is no product between different field pairs or
        // different distances.
        const v2d vright = simde_mm_set_pd(right1[node], right0[node]);

        // mul_pd: cluster amplitude times its own partner window, rounded once.
        const v2d vproduct = simde_mm_mul_pd(vleft, vright);

        // scalar: total = fma(product, measure[node], total)

        // set1 copies measure[node] = dchi/f_K^2 of this shell into both
        // lanes; the two pairs share this positive Limber measure.
        const v2d vmeasure = simde_mm_set1_pd(measure[node]);

        // fmadd: lane s becomes total_s = fma(product_s, measure[node],
        // total_s). Each lane adds this shell to its own pair's integral,
        // rounded once with an FMA instruction (see the note at v2d).
        // Radial summation order is unchanged.
        vtotal = simde_mm_fmadd_pd(vproduct, vmeasure, vtotal);
      }

      double result[2]; // one integrated scalar per lane

      // storeu copies lane 0, the integral of first_pair, to result[0]
      // and lane 1, that of next_pair, to result[1]. It accepts an
      // ordinary stack array without a vector-alignment requirement.
      simde_mm_storeu_pd(result, vtotal);

      // Apply each pair's transfer factor, F_ell for a source partner and
      // 1 otherwise, and store. When npair is odd the final group has
      // next_pair = first_pair; skipping lane 1 then discards that
      // duplicate instead of writing a nonexistent row.
      spectra[first_pair][index] = factor[0]*result[0];
      if (first_pair+1 < npair) {
        spectra[first_pair+1][index] = factor[1]*result[1];
      }
    }
  }

  free(weighted);
  free(pairs);
}


// ---------------------------------------------------------------------------
// Build all cluster pairs from one bounded multipole tile at a time.
// Python owns the final joint spectrum. No tile output survives its
// scatter; the base-base block was filled before this call and is not read.
// ---------------------------------------------------------------------------
void cluster_all_pairs_cov(
    const int nell,          // number of multipoles
    const double* ell,       // multipoles [nell], each at least 2
    const int nnode,         // radial quadrature nodes
    const double* a,         // scale factors [nnode]
    const double* distance,  // comoving distances [nnode] in c/H0
    const double* dchi,      // radial weights [nnode] in c/H0
    const int nbase,         // galaxy and shear fields together
    const int nlens,         // galaxy fields at the start of base
    const double* base,      // galaxy and shear windows [nbase,nnode]
    const int ncluster,      // cluster fields across all bins
    const double* window,    // cluster windows [ncluster,nnode]
    const double* bias,      // cluster biases [ncluster,nnode]
    const int nrichness,     // available richness profiles
    const int* richness,     // profile index for each cluster field
    double* result           // joint spectra [nell,nfield,nfield]
  )
{
  if (nell < 1 || nnode < 1 || nbase < 1 || ncluster < 1
      || nrichness < 1 || nrichness != cluster.richness_nbin
      || nlens < 0 || nlens > nbase
      || NULL == ell || NULL == a || NULL == distance
      || NULL == dchi || NULL == base || NULL == window
      || NULL == bias || NULL == richness || NULL == result) {
    log_fatal("cluster_all_pairs_cov: invalid inputs");
    exit(1);
  }
  const uint64_t fields = (uint64_t)nbase+ncluster;
  const uint64_t pairs = (uint64_t)ncluster*nbase
      +(uint64_t)ncluster*((uint64_t)ncluster+1)/2;
  if (fields > INT_MAX || pairs >= INT_MAX) {
    log_fatal("cluster_all_pairs_cov: field or pair count too large");
    exit(1);
  }
  const int nfield = (int)fields;
  const int npair = (int)pairs;
  // Check the C reader's profile rows and the flat output offsets even
  // for a caller that does not pass through the NumPy binding.
  if (fields > SIZE_MAX/sizeof(double)/fields/(size_t)nell) {
    log_fatal("cluster_all_pairs_cov: output dimensions overflow");
    exit(1);
  }
  for (int bin=0; bin<ncluster; bin++) {
    if (richness[bin] < 0 || richness[bin] >= nrichness) {
      log_fatal("cluster_all_pairs_cov: invalid richness index");
      exit(1);
    }
  }
  const double** base_rows = (const double**) malloc1d_generic(
      nbase, sizeof(*base_rows));
  const double** window_rows = (const double**) malloc1d_generic(
      ncluster, sizeof(*window_rows));
  const double** bias_rows = (const double**) malloc1d_generic(
      ncluster, sizeof(*bias_rows));
  for (int field=0; field<nbase; field++) {
    base_rows[field] = base+(size_t)field*nnode;
  }
  for (int field=0; field<ncluster; field++) {
    window_rows[field] = window+(size_t)field*nnode;
    bias_rows[field] = bias+(size_t)field*nnode;
  }

  // Both readers may fill lazy state. The first value also initializes
  // Pdelta's run-mode latch before any OpenMP worker enters the table.
  cluster_warmup();
  const double first_wave = (ell[0]+0.5)/distance[0];
  double first_power = 0.0;
  Pdelta_at_a(a[0], &first_wave, 1, &first_power);
  (void)pcm_1h_richness(first_wave, a[0], 0);

  const int tile_width = 1024;
  for (int start=0; start<nell; ) {
    const int count = nell-start < tile_width ? nell-start : tile_width;
    double** power = (double**) malloc2d(count, nnode);
    double*** profile = (double***) malloc3d(nrichness, count, nnode);
    double** triangular = (double**) malloc2d(npair, count);
    int workers = 1;
    int parallel = 1;
#ifdef _OPENMP
    workers = omp_get_max_threads();
    parallel = !omp_in_parallel();
#endif
    if (workers < 1 || (size_t)nrichness > SIZE_MAX/(size_t)count-3) {
      log_fatal("cluster_all_pairs_cov: invalid worker scratch size");
      exit(1);
    }
    const size_t stride = ((size_t)nrichness+3)*count;
    if (stride > (size_t)INT_MAX/(size_t)workers
        || (size_t)nrichness > (size_t)INT_MAX/(size_t)workers) {
      log_fatal("cluster_all_pairs_cov: worker scratch too large");
      exit(1);
    }
    double* scratch = (double*) malloc1d_generic(
        (size_t)workers*stride, sizeof(*scratch));
    double** own_pointers = (double**) malloc1d_generic(
        (size_t)workers*nrichness, sizeof(*own_pointers));
    int invalid = 0;
    #pragma omp parallel if(parallel) reduction(|:invalid)
    {
      int worker = 0;
#ifdef _OPENMP
      worker = omp_get_thread_num();
#endif
      double* const local = scratch+(size_t)worker*stride;
      double* const wave = local;
      double* const scale = wave+count;
      double* const power_row = scale+count;
      double* const own = power_row+count;
      double** const own_rows = own_pointers+(size_t)worker*nrichness;
      for (int bin=0; bin<nrichness; bin++) {
        own_rows[bin] = own+(size_t)bin*count;
      }
      #pragma omp for schedule(static)
      for (int node=0; node<nnode; node++) {
        const double factor = distance[node];
        const double scale_factor = a[node];
        for (int mode=0; mode<count; mode++) {
          wave[mode] = (ell[start+mode]+0.5)/factor;
          scale[mode] = scale_factor;
        }
        Pdelta_at_a(scale_factor, wave, count, power_row);
        pcm_1h_richness_fill(wave, scale, count, own_rows);
        for (int mode=0; mode<count; mode++) {
          const double value = power_row[mode];
          invalid |= !isfinite(value);
          power[mode][node] = value;
          for (int bin=0; bin<nrichness; bin++) {
            const double own_value = own_rows[bin][mode];
            invalid |= !isfinite(own_value);
            profile[bin][mode][node] = own_value;
          }
        }
      }
    }
    free(own_pointers);
    free(scratch);
    if (0 != invalid) {
      log_fatal("cluster_all_pairs_cov: power or profile not finite");
      exit(1);
    }

    limber_cluster_cov(count, ell+start, nnode, distance, dchi,
        nbase, nlens, base_rows, ncluster, window_rows, bias_rows,
        (const double* const*)power,
        (const double* const* const*)profile, richness, triangular);

    // Keep the same pair-major order and mirror each C result into
    // the field-major output cube after the radial sum completes.
    int pair = 0;
    for (int category=0; category<ncluster; category++) {
      const int cluster_field = nlens+category;
      for (int field=0; field<nbase; field++) {
        const int base_field = field < nlens ? field : field+ncluster;
        for (int mode=0; mode<count; mode++) {
          const size_t offset = (size_t)(start+mode)*nfield*nfield;
          const double value = triangular[pair][mode];
          result[offset+(size_t)cluster_field*nfield+base_field] = value;
          result[offset+(size_t)base_field*nfield+cluster_field] = value;
        }
        pair++;
      }
    }
    for (int first=0; first<ncluster; first++) {
      const int first_field = nlens+first;
      for (int second=first; second<ncluster; second++) {
        const int second_field = nlens+second;
        for (int mode=0; mode<count; mode++) {
          const size_t offset = (size_t)(start+mode)*nfield*nfield;
          const double value = triangular[pair][mode];
          result[offset+(size_t)first_field*nfield+second_field] = value;
          result[offset+(size_t)second_field*nfield+first_field] = value;
        }
        pair++;
      }
    }
    free(triangular);
    free(profile);
    free(power);
    start += count;
  }
  free(bias_rows);
  free(window_rows);
  free(base_rows);
}


// -----------------------------------------------------------------------
// Selected comoving abundance of one cluster category at scale factor a:
// the probability <phi_i|z> that a cluster at true redshift z lands in
// cluster redshift bin i, times the abundance n_A(a) of richness bin A,
// with category = i*nrichness+A. Units (c/H0)^-3; zero outside the
// selection support and the cluster scale-factor tables.
// -----------------------------------------------------------------------
static double selected_density(
    const double a,     // scale factor
    const int category  // cluster redshift and richness index
  )
{
  const int nrichness = cluster.richness_nbin;
  return phi_cluster(1.0/a-1.0, category/nrichness)
         *ncl_richness(a, category%nrichness);
}


// -----------------------------------------------------------------------
// Copy a galaxy/source snapshot and insert the cluster catalogs after the
// lenses, as lens-type fields:
//   window[0] = q_c b_c,  q_c = f_K^2 n_c/nbar_c,
// window[1] (magnification) and window[2] (alignment) zero. q_c is the
// normalized window of survey_cluster.selected_windows: integral q_c dchi
// = 1 on the quadrature snapshot, whose number per steradian nbar_c the
// caller passes for both snapshots, so the exact and matched terms see
// the same windows. b_c is the selected bias of richness bin A.
// Returns a heap-owned snapshot; release it with free_radial_cov.
// -----------------------------------------------------------------------
static struct radial_cov* insert_clusters(
    const struct radial_cov* base, // galaxy/source snapshot
    const int ncount,              // cluster categories
    const double* number_per_sr    // [ncount] nbar_c of the quadrature
  )
{
  struct radial_cov* joint = malloc(sizeof(*joint));
  if (NULL == joint) {
    log_fatal("cluster_nonlimber_cov: snapshot allocation failed");
    exit(1);
  }
  const int nnode = base->nnode;
  joint->nnode = nnode;
  joint->nlens = base->nlens+ncount;
  joint->nsource = base->nsource;
  const int nfield = joint->nlens+joint->nsource;
  joint->geometry = (double**) malloc2d(4, nnode);
  // Keep all five radial roles. The two bias windows are not part of
  // the linear correction and stay zero in the joint snapshot.
  joint->window = (double***) malloc3d(5, nfield, nnode);
  zero3d(joint->window, 5, nfield, nnode);

  // Geometry rows a, chi, f_K, dchi are shared. Galaxy fields keep their
  // positions; source s moves from base->nlens+s to joint->nlens+s.
  for (int row=0; row<4; row++) {
    for (int node=0; node<nnode; node++) {
      joint->geometry[row][node] = base->geometry[row][node];
    }
  }
  for (int role=0; role<3; role++) {
    for (int field=0; field<base->nlens+base->nsource; field++) {
      const int target = field < base->nlens ? field : field+ncount;
      for (int node=0; node<nnode; node++) {
        joint->window[role][target][node] = base->window[role][field][node];
      }
    }
  }

  // Cluster density windows, one category at a time (serial: the cluster
  // readers were warmed by the caller and are read on this thread only).
  for (int category=0; category<ncount; category++) {
    const int field = base->nlens+category;
    for (int node=0; node<nnode; node++) {
      const double a = joint->geometry[0][node];
      const double fk = joint->geometry[2][node];
      const double q = fk*fk*selected_density(a, category)
                       /number_per_sr[category];
      joint->window[0][field][node] = q
          *bcl_richness(a, category%cluster.richness_nbin);
    }
  }
  return joint;
}


// -----------------------------------------------------------------------
// Non-Limber correction of every pair of the joint cluster forecast.
//
// The selected clusters are density tracers like the lens galaxies, so
// they enter the separable linear projection of nonlimber_pairs_cov as
// further lens-type fields, with the exact spherical-Bessel transfer
//
//   F_c(l,k) = integral dchi q_c b_c D j_l(k chi)
//              [- integral dchi q_c f D j_l''(k chi), with include_rsd],
//
// and the matched Limber term of the same windows. Here D is the linear
// growth, f = dln D/dln a its rate, and j_l the spherical Bessel function.
// The galaxy fields get the same Kaiser term (the linear redshift-space
// distortion) with their unbiased n(z) when include_rsd is 1.
//
// The caller adds the correction exact - matched to the nonlinear Limber
// spectra below lmax. This is the FKEM split of Fang, Krause, Eifler &
// MacCrann (arXiv:1911.11947), as the likelihood does for w_gg, w_cc and
// w_cg (cosmo2D_nonlimber_fkem.c C_cl_tomo and the non-Limber section
// of cosmo2D_cluster.c).
//
// Steps:
//   1. nbar_c = sum_nodes f_K^2 n_c dchi on the quadrature snapshot, the
//      normalization of survey_cluster.selected_windows;
//   2. the joint quadrature and ln(chi) snapshots (insert_clusters);
//   3. with include_rsd, the unbiased densities on the ln(chi) nodes:
//      n_l H/H0 (W_gal) for lens l, q_c for cluster c;
//   4. nonlimber_pairs_cov, then exact - matched in the rows that contain
//      a lens or cluster, zero in the source-source rows.
// Output rows use the i-major triangular order of the joint fields.
// -----------------------------------------------------------------------
void cluster_nonlimber_cov(
    const struct radial_cov* radial, // galaxy/source quadrature snapshot
    const double amin,               // far boundary of radial
    const int nwindow,               // efficiency samples used for radial
    const int include_rsd,           // Kaiser term switch
    const int lmax,                  // last corrected multipole
    const int nchi,                  // log-distance samples
    const double chi_min,            // near distance in c/H0
    double* const* correction        // joint triangular output rows
  )
{
  // The geometry and neutrino checks of nonlimber_spectra_cov (this path
  // calls nonlimber_pairs_cov directly, so they are repeated here), plus
  // the cluster setup:
  // initialized bins, no cluster magnification (the forecast's cluster
  // fields carry none) and a snapshot without the alignment window.
  if (NULL == radial || radial->nnode < 1) {
    log_fatal("cluster_nonlimber_cov needs a nonempty radial snapshot");
    exit(1);
  }
  const int intervals = nchi > 0 ? nchi-1 : 0;
  if (lmax < 2
      || lmax > INT_MAX-16
      || intervals < 64
      || intervals > INT_MAX/4
      || 0 != (intervals & (intervals-1))
      || !isfinite(chi_min)
      || chi_min <= 0.0
      || (0 != include_rsd
          && 1 != include_rsd)
      || 0.0 != cosmology.Omega_nu
      || fabs(cosmology.Omega_m+cosmology.Omega_v-1.0) > 1.e-10) {
    log_fatal("cluster_nonlimber_cov needs flat massless cosmology, "
              "lmax >= 2, nchi=2^n+1 >= 65, chi_min > 0 and RSD 0/1");
    exit(1);
  }
  if (cluster.zdist_nbin < 1
      || cluster.richness_nbin < 1
      || 0.0 != cluster.magnification) {
    log_fatal("cluster_nonlimber_cov: initialize the cluster bins, "
              "with cluster magnification 0");
    exit(1);
  }
  // the covariance's RSD fields carry no redshift-space counterterm
  if (include_rsd) {
    for (int i=0; i<redshift.clustering_nbin; i++) {
      if (0.0 != galpha2(i)) {
        log_fatal("cluster_nonlimber_cov: alpha_2 = %g in lens bin %d, but "
                  "the covariance omits the alpha_2 counterterm: set "
                  "alpha_2 = 0 or turn RSD off for the covariance",
                  galpha2(i), i);
        exit(1);
      }
    }
  }

  for (int source=0; source<radial->nsource; source++) {
    for (int node=0; node<radial->nnode; node++) {
      if (0.0 != radial->window[2][radial->nlens+source][node]) {
        log_fatal("cluster_nonlimber_cov: build the snapshot without IA");
        exit(1);
      }
    }
  }

  // --- 1. CATALOG NORMALIZATIONS ON THE QUADRATURE NODES ---

  // Warm the lazy cluster tables on this thread (ncl/bcl through
  // cluster_warmup, phi through its first read).
  cluster_warmup();
  (void) phi_cluster(1.0/radial->geometry[0][0]-1.0, 0);

  const uint64_t categories =
      (uint64_t) cluster.zdist_nbin*cluster.richness_nbin;
  const uint64_t fields =
      (uint64_t) radial->nlens+categories+radial->nsource;
  if (categories > INT_MAX || fields > INT_MAX
      || fields*(fields+1)/2 > INT_MAX) {
    log_fatal("cluster_nonlimber_cov category or pair count exceeds int range");
    exit(1);
  }
  const int ncount = (int) categories;
  double* number_per_sr = (double*) malloc1d(ncount);
  for (int category=0; category<ncount; category++) {
    double sum = 0.0;
    for (int node=0; node<radial->nnode; node++) {
      const double fk = radial->geometry[2][node];
      sum += selected_density(radial->geometry[0][node], category)
             *fk*fk*radial->geometry[3][node];
    }
    if (!(sum > 0.0)) {
      log_fatal("cluster_nonlimber_cov: cluster category %d is empty",
                category);
      exit(1);
    }
    number_per_sr[category] = sum;
  }

  // --- 2. JOINT SNAPSHOTS: LENSES, CLUSTERS, SOURCES ---

  struct radial_cov* joint = insert_clusters(radial, ncount, number_per_sr);
  struct radial_cov* logarithmic_base = radial_logchi_cov(
      amin, chi_min, nchi, nwindow, 0);
  struct radial_cov* logarithmic = insert_clusters(logarithmic_base, ncount,
      number_per_sr);
  free_radial_cov(logarithmic_base);

  // --- 3. UNBIASED DENSITIES FOR THE KAISER TERM ---

  double** rsd = NULL;
  if (include_rsd) {
    rsd = (double**) malloc2d(joint->nlens, nchi);
    for (int node=0; node<nchi; node++) {
      const double a = logarithmic->geometry[0][node];
      const double hubble = hoverh0v2(a, chi_all(a).dchida);
      const double fk = logarithmic->geometry[2][node];
      for (int field=0; field<joint->nlens; field++) {
        if (field < radial->nlens) {
          rsd[field][node] = W_gal(a, field, hubble);
        } else {
          const int category = field-radial->nlens;
          rsd[field][node] = fk*fk*selected_density(a, category)
                             /number_per_sr[category];
        }
      }
    }
  }

  // --- 4. EXACT AND MATCHED SPECTRA, AND THEIR DIFFERENCE ---

  const int nfield = (int) fields; // checked before snapshot allocation
  const int npair = (int) (fields*(fields+1)/2);
  double*** terms = (double***) malloc3d(2, npair, lmax-1);
  // limber_rsd = 0: the cluster forecast's Limber spectra carry no RSD,
  // so the matched term stays without it (nonlimber_pairs_cov).
  nonlimber_pairs_cov(joint, logarithmic, (const double* const*) rsd, 0,
      amin, lmax, nchi, chi_min, terms[0], terms[1]);

  // A pair holds a lens or cluster exactly when its first field does
  // (lens-type fields come first in the triangular order).
  int pair = 0;
  for (int first=0; first<nfield; first++) {
    for (int second=first; second<nfield; second++) {
      for (int index=0; index<lmax-1; index++) {
        correction[pair][index] = first < joint->nlens
            ? terms[0][pair][index]-terms[1][pair][index]
            : 0.0;
      }
      pair++;
    }
  }

  free(terms);
  free(rsd);
  free_radial_cov(logarithmic);
  free_radial_cov(joint);
  free(number_per_sr);
}
