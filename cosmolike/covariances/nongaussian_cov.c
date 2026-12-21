#include <math.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "nongaussian_cov.h"
#include "cosmolike/basics.h"
#include "cosmolike/cosmo3D.h"
#include "cosmolike/halo_model/halo.h"
#include "cosmolike/halo_model/halo_shared.h"
#include "cosmolike/structs.h"
#include "log.c/src/log.h"
#include "simde/x86/sse2.h"
#include "simde/x86/fma.h"


// SIMD (single instruction, multiple data) keeps independent integrals in
// separate lanes. In a halo moment each lane carries one k or one (K,Q)
// pair through the entire mass integral. The profile builder instead
// evaluates four independent masses at a time.
//
// SIMDe maps a v4d to one AVX register on x86 and two NEON registers on
// arm64. cosmo_fmadd4/fnmadd4/fmsub4 split those halves where needed so
// a*b+c, c-a*b and a*b-c receive the same single rounding as the v2d
// path. The indexed table reads remain scalar; loadu/storeu accept an
// unaligned address but still require the vector's full lane count.

// ---------------------------------------------------------------------------
// Estimate the limit of eleven integrals with progressively smaller M_min.
//
// The integrals omit a slowly decreasing low-mass remainder. Wynn's epsilon
// algorithm, a sequence accelerator, removes successive geometric parts of
// that remainder without changing the halo abundance or bias. Its
// recurrence is
//
//   epsilon[-1,n] = 0, epsilon[0,n] = partial[n],
//   epsilon[p+1,n] = epsilon[p-1,n+1]
//                    + 1/(epsilon[p,n+1]-epsilon[p,n]).
//
// Even columns estimate the integral; odd columns are auxiliary reciprocal
// differences. Eleven partial sums permit five extrapolation steps.
// partial[n] integrates from the lower bound M_n = 10^(-4n) M_sun/h
// upward, so the bounds 1, 10^-4, ..., 10^-40 M_sun/h are equally spaced
// in lnM, the integration coordinate.
//
// Why the remainder is geometric: suppose the integrand below these bounds
// is a power law, dI/dlnM = c M^alpha with alpha > 0. The part still
// missing below M_n is then (c/alpha) M_n^alpha = (c/alpha) r^n, with the
// ratio r = 10^(-4 alpha), so equal steps in lnM shrink the remainder by
// the same factor each time.
//
// Column 2p of the epsilon table equals Shanks' transform of order p, an
// extrapolation that is exact when the remainder is a sum of p such
// geometric terms.
//
// Stopping rules:
//   - A zero difference gives no further information: stop at the last
//     finite even column rather than divide by zero. This guards
//     already-converged sequences; it does not replace convergence checks
//     with more accurate halo tables and quadrature rules.
//   - A growing correction can signal a pole in the extrapolation, where
//     a tiny change in a partial sum produces a large change in I11. Keep
//     the previous estimate then, instead of always taking the highest
//     finite order. No halo mass or bias is rescaled.
// ---------------------------------------------------------------------------
static double halo_wynn_cov(
    const double* partial // eleven integrals with decreasing lower mass
  )
{
  double epsilon[12][11] = {{0.0}}; // row 0 represents column -1
  double estimate = partial[10];   // finite integral before extrapolation
  double last_change = INFINITY;   // accept the first finite correction

  for (int node=0; node<11; node++) {
    epsilon[1][node] = partial[node];
  }

  // Build one shorter column at a time. Array row column stores the
  // mathematical epsilon column column-1, because row 0 holds epsilon_-1.
  // Thus odd array rows contain integral estimates. Select their last
  // entry to retain the newest, deepest partial integral at every order.
  for (int column=2; column<12; column++) {
    // A zero difference means the sequence no longer changes at this
    // order; a non-finite entry means the reciprocal overflowed. Either
    // way, return the last accepted estimate.
    for (int node=0; node<12-column; node++) {
      const double difference = epsilon[column-1][node+1]
                                -epsilon[column-1][node];
      if (0.0 == difference) {
        return estimate;
      }
      epsilon[column][node] = epsilon[column-2][node+1]+1.0/difference;
      if (!isfinite(epsilon[column][node])) {
        return estimate;
      }
    }

    // An odd array row is an even mathematical column, a new estimate of
    // the integral. Accept its deepest entry only if the change from the
    // previous estimate has not grown; otherwise keep that estimate.
    if (1 == column % 2) {
      const double change = fabs(epsilon[column][11-column]-estimate);
      if (change > last_change) {
        return estimate;
      }
      estimate = epsilon[column][11-column];
      last_change = change;
    }
  }
  return estimate;
}

// ---------------------------------------------------------------------------
// AVX2 groups four independent halo mass integrals per register.
// The two-lane path below retains the original pairwise loads and stores.
// ---------------------------------------------------------------------------
#if defined(SIMDE_X86_AVX2_NATIVE)
enum { moment_lanes_cov = 4 };
typedef v4d moment_vector_cov;

// scalar: v[lane] = profile[lane][node]. Each row is contiguous in M.
static inline moment_vector_cov moment_profiles_cov(
    const double* const* profile, int node
  )
{
  // set_pd specifies the highest lane first.
  return simde_mm256_set_pd(profile[3][node], profile[2][node],
                            profile[1][node], profile[0][node]);
}

// scalar: multiply the two density legs of the same pair, lane by lane.
static inline moment_vector_cov moment_product_cov(
    moment_vector_cov left, moment_vector_cov right
  )
{
  return simde_mm256_mul_pd(left, right);
}

// scalar: sum[lane] = fma(legs[lane], weight, sum[lane]).
static inline moment_vector_cov moment_add_cov(
    moment_vector_cov legs, double weight, moment_vector_cov sum
  )
{
  // At fixed (a,M), the abundance and bias weights are shared by all k.
  return cosmo_fmadd4(legs, simde_mm256_set1_pd(weight), sum);
}

// Copy the individual sums into a full-width, possibly unaligned array.
static inline void moment_store_cov(double* result, moment_vector_cov sum)
{
  simde_mm256_storeu_pd(result, sum);
}

#endif

// ---------------------------------------------------------------------------
// Build the mass moments shared by halo-model super-sample covariance
// (SSC, the response to density modes larger than the survey) and the
// connected non-Gaussian (cNG) covariance.
//
// A halo of mass M contributes its normalized Fourier profile u(k|M), the
// NFW (Navarro-Frenk-White) density profile. Correlating mu density legs
// in the same halo gives one profile per leg:
//
//   I_mu^beta(k1,...,kmu;a) = integral dlnM (dn/dlnM)
//                            b_beta(M,a) (M/rho_cb)^mu product_i u(ki|M),
//   b_0 = 1, b_1 = linear halo bias,
//   rho_cb = mean density of cold dark matter plus baryons (cb).
//
// Array names write beta first and mu second: I11 = I_1^1 (one profile,
// one bias), I02 = I_2^0, I12 = I_2^1, I13 = I_3^1 and I04 = I_4^0.
// Each leg brings the volume V = M/rho_cb that the halo mass would fill
// at the mean cb density. With one number density per halo, I_mu^beta
// has units of L^(3mu-3), L = c/H0: I11 is dimensionless and I04 is L^9.
//
// This is the halo-moment definition of Takada & Hu (2013), Eq. 25,
// arXiv:1302.6994, applied to the cb field. Halos count collapsed cold
// matter plus baryons, so their peak height and abundance use
//
//   nu = 1.686/sigma_cb(M,a),
//   dn/dlnM = (rho_cb/M) f(nu,a) nu dlnnu/dlnM.
//
// 1.686 is delta_c, the linear density contrast at which a spherical
// overdensity collapses (the value halo.c uses).
//
// The multiplicity f obeys (M/rho_cb) dn = f(nu) dnu: f(nu) dnu is the
// mass density in halos with peak heights between nu and nu+dnu, divided
// by the mean cb density. The core normalizes the fitted f by
// integral b f dnu = 1 over all nu (matter is unbiased with respect to
// itself), not by integral f dnu = 1.
//
// See Ichiki & Takada (2012), arXiv:1108.4688, and Castorina et al.
// (2014), arXiv:1311.1212, for the cold-field mass-function prescription.
// There is no total-matter halo-statistics switch.
//
// sigma2, fnu, hb1nu, conc and u_nfw_c are the public core readers.
// Concentration inherits D_cb(M,a) = sigma_cb(M,a)/sigma_cb(M,1); the
// M200m radius still uses the core's 200*rho_m mass definition. Reusing
// readers does not change them.
//
// The moment's M/rho_cb factor makes this a cb-density moment. A later
// total-matter observable needs its cb fractions and neutrino cross terms;
// do not silently interpret this as a full massive-neutrino matter model.
// For the pinned massless test configuration cb and total matter coincide.
//
// Low-mass completion. With ordinary finite mass panels only I11
// receives a completion. By the normalization above,
// integral dn b M/rho_cb = 1 over all masses, so I11(k=0) should be one:
// the 2-halo power then tends to P_lin at large scales. A finite lower
// cutoff M_min misses part of that integral. Define
//
//   A = 1 - sum_mass dlnM (dn/dlnM) b M/rho_cb
//
// on this same quadrature, and add A*u(k|M_min) to I11: the missing
// biased mass is assigned to halos of mass exactly M_min (Mead et al.
// 2020, arXiv:2005.00009, Appendix A). Thus I11(0) = 1 at every a,
// independent of the finite lower mass cutoff.
//
// Higher moments are left uncorrected, as in the core halo-model
// convention; Mead et al. note that halos below M_min add very little to
// the one-halo integral, which carries an extra mass factor. No division
// by a bias-normalization table is applied.
//
// The default panels extend to 10^-40 with eleven four-decade intervals
// below 10^4. For these panels, extrapolate the raw I11 partial integrals
// with Wynn's algorithm first. Extrapolate their zero-k bias weights by
// the same rule and add only [1-Wynn(I11(0))]*u(k|M_min). This keeps the
// exact large-scale normalization while reducing the weight assigned to
// that profile. In one formula,
//
//   I11(k) = E(k) + [1-E(0)] u(k|M_min),
//
// where E(k) is the Wynn limit of the I11 partial integrals at k (with
// other panel layouts, E is the finite integral itself). Higher moments
// converge quickly because of their extra mass factors; they use the
// finite integrals without extrapolation or completion.
//
// Computation proceeds in four visible stages:
//   1. Build one mass rule shared by all a and k, with covariance-owned
//      panels and node counts. The core Ntable settings are never modified.
//   2. Compute each mass/scale-factor abundance, bias and concentration
//      once. Store the five mass weights needed by all later sums together.
//   3. Compute u(k|M) once per (a,k,M), shared by every pair involving k.
//   4. Sum I11 and the five pair moments. Each SIMD lane integrates
//      I11 at one wavenumber or the five moments of one (K,Q) pair.
//      Each lane adds its mass nodes in a fixed order (I11: nodes above
//      10^4 first, then the tail panels downward; pairs: increasing mass).
//      No sum is split between threads.
//
// Code map:
//   mass[0..2][node]          - M, V = M/rho_cb and dlnM/V at each
//                               quadrature node
//   weights[0..4][row][node]  - dn b V, dn V^2, dn b V^2, dn b V^3 and
//                               dn V^4, with dn = (dn/dlnM) dlnM at a[row]
//   profile[row][index][node] - u(k[row][index]|M); the extra slot
//                               node = nmass is the M_min completion halo
//   completion[row]           - that halo's weight, 1 - E(0)
//
// Parameters:
//   a[na], k[na][nk] - current scale factors and their wavenumber grids
//   lnm_edges[npanel+1], nquad - mass panels and Gauss-Legendre (GL)
//                                nodes per panel
//   i11 - caller-owned [na][nk], dimensionless
//   moments - caller-owned [5][na][npair], npair=nk*(nk+1)/2
// Pair order is (0,0),(0,1),...,(1,1),... in the supplied k grid: pair
// (first,second), first <= second, has K = k[row][first] and
// Q = k[row][second].
// Roles are I02(K,Q), I12(K,Q), I13(K,Q,Q), I13(K,K,Q), I04(K,K,Q,Q).
// Their dimensions are L^3,L^3,L^6,L^6,L^9 with L=c/H0.
//
// Passing NULL for moments requests I11 alone. The SSC logarithmic
// slope needs I11 at two nearby wavenumbers, but its higher moments
// are already known at the central wavenumber. In that case no pair
// table is allocated and no two-, three- or four-profile sum is done.
//
// Thread safety: calls are serial at the entry point (one thread enters
// this function). Lazy core tables are warmed before workers read them
// (stage 2). There is no covariance static cache; grouped scratch is
// released before return. Writable rows cannot share memory with inputs
// or with each other.
//
// Public reader table precision is part of the supplied core state: an
// accuracy scan of this covariance has to vary it together with the
// covariance's own controls.
// ---------------------------------------------------------------------------
void halo_moments_cov(
    const int na,                  // scale-factor count
    const double* a,              // scale factors
    const int nk,                  // wavenumber count per scale factor
    const double* const* k,       // wavenumber rows
    const int npanel,              // logarithmic mass-panel count
    const double* lnm_edges,      // increasing logarithmic mass edges
    const int nquad,               // quadrature nodes per panel
    double* const* i11,            // one-profile biased moment
    double** const* moments        // five roles, or NULL for I11 only
  )
{
  if (na < 1
      || nk < 1
      || npanel < 1
      || like.halo_model[3] != HALO_PROFILE_NFW) {
    log_fatal("halo_moments_cov needs positive sizes and NFW profiles");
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
    log_fatal("halo_moments_cov: unsupported mass rule %d", nquad);
    exit(1);
  }
  // Check each scale factor and its k grid before any shared tables are
  // constructed. All samples must lie in the public readers' domain.
  for (int row=0; row<na; row++) {
    if (!isfinite(a[row])
        || a[row] < limits.a_min
        || a[row] >= 1.0) {
      log_fatal("halo_moments_cov: a[%d] must be in [%g,1)",
                row, limits.a_min);
      exit(1);
    }
    for (int node=0; node<nk; node++) {
      if (!isfinite(k[row][node])
          || k[row][node] < 0.0) {
        log_fatal("halo_moments_cov needs finite k >= 0; row %d, node %d",
                  row, node);
        exit(1);
      }
    }
  }
  const double lnm_min = log(limits.halo_sigma_min);
  const double lnm_max = log(limits.halo_m[RANGE_MAX]);

  for (int edge=0; edge<=npanel; edge++) {
    if (!isfinite(lnm_edges[edge])
        || lnm_edges[edge] < lnm_min
        || lnm_edges[edge] > lnm_max
        || (edge > 0
            && lnm_edges[edge] <= lnm_edges[edge-1])) {
      log_fatal("halo_moments_cov needs increasing lnM edges inside "
                "the core sigma range [%g,%g]", lnm_min, lnm_max);
      exit(1);
    }
  }

  // --- 1. COMMON MASS QUADRATURE AND PAIR ORDER ---

  // Recognize the documented tail sequence: edges 0..11 must equal
  // ln(10^(-40+4*edge)), the bounds 10^-40, 10^-36, ..., 10^4 M_sun/h,
  // to 1e-12 in lnM. Other supplied panel layouts remain ordinary finite
  // integrals, useful for independent comparisons.
  int ntail = 0; // panels used by the eleven-term extrapolation
  if (npanel >= 11) {
    ntail = 11;
    for (int edge=0; edge<=11; edge++) {
      if (fabs(lnm_edges[edge]-(-40.0+4.0*edge)*log(10.0)) > 1.e-12) {
        ntail = 0;
      }
    }
  }
  // Tiny-halo profiles vary very slowly within each four-decade panel.
  // The tested tail rule starts at 32 nodes; ordinary mass panels retain
  // at least 64. Refining integration accuracy raises both rules: main
  // rules 64 and 96 pair with 32 tail nodes, larger ones with half.
  const int tail_nquad = nquad <= 96 ? 32 : nquad/2;
  const int tail_nodes = ntail*tail_nquad;
  const int64_t mass_count =
      (int64_t) tail_nodes+(int64_t) (npanel-ntail)*nquad;
  const int64_t pair_count = (int64_t) nk*(nk+1LL)/2;
  const int64_t profile_count = (int64_t) na*nk;
  if (mass_count >= INT_MAX ||
      pair_count > INT_MAX ||
      profile_count > INT_MAX) {
    log_fatal(
        "halo_moments_cov: mass, pair or profile count exceeds int range");
    exit(1);
  }
  const int nmass = (int) mass_count;
  const int npair = NULL == moments ? 0 : (int) pair_count; // requested pairs
  const double rho_cb = cosmology.rho_crit*omega_halo_field();

  if (!isfinite(rho_cb)
      || rho_cb <= 0.0) {
    log_fatal("halo_moments_cov needs a positive initialized cb density");
    exit(1);
  }

  // mass roles are M, the volume V=M/rho_cb, and dlnM/V. The last role
  // supplies the density prefactor of dn/dlnM before f(nu)*nu*dlnnu/dlnM.
  const double mass_min = exp(lnm_edges[0]);
  double** mass = (double**) malloc2d(3, nmass);
  int** pairs = NULL; // no pair indices are needed for I11 alone

  if (npair > 0) {
    pairs = (int**) malloc2d_int(2, npair);
  }

  // Two fixed Gauss-Legendre rules: nquad nodes for each ordinary
  // panel and tail_nquad nodes for each tail panel. Each rule is mapped
  // onto every logarithmic interval of its kind.
  gsl_integration_glfixed_table* rule = malloc_gslint_glfixed(nquad);
  gsl_integration_glfixed_table* tail_rule =
      malloc_gslint_glfixed(tail_nquad);

  // Low-mass tail panels use the smaller rule; every panel above 10^4
  // uses the main nquad rule. Both parts store the same physical
  // quantities, so the later halo and SIMD loops do not need separate
  // integration formulas. GSL returns a panel's nodes in increasing lnM,
  // so the global node index runs through the masses in increasing order:
  // the tail panels first (indices below tail_nodes), then the others.
  for (int panel=0; panel<npanel; panel++) {
    const int count = panel < ntail ? tail_nquad : nquad;
    const int start = panel < ntail ? panel*tail_nquad
                                    : tail_nodes+(panel-ntail)*nquad;
    // Map one Gaussian node into this panel and store its three mass-only
    // quantities at the global index used by every redshift and k row.
    for (int node=0; node<count; node++) {
      const int index = start+node;
      double lnm;      // logarithmic mass abscissa
      double measure;  // positive dlnM quadrature measure

      gsl_integration_glfixed_point(lnm_edges[panel], lnm_edges[panel+1],
                                    node, &lnm, &measure,
                                    panel < ntail ? tail_rule : rule);

      // Store physical mass, cb volume, and the weighted number prefactor
      // separately: subsequent redshift rows share these same mass nodes.
      mass[0][index] = exp(lnm);
      mass[1][index] = mass[0][index]/rho_cb;
      mass[2][index] = measure/mass[1][index];
    }
  }

  gsl_integration_glfixed_table_free(rule);
  gsl_integration_glfixed_table_free(tail_rule);

  // Enumerate the upper triangle once. Each output pair can then locate
  // its two profile rows directly, without searching the wavenumber grid.
  if (npair > 0) {
    int pair = 0; // position in the common upper-triangle pair list

    for (int first=0; first<nk; first++) {
      for (int second=first; second<nk; second++) {
        pairs[0][pair] = first;
        pairs[1][pair] = second;
        pair++;
      }
    }
  }

  // --- 2. HALO STATISTICS AT EACH (a,M), WITH SERIAL TABLE WARMUP ---

  // Public readers may build tables on their first call. Complete that
  // setup here so the parallel loops below only read initialized tables.
  // No table depends on the a or M of the call that builds it, so one
  // serial call per reader suffices.
  //
  // sigma2 builds the shared (lnM,a) variance and mass-slope tables
  // (matter and cb), which dlognudlogm and conc also read; fnu builds the
  // table of its normalization alpha(a); u_nfw_c builds the NFW transform
  // table. hb1nu reads fixed coefficients of the Tinker bias fit and is
  // called so that every reader used below has run once serially. (void)
  // discards the values: only the setup matters.
  (void) sigma2(mass_min, a[0]);
  (void) dlognudlogm(mass_min, a[0]);
  (void) fnu(1.0, a[0]);
  (void) hb1nu(1.0, a[0]);
  (void) u_nfw_c(conc(mass_min, a[0]), 1.0, mass_min, a[0]);

  // The weights already include dlnM. Their role is the power of volume
  // and whether a bias is present: bV, V^2, bV^2, bV^3, V^4 times dn.
  // Roles 0..4 therefore feed I11, I02, I12, both I13 and I04. The
  // concentration rows have one extra slot, index nmass, for the M_min
  // halo of the completion; completion[row] holds that halo's weight.
  double*** weights = (double***) malloc3d(5, na, nmass);
  double** concentration = (double**) malloc2d(na, nmass+1);
  double* completion = malloc(sizeof(double)*na);

  if (NULL == completion) {
    log_fatal("halo_moments_cov: cannot allocate completion weights");
    exit(1);
  }

  // A halo moment sums contributions from halos of every mass. Each mass
  // interval contributes its expected number density times profile, volume
  // and bias factors. The abundance, volume and bias do not depend on k,
  // so prepare their products once for all later profile integrals.
  //
  // Every (scale factor, mass) weight is independent. Distribute both
  // indices so a call with only one scale factor still has enough work
  // for eight or ten threads. The completion sum below is separate:
  // sharing its additions among workers would change their rounding order.
  #pragma omp parallel for collapse(2) schedule(static)
  for (int row=0; row<na; row++) {
    // At each mass, turn the peak height into a weighted halo abundance.
    // Combine it with bias and volume powers for the later profile sums.
    // Each worker writes a different node; no shared sum is updated here.
    // The peak height is nu = delta_c/sigma_cb(M,a), delta_c = 1.686.
    for (int node=0; node<nmass; node++) {
      const double m = mass[0][node];
      const double volume = mass[1][node];
      const double nu = 1.686/sqrt(sigma2(m, a[row]));
      const double bias = hb1nu(nu, a[row]);

      // number = (dn/dlnM)*dlnM at this mass and scale factor. mass[2]
      // holds dlnM*rho_cb/M, so number = (rho_cb/M) f(nu) nu
      // (dlnnu/dlnM) dlnM: the header's mass function times the
      // quadrature measure. Attach powers of the halo volume and bias to
      // form the five moment weights.
      const double number = mass[2][node]*fnu(nu, a[row])*nu
                            *dlognudlogm(m, a[row]);
      const double volume2 = volume*volume;

      weights[0][row][node] = number*bias*volume;
      weights[1][row][node] = number*volume2;
      weights[2][row][node] = number*bias*volume2;
      weights[3][row][node] = weights[2][row][node]*volume;
      weights[4][row][node] = weights[1][row][node]*volume2;

      // Every wavenumber at this mass uses the same concentration.
      concentration[row][node] = conc(m, a[row]);
    }
  }

  // At k=0 every normalized halo profile is one, so the biased mass
  // weights alone give the resolved part of I11(0). Their integral must
  // equal one when all matter is included. For the default tail, estimate
  // that integral's limit before assigning the residual to the minimum-
  // mass profile. One worker owns every partial sum at each scale factor.
  #pragma omp parallel for schedule(static)
  for (int row=0; row<na; row++) {
    double resolved = 0.0; // resolved biased mass fraction at this a

    for (int node=tail_nodes; node<nmass; node++) {
      resolved += weights[0][row][node];
    }

    // Begin with the integral above 10^4. Append successively lower panels
    // to obtain bounds 1, 10^-4, ..., 10^-40. Extrapolation estimates the
    // unintegrated tail; any small remaining normalization error is kept
    // explicit in completion, rather than rescaling the fitted bias.
    //
    // partial[n] is the integral down to 10^(-4n), the Wynn sequence. The
    // I11 loop of stage 4a adds the same nodes in this same order, so at
    // k=0, where u=1, its partial sums equal these exactly.
    if (ntail > 0) {
      double partial[11]; // cumulative bias-weighted integrals
      for (int panel=ntail-1; panel>=0; panel--) {
        for (int node=panel*tail_nquad;
             node<(panel+1)*tail_nquad; node++) {
          resolved += weights[0][row][node];
        }
        partial[ntail-1-panel] = resolved;
      }
      resolved = halo_wynn_cov(partial);
    }

    // Assign the missing k=0 weight to a profile at the minimum mass.
    completion[row] = 1.0-resolved;
    concentration[row][nmass] = conc(mass_min, a[row]);
  }

  // --- 3. SHARED PROFILES, INCLUDING THE M_min COMPLETION PROFILE ---

  // R_200m = [3M/(4 pi Delta rho_m)]^(1/3) is a comoving radius, with
  // Delta=200 and rho_m=rho_crit Omega_m. It depends on mass, not k or a.
  // For each shell and mass, shape[0] stores ln(1+c), while shape[1]
  // stores the NFW mass normalization f_NFW(c)=ln(1+c)-c/(1+c).
  const double rho_delta = Delta * cosmology.rho_crit * cosmology.Omega_m;
  double* radius = (double*) malloc1d(nmass+1);
  for (int node=0; node<=nmass; node++) {
    const double m = node < nmass ? mass[0][node] : mass_min;
    radius[node] = pow(3./(4.0*M_PI)*(m/rho_delta), 1./3.);
  }
  double*** shape = (double***) malloc3d(2, na, nmass+1);
  #pragma omp parallel for collapse(2) schedule(static)
  for (int row=0; row<na; row++) {
    for (int node=0; node<=nmass; node++) {
      const double c = concentration[row][node];
      const double ln1c = log1p(c);
      shape[0][row][node] = ln1c;
      shape[1][row][node] = ln1c - c/(1.0+c);
    }
  }
  double*** profile = (double***) malloc3d(na, nk, nmass+1);

  // At a fixed (a,k), every halo mass has an independent NFW profile.
  // Whole mass rows let the worker reuse a and k. If fewer rows exist
  // than workers, divide each row into contiguous mass chunks so a small
  // request can still occupy the thread team. Larger requests keep one
  // chunk per row and avoid a parallel-loop index calculation per mass.
  int threads = 1; // available workers; serial builds use one
  #ifdef _OPENMP
  threads = omp_get_max_threads();
  #endif

  const int nprofile = (int) profile_count; // independent rows
  const int nchunk = 1+(threads-1)/nprofile; // chunks per profile row

  // For example, two profile rows and eight workers give four chunks
  // per row: all eight workers can evaluate different masses. With at
  // least as many rows as workers, nchunk is one and each task instead
  // evaluates one complete mass row. No mass sum is split here; the later
  // moment integrals keep their order.
  // Zero modes skip the NFW lookup. Assign disjoint mass chunks on demand.
#if defined(SIMDE_X86_AVX2_NATIVE)
  #pragma omp parallel for collapse(3) schedule(guided)
#else
  #pragma omp parallel for collapse(3) schedule(static)
#endif
  for (int row=0; row<na; row++) {
    // Each k uses this scale factor's shared mass/concentration samples.
    for (int index=0; index<nk; index++) {
      // Chunks cover disjoint parts of the same profile row. A chunk stops
      // before end; its neighbor starts there, so each mass is written once.
      for (int chunk=0; chunk<nchunk; chunk++) {
        const int begin = (int) (((int64_t) nmass+1)*chunk/nchunk); // first owned mass slot
        const int end = (int) (((int64_t) nmass+1)*(chunk+1)/nchunk); // first unowned mass slot

        // At k=0 every normalized profile equals one. At positive k,
        // x=k R_200m/c is the dimensionless inverse scale radius. Each
        // of four lanes reads the same NFW table but owns one mass. A
        // positive k can still round x to zero for a tail mass near
        // 10^-40 M_sun/h; then call the scalar reader, as for a short
        // final group, rather than taking log(0) in the SIMD reader.
        const double kval = k[row][index];
        int node = begin;
        if (kval > 0.0) {
          // scalar: for each mass j in [begin,end), form x=k R_200m/c,
          // read u_m(c,x), divide by f_NFW(c), and store profile[j].
          // Lane l owns mass node+l. Full groups have four masses;
          // the following scalar tail handles end-node < 4.
          for (; end-node>=4; node+=4) {
            double x[4], lnx[4];
            int valid = 1;
            for (int lane=0; lane<4; lane++) {
              const int j = node+lane;
              x[lane] = kval * radius[j] / concentration[row][j];
              if (!(isfinite(x[lane]) && x[lane] > 0.0)) valid = 0;
            }
            if (valid) {
              for (int lane=0; lane<4; lane++) {
                lnx[lane] = log(x[lane]);
              }
              // Load four concentrations, one for each mass lane.
              const v4d vc = simde_mm256_loadu_pd(concentration[row]+node);
              // Load the four dimensionless k r_s arguments.
              const v4d vx = simde_mm256_loadu_pd(x);
              // Load ln(k r_s) at those same masses.
              const v4d vlnx = simde_mm256_loadu_pd(lnx);
              // Load ln(1+c), shared with the table's logarithmic axis.
              const v4d vln1c = simde_mm256_loadu_pd(shape[0][row]+node);
              // nfw_um4 returns the unnormalized NFW transform per mass.
              const v4d um = nfw_um4(&nfw_, vc, vx, vlnx, vln1c);
              // Load f_NFW(c), the mass normalization of each lane.
              const v4d norm = simde_mm256_loadu_pd(shape[1][row]+node);
              // Divide each unnormalized transform by its own mass.
              const v4d normalized = simde_mm256_div_pd(um, norm);
              // Write the four normalized profiles in mass order.
              simde_mm256_storeu_pd(profile[row][index]+node, normalized);
            }
            else {
              for (int lane=0; lane<4; lane++) {
                const int mass_index = node+lane;
                const double m = mass_index < nmass ? mass[0][mass_index] : mass_min;
                profile[row][index][mass_index] = u_nfw_c(
                    concentration[row][mass_index], kval, m, a[row]);
              }
            }
          }
        }
        for (; node<end; node++) {
          const double m = node < nmass ? mass[0][node] : mass_min;
          profile[row][index][node] = kval > 0.0
              ? u_nfw_c(concentration[row][node], kval, m, a[row]) : 1.0;
        }
      }
    }
  }

  // --- 4a. I11: ONE PROFILE AND ONE BIAS, PLUS UNRESOLVED MASS ---

  // I11 describes how the halo population contributes to a large-scale
  // density fluctuation. A halo supplies its profile u(k|M), weighted by
  // its mass fraction and bias; integrating over mass gives I11(k).
  // The default low-mass panels give a sequence of partial integrals.
  // Extrapolate that sequence and add only its residual zero-k completion.
  //
#if defined(SIMDE_X86_AVX2_NATIVE)
  // A short last group repeats its last valid profile for scratch
  // reads. Only the physical lanes write output or run extrapolation.
  const moment_vector_cov zero = {0};
  #pragma omp parallel for collapse(2) schedule(static)
  for (int row=0; row<na; row++) {
    for (int index=0; index<nk; index+=moment_lanes_cov) {
      const int count = nk-index < moment_lanes_cov ? nk-index : moment_lanes_cov;
      const double* u[moment_lanes_cov];
      for (int lane=0; lane<moment_lanes_cov; lane++) {
        u[lane] = profile[row][index+(lane < count ? lane : count-1)];
      }

      // scalar: I11(k) += u(k|M) * dn * b(M) * M/rho_cb.
      // Integrate the resolved mass range first, in increasing mass.
      const double* weight = weights[0][row];
      moment_vector_cov sum = zero;
      for (int node=tail_nodes; node<nmass; node++) {
        // Read this mass at each k and update that k's running integral.
        const moment_vector_cov profile_k = moment_profiles_cov(u, node);
        sum = moment_add_cov(profile_k, weight[node], sum);
      }

      double result[moment_lanes_cov];
      if (ntail > 0) {
        double partial[moment_lanes_cov][11];

        // Append panels downward from [1,10^4] to [10^-40,10^-36] in
        // M_sun/h. Visit nodes inside each panel in the order of stage 2.
        // scalar: partial[lane][n] is I11(k) down to mass 10^(-4n).
        for (int panel=ntail-1; panel>=0; panel--) {
          for (int node=panel*tail_nquad; node<(panel+1)*tail_nquad; node++) {
            // Continue the same sums without combining different k lanes.
            const moment_vector_cov profile_k = moment_profiles_cov(u, node);
            sum = moment_add_cov(profile_k, weight[node], sum);
          }
          // Save one partial integral per wavenumber for this lower bound.
          moment_store_cov(result, sum);
          for (int lane=0; lane<count; lane++) {
            partial[lane][ntail-1-panel] = result[lane];
          }
        }
        for (int lane=0; lane<count; lane++) {
          result[lane] = halo_wynn_cov(partial[lane]);
        }
      }
      else {
        // A finite mass interval uses the resolved integral directly.
        moment_store_cov(result, sum);
      }

      // The extra profile slot holds the completion halo at M_min.
      for (int lane=0; lane<count; lane++) {
        i11[row][index+lane] = result[lane]+completion[row]*u[lane][nmass];
      }
    }
  }

  // --- 4b. FIVE PAIR MOMENTS FROM THE SAME TWO PROFILES PER LANE ---

  // A lane owns one (K,Q) pair. For each halo mass, reuse its K and Q
  // profiles to form the two-, three- and four-leg contributions.
  // Each additional leg supplies a volume V = M/rho_cb. The mass weights
  // from stage 2 include those factors, the abundance dn and any bias b.
  // An I11-only request sets npair to zero and needs no worker team.
  #pragma omp parallel for collapse(2) schedule(static) if(npair > 0)
  for (int row=0; row<na; row++) {
    for (int index=0; index<npair; index+=moment_lanes_cov) {
      const int count = npair-index < moment_lanes_cov ? npair-index : moment_lanes_cov;
      const double* uk[moment_lanes_cov];
      const double* uq[moment_lanes_cov];
      for (int lane=0; lane<moment_lanes_cov; lane++) {
        const int pair = index+(lane < count ? lane : count-1);
        uk[lane] = profile[row][pairs[0][pair]];
        uq[lane] = profile[row][pairs[1][pair]];
      }

      moment_vector_cov sums[5] = {zero, zero, zero, zero, zero};
      // scalar: for each (K,Q) pair, in increasing mass order,
      //   p = u(K|M)*u(Q|M)
      //   I02 += p*dn*V^2                 I12 += p*dn*b*V^2
      //   I13(K,Q,Q) += p*u(Q|M)*dn*b*V^3
      //   I13(K,K,Q) += p*u(K|M)*dn*b*V^3
      //   I04(K,K,Q,Q) += p*p*dn*V^4
      for (int node=0; node<nmass; node++) {
        // Gather both profiles at this mass, in matching pair order.
        const moment_vector_cov k_leg = moment_profiles_cov(uk, node);
        const moment_vector_cov q_leg = moment_profiles_cov(uq, node);
        // Form the two common legs before appending any further factors.
        const moment_vector_cov p = moment_product_cov(k_leg, q_leg);

        // I02 and I12 share p. Only I12 includes the bias weight.
        sums[0] = moment_add_cov(p, weights[1][row][node], sums[0]);
        sums[1] = moment_add_cov(p, weights[2][row][node], sums[1]);
        // The two I13 terms share a weight and differ in the third leg.
        const moment_vector_cov kqq = moment_product_cov(p, q_leg);
        const moment_vector_cov kkq = moment_product_cov(p, k_leg);
        sums[2] = moment_add_cov(kqq, weights[3][row][node], sums[2]);
        sums[3] = moment_add_cov(kkq, weights[3][row][node], sums[3]);
        // I04 has two K legs and two Q legs, with no bias factor.
        const moment_vector_cov kkqq = moment_product_cov(p, p);
        sums[4] = moment_add_cov(kkqq, weights[4][row][node], sums[4]);
      }

      // Unpack each role and discard the duplicate lanes of a short group.
      for (int role=0; role<5; role++) {
        double result[moment_lanes_cov];
        moment_store_cov(result, sums[role]);
        for (int lane=0; lane<count; lane++) {
          moments[role][row][index+lane] = result[lane];
        }
      }
    }
  }
#else
  // For one scale factor, each worker computes two such integrals. SIMD
  // shares their mass weights, but each lane keeps a different k and its
  // complete mass sum. Adding lanes would mix different physical scales.
  #pragma omp parallel for collapse(2) schedule(static)
  for (int row=0; row<na; row++) {
    // Integrate two wavenumbers at this scale factor and write their I11
    // values. SIMD lanes 0/1 own index/next, including their completion terms.
    for (int index=0; index<nk; index+=2) {
      // Lane 0 owns index, lane 1 owns next. Repeat the last valid profile
      // for an odd nk, then discard that duplicate output below.
      const int next = index+1 < nk ? index+1 : index;
      const double* restrict u0 = profile[row][index];
      const double* restrict u1 = profile[row][next];
      const double* restrict weight = weights[0][row];

      // scalar: one I11 sum for wavenumber j = index (lane 0) or j = next
      // (lane 1), over the nodes above the tail, in increasing mass:
      //   double sum = 0.0;
      //   for (int node=tail_nodes; node<nmass; node++) {
      //     sum = fma(profile[row][j][node], weight[node], sum);
      //   }
      // weight[node] is the cb mass fraction in halos of this mass
      // interval, (dn/dlnM) dlnM M/rho_cb, times their bias. Multiplying
      // by u(k_j|M) gives those halos' share of I11(k_j), the factor that
      // a density leg in a separate halo brings to the two-halo terms.
      //
      // Tail panels are appended to these sums below, before extrapolation
      // and completion. The SIMD loop runs the two scalar loops side by
      // side, one per lane, never adding the lanes.

      // setzero_pd returns [0,0]: lane 0 starts the I11 sum at
      // k[row][index], lane 1 the sum at k[row][next].
      v2d vsum = simde_mm_setzero_pd();

      // For each mass, update both k-specific sums with u(k|M)*weight.
      // SIMD shares the scalar weight but keeps the two integrals separate.
      for (int node=tail_nodes; node<nmass; node++) {
        // set_pd (lane 1 first): lane 0 = u0[node] = u(k[row][index]|M),
        // lane 1 = u1[node] = u(k[row][next]|M), at this mass node.
        const v2d vu = simde_mm_set_pd(u1[node], u0[node]);

        // set1_pd: weight[node] = (dn/dlnM)*dlnM*b*M/rho_cb in both lanes;
        // the two wavenumbers see the same halos.
        const v2d vw = simde_mm_set1_pd(weight[node]);

        // fmadd: vsum[l] = fma(vu[l], vw[l], vsum[l]) in each lane l, one
        // rounding where SIMDe emits a fused instruction (file SIMD note).
        vsum = simde_mm_fmadd_pd(vu, vw, vsum);
      }

      double result[2];

      // storeu writes lane 0 to result[0] and lane 1 to result[1]: the
      // I11 integrals above the tail at k[row][index] and k[row][next]
      // (the complete finite integrals when there is no tail). This stack
      // array needs no 16-byte alignment, only its two valid doubles.
      simde_mm_storeu_pd(result, vsum);

      // Continue the same two sums through the tail, one four-decade panel
      // at a time, from [1,10^4] down to [10^-40,10^-36] M_sun/h. After
      // each panel, save the running sums: partial[lane][n] is the I11
      // integral down to the lower bound 10^(-4n), the sequence that
      // halo_wynn_cov extrapolates. Each wavenumber keeps its own sequence.
      //
      // scalar: lane = 0 (j = index) or 1 (j = next), continuing sum:
      //   for (int panel=ntail-1; panel>=0; panel--) {
      //     for (int node=panel*tail_nquad;
      //          node<(panel+1)*tail_nquad; node++) {
      //       sum = fma(profile[row][j][node], weight[node], sum);
      //     }
      //     partial[lane][ntail-1-panel] = sum;
      //   }
      //   result[lane] = halo_wynn_cov(partial[lane]);
      if (ntail > 0) {
        double partial[2][11]; // one eleven-term sequence per wavenumber

        // Panels run downward in mass, nodes upward inside each panel: the
        // order of the zero-k sums in the completion loop of stage 2.
        for (int panel=ntail-1; panel>=0; panel--) {
          for (int node=panel*tail_nquad;
               node<(panel+1)*tail_nquad; node++) {
            // set_pd (lane 1 first): u0[node] in lane 0 and u1[node] in
            // lane 1 at this tail mass, the lane order used above the tail.
            const v2d vu = simde_mm_set_pd(u1[node], u0[node]);

            // set1_pd: this tail node's I11 weight in both lanes.
            const v2d vw = simde_mm_set1_pd(weight[node]);

            // fmadd: vsum[l] = fma(vu[l], vw[l], vsum[l]) per lane, as above.
            vsum = simde_mm_fmadd_pd(vu, vw, vsum);
          }

          // storeu writes the two running sums, now integrated down to this
          // panel's lower edge 10^(-40+4*panel), to result[0] (index) and
          // result[1] (next). No alignment is needed on this stack array.
          simde_mm_storeu_pd(result, vsum);
          partial[0][ntail-1-panel] = result[0];
          partial[1][ntail-1-panel] = result[1];
        }

        // Extrapolate each wavenumber's own sequence to zero lower mass:
        // result[0] = E(k[row][index]) and result[1] = E(k[row][next]).
        result[0] = halo_wynn_cov(partial[0]);
        result[1] = halo_wynn_cov(partial[1]);
      }

      // Add the unresolved-mass contribution at each physical k only once:
      // I11 = E(k) + completion*u(k|M_min). Slot nmass of each profile row
      // is the M_min completion halo. Lane 1 is written only when next is
      // a genuine wavenumber, which discards an odd nk's duplicated lane.
      i11[row][index] = result[0]+completion[row]*u0[nmass];
      if (index+1 < nk) {
        i11[row][next] = result[1]+completion[row]*u1[nmass];
      }
    }
  }

  // --- 4b. FIVE PAIR MOMENTS FROM THE SAME FOUR PROFILE READS ---

  // Several factors of the density field can come from the same halo.
  // Each factor supplies a profile u and a volume M/rho_cb; a moment sums
  // their product over the halo abundance, with bias when required. For a
  // fixed (K,Q), the five moments reuse the same two profiles but combine
  // them in different powers. Compute them together to reuse those reads.
  //
  // Each worker handles two pairs at one scale factor. SIMD lane 0 owns
  // the first pair's mass integrals and lane 1 the second pair's; they
  // remain separate because they describe different covariance entries.
  // An I11-only request has no pairs: avoid starting an empty team.
  #pragma omp parallel for collapse(2) schedule(static) if(npair > 0)
  for (int row=0; row<na; row++) {
    // At this scale factor, compute and store five moments for each pair
    // group. SIMD handles two pairs together without adding their results.
    for (int index=0; index<npair; index+=2) {
      // Each lane owns one full (K,Q) pair, not one of the two magnitudes.
      // An odd final pair is repeated for safe reads and written only once.
      const int next = index+1 < npair ? index+1 : index;
      const double* restrict uk0 = profile[row][pairs[0][index]];
      const double* restrict uq0 = profile[row][pairs[1][index]];
      const double* restrict uk1 = profile[row][pairs[0][next]];
      const double* restrict uq1 = profile[row][pairs[1][next]];

      // scalar: the five sums of one pair, j = index (lane 0) or j = next
      // (lane 1), over every mass node in increasing mass:
      //   double sum[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
      //   for (int node=0; node<nmass; node++) {
      //     uk = profile[row][pairs[0][j]][node];
      //     uq = profile[row][pairs[1][j]][node];
      //     product = uk*uq;
      //     sum[0] = fma(product, weights[1][row][node], sum[0]);
      //     sum[1] = fma(product, weights[2][row][node], sum[1]);
      //     sum[2] = fma(product*uq, weights[3][row][node], sum[2]);
      //     sum[3] = fma(product*uk, weights[3][row][node], sum[3]);
      //     sum[4] = fma(product*product, weights[4][row][node], sum[4]);
      //   }
      //   moments[role][row][j] = sum[role] for role = 0..4.
      // Each extra profile represents another density factor in one halo.
      // SIMD carries two copies of these five sums, one per pair lane.
      v2d vsums[5];

      for (int role=0; role<5; role++) {
        // setzero_pd gives [0,0]: lane 0 starts this moment for pair
        // index, lane 1 the same moment for pair next.
        vsums[role] = simde_mm_setzero_pd();
      }

      // At each mass, form the needed two-, three- and four-leg profile
      // products and add their weighted contributions to all five moments.
      // Lanes remain separate pairs; dn denotes the weighted abundance
      // (dn/dlnM)*dlnM and V denotes M/rho_cb in the comments below.
      // scalar: for each pair j, update its five mass sums at node in
      // increasing mass order; lane 0 owns index and lane 1 owns next.
      for (int node=0; node<nmass; node++) {
        // --- PROFILES AT THIS MASS, WITH PAIRS KEPT IN SEPARATE LANES ---

        // set_pd (lane 1 first): lane 0 = uk0[node] = u(K|M) of pair
        // index, lane 1 = uk1[node] = u(K|M) of pair next.
        const v2d vk = simde_mm_set_pd(uk1[node], uk0[node]);

        // set_pd: the matching Q profiles, uq0[node] (pair index) in lane
        // 0 and uq1[node] (pair next) in lane 1.
        const v2d vq = simde_mm_set_pd(uq1[node], uq0[node]);

        // mul_pd multiplies matching lanes: product = u(K)*u(Q) for each
        // pair, two legs of one halo (an ordinary rounded product).
        const v2d vproduct = simde_mm_mul_pd(vk, vq);

        // Append another Q leg: product*u(Q) = u(K)*u(Q)^2 in each lane.
        const v2d vkqq = simde_mm_mul_pd(vproduct, vq);

        // Append another K leg: product*u(K) = u(K)^2*u(Q) in each lane.
        const v2d vkkq = simde_mm_mul_pd(vproduct, vk);

        // Square the two-profile product: product*product = u(K)^2*u(Q)^2
        // per pair, the four legs of the one-halo term.
        const v2d vkkqq = simde_mm_mul_pd(vproduct, vproduct);

        // --- MASS WEIGHTS SHARED BY THE TWO PAIRS ---

        // set1_pd copies weights[1][row][node], the unbiased two-leg
        // weight dn*V^2 of this mass, into both lanes.
        const v2d vw02 = simde_mm_set1_pd(weights[1][row][node]);

        // set1_pd copies weights[2][row][node], the biased two-leg weight
        // dn*b*V^2, into both lanes.
        const v2d vw12 = simde_mm_set1_pd(weights[2][row][node]);

        // set1_pd copies weights[3][row][node], the biased three-leg
        // weight dn*b*V^3 shared by both I13 roles, into both lanes.
        const v2d vw13 = simde_mm_set1_pd(weights[3][row][node]);

        // set1_pd copies weights[4][row][node], the unbiased four-leg
        // weight dn*V^4, into both lanes.
        const v2d vw04 = simde_mm_set1_pd(weights[4][row][node]);

        // --- ADD THIS MASS NODE TO EACH OF THE FIVE MOMENTS ---

        // Each fmadd below computes, in each pair lane l,
        // vsums[role][l] = fma(legs[l], weight, vsums[role][l]), with one
        // rounding where SIMDe emits a fused instruction (file SIMD note).
        // Mass nodes are added in increasing order.

        // I02(K,Q): vsums[0] = fma(vproduct, vw02, vsums[0]), that is
        // sum += u(K)*u(Q)*dn*V^2, two legs in one unbiased halo.
        vsums[0] = simde_mm_fmadd_pd(vproduct, vw02, vsums[0]);

        // I12(K,Q): vsums[1] = fma(vproduct, vw12, vsums[1]), that is
        // sum += u(K)*u(Q)*dn*b*V^2, two legs in one biased halo.
        vsums[1] = simde_mm_fmadd_pd(vproduct, vw12, vsums[1]);

        // I13(K,Q,Q): vsums[2] = fma(vkqq, vw13, vsums[2]), that is
        // sum += u(K)*u(Q)^2*dn*b*V^3, one K leg and two Q legs.
        vsums[2] = simde_mm_fmadd_pd(vkqq, vw13, vsums[2]);

        // I13(K,K,Q): vsums[3] = fma(vkkq, vw13, vsums[3]), that is
        // sum += u(K)^2*u(Q)*dn*b*V^3, two K legs and one Q leg.
        vsums[3] = simde_mm_fmadd_pd(vkkq, vw13, vsums[3]);

        // I04(K,K,Q,Q): vsums[4] = fma(vkkqq, vw04, vsums[4]), that is
        // sum += u(K)^2*u(Q)^2*dn*V^4, all four legs in one halo.
        vsums[4] = simde_mm_fmadd_pd(vkkqq, vw04, vsums[4]);
      }

      // Store each moment's two pair results, discarding a duplicated
      // second lane when the total number of pairs is odd.
      // scalar: moments[role][row][j] receives that pair's mass sum.
      for (int role=0; role<5; role++) {
        double result[2];

        // storeu writes lane 0 to result[0], this moment for pair index,
        // and lane 1 to result[1], the same moment for pair next. The
        // stack array needs two valid doubles but no 16-byte alignment.
        simde_mm_storeu_pd(result, vsums[role]);

        moments[role][row][index] = result[0];
        if (index+1 < npair) {
          moments[role][row][next] = result[1];
        }
      }
    }
  }
#endif

  // The caller keeps only i11 and moments; all construction tables end here.
  free(shape);
  free(radius);
  free(profile);
  free(completion);
  free(concentration);
  free(weights);
  free(pairs);
  free(mass);
}


// SIMD in tree_averages_cov below (conventions in the SIMD note at the
// top of this file): the lanes hold independent (K,Q) pairs, each
// with its own complete angle sum; no instruction combines numbers from
// different pairs.

// ---------------------------------------------------------------------------
// Analytic planar average of the EdS kernel F3(k,-k,q).
//
// F3 is the cubic density response to three linear modes in standard
// perturbation theory. EdS (Einstein-de Sitter: a flat, matter-only
// universe) means the kernels are derived for that background; they are
// the standard approximation in other cosmologies too.
//
// Start from the n=3 recursion of Bernardeau et al. (2002),
// astro-ph/0112551, Eqs. 43-45, and symmetrize over all six argument
// orders. The result is a sum of three cyclic terms; each singles out one
// leg and pairs the other two.
//
// In F3(k,-k,q) the term that pairs (k,-k) contributes zero: if the
// pair's sum e tends to zero, its quadratic density and velocity kernels
// F2 and G2 vanish like e^2 while the mode-coupling factors diverge at
// most like 1/e, so the term vanishes like e. The other two cyclic terms
// remain.
//
// Put k = K(1,0), q = Q(cos theta, sin theta) and r = Q/K. The remaining
// terms are rational functions of cos theta. After partial fractions,
// only planar averages over dtheta/pi are needed:
//
//   <cos theta> = <cos^3 theta> = 0,   <cos^2 theta> = 1/2,
//   <1/(1+r^2-2 r cos theta)> = 1/|1-r^2|.
//
// The absolute value is why the result has one branch for r <= 1 and
// another for r >= 1:
//
//   <F3(k,-k,q)> = -r^2 (9-r^2)/126            for r <= 1,
//                = -(21 r^2 - 12 + 7/r^2)/252  for r >= 1.
//
// paired is |k|, other is |q|. Exchanging them changes which mode occurs
// twice in F3; this function is therefore not symmetric in its arguments.
// Both branches meet at -4/63 when the magnitudes coincide. They approach
// -r^2/14 for small r and -r^2/12 for large r, where r=other/paired.
// The caller validates positive finite wavenumbers. No power is included.
// ---------------------------------------------------------------------------
double paired_f3_cov(
    const double paired, // magnitude of k and -k
    const double other   // magnitude of the third mode
  )
{
  // r = other/paired and r^2, the only combination the average depends on.
  const double ratio = other/paired;
  const double ratio2 = ratio*ratio;

  // Branch r <= 1. Both branches give -4/63 at r = 1, so which one owns
  // exactly r = 1 does not change the result.
  if (ratio <= 1.0) {
    return -ratio2*(9.0-ratio2)/126.0;
  }
  // Branch r > 1, where |1-r^2| = r^2-1.
  return -(21.0*ratio2-12.0+7.0/ratio2)/252.0;
}


// ---------------------------------------------------------------------------
// Integrate the three perturbative averages used by the halo trispectrum,
// the connected four-point function of the density in Fourier space.
//
// Let K=|k|, Q=|q|, mu=cos(theta), s=|k+q| and P_X=P_lin(X,a), at one
// common scale factor. The 3D EdS kernels are averaged in the transverse
// plane, using <F> = integral_0^pi dtheta F / pi.
//
// Under the Limber approximation every 3D wavevector lies in the plane
// perpendicular to the line of sight (k = ell/f_K, with ell the 2D
// multipole vector), and the covariance of two narrow ell bins averages
// over the angle between them in that plane. The integrand depends on
// cos(theta) only, so the half circle 0..pi gives the full-circle average.
//
// This is not the 3D solid-angle measure dmu/2: in particular
// <F2(k,q)> = 6/7, not 17/21.
//
// Combining the two F2 terms with the shared internal momentum gives
//
//   G = F2(k+q,-q) P_Q + F2(k+q,-k) P_K.
//
// Each term separately contains ratios such as (s.q)/s^2 that grow without
// bound as s -> 0 near k=-q; their sum stays finite because
// s.k + s.q = s^2. Combine them algebraically before evaluation:
//
//   G = -(P_K+P_Q)/28 - mu (K P_Q/Q + Q P_K/K)/2
//       + { (2/7)[(Q+K mu)^2 P_Q + (K+Q mu)^2 P_K]
//           - (Q^2-K^2)(P_Q-P_K)/4 } / s^2.
//
// Near theta = pi, 1+cos(theta) computed from cos(theta) loses its
// relative accuracy, so the caller supplies c = 1+mu = 2 sin^2((pi-theta)/2)
// directly. Then
//
//   s^2    = (K-Q)^2 + 2 K Q c,
//   Q+K mu = (Q-K) + K c,
//   K+Q mu = Q c - (Q-K).
//
// None subtracts two nearly equal squared magnitudes; Q-K itself is exact
// in floating point when K and Q are within a factor of two (Sterbenz
// lemma). On the exact diagonal (K=Q, P_K=P_Q) G approaches 13 P_K/14 as c
// tends to zero. Quadrature nodes exclude c=0, so no zero denominator is
// evaluated.
//
// The Wick contractions (pairings of the Gaussian linear modes) reduce to
//
//   AvgP = <P_s>,
//   AvgB = (12/7) P_K P_Q + 2 <P_s G>,
//   AvgT = 12 <F3(k,-k,q)> P_K^2 P_Q
//          +12 <F3(q,-q,k)> P_Q^2 P_K + 8 <P_s G^2>.
//
// In AvgB, 12/7 = 2 <F2(k,q)>. In AvgT, the four choices of the cubic leg
// times its 3! contractions give 24 terms: the cubic leg q or -q gives
// F3(k,-k,q) P_K^2 P_Q (equal by parity) and the leg k or -k gives
// F3(q,-q,k) P_Q^2 P_K, hence 12 each.
//
// The 8 combines the two nonzero exchange channels, with internal momenta
// k+q and k-q, each contributing 4 P G^2; the planar average makes them
// equal, because k-q is k+q at the angle pi-theta.
//
// The exactly zero internal-momentum channel k+(-k)=0 becomes the
// super-sample (beat-coupling) term once the survey window is kept, so it
// is reserved for SSC, not evaluated and then repaired. See Takada & Hu
// (2013), arXiv:1302.6994, Section III; the independent reference
// enumerates all Wick diagrams and uses the Bernardeau recursion rather
// than these reduced formulas.
//
// Inputs and units:
//   pair - first pair index of this four-lane SIMD group
//   k[2][npair] - positive K,Q, both in the same inverse-length unit
//   pk[2][npair] - finite, nonnegative P_K,P_Q, in length^3
//   corner[nangle] - stable 1+cos(theta), positive and at most 2
//   weight[nangle] - positive dtheta/pi weights, summing to one
//   ps[npair][nangle] - finite nonnegative P_s from the same P_lin
//   average[3][npair] - AvgP,AvgB,AvgT, in length^3,^6,^9
// npair and nangle describe the physical sizes; rows may be padded.
// Power samples, angle nodes and halo moments are prepared by the caller.
// A graded angular rule is needed when P_s is sharply peaked near pi;
// this integrator does not silently choose or increase its resolution.
//
// The callers validate the rule with validate_tree_rule_cov before this
// single-group kernel runs. It allocates no memory and reads no tables.
// Each SIMD lane sums one pair in increasing angular-node order. Callers
// assign groups to workers; input and output rows must not overlap.
// ---------------------------------------------------------------------------
// Four neighboring (K,Q) pairs are independent SIMD lanes. The final
// group repeats its last valid pair for safe reads; only real lanes write.
// scalar: lane j receives row[ij], where ij is that lane's pair index.
static inline v4d tree_pack4(
    const double* row, // [npair] one scalar per pair
    const int i0,      // first pair in this group
    const int i1,      // second pair or final valid pair
    const int i2,      // third pair or final valid pair
    const int i3       // fourth pair or final valid pair
  )
{
  // Put the four pair values in lanes 0 through 3, in pair order.
  return simde_mm256_set_pd(row[i3], row[i2], row[i1], row[i0]);
}

// scalar: lane j receives rows[ij][node] at one angular quadrature node.
static inline v4d tree_pack_node4(
    const double* const* rows, // [npair][nangle] angular power/coefficients
    const int node,            // common angular quadrature node
    const int i0,              // first pair in this group
    const int i1,              // second pair or final valid pair
    const int i2,              // third pair or final valid pair
    const int i3               // fourth pair or final valid pair
  )
{
  // Read one angular node from four pair rows into matching lanes.
  return simde_mm256_set_pd(rows[i3][node], rows[i2][node],
                             rows[i1][node], rows[i0][node]);
}

// scalar: for each pair p, accumulate P_s, P_s G and P_s G^2 over the
// same angular nodes, then apply the Wick coefficients to that pair.
// Lanes 0..3 represent pairs pair..pair+3; missing tail pairs repeat
// the last valid input but never write an output.
void tree_averages_pair_cov(
    const int npair,         // total number of external pairs
    const int nangle,        // angular quadrature nodes shared by all pairs
    const double* const* k,  // [2][npair], positive K and Q
    const double* const* pk, // [2][npair], P_K and P_Q
    const double* corner,    // [nangle], stable 1+cos(theta)
    const double* weight,    // [nangle], normalized dtheta/pi
    const double* const* ps, // [npair][nangle], P(|K+Q|)
    double* const* average,  // [3][npair], AvgP, AvgB, AvgT
    const int pair           // index of the first pair in this group
  )
{
  // A lane owns one complete (K,Q) pair. Duplicate a valid pair into
  // short tail lanes so every SIMD read is in bounds; only real lanes write.
  // Scalar equivalent for each pair: sum P_s*w, P_s*G*w, and P_s*G^2*w
  // in angular-node order, then apply the analytic Wick factors below.
  // G combines the two F2 kernels; its regular and fractional pieces
  // avoid subtracting large nearly equal terms near K=Q, theta=pi.
  const int i0 = pair;
  const int i1 = pair+1 < npair ? pair+1 : npair-1;
  const int i2 = npair-pair > 2 ? pair+2 : npair-1;
  const int i3 = npair-pair > 3 ? pair+3 : npair-1;
  // Pack K for the four pair lanes, repeating the last pair in the tail.
  const v4d vk = tree_pack4(k[0], i0, i1, i2, i3);
  // Pack each pair's second wavenumber Q in the same lane order.
  const v4d vq = tree_pack4(k[1], i0, i1, i2, i3);
  // Pack the four external powers evaluated at K.
  const v4d vpk = tree_pack4(pk[0], i0, i1, i2, i3);
  // Pack their companion powers evaluated at Q.
  const v4d vpq = tree_pack4(pk[1], i0, i1, i2, i3);

  // For c = 1+cos(theta), |K+Q|^2 = (Q-K)^2 + 2*K*Q*c.
  // Use the difference before squaring, since K and Q nearly cancel
  // for opposite momenta. Keep all pair-dependent terms outside the
  // angular loop. No terms are summed across different pairs.
  // Subtract K from Q in each lane before forming the stable square.
  const v4d vdiff = simde_mm256_sub_pd(vq, vk);
  // Square each pair's difference (Q-K).
  const v4d vdiff2 = simde_mm256_mul_pd(vdiff, vdiff);
  // Multiply K and Q in each pair lane.
  const v4d vkq = simde_mm256_mul_pd(vk, vq);
  // Broadcast the coefficient two to all four pairs.
  const v4d vtwo = simde_mm256_set1_pd(2.0);
  // Form the 2KQ term of |K+Q| squared.
  const v4d vtwokq = simde_mm256_mul_pd(vtwo, vkq);
  // Add the two external powers for the regular F2 term.
  const v4d vpower_sum = simde_mm256_add_pd(vpk, vpq);
  // Broadcast its -1/28 coefficient.
  const v4d vminus_one_28 = simde_mm256_set1_pd(-1.0/28.0);
  // Scale that regular term independently for every pair.
  const v4d vbase = simde_mm256_mul_pd(vminus_one_28, vpower_sum);

  // The slope multiplies mu. Form Q^2-K^2 as (Q-K)(Q+K) below.
  // Form K*P_Q for each pair.
  const v4d vk_pq = simde_mm256_mul_pd(vk, vpq);
  // Divide by that pair's Q.
  const v4d vk_pq_over_q = simde_mm256_div_pd(vk_pq, vq);
  // Form Q*P_K for each pair.
  const v4d vq_pk = simde_mm256_mul_pd(vq, vpk);
  // Divide by that pair's K.
  const v4d vq_pk_over_k = simde_mm256_div_pd(vq_pk, vk);
  // Add the two ratios within each pair lane.
  const v4d vratio_sum = simde_mm256_add_pd(vk_pq_over_q, vq_pk_over_k);
  // Broadcast the one-half factor of the power-weighted slope.
  const v4d vhalf = simde_mm256_set1_pd(0.5);
  // Scale each pair's ratio sum without mixing pairs.
  const v4d vslope = simde_mm256_mul_pd(vhalf, vratio_sum);
  // Subtract P_K from P_Q in each pair.
  const v4d vpower_diff = simde_mm256_sub_pd(vpq, vpk);
  // Add K and Q before multiplying by Q-K.
  const v4d vsum_kq = simde_mm256_add_pd(vq, vk);
  // Form Q^2-K^2 without subtracting two large squares.
  const v4d vsquare_diff = simde_mm256_mul_pd(vdiff, vsum_kq);
  // Multiply that square difference by P_Q-P_K.
  const v4d vcorrection_product = simde_mm256_mul_pd(vsquare_diff, vpower_diff);
  // Broadcast the quarter factor of the difference-of-squares term.
  const v4d vquarter = simde_mm256_set1_pd(0.25);
  // Scale that correction separately for each pair.
  const v4d vcorrection = simde_mm256_mul_pd(vquarter, vcorrection_product);
  // Copy the two-sevenths F2 coefficient to all pair lanes.
  const v4d vtwo_sevenths = simde_mm256_set1_pd(2.0/7.0);

  // scalar: for each pair, visit angles in node order and add
  // w*P_s, w*P_s*G and w*P_s*G^2 to its three independent sums.
  // Lanes remain separate; there is no angular tail because nangle is
  // scalar, while the outer pair group has the short tail described above.
  // Start the P_s angular sum of each pair at zero.
  v4d vsum_p = simde_mm256_setzero_pd();
  // Start its P_s*G sum at zero.
  v4d vsum_b = simde_mm256_setzero_pd();
  // Start its P_s*G^2 sum at zero.
  v4d vsum_t = simde_mm256_setzero_pd();
  for (int node=0; node<nangle; node++) {
    // Broadcast 1+cos(theta) for this common angular node.
    const v4d vc = simde_mm256_set1_pd(corner[node]);
    // Broadcast cos(theta), the F2 angular factor.
    const v4d vmu = simde_mm256_set1_pd(corner[node]-1.0);
    // Form |K+Q|^2 for each pair, keeping the difference form.
    const v4d vs2 = cosmo_fmadd4(vtwokq, vc, vdiff2);
    // Form the Q projection used by the first F2 kernel.
    const v4d vproj_q = cosmo_fmadd4(vk, vc, vdiff);
    // Multiply Q by the angular corner in each pair lane.
    const v4d vqc = simde_mm256_mul_pd(vq, vc);
    // Subtract Q-K to obtain the K projection.
    const v4d vproj_k = simde_mm256_sub_pd(vqc, vdiff);
    // Square the Q projection in each pair.
    const v4d vproj_q2 = simde_mm256_mul_pd(vproj_q, vproj_q);
    // Weight that square by P_Q.
    const v4d vterm_q = simde_mm256_mul_pd(vpq, vproj_q2);
    // Square the K projection in each pair.
    const v4d vproj_k2 = simde_mm256_mul_pd(vproj_k, vproj_k);
    // Weight that square by P_K.
    const v4d vterm_k = simde_mm256_mul_pd(vpk, vproj_k2);
    // Add the two projected power terms within each pair.
    const v4d vprojection_sum = simde_mm256_add_pd(vterm_q, vterm_k);
    // Apply the 2/7 kernel factor and subtract the stable correction.
    const v4d vnumerator = cosmo_fmsub4(
        vtwo_sevenths, vprojection_sum, vcorrection);
    // Combine both F2 terms before dividing by |K+Q|^2.
    const v4d vregular = cosmo_fnmadd4(vmu, vslope, vbase);
    // Divide by the internal momentum squared for each pair.
    const v4d vfraction = simde_mm256_div_pd(vnumerator, vs2);
    // Assemble the regular and fractional F2 pieces into G.
    const v4d vg = simde_mm256_add_pd(vregular, vfraction);
    // Read P(|K+Q|) for all four pairs at this angular node.
    const v4d vps = tree_pack_node4(ps, node, i0, i1, i2, i3);
    // Copy this node's angular weight to all pair lanes.
    const v4d vw = simde_mm256_set1_pd(weight[node]);
    // Weight P_s for each pair independently.
    const v4d vweighted_p = simde_mm256_mul_pd(vw, vps);
    // Square the combined kernel G in each pair.
    const v4d vg2 = simde_mm256_mul_pd(vg, vg);
    // Append weighted P_s to each pair's first sum.
    vsum_p = simde_mm256_add_pd(vsum_p, vweighted_p);
    // Append weighted P_s*G to each pair's bispectrum sum.
    vsum_b = cosmo_fmadd4(vweighted_p, vg, vsum_b);
    // Append weighted P_s*G^2 to each pair's trispectrum sum.
    vsum_t = cosmo_fmadd4(vweighted_p, vg2, vsum_t);
  }

  // Apply the Wick factors only to the physically present lanes.
  double sums[3][4];
  // Write the four P_s angular sums to scalar lane slots.
  simde_mm256_storeu_pd(sums[0], vsum_p);
  // Write the four P_s*G sums to the matching slots.
  simde_mm256_storeu_pd(sums[1], vsum_b);
  // Write the four P_s*G^2 sums to the matching slots.
  simde_mm256_storeu_pd(sums[2], vsum_t);
  for (int lane=0; lane<4; lane++) {
    if (lane < npair-pair) {
      const int index = pair+lane;
      const double p = pk[0][index];
      const double q = pk[1][index];
      const double first = paired_f3_cov(k[0][index], k[1][index]);
      const double second = paired_f3_cov(k[1][index], k[0][index]);
      average[0][index] = sums[0][lane];
      average[1][index] = (12.0/7.0)*p*q+2.0*sums[1][lane];
      average[2][index] = 12.0*first*p*p*q+12.0*second*q*q*p
                          +8.0*sums[2][lane];
    }
  }
}

// scalar: for each valid pair, sum w*P_s, w*P_s*G and w*P_s*G^2
// over the angular nodes, then add the analytic F3 terms. Lane j owns
// pair j of this at-most-four-pair group; missing lanes repeat valid
// inputs but the final write stops at count.
// For the uniform logarithmic grid, the two F2 coefficients depend
// only on Q/K and the angle. Store A and A+B so the cancellation of the
// common terms near opposite, equal momenta occurs before multiplication
// by power, as in the general pair kernel.
void tree_averages_ratio_pair_cov(
    const int count,             // valid lanes in the current group
    const int nangle,            // shared angular nodes
    const double* const* pk,     // [2][count], P_K and P_Q
    const double* weight,        // normalized dtheta/pi
    const double* const* ps,     // [count][nangle], internal power
    const double* ratio,         // [count], canonical Q/K
    const double* const* coeff_a,   // [count][nangle], A
    const double* const* coeff_sum, // [count][nangle], A+B
    double* const* average       // [3][count], AvgP/B/T
  )
{
  if (count < 1 || count > 4) {
    log_fatal("tree_averages_ratio_pair_cov needs 1 to 4 pairs, got %d", count);
    exit(1);
  }

  // Unused lanes read the final valid pair. The write below stops at count.
  const int i0 = 0;
  const int i1 = count > 1 ? 1 : 0;
  const int i2 = count > 2 ? 2 : i1;
  const int i3 = count-1;
  // Pack P_K into four lanes, repeating the last valid pair if needed.
  const v4d vpk = tree_pack4(pk[0], i0, i1, i2, i3);
  // Pack P_Q with the same pair-to-lane mapping.
  const v4d vpq = tree_pack4(pk[1], i0, i1, i2, i3);
  // Subtract P_K from P_Q in each pair lane.
  const v4d difference = simde_mm256_sub_pd(vpq, vpk);
  // Initialize each pair's three angular integrals independently.
  v4d integral_p = simde_mm256_setzero_pd();
  // Start the P_s*G sum at zero.
  v4d integral_b = simde_mm256_setzero_pd();
  // Start the P_s*G^2 sum at zero.
  v4d integral_t = simde_mm256_setzero_pd();
  // scalar: at each angle, add w*P_s, w*P_s*G and w*P_s*G^2
  // to the same pair's accumulators; the angle loop has no SIMD tail.
  for (int node=0; node<nangle; node++) {
    // Load the first F2 coefficient A at this angle for each pair's ratio.
    const v4d va = tree_pack_node4(coeff_a, node, i0, i1, i2, i3);
    // Load the combined F2 coefficient A+B for the same pairs.
    const v4d vsum = tree_pack_node4(coeff_sum, node, i0, i1, i2, i3);
    // G = A*P_Q+B*P_K = A*(P_Q-P_K)+(A+B)*P_K.
    // Multiply the tabulated A+B coefficient by P_K in every lane.
    const v4d vsum_pk = simde_mm256_mul_pd(vsum, vpk);
    // Add A*(P_Q-P_K), the stable two-kernel combination G.
    const v4d vg = cosmo_fmadd4(va, difference, vsum_pk);
    // Read the internal power P(|K+Q|) at this angle for each pair.
    const v4d power = tree_pack_node4(ps, node, i0, i1, i2, i3);
    // Copy this angular quadrature weight to all four pair lanes.
    const v4d vw = simde_mm256_set1_pd(weight[node]);
    // Form P_s times the weight for each pair.
    const v4d weighted = simde_mm256_mul_pd(vw, power);
    // Square G for the pair's trispectrum integrand.
    const v4d vg2 = simde_mm256_mul_pd(vg, vg);
    // Add weighted P_s to each pair's first integral.
    integral_p = simde_mm256_add_pd(integral_p, weighted);
    // Add weighted P_s*G to the bispectrum integral.
    integral_b = cosmo_fmadd4(weighted, vg, integral_b);
    // Add weighted P_s*G^2 to the trispectrum integral.
    integral_t = cosmo_fmadd4(weighted, vg2, integral_t);
  }

  // Apply the Wick factors only to the physically present lanes.
  double sums[3][4];
  // Move the four pairwise P_s integrals to scalar lane slots.
  simde_mm256_storeu_pd(sums[0], integral_p);
  // Store the matching P_s*G integrals.
  simde_mm256_storeu_pd(sums[1], integral_b);
  // Store the matching P_s*G^2 integrals.
  simde_mm256_storeu_pd(sums[2], integral_t);
  for (int lane=0; lane<count; lane++) {
    const double p = pk[0][lane];
    const double q = pk[1][lane];
    // Use exactly the ratio tabulated with F2. For Q/K >> 1, the negative
    // r^2 part of 12*F3 cancels the positive r^2 part of 8*<P_s G^2>;
    // recomputing Q/K at different rounding would spoil that cancellation.
    const double first = paired_f3_cov(1.0, ratio[lane]);
    const double second = paired_f3_cov(ratio[lane], 1.0);
    average[0][lane] = sums[0][lane];
    average[1][lane] = (12.0/7.0)*p*q+2.0*sums[1][lane];
    average[2][lane] = 12.0*first*p*p*q+12.0*second*q*q*p
                        +8.0*sums[2][lane];
  }
}

// Shared angular-rule validation for both explicit pair and compact
// multi-shell inputs.
void validate_tree_angle_rule_cov(
    const int nangle,
    const double* corner,
    const double* weight,
    const char* caller
  )
{
  if (nangle < 1 || !corner || !weight) {
    log_fatal("%s needs positive angle count and valid rule", caller);
    exit(1);
  }

  // A planar angular average uses normalized dtheta/pi weights. Verify
  // their normalization separately from the allowed range of each node.
  double normalization = 0.0;
  for (int node=0; node<nangle; node++) {
    if (!isfinite(corner[node])
        || corner[node] <= 0.0
        || corner[node] > 2.0
        || !isfinite(weight[node])
        || weight[node] <= 0.0) {
      log_fatal("%s: invalid angle or weight at node %d", caller, node);
      exit(1);
    }
    normalization += weight[node];
  }

  if (fabs(normalization-1.0) > 1.e-10) {
    log_fatal("%s needs weights summing to 1, got %g", caller, normalization);
    exit(1);
  }

}

// Validate the geometry once before either tree calculation starts.
// The two entry points differ only in where their internal power comes from.
void validate_tree_rule_cov(
    const int npair,             // external wavenumber pairs
    const int nangle,            // shared angular nodes
    const double* const* k,      // [2][npair], positive K and Q
    const double* corner,        // 1 + cos(theta)
    const double* weight,        // normalized dtheta/pi weights
    const char* caller           // function reporting an invalid rule
  )
{
  if (npair < 1
      || nangle < 1) {
    log_fatal("%s needs positive pair and angle counts", caller);
    exit(1);
  }
  validate_tree_angle_rule_cov(nangle, corner, weight, caller);

  // tree_averages_pair_cov above divides by K and Q; neither may vanish.
  for (int pair=0; pair<npair; pair++) {
    for (int role=0; role<2; role++) {
      if (!isfinite(k[role][pair])
          || k[role][pair] <= 0.0) {
        log_fatal("%s: invalid k in role %d, pair %d", caller, role, pair);
        exit(1);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Average supplied internal linear power for all external (K,Q) pairs.
// validate_tree_rule_cov checks geometry once; an OpenMP static loop
// assigns each adjacent four-pair SIMD group to one worker. The physics
// of AvgP, AvgB and AvgT is derived above the single-group kernel.
// ---------------------------------------------------------------------------
void tree_averages_cov(
    const int npair,                 // number of K,Q pairs
    const int nangle,                // number of angular nodes
    const double* const* k,         // two rows of wavenumbers
    const double* const* pk,        // power at those wavenumbers
    const double* corner,           // stable 1+cos(theta)
    const double* weight,           // dtheta/pi quadrature weights
    const double* const* ps,        // P at each internal momentum
    double* const* average           // three output averages
  )
{
  validate_tree_rule_cov(npair, nangle, k, corner, weight, __func__);

  // Fixing K and Q does not fix the internal mode |k+q|: it also depends
  // on the angle between the two vectors. The covariance needs an average
  // over that angle. All nontrivial angular dependence enters through
  // P_s, P_s*G and P_s*G^2, so accumulate those three integrals together.
  // The remaining F2/F3 contributions are analytic and are added afterward.
  //
  // One group owns 4 independent pairs. Each lane keeps its
  // angular sum in node order; groups write disjoint output entries.
  const int groups = npair/4 + (npair%4 != 0);
  #pragma omp parallel for schedule(static)
  for (int group=0; group<groups; group++) {
    // Evaluate four independent pairs through their complete angle sums.
    // The helper repeats safe inputs for a short final group and stores
    // only actual pairs.
    tree_averages_pair_cov(npair, nangle, k, pk, corner, weight, ps,
                           average, 4*group);
  }
}


// SIMD in halo_response_cov and halo_trispectrum_cov below (conventions in
// the SIMD note at the top of this file): every operation acts separately
// on two (k,a) points (the response) or two (K,Q,a) configurations (the
// trispectrum); lane 0 holds the whole calculation for one of them, lane 1
// for the other, and the two lanes are never combined.

// ---------------------------------------------------------------------------
// Assemble a dimensional halo-model response with explicit model choices.
//
// The two-halo power is P_2h = I11^2 P_lin; the one-halo power is I02.
// A background density mode delta_b, a fluctuation longer than the
// survey, changes their amplitudes. In the adopted halo approximation
// the one-halo derivative is I12, while the two-halo term contains growth
// and a dilation (rescaling of wavenumber):
//
//   P_halo = P_2h + I02,
//   D_halo = (growth_coefficient - dilation_coefficient * slope) P_2h
//            + I12.
//
// I02 and I12 are pair moments at K = Q = k. The supplied slope is
// dlnP_X/dlnk, without the k^3 factor.
//
// Published isotropic halo response: growth=47/21, dilation=1/3,
// P_X=P_2h. This is Takada & Hu (2013), arXiv:1302.6994v3, corrected
// Eq. 44 (in the note added after the acknowledgments), derived in Li, Hu
// & Takada (2014), arXiv:1401.0385, Section II C:
//
//   68/21 - (1/3) dln(k^3 P_2h)/dlnk = 47/21 - (1/3) dlnP_2h/dlnk.
//
// PHYSICAL DERIVATION & LOGIC FLOW (separate universe, linear regime)
// The separate-universe picture treats a region inside the long mode
// delta_b as its own homogeneous universe with a slightly different mean
// density; its local growth and expansion give the response.
//   1. Growth: structure grows faster inside the long mode; the local
//      linear power gains a factor 1 + (26/21) delta_b.
//   2. Reference density: contrasts are measured against the global
//      mean density, which multiplies the power by 1 + 2 delta_b.
//   3. Dilation: the region contracts by delta_b/3 in each dimension, so
//      a local wavenumber appears at a different global k. Relabelling k
//      leaves the dimensionless k^3 P unchanged; for the two-halo power
//      this adds -(1/3) dln(k^3 P_2h)/dlnk = -1 - (1/3) dlnP_2h/dlnk.
//   4. Sum: 26/21 + 2 - 1 = 47/21 multiplies P_2h, 1/3 multiplies its
//      slope.
//   5. One halo: the number density of halos of mass M changes by the
//      fraction b(M) delta_b, so dI02/d(delta_b) = I12. The Eulerian bias
//      b (bias relative to the evolved matter field, one plus the
//      Lagrangian bias of the initial positions) already contains the
//      dilation of the halo positions.
//
// A planar squeezed-tree construction (tree-level perturbation theory
// with the long mode much longer than 1/k) instead uses growth=17/7,
// dilation=1/2 and P_X=P_lin. At tree level, the response of P_lin(k) to
// a long mode whose direction makes cosine mu with k is
//
//   dP_lin/d(delta_b) = [R1 + RK (mu^2 - 1/3)] P_lin,
//   R1 = 47/21 - n/3,   RK = 8/7 - n,   n = dlnP_lin/dlnk,
//
// with R1 the isotropic part and RK the tidal part. A 3D average over
// directions, <mu^2> = 1/3, leaves R1. Under flat-sky Limber projection
// both modes lie in the plane of the sky, where <mu^2> = <cos^2 theta> =
// 1/2, giving
//
//   R1 + RK/6 = 17/7 - n/2.
//
// In the linear limit (I11 -> 1, I12 -> 0) the planar halo response is
// this R1+RK/6 with tree-level responses, as in Barreira, Krause & Schmidt
// (2018), arXiv:1711.07467, Sections 2 and 4.1. This is not a calibrated
// nonlinear tidal response. These choices are deliberately explicit
// inputs; the code does not present the planar form as a paper erratum or
// silently replace the published two-halo slope.
//
// If fractional=1, preserve the halo model's fractional response but use
// a supplied target power (for example Halofit): D=(D_halo/P_halo) P_target.
// This replacement is a modeling choice, not an identity of perturbation
// theory. If fractional=0, return D_halo. Galaxy survey-mean subtraction
// belongs later in ssc_shell_response_cov, not in this matter response.
//
// Inputs are six rows: P_lin, P_target, I11, I02, I12, slope. All must
// refer to the same density field and (k,a). Power and D have length^3;
// I11, slope and the coefficients are dimensionless. P_halo must be
// positive. output contains P_halo and D; it must not overlap inputs.
// No table lookup, allocation, cache, noise or survey window is added.
// Workers own pairs of points; an odd final lane is read but not stored.
// ---------------------------------------------------------------------------
void halo_response_cov(
    const int npoint,                // independent k,a points
    const double growth_coefficient, // constant response coefficient
    const double dilation_coefficient, // logarithmic-slope coefficient
    const int fractional,           // rescale fractional halo response
    const double* const* inputs,    // six physical input rows
    double* const* output            // halo power and dimensional response
  )
{
  if (npoint < 1
      || !isfinite(growth_coefficient)
      || !isfinite(dilation_coefficient)
      || (0 != fractional
          && 1 != fractional)) {
    log_fatal("halo_response_cov needs points, finite coefficients, "
              "and fractional = 0 or 1");
    exit(1);
  }
  for (int point=0; point<npoint; point++) {
    const double p2h = inputs[2][point]*inputs[2][point]*inputs[0][point];
    const double phalo = p2h+inputs[3][point];
    if (!isfinite(phalo)
        || phalo <= 0.0) {
      log_fatal("halo_response_cov needs positive halo power at point %d",
                point);
      exit(1);
    }
  }

  // --- 1. COEFFICIENTS SHARED BY EVERY WAVENUMBER ---

  // The response prescription separates a change in clustering strength
  // from a shift in physical length scale. Its two coefficients apply to
  // every point; the power and its slope carry the dependence on k and a.
  // Giving both lanes the same coefficients lets the following loop apply
  // that prescription to two different points at once.

  // set1_pd copies growth_coefficient (47/21 in the published response)
  // to both lanes, so each point receives the same response prescription
  // without mixing their power spectra.
  const v2d vgrowth = simde_mm_set1_pd(growth_coefficient);

  // set1_pd copies dilation_coefficient (1/3 in the published response)
  // to both lanes; each lane will multiply it by its own logarithmic
  // power-spectrum slope.
  const v2d vdilation = simde_mm_set1_pd(dilation_coefficient);

  // A long-wavelength overdensity changes both the number of halos and
  // their clustering. I12 supplies the one-halo change; growth and the
  // rescaling of k supply the two-halo change. Their sum is D_halo.
  // When requested, D_halo/P_halo transfers the fractional change to the
  // supplied target spectrum.
  //
  // Each worker evaluates two independent (k,a) points: SIMD applies the
  // same formula in both lanes, keeping each point's own power, slope and
  // response. There is no sum between points.
  #pragma omp parallel for schedule(static)
  for (int point=0; point<npoint; point+=2) {
    // An odd final point is repeated in lane 1 to keep reads valid.
    // The output loop below discards that duplicate lane.
    const int next = point+1 < npoint ? point+1 : point;
    v2d values[6];

    // scalar: the same calculation at one point, j = point (lane 0) or
    // j = next (lane 1):
    //   p2h = (inputs[2][j]*inputs[2][j])*inputs[0][j];
    //   phalo = p2h+inputs[3][j];
    //   factor = fma(-dilation_coefficient, inputs[5][j],
    //                growth_coefficient);
    //   response = fma(factor, p2h, inputs[4][j]);
    //   if (fractional) response = (response/phalo)*inputs[1][j];
    //   output[0][j] = phalo;
    //   output[1][j] = response;
    // This is a response of one power spectrum at one (k,a) point.
    // The SIMD code below carries out two such responses side by side.

    // --- 2. LOAD THE SIX PHYSICAL INPUTS AT BOTH POINTS ---

    // A response needs both the unperturbed power and how it changes.
    // P_lin, I11 and I02 build the halo power; I12 and the supplied slope
    // describe its response. P_target is used only for fractional rescaling.
    // Each iteration selects one quantity and copies its values at the two
    // points into separate lanes, keeping all six quantities aligned.
    for (int role=0; role<6; role++) {
      // set_pd takes lane 1 first: lane 0 gets inputs[role][point],
      // lane 1 gets inputs[role][next]. Roles 0..5 are P_lin, P_target,
      // I11, I02(k,k), I12(k,k) and the slope dlnP_X/dlnk.
      values[role] = simde_mm_set_pd(inputs[role][next], inputs[role][point]);
    }

    // --- 3. P_halo = I11^2 P_lin + I02 ---

    // Two density factors can belong to the same halo or to separate halos.
    // I02 includes their common halo profile and abundance in the first
    // case. In the second, P_lin correlates the halo positions, with one
    // bias-weighted profile factor I11 for each halo. Adding both cases
    // gives the power whose fractional change is needed below.

    // mul_pd squares I11 lane by lane, values[2]*values[2]: I11^2 at
    // point in lane 0 and at next in lane 1; no cross-point product.
    const v2d vi11_squared = simde_mm_mul_pd(values[2], values[2]);

    // mul_pd multiplies each I11^2 by its own P_lin (values[0]) to obtain
    // the two-halo power P_2h = (I11*I11)*P_lin in each lane.
    const v2d vp2h = simde_mm_mul_pd(vi11_squared, values[0]);

    // add_pd adds the one-halo power I02(k,k) (values[3]) to P_2h in each
    // lane: P_halo = P_2h + I02.
    const v2d vhalo = simde_mm_add_pd(vp2h, values[3]);

    // --- 4. D_halo = (growth - dilation*slope) P_2h + I12 ---

    // D_halo is the derivative of power with respect to a background
    // overdensity, evaluated at zero overdensity. The slope term accounts
    // for shifting k along a nonconstant spectrum; the constant term
    // collects faster growth, the reference density and the k^3 part of
    // the dilation. I12 adds the response of the one-halo contribution.
    //
    // The optional rescaling keeps D_halo/P_halo while replacing the power
    // amplitude by P_target. This is a model choice, not another halo term.

    // fnmadd(a,b,c) means -(a*b)+c: in each lane, coefficient =
    // fma(-dilation_coefficient, slope, growth_coefficient), that is
    // growth - dilation*slope with the product kept exact and one rounding
    // (fused instruction; see the file header).
    const v2d vcoefficient = simde_mm_fnmadd_pd(vdilation, values[5], vgrowth);

    // fmadd: response = fma(coefficient, P_2h, I12(k,k)) separately at
    // both points, coefficient*P_2h+I12 with one rounding (fused).
    v2d vresponse = simde_mm_fmadd_pd(vcoefficient, vp2h, values[4]);

    if (fractional) {
      // div_pd divides each D_halo by its own P_halo, lane by lane: the
      // dimensionless fractional response dlnP/d(delta_b), not a ratio
      // between the two points.
      const v2d vfraction = simde_mm_div_pd(vresponse, vhalo);

      // mul_pd multiplies by P_target (values[1]) at the matching point
      // to restore length^3: D = (D_halo/P_halo)*P_target.
      vresponse = simde_mm_mul_pd(vfraction, values[1]);
    }

    // --- 5. WRITE THE TWO PHYSICAL OUTPUT ROWS ---

    // Return power and response separately so the caller can inspect their
    // ratio and form the survey's SSC response. The two SIMD lanes describe
    // different points, so they become adjacent entries rather than a sum.

    double result[2][2];

    // The two stores keep the same point order: lane 0 belongs to point,
    // lane 1 to next. Row 0 is P_halo; row 1 is its response D.
    simde_mm_storeu_pd(result[0], vhalo);
    // Store the two response values in the same lane order.
    simde_mm_storeu_pd(result[1], vresponse);

    // Row 0 of output receives P_halo and row 1 the response. Lane 1 is
    // written only when next is a genuine point, discarding a duplicate.
    for (int role=0; role<2; role++) {
      output[role][point] = result[role][0];
      if (point+1 < npoint) {
        output[role][next] = result[role][1];
      }
    }
  }
}


// ---------------------------------------------------------------------------
// Assemble the five connected halo contributions at each (K,Q,a).
//
// Here K=|k| and Q=|q| are wavenumber magnitudes; a is the scale factor.
// A density "leg" means one of the four Fourier factors delta(k),
// delta(-k), delta(q), delta(-q) in the power-spectrum covariance. Their
// connected four-point function, the trispectrum, sets the connected
// non-Gaussian (cNG) covariance.
//
// Four density legs can occupy one, two, three or four halos. Two halos
// have two different partitions: one leg plus three, or two plus two.
// For the covariance parallelogram (k,-k,q,-q), averaging over the angle
// between k and q in the plane of the sky (dtheta/pi, as flat-sky Limber
// projection requires) gives
//
//   T_1h  = I04(K,K,Q,Q),
//   T_13  = 2 [P_K I11(K) I13(K,Q,Q) + P_Q I11(Q) I13(K,K,Q)],
//   T_22  = 2 I12(K,Q)^2 AvgP,
//   T_3h  = 4 I12(K,Q) I11(K) I11(Q) AvgB,
//   T_4h  = [I11(K) I11(Q)]^2 AvgT.
//
// P_K and P_Q are linear powers at K and Q. AvgP, AvgB and AvgT are the
// angle averages of the linear power at |k+q|, the tree bispectrum and
// the tree trispectrum that correlate the positions of separate halos.
//
// Multiplicities, from counting which legs share a halo:
//
// - T_13 (factor 2): the isolated leg can be k, -k, q or -q. The first
//   two have the same magnitudes, as do the last two, so each displayed
//   term has coefficient two. This follows from the four set partitions
//   ("+3 perm.") of T^2h_13 in Takada & Hu (2013), Eqs. 28-29,
//   arXiv:1302.6994. The CosmoCov code's tri_2h_13_cov keeps one copy of
//   each product, half of this term.
//
// - T_22 (factor 2): of the three ways to split the legs into two pairs,
//   (k,-k)(q,-q) exchanges zero momentum, an SSC channel excluded here;
//   (k,q)(-k,-q) and (k,-q)(-k,q) exchange |k+q| and |k-q|, whose angle
//   averages are equal.
//
// - T_3h (factor 4): of the six choices of the two legs that share a halo,
//   (k,-k) and (q,-q) again exchange zero momentum and belong to SSC; the
//   four others pair one K leg with one Q leg.
//
// tree_averages_cov supplies the linear power, bispectrum and trispectrum
// averages with the exact zero-internal-momentum SSC channels already
// excluded.
//
// The moments follow nongaussian_cov.h: rows I02, I12, I13(K,Q,Q), I13(K,K,Q),
// I04. I02 is not used here; keeping the same row layout avoids a second
// moment-table convention. pk and i11 have K and Q rows. tree has AvgP,
// AvgB, AvgT rows. All inputs are finite and use the same density field,
// redshift, wavenumbers and length unit. Every output has dimension L^9.
//
// terms stores these five contributions separately. The caller can sum
// them and apply the projection integral dchi W_A W_B W_C W_D T
// / (area*f_K^6). No field windows, spin factors, shot-noise trispectrum
// or survey geometry enter this routine. A tree/halo approximation need
// not be a positive-semidefinite covariance at every node; never clip its
// eigenvalues or replace a negative contribution with zero.
//
// All arrays are caller-owned. Output rows are disjoint from one another
// and all inputs. No cache, allocation or cross-thread sum is used.
// SIMD lanes 0 and 1 hold two different (K,Q,a) configurations, point and
// next; an odd final configuration is read twice and its copy discarded.
// ---------------------------------------------------------------------------
void halo_trispectrum_cov(
    const int npoint,                // independent K,Q,a combinations
    const double* const* pk,        // P_lin(K), P_lin(Q)
    const double* const* i11,       // I11(K), I11(Q)
    const double* const* moments,   // five pair moments
    const double* const* tree,      // three planar tree averages
    double* const* terms             // five halo contributions
  )
{
  if (npoint < 1) {
    log_fatal("halo_trispectrum_cov needs at least one point");
    exit(1);
  }

  // set1_pd copies the multiplicity 2.0 to both configuration lanes. It
  // counts two different things below: the two signs of the isolated leg
  // in T_13 and the two nonzero exchange channels in T_22.
  const v2d vtwo = simde_mm_set1_pd(2.0);

  // set1_pd copies the multiplicity 4.0 to both configuration lanes: the
  // four ways for one K leg and one Q leg to share the two-leg halo of
  // T_3h.
  const v2d vfour = simde_mm_set1_pd(4.0);

  // The four density factors of a connected four-point function can live
  // in one, two, three or four halos. The two-halo case splits again into
  // 1+3 and 2+2 factors, giving the five terms assembled below. Mass moments
  // describe factors in the same halo; the supplied power and tree averages
  // connect different halos.
  //
  // Each worker combines them for two (K,Q,a) points. SIMD keeps one
  // complete point per lane, and each term has its own output row so its
  // contribution can be examined before summation.
  #pragma omp parallel for schedule(static)
  for (int point=0; point<npoint; point+=2) {
    // Lane 0 owns point; lane 1 owns next. Repeat an odd final point
    // only for safe reads, and discard its second result when writing.
    const int next = point+1 < npoint ? point+1 : point;
    v2d vp[2];
    v2d vi[2];
    v2d vm[5];
    v2d vt[3];

    // scalar: one configuration, j = point (lane 0) or j = next (lane 1):
    //   product = i11[0][j]*i11[1][j];
    //   left13 = (pk[0][j]*i11[0][j])*moments[2][j];
    //   right13 = (pk[1][j]*i11[1][j])*moments[3][j];
    //   terms[0][j] = moments[4][j];
    //   terms[1][j] = 2*(left13+right13);
    //   terms[2][j] = (2*(moments[1][j]*moments[1][j]))*tree[0][j];
    //   terms[3][j] = (4*(moments[1][j]*product))*tree[1][j];
    //   terms[4][j] = (product*product)*tree[2][j];
    // These are the five allocations of density factors among halos.
    // SIMD evaluates both configurations without multiplying across them;
    // K and Q remain distinct inputs within each configuration.

    // --- 1. PACK THE INPUTS WITHOUT MIXING K AND Q ---

    // One trispectrum value combines two physical scales, K and Q, at the
    // same time a. Both scales must stay inside one SIMD lane: lane 0 holds
    // the whole configuration at point, lane 1 the one at next. For
    // example, vp[0] = [P_K(point), P_K(next)] and vp[1] = [P_Q(point),
    // P_Q(next)]; K and Q are not the two lanes.
    //
    // The three loops below collect the ingredients: single-leg factors,
    // shared-halo moments, and correlations among halos.

    // P_lin describes the correlation linking two halo positions. I11 adds
    // a halo's bias-weighted density profile for one leg. Read both at K,
    // then both at Q, so the 1+3 terms can attach the correct isolated leg.
    // scalar: for role K and Q, copy P_lin and I11 at this point; lane 0
    // owns point and lane 1 owns next, with no cross-configuration sum.
    for (int role=0; role<2; role++) {
      // set_pd (lane 1 first): vp[role] = [pk[role][point],
      // pk[role][next]], P_lin at K (role 0) or Q (role 1).
      vp[role] = simde_mm_set_pd(pk[role][next], pk[role][point]);

      // set_pd: vi[role] = [i11[role][point], i11[role][next]], I11 at the
      // same magnitude as vp[role].
      vi[role] = simde_mm_set_pd(i11[role][next], i11[role][point]);
    }

    // A mass moment combines density profiles whose legs share one halo,
    // weighted by halo abundance and, where needed, bias. Preserve the
    // supplied row order: I02, I12, I13(K,Q,Q), I13(K,K,Q), I04. The two
    // I13 rows differ because the halo can contain two Q legs or two K legs.
    // vm[0] (I02) is packed with the others, but no term below reads it.
    // scalar: copy each of the five supplied halo moments at both points.
    for (int role=0; role<5; role++) {
      // set_pd: vm[role] = [moment(point), moment(next)].
      vm[role] = simde_mm_set_pd(moments[role][next], moments[role][point]);
    }

    // Separate halos still need correlations between their positions.
    // AvgP, AvgB and AvgT supply the two-, three- and connected four-point
    // correlations, already averaged over the relative angle of k and q.
    // This loop aligns each average with its own K,Q configuration; it
    // performs no new angular integral and never averages the SIMD lanes.
    // scalar: copy AvgP, AvgB and AvgT at each point in role order.
    for (int role=0; role<3; role++) {
      // set_pd: vt[role] = [average(point), average(next)].
      vt[role] = simde_mm_set_pd(tree[role][next], tree[role][point]);
    }

    // --- 2. ONE-HALO TERM AND 1+3 TWO-HALO TERM ---

    // If all four legs share a halo, I04 already contains the full term.
    // For two halos with one leg in one and three in the other, a linear
    // power links I11 for the isolated leg to I13 for the remaining legs.
    //
    // Isolating k leaves magnitudes K,Q,Q; isolating q leaves K,K,Q.
    // Isolating -k or -q gives the same respective contribution, hence the
    // factor two on each group: four partitions grouped into two products.
    // Every product stays within its configuration's lane.

    // mul_pd forms product = I11(K)*I11(Q) within each configuration's
    // lane, for the later 3h and 4h terms.
    const v2d vi_product = simde_mm_mul_pd(vi[0], vi[1]);

    // mul_pd forms P_K*I11(K) separately for the two configurations.
    const v2d vbiased_pk = simde_mm_mul_pd(vp[0], vi[0]);

    // mul_pd attaches the three-leg halo to the isolated K leg:
    // left13 = (P_K*I11(K))*I13(K,Q,Q) in each lane.
    const v2d vleft13 = simde_mm_mul_pd(vbiased_pk, vm[2]);

    // mul_pd forms P_Q*I11(Q) in each lane for the other isolated leg.
    const v2d vbiased_pq = simde_mm_mul_pd(vp[1], vi[1]);

    // mul_pd attaches I13(K,K,Q) to that isolated Q leg at the matching
    // point: right13 = (P_Q*I11(Q))*I13(K,K,Q).
    const v2d vright13 = simde_mm_mul_pd(vbiased_pq, vm[3]);

    v2d vterms[5];

    // All four density legs in one halo give I04 directly (a plain copy
    // of the packed vector, not an intrinsic).
    vterms[0] = vm[4];

    // add_pd adds the K-isolated and Q-isolated partitions within each
    // lane: left13 + right13.
    const v2d vpartitions13 = simde_mm_add_pd(vleft13, vright13);

    // mul_pd by 2.0: each isolated magnitude has two signs (k or -k,
    // q or -q), so T_13 = 2*(left13+right13) in each lane.
    vterms[1] = simde_mm_mul_pd(vtwo, vpartitions13);

    // --- 3. TWO HALOS WITH TWO LEGS EACH ---

    // Each halo now contains one K leg and one Q leg, giving two factors
    // of I12(K,Q). Their positions correlate through the exchanged power.
    // Pairing k with q or with -q gives two channels with the same angular
    // average AvgP, hence 2*I12^2*AvgP. The zero-exchange pairing (k,-k)
    // with (q,-q) is excluded from this cNG term; survey-background effects
    // are handled separately in SSC.

    // mul_pd squares I12(K,Q) independently in each configuration's lane.
    const v2d vi12_squared = simde_mm_mul_pd(vm[1], vm[1]);

    // mul_pd by 2.0 counts the two nonzero exchange channels:
    // 2*I12^2 in each lane.
    const v2d vtwo_i12_squared = simde_mm_mul_pd(vtwo, vi12_squared);

    // mul_pd weights those channels by their averaged exchanged power:
    // T_22 = (2*I12^2)*AvgP at each point.
    vterms[2] = simde_mm_mul_pd(vtwo_i12_squared, vt[0]);

    // --- 4. THREE HALOS AND FOUR HALOS ---

    // With three halos, one contains two legs and the others one each.
    // Their mass weights are I12*I11(K)*I11(Q); AvgB correlates the three
    // halo positions. Four surviving choices of the paired legs give the
    // multiplicity four: the pairs (k,-k) and (q,-q) carry zero momentum
    // and belong to SSC.
    //
    // With four halos, every leg has its own I11 factor, giving
    // I11(K)^2*I11(Q)^2. AvgT then supplies the connected correlation
    // between those four halos. Neither step mixes different SIMD points.

    // mul_pd joins the two-leg halo I12 to the two single-leg I11
    // factors: I12*(I11(K)*I11(Q)) in each lane.
    const v2d vthree_halo_weight = simde_mm_mul_pd(vm[1], vi_product);

    // mul_pd by 4.0 includes the four choices of the paired legs, per lane.
    const v2d vfour_partitions = simde_mm_mul_pd(vfour, vthree_halo_weight);

    // mul_pd by the averaged bispectrum AvgB: T_3h = (4*(I12*product))*AvgB.
    vterms[3] = simde_mm_mul_pd(vfour_partitions, vt[1]);

    // mul_pd squares product: four separate halos supply
    // [I11(K)*I11(Q)]^2, lane by lane.
    const v2d vfour_halo_weight = simde_mm_mul_pd(vi_product, vi_product);

    // mul_pd by AvgT gives T_4h = (product*product)*AvgT at the same point.
    vterms[4] = simde_mm_mul_pd(vfour_halo_weight, vt[2]);

    // --- 5. KEEP EACH HALO CONTRIBUTION IN ITS OWN OUTPUT ROW ---

    // Keep the five physical contributions separate so their signs and
    // relative sizes can be checked before survey projection. One iteration
    // writes a halo term's two point values into the matching output row:
    // 1h, 2h(1+3), 2h(2+2), 3h or 4h. These lanes are never added together;
    // if the last point was duplicated for reading, write it only once.
    // scalar: terms[role][point] receives its matching halo contribution;
    // the final repeated lane is discarded when point+1 == npoint.
    for (int role=0; role<5; role++) {
      double result[2];

      // storeu writes this halo term's lane 0 (configuration point) to
      // result[0] and lane 1 (configuration next) to result[1]. It needs
      // no vector alignment on this two-double stack array.
      simde_mm_storeu_pd(result, vterms[role]);

      terms[role][point] = result[0];
      if (point+1 < npoint) {
        terms[role][next] = result[1];
      }
    }
  }
}


// SIMD in ssc_mask_variance_cov and ssc_shell_response_cov below
// (conventions in the SIMD note at the top of this file): the two lanes
// hold two independent radial samples; no instruction combines numbers
// from different lanes.

// ---------------------------------------------------------------------------
// Average the long-wavelength density field over the angular survey mask.
//
// A density perturbation larger than the footprint changes the clustering
// measured inside it. Its survey average at distance chi is
//
//   delta_b(chi) = integral dOmega W(n) delta(chi*n) / Omega_W,
//
// where W(n) is the mask (one inside the footprint and zero outside, or a
// weight) and Omega_W = integral dOmega W is its area in steradians.
//
// Write the mask in spherical harmonics, W(n) = sum_LM w_LM Y_LM(n). Its
// raw power spectrum is C_L^W = sum_M |w_LM|^2/(2L+1). The monopole is
// fixed by the area: Y_00 = 1/sqrt(4 pi), so w_00 = Omega_W/sqrt(4 pi)
// and C_0^W = Omega_W^2/(4 pi). Expanding delta on two shells the same way,
// the orthogonality of the Y_LM gives the background covariance
//
//   <delta_b(chi) delta_b(chi')> = sum_L (2L+1) C_L^W C_L(chi,chi')
//                                  / Omega_W^2,
//   C_L(chi,chi') = (2/pi) integral k^2 dk P_lin(k) j_L(k chi) j_L(k chi').
//
// The Limber approximation uses that the spherical Bessel functions j_L
// oscillate much faster in k than P_lin varies:
//
//   integral k^2 dk P(k) j_L(k chi) j_L(k chi')
//       ~ (pi/2) P((L+1/2)/chi) delta_D(chi-chi')/chi^2.
//
// Applied to the long modes, the radial covariance becomes local:
//
//   <delta_b(chi) delta_b(chi')> = delta_D(chi-chi') sigma_b^2(chi),
//   sigma_b^2(chi) = sum_L (2L+1) C_L^W P_lin((L+1/2)/f_K,a)
//                   / [Omega_W^2 f_K^2].
//
// The Dirac delta has units 1/length, so sigma_b^2 has units of length.
// It is not the dimensionless variance of a finite radial bin. The later
// SSC integral is sum_p dchi_p sigma_b^2(chi_p) Phi_i,p Phi_j,p.
// With Phi in 1/length this gives a dimensionless angular covariance.
//
// This is the spherical-mask version of Takada & Hu (2013), Appendix A,
// Eq. 54, arXiv:1302.6994v3. The mask harmonic normalization also follows
// Barreira, Krause & Schmidt (2018), Eqs. 60-62, arXiv:1711.07467.
// Applying Limber to the long modes is an approximation even at L=0.
// This routine is not their full curved-sky, non-Limber SSC prediction.
// Keep a general radial covariance kernel available in the survey driver.
//
// Map to the code: weight = (2L+1) mask_cl[L]/area_sr^2 is the same at
// every distance; power[p][L] is P_lin((L+1/2)/f_K, a) at distance p, with
// a the scale factor on the light cone there; the sum runs over the
// supplied band L = 0..nmask-1; the division by f_K^2 comes last.
//
// Parameters and ownership:
//   nnode, nmask - positive sizes; mask nodes are all integers from zero
//   area_sr - integral of W, in steradians (not square degrees)
//   mask_cl - nonnegative raw C_L^W, not C_L/C_0 or a unit-variance mask
//   distance - positive f_K at each radial sample, in one common unit
//   power - finite nonnegative linear P, in that same unit cubed
//   sigma2 - caller-owned output, disjoint from the read-only inputs
// No allocation or cache. Row pointers allow padded, noncontiguous rows.
// Workers own pairs of radial nodes; each vector lane sums L in increasing
// order. No angular sum is shared between threads or reduced across vector
// lanes.
// ---------------------------------------------------------------------------
void ssc_mask_variance_cov(
    const int nnode,                    // number of radial nodes
    const int nmask,                    // number of mask multipoles
    const double area_sr,              // integral of the angular mask
    const double* mask_cl,             // raw mask power spectrum
    const double* distance,            // transverse comoving distances
    const double* const* power,        // linear P per radial/mask node
    double* sigma2                     // background strength per node
  )
{
  if (nnode < 1
      || nmask < 1
      || !isfinite(area_sr)
      || area_sr <= 0.0
      || area_sr > 4.0*M_PI) {
    log_fatal(
        "ssc_mask_variance_cov needs positive sizes and 0 < area <= 4 pi");
    exit(1);
  }
  // The monopole checks the mask convention before any background sum.
  // A raw spectrum has C_0 = area^2/(4 pi). A file normalized to C_0 = 1,
  // or to a unit zero-lag correlation, would rescale sigma_b^2 without any
  // visible sign, so it stops here. The relative tolerance 1e-8 accepts
  // rounding in a stored spectrum, not a different normalization.
  // monopole > 0 also rejects an area so small that area_sr^2 underflows
  // to zero.
  const double monopole = area_sr*area_sr/(4.0*M_PI);
  if (!isfinite(mask_cl[0])
      || !(monopole > 0.0 && fabs(mask_cl[0]/monopole-1.0) <= 1.e-8)) {
    log_fatal("ssc_mask_variance_cov needs raw C_0 = area^2/(4 pi); "
              "got %g, expected %g", mask_cl[0], monopole);
    exit(1);
  }
  // A mask power cannot be negative: each C_L^W is a sum of squared
  // magnitudes |w_LM|^2. Every radial distance must be positive because
  // the result is divided by f_K^2.
  for (int ell=0; ell<nmask; ell++) {
    if (!isfinite(mask_cl[ell])
        || mask_cl[ell] < 0.0) {
      log_fatal("ssc_mask_variance_cov: invalid mask C_%d = %g",
                ell, mask_cl[ell]);
      exit(1);
    }
  }

  for (int node=0; node<nnode; node++) {
    if (!isfinite(distance[node])
        || distance[node] <= 0.0) {
      log_fatal("ssc_mask_variance_cov: need positive finite f_K[%d]",
                node);
      exit(1);
    }
  }

  // Area normalization is common to every radial sample. Distance is not:
  // each lane receives its own f_K^-2 only after the angular sum is done.
  const double inv_area2 = 1.0/(area_sr*area_sr);

  // Averaging a long-wavelength fluctuation over the footprint weights
  // its angular modes by the mask power. At each distance, the Limber
  // approximation converts mode L into k=(L+1/2)/f_K, so its contribution
  // uses that distance's linear P(k,a) and the geometric factor 1/f_K^2.
  // Sum those contributions to obtain sigma_b^2 at each distance; a later
  // stage integrates over distance.
  //
  // A worker owns two distances; SIMD shares their mask weights but keeps
  // one complete angular sum per lane. One iteration handles nodes node
  // and node+1; the static schedule gives each thread a contiguous block
  // of such pairs, and no thread writes another thread's outputs.
  #pragma omp parallel for schedule(static)
  for (int node=0; node<nnode; node+=2) {
    // Each lane owns a complete sum over mask multipoles at one distance.
    // For an odd node count, repeat the last valid input in lane 1.
    const int next = node+1 < nnode ? node+1 : node;

    // P_lin rows of the two distances, indexed by mask multipole L.
    // restrict promises the compiler that no other pointer modifies these
    // rows while they are read. Both may point to the same row at an odd
    // endpoint; that is allowed because neither pointer writes.
    const double* restrict power0 = power[node];
    const double* restrict power1 = power[next];

    // scalar: for each distance j = node (lane 0) and j = next (lane 1),
    //   sum = 0;
    //   for (int ell=0; ell<nmask; ell++) {
    //     weight = (2*ell+1)*mask_cl[ell]*inv_area2;
    //     sum = fma(power[j][ell], weight, sum);
    //   }
    //   sigma2[j] = sum/(distance[j]*distance[j]);
    // Each mask mode contributes background power at that distance.
    // SIMD carries two independent sums; it does not add their distances.

    // vsum = [0, 0]: both distance-specific sums start at zero (setzero
    // sets every lane to 0.0).
    v2d vsum = simde_mm_setzero_pd();

    // Add one mask multipole per iteration to both radial sums, in
    // increasing L. The angular weight (2L+1) C_L^W/Omega_W^2 is common to
    // both distances; only the power differs, because the same L probes
    // the wavenumber k = (L+1/2)/f_K, which is different at each distance.
    for (int ell=0; ell<nmask; ell++) {
      // vpower = [power0[ell], power1[ell]] = [P at node, P at next], both
      // at this mask multipole. set_pd takes lane 1 first, lane 0 last.
      const v2d vpower = simde_mm_set_pd(power1[ell], power0[ell]);

      // weight = (2L+1) C_L^W/Omega_W^2, the mask/mode-count weight
      // shared by the two distances, computed once as an ordinary double.
      const double weight = (2.0*ell+1.0)*mask_cl[ell]*inv_area2;

      // vweight = [weight, weight]: set1 puts the common weight in both lanes.
      const v2d vweight = simde_mm_set1_pd(weight);

      // scalar: sum = fma(power[j][ell], weight, sum) in each lane.
      // fmadd computes vpower*vweight + vsum with one rounding per lane on
      // native FMA hardware (NEON fmla on ARM64); lanes stay separate.
      vsum = simde_mm_fmadd_pd(vpower, vweight, vsum);
    }

    double result[2];

    // result[0..1] = [sum at node, sum at next]: storeu writes lane 0 to
    // result[0] and lane 1 to result[1]. This ordinary two-double array
    // needs no special vector alignment.
    simde_mm_storeu_pd(result, vsum);

    // Complete each sum with its own f_K^-2, sigma2[j] = sum_j/f_K[j]^2, in
    // scalar code. Discard the duplicate second lane at an odd endpoint, so
    // each physical node is written once.
    sigma2[node] = result[0]/(distance[node]*distance[node]);
    if (node+1 < nnode) {
      sigma2[next] = result[1]/(distance[next]*distance[next]);
    }
  }
}


// ---------------------------------------------------------------------------
// Turn a three-dimensional power response into an angular shell response.
//
// Let D(k,chi) = dP(k,chi)/d(delta_b) at fixed global wavenumber. In the
// Limber spectrum C_AB(ell) = integral dchi W_A W_B P((ell+1/2)/f_K)/f_K^2,
// replacing P by P + D delta_b gives the first term below:
//
//   Phi_AB(ell,chi) = W_A W_B D((ell+1/2)/f_K,chi)/f_K^2
//                     - [U_A(chi)+U_B(chi)] C_AB(ell).
//
// Phi is the functional derivative dC_AB(ell)/d delta_b(chi): to first
// order a background fluctuation changes the measured spectrum by
// delta C_AB(ell) = integral dchi Phi_AB(ell,chi) delta_b(chi).
// Units: W_A W_B is 1/length^2, D is length^3 and f_K^2 is length^2; U is
// 1/length and C_AB is dimensionless. Both terms are 1/length.
//
// U_A describes how the survey mean used to normalize catalog A changes:
//
//   mean_A = mean_A,0 [1 + integral dchi U_A(chi) delta_b(chi)].
//
// Dividing the two observed fields by their perturbed means multiplies
// C_AB by 1 - integral dchi (U_A+U_B) delta_b. This derives the minus sign
// and explains why the complete C_AB appears, not just its local
// integrand. Set U=0 for a field whose estimator does not divide by a
// catalog mean, such as cosmic shear.
//
// Example: a narrow galaxy slice of width Delta chi, linear bias b and no
// magnification has U = W = b n_chi with n_chi = 1/Delta chi inside the
// slice, and C_AA = b^2 P/(f_K^2 Delta chi). The mean term 2 U C_AA then
// equals W_A W_A (2 b P)/f_K^2, so Phi = W_A W_A (D - 2 b P)/f_K^2: the
// familiar subtraction of one bias times P per galaxy leg.
//
// The local-mean correction is Takada & Hu (2013), Eq. 23: for a density
// measured against the survey mean, dP_W/d delta_b = dP/d delta_b - 2P.
// Its radial form here follows by differentiating the projected
// estimator. U for a general estimator (counts, redshift-space
// distortions, magnification) must be supplied explicitly. It is not
// automatically the short-mode, ell-dependent window W_A.
//
// Parameters:
//   pair_window - product W_A W_B including the chosen spin convention
//   mean_window - U_A+U_B, in inverse length; zero for global-mean spectra
//   power_response - dimensional D, not its dimensionless ratio D/P
//   signal - full C_AB(ell) of the mean model whose survey-mean
//            normalization the estimator adopts. The shared survey
//            assembly deliberately supplies Limber spectra without
//            intrinsic alignments (IA) here, even when its Gaussian
//            signal adds non-Limber or IA terms; the covariance README
//            states that approximation.
//   distance - positive f_K; response - output Phi, in inverse length
// nrow counts independent pair/multipole combinations; nnode is common.
// No dchi weight, mask variance, noise or halo-model choice is inserted.
//
// All arrays are caller-owned and finite. Writable rows are disjoint
// from each other and from inputs. There is no allocation, global state
// or cache. Each worker owns one row. Two lanes process adjacent nodes;
// the scalar tail uses the same fused subtract for an odd node count.
// ---------------------------------------------------------------------------
void ssc_shell_response_cov(
    const int nrow,                     // number of pair/multipole rows
    const int nnode,                    // radial node count
    const double* distance,            // transverse comoving distances
    const double* signal,              // full angular spectra
    const double* const* pair_window,  // short-mode window products
    const double* const* mean_window,  // catalog-mean response windows
    const double* const* power_response, // dimensional matter response
    double* const* response             // output angular shell response
  )
{
  if (nrow < 1
      || nnode < 1) {
    log_fatal("ssc_shell_response_cov needs positive row and node counts");
    exit(1);
  }
  for (int node=0; node<nnode; node++) {
    if (!isfinite(distance[node])
        || distance[node] <= 0.0) {
      log_fatal("ssc_shell_response_cov: need positive finite f_K[%d]",
                node);
      exit(1);
    }
  }

  // A background fluctuation changes both the matter power in a shell and
  // the catalog means used to normalize the observed fields. The first
  // effect adds W_A*W_B*D/f_K^2. Dividing by the perturbed means reduces
  // the signal by (U_A+U_B)*C_AB to first order, explaining the subtraction.
  //
  // Each worker obtains this net response for one spectrum at every shell:
  // one iteration is one row, a field pair at one multipole, and the static
  // schedule gives each thread a block of whole rows. SIMD evaluates two
  // shells together, one per lane; their responses stay separate because
  // the subsequent SSC integral supplies the radial weights.
  #pragma omp parallel for schedule(static)
  for (int row=0; row<nrow; row++) {
    // This spectrum's rows of W_A W_B, U_A+U_B and D, and its output row.
    // restrict promises the compiler that the output row does not overlap
    // the input rows (the ownership contract above), so values already
    // loaded need not be reloaded after each store to phi.
    const double* restrict pair = pair_window[row];
    const double* restrict mean = mean_window[row];
    const double* restrict dp = power_response[row];
    double* restrict phi = response[row];

    // scalar: at each shell j of this spectrum,
    //   local = pair[j]*dp[j]/(distance[j]*distance[j]);
    //   phi[j] = fma(-mean[j], signal[row], local);
    // The first line projects the matter response. The second subtracts
    // the change caused by normalizing galaxy counts by their survey mean,
    // local - mean*signal with one rounding. Two SIMD lanes apply these
    // lines to adjacent shells j = node (lane 0) and node+1 (lane 1).

    // vsignal = [signal[row], signal[row]]: the same complete C_AB
    // multiplies both local mean responses. set1_pd copies that spectrum
    // into lanes 0 and 1.
    const v2d vsignal = simde_mm_set1_pd(signal[row]);

    int node = 0;

    // Compute Phi = (W_A W_B)*D/f_K^2 - (U_A+U_B)*C_AB at two radial nodes
    // per iteration, then store both values. SIMD lanes own node/node+1;
    // both must exist for each two-value load/store, and are never summed.
    // The bound node+1 < nnode guarantees both; an odd count leaves one
    // final node for the scalar tail after the loop.
    for (; node+1<nnode; node+=2) {
      // vf = distance[node..node+1], node in lane 0 and node+1 in lane 1.
      // loadu reads two consecutive doubles from ordinary array storage
      // without vector alignment.
      const v2d vf = simde_mm_loadu_pd(distance+node);

      // vpair = pair[node..node+1] = W_A W_B at the same nodes, in the
      // same lane order. loadu requires two valid doubles, but no
      // vector-aligned address.
      const v2d vpair = simde_mm_loadu_pd(pair+node);

      // vdp = dp[node..node+1] = D=dP/d(delta_b) at node and node+1. loadu
      // has no extra vector-alignment requirement for this response array.
      const v2d vdp = simde_mm_loadu_pd(dp+node);

      // vmean = mean[node..node+1] = U_A+U_B at both nodes. loadu accepts
      // the ordinary mean-window array address and keeps node in lane 0,
      // node+1 in lane 1.
      const v2d vmean = simde_mm_loadu_pd(mean+node);

      // scalar: local = pair[j]*dp[j]/(distance[j]*distance[j])

      // f_K^2 = distance*distance, each lane squaring its own distance.
      const v2d vdistance2 = simde_mm_mul_pd(vf, vf);

      // W_A W_B * D: the two-field window times D at the matching node.
      const v2d vproduct = simde_mm_mul_pd(vpair, vdp);

      // local = W_A W_B D/f_K^2, each product divided by its own distance
      // squared: the local projected power response before correcting the
      // catalog means.
      const v2d vlocal = simde_mm_div_pd(vproduct, vdistance2);

      // scalar: phi[j] = fma(-mean[j], signal[row], local)
      // fnmadd computes -(vmean*vsignal)+vlocal = local - (U_A+U_B) C_AB in
      // each lane. The subtraction is fused with the product into one
      // native-FMA rounding (NEON fmls on ARM64, one FMA instruction on
      // x86 with FMA).
      const v2d vphi = simde_mm_fnmadd_pd(vmean, vsignal, vlocal);

      // phi[node..node+1] = vphi: storeu writes lane 0 to phi[node] and
      // lane 1 to phi[node+1], both valid nodes of this row, without
      // requiring vector alignment.
      simde_mm_storeu_pd(phi+node, vphi);
    }

    // If one node remains, use the same scalar formula. C's fma() rounds
    // once, like the fused vector lanes on FMA hardware, and no
    // nonexistent second node is read or written.
    if (node < nnode) {
      const double local = pair[node]*dp[node]
                           /(distance[node]*distance[node]);
      phi[node] = fma(-mean[node], signal[row], local);
    }
  }
}
