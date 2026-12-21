#ifndef COSMOLIKE_NONGAUSSIAN_COV_H
#define COSMOLIKE_NONGAUSSIAN_COV_H

#ifdef __cplusplus
extern "C" {
#endif

// Halo moments of the cold-dark-matter-plus-baryon (cb) field,
//
//   I_mu^beta(k1,...,kmu) = integral dlnM (dn/dlnM) b_beta (M/rho_cb)^mu
//                           u(k1|M) ... u(kmu|M),   b_0 = 1, b_1 = bias,
//
// one normalized NFW (Navarro-Frenk-White) profile u per density leg in
// the same halo. Names put beta first: I11 = I_1^1, I02 = I_2^0,
// I12 = I_2^1, and so on.
//
// Both the halo abundance and the M/rho normalization use rho_cb. The
// public concentration and M200m NFW profile (mass inside the radius that
// encloses 200 times the mean matter density) keep the core's mass
// definition. With massive neutrinos these are cb moments, not a complete
// total-matter trispectrum (connected four-point function).
// Four independent mass profiles or tree pairs fit in one v4d. On Apple
// silicon SIMDe uses two NEON halves, exposing independent work to the
// processor while the four masses reuse one halo radius table.
//
// Inputs: k[a][node] uses (c/H0)^-1; a is inside [limits.a_min,1); the
// mass-panel edges are increasing ln(M/[M_sun/h]) inside the core
// sigma-table range. All arrays are supplied by the caller; writable
// arrays do not overlap. moments may be NULL to request only I11, without
// pair integrations.
//
// Low-mass completion: eleven initial four-decade panels from 10^-40 to
// 10^4 M_sun/h activate Wynn's epsilon extrapolation of I11 (a sequence
// accelerator that estimates the limit of the partial integrals as the
// lower mass bound goes to zero), with a residual zero-k completion:
//
//   I11(k) = E(k) + [1-E(0)] u(k|M_min),
//
// where E is the extrapolated integral. Other layouts use ordinary finite
// quadrature. The tail rule has 32 nodes when nquad is 64 or 96 and
// nquad/2 nodes for larger rules.
void halo_moments_cov(
    const int na,                  // number of scale factors
    const double* a,              // [na] scale factors
    const int nk,                  // wavenumbers per scale factor
    const double* const* k,       // [na][nk], finite k >= 0
    const int npanel,              // number of logarithmic mass intervals
    const double* lnm_edges,      // [npanel+1], natural logarithms of mass
    const int nquad,               // tabulated GL nodes per mass interval
    double* const* i11,            // [na][nk], with M_min completion
    double** const* moments        // [5][na][nk*(nk+1)/2], see below
  );

// Pair rows use i-major upper-triangle order: (i,j) with i <= j runs
// (0,0),(0,1),...,(0,nk-1),(1,1),..., and K = k[a][i], Q = k[a][j].
// Moment roles:
// 0: I02(K,Q), 1: I12(K,Q), 2: I13(K,Q,Q), 3: I13(K,K,Q),
// 4: I04(K,K,Q,Q). Their units are L^3,L^3,L^6,L^6,L^9, L=c/H0.
// I11 is dimensionless. Only I11 receives the unresolved-low-mass term.

// Analytic paired F3 kernel shared by the ordinary and compact
// angle-averaged tree calculations.
double paired_f3_cov(double paired, double other);

// Per-pair angular average using prevalidated, dimensionless ratio kernels.
// coeff_a = F2(k+q,-q); coeff_sum = F2(k+q,-q)+F2(k+q,-k).
// ratio uses the same canonical Q/K as both kernels.
void tree_averages_ratio_pair_cov(
    const int count,               // valid pairs in this group (1 to 4)
    const int nangle,              // shared angular nodes
    const double* const* pk,       // [2][count], P(K) and P(Q)
    const double* weight,          // [nangle], normalized dtheta/pi
    const double* const* ps,       // [count][nangle], P(|K+Q|)
    const double* ratio,           // [count], canonical Q/K
    const double* const* coeff_a,  // [count][nangle], first F2 kernel A
    const double* const* coeff_sum,// [count][nangle], A+B
    double* const* average         // [3][count], AvgP/B/T
  );

// Both public paths check this geometry before sharing the SIMD kernel.
// Validate only the common angular rule for compact shell-mode inputs.
void validate_tree_angle_rule_cov(
    const int nangle,
    const double* corner,
    const double* weight,
    const char* caller
  );

void validate_tree_rule_cov(
    const int npair,             // external wavenumber pairs
    const int nangle,            // shared angular nodes
    const double* const* k,      // [2][npair], positive K and Q
    const double* corner,        // 1 + cos(theta)
    const double* weight,        // normalized dtheta/pi weights
    const char* caller           // function reporting an invalid rule
  );

// Prevalidated angular kernel. The final group stores valid pairs only.
// k and pk have [2][npair] entries, ps has [npair][nangle], and
// average receives [3][npair] AvgP/AvgB/AvgT in length^3,^6,^9.
void tree_averages_pair_cov(
    const int npair,             // number of available pairs
    const int nangle,            // shared angular nodes
    const double* const* k,      // [2][npair], positive K and Q
    const double* const* pk,     // [2][npair], linear power in length^3
    const double* corner,        // 1 + cos(theta)
    const double* weight,        // normalized angular rule
    const double* const* ps,     // [npair][nangle], linear power
    double* const* average,      // [3][npair], AvgP/AvgB/AvgT
    const int pair               // first pair of this SIMD group
  );

// Planar tree-level averages for supplied (K,Q) pairs and linear power.
// Inputs per pair and angular node theta:
//   k, pk  - two rows each: K/Q and P(K)/P(Q)
//   corner - 1+cos(theta), evaluated as 2*sin((pi-theta)/2)^2 near pi
//   ps     - P(s), the linear power at the internal momentum
//            s = |k+q| = sqrt((K-Q)^2 + 2*K*Q*corner)
//   weight - dtheta/pi quadrature weights summing to one
// average has three rows:
//
//   average[0] = <P_s>,
//   average[1] = <B_tree> = (12/7) P_K P_Q + 2 <P_s G>,
//   average[2] = <T_tree> = 12 F3bar(K,Q) P_K^2 P_Q
//                           + 12 F3bar(Q,K) P_Q^2 P_K + 8 <P_s G^2>,
//
// in units of length^3, length^6 and length^9. F2 and F3 are the second-
// and third-order kernels of standard perturbation theory; G (the combined
// F2 bracket) and F3bar (the planar F3 average) are defined in
// nongaussian_cov.c. Zero-internal-momentum super-sample covariance (SSC)
// channels are excluded analytically.
void tree_averages_cov(
    const int npair,                 // number of supplied K,Q combinations
    const int nangle,                // common angular quadrature size
    const double* const* k,         // [2][npair], positive wavenumbers
    const double* const* pk,        // [2][npair], linear power at K and Q
    const double* corner,           // [nangle], finite 0 < 1+cos(theta) <= 2
    const double* weight,           // [nangle], positive normalized measure
    const double* const* ps,        // [npair][nangle], linear power at |k+q|
    double* const* average           // [3][npair], overwritten
  );

// Assemble the halo power and its dimensional response to delta_b, the
// survey-scale background density contrast:
//
//   P_halo = I11^2 P_lin + I02,
//   D_halo = (growth - dilation*slope) I11^2 P_lin + I12.
//
// inputs[6][point]: P_lin, P_target, I11, I02(k,k), I12(k,k), log slope.
// output[2][point]: P_halo and D = dP_target/d(delta_b) when fractional=1;
// fractional=0 instead returns the absolute halo-model response.
//
// The caller explicitly selects both coefficients and the slope's spectrum:
//   - (47/21, 1/3) with the slope of I11^2 P_lin: the published isotropic
//     halo response;
//   - (17/7, 1/2) with the slope of P_lin: the distinct planar (flat-sky
//     projected) tree-level construction.
void halo_response_cov(
    const int npoint,                // number of independent (k,a) points
    const double growth_coefficient, // constant part of the two-halo response
    const double dilation_coefficient, // coefficient of the supplied log slope
    const int fractional,           // 1 rescales D_halo/P_halo by P_target
    const double* const* inputs,    // six input rows
    double* const* output            // two output rows
  );

// Assemble the five halo contributions to the angle-averaged connected
// non-Gaussian (cNG) trispectrum. pk[2][point] and i11[2][point] refer to
// K,Q. moments uses the five roles listed after halo_moments_cov above;
// tree uses the three rows of tree_averages_cov. All refer to the same
// field, scale factor and (K,Q). No survey factors are added.
//
// terms[5][point], each in length^9, where nh means the four density legs
// occupy n halos:
//   1h      - I04
//   2h(1+3) - 2[P_K I11(K) I13(K,Q,Q) + P_Q I11(Q) I13(K,K,Q)]
//   2h(2+2) - 2 I12^2 AvgP
//   3h      - 4 I12 I11(K) I11(Q) AvgB
//   4h      - [I11(K) I11(Q)]^2 AvgT
void halo_trispectrum_cov(
    const int npoint,                // independent K,Q,a combinations
    const double* const* pk,        // two linear-power rows
    const double* const* i11,       // two one-profile moment rows
    const double* const* moments,   // five pair-moment rows
    const double* const* tree,      // planar P/B/T averages
    double* const* terms             // five separated halo contributions
  );

// Strength of the survey-averaged long-wavelength density at each radial
// node, in the long-mode Limber approximation, from a supplied raw angular
// mask spectrum:
//
//   sigma2[p] = sum_L (2L+1) mask_cl[L] power[p][L]
//               / (area_sr^2 distance[p]^2),
//
// with power[p][L] = P_lin((L+1/2)/f_K[p], a[p]) in length^3. A raw mask
// spectrum has C_0 = area_sr^2/(4 pi); any other normalization stops the
// run with an error.
//
// sigma2[p] has units of length: it multiplies the radial Dirac delta in
// <delta_b(chi) delta_b(chi')> = delta_D(chi-chi') sigma_b^2(chi), so it is
// not the dimensionless variance of a finite-width shell. No radial
// integration weight dchi is included here; the SSC integral applies it.
void ssc_mask_variance_cov(
    const int nnode,                    // radial samples
    const int nmask,                    // mask multipoles L=0,...,nmask-1
    const double area_sr,              // integral of the mask, steradians
    const double* mask_cl,             // raw mask spectrum [nmask]
    const double* distance,            // positive f_K [nnode]
    const double* const* power,        // linear power [nnode][nmask]
    double* sigma2                     // background strength [nnode]
  );

// Functional response Phi[row](chi), defined by the first-order change of
// one measured spectrum, delta C_row = integral dchi Phi[row](chi)
// delta_b(chi). A row is one field pair AB at one multipole ell:
//
//   Phi[row][j] = pair_window[row][j] power_response[row][j]/distance[j]^2
//                 - mean_window[row][j] signal[row].
//
// Rows and units:
//   pair_window    - W_A W_B, length^-2
//   power_response - dimensional D = dP/d(delta_b) at k = (ell+1/2)/f_K,
//                    length^3
//   mean_window    - U_A+U_B, length^-1; zero for a field not divided by
//                    a catalog mean
//   signal         - dimensionless C_AB(ell) of the mean model whose
//                    survey-mean normalization the estimator adopts
//   response       - Phi, length^-1
//
// The caller chooses the matter response and the observed-mean convention.
// Inputs are finite; output is separate, and rows may be padded.
void ssc_shell_response_cov(
    const int nrow,                     // pair/multipole combinations
    const int nnode,                    // common radial samples
    const double* distance,            // positive f_K [nnode]
    const double* signal,              // mean-model C_AB [nrow]
    const double* const* pair_window,  // W_A W_B [nrow][nnode]
    const double* const* mean_window,  // U_A+U_B [nrow][nnode]
    const double* const* power_response, // dP/d(delta_b), length^3
    double* const* response             // Phi [nrow][nnode], length^-1
  );

#ifdef __cplusplus
}
#endif
#endif
