#ifndef COSMOLIKE_CLUSTER_COV_H
#define COSMOLIKE_CLUSTER_COV_H

#include "spectra_cov.h"

#ifdef __cplusplus
extern "C" {
#endif

// Convert selected comoving abundances into counts per radial distance.
// For observed bin i and radial node j, with shell volume per unit
// distance Omega_s f_K^2 (area_sr times distance[j] squared):
//
//   shell[i][j]    = dN_i/dchi = Omega_s f_K^2 n_i,
//   response[i][j] = Phi_i = Omega_s f_K^2 B_i,
//
// where n_i = density[i][j] and B_i = density_response[i][j] =
// dn_i/d(delta_b), the response to a background overdensity delta_b used
// by the super-sample covariance (SSC). Both already include the redshift
// selection.
//
// Units: n_i and B_i in L^-3, distance in L, both outputs in L^-1. No
// dchi integration weight or catalog-mean normalization is included. The
// output rows are caller-owned and disjoint from all input rows.
void counts_shell_cluster_cov(
    const int ncount,                       // observed count bins
    const int nnode,                        // common radial nodes
    const double area_sr,                  // angular survey area
    const double* distance,                // f_K at each node
    const double* const* density,          // selected abundance
    const double* const* density_response, // d(abundance)/d(delta_b)
    double* const* shell,                   // dN/dchi
    double* const* response                 // d(dN/dchi)/d(delta_b)
  );

// Sample the initialized lognormal richness model on supplied mass nodes:
//
//   weight  = dlnM (dn/dlnM) P(richness bin|M,z), one probability factor,
//   bias    = linear halo bias b_h(M,a),
//   profile = (M/rho_m) u_NFW(k|M), with u_NFW the normalized Fourier
//             transform of the Navarro-Frenk-White (NFW) halo profile.
//
// The caller validates sizes, domains and initialized massless/NFW state,
// including the Tinker et al. (2010) mass function (HMF_TINKER_2010)
// that the fixed-alpha mode assumes. k[state][mode] uses inverse c/H0;
// lnm is ln(M/[Msun/h]); dlnm > 0.
//
// Outputs own disjoint storage. All calls enter serially, outside OpenMP.
// No radial/photo-z selection or catalog normalization is included.
void halo_samples_cluster_cov(
    const int na,                      // independent scale factors
    const double* a,                   // scale factors [na]
    const int nk,                      // wavenumbers per scale factor
    const double* const* k,            // wavenumbers [na][nk]
    const int nmass,                   // supplied mass nodes
    const double* lnm,                 // logarithmic masses [nmass]
    const double* dlnm,                // quadrature weights [nmass]
    double** const* weight,            // selected dn [na][richness][mass]
    double* const* bias,               // linear bias [na][mass]
    double** const* profile            // (M/rho_m)u [na][nk][mass]
  );

// Selected halo mass integrals on caller-supplied quadrature nodes.
// weight[a][selection][mass] includes dlnM, dn/dlnM and a single factor
// of the probability of membership in an observed category, in L^-3.
// profile[a][k][mass] is (M/rho)*u(k|M), in L^3; bias[a][mass] is the
// linear halo bias.
//
// Arrays are finite; weight >= 0. Output rows do not overlap any input.
// No mass-function choice, normalization or angular projection is added.
//
// Outputs, with row = a*nselection + selection:
//
//   density[2][row]   = integral dn S, integral dn S b, both in L^-3
//   single[2][row][k] = J01, J11, both dimensionless
//   pair[3][row][p]   = J02(K,Q), J03(K,K,Q), J03(K,Q,Q), in L^3, L^6, L^6
//
// p follows (0,0),(0,1),...,(1,1),... in the upper triangle of k. The
// moments are
//
//   J_beta_mu = integral dn S b_beta product(profile),  b_0 = 1, b_1 = b,
//
// with mu profile factors in the product.
//
// A halo carries one label, so its indicator obeys I^2 = I: a same-halo
// moment contains S once, and two exclusive bins share no halo.
// Multiplying two selection probabilities is not the moment of a shared
// halo assigned to exclusive observed bins. The header of
// moments_cluster_cov in cluster_cov.c derives these rules.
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
  );

// Project every cluster-base and cluster-cluster pair, including pairs
// absent from the measured vector. This supplied-table boundary reads no
// global state. The detailed physical model is in cluster_cov.c.
// Distances use one unit L; windows use L^-1 and power/profile use L^3.
// Inputs and writable output must occupy disjoint memory.
void limber_cluster_cov(
    const int nell,                   // multipole count
    const double* ell,                // [nell], finite ell >= 2
    const int nnode,                  // common radial-node count
    const double* distance,           // [nnode], positive f_K
    const double* dchi,               // [nnode], positive radial weights
    const int nbase,                  // galaxy plus source fields
    const int nlens,                  // leading galaxy fields in base
    const double* const* base,        // [nbase][nnode], biased galaxy/lens
    const int ncluster,               // observed cluster categories
    const double* const* window,      // [ncluster][nnode], normalized q_c
    const double* const* bias,        // [ncluster][nnode], cluster bias
    const double* const* power,       // [nell][nnode], nonlinear matter P
    const double* const* const* p1h,  // [nrichness][nell][nnode], P_cm^1h
    const int* richness,              // [ncluster], profile-row indices
    double* const* spectra            // [npair][nell], see ordering below
  );

// First ncluster*nbase rows: cluster-major (cluster,base) pairs.
// Remaining ncluster*(ncluster+1)/2 rows: cluster upper triangle,
// (0,0),(0,1),...,(1,1),... . No catalog noise is included.

// Fill only cluster rows of a caller-owned C-order joint spectrum
// [nell][nfield][nfield], with fields galaxy, cluster, source. The
// caller validates shapes, scalars, finite inputs, ownership, and
// output non-aliasing. This routine warms the lazy model readers
// serially, then prepares P_NL and P_cm^1h in bounded multipole tiles.
// It reuses limber_cluster_cov, preserving its pair and radial sum order.
// The caller owns result; base-base entries are left untouched.
void cluster_all_pairs_cov(
    int nell,                // number of multipoles
    const double* ell,       // multipoles [nell], each at least 2
    int nnode,               // radial quadrature nodes
    const double* a,         // scale factors [nnode]
    const double* distance,  // comoving distances [nnode] in c/H0
    const double* dchi,      // radial weights [nnode] in c/H0
    int nbase,               // galaxy and shear fields together
    int nlens,               // galaxy fields at the start of base
    const double* base,      // galaxy and shear windows [nbase,nnode]
    int ncluster,            // cluster fields across all bins
    const double* window,    // cluster windows [ncluster,nnode]
    const double* bias,      // cluster biases [ncluster,nnode]
    int nrichness,           // available richness profiles
    const int* richness,     // profile index for each cluster field
    double* result           // joint spectra [nell,nfield,nfield]
  );

// The non-Limber correction of the joint cluster forecast, for every pair
// of the fields lenses, selected clusters (cluster redshift bin major,
// richness bin minor) and sources, at l = 2..lmax:
//
//   correction[p][l-2] = exact[p] - matched[p]
//
// of nonlimber_pairs_cov (spectra_cov.h), with the clusters as density
// fields of window q_c b_c and, with include_rsd, the Kaiser term (the
// linear redshift-space distortion) on every lens and cluster.
//
// Rows of two sources are zero: shear-shear stays Limber, as in
// apply_nonlimber_cov. The caller adds the rows to its nonlinear Limber
// spectra of the same fields and windows
// (cosmolike_notebook_utils.covariance.forecast_cluster.all_pairs_spectra).
//
// radial is the galaxy/source quadrature snapshot of radial_inputs_cov
// without IA (intrinsic alignment), built from a_edges with
// amin = a_edges[0] and nwindow. The cluster model must be initialized
// without magnification; the cosmology must be flat with massless
// neutrinos. Call outside OpenMP regions.
void cluster_nonlimber_cov(
    const struct radial_cov* radial, // galaxy/source quadrature snapshot
    const double amin,               // far boundary, a_edges[0] of radial
    const int nwindow,               // efficiency samples used for radial
    const int include_rsd,           // 1 adds the Kaiser term, 0 omits it
    const int lmax,                  // last corrected integer multipole
    const int nchi,                  // log-distance samples, 2^n+1 >= 65
    const double chi_min,            // positive near distance in c/H0
    double* const* correction        // [joint triangular pair][lmax-1]
  );

#ifdef __cplusplus
}
#endif
#endif
