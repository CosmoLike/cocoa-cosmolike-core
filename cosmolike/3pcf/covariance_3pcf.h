#ifndef COSMOLIKE_COVARIANCE_3PCF_H
#define COSMOLIKE_COVARIANCE_3PCF_H

#include "threepcf.h"
#include "physics_3pcf.h"

#ifdef __cplusplus
extern "C" {
#endif

// Covariances of aperture-mass statistics and shear correlation
// functions: three generic contractions for filtered scalar fields and
// the physical covariance engine. covariance_3pcf.c owns the
// derivations.
//
// Array conventions shared by every routine:
//
//   - Arrays are flat, contiguous and row-major: the last index changes
//     fastest, so pair[i,j,k] lives at (i*nfield + j)*nr + k.
//   - The caller owns every array and supplies finite inputs, valid
//     lengths, positive dimensions, and an output buffer that overlaps
//     no input. Read-only inputs may share storage.
//   - The pair transform allocates one temporary geometric table and
//     frees it before returning. The contractions keep no state between
//     calls.

// Filtered correlation of two real, statistically isotropic scalar
// fields:
//
//   K_ij(r) = integral dell ell/(2*pi) U_i(ell) U_j(ell) P_ij(ell) J0(ell*r),
//
// with U_i the real circular filter of field i, P_ij the total angular
// power of fields i and j, and J0 the Bessel function of the first kind
// of order zero. Each field label may combine a source bin and a filter.
//
//   - ell [nell]: nonnegative angular wavenumbers; r [nr]: nonnegative
//     separations in radians, so ell*r is dimensionless.
//   - ell_weights [nell]: quadrature weights for dell alone; the code
//     supplies the 1/(2*pi). For a grid uniform in log(ell), put the
//     extra factor ell into these weights.
//   - filters [nfield,nell]: the real, dimensionless U_i.
//   - power [nfield,nfield,nell]: angular power, any noise included once.
//   - out [nfield,nfield,nr]: overwritten for every ordered pair.
//
// The sum imposes no symmetry and checks no convergence; a finite ell
// range gives a finite-range correlation.
void filtered_pair_3pcf(
  int nfield,                  // number of field/filter labels
  int nell,                    // number of multipole quadrature nodes
  int nr,                      // number of separation samples
  const double* ell,           // nonnegative multipoles [nell]
  const double* ell_weights,   // quadrature weights for dell [nell]
  const double* r,             // nonnegative separations, radians [nr]
  const double* filters,       // real Fourier filters [nfield,nell]
  const double* power,         // total angular power [nfield,nfield,nell]
  double* out                  // pair functions [nfield,nfield,nr]
);

// Weighted contraction of the caller's connected responses:
//   out[i,j] = sum_node weights[node] responses[i,node] responses[j,node].
// responses [nrow,nnode] holds the response of each row at each node;
// weights [nnode] is finite and nonnegative. The function overwrites
// out [nrow,nrow] with the symmetric result. The caller places the
// entire physical measure, including any survey area factor, in
// weights. This function does not infer halo profiles, a response
// model, or the other contributions a complete covariance needs.
void connected_gram_3pcf(
  int nrow,                    // number of observable responses
  int nnode,                   // number of shared quadrature nodes
  const double* responses,     // observable responses [nrow,nnode]
  const double* weights,       // nonnegative complete measure [nnode]
  double* out                  // symmetric covariance [nrow,nrow]
);

// Gaussian covariance of spatial averages of raw cubic scalar-map
// products, for real, zero-mean, isotropic Gaussian fields.
//
//   - triplets [nrow,3]: zero-based field indices of each product.
//   - pair [nfield,nfield,nr]: the symmetric K_ij(r).
//   - pair_zero [nfield,nfield]: K_ij(0), given explicitly, so r need
//     not start at zero.
//   - radial_weights [nr]: finite, nonnegative, the full radial
//     quadrature and estimator window measure, e.g. 2*pi*r*dr/area in
//     the large-area approximation. No other area or angular factor is
//     added.
//   - out [nrow,nrow]: overwritten with all 15 positional Wick pairings
//     (six with three cross-pairs, nine with one). Repeated labels keep
//     their multiplicity.
//
// Not covered: a distinct-galaxy catalogue estimator (the sum keeps the
// internal noise self-pairs), connected non-Gaussian terms, and the
// xi-plus/minus cross-covariance.
void gaussian_aperture_covariance_3pcf(
  int nfield,                  // number of field/filter labels
  int nr,                      // number of radial quadrature nodes
  int nrow,                    // number of cubic observable rows
  const int* triplets,         // zero-based field labels [nrow,3]
  const double* pair,          // K_ij(r) [nfield,nfield,nr]
  const double* pair_zero,     // K_ij(0) [nfield,nfield]
  const double* radial_weights, // complete radial/window measure [nr]
  double* out                  // symmetric covariance [nrow,nrow]
);

// Fixed quadrature and observable definitions for the physical
// covariance. Every array is contiguous C order, and the engine borrows
// it for one call without copying it. The matter model supplies the
// redshift nodes, the distances and the source windows.
//
//   - Units: distances in Mpc/h, masses in Msun/h, wavenumbers in h/Mpc,
//     angles in radians.
//   - Each integration-weight array already holds its differential
//     (d(ell), dr, dk, dM or dphi, as its name says) and hides no extra
//     Fourier factor. All node arrays increase.
//   - M200m is the halo mass inside the radius that encloses 200 times
//     the mean matter density.
typedef struct {
  int nell;                       // Fourier radial nodes
  int nwindow;                    // independent low-q survey-window nodes
  int nphi;                       // relative-angle nodes over [0,2*pi]
  int nr;                         // halo-offset and center-separation nodes
  int nprofile;                   // wider halo shear interpolation grid
  int nk;                         // linear-power variance quadrature nodes
  int nmass;                      // halo mass quadrature nodes
  int nfield;                     // ordered (source, aperture radius) labels
  int nrow;                       // requested covariance rows
  int ntheta;                     // separation quadrature nodes per xi row
  const double* ell;              // [nell], positive
  const double* dell;             // [nell], positive dell weights
  const double* window_ell;       // [nwindow], positive survey multipoles
  const double* window_dell;      // [nwindow], positive dq weights
  const double* phi;              // [nphi], relative angles
  const double* dphi;             // [nphi], positive dphi weights
  const double* radius;           // [nr], nonnegative angular radius
  const double* dr;               // [nr], positive dr weights
  const double* profile_radius;   // [nprofile], starts at zero
  const double* k;                // [nk], positive variance quadrature nodes
  const double* dk;               // [nk], positive dk weights
  const double* mass;             // [nmass], positive M200m
  const double* dmass;            // [nmass], positive dM weights
  const int* field_source;        // [nfield], zero-based source bin
  const double* field_radius;     // [nfield], aperture R; 0 for xi legs
  // Row kinds: Map2 and Map3 are the second and third moments of the
  // aperture mass; xi+ and xi- are the binned shear correlations.
  const int* row_kind;            // [nrow]: 0=Map2, 1=Map3, 2=xi+, 3=xi-
  const int* row_fields;          // [nrow,3], field labels; third unused 2pt
  const double* theta;            // [nrow,ntheta], xi separation nodes
  const double* theta_weight;     // [nrow,ntheta], normalized xi-bin weights
  const double* theta_edges;      // optional [nrow,2], exact xi annulus edges
  // nsource is the source-bin count of the physics model the call
  // receives.
  const double* noise;            // [nsource,nsource], white E and B noise
  double area;                    // solid angle, steradians
  int center_window;              // 1=circle, 2=square, with that area
  int large_area;                 // 1 uses large-area short-mode contractions
  int estimator;                  // only 0: full filters and map products
  int ia_model;                   // only 0: pure gravitational lensing
  // NN is the noise-times-noise part of the Gaussian xi covariance.
  int noise_mode;                 // 0=finite-band NN; 1=uniform-area xi NN
  double st_a;                    // Sheth-Tormen a, normally 0.707
  double st_p;                    // Sheth-Tormen p, normally 0.3
  double st_norm;                 // Sheth-Tormen norm, normally 0.3222
  double delta_c;                 // collapse threshold, normally 1.686
  int collapse_model;             // 0=const; 1=delta_c(1+.0123 log10 Om(z))
  int profile_upsample;           // >=1, fine profile intervals per input
  double concentration_a;         // Duffy M200m normalization, normally 10.14
  double concentration_b;         // mass exponent, normally -0.081
  double concentration_c;         // (1+z) exponent, normally -1.01
  double concentration_pivot;     // Msun/h, normally 2e12
  double baryon_strength;         // BiHalofit baryon-transfer parameter
  // Optional copied shared-core variance on these exact halo nodes.
  // With nhalo_z = 0 all pointers stay NULL and the k quadrature remains
  // active. Otherwise every array is required; no interpolation occurs.
  int nhalo_z;                    // redshifts represented by the snapshot
  const double* halo_z;            // [nhalo_z], must match queried redshifts
  const double* halo_mass;         // [nmass], must match mass above
  const double* halo_sigma2;       // [nhalo_z,nmass], total-matter variance
  const double* halo_dlnsigma_dlnm; // [nhalo_z,nmass], d ln sigma/d ln M
  double halo_reference_rho;       // density defining snapshot mass radii
} covariance_input_3pcf;

// Full physical covariance. mean [nrow] excludes the additive noise
// mean of the quadratic rows. terms [6,nrow,nrow] holds, in order:
//
//   0 Gaussian     products of two-point functions
//   1 BB           two connected three-field correlations (two
//                  bispectrum factors), not a shear B mode
//   2 P*T          a two-point function times a connected four-point
//                  function, from the one-halo model
//   3 P*B          a two-point function times a bispectrum
//   4 one-halo     the connected one-halo term
//   5 abundance    the halo-abundance response: the squeezed two-halo
//                  model alone, not a complete super-sample covariance
//                  (SSC) with growth, dilation and tidal parts
//
// The same Fourier and radial rules define every term, so accuracy is
// established by refining each grid the caller passes in. The call
// allocates its workspaces serially and frees them before returning.
void covariance_physical_3pcf(
  const physics_model_3pcf* model, // immutable matter/source model
  const covariance_input_3pcf* input, // physical and numerical definitions
  double* mean,                // out: model mean of each row [nrow]
  double* terms                // out: six covariance terms [6,nrow,nrow]
);

// Build the shared NFW (Navarro-Frenk-White halo profile) transform
// table serially. Python callers run it while they hold the GIL (global
// interpreter lock: only the thread holding it runs Python), before the
// parallel C work starts. A first build inside a parallel region stops
// the process.
void covariance_nfw_warmup_3pcf(void);

// Independent halo-table entry point; the covariance engine calls it
// too. sigma2, dndm, bias and concentration have shape [nz,nmass].
// profile [nz,nmass,nk_profile] holds the normalized truncated-NFW
// transform, with u(k=0) = 1.
void covariance_halos_3pcf(
  const physics_model_3pcf* model, // linear power and cosmology
  const covariance_input_3pcf* input, // k/dk, M/dM and the halo prescription
  int nz,                      // redshift count
  const double* z,             // redshifts [nz]
  int nk_profile,              // profile wavenumber count
  const double* k_profile,     // [nk_profile], nonnegative h/Mpc
  double* sigma2,              // variance [nz,nmass]
  double* dndm,                // abundance [(Mpc/h)^-3 (Msun/h)^-1]
  double* bias,                // dimensionless linear halo bias
  double* concentration,       // M200m concentration [nz,nmass]
  double* profile              // normalized u [nz,nmass,nk_profile]
);

#ifdef __cplusplus
}
#endif
#endif
