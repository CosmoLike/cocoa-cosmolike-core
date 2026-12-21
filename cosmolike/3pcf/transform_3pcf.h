#ifndef COSMOLIKE_TRANSFORM_3PCF_H
#define COSMOLIKE_TRANSFORM_3PCF_H

#include "physics_grid_3pcf.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct fftlog_workspace_3pcf fftlog_workspace_3pcf;

// This workspace evaluates double-Bessel projection integrals on a
// logarithmic grid:
//
//   F(theta1,theta2) = integral dln(ell1) dln(ell2) f(ell1,ell2)
//                      J_a(ell1*theta1) J_b(ell2*theta2),
//
// where J_a and J_b are cylindrical Bessel functions. The caller fills
// the real grid f once; one forward FFT then serves inverse transforms
// for many order pairs (a,b). The shear three-point transform uses
// these integrals to turn bispectrum multipoles into the multipoles of
// the natural components. transform_3pcf.c derives the 2D-FFTLog
// method.

// Build one workspace. The constructor copies every grid and setting,
// so the caller may free its own arrays afterward.
//
//   - Creation and destruction must stay serial: FFTW planning is not
//     thread safe. The numerical calls below may then run concurrently
//     on distinct worker slices.
//   - ell must be positive, increasing and uniformly spaced in the
//     logarithm, with an even length.
//   - The biases nu1 and nu2 are the power-law tilts that FFTLog divides
//     out of f, one per axis. They must lie strictly inside (0.5,2.5) so
//     that every kernel table entry stays finite.
fftlog_workspace_3pcf* fftlog_create_3pcf(
  int n, // unpadded length on each axis, even
  const double* ell, // [n], logarithmic Fourier grid
  int max_order, // largest absolute cylindrical Bessel order
  int workers, // number of independent scratch slices
  double nu1, // first-axis FFTLog bias (power-law tilt)
  double nu2, // second-axis FFTLog bias
  double xy, // output radii are theta=xy/reversed(ell)
  double dlnt, // logarithmic radial-bin width; zero for point values
  int padding, // zero cells added at each end of both axes
  int window, // 1 tapers the highest Fourier coefficients to damp
              // ringing; 0 keeps the untapered upstream fastnc window
  double window_width // tapered fraction of the half spectrum, [0,1]
);

// Free the workspace and everything it owns. Call serially.
void fftlog_destroy_3pcf(
  fftlog_workspace_3pcf* work // owning workspace, NULL is allowed
);

// Optional: keep only the radial nodes a measurement uses. Call once,
// before any worker runs a transform; inverse results then hold the
// compact [ntheta,ntheta] samples instead of the full grid.
void fftlog_select_3pcf(
  fftlog_workspace_3pcf* work, // workspace, before any execution
  int ntheta, // number of radial nodes the caller keeps
  const int* indices // increasing positions on the unpadded output grid
);

// Returns the worker's private [n,n] input grid. The caller writes
// f(ell1,ell2) there, row-major, before fftlog_forward_3pcf.
double* fftlog_input_3pcf(
  fftlog_workspace_3pcf* work, // owning workspace
  int worker // private slice, 0<=worker<workers
);

// Divide the power-law tilts out of the worker's input and store its
// forward Fourier coefficients in the worker's slice.
void fftlog_forward_3pcf(
  fftlog_workspace_3pcf* work, // workspace whose input the caller filled
  int worker // private slice holding f(ell1,ell2)
);

// Returns a private [n,n] matrix, or [ntheta,ntheta] after selection.
// The next inverse on this worker overwrites it. The forward
// coefficients survive and can serve further Bessel orders.
const double* fftlog_inverse_3pcf(
  fftlog_workspace_3pcf* work, // workspace holding forward coefficients
  int worker, // private slice
  int order1, // nonnegative first Bessel order
  int order2 // nonnegative second Bessel order
);

// G_ML(psi) is the angular coupling function of the multipole transform,
//
//   G_ML(psi) = 4*pi integral_0^pi P_L(cos delta)
//                        cos(2 beta_bar + M delta) d delta.
//
// The transform contracts the bispectrum multipoles b_L with this table:
// G_ML carries every geometric factor that couples the Legendre degree L
// of the bispectrum expansion to the Fourier order M of the real-space
// natural shear components, so the physical bispectrum never re-enters
// the angular integral. The fastnc method paper (Sugiyama, Gomes and
// Jarvis, arXiv:2407.01798) introduces this coupling.
//
// The angles:
//
//   psi       opening angle arctan(ell2/ell1) in [0, pi/2]: an angle
//             that encodes the ratio of the two multipole legs
//   delta     integration angle between the two legs; the Legendre
//             polynomial takes its cosine
//   beta_bar  phase angle between the resultant of the two legs and
//             their bisector
//
// transform_3pcf.c derives the phase and the finite sum that evaluates
// the integral.
//
// The output array has C shape [mmax+1,lmax+1,nquery]. npsi=0 evaluates
// the finite sum exactly at every query. npsi>=2 instead interpolates a
// uniform psi table on [0,pi/2] with npsi nodes linearly, reproducing
// fastnc's tabulation convention; the fastnc default table holds 200
// nodes.
void legendre_coupling_3pcf(
  int lmax, // largest Legendre degree L
  int mmax, // largest nonnegative Fourier order M
  int nquery, // number of opening-angle queries
  const double* psi, // [nquery], opening angles in radians
  int npsi, // zero for exact values, or uniform tabulation length
  double* output // [mmax+1,lmax+1,nquery], caller-owned, nonoverlapping
);

typedef struct transform_plan_3pcf transform_plan_3pcf;

// The plan turns bispectrum multipoles into the four natural
// components of the shear three-point correlation function on a fixed
// triangle grid. The natural components are the complex three-shear
// correlators Gamma_0..Gamma_3 of Schneider & Lombardi
// (arXiv:astro-ph/0207454); the method is the multipole expansion of
// the fastnc paper by Sugiyama, Gomes & Jarvis (arXiv:2407.01798).
//
// The input values b_L(ell1,ell2) are the Legendre coefficients of the
// projected E-mode bispectrum B in mu, the cosine of the angle between
// the two Fourier multipole legs in the convention
// ell3^2 = ell1^2 + ell2^2 - 2*ell1*ell2*mu:
//
//   b_L = (2L+1)/2 integral[-1,1] B(mu) P_L(mu) dmu.
//
// The plan stores geometry only; no model or cosmology value survives
// inside it between calls. In the projection option below, TATT means
// tidal alignment and tidal torquing, an intrinsic-alignment model.
transform_plan_3pcf* transform_create_3pcf(
  int nell, // even Fourier grid length
  const double* ell, // [nell], positive logarithmic grid
  int ntheta, // number of radial bins the transform keeps
  const int* indices, // [ntheta], positions on theta=xy/reversed(ell)
  int nphi, // opening-angle samples
  const double* phi, // [nphi], radians in (0,pi)
  int lmax, // highest Legendre degree
  int mmax, // highest angular Fourier mode
  int workers, // private scratch slices, fixed for the plan's lifetime
  double nu1, // first FFTLog bias (power-law tilt; fftlog_create_3pcf)
  double nu2, // second FFTLog bias
  double xy, // Fourier/radial grid alignment constant
  double dlnt, // radial logarithmic bin width; zero means point samples
  int padding, // zero cells at both ends of the Fourier grid
  int window, // 1 tapers the highest Fourier coefficients;
              // 0 keeps the untapered upstream fastnc window
  double window_width, // tapered fraction of the half spectrum
  int npsi, // angular-coupling grid: any size >= 2 interpolates a
            // uniform psi table (200 matches the upstream fastnc
            // table); 0 evaluates the coupling exactly
  double dphi, // opening-angle bin width: positive averages the
               // x-projected modes over each bin; zero keeps the
               // point values at the angle samples
  int projection, // 0 x projection; 1 the upstream TATT-comparison
                  // centroid phase; 2 its conjugate, as in fastnc's main branch
  int convention, // 0 fastnc component order; 1 TreeCorr order/sign
  int ordered_legs // 1 general b_L: both signs of the angular mode M,
                   // except that nu1 == nu2 with every b_L plane exactly
                   // symmetric under leg exchange (tested on each call)
                   // switches to nonnegative modes, each -M block rebuilt
                   // by a transpose that restores the FFT Nyquist lines;
                   // 0 the fastnc main-branch transpose shortcut, for
                   // b_L symmetric under leg exchange
);

// Free the plan and everything it owns. Call serially.
void transform_destroy_3pcf(
  transform_plan_3pcf* plan // owned plan; NULL is accepted
);

// Natural components Gamma_0..Gamma_3 on every triangle of the plan's
// grid. One call at a time per plan: the call uses the plan's scratch.
void transform_natural_3pcf(
  transform_plan_3pcf* plan, // geometry and private worker scratch
  const double* multipoles, // [lmax+1,nell,nell], real b_L
  double* gamma_real, // [4,ntheta,ntheta,nphi], caller-owned
  double* gamma_imag // same axes as the real part
);

// Real aperture-mass third moments: the natural components contracted
// with the caller's per-triangle weights, one result per filter.
void transform_aperture_3pcf(
  transform_plan_3pcf* plan, // must have centroid projection
  const double* multipoles, // [lmax+1,nell,nell]
  int nfilter, // number of ordered aperture-radius triplets
  const double* weights_real, // [nfilter,4,ntriangle], TreeCorr order
  const double* weights_imag, // matching imaginary weights
  double* output // [nfilter], real aperture third moments
);

// The plan keeps the interpolation geometry and the intermediate b_L
// buffer. Every call refills b_L from the caller's physical grid; a
// grid with different interpolation axes rebuilds the geometry. No
// cosmological value survives inside the plan between calls.
void transform_aperture_grid_3pcf(
  transform_plan_3pcf* plan, // one caller owns its mutable scratch
  const physics_grid_3pcf* grid, // immutable physical table for this call
  int nfilter, // number of aperture filters in the weights
  const double* weights_real, // [filter,4,triangle], TreeCorr order
  const double* weights_imag, // matching imaginary weights
  double* output // [nfilter], real aperture third moments
);

#ifdef __cplusplus
}
#endif
#endif
