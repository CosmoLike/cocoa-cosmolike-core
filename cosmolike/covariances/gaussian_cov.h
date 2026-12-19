#ifndef COSMOLIKE_GAUSSIAN_COV_H
#define COSMOLIKE_GAUSSIAN_COV_H

#ifdef __cplusplus
extern "C" {
#endif

// Real-space estimators. Source ellipticity dispersions are per component.
// The values 0..3 also select the operator row block probe*nbin+bin built
// by gaussian_cov.c, so their order is part of the interface.
enum probe_cov {
  XI_PLUS_COV = 0,  // <gamma_t gamma_t + gamma_x gamma_x>
  XI_MINUS_COV = 1, // <gamma_t gamma_t - gamma_x gamma_x>
  GAMMA_T_COV = 2,  // <delta_g gamma_t>, lens field first
  W_THETA_COV = 3   // <delta_g delta_g>
};

// These are stateless numerical building blocks, not a survey driver.
// See the definitions in gaussian_cov.c for equations and full contracts.
// Arrays use row pointers, compatible with the padded rows of malloc2d
// (basics.h). The caller owns every array and must supply finite spectra
// and kernels.

// Gaussian covariance at each integer ell: the Wick pairings AC*BD + AD*BC
// of signal plus noise, divided by the (2 ell + 1) fsky mode count.
void gaussian_wick_cov(
    const int ell_min,                  // first integer multipole, >= 0
    const int nell,                     // number of consecutive multipoles
    const double fsky,                  // survey area / (4 pi), in (0, 1]
    const double* const* cross_spectra, // [4][nell]: AC, BD, AD, BC signal
    const double* cross_noise,          // [4]: AC, BD, AD, BC white noise
    const int include_noise_noise,      // 0: real-space split; 1: full harmonic
    double* gaussian                    // output [nell], covariance at each ell
  );

// A 2048-multipole tile bounds weighted_left to nleft*2048 doubles
// (about 320 KiB for 20 bins), keeping it near L2 size for any nell.
enum { GAUSSIAN_PROJECT_ELL_TILE_COV = 2048 };

// Bin both measurements: covariance[i][j] =
// sum_ell kernel_left[i][ell] gaussian[ell] kernel_right[j][ell].
void gaussian_project_cov(
    const int nleft,                    // number of rows of the left operator
    const int nright,                   // number of rows of the right operator
    const int nell,                     // shared number of multipoles
    const double* const* kernel_left,   // [nleft][nell], includes normalization
    const double* const* kernel_right,  // [nright][nell], normalized operator
    const double* gaussian,             // [nell], harmonic covariance
    double* const* weighted_left,       // scratch [nleft][min(nell,tile)]
    double* const* covariance           // out: binned Gaussian covariance
                                        // [nleft][nright], overwritten
  );

// Ordered-pair area of a uniform survey without edges, in sr^2:
// area_sr * 2 pi (cos(theta_low) - cos(theta_high)).
double annulus_pair_area_cov(
    const double area_sr,               // survey solid angle, in steradians
    const double theta_low_rad,         // lower separation, in radians
    const double theta_high_rad         // upper separation, in radians
  );

// Pure shot/shape-noise covariance of two estimators in the same angular
// bin, from catalog pairings and the ordered-pair area.
double gaussian_noise_pair_cov(
    const enum probe_cov probe_left,    // estimator of the left block
    const enum probe_cov probe_right,   // estimator of the right block
    const int* fields,                  // [4]: A, B, C, D, global field IDs
    const double* noise_ab,             // [2]: N_A and N_B, nonnegative
    const double pair_area_sr2          // ordered-pair angular area, in sr^2
  );

// Both interfaces call these C assemblers. Rows are caller-owned and may
// have padding; the last physical axis is always contiguous. Output rows
// do not overlap inputs. Wrappers check shapes and finite values first.
// See gaussian_cov.c for the physical sums and parallel work ownership.
// Covariance rows and columns are indexed observable*nbin + bin.
//
// Gaussian, with K the bin-operator rows, p_r the probe of observable r
// and G_rs(ell) the harmonic Wick covariance of observables r and s:
//
//   Cov[(r,i),(s,j)] = sum_ell K_(p_r,i)(ell) G_rs(ell) K_(p_s,j)(ell),
//
// plus exact pair-count pure noise on equal real-space bins. realspace = 1
// selects that real-space split; 0 means Fourier bands, which keep all
// noise in the harmonic sum. fsky = area_sr/(4 pi).
void gaussian_matrix_cov(
    const int nell,                       // consecutive integer multipoles
    const int nfield,                     // lens plus source catalogs
    const int nobs,                       // measured catalog pairs
    const int nbin,                       // angular or Fourier bins
    const int* rows,                      // flat [nobs,3] (probe,A,B)
    const double* const* spectra,         // [nfield*nfield,nell], signal
    const double* const* b_spectra,       // optional BB rows, NULL for E only
    const double* noise,                  // [nfield], white noise powers
    const double* const* kernels,         // [4*nbin,nell], or [nbin,nell]
    const int ell_min,                    // first input multipole
    const double area_sr,                 // common footprint area
    const double* pair_area,              // [nbin] sr^2, NULL for Fourier
    const int realspace,                  // exact real-space pure noise
    double* const* output                 // [nobs*nbin,nobs*nbin]
  );

// Connected (non-Gaussian) term, with W_r = W_A*W_B the radial window of
// observable r and T the matter trispectrum (the connected four-point
// function of the density) already transformed to the angular bins:
//
//   C[(r,i),(s,j)] = sum_node W_r W_s T[p_r*nbin+i][p_s*nbin+j] measure.
//
// T is read only where p_r <= p_s (i <= j if p_r = p_s).
void connected_matrix_cov(
    const int nobs,                       // measured catalog pairs
    const int nbin,                       // bins for each observable
    const int nnode,                      // radial integration nodes
    const int* probes,                    // [nobs], statistic IDs 0..3
    const double* const* pair_window,     // [nobs,nnode], W_A*W_B
    const double* const* projected,       // [(4*nbin)^2,nnode], matter T
    const double* measure,                // [nnode], dchi/(area*f_K^6)
    double* const* output                 // [nobs*nbin,nobs*nbin]
  );

// Stateless geometry builders. The caller owns each padded output row.
// Real-space rows use enum probe_cov: xi+, xi-, gamma_t, w, then bin.
// See gaussian_cov.c for spin conventions, quadrature and mode removal.
//
// kernel[probe*nbin+bin][ell] is (2 ell+1)/(4 pi) times the area average
// over the bin of the probe's Wigner kernel d^ell (d22, d2-2, d20, d00),
// so a binned correlation is sum_ell kernel[row][ell] C_ell. Spin rows are
// zero at ell = 0, 1.
//
// A wide bin is split into panels: nquad counts the Gauss-Legendre (GL)
// nodes of each panel (a supported stored/generated rule), not of the
// whole bin.
void realspace_operator_cov(
    const int nbin,            // number of angular bins
    const double* edges_rad,   // [nbin+1], strictly increasing in [0, pi]
    const int ell_max,         // highest included integer multipole, >= 2
    const int nquad,           // GL nodes per panel; caller refines
    double* const* kernel      // [4*nbin][ell_max+1], overwritten
  );

// Give each integer ell inside a band its normalized (2 ell+1) weight,
// (2 ell+1)/N_band with N_band = (last-first+1)(last+first+1); all
// columns outside that band are zero. Bounds are inclusive absolute
// multipoles, while output column zero corresponds to ell_min.
void bandpower_operator_cov(
    const int nband,           // number of Fourier bands
    const int ell_min,         // first integer multipole of output columns
    const int nell,            // number of consecutive integer multipoles
    const int* first,          // [nband], first included multipole
    const int* last,           // [nband], last included multipole
    double* const* kernel      // [nband][nell], overwritten
  );

// Integrate the two-position survey footprint over each angular annulus:
//
//   pair_area[b] = 8 pi^2 Delta_x,b sum_L C_L^W scalar_kernel[b][L],
//
// in sr^2, with Delta_x,b = cos(theta_low,b) - cos(theta_high,b). A
// full-sky mask gives 8 pi^2 Delta_x,b; gaussian_cov.c has the derivation.
//
// The raw mask has C_0=area_sr^2/(4 pi); keep its monopole and dipole.
// scalar_kernel holds the bin-averaged w rows of realspace_operator_cov,
// including (2L+1)/(4 pi). No density or ellipticity factor is inserted:
// pass pair_area[b] unchanged to gaussian_noise_pair_cov, which supplies
// the catalog and shear-component factors. Inputs stay read-only; the
// caller owns the overwritten output array.
void mask_pair_area_cov(
    const int nbin,                     // number of angular bins
    const int nmask,                    // mask multipoles 0..nmask-1
    const double area_sr,               // integral of the common mask, sr
    const double* edges_rad,            // [nbin+1], increasing in [0, pi]
    const double* mask_cl,              // [nmask], raw mask power spectrum
    const double* const* scalar_kernel, // [nbin][nmask], w-bin operator
    double* pair_area                   // [nbin], ordered-pair area in sr^2
  );

#ifdef __cplusplus
}
#endif
#endif
