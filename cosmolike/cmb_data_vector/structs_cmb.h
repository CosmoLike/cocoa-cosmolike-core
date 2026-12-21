#ifndef COSMOLIKE_STRUCTS_CMB_H
#define COSMOLIKE_STRUCTS_CMB_H
#include "cosmolike/structs.h"
#ifdef __cplusplus
extern "C" {
#endif

#define CMB_PROBE_GK 0
#define CMB_PROBE_KS 1
#define CMB_PROBE_KK 2
#define NCMB_PROBES 3

// ---------------------------------------------------------------------------
// CMB lensing model and measurement configuration (stored in cmb).
//
// The gk, ks and kk spectra use the same background cosmology and power
// spectra as other two-point probes. This struct supplies their separate
// quadrature accuracy factors, the beam and pixel-window filters for
// real-space cross-correlations, and the auto-spectrum band-power
// binning and theory offsets. cmb.random tags CMB-specific settings.
// ---------------------------------------------------------------------------
typedef struct
{
  // ---------------------------------------------------
  // ---------------------------------------------------
  // CACHE VARIABLES
  // ---------------------------------------------------
  // ---------------------------------------------------
  // cache key of the CMB settings: init_cmb_cross_correlation and
  // init_cmb_auto_bandpower store a new value, and the real-space tables
  // that apply the beam and pixel filter (w_gk, w_ks and the w_ks
  // scale-cut responses) refill when it changes; reset_cmb_struct
  // assigns a new key
  uint64_t random;

  // 1 = probe on, 0 = off, indexed by CMB_PROBE_GK, CMB_PROBE_KS and
  // CMB_PROBE_KK (init_probes_cmb sets them)
  int probe[NCMB_PROBES];

  // node-count factors (finite, > 0; default 1) of the Gauss-Legendre
  // rules of the gk, ks and kk Limber quadratures: each multiplies the
  // base order of the Ntable.high_def_integration ladder
  double integration_accuracy_gk;
  double integration_accuracy_ks;
  double integration_accuracy_kk;
  // ---------------------------------------------------
  // ---------------------------------------------------
  // Settings of the real-space cross-correlations w_xk (x = galaxy
  // density g or shear s, k = CMB lensing convergence kappa).
  //
  // Why a beam and a pixel window: the measurement projects the CMB
  // lensing potential onto a HEALPix map, smooths it with a Gaussian
  // beam and cross-correlates it with the galaxy catalog (TreeCorr).
  // ---------------------------------------------------
  // ---------------------------------------------------
  double fwhm;          // beam FWHM in rad (>= 0; 0 = no smoothing)
  int healpixwin_ncls;  // entries of healpixwin (0 = no window loaded)
  double* healpixwin;   // HEALPix pixel window w_l, dimensionless,
                        // indexed by multipole l = 0..healpixwin_ncls-1
  int lk_wxk[2];        // multipole range [RANGE_MIN, RANGE_MAX] of the
                        // w_xk sums (RANGE_MIN may be 0)
  // ---------------------------------------------------
  // ---------------------------------------------------
  // auto-correlation kk bandpower
  // ---------------------------------------------------
  // ---------------------------------------------------
  int nbp_kk;           // number of kk band powers (0 = no bands)
  int lbp_kk[2];        // multipole range [RANGE_MIN, RANGE_MAX] of the kk
                        // bands (RANGE_MIN > 0 once bands are loaded)
  double alpha_Hartlap_cov_kkkk;  // Hartlap factor alpha (> 0; default 1):
                                  // IP::set_inv_cov divides the kkkk
                                  // covariance block by it
  double* theory_offset_kk;       // [nbp_kk] per-band offset subtracted
                                  // from the binned theory
  double** binning_matrix_kk;     // [nbp_kk][lmax - lmin + 1] band weights
                                  // of C_kk(l), column j = multipole lmin + j
} CMBparams;

extern CMBparams cmb;
// Restore the unit quadrature factors and unset probe/filter/binning
// defaults. Free the pixel window, theory offsets and band-power matrix,
// renew cmb.random, and call serially outside OpenMP regions.
void reset_cmb_struct(void);

#ifdef __cplusplus
}
#endif
#endif
