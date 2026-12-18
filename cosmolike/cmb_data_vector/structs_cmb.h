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

typedef struct
{
  // ---------------------------------------------------
  // ---------------------------------------------------
  // CACHE VARIABLES
  // ---------------------------------------------------
  // ---------------------------------------------------
  uint64_t random;
  int probe[NCMB_PROBES];
  double integration_accuracy_gk;
  double integration_accuracy_ks;
  double integration_accuracy_kk;
  // ---------------------------------------------------
  // ---------------------------------------------------
  // To be applied on w_xk (real space cross-corr w/ cmb lensing)
  // Why? cross-correlations are measured by projecting the CMB lensing
  // potential into healpix map, then smoothed by a Gaussian beam
  // then cross-correlating with galaxy catalog using TreeCorr.
  // ---------------------------------------------------
  // ---------------------------------------------------
  double fwhm;     // beam fwhm in rad (smoothed by a Gaussian beam)
  int healpixwin_ncls; // Precomputed HealPix window function
  double* healpixwin;
  int lk_wxk[2];   // multipole range [RANGE_MIN, RANGE_MAX] of the w_xk sums
  // ---------------------------------------------------
  // ---------------------------------------------------
  // auto-correlation kk bandpower
  // ---------------------------------------------------
  // ---------------------------------------------------
  int nbp_kk;
  int lbp_kk[2];   // multipole range [RANGE_MIN, RANGE_MAX] of the kk bands
  double alpha_Hartlap_cov_kkkk;
  double* theory_offset_kk;
  double** binning_matrix_kk;
} CMBparams;

extern CMBparams cmb;
void reset_cmb_struct(void);

#ifdef __cplusplus
}
#endif
#endif
