#include <stdlib.h>
#include "cosmolike/cmb_data_vector/structs_cmb.h"

// The CMB-lensing settings (CMBparams, see structs_cmb.h) and their reset.
//
// - The initializer below and reset_cmb_struct give the same defaults:
//   every probe off, unit integration-accuracy factors, zero beam width
//   and w_xk multipole range, no pixel window, no kk bands and a Hartlap
//   factor of 1.
// - reset_cmb_struct also frees the window, band matrix and offset
//   arrays and refreshes the cache key cmb.random.
// - The C++ front end (cmb_data_vector/generic_interface_cmb.cpp) fills
//   the struct; reset_cmb there calls reset_cmb_struct.
CMBparams cmb =
{
  .random = 0,
  .probe = {0, 0, 0},
  .integration_accuracy_gk = 1.0,
  .integration_accuracy_ks = 1.0,
  .integration_accuracy_kk = 1.0,
  .fwhm = 0.0,
  .healpixwin_ncls = 0,
  .healpixwin = NULL,
  .lk_wxk = {0, 0},
  .alpha_Hartlap_cov_kkkk = 1.0,
  .nbp_kk = 0,
  .lbp_kk = {0, 0},
  .binning_matrix_kk = NULL,
  .theory_offset_kk = NULL
};

// ---------------------------------------------------------------------------
// Restore the CMB measurement and numerical defaults for a new setup.
//
// Disable all three probes, restore unit quadrature factors, and clear
// the multipole ranges and beam. Free the owned HEALPix window, band-power
// matrix and theory offsets and reset the covariance correction to one.
// Renew cmb.random so dependent cached filters and predictions can
// refresh. Call serially outside OpenMP regions.
// ---------------------------------------------------------------------------
void reset_cmb_struct(void)
{
  cmb.random = cosmolike_next_tag();
  cmb.probe[CMB_PROBE_GK] = 0;
  cmb.probe[CMB_PROBE_KS] = 0;
  cmb.probe[CMB_PROBE_KK] = 0;
  cmb.integration_accuracy_gk = 1.0;
  cmb.integration_accuracy_ks = 1.0;
  cmb.integration_accuracy_kk = 1.0;
  cmb.fwhm = 0.0;
  cmb.healpixwin_ncls = 0;
  cmb.lk_wxk[RANGE_MIN] = 0;
  cmb.lk_wxk[RANGE_MAX] = 0;
  if (NULL != cmb.healpixwin) {
    free(cmb.healpixwin);
    cmb.healpixwin = NULL;
  }
  cmb.alpha_Hartlap_cov_kkkk = 1.0;
  cmb.nbp_kk = 0;
  cmb.lbp_kk[RANGE_MIN] = 0;
  cmb.lbp_kk[RANGE_MAX] = 0;
  if (NULL != cmb.theory_offset_kk) {
    free(cmb.theory_offset_kk);
    cmb.theory_offset_kk = NULL;
  }
  if (NULL != cmb.binning_matrix_kk) {
    free(cmb.binning_matrix_kk);
    cmb.binning_matrix_kk = NULL;
  }
}
