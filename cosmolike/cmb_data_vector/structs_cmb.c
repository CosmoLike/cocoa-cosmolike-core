#include <stdlib.h>
#include "cosmolike/cmb_data_vector/structs_cmb.h"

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

void reset_cmb_struct(void)
{
  cmb.random = 0;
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
  if (cmb.healpixwin != NULL) {
    free(cmb.healpixwin);
    cmb.healpixwin = NULL;
  }
  cmb.alpha_Hartlap_cov_kkkk = 1.0;
  cmb.nbp_kk = 0;
  cmb.lbp_kk[RANGE_MIN] = 0;
  cmb.lbp_kk[RANGE_MAX] = 0;
  if (cmb.theory_offset_kk != NULL) {
    free(cmb.theory_offset_kk);
    cmb.theory_offset_kk = NULL;
  }
  if (cmb.binning_matrix_kk != NULL) {
    free(cmb.binning_matrix_kk);
    cmb.binning_matrix_kk = NULL;
  }
}
