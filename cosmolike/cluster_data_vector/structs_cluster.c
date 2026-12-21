#include <stdlib.h>
#include "structs_cluster.h"

// The startup cluster model and accuracy defaults match reset_cluster_struct;
// the reset also clears installed survey tables and renews cache tags.
clusterparams cluster =
{
  .integration_accuracy_cg = 1.0,
  .integration_accuracy_cc = 1.0,
  .integration_accuracy_cs = 1.0,
  .integration_accuracy_n = 1.0,
  .mor_model = CLUSTER_MOR_LOGNORMAL,
  .kernel_mode = CLUSTER_KERNEL_VOLUME,
  .selection_model = CLUSTER_SELECTION_Y6,
  .hmf_alpha_mode = CLUSTER_HMF_ALPHA_FIXED,
  .ytransform = 1,
  .include_ia = CLUSTER_IA_MATCH,
  .magnification = -2.0,
  .mor_pivot_mass = 5.0e14,
  .mor_pivot_1pz = 1.45,
  .m = {1.0e12, 1.0e16},
  .cg_lens_bin = {[0 ... MAX_SIZE_ARRAYS-1] = -1},
  .zdist_table = NULL,
  .area_table = NULL
};

// ============================================================================
// [SECTION] RESET
// ============================================================================
//
// Defaults are the DES Y6 methods-paper model (arXiv 2503.13631): lognormal
// MOR with M_piv = 5e14 Msun/h and 1 + z_piv = 1.45 (eq 19; M_piv is not
// printed in the paper, it is the value of the lighthouse code the DES
// analyses ran -- the README introduces lighthouse), volume-only cluster
// kernel (what DES ran), scale-dependent
// selection bias, the Tinker 2010 mass function at the fixed amplitude
// alpha = 0.368 (what DES ran), Y transform on, NLA-type IA in the 2-halo
// lensing term, C_c = -2 magnification. The mass range [1e12, 1e16] Msun/h
// brackets every halo that can reach lambda_obs >= 20. The reset also frees
// the redshift-distribution and survey-area tables and refreshes all six
// cluster cache tags; call serially outside OpenMP regions.
void reset_cluster_struct(void)
{
  cluster.random_model = cosmolike_next_tag();
  cluster.random_zdist = cosmolike_next_tag();
  cluster.random_mor = cosmolike_next_tag();
  cluster.random_selection = cosmolike_next_tag();
  cluster.random_pairs = cosmolike_next_tag();
  cluster.random_area = cosmolike_next_tag();

  cluster.integration_accuracy_cg = 1.0;
  cluster.integration_accuracy_cc = 1.0;
  cluster.integration_accuracy_cs = 1.0;
  cluster.integration_accuracy_n = 1.0;

  cluster.mor_model = CLUSTER_MOR_LOGNORMAL;
  cluster.kernel_mode = CLUSTER_KERNEL_VOLUME;
  cluster.selection_model = CLUSTER_SELECTION_Y6;
  cluster.hmf_alpha_mode = CLUSTER_HMF_ALPHA_FIXED;
  cluster.ytransform = 1;
  cluster.include_ia = CLUSTER_IA_MATCH;
  cluster.magnification = -2.0;
  cluster.mor_pivot_mass = 5.0e14;
  cluster.mor_pivot_1pz = 1.45;

  cluster.probe[CLUSTER_PROBE_N] = 0;
  cluster.probe[CLUSTER_PROBE_CS] = 0;
  cluster.probe[CLUSTER_PROBE_CC] = 0;
  cluster.probe[CLUSTER_PROBE_CG] = 0;

  cluster.richness_nbin = 0;

  cluster.zdist_nbin = 0;
  cluster.zdist_nz = 0;
  if (NULL != cluster.zdist_table) {
    free(cluster.zdist_table);
    cluster.zdist_table = NULL;
  }
  cluster.zdist_zall[RANGE_MIN] = 0.0;
  cluster.zdist_zall[RANGE_MAX] = 0.0;

  cluster.area_nz = 0;
  if (NULL != cluster.area_table) {
    free(cluster.area_table);
    cluster.area_table = NULL;
  }

  cluster.cs_npowerspectra = 0;
  cluster.cg_npowerspectra = 0;
  cluster.cc_npowerspectra = 0;

  for (int i=0; i<MAX_SIZE_ARRAYS; i++) {
    cluster.richness[RANGE_MIN][i] = 0.0;
    cluster.richness[RANGE_MAX][i] = 0.0;
    cluster.zdist_z[RANGE_MIN][i] = 0.0;
    cluster.zdist_z[RANGE_MAX][i] = 0.0;
    cluster.zbin[RANGE_MIN][i] = 0.0;
    cluster.zbin[RANGE_MAX][i] = 0.0;
    cluster.cg_lens_bin[i] = -1;
    cluster.mor[i] = 0.0;
    cluster.selection[i] = 0.0;
  }

  cluster.m[RANGE_MIN] = 1.0e12;
  cluster.m[RANGE_MAX] = 1.0e16;
}
