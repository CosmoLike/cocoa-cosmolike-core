#include <stdio.h>
#include "basics.h"
#include "structs.h"
#include "cosmolike/halo_model/halo.h"

#include "log.c/src/log.h"

FPT FPTIA;
FPT FPTbias;
FPT FPTkaiser;
// coverH0 and rho_crit are unit constants, not model parameters: they are
// set here, where the struct is defined, so they hold from program start,
// before any setup runs, and reset_cosmology_struct leaves them alone.
cosmopara cosmology =
{
  .coverH0 = 2997.92458,  // c/H0 in Mpc/h (c = 299792.458 km/s, H0 = 100 h)
  .rho_crit = 7.4775e+21  // 3 H0^2/(8 pi G) in M_sun/h per (c/H0)^3
};
tomopara tomo;
redshiftparams redshift;

nuisanceparams nuisance;
likepara like;
sur survey;

pdeltapara pdeltaparams =
{
  .runmode = "Halofit"
};


lim limits = 
{
  .a_min = 1.0/(1.0 + 40.0),    // a_min (z = 40, needed for CMB lensing)
  .k_cH0 = {2.e-2, 3.e+6},     // k range in units of H0/c
  .LMIN_tab = 20,               // LMIN_tab
  .LMAX_NOLIMBER = 150,         // LMAX_NOLIMBER
  .halo_m = {1.0e+4, 1.0e+17},  // halo.c mass range (M_sun/h)
  .halo_sigma_min = 1.0e-40,     // sigma coverage, not the HOD mass cutoff
  .halo_uks_c = {0.05, 100.0}   // u_KS concentration range (not compiled;
                                //   queries outside are clamped to it)
};

Ntab Ntable;

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
//  RESET STRUCT 
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

void reset_like_struct(void)
{
  like.bias = 0;
  like.Ncl = 0;
  like.Ncos = 0;
  like.Ndata = 0;
  like.lrange[RANGE_MIN] = 0;
  like.lrange[RANGE_MAX] = 0;
  if((like.ell != NULL) == 1)
  {
    free(like.ell);
    like.ell = NULL;
  }
  like.cosmax = 0;
  like.Rmin_bias = 0;
  like.Rmin_shear = 0;
  like.lmax_shear = 0;
  
  like.bias = 0;
  for (int i=0; i<NPROBES; i++) {
    like.probe[i] = 0;
  }
  like.adopt_limber[LIMBER_GG] = 0;
  like.adopt_limber[LIMBER_GS] = 1;
  // halo.c model choices (halo.h macros, all 0): HMF_TINKER_2010,
  // HALO_BIAS_TINKER_2010, CONCENTRATION_BHATTACHARYA_2013,
  // HALO_PROFILE_NFW - set explicitly so the
  // defaults are deliberate
  like.halo_model[0] = 0;
  like.halo_model[1] = 0;
  like.halo_model[2] = 0;
  like.halo_model[3] = 0;
  // the compiled default of every bias term: code 0, one free amplitude
  // per lens bin (init_bias)
  for (int i=0; i<MAX_SIZE_ARRAYS; i++) {
    like.galaxy_bias_model[i] = 0;
  }
}

void reset_cosmology_struct(void)
{
  // coverH0 and rho_crit keep the values of the definition above
  cosmology.MGSigma = 0.0;
  cosmology.MGmu = 0.0;
  cosmology.Omega_b = 0.0;
  cosmology.Omega_m = 0.0;
  cosmology.Omega_v = 0.0;
  cosmology.h0 = 0.0;
  cosmology.Omega_nu = 0.0;
  cosmology.random = 0.0;
  cosmology.sigma_8 = 0.0;
  cosmology.lnP_nk = 0;
  cosmology.lnP_nz = 0;
  // the struct owns these tables (one malloc block each): free them
  // before dropping the pointers, or every initial_setup of a process
  // that builds several models leaks the previous model's tables.
  // free(NULL) is a no-op, so an empty struct passes through unchanged.
  free(cosmology.lnP);
  cosmology.lnP = NULL;
  cosmology.lnPL_nk = 0;
  cosmology.lnPL_nz = 0;
  free(cosmology.lnPL);
  cosmology.lnPL = NULL;
  // the P_cb table belongs to the lnPL table it was installed with
  // (structs.h), so it goes with it; free(NULL) is a no-op on the
  // first call (the global struct starts zeroed)
  free(cosmology.lnPL_cb);
  cosmology.lnPL_cb = NULL;
  cosmology.chi_nz = 0;
  free(cosmology.chi);
  cosmology.chi = NULL;
  // the bucket index belongs to the chi table (structs.h)
  free(cosmology.chi_bucket);
  cosmology.chi_bucket = NULL;
  cosmology.chi_nbucket = 0;
  cosmology.G_nz = 0;
  free(cosmology.G);
  cosmology.G = NULL;
}

void reset_tomo_struct(void)
{
  tomo.shear_Npowerspectra = 0;
  tomo.clustering_Npowerspectra = 0;
  tomo.ggl_Npowerspectra = 0;
  if (tomo.ggl_exclude != NULL) {
    free(tomo.ggl_exclude);
    tomo.ggl_exclude = NULL;
  }
  tomo.N_ggl_exclude = 0;
  tomo.random_ggl = 0;
}

void reset_redshift_struct(void)
{
  redshift.random_shear = 0.0;
  redshift.random_clustering = 0.0;

  redshift.shear_nbin = 0;
  redshift.shear_photoz = 0;
  if (redshift.shear_zdist_table != NULL) {
    free(redshift.shear_zdist_table);
    redshift.shear_zdist_table = NULL;
  }
  redshift.shear_zdist_table_nbin = 0;
  redshift.shear_nzbins = 0;
  redshift.shear_zdist_zall[RANGE_MIN] = 0.0;
  redshift.shear_zdist_zall[RANGE_MAX] = 0.0;

  redshift.clustering_nbin = 0;
  redshift.clustering_nzbins = 0;
  if (redshift.clustering_zdist_table != NULL) {
    free(redshift.clustering_zdist_table);
    redshift.clustering_zdist_table = NULL;
  }
  redshift.clustering_zdist_table_nbin = 0;
  redshift.clustering_photoz = 0;
  redshift.clustering_zdist_zall[RANGE_MIN] = 0.0;
  redshift.clustering_zdist_zall[RANGE_MAX] = 0.0;

  for (int i=0; i<MAX_SIZE_ARRAYS; i++) {
    redshift.shear_zdist_z[RANGE_MIN][i] = 0.0;
    redshift.shear_zdist_z[RANGE_MAX][i] = 0.0; 
    redshift.clustering_zdist_z[RANGE_MIN][i] = 0.0;
    redshift.clustering_zdist_z[RANGE_MAX][i] = 0.0;
    redshift.clustering_zdist_z[ZDIST_MEAN][i] = 0.0;
  }
}

void reset_survey_struct(void)
{
  survey.area = 0.0;
  survey.n_gal = 0.0;
  survey.sigma_e = 0.0;
  // 2.90888208665721580e-4 = pi/(180*60), one arcminute in radians:
  // 3600 arcmin^2 per deg^2 times its square converts deg^2 to radian^2,
  // and its inverse square converts per-arcmin^2 to per-radian^2
  survey.area_conversion_factor =
    60.0 * 60.0 * 2.90888208665721580e-4 * 2.90888208665721580e-4;
  survey.n_gal_conversion_factor =
    1.0 / 2.90888208665721580e-4 / 2.90888208665721580e-4;
  survey.n_lens = 0.0;
  survey.m_lim = 0.0;
  sprintf(survey.name, "%s", "");
}

void reset_pdeltaparams_struct(void)
{
  sprintf(pdeltaparams.runmode, "%s", "Halofit");
}

void reset_nuisance_struct(void)
{
  // cache keys back to 0; the setters draw nonzero keys (RandomNumber)
  nuisance.random_ia = 0.0;
  nuisance.random_ia_halo = 0.0;
  nuisance.random_photoz_shear = 0.0;
  nuisance.random_photoz_clustering = 0.0;
  nuisance.random_galaxy_bias = 0.0;
  nuisance.random_gas = 0.0;

  // every nuisance parameter to 0, except the photo-z stretches
  // photoz[sample][1][bin], which start at 1 (no stretch)
  for (int i=0; i<MAX_SIZE_ARRAYS; i++) {
    nuisance.shear_calibration_m[i] = 0.0;
    nuisance.gc[i] = 0.0;
    nuisance.gas[i] = 0.0;
    nuisance.ia_halo[i] = 0.0;
    nuisance.ia_red[i] = 0.0;
    nuisance.ia_hod[i] = 0.0;
    for (int j=0; j<MAX_SIZE_ARRAYS; j++) {
      nuisance.ia[i][j] = 0.0;
      nuisance.ia[i][j] = 0.0;
      nuisance.ia[i][j] = 0.0;
      nuisance.gb[i][j] = 0.0;
      nuisance.hod[i][j] = 0.0;
      for (int k=0; k<MAX_SIZE_ARRAYS; k++) {
        if (j==1) {
          nuisance.photoz[i][j][k] = 1.0;
        } // photo-z stretch params
        else {
          nuisance.photoz[i][j][k] = 0.0;
        }
      }
    }
  }

  // IA defaults: no IA (nuisance.IA = NO_IA), the NLA model, the C
  // FAST-PT path, and the NLA normalization C_1 rho_crit = 0.01389
  // (Bridle & King 2007: C_1 = 5e-14 (h^2 M_sun/Mpc^3)^-1 and
  // rho_crit = 2.775e11 h^2 M_sun/Mpc^3 give 0.0139)
  nuisance.oneplusz0_ia = 0.0;
  nuisance.c1rhocrit_ia = 0.01389;
  nuisance.IA = 0;
  nuisance.IA_MODEL = 0;
  nuisance.IA_code = 0; // 0 = CFASTPT; 1 = PyFASTPT
}


void reset_Ntable_struct(void)
{ // Table-size defaults. Sizes on hot SIMD/OpenMP grids are multiples
  // of 8 (cache line, AVX2 width, common 4/8-thread teams); refinement
  // factors and physical counts need not be.
  Ntable.LMAX     = 100000;
  Ntable.random   = 0.0;
  Ntable.N_a      = 256;   // N_a       
  Ntable.N_a_refinement = 1; // init_lensing_efficiency_refinement
  Ntable.N_k_lin  = 512;   // N_k_lin
  Ntable.N_k_nlin = 512;   // N_k_nlin
  Ntable.N_ell[NODES_DENSE]    = 512;   // N_ell
  Ntable.N_ell[NODES_COARSE] = 192; // ss/gs table coarse grid; 0 = exact
  // Ntheta: number of real-space angular bins (init_binning_real_space
  // sets it); cosmo2D.c's real-space projections and set_bin_average in
  // basics.c read it
  Ntable.Ntheta   = 256;
  Ntable.N_M[NODES_DENSE]      = 1024;  // N_M, M = mass (Halo Model)
  // N_M[NODES_COARSE]: no table reads this slot (structs.h); the FFTLog
  // variance of cosmo3D.c fills every N_M[NODES_DENSE] node itself
  Ntable.N_M[NODES_COARSE] = 192;
  Ntable.halo_uks_n[UKS_N_LNC] = 40; // u_KS coarse ln c nodes (not compiled)
  Ntable.halo_uks_n[UKS_N_LNZ] = 64; // u_KS coarse ln z nodes (not compiled)
  Ntable.halo_nfw_n = 131072; // u_nfw_c exact dense ln t nodes (halo.c)
  Ntable.halo_spline_pad = 6; // halo.c coarse spline padding nodes
  Ntable.halo_uks_m[UKS_M_LNC2D] = 12;     // u_KS dense refinement: ln c (2D)
  Ntable.halo_uks_m[UKS_M_W] = 32;         // u_KS dense refinement: w
  Ntable.halo_uks_m[UKS_M_LNZ] = 16;       // u_KS dense refinement: ln z
  Ntable.halo_uks_m[UKS_M_LNY] = 115;      // u_KS dense refinement: ln y
  Ntable.halo_uks_m[UKS_M_LNC1D] = 70;     // u_KS dense refinement: ln c (1D)
  // tinker_alpha table of HMF_TINKER_2010: exact (coarse) and dense aa
  // nodes
  Ntable.halo_hmf_n[NODES_COARSE][HMF_TINKER_2010] = 128;
  Ntable.halo_hmf_n[NODES_DENSE][HMF_TINKER_2010] = 4096;
  Ntable.halo_nm = 64;       // spectra mass nodes at hdi 0: a measured
                             // chi2 convergence ladder sets the floor 64
  Ntable.halo_nk_step = 4;   // p_gm/p_gg coarse ln k step at hdi 0
  Ntable.halo_na_lens = 51;  // p_gm/p_gg a nodes per lens bin
  Ntable.halo_ia_lmax = 6;   // halo IA multipoles: F21's l <= 6
  Ntable.halo_ia_na = 51;    // halo IA a nodes over the source range
  // Gaussian-window variance tables (cosmo3D.c): dense lnR and a node
  // counts and the per-row inverse-table density
  Ntable.sigma_gauss_nr = 256;   // sigma_G^2/slope lnR nodes
  Ntable.sigma_gauss_na = 256;   // sigma_G^2/slope a rows
  Ntable.sigma_gauss_ninv = 256; // inverse-table nodes per a row
  Ntable.NL_Nchi  = 512;   // Cosmo2D - NL = NonLimber (NL_Nchi)
  Ntable.NL_Nchi_boost = 1.0; // init_nonlimber_accuracy_boost
  Ntable.NL_zmax = 4.0; // init_nonlimber_zmax; independent of sampling boosts
  // the early-exit tolerances of the non-Limber real-space C_l
  // (init_nonlimber_tolerance; the reasons for the two values are in
  // w_gg_tomo and w_gammat_tomo of cosmo2D.c)
  Ntable.NL_tol_gg = 0.002;
  Ntable.NL_tol_gs = 0.01;
  Ntable.accuracy_boost = 1.0; // init_accuracy_boost
  Ntable.high_def_integration = 0;
  // per-probe quadrature multipliers (init_accuracy_boost): 1 keeps the
  // order of the high_def_integration ladder
  Ntable.integration_accuracy_ss = 1.0;
  Ntable.integration_accuracy_gs = 1.0;
  Ntable.integration_accuracy_gg = 1.0;
  Ntable.FPTboost=0;
  Ntable.FPT_refinement = 1; // init_fastpt_refinement
  Ntable.dCX_dlnk_nlnk[NODES_DENSE] = 256;
  Ntable.dCX_dlnk_k[RANGE_MIN] = 1.e-5;
  Ntable.dCX_dlnk_k[RANGE_MAX] = 1.e2;
  // coarse exact ln k nodes of the dC_X/dlnk tables, half the dense
  // grid, bicubic upsampled to it (structs.h); 0 = exact on every node
  Ntable.dCX_dlnk_nlnk[NODES_COARSE] = 128;
  Ntable.nz_fine_sampling_factor = 5; // n(z) fine-sampling (uniform grid)
  Ntable.photoz_histogram_akima = 0; // 0: midpoint, 1: histogram + Akima
  // The preparation factor selects a model, independently of accuracy.
  Ntable.photoz_histogram_akima_factor = 3;
  Ntable.photoz_interpolation_type = 0; // 0: cspline, 1: linear, 2+: steffen
  Ntable.photoz_zmid_convention = 0;    // 0: z column = Z_LOW (left
                                        // edges); 1: Z_MID (points)
  // C-FAST-PT convolution grid / output grid. 0.5 is converged: an
  // lsst_y1 scan measured delta^T C^-1 delta <= 1e-9 vs the single-grid
  // path for values down to 0.27, and 1.0 recovers that path exactly
  Ntable.FPT_internal_accuracy_boost = 0.5;
}

// the model switches declared in structs.h, at their defaults
// (reset_cosmo2D_switches below restores the same values)
int include_HOD_GX = 0; // 0 or 1
int include_halo_IA = 0; // 0 or 1
int use_lowrank_DD_GG = 0;    // 0 or 1
int lowrank_DD_GG_nrank = 5;  // 1..16
int lowrank_DD_GG_lmax = 150; // 32..Ntable.LMAX
int use_nonlinear_kaiser_GG = 0; // 0 or 1

gg_kwinpara gg_kwin = {0};


// the measured cross pairs (set_gg_cross_pairs): bin indices with
// pair_i < pair_j, in the data-vector's gg-cross block order
int gg_cross_npairs = 0;
int gg_cross_i[GG_CROSS_MAX_PAIRS];
int gg_cross_j[GG_CROSS_MAX_PAIRS];

int get_include_HOD_GX(void)
{
  return include_HOD_GX;
}

int get_include_halo_IA(void)
{
  return include_halo_IA;
}

int get_use_lowrank_DD_GG(void)
{
  return use_lowrank_DD_GG;
}

int get_lowrank_DD_GG_nrank(void)
{
  return lowrank_DD_GG_nrank;
}

int get_lowrank_DD_GG_lmax(void)
{
  return lowrank_DD_GG_lmax;
}

int get_use_nonlinear_kaiser_GG(void)
{
  return use_nonlinear_kaiser_GG;
}

int get_gg_cross_npairs(void)
{
  return gg_cross_npairs;
}

const int* get_gg_cross_bins_i(void)
{
  return gg_cross_i;
}

const int* get_gg_cross_bins_j(void)
{
  return gg_cross_j;
}

void reset_gg_kwin_struct(void)
{
  const uint64_t nonce = gg_kwin.nonce + 1;
  free(gg_kwin.Kpair);
  gg_kwin = (gg_kwinpara){0};
  gg_kwin.nonce = nonce;
}

void reset_gg_cross_pairs(void)
{
  gg_cross_npairs = 0;
  for (int i=0; i<GG_CROSS_MAX_PAIRS; i++) {
    gg_cross_i[i] = 0;
    gg_cross_j[i] = 0;
  }
}

void reset_cosmo2D_switches(void)
{
  include_HOD_GX = 0;
  include_halo_IA = 0;
  use_lowrank_DD_GG = 0;
  lowrank_DD_GG_nrank = 5;
  lowrank_DD_GG_lmax = 150;
  use_nonlinear_kaiser_GG = 0;
}
