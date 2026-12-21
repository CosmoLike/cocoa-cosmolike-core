#include <stdio.h>
#include <stdlib.h>
#ifdef _OPENMP
#include <omp.h>
#endif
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
  .runmode = "Halofit",
  .dispatch_type = -1
};


// The same limits apply at process start and on every full reset.
// z = 40 covers CMB lensing. The FFTLog extension in h/Mpc supports
// both smoothing windows, including the low-mass covariance tail.
#define DEFAULT_LIMITS {                  \
  .a_min = 1.0/(1.0 + 40.0),              \
  .k_cH0 = {2.e-2, 3.e+6},                \
  .halo_m = {1.0e+4, 1.0e+17},            \
  .halo_sigma_min = 1.0e-40,              \
  .halo_uks_c = {0.05, 100.0},            \
  .sigma_gauss_r = {1.e-3, 1.e+2},        \
  .sigma_k = {1.e-7, 1.e25}               \
}

lim limits = DEFAULT_LIMITS;

// Keep the same multipole defaults before and after initial_setup.
enum { DEFAULT_LMIN_TAB = 20, DEFAULT_LMAX_NOLIMBER = 150 };
Ntab Ntable = {
  .LMIN_tab = DEFAULT_LMIN_TAB,
  .LMAX_NOLIMBER = DEFAULT_LMAX_NOLIMBER
};
uint64_t ntable_reset_epoch = 1;

// Issue a fresh C-side cache key, including across separate model setups.
// Atomic generation also supports concurrent callers; the structs themselves
// must still be changed serially. Existing C++ RandomNumber draws cover all
// nonzero uint64_t values, so there is still a negligible chance of a
// collision with a C++ draw.
uint64_t cosmolike_next_tag(void)
{
  static uint64_t counter = UINT64_C(0x434f534d00000000);
  const uint64_t tag = __atomic_add_fetch(&counter, 1, __ATOMIC_RELAXED);
  if (0 == tag) {
    abort(); // the counter must never wrap to an uninitialized cache key
  }
  return tag;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
//  RESET STRUCT 
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

void reset_limits_struct(void)
{
  limits = (lim) DEFAULT_LIMITS;
  // Tables that depend on limits share the Ntable cache key.
  Ntable.random = cosmolike_next_tag();
}
#undef DEFAULT_LIMITS

void reset_like_struct(void)
{
  like.Ncl = 0;
  like.Ncos = 0;
  like.use_ggl_efficiency_zoverlap = 0;
  like.Ndata = 0;
  like.lrange[RANGE_MIN] = 0;
  like.lrange[RANGE_MAX] = 0;
  if (NULL != like.ell) {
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
  // every galaxy-bias model code and every halo-model slot to 0
  for (int i=0; i<MAX_SIZE_ARRAYS; i++) {
    like.galaxy_bias_model[i] = 0;
    like.halo_model[i] = 0;
  }
  // halo.c model choices (halo.h macros, all 0), set by name so the
  // defaults are deliberate: the mass function, the halo bias, the
  // concentration and the density profile
  like.halo_model[0] = HMF_TINKER_2010;
  like.halo_model[1] = HALO_BIAS_TINKER_2010;
  like.halo_model[2] = CONCENTRATION_BHATTACHARYA_2013;
  like.halo_model[3] = HALO_PROFILE_NFW;
}

// Destroy the plans before the aligned arrays they refer to. Every
// multidimensional array is a single allocation including its row pointers.
// Clearing the owner also makes a second reset safe.
void free_sigma_fields_workspace(void)
{
  if (NULL != cosmology.sigma_fields_data_plan_forward) {
    fftw_destroy_plan((fftw_plan) cosmology.sigma_fields_data_plan_forward);
    cosmology.sigma_fields_data_plan_forward = NULL;
  }
  if (NULL != cosmology.sigma_fields_data_plan_inverse) {
    fftw_destroy_plan((fftw_plan) cosmology.sigma_fields_data_plan_inverse);
    cosmology.sigma_fields_data_plan_inverse = NULL;
  }

  free(cosmology.sigma_fields_data_table);
  cosmology.sigma_fields_data_table = NULL;
  free(cosmology.sigma_fields_data_mellin);
  cosmology.sigma_fields_data_mellin = NULL;
  free(cosmology.sigma_fields_data_fft_real);
  cosmology.sigma_fields_data_fft_real = NULL;
  free(cosmology.sigma_fields_data_spline_work);
  cosmology.sigma_fields_data_spline_work = NULL;
  free(cosmology.sigma_fields_data_fft_modes);
  cosmology.sigma_fields_data_fft_modes = NULL;
  free(cosmology.sigma_fields_data_kernel);
  cosmology.sigma_fields_data_kernel = NULL;

  cosmology.sigma_fields_data_nthreads_cap = 0;
  cosmology.sigma_fields_data_lnk0 = 0.0;
  cosmology.sigma_fields_data_dlnk = 0.0;
  cosmology.sigma_fields_data_lnm0 = 0.0;
  cosmology.sigma_fields_data_lnm1 = 0.0;
  cosmology.sigma_fields_data_dlnm = 0.0;
  cosmology.sigma_fields_data_da = 0.0;
  Ntable.sigma_fields_nmass = 0;
}

// The Gaussian window owns an inverse grid in addition to the forward
// table. The three-point snapshots own copies and survive this reset.
void free_sigma_gauss_workspace(void)
{
  if (NULL != cosmology.sigma_gauss_data_plan_forward) {
    fftw_destroy_plan((fftw_plan) cosmology.sigma_gauss_data_plan_forward);
    cosmology.sigma_gauss_data_plan_forward = NULL;
  }
  if (NULL != cosmology.sigma_gauss_data_plan_inverse) {
    fftw_destroy_plan((fftw_plan) cosmology.sigma_gauss_data_plan_inverse);
    cosmology.sigma_gauss_data_plan_inverse = NULL;
  }

  free(cosmology.sigma_gauss_data_table);
  cosmology.sigma_gauss_data_table = NULL;
  free(cosmology.sigma_gauss_data_inverse);
  cosmology.sigma_gauss_data_inverse = NULL;
  free(cosmology.sigma_gauss_data_inverse_y);
  cosmology.sigma_gauss_data_inverse_y = NULL;
  free(cosmology.sigma_gauss_data_fft_real);
  cosmology.sigma_gauss_data_fft_real = NULL;
  free(cosmology.sigma_gauss_data_spline_work);
  cosmology.sigma_gauss_data_spline_work = NULL;
  free(cosmology.sigma_gauss_data_fft_modes);
  cosmology.sigma_gauss_data_fft_modes = NULL;
  free(cosmology.sigma_gauss_data_kernel);
  cosmology.sigma_gauss_data_kernel = NULL;

  cosmology.sigma_gauss_data_nthreads_cap = 0;
  cosmology.sigma_gauss_data_lnk0 = 0.0;
  cosmology.sigma_gauss_data_dlnk = 0.0;
  cosmology.sigma_gauss_data_lnr0 = 0.0;
  cosmology.sigma_gauss_data_dlnr = 0.0;
  cosmology.sigma_gauss_data_da = 0.0;
}

void reset_variance_tables(void)
{
#ifdef _OPENMP
  // Destruction of FFTW plans must be serial.
  if (omp_in_parallel()) {
    log_fatal("reset_variance_tables must run outside OpenMP regions");
    exit(1);
  }
#endif
  free_sigma_fields_workspace();
  free_sigma_gauss_workspace();
}

// A new grid size invalidates allocations. The caller separately
// refreshes cosmology.random when replacing the tabulated values.
void set_power_grid_size(
    int linear, // 1 for the linear spectrum, 0 for nonlinear
    int nk,     // wavenumber nodes
    int nz      // redshift nodes
  )
{
  int* const k_count = linear ? &Ntable.lnPL_nk : &Ntable.lnP_nk;
  int* const z_count = linear ? &Ntable.lnPL_nz : &Ntable.lnP_nz;
  if (*k_count != nk || *z_count != nz) {
    *k_count = nk;
    *z_count = nz;
    Ntable.random = cosmolike_next_tag();
  }
}

void set_redshift_grid_size(
    int* count, // installed row count in Ntable
    int nz      // redshift nodes
  )
{
  if (*count != nz) {
    *count = nz;
    Ntable.random = cosmolike_next_tag();
  }
}

// Keep the layout in Ntable and the coordinates with the input values.
// A change in the break between two uniform pieces matters even when
// the total number of redshifts has stayed the same.
void set_redshift_grid_segments(
    const double* z, // supplied redshift axis
    int nz,          // number of redshift nodes
    int* nseg,       // segment count in Ntable
    int* start,      // first node of each segment
    int* length,     // node count of each segment
    double* zmin,    // first redshift of each segment
    double* inv_dz,  // inverse spacing of each segment
    const char* name // table name for diagnostics
  )
{
  int first[MAX_GRID_SEGMENTS], nodes[MAX_GRID_SEGMENTS];
  const int count = detect_uniform_segments(
      z, nz, 1.e-9, MAX_GRID_SEGMENTS, first, nodes, zmin, inv_dz, name);
  int changed = count != *nseg;
  for (int i=0; i<count; i++) {
    if (first[i] != start[i] || nodes[i] != length[i]) {
      changed = 1;
    }
    start[i] = first[i];
    length[i] = nodes[i];
  }
  *nseg = count;
  if (changed) {
    Ntable.random = cosmolike_next_tag();
  }
}

void reset_cosmology_struct(void)
{
  // Release both FFT workspaces before overwriting their owner. Normal
  // MCMC power updates bypass this reset and reuse the plans.
  reset_variance_tables();

  // Each background or power table owns one block, including its rows.
  free(cosmology.lnP);
  free(cosmology.lnPL);
  free(cosmology.lnPL_cb);
  free(cosmology.chi);
  free(cosmology.chi_bucket);
  free(cosmology.G);

  // The installed input dimensions cease to exist with their arrays.
  // An empty axis has no live segments. Its next setter writes every
  // start and length up to the new segment count.
  if (Ntable.lnP_nk || Ntable.lnPL_nk || Ntable.chi_nz || Ntable.G_nz) {
    Ntable.random = cosmolike_next_tag();
  }
  Ntable.lnP_nk = Ntable.lnP_nz = Ntable.lnP_z_nseg = 0;
  Ntable.lnPL_nk = Ntable.lnPL_nz = Ntable.lnPL_z_nseg = 0;
  Ntable.chi_nz = Ntable.chi_nbucket = Ntable.chi_z_nseg = 0;
  Ntable.G_nz = Ntable.G_z_nseg = 0;

  // The two unit conversions belong to the whole process.
  cosmology = (cosmopara) {
    .coverH0 = cosmology.coverH0,
    .rho_crit = cosmology.rho_crit,
    .random = cosmolike_next_tag()
  };
}

void reset_tomo_struct(void)
{
  tomo.shear_Npowerspectra = 0;
  tomo.clustering_Npowerspectra = 0;
  tomo.ggl_Npowerspectra = 0;
  if (NULL != tomo.ggl_exclude) {
    free(tomo.ggl_exclude);
    tomo.ggl_exclude = NULL;
  }
  tomo.N_ggl_exclude = 0;
  tomo.random_ggl = cosmolike_next_tag();
}

void reset_redshift_struct(void)
{
  redshift.random_shear = cosmolike_next_tag();
  redshift.random_clustering = cosmolike_next_tag();

  redshift.shear_nbin = 0;
  redshift.shear_photoz = 0;
  if (NULL != redshift.shear_zdist_table) {
    free(redshift.shear_zdist_table);
    redshift.shear_zdist_table = NULL;
  }
  redshift.shear_zdist_table_nbin = 0;
  set_redshift_grid_size(&Ntable.shear_nzbins, 0);
  redshift.shear_zdist_zall[RANGE_MIN] = 0.0;
  redshift.shear_zdist_zall[RANGE_MAX] = 0.0;

  redshift.clustering_nbin = 0;
  set_redshift_grid_size(&Ntable.clustering_nzbins, 0);
  if (NULL != redshift.clustering_zdist_table) {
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
  // ARCMIN_TO_RAD = pi/(180*60), one arcminute in radians:
  // 3600 arcmin^2 per deg^2 times its square converts deg^2 to radian^2,
  // and its inverse square converts per-arcmin^2 to per-radian^2
  survey.area_conversion_factor =
    60.0 * 60.0 * ARCMIN_TO_RAD * ARCMIN_TO_RAD;
  survey.n_gal_conversion_factor =
    1.0 / ARCMIN_TO_RAD / ARCMIN_TO_RAD;
  survey.n_lens = 0.0;
  survey.m_lim = 0.0;
  survey.name[0] = '\0';
}

void reset_pdeltaparams_struct(void)
{
  snprintf(pdeltaparams.runmode, sizeof pdeltaparams.runmode, "%s", "Halofit");
  pdeltaparams.dispatch_type = -1;
  // A direct reset can switch from linear to nonlinear power even when
  // the input spectrum itself has not changed.
  cosmology.random = cosmolike_next_tag();
}

void reset_nuisance_struct(void)
{
  // Each nuisance domain invalidates its caches with a new key.
  nuisance.random_ia = cosmolike_next_tag();
  nuisance.random_ia_halo = cosmolike_next_tag();
  nuisance.random_photoz_shear = cosmolike_next_tag();
  nuisance.random_photoz_clustering = cosmolike_next_tag();
  nuisance.random_galaxy_bias = cosmolike_next_tag();
  nuisance.random_gas = cosmolike_next_tag();

  // every nuisance parameter to 0, except the photo-z stretches
  // photoz[sample][PHOTOZ_STRETCH][bin], which start at 1 (no stretch)
  for (int i=0; i<MAX_SIZE_ARRAYS; i++) {
    nuisance.shear_calibration_m[i] = 0.0;
    nuisance.gc[i] = 0.0;
    nuisance.gas[i] = 0.0;
    nuisance.ia_halo[i] = 0.0;
    nuisance.ia_red[i] = 0.0;
    nuisance.ia_hod[i] = 0.0;
    for (int j=0; j<MAX_SIZE_ARRAYS; j++) {
      nuisance.ia[i][j] = 0.0;
      nuisance.gb[i][j] = 0.0;
      nuisance.hod[i][j] = 0.0;
      for (int k=0; k<MAX_SIZE_ARRAYS; k++) {
        if (PHOTOZ_STRETCH == j) {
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


// ---------------------------------------------------------------------------
// Set just the variance grid dimensions. The three-point theory can
// read them into a private Ntab without resetting the survey or advancing
// the global setup counter.
void set_default_variance_grids(Ntab* grid)
{
  grid->N_a      = 256;   // a nodes: lensing efficiency, sigma^2(M, a)
  grid->N_M[NODES_DENSE]      = 1024;  // ln M nodes of sigma^2(M)
  grid->sigma_gauss_nr = 256;   // sigma_G^2/slope lnR nodes
  grid->sigma_gauss_na = 256;   // sigma_G^2/slope a rows
  grid->sigma_gauss_ninv = 256; // inverse-table nodes per a row
}


// ---------------------------------------------------------------------------
// Restore requested sampling, refinements and switches, then invalidate
// the tables. Installed power, distance and growth counts describe live
// arrays until a setter replaces them or reset_cosmology_struct frees them.
//
// Callers: initial_setup (generic_interface.cpp) and its standalone
// counterpart threepcf_core_initial_setup (3pcf/threepcf.c), at the
// start of a setup. It writes globals: call it outside OpenMP parallel
// regions.
//
// It also advances the setup counter ntable_reset_epoch (structs.h).
// Cache consequences, even when the new setup keeps the same defaults:
//   - the accuracy boost of each interface (and the local refinements
//     that share its grids) captures the unboosted sizes again at its
//     next call;
//   - each n(z) sample setter reloads its table.
// A boost inside one setup changes only the table cache key,
// Ntable.random.
// ---------------------------------------------------------------------------
void reset_Ntable_struct(void)
{
  // Table-size defaults. Sizes on hot SIMD/OpenMP grids are multiples
  // of 8 (cache line, AVX2 width, common 4/8-thread teams); refinement
  // factors and physical counts need not be.
  ++ntable_reset_epoch; // a new setup (header)
  Ntable.LMAX     = 100000;
  Ntable.LMIN_tab = DEFAULT_LMIN_TAB;
  Ntable.LMAX_NOLIMBER = DEFAULT_LMAX_NOLIMBER;
  Ntable.random   = cosmolike_next_tag();
  Ntable.NL_Nell_block = 0;
  // the angular range in rad; init_binning_real_space sets it
  Ntable.vt[RANGE_MIN] = 0.0;
  Ntable.vt[RANGE_MAX] = 0.0;
  set_default_variance_grids(&Ntable);
  Ntable.N_a_refinement = 1; // init_lensing_efficiency_refinement
  Ntable.N_k_lin  = 512;   // no core file reads it
  Ntable.N_k_nlin = 512;   // ln k nodes of the halo-model power tables
  Ntable.N_ell[NODES_DENSE]    = 512;   // ell nodes of the C_l tables
  Ntable.N_ell[NODES_COARSE] = 192; // ss/gs table coarse grid; 0 = exact
  // Ntheta: number of real-space angular bins (init_binning_real_space
  // sets it); cosmo2D.c's real-space projections and set_bin_average in
  // basics.c read it
  Ntable.Ntheta   = 256;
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
  // tinker_alpha table of HMF_TINKER_2010: exact (coarse) and dense aa nodes
  Ntable.halo_hmf_n[NODES_COARSE][HMF_TINKER_2010] = 128;
  Ntable.halo_hmf_n[NODES_DENSE][HMF_TINKER_2010] = 4096;
  Ntable.halo_nm = 64;       // spectra mass nodes at hdi 0: a measured
                             // chi2 convergence ladder sets the floor 64
  Ntable.halo_nk_step = 4;   // p_gm/p_gg coarse ln k step at hdi 0
  Ntable.halo_na_lens = 51;  // p_gm/p_gg a nodes per lens bin
  Ntable.halo_ia_lmax = 6;   // halo IA multipoles: F21's l <= 6
  Ntable.halo_ia_na = 51;    // halo IA a nodes over the source range
  Ntable.NL_Nchi  = 512;   // chi nodes of the non-Limber FFTLog grid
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
  // C-FAST-PT convolution grid / output grid; 1.0 recovers the
  // single-grid path exactly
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

// Read the installed FKEM cap without exposing the layout of Ntab.
int get_lmax_nonlimber(void)
{
  return Ntable.LMAX_NOLIMBER;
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
  free(gg_kwin.Kpair);
  gg_kwin = (gg_kwinpara){0};
  gg_kwin.nonce = cosmolike_next_tag();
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

void reset_core_structs(void)
{
  reset_redshift_struct();
  reset_nuisance_struct();
  reset_cosmology_struct();
  reset_tomo_struct();
  reset_limits_struct();
  reset_Ntable_struct();
  reset_like_struct();
  reset_survey_struct();
  reset_pdeltaparams_struct();
  reset_gg_cross_pairs();
  reset_gg_kwin_struct();
  reset_cosmo2D_switches();
}
