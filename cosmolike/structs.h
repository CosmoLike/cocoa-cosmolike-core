#include <stdint.h>
#include <gsl/gsl_interp2d.h>

#ifndef __COSMOLIKE_STRUCTS_H
#define __COSMOLIKE_STRUCTS_H
#ifdef __cplusplus
extern "C" {
#endif

// Maximum number of piecewise-uniform segments tracked for grid metadata
#define MAX_GRID_SEGMENTS 10

#define CHAR_MAX_SIZE 1024
// one arcminute in radians, pi/(180*60)
#define ARCMIN_TO_RAD 2.90888208665721580e-4

// First and second indices of nuisance.photoz[sample][parameter][bin]:
// the sample (source = shear, lens = clustering), then the parameter
// (shift dz, or the lens-only stretch).
enum { PHOTOZ_SOURCE, PHOTOZ_LENS };
enum { PHOTOZ_SHIFT, PHOTOZ_STRETCH };

// Capacity of every fixed tomography array (nuisance.gb, photo-z shifts,
// redshift.*_zdist tables, cache keys, ...): bins per sample must stay
// below it.
//
// A project whose tomography exceeds 20 bins raises it at compile time
// from its own MakefileCosmolike, e.g.
//   COMMON_FLAGS += -DMAX_SIZE_ARRAYS=80
// (each project compiles its own copy of the core, so the setting never
// leaks across projects; a thin-bin spectroscopic sample can need ~80).
//
// It is a compile-time constant, not a runtime knob: these arrays are
// embedded in global structs by value, and sizing them dynamically would
// touch every struct consumer in the core.
#ifndef MAX_SIZE_ARRAYS
#define MAX_SIZE_ARRAYS 20
#endif

#define GG_CROSS_MAX_PAIRS 512
extern int gg_cross_npairs;
extern int gg_cross_i[GG_CROSS_MAX_PAIRS];
extern int gg_cross_j[GG_CROSS_MAX_PAIRS];
void reset_gg_cross_pairs(void);


// ---------------------------------------------------------------------------
// The k window of the gg engines: off unless the scale-cut driver of
// cosmo2D_scuts.c turns it on (set_gg_kwindow), so every data-vector
// evaluation runs without it. The window diagnoses which band powers
// a cut keeps; the analysis then fixes the selected data and
// covariance rows downstream and evaluates the full, unwindowed
// theory on them. It is never applied to the observed catalogue.
//
// The UV-fraction scale cut (arXiv:2603.13031) splits each C_l into
// the part sourced by modes below a cut, k <= k_max/D(z), and the
// rest: the IR and UV parts. D is the linear growth factor with
// D(0) = 1, so the cut grows with redshift - the adopted growth-scaled
// prescription for where the bias model degrades, not a derived law of
// the nonlinear scale. The split multiplies the 3D power spectrum by a step
// function, so every gg engine applies the step where its integrand
// meets P(k).
//
// Where the step goes, and which threshold it uses:
//
//   Limber sums      - at each line-of-sight node, that node's own
//                      k_max/D(a)
//   non-Limber sums  - in the final sum over the FFTLog wavenumbers,
//                      one threshold per lens bin (per pair for the
//                      crosses): k_max/D at the bin's mean redshift
//
// Why one threshold per bin there: by the final sum the radial integral
// has already run, so the integrand no longer knows the redshift of its
// modes. Across a thin bin D barely changes; across a wide bin the
// Limber sums, which dominate there, keep the exact per-node step.
//
// Inside a non-Limber core, the Limber terms that cancel the FFTLog sum
// at high l must see the same per-bin threshold as that sum (per_bin =
// 1), or the cancellation fails. The Limber value at the band centers,
// computed outside the cores, keeps the per-node threshold (per_bin =
// 0).
//
// The same window serves the cosmic-shear and galaxy-galaxy lensing
// engines, despite the gg_ prefix of its names: the Limber works
// C_ss_tomo_limber_work and C_gs_tomo_limber_work step every 3D spectrum
// of their integrands per node, and the FKEM core C_gs_tomo_core steps
// its final FFTLog sum at the lens bin's threshold Kbin, bracketing its
// own Limber terms with per_bin = 1.
//
// Shear has no non-Limber engine, so its threshold is always the node's
// own. The step acts at the evaluated wavenumber; the internal loop
// momenta of a one-loop kernel (bias or TATT) are not re-cut.
//
// Fields:
//   active  - 0 = no window, 1 = window on
//   keep_ir - 1 = keep k <= K (the IR part), 0 = keep k > K (UV)
//   kmax    - the cut at z = 0, in h/Mpc
//   per_bin - Limber nodes: 0 = node threshold, 1 = bin (pair) one
//   Kbin    - threshold of each lens bin, in h/Mpc
//   Kpair   - threshold of each gg cross pair (npairs entries)
//   nonce   - changes at every set and unset; keys the cross-pair stash
// ---------------------------------------------------------------------------
typedef struct gg_kwinpara {
  int active;
  int keep_ir;
  double kmax;
  int per_bin;
  double Kbin[MAX_SIZE_ARRAYS];
  double* Kpair;
  int npairs;
  uint64_t nonce;
} gg_kwinpara;

extern gg_kwinpara gg_kwin;
void reset_gg_kwin_struct(void);

// Model switches shared across the angular projection engines. structs.c
// defines them with their defaults; reset_cosmo2D_switches restores those.
extern int include_HOD_GX;          // 1 = galaxy C_l from the HOD spectra
                                    // of halo.c (Limber only); 0 =
                                    // perturbative bias (default)
extern int include_halo_IA;         // 1 = halo-model IA (Fortuna et al.
                                    // 2021, halo_ia.c) in the Limber ss
                                    // and gs engines; 0 = off (default)
extern int use_lowrank_DD_GG;       // 1 = low-rank non-Limber gg engine
                                    // (nonlimber/cosmo2D_nonlimber_svd.c);
                                    // 0 = FKEM (default)
extern int lowrank_DD_GG_nrank;     // its rank, 1 .. 16 (default 5)
extern int lowrank_DD_GG_lmax;      // its multipole cap, 32 .. Ntable.LMAX
                                    // (default 150)
extern int use_nonlinear_kaiser_GG; // 1 = one-loop velocity spectra in the
                                    // RSD rows of the non-Limber gg
                                    // engines; 0 = linear Kaiser (default)
int get_include_HOD_GX(void);
int get_include_halo_IA(void);
int get_use_lowrank_DD_GG(void);
int get_lowrank_DD_GG_nrank(void);
int get_lowrank_DD_GG_lmax(void);
int get_use_nonlinear_kaiser_GG(void);
int get_gg_cross_npairs(void);
const int* get_gg_cross_bins_i(void);
const int* get_gg_cross_bins_j(void);
void reset_cosmo2D_switches(void);

// Slots of every [min, max] range array (limits.halo_m[], limits.k_cH0[],
// Ntable.vt[], redshift.shear_zdist_z[][], cmb.lk_wxk[], ...)
#define RANGE_MIN 0
#define RANGE_MAX 1
// third slot of redshift.clustering_zdist_z[][]: the fiducial mean
#define ZDIST_MEAN 2

// Slots of every two-entry node-count array of Ntable whose table is
// computed exactly on coarse nodes and spline-upsampled to dense ones
// (Ntable.N_ell[], dCX_dlnk_nlnk[], halo_hmf_n[][]; N_M[] keeps the two
// slots, but no table reads its coarse entry)
#define NODES_DENSE 0    // the nodes the table is read on
#define NODES_COARSE 1   // the exact-quadrature nodes; 0 = exact on
                         // every dense node

typedef struct 
{
  double a_min;         // smallest scale factor of the tables (structs.c:
                        // z = 40, for CMB lensing)
  double a_min_hm;      // no core file reads it
  double k_cH0[2];      // k range [RANGE_MIN, RANGE_MAX] in units of H0/c
  
  int LMIN_tab;         // first multipole of the Limber C_l interpolation
                        // tables; below it the C_l come from a direct
                        // batch quadrature (cosmo2D.c)
  int LMAX_NOLIMBER;    // non-Limber cap: the non-Limber engines compute
                        // l < LMAX_NOLIMBER, Limber covers the rest
                        // (initial_setup restores 150)
  // ---------------------------------------------------
  // ---------------------------------------------------
  // HALO MODEL
  // ---------------------------------------------------
  // --------------------------------------------------- 
  double halo_m[2];       // halo.c mass range [RANGE_MIN, RANGE_MAX]
                          // (M_sun/h)
  double halo_sigma_min;  // sigma-table floor, including covariance tail
  double halo_uks_c[2];   // reserved u_KS concentration bounds
                          // [RANGE_MIN, RANGE_MAX]
  double sigma_gauss_r[2]; // Gaussian smoothing radii in Mpc/h
  double sigma_k[2];       // continued FFTLog wavenumbers in h/Mpc
} lim;

// Slots of Ntable.halo_uks_n[]: reserved u_KS coarse grid sizes.
// init_accuracy_boost scales both counts.
#define UKS_N_LNC 0     // ln c axis
#define UKS_N_LNZ 1     // ln z axis
#define NUKS_N 2
// Slots of Ntable.halo_uks_m[]: reserved u_KS spline refinement factors.
#define UKS_M_LNC2D 0   // ln c axis of the 2D table
#define UKS_M_W 1       // w axis
#define UKS_M_LNZ 2     // ln z axis
#define UKS_M_LNY 3     // ln y axis
#define UKS_M_LNC1D 4   // ln c axis of the 1D table
#define NUKS_M 5

typedef struct 
{
  // ---------------------------------------------------
  // ---------------------------------------------------
  // CACHE VARIABLES
  // ---------------------------------------------------
  // ---------------------------------------------------
  uint64_t random; 
  // ---------------------------------------------------
  // ---------------------------------------------------
  // CONTROL NUM POINTS ON COSMOLIKE TABLES
  // ---------------------------------------------------
  // ---------------------------------------------------
  int LMAX;            // Cosmo2d: lmax used to compute 2D correlation function
  int N_a;          // scale-factor nodes of the lensing-efficiency tables
                    // (redshift_spline.c) and of the sigma^2(M, a) rows
                    // (cosmo3D.c); boosted
  int N_k_lin;      // no core file reads it
  int N_k_nlin;     // ln k nodes of the halo-model power tables
                    // (halo_model/)
  int N_ell[2];     // [NODES_DENSE] ell nodes of the C_l tables;
                    // [NODES_COARSE] coarse exact-quadrature ell nodes of
                    // the C_ss, C_gs, C_gk and C_ks tables, cubic-spline
                    // upsampled to the dense ones; 0 = exact (C_gg always
                    // exact: BAO wiggles)
  int Ntheta;       // number of real-space angular bins
                    // (init_binning_real_space)
  int N_M[2];       // [NODES_DENSE] ln M nodes of the sigma^2(M) halo-
                    // model table over limits.halo_m (sigma2_fields_build
                    // in cosmo3D.c adds lower-mass nodes at the same
                    // spacing); no table reads [NODES_COARSE], although
                    // structs.c, init_ntable_nm_internal and the accuracy
                    // boost still set it
  int NL_Nell_block;   // no core file reads it (NL = non-Limber)
  int NL_Nchi;         // chi nodes of the non-Limber FFTLog grid
                       // (nonlimber/; NL = non-Limber)
  double NL_Nchi_boost; // NL_Nchi multiplier on top of the accuracy boost
                        // (init_nonlimber_accuracy_boost; 1 = none)
  double NL_zmax;       // upper redshift of the non-Limber FFTLog chi grid;
                        // finite and >= 4, independent of node counts
  double NL_tol_gg;     // early-exit tolerance of the non-Limber w(theta)
                        // C_l (w_gg_tomo; init_nonlimber_tolerance;
                        // 0 = no early exit), before the boost division
  double NL_tol_gs;     // the same for the gamma_t C_l (w_gammat_tomo)
  double accuracy_boost; // the global boost of the last init_accuracy_boost
                         // call (1 = none); above 1 it divides the two
                         // tolerances above (nonlimber_tolerance_* of
                         // nonlimber/cosmo2D_nonlimber.c)
  // ---------------------------------------------------
  // ---------------------------------------------------
  // THETA RANGE ON REAL SPACE CORRELATION FUNCTIONS
  // ---------------------------------------------------
  // ---------------------------------------------------
  double vt[2];     // theta range [RANGE_MIN, RANGE_MAX] (radians)
  // ---------------------------------------------------
  // ---------------------------------------------------
  // CONTROL NUM POINTS EVALUATED ON COSMOLIKE INTEGRALS
  // ---------------------------------------------------
  // ---------------------------------------------------
  int high_def_integration; // quadrature level: the yaml key
                            // integration_accuracy (init_accuracy_boost);
                            // integrals read its absolute value and pick a
                            // fixed Gauss-Legendre order from a ladder
                            // (shear: 96, 128, 256, ... nodes at 0, 1, 2)

  // Per-probe multipliers of the order that high_def_integration selects.
  // A probe's line-of-sight rule gets ceil(order*factor) nodes per panel
  // (malloc_gslint_glfixed_scaled, basics.c). Each is finite and
  // positive, 1 keeps the ladder, and init_accuracy_boost sets them from
  // the yaml keys of the same names.
  double integration_accuracy_ss; // cosmic shear (source x source)
  double integration_accuracy_gs; // galaxy-galaxy lensing (lens x source)
  double integration_accuracy_gg; // galaxy clustering: auto and cross-bin
                                  // pair rules, and the chi step of the
                                  // k-window white-noise correction
  // ---------------------------------------------------
  // ---------------------------------------------------
  // CONTROL NUM POINTS EVALUATED ON LIMBER DERIVATIVES
  // ---------------------------------------------------
  // ---------------------------------------------------
  int dCX_dlnk_nlnk[2]; // [NODES_DENSE] ln k nodes of the dC_X/dlnk
                        // scale-cut tables; [NODES_COARSE] their coarse
                        // exact ln k nodes (the ell axis pairs with
                        // N_ell[NODES_COARSE]; bicubic upsampled); 0 =
                        // exact (ln k carries the BAO wiggles)
  double dCX_dlnk_k[2];  // k range [RANGE_MIN, RANGE_MAX] of the dC_X/dlnk
                         // tables
  // ---------------------------------------------------
  // ---------------------------------------------------
  // CONTROL NUM POINTS EVALUATED BY FASTPT
  // ---------------------------------------------------
  // ---------------------------------------------------
  int FPTboost;     // C-FAST-PT output grid of (1100 + 200 FPTboost)
                    // FPT_refinement nodes (pt_cfastpt.c)
  // ---------------------------------------------------
  // ---------------------------------------------------
  // HALO MODEL
  // ---------------------------------------------------
  // ---------------------------------------------------  
  int halo_uks_n[NUKS_N];  // u_KS coarse nodes (not compiled; boosted); slots
                           // UKS_N_* (above Ntab)
  int halo_nfw_n;   // u_nfw_c dense ln t nodes (halo.c; boosted)
  int halo_spline_pad; // exact coarse nodes beyond each end of every
                       // halo.c coarse -> dense spline (tinker_alpha,
                       // coarse ln k of p_gm/p_gg; the u_KS axes)
  int halo_uks_m[NUKS_M];  // u_KS dense refinement factors; slots UKS_M_*
  // mass-function table sizes, one entry per like.halo_model[0] option
  // (HMF_TINKER_2010: the tinker_alpha normalization table): exact aa
  // nodes on [0.25, 1] at [NODES_COARSE], dense lookup nodes at [NODES_DENSE]
  int halo_hmf_n[2][MAX_SIZE_ARRAYS];
  int halo_nm;      // spectra GL mass nodes at high_def_integration 0
                    // (x2 at 1, x4 at 2, then 1024, GSL's largest
                    // tabulated rule, from 3 on; not boosted)
  int halo_nk_step; // p_gm/p_gg coarse ln k step at high_def_integration
                    // 0 (halved per rung, down to exact; not boosted)
  int halo_na_lens; // p_gm/p_gg a nodes per lens bin (boosted)
  int halo_ia_lmax; // halo_ia.c multipole cap (IA_interface.cpp)
  int halo_ia_na;   // halo-model IA tables: a nodes over the source range
                    // (boosted)
  // Gaussian-window variance tables of cosmo3D.c (sigma2_gauss and the
  // BiHalofit background readers rnl_gauss/neff_gauss); all three are
  // boosted by nested interval doubling, so coarser grids' nodes stay
  // a subset of finer ones
  int sigma_gauss_nr;   // dense lnR nodes of sigma_G^2 and its slope
  int sigma_gauss_na;   // their scale-factor rows over [a_min, 1]
  int sigma_gauss_ninv; // nodes of each row's uniform inverse table
                        // lnR(ln sigma_G^2), read at sigma_G = 1
  // ---------------------------------------------------
  // ---------------------------------------------------
  // n(z) fine-sampling
  // ---------------------------------------------------
  // --------------------------------------------------- 
  int nz_fine_sampling_factor; // subdivisions of the n(z) lookup grid
                               // (redshift_spline.c reads at least 4);
                               // scaled by the accuracy boost
  int photoz_histogram_akima; // 0: midpoint, 1: histogram + Akima
  int photoz_histogram_akima_factor; // 3, 5 or 7, independent of accuracy
  int photoz_interpolation_type; // 0: cspline, 1: linear, 2+: steffen
                                 // (see basics.c: malloc_gsl_interp)
  int photoz_zmid_convention;    // 0: n(z) z column = Z_LOW (left bin
                                 // edges); 1: Z_MID (sample points)
  double FPT_internal_accuracy_boost; // C-FAST-PT convolution grid /
                                      // output grid (pt_cfastpt.c)
  int FPT_refinement; // multiplies the C-FAST-PT output grid intervals
                      // (init_fastpt_refinement)
  int N_a_refinement; // multiplies the N_a - 1 intervals
                      // (init_lensing_efficiency_refinement)
} Ntab;

// Variance tables live with the cosmology that supplies the linear power.
// Ntable owns the requested grid sizes and limits owns the physical bounds.
// Only the derived spacings, FFT input grid and allocated capacity belong
// here. The FFT handles are opaque so this header works in C and C++.
//
// The mass grid includes extra low masses for the covariance integrals.
// The field index selects total matter (0) or cold matter plus baryons (1).
typedef struct
{
  uint64_t cosmology_tag; // power used for the last fill
  uint64_t ntable_tag;    // sampling used for the allocation
  int nthreads_cap;       // number of workers with scratch rows
  int nk;                 // supplied linear power samples in k
  double lnk0, dlnk;      // first ln k and spacing, k in h/Mpc
  int nmass;              // total mass nodes including the low-mass extension
  double lnm0, lnm1;      // first and last ln M, M in solar masses/h
  double dlnm, da;        // mass and scale-factor spacings

  // [quantity][field][a][mass], storing ln(sigma^2/a^2) and dln sigma/dln M.
  double**** table;
  double** mellin;       // [amplitude or phase][frequency], fixed by the grid
  double*** fft_real;    // [thread][input, variance or derivative][FFT node]
  double*** spline_work; // [thread][coefficient or scratch][radial node]
  void* fft_modes;       // [2*thread + forward or product][frequency]
  void* kernel;          // [2*field + derivative order][frequency]
  void* plan_forward;    // transform a real input row to Fourier modes
  void* plan_inverse;    // transform filtered modes back to a real row
} sigma_fields_data;

// The Gaussian window uses total matter only. The inverse table locates
// the radius where sigma_G = 1 at each tabulated scale factor.
typedef struct
{
  uint64_t cosmology_tag; // power used for the last fill
  uint64_t ntable_tag;    // sampling used for the allocation
  int nthreads_cap;       // number of workers with scratch rows
  int nk;                 // supplied linear power samples in k
  double lnk0, dlnk;      // first ln k and spacing, k in h/Mpc
  double lnr0, dlnr;      // first ln R and spacing, R in Mpc/h
  double da;              // scale-factor spacing

  // [quantity][a][radius], storing ln(sigma_G^2/a^2) and dln sigma_G^2/dln R.
  double*** table;
  double** inverse;      // ln R on each row's uniform ln sigma_G^2 grid
  double** inverse_y;    // [a][origin or spacing] for that inverse grid
  double*** fft_real;    // [thread][input, variance or derivative][FFT node]
  double*** spline_work; // [thread][coefficient or scratch][radial node]
  void* fft_modes;       // [2*thread + forward or product][frequency]
  void* kernel;          // [derivative order][frequency]
  void* plan_forward;    // real input to Fourier modes
  void* plan_inverse;    // filtered modes to a real row
} sigma_gauss_data;

typedef struct
{
  // ---------------------------------------------------
  // ---------------------------------------------------
  // CACHE VARIABLES
  // ---------------------------------------------------
  // ---------------------------------------------------
  uint64_t random;
  // ---------------------------------------------------
  // ---------------------------------------------------
  // COSMO PARAMETERS
  // ---------------------------------------------------
  // ---------------------------------------------------
  double Omega_b;  // baryon density parameter
  double Omega_m;  // matter density parameter
  double Omega_v;  // cosmological constant parameter
  double h0;       // dimensionless Hubble parameter h = H0/(100 km/s/Mpc),
                   // not H0 itself
  double Omega_nu; // massive neutrinos today, omega_nu / h^2 with
                   // omega_nu = Omega_nu h^2 the physical density; part of
                   // Omega_m = Omega_cdm + Omega_b + Omega_nu
  double coverH0;  // c/H0 in Mpc/h (2997.92458): the unit of comoving
                   // distances; set in structs.c, never reset
  double rho_crit; // = 3 H_0^2/(8 pi G), critical comoving density, in
                   // M_sun/h per (c/H0)^3; set in structs.c, never reset
  double MGSigma;  // modified-gravity parameters, 0 = GR, the only value
  double MGmu;     // set_cosmological_parameters writes; no core file
                   // reads them
  double sigma_8;  // RMS linear matter fluctuation in spheres of radius
                   // 8 Mpc/h at z = 0; no core file sets or reads it
  // ---------------------------------------------------
  // ---------------------------------------------------
  // NONLINEAR MATTER POWER SPECTRUM
  // size = (lnP_nk+1,lnP_nz+1)
  // z = lnP[lnP_nk,j<lnP_nz]
  // log10 k (k in h/Mpc) = lnP[i<lnP_nk,lnP_nz]
  // ln P (P in (Mpc/h)^3) = lnP[i<lnP_nk,j<lnP_nz]
  // ---------------------------------------------------
  // ---------------------------------------------------
  int lnP_nk;
  int lnP_nz;
  double** lnP;
  // Direct-index lookup metadata
  // log10k axis is required to be a single uniform segment.
  // z axis may be piecewise-uniform with up to MAX_GRID_SEGMENTS segments.
  double  lnP_log10k_min;
  double  lnP_log10k_inv_dx;
  int     lnP_z_nseg;
  int     lnP_z_seg_start[MAX_GRID_SEGMENTS];
  int     lnP_z_seg_len[MAX_GRID_SEGMENTS];
  double  lnP_z_seg_xmin[MAX_GRID_SEGMENTS];
  double  lnP_z_seg_inv_dx[MAX_GRID_SEGMENTS];
  // ---------------------------------------------------
  // ---------------------------------------------------
  // LINEAR MATTER POWER SPECTRUM
  // size = (lnPL_nk+1,lnPL_nz+1)
  // z = lnPL[lnPL_nk,j<lnPL_nz]
  // log10 k (k in h/Mpc) = lnPL[i<lnPL_nk,lnPL_nz]
  // ln P (P in (Mpc/h)^3) = lnPL[i<lnPL_nk,j<lnPL_nz]
  // ---------------------------------------------------
  // ---------------------------------------------------
  int lnPL_nk;
  int lnPL_nz;
  double** lnPL;
  // Direct-index lookup metadata.
  // log10k axis is required to be a single uniform segment.
  // z axis may be piecewise-uniform with up to MAX_GRID_SEGMENTS segments.
  double  lnPL_log10k_min;
  double  lnPL_log10k_inv_dx;
  int     lnPL_z_nseg;
  int     lnPL_z_seg_start [MAX_GRID_SEGMENTS];
  int     lnPL_z_seg_len   [MAX_GRID_SEGMENTS];
  double  lnPL_z_seg_xmin  [MAX_GRID_SEGMENTS];
  double  lnPL_z_seg_inv_dx[MAX_GRID_SEGMENTS];
  // ---------------------------------------------------
  // ---------------------------------------------------
  // LINEAR CDM + BARYON POWER SPECTRUM P_cb (the matter
  // without the massive neutrinos; required by all halo statistics)
  // size = (lnPL_nk, lnPL_nz), values only:
  // lnPL_cb[i][j] = ln P_cb at (log10k_i, z_j) of lnPL,
  // whose axes and direct-index metadata p_lin_cb reads.
  // NULL = not installed. Installing another lnPL table drops it
  // (set_linear_power_spectrum): the two are installed
  // as a pair.
  // ---------------------------------------------------
  // ---------------------------------------------------
  double** lnPL_cb;
  // ---------------------------------------------------
  // ---------------------------------------------------
  // DISTANCE chi(a)
  // ---------------------------------------------------
  // ---------------------------------------------------
  // z   = chi[0,j<chi_nz]
  // chi = chi[1,j<chi_nz], comoving distance in Mpc/h (set_distances);
  //       chi(a) of cosmo3D.c divides it by coverH0 and returns c/H0 units
  int chi_nz;
  double** chi;
  // Bucket index of the chi column for a_chi (built by
  // set_chi_bucket_index, which set_distances calls): the range
  // [chi[1][0], chi[1][chi_nz-1]] cut into chi_nbucket equal buckets;
  // chi_bucket[b] is the bracket of bucket b's lower edge.
  int     chi_nbucket;
  int*    chi_bucket;
  double  chi_bucket_min;
  double  chi_bucket_inv_dx;
  // Direct-index lookup metadata for the z axis (chi[0]).
  // z axis may be piecewise-uniform with up to MAX_GRID_SEGMENTS segments.
  int     chi_z_nseg;
  int     chi_z_seg_start [MAX_GRID_SEGMENTS];
  int     chi_z_seg_len   [MAX_GRID_SEGMENTS];
  double  chi_z_seg_xmin  [MAX_GRID_SEGMENTS];
  double  chi_z_seg_inv_dx[MAX_GRID_SEGMENTS];
  // ---------------------------------------------------
  // ---------------------------------------------------
  // GROWTH FACTOR
  // ---------------------------------------------------
  // ---------------------------------------------------
  // z = G[0,j<G_nz]
  // G = G[1,j<G_nz], with D = G*a (set_growth)
  // f = G[2,j<G_nz], the growth rate dlnD/dlna at the node (set_growth
  //     computes it with a five-point stencil of G)
  int G_nz;
  double** G;
  // Direct-index lookup metadata for the z axis (G[0]).
  // z axis may be piecewise-uniform with up to MAX_GRID_SEGMENTS segments.
  // Used by f_growth, growfac, norm_growfac, norm_growfac_all.
  int     G_z_nseg;
  int     G_z_seg_start [MAX_GRID_SEGMENTS];
  int     G_z_seg_len   [MAX_GRID_SEGMENTS];
  double  G_z_seg_xmin  [MAX_GRID_SEGMENTS];
  double  G_z_seg_inv_dx[MAX_GRID_SEGMENTS];

  // Both workspaces survive ordinary power updates on the same grid.
  sigma_fields_data sigma_fields;
  sigma_gauss_data sigma_gauss;
} cosmopara;

typedef struct
{ // parameters for power spectrum passed to FASTPT
  int N;      // output grid points (what the likelihood interpolates)
  int N_int;  // internal (convolution) grid points; == N: single grid
  double krange[2]; // k range [RANGE_MIN, RANGE_MAX] (units of H0/c)
  double k_cutoff;  // high-k cutoff (units of H0/c) stored with the tables;
                    // the python-table setters compare it to decide on a
                    // rebuild (pt_cfastpt_interface.cpp)
  double sigma4;    // low-k plateau of the quadratic-bias spectra,
                    // P_d2d2(k_min)/2 at a = 1, in (c/H0)^3 (get_FPT_bias,
                    // pt_cfastpt.c); 0 for the other tables
  double** tab;     // output tables
  double** tab_int; // internal work tables; aliases tab when N_int == N
} FPT;

typedef struct
{
  // ---------------------------------------------------
  // ---------------------------------------------------
  // CACHE VARIABLES
  // ---------------------------------------------------
  // ---------------------------------------------------
  uint64_t random_photoz_shear;
  uint64_t random_photoz_clustering;
  uint64_t random_ia;
  uint64_t random_galaxy_bias;
  uint64_t random_gas;      // gas parameters (u_KS, not compiled)
  uint64_t random_ia_halo;  // halo-model IA parameters (below)
  // ---------------------------------------------------
  // ---------------------------------------------------
  // INTRINSIC ALIGNMENT -------------------------------
  // ---------------------------------------------------
  // --------------------------------------------------- 
  // ia[0][0] = A_ia          if(IA_NLA_LF || IA_REDSHIFT_EVOLUTION)
  // ia[0][1] = eta_ia        if(IA_NLA_LF || IA_REDSHIFT_EVOLUTION)
  //
  // ia[0][2] = eta_ia_highz  if(IA_NLA_LF, Joachimi2012)
  // ia[0][3] = beta_ia       if(IA_NLA_LF, Joachimi2012)
  // ia[0][4] = LF_alpha      if(IA_NLA_LF, Joachimi2012)
  // ia[0][5] = LF_P          if(IA_NLA_LF, Joachimi2012)
  // ia[0][6] = LF_Q          if(IA_NLA_LF, Joachimi2012)
  // ia[0][7] = LF_red_alpha  if(IA_NLA_LF, Joachimi2012)
  // ia[0][8] = LF_red_P      if(IA_NLA_LF, Joachimi2012)
  // ia[0][9] = LF_red_Q      if(IA_NLA_LF, Joachimi2012)
  // ------------------
  // ia[1][0] = A2_ia        if IA_REDSHIFT_EVOLUTION
  // ia[1][1] = eta_ia_tt    if IA_REDSHIFT_EVOLUTION
  // ia[1][2] = C_t          if IA_REDSHIFT_EVOLUTION (velocity-shear
  //           amplitude of the three-point function, Gomes et al.,
  //           arXiv:2601.09133; read by no two-point code path)
  // ------------------
  // ia[2][MAX_SIZE_ARRAYS] = b_ta_z[MAX_SIZE_ARRAYS]
  int IA;       // amplitude model: NO_IA, IA_NLA_LF, IA_REDSHIFT_BINNING
               // or IA_REDSHIFT_EVOLUTION (IA.h)
  int IA_MODEL; // IA_MODEL_NLA (0) or IA_MODEL_TATT (1) (IA.h)
  int IA_code; // 0 = CFASTPT; 1 = PyFASTPT; 
  double ia[MAX_SIZE_ARRAYS][MAX_SIZE_ARRAYS]; // slots listed above
  double oneplusz0_ia; // 1 + z_0, the pivot of the power-law redshift
                       // evolution A_IA ((1 + z)/(1 + z_0))^eta (IA.c)
  double c1rhocrit_ia; // C_1 rho_crit = 0.01389 (dimensionless): the NLA
                       // amplitude normalization of Bridle & King 2007,
                       // with C_1 = 5e-14 (h^2 M_sun/Mpc^3)^-1 (IA.c)
  // ---------------------------------------------------
  // ---------------------------------------------------
  // PHOTOZ --------------------------------------------
  // ---------------------------------------------------
  // ---------------------------------------------------
  // 1st index: photoz[0][:][:] = SHEAR; photoz[1][:][:] = CLUSTERING
  // 2nd index: photoz[:][0][:] = bias; photoz[:][1][:] = stretch
  double photoz[MAX_SIZE_ARRAYS][MAX_SIZE_ARRAYS][MAX_SIZE_ARRAYS]; 
  // ---------------------------------------------------
  // ---------------------------------------------------
  // SHEAR CALIBRATION ---------------------------------
  // ---------------------------------------------------
  // ---------------------------------------------------
  double shear_calibration_m[MAX_SIZE_ARRAYS];
  // ---------------------------------------------------
  // ---------------------------------------------------
  // GALAXY BIAS ---------------------------------------
  // ---------------------------------------------------
  // ---------------------------------------------------
  // 1st index: b[0][i]: linear galaxy bias in clustering bin i
  //            b[1][i]: nonlinear b2 galaxy bias in clustering bin i
  //            b[2][i]: leading order tidal bs2 galaxy bias in clustering bin i
  //            b[3][i]: nonlinear b3 galaxy bias in clustering bin i 
  //            b[4][i]: amplitude of magnification bias in clustering bin i 
  //            b[5][i]: nonlocal bK galaxy bias in clustering bin i
  //
  //            b[6][i]: redshift-space counterterm alpha_2 in clustering
  //                     bin i, in units of (c/H0)^2 (galpha2, bias.c)
  //            b[7][i]: orientation-dependent selection A_sel in
  //                     clustering bin i, dimensionless (gsel, bias.c)
  double gb[MAX_SIZE_ARRAYS][MAX_SIZE_ARRAYS]; // galaxy bias
  // hod[i][0..5]: HOD of the galaxies in clustering bin i, the five
  // parameters of Zehavi et al. 2011 (log10 M_min, sigma_lgM, log10 M_1,
  // log10 M_0, alpha; masses in M_sun/h) and the central fraction f_c
  // (0 = unset, read as 1). The concentration modification is gc[i].
  double hod[MAX_SIZE_ARRAYS][MAX_SIZE_ARRAYS]; 
  double gc[MAX_SIZE_ARRAYS];  // galaxy concentration parameter
  // ---------------------------------------------------
  // ---------------------------------------------------
  // GAS -----------------------------------------------
  // ---------------------------------------------------
  // ---------------------------------------------------
  //gas[0] = gas_Gamma_KS; // Gamma in K-S profile
  //gas[1] = gas_beta;     // beta: mass scaling index in bound gas fraction
  //gas[2] = gas_lgM0; // critical halo mass below which gas
  //                    ejection is significant
  //gas[3] = gas_eps1;
  //gas[4] = gas_eps2;
  //gas[5] = gas_alpha;
  //gas[6] = gas_A_star;
  //gas[7] = gas_lgM_star;
  //gas[8] = gas_sigma_star;
  //gas[9] = gas_lgT_w;
  //gas[10] = gas_f_H;
  double gas[MAX_SIZE_ARRAYS]; // reserved Compton-y gas parameters
  // ---------------------------------------------------
  // HALO-MODEL INTRINSIC ALIGNMENT (Fortuna et al. 2021; halo_ia.c)
  // ---------------------------------------------------
  // ia_halo[0] = a_1h (satellite radial alignment amplitude)
  // ia_halo[1] = eta_1h (a_1h (1+z)^eta_1h / (1+z_pivot)^eta_1h)
  // ia_halo[2] = z_pivot
  double ia_halo[MAX_SIZE_ARRAYS];
  // red fractions of centrals and satellites (sigmoids in log10 M):
  // [0] lg M_c,cen [1] width_cen [2] lg M_c,sat [3] width_sat
  double ia_red[MAX_SIZE_ARRAYS];
  // HOD of the IA (source) population, {lg M_min, sigma_lgM, lg M_1,
  // lg M_0, alpha, f_c} (the Zheng07 form of HOD_nc, HOD_ns)
  double ia_hod[MAX_SIZE_ARRAYS];
} nuisanceparams;

// Slots of like.probe[]: 1 = the probe is part of the data vector. The
// optical selections use the first three slots. The tSZ slot numbers
// are unchanged so existing callers keep their indices.
#define PROBE_SS 0           // cosmic shear (xi+-, C_ss)
#define PROBE_GS 1           // galaxy-galaxy lensing (gamma_t, C_gs)
#define PROBE_GG 2           // galaxy clustering (w, C_gg)
#define PROBE_GY 6           // galaxy x tSZ
#define PROBE_SY 7           // shear x tSZ
#define PROBE_YY 9           // tSZ
#define NPROBES 10

// Slots of like.adopt_limber[]
#define LIMBER_GG 0          // galaxy clustering
#define LIMBER_GS 1          // galaxy-galaxy lensing
#define NLIMBER 2

typedef struct
{
  int Ncl;
  int Ncos;
  int Ndata;
  int lrange[2];         // multipole range [RANGE_MIN, RANGE_MAX] of the
                         // Fourier bands (like.ell: Ncl log-spaced centers)
  double* ell;
  double cosmax;          // no core file reads it
  double Rmin_bias;       // smallest scale trusted by the galaxy bias
                          // model, in Mpc/h: the clustering scale cut
                          // keeps k < 2 pi / Rmin_bias (redshift_spline.c)
  double Rmin_shear;      // no core file reads it
  int lmax_shear;         // highest shear-shear multipole, written by
                          // init_binning_fourier
  int bias;               // no core file reads it
  int probe[NPROBES];         // 1 = the probe is in the data vector;
                              // slots PROBE_* (above likepara)
  int adopt_limber[NLIMBER];  // 1 = Limber at every multipole, 0 = the
                              // non-Limber low-l path; slots LIMBER_*
  int use_ggl_efficiency_zoverlap; // no core file sets or reads it
  // ---------------------------------------------------
  // ---------------------------------------------------
  // HALO MODEL CHOICES
  // ---------------------------------------------------
  // ---------------------------------------------------
  int galaxy_bias_model[MAX_SIZE_ARRAYS]; // [0] = b1, 
                                          // [1] = b2, 
                                          // [2] = bs2, 
                                          // [3] = b3, 
                                          // [4] = bmag 
  int halo_model[MAX_SIZE_ARRAYS]; // [0] = HMF,
                                   // [1] = BIAS,
                                   // [2] = CONCENTRATION
                                   // [3] = HALO PROFILE
} likepara;

typedef struct
{
  double area;                    // survey_area in deg^2.
  double n_gal;                   // galaxy density per arcmin^2
  double sigma_e;                 // rms intrinsic ellipticity noise
  double area_conversion_factor;  // factor from deg^2 to radian^2:
  double n_gal_conversion_factor; // from n_gal/arcmin^2 to n_gal/radian^2
  double n_lens;                  // lens galaxy density per arcmin^2
  double m_lim;                   // limiting apparent magnitude of the
                                  // sources (IA luminosity function, IA.c)
  char name[CHAR_MAX_SIZE];
} sur;

typedef struct
{
  char runmode[CHAR_MAX_SIZE];
  int dispatch_type; // -1 = nonlinear default, 3 = linear (Pdelta latch)
} pdeltapara;


typedef struct 
{
  int shear_Npowerspectra;       // num shear-shear tomo power combinations
  int ggl_Npowerspectra;         // num galaxy-galaxy lensing tomo combinations
  int clustering_Npowerspectra;  // num galaxy-galaxy clustering tomo
                                 // combinations
  int* ggl_exclude;              // l-s pairs that are excluded in ggl
  int N_ggl_exclude;             // number of l-s ggl pairs excluded
  uint64_t random_ggl;           // redrawn whenever the ggl pair list can
                                 // change (bins, ggl_exclude): the pair maps
                                 // test_zoverlap/ZL/ZS/N_ggl rebuild on it
} tomopara;

typedef struct
{
  // ---------------------------------------------------
  // ---------------------------------------------------
  // CACHE VARIABLES
  // ---------------------------------------------------
  // ---------------------------------------------------
  uint64_t random_shear;
  uint64_t random_clustering;
  // ---------------------------------------------------
  // ---------------------------------------------------
  // SOURCE n(z)
  // ---------------------------------------------------
  // ---------------------------------------------------
  int shear_nbin;         // number of source tomography bins
  int shear_photoz;
  int shear_nzbins;       // number of redshift rows of the input n(z)
                          // table (not bins: shear_nbin counts those)
  double** shear_zdist_table;
  // Bin count shear_zdist_table was allocated with (0 = no table). The
  // table holds one n(z) row per bin plus the z row; every installer
  // that allocates it sets this, and every reader checks it, because
  // shear_nbin can change (set_source_sample_size) before the next install.
  int shear_zdist_table_nbin;
  double shear_zdist_zall[2];  // [RANGE_MIN, RANGE_MAX] of the whole table
  double shear_zdist_z[2][MAX_SIZE_ARRAYS]; // [RANGE_MIN|RANGE_MAX][bin]:
                                            // each bin's n(z) support
  // ---------------------------------------------------
  // ---------------------------------------------------
  // CLUSTERING n(z)
  // ---------------------------------------------------
  // ---------------------------------------------------
  int clustering_nbin;    // number of lens galaxy bins
  int clustering_photoz;
  int clustering_nzbins;  // number of redshift rows of the input n(z)
                          // table (not bins: clustering_nbin counts those)
  double** clustering_zdist_table;
  // Bin count clustering_zdist_table was allocated with (0 = no table),
  // with the same rule as shear_zdist_table_nbin: clustering_nbin can
  // change (set_lens_sample_size) before the next install.
  int clustering_zdist_table_nbin;
  double clustering_zdist_zall[2];  // [RANGE_MIN, RANGE_MAX] of the table
  double clustering_zdist_z[3][MAX_SIZE_ARRAYS]; // [RANGE_MIN|RANGE_MAX][bin]:
                                                 // each bin's n(z) support;
                                                 // [ZDIST_MEAN][bin]: its
                                                 // fiducial mean (zmean())
} redshiftparams;

// --------------------------------------------------------------------
// --------------------------------------------------------------------
//  EXTERN STRUCTS 
// --------------------------------------------------------------------
// --------------------------------------------------------------------

extern likepara like;

extern cosmopara cosmology;

extern tomopara tomo;

extern redshiftparams redshift;

extern sur survey;

extern pdeltapara pdeltaparams;

extern nuisanceparams nuisance;

extern lim limits;

// Fill the five unboosted variance dimensions. Leave all other fields
// and the setup counter alone.
void set_default_variance_grids(Ntab* grid);

extern Ntab Ntable;
// Setup counter: reset_Ntable_struct advances it. Code that keeps state
// for one setup (the unboosted grid sizes of the accuracy boosts, the
// n(z) selection of the sample setters) saves the value it saw and
// starts over when the counter has moved. The counter lives outside Ntab
// so the layout of the exported table stays fixed.
extern uint64_t ntable_reset_epoch;

extern FPT FPTbias;

extern FPT FPTIA;

extern FPT FPTkaiser;

// --------------------------------------------------------------------
// --------------------------------------------------------------------
//  RESET STRUCTS 
// --------------------------------------------------------------------
// --------------------------------------------------------------------

// Fresh nonzero C-side cache key. Zero is reserved for unset cache keys.
uint64_t cosmolike_next_tag(void);

// These resets write globals and must run outside parallel regions.
void reset_core_structs(void);
void reset_limits_struct(void);
void reset_like_struct(void);
void reset_survey_struct(void);
void reset_pdeltaparams_struct(void);
void reset_nuisance_struct(void);
void reset_redshift_struct(void);
// Release a single workspace on a grid change, or both at a full reset.
void free_sigma_fields_workspace(void);
void free_sigma_gauss_workspace(void);
void reset_variance_tables(void);
void reset_cosmology_struct(void);
void reset_tomo_struct(void);
void reset_Ntable_struct(void);

#ifdef __cplusplus
}
#endif
#endif // HEADER GUARD
