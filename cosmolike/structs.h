#include <stdint.h>
#include <gsl/gsl_interp2d.h>

#ifndef __COSMOLIKE_STRUCTS_H
#define __COSMOLIKE_STRUCTS_H
#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------
// SHARED COSMOLIKE STATE
//
// The global structs declared here let the physics kernels and numerical
// integration callbacks read the same model. Definitions and resets live
// in structs.c. Keep one active two-point model per process. Set up
// serially, then use OpenMP within one evaluation. Independent chains
// run in separate processes, such as MPI ranks. The bridge in
// 3pcf/threepcf.c reads this state to build immutable physical models.
//
// limits holds the physical boundaries of the tables. Ntable holds their
// sampling sizes, quadrature settings and segment layouts. cosmology holds
// the cosmological parameters, supplied power and background tables, and
// the variance workspaces built from them. redshift, tomo, nuisance, like,
// survey and gg_kwin describe the samples, model choices and
// observable calculations. Probe-specific state is declared in baryons.h,
// cmb_data_vector/structs_cmb.h and cluster_data_vector/structs_cluster.h.
//
// Most core calculations express distances in c/H0, wavenumbers in H0/c
// and power spectra in (c/H0)^3. Masses use M_sun/h, angles use radians,
// and the survey area uses deg^2. Several supplied tables retain their
// usual cosmological units. The wavenumber axes of cosmology.lnP and lnPL
// store log10(k [h/Mpc]); their values and lnPL_cb store ln(P [(Mpc/h)^3]),
// and cosmology.chi stores Mpc/h. limits.sigma_k and gg_kwin.kmax use
// h/Mpc. limits.sigma_gauss_r and like.Rmin_bias use Mpc/h.
//
// Cached quantities save the uint64_t keys of their inputs. A fresh key
// marks a change in that domain; zero is reserved for an unset cache key.
// Ntable.random changes when sampling, multipole caps or accuracy settings
// change. A cosmological step with the same sampling refreshes the physics
// keys and retains the numerical workspaces. ntable_reset_epoch advances
// in reset_Ntable_struct so the accuracy helpers can capture new baselines
// for a new setup. Mutating and resetting shared state runs serially.
//
// For example, a function caching a quantity that depends only on cosmology
// might use this pattern (tables with several inputs save several tags):
//   static uint64_t saved_tag = 0;
//   if (fdiff2(saved_tag, cosmology.random)) {
//     rebuild_table();
//     saved_tag = cosmology.random;
//   }
//
// cosmopara keeps complex FFT scratch buffers and FFTW plans as opaque
// void pointers so this shared header can be included by both C and C++
// without bringing their complex-number headers into every caller.
// ---------------------------------------------------------------------------

// ===========================================================================
// SHARED CONSTANTS AND COMPILE-TIME CAPACITIES
// ===========================================================================

// Maximum number of piecewise-uniform segments tracked for grid metadata
#define MAX_GRID_SEGMENTS 10

// Capacity of fixed-length strings such as survey.name and the power run mode.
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

// ===========================================================================
// AUXILIARY PROJECTION STATE
// ===========================================================================

// In addition to auto-spectra of lens bins, a thin-bin survey can select
// off-diagonal galaxy-clustering spectra. These arrays store the measured
// pairs in data-vector block order, with i < j and at most 512 pairs.
#define GG_CROSS_MAX_PAIRS 512

extern int gg_cross_npairs;
extern int gg_cross_i[GG_CROSS_MAX_PAIRS];
extern int gg_cross_j[GG_CROSS_MAX_PAIRS];

// Restore an empty list of measured cross-bin clustering spectra. Clearing
// the count and indices removes all off-diagonal selections without freeing
// memory, since these arrays have fixed capacity. The enclosing setup or
// pair setter refreshes dependent cache keys. Call outside OpenMP regions.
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
//   active  - 0 = off, 1 = galaxy thresholds ready, 2 = shear only
//   keep_ir - 1 = keep k <= K (the IR part), 0 = keep k > K (UV)
//   kmax    - the cut at z = 0, in h/Mpc
//   per_bin - Limber nodes: 0 = node threshold, 1 = bin (pair) one
//   Kbin    - threshold of each lens bin, in h/Mpc
//   Kpair   - threshold of each gg cross pair (npairs entries)
// ---------------------------------------------------------------------------
typedef struct gg_kwinpara
{
  // ---------------------------------------------------
  // ---------------------------------------------------
  // CACHE VARIABLES
  // ---------------------------------------------------
  // ---------------------------------------------------
  uint64_t nonce; // a new k window invalidates the saved cross spectra

  // ---------------------------------------------------
  // ---------------------------------------------------
  // WAVENUMBER WINDOW
  // ---------------------------------------------------
  // ---------------------------------------------------
  int active;
  int keep_ir;
  double kmax;
  int per_bin;
  double Kbin[MAX_SIZE_ARRAYS];
  double* Kpair;
  int npairs;
} gg_kwinpara;

extern gg_kwinpara gg_kwin; // temporary growth-scaled wavenumber window

// Release the allocated cross-pair thresholds, clear the growth-scaled
// k-window settings, and restore the usual unwindowed projection. Give
// gg_kwin.nonce a fresh value so cached cross spectra rebuild. Call
// serially outside OpenMP regions.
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
// Read the live choices without modifying the model. The getters also
// give project interfaces access without requiring the layout of Ntable
// or the core's other global structs.

// Galaxy spectra: 1 selects halo occupation distribution (HOD) spectra,
// 0 selects perturbative galaxy bias. Set by init_include_HOD_GX.
int get_include_HOD_GX(void);

// Intrinsic alignments: 1 includes the halo-model term in shear and
// galaxy-galaxy lensing. Set by init_include_halo_IA.
int get_include_halo_IA(void);

// Non-Limber galaxy clustering: 1 selects the low-rank engine, 0 the
// standard FKEM engine. Set by init_lowrank_nonlimber_gg.
int get_use_lowrank_DD_GG(void);

// Number of separable components used in the low-rank projection,
// controlling the accuracy and cost. Set by init_lowrank_nonlimber_gg.
int get_lowrank_DD_GG_nrank(void);

// Multipole cap of the FKEM non-Limber calculation (Ntable.LMAX_NOLIMBER).
// Set independently by init_lmax_nonlimber.
int get_lmax_nonlimber(void);

// Multipole cap of the low-rank galaxy-clustering projection. Set by
// init_lowrank_nonlimber_gg independently of the FKEM cap.
int get_lowrank_DD_GG_lmax(void);

// 1 selects one-loop velocity spectra in the nonlinear Kaiser
// redshift-space distortion model, 0 selects linear Kaiser.
int get_use_nonlinear_kaiser_GG(void);

// Number of measured off-diagonal galaxy-clustering pairs.
int get_gg_cross_npairs(void);

// First lens-bin index of each pair, in data-vector order.
const int* get_gg_cross_bins_i(void);

// Second lens-bin index of each pair, in the same order. Both arrays
// belong to the core and remain valid as long as the selection is unchanged.
const int* get_gg_cross_bins_j(void);

// Restore perturbative galaxy bias, disable halo intrinsic alignments,
// select FKEM and linear Kaiser, and restore the optional low-rank
// rank and multipole cap. This reset changes only projection settings;
// the enclosing setup refreshes the cache keys. Call serially outside
// OpenMP regions.
void reset_cosmo2D_switches(void);

// Slots of every [min, max] range array (limits.halo_m[], limits.k_cH0[],
// Ntable.vt[], redshift.shear_zdist_z[][], cmb.lk_wxk[], ...)
#define RANGE_MIN 0
#define RANGE_MAX 1
// third slot of redshift.clustering_zdist_z[][]: the fiducial mean
#define ZDIST_MEAN 2

// The node-count arrays Ntable.N_ell[], dCX_dlnk_nlnk[] and halo_hmf_n[][]
// store two resolutions. Evaluate the expensive calculation on the coarse
// grid and interpolate with a spline onto the dense lookup grid.
// For the angular and scale-cut grids, a coarse count of 0 selects
// evaluation at every dense node. tinker_alpha requires a coarse grid
// with at least two nodes. N_M[] uses the same layout for compatibility,
// but no table reads its coarse entry.
#define NODES_DENSE 0    // the nodes the table is read on
#define NODES_COARSE 1   // the exact-quadrature nodes; 0 = exact on
                         // every dense node

// ===========================================================================
// CORE GLOBAL STRUCT DEFINITIONS
// ===========================================================================

// ---------------------------------------------------------------------------
// FIXED PHYSICAL BOUNDS (lim, stored in limits)
//
// These ranges set the physical extent of the scale-factor, wavenumber,
// halo-mass and smoothing-radius tables. Numerical resolutions live in
// Ntable and cosmological parameters live in cosmology. The bounds are
// constant for the lifetime of this process. Setup checks their values
// and ordering before the tables are built.
// ---------------------------------------------------------------------------
typedef struct
{
  double a_min;         // smallest scale factor of the tables (structs.c:
                        // z = 40, for CMB lensing)
  double a_min_hm;      // no core file reads it
  double k_cH0[2];      // k range [RANGE_MIN, RANGE_MAX] in units of H0/c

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

// ---------------------------------------------------------------------------
// NUMERICAL SAMPLING (Ntab, stored in Ntable)
//
// Ntable is the numerical configuration shared by the core calculations.
// Most of its fields are requested numbers of nodes: increasing a grid's
// resolution generally improves interpolation at the cost of computing
// and storing more samples.
//
// Two separate accuracy controls govern the internal calculations.
// accuracy_boost scales the requested sampling sizes and some convergence
// tolerances. high_def_integration selects the quadrature rule order
// used to evaluate integrals. Finer sampling and higher-order quadrature
// resolve different sources of approximation error.
//
// The installed grid sizes farther down describe the actual input power,
// distance, growth and galaxy redshift tables provided by the likelihood.
// Their redshift axes can contain several stretches of uniform spacing.
// The counts and segment layouts in Ntable describe the shape of these
// arrays; the supplied values and coordinates live in their owning structs.
//
// A sampling or layout change refreshes Ntable.random so dependent tables
// can rebuild with new allocations. During a Markov chain Monte Carlo run
// (MCMC), new cosmological values on fixed grids only need fresh physics
// cache tags. This permits reuse of allocations and FFT plans.
//
// The separate setup counter ntable_reset_epoch advances on a full
// Ntable reset. Accuracy setters record the unboosted baseline sizes
// again for that setup, so boosts are always relative to the current
// baseline. Fixed physical domains belong to limits.
// ---------------------------------------------------------------------------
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
  int LMAX;            // highest multipole used for angular correlations

  int N_a;          // scale-factor nodes of the lensing-efficiency tables
                    // (redshift_spline.c) and of the sigma^2(M, a) rows
                    // (cosmo3D.c); boosted

  int N_k_lin;      // no core file reads it
  int N_k_nlin;     // ln k nodes of the halo-model power tables
                    // (halo_model/)

  int N_ell[2];     // [NODES_DENSE] ell nodes of the C_l tables;
                    // [NODES_COARSE] coarse exact-quadrature ell nodes of
                    // the C_ss, C_gs, C_gk and C_ks tables. Evaluate on
                    // the coarse grid and use a cubic spline to fill the
                    // dense grid; 0 evaluates all dense nodes directly.
                    // C_gg evaluates all nodes to resolve baryon acoustic
                    // oscillations.

  int Ntheta;       // number of real-space angular bins
                    // (init_binning_real_space)

  int N_M[2];       // [NODES_DENSE] ln M nodes of the sigma^2(M) halo-
                    // model table over limits.halo_m (sigma2_fields_build
                    // in cosmo3D.c adds lower-mass nodes at the same
                    // spacing); no table reads [NODES_COARSE], although
                    // structs.c, init_ntable_nm_internal and the accuracy
                    // boost still set it

  // ---------------------------------------------------
  // NON-LIMBER FFTLOG SAMPLING AND CONVERGENCE
  // ---------------------------------------------------
  int NL_Nell_block;   // no core file reads it (NL = non-Limber)
  int NL_Nchi;         // chi nodes of the non-Limber FFTLog grid
                       // (nonlimber/; NL = non-Limber)
  double NL_Nchi_boost; // NL_Nchi multiplier on top of the accuracy boost
                        // (init_nonlimber_accuracy_boost; 1 = none)
  double NL_zmax;       // upper redshift of the non-Limber FFTLog chi grid;
                        // finite and >= 4, independent of node counts

  // At high multipoles the non-Limber and Limber spectra approach each
  // other. Once their relative difference is below the tolerance, the
  // non-Limber engine can stop computing further corrections for that bin
  // and use the Limber spectrum. A value of 0 disables this early exit.
  // These are the unscaled tolerances; accuracy_boost > 1 reduces them.
  double NL_tol_gg;     // galaxy clustering w(theta)
  double NL_tol_gs;     // galaxy-galaxy lensing gamma_t(theta)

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
  // LINE-OF-SIGHT QUADRATURE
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
  // LIMBER RESPONSE GRIDS
  // ---------------------------------------------------
  // ---------------------------------------------------
  int dCX_dlnk_nlnk[2]; // [NODES_DENSE] ln k nodes of the dC_X/dlnk
                        // scale-cut tables; [NODES_COARSE] their coarse
                        // exact ln k nodes, paired with N_ell[NODES_COARSE].
                        // Evaluate on that coarse grid and use a bicubic
                        // spline to fill the dense lookup grid. A coarse
                        // count of 0 evaluates every dense node directly.
  double dCX_dlnk_k[2];  // k range [RANGE_MIN, RANGE_MAX] of the dC_X/dlnk
                         // tables

  // ---------------------------------------------------
  // ---------------------------------------------------
  // C-FAST-PT OUTPUT GRID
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

  // Mass-function table sizes, one entry per like.halo_model[0] option.
  // For HMF_TINKER_2010, tinker_alpha evaluates the normalization at
  // coarse scale-factor nodes on [0.25, 1] and interpolates with a spline
  // onto the dense lookup grid. This normalization table requires at
  // least two coarse nodes.
  int halo_hmf_n[2][MAX_SIZE_ARRAYS];

  int halo_nm;      // spectra GL mass nodes at high_def_integration 0
                    // (x2 at 1, x4 at 2, then 1024, GSL's largest
                    // tabulated rule, from 3 on; not boosted)
  int halo_nk_step; // p_gm/p_gg coarse ln k step at high_def_integration
                    // 0 (halved per rung, down to exact; not boosted)
  int halo_na_lens; // p_gm/p_gg a nodes per lens bin (boosted)
  int halo_ia_lmax; // halo IA multipole cap (Fortuna et al. 2021)
  int halo_ia_na;   // halo-model IA tables: a nodes over the source range
                    // (boosted)

  // ---------------------------------------------------
  // GAUSSIAN VARIANCE GRIDS
  // ---------------------------------------------------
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
  // REDSHIFT DISTRIBUTION SAMPLING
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

  // ---------------------------------------------------
  // PERTURBATION THEORY AND LENSING-EFFICIENCY REFINEMENTS
  // ---------------------------------------------------
  double FPT_internal_accuracy_boost; // C-FAST-PT convolution grid /
                                      // output grid (pt_cfastpt.c)
  int FPT_refinement; // multiplies the C-FAST-PT output grid intervals
                      // (init_fastpt_refinement)
  int N_a_refinement; // multiplies the N_a - 1 intervals
                      // (init_lensing_efficiency_refinement)

  // ---------------------------------------------------
  // ---------------------------------------------------
  // MULTIPOLE LIMITS
  //
  // These limits belong to Ntable because they govern the same projection
  // tables that accuracyboost refines. The boost increases N_ell, the
  // number of samples. LMIN_tab stays at 20 and the lmax_nonlimber
  // setting controls the FKEM cap separately. Both the boost and the
  // cap setter refresh Ntable.random.
  // ---------------------------------------------------
  // ---------------------------------------------------
  int LMIN_tab;      // first interpolated Limber multipole (default 20)
  int LMAX_NOLIMBER; // first Limber multipole after FKEM (default 150)

  // ---------------------------------------------------
  // ---------------------------------------------------
  // NONLINEAR MATTER POWER SPECTRUM
  // ---------------------------------------------------
  // ---------------------------------------------------
  // The likelihood supplies the actual sizes after applying its boosts.
  // Each uniform piece of the z grid has a first index and a node count.
  int lnP_nk; // number of wavenumber nodes
  int lnP_nz; // total number of redshift nodes
  int lnP_z_nseg; // number of uniform pieces of the redshift axis
  int lnP_z_seg_start[MAX_GRID_SEGMENTS]; // first node index per piece
  int lnP_z_seg_len[MAX_GRID_SEGMENTS]; // number of nodes per piece

  // ---------------------------------------------------
  // ---------------------------------------------------
  // LINEAR MATTER POWER SPECTRUM
  // ---------------------------------------------------
  // ---------------------------------------------------
  // The linear total-matter and cold-matter-plus-baryon spectra share axes.
  int lnPL_nk; // number of wavenumber nodes
  int lnPL_nz; // total number of redshift nodes
  int lnPL_z_nseg; // number of uniform pieces of the redshift axis
  int lnPL_z_seg_start[MAX_GRID_SEGMENTS]; // first node index per piece
  int lnPL_z_seg_len[MAX_GRID_SEGMENTS]; // number of nodes per piece

  // ---------------------------------------------------
  // ---------------------------------------------------
  // DISTANCE chi(a)
  // ---------------------------------------------------
  // ---------------------------------------------------
  int chi_nz; // total number of redshift nodes
  int chi_nbucket; // brackets for the inverse distance lookup a(chi)
  int chi_z_nseg; // number of uniform pieces of the redshift axis
  int chi_z_seg_start[MAX_GRID_SEGMENTS]; // first node index per piece
  int chi_z_seg_len[MAX_GRID_SEGMENTS]; // number of nodes per piece

  // ---------------------------------------------------
  // ---------------------------------------------------
  // GROWTH FACTOR
  // ---------------------------------------------------
  // ---------------------------------------------------
  int G_nz; // total number of redshift nodes
  int G_z_nseg; // number of uniform pieces of the redshift axis
  int G_z_seg_start[MAX_GRID_SEGMENTS]; // first node index per piece
  int G_z_seg_len[MAX_GRID_SEGMENTS]; // number of nodes per piece

  // ---------------------------------------------------
  // ---------------------------------------------------
  // SOURCE n(z)

  // ---------------------------------------------------
  // ---------------------------------------------------
  // Count redshift samples, including any refinement by source_boost.
  // The number of tomographic bins belongs to redshift.shear_nbin.
  int shear_nzbins;

  // ---------------------------------------------------
  // ---------------------------------------------------
  // CLUSTERING n(z)

  // ---------------------------------------------------
  // ---------------------------------------------------
  // The lens table can have its own redshift grid.
  int clustering_nzbins;

  // ---------------------------------------------------
  // ---------------------------------------------------
  // MASS VARIANCE
  // ---------------------------------------------------
  // ---------------------------------------------------
  int sigma_fields_nmass; // mass nodes including the low-mass extension
} Ntab;

// ---------------------------------------------------------------------------
// COSMOLOGY, BACKGROUND, POWER SPECTRA AND VARIANCE WORKSPACES
// (cosmopara, stored in cosmology)
//
// First come the cosmological parameters and the process-wide unit
// conversions. The supplied linear and nonlinear spectra, distances
// and growth tables follow, together with the coordinates needed for
// direct-index interpolation. Ntable holds the axis sizes and segment
// topology. A change in the supplied values refreshes cosmology.random.
//
// The final fields own the lazily built top-hat and Gaussian variance
// tables, reusable FFTLog work arrays and FFTW plans. Ordinary cosmology
// changes on fixed grids reuse the plans. reset_variance_tables releases
// both workspaces; reset_cosmology_struct also releases the supplied tables.
// ---------------------------------------------------------------------------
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

  // Unit conversions shared by every cosmology in this process.
  double coverH0;  // c/H0 in Mpc/h (2997.92458): the unit of comoving
                   // distances; set in structs.c, never reset
  double rho_crit; // = 3 H_0^2/(8 pi G), critical comoving density, in
                   // M_sun/h per (c/H0)^3; set in structs.c, never reset

  // Legacy model parameters.
  double MGSigma;  // modified-gravity parameters, 0 = GR, the only value
  double MGmu;     // set_cosmological_parameters writes; no core file
                   // reads them
  double sigma_8;  // RMS linear matter fluctuation in spheres of radius
                   // 8 Mpc/h at z = 0; no core file sets or reads it

  // ---------------------------------------------------
  // ---------------------------------------------------
  // MATTER POWER SPECTRUM DISPATCH MODE
  //
  // Pdelta and Pdelta_at_a share this choice. "linear" selects lnPL.
  // Otherwise they read lnP, whose default mode label is "Halofit".
  // The first linear evaluation records 3 so later reads can skip the
  // string comparison. A mode change or a cosmology reset restores -1.
  // ---------------------------------------------------
  // ---------------------------------------------------
  char pdelta_runmode[CHAR_MAX_SIZE]; // requested matter power spectrum
  int pdelta_dispatch_type;           // -1 = check mode, 3 = linear

  // ---------------------------------------------------
  // ---------------------------------------------------
  // The number of samples on each input axis lives in Ntable. A change
  // of cosmology on the same sampling can still move the coordinates
  // (for example, converting k to h/Mpc), so cache the offsets and
  // inverse spacings with the values supplied by that cosmology.
  //
  // NONLINEAR MATTER POWER SPECTRUM
  // size = (lnP_nk+1,lnP_nz+1)
  // z = lnP[lnP_nk,j<lnP_nz]
  // log10 k (k in h/Mpc) = lnP[i<lnP_nk,lnP_nz]
  // ln P (P in (Mpc/h)^3) = lnP[i<lnP_nk,j<lnP_nz]
  // ---------------------------------------------------
  // ---------------------------------------------------
  double** lnP;
  // The log10 k axis has uniform spacing; dimensionless redshift z may
  // have several uniform pieces. The redshift coordinates for piece s below
  // pair with Ntable.lnP_z_seg_start[s] and Ntable.lnP_z_seg_len[s].
  double  lnP_log10k_min; // first log10(k [h/Mpc])
  double  lnP_log10k_inv_dx; // inverse spacing in dimensionless log10 k
  double  lnP_z_seg_xmin[MAX_GRID_SEGMENTS]; // first redshift per piece
  double  lnP_z_seg_inv_dx[MAX_GRID_SEGMENTS]; // inverse redshift spacing

  // ---------------------------------------------------
  // ---------------------------------------------------
  // LINEAR MATTER POWER SPECTRUM
  // size = (lnPL_nk+1,lnPL_nz+1)
  // z = lnPL[lnPL_nk,j<lnPL_nz]
  // log10 k (k in h/Mpc) = lnPL[i<lnPL_nk,lnPL_nz]
  // ln P (P in (Mpc/h)^3) = lnPL[i<lnPL_nk,j<lnPL_nz]
  // ---------------------------------------------------
  // ---------------------------------------------------
  double** lnPL;
  // The log10 k axis has uniform spacing; dimensionless redshift z may
  // have several uniform pieces. The redshift coordinates for piece s below
  // pair with Ntable.lnPL_z_seg_start[s] and Ntable.lnPL_z_seg_len[s].
  double  lnPL_log10k_min; // first log10(k [h/Mpc])
  double  lnPL_log10k_inv_dx; // inverse spacing in dimensionless log10 k
  double  lnPL_z_seg_xmin  [MAX_GRID_SEGMENTS]; // first redshift per piece
  double  lnPL_z_seg_inv_dx[MAX_GRID_SEGMENTS]; // inverse redshift spacing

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
  double** chi;
  // Bucket index of the chi column for a_chi (built by
  // set_chi_bucket_index, which set_distances calls): the range
  // [chi[1][0], chi[1][chi_nz-1]] cut into chi_nbucket equal buckets;
  // chi_bucket[b] is the bracket of bucket b's lower edge.
  int*    chi_bucket;
  double  chi_bucket_min; // first distance (Mpc/h) of the bucket grid
  double  chi_bucket_inv_dx; // inverse distance spacing (h/Mpc)

  // Redshift coordinates (dimensionless z) for piece s pair with
  // Ntable.chi_z_seg_start[s] and Ntable.chi_z_seg_len[s].
  double  chi_z_seg_xmin  [MAX_GRID_SEGMENTS]; // first redshift per piece
  double  chi_z_seg_inv_dx[MAX_GRID_SEGMENTS]; // inverse redshift spacing

  // ---------------------------------------------------
  // ---------------------------------------------------
  // GROWTH FACTOR
  // ---------------------------------------------------
  // ---------------------------------------------------
  // z = G[0,j<G_nz]
  // G = G[1,j<G_nz], with D = G*a (set_growth)
  // f = G[2,j<G_nz], the growth rate dlnD/dlna at the node (set_growth
  //     computes it with a five-point stencil of G)
  double** G;
  // Redshift coordinates (dimensionless z) for piece s pair with
  // Ntable.G_z_seg_start[s] and Ntable.G_z_seg_len[s].
  // Used by f_growth, growfac, norm_growfac and norm_growfac_all.
  double  G_z_seg_xmin  [MAX_GRID_SEGMENTS]; // first redshift per piece
  double  G_z_seg_inv_dx[MAX_GRID_SEGMENTS]; // inverse redshift spacing

  // ---------------------------------------------------
  // ---------------------------------------------------
  // TOP-HAT MASS VARIANCE

  // ---------------------------------------------------
  // ---------------------------------------------------
  // Smooth the total matter and cold dark matter plus baryon spectra
  // with a spherical top hat. The halo model reads sigma^2(M,a)
  // and d ln sigma / d ln M from these tables.
  //
  // On a fixed grid, a new cosmology changes the variance and slope
  // while the FFT plans and work arrays can be reused.
  // The equations below use the field names without the
  // sigma_fields_data_ prefix.

  // ---------------------------------------------------
  // ---------------------------------------------------
  // FFTLOG GRID AND TOP-HAT SMOOTHING MASSES
  // The input power has Ntable.lnPL_nk samples in k (h/Mpc).
  // The output has Ntable.N_a rows of Ntable.sigma_fields_nmass
  // masses, including the low-mass extension for covariance integrals.
  // At row i and mass index j,
  //   a_i    = limits.a_min + i * da
  //   ln M_j = lnm0 + j * dlnm, with M in solar masses/h.
  // ---------------------------------------------------
  // ---------------------------------------------------
  int sigma_fields_data_nthreads_cap;     // workers with allocated scratch rows
  double sigma_fields_data_lnk0;          // first ln k of the last transform
  double sigma_fields_data_dlnk;          // spacing in ln k
  double sigma_fields_data_lnm0;          // first ln M, including the extension
  double sigma_fields_data_lnm1;          // last ln M
  double sigma_fields_data_dlnm;          // spacing in ln M
  double sigma_fields_data_da;            // spacing in scale factor

  // ---------------------------------------------------
  // ---------------------------------------------------
  // TOP-HAT VARIANCE AND MASS SLOPE
  // size = (2, 2, Ntable.N_a, Ntable.sigma_fields_nmass)
  // table[0][f][i][j] = ln(sigma_f^2(M_j,a_i) / a_i^2)
  // table[1][f][i][j] = d ln sigma_f / d ln M at (M_j,a_i)
  //
  // Field f = 0 uses total matter. Field f = 1 uses cold dark matter
  // and baryons when the linear P_cb spectrum is supplied. Dividing
  // by a_i^2 removes the leading growth before interpolation in a.
  // ---------------------------------------------------
  // ---------------------------------------------------
  double**** sigma_fields_data_table;

  // ---------------------------------------------------
  // ---------------------------------------------------
  // MELLIN TRANSFORM OF THE SQUARED TOP-HAT WINDOW
  // size = (2, nfft/2 + 1), where nfft is the padded FFT length
  // mellin[0][m] = tapered amplitude at Fourier mode m
  // mellin[1][m] = phase in radians at the same mode
  //
  // FFTLog expands the spectrum in powers of k. The Mellin transform
  // integrates each power against the window once for the whole grid.
  // ---------------------------------------------------
  // ---------------------------------------------------
  double** sigma_fields_data_mellin;

  // ---------------------------------------------------
  // ---------------------------------------------------
  // TOP-HAT WORK ARRAYS FOR EACH OPENMP THREAD
  // Thread t uses its own rows. nfft is the padded FFT length and
  // nradial counts the radial spline nodes including the end margins.
  //   fft_real    size = (nthreads_cap, 3, nfft)
  //   spline_work size = (nthreads_cap, 2, nradial)
  //   fft_modes   size = (2 * nthreads_cap, nfft/2 + 1)
  //
  // fft_real[t][0] holds the input. Inverse transforms fill rows 1 and
  // 2 with the variance and its ln R derivative before resampling.
  // spline_work[t][0] holds cubic coefficients and row 1 is temporary.
  // fft_modes[2*t] holds the forward transform and row 2*t+1 holds
  // its product with the integration kernel.
  // ---------------------------------------------------
  // ---------------------------------------------------
  double*** sigma_fields_data_fft_real;
  double*** sigma_fields_data_spline_work;
  void* sigma_fields_data_fft_modes;

  // ---------------------------------------------------
  // ---------------------------------------------------
  // TOP-HAT TRANSFORM KERNELS
  // size = (4, nfft/2 + 1)
  // kernel[2*f][m] weights mode m for the variance of field f.
  // kernel[2*f+1][m] weights it for d sigma_f^2 / d ln R.
  //
  // The field density sets R through M = 4 pi rho_f R^3 / 3. A new
  // density shifts the phase of the kernel even on the same mass grid.
  // The mass slope stored in table[1] is (d sigma_f^2 / d ln R)
  // divided by 6 sigma_f^2, since M is proportional to R^3.
  // ---------------------------------------------------
  // ---------------------------------------------------
  void* sigma_fields_data_kernel;

  // ---------------------------------------------------
  // ---------------------------------------------------
  // TOP-HAT FFTW PLANS
  // All threads use the same transform instructions on their own rows.
  // Replacing power values on a fixed grid reuses both plans.
  // ---------------------------------------------------
  // ---------------------------------------------------
  void* sigma_fields_data_plan_forward;   // real input to Fourier modes
  void* sigma_fields_data_plan_inverse;   // filtered modes to a radial row

  // ---------------------------------------------------
  // ---------------------------------------------------
  // GAUSSIAN VARIANCE

  // ---------------------------------------------------
  // ---------------------------------------------------
  // Smooth the total matter spectrum with a Gaussian of radius R.
  // Inverting sigma_G(R,a) = 1 gives the nonlinear radius used by
  // Halofit and BiHalofit. The slope there sets the effective index.
  //
  // Each window has its own FFT plans. A full cosmology reset frees
  // both sets of plans, tables and work arrays.
  // The equations below use the field names without the
  // sigma_gauss_data_ prefix.

  // ---------------------------------------------------
  // ---------------------------------------------------
  // FFTLOG GRID AND GAUSSIAN SMOOTHING RADII
  // The input power has Ntable.lnPL_nk samples in k (h/Mpc).
  // The output has Ntable.sigma_gauss_na rows of Ntable.sigma_gauss_nr
  // radii. At row i and radius index j,
  //   a_i    = limits.a_min + i * da
  //   ln R_j = lnr0 + j * dlnr, with R in Mpc/h.
  // The endpoints of R are limits.sigma_gauss_r[RANGE_MIN/MAX].
  // ---------------------------------------------------
  // ---------------------------------------------------
  int sigma_gauss_data_nthreads_cap;      // workers with allocated scratch rows
  double sigma_gauss_data_lnk0;           // first ln k of the last transform
  double sigma_gauss_data_dlnk;           // spacing in ln k
  double sigma_gauss_data_lnr0;           // first ln R
  double sigma_gauss_data_dlnr;           // spacing in ln R
  double sigma_gauss_data_da;             // spacing in scale factor

  // ---------------------------------------------------
  // ---------------------------------------------------
  // GAUSSIAN VARIANCE AND RADIAL SLOPE
  // size = (2, Ntable.sigma_gauss_na, Ntable.sigma_gauss_nr)
  // table[0][i][j] = ln(sigma_G^2(R_j,a_i) / a_i^2)
  // table[1][i][j] = d ln sigma_G^2 / d ln R at (R_j,a_i)
  //
  // The Gaussian window weights the linear total-matter power by
  // exp(-(k R)^2). The slope at the nonlinear radius gives the
  // effective spectral index n_eff = -3 - d ln sigma_G^2 / d ln R.
  // ---------------------------------------------------
  // ---------------------------------------------------
  double*** sigma_gauss_data_table;

  // ---------------------------------------------------
  // ---------------------------------------------------
  // INVERSE TABLE FOR THE NONLINEAR RADIUS
  // inverse   size = (Ntable.sigma_gauss_na, Ntable.sigma_gauss_ninv)
  // inverse_y size = (Ntable.sigma_gauss_na, 2)
  //
  // At a fixed a_i the variance decreases as R increases. Restore the
  // factor a_i^2 from table[0] before forming y = ln sigma_G^2.
  //   y_j = inverse_y[i][0] + j * inverse_y[i][1]
  //   inverse[i][j] = ln R at which ln sigma_G^2(R,a_i) = y_j
  // Reading this row at y = 0 gives ln R_NL, since sigma_G(R_NL) = 1.
  // ---------------------------------------------------
  // ---------------------------------------------------
  double** sigma_gauss_data_inverse;
  double** sigma_gauss_data_inverse_y;

  // ---------------------------------------------------
  // ---------------------------------------------------
  // GAUSSIAN WORK ARRAYS FOR EACH OPENMP THREAD
  // Thread t uses its own rows. nfft is the padded FFT length and
  // nradial counts the radial spline nodes including the end margins.
  //   fft_real    size = (nthreads_cap, 3, nfft)
  //   spline_work size = (nthreads_cap, 2, nradial)
  //   fft_modes   size = (2 * nthreads_cap, nfft/2 + 1)
  //
  // fft_real[t][0] holds the input. Inverse transforms fill rows 1 and
  // 2 with the variance and its ln R derivative before resampling.
  // spline_work[t][0] holds cubic coefficients and row 1 is temporary.
  // fft_modes[2*t] holds the forward transform and row 2*t+1 holds
  // its product with the integration kernel.
  // ---------------------------------------------------
  // ---------------------------------------------------
  double*** sigma_gauss_data_fft_real;
  double*** sigma_gauss_data_spline_work;
  void* sigma_gauss_data_fft_modes;

  // ---------------------------------------------------
  // ---------------------------------------------------
  // GAUSSIAN TRANSFORM KERNELS
  // size = (2, nfft/2 + 1)
  // kernel[0][m] weights mode m for sigma_G^2.
  // kernel[1][m] weights it for d sigma_G^2 / d ln R.
  // The radius grid is fixed by limits and Ntable, so the same kernels
  // serve a new cosmology on the same k grid.
  // ---------------------------------------------------
  // ---------------------------------------------------
  void* sigma_gauss_data_kernel;

  // ---------------------------------------------------
  // ---------------------------------------------------
  // GAUSSIAN FFTW PLANS
  // All threads use the same transform instructions on their own rows.
  // Replacing power values on a fixed grid reuses both plans.
  // ---------------------------------------------------
  // ---------------------------------------------------
  void* sigma_gauss_data_plan_forward;    // real input to Fourier modes
  void* sigma_gauss_data_plan_inverse;    // filtered modes to a radial row
} cosmopara;

// ---------------------------------------------------------------------------
// ONE-LOOP PERTURBATION THEORY TABLES (FPT)
//
// FPTbias and FPTIA store the galaxy-bias and nonlinear intrinsic-alignment
// spectra, and FPTkaiser stores the nonlinear redshift-space distortion
// templates. C-FAST-PT computes the convolutions of the linear matter
// power on a logarithmic wavenumber grid of N_int nodes. When the output
// grid uses a different number N, the internal result is interpolated
// onto that grid. At equal resolution, each IA or bias table uses the
// same allocation for its internal and output grid. The Python FAST-PT
// path can install its own tables.
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// ASTROPHYSICAL AND OBSERVATIONAL NUISANCE PARAMETERS
// (nuisanceparams, stored in nuisance)
//
// These parameters describe the relation of galaxies to matter, their
// intrinsic shape correlations, and observational uncertainties such as
// shifts in the redshift distribution and shear calibration. The separate
// cache keys let a change in one domain (for example, galaxy bias) reuse
// quantities independent of that domain (for example, gravitational shear).
// The keys distinguish intrinsic alignment, source and lens
// photo-z, galaxy-bias/HOD and gas inputs. Shear calibration is applied
// when assembling the data vector, so it needs no independent cache key.
// ---------------------------------------------------------------------------
typedef struct
{
  // ---------------------------------------------------
  // ---------------------------------------------------
  // CACHE VARIABLES
  // ---------------------------------------------------
  // ---------------------------------------------------
  uint64_t random_photoz_shear;
  uint64_t random_photoz_clustering;
  uint64_t random_ia;       // NLA/TATT and halo IA share one key for
                            // ia, ia_halo, ia_red and ia_hod
  uint64_t random_galaxy_bias;
  uint64_t random_gas;      // gas parameters (u_KS, not compiled)

  // ---------------------------------------------------
  // ---------------------------------------------------
  // INTRINSIC ALIGNMENT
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
  // ---------------------------------------------------
  // HALO-MODEL INTRINSIC ALIGNMENT (Fortuna et al. 2021; halo_ia.c)
  // ---------------------------------------------------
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

// ---------------------------------------------------------------------------
// LIKELIHOOD CONFIGURATION AND MODEL CHOICES (likepara, stored in like)
//
// A survey selects the measured probes, their angular or Fourier binning,
// and the physical models used for projection and galaxy bias. In Fourier
// space like.ell records the multipole centers of the data-vector bands;
// Ntable separately controls the core interpolation grids.
// ---------------------------------------------------------------------------
typedef struct
{
  int Ncl;               // number of Fourier multipole band centers

  int Ncos;              // number of cosmological parameters (unused by core)
  int Ndata;             // reserved length of the data vector

  int lrange[2];         // multipole range [RANGE_MIN, RANGE_MAX] of the
                         // Fourier bands (like.ell: Ncl log-spaced centers)
  double* ell;           // Ncl band-center multipoles, freed on reset

  double cosmax;          // no core file reads it

  double Rmin_bias;       // smallest scale trusted by the galaxy bias
                          // model, in Mpc/h: the clustering scale cut
                          // keeps k < 2 pi / Rmin_bias (redshift_spline.c)
  double Rmin_shear;      // no core file reads it
  int lmax_shear;         // highest shear-shear multipole, written by
                          // init_binning_fourier
  int bias;               // no core file reads it

  int probe[10];        // 1 includes this observable in the data vector
                        // [0] cosmic shear (xi+/-, C_ss)
                        // [1] galaxy-galaxy lensing (gamma_t, C_gs)
                        // [2] galaxy clustering (w, C_gg)
                        // [6] galaxy x thermal Sunyaev-Zeldovich (tSZ)
                        // [7] shear x tSZ
                        // [9] tSZ auto-correlation

  int adopt_limber[2];  // 1 uses Limber at every multipole
                        // 0 uses the non-Limber calculation at low l
                        // [0] galaxy clustering (gg)
                        // [1] galaxy-galaxy lensing (gs)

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

// ---------------------------------------------------------------------------
// SURVEY FOOTPRINT AND NOISE PROPERTIES (sur, stored in survey)
//
// Survey area, source and lens densities, and intrinsic shape noise set
// the statistical precision of the measured correlations. The conversion
// factors allow covariance and projection calculations to use steradians
// and radians with the survey quantities supplied in astronomical units.
// ---------------------------------------------------------------------------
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
                                  // Update nuisance.random_ia on a change.
  char name[CHAR_MAX_SIZE];        // survey label
} sur;

// ---------------------------------------------------------------------------
// TOMOGRAPHIC PAIR COUNTS AND GGL EXCLUSIONS (tomopara, stored in tomo)
//
// Tomographic measurements correlate galaxies in redshift bins. The
// counts determine how many spectra occupy each data-vector block:
// both auto- and cross-bin shear pairs, selected lens-source pairs
// for galaxy-galaxy lensing (GGL) and the lens clustering pairs.
// random_ggl identifies the selected lens-source map so a change in
// the exclusions or bins invalidates the saved pair indices.
// ---------------------------------------------------------------------------
typedef struct
{
  // ---------------------------------------------------
  // ---------------------------------------------------
  // CACHE VARIABLES
  // ---------------------------------------------------
  // ---------------------------------------------------
  // A change in the bins or excluded pairs refreshes this key.
  // test_zoverlap, ZL, ZS and N_ggl then rebuild the lens-source map.
  uint64_t random_ggl;

  // ---------------------------------------------------
  // ---------------------------------------------------
  // TOMOGRAPHIC POWER SPECTRA
  // ---------------------------------------------------
  // ---------------------------------------------------
  int shear_Npowerspectra;      // shear-shear pairs
  int ggl_Npowerspectra;        // lens-source pairs used for galaxy lensing
  int clustering_Npowerspectra; // galaxy clustering pairs

  // ---------------------------------------------------
  // ---------------------------------------------------
  // EXCLUDED LENS-SOURCE PAIRS
  // ---------------------------------------------------
  // ---------------------------------------------------
  int* ggl_exclude;  // (lens0, source0, lens1, source1, ...) pairs to omit
  int N_ggl_exclude; // number of omitted pairs
} tomopara;

// ---------------------------------------------------------------------------
// TOMOGRAPHIC REDSHIFT DISTRIBUTIONS n(z) (redshiftparams, stored in redshift)
//
// Source galaxies supply shapes for shear; lens galaxies supply positions
// for clustering and galaxy-galaxy lensing. Their redshift tables
// have one row per tomographic bin followed by a common redshift row.
// For ntomo bins and nzbins sampled redshifts, the table has shape
// (ntomo + 1) x nzbins. The redshift-node counts live in Ntable.
//
// The two cache keys separately track the supplied source and lens
// distributions. Each sample also records the redshift support of its
// bins; lens bins carry their fiducial mean redshifts for pivot choices.
// Photo-z shifts and stretches belong to nuisance.
// ---------------------------------------------------------------------------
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
  int shear_photoz;       // legacy mode flag, set to 4 when bins are declared
  double** shear_zdist_table; // source densities and common redshift row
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
  int clustering_photoz; // legacy mode flag, set to 4 when bins are declared
  double** clustering_zdist_table; // lens densities and common redshift row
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

// ===========================================================================
// EXTERN GLOBAL DECLARATIONS
// ===========================================================================

extern likepara like;             // observable layout and model selections

extern cosmopara cosmology;       // cosmology, background and variance tables

extern tomopara tomo;             // bin-pair counts and exclusions
extern redshiftparams redshift;   // supplied source and lens n(z) tables

extern sur survey;                // footprint, galaxy density and noise
extern nuisanceparams nuisance;   // astrophysical and measurement parameters

extern const lim limits;          // physical table boundaries

extern Ntab Ntable; // numerical resolutions, grid layouts and cache key

// Setup counter: reset_Ntable_struct advances it. Code that keeps state
// for one setup (the unboosted grid sizes of the accuracy boosts, the
// n(z) selection of the sample setters) saves the value it saw and
// starts over when the counter has moved. The counter lives outside Ntab
// so the layout of the exported table stays fixed.
extern uint64_t ntable_reset_epoch;

extern FPT FPTbias;   // one-loop galaxy-bias spectra
extern FPT FPTIA;     // nonlinear intrinsic-alignment spectra
extern FPT FPTkaiser; // nonlinear Kaiser RSD templates

// ===========================================================================
// GRID METADATA AND DEFAULT VARIANCE SAMPLING
// ===========================================================================

// ---------------------------------------------------------------------------
// Fill the requested default, unboosted variance-grid dimensions.
//
// N_a gives the scale-factor nodes of the top-hat mass variance and
// lensing-efficiency tables. N_M[NODES_DENSE] (the first entry of N_M)
// gives the log-mass nodes of the top-hat variance. sigma_gauss_nr and
// sigma_gauss_na give the radial and scale-factor nodes of the Gaussian
// variance, and sigma_gauss_ninv gives the nodes of its inverse table
// used to find the nonlinear radius.
//
// The destination is an Ntab pointer so that reset_Ntable_struct can
// initialize &Ntable and the three-point correlation function (3PCF)
// driver can query the same default sizes using a local Ntab. The
// helper changes only these five fields in *grid; it does not refresh
// Ntable.random or advance ntable_reset_epoch. Passing &Ntable requires
// serial execution outside OpenMP regions.
// ---------------------------------------------------------------------------
void set_default_variance_grids(Ntab* grid);

// ---------------------------------------------------------------------------
// Record the dimensions of an installed matter power table.
//
// Ntable holds the number of k and z nodes while cosmology holds the
// actual ln P(k,z) values. At each proposed MCMC step the likelihood
// often installs a new power spectrum on the same (nk,nz) grid.
// Keeping Ntable.random unchanged in this case allows CosmoLike to
// reuse numerical allocations, scratch arrays and FFTW plans.
//
// If nk or nz changes, issue a fresh Ntable.random so dependent
// tables can resize their allocations. The caller separately refreshes
// cosmology.random when replacing the physical values. Call serially
// outside OpenMP regions.
// ---------------------------------------------------------------------------
void set_power_grid_size(
    int linear, // 1 for lnPL, 0 for lnP
    int nk,     // wavenumber nodes
    int nz      // redshift nodes
  );

// ---------------------------------------------------------------------------
// Detect the consecutive uniform pieces of an installed redshift axis.
//
// For example, a cosmological distance table can use fine uniform z
// spacing over galaxy redshifts [0, 5] and wider uniform steps out to
// z = 1100 for CMB lensing. Adjacent pieces share their boundary node.
// After selecting piece s, a reader can compute the local interval
// index with one scale and offset:
//   idx = start[s] + (int) ((z - zmin[s]) * inv_dz[s])
// This direct indexing avoids searching all redshift nodes on each
// interpolation call.
//
// Ntable holds the layout (piece count, first node indices and lengths).
// Cosmology holds the actual grid coordinates (zmin and inv_dz). If a
// piece boundary moves to another node, its start or length changes,
// even when the total nz stays fixed. Refresh Ntable.random in that
// case so layout-dependent tables rebuild.
//
// Each of the four output arrays below has capacity MAX_GRID_SEGMENTS.
// Call serially outside OpenMP regions.
// ---------------------------------------------------------------------------
void set_redshift_grid_segments(
    const double* z, // strictly increasing redshift array of length nz
    int nz,          // number of nodes (at least 2)
    int* nseg,       // out: number of uniform pieces in Ntable
    int* start,      // out: first node index of each piece in Ntable
    int* length,     // out: node count of each piece in Ntable
    double* zmin,    // out: first redshift of each piece in cosmology
    double* inv_dz,  // out: inverse spacing of each piece in cosmology
    const char* name // table name for diagnostic messages
  );

// ---------------------------------------------------------------------------
// Record the node count of an installed one-dimensional redshift axis.
//
// Pass &Ntable.chi_nz for the distance table, &Ntable.G_nz for the growth
// table, &Ntable.shear_nzbins for the source distributions, or
// &Ntable.clustering_nzbins for the lens distributions. Set nz = 0 if
// the table is being cleared during reset.
//
// Only a changed count refreshes Ntable.random; using the same count
// avoids invalidating sampling-dependent tables at every MCMC step.
// Call serially outside OpenMP regions.
// ---------------------------------------------------------------------------
void set_redshift_grid_size(
    int* count, // installed node count in Ntable
    int nz      // redshift nodes
  );

// ===========================================================================
// CACHE-TAG GENERATOR AND RESET FUNCTIONS
// ===========================================================================

// ---------------------------------------------------------------------------
// Generate a fresh nonzero uint64_t cache tag. Zero identifies a quantity
// whose input has not yet been recorded. Generating a tag is atomic, so
// callers in different threads can obtain different values. Assigning
// the result to shared model state must happen serially.
// ---------------------------------------------------------------------------
uint64_t cosmolike_next_tag(void);

// ---------------------------------------------------------------------------
// Restore the shared setup in dependency order. Release the installed
// input tables and both variance workspaces, restore sampling and model
// defaults, clear the likelihood selection and survey configuration.
// Refresh the affected physics and sampling cache tags and advance
// ntable_reset_epoch so the next setup reloads its own accuracy baselines.
// Probe-specific structs have their own resets. Call outside OpenMP.
// ---------------------------------------------------------------------------
void reset_core_structs(void);

// ---------------------------------------------------------------------------
// Verify the fixed physical ranges once per setup, before any tables
// use them. Report the offending field and stop on invalid bounds.
// The check changes no state or cache keys.
// ---------------------------------------------------------------------------
void check_limits_struct(void);

// ---------------------------------------------------------------------------
// Free the allocated Fourier band centers, clear data-vector sizes,
// scale cuts and probe selections. Restore the default projection choices
// and the Tinker 2010 mass function and halo bias, Bhattacharya 2013
// concentration and Navarro-Frenk-White (NFW) halo profile.
// No dedicated cache tag belongs to like. Call serially outside OpenMP.
// ---------------------------------------------------------------------------
void reset_like_struct(void);

// ---------------------------------------------------------------------------
// Clear survey measurements (area, angular densities, intrinsic shape
// noise and magnitude limit) and the survey name. Restore the geometric
// factors area_conversion_factor and n_gal_conversion_factor so the
// projection and covariance calculations can convert square degrees and
// square arcminutes into steradians. Survey has no dedicated cache tag.
// Call serially outside OpenMP regions.
// ---------------------------------------------------------------------------
void reset_survey_struct(void);

// ---------------------------------------------------------------------------
// Zero the nuisance parameter arrays, restoring photo-z stretches to 1.0
// so they preserve the redshift distribution widths. Restore the default
// intrinsic-alignment choices and their Bridle & King normalization.
// Refresh the independent intrinsic-alignment, source and lens photo-z,
// galaxy-bias and gas cache tags to invalidate their dependent tables.
// Call serially outside OpenMP regions.
// ---------------------------------------------------------------------------
void reset_nuisance_struct(void);

// ---------------------------------------------------------------------------
// Release the source and lens redshift-distribution tables. Clear the
// number of bins, input redshift grid sizes, support limits and fiducial
// lens-bin means. Refresh redshift.random_shear and
// redshift.random_clustering; clear the installed counts in Ntable and
// refresh Ntable.random if either count was nonzero. Call serially
// outside OpenMP regions.
// ---------------------------------------------------------------------------
void reset_redshift_struct(void);

// ---------------------------------------------------------------------------
// Destroy the top-hat mass-variance FFTW plans and free the output
// variance and slope table, transform kernels and per-thread work arrays.
// Clear the workspace pointers and grid metadata, including the derived
// Ntable.sigma_fields_nmass. Cache tags remain valid because the supplied
// physics and requested sampling are unchanged. The NULL table pointer
// makes the next reader allocate and build the workspace afresh.
// Call serially outside OpenMP regions.
// ---------------------------------------------------------------------------
void free_sigma_fields_workspace(void);

// ---------------------------------------------------------------------------
// Destroy the Gaussian-variance FFTW plans and free the variance and
// radial-slope tables, inverse nonlinear-radius tables, kernels and
// per-thread work arrays. Clear the workspace pointers and metadata.
// The reader rebuilds when it sees the empty workspace. Cache tags
// stay intact because the supplied inputs have not changed.
// Call serially outside OpenMP regions.
// ---------------------------------------------------------------------------
void free_sigma_gauss_workspace(void);

// ---------------------------------------------------------------------------
// Release both derived variance workspaces, including their FFTW plans
// and work arrays. Retain the supplied cosmological tables, requested
// sampling and their cache tags. The NULL workspace pointers trigger
// reconstruction on the next variance read. Call outside OpenMP regions.
// ---------------------------------------------------------------------------
void reset_variance_tables(void);

// ---------------------------------------------------------------------------
// Release both variance workspaces and the supplied nonlinear and linear
// power spectra, comoving distance and growth tables. Clear cosmological
// parameters and grid coordinates, preserving the process-wide unit
// conversions coverH0 and rho_crit. Restore the Halofit default and
// clear the saved power selection. Issue a fresh cosmology.random and
// clear the installed axis layouts in Ntable, refreshing Ntable.random
// when an installed grid is removed. Call serially outside OpenMP.
// ---------------------------------------------------------------------------
void reset_cosmology_struct(void);

// ---------------------------------------------------------------------------
// Clear the counts of tomographic spectra and free the allocated list
// of excluded lens-source pairs. Give tomo.random_ggl a fresh value so
// galaxy-galaxy lensing rebuilds its pair-index maps. Call serially
// outside OpenMP regions.
// ---------------------------------------------------------------------------
void reset_tomo_struct(void);

// ---------------------------------------------------------------------------
// Restore the requested numerical grid sizes, accuracy settings and
// sampling tolerances. Refresh Ntable.random so dependent allocations
// and tables rebuild, and advance ntable_reset_epoch so accuracy setters
// capture the unboosted defaults during the next setup. Retain the
// installed input dimensions until their owning structs release or replace
// the corresponding tables. Call serially outside OpenMP regions.
// ---------------------------------------------------------------------------
void reset_Ntable_struct(void);

#ifdef __cplusplus
}
#endif
#endif // HEADER GUARD
