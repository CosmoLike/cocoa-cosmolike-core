#ifndef COSMOLIKE_THREEPCF_H
#define COSMOLIKE_THREEPCF_H

#include <stdint.h>
#include "physics_3pcf.h"

#ifdef __cplusplus
extern "C" {
#endif

// Bridge between Cosmolike's global structs and the three-point (3PCF)
// physics model. The model (physics_3pcf.h) owns immutable copies of
// plain physical tables and does not depend on the struct layout. This
// bridge reads the structs, adapts units and layout at the boundary,
// and assembles the physics_input_3pcf that physics_create_3pcf
// consumes.
//
// Two-point integration callbacks read one shared model, so successive
// MCMC steps can reuse workspaces on the same grid. Here a separate
// handle can keep each physical model alive, for example to compare two
// feedback choices. Serial setup protects the shared inputs while cache
// keys identify which tables the bridge needs to refresh.
//
// Two input tiers feed the model and the separate IA (intrinsic
// alignment) translation:
//
//   struct-read tier - quantities an ordinary Cosmolike likelihood
//     already installs into the global structs:
//       - nonlinear power and the z = 0 linear power row
//         (cosmology.lnP, cosmology.lnPL);
//       - comoving distance and its redshift derivative (cosmology.chi);
//       - growth factor (cosmology.G), matter density (cosmology.Omega_m);
//       - source densities (redshift.shear_zdist_table);
//       - IA amplitudes (nuisance.ia).
//
//   supplied tier - quantities no global struct holds:
//       - line-of-sight start and order, model resolution controls;
//       - the scalars ns, sigma8, w0 and wa;
//       - pixel window and paired baryonic-feedback response;
//       - shifted source densities when photo-z shifts are active;
//       - IA prescription selectors.
//
// Each supplied-tier setter stores an owned copy (the bridge alone frees
// it, on replacement and on reset). It compares the incoming values with
// the stored ones exactly, without a tolerance, and redraws the bridge
// nonce when a model input changed. Query-only IA choices do not rebuild
// the model.
//
// A nonce is a fresh unique number drawn whenever an input changes, so
// a cache that still holds the previous number can tell, by one
// comparison, that its input moved.
//
// Cache invalidation: threepcf_bridge_refresh guards the assembled input
// with two tiers:
//   - allocation tier: every table count, compared as integers;
//   - refill tier: cosmology.random, redshift.random_shear,
//     nuisance.random_photoz_shear, Ntable.random and the bridge nonce,
//     compared with the values saved at the previous assembly.
//
// reset_threepcf_core_bridge clears the supplied tier, the snapshot and
// the nonce, so a fresh setup can never read a previous model's state.
// initial_setup calls it in full-core builds, and so does the module's
// own initial_setup binding.
//
// Units at the boundary: the structs store log10 k with k in h/Mpc,
// ln P with P in (Mpc/h)^3, and chi in Mpc/h, which are already the
// model's units. The only numeric conversions are
//   - pow(10, log10 k) and exp(ln P);
//   - the dz/dchi finite difference;
//   - the growth conversion D = G * a.
// IA amplitudes use the same convention in both codes. No c/H0 (coverH0)
// rescaling enters: the power and distance structs never store those
// units.
//
// Threading: every function here mutates file-scope state and must run
// outside parallel regions, from one thread, exactly like the set_
// C++ physics setters.

// ---------------------------------------------------------------------------
// Supplied tier. Each setter validates its input (NaN and size checks
// abort through log_fatal), stores an owned copy, and redraws the
// model-input nonce only when a model input actually changed. An MCMC
// (Markov chain Monte Carlo) sampler that resends identical arrays
// therefore never invalidates the cached model.
//
// IA amplitudes, the feedback amplitude and the IA prescription
// selectors belong to queries. After changing them, translate the IA
// state again (threepcf_bridge_ia_from_core); threepcf_bridge_refresh
// keeps returning NULL because the immutable model's inputs did not
// change. The module's Python bindings expose the pair as
// ia_parameters_from_core and model_from_core.
// ---------------------------------------------------------------------------

// Background scalars the structs do not hold: the spectral index ns,
// the z = 0 amplitude sigma8, and the dark-energy equation of state
// w(a) = w0 + wa (1 - a). The model input reads none of them; the
// bridge keeps them for its change test.
//
// A change marks the supplied matter bispectrum as out of date: the
// next threepcf_bridge_refresh refuses to build until
// threepcf_bridge_set_baseline_bispectrum supplies a table again.
void threepcf_bridge_set_scalars(
  double ns,     // primordial spectral index
  double sigma8, // linear fluctuation amplitude at z = 0
  double w0,     // dark-energy equation of state today
  double wa      // its evolution in w(a) = w0 + wa (1 - a)
);

// Line-of-sight integral: its lower redshift end and the order of its
// Gauss-Legendre rule (physics_3pcf.h documents the contract:
// 0 < zmin < last background redshift, n >= 2). The model refuses to
// build before this setter has run.
void threepcf_bridge_set_los(
  double zmin, // lower redshift end of the line of sight
  int n        // Gauss-Legendre order
);

// Model preparation resolution (physics_3pcf.h documents each knob).
// The defaults match the Python constructor's: kernel_nz = 101,
// source_readers = 0, table_boost = 8.
void threepcf_bridge_set_resolution(
  int kernel_nz,      // internal lensing-kernel redshift resolution
  int source_readers, // 1 keeps cubic source reads for comparisons
  int table_boost     // dense-grid refinement factor; zero means eight
);

// Shifted source densities on their own redshift axis. Python applies
// the photo-z shifts: it interpolates n(z - delta z), pins the observer
// sample and renormalizes with NumPy's pairwise-summed trapezoid. That
// reduction order is a NumPy implementation detail, so the bridge never
// reproduces it in C and stores the shifted result instead.
//
// While a supplied set is stored, the model uses it and ignores
// redshift.shear_zdist_table. Passing (NULL, NULL, 0, 0) clears the
// override; the struct-read path then requires every stored photo-z
// shift nuisance.photoz[0][0][i] to be exactly zero.
void threepcf_bridge_set_sources(
  const double* source_z, // source redshifts [nsource], increasing
  const double* sources,  // densities per unit z [nbin, nsource]
  int nbin,               // tomographic source bins
  int nsource             // source redshift nodes
);

// Angular pixel window W(ell) at integer ell = 0 .. n - 1
// (physics_window_value_3pcf documents the read convention). Passing
// (NULL, 0) clears it; no window is a valid state.
void threepcf_bridge_set_pixel_window(
  const double* window, // W(ell) samples [n], or NULL
  int n                 // sample count, or zero
);

// Paired hydro/DMO feedback response tables (hydro: a hydrodynamic
// simulation with baryons; DMO: its dark-matter-only twin;
// physics_3pcf.h documents every axis) plus the shared log-response
// amplitude the downstream IA dictionary carries. Passing NULL axes
// with zero counts clears the response.
//
// amplitude only travels into threepcf_bridge_ia_from_core's output;
// the model tables themselves stay dark-matter-only, as the module
// requires. An amplitude-only change keeps the stored arrays and model.
// A table replacement copies all inputs before releasing the previous
// storage, so a borrowed bridge view may be resubmitted with a new boost.
void threepcf_bridge_set_feedback(
  const double* z,              // redshift nodes [nz]
  int nz,                       // redshift count
  const double* logk,           // log(k/[h/Mpc]) nodes [nk]
  int nk,                       // wave-number count
  const double* logu,           // log(u) nodes [nu]
  int nu,                       // side-ratio count
  const double* v,              // v nodes [nv]
  int nv,                       // shape-coordinate count
  const double* log_power,      // ln R_P [nz, nk]
  const double* log_bispectrum, // ln R_B [nz, nk, nu, nv]
  int boost,                    // dense intervals per loaded interval
  int clamp,                    // 0 refuses out-of-domain; 1 clamps
  double amplitude              // shared log-response amplitude
);

// Install an absolute matter bispectrum B table and the matter
// fraction Omega_m(z) on the core nonlinear-power redshift axis. Every
// input is copied. A NULL baseline clears B and leaves the bridge
// incomplete.
// The table is certified against the current cosmology and the five
// shared variance grid counts. After changing either, the caller must
// resupply a matching B (even identical B values are accepted), since
// an external bispectrum producer may use the shared variance tables.
// Changes to unrelated numerical grids do not require recertification.
//
// Compatibility: sigma8 fills the sigma8 field of physics_input_3pcf,
// which never rescales P (physics_3pcf.h); the bridge also compares it
// in the change test.
void threepcf_bridge_set_baseline_bispectrum(
  const baseline_input_3pcf* baseline, // supplied absolute B, or NULL
  const double* omega_m_z, // Omega_m(z) on the core background z [nz]
  int nz, // background count; zero when clearing
  double sigma8 // positive compatibility scalar; unused when clearing
);

// IA prescription selectors of physics_ia_3pcf (physics_3pcf.h
// documents each integer). Defaults match physics_default_ia_3pcf:
// power_mode = 1, ct_mode = 0, suppress_only = 0. These change queries;
// the immutable model already prepares inputs for every power mode.
void threepcf_bridge_set_prescriptions(
  int power_mode,   // 0 linear D^2; 1 nonlinear(z=0) D^2; 2 full table
  int ct_mode,      // 0 physical Ct = C1*ct (fastnc); 1 Ct = ct
  int suppress_only // cap the baryon transfer at one before scaling
);

// ---------------------------------------------------------------------------
// Struct-read conversions and the cached-input factory.
// ---------------------------------------------------------------------------

// Copy the ordinary core's IA amplitudes, normalization and pivot.
// Both probes use c1rho = 0.01389 and z_pivot = 0.62 by default; no
// normalization conversion takes place at the production boundary.
//
// Guards: requires nuisance.IA == IA_REDSHIFT_EVOLUTION and
// nuisance.IA_MODEL == IA_MODEL_TATT. TATT is the tidal alignment and
// tidal torquing model; NLA, the nonlinear linear alignment model, is
// its tidal-alignment-only limit.
//
// Refused (log_fatal, exit) rather than silently misread:
//   - IA_REDSHIFT_BINNING: the slot nuisance.ia[1][2] then holds the
//     per-bin tidal-torque amplitude A_2 of shear bin 2, not the
//     velocity-shear amplitude C_t;
//   - a leftover per-bin b_TA table whose entries differ: one scalar
//     b_TA cannot represent it.
void threepcf_bridge_ia_from_core(
  physics_ia_3pcf* parameters // receives the translated parameters
);

// Assemble the model input from the two tiers when the two-tier guard
// says the previous assembly is out of date.
//   - Returns NULL when the stored snapshot still matches every count
//     and cache key: the caller keeps its current model. IA/query-only
//     changes also return NULL; translate the current IA state
//     separately even when the model owner and generation stay the same.
//   - Otherwise returns the assembled input. The bridge then owns the
//     pointed-to scratch arrays until the next refresh or reset, has
//     saved the new keys and has advanced the build generation.
//
// The caller must create the new model from the returned input before
// calling any bridge function again, and must do so outside parallel
// regions (physics_create_3pcf's contract).
//
// Refuses (log_fatal, exit): a missing or out-of-date matter bispectrum,
// a missing line of sight, missing power, distance or growth tables,
// and redshift or wave-number grids that disagree.
const physics_input_3pcf* threepcf_bridge_refresh(void);

// Build generation: starts at zero, advances on every non-NULL
// threepcf_bridge_refresh return. Lets callers and tests observe
// rebuilds without comparing pointers.
uint64_t threepcf_bridge_generation(void);

// Node counts of the shared variance tables. They are independent of
// the redshifts and masses a snapshot later requests: the tables
// cover fixed ranges and the snapshot interpolates on them. A caller
// can copy these baseline counts, refine the axes it cares about and
// install all five together. Reinstalling the same counts is a cache
// hit.
typedef struct {
  int mass_nodes; // top-hat ln(M) nodes over the ordinary halo mass range
  int scale_factor_nodes; // top-hat scale-factor rows, Ntable.N_a
  int gaussian_radius_nodes; // Gaussian ln(R) nodes
  int gaussian_scale_factor_nodes; // Gaussian scale-factor rows
  int gaussian_inverse_nodes; // ln(R) as a function of ln(sigma_G^2)
} threepcf_variance_sampling;

// Return the five reset defaults without changing the installed state.
threepcf_variance_sampling threepcf_core_default_variance_sampling(void);

// Return the five current node counts of the shared variance tables.
threepcf_variance_sampling threepcf_core_variance_sampling(void);

// Install all five node counts together; each must be at least two.
// Unchanged counts keep the shared tables. A change redraws Ntable.random,
// so the variance tables and the bridge guard rebuild on next use.
void threepcf_core_set_variance_sampling(
  const threepcf_variance_sampling* sampling // complete desired node counts
);

// Copy variance quantities from the installed total-matter power table
// into buffers the caller owns; later cosmology changes cannot alter
// them. This serial preparation may fill the shared cosmo3D caches.
//
// include_fit = 0 skips the Gaussian tables and all three fit outputs.
// With masses, reference_rho fixes the smoothing-radius convention
//
//   R^3 = 3 M / (4 pi reference_rho);
//
// zero selects the core matter density. The returned value is that core
// density, in (Msun/h)/(Mpc/h)^3.
double threepcf_core_variance_snapshot(
  int nz, // number of requested redshifts, at least one
  const double* z, // increasing nonnegative redshifts [nz]
  int nmass, // mass count; zero omits halo outputs
  const double* mass, // increasing positive masses [nmass], Msun/h
  double reference_rho, // reference mean density; zero uses the core value
  int include_fit, // 1 requests R_nl, n_eff and sigma8; otherwise 0
  double* rnl, // nonlinear Gaussian radius [nz], Mpc/h
  double* neff, // effective Gaussian spectral slope [nz]
  double* sigma8, // total-matter top-hat rms at 8 Mpc/h [nz]
  double* halo_sigma2, // variance [nz,nmass], row-major
  double* halo_dlnsigma_dlnm // d ln sigma/d ln M [nz,nmass], row-major
);

// Clear every piece of bridge state: the supplied-tier copies and
// scalars (back to their defaults), the assembled scratch, the guard
// snapshot and the nonce.
//
// initial_setup calls this in full-core builds through a weak reference
// (a symbol that stays NULL when the 3PCF module is not linked), so a
// setup that never loads the bridge is unaffected. The 3PCF module also
// calls it from its own initial_setup binding. Without this call a
// second setup in the same process would reuse the previous model
// through an out-of-date guard snapshot.
void reset_threepcf_core_bridge(void);

// ---------------------------------------------------------------------------
// Core struct installers. They fill exactly the struct fields the bridge
// reads, so the three-point model can be built from plain arrays without
// the C++ physics setters. A likelihood that fills
// the structs through the C++ interface does not call them.
//
// They keep the originals' units, fdiff change detection and cache-key
// bumps (using cosmolike_next_tag for C-side updates). The .c file
// lists the deliberate differences: no chi bucket index, no growth-rate
// row, no n(z) spline warm-up. The bridge never reads any of them.
// ---------------------------------------------------------------------------

// set_cosmological_parameters equivalent: Omega_m (massive neutrinos
// included), Omega_b, H0 in km/s/Mpc and omega_nu h^2.
void threepcf_core_set_cosmological_parameters(
  double omega_matter, // Omega_m today
  double omega_baryon, // Omega_b today
  double hubble,       // H0 (km/s/Mpc)
  double omega_nu_h2   // omega_nu h^2 of the massive neutrinos
);

// set_distances equivalent: chi(z) in Mpc/h on its redshift grid.
void threepcf_core_set_distances(
  const double* z,   // redshift grid [n], at least five nodes
  const double* chi, // comoving distance at z in Mpc/h [n]
  int n              // node count
);

// set_growth equivalent: G(z) with D = G * a on its redshift grid.
// The growth-rate row the full core derives (set_growth's five-point
// stencil) is left at zero: nothing in this module reads it.
void threepcf_core_set_growth(
  const double* z, // redshift grid [n], at least five nodes
  const double* G, // growth G at z, D = G * a [n]
  int n            // node count
);

// set_linear_power_spectrum equivalent: ln P_lin on (log10 k, z),
// flattened as lnP[i*nz + j] = ln P(k_i, z_j), P in (Mpc/h)^3.
void threepcf_core_set_linear_power_spectrum(
  const double* log10k, // log10 k grid [nk], k in h/Mpc, uniform
  int nk,               // wave-number count
  const double* z,      // redshift grid [nz]
  int nz,               // redshift count
  const double* lnP     // flattened ln P [nk*nz]
);

// set_non_linear_power_spectrum equivalent, same layout and units.
void threepcf_core_set_non_linear_power_spectrum(
  const double* log10k, // log10 k grid [nk], k in h/Mpc, uniform
  int nk,               // wave-number count
  const double* z,      // redshift grid [nz]
  int nz,               // redshift count
  const double* lnP     // flattened ln P [nk*nz]
);

// set_source_sample_size equivalent: declare the source tomography.
void threepcf_core_set_source_sample_size(
  int ntomo // number of source tomographic bins
);

// set_source_sample equivalent. table is row-major [nzbins][ntomo+1]:
// column 0 holds the redshift axis, column k+1 holds n(z) of bin k,
// exactly the file layout read_nz_sample loads.
//
// This installer owns redshift.shear_zdist_table: it allocates the
// table with ntomo + 1 rows and records the bin count it installed.
// The model refresh refuses to read the table while that count differs
// from redshift.shear_nbin, so a set_source_sample_size call must be
// followed by a matching set_source_sample before the next model.
//
// The recorded count describes only tables this installer wrote; any
// other route that fills the table must record its own allocation count.
// Reinstalling the same table refreshes its file-based support bounds
// when the setup, source dimensions, source installer or photo-z
// conventions have changed. This installer does not warm the splines.
void threepcf_core_set_source_sample(
  const double* table, // row-major n(z) table [nzbins][ntomo+1]
  int nzbins,          // redshift rows
  int ntomo            // source bins; must equal redshift.shear_nbin
);

// set_nuisance_shear_photoz equivalent: per-bin source photo-z shifts.
void threepcf_core_set_nuisance_shear_photoz(
  const double* shifts, // per-bin shifts [n]
  int n                 // must equal redshift.shear_nbin
);

// init_IA_fastpt equivalent: accepts only IA_code = 0 (C-FAST-PT),
// reporting other backends as unsupported. The ia[][] rows change
// meaning with nuisance.IA, so a change of the redshift mode resets
// every IA amplitude to zero; install them again afterwards. A change
// of IA_MODEL alone keeps them.
void threepcf_core_init_ia(
  int ia_model,             // 0 = IA_MODEL_NLA, 1 = IA_MODEL_TATT
  int ia_redshift_evolution, // NO_IA .. IA_REDSHIFT_EVOLUTION (IA.h)
  int ia_code               // 0 = C-FAST-PT; other backends unsupported
);

// set_nuisance_IA equivalent: amplitudes for the active nuisance.IA
// mode (structs.h documents the ia[][] registry rows).
void threepcf_core_set_nuisance_ia(
  const double* A1,  // tidal alignment [n]: binned, one per source
                     // bin; power law, [0] amplitude, [1] z exponent
  const double* A2,  // tidal torque [n]: binned, one per source bin;
                     // power law, [0] amplitude, [1] z exponent
  const double* BTA, // density weighting [n]: binned, one per source
                     // bin; power law, entry [0] only is read
  int n              // length of every array: at least shear_nbin in
                     // both modes, and at least 2 under the power law
);

// Set the velocity-shear amplitude C_t in
// nuisance.ia[1][2]. Refused (log_fatal, exit) unless nuisance.IA =
// IA_REDSHIFT_EVOLUTION: in binned mode that slot is the A2 amplitude
// of source bin 2.
void threepcf_core_set_nuisance_ia_ct(
  double ct // velocity-shear alignment amplitude
);

// initial_setup equivalent for the three-point module. It runs the
// reset_core_structs function of structs.c, clears the shared variance
// tables, the baryon struct and the Python FAST-PT origin flags, and
// then calls reset_threepcf_core_bridge. The C++ singletons cleared by
// the full core's initial_setup (measurement, baryon principal
// components, point masses, CMB products) belong to the C++ interface.
void threepcf_core_initial_setup(void);

// Aperture weights on a finite side-angle-side (SAS) triangle grid. The
// weights turn the four natural components Gamma_0..Gamma_3 of the shear
// three-point function into the real aperture third moment of each
// ordered radius triplet.
//
// Gamma_0 conjugates no shear; Gamma_i (i = 1, 2, 3) conjugates the
// shear at vertex i. Vertex 1 joins the two sides, vertex 2 ends the
// second side (d3) and vertex 3 ends the first side (d2);
// filters[f, i - 1] is the aperture radius R_i of vertex i.
//
// Layout and conventions:
//   - triangle = (i2*nd3 + i3)*nphi + iphi, so phi changes fastest, and
//     ntriangle = nd2*nd3*nphi;
//   - phi in (0, pi) turns the second side (d3) counterclockwise from
//     the first side (d2);
//   - Gamma must follow the TreeCorr centroid projection, component
//     order and sign;
//   - the weights include both mirrored-radius kernels, the bin measure
//     and the factor 1/4, so the caller applies no further factor.
// Side effects: writes only the two outputs; reads no global state.

void aperture_weights_3pcf(
  int nd2,                       // number of first-side bins
  int nd3,                       // number of second-side bins
  int nphi,                      // number of opening-angle bins
  int nfilter,                   // number of ordered aperture triplets
  const double* d2,              // first-side representatives [nd2]
  const double* d3,              // second-side representatives [nd3]
  const double* phi,             // angle representatives [nphi]
  double dlnd,                   // common logarithmic side-bin width
  double dphi,                   // common angle-bin width, radians
  const double* filters,         // radii [nfilter, 3], radians
  double* weights_real,          // real weights [nfilter, 4, ntriangle]
  double* weights_imag           // imaginary weights, same shape
);

// Contract the aperture weights with natural components:
//
//   out[sample, filter] = sum over component and triangle of
//                         (wr*gamma_real - wi*gamma_imag),
//
// the real part of w*gamma with neither factor conjugated. Each sample
// (a source-bin combination or a model draw) is an independent sum in a
// fixed order, so the thread count never changes a result. Side effects:
// writes only out.
void aperture_apply_3pcf(
  int nfilter,                   // number of ordered aperture triplets
  int ntriangle,                 // nd2*nd3*nphi from weight construction
  int nsample,                   // number of source-bin combinations
  const double* wr,              // real weights [nfilter, 4, ntriangle]
  const double* wi,              // imaginary weights, same shape
  const double* gamma_real,      // real gamma [nsample, 4, ntriangle]
  const double* gamma_imag,      // imaginary gamma, same shape
  double* out                    // real aperture moments [nsample,nfilter]
);

// Bin-averaged two-point functions xi+ and xi- from the E-mode and
// B-mode angular spectra the caller evaluates on the quadrature
// nodes. sign = +1 selects xi+, which uses the Bessel kernel J_0 and
// the sum C_E + C_B; sign = -1 selects xi-, which uses J_4 and the
// difference C_E - C_B. The weights on each separation bin sum to
// one. The additive noise bias is not removed.
void covariance_xi_from_power_3pcf(
  int nrow,                    // number of xi rows
  int nell,                    // Fourier quadrature nodes
  int ntheta,                  // separation samples per row
  const double* ell,           // multipoles [nell]
  const double* dell,          // dell weights [nell]
  const double* theta,         // radians [nrow,ntheta]
  const double* theta_weight,  // normalized weights [nrow,ntheta]
  const double* spectra_e,     // E angular spectra [nrow,nell]
  const double* spectra_b,     // B angular spectra [nrow,nell]
  const int* sign,             // +1 or -1 [nrow]
  double* out                  // bin-averaged xi [nrow]
);

// An owned, reusable quadrature for the production xi binding. Matching
// checks every input value, so an in-place edit cannot reuse kernels
// built for earlier inputs.
typedef struct xi_kernel_plan_3pcf xi_kernel_plan_3pcf;

xi_kernel_plan_3pcf* xi_kernel_plan_create_3pcf(
    int nrow,                    // number of shear rows
    int nell,                    // multipole nodes per row
    int ntheta,                  // angle samples per bin
    const double* ell,           // multipoles [nell]
    const double* dell,          // multipole weights [nell]
    const double* theta,         // angular separations in radians [nrow,ntheta]
    const double* theta_weight,  // angle weights [nrow,ntheta]
    const int* sign              // +1 for xi+, -1 for xi- [nrow]
  );

int xi_kernel_plan_matches_3pcf(
    const xi_kernel_plan_3pcf* plan,  // stored quadrature and kernels
    int nrow,                         // number of shear rows
    int nell,                         // multipole nodes per row
    int ntheta,                       // angle samples per bin
    const double* ell,                // multipoles [nell]
    const double* dell,               // multipole weights [nell]
    const double* theta,              // angular separations in radians [nrow,ntheta]
    const double* theta_weight,       // angle weights [nrow,ntheta]
    const int* sign                   // +1 for xi+, -1 for xi- [nrow]
  );

void xi_kernel_plan_evaluate_3pcf(
    const xi_kernel_plan_3pcf* plan,  // prepared quadrature
    const double* spectra_e,          // E-mode spectra [nrow,nell]
    const double* spectra_b,          // B-mode spectra [nrow,nell]
    double* out                       // [nrow], bin-averaged xi values
  );

void xi_kernel_plan_destroy_3pcf(xi_kernel_plan_3pcf* plan);

#ifdef __cplusplus
}
#endif
#endif
