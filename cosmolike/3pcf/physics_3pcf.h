#ifndef COSMOLIKE_PHYSICS_3PCF_H
#define COSMOLIKE_PHYSICS_3PCF_H

#ifdef __cplusplus
extern "C" {
#endif

// Baryonic feedback changes matter clustering relative to a
// dark-matter-only (DMO) simulation. A paired response describes that
// change for two statistics independently: the power spectrum ratio
// R_P = P_hydro/P_DMO and the bispectrum ratio R_B = B_hydro/B_DMO. A
// single amplitude A scales both,
//
//   R_X(A) = exp(A ln R_X),   X = P or B,
//
// so A = 0 is the DMO limit and A = 1 reproduces the loaded pair.
//
// The same z and log(k) axes serve the power spectrum and the middle
// bispectrum triangle side. With the triangle sides sorted
// a <= b <= c, the shape coordinates are r = b, u = a/b and
// v = (c - b)/a. Symmetry under side exchange belongs to the matter
// bispectrum, not to the ordered intrinsic-shape legs of a projected
// signal.
//
// The creation call borrows the input arrays and never keeps them.
// Each axis must be uniform. Creation resamples both tables onto a
// denser uniform grid with a natural cubic spline, so the linear
// interpolation of later queries follows the cubic shape.
typedef struct {
  int nz; // redshift nodes, at least four
  int nk; // log(k/[h/Mpc]) nodes, at least four
  int nu; // log(u) nodes, at least four
  int nv; // v nodes, at least four
  const double* z; // redshift coordinates [nz], uniform, z >= 0
  const double* logk; // log(k/[h/Mpc]) coordinates [nk], uniform
  const double* logu; // log(u) coordinates [nu], uniform, log(u) <= 0
  const double* v; // v coordinates [nv], uniform, 0 <= v <= 1
  const double* log_power; // [nz,nk], natural logarithm of positive R_P
  const double* log_bispectrum; // [nz,nk,nu,nv], last axis contiguous
  int boost; // dense intervals per loaded interval; 1 keeps the loaded grid
  int clamp; // 0 refuses out-of-domain queries; 1 holds each boundary value
} feedback_input_3pcf;

// A supplied matter bispectrum B. The caller tabulates ln B, where B is
// the positive numerical value in (Mpc/h)^6. The table must describe
// the same matter definition and cosmology as the power and background
// tables of the physical model. It is an absolute baseline: it stores B
// itself, not B relative to another model as the feedback ratio does.
//
// The coordinates follow the sorted-triangle convention above: with the
// sides sorted as a <= b <= c, the table is indexed by k = b, u = a/b
// and v = (c - b)/a. Every axis is uniform and carries at least four
// nodes.
//
// Preparation copies all arrays and upsamples them once with natural
// cubic splines. Later queries interpolate linearly, and they find the
// cell from the uniform spacing, with no search.
//
// A query therefore returns interpolated input and nothing else: no
// fitting formula enters the table, and the code infers neither a
// background nor an extrapolation from it. The one boundary option is
// clamp = 1, which holds each boundary value constant outside the
// declared domain.
typedef struct {
  int nz; // redshift count
  int nk; // log(k/[h/Mpc]) count
  int nu; // log(u) count
  int nv; // v count
  const double* z; // redshift axis [nz], z>=0
  const double* logk; // natural log wavenumber axis [nk]
  const double* logu; // natural log side-ratio axis [nu], <=0
  const double* v; // shape axis [nv], between zero and one
  const double* log_bispectrum; // ln B [nz,nk,nu,nv], last axis contiguous
  int boost; // dense intervals per input interval, >=1
  int clamp; // 0 rejects queries outside the table; 1 holds each boundary
} baseline_input_3pcf;

// Interface of the three-point (3PCF) physics model: supplied matter
// and intrinsic alignment (IA) bispectra and their flat-sky Limber
// projection along the line of sight (LOS).
//
// Units of the tables:
//
//   k   = wave number, h/Mpc
//   chi = comoving distance, Mpc/h
//   P   = power spectrum, (Mpc/h)^3
//
// Grids. The background redshift grid includes zero, where the growth
// factor equals one. k is uniform in ln k. z and source_z are
// piecewise uniform: a short run of abutting uniform segments, each
// with its own spacing, at most MAX_GRID_SEGMENTS = 10 of them. The
// producer builds each segment with the np.linspace convention, and the
// shared grid detector accepts a relative spacing tolerance of 1e-9.
//
// Preparation fits natural cubic splines (zero second derivative at
// the segment ends) within each segment; source_readers = 1 instead
// keeps the cubic interpolation of fastnc, the Python three-point code
// this model ports, for comparisons.
//
// The model copies each table it uses during creation and owns its
// interpolation data, so the caller may free the inputs once
// physics_create_3pcf returns.
//
// The provider supplies Omega_m(z) for the halo collapse correction.
// Pressureless matter permits Omega_m0*(1+z)^3/[H(z)/H0]^2 in the
// provider; exact massive-neutrino fractions must include their actual
// density evolution. C never reconstructs a separate CPL
// (Chevallier-Polarski-Linder, w(a) = w0 + wa (1 - a)) background.
// Flat lensing geometry remains the provider's responsibility.
//
// Keep this type and the variance slot below for existing C callers.
// Python BiHalofit reads the shared core snapshot before supplying B.
// Projection starts from B and never fits it again. The Python adapters
// validate any compatibility arrays and leave the C pointer null.
typedef struct {
  int nz; // anchor count
  const double* z; // piecewise-uniform redshift nodes [nz]
  const double* rnl; // positive nonlinear radii R_NL [nz], Mpc/h
  const double* neff; // effective spectral indices n_eff [nz]
  const double* sigma8; // positive linear rms amplitudes [nz]
} physics_variance_input_3pcf;

// The LOS integral runs over comoving distance from los_zmin to the
// last background redshift z[nz-1]. The model places its nodes with a
// fixed Gauss-Legendre rule in the scale factor a = 1/(1 + z), as the
// Limber integrals of cosmo2D.c do, so nlos is the order of that rule.
//
// The input requires 0 < los_zmin < z[nz-1] and nlos >= 2. kernel_nz,
// the resolution of the internal lensing-kernel grid, must be at least
// four.
//
// Compatibility fields. omega_de, w0, wa, ns, sigma8 and variance keep
// the layout that callers fill; this model never reads them. The
// supplied flat background owns the expansion history, and supplied
// power is never rescaled.
typedef struct {
  int nk;        // wave-number nodes
  int nz;        // background redshift nodes
  int nbin;      // tomographic source bins
  int nlos;      // Gauss-Legendre order of the line-of-sight integral
  int kernel_nz; // internal lensing-kernel redshift resolution
  const double* k;           // wave numbers, increasing [nk]
  const double* p_linear0;   // linear power at z = 0 [nk]
  const double* z;           // background redshifts from zero [nz]
  const double* p_nonlinear; // nonlinear power [nz,nk], row-major
  const double* chi;         // comoving distance chi(z) [nz]
  const double* dz_dchi;     // Jacobian dz/dchi [nz]
  const double* growth;      // growth factor D(z), D(0) = 1 [nz]
  const double* sources; // densities per unit redshift [nbin,nsource]
  double los_zmin;       // lower redshift end of the line of sight
  double omega_m;  // matter density fraction today
  double omega_de; // dark-energy density fraction today; unread
  double w0;       // dark-energy equation of state today; unread
  double wa;       // its evolution, w(a) = w0 + wa (1 - a); unread
  double ns;       // primordial spectral index; unread
  double sigma8;   // compatibility field (unread)
  int source_readers; // 1 keeps cubic source reads for comparisons
  int table_boost; // dense-grid refinement factor; zero means eight
  // Optional independent source coordinates. A NULL source_z with
  // nsource = 0 reuses the background z grid and keeps its exact
  // preparation arithmetic. Source resolution never changes the
  // number of nonlinear matter-power rows above.
  int nsource;            // source nodes; zero reuses nz
  const double* source_z; // source redshifts [nsource], or NULL
  const feedback_input_3pcf* feedback; // optional paired response; copied
  int nwindow; // zero disables the angular pixel window
  const double* window; // W(ell) at integers 0..nwindow-1; copied
  // Required theory-supplied matter B. The provider owns BiHalofit
  // (the fitted halo-model formula for the nonlinear matter bispectrum
  // of Takahashi et al., arXiv:1911.07886) or any replacement
  // prescription.
  const baseline_input_3pcf* baseline; // copied absolute matter B table
  const double* omega_m_z; // required exact matter fraction for halo covariance
  int nomega; // zero reuses nz; otherwise independent matter-fraction nodes
  const double* omega_m_redshift; // optional piecewise-uniform axis [nomega]
  // Smoothing quantities belong to the theory producer.
  const physics_variance_input_3pcf* variance; // compatibility field (unread)
} physics_input_3pcf;

// TATT (tidal alignment and tidal torquing) parameters in the
// convention of Gomes et al. (arXiv:2601.09133), with the vertex
// weights that ia_coefficients in physics_3pcf.c documents, plus the
// baryon controls of the matter bispectrum. DMO means
// dark-matter-only.
typedef struct {
  double a1;     // tidal-alignment amplitude A_1
  double eta1;   // redshift power of A_1 about the pivot
  double a2;     // tidal-torque amplitude A_2
  double eta2;   // redshift power of A_2 about the pivot
  double bta;    // density-weighting amplitude b_TA
  double ct;     // velocity-shear amplitude C_t (see ct_mode)
  double zpivot; // pivot redshift of the (1 + z) power laws
  double c1rho;  // C_1 rho_crit normalization; 0.01389 by default
  double fb;     // fraction interpolating DMO to the baryon-fit ratio
  int power_mode; // 0: linear D^2; 1: nonlinear(z=0) D^2; 2: nonlinear(z)
  int ct_mode; // 0: physical Ct=C1*ct (fastnc); 1: physical Ct=ct
  int suppress_only; // cap the baryon transfer at one before scaling fb
  // Diagnostic selector of one physical operator before projection:
  //
  //   0 = complete prediction
  //   1 = NLA (nonlinear alignment): the linear C_1 part alone
  //   2 = density weighting
  //   3 = tidal torque
  //   4 = velocity shear
  //
  // NLA includes the matter term with three lensing legs (GGG;
  // intrinsic_legs below defines the letters) until intrinsic_legs
  // selects a single placement.
  int operator_component;
  // -1 keeps all placements. Bits 0, 1 and 2 put the intrinsic field
  // I on the corresponding ordered leg; an unset bit keeps the
  // lensing field G. Thus 4 = GGI and 3 = IIG. The selector affects
  // projection only, never the nineteen unprojected IA entries.
  int intrinsic_legs;
  double feedback_amplitude; // shared log-response amplitude; zero is DMO
} physics_ia_3pcf;

typedef struct physics_model_3pcf physics_model_3pcf;
typedef struct physics_projection_3pcf physics_projection_3pcf;
typedef struct physics_projection_batch_3pcf physics_projection_batch_3pcf;

// Return 1 only if the prepared model owns these flat ln B bytes; return
// 0 for a missing model or any difference. A boost > 1 changes the dense
// length, so only boost = 1 can match a supplied table byte for byte.
int physics_matches_logb_3pcf(
  const physics_model_3pcf* owner, // prepared model owning the dense ln B table
  const double* values, // supplied contiguous flat ln B values
  const int count // number of supplied double values
);

physics_model_3pcf* physics_create_3pcf(
  const physics_input_3pcf* input
);
void physics_destroy_3pcf(physics_model_3pcf* model);
// Largest tabulated redshift: valid queries lie in [0, zmax].
double physics_model_zmax_3pcf(const physics_model_3pcf* model);
void physics_default_ia_3pcf(physics_ia_3pcf* parameters);

// Angular smoothing applies to observables, never to the logged
// matter interpolation tables. The window convention: samples sit at
// integer ell, a read interpolates linearly between neighboring
// integers, and every ell above the last sample returns zero rather
// than a taper.
double physics_window_value_3pcf(
    int count,             // number of integer-ell samples; zero disables
    const double* window,  // samples at ell = 0..count-1
    double ell             // real multipole to read
  );
const double* physics_window_samples_3pcf(
    const physics_model_3pcf* model,  // owner of the samples
    int* count                        // sample count, output
  );

// Matter power P(k, z) in (Mpc/h)^3 at k in h/Mpc. mode selects the
// convention: 0 = linear P(k, 0) D^2(z), 1 = nonlinear P(k, 0) D^2(z),
// 2 = nonlinear power interpolated in redshift.
double physics_power_3pcf(
    const physics_model_3pcf* model,  // immutable physical tables
    double k,                         // wave number, h/Mpc
    double z,                         // redshift within the tabulated range
    int mode                          // power convention of prepare_power_row
  );

// Return the positive paired power response. The model's ordinary
// power reader keeps the DMO spectra, which the perturbative IA and
// halo calculations require.
double physics_feedback_power_3pcf(
    const physics_model_3pcf* model,  // owner of the paired response
    double k,                         // wave number, h/Mpc
    double z,                         // redshift, nonnegative
    double amplitude                  // shared log-response amplitude; zero is DMO
  );

double physics_feedback_bispectrum_3pcf(
    const physics_model_3pcf* model,  // owner of the paired response
    const double* sides,              // three wavevector lengths closing a triangle
    double z,                         // redshift, nonnegative
    double amplitude                  // shared log-response amplitude; zero is DMO
  );

// component selects the matter bispectrum:
//
//   0    = supplied full matter B
//   1    = tree level from P_linear
//   2, 3 = refused (the one- and three-halo pieces of a matter fit)
//
// C owns no matter-fit decomposition and a supplied full B cannot
// define the halo pieces, so requests for 2 or 3 stop with an error;
// the covariance's own halo integrals never request them.
//
// Optional fb still multiplies the selected B; a caller whose table
// already contains that feedback keeps fb at zero.
double physics_matter_3pcf(
    const physics_model_3pcf* model,  // immutable physical tables
    double k1,                        // first wavevector length, h/Mpc
    double k2,                        // second wavevector length, h/Mpc
    double k3,                        // third wavevector length, h/Mpc
    double z,                         // redshift within the tabulated range
    int component,                    // 0 supplied full B, 1 tree level
    double fb                         // baryon-ratio fraction; zero keeps DMO
  );

// The 19 entries of out follow fastnc's active tensor calculation. Each
// label names the fields on legs 1, 2 and 3 in order: d is the matter
// density, E and B are the two intrinsic shape modes.
//
//    0 ddE    1 dEd    2 Edd    3 dEE    4 EEd    5 EdE    6 EEE
//    7 ddB    8 dBd    9 Bdd   10 dEB   11 dBE   12 EBd   13 BEd
//   14 BdE   15 EdB   16 EEB   17 EBE   18 BEE
//
// remove_alignment removes C_1^p B_tree from the seven all-E entries
// 0..6 only, where B_tree is the tree-level matter bispectrum and p the
// number of shape legs.
//
// A supplied full matter B does not alter these perturbative IA
// templates. It enters the projected NLA baseline, while the signed
// quadratic residuals keep their power-spectrum prescription.
void physics_ia_bispectra_3pcf(
    const physics_model_3pcf* model,    // immutable physical tables
    const physics_ia_3pcf* parameters,  // public IA settings
    double k1,                          // first wavevector length, h/Mpc
    double k2,                          // second wavevector length, h/Mpc
    double k3,                          // third wavevector length, h/Mpc
    double z,                           // redshift within the tabulated range
    int remove_alignment,               // 1 removes C_1^p B_tree, all-E entries
    double* out                         // the 19 ordered components
  );

// Evaluate physical triangles that differ only by a positive common
// side scaling. All 19 IA components share one orientation and F2
// preparation. sides is [npoint,3]; z is [npoint]; out is
// [npoint,19].
void physics_ia_same_shape_3pcf(
    const physics_model_3pcf* model,    // immutable physical tables
    const physics_ia_3pcf* parameters,  // public IA settings
    int npoint,                         // number of commonly scaled triangles
    const double* sides,                // [npoint,3] sides sharing one shape
    const double* z,                    // redshift per triangle [npoint]
    int remove_alignment,               // 1 removes the linear-alignment part
    double* out                         // [npoint,19] components
  );

// A projection owns radial weights for one ordered source-bin
// triplet and one IA parameter choice. It borrows its immutable
// model, which must outlive it. Both objects support simultaneous
// read-only calls from OpenMP workers.
physics_projection_3pcf* physics_projector_create_3pcf(
    const physics_model_3pcf* model,    // borrowed; must outlive the projection
    const physics_ia_3pcf* parameters,  // copied IA parameter set
    const int* bins                     // ordered source bins of the three legs [3]
  );
void physics_projector_destroy_3pcf(physics_projection_3pcf* projection);

double physics_projected_3pcf(
    const physics_projection_3pcf* projection,  // prepared radial weights
    double ell1,                                // first angular Fourier side
    double ell2,                                // second angular Fourier side
    double ell3,                                // closing side
    int component                               // 0 total E, 1 NLA baseline, 2 TATT residual
  );

// Evaluation at corners of fastnc's rectangular PUV interpolation grid.
// That grid is the triangle-coordinate table over the perimeter
// p = ell1 + ell2 + ell3 and the side fractions u = ell1/p and
// v = ell2/p; its rectangular corners include side combinations that
// close no triangle.
//
// Off-triangle corners follow fastnc's continuation: the IA vertex
// cosines are clipped to [-1, 1], and the corner with a zero closing
// side returns zero. Physical direct queries keep the strict triangle
// guard of physics_projected_3pcf.
double physics_projected_puv_extension_3pcf(
    const physics_projection_3pcf* projection,  // prepared radial weights
    double ell1,                                // first side of the rectangular corner
    double ell2,                                // second side of the rectangular corner
    double ell3                                 // closing side; zero returns zero
  );

// Batch projection requires the same immutable model and IA
// parameters for every projector; only the ordered source triplets
// differ. The function contracts one set of physical vertices with
// all radial weights at each redshift.
void physics_projected_batch_3pcf(
    int nprojection,                              // ordered source triplets
    physics_projection_3pcf* const* projections,  // shared model and IA
    double ell1,                                  // first Fourier side
    double ell2,                                  // second Fourier side
    double ell3,                                  // closing side
    int component,                                // 0 total, 1 baseline, 2 IA
    int puv_extension,                            // nonzero: PUV corner rules
    double* out                                   // [nprojection]
  );

// Prepare one immutable batch before launching triangle workers. The
// batch owns packed radial weights [node, 8 terms, triplet] and
// borrows the first projector and its model, so destroy the batch
// before either borrowed owner.
//
// Every projector must use that same model and exactly equal IA
// settings; the ordered source bins may differ. During evaluation only
// the output buffers are mutable, and they must not overlap the packed
// weights or any physical input.
physics_projection_batch_3pcf* physics_projection_batch_create_3pcf(
  int nprojection, // number of ordered source triplets
  physics_projection_3pcf* const* projections // consumed during construction
);

void physics_projection_batch_evaluate_3pcf(
  const physics_projection_batch_3pcf* batch, // shared immutable preparation
  double ell1, // first angular Fourier side
  double ell2, // second angular Fourier side
  double ell3, // closing side with PUV corner handling
  int component, // total=0, NLA baseline=1, residual IA=2
  int puv_extension, // nonzero keeps fastnc's PUV corner continuation
  double* out // [nprojection], one private buffer per caller
);

// The grid constructor needs the number of radial samples to size
// its per-worker power rows. The underlying model remains opaque.
int physics_radial_count_3pcf(const physics_model_3pcf* model);

// A PUV perimeter slice may borrow one [npu,nlos] power table.
// The caller allocates it per worker and frees it after the slice.
void physics_projection_batch_prepare_puv_legs_3pcf(
    const physics_projection_batch_3pcf* batch,  // shared line-of-sight weights
    double perimeter,                            // angular triangle perimeter
    const double* pu,                            // PU grid for this perimeter
    int npu,                                     // number of PU samples
    double* table                                // output power by leg and distance
  );
void physics_projection_batch_evaluate_puv_legs_3pcf(
    const physics_projection_batch_3pcf* batch,  // shared line-of-sight weights
    double ell1,                                 // first angular side
    double ell2,                                 // second angular side
    double ell3,                                 // closing angular side
    const double* first_power,                   // first leg power at each radial node
    const double* second_power,                  // second leg power at each radial node
    double* out                                  // one prediction per source triplet
  );

void physics_projection_batch_destroy_3pcf(
  physics_projection_batch_3pcf* batch // releases owned weights; NULL allowed
);

// The shared Fourier integrator accepts either a direct physical
// projection or an immutable prepared table through this callback.
// The callback returns the total ordered E-mode bispectrum and must
// support concurrent read-only evaluations.
typedef double (*physics_projection_reader_3pcf)(
  const void* context,
  double ell1,
  double ell2,
  double ell3
);

void physics_aperture_integrate_3pcf(
    const void* context,                    // opaque reader state
    physics_projection_reader_3pcf reader,  // total E-mode projected B
    int nell,                               // radial quadrature nodes
    const double* ell,                      // increasing ell nodes [nell]
    const double* dell,                     // quadrature widths [nell]
    int nphi,                               // angular quadrature nodes
    const double* phi,                      // angles in [0, 2 pi] [nphi]
    const double* dphi,                     // angular widths, sum 2 pi [nphi]
    int nfilter,                            // aperture-radius triplets
    const double* filters,                  // radii [nfilter,3], ordered legs
    double* out                             // one moment per triplet [nfilter]
  );

// b_L: the Legendre coefficients of the projected E-mode bispectrum
// in mu, the cosine of the angle between the two Fourier multipole
// legs:
//
//   b_L = (2L+1)/2 integral[-1,1] dmu P_L(mu) B(ell_i,ell_j,ell_3),
//   ell_3^2 = ell_i^2 + ell_j^2 - 2 ell_i ell_j mu.
//
// No Limber +1/2 shift enters any leg. out has shape
// [lmax+1,nell,nell], and the function imposes no leg-sorting
// symmetry.
void physics_multipoles_3pcf(
    const physics_model_3pcf* model,    // immutable physical tables
    const physics_ia_3pcf* parameters,  // IA and baryon settings
    const int* bins,                    // ordered source bins of the legs
    int nell,                           // multipole nodes per leg
    const double* ell,                  // positive multipole values [nell]
    int lmax,                           // highest Legendre order L
    int nmu,                            // Gauss nodes in mu; nmu > lmax
    int component,                      // 0 total, 1 baseline, 2 residual
    double* out                         // b_L [lmax+1, nell, nell]
  );

// Full compensated-Gaussian aperture mean, with the Fourier filter
// U(ell R) = (ell R)^2 exp[-(ell R)^2/2]/2. filters is [nfilter,3]
// and keeps the ordered source legs. Explicit positive quadratures
// integrate dell1, dell2 and dphi.
void physics_aperture_full_3pcf(
    const physics_model_3pcf* model,    // immutable physical tables
    const physics_ia_3pcf* parameters,  // IA and baryon settings
    const int* bins,                    // ordered source bins of the legs
    int nell,                           // radial quadrature nodes
    const double* ell,                  // increasing ell nodes [nell]
    const double* dell,                 // quadrature widths [nell]
    int nphi,                           // angular quadrature nodes
    const double* phi,                  // angles in [0, 2 pi] [nphi]
    const double* dphi,                 // angular widths, sum 2 pi [nphi]
    int nfilter,                        // aperture-radius triplets
    const double* filters,              // radii [nfilter,3], ordered legs
    double* out                         // one moment per triplet [nfilter]
  );

// The covariance shares the same physical tables through these
// borrowed arrays, valid for the model's lifetime. z holds the LOS
// nodes in increasing order and dchi their Gauss-Legendre weights in
// comoving distance.
//
// lens and shape are [nbin,nlos] and are stored divided by chi (1 + z),
// in (h/Mpc)^2:
//
//   lens  = W_kappa/[chi (1 + z)]
//         = (3/2) Omega_m (H0/c)^2 <1 - chi/chi_s>,
//   shape = [n(z) dz/dchi]/[chi (1 + z)].
//
// < > is the mean over the sources behind chi, with sources in front of
// it counted as zero. n(z) dz/dchi has unit integral over chi.
//
// Multiply a row by chi (1 + z) to get the physical kernel, in h/Mpc,
// before using it in an integral over dchi.
void physics_radial_3pcf(
    const physics_model_3pcf* model,  // owner of every exposed array
    int* nbin,                        // source-bin count, output
    int* nlos,                        // LOS node count, output
    const double** z,                 // borrowed LOS redshifts [nlos]
    const double** chi,               // borrowed LOS distances [nlos]
    const double** dchi,              // borrowed Gauss-Legendre weights in chi [nlos]
    const double** lens,              // W_kappa/[chi (1+z)] [nbin,nlos]
    const double** shape              // [n dz/dchi]/[chi (1+z)] [nbin,nlos]
  );

double physics_omega_m_3pcf(const physics_model_3pcf* model);
double physics_omega_m_z_3pcf(
    const physics_model_3pcf* model,  // owner of the tabulated fraction
    double z                          // redshift within the supplied background
  );

void physics_nla_kernel_3pcf(
    const physics_model_3pcf* model,    // immutable physical tables
    const physics_ia_3pcf* parameters,  // supplies C_1(z)
    int bin,                            // source bin
    double* out                         // physical W(chi), [nlos], includes chi*(1+z)
  );

// The Limber angular power of the combined lensing + NLA intrinsic
// kernel G + C_1 W at k = ell/chi, using the nonlinear power
// interpolated in redshift; a nonzero feedback amplitude applies its
// baryon response ratio per ell. physics_nla_power_3pcf is the
// single-multipole wrapper of the batch form below.
double physics_nla_power_3pcf(
  const physics_model_3pcf* model, // prepared power and radial geometry
  const physics_ia_3pcf* parameters, // NLA amplitudes
  int bin1, // first source bin
  int bin2, // second source bin
  double ell // angular multipole
);

void physics_nla_power_batch_3pcf(
  const physics_model_3pcf* model, // prepared power and radial geometry
  const physics_ia_3pcf* parameters, // NLA amplitudes
  int bin1, // first source bin
  int bin2, // second source bin
  int nell, // number of multipoles
  const double* ell, // [nell] angular multipoles
  double* out // [nell] projected powers
);

#ifdef __cplusplus
}
#endif
#endif
