#ifndef COSMOLIKE_SPECTRA_COV_H
#define COSMOLIKE_SPECTRA_COV_H

#ifdef __cplusplus
extern "C" {
#endif

// A snapshot of the radial inputs to a covariance calculation. Distances
// and the dchi quadrature weights are in c/H0; every window is in
// (c/H0)^-1. Field order is lenses, then sources. No data-vector exclusion
// or scale cut is applied to these fields.
//
// The five window roles, with n_l H/H0 the lens density per unit distance:
//   0  density: b1 n_l H/H0 (lens), n_s H/H0 (source)
//   1  lensing: b_mag W_mag (lens), W_kappa (source)
//   2  signed NLA: -C1 n_s H/H0 (source only)
//   3  quadratic-bias density b2 n_l H/H0 (lens only)
//   4  tidal-bias density bs2 n_l H/H0 (lens only)
//
// IA is the intrinsic alignment of galaxy shapes; NLA is the nonlinear
// alignment model of IA, with amplitude C1 (IA.c).
//
// Window roles a field does not use stay zero: lens window[2] always,
// source window[2] without IA, and source windows 3 and 4 always. Roles 3
// and 4 feed only oneloop_bias_spectra_cov; the interfaces export roles 0
// to 2.
struct radial_cov {
  int nnode;            // number of common radial samples (nodes)
  int nlens;            // number of lens fields
  int nsource;          // number of source fields
  double** geometry;   // [4][node]: a, chi, f_K, positive dchi weight
  double*** window;    // [5][field][node]: the five roles listed above
};

// Construct a snapshot from the current core cosmology and nuisance state.
// Recreate it after changing that state. Edges ascend in a, strictly inside
// (0,1); each interval gets a tabulated Gauss-Legendre rule. The caller
// must include the foreground and the complete redshift support. Release
// the snapshot with free_radial_cov.
struct radial_cov* radial_inputs_cov(
    const int npanel,       // number of integration intervals
    const double* a_edges,  // npanel+1 increasing scale factors
    const int nquad,        // supported quadrature nodes per panel
    const int nwindow,      // uniform-a nodes for cumulative efficiencies
    const int include_ia    // 0 ignores IA; 1 includes the core NLA amplitude
  );

// Internal non-Limber sampling, after radial_inputs_cov validates the
// cosmology and catalog setup. Same windows; uniform ln(chi), no weights.
// Release the snapshot with free_radial_cov.
struct radial_cov* radial_logchi_cov(
    const double amin,      // scale factor at the far radial boundary
    const double chi_min,   // near distance in c/H0, positive
    const int nchi,         // logarithmic grid samples
    const int nwindow,      // cumulative efficiency samples
    const int include_ia    // include signed NLA
  );

void free_radial_cov(struct radial_cov* radial); // release this snapshot

// Read independent wavenumber rows at one scale factor. Inputs and outputs
// have shape [nrow][ncol], in core c/H0 units, and cannot overlap.
// Initialize the cosmology tables before calling; no table is changed.
// Call outside an OpenMP region: the function divides the rows among its
// own OpenMP workers.
void power_rows_cov(
    const double a,                  // shared scale factor
    const int nrow,                  // independent wavenumber rows
    const int ncol,                  // samples per row
    const double* const* k,          // positive physical wavenumbers
    const int linear,               // linear or configured nonlinear power
    double* const* power            // caller-owned output rows
  );

// Read linear power for rows of base-10 log wavenumbers plus one scalar
// shift: the physical wavenumber of sample m is 10^(log10k[m]+shift) in
// (c/H0)^-1. Shapes, units, ownership and the OpenMP contract match
// power_rows_cov.
//
// Built for the connected-covariance angle grid, whose log wavenumbers are
// shared by every radial shell up to the per-shell shift -log10(f_K).
// Taking the logarithms once removes the per-sample log10 from the
// critical path, and the call-constant z half of the bilinear read
// collapses into a small per-call slice.
//
// Results differ from power_rows_cov with linear=1 in the last bits: the
// shifted sum and the regrouped bilinear are not bitwise the standard
// reader.
void linear_power_logk_rows_cov(
    const double a,                  // shared scale factor
    const int nrow,                  // independent log-wavenumber rows
    const int ncol,                  // samples per row
    const double* const* log10k,     // base-10 logs before the shift
    const double shift,              // common addend to every sample
    double* const* power            // caller-owned output rows
  );

// Compute linear power and tree averages in one OpenMP team per shell.
// Each worker holds four angle rows; no npair-by-nangle table is allocated.
// Shapes match the two separate stages. log10s is [npair][nangle], shift
// is -log10(f_K), and the caller invokes this function outside a team.
void tree_averages_logk_cov(
    const int npair,                 // number of K,Q pairs
    const int nangle,                // number of angular nodes
    const double* const* k,         // [2][npair] positive K and Q
    const double* const* pk,        // [2][npair] matching linear power
    const double* corner,           // stable 1+cos(theta)
    const double* weight,           // normalized dtheta/pi weights
    const double a,                  // scale factor of the shell
    const double* const* log10s,    // base-10 logs before the shift
    const double shift,              // common addend to every sample
    double* const* average           // three output averages
  );


// Read-only pair views for the compressed log grid. In relative mode,
// pair (i,j) points at a row indexed only by j-i: on a uniform ln k grid,
// Q/K and the angular F2 coefficients depend on that separation, not on
// the absolute pair. Many pair pointers can therefore alias one row.
struct tree_ratio_rows_cov {
  const double* log10k;          // [npair], hoisted log10(K)
  const double* ratio;           // [npair], canonical Q/K
  const double* const* coeff_a;  // [npair][nangle], F2(k+q,-q)
  const double* const* coeff_sum;// [npair][nangle], sum of the two F2 kernels
};

// As above, with an option for log10(|K+Q| / K). Pairs can share
// read-only log rows. The physical input k and pk tables are unchanged.
void tree_averages_scaled_logk_cov(
    const int npair, // number of external (K,Q) pairs
    const int nangle, // angular samples per pair
    const double* const* k, // [2][npair], inverse length
    const double* const* pk, // [2][npair], linear power
    const double* corner, // [nangle], stable 1+cos(theta)
    const double* weight, // [nangle], normalized dtheta/pi
    const double a, // shell scale factor
    const double* const* log10s, // absolute log10|K+Q| or relative
                                // log10(|K+Q|/K) rows
    const double shift, // shared log10 wavenumber offset
    const struct tree_ratio_rows_cov* ratio_rows, // NULL for absolute logs
    double* const* average // [3][npair], AvgP/B/T
  );

// Compact upper-triangle ratio path. The caller supplies one mode-log
// per k and one angular row per separation; k, pk and average retain
// their existing pair order. Geometry coefficients and ratios are
// prevalidated by the caller.
void tree_averages_ratio_grouped_cov(
    int nk, int nangle, const double* const* k, const double* const* pk,
    const double* corner, const double* weight, double a,
    const double* mode_log10k, const double* const* log10s, double shift,
    const double* ratios, const double* const* coeff_a,
    const double* const* coeff_sum, double* const* average
  );

// Batch version of the grouped ratio reader. All shells share the
// angle and separation geometry, but each has its own linear table.
// mode_log10k and pk are [na][nk]. average is [3*na][npair] where
// rows 3*shell+[0,1,2] store that shell's AvgP/B/T in triangle order.
// Call serially with initialized cosmology and validated mode axes.
void tree_averages_ratio_batch_cov(
    int na, int nk, int nangle, const double* a,
    const double* const* mode_log10k, const double* const* pk,
    const double* corner, const double* weight, const double* const* log10s,
    double shift, const double* ratios, const double* const* coeff_a,
    const double* const* coeff_sum, double* const* average
  );

// Evaluate every field pair on one common radial rule. This is a Limber
// spectrum builder, not a non-Limber approximation at small multipoles.
// Output rows use i-major triangular order: (0,0),(0,1),...,(1,1),...
//
// Spectra are in the core harmonic convention, before the extra spin
// conversion in the real-space data-vector kernels. Noise is not included.
// No cache: the caller owns the ell grid and output, and calls serially.
//
// linear selects the power:
//   0 = the core's run-mode Pdelta(k,a),
//   1 = p_lin(k,a),
//   2 = D(a)^2 p_lin(k,1), the separable linear field that the non-Limber
//       correction subtracts.
// include_rsd = 1 adds the redshift-space distortion (RSD) window to every
// lens field.
void limber_spectra_cov(
    const struct radial_cov* radial, // immutable snapshot
    const int nell,                 // number of supplied ell nodes
    const double* ell,              // finite multipoles >= 1
    const int linear,               // 0=Pdelta, 1=p_lin(k,a), 2=D^2 p_lin(k,1)
    const int include_rsd,          // same lens RSD field for every pair
    double* const* spectra          // out: Limber C_ell of each field pair,
                                    // [nfield*(nfield+1)/2][nell]
  );

// Add the one-loop galaxy-bias terms (quadratic bias b2 and tidal bias bs2)
// to the Limber spectra of every pair with a lens field, in place. spectra
// holds the rows of limber_spectra_cov on the same snapshot (linear = 0),
// in the same i-major order.
//
// The loop templates are the FAST-PT bias tables that the data vector
// reads, selected by FPT_bias_tables (pt_cfastpt.c): the C-FAST-PT tables
// for nuisance.IA_code = 0, the tables installed from Python for
// IA_code = 1. They are read at k = (ell+1/2)/f_K with the data vector's
// normalization and D(a)^4 growth.
//
// Lens-lens rows gain the two bins' bilinear one-loop spectrum, lens-source
// rows the one-loop galaxy-matter term on the source's complete Limber
// window. Requires b3 = 0 and bK = 0 in every lens bin. Call serially,
// outside OpenMP.
void oneloop_bias_spectra_cov(
    const struct radial_cov* radial, // immutable snapshot
    const int nell,                 // number of supplied ell nodes
    const double* ell,              // finite multipoles >= 1
    double* const* spectra          // in/out [nfield*(nfield+1)/2][nell]
  );

// Return the exact separable-linear spectrum and its matching Limber
// approximation for all pairs, including unmeasured crosses. Subtract
// the latter from the former before adding a nonlinear Limber spectrum.
// Field order and units match limber_spectra_cov. No shot/shape noise is
// added.
//
// Both describe the same linear field D(a) delta(k,1): for l = 2..lmax,
//
//   exact[p][l-2]   = (2/pi) integral dlnk k^3 P_lin(k,1) F_A F_B,
//   matched[p][l-2] = the Limber projection of D(a)^2 P_lin(k,1),
//
// with F the spherical-Bessel transfer of each field of pair p.
//
// include_rsd adds the lens redshift-distortion transfer (the j_l''
// kernel) to the exact term and the matching distortion window to the
// Limber term. amin, nwindow and include_ia must equal the values used
// to build radial, so that both terms see the same windows. Requires
// flat geometry and massless neutrinos; call outside OpenMP regions.
void nonlimber_spectra_cov(
    const struct radial_cov* radial, // existing common quadrature snapshot
    const double amin,              // far boundary enclosing both catalogs
    const int nwindow,               // cumulative lensing-efficiency samples
    const int include_ia,            // signed linear alignment contribution
    const int include_rsd,           // lens redshift-distortion transfer
    const int lmax,                  // integer multipoles 2..lmax
    const int nchi,                  // log-distance samples, 2^n+1 >= 65
    const double chi_min,            // positive near distance in c/H0
    double* const* exact,            // [triangular pair][lmax-1]
    double* const* matched           // same shape, matched Limber spectrum
  );

// nonlimber_spectra_cov on snapshots the caller builds: radial (the Limber
// quadrature) and logarithmic (the same fields at chi_min*exp(i*dlnchi),
// i = 0..nchi-1, up to chi(amin)), which may hold more lens-type fields
// than the core catalogs (cluster_cov.c inserts the clusters).
//
// rsd = NULL leaves out redshift-space distortions. Otherwise rsd[f][i]
// is the unbiased density per unit distance of lens-type field f < nlens
// at logarithmic node i, and each lens-type transfer gains the Kaiser
// term (the linear redshift-space distortion)
//
//   -integral dchi rsd_f f(a) D(a) j_l''(k chi),
//
// with f(a) = dln D/dln a the linear growth rate.
//
// limber_rsd = 1 gives the matched term the Limber distortion window (the
// galaxy forecasts, whose Limber spectra carry it); 0 leaves it without
// RSD (the cluster forecast). The caller validates the model as
// nonlimber_spectra_cov does and keeps ownership of both snapshots.
void nonlimber_pairs_cov(
    const struct radial_cov* radial,      // Limber quadrature snapshot
    const struct radial_cov* logarithmic, // same fields on ln(chi) nodes
    const double* const* rsd,             // [nlens][nchi] or NULL
    const int limber_rsd,                 // matched term with Limber RSD
    const double amin,                    // far boundary in scale factor
    const int lmax,                       // integer multipoles 2..lmax
    const int nchi,                       // log-distance samples, 2^n+1 >= 65
    const double chi_min,                 // positive near distance in c/H0
    double* const* exact,                 // [triangular pair][lmax-1]
    double* const* matched                // same shape, matched Limber spectrum
  );

// Add exact-minus-matched only to galaxy-containing rows at integer ell.
// Multipoles outside [2,lmax] and all source-source rows remain unchanged.
// The result is the hybrid spectrum
//
//   nonlinear Limber + exact separable linear - matched linear Limber.
//
// Every ell inside [2,lmax] must be an integer (the C++ entry points
// reject fractional values there); amin, nwindow and include_ia must
// match radial, as for nonlimber_spectra_cov.
void apply_nonlimber_cov(
    const struct radial_cov* radial, // common Limber rule and windows
    const double amin,              // far boundary in scale factor
    const int nwindow,               // efficiency interpolation samples
    const int include_ia,            // signed linear alignment
    const int include_rsd,           // lens redshift distortions
    const int lmax,                  // last corrected integer multipole
    const int nchi,                  // logarithmic radial samples
    const double chi_min,            // near distance in c/H0
    const int nell,                  // requested output multipoles
    const double* ell,               // [nell], same order as spectra
    double* const* spectra           // [triangular pair][nell], in/out
  );

// Replace just the galaxy-density pairs through lmax (inclusive) by the
// nonlinear geometric-mean projection. The caller has already checked
// flat geometry, massless neutrinos, linear galaxy bias, no magnification
// or RSD and integer multipoles inside the cap.
//
// The other pairs retain the values already stored in spectra: Limber, or
// the FKEM hybrid of apply_nonlimber_cov (Fang, Krause, Eifler & MacCrann,
// arXiv:1911.11947).
void apply_svd_gg_cov(
    const struct radial_cov* radial, // shared quadrature and field order
    const double amin,              // far boundary in scale factor
    const int nwindow,              // radial interpolation samples
    const int lmax,                 // final corrected integer multipole
    const int nchi,                 // logarithmic distance samples
    const double chi_min,           // near boundary in c/H0
    const int rank,                 // retained singular modes per lens
    const int nell,                 // number of requested multipoles
    const double* ell,              // [nell], caller's ordering
    double* const* spectra          // [triangular pair][nell], in/out
  );

// The FFTLog workspace. FFTLog evaluates the spherical-Bessel integrals
// below with a fast Fourier transform (FFTW) in ln(chi). The workspace is
// opaque: callers hold only a pointer. It owns the FFTW plans, the saved
// forward transform of every radial input and one scratch row per OpenMP
// worker (members documented in spectra_cov.c).
struct fftlog_workspace_cov;

// The inverse_power value of a redshift-space input: its kernel is the
// second derivative j_l''(t) instead of a power of j_l(t).
#define FFTLOG_RSD_COV 4

// Prepare F_l(k) = integral dlnchi f(chi) j_l(k chi)/(k chi)^p, with
// chi[i] = chi_min*exp(i*dlnchi) and p = 0 (density) or 2 (lensing).
//
// f already includes the dchi -> dlnchi Jacobian: f = chi*W for a radial
// weight W per unit distance (growth included), so
//
//   F = integral dchi W j_l(k chi)/(k chi)^p.
//
// p = FFTLOG_RSD_COV selects F = integral dchi W j_l''(k chi), the Kaiser
// term of a density field in redshift space. No spin factor is supplied
// here; the caller multiplies F by its angular factor. Distances and
// inverse wavenumbers use the same units.
//
// Grid contract: nchi >= 3; padding >= 1 zero samples below chi_min;
// nfft >= 8 and nfft >= nchi+2*padding, even, with no prime factor
// above 7; 0 <= extra <= padding. The padding fixes the transform's
// phase origin.
//
// The owner retains this workspace across multipole blocks and frees it.
// Create, execute and free outside OpenMP regions; these functions manage
// their own workers. The workspace holds one scratch row per thread of
// omp_get_max_threads() at creation, so later executions must not use a
// larger team. Input arrays are copied, never retained or modified.
struct fftlog_workspace_cov* fftlog_create_cov(
    const int nchi,                  // physical radial samples
    const int padding,               // zero samples before physical input
    const int nfft,                  // even FFT length with 2/3/5/7 factors
    const int extra,                 // k samples beyond each radial end
    const double chi_min,            // positive first physical distance
    const double dlnchi,             // positive uniform logarithmic step
    const int nfield,                // independent radial functions
    const int* inverse_power,        // [field], kernel selector:
                                     // 0 = j_l (density),
                                     // 2 = j_l/(k chi)^2 (lensing),
                                     // FFTLOG_RSD_COV = j_l''
                                     // (redshift distortions)
    const double* const* radial      // [field][nchi], finite signed f
  );

// Return F_l(k) for the consecutive integer multipoles
// l = first, ..., first+nell-1, with first >= 2. nell <= 16 bounds the
// temporary Mellin kernels (the analytic Bessel integral of each power of
// chi).
//
// The output k grid has nk = nchi+2*extra nodes and is shared by every
// field at a given ell:
//
//   wave[index][q] = k0*exp((q-extra)*dlnchi),  k0 = (l+1)/chi_max,
//
// with chi_max the last radial sample. Its logarithmic step equals
// dlnchi, so a later k integral uses dlnk = dlnchi.
//
// transfer[index][field][q] is that field's F_l at wave[index][q]. All
// output entries are overwritten; arrays must not overlap.
void fftlog_execute_cov(
    struct fftlog_workspace_cov* work, // prepared radial transforms
    const int first,                  // first integer ell, >= 2
    const int nell,                   // block length, 1..16
    double* const* wave,              // [nell][nk], increasing positive k
    double** const* transfer          // [nell][field][nk], F_l(k)
  );

// Destroy the plan and release every workspace array. Call once, serially,
// after the last execution; returned transfers stay valid.
void fftlog_free_cov(struct fftlog_workspace_cov* work);

// Add the TATT (tidal alignment and tidal torquing) terms beyond NLA to
// supplied E spectra, and fill B spectra from zero. Both outputs use the
// triangular all-field pairs of limber_spectra_cov. ee must come from
// limber_spectra_cov on the same snapshot, built with include_ia = 1 and
// without RSD.
//
// B modes enter the real-space estimators with opposite signs: xi+
// measures EE+BB and xi- measures EE-BB (gaussian_cov.c applies the
// signs). Call outside an OpenMP region.
void tatt_spectra_cov(
    const struct radial_cov* radial, // NLA windows and common quadrature
    const int nell,                 // requested multipole count
    const double* ell,              // multipoles >= 1
    double* const* ee,              // NLA input, complete TATT E output
    double* const* bb               // TATT B output, zero for galaxy legs
  );

#ifdef __cplusplus
}
#endif
#endif
