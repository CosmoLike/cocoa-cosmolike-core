#ifndef COSMOLIKE_COSMO2D_H
#define COSMOLIKE_COSMO2D_H
#ifdef __cplusplus
extern "C" {
#endif

#ifdef __cplusplus
  #define RESTRICT __restrict__
#else
  #define RESTRICT restrict
#endif

#include <gsl/gsl_integration.h>

// Cosmological quantities at the Gauss-Legendre nodes of a Limber
// integral. The integral over the scale factor a is a weighted sum over
// the nodes, and each node needs the comoving distance, the growth
// factor and the Hubble rate. These depend on a only, not on the
// multipole l or the tomographic bin, so the Limber engines evaluate
// them once per node and reuse them for every (l, bin pair).
//
// Memory layout: data[CN_NPARAMS][npts], one malloc2d block. Each row
// is padded to a 64-byte cache-line boundary, so consecutive rows are
// not strictly back to back. free_cosmo_nodes releases it.
typedef struct {
  int npts;       // number of Gauss-Legendre quadrature points (= w->n;
                  // 2 w->n for a lens bin split by create_cosmo_nodes_lens)
  double** data;  // data[param][p]: cosmological quantities at each node
} cosmo_nodes;

// Number of whole multipoles that fit the common Limber workspace.
int lens_batch_size(
    const cosmo_nodes* cn_all, // quadrature rule for each bin or pair
    const int rows,            // number of lens bins or cross pairs
    const int planes,          // simultaneous spectral tables
    const int nell,            // total number of multipoles
    int* npts_max              // longest radial row, including both panels
  );

// ---------------------------------------------------------------------------
// Column indices into cosmo_nodes.data[param][p].
// CN_NPARAMS is a count, not a column: enum auto-increment gives the
// number of columns used by malloc2d.
// ---------------------------------------------------------------------------
enum {
  CN_A = 0,     // scale factor a (quadrature abscissa in [amin, amax])
  CN_WT,        // Gauss-Legendre quadrature weight
  CN_FK,        // comoving distance chi(a) (= f_K for flat cosmology)
  CN_GROWFAC,   // linear growth factor D(a) = growfac(a)
  CN_HOVERH0,   // H(a)/H0 computed via hoverh0v2(a, dchi/da)
  // dchi/da from chi_all(a) - used in the Limber prefactor dchi/da / fK^2
  CN_DCHIDA,
  CN_NPARAMS    // total number of columns (auto-set by enum)
};

// The nodes of the Gauss-Legendre rule w on [amin, amax], with every
// CN_* column filled. Call outside parallel regions (lazy chi, growth
// and H/H0 tables); release with free_cosmo_nodes.
cosmo_nodes create_cosmo_nodes(
    const double amin,                      // minimum scale factor
    const double amax,                      // maximum scale factor
    const gsl_integration_glfixed_table* w  // quadrature rule on [amin, amax]
  );

// Release the data block of a cosmo_nodes.
void free_cosmo_nodes(cosmo_nodes* cn);

// Last resolved shear order in this setup, or zero if absent or unresolved.
int get_shear_quadrature_nodes(void);

// The nodes of lens bin ni on [amin_lens(ni), amax_lens(ni)]. With
// magnification and a nonempty foreground the range splits into the
// n(z) panel and the foreground, one rule w each (2 w->n nodes). Call
// outside parallel regions; release with free_cosmo_nodes.
cosmo_nodes create_cosmo_nodes_lens(
    const int ni,                           // lens bin index
    const gsl_integration_glfixed_table* w  // quadrature rule
  );

// 1 for b2 derived from b1 or a nonzero b2 in any bin. With neither,
// an independent nonzero b3 or bK is fatal. A b3 tied to b1 is allowed.
int has_b2_galaxies(void);

// ----------------------------------------------------------------------------
// Naming convention of this header:
// ----------------------------------------------------------------------------
// g = galaxy positions ("g" as in "galaxy")
// s = kappa from source galaxies ("s" as in "shear")
// The CMB-lensing spectra (k = kappa CMB) are declared in
// cmb_data_vector/cosmo2D_cmb.h and the cluster spectra (c = cluster)
// in cluster_data_vector/cosmo2D_cluster.h.

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// Correlation Functions (real Space) - Full Sky - bin average
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------

// xi_+ or xi_- of the source pair (ni, nj) in angular bin nt: the
// bin-averaged Legendre sum over the cached C_ss (Limber only).
double xi_pm_tomo(
    const int pm,     // positive = xi_+, zero or negative = xi_-
    const int nt,     // angular bin index (0..Ntheta-1)
    const int ni,     // first source redshift bin
    const int nj,     // second source redshift bin
    const int limber  // 1 = Limber (required), 0 = not implemented
  );

// gamma_t of lens bin ni and source bin nj in angular bin nt (0 for a
// pair without redshift overlap). limber = 1: full Limber; 0: the
// non-Limber C_gs_tomo below LMAX_NOLIMBER.
double w_gammat_tomo(
    const int nt,     // angular bin index
    const int ni,     // lens bin
    const int nj,     // source bin
    const int limber  // Limber mode selector
  );

// w(theta) of lens bin ni in angular bin nt (auto spectra: nj = ni).
// limber = 1: full Limber; 0: the non-Limber gg engines below their cap.
double w_gg_tomo(
    const int nt,     // angular bin index
    const int ni,     // first lens bin
    const int nj,     // second lens bin
    const int limber  // Limber mode selector
  );

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// Limber Approximation (Angular Power Spectrum)
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------

// C_l^EE or C_l^BB of the source pair (ni, nj) at a continuous l, read
// from the cached interpolation table.
double C_ss_tomo_limber(
    const double l,   // multipole moment (continuous)
    const int ni,     // first source redshift bin
    const int nj,     // second source redshift bin
    const int EE      // 1 = E-mode, 0 = B-mode
  );

// C_l^gs of lens bin ni and source bin nj from the cached table (0 for a
// pair without redshift overlap).
double C_gs_tomo_limber(
    const double l, // angular multipole
    const int ni,   // lens bin
    const int nj    // source bin
  );

// C_l^gg of lens bin ni from the cached table (auto spectra: nj = ni).
double C_gg_tomo_limber(
    const double l, // angular multipole
    const int ni,   // first lens bin
    const int nj    // second lens bin
  );

// Set the HOD gate. Its reader lives in structs.c.
void set_include_HOD_GX(const int flag);

// Set the halo-model IA gate. Its reader lives in structs.c.
void set_include_halo_IA(const int flag);

// gg cross pairs for thin-bin surveys (the cross-pair section at the
// end of cosmo2D.c): the measured pair list, each pair one spectrum of
// the data vector's appended gg-cross block; npairs = 0 (the default)
// keeps every pre-existing project on its exact auto-only path
void set_gg_cross_pairs(
    const int* bi,    // first bin per pair [npairs]
    const int* bj,    // second bin per pair [npairs]
    const int npairs  // number of lens-bin pairs
  );

// k window of the gg engines (gg_kwin, declared in structs.h): every
// Fourier gg engine multiplies the 3D power spectrum by a step at
// kmax/D(z) (kmax in h/Mpc, D the linear growth factor with D(0) = 1),
// keeping k <= kmax/D(z) (keep_ir = 1) or k > kmax/D(z) (keep_ir = 0).
// The UV-fraction scale cuts of cosmo2D_scuts.c (arXiv:2603.13031) set
// it around one evaluation; unset_gg_kwindow restores the production
// state
void set_gg_kwindow(
    const double kmax, // cut at z = 0 [h/Mpc]
    const int keep_ir  // retain modes below cut
  );

// Turn the k window off: free the per-pair thresholds, clear active and
// per_bin, and change the nonce that keys the cross-pair stash.
void unset_gg_kwindow(void);

// ----------------------------------------------------------------------------
// Non-Interpolated Version (Will compute the Integral at every call)
// ----------------------------------------------------------------------------

// Point diagnostic on the batch engine: one C_ss_tomo_limber_nointerp_ells
// call at a single multipole, so it pays the whole-tomography batch cost
// per call - never loop it over (l, ni, nj). It is the exact
// per-multipole entry point a future non-Limber computation needs.
double C_ss_tomo_limber_nointerp(
    const double l,  // multipole moment
    const int ni,    // first source redshift bin
    const int nj,    // second source redshift bin
    const int EE     // 1 = E-mode, 0 = B-mode
  );

// Batch shear-shear Limber C_l at arbitrary multipoles (need not be
// integers): entry [nz][i] belongs to pair nz and ells[i].
void C_ss_tomo_limber_nointerp_ells(
    const double* ells,  // array of multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of tomo shear power spectra
    double** out_EE,     // output EE [NSIZE][nell]
    double** out_BB      // output BB [NSIZE][nell]
  );

// Batch computation at integer multipoles lmin..lmax-1.
// Thin wrapper around C_ss_tomo_limber_nointerp_ells.
void C_ss_tomo_limber_nointerp_batch(
    const int lmin,  // first multipole (inclusive)
    const int lmax,  // last multipole (exclusive)
    const int NSIZE, // number of shear power spectra
    double*** Cl     // output spectra [NSIZE][lmax]
  );

// Interpolate ntab log-spaced C_l tables at the integer multipoles
// lmin..lmax-1 with shared index arithmetic and a SIMD (AVX2) gather
// fast path: the workhorse behind every C_XY_tomo_limber_fill. The
// tables hold tab[q][i] at l_i = exp(a + i/inv_dx) with n grid points.
void limber_fill_interp(
    const int ntab,                // number of tables (1 or 2)
    const double** RESTRICT tab,   // input tables [ntab][n]
    double** RESTRICT out,         // output arrays [ntab][>=lmax]
    const int lmin,                // first multipole (inclusive)
    const int lmax,                // last multipole (exclusive)
    const double* RESTRICT ln_ell, // log(l) array, indexed by l
    const double a,                // log(l_min) of the grid
    const double inv_dx,           // 1 / grid spacing in log(l)
    const int n                    // number of grid points
  );

// Legendre sums of the real-space functions, for every spectrum nz and
// theta bin i: w_vec[nz*ntheta + i] = sum_{l=lmin}^{lmax-1} Pl[i][l]*Cl[nz][l].
// Grouped (4 spectra x 4 theta bins per pass over l) so each C_l and
// kernel array is read far fewer times; bitwise equal to the one-sum-
// per-pass scalar reference where the compiler keeps the order of each
// sum. Details in cosmo2D.c.
// Call outside parallel regions.
void legendre_sums(
    const int NSIZE,   // number of spectra (rows of Cl)
    const int ntheta,  // number of theta bins (rows of Pl)
    const int lmin,    // first multipole of the sums
    const int lmax,    // one past the last multipole of the sums
    double** Pl,       // [ntheta][lmax] bin-averaged Legendre kernel
    double** Cl,       // [NSIZE][lmax] C_l at every integer l
    double* w_vec      // output [NSIZE*ntheta], indexed nz*ntheta + i
  );

// The xi+- version (2 pairs x 4 theta bins per pass over l):
//   xip[nz*ntheta + i] = sum_l Glp[i][l]*(Cl_EE[nz][l] + Cl_BB[nz][l])
//   xim[nz*ntheta + i] = sum_l Glm[i][l]*(Cl_EE[nz][l] - Cl_BB[nz][l])
// Call outside parallel regions.
void legendre_sums_xipm(
    const int NSIZE,   // number of shear pairs (rows of Cl_EE, Cl_BB)
    const int ntheta,  // number of theta bins (rows of Glp, Glm)
    const int lmin,    // first multipole of the sums
    const int lmax,    // one past the last multipole of the sums
    double** Glp,      // [ntheta][lmax] bin-averaged kernel of xi_+
    double** Glm,      // [ntheta][lmax] bin-averaged kernel of xi_-
    double** Cl_EE,    // [NSIZE][lmax] E-mode C_l at every integer l
    double** Cl_BB,    // [NSIZE][lmax] B-mode C_l at every integer l
    double* xip,       // output [NSIZE*ntheta], indexed nz*ntheta + i
    double* xim        // output [NSIZE*ntheta], indexed nz*ntheta + i
  );

// Batch computation of the scale-cut derivative dC_ss/dlnk (2011.06469
// eq 17) on a (ln k, ell) grid. Each (k, ell) maps onto the single Limber
// node chi(a) = (l + 1/2)/k; nodes outside the source support return 0.
// With normalize = 1 the output is instead dlnC_ss/dlnk = (dC/dlnk)/C_ss,
// with C_ss computed inside on the same thread team and the division
// fused into the fill loop (entries where either factor vanishes are 0);
// normalize = 0 gives the raw dC the real-space dlnxi machinery needs.
void dC_ss_dlnk_tomo_limber_work(
    const double* lnkx,  // ln k grid values (length nlnk), k in (Mpc/h)^-1
    const int nlnk,      // number of ln k grid values
    const double* lx,    // multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of tomo shear power spectra
    const int normalize, // 1: write dlnC = dC/C_ss; 0: write dC
    double**** table     // output [2][NSIZE][nlnk][nell]: EE and BB
  );

double C_gs_tomo_limber_nointerp(
    const double l,   // multipole moment
    const int nl,     // lens redshift bin index
    const int ns      // source bin index; (nl, ns) must be an enumerated pair
  ); // slow (whole-tomography batch per call) - use the batch version

// Batch galaxy-shear Limber C_l (full model) at arbitrary multipoles:
// entry [nz][i] belongs to the pair (ZL(nz), ZS(nz)) and ells[i].
void C_gs_tomo_limber_nointerp_ells(
    const double* ells,  // array of multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of ggl power spectra
    double** out         // Limber C_l^gs, full model [NSIZE][nell]
  );

// use_linear_ps = 1: the linear Limber term C_gs_tomo subtracts
// ((D(a)/D(a_piv))^2 P_lin(k, a_piv), the per-lens-bin pivot of the
// FKEM split, no one-loop bias, IA through C1 only); 0: the full
// model.
void C_gs_tomo_limber_linpsopt_nointerp_ells(
    const double* ells,      // array of multipole values (length nell)
    const int nell,          // number of multipole values
    const int NSIZE,         // number of ggl power spectra
    const int use_linear_ps, // 1 = P_lin + linear kernels, 0 = full model
    double** out             // C_l^gs: full model or linear term [NSIZE][nell]
  );

// Both at once (either output may be NULL): one pass shares the nodes,
// the weights and the RSD kernel; bitwise two separate calls.
void C_gs_tomo_limber_nl_lin_nointerp_ells(
    const double* ells,      // array of multipole values (length nell)
    const int nell,          // number of multipole values
    const int NSIZE,         // number of ggl power spectra
    double** out,            // output [NSIZE][nell], full model (or NULL)
    double** out_lin         // output [NSIZE][nell], linear term (or NULL)
  );

// Batch computation at integer multipoles lmin..lmax-1.
// Thin wrapper around C_gs_tomo_limber_nointerp_ells.
void C_gs_tomo_limber_nointerp_batch(
    const int lmin,  // first multipole (inclusive)
    const int lmax,  // last multipole (exclusive)
    const int NSIZE, // number of lens-source spectra
    double** Cl      // output spectra [NSIZE][lmax]
  );

// Single-ell point diagnostics on the gg batch engine; nj must equal ni
// (auto spectra only). Slow: whole-tomography batch cost per call.
double C_gg_tomo_limber_linpsopt_nointerp(
    const double l,          // angular multipole
    const int ni,            // first tomographic bin
    const int nj,            // second tomographic bin
    const int use_linear_ps  // use linear matter power
  );

double C_gg_tomo_limber_nointerp(
    const double l, // angular multipole
    const int ni,   // first tomographic bin
    const int nj    // second tomographic bin
  );

// Batch galaxy-clustering C_l (auto spectra) at arbitrary multipole values.
// use_linear_ps = 1: the linear Limber term C_cl_tomo subtracts; 0: the
// full model.
void C_gg_tomo_limber_linpsopt_nointerp_ells(
    const double* ells,      // array of multipole values (length nell)
    const int nell,          // number of multipole values
    const int NSIZE,         // number of gg power spectra (= clustering_nbin)
    const int use_linear_ps, // 1 = P_lin, no one-loop bias; 0 = full model
    double** out             // C_l^gg: full model or linear term [NSIZE][nell]
  );

// Both at once (either output may be NULL): one pass shares the nodes,
// the radial weights and the RSD kernel; bitwise two separate calls.
void C_gg_tomo_limber_nl_lin_nointerp_ells(
    const double* ells,      // array of multipole values (length nell)
    const int nell,          // number of multipole values
    const int NSIZE,         // number of gg power spectra (= clustering_nbin)
    double** out,            // output [NSIZE][nell], full model (or NULL)
    double** out_lin         // output [NSIZE][nell], linear term (or NULL)
  );

// The four-output engine behind the wrapper above (each output may be
// NULL): the two FKEM terms plus the density-density part of each
// (kernel W_gal*b1 alone, one-loop bias kept in the full-model DD).
// The DD outputs feed the low-rank non-Limber split (C_cl_tomo_lowrank),
// which replaces only the DD part of the FKEM combination and needs
// Limber DD terms from the same quadrature, mask and summation order.
void C_gg_tomo_limber_nl_lin_dd_nointerp_ells(
    const double* ells,      // array of multipole values (length nell)
    const int nell,          // number of multipole values
    const int NSIZE,         // number of gg power spectra (= clustering_nbin)
    double** out,            // output [NSIZE][nell], full model (or NULL)
    double** out_lin,        // output [NSIZE][nell], linear term (or NULL)
    double** out_dd,         // [NSIZE][nell], DD of the full model (or NULL)
    double** out_dd_lin      // [NSIZE][nell], DD of the linear term (or NULL)
  );

// Batch galaxy-clustering Limber C_l (full model, auto spectra) at
// arbitrary multipoles: entry [nz][i] belongs to lens bin nz and ells[i].
void C_gg_tomo_limber_nointerp_ells(
    const double* ells,  // array of multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of gg power spectra (= clustering_nbin)
    double** out         // Limber C_l^gg, full model [NSIZE][nell]
  );

// Batch computation at integer multipoles lmin..lmax-1.
// Thin wrapper around C_gg_tomo_limber_nointerp_ells.
void C_gg_tomo_limber_nointerp_batch(
    const int lmin,   // first multipole (inclusive)
    const int lmax,   // last multipole (exclusive)
    const int NSIZE,  // number of gg power spectra (= clustering_nbin)
    double** Cl       // output [NSIZE][>=lmax], indexed as Cl[nz][l]
  );

// Projection helpers shared by the C engines.
#ifndef __cplusplus
#include "cosmolike/structs.h"
// Compile-time RSD gates (0 or 1) of the galaxy engines:
// - include_RSD_GS adds the W_RSD (redshift-space distortion) kernel to
//   the Limber gs integrand and gates the RSD row of the non-Limber
//   C_gs_tomo (nonlimber/cosmo2D_nonlimber_fkem.c).
// - include_RSD_GG is the same gate for the Limber C_gg and the RSD row
//   of the non-Limber C_cl_tomo; the FKEM pair cancels at high l only
//   when both carry the term.
enum { include_RSD_GS = 0, include_RSD_GG = 1 };
// 1.0 when a mode passes the window, 0.0 when the step removes it.
// The engines measure k in units of H0/c (k times c/H0); the thresholds
// are in h/Mpc, and cosmology.coverH0 = c/H0 in Mpc/h converts them.
static inline double gg_kwin_pass(
    const double k,   // wavenumber times c/H0
    const double K    // threshold in h/Mpc
  )
{
  const int below = (k <= K*cosmology.coverH0);
  return (below == gg_kwin.keep_ir) ? 1.0 : 0.0;
}

// 1 if any lens bin has a nonzero redshift-space counterterm alpha_2,
// 0 otherwise; fatal without the RSD row of the galaxy kernel.
int has_alpha2_galaxies(void);

// 1 if any lens bin has a nonzero selection coefficient A_sel, 0
// otherwise; fatal without the RSD row, or with the nonlinear Kaiser
// rows or alpha_2.
int has_selection_galaxies(void);

// The cached Gauss-Legendre rule of every gg pair panel. Call outside
// parallel regions; the caller must not free it.
const gsl_integration_glfixed_table* gg_pair_glrule(void);

// The nodes of the pair (ni, nj) Limber integrals: one rule per panel
// between the sorted support edges of both bins, plus a foreground
// panel when both are magnified. Call outside parallel regions.
cosmo_nodes create_cosmo_nodes_lens_pair(
    const int ni,                           // first lens bin
    const int nj,                           // second lens bin
    const gsl_integration_glfixed_table* w  // rule per panel
  );

// Batched cross-pair Limber C_l^gg of every installed pair: the full
// model, the linear term and the two DD references of the non-Limber
// splits (cosmo2D.c states each).
void C_gg_cross_tomo_limber_work(
    const cosmo_nodes* cn_all,    // nodes per pair [gg_cross_npairs]
    const double* lx,             // multipole values (length nell)
    const int nell,               // number of multipole values
    double** table,               // full model  [npairs][nell] (or NULL)
    double** table_lin,           // linear term [npairs][nell] (or NULL)
    double** table_dd,            // DD of the full model (or NULL)
    double** table_dd_lin         // DD of the linear term (or NULL)
  );

// The full model of every installed pair at explicit multipoles.
void C_gg_cross_tomo_limber_nointerp_ells(
    const double* ells,  // multipole values (length nell)
    const int nell,      // number of multipole values
    double** out         // pair C_l^gg, full model [gg_cross_npairs][nell]
  );

// Read the cached tables of C_ss_tomo_limber, C_gs_tomo_limber and
// C_gg_tomo_limber at every integer multipole in [lmin, lmax); the
// table builder must have run first.
void C_ss_tomo_limber_fill(
    const int nz,                       // shear pair index
    const int lmin,                     // first multipole to fill (inclusive)
    const int lmax,                     // last multipole to fill (exclusive)
    const double* RESTRICT ln_ell, // precomputed log(l) array, indexed by l
    double* RESTRICT out_EE,            // output EE C_l array, indexed by l
    double* RESTRICT out_BB             // output BB C_l array, indexed by l
  );

void C_gs_tomo_limber_fill(
    const int nz,                    // lens-source pair index
    const int lmin,                  // first multipole to fill (inclusive)
    const int lmax,                  // last multipole to fill (exclusive)
    const double* RESTRICT ln_ell,   // precomputed log(l) array, indexed by l
    double* RESTRICT out             // output C_l array, indexed by l
  );

void C_gg_tomo_limber_fill(
    const int nz,                    // lens bin index
    const int lmin,                  // first multipole to fill (inclusive)
    const int lmax,                  // last multipole to fill (exclusive)
    const double* RESTRICT ln_ell,   // precomputed log(l) array, indexed by l
    double* RESTRICT out             // output C_l array, indexed by l
  );
#endif
#ifdef __cplusplus
}
#endif

#undef RESTRICT
#endif // HEADER GUARD
