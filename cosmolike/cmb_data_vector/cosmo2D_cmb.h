#ifndef COSMOLIKE_COSMO2D_CMB_H
#define COSMOLIKE_COSMO2D_CMB_H
#include "cosmolike/cosmo2D.h"
#ifdef __cplusplus
extern "C" {
#endif

// CMB beam transfer function B_l (Gaussian approximation); zero outside
// the [cmb.lk_wxk[RANGE_MIN], cmb.lk_wxk[RANGE_MAX]] cross-correlation
// multipole range.
double beam_cmb(const int l);

// Precomputed HEALPix pixel window function at multipole l; zero for
// l < 0 and l >= cmb.healpixwin_ncls; exits when no window is loaded.
double w_pixel(const int l);
double w_gk_tomo(
    const int nt,     // angular bin index (0..Ntheta-1)
    const int ni,     // lens redshift bin
    const int limber  // 1 = Limber (required), 0 = not implemented
  );
double w_ks_tomo(
    const int nt,     // angular bin index (0..Ntheta-1)
    const int ni,     // source redshift bin
    const int limber  // 1 = Limber (required), 0 = not implemented
  );
void C_gk_tomo_limber_nointerp_ells(
    const double* ells,  // array of multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of lens tomographic bins (= clustering_nbin)
    double** out         // out: C_l^gk [NSIZE][nell], out[nz][i]
  );
void C_gk_tomo_limber_nointerp_batch(
    const int lmin,   // first multipole (inclusive)
    const int lmax,   // last multipole (exclusive)
    const int NSIZE,  // lens bins (clustering_nbin)
    double** Cl       // out: C_l^gk [NSIZE][>=lmax], Cl[nz][l]
  );
double C_gk_tomo_limber_nointerp(
    const double l,   // multipole moment
    const int ni      // lens redshift bin index
  );
double C_gk_tomo_limber(
    const double l,  // angular multipole
    const int ni     // lens redshift bin
  );
void C_ks_tomo_limber_nointerp_ells(
    const double* ells,  // array of multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of source tomographic bins (= shear_nbin)
    double** out         // out: C_l^ks [NSIZE][nell], out[nz][i]
  );
void C_ks_tomo_limber_nointerp_batch(
    const int lmin,   // first multipole (inclusive)
    const int lmax,   // last multipole (exclusive)
    const int NSIZE,  // number of source tomographic bins (= shear_nbin)
    double** Cl       // out: C_l^ks [NSIZE][>=lmax], Cl[nz][l]
  );
double C_ks_tomo_limber_nointerp(
    const double l,   // multipole moment
    const int ns      // source redshift bin index
  );

// Batch computation of the scale-cut derivative dC_ks/dlnk (2011.06469
// eq 17) on a (ln k, ell) grid. Each (k, ell) maps onto the single Limber
// node chi(a) = (l + 1/2)/k; a node outside a bin's source support gives
// 0 for that bin (the support differs per source bin, unlike ss).
//
// With normalize = 1 the output is instead dlnC_ks/dlnk = (dC/dlnk)/C_ks,
// with C_ks computed inside on the same thread team and the division
// fused into the fill loop (entries where either factor vanishes are 0);
// normalize = 0 gives the raw dC the real-space dlnw_ks machinery needs.
void dC_ks_dlnk_tomo_limber_work(
    const double* lnkx,  // ln k grid values (length nlnk), k in (Mpc/h)^-1
    const int nlnk,      // number of ln k grid values
    const double* lx,    // multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of source tomographic bins (= shear_nbin)
    const int normalize, // 1: write dlnC = dC/C_ks; 0: write dC
    double*** table      // out: dC_l^ks/dln k (or dln C_l^ks/dln k)
                         // [NSIZE][nlnk][nell]
  );
double C_ks_tomo_limber(
    const double l,  // multipole moment (continuous)
    const int ni     // source redshift bin
  );
double C_kk_limber_nointerp(
    const double l,  // angular multipole
    const int init   // 1 warms the kernel, 0 integrates
  );
double C_kk_limber(const double l);
double int_for_C_kk_limber(
    double a,     // scale factor, 0 < a < 1
    void* params  // GSL input, first double is the multipole
  );
// Call C_gk_tomo_limber serially with the current model and sampling
// settings before this read-only batch fill.
void C_gk_tomo_limber_fill(
    const int nz,          // lens redshift bin
    const int lmin,        // first multipole, included
    const int lmax,        // upper multipole bound, excluded
    const double* ln_ell,  // ln(ell) at each integer multipole
    double* out            // spectrum indexed by multipole
  );
// Call C_ks_tomo_limber serially with the current model and sampling
// settings before this read-only batch fill.
void C_ks_tomo_limber_fill(
    const int nz,          // source redshift bin
    const int lmin,        // first multipole, included
    const int lmax,        // upper multipole bound, excluded
    const double* ln_ell,  // ln(ell) at each integer multipole
    double* out            // spectrum indexed by multipole
  );
#ifdef __cplusplus
}
#endif
#endif
