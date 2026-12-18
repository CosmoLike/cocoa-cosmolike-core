#ifndef COSMOLIKE_COSMO2D_CMB_H
#define COSMOLIKE_COSMO2D_CMB_H
#include "cosmolike/cosmo2D.h"
#ifdef __cplusplus
extern "C" {
#endif
double beam_cmb(const int l);
double w_pixel(const int l);
double w_gk_tomo(const int nt, const int ni, const int limber);
double w_ks_tomo(const int nt, const int ni, const int limber);
void C_gk_tomo_limber_nointerp_ells(
    const double* ells,  // array of multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of lens tomographic bins (= clustering_nbin)
    double** out         // output [NSIZE][nell], indexed as out[nz][i]
  );
void C_gk_tomo_limber_nointerp_batch(
    const int lmin,
    const int lmax,
    const int NSIZE,
    double** Cl
  );
double C_gk_tomo_limber_nointerp(
    const double l,   // multipole moment
    const int ni      // lens redshift bin index
  );
double C_gk_tomo_limber(const double l, const int ni);
void C_ks_tomo_limber_nointerp_ells(
    const double* ells,  // array of multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of source tomographic bins (= shear_nbin)
    double** out         // output [NSIZE][nell], indexed as out[nz][i]
  );
void C_ks_tomo_limber_nointerp_batch(
    const int lmin,   // first multipole (inclusive)
    const int lmax,   // last multipole (exclusive)
    const int NSIZE,  // number of source tomographic bins (= shear_nbin)
    double** Cl       // output [NSIZE][>=lmax], indexed as Cl[nz][l]
  );
double C_ks_tomo_limber_nointerp(
    const double l,   // multipole moment
    const int ns      // source redshift bin index
  );
void dC_ks_dlnk_tomo_limber_work(
    const double* lnkx,  // ln k grid values (length nlnk), k in (Mpc/h)^-1
    const int nlnk,      // number of ln k grid values
    const double* lx,    // multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of source tomographic bins (= shear_nbin)
    const int normalize, // 1: write dlnC = dC/C_ks; 0: write dC
    double*** table      // output [NSIZE][nlnk][nell]
  );
double C_ks_tomo_limber(const double l, const int ni);
double C_kk_limber_nointerp(const double l, const int init);
double C_kk_limber(const double l);
double int_for_C_kk_limber(double a, void* params);
void C_gk_tomo_limber_fill(const int nz, const int lmin, const int lmax, const double* RESTRICT ln_ell, double* RESTRICT out);
void C_ks_tomo_limber_fill(const int nz, const int lmin, const int lmax, const double* RESTRICT ln_ell, double* RESTRICT out);
#ifdef __cplusplus
}
#endif
#endif
