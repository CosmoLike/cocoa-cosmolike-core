#ifndef __COSMOLIKE_COSMO2D_NONLIMBER_SVD_H
#define __COSMOLIKE_COSMO2D_NONLIMBER_SVD_H
#ifdef __cplusplus
extern "C" {
#endif

// runtime switch and knobs of the low-rank non-Limber
// galaxy clustering (cosmo2D_nonlimber_svd.c use_lowrank_DD_GG and friends): flag 0
// keeps the FKEM path bit-identical; nrank = SVD ranks kept per
// lens bin (1..16); lmax = the low-rank path's own non-Limber cap
// (32..Ntable.LMAX), independent of limits.LMAX_NOLIMBER
void set_lowrank_DD_GG(const int flag, const int nrank, const int lmax);

// The low-rank counterpart of C_cl_tomo (cosmo2D_nonlimber_fkem.c
// use_lowrank_DD_GG = 1): the density-density term carries the full
// one-loop P_g through a per-bin SVD factorization of sqrt(P_g), one
// FFTLog row per kept rank, with no Limber hand-off below the path's
// own cap lowrank_DD_GG_lmax; RSD and magnification keep FKEM.
void C_cl_tomo_lowrank(
    double* const* const Cl,
    double tol
  );
void C_gg_kwindow_white_noise_ells(
    const double* ells,   // band centers (length nell)
    const int nell,       // number of band centers
    double** out,         // autos [clustering_nbin][nell]
    double** outx         // pairs [gg_cross_npairs][nell] (or NULL)
  );

#ifndef __cplusplus
void C_gg_tomo_lowrank_ells(
    const double* ells,  // array of multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of gg power spectra (= clustering_nbin)
    double** out         // output [NSIZE][nell]
  );

#endif
#ifdef __cplusplus
}
#endif
#endif
