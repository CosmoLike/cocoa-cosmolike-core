#ifndef __COSMOLIKE_COSMO2D_NONLIMBER_SVD_H
#define __COSMOLIKE_COSMO2D_NONLIMBER_SVD_H
#ifdef __cplusplus
extern "C" {
#endif

// Set the low-rank clustering controls stored in structs.c. With flag 0,
// FKEM is unchanged. The SVD keeps nrank modes per lens bin (1 to 16)
// and uses its own multipole cap lmax (32 to Ntable.LMAX), independent
// of limits.LMAX_NOLIMBER.
void set_lowrank_DD_GG(
    const int flag,   // 0 for FKEM, 1 for low-rank clustering
    const int nrank,  // retained singular modes per lens bin
    const int lmax    // multipole cap for this projection
  );

// With use_lowrank_DD_GG = 1 in structs.c, this low-rank counterpart
// of C_cl_tomo computes the density-density term with the full
// one-loop P_g through a per-bin SVD factorization of sqrt(P_g), one
// FFTLog row per kept rank, with no Limber hand-off below the path's
// own cap lowrank_DD_GG_lmax; RSD and magnification keep FKEM.
void C_cl_tomo_lowrank(
    double* const* const Cl,  // [nbins][LMAX], clustering spectra
    double tol                // relative Limber agreement; zero disables exit
  );

// For the low-rank engine with one-loop galaxies, correct the IR spectra
// in place. Add the finite-k projection of the white-noise constant and
// subtract its Limber-step projection. Other configurations are unchanged.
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
    double** out         // out: C_l^gg at the band centers [NSIZE][nell]
  );

#endif
#ifdef __cplusplus
}
#endif
#endif
