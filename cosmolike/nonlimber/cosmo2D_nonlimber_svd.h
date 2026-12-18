#ifndef __COSMOLIKE_COSMO2D_NONLIMBER_SVD_H
#define __COSMOLIKE_COSMO2D_NONLIMBER_SVD_H
#ifdef __cplusplus
extern "C" {
#endif
void set_lowrank_DD_GG(const int flag, const int nrank, const int lmax);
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
