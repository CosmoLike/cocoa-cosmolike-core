#ifndef __COSMOLIKE_COSMO2D_NONLIMBER_FKEM_H
#define __COSMOLIKE_COSMO2D_NONLIMBER_FKEM_H
#ifdef __cplusplus
extern "C" {
#endif
void C_cl_tomo(
    double* const* const Cl,
    double tol
  );
void C_gg_tomo_ells(
    const double* ells,  // array of multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of gg power spectra (= clustering_nbin)
    double** out         // output [NSIZE][nell]
  );
void C_gs_tomo(
    double* const* const Cl,
    double tol
  );
void C_gs_tomo_ells(
    const double* ells,  // array of multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of ggl power spectra
    double** out         // output [NSIZE][nell]
  );

#ifdef __cplusplus
}
#endif
#endif
