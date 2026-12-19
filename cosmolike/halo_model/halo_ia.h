#ifndef COSMOLIKE_HALO_IA_H
#define COSMOLIKE_HALO_IA_H
#ifdef __cplusplus
extern "C" {
#endif
// halo-model intrinsic alignment (Fortuna et al. 2021), one IA
// population over the source redshift range; k in (c/H0)^-1
double ia_f_red_central(const double a);

double ia_p1h_dI(
    const double k,  // wavenumber in (c/H0)^-1
    const double a   // scale factor
  );

double ia_p1h_II(
    const double k,  // wavenumber in (c/H0)^-1
    const double a   // scale factor
  );

double ia_window_2h(const double k);

#ifdef __cplusplus
}
#endif
#endif
