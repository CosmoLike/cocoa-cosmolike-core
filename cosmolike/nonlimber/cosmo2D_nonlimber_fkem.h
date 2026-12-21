#ifndef __COSMOLIKE_COSMO2D_NONLIMBER_FKEM_H
#define __COSMOLIKE_COSMO2D_NONLIMBER_FKEM_H
#ifdef __cplusplus
extern "C" {
#endif
void C_cl_tomo(
    double* const* const Cl,  // [nbins][LMAX], clustering spectra
    double tol                // relative Limber agreement; zero disables exit
  );

// Fourier-space data vectors: Limber C_gg at arbitrary multipoles plus the
// non-Limber correction of C_cl_tomo, interpolated between integers. With
// cross pairs installed it dispatches to a twin that also stashes their
// band-center corrections for C_gg_cross_tomo_ells.
void C_gg_tomo_ells(
    const double* ells,  // array of multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of gg power spectra (= clustering_nbin)
    double** out         // out: C_l^gg at the band centers [NSIZE][nell]
  );

// Non-Limber galaxy-galaxy lensing below Ntable.LMAX_NOLIMBER, per
// lens-source pair; tol <= 0 disables the per-pair early exit.
void C_gs_tomo(
    double* const* const Cl,  // Cl[pair][ell] up to LMAX_NOLIMBER
    double tol                // relative tolerance, <= 0 disables exit
  );

// Fourier-space data vectors: Limber C_gs at arbitrary multipoles plus the
// non-Limber correction, interpolated between integers, below LMAX_NOLIMBER.
void C_gs_tomo_ells(
    const double* ells,  // array of multipole values (length nell)
    const int nell,      // number of multipole values
    const int NSIZE,     // number of ggl power spectra
    double** out         // out: C_l^gs at the band centers [NSIZE][nell]
  );

#ifdef __cplusplus
}
#endif
#endif
