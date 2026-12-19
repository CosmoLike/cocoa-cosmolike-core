#ifndef __COSMOLIKE_RADIAL_WEIGHTS_H
#define __COSMOLIKE_RADIAL_WEIGHTS_H
#ifdef __cplusplus
extern "C" {
#endif

// Radial (line-of-sight) weights of the Limber projections. Distances are
// in c/H0 units (fK = f_K(chi(a))), so the convergence prefactor
// 1.5 Omega_m (H0/c)^2 reduces to 1.5 Omega_m. a is the scale factor, nz
// a tomographic bin index.

// convergence kernel of source bin nz, 1.5 Omega_m fK/a g_tomo(a, nz),
// in (c/H0)^-1 units
double W_kappa(
    const double a, 
    const double fK, 
    const int nz
  );

// magnification kernel of lens bin nz: the W_kappa prefactor times
// g_lens(a, nz), units of W_kappa; the callers apply the magnification
// bias gbmag
double W_mag(double a, double fK, int nz);

// lens density per unit comoving distance, n(z(a)) * H/H0, in (c/H0)^-1
// units; hoverh0 = H(a)/H0 from the caller
double W_gal(double a, int nz, double hoverh0);

// source redshift distribution (radial weight for IA,source clustering);
// same construction and units as W_gal
double W_source(double a, int nz, double hoverh0);

// linear growth rate f = dlnD/dlna at scale factor aa, dimensionless
double f_rsd(double aa);

// two-point Limber RSD kernel of lens bin nz at l = ell + 1/2, from the
// scale factors a0 and a1 of the two Bessel-peak points; units of W_gal
double W_RSD(double l, double a0, double a1, int nz);

// W_RSD with the growth rate set to 1 (the selection term, gsel)
double W_RSD_unit(double l, double a0, double a1, int nz);


double W_y(double a); // efficiency weight function for Compton-y

//double W_mag_cluster(double a, double fK, int nz, int nl);
//double W_cluster(int nz, double a, double chi, double hoverh0);

#ifdef __cplusplus
}
#endif
#endif // HEADER GUARD
