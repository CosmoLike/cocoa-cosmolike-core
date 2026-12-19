#ifndef __COSMOLIKE_RADIAL_WEIGHTS_H
#define __COSMOLIKE_RADIAL_WEIGHTS_H
#ifdef __cplusplus
extern "C" {
#endif

// Radial (line-of-sight) weights of the Limber projections. Distances are
// in c/H0 units (fK = f_K(chi(a))), so the convergence prefactor
// 1.5 Omega_m (H0/c)^2 reduces to 1.5 Omega_m. a is the scale factor, nz
// a tomographic bin index.

// source-bin convergence kernel 1.5 Omega_m fK/a g_tomo(a, nz), in (c/H0)^-1
double W_kappa(
    const double a,  // cosmic scale factor
    const double fK, // comoving angular-diameter distance
    const int nz     // tomographic bin index
  );

// magnification kernel of lens bin nz: the W_kappa prefactor times
// g_lens(a, nz), units of W_kappa; the callers apply the magnification
// bias gbmag
double W_mag(
    double a,  // cosmic scale factor
    double fK, // comoving angular-diameter distance
    int nz     // tomographic bin index
  );

// lens density per unit comoving distance, n(z(a)) * H/H0, in (c/H0)^-1
// units; hoverh0 = H(a)/H0 from the caller
double W_gal(
    double a,       // cosmic scale factor
    int nz,         // tomographic bin index
    double hoverh0  // H(a)/H0
  );

// source redshift distribution (radial weight for IA,source clustering);
// same construction and units as W_gal
double W_source(
    double a,       // cosmic scale factor
    int nz,         // tomographic bin index
    double hoverh0  // H(a)/H0
  );

// linear growth rate f = dlnD/dlna at scale factor aa, dimensionless
double f_rsd(double aa);

// two-point Limber RSD kernel of lens bin nz at l = ell + 1/2, from the
// scale factors a0 and a1 of the two Bessel-peak points; units of W_gal
double W_RSD(
    double l,  // angular multipole
    double a0, // first scale-factor node
    double a1, // second scale-factor node
    int nz     // tomographic bin index
  );

// W_RSD with the growth rate set to 1 (the selection term, gsel)
double W_RSD_unit(
    double l,  // angular multipole
    double a0, // first scale-factor node
    double a1, // second scale-factor node
    int nz     // tomographic bin index
  );


double W_y(double a); // efficiency weight function for Compton-y


#ifdef __cplusplus
}
#endif
#endif // HEADER GUARD
