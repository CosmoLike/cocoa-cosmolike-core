#include <stdbool.h>

#ifndef __COSMOLIKE_COSMO3D_H
#define __COSMOLIKE_COSMO3D_H
#ifdef __cplusplus
extern "C" {
#endif

// Distances are in c/H0 units, wavenumbers in (c/H0)^-1 units and power
// spectra in (c/H0)^3 units (cosmo3D.c explains the conversions from the
// Mpc/h tables). a is the scale factor, a = 1/(1+z).

struct chis {
  double chi;    // comoving distance chi(a), c/H0 units
  double dchida; // |dchi/da| = (1/a^2) dchi/dz, c/H0 units
};

struct growths {
  double D; // linear growth factor D(a), dimensionless
  double f; // growth rate f = dlnD/dlna, dimensionless
};

// D(a) normalized to D(1) = 1 and f(a), from one table lookup
struct growths growfac_all(const double a);

// return chi and dchi_da from one table lookup (linear interpolation of
// chi and of its finite-difference slopes; see chi_all in cosmo3D.c),
// cheaper than calling chi and dchi_da separately
struct chis chi_all(const double a);

// linear growth factor D(a) = G(z)*a; normalize_z0 = true divides by
// G(0), so that D(1) = 1
double norm_growfac(
    const double a,          // cosmic scale factor
    const bool normalize_z0  // normalize growth at z = 0
  );

// growth rate f = dlnD/dlna; the argument is the redshift z, not a
double f_growth(const double z);

// linear growth factor D(a), normalized to D(1) = 1
double growfac(const double a);

// comoving angular diameter distance f_K(chi); chi and f_K in c/H0 units
double f_K(double chi);

// comoving distance chi(a), c/H0 units
double chi(const double a);

// dchi/dz = H0/H(z), c/H0 units
double dchi_dz(const double a);

// |dchi/da| = (1/a^2) dchi/dz, c/H0 units
double dchi_da(const double a);

// H(a)/H0, dimensionless
double hoverh0(const double a);

// H(a)/H0 from a dchi/da value the caller already holds (from chi_all)
double hoverh0v2(
    const double a,      // cosmic scale factor
    const double dchida  // distance derivative dchi/da
  );

// scale factor a with chi(a) = io_chi; io_chi in c/H0 units
double a_chi(const double io_chi);

// (re)build a_chi's bucket index from cosmology.chi; set_distances calls
// it after every refill of the table
void set_chi_bucket_index(void);

// linear matter power spectrum P_lin(k, a); k in (c/H0)^-1 units,
// P in (c/H0)^3 units
double p_lin(
    const double k, // wavenumber [(c/H0)^-1]
    const double a  // cosmic scale factor
  );

// linear cold dark matter + baryon P(k, a) (cosmology.lnPL_cb); units as p_lin
double p_lin_cb(
    const double k, // wavenumber [(c/H0)^-1]
    const double a  // cosmic scale factor
  );

// Cold dark matter + baryon density fraction, Omega_m - Omega_nu
double omega_halo_field(void);

// nonlinear matter power spectrum P_nl(k, a), times the baryonic ratio
// when it is enabled; units as p_lin
double p_nonlin(
    const double k, // wavenumber [(c/H0)^-1]
    const double a  // cosmic scale factor
  );

// P(k, a) of the run mode: p_lin if "linear", else p_nonlin; units as p_lin
double Pdelta(
    double k_NL, // wavenumber [(c/H0)^-1]
    double a     // cosmic scale factor
  ); // k in (c/H0)^-1 units

// forget the run-mode latch of Pdelta (init_cosmo_runmode, initial_setup)
void reset_pdelta_dispatch(void);

// at one scale factor a and n wavenumbers: out[m] = p_lin(k[m], a),
// p_nonlin(k[m], a), Pdelta(k[m], a), bitwise the per-call functions (the
// z half of the table read runs once per call, not once per wavenumber)
void p_lin_at_a(
    const double a,  // cosmic scale factor
    const double* k, // wavenumber [(c/H0)^-1]
    const int n,     // number of wavenumbers
    double* out      // power values [n]
  );

void p_nonlin_at_a(
    const double a,  // cosmic scale factor
    const double* k, // wavenumber [(c/H0)^-1]
    const int n,     // number of wavenumbers
    double* out      // power values [n]
  );

void Pdelta_at_a(
    const double a,  // cosmic scale factor
    const double* k, // wavenumber [(c/H0)^-1]
    const int n,     // number of wavenumbers
    double* out      // power values [n]
  );
// A common log multipole grid for repeated fixed-distance reads.
// log10(k/coverH0) = log10(ell+1/2) - log10(f_K*coverH0) for Limber
// k=(ell+1/2)/f_K. The caller frees the returned array after the rows.
double* limber_log_ell(
    const double* ell, // [n] multipoles
    const int n        // number of multipoles
  );
void limber_power_row(
    const double a,       // cosmic scale factor
    const double* k,      // [n] wavenumbers in (c/H0)^-1
    const int n,          // number of multipoles
    double* out,          // [n] power in (c/H0)^3
    const double* logell, // [n] log10(ell+1/2)
    const double fk,      // transverse distance f_K in c/H0
    const int linear      // 1 linear power, 0 configured run mode
  );


// modified-gravity Sigma(a); this implementation is GR only and returns 0
double MG_Sigma(double a);

// P_bary/P_DMO at k_NL in (c/H0)^-1 units; 1 when baryons are off
double PkRatio_baryons(
    double k_NL, // wavenumber [(c/H0)^-1]
    double a     // cosmic scale factor
  );

// cold dark matter + baryon variance sigma^2(M, a), the one halo
// statistics use; M in M_sun/h, result dimensionless
double sigma2(
    const double M, // halo mass [M_sun/h]
    const double a  // cosmic scale factor
  );

// Serial initial_setup hook: destroy cached variance plans and tables.
void reset_variance_tables(void);

// Variance and logarithmic rms slope at scale factor a. field is
// HALO_FIELD_MATTER or HALO_FIELD_CB; M is in M_sun/h.
double sigma2_field(
    const double M,  // halo mass [M_sun/h]
    const double a,  // cosmic scale factor
    const int field  // matter or cold-matter field
  );
double dlnsigma_dlnm_field(
    const double M,  // halo mass [M_sun/h]
    const double a,  // cosmic scale factor
    const int field  // matter or cold-matter field
  );

// Dedicated total-matter top-hat variance (the BiHalofit convention;
// sigma2 above is the cb variance halo statistics use). M in M_sun/h.
double sigma2_matter(
    const double M, // halo mass [M_sun/h]
    const double a  // cosmic scale factor
  );

// BiHalofit background quantities from the Gaussian-window variance of
// the linear total-matter field (cosmo3D.c, the Gaussian-window
// section). R is in Mpc/h:
//
//   - sigma_G^2(R,a) and its logarithmic slope;
//   - the nonlinear radius R_NL(a), with sigma_G(R_NL,a) = 1;
//   - the effective spectral slope n_eff(a) = -3 - dln sigma_G^2/dlnR
//     at R_NL;
//   - sigma8(a), read from the total-matter top-hat table at R = 8 Mpc/h.
double sigma2_gauss(
    const double R, // smoothing radius [Mpc/h]
    const double a  // cosmic scale factor
  );
double dlnsigma2_gauss_dlnr(
    const double R, // smoothing radius [Mpc/h]
    const double a  // cosmic scale factor
  );
double rnl_gauss(const double a);
double neff_gauss(const double a);
double sigma8_matter(const double a);

#ifdef __cplusplus
}
#endif
#endif // HEADER GUARD
