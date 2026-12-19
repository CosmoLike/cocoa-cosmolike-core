#ifndef __COSMOLIKE_HALO_H
#define __COSMOLIKE_HALO_H
#ifdef __cplusplus
extern "C" {
#endif

// HALO BIAS OPTIONS ---------------------------
#define HALO_BIAS_TINKER_2010 0
#define HALO_BIAS_SHETH_MO_TORMEN_2001 1

// HMF OPTIONS ---------------------------------
#define HMF_TINKER_2010 0
#define HMF_TINKER_2008 1

// CONCENTRATION OPTIONS -----------------------
#define CONCENTRATION_BHATTACHARYA_2013 0
#define CONCENTRATION_DUFFY_2008 1

// HALO PROFILE OPTIONS ------------------------
#define HALO_PROFILE_NFW 0

// FIELDS EXPOSED BY sigma2_field(M,a,field) -------------------------
// sigma2_field is in cosmo3D.c. Both variances are available for
// diagnostics. Halo statistics always use HALO_FIELD_CB: P_cb and
// rho_crit (Omega_m - Omega_nu), excluding neutrinos. HALO_FIELD_MATTER
// uses P_lin and rho_crit Omega_m for total-matter comparisons.
#define HALO_FIELD_MATTER 0
#define HALO_FIELD_CB 1

double hb1nu(
    const double nu,  // peak height delta_c/sigma_cb(M,a)
    const double a    // scale factor (unused by the Tinker bias fit)
  );

double fnu(
    const double nu,  // peak height delta_c/sigma_cb(M,a)
    const double a    // scale factor, 0 < a < 1 (aborts otherwise)
  );

double conc(
    const double m,  // halo mass in M_sun/h
    const double a   // scale factor
  );

double bias_norm(const double a);

double dlognudlogm(
    const double M,  // halo mass in M_sun/h
    const double a   // scale factor
  );

double u_nfw_c(
    const double c,  // concentration r_Delta/r_s
    const double k,  // wavenumber in (c/H0)^-1
    const double m,  // halo mass in M_sun/h
    const double a   // scale factor (unused: r_Delta and k are comoving)
  );

double ngal(
    const int ni,   // galaxy redshift bin
    const double a  // scale factor, 0 < a <= 1
  );

double bgal(
    const int ni,   // galaxy redshift bin
    const double a  // scale factor, 0 < a <= 1
  );

double p_gm(
    const double k,  // positive wavenumber in (c/H0)^-1
    const double a,  // scale factor, 0 < a <= 1
    const int ni     // galaxy redshift bin
  );

double p_gg(
    const double k,  // positive wavenumber in (c/H0)^-1
    const double a,  // scale factor, 0 < a <= 1
    const int ni,    // first galaxy bin
    const int nj     // same galaxy bin as ni
  );

void set_HOD(const int ni);

#ifdef __cplusplus
}
#endif
#endif // HEADER GUARD
