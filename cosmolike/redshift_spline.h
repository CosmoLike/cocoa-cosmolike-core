#ifndef __COSMOLIKE_REDSHIFT_SPLINE_H
#define __COSMOLIKE_REDSHIFT_SPLINE_H
#ifdef __cplusplus
extern "C" {
#endif

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// integration boundary routines
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------

// upper edge (in z) of the shifted source support and of the shifted and
// stretched lens support: the start of every line-of-sight integral
double zmax_source_photoz(void);
// Upper redshift of the shear-shear Limber quadrature only.
double zmax_ss_limber(void);
double zmax_lens_photoz(void);
double amin_source(int i);

double amax_source(int i);

double amax_source_IA(int i);

double amin_lens(int i);

double amax_lens(int i);

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// redshift overlap tests, allowed tomography combinations
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------

// test whether the (l,zl) bin is in the linear clustering regime
int test_kmax(double l, int zl); 

// 1 when (lens bin zl, source bin zs) is a galaxy-galaxy lensing pair of
// the data vector, 0 when tomo.ggl_exclude lists it (no redshift test)
int test_zoverlap(int zl, int zs); 

int ZL(int Nbin); // find zlens bin of tomo combination (galaxy-galaxy lensing)

int ZS(int Nbin); // find zsource bin of tomo combination (galaxy-galaxy lensing)

int N_ggl(int zl, int zs); // find tomo bin number tomography combination

int Z1(int Nbin); // find z1 bin of tomo combination (cosmic shear)

int Z2(int Nbin); // find z1 bin of tomo combination (cosmic shear)

// find tomo bin number tomography combination (cosmic shear)
int N_shear(int z1, int z2); 

int ZCL1(int Nbin); // find z1 bin of tomo combination (galaxy clustering)

int ZCL2(int Nbin); // find z2 bin of tomo combination (galaxy clustering)

// find tomo bin number tomography combination (galaxy clustering)
int N_CL(int z1, int z2);

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// shear routines (for redshift distributions, including photo-zs)
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------

double nz_source_photoz(double zz, const int nj); 

// mean true redshift of source galaxies in tomography bin ni
double zmean_source(int ni); 

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// clustering routines
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------

double nz_lens_photoz(double zz, int j); 

// fiducial mean true redshift of lens bin ni (no photo-z shift or
// stretch), stored by set_lens_sample: a fixed reference redshift
double zmean(int ni);

// mean true redshift of every lens bin at the current photo-z nuisance
// (uncached); set_lens_sample fills the fiducial means with it
void zmean_all(double* out);

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// lens efficiencies
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------

double g_cmb(double a); // lens efficiency for CMB lensing

// lens efficiency of source galaxies in tomography bin ni
double g_tomo(double a, const int ni);

// integral of the squared lens efficiency over the source n(z) of bin ni
// (not the square of g_tomo)
double g2_tomo(double a, int ni);

// lens efficiency of *lens* galaxies in tomography bin ni
// used in magnification calculations
double g_lens(double a,  int ni);

#ifdef __cplusplus
}
#endif
#endif // HEADER GUARD
