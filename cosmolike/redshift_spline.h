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

// Distinct interior cutoffs of nonzero final source samples, in ascending a.
// The caller provides room for MAX_SIZE_ARRAYS edges.
int shear_cutoffs(double amin, double amax, double* edges);

// upper edge (in z) of the shifted and stretched lens support
double zmax_lens_photoz(void);

// Scale-factor bounds of the line-of-sight integrals over bin i. amin is
// the earliest a with n(z) support, 1/(1 + zmax); amax the latest.

// 1/(1 + zmax_source_photoz()), the same for every source bin
double amin_source(int i);

// 1/(1 + max(zmin of the source table, 0.001)); i is unused
double amax_source(int i);

// amax_source with a check of the bin index
double amax_source_IA(int i);

// stretched upper edge of lens bin i, padded by 2 |photo-z shift|
double amin_lens(int i);

// stretched lower edge of lens bin i, padded by 2 |photo-z shift|; the
// source value when magnification bias is on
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

// find zlens bin of tomo combination (galaxy-galaxy lensing)
int ZL(int Nbin);

// find zsource bin of tomo combination (galaxy-galaxy lensing)
int ZS(int Nbin);

// find tomography combination index (galaxy-galaxy lensing); -1 when the
// pair is excluded
int N_ggl(int zl, int zs);

int Z1(int Nbin); // find z1 bin of tomo combination (cosmic shear)

int Z2(int Nbin); // find z2 bin of tomo combination (cosmic shear)

// find tomography combination index (cosmic shear)
int N_shear(int z1, int z2); 

int ZCL1(int Nbin); // find z1 bin of tomo combination (galaxy clustering)

int ZCL2(int Nbin); // find z2 bin of tomo combination (galaxy clustering)

// find tomography combination index (galaxy clustering)
int N_CL(int z1, int z2);

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// shear routines (for redshift distributions, including photo-zs)
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------

// source n(z) of bin nj at redshift zz, shifted by the photo-z shift of
// the bin; per unit redshift (the histogram is normalized to unit area)
double nz_source_photoz(double zz, const int nj); 

// mean true redshift of source galaxies in tomography bin ni
double zmean_source(int ni); 

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// clustering routines
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------

// lens n(z) of bin j at redshift zz, after the photo-z shift and
// stretch of the bin (divided by the stretch); per unit redshift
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
