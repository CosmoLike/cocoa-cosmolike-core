#ifndef COSMOLIKE_REDSHIFT_SPLINE_CMB_H
#define COSMOLIKE_REDSHIFT_SPLINE_CMB_H
#ifdef __cplusplus
extern "C" {
#endif
// Warm with a > 1/1091 outside OpenMP after cosmology.random or
// Ntable.random changes, before reading the source-plane cache in parallel.
double g_cmb(double a);
#ifdef __cplusplus
}
#endif
#endif
