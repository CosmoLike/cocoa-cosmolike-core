#ifndef COSMOLIKE_RADIAL_WEIGHTS_CMB_H
#define COSMOLIKE_RADIAL_WEIGHTS_CMB_H
#ifdef __cplusplus
extern "C" {
#endif
double W_k(
    double a,  // scale factor, 0 < a < 1
    double fK  // comoving distance in c/H0
  );
#ifdef __cplusplus
}
#endif
#endif
