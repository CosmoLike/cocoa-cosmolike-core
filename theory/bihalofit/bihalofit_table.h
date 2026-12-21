#ifndef COSMOLIKE_BIHALOFIT_TABLE_H
#define COSMOLIKE_BIHALOFIT_TABLE_H

#ifdef __cplusplus
extern "C" {
#endif

// Columns of the redshift-dependent fit. The corresponding tuple is in
// BiHalofitProducer._native_table. All fitted functions use q = k R_nl
// and the numerical units of Takahashi et al. (2019), Appendix B.
enum {
  BH_GROWTH2, // D(z)^2, linear growth squared (dimensionless)
  BH_RADIUS,  // R_nl (Eq. B1), nonlinear radius in Mpc/h
  BH_B,       // b (B4, B8), second one-halo amplitude in (h/Mpc)^2
  BH_C,       // c (B4, B8), low-q suppression scale (dimensionless)
  BH_F,       // f (B6, B10), quadratic numerator (dimensionless)
  BH_G,       // g (B6, B10), linear denominator (dimensionless)
  BH_H,       // h (B6, B10), quadratic denominator (dimensionless)
  BH_M,       // m (B6, B10), first additive amplitude in (h/Mpc)^3
  BH_N,       // n (B6, B10), second additive amplitude in (h/Mpc)^3
  BH_MU,      // mu (B6, B10), exponent of the m term (dimensionless)
  BH_NU,      // nu (B6, B10), exponent of the n term (dimensionless)
  BH_P,       // p (B6, B10), additive low-q suppression (dimensionless)
  BH_E,       // e (B6, B10), three-halo damping (dimensionless)
  BH_D,       // d (B5, B10), cyclic gravity correction (dimensionless)
  BH_NCOEFF   // number of redshift-dependent coefficients
};

// Each side table stores k in h/Mpc and P_lin(k,0) in (Mpc/h)^3 in
// successive planes, ordered s <= k <= l <= k + s. The first three
// shape planes are A in (h/Mpc)^2, alpha, beta (Eq. B8). The four
// optional planes store A*u^alpha, b*u^beta, A*(1+u*v)^alpha and
// b*(1+u*v)^beta, where u = s/k and v = (l-k)/s.
// All arrays are contiguous in C order. A zero return means success;
// the caller discards the output on a nonzero return.
int bihalofit_fill_baseline_table(
    int nz,                     // redshift rows
    int nk,                     // middle-side samples
    int nu,                     // short/middle ratios
    int nv,                     // long-side gaps per ratio
    const double* middle,       // [2,nk]
    const double* small,        // [2,nk,nu]
    const double* large,        // [2,nk,nu,nv]
    const double* shape,        // [3 or 7,nz,nu,nv], see model.py
    int planes,                 // three fit parameters, optionally four factors
    const double* coefficients, // [nz,BH_NCOEFF]
    int nthreads,               // requested team, 0 uses the OpenMP default
    int* team_size,             // optional, actual workers in the fill region
    double* output              // [nz,nk,nu,nv] ln B, B in (Mpc/h)^6
  );

#ifdef __cplusplus
}
#endif
#endif
