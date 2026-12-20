#ifndef COSMOLIKE_BIHALOFIT_TABLE_H
#define COSMOLIKE_BIHALOFIT_TABLE_H

#ifdef __cplusplus
extern "C" {
#endif

// Columns of the redshift-dependent fit. The corresponding tuple is in
// BiHalofitProducer._native_table. All fitted functions use q = k R_nl
// and the numerical units of Takahashi et al. (2019), Appendix B.
enum {
  BH_GROWTH2, // D(z)^2, linear growth squared
  BH_RADIUS,  // R_nl, nonlinear radius in Mpc/h
  BH_B, BH_C, // second one-halo amplitude and low-q suppression scale
  BH_F, BH_G, BH_H, // rational multiplier of the linear power
  BH_M, BH_N,       // amplitudes in the additive effective power
  BH_MU, BH_NU,     // their respective exponents of q
  BH_P,       // suppresses the additive power at small q
  BH_E,       // damps each leg of the three-halo term
  BH_D,       // cyclic correction to the gravity kernel
  BH_NCOEFF
};

// Each side table stores k in h/Mpc and P_lin(k,0) in (Mpc/h)^3 in
// successive planes. All arrays are contiguous in C order. The caller
// discards the output on error (nonzero return).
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
    double* output              // [nz,nk,nu,nv] ln B, B in (Mpc/h)^6
  );

#ifdef __cplusplus
}
#endif
#endif
