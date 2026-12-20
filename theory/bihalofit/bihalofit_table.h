#ifndef COSMOLIKE_BIHALOFIT_TABLE_H
#define COSMOLIKE_BIHALOFIT_TABLE_H

#ifdef __cplusplus
extern "C" {
#endif

// Coefficients in the order supplied by theory/bihalofit/model.py.
enum {
  BH_GROWTH2, BH_RADIUS, BH_B, BH_C, BH_F, BH_G, BH_H, BH_M, BH_N,
  BH_MU, BH_NU, BH_P, BH_E, BH_D, BH_NCOEFF
};

// The first plane of each side table contains k in h/Mpc, its second
// plane P_lin(k,0) in (Mpc/h)^3. All arrays are contiguous in C order.
// Return zero on success. The caller discards the output on any error.
int bihalofit_fill_baseline_table(
    int nz, int nk, int nu, int nv,
    const double* middle,       // [2,nk]
    const double* small,        // [2,nk,nu]
    const double* large,        // [2,nk,nu,nv]
    const double* shape,        // [3,nz,nu,nv] amplitude, alpha, beta
    const double* coefficients, // [nz,BH_NCOEFF]
    double* output              // [nz,nk,nu,nv] ln B in (Mpc/h)^6
);

#ifdef __cplusplus
}
#endif
#endif
