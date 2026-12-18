#ifndef COSMOLIKE_PREPARE_PK_H
#define COSMOLIKE_PREPARE_PK_H
#ifdef __cplusplus
extern "C" {
#endif

// Power and smooth share n >= 4 log-spaced k in [1e-7, 100] h/Mpc. The
// DESI fiducial acoustic extrema stay fixed as the evaluation grid refines.
void peakaverage_rept(int n,
                      const double* k,
                      const double* power,
                      double h,
                      double omega_cb,
                      double omega_b,
                      double ns,
                      double rdrag_mpc,
                      double* smooth);

// Use n >= 3 increasing positive k with positive endpoint power and
// nout >= 1 positive targets kout, all wavenumbers in h/Mpc.
// P versus ln(k) with natural cubic end conditions and power-law tails.
void continue_rept_power(int n,
                         const double* k,
                         const double* p,
                         int nout,
                         const double* kout,
                         double* out);

// Release top-hat rms at R = 8 Mpc/h. Input samples are logarithmically
// spaced between 1e-7 and 100 h/Mpc. Calls and reset are serial.
double sigma8_rept(int n, const double* power);
void reset_rept_sigma8(void);

#ifdef __cplusplus
}
#endif
#endif
