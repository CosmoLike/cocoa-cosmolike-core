#ifndef __COSMOLIKE_COSMO2D_NONLIMBER_H
#define __COSMOLIKE_COSMO2D_NONLIMBER_H
#ifdef __cplusplus
extern "C" {
#endif

// Set use_nonlinear_kaiser_GG, stored in structs.c. A flag of 0 keeps
// the linear Kaiser terms bit for bit. A flag of 1 adds the one-loop
// velocity spectra to the non-Limber RSD rows.
void set_nonlinear_kaiser_GG(const int flag);

// the early-exit tolerances w_gg_tomo and w_gammat_tomo use: the settings
// Ntable.NL_tol_gg/gs of init_nonlimber_tolerance, divided by
// 1 + 2 (AB - 1) when the global accuracy boost AB > 1
double nonlimber_tolerance_gg(void);
double nonlimber_tolerance_gs(void);
void C_gg_cross_tomo_ells(
    const double* ells,  // band centers (length nell)
    const int nell,      // number of band centers
    double** out         // out: cross-pair C_l^gg [gg_cross_npairs][nell]
  );

#ifndef __cplusplus
#include <complex.h>
#include <fftw3.h>

// ---------------------------------------------------------------------------
// Configuration for one radial component in the FFTLog non-Limber calculation.
//
// Each radial component (galaxy density, RSD velocity, magnification) has
// its own config controlling the FFTLog bias parameter, windowing, and
// whether the transform computes C_l or its derivatives.
//
// Typical values used in C_cl_tomo and C_gs_tomo:
//   Galaxy density: nu=1.0,  c_window_width=0.25, derivative=0, N_pad=200
//   RSD velocity:   nu=1.01, c_window_width=0.25, derivative=2, N_pad=500
//   Magnification:  nu=1.0,  c_window_width=0.25, derivative=0, N_pad=500
// ---------------------------------------------------------------------------
typedef struct cfftlog_config
{
  double nu;              // bias parameter: input f(x) is divided by x^nu before FFT
                          // (must be > 0; nu=1 is the standard Hankel transform;
                          // slight offsets like 1.01 improve convergence for RSD)
  double c_window_width;  // fractional width of the Fourier-space tapering window
                          // (0 < c_window_width < 1; typically 0.25; controls how
                          // aggressively high-frequency ringing is suppressed)
  int derivative;         // order of the spherical Bessel derivative in the kernel:
                          //   0: j_l(kr)   - standard projection (density, magnification)
                          //   1: j_l'(kr)  - first derivative
                          //   2: j_l''(kr) - second derivative (RSD, which involves
                          //                  the second derivative of the velocity field)
  long N_pad;             // number of zero-padding elements added on each side of the
                          // input array before FFT (larger N_pad reduces edge effects
                          // but increases FFT cost; 200 for density, 500 for RSD/mag)
  long N_extrap_low;      // number of points for low-x power-law extrapolation (unused)
  long N_extrap_high;     // number of points for high-x power-law extrapolation (unused)
} cfftlog_config;

// Phase 1: ell-independent forward FFT of the radial functions
void cfftlog_ells_p1(
    double* const x,                        // chi grid, length Nx (log-spaced)
    double* const* const* const fx,         // input fx[SIZE1][SIZE2][Nx]
    int const Nx,                           // number of chi grid points
    cfftlog_config* const cfg,              // per component [SIZE2]
    fftw_complex* const* const toutfwd,     // out: forward FFT coefficients
                                            // [SIZE1*SIZE2][Nmax/2+1]
    double* const* const eta_m,             // out: FFTLog frequencies
                                            // [SIZE2][Nmax/2+1]
    int N[][3],                             // N_pad, Nx, FFT size per component
    int const Nmax,                         // max FFT size
    const int* const* const active,         // [SIZE1][SIZE2] or NULL (all)
    int const SIZE1,                        // radial rows
    int const SIZE2                         // radial components per row
  );

// Phase 2: ell-dependent inverse transforms of the multipoles [ks, ke)
void cfftlog_ells_p2(
    double* const x,                        // chi grid from phase 1
    int const Nx,                           // number of chi grid points
    cfftlog_config* const cfg,              // per component [SIZE2]
    int const LMAX,                         // multipole bound of y and Fy
    double* const* const* const y,          // out: wavenumber grid
                                            // [SIZE1][LMAX][Nx]
    double* const* const* const* const Fy,  // out: projected functions
                                            // [SIZE1][SIZE2][LMAX][Nx]
    fftw_complex* const* const toutfwd,     // phase-1 coefficients
    double* const* const eta_m,             // phase-1 frequencies
    int N[][3],                             // as in phase 1
    int const Nmax,                         // as in phase 1
    int const ks,                           // first multipole (inclusive)
    int const ke,                           // last multipole (exclusive)
    const int* const converged,             // [SIZE1]; 1 = skip the row
    const int* const* const active,         // [SIZE1][SIZE2] or NULL (all)
    int const SIZE1,                        // radial rows
    int const SIZE2                         // radial components per row
  );

// ---------------------------------------------------------------------------
// The nonlinear Kaiser rows (use_nonlinear_kaiser_GG): the loop part of
// the RSD terms of one bin pair (a, b) at one FFTLog wavenumber.
//
// Orders and symbols, so the row map below stands on its own. The
// density and velocity fields expand in powers of the initial
// fluctuation, delta = sum_n D^n delta_n, with D the linear growth
// factor and delta_n built from n powers of the linear field.
// Theta = -div v/(a H) is the velocity divergence, f = dln D/dln a the
// growth rate, and theta = Theta/f. A 22 spectrum correlates two
// second-order fields; a 13 spectrum correlates a first-order with a
// third-order field, and its two orderings (which leg carries the
// third-order piece) are the separate templates A_d and A_t of
// get_FPT_kaiser (pt_cfastpt.c), kept apart because their unequal-time
// growth factors differ.
//
// va and vb hold a bin's transformed kernels {g1, R1, g2, R2, g3, R3}:
// g_m the density kernel and R_m the RSD kernel carrying D^m (m = 1, the
// linear rows; m = 2, 3, the loop rows of nl_kaiser_rows). t holds the
// four a = 1 templates of FPTkaiser.tab, {P22_dt, P22_tt, A_d, A_t},
// which are theta = Theta/f spectra: each R row already carries one
// factor of -f in its kernel, so f enters exactly once per velocity leg
// and the loop terms add with the signs of the linear Kaiser product.
// Every term of get_FPT_kaiser's unequal-time spectra appears once with
// each bin in each role:
//
//   density x velocity: P22_dt g2 R2' + A_t g1 R3' + A_d g3 R1'
//   velocity x velocity: P22_tt R2 R2' + A_t (R1 R3' + R3 R1')
//
// (primes on bin b), plus the velocity x density mirror, so both growth
// orderings of the propagator (P13) terms, D1 D2^3 and D1^3 D2, are
// present. For an auto spectrum va = vb. The caller multiplies by k^3.
// ---------------------------------------------------------------------------
static inline double nl_kaiser_loop(
    const double* const va,  // bin a: {g1, R1, g2, R2, g3, R3}
    const double* const vb,  // bin b: {g1, R1, g2, R2, g3, R3}
    const double* const t    // {P22_dt, P22_tt, A_d, A_t} at k
  )
{
  const double dt = t[0]*(va[2]*vb[3] + va[3]*vb[2]) +
                    t[3]*(va[0]*vb[5] + va[5]*vb[0]) +
                    t[2]*(va[4]*vb[1] + va[1]*vb[4]);
  const double tt = t[1]*va[3]*vb[3] +
                    t[3]*(va[1]*vb[5] + va[5]*vb[1]);
  return dt + tt;
}

// The loop rows' kernels at one chi node j: rows r2 and r3 take bin i's
// density and RSD kernels times D and D^2 (so D^2 and D^3 in all), the
// magnification slot zero. The slots are the three FFTLog configs:
// 0 = density (plain j_l transform), 1 = RSD (transformed with the
// second Bessel derivative j_l''(k chi), differentiated with respect
// to the whole argument; the RSD minus sign rides the kernel),
// 2 = magnification. D is the linear growth factor at the node.
// Shared by the three gg engines.
static inline void nl_kaiser_rows(
    double*** const fx,              // kernels [rows][3][nchi]
    const int i,                     // the bin (its linear row)
    const int r2,                    // its D^2 row
    const int r3,                    // its D^3 row
    const int j,                     // the chi node
    const double D                   // the growth factor there
  )
{
  fx[r2][0][j] = D*fx[i][0][j];
  fx[r2][1][j] = D*fx[i][1][j];
  fx[r2][2][j] = 0.0;
  fx[r3][0][j] = D*D*fx[i][0][j];
  fx[r3][1][j] = D*D*fx[i][1][j];
  fx[r3][2][j] = 0.0;
}
void nl_kaiser_templates_block(
    double* const* const yk,    // wavenumbers [k][q] in 1/Mpc
    const int ks,               // first multipole of the block
    const int ke,               // one past the last
    const int nchi,             // chi (and wavenumber) nodes
    const double real_coverH0,  // c/H0 in Mpc
    double*** const tmpl        // out: the four FPTkaiser templates
                                // [4][>= ke - ks][nchi]
  );
void ggx_stash_store(
    const double* ells,           // band centers (length nell)
    const int nell,               // number of band centers
    const int LNL,                // the engine's multipole cap
    const int npairs,             // number of installed pairs
    double* const* const Clx      // pair corrections [npairs][LNL] (or NULL)
  );
void cfftlog_ells_p2_lowrank(
    double* const x,                        // chi grid, length Nx, from p1
    int const Nx,                           // number of chi grid points
    cfftlog_config* const cfg,                      // FFTLog config per component
    int const LMAX,                         // max multipole; clips ke
    double* const* const* const y,          // out: wavenumber grid
                                            // [SIZE1][LMAX][Nx]
    double* const* const* const* const Fy,  // out: projected functions
                                            // [SIZE1][SIZE2][LMAX][Nx]
    fftw_complex* const* const toutfwd,     // from p1 [SIZE1*SIZE2][Nmax/2+1]
    double* const* const eta_m,             // from p1 [SIZE2][Nmax/2+1]
    int  N[][3],                            // N[j] = {N_pad, Nx, FFT size}
    int const Nmax,                         // max N[j][2] over components
    int const ks,                           // first multipole (inclusive)
    int const ke,                           // last multipole (exclusive)
    const int* const converged,             // [SIZE1]; 1 = skip row i
    const int* const* const active,         // [SIZE1][SIZE2]; NULL = all on
    int const SIZE1,                        // number of radial rows (bins)
    int const SIZE2                         // radial components (2 or 3)
  );

#endif
#ifdef __cplusplus
}
#endif
#endif
