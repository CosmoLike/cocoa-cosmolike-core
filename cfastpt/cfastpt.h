#ifndef __CFASTPT_CFASTPT_H
#define __CFASTPT_CFASTPT_H
#ifdef __cplusplus
extern "C" {
#endif

// fastpt_config: padding, extrapolation and window settings of one
// FAST-PT call. N_pad, N_extrap_low and N_extrap_high count points of
// the log-spaced input k grid (one point spans dlnx = ln(x[1]/x[0]));
// check_grid rejects negative counts, unsupported FFT sizes, nonfinite
// power samples, and nonpositive or nonfinite k samples.
typedef struct fastpt_config 
{
  // Power-law bias exponent of J_abl: J_abl divides the padded input by
  // x^nu before the forward FFT, and nu enters its g_m kernels as
  // 1.5 + nu + alpha (or beta) and its output normalization. J_abJ1J2Jk
  // ignores nu and biases each term by -2 - alpha and -2 - beta instead.
  double nu;
  // Fraction of the non-negative FFT frequencies, counted down from
  // Nyquist, that the c_window taper damps: the taper spans
  // Ncut = (long)(halfN * c_window_width) modes, halfN being half the
  // padded length. check_grid accepts [0, 1]. Zero disables the taper;
  // no window weights are allocated or evaluated.
  double c_window_width;
  // Zeros added at each end of the input (2*N_pad in all), so that the
  // circular FFT convolution does not wrap one end onto the other.
  long N_pad;
  // Points added below the first input k, filled by a power law with the
  // log-slope of the first two input values (nonzero, of one sign).
  long N_extrap_low;
  // Points added above the last input k, filled by a power law with the
  // log-slope of the last two input values (nonzero, of one sign).
  long N_extrap_high;
} fastpt_config;

// J_abl and J_abJ1J2Jk: the FAST-PT convolution integrals. Both read
// P(k) fx on the log-spaced grid x (dlnx = ln(x[1]/x[0]) sets every
// frequency) and write term i to Fy[i][0..N-1] on the same grid; Fy
// holds Nterms disjoint rows of N doubles supplied by the caller.
// The parallel loop can write separate rows at the same time.
//
// Static cache: FFTW plans, frequency grids and window weights live in
// static variables that persist across calls. They are rebuilt when
// the padded length, k grid (x[0], dlnx), or window width changes.
// J_abJ1J2Jk also rebuilds when the padding/extrapolation split or
// Nterms changes. J_abl reuses allocated g_m slots at a fixed grid,
// including after a shorter term list. J_abJ1J2Jk caches its g_m
// kernels, padded k grid and per-term work buffers.
//
// Threads: neither function is thread-safe (the static state has no
// lock), so call them from one thread at a time. Each one runs its
// loop over terms as an OpenMP parallel for.

// J_abl: the scalar integrals of the higher-order galaxy bias
// (get_FPT_bias in cosmolike/pt_cfastpt.c). Term i is set by
// (alpha[i], beta[i], ell[i]). J_abl rounds the padded length
// N + 2*N_pad + N_extrap_low + N_extrap_high up to an even length whose
// prime factors are only 2, 3, 5 and 7.
void J_abl(
    const double *restrict x,      // input k grid, length N (log-spaced wavenumbers)
    const double *restrict fx,     // input power spectrum P(k), length N
    long N,                        // number of input k points (before padding)
    const int *restrict alpha,     // biasing exponent per term: nu1 = 1.5 + nu + alpha[i]
    const int *restrict beta,      // biasing exponent per term: nu2 = 1.5 + nu + beta[i]
    const int *restrict ell,       // angular momentum per term (half-integer ell+0.5 in g_m)
    const int *restrict isP13type, // unused, kept for API compatibility
    int Nterms,                    // number of terms to compute
    const fastpt_config *restrict config, // padding/windowing config
    double **restrict Fy           // output: Fy[i][j] = result for term i at k-point j
  );

// J_abJ1J2Jk: the tensor integrals of the TATT intrinsic alignments
// (get_FPT_IA in cosmolike/pt_cfastpt.c). Term i is set by
// (alpha[i], beta[i], J1[i], J2[i], Jk[i]). The padded length
// N + 2*N_pad + N_extrap_low + N_extrap_high must be even: an odd one
// is fatal. J1, J2 and Jk index a 16-entry g_m table (GM_J_MAX in
// cfastpt/cfastpt.c), so they must lie in 0..15.
void J_abJ1J2Jk(
    const double *restrict x,      // input k grid, length N (log-spaced wavenumbers)
    const double *restrict fx,     // input power spectrum P(k), length N (changes each call)
    long N,                        // number of input k points (before padding)
    const int *restrict alpha,     // biasing exponent 1 per term: nu1 = -2 - alpha[i]
    const int *restrict beta,      // biasing exponent 2 per term: nu2 = -2 - beta[i]
    const int *restrict J1,        // angular momentum coupling 1 per term (indexes g_m cache)
    const int *restrict J2,        // angular momentum coupling 2 per term (indexes g_m cache)
    const int *restrict Jk,        // angular momentum coupling 3 per term (indexes g_m cache)
    int Nterms,                    // number of terms to compute
    const fastpt_config *restrict config, // padding/windowing config (N_pad, c_window_width, etc.)
    double **restrict Fy           // output: Fy[i][j] = result for term i at k-point j
  );

#ifdef __cplusplus
}
#endif
#endif // HEADER GUARD
