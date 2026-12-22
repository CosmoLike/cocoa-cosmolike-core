#include <assert.h>
#include <math.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

#include "cfastpt/utils_cfastpt.h"
#include "cfastpt/utils_complex_cfastpt.h"
#include "cfastpt/cfastpt.h"
#include "basics.h"
#include "cosmo3D.h"
#include "pt_cfastpt.h"
#include "structs.h"

#include "log.c/src/log.h"

// ---------------------------------------------------------------------------
// ta_de2_kernel: the closed-form radial kernel of C_{0|0E}, the
// density-weighted tidal-alignment part of the GI spectrum (the C_{1 delta}
// term of Blazek et al. 2019, arXiv:1708.09247, section "IA Correlations").
// FAST-PT returns this spectrum as P_deltaE2 of IA_ta; get_FPT_IA writes
// it to FPTIA_TA_DE2. It is not one of the paper's tidal-torquing "E2"
// terms.
//
// C_{0|0E} is P_13-like: P_lin(k) times an integral of P_lin(q) over the
// ratio r = q/k. Appendix A ("Angular kernels") of the paper integrates
// mu = k_hat . q_hat analytically and, with mu_k = 0 as FAST-PT uses,
//
//   C_{0|0E}(k) = 2 k^3 P_lin(k) integral dr r^2 / (2 pi)^2
//                 P_lin(k r) [Z_2(r) - 10/21].
//
// This function returns 224 r^3 [Z_2(r) - 10/21]:
//   - one factor r is the Jacobian of the ln q convolution in get_FPT_IA;
//   - the 224 cancels against the caller's 1/(896 pi^2) = 1/(224 (2 pi)^2);
//   - the -10/21 removes the k -> 0 limit, proportional to
//     sigma^2 P_lin(k), which the paper absorbs into the renormalized
//     tidal-alignment amplitude C_1.
//
// Why get_FPT_IA uses this form only near r = 1. The logarithm carries the
// factor 15 (r^2 - 1)^4 / r:
//   - as r -> 1, (r - 1)^4 log|r - 1| -> 0, so the kernel tends to its
//     polynomial part, 96. At r = 1 exactly the code would form
//     0 * (-inf) = NaN, so fpt_ia_kernels stores 96 at the midpoint instead.
//   - far from r = 1 the logarithm and the polynomial cancel to many
//     digits. fpt_ia_kernels calls this form in Regions 2 and 3 only (within
//     Ncut = floor(3/dlnk) grid steps of the midpoint, |ln r| <= 3) and
//     uses truncated series in 1/r^2 (Region 1, r >> 1) and in r^2
//     (Region 4, r << 1) outside, as FAST-PT does.
//
// Parameters:
//   r - wavenumber ratio q/k, with q the loop wavenumber (dimensionless);
//       r > 0 and r != 1, used for |ln r| up to about 3
//
// Returns:
//   224 r^3 [Z_2(r) - 10/21] (dimensionless)
// ---------------------------------------------------------------------------
static inline double ta_de2_kernel(const double r)
{
  const double r2 = r*r;
  const double r3 = r2*r;
  const double r4 = r2*r2;
  const double r5 = r4*r;
  const double r6 = r4*r2;
  const double r7 = r6*r;
  return r * (30. + 146*r2 - 110*r4 + 30*r6
          + log(fabs(r-1.)/(r+1.)) * (15./r - 60.*r + 90*r3 - 60*r5 + 15*r7));
}

// ---------------------------------------------------------------------------
// mix_b_kernel: the closed-form radial kernel of B_{0|E2}, the
// tidal-torquing part of the GI spectrum with one second-order density
// field inside the quadratic tidal term (the C_2 term of Blazek et al.
// 2019, arXiv:1708.09247, section "IA Correlations"). "B" labels the
// correlator, not a B mode: the spectrum is E-mode. FAST-PT returns it as
// P_Btype2 of IA_mix; get_FPT_IA writes it to FPTIA_MIX_B.
//
// Like C_{0|0E} (ta_de2_kernel) it is P_13-like. Appendix A of the paper
// gives, with mu_k = 0,
//
//   B_{0|E2}(k) = 4 k^3 P_lin(k) integral dr r^2 / (2 pi)^2
//                 P_lin(k r) [Z_1(r) - 29/315].
//
// This function returns r^3 [Z_1(r) - 29/315] / 2:
//   - one factor r is the Jacobian of the ln q convolution in get_FPT_IA;
//   - the / 2 turns the caller's 1/(2 pi^2) into 1/(2 pi)^2;
//   - the -29/315 removes the k -> 0 limit, proportional to
//     sigma^2 P_lin(k), which the paper absorbs into C_1.
//
// In Z_1 the logarithm is multiplied by (r^2 - 1)^4 (r^2 + 1); rm1_4 =
// (r^2 - 1)^4 is built by multiplication, not pow(). So r = 1 and the
// region split behave as in ta_de2_kernel: the limit at r = 1 is -1/42,
// which fpt_ia_kernels stores at the midpoint. That helper uses this
// form in Regions 2 and 3 and series in Regions 1 and 4.
//
// Parameters:
//   r - wavenumber ratio q/k, with q the loop wavenumber (dimensionless);
//       r > 0 and r != 1, used for |ln r| up to about 3
//
// Returns:
//   r^3 [Z_1(r) - 29/315] / 2 (dimensionless)
// ---------------------------------------------------------------------------
static inline double mix_b_kernel(const double r)
{
  const double r2 = r*r;
  const double r3 = r2*r;
  const double r4 = r2*r2;
  const double r6 = r4*r2;
  const double r8 = r4*r4;
  double rm1 = r2 - 1.;
  const double rm1_2 = rm1*rm1;
  const double rm1_4 = rm1_2*rm1_2;
  return r * ((2. * r * (225. - 600.*r2 + 1198.*r4 - 600.*r6 + 225.*r8)
          + 225. * rm1_4 * (r2 + 1.) * log(fabs(r-1.)/(r+1.))) / (20160.*r3)
          - 29./315.*r2) / 2.;
}

int fpt_output_nodes(void)
{
  return (1100 + 200*Ntable.FPTboost)*Ntable.FPT_refinement;
}

// Pd1p3(k), the one-loop correlator of the density with the third-order
// bias operator (FPTBIAS_D1P3 in FPTbias.tab, filled by get_FPT_bias).
// A fixed table: it does not change with cosmology.
//
// Normalization: 2 (32/315) sigma_3^2(k) P_lin(k), with sigma_3^2 the
// integral of Saito et al. 2014 (arXiv:1405.1447). FAST-PT calls the same
// quantity sig3nl. It multiplies b3 = (315/32) b3nl (gb3 in bias.c).
//
// The consumers use it as the a = 1 spectrum, in the units of the other
// rows ((c/H0)^3), and scale it by D(a)^4.
//
// get_FPT_bias reads it as 800 samples uniform in ln k (H0/c units),
// sample i at tab_d1d3_lnkmin + i*tab_d1d3_dlnk, with
// tab_d1d3_dlnk = (tab_d1d3_lnkmax - tab_d1d3_lnkmin)/800 (0.0099875 dex).
//
// So tab_d1d3_lnkmax lies one step past the last sample read, and
// interpol1d holds the last sample up to it. Outside
// [tab_d1d3_lnkmin, tab_d1d3_lnkmax] the row is set to zero.
//
// Toward the high-k end the entries turn noisy and change sign, at
// amplitudes far below the peak near 2e-8.
static const double tab_d1d3[800] = {
 3.910971e-18,  4.182876e-18,  4.466778e-18,  4.789119e-18,
 5.133766e-18,  5.508468e-18,  5.890354e-18,  6.301033e-18,  6.736776e-18,  7.223413e-18,
 7.741152e-18,  8.297983e-18,  8.873722e-18,  9.495336e-18,  1.016005e-17,  1.089240e-17,
 1.166949e-17,  1.250109e-17,  1.337112e-17,  1.431206e-17,  1.532126e-17,  1.642177e-17,
 1.758856e-17,  1.883528e-17,  2.015129e-17,  2.157442e-17,  2.310156e-17,  2.475463e-17,
 2.650821e-17,  2.838234e-17,  3.037282e-17,  3.252296e-17,  3.482887e-17,  3.731253e-17,
 3.995090e-17,  4.277283e-17,  4.578202e-17,  4.902737e-17,  5.250472e-17,  5.623852e-17,
 6.021148e-17,  6.446465e-17,  6.901086e-17,  7.390553e-17,  7.914593e-17,  8.476280e-17,
 9.074936e-17,  9.716243e-17,  1.040262e-16,  1.114045e-16,  1.192997e-16,  1.277547e-16,
 1.367788e-16,  1.464498e-16,  1.568067e-16,  1.679257e-16,  1.798203e-16,  1.925535e-16,
 2.061593e-16,  2.207428e-16,  2.363632e-16,  2.531167e-16,  2.710377e-16,  2.902211e-16,
 3.107366e-16,  3.327257e-16,  3.562774e-16,  3.815202e-16,  4.085236e-16,  4.374315e-16,
 4.683643e-16,  5.015149e-16,  5.370178e-16,  5.750523e-16,  6.157460e-16,  6.593147e-16,
 7.059517e-16,  7.559237e-16,  8.094360e-16,  8.667483e-16,  9.280793e-16,  9.937481e-16,
 1.064056e-15,  1.139381e-15,  1.220034e-15,  1.306400e-15,  1.398836e-15,  1.497819e-15,
 1.603806e-15,  1.717337e-15,  1.838892e-15,  1.969048e-15,  2.108370e-15,  2.257566e-15,
 2.417324e-15,  2.588429e-15,  2.771623e-15,  2.967772e-15,  3.177757e-15,  3.402623e-15,
 3.643414e-15,  3.901278e-15,  4.177355e-15,  4.472956e-15,  4.789437e-15,  5.128343e-15,
 5.491237e-15,  5.879840e-15,  6.295897e-15,  6.741376e-15,  7.218341e-15,  7.729100e-15,
 8.276001e-15,  8.861614e-15,  9.488599e-15,  1.015993e-14,  1.087872e-14,  1.164841e-14,
 1.247254e-14,  1.335498e-14,  1.429977e-14,  1.531137e-14,  1.639451e-14,  1.755432e-14,
 1.879613e-14,  2.012575e-14,  2.154932e-14,  2.307357e-14,  2.470557e-14,  2.645301e-14,
 2.832397e-14,  3.032717e-14,  3.247190e-14,  3.476827e-14,  3.722695e-14,  3.985946e-14,
 4.267797e-14,  4.569567e-14,  4.892653e-14,  5.238568e-14,  5.608923e-14,  6.005448e-14,
 6.429970e-14,  6.884470e-14,  7.371067e-14,  7.892032e-14,  8.449782e-14,  9.046915e-14,
 9.686203e-14,  1.037061e-13,  1.110331e-13,  1.188773e-13,  1.272749e-13,  1.362649e-13,
 1.458890e-13,  1.561921e-13,  1.672216e-13,  1.790287e-13,  1.916679e-13,  2.051984e-13,
 2.196820e-13,  2.351860e-13,  2.517825e-13,  2.695480e-13,  2.885645e-13,  3.089191e-13,
 3.307068e-13,  3.540279e-13,  3.789886e-13,  4.057053e-13,  4.343016e-13,  4.649073e-13,
 4.976628e-13,  5.327211e-13,  5.702419e-13,  6.103966e-13,  6.533695e-13,  6.993587e-13,
 7.485736e-13,  8.012380e-13,  8.575955e-13,  9.179030e-13,  9.824331e-13,  1.051480e-12,
 1.125362e-12,  1.204414e-12,  1.288989e-12,  1.379476e-12,  1.476289e-12,  1.579862e-12,
 1.690659e-12,  1.809186e-12,  1.935983e-12,  2.071613e-12,  2.216680e-12,  2.371855e-12,
 2.537830e-12,  2.715330e-12,  2.905159e-12,  3.108183e-12,  3.325293e-12,  3.557438e-12,
 3.805677e-12,  4.071119e-12,  4.354910e-12,  4.658304e-12,  4.982675e-12,  5.329436e-12,
 5.700068e-12,  6.096228e-12,  6.519693e-12,  6.972257e-12,  7.455855e-12,  7.972665e-12,
 8.524937e-12,  9.114957e-12,  9.745293e-12,  1.041877e-11,  1.113821e-11,  1.190655e-11,
 1.272719e-11,  1.360374e-11,  1.453974e-11,  1.553907e-11,  1.660614e-11,  1.774543e-11,
 1.896143e-11,  2.025929e-11,  2.164471e-11,  2.312318e-11,  2.470046e-11,  2.638335e-11,
 2.817901e-11,  3.009426e-11,  3.213666e-11,  3.431506e-11,  3.663812e-11,  3.911438e-11,
 4.175395e-11,  4.456807e-11,  4.756713e-11,  5.076206e-11,  5.416619e-11,  5.779340e-11,
 6.165619e-11,  6.576908e-11,  7.014935e-11,  7.481305e-11,  7.977574e-11,  8.505704e-11,
 9.067847e-11,  9.665871e-11,  1.030175e-10,  1.097809e-10,  1.169744e-10,  1.246197e-10,
 1.327440e-10,  1.413797e-10,  1.505555e-10,  1.602981e-10,  1.706442e-10,  1.816334e-10,
 1.932977e-10,  2.056710e-10,  2.188017e-10,  2.327340e-10,  2.475040e-10,  2.631596e-10,
 2.797599e-10,  2.973530e-10,  3.159795e-10,  3.357058e-10,  3.566016e-10,  3.787166e-10,
 4.021044e-10,  4.268516e-10,  4.530301e-10,  4.806911e-10,  5.099134e-10,  5.408041e-10,
 5.734293e-10,  6.078450e-10,  6.441635e-10,  6.825040e-10,  7.229214e-10,  7.654973e-10,
 8.103779e-10,  8.576636e-10,  9.074091e-10,  9.597406e-10,  1.014830e-09,  1.072749e-09,
 1.133551e-09,  1.197424e-09,  1.264528e-09,  1.334908e-09,  1.408653e-09,  1.485997e-09,
 1.567055e-09,  1.651829e-09,  1.740492e-09,  1.833311e-09,  1.930300e-09,  2.031443e-09,
 2.137024e-09,  2.247260e-09,  2.362022e-09,  2.481426e-09,  2.605786e-09,  2.735158e-09,
 2.869325e-09,  3.008539e-09,  3.153150e-09,  3.302949e-09,  3.457718e-09,  3.617862e-09,
 3.783529e-09,  3.954278e-09,  4.130068e-09,  4.311383e-09,  4.497999e-09,  4.689217e-09,
 4.885375e-09,  5.086866e-09,  5.292994e-09,  5.502998e-09,  5.717604e-09,  5.936659e-09,
 6.159071e-09,  6.384533e-09,  6.613920e-09,  6.846239e-09,  7.080067e-09,  7.315722e-09,
 7.554118e-09,  7.793413e-09,  8.032312e-09,  8.272199e-09,  8.512558e-09,  8.751289e-09,
 8.987998e-09,  9.224358e-09,  9.458389e-09,  9.688348e-09,  9.915256e-09,  1.014032e-08,
 1.036112e-08,  1.057713e-08,  1.079017e-08,  1.099941e-08,  1.120347e-08,  1.140262e-08,
 1.159826e-08,  1.178967e-08,  1.197683e-08,  1.216077e-08,  1.234352e-08,  1.252460e-08,
 1.270536e-08,  1.288644e-08,  1.306892e-08,  1.325413e-08,  1.344348e-08,  1.363640e-08,
 1.383587e-08,  1.404387e-08,  1.426042e-08,  1.448590e-08,  1.472414e-08,  1.497596e-08,
 1.523894e-08,  1.551527e-08,  1.580494e-08,  1.610922e-08,  1.642317e-08,  1.674735e-08,
 1.708034e-08,  1.741793e-08,  1.775793e-08,  1.809333e-08,  1.842083e-08,  1.873667e-08,
 1.903524e-08,  1.930225e-08,  1.953807e-08,  1.974093e-08,  1.990135e-08,  2.000492e-08,
 2.006105e-08,  2.007143e-08,  2.002413e-08,  1.992219e-08,  1.978235e-08,  1.960302e-08,
 1.939254e-08,  1.916213e-08,  1.892781e-08,  1.869676e-08,  1.849077e-08,  1.831458e-08,
 1.817593e-08,  1.809311e-08,  1.807251e-08,  1.809947e-08,  1.818275e-08,  1.832320e-08,
 1.849831e-08,  1.869062e-08,  1.888601e-08,  1.905009e-08,  1.917073e-08,  1.922758e-08,
 1.918755e-08,  1.904472e-08,  1.882046e-08,  1.850958e-08,  1.811549e-08,  1.768764e-08,
 1.725675e-08,  1.685279e-08,  1.651102e-08,  1.624339e-08,  1.606020e-08,  1.597476e-08,
 1.596559e-08,  1.600036e-08,  1.604524e-08,  1.605254e-08,  1.599359e-08,  1.584568e-08,
 1.559096e-08,  1.524024e-08,  1.484203e-08,  1.443508e-08,  1.405558e-08,  1.374559e-08,
 1.350801e-08,  1.335093e-08,  1.325448e-08,  1.317625e-08,  1.307030e-08,  1.290136e-08,
 1.265488e-08,  1.235120e-08,  1.202121e-08,  1.169558e-08,  1.141953e-08,  1.119538e-08,
 1.102557e-08,  1.087283e-08,  1.070563e-08,  1.050542e-08,  1.025642e-08,  9.995836e-09,
 9.731042e-09,  9.494515e-09,  9.290400e-09,  9.113016e-09,  8.922902e-09,  8.726490e-09,
 8.510911e-09,  8.290442e-09,  8.075002e-09,  7.877449e-09,  7.693646e-09,  7.512469e-09,
 7.325777e-09,  7.130147e-09,  6.934499e-09,  6.755936e-09,  6.578155e-09,  6.409595e-09,
 6.236333e-09,  6.064748e-09,  5.894874e-09,  5.731432e-09,  5.572715e-09,  5.416408e-09,
 5.260924e-09,  5.109414e-09,  4.964454e-09,  4.822387e-09,  4.676328e-09,  4.537761e-09,
 4.397341e-09,  4.275379e-09,  4.143258e-09,  4.020034e-09,  3.890930e-09,  3.777839e-09,
 3.654600e-09,  3.534674e-09,  3.427619e-09,  3.316918e-09,  3.212418e-09,  3.108418e-09,
 3.004245e-09,  2.915067e-09,  2.808451e-09,  2.720520e-09,  2.629657e-09,  2.548750e-09,
 2.455967e-09,  2.374318e-09,  2.294497e-09,  2.211696e-09,  2.131324e-09,  2.055306e-09,
 1.983690e-09,  1.912214e-09,  1.842391e-09,  1.785656e-09,  1.725352e-09,  1.666089e-09,
 1.604502e-09,  1.558114e-09,  1.472218e-09,  1.449952e-09,  1.385192e-09,  1.338616e-09,
 1.278733e-09,  1.244693e-09,  1.186379e-09,  1.146996e-09,  1.095423e-09,  1.060161e-09,
 1.021840e-09,  9.849930e-10,  9.507326e-10,  9.127424e-10,  8.747899e-10,  8.477043e-10,
 8.056461e-10,  7.744497e-10,  7.290331e-10,  7.121668e-10,  6.903934e-10,  6.674064e-10,
 6.281759e-10,  6.010071e-10,  5.749332e-10,  5.554663e-10,  5.298597e-10,  5.189734e-10,
 4.964601e-10,  4.809650e-10,  4.507484e-10,  4.472166e-10,  3.958664e-10,  4.131065e-10,
 3.739812e-10,  3.731632e-10,  3.615851e-10,  3.489243e-10,  3.149575e-10,  3.094438e-10,
 2.887533e-10,  2.757441e-10,  2.716195e-10,  2.644490e-10,  2.485680e-10,  2.458788e-10,
 2.097910e-10,  2.333494e-10,  2.033126e-10,  1.858978e-10,  1.741653e-10,  1.855059e-10,
 1.690043e-10,  1.727941e-10,  1.485467e-10,  1.370789e-10,  1.481281e-10,  1.398454e-10,
 1.037015e-10,  1.195089e-10,  1.328648e-10,  1.346805e-10,  9.696735e-11,  1.133417e-10,
 7.546955e-11,  1.126585e-10,  7.378848e-11,  9.953503e-11,  6.532070e-11,  9.209956e-11,
 6.487498e-11,  6.532770e-11,  4.733612e-11,  8.576345e-11,  5.489123e-11,  9.260568e-11,
 7.600372e-11,  4.889013e-11,  5.337598e-11,  5.098376e-11,  2.873587e-11,  3.305308e-11,
 3.763090e-11,  4.290017e-11,  2.498463e-11,  4.902413e-11,  1.021268e-11,  2.354661e-11,
 2.696824e-11,  3.225043e-11, -1.558926e-12,  3.863233e-11,  4.937074e-11,  4.689884e-11,
 1.216311e-11,  3.139190e-11,  1.029372e-11,  7.390549e-12, -2.375731e-11,  4.697778e-11,
 2.998759e-12,  8.898919e-12,  3.034634e-12, -7.404769e-13,  2.543173e-11, -1.259460e-12,
-1.860863e-11,  2.071894e-11,  2.333235e-11,  6.307092e-13, -1.339409e-11, -1.071323e-11,
 2.772548e-11, -1.337781e-11,  1.499155e-12,  8.061537e-13, -6.163683e-12, -1.508189e-11,
-3.111544e-11, -1.480802e-11, -1.843287e-11,  5.841283e-12, -2.366329e-11, -4.346045e-12,
 2.233708e-11, -3.300497e-11, -1.337509e-11,  3.595905e-11,  1.032686e-11, -3.353857e-11,
-2.810819e-11, -3.542621e-11, -4.214006e-11,  2.188873e-11,  4.306275e-12,  2.296783e-11,
 8.032307e-12, -3.207177e-11,  3.874715e-11,  3.834196e-11,  4.142161e-11, -1.285456e-11,
 6.229334e-12,  2.723868e-11,  3.837333e-11, -1.746537e-11,  1.543089e-11,  3.763768e-11,
 4.253352e-11,  5.613461e-11,  2.585776e-11,  6.655403e-12,  1.645950e-11,  4.789137e-11,
 5.834712e-11,  1.040917e-11,  4.302331e-12,  5.299197e-11, -2.310800e-12,  5.641187e-11,
 4.248075e-11,  1.065697e-11, -1.199625e-11,  8.731526e-11,  2.885130e-11,  1.500047e-11,
-1.012494e-11, -6.677577e-11, -1.255079e-11, -9.465239e-12,  5.511950e-11,  5.732885e-11,
 7.122139e-11, -4.896827e-11,  3.573271e-11,  2.349440e-11,  3.891886e-11, -2.483904e-11,
 5.467823e-11,  5.348753e-11, -4.485613e-11,  7.102118e-11,  3.034649e-11, -6.745813e-12,
 6.752224e-12,  6.130347e-11, -6.302750e-11,  1.372323e-11, -1.137712e-11, -5.648667e-11,
-3.766979e-11,  6.993598e-11, -3.987549e-11,  3.700542e-12,  3.789813e-11,  9.736969e-11,
 5.728901e-12,  1.074817e-10,  2.648058e-12,  2.012776e-11,  6.875324e-11, -5.272685e-11,
-2.073128e-11,  3.198252e-11,  1.871731e-11,  7.345423e-11,  4.530856e-11, -7.082568e-11,
 1.207592e-11, -3.980394e-11,  5.667161e-13,  5.317470e-11,  7.651207e-11,  1.348856e-10,
-4.019966e-11, -6.497377e-12,  7.451400e-12,  8.908720e-11, -8.415314e-11,  1.818953e-11,
 4.746137e-11, -7.546239e-11, -3.478833e-11,  1.413114e-11, -6.129904e-12, -5.290320e-11,
-7.740161e-11,  3.485255e-11,  1.126023e-10,  2.201863e-11,  1.361764e-10, -7.434679e-11,
 4.632411e-11,  2.665100e-11, -1.277972e-10, -4.906905e-11, -1.204729e-10,  4.313078e-11,
 1.016915e-10,  1.498392e-10, -7.396595e-11, -2.384477e-11, -1.684383e-11,  8.601377e-13,
-1.705284e-11, -7.631001e-12, -2.219474e-11, -6.215454e-11, -8.256433e-12,  6.812224e-11,
 6.907224e-11,  3.283077e-11, -2.583649e-11, -4.747581e-11,  2.512696e-11,  5.003908e-11,
-1.049408e-10,  6.498571e-11, -7.710137e-12,  1.002388e-10, -5.816910e-11,  1.330833e-10,
 7.744255e-11, -7.337186e-11, -5.724791e-12,  7.066245e-11,  8.812115e-11, -2.133001e-11,
 9.036031e-12, -1.468138e-10,  1.120680e-10, -9.316044e-12,  4.694973e-11,  5.859625e-11,
 1.375245e-10,  1.570844e-10,  6.863663e-11, -4.041614e-11,  8.088534e-11,  4.535038e-11,
-7.937927e-11,  3.631226e-11,  2.014300e-10,  2.837585e-11};

// The grid ends in H0/c units, ln k = ln(k[h/Mpc] * c/H0) with
// c/H0 = 2997.92458 Mpc/h: -3.50725 = ln(1e-5 * c/H0) and
// 14.89040 = ln(10^2.99 * c/H0), so k = 1e-5 and 977 h/Mpc.
static const double tab_d1d3_lnkmin = -3.5072499433953035; // kmin = 1e-5 h/Mpc
static const double tab_d1d3_lnkmax = 14.890404949627046; // kmax = 977 h/Mpc
static const int tab_d1d3_Nk = 800;

// One-loop perturbation-theory tables of three models: galaxy bias
// (get_FPT_bias, FPTbias.tab), intrinsic alignments (get_FPT_IA,
// FPTIA.tab) and the nonlinear Kaiser terms (get_FPT_kaiser,
// FPTkaiser.tab).
//
// Every table holds k in H0/c units and the spectra in (c/H0)^3 at a = 1.
//
// The bias and IA spectra use the FFTLog convolutions of C-FAST-PT
// (McEwen et al. 2016, arXiv:1603.04826; Fang et al. 2017,
// arXiv:1609.05978). The bias operators follow Saito et al. 2014
// (arXiv:1405.1447), the alignment terms Blazek et al. 2019
// (arXiv:1708.09247).

// ---------------------------------------------------------------------------
// fpt_regrid: move FFTLog outputs from the internal convolution grid onto
// the output table.
//
// Ntable.FPT_internal_accuracy_boost sets the internal (convolution) grid
// as a fraction of the output grid. The FFTLog convolutions are smooth in
// ln k, so their cost can shrink.
//
// The output table, whose density is what the likelihood's linear
// interpolation actually resolves, keeps the validated point count (same
// split as the python FAST-PT theory block and bfmt: coarse internal grid,
// dense output table).
//
// Both grids are uniform in ln k with the same lower endpoint
// (k[i] = kmin * exp(i * dlnk)), so the source interval of an output point
// is one divide - no binary search: r = j*ddst/dsrc.
//
// Natural cubic coefficients come from spline_coeffs_uniform and are
// evaluated in Horner form, the same scheme as the n(z) fine-grid
// upsampling in redshift_spline.c. The value itself is splined, not its
// log: several FPT spectra cross zero.
//
// The internal grid stops one internal spacing below k_max, so the few
// output points past its last node evaluate clamped at that node.
//
// That is harmless only while no consumer reads physically meaningful
// values that close to k_max - a condition on the callers' read ranges,
// which this helper cannot check itself.
// ---------------------------------------------------------------------------
static void fpt_regrid(
    double** restrict src,   // spectra on the internal grid [.][Nsrc]
    const long Nsrc,         // internal (convolution) grid points
    double** restrict dst,   // output tables [.][Ndst]
    const long Ndst,         // output grid points
    const int* restrict rows,   // which table rows to move
    const int nrows,            // number of entries in rows[] (4, 5 or 10)
    double** restrict coeff,    // caller-owned spline scratch [nrows][Nsrc]
    const double lnk_span       // ln(k_max / k_min), shared by both grids
  )
{
  const double dsrc = lnk_span / Nsrc;
  const double ddst = lnk_span / Ndst;

  // phase 1, serial: the tridiagonal solves (nrows is at most 10, so the
  // work is small, and each row's solve is a sequential recursion)
  for (int m = 0; m < nrows; m++) {
    spline_coeffs_uniform(src[rows[m]], (int) Nsrc, dsrc, coeff[m]);
  }

  // phase 2: Horner evaluation. On source interval i, with delx the
  // distance in ln k from node i, the natural cubic spline is
  //
  //   S(delx) = y_i + b delx + c_i delx^2 + d delx^3
  //           = y_i + delx (b + delx (c_i + delx d)),
  //   b = (y_(i+1) - y_i)/dsrc - dsrc (c_(i+1) + 2 c_i)/3,
  //   d = (c_(i+1) - c_i)/(3 dsrc),
  //
  // with c_i = S''/2 at node i from spline_coeffs_uniform. d makes S''
  // reach 2 c_(i+1) at the next node, and b makes S reach y_(i+1) there.
  //
  // nrows alone (at most 10) underfills the thread team, so collapse(2)
  // spreads nrows * Ndst iterations.
  //
  // Local restrict pointers: without them the compiler cannot prove
  // that the rows reached through the double indirection never overlap,
  // so it re-reads y[] and c[] from memory after every write to out[]
  // instead of keeping them in registers.
  #pragma omp parallel for collapse(2) schedule(static)
  for (int m = 0; m < nrows; m++) {
    for (long j = 0; j < Ndst; j++) {
      const double* restrict y = src[rows[m]];
      const double* restrict c = coeff[m];
      double* restrict out = dst[rows[m]];
      double r = j * ddst / dsrc;
      if (r > Nsrc - 1) {
        r = Nsrc - 1;
      }             // top clamp (see above)
      const long i = (r < Nsrc - 2) ? (long) r : Nsrc - 2;
      const double delx = (r - i) * dsrc;
      const double dy = y[i+1] - y[i];
      const double b = dy/dsrc - dsrc*(c[i+1] + 2.0*c[i])/3.0;
      const double d = (c[i+1] - c[i])/(3.0*dsrc);
      out[j] = y[i] + delx*(b + delx*(c[i] + delx*d));
    }
  }
}

// Producer flags of the shared FPT tables. With nuisance.IA_code = 1 the
// data vectors read FAST-PT tables that set_IA_PS / set_bias_PS
// (pt_cfastpt_interface.cpp) install from Python.
//
// A covariance call rebuilds the same storage with C-FAST-PT, and the
// next data vector would then silently read the C tables as if they
// were the Python ones.
//
// These flags record which origin the storage holds: 1 while an
// installed Python table is in place, cleared when a C-FAST-PT rebuild
// replaces it. FPT_IA_tables / FPT_bias_tables below refuse a cleared
// flag and name the setter to call again.
static int FPTIA_tab_from_python = 0;
static int FPTbias_tab_from_python = 0;
// Ownership survives initial_setup. Clearing the Python read permission
// must not make a Python-sized table look like the native workspace.
static int FPTIA_tab_is_native = 0;
static int FPTbias_tab_is_native = 0;

void set_FPT_IA_from_python(void)
{
  FPTIA_tab_from_python = 1;
  FPTIA_tab_is_native = 0;
}

void set_FPT_bias_from_python(void)
{
  FPTbias_tab_from_python = 1;
  FPTbias_tab_is_native = 0;
}

int is_FPT_IA_from_python(void)
{
  return FPTIA_tab_from_python;
}

int is_FPT_bias_from_python(void)
{
  return FPTbias_tab_from_python;
}

// initial_setup clears read permission for the prior model's Python
// tables, but does not change which producer owns their allocations.
//
// A second model with nuisance.IA_code = 1 that never called set_IA_PS /
// set_bias_PS would otherwise read the first model's tables as its own.
// With the flags cleared, the read paths below stop instead and name the
// setter.
void reset_FPT_from_python(void)
{
  FPTIA_tab_from_python = 0;
  FPTbias_tab_from_python = 0;
}

// The FAST-PT IA (FPT_IA_tables) and bias (FPT_bias_tables) tables a
// data vector reads. With nuisance.IA_code = 0, build or reuse the
// C-FAST-PT tables; with IA_code = 1, check that the installed Python
// table is still in place, else stop and name the setter.
void FPT_IA_tables(void)
{
  if (0 == nuisance.IA_code) {
    get_FPT_IA();
  }
  else if (0 == FPTIA_tab_from_python) {
    log_fatal("the Python FAST-PT IA table is not installed or was replaced "
              "(a covariance call rebuilds C-FAST-PT): call set_IA_PS again");
    exit(1);
  }
}

void FPT_bias_tables(void)
{
  if (0 == nuisance.IA_code) {
    get_FPT_bias();
  }
  else if (0 == FPTbias_tab_from_python) {
    log_fatal("the Python FAST-PT bias table is not installed or was "
              "replaced (a covariance call rebuilds C-FAST-PT): call "
              "set_bias_PS again");
    exit(1);
  }
}

// ---------------------------------------------------------------------------
// get_FPT_bias: compute all 5 nonlinear galaxy bias spectra
// ---------------------------------------------------------------------------
//
// Computes the one-loop bias power spectra needed for nonlinear galaxy
// bias modeling: Pd1d2, Pd2d2, Pd1s2, Pd2s2, Ps2s2. These are the
// correlators between the density field (d), its square (d2), the tidal
// field squared (s2), and the third-order bias operator (p3).
//
// One J_abl call evaluates all 13 FFTLog terms, and the coefficients of
// the table at the top of the function combine them into the spectra:
//   Pd1d2(k) = sum_{terms 0,1,2} coeff[i] * Fy[i](k)
//   Pd2d2(k) = coeff[3] * Fy[3](k)
//   Pd1s2(k) = sum_{terms 4..8} coeff[i] * Fy[i](k)
//   ...etc
//
// FPTbias.tab layout (8 rows x FPTbias.N columns; k in H0/c, spectra in
// (c/H0)^3 at a = 1, which the Limber integrands of cosmo2D.c scale by
// D(a)^4):
//   [0] Pd1d2   - density * density-squared correlator
//   [1] Pd2d2   - density-squared auto-correlator
//   [2] Pd1s2   - density * tidal-squared correlator
//   [3] Pd2s2   - density-squared * tidal-squared correlator
//   [4] Ps2s2   - tidal-squared auto-correlator
//   [5] Pd1p3   - density * third-order (from precomputed table, not FAST-PT)
//   [6] k       - wavenumber grid (log-spaced from k_min to k_max)
//   [7] P_lin   - linear power spectrum at z=0 (a=1)
//
// Caching: rows 0-4 depend only on P_lin(k, a = 1), but they are
// recomputed whenever cosmology.random changes (each cosmology setter of
// cosmo3D_interface.cpp draws a fresh value when its input changes).
//
// They are also recomputed when Ntable.random changes (grid and accuracy
// settings), when Python has installed its table
// (FPTbias_tab_from_python is set), and when FPTbias.tab is not the table
// this function allocated.
//
// Row 5 comes from the fixed table tab_d1d3 in this file. It does not
// change with cosmology.
//
// Two producers share FPTbias.tab. With nuisance.IA_code = 1, set_bias_PS
// (pt_cfastpt_interface.cpp) frees this function's table and installs the
// Python FAST-PT one (its own k grid and size), and cosmo2D.c stops
// calling this function.
//
// When it runs again (IA_code = 0), it finds the foreign table, frees it
// and rebuilds its own grid and spectra.
// ---------------------------------------------------------------------------
void get_FPT_bias(void)
{
  const double tab_d1d3_dlnk =
      (tab_d1d3_lnkmax - tab_d1d3_lnkmin) / tab_d1d3_Nk;
  const int NTAB = FPTBIAS_NROWS; // FPTbias.tab rows: 5 spectra, Pd1p3, k, P_lin
  static double** Fy = NULL;           // per-term FFTLog outputs [NTERMS][N_int]
  static double** regrid_coeff = NULL;  // fpt_regrid spline scratch [5][N_int]
  static fastpt_config config;          // FFTLog padding/window setup
  // 13 terms -> 5 output spectra
  // ---------------------------------------------------------------
  // idx | alpha | beta | ell | output     | coeff
  // ----|-------|------|-----|------------|------------------
  //  0  |   0   |   0  |  0  | Pd1d2 [0]  | 2*(17/21)
  //  1  |   0   |   0  |  2  | Pd1d2 [0]  | 2*(4/21)
  //  2  |   1   |  -1  |  1  | Pd1d2 [0]  | 2
  //  3  |   0   |   0  |  0  | Pd2d2 [1]  | 2
  //  4  |   0   |   0  |  0  | Pd1s2 [2]  | 2*(8/315)
  //  5  |   0   |   0  |  2  | Pd1s2 [2]  | 2*(254/441)
  //  6  |   0   |   0  |  4  | Pd1s2 [2]  | 2*(16/245)
  //  7  |   1   |  -1  |  1  | Pd1s2 [2]  | 2*(4/15)
  //  8  |   1   |  -1  |  3  | Pd1s2 [2]  | 2*(2/5)
  //  9  |   0   |   0  |  2  | Pd2s2 [3]  | 2*(2/3)
  // 10  |   0   |   0  |  0  | Ps2s2 [4]  | 2*(4/45)
  // 11  |   0   |   0  |  2  | Ps2s2 [4]  | 2*(8/63)
  // 12  |   0   |   0  |  4  | Ps2s2 [4]  | 2*(8/35)
  // ---------------------------------------------------------------
  const int NTERMS = 13;
  const int NOUT   = 5;
 
  const int alpha_tab[13] = {0,0,1, 0, 0,0,0,1,1, 0, 0,0,0};
  const int beta_tab[13] = {0,0,-1, 0, 0,0,0,-1,-1, 0, 0,0,0};
  const int ell_tab[13] = {0,2,1, 0, 0,2,4,1,3, 2, 0,2,4};
  const int out_idx[13] = {
    FPTBIAS_D1D2, FPTBIAS_D1D2, FPTBIAS_D1D2,
    FPTBIAS_D2D2,
    FPTBIAS_D1S2, FPTBIAS_D1S2, FPTBIAS_D1S2, FPTBIAS_D1S2, FPTBIAS_D1S2,
    FPTBIAS_D2S2,
    FPTBIAS_S2S2, FPTBIAS_S2S2, FPTBIAS_S2S2
  };
 
  const double coeff[13] = {
    2.*(17./21.), 2.*(4./21.), 2.,
    2.,
    2.*(8./315.), 2.*(254./441.), 2.*(16./245.), 2.*(4./15.), 2.*(2./5.),
    2.*(2./3.),
    2.*(4./45.), 2.*(8./63.), 2.*(8./35.)
  };
  static uint64_t cache_cosmo;
  static uint64_t cache_ntable;
  // owned_tab is the table this function allocated last. A pointer
  // comparison alone cannot always see the Python table: set_bias_PS
  // frees FPTbias.tab and allocates its own, and the allocator may return
  // the freed address.
  //
  // The producer and ownership flags request a rebuild even when the
  // address and the cosmology and grid keys did not change.
  static double** owned_tab = NULL;
  // A first call can precede any grid setter. At that point both the
  // saved tag and Ntable.random are zero, and both pointers are null.
  const int new_tables = (NULL == FPTbias.tab || FPTbias_tab_from_python ||
                          !FPTbias_tab_is_native ||
                          fdiff2(cache_ntable, Ntable.random) ||
                          FPTbias.tab != owned_tab);
 
  if (new_tables)
  {
    // A direct native rebuild can replace a Python table while an IA_code=1
    // projection remains warm. Invalidate that projection so its next call
    // reaches FPT_bias_tables' missing-Python-table guard.
    if (FPTbias_tab_from_python) {
      nuisance.random_galaxy_bias = cosmolike_next_tag();
    }
    FPTbias_tab_from_python = 0; // the table below replaces any Python one
    // k range in H0/c units: 0.05 to 1e6, about 1.7e-5 to 334 h/Mpc
    // (c/H0 = 2997.92458 Mpc/h). k_cutoff = 1e4 (about 3.3 h/Mpc) is
    // recorded in the struct; no table reader uses it.
    FPTbias.krange[RANGE_MIN]    = 0.05;
    FPTbias.krange[RANGE_MAX]    = 1.0e+6;
    FPTbias.k_cutoff = 1.0e+4;
    // the output grid: FPT_refinement = r multiplies its intervals over
    // the fixed k range, so the r = 1 nodes stay nodes of every finer grid
    FPTbias.N        = fpt_output_nodes();
    // internal (convolution) grid, rounded up to even (the FFTLog engine
    // requires it); == N makes tab_int alias tab (the exact single-grid
    // path)
    FPTbias.N_int = ((int) ceil(FPTbias.N
                                * Ntable.FPT_internal_accuracy_boost) + 1) & ~1;
    FPTbias.sigma4   = 0.0;

    // release the previous tables (the internal one only when it does not
    // alias tab), then allocate the output, internal and spline-scratch
    // tables
    if (NULL != FPTbias.tab_int && FPTbias.tab_int != FPTbias.tab)
    {
      free(FPTbias.tab_int);
    }
    if (NULL != FPTbias.tab)
    {
      free(FPTbias.tab);
    }
    FPTbias.tab = (double**) malloc2d(NTAB, FPTbias.N);
    FPTbias.tab_int = (FPTbias.N_int == FPTbias.N) ? FPTbias.tab
        : (double**) malloc2d(NTAB, FPTbias.N_int);
    owned_tab = FPTbias.tab;
    FPTbias_tab_is_native = 1;
    if (NULL != regrid_coeff)
    {
      free(regrid_coeff);
    }
    regrid_coeff = (FPTbias.N_int == FPTbias.N) ? NULL
        : (double**) malloc2d(5, FPTbias.N_int); // a row per regridded spectrum
  }
 
  if (new_tables ||
      fdiff2(cache_cosmo, cosmology.random) ||
      fdiff2(cache_ntable, Ntable.random))
  {
    // Internal (convolution) grid: FPT_internal_accuracy_boost = 1 keeps
    // it equal to the output grid, and tab_int aliases the output tables
    // (the exact single-grid path).
    //
    // Any other value runs the convolutions on ceil(boost * N) points, and
    // fpt_regrid moves the results onto the output grid, whose density is
    // what the likelihood's interpolation resolves (see fpt_regrid above).
    const long Nout = FPTbias.N;
    const long Nk = FPTbias.N_int;
    double** tab_int = FPTbias.tab_int; // aliases FPTbias.tab when Nk == Nout
    const double lnkmin = log(FPTbias.krange[RANGE_MIN]);
    const double lnspan = log(FPTbias.krange[RANGE_MAX]) - lnkmin;
    const double dlogk = lnspan / Nk;
 
    // --- build k grid and linear P(k) ---
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < Nk; i++) {
      tab_int[FPTBIAS_K][i] = exp(lnkmin + i * dlogk);
      tab_int[FPTBIAS_PLIN][i] = p_lin(tab_int[FPTBIAS_K][i], 1.0);
    }
 
    // single J_abl call with all 13 bias terms; the work array and the
    // FFTLog configuration depend only on the grids, so they persist
    // across cosmologies. Rebuild with the output table even when a
    // setup reset happens to reuse the previous grid stamp.
    if (NULL == Fy || new_tables) {
      if (NULL != Fy) {
        free(Fy);
      }
      Fy = (double**) malloc2d(NTERMS, Nk);

      // nu = -2 is the power-law bias of the scalar FFTLog transform:
      // J_abl divides the padded P(k) by k^nu (multiplies it by k^2)
      // before the forward FFT, and each term's exponents then enter as
      // nu1 = 1.5 + nu + alpha and nu2 = 1.5 + nu + beta (cfastpt/cfastpt.c).
      config.nu             = -2.;
      config.c_window_width = 0.65;
      // N_pad and N_extrap are point counts, but what they protect is a
      // length in ln k (span = count * dlnk).
      //
      // The FFTLog convolution is circular: N_pad zero-pads so the slowly
      // decaying kernel tails do not wrap around and alias into the
      // physical k range.
      //
      // N_extrap extends P(k) as power laws so the array does not end in a
      // sharp step whose Gibbs ringing (only partly damped by
      // c_window_width) would contaminate the spectra near the k-range
      // edges.
      //
      // Scaling the counts with Nk/Nout keeps all three spans exactly as
      // validated on the single grid, for any internal-grid density.
      config.N_pad          = (int) ceil(1500. * Nk / (double) Nout);
      config.N_extrap_low   = (int) ceil(500. * Nk / (double) Nout);
      config.N_extrap_high  = (int) ceil(500. * Nk / (double) Nout);
    }
 
    // the per-term exponents (alpha, beta, ell) of the table above, in the
    // int arrays J_abl takes; J_abl ignores isP13type (kept for its call
    // signature), so every entry is 0
    int alpha_ar[13];
    int beta_ar[13];
    int ell_ar[13];
    int isP13type_ar[13];
    for (int i = 0; i < NTERMS; i++) {
      alpha_ar[i]     = alpha_tab[i];
      beta_ar[i]      = beta_tab[i];
      ell_ar[i]       = ell_tab[i];
      isP13type_ar[i] = 0;
    }
 
    J_abl(tab_int[FPTBIAS_K], tab_int[FPTBIAS_PLIN], Nk,
          alpha_ar, beta_ar, ell_ar, isP13type_ar, NTERMS, &config, Fy);
 
    // --- accumulate 13 Fy terms into 5 bias spectra ---
    // parallel over the outputs, like get_FPT_IA's group accumulation:
    // each thread owns its output row (no reduction needed), and all
    // terms share one parallel region
    #pragma omp parallel for schedule(static)
    for (int out = 0; out < NOUT; out++) {
      memset(tab_int[out], 0, sizeof(double) * Nk);
      for (int i = 0; i < NTERMS; i++) {
        if (out_idx[i] != out) {
          continue;
        }
        const double c = coeff[i];
        for (long j = 0; j < Nk; j++) {
          tab_int[out][j] += c * Fy[i][j];
        }
      }
    }
 
    // sigma4 is the low-wavenumber constant of the quadratic-bias
    // spectra: P_d2d2, P_d2s2 and P_s2s2 approach constants as k -> 0.
    //
    // Their consumers subtract those plateaus (2, 4/3 and 8/9 times
    // sigma4; the subtraction is derived at the consumers in cosmo2D.c)
    // so the bias operators add no constant, shot-noise-like power on
    // large scales.
    //
    // The stored value is P_d2d2(k_min)/2 at a = 1: the finite-first-node
    // estimate of the formal k -> 0 limit, with power-spectrum units
    // (c/H0)^3 - despite the variance-like name, it is neither a density
    // variance nor a velocity dispersion.
    FPTbias.sigma4 = tab_int[FPTBIAS_D2D2][0] / 2.; // at k_min

    // separate internal grid: fill k and P_lin on the output grid, then
    // move the five spectra there
    if (tab_int != FPTbias.tab) {
      const double dl = lnspan / Nout;
      #pragma omp parallel for schedule(static)
      for (int i = 0; i < Nout; i++) {
        FPTbias.tab[FPTBIAS_K][i] = exp(lnkmin + i * dl);
        FPTbias.tab[FPTBIAS_PLIN][i] = p_lin(FPTbias.tab[FPTBIAS_K][i], 1.0);
      }
      const int rows[5] = {
        FPTBIAS_D1D2, FPTBIAS_D2D2, FPTBIAS_D1S2, FPTBIAS_D2S2, FPTBIAS_S2S2
      };
      fpt_regrid(tab_int, Nk, FPTbias.tab, Nout, rows, 5, regrid_coeff, lnspan);
    }

    // Pd1p3: interpolated from a precomputed (grid-independent) table, so
    // it is filled directly on the output grid
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < Nout; i++)
    {
      const double lnk = log(FPTbias.tab[FPTBIAS_K][i]);
      FPTbias.tab[FPTBIAS_D1P3][i] =
        (lnk < tab_d1d3_lnkmin || lnk > tab_d1d3_lnkmax) ? 0.0 :
        interpol1d(tab_d1d3, tab_d1d3_Nk, tab_d1d3_lnkmin,
                   tab_d1d3_lnkmax, tab_d1d3_dlnk, lnk);
    }
 
    cache_cosmo = cosmology.random;
    cache_ntable = Ntable.random;
  }
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// NONLINEAR KAISER: THE ONE-LOOP VELOCITY TEMPLATES
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// The angular bracket B(r) of a one-loop propagator (P13-type) term,
// r = q/k: which = 0 for the density, P13_dd, which = 1 for the
// velocity divergence, P13_tt (the forms of Carlson, White and
// Padmanabhan 2009, arXiv:0905.0479):
//
//   B(r) = c_0/r^2 + c_1 + c_2 r^2 + c_3 r^4
//          + 3 E(r)/r^3 ln|(1 + r)/(1 - r)|,
//   E(r) = sum_p e_p r^(2p), p = 0..4 (the polynomial (r^2 - 1)^3 times
//          7 r^2 + 2 for the density, r^2 + 2 for the velocity).
//
// Why two series branches: far from r = 1 the polynomial and the
// logarithm cancel to many digits, and subtracting two large, nearly
// equal numbers would destroy the accuracy of the small remainder.
//
// So below R_LO and above R_HI the series of the logarithm,
// ln|(1+r)/(1-r)| = 2 sum_n x^(2n+1)/(2n+1) with x = r or 1/r, is summed
// term by term instead; the cancelling powers are dropped exactly.
//
// The branches are a numerical reformulation only - the same B(r), with
// nothing physical changed.
// ---------------------------------------------------------------------------
static double fpt_kaiser_bracket(
    const double r,  // wavenumber ratio k_j/k_i
    const int which  // 0: density; 1: velocity
  )
{
  // Row which = 0 holds the density bracket, which = 1 the velocity one:
  // cpoly[which] = {c_0, c_1, c_2, c_3} and epoly[which] = {e_0, ..., e_4},
  // the coefficients of r^(2p) in E(r) (header above).
  static const double cpoly[2][4] = {{12.0, -158.0, 100.0, -42.0},
                                     {12.0, -82.0, 4.0, -6.0}};
  static const double epoly[2][5] = {{-2.0, -1.0, 15.0, -19.0, 7.0},
                                     {-2.0, 5.0, -3.0, -1.0, 1.0}};
  const double R_LO = 0.1;  // series in r^2 below
  const double R_HI = 10.0; // series in 1/r^2 above
  // At the switch points r^2 (or 1/r^2) is 0.01, so each series order
  // carries another factor 0.01: the 16th term is near 1e-30 of the first.
  const int NSERIES = 16;   // terms: the last one is below 1e-30 of B
  const double* c = cpoly[which];
  const double* e = epoly[which];

  if (r < R_LO) {
    // coefficient of r^(2m): c_(m+1) + 6 sum_p e_p/(2(m - p) + 3)
    double sum = 0.0;
    double r2m = 1.0;
    for (int m=0; m<NSERIES; m++) {
      double s = (m <= 2) ? c[m + 1] : 0.0;
      for (int p=0; p<=4 && p<=m+1; p++) {
        s += 6.0*e[p]/(2.0*(m - p) + 3.0);
      }
      sum += s*r2m;
      r2m *= r*r;
    }
    return sum;
  }
  if (r > R_HI) {
    // coefficient of r^(-2m): c_(1-m) + 6 sum_p e_p/(2(m + p) - 3)
    const double u2 = 1.0/(r*r);
    double sum = 0.0;
    double u2m = 1.0;
    for (int m=0; m<NSERIES; m++) {
      double t = (m <= 1) ? c[1 - m] : 0.0;
      const int p0 = (m < 2) ? 2 - m : 0;
      for (int p=p0; p<=4; p++) {
        t += 6.0*e[p]/(2.0*(m + p) - 3.0);
      }
      sum += t*u2m;
      u2m *= u2;
    }
    return sum;
  }
  const double r2 = r*r;
  double val = c[0]/r2 + c[1] + c[2]*r2 + c[3]*r2*r2;
  // at r = 1 the logarithm diverges, but (r^2 - 1)^3 times it vanishes
  if (1.0 != r) {
    const double E = e[0] + r2*(e[1] + r2*(e[2] + r2*(e[3] + r2*e[4])));
    val += 3.0*E*log(fabs((1.0 + r)/(1.0 - r)))/(r2*r);
  }
  return val;
}

// ---------------------------------------------------------------------------
// The four one-loop velocity templates on a uniform ln k grid, by direct
// quadrature (the k unit is the caller's: P in that unit^-3).
//
//   out[0] = P22_dt(k) = 2 int_q F2 G2 P(q) P(|k - q|)
//   out[1] = P22_tt(k) = 2 int_q G2^2 P(q) P(|k - q|)
//   out[2] = A_d(k)    = P13_dd/2 = <delta_1 delta_3>
//   out[3] = A_t(k)    = P13_tt/2 = <theta_1 theta_3>
//
// with F2, G2 the second-order density and velocity kernels (Einstein-de
// Sitter, Bernardeau et al. 2002, arXiv:astro-ph/0112551) and theta the
// velocity divergence in units of f.
//
// What the labels count: delta_n and theta_n are the order-n terms of
// standard perturbation theory, delta = sum_n D(a)^n delta_n for the
// matter density contrast delta and likewise for theta.
//
// Here D is the linear growth factor (D = 1 at a = 1) and
// f = dln D/dln a the growth rate. A "22" spectrum correlates two
// second-order fields; a "13" spectrum correlates a first-order with a
// third-order field.
//
// At first order theta_1 = delta_1, so the two orderings of the mixed
// density-velocity 13 term reduce to the pure brackets: third order on
// the velocity leg gives A_t, third order on the density leg gives A_d.
//
// They stay separate rows because their unequal-time growth powers
// differ - D1 D2^3 against D1^3 D2, with D_a the growth of leg a - even
// though every loop term scales as D^4 at equal times.
//
// The outputs are shapes at a = 1: the projection rows of the gg engines
// supply the growth powers and one factor of f per velocity leg (see the
// unequal-time formulas at get_FPT_kaiser below), so no f is applied
// here.
//
// Both integrals run over q = k_j, the table's own nodes (r = q/k on the
// same ln grid), with the trapezoid rule in ln q.
//
// P22: with x the cosine between k and q and y = |k - q|/k,
//
//   P22_XY = k^3/(392 pi^2) int dr int_-1^1 dx P(kr) P(ky) a_X a_Y/y^4,
//   a_d = 3r + 7x - 10 r x^2 = 14 r y^2 F2,  a_t = 7x - r - 6 r x^2,
//
// symmetric under q <-> k - q: the half domain y >= r (x <= 1/(2r)),
// doubled, keeps y >= 1/2, away from the kernels' pole at q = k.
//
// Why y stays above 1/2 there: the triangle inequality
// |q| + |k - q| >= |k| gives r + y >= 1, and y >= r on this half, so
// 2y >= 1. The factor 2 restores the other half exactly through the
// exchange symmetry - no squeezed configuration is dropped.
//
// The x integral uses NX Gauss-Legendre nodes. Only q runs over the
// finite node grid.
//
// The second spectrum P(ky) is read from a cubic spline of ln P in ln k,
// extrapolated as power laws when ky falls past the table ends (splining
// ln P requires P > 0 at every node, true of a linear spectrum).
//
// P13: P13_X = pref_X k^3 P(k)/(4 pi^2) int dr P(kr) B_X(r), pref 1/252
// (density) and 1/84 (velocity), B_X of fpt_kaiser_bracket.
//
// Arguments:
//   N, lnk0, dlnk - the grid, ln k_i = lnk0 + i dlnk
//   P             - P_lin at the nodes [N]
//   NX, xg, wg    - Gauss-Legendre nodes and weights on [-1, 1]
//   out           - output [4][N]
// ---------------------------------------------------------------------------
static void fpt_kaiser_compute(
    const int N,       // number of wavenumber nodes
    const double lnk0, // ln k at first node
    const double dlnk, // spacing in ln k
    const double* P,   // linear power at nodes [N]
    const int NX,      // number of quadrature nodes
    const double* xg,  // Gauss-Legendre nodes [NX]
    const double* wg,  // Gauss-Legendre weights [NX]
    double** out       // four output spectra [4][N]
  )
{
  // ln P and its spline coefficients, for the off-node reads P(k y)
  double* lnP = (double*) malloc1d(N);
  double* cP  = (double*) malloc1d(N);
  for (int i=0; i<N; i++) {
    lnP[i] = log(P[i]);
  }
  spline_coeffs_uniform(lnP, N, dlnk, cP);
  const double slope_lo = (lnP[1] - lnP[0])/dlnk;
  const double slope_hi = (lnP[N-1] - lnP[N-2])/dlnk;

  // the brackets at every node ratio r = k_j/k_i = exp(m dlnk),
  // m = j - i in [-(N-1), N-1], stored at index m + N - 1
  const int NR = 2*N - 1;
  double* B13 = (double*) malloc1d(2*NR);
  for (int m=0; m<NR; m++) {
    const double r = exp((m - (N - 1))*dlnk);
    B13[m]      = fpt_kaiser_bracket(r, 0);
    B13[NR + m] = fpt_kaiser_bracket(r, 1);
  }

  // One iteration per output node k_i. The inner j loop runs over every
  // table node q = k_j with trapezoid weights in ln q, accumulating the
  // two P13 brackets and the two P22 x integrals. The threads share only
  // read-only inputs, and each writes its own column i of out.
  const double PI2 = M_PI*M_PI;
  #pragma omp parallel for schedule(dynamic, 4)
  for (int i=0; i<N; i++) {
    const double lnk = lnk0 + i*dlnk;
    double s13d  = 0.0;
    double s13t  = 0.0;
    double s22dt = 0.0;
    double s22tt = 0.0;
    for (int j=0; j<N; j++) {
      const double w   = (0 == j || N - 1 == j) ? 0.5*dlnk : dlnk;
      const double r   = exp((j - i)*dlnk);
      const double wrP = w*r*P[j]; // dr P(kr) = dln r r P(k_j)
      s13d += wrP*B13[j - i + N - 1];
      s13t += wrP*B13[NR + j - i + N - 1];

      // the x integral on the half domain x <= 1/(2r): the nodes xg on
      // [-1, 1] map linearly onto [-1, xmax], with Jacobian half
      const double xmax = (r <= 0.5) ? 1.0 : 0.5/r;
      const double half = 0.5*(xmax + 1.0);
      double idt = 0.0;
      double itt = 0.0;
      for (int g=0; g<NX; g++) {
        const double x  = -1.0 + half*(xg[g] + 1.0);
        const double y2 = 1.0 + r*r - 2.0*r*x;
        // P(k y) from the spline of ln P: power-law extrapolation below
        // and above the table, the Horner form of fpt_regrid inside
        const double lnky = lnk + 0.5*log(y2);
        const double t = (lnky - lnk0)/dlnk;
        double lnPky;
        if (t < 0.0) {
          lnPky = lnP[0] + slope_lo*(lnky - lnk0);
        }
        else if (t > N - 1) {
          lnPky = lnP[N-1] + slope_hi*(lnky - (lnk0 + (N - 1)*dlnk));
        }
        else {
          const int n = (t < N - 2) ? (int) t : N - 2;
          const double dx = (t - n)*dlnk;
          const double b  = (lnP[n+1] - lnP[n])/dlnk
                            - dlnk*(cP[n+1] + 2.0*cP[n])/3.0;
          const double d  = (cP[n+1] - cP[n])/(3.0*dlnk);
          lnPky = lnP[n] + dx*(b + dx*(cP[n] + dx*d));
        }
        // the P22 kernels a_d and a_t of the header, weighted by
        // P(k y)/y^4 and the mapped Gauss-Legendre weight
        const double ad = 3.0*r + 7.0*x - 10.0*r*x*x;
        const double at = 7.0*x - r - 6.0*r*x*x;
        const double base = half*wg[g]*exp(lnPky)/(y2*y2);
        idt += base*ad*at;
        itt += base*at*at;
      }
      s22dt += wrP*idt;
      s22tt += wrP*itt;
    }
    const double k3 = exp(3.0*lnk);
    // the factor 2 doubles the half domain
    out[FPTKAISER_P22_DT][i] = 2.0*k3/(392.0*PI2)*s22dt;
    out[FPTKAISER_P22_TT][i] = 2.0*k3/(392.0*PI2)*s22tt;
    out[FPTKAISER_P13_D][i] = 0.5*k3*P[i]/(252.0*4.0*PI2)*s13d;
    out[FPTKAISER_P13_T][i] = 0.5*k3*P[i]/(84.0*4.0*PI2)*s13t;
  }
  free(lnP);
  free(cP);
  free(B13);
}

// ---------------------------------------------------------------------------
// get_FPT_kaiser: the one-loop velocity templates of the nonlinear Kaiser
// terms (structs.c use_nonlinear_kaiser_GG)
// ---------------------------------------------------------------------------
//
// Theta = -div v/(a H) is the velocity divergence, with linear part
// f delta_L, and theta = Theta/f. Standard perturbation theory with the
// Einstein-de Sitter kernels and growth D^n at order n gives, for a
// density leg at z1 and a velocity leg at z2 (D_a = D(z_a), f_a = f(z_a)),
//
//   P_dTheta(k; z1, z2) = f2 [D1 D2 P_L + D1^2 D2^2 P22_dt
//                             + D1 D2^3 A_t + D1^3 D2 A_d],
//   P_ThetaTheta        = f1 f2 [D1 D2 P_L + D1^2 D2^2 P22_tt
//                                + (D1^3 D2 + D1 D2^3) A_t],
//
// each term a product of one function of z1 and one of z2, so the gg
// engines project it with extra FFTLog rows. The templates are those of
// fpt_kaiser_compute (above), at a = 1.
//
// FPTkaiser.tab layout (6 rows x FPTkaiser.N; k in H0/c, spectra in
// (c/H0)^3 at a = 1):
//   [0] P22_dt, [1] P22_tt, [2] A_d, [3] A_t, [4] k, [5] P_lin
//
// The quadrature runs on an internal grid of
// N_int = 680*(1 + Ntable.FPTboost) nodes: 100 per decade at boost 0,
// growing linearly with the boost. The x integral keeps its 32
// Gauss-Legendre nodes at every boost.
//
// fpt_regrid then moves the four templates onto the output table of
// N = 4*N_int nodes, which the engines read linearly: the denser output
// supplies interpolated values between computed nodes and adds no
// independent quadrature evaluations.
//
// The k range covers every wavenumber the gg engines read (the templates
// are zero outside it).
//
// Caching: rebuilt when cosmology.random or Ntable.random changes.
// Called serially, before any parallel read (the engines' warm-ups).
// ---------------------------------------------------------------------------
void get_FPT_kaiser(void)
{
  const int NTAB = FPTKAISER_NROWS;     // FPTkaiser.tab rows: 4 templates, k, P_lin
  const int NTEMPL = FPTKAISER_NSPECTRA;   // the templates, rows 0..3
  const int NX = 32;      // Gauss-Legendre nodes of the P22 x integral
  const int NPD = 680;    // internal nodes over the 6.8 decades: 100/decade
  const int UPSAMPLE = 4; // output nodes per internal node
  static uint64_t cache_cosmo;
  static uint64_t cache_ntable;
  static double** regrid_coeff = NULL; // fpt_regrid scratch [4][N_int]
  static double* xg = NULL;            // Gauss-Legendre nodes on [-1, 1]
  static double* wg = NULL;            // and their weights

  const int new_tables = (NULL == FPTkaiser.tab ||
                          fdiff2(cache_ntable, Ntable.random));
  if (new_tables) {
    // the grid: k range in H0/c units and the node counts of the header
    FPTkaiser.krange[RANGE_MIN] = 0.05;   // H0/c: 1.7e-5 h/Mpc
    FPTkaiser.krange[RANGE_MAX] = 3.0e+5; // H0/c: 100 h/Mpc
    FPTkaiser.k_cutoff = 0.0;
    FPTkaiser.sigma4   = 0.0;
    FPTkaiser.N_int = NPD*(1 + Ntable.FPTboost);
    FPTkaiser.N     = UPSAMPLE*FPTkaiser.N_int;

    // release the previous tables, then allocate the output, internal
    // and spline-scratch tables
    if (NULL != FPTkaiser.tab) {
      free(FPTkaiser.tab);
    }
    if (NULL != FPTkaiser.tab_int) {
      free(FPTkaiser.tab_int);
    }
    if (NULL != regrid_coeff) {
      free(regrid_coeff);
    }
    FPTkaiser.tab     = (double**) malloc2d(NTAB, FPTkaiser.N);
    FPTkaiser.tab_int = (double**) malloc2d(NTAB, FPTkaiser.N_int);
    regrid_coeff      = (double**) malloc2d(NTEMPL, FPTkaiser.N_int);

    // the Gauss-Legendre nodes and weights on [-1, 1]: fixed, so computed
    // once and kept for the life of the process
    if (NULL == xg) {
      xg = (double*) malloc1d(NX);
      wg = (double*) malloc1d(NX);
      gsl_integration_glfixed_table* w = malloc_gslint_glfixed(NX);
      for (int g=0; g<NX; g++) {
        gsl_integration_glfixed_point(-1.0, 1.0, g, &xg[g], &wg[g], w);
      }
      gsl_integration_glfixed_table_free(w);
    }
  }

  if (new_tables ||
      fdiff2(cache_cosmo, cosmology.random) ||
      fdiff2(cache_ntable, Ntable.random))
  {
    const long Nk   = FPTkaiser.N_int;
    const long Nout = FPTkaiser.N;
    double** tab_int = FPTkaiser.tab_int;
    const double lnkmin = log(FPTkaiser.krange[RANGE_MIN]);
    const double lnspan = log(FPTkaiser.krange[RANGE_MAX]) - lnkmin;
    const double dlnk   = lnspan/Nk; // fpt_regrid's grid convention

    // the internal grid: k nodes and P_lin at a = 1, the quadrature input
    #pragma omp parallel for schedule(static)
    for (long i=0; i<Nk; i++) {
      tab_int[FPTKAISER_K][i] = exp(lnkmin + i*dlnk);
      tab_int[FPTKAISER_PLIN][i] = p_lin(tab_int[FPTKAISER_K][i], 1.0);
    }

    // the quadrature: the four templates on the internal grid
    fpt_kaiser_compute(
        (int) Nk, lnkmin, dlnk, tab_int[FPTKAISER_PLIN], NX, xg, wg,
                       tab_int);

    // the output grid: k and P_lin on N nodes; fpt_regrid then fills the
    // four template rows by spline interpolation
    #pragma omp parallel for schedule(static)
    for (long i=0; i<Nout; i++) {
      FPTkaiser.tab[FPTKAISER_K][i] = exp(lnkmin + i*lnspan/Nout);
      FPTkaiser.tab[FPTKAISER_PLIN][i] =
          p_lin(FPTkaiser.tab[FPTKAISER_K][i], 1.0);
    }
    const int rows[4] = {0, 1, 2, 3};
    fpt_regrid(tab_int, Nk, FPTkaiser.tab, Nout, rows, NTEMPL, regrid_coeff,
               lnspan);

    cache_cosmo = cosmology.random;
    cache_ntable = Ntable.random;
  }
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// INTRINSIC ALIGNMENT
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

enum {
  COL_ID_ALPHA = 0,
  COL_ID_BETA  = 1,
  COL_ID_L1    = 2,
  COL_ID_L2    = 3,
  COL_ID_L     = 4,
  NCOLS        = 5
};

// ---------------------------------------------------------------------------
// Nmax_from_terms: Upper bound on J_table output rows.
//
// Each input term (l1, l2, l) expands into a triple loop over (J1, J2, Jk),
// where each index is constrained by the triangle inequality for angular
// momentum coupling:
//   J1 ranges over |l  - l2| .. l  + l2  (couples l  and l2)
//   J2 ranges over |l1 - l|  .. l1 + l   (couples l1 and l)
//   Jk ranges over |l1 - l2| .. l1 + l2  (couples l1 and l2)
//
// The number of allowed values for each is (max - min + 1). Their product
// bounds how many (J1, J2, Jk) combinations each term can produce.
// Summing over all input terms gives the total upper bound.
// ---------------------------------------------------------------------------
static int Nmax_from_terms(
    int N,                     // number of samples
    const int (*terms)[NCOLS]  // FAST-PT term indices
  )
{
  int Nmax = 0;
  for (int i = 0; i < N; i++) {
    // assumed terms layout: {alpha, beta, l1, l2, l} -> columns 0..4
    const int l1 = terms[i][COL_ID_L1];
    const int l2 = terms[i][COL_ID_L2];
    const int l  = terms[i][COL_ID_L];

    const int nJ1 = l  + l2 - abs(l  - l2) + 1;  // count of allowed J1
    const int nJ2 = l1 + l  - abs(l1 - l)  + 1;  // count of allowed J2
    const int nJk = l1 + l2 - abs(l1 - l2) + 1;  // count of allowed Jk

    Nmax += nJ1 * nJ2 * nJk;
  }
  return Nmax;
}

// ---------------------------------------------------------------------------
// Tabulate the two angular kernels on the offsets of a log-k grid.
// A kernel entry m refers to k'/k = exp(-(m-Nk+1)*dlnk). Keeping the
// original kernels here lets a direct sum check the FFT independently.
//
// Cache invalidation:
//   No saved state. The caller supplies three arrays of length 2*Nk-1.
//
// Parameters:
//   Nk       - number of input power samples
//   dlnk     - positive interval in ln k
//   k_ratio  - output k'/k at each offset
//   delta_e2 - output density-weighted alignment kernel
//   mix_b    - output tidal-torquing kernel
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void fpt_ia_kernels(
    const int Nk,     // native wavenumber count
    const double dlnk, // interval in ln k
    double* k_ratio,   // k'/k
    double* delta_e2,  // C_{0|0E} kernel
    double* mix_b      // B_{0|E2} kernel
  )
{
  // The span limit leaves headroom for the largest asymptotic kernel,
  // (768/7)*r, as well as the ratio r = exp((Nk-1)*dlnk).
  if (Nk < 2 || Nk > INT_MAX/3 || !isfinite(dlnk) || dlnk <= 0. ||
      !k_ratio || !delta_e2 || !mix_b || 3./dlnk > Nk-1 ||
      (Nk-1)*dlnk > 700.0) {
    log_fatal("fpt_ia_kernels: invalid log-k grid or output array");
    exit(1);
  }
  const int Ncut = (int)floor(3./dlnk);
  for (int i=0; i<2*Nk-1; i++) {
    k_ratio[i] = exp(-dlnk*(i - Nk + 1));
  }

  // IA_ta deltaE2 term: direct convolution (not via J_abJ1J2Jk).
      //
      // Computes
      //
      //   P_deltaE2(k) = 2 * k^3 / (896 * pi^2) * Pin(k)
      //                 * [Pin \ast kernel](k) * dlnk
      //
      // with [Pin \ast kernel] the discrete convolution of Pin with the kernel
      // over the ln k grid (see the slice below).
      //
      // This is C_{0|0E} of Blazek et al. 2019 (arXiv:1708.09247), the
      // density-weighted tidal-alignment part of the density-shape (GI)
      // correlator: a P_13-like integral, Pin(k) times a convolution of Pin
      // with an angular kernel.
      //
      // The leading 2 is its prefactor, which FAST-PT's IA_ta also applies;
      // the 1/(896 pi^2) comes from the angular integration of the kernel.
      //
      // Array index i of kernel stands for s = dlnk*(i - Nk + 1)
      // and ratio r = exp(-s) = k'/k. Low indices hold r >> 1,
      // while high indices hold r << 1. The convolution kernel(r)
      // has three regimes:
      //   r >> 1 (index far below the midpoint): asymptotic expansion in
      //          negative powers of r
      //   r ~ 1  (near the midpoint): exact closed form with the
      //          log(|r-1|/(r+1)) term
      //   r << 1 (index far above the midpoint): asymptotic expansion in
      //          positive powers of r
      //
      // The cutoff Ncut = floor(3/dlnk) switches between the exact formula and
      // the asymptotic expansions near |s| = 3, as FAST-PT does.
      //
      // At r = 1 the closed form is an indeterminate product: the logarithm
      // diverges while its polynomial prefactor vanishes, and the full
      // kernel has a finite limit there.
      //
      // Direct evaluation cannot produce that limit, so the midpoint
      // kernel[Nk-1] is assigned its analytic value (96, below); no physical
      // divergence is being regulated.
      {
        double* kernel = delta_e2;

        int i;

        // Region 1: r >> 1 (asymptotic expansion for large r)
        for (i = 0; i < Nk-1-Ncut; i++) {
          double r = k_ratio[i];
          // All inverse-power corrections here are below roundoff at
          // r > 1e20. Avoid overflowing the intermediate powers.
          if (r > 1e20) {
            kernel[i] = r * (768./7);
            continue;
          }
          const double r2 = r*r;
          const double r4 = r2*r2;
          const double r6 = r4*r2;
          const double r8 = r4*r4;
          const double r10 = r8*r2;
          kernel[i] = r * (768./7 - 256/(7293.*r10) - 256/(3003.*r8)
                  - 256/(1001.*r6) - 256/(231.*r4) - 256/(21.*r2));
        }

        // Region 2: r ~ 1, below midpoint (exact closed-form with log term)
        for ( ; i < Nk-1; i++) {
          kernel[i] = ta_de2_kernel(k_ratio[i]);
        }

        // Region 3: r ~ 1, above midpoint (the same exact formula,
        // continued at the indices above the midpoint - no index mirroring)
        for (i = Nk; i < Nk-1+Ncut; i++) {
          kernel[i] = ta_de2_kernel(k_ratio[i]);
        }

        // Region 4: r << 1 (asymptotic expansion for small r)
        for ( ; i < 2*Nk-1; i++) {
          double r = k_ratio[i];
          const double r2 = r*r;
          const double r4 = r2*r2;
          const double r6 = r4*r2;
          const double r8 = r4*r4;
          const double r10 = r8*r2;
          const double r12 = r6*r6;
          const double r14 = r8*r6;
          kernel[i] = r * (256*r2 - 256*r4 + (768*r6)/7.
                  - (256*r8)/21. - (256*r10)/231.
                  - (256*r12)/1001. - (256*r14)/3003.);
        }

        // At the midpoint, r = 1 exactly, the analytic limit of the
        // closed-form expression.
        kernel[Nk-1] = 96.;
  }

  // IA_mix B term: direct convolution (not via J_abJ1J2Jk).
      //
      // Computes
      //
      //   P_B(k) = 4 * k^3 / (2 * pi^2) * Pin(k) * [Pin \ast kernel](k) * dlnk
      //
      // This is B_{0|E2} of Blazek et al. 2019 (arXiv:1708.09247), the
      // tidal-torquing part of the density-shape (GI) correlator. "B" names
      // the term: it is an E-mode contribution, not a B mode.
      //
      // Like deltaE2 it is a P_13-like integral, Pin(k) times a convolution
      // of Pin with an angular kernel; the 4 is its prefactor, which
      // FAST-PT's IA_mix also applies to this output (P_Btype2).
      //
      // Same structure as the deltaE2 kernel but with a different convolution
      // kernel(r), the same index-to-r map (low indices hold r >> 1, high
      // indices r << 1) and three regimes:
      //   r >> 1 (index far below the midpoint): asymptotic expansion in
      //          negative powers of r
      //   r ~ 1  (near the midpoint): exact closed form with the
      //          log(|r-1|/(r+1)) term and the (r^2-1)^4 factor from the
      //          angular integral
      //   r << 1 (index far above the midpoint): asymptotic expansion in
      //          positive powers of r
      //
      // The overall /2 factor in each region belongs to the kernel
      // normalization.
      //
      // r = exp(-dlnk*(i - Nk + 1)) maps array index i to the ratio k'/k.
      // Ncut = floor(3/dlnk) switches between the exact and asymptotic forms.
      {
        double* kernel = mix_b;
        int i;

        // Region 1: r >> 1 (asymptotic expansion for large r)
        for (i = 0; i < Nk-1-Ncut; i++) {
          double r = k_ratio[i];
          // As in delta_e2, the leading term alone rounds identically
          // at large r, without the overflowing intermediate powers.
          if (r > 1e20) {
            kernel[i] = r * (-16./147) / 2.;
            continue;
          }
          const double r2 = r*r;
          const double r4 = r2*r2;
          const double r6 = r4*r2;
          const double r8 = r4*r4;
          const double r10 = r8*r2;
          const double r12 = r6*r6;
          kernel[i] = r * (
              -16./147 - 16/(415701.*r12) - 32/(357357.*r10) - 16/(63063.*r8)
                  - 64/(63063.*r6) - 16/(1617.*r4) + 32/(441.*r2)) / 2.;
        }

        // Region 2: r ~ 1, below midpoint (exact closed-form with log term)
        // The (r^2-1)^4 factor arises from the angular integration of the
        // IA_mix kernel; mix_b_kernel builds it without pow().
        for ( ; i < Nk-1; i++) {
          kernel[i] = mix_b_kernel(k_ratio[i]);
        }

        // Region 3: r ~ 1, above midpoint (the same exact formula,
        // continued at the indices above the midpoint - no index mirroring)
        for (i = Nk; i < Nk-1+Ncut; i++) {
          kernel[i] = mix_b_kernel(k_ratio[i]);
        }

        // Region 4: r << 1 (asymptotic expansion for small r)
        for ( ; i < 2*Nk-1; i++) {
          double r = k_ratio[i];
          const double r2 = r*r;
          const double r4 = r2*r2;
          const double r6 = r4*r2;
          const double r8 = r4*r4;
          const double r10 = r8*r2;
          const double r12 = r6*r6;
          const double r14 = r8*r6;
          const double r16 = r8*r8;
          kernel[i] = r * ((-16*r4)/147. + (32*r6)/441. - (16*r8)/1617.
                  - (64*r10)/63063. - (16*r12)/63063. - (32*r14)/357357.
                  - (16*r16)/415701.) / 2.;
        }

        // At the midpoint, r = 1 exactly, the analytic limit of the
        // closed-form expression.
        kernel[Nk-1] = -1./42.;
  }
}

// ---------------------------------------------------------------------------
// get_FPT_IA: compute the ten one-loop TATT spectra of FPTIA.tab
// ---------------------------------------------------------------------------
//
// The one-loop intrinsic-alignment power spectra of the TATT model
// (Blazek et al. 2019, arXiv:1708.09247), evaluated with FAST-PT from the
// linear power spectrum at a = 1.
//
// The physics first: galaxy shapes are not random - they align with the
// tidal field of the large-scale structure that formed them, so measured
// shape correlations carry this intrinsic part on top of the
// gravitational-lensing distortion.
//
// TATT (tidal alignment and tidal torquing) expands the intrinsic shape
// field in the tidal field s: a linear term (tidal alignment), its
// trace-free square (s s) (tidal torquing) and the density-weighted
// field (delta s), with delta the matter density contrast.
//
// A projected shape field is spin-2 - a shape returns to itself under a
// half-turn, so its two components rotate through twice the coordinate
// rotation angle - and splits into the gradient-like parity component E
// and the curl-like one B.
//
// The tables below are the one-loop spectra of these operators, split by
// E and B where the distinction applies.
//
// Numerically, the 184 FFTLog terms of eight J_table expansions go
// through one J_abJ1J2Jk call; two P_13-like terms are direct
// convolutions.
//
// FPTIA.tab layout (12 rows x FPTIA.N columns; k in H0/c, spectra in
// (c/H0)^3 at a = 1, which cosmo2D.c and covariances/spectra_cov.c scale by
// D(a)^4, each term being quadratic in P_lin):
//   [0] tt_E,    [1] tt_B     - (s s) auto power, E and B
//   [2] ta_dE1,  [3] ta_dE2   - delta with (delta s): A_{0|0E}, C_{0|0E}
//   [4] ta_0E0E, [5] ta_0B0B  - (delta s) auto power, E and B
//   [6] mix_A,   [7] mix_B    - delta with (s s): A_{0|E2}, B_{0|E2}
//   [8] mix_DEE, [9] mix_DBB  - (delta s) with (s s), E and B
//   [10] k                    - wavenumber grid, uniform in ln k
//   [11] P_lin                - linear power spectrum at a = 1
// with s the tidal field, (s s) its trace-free square and (delta s) the
// density-weighted tidal field (term names of Blazek et al. 2019).
//
// Cache invalidation: the spectra depend only on P_lin(k, a = 1), but
// they are recomputed whenever cosmology.random changes (each cosmology
// setter of cosmo3D_interface.cpp draws a fresh value when its input
// changes: parameters, distances, growth, linear or nonlinear power).
//
// They are also recomputed when Ntable.random changes (grids, FAST-PT
// accuracy boosts), when Python has installed its table
// (FPTIA_tab_from_python is set), and when FPTIA.tab is not the table
// this function allocated.
//
// Two producers share FPTIA.tab. With nuisance.IA_code = 1, set_IA_PS
// (pt_cfastpt_interface.cpp) frees the table and installs the Python
// FAST-PT one, with its own k grid and size; cosmo2D.c then stops
// calling this function.
//
// When it runs again (cosmo2D.c with IA_code = 0, or
// covariances/spectra_cov.c, which calls it whatever IA_code says), it
// finds the foreign table, frees it and rebuilds its own grid and
// spectra.
// ---------------------------------------------------------------------------
void get_FPT_IA(void)
{
  const int NTAB = FPTIA_NROWS; // FPTIA.tab rows: 10 spectra, k, P_lin
  static double *Fy_flat = NULL;        // contiguous per-term FFTLog outputs
  static double **Fy_ptrs = NULL;       // row pointers into Fy_flat
  static double** regrid_coeff = NULL;  // fpt_regrid spline scratch [10][N_int]
  static fastpt_config fpt_config;      // FFTLog padding/window setup
  static uint64_t cache_cosmo;
  static uint64_t cache_ntable;
  // owned_tab is the table this function allocated last. set_IA_PS can
  // place the Python table at the freed native address, so the producer
  // flags also request a rebuild (as in get_FPT_bias).
  static double** owned_tab = NULL;
  // A first call can precede any grid setter. At that point both the
  // saved tag and Ntable.random are zero, and both pointers are null.
  const int new_tables = (NULL == FPTIA.tab || FPTIA_tab_from_python ||
                          !FPTIA_tab_is_native ||
                          fdiff2(cache_ntable, Ntable.random) ||
                          FPTIA.tab != owned_tab);
  if (new_tables)
  {
    // A covariance/native rebuild can replace a Python table while IA
    // projections remain warm; force their next call through the guard.
    if (FPTIA_tab_from_python) {
      nuisance.random_ia = cosmolike_next_tag();
    }
    FPTIA_tab_from_python = 0; // the table below replaces any Python one
    // k range and k_cutoff in H0/c units, as in get_FPT_bias
    FPTIA.krange[RANGE_MIN]    = 0.05;
    FPTIA.krange[RANGE_MAX]    = 1.0e+6;
    FPTIA.k_cutoff = 1.0e+4;
    FPTIA.sigma4   = 0.0;
    // the output grid, refined as in get_FPT_bias
    FPTIA.N        = fpt_output_nodes();
    // internal (convolution) grid, rounded up to even (the FFTLog engine
    // requires it); == N makes tab_int alias tab (the exact single-grid
    // path)
    FPTIA.N_int = ((int) ceil(FPTIA.N
                              * Ntable.FPT_internal_accuracy_boost) + 1) & ~1;

    // release the previous tables and allocate, as in get_FPT_bias
    if (NULL != FPTIA.tab_int && FPTIA.tab_int != FPTIA.tab) {
      free(FPTIA.tab_int);
    }
    if (NULL != FPTIA.tab) {
      free(FPTIA.tab);
    }
    FPTIA.tab = (double**) malloc2d(NTAB, FPTIA.N);
    FPTIA.tab_int = (FPTIA.N_int == FPTIA.N) ? FPTIA.tab
        : (double**) malloc2d(NTAB, FPTIA.N_int);
    owned_tab = FPTIA.tab;
    FPTIA_tab_is_native = 1;
    if (NULL != regrid_coeff) {
      free(regrid_coeff);
    }
    regrid_coeff = (FPTIA.N_int == FPTIA.N) ? NULL
        : (double**) malloc2d(10, FPTIA.N_int); // a row per regridded spectrum
  }

  // the spectra: rebuilt for fresh tables or on any key change
  if (new_tables || 
      fdiff2(cache_cosmo, cosmology.random) ||
      fdiff2(cache_ntable, Ntable.random))
  {
    // Internal (convolution) grid - same scheme as get_FPT_bias: boost = 1
    // aliases the output tables (the exact single-grid path).
    //
    // Otherwise the ~184 FFTLog terms and the two direct convolutions run
    // on ceil(boost * N) points, and fpt_regrid moves the ten spectra onto
    // the output grid.
    const long Nout = FPTIA.N;
    const long Nk = FPTIA.N_int;
    double** tab_int = FPTIA.tab_int; // aliases FPTIA.tab when Nk == Nout
    double *k   = tab_int[FPTIA_K];
    double *Pin = tab_int[FPTIA_PLIN];

    // the internal k grid, uniform in ln k: lim = {ln kmin, ln kmax,
    // dlnk}, and P_lin at a = 1 on it
    double lim[3];
    lim[0] = log(FPTIA.krange[RANGE_MIN]);
    lim[1] = log(FPTIA.krange[RANGE_MAX]);
    lim[2] = (lim[1] - lim[0]) / Nk;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < Nk; i++) {
      k[i]   = exp(lim[0] + i*lim[2]);
      Pin[i] = p_lin(k[i], 1.0);
    }

    // -------------------------------------------------------------------------
    // -------------------------------------------------------------------------
    // Instead of calling IA_tt, IA_ta, IA_mix separately (3 calls to
    // J_abJ1J2Jk with 3 separate extrapolation setups, 3 separate
    // alpha/beta FFT precomputations, and 3 separate OpenMP regions),
    // this function expands all J_tables here and concatenates them.
    //
    // A single call then hands OpenMP the ~184 terms in one parallel
    // region, for better load balancing.
    //
    // The eight group IDs label FFTLog sums. The output pointers below
    // assign these sums to their physical rows in the IA table.
    // The two direct convolution terms (IA_ta deltaE2, IA_mix B) don't
    // use J_abJ1J2Jk and are computed separately below.
    // -------------------------------------------------------------------------
    // -------------------------------------------------------------------------

    // -------------------------------------------------------------------------
    // Group 0: IA_tt E-mode, columns {alpha, beta, l1, l2, l}
    // -------------------------------------------------------------------------
    static const int terms_tt_E[][NCOLS] = {
      {0, 0, 0, 0, 0},
      {0, 0, 2, 0, 0},
      {0, 0, 4, 0, 0},
      {0, 0, 2, 2, 0},
      {0, 0, 1, 1, 1},
      {0, 0, 3, 1, 1},
      {0, 0, 0, 0, 2},
      {0, 0, 2, 0, 2},
      {0, 0, 2, 2, 2},
      {0, 0, 1, 1, 3},
      {0, 0, 0, 0, 4},
    };

    static const double coeff_tt_E[] = {
      2*(16./81.),   2*(713./1134.), 2*(38./315.),
      2*(95./162.),  2*(-107./60.),  2*(-19./15.),
      2*(239./756.), 2*(11./9.),     2*(19./27.),
      2*(-7./10.),   2*(3./35.)
    };

    // -------------------------------------------------------------------------
    // Group 1: IA_tt B-mode, columns {alpha, beta, l1, l2, l}
    // -------------------------------------------------------------------------
    static const int terms_tt_B[][NCOLS] = {
      {0, 0, 0, 0, 0},
      {0, 0, 2, 0, 0},
      {0, 0, 4, 0, 0},
      {0, 0, 2, 2, 0},
      {0, 0, 1, 1, 1},
      {0, 0, 3, 1, 1},
      {0, 0, 0, 0, 2},
      {0, 0, 2, 0, 2},
      {0, 0, 2, 2, 2},
      {0, 0, 1, 1, 3},
    };

    static const double coeff_tt_B[] = {
      2*(-41./405.), 2*(-298./567.), 2*(-32./315.),
      2*(-40./81.),  2*(59./45.),    2*(16./15.),
      2*(-2./9.),    2*(-20./27.),   2*(-16./27.),
      2*(2./5.)
    };

    // -------------------------------------------------------------------------
    // Group 2: IA_ta deltaE1, columns {alpha, beta, l1, l2, l}
    // -------------------------------------------------------------------------
    static const int terms_ta_dE1[][NCOLS] = {
      { 0,  0, 0, 2, 0},
      { 0,  0, 0, 2, 2},
      { 1, -1, 0, 2, 1},
      {-1,  1, 0, 2, 1},
    };

    static const double coeff_ta_dE1[] = {2*(17./21.), 2*(4./21.), 1., 1.};

    // -------------------------------------------------------------------------
    // Group 3: IA_ta 0E0E, columns {alpha, beta, l1, l2, l}
    // -------------------------------------------------------------------------
    static const int terms_ta_0E0E[][NCOLS] = {
      {0, 0, 0, 0, 0},
      {0, 0, 2, 0, 0},
      {0, 0, 2, 2, 0},
      {0, 0, 0, 4, 0},
    };

    static const double coeff_ta_0E0E[] = {29./90., 5./63., 19./18., 19./35.};

    // -------------------------------------------------------------------------
    // Group 4: IA_ta 0B0B, columns {alpha, beta, l1, l2, l}
    // -------------------------------------------------------------------------
    static const int terms_ta_0B0B[][NCOLS] = {
      {0, 0, 0, 0, 0},
      {0, 0, 2, 0, 0},
      {0, 0, 2, 2, 0},
      {0, 0, 0, 4, 0},
      {0, 0, 1, 1, 1},
    };

    static const double coeff_ta_0B0B[] = {2./45., -44./63., -8./9., -16./35., 2.};

    // -------------------------------------------------------------------------
    // Group 5: IA_mix A, columns {alpha, beta, l1, l2, l}
    // -------------------------------------------------------------------------
    static const int terms_mix_A[][NCOLS] = {
      { 0,  0, 0, 0, 0},
      { 0,  0, 2, 0, 0},
      { 0,  0, 0, 0, 2},
      { 0,  0, 2, 0, 2},
      { 0,  0, 1, 1, 1},
      { 0,  0, 1, 1, 3},
      { 0,  0, 0, 0, 4},
      { 1, -1, 0, 0, 1},
      { 1, -1, 2, 0, 1},
      { 1, -1, 1, 1, 0},
      { 1, -1, 1, 1, 2},
      { 1, -1, 0, 2, 1},
      { 1, -1, 0, 0, 3},
    };

    static const double coeff_mix_A[] = {
      2*(-31./210.), 2*(-34./63.), 2*(-47./147.), 2*(-8./63.),
      2*(93./70.),   2*(6./35.),   2*(-8./245.),
      2*(-3./10.),   2*(-1./3.),   2*(1./2.),
      2*(1.),        2*(-1./3.),   2*(-1./5.)
    };

    // -------------------------------------------------------------------------
    // Group 6: IA_mix D_EE, columns {alpha, beta, l1, l2, l}
    // -------------------------------------------------------------------------
    static const int terms_mix_DEE[][NCOLS] = {
      {0, 0, 0, 0, 0},
      {0, 0, 2, 0, 0},
      {0, 0, 4, 0, 0},
      {0, 0, 0, 0, 2},
      {0, 0, 2, 0, 2},
      {0, 0, 1, 1, 1},
      {0, 0, 3, 1, 1},
      {0, 0, 2, 2, 0},
    };

    static const double coeff_mix_DEE[] = {
      2*(-43./540.), 2*(-167./756.), 2*(-19./105.), 2*(1./18.),
      2*(-7./18.),   2*(11./20.),    2*(19./20.),   2*(-19./54.)
    };

    // -------------------------------------------------------------------------
    // Group 7: IA_mix D_BB, columns {alpha, beta, l1, l2, l}
    // -------------------------------------------------------------------------
    static const int terms_mix_DBB[][NCOLS] = {
      {0, 0, 0, 0, 0},
      {0, 0, 2, 0, 0},
      {0, 0, 4, 0, 0},
      {0, 0, 0, 0, 2},
      {0, 0, 2, 0, 2},
      {0, 0, 1, 1, 1},
      {0, 0, 3, 1, 1},
      {0, 0, 2, 2, 0},
    };

    static const double coeff_mix_DBB[] = {
      2*(13./135.), 2*(86./189.), 2*(16./105.), 2*(2./9.),
      2*(4./9.),    2*(-13./15.), 2*(-4./5.),   2*(8./27.)
    };

    // -------------------------------------------------------------------------
    // Number of input terms (rows) in each group's terms table
    // -------------------------------------------------------------------------
    enum {
      ID_TT_E    = 0,
      ID_TT_B    = 1,
      ID_TA_DE1  = 2,
      ID_TA_0E0E = 3,
      ID_TA_0B0B = 4,
      ID_MIX_A   = 5,
      ID_MIX_DEE = 6,
      ID_MIX_DBB = 7,
      NGROUPS    = 8
    };

    int Nrows[NGROUPS];
    Nrows[ID_TT_E]    = (int)(sizeof(terms_tt_E)    / sizeof(terms_tt_E[0]));
    Nrows[ID_TT_B]    = (int)(sizeof(terms_tt_B)    / sizeof(terms_tt_B[0]));
    Nrows[ID_TA_DE1]  = (int)(sizeof(terms_ta_dE1)  / sizeof(terms_ta_dE1[0]));
    Nrows[ID_TA_0E0E] = (int)(sizeof(terms_ta_0E0E) / sizeof(terms_ta_0E0E[0]));
    Nrows[ID_TA_0B0B] = (int)(sizeof(terms_ta_0B0B) / sizeof(terms_ta_0B0B[0]));
    Nrows[ID_MIX_A]   = (int)(sizeof(terms_mix_A)   / sizeof(terms_mix_A[0]));
    Nrows[ID_MIX_DEE] = (int)(sizeof(terms_mix_DEE) / sizeof(terms_mix_DEE[0]));
    Nrows[ID_MIX_DBB] = (int)(sizeof(terms_mix_DBB) / sizeof(terms_mix_DBB[0]));

    // -------------------------------------------------------------------------
    // Upper bound on J_table output rows per input term. Each term has three
    // angular momentum couplings (J1, J2, Jk) constrained by the triangle
    // inequality: e.g., J1 ranges from |l-l2| to l+l2, giving l+l2-|l-l2|+1
    // allowed values. The product of the three ranges bounds the output count.
    // -------------------------------------------------------------------------
    int Nmax[NGROUPS];
    Nmax[ID_TT_E]    = Nmax_from_terms(Nrows[ID_TT_E],    terms_tt_E);
    Nmax[ID_TT_B]    = Nmax_from_terms(Nrows[ID_TT_B],    terms_tt_B);
    Nmax[ID_TA_DE1]  = Nmax_from_terms(Nrows[ID_TA_DE1],  terms_ta_dE1);
    Nmax[ID_TA_0E0E] = Nmax_from_terms(Nrows[ID_TA_0E0E], terms_ta_0E0E);
    Nmax[ID_TA_0B0B] = Nmax_from_terms(Nrows[ID_TA_0B0B], terms_ta_0B0B);
    Nmax[ID_MIX_A]   = Nmax_from_terms(Nrows[ID_MIX_A],   terms_mix_A);
    Nmax[ID_MIX_DEE] = Nmax_from_terms(Nrows[ID_MIX_DEE], terms_mix_DEE);
    Nmax[ID_MIX_DBB] = Nmax_from_terms(Nrows[ID_MIX_DBB], terms_mix_DBB);

    // -------------------------------------------------------------------------
    // VLAs for J_table outputs. Their sizes Nmax[g] depend only on the
    // fixed term tables above, not on Nk: a few hundred rows in all, about
    // 20 KB of stack.
    // -------------------------------------------------------------------------
    int jterms_tt_E[Nmax[ID_TT_E]][NCOLS];
    int jterms_tt_B[Nmax[ID_TT_B]][NCOLS];
    int jterms_ta_dE1[Nmax[ID_TA_DE1]][NCOLS];
    int jterms_ta_0E0E[Nmax[ID_TA_0E0E]][NCOLS];
    int jterms_ta_0B0B[Nmax[ID_TA_0B0B]][NCOLS];
    int jterms_mix_A[Nmax[ID_MIX_A]][NCOLS];
    int jterms_mix_DEE[Nmax[ID_MIX_DEE]][NCOLS];
    int jterms_mix_DBB[Nmax[ID_MIX_DBB]][NCOLS];

    double jcoeff_tt_E[Nmax[ID_TT_E]];
    double jcoeff_tt_B[Nmax[ID_TT_B]];
    double jcoeff_ta_dE1[Nmax[ID_TA_DE1]];
    double jcoeff_ta_0E0E[Nmax[ID_TA_0E0E]];
    double jcoeff_ta_0B0B[Nmax[ID_TA_0B0B]];
    double jcoeff_mix_A[Nmax[ID_MIX_A]];
    double jcoeff_mix_DEE[Nmax[ID_MIX_DEE]];
    double jcoeff_mix_DBB[Nmax[ID_MIX_DBB]];
    
    // -------------------------------------------------------------------------
    // Expand each group's input terms via J_table into (alpha, beta, J1,
    // J2, Jk) rows. Njterms[g] is the actual number of output rows for
    // group g (<= Nmax[g]).
    // -------------------------------------------------------------------------
    int Njterms[NGROUPS];
    Njterms[ID_TT_E] = J_table_checked(
      NCOLS, Nrows[ID_TT_E], terms_tt_E,
      coeff_tt_E, Nmax[ID_TT_E],
      jterms_tt_E, jcoeff_tt_E);
    Njterms[ID_TT_B] = J_table_checked(
      NCOLS, Nrows[ID_TT_B], terms_tt_B,
      coeff_tt_B, Nmax[ID_TT_B],
      jterms_tt_B, jcoeff_tt_B);
    Njterms[ID_TA_DE1] = J_table_checked(
      NCOLS, Nrows[ID_TA_DE1], terms_ta_dE1,
      coeff_ta_dE1, Nmax[ID_TA_DE1],
      jterms_ta_dE1, jcoeff_ta_dE1);
    Njterms[ID_TA_0E0E] = J_table_checked(
      NCOLS, Nrows[ID_TA_0E0E], terms_ta_0E0E,
      coeff_ta_0E0E, Nmax[ID_TA_0E0E],
      jterms_ta_0E0E, jcoeff_ta_0E0E);
    Njterms[ID_TA_0B0B] = J_table_checked(
      NCOLS, Nrows[ID_TA_0B0B], terms_ta_0B0B,
      coeff_ta_0B0B, Nmax[ID_TA_0B0B],
      jterms_ta_0B0B, jcoeff_ta_0B0B);
    Njterms[ID_MIX_A] = J_table_checked(
      NCOLS, Nrows[ID_MIX_A], terms_mix_A,
      coeff_mix_A, Nmax[ID_MIX_A],
      jterms_mix_A, jcoeff_mix_A);
    Njterms[ID_MIX_DEE] = J_table_checked(
      NCOLS, Nrows[ID_MIX_DEE], terms_mix_DEE,
      coeff_mix_DEE, Nmax[ID_MIX_DEE],
      jterms_mix_DEE, jcoeff_mix_DEE);
    Njterms[ID_MIX_DBB] = J_table_checked(
      NCOLS, Nrows[ID_MIX_DBB], terms_mix_DBB,
      coeff_mix_DBB, Nmax[ID_MIX_DBB],
      jterms_mix_DBB, jcoeff_mix_DBB);

    // -------------------------------------------------------------------------
    // -------------------------------------------------------------------------
    // Concatenate all groups into single arrays
    // -------------------------------------------------------------------------
    // -------------------------------------------------------------------------

    // Pointers to the per-group J_table output arrays
    int (*jterms_ptrs[])[NCOLS] = {
      jterms_tt_E,
      jterms_tt_B,
      jterms_ta_dE1,
      jterms_ta_0E0E,
      jterms_ta_0B0B,
      jterms_mix_A,
      jterms_mix_DEE,
      jterms_mix_DBB
    };
    // and to the matching coefficient arrays, in the same group order
    double *jcoeff_ptrs[] = {
      jcoeff_tt_E,
      jcoeff_tt_B,
      jcoeff_ta_dE1,
      jcoeff_ta_0E0E,
      jcoeff_ta_0B0B,
      jcoeff_mix_A,
      jcoeff_mix_DEE,
      jcoeff_mix_DBB
    };

    // -----------------------------------------------------------------------
    // Concatenate all NGROUPS J_table outputs into flat arrays for a single
    // J_abJ1J2Jk call. Each group g contributes Njterms[g] rows starting
    // at offset starts[g]. The flat arrays (alpha_all, beta_all, J1_all,
    // J2_all, Jk_all, coeff_all) are indexed from 0 to Ntotal-1.
    //
    // Note: after J_table expansion, the column meaning changed from the
    // input layout {alpha, beta, l1, l2, l} to {alpha, beta, J1, J2, Jk}.
    // Columns 0-1 (alpha, beta) are copied through unchanged by J_table.
    // Columns 2-4 were overwritten: l1->J1, l2->J2, l->Jk.
    // -----------------------------------------------------------------------
    int Ntotal = 0;
    int starts[NGROUPS];
    for (int g = 0; g < NGROUPS; g++) {
      starts[g] = Ntotal;
      Ntotal += Njterms[g];
    }

    enum {
      JCOL_ID_ALPHA = 0,
      JCOL_ID_BETA  = 1,
      JCOL_ID_J1    = 2,
      JCOL_ID_J2    = 3,
      JCOL_ID_JK    = 4
    };

    int alpha_all[Ntotal];
    int beta_all[Ntotal];
    int J1_all[Ntotal];
    int J2_all[Ntotal];
    int Jk_all[Ntotal];
    double coeff_all[Ntotal];
    for (int g=0; g<NGROUPS; g++) {
      int off = starts[g];
      for (int i = 0; i < Njterms[g]; i++) {
        alpha_all[off+i] = jterms_ptrs[g][i][JCOL_ID_ALPHA];
        beta_all[off+i]  = jterms_ptrs[g][i][JCOL_ID_BETA];
        J1_all[off+i]    = jterms_ptrs[g][i][JCOL_ID_J1];
        J2_all[off+i]    = jterms_ptrs[g][i][JCOL_ID_J2];
        Jk_all[off+i]    = jterms_ptrs[g][i][JCOL_ID_JK];
        coeff_all[off+i] = jcoeff_ptrs[g][i];
      }
    }

    // -----------------------------------------------------------------------
    // Single J_abJ1J2Jk call with all ~184 terms.
    //
    // J_abJ1J2Jk expects double **Fy where Fy[i] points to an array of
    // Nk doubles for term i's output. We allocate one contiguous block
    // (Fy_flat) and set up an array of pointers (Fy_ptrs) into it:
    //
    //   Fy_flat:  [--- term 0 ---][--- term 1 ---]...[--- term Ntotal-1 ---]
    //              ^               ^                   ^
    //   Fy_ptrs:  [0]             [1]                 [Ntotal-1]
    //
    // After the J_abJ1J2Jk call, Fy_ptrs[i][j] = result for term i at
    // k-point j.
    // -----------------------------------------------------------------------
    // the work arrays and the FFTLog configuration depend only on the
    // grids (Ntotal is fixed by the term tables), so they persist
    // across cosmologies. Rebuild with the output table even when a
    // setup reset happens to reuse the previous grid stamp.
    if (NULL == Fy_flat || new_tables) {
      if (NULL != Fy_flat) {
        free(Fy_ptrs);
        free(Fy_flat);
      }
      Fy_flat = (double*) malloc(sizeof(double) * Ntotal * Nk);
      if (NULL == Fy_flat) {
        log_fatal("malloc failed");
        exit(1);
      }
      Fy_ptrs = (double**) malloc(sizeof(double*) * Ntotal);
      if (NULL == Fy_ptrs) {
        log_fatal("malloc failed");
        exit(1);
      }
      for (int i = 0; i < Ntotal; i++) {
        Fy_ptrs[i] = Fy_flat + (size_t) i * Nk;
      }

      // The same padding and extrapolation spans as in get_FPT_bias (see
      // the comment there), scaled with Nk/Nout. fpt_config.nu stays
      // unused: J_abJ1J2Jk biases each term by its own alpha and beta
      // (nu1 = -2 - alpha, nu2 = -2 - beta; cfastpt/cfastpt.h).
      fpt_config.nu = 0.0;
      fpt_config.c_window_width = 0.65;
      fpt_config.N_pad          = (int) ceil(1500. * Nk / (double) Nout);
      fpt_config.N_extrap_low   = (int) ceil(500. * Nk / (double) Nout);
      fpt_config.N_extrap_high  = (int) ceil(500. * Nk / (double) Nout);
    }

    J_abJ1J2Jk(k,         // input k grid, length Nk
               Pin,       // input power spectrum P(k)
               Nk,        // number of input k points (before padding)
               alpha_all, // biasing exponent 1 per term: nu1 = -2 - alpha[i]
               beta_all,  // biasing exponent 2 per term: nu2 = -2 - beta[i]
               J1_all,    // coupling J1 per term (g_m cache index)
               J2_all,    // coupling J2 per term (g_m cache index)
               Jk_all,    // coupling Jk per term (g_m cache index)
               Ntotal,    // number of terms to compute
               &fpt_config, // padding and window setup (N_pad, ...)
               Fy_ptrs);  // output: Fy[i][j] = result for term i at k-point j


    // -----------------------------------------------------------------------
    // Accumulate J_abJ1J2Jk results into the 8 FPTIA output arrays.
    //
    // Each group's result is a weighted sum over its terms:
    //   output[j] = sum_i  coeff_all[i] * Fy[i][j]
    //
    // FPTIA_TA_DE2 and FPTIA_MIX_B are filled separately by direct
    // convolution, so the group IDs and the table rows differ.
    // -----------------------------------------------------------------------
    double *outputs[NGROUPS];
    outputs[ID_TT_E]    = tab_int[FPTIA_TT_E];
    outputs[ID_TT_B]    = tab_int[FPTIA_TT_B];
    outputs[ID_TA_DE1]  = tab_int[FPTIA_TA_DE1];
    outputs[ID_TA_0E0E] = tab_int[FPTIA_TA_0E0E];
    outputs[ID_TA_0B0B] = tab_int[FPTIA_TA_0B0B];
    outputs[ID_MIX_A]   = tab_int[FPTIA_MIX_A];
    outputs[ID_MIX_DEE] = tab_int[FPTIA_MIX_DEE];
    outputs[ID_MIX_DBB] = tab_int[FPTIA_MIX_DBB];

    #pragma omp parallel for schedule(static)
    for (int g = 0; g < NGROUPS; g++) {
      // Zero the output array, then accumulate the weighted sum of all
      // terms of this group (indices starts[g] .. starts[g]+Njterms[g]-1)
      memset(outputs[g], 0, sizeof(double) * Nk);
      for (int i = starts[g]; i < starts[g] + Njterms[g]; i++) {
        const double c = coeff_all[i];              // combined coefficient A*B
        const double *row = Fy_flat + (size_t) i * Nk; // result of term i
        for (int j = 0; j < Nk; j++) {
          outputs[g][j] += c * row[j];
        }
      }
    }

    
    // At output i the convolution reads kernel[Nk-1+i-j], where
    // r = k[j]/k[i]. Multiplying Pin[j] by k[j]^2 and dividing the
    // kernel by r^2 leaves exactly k[i]^2 multiplying the sum.
    // Both tails of the scaled kernels decay. This keeps roundoff
    // from the large low-k signal out of the high-k tail.
    const double dlnk = log(k[1]/k[0]);
    double* k_ratio = (double*) malloc1d(2*Nk-1);
    double* delta_e2 = (double*) malloc1d(2*Nk-1);
    double* mix_b = (double*) malloc1d(2*Nk-1);
    fpt_ia_kernels(Nk, dlnk, k_ratio, delta_e2, mix_b);

    double* tilted_power = (double*) malloc1d(Nk);
    for (int i=0; i<Nk; i++) {
      tilted_power[i] = Pin[i]*(k[i]*k[i]);
    }
    for (int i=0; i<2*Nk-1; i++) {
      const double r2 = k_ratio[i]*k_ratio[i];
      delta_e2[i] /= r2;
      mix_b[i] /= r2;
    }
    free(k_ratio);

    // The linear convolution has 3*Nk-2 entries. Extract its middle
    // Nk and undo the tilt before applying each spectrum's prefactor.
    // fftconvolve_real owns shared FFTW plans. Run these calls in order.
    double* convolution = (double*) malloc1d(3*Nk-2);
    fftconvolve_real(tilted_power, delta_e2, Nk, 2*Nk-1, convolution);
    for (int i=0; i<Nk; i++) {
      const double integral = convolution[Nk-1+i]/(k[i]*k[i]);
      const double k_cubed = k[i]*k[i]*k[i];
      tab_int[FPTIA_TA_DE2][i] =
          2. * k_cubed / (896.*M_PI*M_PI) * Pin[i] * integral * dlnk;
    }
    free(delta_e2);

    fftconvolve_real(tilted_power, mix_b, Nk, 2*Nk-1, convolution);
    for (int i=0; i<Nk; i++) {
      const double integral = convolution[Nk-1+i]/(k[i]*k[i]);
      const double k_cubed = k[i]*k[i]*k[i];
      tab_int[FPTIA_MIX_B][i] =
          4. * k_cubed / (2.*M_PI*M_PI) * Pin[i] * integral * dlnk;
    }
    free(mix_b);
    free(convolution);
    free(tilted_power);

    // separate internal grid: fill k and P_lin on the output grid, then
    // move the ten spectra there
    if (tab_int != FPTIA.tab) {
      const double dl = (lim[1] - lim[0]) / Nout;
      #pragma omp parallel for schedule(static)
      for (int i = 0; i < Nout; i++) {
        FPTIA.tab[FPTIA_K][i] = exp(lim[0] + i*dl);
        FPTIA.tab[FPTIA_PLIN][i] = p_lin(FPTIA.tab[FPTIA_K][i], 1.0);
      }
      const int rows[10] = {
        FPTIA_TT_E, FPTIA_TT_B, FPTIA_TA_DE1, FPTIA_TA_DE2,
        FPTIA_TA_0E0E, FPTIA_TA_0B0B, FPTIA_MIX_A, FPTIA_MIX_B,
        FPTIA_MIX_DEE, FPTIA_MIX_DBB
      };
      fpt_regrid(tab_int, Nk, FPTIA.tab, Nout, rows, 10, regrid_coeff,
                 lim[1] - lim[0]);
    }

    cache_cosmo = cosmology.random;
    cache_ntable = Ntable.random;
  }
}

