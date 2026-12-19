#ifndef COSMOLIKE_REPT_H
#define COSMOLIKE_REPT_H

#ifdef __cplusplus
extern "C" {
#endif

// One-loop galaxy power spectrum in redshift space (REPT, resummed
// Eulerian perturbation theory), implemented in rept.c. Its file header
// defines the terms used here (BAO, AP, FFTLog, anchor, full, smooth).
//
// Units: k in h/Mpc, separations in Mpc/h, power in (Mpc/h)^3. Arrays
// written [a][b] are row-major C arrays: b is the contiguous axis.

enum {
  REPT_LOOP_MOMENTS = 31,  // rows of each one-loop moment table
  REPT_POWER_COLUMNS = 19, // basis columns of the projected power
  REPT_MULTIPOLES = 3      // Legendre multipoles l = 0, 2, 4
};

// Remove the baryon acoustic oscillations (BAO) from P(k) with the
// peak-average filter of the release, keeping the broadband shape.
//
// Parameters:
//   n         = number of nodes, n >= 4
//   k         = [n] log-spaced k spanning [1e-7, 100] h/Mpc
//   power     = [n] linear power P(k) in (Mpc/h)^3, positive
//   h         = H0 / (100 km/s/Mpc)
//   omega_cb  = Omega_cb, cold dark matter plus baryon density parameter
//   omega_b   = Omega_b, baryon density parameter
//   ns        = primordial spectral index n_s
//   rdrag_mpc = sound horizon at baryon drag r_d, in Mpc (no h)
//   smooth    = [n] output no-wiggle power in (Mpc/h)^3
//
// The acoustic extrema are fixed nodes of the release's fiducial grid, so
// refining the evaluation grid does not move them. No file-scope state.
void peakaverage_rept(
    int n,                // number of log-spaced samples
    const double* k,      // input wavenumbers [n] in h/Mpc
    const double* power,  // linear power [n] in (Mpc/h)^3
    double h,             // H0 in units of 100 km/s/Mpc
    double omega_cb,      // cold matter and baryon density fraction
    double omega_b,       // baryon density fraction
    double ns,            // primordial spectral index
    double rdrag_mpc,     // drag sound horizon in Mpc
    double* smooth        // no-wiggle power [n] in (Mpc/h)^3
  );

// Evaluate P at nout >= 1 positive targets kout. Inside the n >= 3
// increasing nodes k, use a natural cubic spline of P versus ln k.
// Outside, continue with the power law whose log slope d ln P / d ln k
// matches the spline at that end. k, kout in h/Mpc; p > 0 at both ends.
void continue_rept_power(
    int n,               // number of input nodes
    const double* k,     // input wavenumbers [n] in h/Mpc
    const double* p,     // input linear power [n] in (Mpc/h)^3
    int nout,            // number of requested nodes
    const double* kout,  // target wavenumbers [nout] in h/Mpc
    double* out          // continued power [nout] in (Mpc/h)^3
  );

// Return the rms of a linear field in spheres of radius R = 8 Mpc/h:
// sigma_8 for the cold matter power; the interface stores the value for
// the velocity-divergence power as fsigma8. power = [n] samples in
// (Mpc/h)^3 on n >= 4 log-spaced k from 1e-7 to 100 h/Mpc.
//
// Side effects: keeps FFTW plans and weights in file-scope state, rebuilt
// when n changes; reset_rept_sigma8 frees them. Call both serially.
double sigma8_rept(
    int n,               // number of log-spaced samples
    const double* power  // linear input spectrum [n] in (Mpc/h)^3
  );
void reset_rept_sigma8(void);

// Compute the one-loop velocity-moment tables at the anchor redshift,
// once from the full and once from the smooth (no-wiggle) linear power.
// Four rows contain a linear (tree) piece; it is subtracted with the
// caller's linear power at kout, so the tables hold loop terms only.
//
// Each output table is [31][nk]. The 31 rows form seven moment families
// (enum names from rept.c):
//
//   DENSITY   rows  0-6    density P_delta
//   VELOCITY  rows  7-13   mean pairwise velocity V
//   DISP0     rows 14-18   velocity dispersion, isotropic part S_0
//   DISP2     rows 19-23   velocity dispersion, quadrupole part S_2
//   THIRD1    rows 24-25   third velocity moment, mu^1 part G_1
//   THIRD3    rows 26-27   third velocity moment, mu^3 part G_3
//   FOURTH    rows 28-30   fourth velocity moment, mu^0, mu^2, mu^4 parts
//
// Within a family, consecutive rows multiply these bias coefficients:
//
//   density      b1^2, b1 b2, b1 bs, b2^2, b2 bs, bs^2, b1 b3
//   velocity     b1, b1^2, b2, b1 b2, bs, b1 bs, b3
//   dispersion   1, b1, b1^2, b2, bs     (same for S_0 and S_2)
//   third        1, b1                   (same for G_1 and G_3)
//   fourth       1                       (three angular parts)
//
// sigma2_bao is the BAO damping variance Sigma^2. X and Y are the
// isotropic and radial parts of the covariance of the relative
// displacement of two points rbao apart, from the smooth spectrum.
//
// Every kout must be increasing and lie in [kmin, k_last], where k_last
// is a few nodes below kmax (the FFTLog grid shifts of rept.c). rbao must
// lie in [1/kmax, 1/kmin].
//
// Side effects: FFT plans, grids and aligned scratch rows persist in
// file-scope state and are rebuilt when n, kmin, kmax or the OpenMP
// thread count change; reset_pt_rept frees them. Every call refills all
// physics rows. Call compute and reset serially.
void pt_rept_moments(
    int n,                         // number of uniformly spaced ln(k) samples
    double kmin,                   // first input k [h/Mpc]
    double kmax,                   // last input k [h/Mpc]
    const double* p_full,          // nonnegative full input power [n]
    const double* p_smooth,        // nonnegative smooth input power [n]
    int nk,                        // number of requested moment-table nodes
    const double* kout,            // increasing output k [nk], in h/Mpc
    const double* plin_full_out,   // full linear power evaluated at kout
    const double* plin_smooth_out, // smooth linear power evaluated at kout
    double cutoff,                 // exp[-(k/cutoff)^2] regulator scale [h/Mpc]
    double rbao,                   // BAO separation at the anchor [Mpc/h]
    double* out_full,              // full loop-only moments [31][nk]
    double* out_smooth,            // smooth loop-only moments [31][nk]
    double* sigma2_bao             // X(rbao) + Y(rbao)/3 [(Mpc/h)^2]
);

// Release FFTW plans, aligned scratch and the saved FFT geometry.
void reset_pt_rept(void);

// Not-a-knot cubic on n >= 4 strictly increasing x nodes: the third
// derivative is continuous at the second and the second-to-last node.
// The nout >= 1 targets xout must be sorted since the cell search moves
// only forward. Targets outside the nodes extend the end cubic.
void interpolate_rept_spline(
    int n,               // number of spline knots
    const double* x,     // increasing knot coordinates [n]
    const double* y,     // sampled values at the knots [n]
    int nout,            // number of requested values
    const double* xout,  // ordered query coordinates [nout]
    double* out          // interpolated values [nout]
  );

// Project one tracer's redshift-space galaxy power onto the Legendre
// multipoles l = 0, 2, 4, one basis column per bias or nuisance
// coefficient, in the Eulerian REPT convention of the release.
//
// Inputs: the two [31][nk] anchor tables of pt_rept_moments (same seven
// families and row order), loop terms only: the k column, counterterms
// and linear terms of the upstream EPT tables are left out. "Full"
// includes the BAO wiggles; "smooth" uses the no-wiggle power.
//
// growth_rate is f(k,z) = sqrt(P_theta/P_cb): theta is the velocity
// divergence and cb the cold dark matter plus baryons. The angular
// integral reads it at true k. growth_squared = D^2 scales the anchor
// moments by D^4 and the BAO variance by D^2. pcb and pnw are already
// at the tracer redshift. qparallel and qperp are the Alcock-Paczynski
// (AP) dilations along and across the line of sight.
//
// Output poles[3][19][nout]: multipole l = 0, 2, 4, then column j, then
// observed k. The galaxy multipole is sum_j c_j poles[l][j][k] with:
//
//   j  c_j          j  c_j          j  c_j
//   0  1            7  b1 bs       14  alpha_4
//   1  b1           8  b2 bs       15  alpha_6
//   2  b1^2         9  bs^2        16  sn_0
//   3  b2          10  b3          17  sn_2
//   4  b1 b2       11  b1 b3       18  sn_4
//   5  b2^2        12  alpha_0
//   6  bs          13  alpha_2
//
// b1, b2, bs and b3 are the linear, quadratic, tidal and cubic Eulerian
// biases. alpha_0..alpha_6 are counterterms of the effective field
// theory (EFT): they multiply k^2 P_ct mu^0..mu^6, with P_ct the
// BAO-damped linear power. sn_0, sn_2, sn_4 are stochastic terms: they
// multiply 1, k^2 mu^2 and k^4 mu^4.
//
// Cache invalidation:
// The caller owns the cosmology-dependent inputs. This routine retains no
// tables between calls.
void multipoles_rept(
  int nk,                      // number of true-k nodes, at least four
  const double* k,             // positive increasing intrinsic k grid [nk]
  const double* loop_full,     // unresummed full anchor moments [31][nk]
  const double* loop_smooth,   // unresummed smooth anchor moments [31][nk]
  const double* pcb,           // linear cold-matter power at tracer z [nk]
  const double* pnw,           // smooth part of that same power [nk]
  const double* growth_rate,   // sqrt(P_theta_cb/P_cb) on the true k grid
  double growth_squared,       // P_cb(1,z)/P_cb(1,z_anchor), k=1 h/Mpc
  double sigma2_bao,           // anchor X(110)+Y(110)/3, in (Mpc/h)^2
  double qparallel,            // line-of-sight AP dilation
  double qperp,                // transverse AP dilation
  int nmu,                     // nodes on one hemisphere of the 2*nmu rule
  int nout,                    // number of observed output nodes
  const double* kout,          // positive increasing observed k grid [nout]
  double* poles                // caller-owned [3][19][nout]
);

// Same as multipoles_rept on a k table with AP margins: project on the
// observed core k[first .. first + nproject - 1] and read the whole table
// k[0 .. nk-1] where the AP remapping moves a mode outside that core.
void multipoles_rept_grid(
    int nk,                     // number of true-k nodes, at least four
    const double* k,            // positive increasing intrinsic k grid [nk]
    const double* loop_full,    // unresummed full anchor moments [31][nk]
    const double* loop_smooth,  // unresummed smooth anchor moments [31][nk]
    const double* pcb,          // linear cold-matter power at tracer z [nk]
    const double* pnw,          // smooth part of that same power [nk]
    const double* growth_rate,  // sqrt(P_theta_cb/P_cb) on the true k grid
    double growth_squared,      // P_cb(1,z)/P_cb(1,z_anchor), k=1 h/Mpc
    double sigma2_bao,          // anchor X(110)+Y(110)/3, in (Mpc/h)^2
    double qparallel,           // line-of-sight AP dilation
    double qperp,               // transverse AP dilation
    int nmu,                    // nodes on one hemisphere of the 2*nmu rule
    int nout,                   // number of observed output nodes
    const double* kout,         // positive increasing observed k grid [nout]
    double* poles,              // caller-owned [3][19][nout]
    int first,                  // original observed core starts at k[first]
    int nproject                // number of unextended observed core nodes
  );

#ifdef __cplusplus
}
#endif
#endif
