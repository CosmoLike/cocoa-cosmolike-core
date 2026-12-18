#ifndef COSMOLIKE_MULTIPOLES_PK_H
#define COSMOLIKE_MULTIPOLES_PK_H

#ifdef __cplusplus
extern "C" {
#endif

enum {
  REPT_LOOP_MOMENTS = 31,
  REPT_POWER_COLUMNS = 19,
  REPT_MULTIPOLES = 3
};

// Not-a-knot cubic on n >= 4 strictly increasing x nodes. The nout >= 1
// targets xout must be sorted since the cell search moves only forward.
void interpolate_rept_spline(int n, const double* x, const double* y,
                             int nout, const double* xout, double* out);

// Project one tracer's redshift-space power in the DESI Eulerian convention.
// Each [31][nk] anchor table holds the loop-only moments with k contiguous:
// density(7), velocity(7), dispersion monopole(5), dispersion quadrupole(5),
// third-moment dipole(2), third-moment octopole(2), fourth moment(3).
// Keep the upstream Eulerian perturbation theory column order, omitting k,
// counterterm columns and the linear contributions. Full includes the wiggles.
// All k axes use h/Mpc, P uses (Mpc/h)^3. Output [3][19][nout] holds the
// observed monopole, quadrupole and hexadecapole by raw coefficient in order
// 1,b1,b1²,b2,b1*b2,b2²,bs,b1*bs,b2*bs,bs²,b3,b1*b3,alpha0/2/4/6,sn0/2/4.
// growth_rate is f(k,z), the square root of the velocity-divergence to
// density power ratio for cold dark matter and baryons. The angle integral
// samples it at true k. growth_squared sets the time evolution of the
// anchor moments and BAO displacements. pcb and pnw already include the
// growth to the tracer redshift.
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

// Project on the retained observed subgrid k[first:first+nproject], using
// the complete intrinsic table for the AP remapping at each angle.
void multipoles_rept_grid(
  int nk,
  const double* k,
  const double* loop_full,
  const double* loop_smooth,
  const double* pcb,
  const double* pnw,
  const double* growth_rate,
  double growth_squared,
  double sigma2_bao,
  double qparallel,
  double qperp,
  int nmu,
  int nout,
  const double* kout,
  double* poles,
  int first,          // original observed core starts at k[first]
  int nproject        // number of unextended observed core nodes
);

#ifdef __cplusplus
}
#endif
#endif
