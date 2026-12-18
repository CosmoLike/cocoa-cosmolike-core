// Redshift-space moment expansion of Chen, Vlah and White, in the released
// DESI REPT basis. The upstream license accompanies these kernels.
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "cosmolike/basics.h"
#include "log.c/src/log.h"
#include "multipoles_pk.h"
#include "scratch_pk.h"

// Starting rows of the moment families in each packed [31][nk] anchor table.
enum {
  DENSITY = 0,
  VELOCITY = 7,
  DISP0 = 14,
  DISP2 = 19,
  THIRD1 = 24,
  THIRD3 = 26,
  FOURTH = 28
};

// Columns select the density, first, second and third velocity moments.
// A positive index is one-based within its family. Zero omits the term.
// Both dispersions use the same index, as do both third moments.
// Only the bias-independent power contains the fourth moment.
static const int moment_indices[12][4] = {
  {0, 0, 1, 1},  // 1
  {0, 1, 2, 2},  // b1
  {1, 2, 3, 0},  // b1 squared
  {0, 3, 4, 0},  // b2
  {2, 4, 0, 0},  // b1 b2
  {4, 0, 0, 0},  // b2 squared
  {0, 5, 5, 0},  // bs
  {3, 6, 0, 0},  // b1 bs
  {5, 0, 0, 0},  // b2 bs
  {6, 0, 0, 0},  // bs squared
  {0, 7, 0, 0},  // b3
  {7, 0, 0, 0}   // b1 b3
};

// The release splines in linear wavenumber using not-a-knot end conditions.
// Eliminate the endpoint curvatures and factor the shared tridiagonal system
// once on the irregular k axis. Each angle, physical column and final survey
// interpolation then uses that same geometry.
static void factor_spline_pk(
  const int count,
  const double* k,
  double** factor
)
{
  for (int index=1; index<count-1; index++) {
    const double left = k[index] - k[index-1];
    const double right = k[index+1] - k[index];
    double lower = left;
    double diagonal = 2.0*(left+right);
    double upper = right;
    if (index == 1) {
      diagonal += left*(left+right)/right;
      upper -= left*left/right;
    }
    if (index == count-2) {
      diagonal += right*(left+right)/left;
      lower -= right*right/left;
    }
    double multiplier = 0.0;
    if (index > 1) {
      multiplier = lower*factor[1][index-1];
      diagonal -= multiplier*factor[2][index-1];
    }
    factor[0][index] = multiplier;
    factor[1][index] = 1.0/diagonal;
    factor[2][index] = upper;
  }
}

static void spline_curvature_pk(
  const int count,
  const double* k,
  const double* value,
  double** factor,
  double* curve
)
{
  double previous_slope = (value[1]-value[0])/(k[1]-k[0]);
  curve[0] = 0.0;
  for (int index=1; index<count-1; index++) {
    const double slope = (value[index+1]-value[index])/(k[index+1]-k[index]);
    curve[index] = 6.0*(slope-previous_slope) - factor[0][index]*curve[index-1];
    previous_slope = slope;
  }
  curve[count-1] = 0.0;
  for (int index=count-2; index>=1; index--) {
    curve[index] = (curve[index]-factor[2][index]*curve[index+1])
                 * factor[1][index];
  }
  curve[0] = curve[1] + (k[1]-k[0])/(k[2]-k[1])*(curve[1]-curve[2]);
  curve[count-1] = curve[count-2]
    + (k[count-1]-k[count-2])/(k[count-2]-k[count-3])
    * (curve[count-2]-curve[count-3]);
}

// Both observed grids increase. A single pass finds all interpolation cells.
// Holding the edge cell extends its cubic through the short AP extrapolation.
static void spline_map_pk(
  const int count,
  const double* k,
  const int nout,
  const double* kout,
  const double scale,
  int* cell,
  double** weights
)
{
  int lower = 0;
  for (int out=0; out<nout; out++) {
    const double target = kout[out]*scale;
    while (lower < count-2 && k[lower+1] < target) {
      lower++;
    }
    const double width = k[lower+1] - k[lower];
    const double right = (target-k[lower])/width;
    const double left = 1.0-right;
    cell[out] = lower;
    weights[0][out] = left;
    weights[1][out] = right;
    weights[2][out] = left*(left*left-1.0)*width*width/6.0;
    weights[3][out] = right*(right*right-1.0)*width*width/6.0;
  }
}

static inline double sample_spline_pk(
  const double* value,
  const double* curve,
  const int* cell,
  double** weights,
  const int out
)
{
  const int lower = cell[out];
  return weights[0][out]*value[lower] + weights[1][out]*value[lower+1]
       + weights[2][out]*curve[lower] + weights[3][out]*curve[lower+1];
}

// Cubic interpolation shared by the BAO filter and projection. The caller
// supplies strictly increasing source nodes and sorted targets. Extending
// the endpoint polynomial reproduces the release's extrapolating cubic.
void interpolate_rept_spline(int n, const double* x, const double* y,
                             int nout, const double* xout, double* out)
{
  if (n < 4 || nout < 1 || !x || !y || !xout || !out) {
    log_fatal("interpolate_rept_spline: invalid buffers or grid dimensions");
    exit(EXIT_FAILURE);
  }

  double* factor[3];
  pk_scratch_rows(factor, 3, n);
  double* curve = malloc1d(n);
  double* weights[4];
  pk_scratch_rows(weights, 4, nout);
  int* cell = malloc1d_int(nout);
  factor_spline_pk(n, x, factor);
  spline_curvature_pk(n, x, y, factor, curve);
  spline_map_pk(n, x, nout, xout, 1., cell, weights);
  for (int i = 0; i < nout; i++) {
    out[i] = sample_spline_pk(y, curve, cell, weights, i);
  }
  free(cell);
  free(weights[0]);
  free(curve);
  free(factor[0]);
}

void multipoles_rept_grid(
  const int nk,
  const double* k,
  const double* loop_full,
  const double* loop_smooth,
  const double* pcb,
  const double* pnw,
  const double* growth_rate,
  const double growth_squared,
  const double sigma2_bao,
  const double qparallel,
  const double qperp,
  const int nmu,
  const int nout,
  const double* kout,
  double* poles,
  const int first,
  const int nproject
)
{
  if (nproject < 4 || nproject > nk || first < 0 || first > nk - nproject
      || nk < 4 || nout < 1 || nmu < 1 || nmu > 4096 || k == NULL || kout == NULL
      || loop_full == NULL || loop_smooth == NULL || pcb == NULL || pnw == NULL
      || growth_rate == NULL || poles == NULL
      || !isfinite(growth_squared) || growth_squared <= 0
      || !isfinite(sigma2_bao) || sigma2_bao < 0
      || !isfinite(qparallel) || qparallel <= 0
      || !isfinite(qperp) || qperp <= 0) {
    log_fatal("multipoles_rept: invalid grids, moment buffers, growth, "
              "displacement or AP dilations");
    exit(EXIT_FAILURE);
  }
  for (int index=0; index<nk; index++) {
    if (!isfinite(k[index]) || k[index] <= 0
        || (index > 0 && k[index] <= k[index-1])
        || !isfinite(pcb[index]) || pcb[index] <= 0
        || !isfinite(pnw[index]) || pnw[index] <= 0
        || !isfinite(growth_rate[index]) || growth_rate[index] < 0) {
      log_fatal("multipoles_rept: invalid wavenumber, cb power or "
                "velocity factor at index %d", index);
      exit(EXIT_FAILURE);
    }
  }
  for (int row=0; row<REPT_LOOP_MOMENTS; row++) {
    for (int index=0; index<nk; index++) {
      const size_t address = (size_t)row*nk+index;
      if (!isfinite(loop_full[address]) || !isfinite(loop_smooth[address])) {
        log_fatal("multipoles_rept: nonfinite full or smooth anchor moment "
                  "at row %d k-index %d", row, index);
        exit(EXIT_FAILURE);
      }
    }
  }
  for (int out=0; out<nout; out++) {
    if (!isfinite(kout[out]) || kout[out] <= 0
        || (out > 0 && kout[out] <= kout[out-1])) {
      log_fatal("multipoles_rept: output wavenumbers must be positive and "
                "increasing at index %d", out);
      exit(EXIT_FAILURE);
    }
  }

  const double* kproject = k + first;
  double* factor[3];
  pk_scratch_rows(factor, 3, nk);
  factor_spline_pk(nk, k, factor);
  double* directions[2];
  pk_scratch_rows(directions, 2, nmu);
  gsl_integration_glfixed_table* rule = malloc_gslint_glfixed(2*nmu);
  for (int angle=0; angle<nmu; angle++) {
    gsl_integration_glfixed_point(-1.0, 1.0, angle, &directions[0][angle],
                                  &directions[1][angle], rule);
  }
  gsl_integration_glfixed_table_free(rule);

  // Only the projected rows survive the angle loop. Each thread reuses
  // its own intrinsic columns and spline cells for successive angles.
#ifdef _OPENMP
  const int workers = omp_get_max_threads();
#else
  const int workers = 1;
#endif
  const size_t stride = pk_scratch_stride((size_t)nk, sizeof(double));
  const size_t project_stride = pk_scratch_stride(nproject, sizeof(double));
  const size_t cell_stride = pk_scratch_stride(nproject, sizeof(int));
  double* observed = malloc1d_generic((size_t)nmu * REPT_POWER_COLUMNS,
                                      project_stride * sizeof(double));
  double* angle_work = malloc1d_generic(
      (size_t)workers * (REPT_POWER_COLUMNS + 5), stride * sizeof(double));
  int* angle_cell = malloc1d_generic((size_t)workers, cell_stride * sizeof(int));
  double* legendre[REPT_MULTIPOLES];
  pk_scratch_rows(legendre, REPT_MULTIPOLES, nmu);
  const double ratio = qparallel/qperp;
  const double volume = qparallel*qperp*qperp;
  const double growth_fourth = growth_squared*growth_squared;

  for (int angle=0; angle<nmu; angle++) {
    const double muobs = directions[0][angle];
    const double muobs2 = muobs*muobs;
    // Each even multipole receives both hemispheres. The factor 2
    // cancels the 1/2 in (2 ell+1)/2. AP divides the power by volume.
    const double weight = directions[1][angle]/volume;
    legendre[0][angle] = weight;
    legendre[1][angle] = 2.5*(3.0*muobs2-1.0)*weight;
    legendre[2][angle] = 9.0/8.0*(35.0*muobs2*muobs2-30.0*muobs2+3.0)*weight;
  }

  #pragma omp parallel for schedule(static)
  for (int angle=0; angle<nmu; angle++) {
    // The quadrature integrates observed angles. AP gives the true angle
    // and scales the true k queried by the redshift-space spectrum.
    const double muobs = directions[0][angle];
    const double muobs2 = muobs*muobs;
    const double stretch = sqrt(1.0+muobs2*(1.0/(ratio*ratio)-1.0));
    const double mu = muobs/(ratio*stretch);
    const double mu2 = mu*mu;
    const double mu4 = mu2*mu2;
#ifdef _OPENMP
    const int worker = omp_get_thread_num();
#else
    const int worker = 0;
#endif
    double* intrinsic[REPT_POWER_COLUMNS+5];
    for (int col = 0; col < REPT_POWER_COLUMNS+5; col++) {
      intrinsic[col] = angle_work
                       + ((size_t)worker*(REPT_POWER_COLUMNS+5)+col)*stride;
    }
    int* cell = angle_cell + (size_t)worker*cell_stride;
    // Four spline weights per k, followed by one curvature workspace.
    double** weights = intrinsic+REPT_POWER_COLUMNS;
    double* curve = weights[4];
    spline_map_pk(nk, k, nproject, kproject, stretch/qperp, cell, weights);
    for (int index=0; index<nk; index++) {
      const double rate = growth_rate[index];
      const double kk = k[index]*k[index];
      const double vk = rate*k[index];
      const double vk2 = vk*vk;
      const double vk3 = vk2*vk;
      // The BAO exponent includes the line-of-sight velocity displacement.
      const double argument = 0.5*kk*growth_squared*sigma2_bao
                            * (1.0+rate*(2.0+rate)*mu2);
      const double damp = exp(-argument);
      const double damped_wiggle = damp*(pcb[index]-pnw[index]);
      const double damped_linear = pnw[index]+damped_wiggle;
      // The added term cancels the part of tree-level damping already
      // included in the one-loop expansion. Counterterms use damped_linear.
      const double tree = damped_linear+argument*damped_wiggle;
      double moment[REPT_LOOP_MOMENTS];
      for (int row=0; row<REPT_LOOP_MOMENTS; row++) {
        const size_t address = (size_t)row*nk+index;
        moment[row] = loop_smooth[address]
                    + damp*(loop_full[address]-loop_smooth[address]);
      }
      for (int col=0; col<12; col++) {
        const int* selectors = moment_indices[col];
        double power = 0.0;
        if (selectors[0]) {
          power += moment[DENSITY+selectors[0]-1];
        }
        if (selectors[1]) {
          power -= vk*mu2*moment[VELOCITY+selectors[1]-1];
        }
        if (selectors[2]) {
          const int component = selectors[2]-1;
          power -= 0.5*vk2*mu2*(moment[DISP0+component]
            + 0.5*(3.0*mu2-1.0)*moment[DISP2+component]);
        }
        if (selectors[3]) {
          const int component = selectors[3]-1;
          power += vk3*mu4/6.0
                 * (moment[THIRD1+component]+mu2*moment[THIRD3+component]);
        }
        intrinsic[col][index] = growth_fourth*power;
      }
      intrinsic[0][index] += growth_fourth*vk2*vk2*mu4/24.0
        *(moment[FOURTH]+mu2*moment[FOURTH+1]+mu4*moment[FOURTH+2]);
      // (b1 + f mu^2)^2 distributes the tree across these three columns.
      intrinsic[0][index] += rate*rate*mu4*tree;
      intrinsic[1][index] += 2.0*rate*mu2*tree;
      intrinsic[2][index] += tree;
      const double counter = kk*damped_linear;
      intrinsic[12][index] = counter;
      intrinsic[13][index] = counter*mu2;
      intrinsic[14][index] = counter*mu4;
      intrinsic[15][index] = counter*mu4*mu2;
      intrinsic[16][index] = 1.0;
      intrinsic[17][index] = kk*mu2;
      intrinsic[18][index] = kk*kk*mu4;
    }
    for (int col=0; col<REPT_POWER_COLUMNS; col++) {
      const double* restrict angular = intrinsic[col];
      double* restrict remapped = observed
        + ((size_t)angle*REPT_POWER_COLUMNS+col)*project_stride;
      spline_curvature_pk(nk, k, angular, factor, curve);
      for (int out=0; out<nproject; out++) {
        remapped[out] = sample_spline_pk(angular, curve, cell, weights, out);
      }
    }
  }
  free(angle_cell);
  free(angle_work);

  int* cell = malloc1d_int(nout);
  double* weights[4];
  pk_scratch_rows(weights, 4, nout);
  // After summing the observed angular multipoles on the native k grid,
  // the release interpolates each of them onto the survey window grid.
  if (nproject != nk) {
    factor_spline_pk(nproject, kproject, factor);
  }
  spline_map_pk(nproject, kproject, nout, kout, 1.0, cell, weights);
  // One projected sum and one curvature recurrence per active worker.
  double* work = malloc1d_generic((size_t)workers * 2,
                                  project_stride * sizeof(double));
  #pragma omp parallel for collapse(2) schedule(static)
  for (int ell=0; ell<REPT_MULTIPOLES; ell++) {
    for (int col=0; col<REPT_POWER_COLUMNS; col++) {
#ifdef _OPENMP
      const int worker = omp_get_thread_num();
#else
      const int worker = 0;
#endif
      double* projected = work + (size_t)worker * 2 * project_stride;
      double* curve = projected + project_stride;
      memset(projected, 0, (size_t)nproject * sizeof(double));
      for (int angle=0; angle<nmu; angle++) {
        const double* restrict remapped = observed
          + ((size_t)angle*REPT_POWER_COLUMNS+col)*project_stride;
        const double weight = legendre[ell][angle];
        for (int index=0; index<nproject; index++) {
          projected[index] += weight*remapped[index];
        }
      }
      spline_curvature_pk(nproject, kproject, projected, factor, curve);
      double* restrict output = poles+((size_t)ell*REPT_POWER_COLUMNS+col)*nout;
      for (int out=0; out<nout; out++) {
        output[out] = sample_spline_pk(projected, curve, cell, weights, out);
        if (!isfinite(output[out])) {
          log_fatal("multipoles_rept: nonfinite ell=%d column=%d at k=%g, "
                    "qparallel=%g qperp=%g",
                    2*ell, col, kout[out], qparallel, qperp);
          exit(EXIT_FAILURE);
        }
      }
    }
  }
  free(work);
  free(weights[0]);
  free(cell);
  free(legendre[0]);
  free(observed);
  free(directions[0]);
  free(factor[0]);
}

// The raw-table API replays the original release on caller-supplied nodes.
void multipoles_rept(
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
  double* poles
)
{
  multipoles_rept_grid(nk, k, loop_full, loop_smooth, pcb, pnw, growth_rate,
                       growth_squared, sigma2_bao, qparallel, qperp, nmu,
                       nout, kout, poles, 0, nk);
}
