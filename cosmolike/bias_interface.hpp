#pragma once

#include <carma.h>
#include <armadillo>

namespace cosmolike_interface
{
// 0 = perturbative galaxy bias, 1 = halo-model (HOD) galaxy power
void init_include_HOD_GX(
    const int include_HOD_GX
  );

// Redshift-evolution model code of each bias row (B1_*, B2_*, ... of
// bias.h), passed as doubles and converted to int
void init_bias(arma::Col<double> bias_z_evol_model);

// Sampler update of every clustering bin: b1, b2 (bs2 derived from b1),
// b_mag, b3nl and bK; all dimensionless except bK, in (c/H0)^2
void set_nuisance_bias_fastpt(
    const arma::Col<double>& B1,
    const arma::Col<double>& B2,
    const arma::Col<double>& B_MAG,
    const arma::Col<double>& B3nl,
    const arma::Col<double>& BK
);

// per-bin magnification-bias coefficient, dimensionless
void set_nuisance_magnification_bias(
    const arma::Col<double>& B_MAG
  );

// per-bin b2, with bs2 = -(4/7)(b1 - 1) derived from the per-bin b1
void set_nuisance_nonlinear_bias(
    const arma::Col<double>& B1,
    const arma::Col<double>& B2
  );

// per-bin b2 and a free bs2 (no coevolution tie)
void set_nuisance_nonlinear_bias_tidal(
    const arma::Col<double>& B2,
    const arma::Col<double>& BS2
  );

// as set_nuisance_bias_fastpt, with bs2 passed in
void set_nuisance_bias_fastpt_tidal(
    const arma::Col<double>& B1,
    const arma::Col<double>& B2,
    const arma::Col<double>& BS2,
    const arma::Col<double>& B_MAG,
    const arma::Col<double>& B3nl,
    const arma::Col<double>& BK
  );

// per-bin redshift-space counterterm alpha_2, in h^-2 Mpc^2
void set_nuisance_bias_alpha2(
    const arma::Col<double>& A2
  );

// per-bin orientation-dependent selection A_sel, dimensionless
void set_nuisance_bias_selection(
    const arma::Col<double>& ASEL
  );

} // namespace cosmolike_interface
