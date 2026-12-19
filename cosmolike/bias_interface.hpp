#pragma once

#include <carma.h>
#include <armadillo>

namespace cosmolike_interface
{
void init_include_HOD_GX(
    const int include_HOD_GX
  );

void init_bias(arma::Col<double> bias_z_evol_model);

void set_nuisance_bias_fastpt(
    arma::Col<double> B1,
    arma::Col<double> B2,
    arma::Col<double> B_MAG,
    arma::Col<double> B3nl,
    arma::Col<double> BK
);

void set_nuisance_magnification_bias(
    arma::Col<double> B_MAG
  );

void set_nuisance_nonlinear_bias(
    arma::Col<double> B1,
    arma::Col<double> B2
  );

void set_nuisance_nonlinear_bias_tidal(
    arma::Col<double> B2,
    arma::Col<double> BS2
  );

void set_nuisance_bias_fastpt_tidal(
    arma::Col<double> B1,
    arma::Col<double> B2,
    arma::Col<double> BS2,
    arma::Col<double> B_MAG,
    arma::Col<double> B3nl,
    arma::Col<double> BK
  );

// per-bin redshift-space counterterm alpha_2, in h^-2 Mpc^2
void set_nuisance_bias_alpha2(
    arma::Col<double> A2
  );

// per-bin orientation-dependent selection A_sel, dimensionless
void set_nuisance_bias_selection(
    arma::Col<double> ASEL
  );

} // namespace cosmolike_interface
