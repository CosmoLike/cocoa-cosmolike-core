#pragma once

#include <carma.h>
#include <armadillo>

namespace cosmolike_interface
{
void init_ntable_halo_ia_lmax(const int halo_ia_lmax);

void init_include_halo_IA(
    const int include_halo_IA
  );

void init_IA_fastpt(
    const int IA_MODEL,
    const int IA_REDSHIFT_EVOL,
    const int IA_code
  );

void set_nuisance_IA(
    arma::Col<double> A1,
    arma::Col<double> A2,
    arma::Col<double> BTA
  );

} // namespace cosmolike_interface
