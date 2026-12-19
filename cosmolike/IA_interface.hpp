#pragma once

#include <carma.h>
#include <armadillo>

namespace cosmolike_interface
{
// 0 = the init_IA_fastpt model, 1 = halo-model IA (Fortuna et al. 2021)
void init_include_halo_IA(
    const int include_halo_IA
  );

// IA model (IA_MODEL_NLA or IA_MODEL_TATT), redshift dependence (NO_IA,
// IA_NLA_LF, IA_REDSHIFT_BINNING or IA_REDSHIFT_EVOLUTION of IA.h) and
// FAST-PT code (0 = C-FAST-PT, 1 = Python FAST-PT through set_IA_PS)
void init_IA_fastpt(
    const int IA_MODEL,
    const int IA_REDSHIFT_EVOL,
    const int IA_code
  );

// Dimensionless IA amplitudes A1, A2 and b_TA: one per source bin, or the
// power-law parameters (layout in IA_interface.cpp)
void set_nuisance_IA(
    const arma::Col<double>& A1,
    const arma::Col<double>& A2,
    const arma::Col<double>& BTA
  );

} // namespace cosmolike_interface
