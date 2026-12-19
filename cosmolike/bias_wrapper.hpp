#ifndef COSMOLIKE_BIAS_WRAPPER_HPP
#define COSMOLIKE_BIAS_WRAPPER_HPP
#include <carma.h>
#include <armadillo>
#include <pybind11/pytypes.h>

namespace cosmolike_interface
{
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ONE-LOOP BIAS TEMPLATES FROM pt_cfastpt.c (not the halo model: the
// perturbative galaxy-bias model of cosmo2D.c reads them)
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// The C-FAST-PT templates P_d1d2, P_d2d2, P_d1s2, P_d2s2, P_s2s2, P_d1p3
// and sigma4 at many k and one scale factor a, read from the
// likelihood's own table FPTbias.tab.
//
// Units: k in (c/H0)^-1 and 0 < a <= 1; the templates and sigma4 are
// returned in (c/H0)^3, scaled from a = 1 to a by D(a)^4.
pybind11::dict FPT_bias_templates_cpp(
    const arma::Col<double> k, // wavenumbers [(c/H0)^-1]
    const double a             // scale factor, 0 < a <= 1
  );

}  // namespace cosmolike_interface
#endif
