#ifndef COSMOLIKE_BIAS_WRAPPER_HPP
#define COSMOLIKE_BIAS_WRAPPER_HPP
#include <carma.h>
#include <armadillo>
#include <pybind11/pytypes.h>

namespace cosmolike_interface
{
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ONE-LOOP BIAS TEMPLATES FROM pt_cfastpt.c (not the halo model: the
// perturbative galaxy-bias model of cosmo2D.c reads them)
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// the C-FAST-PT templates P_d1d2, P_d2d2, P_d1s2, P_d2s2, P_s2s2, P_d1p3
// and sigma4 at many k, one a, read from the likelihood's own tables
pybind11::dict FPT_bias_templates_cpp(const arma::Col<double> k,
                                      const double a);

}  // namespace cosmolike_interface
#endif
