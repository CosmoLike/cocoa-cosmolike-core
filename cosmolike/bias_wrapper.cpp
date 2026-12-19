#include <carma.h>
#include <armadillo>
#include <cmath>
#include <cstdlib>
#define SPDLOG_ACTIVE_LEVEL SPDLOG_LEVEL_DEBUG
#include <spdlog/spdlog.h>
#include <pybind11/pybind11.h>
#include <pybind11/pytypes.h>
#include "cosmolike/basics_interface.hpp"
#include "cosmolike/basics.h"
#include "cosmolike/cosmo3D.h"
#include "cosmolike/pt_cfastpt.h"
#include "cosmolike/structs.h"
#include "cosmolike/bias_wrapper.hpp"

namespace py = pybind11;
namespace cosmolike_interface
{
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ONE-LOOP BIAS TEMPLATES FROM pt_cfastpt.c
//
// These are not part of the halo model. They are the perturbative
// one-loop templates that the nonlinear galaxy-bias model of cosmo2D.c
// reads, 3D spectra in the code units of p_lin_cpp and Pdelta_cpp
// (cosmo3D_wrapper.cpp).
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// The one-loop galaxy-bias templates of C-FAST-PT at many k, one a.
//
// Calls FPT_bias_tables (pt_cfastpt.c). It builds the tables for the
// cosmology the setters of cosmo3D_interface.cpp installed last, or
// keeps them when they are current; with nuisance.IA_code = 1 they are
// the Python FAST-PT tables that set_bias_PS installed.
//
// The tables are then read the way the Limber gg integrand of cosmo2D.c
// reads them: linear interpolation in ln k, zero outside the table's k
// range, and the factor D(a)^4, because the tables hold the templates
// at a = 1.
//
// Side effects: only that possible refill of the global FPTbias.tab;
// the returned arrays are copies of the likelihood's own tables.
//
// The names follow pt_cfastpt.c: d1 is the density, d2 its square, s2
// the squared tidal field and p3 the third-order operator of b3.
// P_d1p3 comes from a fixed table that does not change with cosmology.
//
// sigma4 sets the low-k plateaus of the quadratic templates: it is half
// of P_d2d2 at the first table node.
//
// The likelihood subtracts 2, 4/3 and 8/9 times sigma4 from P_d2d2,
// P_d2s2 and P_s2s2, so the one-loop terms add no constant power on large
// scales. The templates returned here are the unsubtracted ones, and the
// caller decides.
//
// Parameters:
//   k - wavenumbers in (c/H0)^-1; an empty array or any k(i) <= 0 aborts
//   a - scale factor; outside 0 < a <= 1 aborts
//
// Returns:
//   dict with the numpy arrays "P_d1d2", "P_d2d2", "P_d1s2", "P_d2s2",
//   "P_s2s2" and "P_d1p3" (same length and order as k) and the float
//   "sigma4", all in (c/H0)^3 at scale factor a
// ---------------------------------------------------------------------------
py::dict FPT_bias_templates_cpp(
    const arma::Col<double> k,   // wavenumbers in (c/H0)^-1
    const double a               // scale factor
  )
{
  // validation: positive wavenumbers and 0 < a <= 1
  if (k.is_empty() || !k.is_finite() || k.min() <= 0.0) {
    spdlog::critical("FPT_bias_templates_cpp requires finite positive k");
    exit(1);
  }
  if (NULL == cosmology.G ||
      (0 == nuisance.IA_code && NULL == cosmology.lnPL)) {
    spdlog::critical(
        "FPT_bias_templates_cpp needs growth and a linear power input");
    exit(1);
  }
  if (!(a > 0.0 && a <= 1.0) || !std::isfinite(1.0/a)) {
    spdlog::critical("{}: a = {} outside 0 < a <= 1",
                     "FPT_bias_templates_cpp", a);
    exit(1);
  }
  FPT_bias_tables();

  // The ln k grid of the tables, as cosmo2D.c reads it: N nodes at
  // lnkmin + i*dlnk with dlnk = (lnkmax - lnkmin)/N, so the last node
  // sits one step below lnkmax (fpt_regrid's convention in pt_cfastpt.c);
  // between that node and lnkmax interpol1d holds the last value.
  const double lnkmin = log(FPTbias.krange[RANGE_MIN]);
  const double lnkmax = log(FPTbias.krange[RANGE_MAX]);
  const double dlnk = (lnkmax - lnkmin)/FPTbias.N;
  const double D = growfac(a);
  const double D4 = D*D*D*D;

  // Rows 0 to 5 of FPTbias.tab, in their order. One template per pass of
  // the t loop: each k(i) inside the table range is read by linear
  // interpolation in ln k and scaled to a by D(a)^4; outside it P stays 0.
  const char* names[6] = {"P_d1d2", "P_d2d2", "P_d1s2",
                          "P_d2s2", "P_s2s2", "P_d1p3"};
  py::dict res;
  for (int t=0; t<6; t++) {
    arma::Col<double> P(k.n_elem, arma::fill::zeros);
    for (arma::uword i=0; i<k.n_elem; i++) {
      const double lnk = log(k(i));
      if (lnk >= lnkmin && lnk <= lnkmax) {
        P(i) = D4*interpol1d(FPTbias.tab[t], FPTbias.N, lnkmin, lnkmax,
                             dlnk, lnk);
      }
    }
    // col_to_arr on a non-const Col hands P's data (copy = false) to a
    // heap Col owned by the returned numpy array, which frees it.
    res[names[t]] = carma::col_to_arr(P);
  }
  res["sigma4"] = D4*FPTbias.sigma4;
  return res;
}

}  // namespace cosmolike_interface
