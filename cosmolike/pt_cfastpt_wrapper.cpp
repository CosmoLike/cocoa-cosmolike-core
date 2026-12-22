#include <carma.h>
#include <armadillo>
#include <climits>
#include <cmath>
#include <cstdlib>
#define SPDLOG_ACTIVE_LEVEL SPDLOG_LEVEL_DEBUG
#include <spdlog/spdlog.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include "cosmolike/basics.h"
#include "cosmolike/bias_wrapper.hpp"
#include "cosmolike/cosmo3D.h"
#include "cosmolike/pt_cfastpt.h"
#include "cosmolike/pt_cfastpt_interface.hpp"
#include "cosmolike/pt_cfastpt_wrapper.hpp"
#include "cosmolike/structs.h"
#include "cosmolike/standalone_inputs.hpp"
#include "cosmolike/standalone_checks.hpp"

namespace py = pybind11;
namespace cosmolike_interface
{
namespace
{
// These names follow the FPTIA_*, FPTBIAS_* and FPTKAISER_* row enums
// in pt_cfastpt.h. The spectra precede k and P_lin in all three tables.
constexpr const char* ia_names[FPTIA_NROWS] = {
    "tt_E", "tt_B", "ta_dE1", "ta_dE2", "ta_0E0E", "ta_0B0B",
    "mix_A", "mix_B", "mix_DEE", "mix_DBB", "k", "P_lin"
  };
constexpr const char* bias_names[FPTBIAS_NROWS] = {
    "P_d1d2", "P_d2d2", "P_d1s2", "P_d2s2", "P_s2s2", "P_d1p3",
    "k", "P_lin"
  };
constexpr const char* kaiser_names[FPTKAISER_NROWS] = {
    "P22_dt", "P22_tt", "P13_d", "P13_t", "k", "P_lin"
  };

void require_linear_power(const char* caller)
{
  if (NULL == cosmology.lnPL) {
    spdlog::critical("{} requires an installed linear power spectrum",
                     caller);
    exit(1);
  }
}

double power_unit()
{
  const double c = cosmology.coverH0;
  return c*c*c;
}

// Copy the output rows into Python-owned arrays. pt_cfastpt.c uses
// dimensionless code units, whereas the Python FAST-PT producers use
// k / coverH0 and P * coverH0^3 (see pt_cfastpt_interface.cpp).
py::dict copy_table(
    const FPT& table,
    const char* const* names,
    const int nrows,
    const int k_row
  )
{
  py::dict result;
  for (int row=0; row<nrows; row++) {
    py::array_t<double> values(table.N);
    double* const data = values.mutable_data();
    const double scale = row == k_row ? 1.0/cosmology.coverH0 : power_unit();
    for (int i=0; i<table.N; i++) {
      data[i] = scale*table.tab[row][i];
    }
    result[names[row]] = values;
  }
  result["N"] = table.N;
  result["units_k"] = "h/Mpc";
  result["units_P"] = "(Mpc/h)^3";
  return result;
}
}  // namespace

// ---------------------------------------------------------------------------
// NATIVE FAST-PT TABLES
// ---------------------------------------------------------------------------

// A native rebuild can replace a Python-installed table and revoke its
// read permission. The caller must resend with set_IA_PS/set_bias_PS
// before using IA_code = 1 again. All returned rows are snapshots that
// outlive any subsequent table rebuild.
//
// When N_int differs from N, the spectra have been regridded, and P_lin
// has been evaluated directly at the output grid nodes.
py::dict get_cfastpt_IA_table_cpp()
{
  require_linear_power("get_cfastpt_IA_table_cpp");
  get_FPT_IA();
  py::dict result = copy_table(FPTIA, ia_names, FPTIA_NROWS, FPTIA_K);
  result["N_int"] = FPTIA.N_int;
  result["k_cutoff"] = FPTIA.k_cutoff/cosmology.coverH0;
  return result;
}

py::dict get_cfastpt_bias_table_cpp()
{
  require_linear_power("get_cfastpt_bias_table_cpp");
  get_FPT_bias();
  py::dict result = copy_table(FPTbias, bias_names, FPTBIAS_NROWS, FPTBIAS_K);
  result["N_int"] = FPTbias.N_int;
  result["k_cutoff"] = FPTbias.k_cutoff/cosmology.coverH0;
  result["sigma4"] = FPTbias.sigma4*power_unit();
  return result;
}

py::dict get_cfastpt_kaiser_table_cpp()
{
  require_linear_power("get_cfastpt_kaiser_table_cpp");
  get_FPT_kaiser();
  py::dict result = copy_table(FPTkaiser, kaiser_names, FPTKAISER_NROWS,
                               FPTKAISER_K);
  result["N_int"] = FPTkaiser.N_int;
  return result;
}

// ---------------------------------------------------------------------------
// The IA P13 radial kernels before the convolution tilt. The offsets are
// r = q/k = exp(-(i-Nk+1)*dlnk); delta_e2 = 224*r^3*(Z2(r)-10/21),
// and mix_b = r^3*(Z1(r)-29/315)/2, in the conventions of Blazek et al.
// (2019). The kernels' finite midpoint limits and far-tail expansions
// come directly from fpt_ia_kernels.
// ---------------------------------------------------------------------------
py::dict get_cfastpt_IA_kernels_cpp(
    const int Nk,
    const double dlnk
  )
{
  // Match the native helper's integer bound and log-span
  // preconditions before allocating the outputs.
  if (Nk < 2 || Nk > INT_MAX/3 || !std::isfinite(dlnk) ||
      dlnk <= 0.0 || 3.0/dlnk > Nk-1 || (Nk-1)*dlnk > 700.0) {
    spdlog::critical("get_cfastpt_IA_kernels_cpp: invalid log-k grid "
                     "(Nk = {}, dlnk = {})", Nk, dlnk);
    exit(1);
  }
  py::array_t<double> k_ratio(2*Nk-1);
  py::array_t<double> delta_e2(2*Nk-1);
  py::array_t<double> mix_b(2*Nk-1);
  fpt_ia_kernels(Nk, dlnk, k_ratio.mutable_data(), delta_e2.mutable_data(),
                 mix_b.mutable_data());

  py::dict result;
  result["k_ratio"] = k_ratio;
  result["delta_e2"] = delta_e2;
  result["mix_b"] = mix_b;
  return result;
}

// ---------------------------------------------------------------------------
// IA templates at a single scale factor, read from the active producer's
// table. Match the interpol1d convention in FPT_bias_templates_cpp for
// parity between the two diagnostics: linear interpolation in ln k,
// zero outside krange, and the last sample held over the final grid
// interval. The projected IA LERP paths in cosmo2D.c instead clamp that
// final interval to the penultimate sample.
// ---------------------------------------------------------------------------
py::dict FPT_IA_templates_cpp(
    const arma::Col<double> k,
    const double a
  )
{
  if (k.is_empty() || !k.is_finite() || k.min() <= 0.0) {
    spdlog::critical("FPT_IA_templates_cpp requires finite positive k");
    exit(1);
  }
  if (NULL == cosmology.G ||
      (0 == nuisance.IA_code && NULL == cosmology.lnPL)) {
    spdlog::critical(
        "FPT_IA_templates_cpp needs growth and a linear power input");
    exit(1);
  }
  if (!(a > 0.0 && a <= 1.0) || !std::isfinite(1.0/a)) {
    spdlog::critical("FPT_IA_templates_cpp: a = {} outside 0 < a <= 1", a);
    exit(1);
  }
  FPT_IA_tables();

  const double lnkmin = log(FPTIA.krange[RANGE_MIN]);
  const double lnkmax = log(FPTIA.krange[RANGE_MAX]);
  const double dlnk = (lnkmax - lnkmin)/FPTIA.N;
  const double D = growfac(a);
  const double D4 = D*D*D*D;

  py::dict result;
  for (int t=0; t<FPTIA_NSPECTRA; t++) {
    arma::Col<double> P(k.n_elem, arma::fill::zeros);
    for (arma::uword i=0; i<k.n_elem; i++) {
      const double lnk = log(k(i));
      if (lnk >= lnkmin && lnk <= lnkmax) {
        P(i) = D4*interpol1d(FPTIA.tab[t], FPTIA.N, lnkmin, lnkmax,
                             dlnk, lnk);
      }
    }
    result[ia_names[t]] = carma::col_to_arr(P);
  }
  return result;
}

// A notebook can request templates before installing the power tables.
static void check_fastpt_inputs(bool need_linear_power)
{
  standalone::accuracy();
  if (!(cosmology.coverH0 > 0.0) || !std::isfinite(cosmology.coverH0) ||
      Ntable.FPTboost < 0 || Ntable.FPT_refinement < 1 ||
      !valid_fpt_grid(Ntable.FPT_internal_accuracy_boost, Ntable.FPTboost,
                      Ntable.FPT_refinement)) {
    throw std::runtime_error("Initialize cosmology and the FAST-PT grid first");
  }
  if (need_linear_power &&
      (!cosmology.lnPL || Ntable.lnPL_nk < 2 || Ntable.lnPL_nz < 2)) {
    throw std::runtime_error("Install linear matter power first");
  }
}

// ---------------------------------------------------------------------------
// Shared pybind11 bindings, with the existing bias signature preserved.
// ---------------------------------------------------------------------------
void bind_pt_cfastpt(py::module_& module, bool interactive)
{
  // Notebook users may inspect these tables before constructing a model.
  // Catch setup errors here so a missing input cannot close their session.
  const auto snapshot = [interactive](auto read) {
    return [interactive, read]() {
      if (interactive) {
        check_fastpt_inputs(true);
      }
      return read();
    };
  };
  module.def("init_cfastpt_diagnostic_grid",
      [interactive](double fraction, int refinement, int boost) {
        if (interactive && (refinement < 1 || refinement > 16 || boost < 0 ||
            !valid_fpt_grid(fraction, boost, refinement))) {
          throw py::value_error("Invalid diagnostic FFT grid");
        }
        init_cfastpt_diagnostic_grid(fraction, refinement, boost);
      },
      "Set the FAST-PT diagnostic grid using a literal internal fraction, "
      "integer output refinement and integer output boost. The setup "
      "fraction is preserved for subsequent global boosts. Refinement "
      "persists until initial_setup or an explicit refinement change "
      "(init_fastpt_refinement(1) where available). DESI global boosts "
      "do not change its FAST-PT grid.",
      py::arg("internal_boost").none(false),
      py::arg("refinement").none(false).noconvert(),
      py::arg("fpt_boost").none(false).noconvert() = 0
    );
  module.def("get_cfastpt_IA_table",
      snapshot(&get_cfastpt_IA_table_cpp),
      "Native IA output table at a = 1, in h/Mpc and (Mpc/h)^3. "
      "Copies all ten spectra, k, P_lin and grid metadata. "
      "May replace an installed Python IA table; resend with set_IA_PS "
      "before using IA_code = 1 again."
    );
  module.def("get_cfastpt_bias_table",
      snapshot(&get_cfastpt_bias_table_cpp),
      "Native galaxy-bias output table at a = 1, in h/Mpc and (Mpc/h)^3. "
      "Copies all six raw templates, sigma4, k, P_lin and grid metadata. "
      "P_d1p3 is a fixed precomputed spectrum. May replace an installed "
      "Python bias table; resend with set_bias_PS before IA_code = 1."
    );
  module.def("get_cfastpt_kaiser_table",
      snapshot(&get_cfastpt_kaiser_table_cpp),
      "Native Kaiser output table at a = 1, in h/Mpc and (Mpc/h)^3."
    );
  module.def("get_cfastpt_IA_kernels",
      [interactive](int n, double dx) {
        if (interactive && (n < 2 || n > INT_MAX/3 || !(dx > 0.0) ||
            3.0/dx > n-1 || (n-1)*dx > 700.0)) {
          throw py::value_error("Invalid log-k grid for IA kernels");
        }
        return get_cfastpt_IA_kernels_cpp(n, dx);
      },
      "Raw IA P13 radial kernels delta_e2 and mix_b before the FFT tilt, "
      "on 2*Nk-1 offsets k_ratio = q/k.",
      py::arg("Nk").none(false).noconvert(),
      py::arg("dlnk").none(false)
    );
  const auto bind_templates = [&](const char* name, auto read, auto installed, const char* doc) {
    if (!interactive) {
      module.def(name, read, doc, py::arg("k").none(false), py::arg("a").none(false));
      return;
    }
    module.def(name, [read, installed](py::handle k, double a) {
      check_fastpt_inputs(!nuisance.IA_code);
      auto x = owned_column(k, "k");
      if (x.min() <= 0.0 || !(a > 0 && a <= 1) || !std::isfinite(1.0/a)) {
        throw py::value_error("Expected positive k and 0 < a <= 1");
      }
      if (!cosmology.G || (nuisance.IA_code && !installed())) {
        throw std::runtime_error("Install growth and the selected FAST-PT inputs first");
      }
      return read(std::move(x), a);
    }, doc, py::arg("k"), py::arg("a"));
  };
  bind_templates("FPT_IA_templates", &FPT_IA_templates_cpp,
      &is_FPT_IA_from_python,
      "Ten IA templates from the active backend at many k, one a; "
      "scaled by D(a)^4, k in (c/H0)^-1 and P in (c/H0)^3. "
      "Linear interpolation in ln k, zero outside the table range.");
  bind_templates("FPT_bias_templates", &FPT_bias_templates_cpp,
      &is_FPT_bias_from_python,
      "C-FAST-PT one-loop galaxy-bias templates the likelihood reads, at "
      "many k, one a: dict with P_d1d2, P_d2d2, P_d1s2, P_d2s2, P_s2s2, "
      "P_d1p3 (arrays like k) and sigma4, unsubtracted, scaled by D(a)^4; "
      "k in (c/H0)^-1, P in (c/H0)^3; zero outside the table k range");
}

}  // namespace cosmolike_interface
