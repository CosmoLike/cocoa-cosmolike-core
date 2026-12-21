#include "cosmolike/standalone_physics_bindings.hpp"
#include "cosmolike/standalone_inputs.hpp"
#include "cosmolike/standalone_checks.hpp"
#include "cosmolike/cosmo3D_wrapper.hpp"
#include "cosmolike/cosmo2D_wrapper.hpp"
#include "cosmolike/halo_model/halo_wrapper.hpp"
#include "cosmolike/redshift_spline_wrapper.hpp"
#include "cosmolike/baryons_wrapper.hpp"
#include <algorithm>

namespace py = pybind11;

namespace cosmolike_interface
{
namespace
{
bool is_scalar(py::handle value)
{
  const auto array = py::array::ensure(value);
  return array && array.ndim() == 0;
}

double scalar(py::handle value, const char* name)
{
  auto array = real_numeric_array(value, name);
  if (array.ndim() != 0) {
    throw py::type_error(std::string(name) + " must be a real scalar");
  }
  double result;
  std::memcpy(&result, array.data(), sizeof(result));
  standalone::finite(result, name);
  return result;
}

// Explicit 1D NumPy result, with an independent buffer.
py::array_t<double> array_result(const arma::Col<double>& values)
{
  py::array_t<double> result(values.n_elem);
  std::copy_n(values.memptr(), values.n_elem, result.mutable_data());
  return result;
}

template<class ScalarFunction, class VectorFunction>
py::object scalar_or_vector(py::handle input, const char* name,
                            ScalarFunction scalar_function,
                            VectorFunction vector_function)
{
  if (is_scalar(input)) {
    return py::float_(scalar_function(scalar(input, name)));
  }
  return array_result(vector_function(owned_column(input, name)));
}

template<class ScalarFunction, class VectorFunction>
void bind_one(py::module_& m, const char* name, const char* axis,
              const char* description, ScalarFunction sf, VectorFunction vf)
{
  m.def(name, [axis, sf, vf](py::handle x) {
    return scalar_or_vector(x, axis, sf, vf);
  }, py::arg(axis).none(false), description);
}

template<class ScalarFunction, class VectorFunction>
void bind_at_a(py::module_& m, const char* name, const char* axis,
               const char* description, ScalarFunction sf, VectorFunction vf)
{
  m.def(name, [axis, sf, vf](py::handle x, py::handle a_input) {
    const double a = scalar(a_input, "a");
    return scalar_or_vector(x, axis, [=](double y) { return sf(y, a); },
        [=](const arma::Col<double>& y) { return vf(y, a); });
  }, py::arg(axis).none(false), py::arg("a"), description);
}

template<class ScalarFunction, class VectorFunction>
void bind_at_bin(py::module_& m, const char* name, const char* axis,
                 const char* description, ScalarFunction sf, VectorFunction vf)
{
  m.def(name, [axis, sf, vf](py::handle x, int ni) {
    return scalar_or_vector(x, axis, [=](double y) { return sf(y, ni); },
        [=](const arma::Col<double>& y) { return vf(y, ni); });
  }, py::arg(axis).none(false), py::arg("ni").noconvert(), description);
}
}

void bind_standalone_physics(py::module_& m)
{
  using Column = const arma::Col<double>&;

  bind_one(m, "growfac", "a", "Linear growth factor D(a), dimensionless.",
      [](double a) { standalone::growth(); standalone::scale(a); return growfac_cpp(a); },
      growfac_vec_cpp);
  bind_at_a(m, "p_lin", "k", "Linear matter power. k in (c/H0)^-1, P in (c/H0)^3.",
      [](double k, double a) {
        standalone::linear_power();
        standalone::scale(a);
        standalone::wavenumber(k);
        return p_lin_cpp(k, a);
      }, p_lin_vec_cpp);
  bind_at_a(m, "Pdelta", "k", "Run-mode matter power. k in (c/H0)^-1, P in (c/H0)^3.",
      [](double k, double a) {
        standalone::power();
        standalone::scale(a);
        standalone::wavenumber(k);
        return Pdelta_cpp(k, a);
      }, Pdelta_vec_cpp);
  bind_one(m, "chi", "a", "Comoving distance in c/H0 units.",
      py::overload_cast<double>(&chi_cpp), py::overload_cast<Column>(&chi_cpp));
  bind_one(m, "a_chi", "chi", "Scale factor at comoving distance chi in c/H0 units.",
      py::overload_cast<double>(&a_chi_cpp), py::overload_cast<Column>(&a_chi_cpp));
  bind_one(m, "f_K", "chi", "Comoving angular diameter distance in c/H0 units.",
      py::overload_cast<double>(&f_K_cpp), py::overload_cast<Column>(&f_K_cpp));
  bind_one(m, "hoverh0", "a", "H(a)/H0.",
      py::overload_cast<double>(&hoverh0_cpp), py::overload_cast<Column>(&hoverh0_cpp));

  const auto variance_binding = [](py::handle M, py::handle a_input, int field) {
    const double a = scalar(a_input, "a");
    return scalar_or_vector(M, "M",
        [=](double x) { return sigma2_field_cpp(x, a, field); },
        [=](Column x) { return sigma2_field_cpp(x, a, field); });
  };
  for (const char* name : {"sigma2_field", "sigma2"}) {
    m.def(name, variance_binding, py::arg("M").none(false), py::arg("a") = 1.0,
        py::arg("field") = 0,
        "Top-hat variance, mass in M_sun/h, field 0 = matter, 1 = cb.");
  }
  bind_at_a(m, "sigma2_gauss", "R", "Gaussian-window variance, radius R in Mpc/h.",
      py::overload_cast<double, double>(&sigma2_gauss_cpp),
      py::overload_cast<Column, double>(&sigma2_gauss_cpp));
  m.def("bihalofit_background", [](py::handle a) {
    return bihalofit_background_cpp(scalar(a, "a"));
  }, py::arg("a"),
      "Return (R_NL in Mpc/h, n_eff, sigma8) at scale factor a.");

  m.def("get_binning_fourier_space", []() {
    if (!like.ell || like.Ncl <= 0) {
      throw std::runtime_error("Initialize Fourier binning first");
    }
    return array_result(get_binning_fourier_space());
  }, "Fourier bin centers.");
  m.def("C_gs_tomo", [](py::handle l) {
    auto values = C_gs_tomo_cpp(owned_column(l, "l"));
    return carma::cube_to_arr(values);
  }, py::arg("l"), "C_l^gs (ell, lens, source), including the non-Limber correction.");
  m.def("C_gg_cross_tomo", [](py::handle l) {
    auto values = C_gg_cross_tomo_cpp(owned_column(l, "l"));
    return carma::cube_to_arr(values);
  }, py::arg("l"), "C_l^gg (ell, lens, lens), autos and selected symmetric cross pairs.");

  bind_at_a(m, "hb1nu", "nu", "Linear halo bias at peak height nu.",
      py::overload_cast<double,double>(&hb1nu_cpp),
      py::overload_cast<Column,double>(&hb1nu_cpp));
  bind_at_a(m, "fnu", "nu", "Halo multiplicity function at peak height nu, 0 < a < 1.",
      py::overload_cast<double,double>(&fnu_cpp),
      py::overload_cast<Column,double>(&fnu_cpp));
  bind_at_a(m, "conc", "m", "Halo concentration, mass m in M_sun/h.",
      py::overload_cast<double,double>(&conc_cpp),
      py::overload_cast<Column,double>(&conc_cpp));
  m.def("dlognudlogm", [](py::handle M, py::handle a_input) {
    const double a = scalar(a_input, "a");
    return scalar_or_vector(M, "M", [=](double x) { return dlognudlogm_cpp(x, a); },
        [=](Column x) { return dlognudlogm_cpp(x, a); });
  }, py::arg("M"), py::arg("a") = 1.0, "Peak height log mass slope, M in M_sun/h.");
  bind_one(m, "bias_norm", "a", "Bias-weighted halo multiplicity integral.",
      py::overload_cast<double>(&bias_norm_cpp), py::overload_cast<Column>(&bias_norm_cpp));
  m.def("u_nfw_c", [](py::handle c_input, py::handle k, py::handle mass, py::handle a_input) -> py::object {
    const double c = scalar(c_input, "c");
    const double a = scalar(a_input, "a");
    if (is_scalar(mass)) {
      const double M = scalar(mass, "m");
      return scalar_or_vector(k, "k", [=](double x) { return u_nfw_c_cpp(c, x, M, a); },
          [=](Column x) { return u_nfw_c_cpp(c, x, M, a); });
    }
    const double wave = scalar(k, "k");
    return array_result(u_nfw_c_cpp(c, wave, owned_column(mass, "m"), a));
  }, py::arg("c"), py::arg("k"), py::arg("m"), py::arg("a"),
      "NFW Fourier transform, k in (c/H0)^-1 and m in M_sun/h. Vectorize over k or m.");
  m.def("ngal", [](int ni, py::handle a) {
    return scalar_or_vector(a, "a", [=](double x) { return ngal_cpp(ni, x); },
        [=](Column x) { return ngal_cpp(ni, x); });
  }, py::arg("ni").noconvert(), py::arg("a"), "HOD galaxy density in (c/H0)^-3.");
  m.def("bgal", [](int ni, py::handle a) {
    return scalar_or_vector(a, "a", [=](double x) { return bgal_cpp(ni, x); },
        [=](Column x) { return bgal_cpp(ni, x); });
  }, py::arg("ni").noconvert(), py::arg("a"), "HOD galaxy bias.");

  bind_at_bin(m, "zdistr_photoz", "z", "Source n(z) per unit redshift.",
      py::overload_cast<double,int>(&zdistr_photoz_cpp),
      py::overload_cast<Column,int>(&zdistr_photoz_cpp));
  bind_at_bin(m, "pf_photoz", "z", "Lens n(z) per unit redshift.",
      py::overload_cast<double,int>(&pf_photoz_cpp),
      py::overload_cast<Column,int>(&pf_photoz_cpp));
  bind_at_bin(m, "g_tomo", "a", "Source lensing efficiency.",
      py::overload_cast<double,int>(&g_tomo_cpp),
      py::overload_cast<Column,int>(&g_tomo_cpp));
  bind_one(m, "g_cmb", "a", "CMB lensing efficiency.",
      py::overload_cast<double>(&g_cmb_cpp), py::overload_cast<Column>(&g_cmb_cpp));
  m.def("zmean_source", []() { return array_result(zmean_source_cpp()); },
      "Current source mean redshifts.");
  m.def("zmean_lens", []() { return array_result(zmean_lens_cpp()); },
      "Current lens mean redshifts.");
  m.def("baryon_ratio", [](py::handle k, py::handle a) -> py::object {
    if (is_scalar(a)) {
      const double scale = scalar(a, "a");
      return scalar_or_vector(k, "k", [=](double x) { return baryon_ratio_cpp(x, scale); },
          [=](Column x) { return baryon_ratio_cpp(x, scale); });
    }
    const auto scales = owned_column(a, "a");
    if (is_scalar(k)) {
      return array_result(baryon_ratio_cpp(scalar(k, "k"), scales));
    }
    auto values = baryon_ratio_cpp(owned_column(k, "k"), scales);
    return carma::mat_to_arr(values);
  }, py::arg("k"), py::arg("a"),
      "P_hydro/P_DMO, k in (c/H0)^-1. For two vectors returns (len(k), len(a)).");
}
}
