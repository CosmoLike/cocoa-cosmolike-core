#include "cosmolike/standalone_inputs.hpp"
#include "cosmolike/standalone_checks.hpp"
#include "cosmolike/cosmo2D_wrapper.hpp"
#include "cosmolike/cosmo2D_scuts_wrapper.hpp"
#include "cosmolike/halo_model/halo_wrapper.hpp"
#include "cosmolike/halo_model/halo_ia_wrapper.hpp"
#include "cosmolike/pk_1loop/rept_wrapper.hpp"
#include "cosmolike/IA.h"
#include <algorithm>

namespace py = pybind11;
namespace cosmolike_interface
{
namespace
{
void angular_binning()
{
  if (Ntable.Ntheta <= 0 ||
      !(Ntable.vt[RANGE_MIN] > 0.0 && Ntable.vt[RANGE_MAX] > Ntable.vt[RANGE_MIN])) {
    throw std::runtime_error("Initialize real-space angular binning first");
  }
}

void fourier_binning()
{
  if (!like.ell || like.Ncl <= 0) {
    throw std::runtime_error("Initialize Fourier band centers first");
  }
}

void source_pairs()
{
  standalone::source();
  if (tomo.shear_Npowerspectra != redshift.shear_nbin*(redshift.shear_nbin+1)/2) {
    throw std::runtime_error("Initialize tomographic power spectra first");
  }
}

void lens_pairs()
{
  standalone::lens();
  if (tomo.clustering_Npowerspectra != redshift.clustering_nbin) {
    throw std::runtime_error("Initialize tomographic power spectra first");
  }
}

void lens_source_pairs()
{
  lens_pairs();
  source_pairs();
  if (tomo.ggl_Npowerspectra < 0 ||
      tomo.ggl_Npowerspectra > redshift.clustering_nbin*redshift.shear_nbin) {
    throw std::runtime_error("Initialize tomographic power spectra first");
  }
}

void check_ia_halo()
{
  standalone::source();
  standalone::variance(1.0, 1);
  if (!(nuisance.ia_hod[0] >= 10.0 && nuisance.ia_hod[0] <= 16.0) ||
      !(nuisance.ia_hod[1] > 0.0) || !(nuisance.ia_red[1] > 0.0) ||
      !(nuisance.ia_red[3] > 0.0)) {
    throw std::runtime_error("Install halo-model IA and IA HOD parameters first");
  }
}

void check_hod()
{
  standalone::hod();
  for (int ni = 0; ni < redshift.clustering_nbin; ++ni) {
    standalone::positive(nuisance.gc[ni], "Galaxy concentration factor");
  }
}

void check_limber(bool limber)
{
  if (!limber && (Ntable.LMAX_NOLIMBER < 2 || Ntable.LMAX_NOLIMBER > INT_MAX/2)) {
    throw py::value_error("Invalid non-Limber multipole cap");
  }
}

void shear_projection()
{
  standalone::projection();
  source_pairs();
  standalone::ia_tables();
  if (include_halo_IA) {
    if (nuisance.IA_MODEL != IA_MODEL_NLA) {
      throw py::value_error("Halo-model IA requires NLA");
    }
    check_ia_halo();
  }
}

void galaxy_projection(bool limber)
{
  standalone::projection();
  lens_pairs();
  standalone::bias_terms();
  check_limber(limber);
  if (include_HOD_GX) {
    if (!limber) {
      throw py::value_error("HOD clustering requires Limber projection");
    }
    check_hod();
  }
}

void galaxy_shear_projection(bool limber)
{
  galaxy_projection(limber);
  shear_projection();
  lens_source_pairs();
  if (include_HOD_GX && nuisance.IA_MODEL != IA_MODEL_NLA) {
    throw py::value_error("HOD galaxy-shear requires NLA");
  }
  if (include_halo_IA && (include_HOD_GX || !limber)) {
    throw py::value_error("Halo-model IA galaxy-shear requires Limber and perturbative galaxy bias");
  }
}

void shear_response(bool realspace = false)
{
  shear_projection();
  if (include_halo_IA) {
    throw py::value_error("The scale-cut response requires include_halo_IA=0");
  }
  if (realspace) {
    angular_binning();
  }
}

arma::Col<double> multipoles(py::handle input)
{
  auto ell = owned_column(input, "l");
  standalone::multipoles(ell);
  return ell;
}

arma::Col<double> positive_grid(py::handle input, const char* name)
{
  auto values = owned_column(input, name);
  if (values.min() <= 0.0 || values.n_elem > INT_MAX) {
    throw py::value_error(std::string(name) + " must be positive");
  }
  return values;
}

void check_window(double kmax, int keep_ir, bool gg, bool ia)
{
  standalone::finite(kmax, "kmax");
  if (keep_ir != 0 && keep_ir != 1) {
    throw py::value_error("keep_ir must be 0 or 1");
  }
  if (kmax > 0.0 && ((gg && include_HOD_GX) || (ia && include_halo_IA))) {
    throw py::value_error("The k window requires perturbative galaxy bias or IA for the selected probe");
  }
}

void check_gg_cross()
{
  if (include_HOD_GX && gg_cross_npairs > 0) {
    throw py::value_error("HOD clustering supports auto spectra only");
  }
}

arma::Col<double> scale_cut_grid(py::handle input, double alpha)
{
  auto kmax = positive_grid(input, "kmax");
  if (!kmax.is_sorted("strictascend") || !(alpha > 0.0 && alpha < 1.0)) {
    throw py::value_error("Require strictly increasing kmax and 0 < alpha < 1");
  }
  return kmax;
}

void check_hod_parameters(const arma::Col<double>& hod)
{
  if (hod.n_elem != 6 || !(hod(1) > 0.0) ||
      !(hod(0) >= 10.0 && hod(0) <= 16.0) || !(hod(5) >= 0.0)) {
    throw py::value_error("HOD requires six parameters, 10 <= lgMmin <= 16, sigma_lgM > 0 and f_c >= 0");
  }
}

py::array_t<double> vector_result(const arma::Col<double>& values)
{
  py::array_t<double> result(values.n_elem);
  std::copy_n(values.memptr(), values.n_elem, result.mutable_data());
  return result;
}

template<class ScalarFunction, class ArrayFunction>
py::object positive_scalar_or_vector(py::handle value, const char* name,
                                     ScalarFunction scalar, ArrayFunction vector)
{
  const auto input = real_numeric_array(value, name);
  if (input.ndim() == 0) {
    double x;
    std::memcpy(&x, input.data(), sizeof(x));
    standalone::positive(x, name);
    return py::float_(scalar(x));
  }
  return vector_result(vector(positive_grid(input, name)));
}
}

void bind_standalone_optical(py::module_& m)
{
  m.def("get_binning_real_space", []() {
    angular_binning();
    return vector_result(get_binning_real_space());
  }, "Area-weighted angular-bin centers in arcmin.");

  const auto gs_pairs = []() {
    lens_source_pairs();
    return gs_bins();
  };
  m.def("get_gs_redshift_bins", gs_pairs, "Galaxy-shear pairs [lens bin, source bin].");
  m.def("gs_bins", gs_pairs, "Galaxy-shear pairs [lens bin, source bin].");

  m.def("xi_pm_tomo", []() {
    shear_projection();
    angular_binning();
    return xi_pm_tomo_cpp();
  }, "Shear xi+ and xi- [theta, source bin, source bin].");
  m.def("w_gammat_tomo", []() {
    galaxy_shear_projection(like.adopt_limber[1]);
    angular_binning();
    return w_gammat_tomo_cpp();
  }, "Galaxy-shear correlation [theta, lens bin, source bin].");
  m.def("w_gg_tomo", []() {
    galaxy_projection(like.adopt_limber[0]);
    angular_binning();
    return w_gg_tomo_cpp();
  }, "Galaxy auto-correlations [theta, lens bin, lens bin].");

  m.def("C_ss_tomo_limber", [](double l, int ni, int nj) {
    shear_projection();
    standalone::positive(l, "l");
    standalone::bin(ni, redshift.shear_nbin);
    standalone::bin(nj, redshift.shear_nbin);
    return C_ss_tomo_limber_cpp(l, ni, nj);
  }, py::arg("l"), py::arg("ni").noconvert(), py::arg("nj").noconvert(),
     "Shear E/B angular power at one multipole and source pair.");
  m.def("C_ss_tomo_limber", [](py::handle l) {
    shear_projection();
    return C_ss_tomo_limber_cpp(multipoles(l));
  }, py::arg("l"), "Shear EE and BB [ell, source bin, source bin], upper triangle.");

  m.def("C_gs_tomo_limber", [](double l, int nl, int ns) {
    galaxy_shear_projection(true);
    standalone::positive(l, "l");
    standalone::bin(nl, redshift.clustering_nbin);
    standalone::bin(ns, redshift.shear_nbin);
    if (tomo.ggl_Npowerspectra == 0) {
      return 0.0;
    }
    return C_gs_tomo_limber_cpp(l, nl, ns);
  }, py::arg("l"), py::arg("nl").noconvert(), py::arg("ns").noconvert());
  m.def("C_gs_tomo_limber", [](py::handle l) {
    galaxy_shear_projection(true);
    auto ell = multipoles(l);
    if (tomo.ggl_Npowerspectra == 0) {
      return arma::Cube<double>(ell.n_elem, redshift.clustering_nbin,
                                redshift.shear_nbin, arma::fill::zeros);
    }
    return C_gs_tomo_limber_cpp(ell);
  }, py::arg("l"), "Galaxy-shear angular power [ell, lens bin, source bin].");

  m.def("C_gg_tomo_limber", [](double l, int nz) {
    galaxy_projection(true);
    standalone::positive(l, "l");
    standalone::bin(nz, redshift.clustering_nbin);
    return C_gg_tomo_limber_cpp(l, nz);
  }, py::arg("l"), py::arg("nz").noconvert());
  m.def("C_gg_tomo_limber", [](py::handle l) {
    galaxy_projection(true);
    return C_gg_tomo_limber_cpp(multipoles(l));
  }, py::arg("l"), "Limber galaxy auto-power [ell, lens bin, lens bin].");
  m.def("C_gg_tomo", [](py::handle l) {
    galaxy_projection(false);
    return C_gg_tomo_cpp(multipoles(l));
  }, py::arg("l"), "Galaxy auto-power including the non-Limber correction.");

  m.def("dlnxi_dlnk_pm_tomo_limber", [](double k) {
    shear_response(true);
    standalone::positive(k, "k [h/Mpc]");
    return dlnxi_dlnk_pm_tomo_limber_cpp(k);
  }, py::arg("k"), "Logarithmic xi response to power at k [h/Mpc].");
  m.def("dlnxi_dlnk_pm_tomo_limber", [](py::handle k) {
    shear_response(true);
    return dlnxi_dlnk_pm_tomo_limber_cpp(positive_grid(k, "k [h/Mpc]"));
  }, py::arg("k"));
  m.def("rf_xi_tomo_limber", [](double k, int nt, int ni, int nj) {
    shear_response(true);
    standalone::positive(k, "k [h/Mpc]");
    standalone::bin(nt, Ntable.Ntheta);
    standalone::bin(ni, redshift.shear_nbin);
    standalone::bin(nj, redshift.shear_nbin);
    return RF_xi_tomo_limber_cpp(k, nt, ni, nj);
  }, py::arg("k"), py::arg("nt").noconvert(), py::arg("ni").noconvert(),
     py::arg("nj").noconvert(), "Cumulative absolute xi response up to k [h/Mpc].");
  m.def("rf_xi_tomo_limber", [](py::handle k) {
    shear_response(true);
    return RF_xi_tomo_limber_cpp(positive_grid(k, "k [h/Mpc]"));
  }, py::arg("k"));

  m.def("dlnC_ss_dlnk_tomo_limber", [](double k, double l, int ni, int nj) {
    shear_response();
    standalone::positive(k, "k [h/Mpc]");
    standalone::positive(l, "l");
    standalone::bin(ni, redshift.shear_nbin);
    standalone::bin(nj, redshift.shear_nbin);
    return dlnC_ss_dlnk_tomo_limber_cpp(k, l, ni, nj);
  }, py::arg("k"), py::arg("l"), py::arg("ni").noconvert(), py::arg("nj").noconvert());
  m.def("dlnC_ss_dlnk_tomo_limber", [](py::handle k, py::handle l) {
    shear_response();
    return dlnC_ss_dlnk_tomo_limber_cpp(positive_grid(k,"k [h/Mpc]"), multipoles(l));
  }, py::arg("k"), py::arg("l"), "Logarithmic shear E/B power response on k and ell grids.");
  m.def("rf_C_ss_tomo_limber", [](double k, double l, int ni, int nj) {
    shear_response();
    standalone::positive(k, "k [h/Mpc]");
    standalone::positive(l, "l");
    standalone::bin(ni, redshift.shear_nbin);
    standalone::bin(nj, redshift.shear_nbin);
    return RF_C_ss_tomo_limber_cpp(k, l, ni, nj);
  }, py::arg("k"), py::arg("l"), py::arg("ni").noconvert(), py::arg("nj").noconvert());
  m.def("rf_C_ss_tomo_limber", [](py::handle k, py::handle l) {
    shear_response();
    return RF_C_ss_tomo_limber_cpp(positive_grid(k,"k [h/Mpc]"), multipoles(l));
  }, py::arg("k"), py::arg("l"), "Cumulative absolute shear E/B power response.");

  m.def("C_gg_kwindow_tomo", [](double kmax, int keep_ir) {
    galaxy_projection(like.adopt_limber[0]);
    fourier_binning();
    check_gg_cross();
    check_window(kmax, keep_ir, true, false);
    return C_gg_kwindow_tomo_cpp(kmax, keep_ir);
  }, py::arg("kmax"), py::arg("keep_ir")=1,
     "Galaxy angular spectra with IR/UV window, kmax in h/Mpc at z=0.");
  m.def("C_gg_kwindow_white_noise", [](double kmax) {
    galaxy_projection(like.adopt_limber[0]);
    fourier_binning();
    check_gg_cross();
    standalone::positive(kmax, "kmax");
    check_window(kmax, 1, true, false);
    return C_gg_kwindow_white_noise_cpp(kmax);
  }, py::arg("kmax"), "Low-rank galaxy clustering white-noise window correction.");
  m.def("C_gg_kwindow_tomo_ells", [](double kmax, int keep_ir, py::handle ells) {
    galaxy_projection(like.adopt_limber[0]);
    check_gg_cross();
    check_window(kmax, keep_ir, true, false);
    return C_gg_kwindow_tomo_ells_cpp(kmax, keep_ir, multipoles(ells));
  }, py::arg("kmax"), py::arg("keep_ir"), py::arg("ells"));
  m.def("gg_scale_cuts_tomo", [](py::handle kmax, double alpha) {
    galaxy_projection(like.adopt_limber[0]);
    fourier_binning();
    check_gg_cross();
    check_window(1.0, 1, true, false);
    return gg_scale_cuts_tomo_cpp(scale_cut_grid(kmax, alpha), alpha);
  }, py::arg("kmax"), py::arg("alpha")=0.05);
  m.def("C_ss_kwindow_tomo", [](double kmax, int keep_ir) {
    shear_projection();
    fourier_binning();
    check_window(kmax, keep_ir, false, true);
    return C_ss_kwindow_tomo_cpp(kmax, keep_ir);
  }, py::arg("kmax"), py::arg("keep_ir")=1,
     "Windowed shear EE angular spectra [source pair, ell].");
  m.def("ss_scale_cuts_tomo", [](py::handle kmax, double alpha) {
    shear_projection();
    fourier_binning();
    check_window(1.0, 1, false, true);
    return ss_scale_cuts_tomo_cpp(scale_cut_grid(kmax, alpha), alpha);
  }, py::arg("kmax"), py::arg("alpha")=0.05);
  m.def("C_gs_kwindow_tomo", [](double kmax, int keep_ir) {
    galaxy_shear_projection(like.adopt_limber[1]);
    fourier_binning();
    if (tomo.ggl_Npowerspectra == 0) {
      throw std::runtime_error("No galaxy-shear pairs selected");
    }
    check_window(kmax, keep_ir, true, true);
    return C_gs_kwindow_tomo_cpp(kmax, keep_ir);
  }, py::arg("kmax"), py::arg("keep_ir")=1,
     "Windowed galaxy-shear angular spectra [galaxy-shear pair, ell].");
  m.def("gs_scale_cuts_tomo", [](py::handle kmax, double alpha) {
    galaxy_shear_projection(like.adopt_limber[1]);
    fourier_binning();
    if (tomo.ggl_Npowerspectra == 0) {
      throw std::runtime_error("No galaxy-shear pairs selected");
    }
    check_window(1.0, 1, true, true);
    return gs_scale_cuts_tomo_cpp(scale_cut_grid(kmax, alpha), alpha);
  }, py::arg("kmax"), py::arg("alpha")=0.05);
  m.def("w_gg_kwindow_tomo", [](double kmax, int keep_ir) {
    galaxy_projection(like.adopt_limber[0]);
    angular_binning();
    check_window(kmax, keep_ir, true, false);
    return w_gg_kwindow_tomo_cpp(kmax, keep_ir);
  }, py::arg("kmax"), py::arg("keep_ir")=1, "Windowed galaxy correlations [lens bin, theta].");
  m.def("w_gg_scale_cuts_tomo", [](py::handle kmax, double alpha) {
    galaxy_projection(like.adopt_limber[0]);
    angular_binning();
    check_window(1.0, 1, true, false);
    return w_gg_scale_cuts_tomo_cpp(scale_cut_grid(kmax, alpha), alpha);
  }, py::arg("kmax"), py::arg("alpha")=0.05);

  m.def("set_HOD", [](int ni) {
    standalone::lens();
    standalone::bin(ni, redshift.clustering_nbin);
    standalone::bin(ni, 5);
    standalone::variance(1.0, 1);
    set_HOD_cpp(ni);
  }, py::arg("ni").noconvert(), "Install the built-in Coupon et al. 2012 HOD for lens bins 0-4.");
  m.def("set_nuisance_hod", [](int ni, py::handle hod, double gc) {
    standalone::bin(ni, redshift.clustering_nbin);
    auto params = owned_column(hod,"hod");
    check_hod_parameters(params);
    standalone::positive(gc,"gc");
    set_nuisance_hod_cpp(ni, params, gc);
  }, py::arg("ni").noconvert(), py::arg("hod"), py::arg("gc"),
     "Install HOD {lgMmin, sigma_lgM, lgM1, lgM0, alpha, f_c} and satellite concentration factor gc.");

  m.def("p_gm", [](py::handle k, double a, int ni) {
    standalone::projection();
    check_hod();
    standalone::scale(a);
    standalone::bin(ni, redshift.clustering_nbin);
    return positive_scalar_or_vector(k, "k",
        [=](double x) { return p_gm_cpp(x,a,ni); },
        [=](const arma::Col<double>& x) { return p_gm_cpp(x,a,ni); });
  }, py::arg("k"), py::arg("a"), py::arg("ni").noconvert(),
     "Halo galaxy-matter power. k in (c/H0)^-1 and P in (c/H0)^3.");
  m.def("p_gg", [](py::handle k, double a, int ni, int nj) {
    standalone::projection();
    check_hod();
    standalone::scale(a);
    standalone::bin(ni,redshift.clustering_nbin);
    standalone::bin(nj,redshift.clustering_nbin);
    if (ni != nj) {
      throw py::value_error("The halo galaxy auto-spectrum requires ni == nj");
    }
    return positive_scalar_or_vector(k, "k",
        [=](double x) { return p_gg_cpp(x,a,ni,nj); },
        [=](const arma::Col<double>& x) { return p_gg_cpp(x,a,ni,nj); });
  }, py::arg("k"), py::arg("a"), py::arg("ni").noconvert(), py::arg("nj").noconvert(),
     "Halo galaxy auto-power. k in (c/H0)^-1 and P in (c/H0)^3.");

  m.def("set_nuisance_ia_halo", [](py::handle halo, py::handle red, py::handle hod) {
    auto h = owned_column(halo,"ia_halo");
    auto r = owned_column(red,"ia_red");
    auto o = owned_column(hod,"ia_hod");
    check_hod_parameters(o);
    if (h.n_elem != 3 || r.n_elem != 4 || !(std::abs(h(0)) < 0.3) ||
        !(h(2) > -1.0) || !(r(1) > 0.0) || !(r(3) > 0.0)) {
      throw py::value_error("Require three IA halo parameters, |a_1h| < 0.3, z_pivot > -1, and four red-fraction parameters with positive widths");
    }
    set_nuisance_ia_halo_cpp(h,r,o);
  }, py::arg("ia_halo"), py::arg("ia_red"), py::arg("ia_hod"));
  m.def("ia_f_red_central", [](double a) {
    check_ia_halo();
    standalone::scale(a);
    return ia_f_red_central_cpp(a);
  }, py::arg("a"), "Red-central fraction of the source IA sample.");
  m.def("ia_window_2h", [](py::handle k) {
    return positive_scalar_or_vector(k, "k",
        [](double x) { return ia_window_2h_cpp(x); },
        [](const arma::Col<double>& x) { return ia_window_2h_cpp(x); });
  }, py::arg("k"), "Two-halo IA NLA window at k in (c/H0)^-1.");
  m.def("ia_p1h_dI", [](py::handle k, double a) {
    check_ia_halo();
    standalone::scale(a);
    return positive_scalar_or_vector(k,"k",
        [=](double x) { return ia_p1h_dI_cpp(x,a); },
        [=](const arma::Col<double>& x) { return ia_p1h_dI_cpp(x,a); });
  }, py::arg("k"), py::arg("a"), "One-halo matter-intrinsic power signed with a_1h.");
  m.def("ia_p1h_II", [](py::handle k, double a) {
    check_ia_halo();
    standalone::scale(a);
    return positive_scalar_or_vector(k,"k",
        [=](double x) { return ia_p1h_II_cpp(x,a); },
        [=](const arma::Col<double>& x) { return ia_p1h_II_cpp(x,a); });
  }, py::arg("k"), py::arg("a"), "One-halo intrinsic-intrinsic power.");

  m.def("rept_spectra", [](py::handle redshifts, py::handle k_velocity,
       py::handle p_velocity, py::handle k_observed, double ns, double rdrag) {
    auto result = rept_spectra_wrapper(
      owned_column(redshifts,"redshifts"), owned_column(k_velocity,"k_velocity_h"),
      owned_matrix(p_velocity,"p_velocity"), owned_column(k_observed,"k_observed_h"),
      ns,rdrag);
    py::dict output;
    for (auto& [name, values] : result) {
      output[py::str(name)] = carma::mat_to_arr(values);
    }
    return output;
  }, py::arg("redshifts"), py::arg("k_velocity_h"), py::arg("p_velocity"),
     py::arg("k_observed_h"), py::arg("spectral_index"), py::arg("rdrag_mpc"),
     "Prepare named REPT notebook spectra and loop moments. k in h/Mpc, power in (Mpc/h)^3.");
}
}
