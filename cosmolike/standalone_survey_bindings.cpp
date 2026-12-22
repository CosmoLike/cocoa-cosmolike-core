#include "standalone_survey_bindings.hpp"
#include "standalone_inputs.hpp"
#include "standalone_checks.hpp"
#include "cosmolike/basics.h"
#include "cosmolike/IA.h"
#include "cosmolike/bias.h"
#include "cosmolike/structs.h"
#include "cosmolike/cmb_data_vector/cosmo2D_cmb.h"
#include "cosmolike/cmb_data_vector/generic_interface_cmb.hpp"
#include "cosmolike/cmb_data_vector/cosmo2D_wrapper_cmb.hpp"
#include "cosmolike/cmb_data_vector/cosmo2D_scuts_wrapper_cmb.hpp"
#include "cosmolike/cluster_data_vector/generic_interface_cluster.hpp"
#include "cosmolike/cluster_data_vector/halo_wrapper_cluster.hpp"
#include "cosmolike/cluster_data_vector/cosmo2D_wrapper_cluster.hpp"
#include "cosmolike/cluster_data_vector/halo_cluster.h"
#include "cosmolike/cluster_data_vector/redshift_spline_cluster.h"
#include <algorithm>
#include <cctype>
#include <initializer_list>

namespace py = pybind11;
namespace cosmolike_interface
{
namespace
{
void choice(int value, int lo, int hi, const char* name)
{
  if (value < lo || value > hi) {
    throw py::value_error(std::string(name) + " is outside the supported range");
  }
}

void check_probe(std::string value, std::initializer_list<std::string> names)
{
  const auto first = value.find_first_not_of(" \t");
  const auto last = value.find_last_not_of(" \t");
  value = first == std::string::npos ? "" : value.substr(first, last-first+1);
  std::transform(value.begin(), value.end(), value.begin(),
      [](unsigned char c) { return std::tolower(c); });
  if (std::find(names.begin(), names.end(), value) == names.end()) {
    throw py::value_error("Unsupported probe selection");
  }
}

void check_theta(int minimum = 1)
{
  if (Ntable.Ntheta < minimum || !(Ntable.vt[0] > 0.0 && Ntable.vt[1] > Ntable.vt[0])) {
    throw std::runtime_error("Initialize real-space angular binning first");
  }
}

void cmb_projection()
{
  standalone::projection();
  if (cosmology.chi[0][Ntable.chi_nz-1] < 1090.0) {
    throw std::runtime_error("CMB lensing requires distances through z=1090");
  }
}

void check_cmb_filter()
{
  check_theta();
  if (cmb.lk_wxk[RANGE_MAX] <= 0) {
    throw std::runtime_error("Initialize the CMB cross-correlation filters first");
  }
}

void cmb_galaxy()
{
  cmb_projection();
  standalone::lens();
  if (get_include_HOD_GX()) {
    throw py::value_error("Galaxy-CMB convergence needs perturbative bias");
  }
  standalone::bias_terms();
}

void cmb_shear(bool realspace = false)
{
  cmb_projection();
  standalone::source();
  if (get_include_halo_IA()) {
    throw py::value_error("CMB shear does not support halo-model IA");
  }
  if (realspace) {
    check_cmb_filter();
  }
}

void cmb_multipole(double ell)
{
  standalone::finite(ell, "l");
  if (ell < 0.0) {
    throw py::value_error("l must be nonnegative");
  }
}

arma::Col<double> cmb_multipoles(py::handle values)
{
  auto ell = owned_column(values, "l");
  if (ell.min() < 0.0 || ell.n_elem > INT_MAX) {
    throw py::value_error("Multipoles must be nonnegative");
  }
  return ell;
}

arma::Col<double> positive_column(py::handle values, const char* name)
{
  auto result = owned_column(values, name);
  if (result.min() <= 0.0) {
    throw py::value_error(std::string(name) + " must be positive");
  }
  return result;
}

void cluster_zdist()
{
  standalone::accuracy();
  if (Ntable.nz_fine_sampling_factor < 1) {
    throw std::runtime_error("Initialize the redshift grid first");
  }
  if (cluster.zdist_nbin <= 0 || !cluster.zdist_table) {
    throw std::runtime_error("Install the cluster redshift selection first");
  }
}

void cluster_mor()
{
  if (cluster.richness_nbin <= 0 || !(cluster.mor[2] > 0.0)) {
    throw std::runtime_error("Initialize cluster richness bins and mass-observable relation first");
  }
}

void cluster_projection()
{
  cluster_zdist();
  cluster_mor();
  standalone::projection();
  standalone::variance(1.0, 1);
}

void cluster_shear(bool realspace = false, bool ytransform = false)
{
  cluster_projection();
  standalone::source();
  if (CLUSTER_IA_MATCH == cluster.include_ia) {
    if (get_include_halo_IA()) {
      throw py::value_error("Cluster shear does not support halo-model IA");
    }
    if (IA_MODEL_TATT == nuisance.IA_MODEL) {
      const int n = IA_REDSHIFT_EVOLUTION == nuisance.IA
          ? 1 : redshift.shear_nbin;
      for (int i = 0; i < n; ++i) {
        if (0.0 != nuisance.ia[1][i] || 0.0 != nuisance.ia[2][i]) {
          throw py::value_error("Cluster shear has only the NLA A1 term. "
              "Set A2 and B_TA to zero or use include_ia=2");
        }
      }
    }
  }
  if (realspace) {
    check_theta(ytransform && cluster.ytransform ? 5 : 1);
  }
}

void cluster_galaxy(bool realspace = false)
{
  cluster_projection();
  standalone::lens();
  if (get_include_HOD_GX()) {
    throw py::value_error("Cluster-galaxy clustering needs perturbative bias");
  }
  for (int i = 0; i < redshift.clustering_nbin; ++i) {
    if (0.0 != nuisance.gb[GB_ASEL][i]) {
      throw py::value_error("Cluster-galaxy clustering has no selection term");
    }
  }
  if (realspace) {
    check_theta();
  }
}

void cluster_bin(int ni, int nl)
{
  standalone::bin(ni, cluster.zdist_nbin);
  standalone::bin(nl, cluster.richness_nbin);
}

void valid_scales(const arma::Col<double>& a, bool strict = false)
{
  for (double value : a) {
    standalone::scale(value);
    if (strict && value == 1.0) {
      throw py::value_error("a must satisfy 0 < a < 1");
    }
  }
}

void valid_redshift(double z)
{
  standalone::finite(z, "z");
  if (z < 0.0) {
    throw py::value_error("z must be nonnegative");
  }
}

void increasing_redshift(const arma::Mat<double>& table)
{
  if (table.n_rows < 2 || table.n_rows > INT_MAX ||
      table.col(0).min() < 0.0 || arma::any(arma::diff(table.col(0)) <= 0.0)) {
    throw py::value_error("The redshift column must be nonnegative and strictly increasing");
  }
}

void set_cmb_filters(int lmin, int lmax, double fwhm, py::object window)
{
  standalone::finite(fwhm, "fwhm");
  if (lmin < 0 || lmax < lmin || lmax >= INT_MAX || fwhm < 0.0) {
    throw py::value_error("Require 0 <= lmin <= lmax and a nonnegative beam FWHM");
  }
  arma::Col<double> values;
  if (!window.is_none()) {
    values = owned_column(window, "pixel_window");
    if (values.n_elem > INT_MAX || values.n_elem <= static_cast<arma::uword>(lmax)) {
      throw py::value_error("The pixel window must cover multipoles 0 through lmax");
    }
  }
  double* copy = nullptr;
  if (!values.is_empty()) {
    copy = static_cast<double*>(std::malloc(values.n_elem*sizeof(double)));
    if (!copy) {
      throw std::bad_alloc();
    }
    std::copy_n(values.memptr(), values.n_elem, copy);
  }
  std::free(cmb.healpixwin);
  cmb.healpixwin = copy;
  cmb.healpixwin_ncls = static_cast<int>(values.n_elem);
  cmb.fwhm = fwhm*ARCMIN_TO_RAD;
  cmb.lk_wxk[RANGE_MIN] = lmin;
  cmb.lk_wxk[RANGE_MAX] = lmax;
  cmb.random = cosmolike_next_tag();
}
}

void bind_standalone_surveys(py::module_& m)
{
  m.def("reset_cmb", &reset_cmb_struct, "Reset CMB settings and their cached filters.");
  m.def("init_accuracy_boost_cmb", [](double gk, double ks, double kk) {
    standalone::positive(gk, "integration_accuracy_gk");
    standalone::positive(ks, "integration_accuracy_ks");
    standalone::positive(kk, "integration_accuracy_kk");
    init_accuracy_boost_cmb(gk, ks, kk);
  }, py::arg("integration_accuracy_gk")=1.0, py::arg("integration_accuracy_ks")=1.0,
     py::arg("integration_accuracy_kk")=1.0);
  m.def("init_probes_cmb", [](const std::string& probes) {
    check_probe(probes, {"5x2pt", "6x2pt", "3x2pt_ks_gk_kk", "3x2pt_ss_sk_sk",
      "2x2pt_ss_sk", "2x2pt_ss_gk", "2x2pt_ss_kk", "xi", "gammat", "wtheta",
      "2x2pt", "3x2pt", "xi_ggl", "xi_gg", "2x2pt_ss_sg", "2x2pt_ss_gg"});
    init_probes_cmb(probes);
  }, py::arg("possible_probes"));
  m.def("init_cmb_cross_correlation", &set_cmb_filters,
    py::arg("lmin"), py::arg("lmax"), py::arg("fwhm")=0.0,
    py::arg("pixel_window")=py::none(),
    "Set cross-correlation multipole cuts, beam FWHM [arcmin] and optional "
    "pixel window indexed by integer multipole. None uses no pixel smoothing.");

  m.def("C_gk_tomo_limber", [](double l, int ni) {
    cmb_galaxy();
    standalone::bin(ni, redshift.clustering_nbin);
    cmb_multipole(l);
    return C_gk_tomo_limber_cpp(l, ni);
  }, py::arg("l"), py::arg("ni"), "Galaxy-CMB convergence angular power.");
  m.def("C_gk_tomo_limber", [](py::object l) {
    cmb_galaxy();
    return C_gk_tomo_limber_cpp(cmb_multipoles(l));
  }, py::arg("l"), "Galaxy-CMB convergence angular power [ell, lens bin].");
  m.def("C_ks_tomo_limber", [](double l, int ni) {
    cmb_shear();
    standalone::bin(ni, redshift.shear_nbin);
    cmb_multipole(l);
    return C_ks_tomo_limber_cpp(l, ni);
  }, py::arg("l"), py::arg("ni"), "CMB convergence-shear angular power.");
  m.def("C_ks_tomo_limber", [](py::object l) {
    cmb_shear();
    return C_ks_tomo_limber_cpp(cmb_multipoles(l));
  }, py::arg("l"), "CMB convergence-shear angular power [ell, source bin].");
  m.def("C_kk_limber", [](double l) {
    cmb_projection();
    cmb_multipole(l);
    return C_kk_limber_cpp(l);
  }, py::arg("l"), "CMB convergence angular auto-power.");
  m.def("C_kk_limber", [](py::object l) {
    cmb_projection();
    return C_kk_limber_cpp(cmb_multipoles(l));
  }, py::arg("l"));
  // Keep the same direct-to-interpolated transition as the measured
  // convergence bandpowers. C_kk_limber remains the direct quadrature.
  m.def("C_kk_limber_table", [](py::object l) {
    cmb_projection();
    const auto ell = cmb_multipoles(l);
    if (ell.max() > Ntable.LMAX) {
      throw py::value_error("Requested multipole exceeds the configured table");
    }
    py::array_t<double> result(ell.n_elem);
    double* power = result.mutable_data();
    for (arma::uword i = 0; i < ell.n_elem; ++i) {
      const double x = ell(i);
      power[i] = x <= Ntable.LMIN_tab ? C_kk_limber_nointerp(x, 0) : C_kk_limber(x);
    }
    return result;
  }, py::arg("l"), "CMB convergence auto-power using the likelihood interpolation.");
  m.def("w_gk_tomo", []() {
    cmb_galaxy();
    check_cmb_filter();
    arma::mat result(Ntable.Ntheta, redshift.clustering_nbin);
    for (int lens = 0; lens < redshift.clustering_nbin; ++lens) {
      for (int bin = 0; bin < Ntable.Ntheta; ++bin) {
        result(bin, lens) = w_gk_tomo(bin, lens, 1);
      }
    }
    return result;
  }, "Binned galaxy-CMB convergence correlation [theta, lens bin].");
  m.def("w_ks_tomo", []() {
    cmb_shear(true);
    return w_ks_tomo_cpp();
  }, "Binned CMB convergence-shear correlation [theta, source bin].");
  m.def("dlnC_ks_dlnk_tomo_limber", [](double k, double l, int ni) {
    cmb_shear();
    standalone::positive(k, "k [h/Mpc]");
    cmb_multipole(l);
    standalone::bin(ni, redshift.shear_nbin);
    return dlnC_ks_dlnk_tomo_limber_cpp(k, l, ni);
  }, py::arg("k"), py::arg("l"), py::arg("ni"));
  m.def("dlnC_ks_dlnk_tomo_limber", [](py::object k, py::object l) {
    cmb_shear();
    return dlnC_ks_dlnk_tomo_limber_cpp(positive_column(k, "k [h/Mpc]"), cmb_multipoles(l));
  }, py::arg("k"), py::arg("l"));
  m.def("rf_C_ks_tomo_limber", [](double k, double l, int ni) {
    cmb_shear();
    standalone::positive(k, "k [h/Mpc]");
    cmb_multipole(l);
    standalone::bin(ni, redshift.shear_nbin);
    return RF_C_ks_tomo_limber_cpp(k, l, ni);
  }, py::arg("k"), py::arg("l"), py::arg("ni"));
  m.def("rf_C_ks_tomo_limber", [](py::object k, py::object l) {
    cmb_shear();
    return RF_C_ks_tomo_limber_cpp(positive_column(k, "k [h/Mpc]"), cmb_multipoles(l));
  }, py::arg("k"), py::arg("l"));
  m.def("dlnw_ks_dlnk_tomo", [](double k) {
    cmb_shear(true);
    standalone::positive(k, "k [h/Mpc]");
    return dlnw_ks_dlnk_tomo_cpp(k);
  }, py::arg("k"));
  m.def("dlnw_ks_dlnk_tomo", [](py::object k) {
    cmb_shear(true);
    return dlnw_ks_dlnk_tomo_cpp(positive_column(k, "k [h/Mpc]"));
  }, py::arg("k"));
  m.def("rf_w_ks_tomo", [](double k, int nt, int ni) {
    cmb_shear(true);
    standalone::positive(k, "k [h/Mpc]");
    standalone::bin(nt, Ntable.Ntheta);
    standalone::bin(ni, redshift.shear_nbin);
    return RF_w_ks_tomo_cpp(k, nt, ni);
  }, py::arg("k"), py::arg("nt"), py::arg("ni"));
  m.def("rf_w_ks_tomo", [](py::object k) {
    cmb_shear(true);
    return RF_w_ks_tomo_cpp(positive_column(k, "k [h/Mpc]"));
  }, py::arg("k"));

  // Cluster configuration and array-valued selection functions.
  m.def("reset_cluster", &reset_cluster_struct, "Reset cluster model and caches.");
  m.def("init_accuracy_boost_cluster", [](double cg, double cc, double cs, double n) {
    standalone::positive(cg, "integration_accuracy_cg");
    standalone::positive(cc, "integration_accuracy_cc");
    standalone::positive(cs, "integration_accuracy_cs");
    standalone::positive(n, "integration_accuracy_n");
    init_accuracy_boost_cluster(cg, cc, cs, n);
  }, py::arg("integration_accuracy_cg")=1.0, py::arg("integration_accuracy_cc")=1.0,
     py::arg("integration_accuracy_cs")=1.0, py::arg("integration_accuracy_n")=1.0);
  m.def("init_probes_cluster", [](const std::string& probes) {
    check_probe(probes, {"4x2pt_n", "6x2pt_n", "n", "n_cc", "n_cs",
      "cs", "cc", "cg", "3x2pt"});
    init_probes_cluster(probes);
  }, py::arg("possible_probes"));
  m.def("init_cluster_probes", [](int n, int cs, int cc, int cg) {
    choice(n,0,1,"N"); choice(cs,0,1,"cs");
    choice(cc,0,1,"cc"); choice(cg,0,1,"cg");
    init_cluster_probes(n,cs,cc,cg);
  }, py::arg("N"), py::arg("cs"), py::arg("cc"), py::arg("cg"));
  m.def("init_cluster_model", [](int mor, int kernel, int selection,
      int ytransform, int include_ia, double magnification) {
    choice(mor,0,0,"mor_model"); choice(kernel,0,1,"kernel_mode");
    choice(selection,0,2,"selection_model"); choice(ytransform,0,1,"ytransform");
    choice(include_ia,0,2,"include_ia"); standalone::finite(magnification, "magnification");
    init_cluster_model(mor,kernel,selection,ytransform,include_ia,magnification);
  }, py::arg("mor_model"), py::arg("kernel_mode"), py::arg("selection_model"),
     py::arg("ytransform"), py::arg("include_ia"), py::arg("magnification"));
  m.def("init_cluster_hmf_alpha_mode", [](int mode) {
    choice(mode,0,1,"hmf_alpha_mode");
    init_cluster_hmf_alpha_mode(mode);
  }, py::arg("hmf_alpha_mode"));
  m.def("init_cluster_adopt_limber", [](int cc, int cg) {
    choice(cc,0,1,"adopt_limber_cc"); choice(cg,0,1,"adopt_limber_cg");
    init_cluster_adopt_limber(cc,cg);
  }, py::arg("adopt_limber_cc"), py::arg("adopt_limber_cg"));
  m.def("init_cluster_richness_bins", [](py::object lower, py::object upper) {
    auto lo = owned_column(lower,"lambda_min");
    auto hi = owned_column(upper,"lambda_max");
    if (lo.n_elem != hi.n_elem || lo.n_elem > MAX_SIZE_ARRAYS ||
        lo.min() <= 0.0 || arma::any(hi <= lo)) {
      throw py::value_error("Require paired richness edges 0 < lambda_min < lambda_max");
    }
    init_cluster_richness_bins(lo,hi);
  }, py::arg("lambda_min"), py::arg("lambda_max"));
  m.def("set_cluster_zdist", [](py::object nofz, py::object lower,
      py::object upper, int convention) {
    standalone::accuracy();
    if (Ntable.nz_fine_sampling_factor < 1) {
      throw std::runtime_error("Initialize the redshift grid first");
    }
    const auto table = owned_matrix(nofz,"nofz");
    const auto lo = owned_column(lower,"zbin_min");
    const auto hi = owned_column(upper,"zbin_max");
    choice(convention,0,1,"zmid_convention");
    if (table.n_cols != lo.n_elem+1 || lo.n_elem != hi.n_elem ||
        lo.n_elem > MAX_SIZE_ARRAYS || lo.min() < 0.0 || arma::any(hi <= lo)) {
      throw py::value_error("Require z and selection columns matching the cluster redshift edges");
    }
    increasing_redshift(table);
    arma::Col<double> z = table.col(0);
    if (convention == CLUSTER_ZDIST_ZLOW) {
      for (arma::uword i=0; i+1<z.n_elem; ++i) {
        z(i) += 0.5*(table(i+1,0)-table(i,0));
      }
      z(z.n_elem-1) += 0.5*(table(z.n_elem-1,0)-table(z.n_elem-2,0));
      if (!z.is_finite() || arma::any(arma::diff(z) <= 0.0)) {
        throw py::value_error("Invalid converted redshift cell centers");
      }
    }
    for (arma::uword col=1; col<table.n_cols; ++col) {
      const arma::uvec positive = arma::find(table.col(col) > 0.0);
      if (table.col(col).min() < 0.0 || positive.is_empty() ||
          z(std::min(positive(positive.n_elem-1)+1,z.n_elem-1)) <= std::max(z(0),1e-5)) {
        throw py::value_error("Each cluster selection kernel needs nonnegative values and positive support");
      }
    }
    set_cluster_zdist(table,lo,hi,convention);
  }, py::arg("nofz"), py::arg("zbin_min"), py::arg("zbin_max"),
     py::arg("zmid_convention")=1,
     "Install selection probabilities versus redshift; columns are z followed by each cluster bin.");
  m.def("set_cluster_area", [](py::object area) {
    if (area.is_none()) {
      set_cluster_area(arma::Mat<double>());
      return;
    }
    const auto values = owned_matrix(area,"area");
    if (values.n_rows > 0) {
      if (values.n_cols != 2) {
        throw py::value_error("Area table must contain columns z, area [deg^2]");
      }
      increasing_redshift(values);
      if (values.col(1).min() < 0.0 || values.col(1).max() > 41253.0 ||
          values.col(1).max() == 0.0) {
        throw py::value_error("Survey area must lie between zero and full sky with positive support");
      }
    }
    set_cluster_area(values);
  }, py::arg("area")=py::none());
  m.def("init_cluster_pairs", [](py::object cg) {
    cluster_zdist();
    if (cluster.richness_nbin <= 0) {
      throw std::runtime_error("Initialize richness bins first");
    }
    const auto values = owned_column(cg,"cg_lens_bin");
    if (values.n_elem != static_cast<arma::uword>(cluster.zdist_nbin) ||
        arma::any(values < -1) || arma::any(values >= redshift.clustering_nbin) ||
        arma::any(values != arma::floor(values))) {
      throw py::value_error("Provide one lens-bin index per cluster bin (-1 for no matching lens)");
    }
    init_cluster_pairs(arma::conv_to<arma::Col<int>>::from(values));
  }, py::arg("cg_lens_bin"));
  m.def("set_nuisance_cluster_mor", [](py::object mor) {
    const auto values = owned_column(mor,"MOR");
    if (values.n_elem != cluster_nmor_lognormal ||
        !(values(2)>0.0 && values(2)*values(2)>0.0 && std::isfinite(values(2)*values(2)))) {
      throw py::value_error("MOR needs ln(lambda0), slope, positive scatter and redshift slope");
    }
    set_nuisance_cluster_mor(values);
  }, py::arg("MOR"));
  m.def("set_nuisance_cluster_selection", [](py::object sel) {
    const auto values = owned_column(sel,"SEL");
    if (values.n_elem != cluster_nselection ||
        (cluster.selection_model == CLUSTER_SELECTION_Y6 && !(values(2)>0.0))) {
      throw py::value_error("Require four selection parameters, with positive r0 for Y6");
    }
    set_nuisance_cluster_selection(values);
  }, py::arg("SEL"));
  m.def("get_cluster_ytransform_matrix", []() {
    check_theta(5);
    return compute_cluster_ytransform_matrix();
  }, "Angular-bin Y-transform matrix.");
  m.def("get_cluster_selection_factor", []() {
    cluster_zdist();
    check_theta();
    standalone::distance();
    if (cluster.selection_model == CLUSTER_SELECTION_Y6) {
      standalone::positive(cluster.selection[2],"r0");
    }
    return compute_cluster_selection_factor();
  }, "Scale-dependent selection factor [cluster redshift bin, theta bin].");
  m.def("cluster_warmup", []() {
    cluster_projection();
    cluster_warmup();
  });
  m.def("amin_cluster", [](int ni) {
    cluster_zdist();
    standalone::bin(ni,cluster.zdist_nbin);
    return amin_cluster(ni);
  }, py::arg("ni"));
  m.def("amax_cluster", [](int ni) {
    cluster_zdist();
    standalone::bin(ni,cluster.zdist_nbin);
    return amax_cluster(ni);
  }, py::arg("ni"));
  m.def("zmid_cluster", [](int ni) {
    cluster_zdist();
    standalone::bin(ni,cluster.zdist_nbin);
    return zmid_cluster(ni);
  }, py::arg("ni"));
  m.def("phi_cluster", [](double z, int ni) {
    cluster_zdist();
    valid_redshift(z);
    standalone::bin(ni,cluster.zdist_nbin);
    return phi_cluster_cpp(z,ni);
  }, py::arg("z"), py::arg("ni"));
  m.def("phi_cluster", [](py::object z) {
    cluster_zdist();
    const auto values = owned_column(z,"z");
    valid_redshift(values.min());
    return phi_cluster_cpp(values);
  }, py::arg("z"), "Cluster selection probabilities [z, cluster bin].");
  m.def("prob_richness_bin_given_m", [](double lnM, double z, int nl) {
    cluster_mor();
    standalone::bin(nl,cluster.richness_nbin);
    standalone::finite(lnM,"lnM");
    valid_redshift(z);
    return prob_richness_bin_given_m_cpp(lnM,z,nl);
  }, py::arg("lnM"), py::arg("z"), py::arg("nl"));
  m.def("prob_richness_bin_given_m", [](py::object lnM, py::object z) {
    cluster_mor();
    const auto redshifts = owned_column(z,"z");
    valid_redshift(redshifts.min());
    return prob_richness_bin_given_m_cpp(owned_column(lnM,"lnM"),redshifts);
  }, py::arg("lnM"), py::arg("z"), "Richness probabilities [lnM, z, richness bin]; M in Msun/h.");
  m.def("ncl_richness", [](double a, int nl) {
    cluster_projection();
    standalone::bin(nl,cluster.richness_nbin);
    standalone::scale(a);
    return ncl_richness_cpp(a,nl);
  }, py::arg("a"), py::arg("nl"));
  m.def("ncl_richness", [](py::object a) {
    cluster_projection();
    const auto values = owned_column(a,"a");
    valid_scales(values);
    return ncl_richness_cpp(values);
  }, py::arg("a"), "Cluster abundance [(c/H0)^-3], rows a and richness bins.");
  m.def("bcl_richness", [](double a, int nl) {
    cluster_projection();
    standalone::bin(nl,cluster.richness_nbin);
    standalone::scale(a);
    return bcl_richness_cpp(a,nl);
  }, py::arg("a"), py::arg("nl"));
  m.def("bcl_richness", [](py::object a) {
    cluster_projection();
    const auto values = owned_column(a,"a");
    valid_scales(values);
    return bcl_richness_cpp(values);
  }, py::arg("a"));
  m.def("pcm_1h_richness", [](double k, double a, int nl) {
    cluster_projection();
    standalone::bin(nl,cluster.richness_nbin);
    standalone::wavenumber(k); standalone::scale(a);
    return pcm_1h_richness_cpp(k,a,nl);
  }, py::arg("k"), py::arg("a"), py::arg("nl"));
  m.def("pcm_1h_richness", [](py::object k, py::object a) {
    cluster_projection();
    const auto scales = owned_column(a,"a");
    const auto waves = positive_column(k,"k");
    valid_scales(scales);
    return pcm_1h_richness_cpp(waves,scales);
  }, py::arg("k"), py::arg("a"), "One-halo cluster-matter power [k, a, richness bin], k in (c/H0)^-1.");
  m.def("nz_cluster", [](double z, int ni, int nl) {
    cluster_projection();
    cluster_bin(ni,nl); valid_redshift(z);
    return nz_cluster_cpp(z,ni,nl);
  }, py::arg("z"), py::arg("ni"), py::arg("nl"));
  m.def("nz_cluster", [](py::object z) {
    cluster_projection();
    const auto values = owned_column(z,"z");
    valid_redshift(values.min());
    return nz_cluster_cpp(values);
  }, py::arg("z"), "Normalized n(z) [z, cluster bin, richness bin].");
  m.def("g_cluster", [](double a, int ni, int nl) {
    cluster_projection();
    cluster_bin(ni,nl); standalone::scale(a);
    return g_cluster_cpp(a,ni,nl);
  }, py::arg("a"), py::arg("ni"), py::arg("nl"));
  m.def("g_cluster", [](py::object a) {
    cluster_projection();
    const auto values = owned_column(a,"a");
    valid_scales(values,false);
    return g_cluster_cpp(values);
  }, py::arg("a"));
  m.def("W_cluster", [](double a, int ni, int nl) {
    cluster_projection();
    cluster_bin(ni,nl); standalone::scale(a);
    if (a == 1.0) { throw py::value_error("a must be less than 1"); }
    return W_cluster_cpp(a,ni,nl);
  }, py::arg("a"), py::arg("ni"), py::arg("nl"));
  m.def("W_cluster", [](py::object a) {
    cluster_projection();
    const auto values = owned_column(a,"a");
    valid_scales(values,true);
    return W_cluster_cpp(values);
  }, py::arg("a"));
  m.def("W_mag_cluster", [](double a, int ni, int nl) {
    cluster_projection();
    cluster_bin(ni,nl); standalone::scale(a);
    if (a == 1.0) { throw py::value_error("a must be less than 1"); }
    return W_mag_cluster_cpp(a,ni,nl);
  }, py::arg("a"), py::arg("ni"), py::arg("nl"));
  m.def("W_mag_cluster", [](py::object a) {
    cluster_projection();
    const auto values = owned_column(a,"a");
    valid_scales(values,true);
    return W_mag_cluster_cpp(values);
  }, py::arg("a"));
  m.def("get_cs_redshift_bins", []() {
    cluster_zdist();
    if (cluster.richness_nbin <= 0) {
      throw std::runtime_error("Initialize cluster richness bins first");
    }
    return cs_bins();
  });
  m.def("get_cg_redshift_bins", []() {
    cluster_zdist();
    if (cluster.richness_nbin <= 0) {
      throw std::runtime_error("Initialize cluster richness bins first");
    }
    return cg_bins();
  });
  m.def("get_cc_richness_bins", []() {
    cluster_zdist();
    if (cluster.richness_nbin <= 0) {
      throw std::runtime_error("Initialize cluster richness bins first");
    }
    return cc_richness_bins();
  });
  m.def("w_gammat_cluster_tomo", []() {
    cluster_shear(true);
    return w_gammat_cluster_tomo_cpp();
  }, "Cluster shear [theta, richness, cluster bin, source bin].");
  m.def("w_sigma_cluster_tomo", []() {
    cluster_shear(true,true);
    if (cluster.selection_model == CLUSTER_SELECTION_Y6) {
      standalone::positive(cluster.selection[2],"r0");
    }
    return w_sigma_cluster_tomo_cpp();
  }, "Cluster shear with configured Y transform, selection and shear calibration.");
  m.def("w_cc_tomo", [](int limber) {
    cluster_projection(); check_theta();
    choice(limber,0,1,"limber");
    return w_cc_tomo_cpp(limber);
  }, py::arg("limber")=1);
  m.def("w_cg_tomo", [](int limber) {
    cluster_galaxy(true);
    choice(limber,0,1,"limber");
    return w_cg_tomo_cpp(limber);
  }, py::arg("limber")=1);
  m.def("N_cluster_tomo", []() {
    cluster_projection();
    if (cluster.area_nz == 0) {
      standalone::positive(survey.area,"survey area");
    } else if (cluster.area_table[0][0] > cluster.zdist_zall[RANGE_MIN] ||
               cluster.area_table[0][cluster.area_nz-1] < cluster.zdist_zall[RANGE_MAX]) {
      throw py::value_error("The area table must cover the cluster sample");
    }
    return N_cluster_tomo_cpp();
  }, "Expected cluster counts [richness bin, cluster redshift bin].");
  m.def("C_cs_tomo_limber", [](double l, int nl, int ni, int ns) {
    cluster_shear();
    standalone::positive(l,"l");
    cluster_bin(ni,nl); standalone::bin(ns,redshift.shear_nbin);
    return C_cs_tomo_limber_cpp(l,nl,ni,ns);
  }, py::arg("l"), py::arg("nl"), py::arg("ni"), py::arg("ns"));
  m.def("C_cs_tomo_limber", [](py::object l) {
    cluster_shear();
    auto ell = owned_column(l,"l");
    standalone::multipoles(ell);
    return C_cs_tomo_limber_cpp(ell);
  }, py::arg("l"));
  m.def("C_cc_tomo_limber", [](double l, int nl1, int nl2, int ni) {
    cluster_projection();
    standalone::positive(l,"l");
    cluster_bin(ni,nl1); standalone::bin(nl2,cluster.richness_nbin);
    return C_cc_tomo_limber_cpp(l,nl1,nl2,ni);
  }, py::arg("l"), py::arg("nl1"), py::arg("nl2"), py::arg("ni"));
  m.def("C_cc_tomo_limber", [](py::object l) {
    cluster_projection();
    auto ell = owned_column(l,"l");
    standalone::multipoles(ell);
    return C_cc_tomo_limber_cpp(ell);
  }, py::arg("l"));
  m.def("C_cg_tomo_limber", [](double l, int nl, int ni, int ng) {
    cluster_galaxy();
    standalone::positive(l,"l");
    cluster_bin(ni,nl); standalone::bin(ng,redshift.clustering_nbin);
    return C_cg_tomo_limber_cpp(l,nl,ni,ng);
  }, py::arg("l"), py::arg("nl"), py::arg("ni"), py::arg("ng"));
  m.def("C_cg_tomo_limber", [](py::object l) {
    cluster_galaxy();
    auto ell = owned_column(l,"l");
    standalone::multipoles(ell);
    return C_cg_tomo_limber_cpp(ell);
  }, py::arg("l"));
}
}
