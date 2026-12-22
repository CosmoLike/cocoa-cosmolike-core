// Notebook setup in dependency order: angular sampling, lens and source
// distributions, galaxy bias and intrinsic alignments, then optional tables.
#include <carma.h>
#include <hdf5.h>
#include <array>
#include <limits>
#include <filesystem>
#include <set>
#include <boost/algorithm/string.hpp>
#include "cosmolike/generic_interface.hpp"
#include "cosmolike/standalone_inputs.hpp"
#include "cosmolike/standalone_checks.hpp"
#include "cosmolike/redshift_spline_interface.hpp"

namespace cosmolike_interface {
namespace py = pybind11;
using py::arg;

namespace {
void require(bool valid, const char* message)
{
  if (!valid) {
    throw py::value_error(message);
  }
}

int toggle(int enabled)
{
  require(enabled == 0 || enabled == 1, "Expected a switch of 0 or 1");
  return enabled;
}

int sample_size(int n)
{
  require(n > 0 && n <= MAX_SIZE_ARRAYS, "Invalid number of tomographic bins");
  return n;
}

arma::vec per_bin(py::handle input, const char* name, int bins)
{
  auto x = owned_column(input, name);
  if (bins < 1 || x.n_elem != static_cast<arma::uword>(bins)) {
    throw py::value_error(std::string(name) + " needs one value per tomographic bin");
  }
  return x;
}

arma::vec lens_values(py::handle input, const char* name)
{
  return per_bin(input, name, redshift.clustering_nbin);
}

arma::mat histogram(py::handle input, bool source)
{
  int bins = source ? redshift.shear_nbin : redshift.clustering_nbin;
  auto data = owned_matrix(input, "nofz");
  require(bins > 0 && data.n_cols == static_cast<arma::uword>(bins + 1) &&
          data.n_rows <= INT_MAX,
          "Set the sample size first, then supply columns z, n_1(z), ..., n_B(z)");
  require(data.n_rows >= 3, "n(z) needs at least three redshift rows");
  const arma::vec z = data.col(0);
  require(z.min() >= 0.0 && z.is_sorted("strictascend"),
          "Redshifts must be nonnegative and strictly increasing");
  if (0 == Ntable.photoz_histogram_akima) {
    require(first_uneven_redshift_row(z.memptr(), z.n_elem) == z.n_elem,
            "The default n(z) reader needs uniform z rows. Resample on a "
            "uniform z grid, or call init_photoz_histogram_akima(1) "
            "before you declare the bin count");
  }
  for (int j = 1; j <= bins; ++j) {
    const auto density = data.col(j);
    // Use the same support threshold as validate_redshift_table.
    const arma::uvec support = arma::find(density > 0.999e-8 * density.max());
    require(density.min() >= 0.0 && support.n_elem >= 2 &&
            (!source || z[support.back()] > 1.001e-5),
            "Each n(z) needs nonnegative values and support of positive width");
  }
  return data;
}

arma::Col<int> pairs(py::handle input, bool cross)
{
  auto a = real_numeric_array(input, "pairs");
  require(a.ndim() == 1 && a.size() % 2 == 0 && a.size() <= INT_MAX,
          "Expected a flat list of bin pairs");
  if (!a.size()) return {};
  const auto x = owned_column(a, "pairs");
  require(x.min() >= 0 && x.max() < MAX_SIZE_ARRAYS &&
          arma::all(x == arma::floor(x)), "Invalid bin index");
  auto result = arma::conv_to<arma::Col<int>>::from(x);
  if (cross) {
    require(a.size()/2 <= GG_CROSS_MAX_PAIRS, "Too many gg cross pairs");
    for (arma::uword i = 0; i < x.n_elem; i += 2) {
      require(x[i] < x[i+1] && x[i+1] < redshift.clustering_nbin,
              "gg pairs require lens bins i < j");
    }
  } else {
    // Report a bad exclusion to Python before the native fatal check.
    // Callers can supply the list before declaring either sample size.
    for (arma::uword i = 0; i < x.n_elem; i += 2) {
      require(redshift.clustering_nbin <= 0 || x[i] < redshift.clustering_nbin,
              "Excluded lens index exceeds the loaded lens sample");
      require(redshift.shear_nbin <= 0 || x[i+1] < redshift.shear_nbin,
              "Excluded source index exceeds the loaded source sample");
    }
  }
  return result;
}

void bind_sampling(py::module_& m)
{
  m.def("init_survey_parameters", [](std::string name, double area, double sigma) {
    require(!name.empty() && name.size() < CHAR_MAX_SIZE, "Invalid survey name");
    standalone::positive(area, "area in square degrees");
    require(std::isfinite(sigma) && sigma >= 0., "Invalid ellipticity dispersion");
    init_survey(name, area, sigma);
  }, arg("surveyname"), arg("area"), arg("sigma_e"));
  m.def("init_probes", [](std::string probes) {
    boost::trim(probes);
    boost::to_lower(probes);
    static const std::set<std::string> choices = {"xi", "gammat", "wtheta",
      "2x2pt", "3x2pt", "xi_ggl", "xi_gg", "2x2pt_ss_sg", "2x2pt_ss_gg"};
    require(choices.contains(probes), "Unrecognized optical probe combination");
    init_probes(probes);
  }, arg("possible_probes"));
  m.def("init_binning", [](int count, double lo, double hi) {
    require(count > 0 && lo > 0 && hi > lo && std::isfinite(hi),
            "Angular bins require positive count and 0 < min < max in arcmin");
    init_binning_real_space(count, lo, hi);
  }, arg("ntheta_bins"), arg("theta_min_arcmin"), arg("theta_max_arcmin"));
  m.def("init_binning_fourier", [](int count, int lo, int hi, int cut) {
    require(count > 0 && lo > 0 && hi > lo && (cut == -1 || cut > 0),
            "Invalid multipole binning or shear cut");
    init_binning_fourier(count, lo, hi, cut);
  }, arg("nells"), arg("lmin"), arg("lmax"), arg("lmax_shear") = -1);
  m.def("init_binning_fourier_ells", [](py::handle ells, int cut) {
    auto x = owned_column(ells, "ells");
    standalone::multipoles(x);
    require(x.is_sorted("strictascend") && x.max() <= INT_MAX &&
            (cut == -1 || cut > 0), "Invalid multipole centers or shear cut");
    init_binning_fourier_ells(std::move(x), cut);
  }, arg("ells"), arg("lmax_shear") = -1);

  m.def("init_adopt_limber_gg", [](int x) { init_adopt_limber_gg(toggle(x)); },
        arg("adopt_limber_gg"));
  m.def("init_adopt_limber_gs", [](int x) { init_adopt_limber_gs(toggle(x)); },
        arg("adopt_limber_gs"));
  m.def("init_nonlimber_zmax", [](double z) {
    require(z >= 4 && std::isfinite(z) && 1./(1.+z) >= limits.a_min,
            "Non-Limber zmax must lie between 4 and the distance grid limit");
    init_nonlimber_zmax(z);
  }, arg("zmax") = 4.);
  m.def("get_nonlimber_zmax", []() { return Ntable.NL_zmax; });
  // Real-space transforms need the project's full multipole range.
  // Reject an incompatible cutoff before the native setter can exit.
  m.def("init_ntable_lmax", [](int lmax) {
    require(lmax > Ntable.LMIN_tab && lmax >= Ntable.LMAX_NOLIMBER &&
            (!get_use_lowrank_DD_GG() || lmax >= get_lowrank_DD_GG_lmax()) &&
            lmax < INT_MAX, "Invalid real-space multipole limit");
    init_ntable_lmax(lmax);
  }, arg("lmax"), "Set the highest multipole for real-space projections.");
  m.def("init_lmax_nonlimber", [](int lmax) {
    require(lmax >= 32 && lmax <= Ntable.LMAX, "Invalid non-Limber cap");
    init_lmax_nonlimber(lmax);
  }, arg("lmax"));
  m.def("init_nonlimber_tolerance", [](double gg, double gs) {
    require(std::isfinite(gg) && gg >= 0 && std::isfinite(gs) && gs >= 0,
            "Tolerances must be finite and nonnegative");
    init_nonlimber_tolerance(gg, gs);
  }, arg("gg_tol") = 0.002, arg("gs_tol") = 0.01);
  m.def("init_lowrank_nonlimber_gg", [](int flag, int rank, int cap) {
    require(rank >= 1 && rank <= 16 && cap >= 32 && cap <= Ntable.LMAX &&
            !(flag && get_include_HOD_GX()), "Invalid low-rank or HOD configuration");
    init_lowrank_nonlimber_gg(toggle(flag), rank, cap);
  }, arg("flag") = 0, arg("nrank") = 5, arg("lmax") = 150);
}

void bind_samples(py::module_& m)
{
  m.def("init_photoz_conventions", [](int interpolation, int zmid) {
    require(interpolation >= 0, "Invalid photo-z interpolation type");
    zmid = toggle(zmid);
    if (interpolation != Ntable.photoz_interpolation_type ||
        zmid != Ntable.photoz_zmid_convention) {
      if (const char* reason = histogram_reload_error(1)) {
        throw py::value_error(reason);
      }
      init_photoz_conventions(interpolation, zmid);
    }
  }, arg("interpolation_type"), arg("zmid_convention"));
  m.def("init_photoz_histogram_akima", [](int flag, int factor) {
    require(factor == 3 || factor == 5 || factor == 7, "Expected factor 3, 5 or 7");
    flag = toggle(flag);
    // Repeating the current choice reloads nothing. In particular a
    // notebook may still be preparing a different number of bins.
    if (flag != Ntable.photoz_histogram_akima ||
        factor != Ntable.photoz_histogram_akima_factor) {
      if (const char* reason = histogram_reload_error(flag)) {
        throw py::value_error(reason);
      }
      init_photoz_histogram_akima(flag, factor);
    }
  }, arg("enabled"), arg("preparation_factor") = 3);
  m.def("init_source_sample_size", [](int n) { set_source_sample_size(sample_size(n)); },
        arg("Ntomo"));
  m.def("init_lens_sample_size", [](int n) {
    n = sample_size(n);
    for (int pair = 0; pair < gg_cross_npairs; ++pair) {
      require(gg_cross_j[pair] < n,
              "Installed gg cross pair exceeds the new lens bin count");
    }
    set_lens_sample_size(n);
  }, arg("Ntomo"));
  m.def("set_source_sample", [](py::handle x) {
    standalone::accuracy();
    install_source_sample(histogram(x, true));
  }, arg("nofz"));
  m.def("set_lens_sample", [](py::handle x) {
    standalone::accuracy();
    install_lens_sample(histogram(x, false));
  }, arg("nofz"));
  m.def("init_ntomo_powerspectra", []() {
    require(redshift.shear_nbin > 0, "Declare the source sample first");
    require(redshift.clustering_nbin > 0 || !(like.probe[1] || like.probe[2]),
            "Galaxy probes require a lens sample");
    init_ntomo_powerspectra();
  });
  m.def("init_ggl_exclude", [](py::handle x) { init_ggl_exclude(pairs(x, false)); },
        arg("ggl_exclude"));
  m.def("init_gg_cross_pairs", [](py::handle x) { init_gg_cross_pairs(pairs(x, true)); },
        arg("pairs_flat"));
  m.def("set_nuisance_shear_photoz", [](py::handle x) {
    set_nuisance_shear_photoz(per_bin(x, "bias", redshift.shear_nbin));
  }, arg("bias"));
  m.def("set_nuisance_shear_calib", [](py::handle x) {
    set_nuisance_shear_calib(per_bin(x, "M", redshift.shear_nbin));
  }, arg("M"));
  m.def("set_nuisance_clustering_photoz", [](py::handle bias, py::handle stretch) {
    auto b = lens_values(bias, "bias");
    if (!stretch.is_none()) {
      auto s = lens_values(stretch, "stretch");
      require(s.min() > 0, "Photo-z stretches must be positive");
      set_nuisance_clustering_photoz_stretch(s);
    }
    set_nuisance_clustering_photoz(b);
  }, arg("bias"), arg("stretch") = py::none());
}

void bind_nuisance(py::module_& m)
{
  m.def("init_include_HOD_GX", [](int x) {
    require(!x || !get_use_lowrank_DD_GG(), "Disable low-rank gg before HOD");
    init_include_HOD_GX(toggle(x));
  }, arg("include_HOD_GX"));
  m.def("init_include_halo_IA", [](int x) {
    init_include_halo_IA(toggle(x));
  }, arg("include_halo_IA"));
  m.def("init_IA", [](int model, int evolution, int code) {
    require(evolution == NO_IA || evolution == IA_REDSHIFT_BINNING ||
            evolution == IA_REDSHIFT_EVOLUTION,
            "IA evolution needs 0, 2, or 3; value 1 needs a missing "
            "luminosity function");
    init_IA_fastpt(toggle(model), evolution, toggle(code));
  }, arg("ia_model"), arg("ia_redshift_evolution"), arg("ia_code"));
  m.def("set_nuisance_ia", [](py::handle a1, py::handle a2, py::handle bta) {
    auto x = owned_column(a1, "A1");
    auto y = owned_column(a2, "A2");
    auto b = owned_column(bta, "B_TA");
    const bool power = nuisance.IA == IA_REDSHIFT_EVOLUTION;
    const auto n = sample_size(redshift.shear_nbin);
    require(x.n_elem >= (power ? 2 : n) && y.n_elem >= (power ? 2 : n) &&
            b.n_elem >= (power ? 1 : n), "Incomplete IA amplitudes for the selected model");
    set_nuisance_IA(x, y, b);
  }, arg("A1"), arg("A2"), arg("B_TA"));
  m.def("init_bias", [](py::handle model) {
    const int last[] = {B1_POWER_LAW, B2_FROM_B1, BS2_FROM_B1, B3_FROM_B1,
                        BMAG_PER_BIN, BK_PER_BIN};
    auto x = owned_column(model, "bias_model");
    require(x.n_elem <= std::size(last), "Too many bias model switches");
    for (arma::uword i = 0; i < x.n_elem; ++i) {
      require(x[i] == std::trunc(x[i]) && x[i] >= 0 && x[i] <= last[i],
              "Invalid bias model switch");
    }
    init_bias(std::move(x));
  }, arg("bias_model"));
  m.def("set_nuisance_bias", [](py::handle b1, py::handle b2, py::handle mag,
                               py::handle b3, py::handle k) {
    const auto linear = lens_values(b1, "B1");
    const auto quadratic = lens_values(b2, "B2");
    const auto magnification = lens_values(mag, "B_MAG");
    const auto third = lens_values(b3, "B3nl");
    const auto nonlocal = lens_values(k, "BK");
    if (const char* reason = derived_tidal_bias_error(quadratic)) {
      throw py::value_error(reason);
    }
    set_nuisance_bias_fastpt(linear, quadratic, magnification, third, nonlocal);
  }, arg("B1"), arg("B2"), arg("B_MAG"), arg("B3nl"), arg("BK"));
  m.def("set_nuisance_bias_tidal", [](py::handle b1, py::handle b2, py::handle s2,
                                     py::handle mag, py::handle b3, py::handle k) {
    const auto linear = lens_values(b1, "B1");
    const auto quadratic = lens_values(b2, "B2");
    const auto tidal = lens_values(s2, "BS2");
    const auto magnification = lens_values(mag, "B_MAG");
    const auto third = lens_values(b3, "B3nl");
    const auto nonlocal = lens_values(k, "BK");
    require(like.galaxy_bias_model[GB_BS2] == BS2_PER_BIN,
            "Free BS2 needs a per-bin tidal bias model");
    bool any_b2 = false;
    bool any_bs2 = false;
    for (int i = 0; i < redshift.clustering_nbin; ++i) {
      any_b2 = any_b2 || !almost_equal(quadratic(i), 0.0);
      any_bs2 = any_bs2 || !almost_equal(tidal(i), 0.0);
    }
    require(like.galaxy_bias_model[GB_B2] == B2_FROM_B1 ||
            any_b2 || !any_bs2,
            "BS2 needs nonzero B2 in some bin or b2 from b1");
    set_nuisance_bias_fastpt_tidal(linear, quadratic, tidal,
                                  magnification, third, nonlocal);
  }, arg("B1"), arg("B2"), arg("BS2"), arg("B_MAG"), arg("B3nl"), arg("BK"));
}

// Imported FAST-PT spectra use row-major storage. The final two rows
// contain k and the linear spectrum in each table.
arma::vec spectra(py::handle input, int rows, int n, double lo, double hi, double cutoff)
{
  require(lo > 0 && hi > lo && std::isfinite(hi*cosmology.coverH0) &&
          std::isfinite(cutoff*cosmology.coverH0) && n >= 2 && n <= INT_MAX/rows,
          "Invalid FAST-PT range or table length");
  if (real_numeric_array(input, "PS").ndim() == 2) {
    auto a = owned_matrix(input, "PS");
    require(a.n_rows == rows && a.n_cols == n, "Incorrect FAST-PT matrix shape");
    return arma::vectorise(a.t());
  }
  auto a = owned_column(input, "PS");
  require(a.n_elem == rows*n, "Incorrect FAST-PT array length");
  return a;
}
// The native parser and HDF5 loader use fatal error paths. Check the
// standalone inputs first, including the same family names and aliases.
// Validate the library before the C reader releases the current grid.
// Each open HDF5 handle is closed even when a Python exception is raised.
class BaryonH5Handle {
public:
  BaryonH5Handle(hid_t id, herr_t (*close)(hid_t), const std::string& what)
      : id_(id), close_(close)
  {
    if (id_ < 0) {
      throw py::value_error("Cannot open HDF5 " + what);
    }
  }
  ~BaryonH5Handle() { close_(id_); }
  BaryonH5Handle(const BaryonH5Handle&) = delete;
  BaryonH5Handle& operator=(const BaryonH5Handle&) = delete;
  operator hid_t() const { return id_; }
private:
  hid_t id_;
  herr_t (*close_)(hid_t);
};

class BaryonH5Errors {
public:
  BaryonH5Errors()
  {
    saved_ = H5Eget_auto2(H5E_DEFAULT, &handler_, &data_) >= 0 &&
             H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr) >= 0;
  }
  ~BaryonH5Errors()
  {
    if (saved_) {
      H5Eset_auto2(H5E_DEFAULT, handler_, data_);
    }
  }
  BaryonH5Errors(const BaryonH5Errors&) = delete;
  BaryonH5Errors& operator=(const BaryonH5Errors&) = delete;
private:
  H5E_auto2_t handler_ = nullptr;
  void* data_ = nullptr;
  bool saved_ = false;
};

int baryon_axis_count(hid_t dataset, const char* attribute,
                       const std::string& name)
{
  const BaryonH5Handle count_attr(H5Aopen(dataset, attribute, H5P_DEFAULT),
      H5Aclose, name + "/" + attribute);
  const BaryonH5Handle space(H5Aget_space(count_attr), H5Sclose,
      name + " count dataspace");
  int count = 0;
  double exact = 0.0;
  if (H5Sget_simple_extent_npoints(space) != 1 ||
      H5Aread(count_attr, H5T_NATIVE_INT, &count) < 0 ||
      H5Aread(count_attr, H5T_NATIVE_DOUBLE, &exact) < 0 ||
      count < 2 || exact != static_cast<double>(count)) {
    throw py::value_error("Invalid HDF5 axis count in " + name);
  }
  return count;
}

// Read using the same float conversion as baryons.c, in bounded blocks
// rather than retaining a second full grid. In particular, a finite
// double that overflows on conversion to float must be rejected here.
template<class Check>
void validate_baryon_values(hid_t dataset, int rows, int columns,
                           const std::string& name, Check check)
{
  const BaryonH5Handle space(H5Dget_space(dataset), H5Sclose, name + " dataspace");
  const int rank = columns == 0 ? 1 : 2;
  hsize_t dims[2] = {};
  if (H5Sget_simple_extent_ndims(space) != rank ||
      H5Sget_simple_extent_dims(space, dims, nullptr) != rank ||
      dims[0] != static_cast<hsize_t>(rows) ||
      (rank == 2 && dims[1] != static_cast<hsize_t>(columns))) {
    throw py::value_error("Invalid HDF5 dataset shape for " + name);
  }
  const hsize_t width = rank == 1 ? 1 : dims[1];
  const size_t max_points = std::numeric_limits<size_t>::max()/sizeof(double);
  if (width > max_points || dims[0] > max_points/width) {
    throw py::value_error("HDF5 dataset is too large for the native interpolation grid");
  }

  constexpr hsize_t block = 16384;
  std::array<float, block> values;
  const hsize_t column_block = std::min(width, block);
  const hsize_t row_block = block/column_block;
  for (hsize_t row = 0; row < dims[0]; row += row_block) {
    for (hsize_t column = 0; column < width; column += column_block) {
      const hsize_t offset[2] = {row, column};
      const hsize_t count[2] = {
        std::min(row_block, dims[0]-row),
        std::min(column_block, width-column)
      };
      const hsize_t size = count[0]*count[1];
      if (H5Sselect_hyperslab(space, H5S_SELECT_SET, offset, nullptr,
                             count, nullptr) < 0) {
        throw py::value_error("Cannot select values in HDF5 " + name);
      }
      const BaryonH5Handle memory(H5Screate_simple(1, &size, nullptr),
          H5Sclose, name + " memory dataspace");
      if (H5Dread(dataset, H5T_NATIVE_FLOAT, memory, space, H5P_DEFAULT,
                  values.data()) < 0) {
        throw py::value_error("Cannot read HDF5 " + name);
      }
      for (hsize_t i = 0; i < size; ++i) {
        check(values[i]);
      }
    }
  }
}

int validate_baryon_axis(hid_t file, const std::string& name,
                         const char* count_name, bool redshift)
{
  const BaryonH5Handle dataset(H5Dopen2(file, name.c_str(), H5P_DEFAULT),
      H5Dclose, name);
  const int count = baryon_axis_count(dataset, count_name, name);
  double previous = -std::numeric_limits<double>::infinity();
  validate_baryon_values(dataset, count, 0, name, [&](float value) {
    if (!std::isfinite(value) || (redshift && !(value > -1.0f))) {
      throw py::value_error("Nonfinite or invalid coordinate in HDF5 " + name);
    }
    const double coordinate = redshift ? 1.0/(1.0 + static_cast<double>(value)) :
                                         static_cast<double>(value);
    if (!std::isfinite(coordinate) || !(coordinate > previous)) {
      throw py::value_error(redshift ? "Baryon snapshot redshifts must strictly decrease" :
                                       "Baryon log-k grid must strictly increase");
    }
    previous = coordinate;
  });
  return count;
}

void initialize_baryon_scenario(std::string sim, py::object path)
{
  require(sim.find('\0') == std::string::npos, "Invalid simulation label");
  const auto [name, tag] = get_baryon_sim_name_and_tag(std::move(sim), true);
  require(!name.empty() && tag >= 0, "Expected simulation name and nonnegative tag");
  const std::string canonical = name + "-" + std::to_string(tag);
  if (path.is_none()) {
    static const std::set<std::string> models = {"TNG100", "HzAGN", "mb2",
      "illustris", "eagle", "owls_AGN", "BAHAMAS"};
    require(models.contains(name) && tag >= 1 &&
            tag <= (name == "owls_AGN" || name == "BAHAMAS" ? 3 : 1),
            "Unknown built-in baryon scenario");
    init_baryons_contamination(canonical);
    return;
  }

  const std::string file = path.cast<std::string>();
  std::error_code error;
  require(file.find('\0') == std::string::npos &&
      std::filesystem::is_regular_file(file, error), "Missing baryon library");
  const std::string root = "/" + name;
  const std::string z_name = root + "/zBins";
  const std::string k_name = root + "/logkBins";
  const std::string r_name = root + "/logPkR/sim" + std::to_string(tag);
  require(std::max({z_name.size(), k_name.size(), r_name.size()}) < 1000,
          "Baryon scenario name exceeds the native HDF5 path limit");
  // Keep the checked file open for reading across the native load.
  // No global baryon state is changed by the validation.
  const BaryonH5Errors quiet_errors;
  const BaryonH5Handle h5file(H5Fopen(file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT),
      H5Fclose, file);
  const int na = validate_baryon_axis(h5file, z_name, "Na_bins", true);
  const int nk = validate_baryon_axis(h5file, k_name, "Nk_bins", false);
  const BaryonH5Handle ratio(H5Dopen2(h5file, r_name.c_str(), H5P_DEFAULT),
      H5Dclose, r_name);
  validate_baryon_values(ratio, nk, na, r_name, [&](float value) {
    if (!std::isfinite(value)) {
      throw py::value_error("Nonfinite baryon log-power ratio in HDF5 " + r_name);
    }
  });
  init_baryons_contamination(canonical, file);
}
} // namespace

void bind_standalone_samples(py::module_& m)
{
  bind_sampling(m);
  bind_samples(m);
  bind_nuisance(m);
  m.def("set_IA_PS", [](py::handle ps, double lo, double hi, double cutoff, int n) {
    set_IA_PS(spectra(ps, 12, n, lo, hi, cutoff), lo, hi, cutoff, n);
  }, arg("PS"), arg("kmin"), arg("kmax"), arg("cutoff"), arg("N"));
  m.def("set_bias_PS", [](py::handle ps, double lo, double hi, double cutoff,
                          double sigma4, int n) {
    standalone::finite(sigma4, "sigma4");
    set_bias_PS(spectra(ps, 8, n, lo, hi, cutoff), lo, hi, cutoff, sigma4, n);
  }, arg("PS"), arg("kmin"), arg("kmax"), arg("cutoff"), arg("sigma4"), arg("N"));
  m.def("init_baryons_contamination", &initialize_baryon_scenario,
      arg("sim"), arg("allsims") = py::none(),
      "Install a built-in or HDF5 baryonic power-ratio scenario.");
  m.def("reset_bary_struct", []() {
    reset_bary_struct();
    cosmology.random = RandomNumber::get_instance().get();
  });
}
} // namespace cosmolike_interface
