#ifndef COSMOLIKE_COSMO2D_WRAPPER_HPP
#define COSMOLIKE_COSMO2D_WRAPPER_HPP

#include <carma.h>
#include <armadillo>
#include <cstdlib>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <spdlog/spdlog.h>
#include <vector>

namespace cosmolike_interface
{

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Stack a field of equally shaped cubes into a 4d numpy array:
//
//   cubes -> pybind11::list of carma-converted arrays -> np.stack(axis = 0)
//     -> np.asfortranarray (the declared f_style return type)
//
// The 4d analogue of to_np3d (cosmo2D_scuts_wrapper.cpp), used by the
// batch wrappers whose per-k output is a (rows, cols, slices) cube.
//
// Parameters:
//   cubes - field of equally shaped (rows, cols, slices) cubes; a shape
//       mismatch aborts (spdlog::critical + exit)
//
// Returns:
//   Fortran-ordered numpy array of shape (n_elem, rows, cols,
//   slices); an empty field gives a (0, 0, 0, 0) array
// ---------------------------------------------------------------------------
inline pybind11::array_t<double,pybind11::array::f_style> to_np4d(
    const arma::field<arma::Cube<double>>& cubes
  )
{
  if (0 == cubes.n_elem) {
    return pybind11::array_t<double, pybind11::array::f_style>(
        std::vector<int>{0, 0, 0, 0});
  }
  const arma::Cube<double>& first_cube = cubes(0);
  const int n_rows = static_cast<int>(first_cube.n_rows);
  const int n_cols = static_cast<int>(first_cube.n_cols);
  const int n_slices = static_cast<int>(first_cube.n_slices);
  const int n_cubes = static_cast<int>(cubes.n_elem);

  // All cubes must have the same shape.
  for (int cube_index = 1; cube_index < n_cubes; ++cube_index) {
    const arma::Cube<double>& current_cube = cubes(cube_index);
    const int current_rows = static_cast<int>(current_cube.n_rows);
    const int current_cols = static_cast<int>(current_cube.n_cols);
    const int current_slices = static_cast<int>(current_cube.n_slices);
    if (current_rows != n_rows || current_cols != n_cols ||
        current_slices != n_slices) {
      spdlog::critical("{}: incompatible array structure", "to_np4d");
      exit(1);
    }
  }

  // first: do a list of cubes
  pybind11::list cube_list;
  for (int cube_index = 0; cube_index < n_cubes; ++cube_index) {
    cube_list.append(carma::cube_to_arr(cubes(cube_index)));
  }

  // second: stack the list of cubes into 4d np tensor
  pybind11::module_ np = pybind11::module_::import("numpy");
  pybind11::array stacked = np.attr("stack")(
      cube_list, pybind11::arg("axis") = 0).cast<pybind11::array>();

  // last: ensure Fortran-contiguous output to match the return type (f_style).
  pybind11::array fortran_array = np.attr("asfortranarray")(stacked)
      .cast<pybind11::array>();
  return fortran_array.cast<
      pybind11::array_t<double, pybind11::array::f_style>>();
}

// ---------------------------------------------------------------------------
// Bin centers and real-space (theta-binned) projections
// ---------------------------------------------------------------------------

arma::Col<double> get_binning_real_space();

arma::Col<double> get_binning_fourier_space();

pybind11::tuple xi_pm_tomo_cpp();

arma::Cube<double> w_gammat_tomo_cpp();

arma::Cube<double> w_gg_tomo_cpp();


// ---------------------------------------------------------------------------
// Fourier-space C_l: shear-shear (EE, BB tuple)
// ---------------------------------------------------------------------------

pybind11::tuple C_ss_tomo_limber_cpp(
    const double l, 
    const int ni, 
    const int nj
  );

pybind11::tuple C_ss_tomo_limber_cpp(
    const arma::Col<double> l
  );

// ---------------------------------------------------------------------------
// Fourier-space C_l: galaxy-galaxy lensing
// ---------------------------------------------------------------------------

arma::Mat<double> gs_bins();

double C_gs_tomo_limber_cpp(
    const double l, 
    const int ni, 
    const int nj
  );

arma::Cube<double> C_gs_tomo_limber_cpp(
    const arma::Col<double> l
  );


// ---------------------------------------------------------------------------
// Fourier-space C_l: galaxy clustering (auto pairs)
// ---------------------------------------------------------------------------

double C_gg_tomo_limber_cpp(const double l, const int ni);

arma::Cube<double> C_gg_tomo_limber_cpp(const arma::Col<double> l);

arma::Cube<double> C_gg_tomo_cpp(const arma::Col<double> l);

// ---------------------------------------------------------------------------
// Fourier-space C_l: galaxy x CMB lensing
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Fourier-space C_l: CMB lensing x shear
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Fourier-space C_l: CMB lensing auto
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

}  // namespace cosmolike_interface
#endif // HEADER GUARD
