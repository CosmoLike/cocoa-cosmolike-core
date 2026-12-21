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
// Stack a field of equally shaped cubes into a 4d numpy array:
//
//   cubes -> pybind11::list of carma-converted arrays -> np.stack(axis = 0)
//     -> np.asfortranarray (the declared f_style return type)
//
// The 4d analogue of to_np3d (cmb_data_vector/cosmo2D_scuts_wrapper_cmb.cpp),
// used by the batch wrappers whose per-k output is a (rows, cols, slices)
// cube.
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

  // first: do a list of cubes. cubes is const, so cube_to_arr takes its
  // copying overload: each numpy array owns a heap copy of its cube.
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
// The projections below are dimensionless; the leading axis is the
// angular bin, the trailing axes the tomographic bins.

// Bin-center angles in arcmin, length Ntable.Ntheta.
arma::Col<double> get_binning_real_space();

// Band-center multipoles like.ell, length like.Ncl.
arma::Col<double> get_binning_fourier_space();

// (xi+, xi-) arrays of shape (Ntheta, shear_nbin, shear_nbin), both
// orderings of each source pair filled.
pybind11::tuple xi_pm_tomo_cpp();

// gamma_t, shape (Ntheta, clustering_nbin, shear_nbin); only the
// enumerated (lens, source) pairs are filled.
arma::Cube<double> w_gammat_tomo_cpp();

// w(theta), shape (Ntheta, clustering_nbin, clustering_nbin); only the
// diagonal (auto pairs) is filled.
arma::Cube<double> w_gg_tomo_cpp();


// ---------------------------------------------------------------------------
// Fourier-space C_l: shear-shear (EE, BB tuple)
// ---------------------------------------------------------------------------
// The C_l below are dimensionless; the leading axis of every array
// overload is the multipole.

// (EE, BB) doubles at one multipole for source pair (ni, nj), either order.
pybind11::tuple C_ss_tomo_limber_cpp(
    const double l, // angular multipole
    const int ni,   // first source-bin index
    const int nj    // second source-bin index
  );

// (EE, BB) arrays of shape (nell, shear_nbin, shear_nbin); only the
// enumerated Z1 <= Z2 ordering is filled.
pybind11::tuple C_ss_tomo_limber_cpp(
    const arma::Col<double> l
  );

// ---------------------------------------------------------------------------
// Fourier-space C_l: galaxy-galaxy lensing
// ---------------------------------------------------------------------------

// Matrix (ggl_Npowerspectra, 2): row nz = (lens bin, source bin).
arma::Mat<double> gs_bins();

// C_l^gs at one multipole for lens bin ni and source bin nj; 0 for a
// pair outside the ggl list.
double C_gs_tomo_limber_cpp(
    const double l, // angular multipole
    const int ni,   // lens-bin index
    const int nj    // source-bin index
  );

// Cube (nell, clustering_nbin, shear_nbin); only enumerated ggl pairs filled.
arma::Cube<double> C_gs_tomo_limber_cpp(
    const arma::Col<double> l
  );


// ---------------------------------------------------------------------------
// Fourier-space C_l: galaxy clustering (auto pairs)
// ---------------------------------------------------------------------------

// Limber C_l^gg at one multipole for the auto pair (ni, ni).
double C_gg_tomo_limber_cpp(
    const double l, // angular multipole
    const int nz    // lens-bin index
  );

// Limber cube (nell, clustering_nbin, clustering_nbin), diagonal only.
arma::Cube<double> C_gg_tomo_limber_cpp(const arma::Col<double> l);

// Same shape, Limber plus the non-Limber correction (C_gg_tomo_ells, the
// Fourier gg call when like.adopt_limber[0] = 0).
arma::Cube<double> C_gg_tomo_cpp(const arma::Col<double> l);

// Galaxy-shear projection with the non-Limber correction, as in C_gg_tomo_cpp.
arma::Cube<double> C_gs_tomo_cpp(const arma::Col<double>& l);

// Galaxy clustering including autos and both orderings of the selected
// cross-bin pairs, using the configured Limber/non-Limber choice.
arma::Cube<double> C_gg_cross_tomo_cpp(const arma::Col<double>& l);

// CMB-lensing spectra (gk, ks, kk): cmb_data_vector/cosmo2D_wrapper_cmb.hpp

}  // namespace cosmolike_interface
#endif // HEADER GUARD
