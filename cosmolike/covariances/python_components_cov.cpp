#include <carma.h>
#include "gaussian_interface_cov.hpp"
#include "gaussian_wrapper_cov.hpp"
#include "covariance_wrapper_cov.hpp"
#include "notebook_bindings_cov.hpp"

namespace py = pybind11;
namespace cosmolike_interface {

// ---------------------------------------------------------------------------
// Notebook bindings of the covariance components and matrix assemblers.
//
// Python conversion is kept here, apart from the Armadillo calculations.
// Each binding checks rank and copies its arguments before calling C++.
//
// These functions are registered on the module that bind_covariance
// receives (generic_interface_cov.cpp). Its covariance submodule holds the
// production functions of the same names (components_interface_cov.cpp,
// matrix_interface_cov.cpp), which borrow C-contiguous float64 or int32
// NumPy arrays without copying and reject any other array. Both layers
// call the same C routines.
//
// Every lambda below follows the same three steps:
//   1. notebook_input_cov checks the rank of each array argument and
//      copies it into a private, owning arma::Col (rank 1), arma::Mat
//      (rank 2) or arma::Cube (rank 3), as float64 for physical values and
//      int32 for IDs. C-order, Fortran-order, sliced and read-only NumPy
//      arrays are all accepted, and the caller's array is never modified.
//   2. The *_cpp wrapper (components_wrapper_cov.cpp or
//      covariance_wrapper_cov.cpp) checks shapes and domains and calls C.
//   3. CARMA exports the returned Armadillo object as a NumPy array whose
//      memory belongs to a capsule, a small Python object that frees the
//      Armadillo storage when the last array using it disappears. The
//      result therefore stays valid after later calls. Its shape is the
//      Armadillo shape, for example [n_rows,n_cols], and it keeps
//      Armadillo's column-major (Fortran) memory order. Indexing is
//      unaffected, but the C-order production functions need
//      np.ascontiguousarray of a 2D or 3D result.
// CARMA exports an arma::Col as a 2D [n,1] array; reshape(-1) returns the
// 1D [n] view of it that Python callers expect. pybind11 converts scalar
// arguments itself, and py::arg("name") = value sets a keyword default.
// The comment above each binding lists its shapes; the docstrings, which
// Python's help() shows, add units and scope.
// ---------------------------------------------------------------------------

void bind_covariance_components(py::module_& module)
{
  module.def("covariance_ssc_mask_variance", [](
          const py::object& mask_cl,
          const double area_sr,
          const py::object& distance,
          const py::object& power) {
        const arma::Col<double> mask_cl_input =
            notebook_input_cov<arma::Col<double>>(mask_cl, 1);
        const arma::Col<double> distance_input =
            notebook_input_cov<arma::Col<double>>(distance, 1);
        const arma::Mat<double> power_input =
            notebook_input_cov<arma::Mat<double>>(power, 2);
        const arma::Col<double> result = covariance_ssc_mask_variance_cpp(
            mask_cl_input,
            area_sr, distance_input, power_input);
        return carma::col_to_arr(result).attr("reshape")(-1);
      },
      "Long-mode Limber background strength [nnode], in c/H0 length units.",
      py::arg("mask_cl"), py::arg("area_sr"),
      py::arg("distance"), py::arg("power"));

  // distance [nnode], signal [nrow], and pair_window, mean_window and
  // power_response [nrow,nnode] -> response [nrow,nnode].
  module.def("covariance_ssc_shell_response", [](
          const py::object& distance,
          const py::object& signal,
          const py::object& pair_window,
          const py::object& mean_window,
          const py::object& power_response) {
        const arma::Col<double> distance_input =
            notebook_input_cov<arma::Col<double>>(distance, 1);
        const arma::Col<double> signal_input =
            notebook_input_cov<arma::Col<double>>(signal, 1);
        const arma::Mat<double> pair_window_input =
            notebook_input_cov<arma::Mat<double>>(pair_window, 2);
        const arma::Mat<double> mean_window_input =
            notebook_input_cov<arma::Mat<double>>(mean_window, 2);
        const arma::Mat<double> power_response_input =
            notebook_input_cov<arma::Mat<double>>(power_response, 2);
        return covariance_ssc_shell_response_cpp(
            distance_input,
            signal_input, pair_window_input, mean_window_input,
            power_response_input);
      },
      "Observable response [nrow,nnode], including projected mean subtraction.",
      py::arg("distance"), py::arg("signal"),
      py::arg("pair_window"), py::arg("mean_window"),
      py::arg("power_response"));

  // a [na], k [na,nk], lnm_edges [npanel+1] -> tuple (I11 [na,nk],
  // moments [5,na,nk*(nk+1)/2] or None).
  module.def("covariance_halo_moments", [](
          const py::object& a,
          const py::object& k,
          const py::object& lnm_edges,
          const int nquad,
          const bool pair_moments) {
        const arma::Col<double> a_input =
            notebook_input_cov<arma::Col<double>>(a, 1);
        const arma::Mat<double> k_input =
            notebook_input_cov<arma::Mat<double>>(k, 2);
        const arma::Col<double> lnm_edges_input =
            notebook_input_cov<arma::Col<double>>(lnm_edges, 1);
        return covariance_halo_moments_cpp(
            a_input, k_input,
            lnm_edges_input, nquad, pair_moments);
      },
      "Return I11 [na,nk] and moments [5,na,nk*(nk+1)/2]. "
      "pair_moments=False omits pair sums and returns (I11, None). "
      "Both use the cb halo convention.",
      py::arg("a"), py::arg("k"),
      py::arg("lnm_edges"), py::arg("nquad"),
      py::arg("pair_moments") = true);

  // k [nk] -> power [nk]; k [nrow,ncol] -> power [nrow,ncol]. The
  // trailing return type -> py::object lets one lambda return either rank;
  // py::cast converts the matrix result with CARMA.
  module.def("covariance_power",
      [](const double a, const py::object& k,
         const bool linear) -> py::object {
        if (py::cast<int>(k.attr("ndim")) == 1) {
          const arma::Col<double> grid =
              notebook_input_cov<arma::Col<double>>(k, 1);
          const arma::Col<double> result =
              covariance_power_vector_cpp(a, grid, linear);
          return carma::col_to_arr(result).attr("reshape")(-1);
        }
        const arma::Mat<double> grid =
            notebook_input_cov<arma::Mat<double>>(k, 2);
        return py::cast(covariance_power_cpp(a, grid, linear));
      },
      "Read a k vector or matrix at one a; preserve its physical axes.",
      py::arg("a"), py::arg("k"), py::arg("linear") = true);

  // log10k [nrow,ncol] -> linear power [nrow,ncol]; the scalar shift
  // carries the per-shell factor: k = 10^(log10k+shift). Same contract as
  // the production binding of the same name.
  module.def("covariance_power_logk",
      [](const double a, const py::object& log10k,
         const double shift) -> py::object {
        const arma::Mat<double> grid =
            notebook_input_cov<arma::Mat<double>>(log10k, 2);
        return py::cast(covariance_power_logk_cpp(a, grid, shift));
      },
      "Linear power for a base-10 log-wavenumber matrix plus one shift.",
      py::arg("a"), py::arg("log10k"), py::arg("shift"));

  // Fused form: P(|K+Q|) evaluated block by block from the log table;
  // bit-for-bit covariance_power_logk + covariance_tree_averages.
  module.def("covariance_tree_averages_logk",
      [](const py::object& k, const py::object& pk,
         const py::object& corner, const py::object& weight,
         const double a, const py::object& log10s,
         const double shift) -> py::object {
        return py::cast(covariance_tree_averages_logk_cpp(
            notebook_input_cov<arma::Mat<double>>(k, 2),
            notebook_input_cov<arma::Mat<double>>(pk, 2),
            notebook_input_cov<arma::Col<double>>(corner, 1),
            notebook_input_cov<arma::Col<double>>(weight, 1),
            a,
            notebook_input_cov<arma::Mat<double>>(log10s, 2),
            shift));
      },
      "Planar P/B/T averages [3,npair] from the log table plus one shift.",
      py::arg("k"), py::arg("pk"), py::arg("corner"), py::arg("weight"),
      py::arg("a"), py::arg("log10s"), py::arg("shift"));

  // k and pk [2,npair], corner and weight [nangle], ps [npair,nangle]
  // -> averages [3,npair]: <P>, <B_tree>, <T_tree>.
  module.def("covariance_tree_averages", [](
          const py::object& k,
          const py::object& pk,
          const py::object& corner,
          const py::object& weight,
          const py::object& ps) {
        const arma::Mat<double> k_input =
            notebook_input_cov<arma::Mat<double>>(k, 2);
        const arma::Mat<double> pk_input =
            notebook_input_cov<arma::Mat<double>>(pk, 2);
        const arma::Col<double> corner_input =
            notebook_input_cov<arma::Col<double>>(corner, 1);
        const arma::Col<double> weight_input =
            notebook_input_cov<arma::Col<double>>(weight, 1);
        const arma::Mat<double> ps_input =
            notebook_input_cov<arma::Mat<double>>(ps, 2);
        return covariance_tree_averages_cpp(
            k_input, pk_input,
            corner_input, weight_input, ps_input);
      },
      "Planar P/B/T averages [3,npair] from supplied linear-power inputs.",
      py::arg("k"), py::arg("pk"),
      py::arg("corner"), py::arg("weight"),
      py::arg("ps"));

  // pk and i11 [2,npoint], moments [5,npoint], tree [3,npoint]
  // -> terms [5,npoint].
  module.def("covariance_halo_trispectrum", [](
          const py::object& pk,
          const py::object& i11,
          const py::object& moments,
          const py::object& tree) {
        const arma::Mat<double> pk_input =
            notebook_input_cov<arma::Mat<double>>(pk, 2);
        const arma::Mat<double> i11_input =
            notebook_input_cov<arma::Mat<double>>(i11, 2);
        const arma::Mat<double> moments_input =
            notebook_input_cov<arma::Mat<double>>(moments, 2);
        const arma::Mat<double> tree_input =
            notebook_input_cov<arma::Mat<double>>(tree, 2);
        return covariance_halo_trispectrum_cpp(
            pk_input,
            i11_input, moments_input, tree_input);
      },
      "Return five halo terms [5,npoint]: 1h,2h(13),2h(22),3h,4h.",
      py::arg("pk"), py::arg("i11"),
      py::arg("moments"), py::arg("tree"));

  // inputs [6,npoint] -> [2,npoint]: P_halo and dP/d(delta_b).
  module.def("covariance_halo_response", [](
          const py::object& inputs,
          const double growth_coefficient,
          const double dilation_coefficient,
          const bool fractional) {
        const arma::Mat<double> inputs_input =
            notebook_input_cov<arma::Mat<double>>(inputs, 2);
        return covariance_halo_response_cpp(
            inputs_input,
            growth_coefficient, dilation_coefficient, fractional);
      },
      "Return halo power and dimensional response [2,npoint].",
      py::arg("inputs"), py::arg("growth_coefficient"),
      py::arg("dilation_coefficient"), py::arg("fractional") = true);

  // left [nleft,nnode], right [nright,nnode], weight [nnode]
  // -> [nleft,nright].
  module.def("covariance_project_connected", [](
          const py::object& probes,
          const py::object& pair_window,
          const py::object& projected,
          const py::object& measure) {
        const arma::Col<int> probes_input =
            notebook_input_cov<arma::Col<int>>(probes, 1);
        const arma::Mat<double> pair_window_input =
            notebook_input_cov<arma::Mat<double>>(pair_window, 2);
        const arma::Cube<double> projected_input =
            notebook_input_cov<arma::Cube<double>>(projected, 3);
        const arma::Col<double> measure_input =
            notebook_input_cov<arma::Col<double>>(measure, 1);
        return covariance_project_connected_cpp(
            probes_input,
            pair_window_input, projected_input, measure_input);
      },
      R"doc(Project a connected matter table through every catalog pair.

probes[observable] is int32: 0 xi+, 1 xi-, 2 gamma_t, 3 w.
pair_window[observable,node] contains W_A*W_B in (c/H0)^-2.
projected[4*nbin,4*nbin,node] contains the already angularly/band-projected
matter trispectrum in (c/H0)^9, with bin inside probe on both axes.
Only its probe/bin upper triangle is consumed and mirrored in the result.
measure[node] supplies dchi/(area*f_K^6), in (c/H0)^-5. These three arrays
are float64 and share their radial nodes. Signed inputs are
retained. The common matter model and its approximations belong to the
caller; this operation does not compute halo physics or add SSC/noise.

Returns an owned symmetric [nobservable*nbin,nobservable*nbin] matrix,
with bin inside observable. Every entry retains increasing radial-node
sum order. No input or cosmology/likelihood state is changed.
)doc",
      py::arg("probes"), py::arg("pair_window"),
      py::arg("projected"), py::arg("measure"));

  // spectra [nell,nfield,nfield], noise [nfield], rows [nobs,3] int32,
  // operators [4,nbin,nell], pair_area_sr2 [nbin], optional b_spectra
  // like spectra -> [nobs*nbin,nobs*nbin]. noise holds white-noise powers
  // in steradians: 1/n and sigma_e^2/n, with n per steradian.
}
}
