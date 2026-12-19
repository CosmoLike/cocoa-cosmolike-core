#include "dimensions_cov.hpp"
#include <climits>
#include <carma.h>
#include "notebook_bindings_cov.hpp"
#include <armadillo>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <spdlog/spdlog.h>
#include "spectra_wrapper_cov.hpp"
#include "cosmolike/IA.h"
#include "cosmolike/basics.h"
#include "cosmolike/cosmo3D.h"
#include "cosmolike/halo_model/halo.h"
#include "cosmolike/structs.h"
#include "gaussian_cov.h"
#include "nongaussian_cov.h"
#include "spectra_cov.h"

// Abort on invalid input like the data-vector layer: print through
// the shared logger, then end the process. No C++ exceptions.
using spdlog::critical;
using std::exit;
namespace py = pybind11;

namespace cosmolike_interface {

// ---------------------------------------------------------------------------
// Armadillo notebook wrapper of the covariance spectra.
//
// It follows the boundary path described at the top of
// covariances/gaussian_wrapper_cov.cpp. The binding copies ell and
// a_edges into owning Armadillo vectors (notebook_input_cov).
//
// The wrapper checks them and the initialized state, then calls the
// shared C spectrum routines, the same ones that the production interface
// calls. Checks print through the shared logger and end the process.
//
// CARMA exports each result as a self-contained NumPy array whose memory
// stays valid across later calls. Core units: distances in c/H0,
// wavenumbers in (c/H0)^-1 and matter power in (c/H0)^3.
// ---------------------------------------------------------------------------


// ---------------------------------------------------------------------------
// Inspect covariance spectra and their radial inputs in a notebook.
//
// PHYSICAL QUANTITY
// A Gaussian covariance pairs the fields of two measured spectra AB and
// CD as AC*BD + AD*BC, so it needs the angular power spectrum of every
// pair of catalogs, including pairs absent from the data vector.
//
// In the Limber approximation each one is a radial integral,
//
//   C_AB(ell) = integral dchi W_A W_B P((ell+1/2)/f_K, a) / f_K^2,
//
// evaluated on one common Gauss-Legendre rule over the supplied panels in
// scale factor (radial_inputs_cov, limber_spectra_cov). W_A is the radial
// window of field A and f_K the transverse comoving distance. The fields
// are the lens samples followed by the source samples.
//
// Optional terms of the signal:
// - include_rsd adds one common redshift-space distortion (RSD) window,
//   the linear Kaiser term, to each lens wherever it appears;
// - include_ia adds the signed intrinsic-alignment window of the NLA
//   (nonlinear alignment) model or, for TATT (tidal alignment and tidal
//   torquing), its further E terms and B spectra (tatt_spectra_cov);
// - include_oneloop adds the one-loop galaxy-bias terms of the core's b2
//   and bs2 to every pair with a lens field (oneloop_bias_spectra_cov).
//
// Optional non-Limber correction:
// - nonlimber_lmax > 0 adds the exact-minus-matched separable linear
//   spectra to every row containing a lens field, at integer ell in
//   [2,nonlimber_lmax] (apply_nonlimber_cov). This is FKEM, the
//   non-Limber method of Fang et al. (2020), arXiv:1911.11947;
// - a positive nonlimber_lowrank_rank then replaces galaxy-galaxy (gg)
//   with the nonlinear SVD (singular value decomposition) projection,
//   while galaxy-shear (gs) keeps FKEM.
//
// RETURNED DICT
//   spectra    arma::Cube [nell,nfield,nfield], dimensionless E spectra
//              in the core C_ell convention, no noise, exactly symmetric
//   b_spectra  the same axes for TATT B modes; None for NLA or no IA
//   geometry   arma::Mat [4,nnode]: a, chi, f_K and the dchi weight, the
//              last three in c/H0
//   windows    arma::Cube [3,nfield,nnode]: density, lensing/magnification
//              and signed NLA windows, in (c/H0)^-1
//   nlens, nsource  field counts; nnode = npanel*nquad radial nodes
//
// OWNERSHIP AND STATE
// Armadillo vectors describe the requested grids. CARMA converts the
// resulting matrices and cubes at the Python boundary. A later call or
// cosmology change cannot alter an earlier result.
//
// The C snapshot is temporary and its unique_ptr releases it even if
// Python allocation fails. No Ntable field, data-vector mask, covariance
// or likelihood state changes; only lazily built core tables are filled.
//
// The C routine stores one row per unordered field pair. Python receives
// a full symmetric [nell,nfield,nfield] array, plus copies of the radial
// geometry and window tables so it can audit the integration inputs.
// ---------------------------------------------------------------------------

py::dict covariance_limber_spectra_cpp(
    const arma::Col<double>& ell,     // [nell], multipoles >= 1
    const arma::Col<double>& a_edges, // [npanel+1], scale-factor panel edges
    const int nquad,        // Gauss-Legendre nodes per scale-factor panel
    const int nwindow,      // uniform-a lensing-efficiency samples
    const bool include_ia,  // NLA window; with TATT also its E and B terms
    const bool include_rsd, // include the lens redshift-distortion window
    const bool linear,     // 1: linear p_lin(k,a); 0: run-mode Pdelta(k,a)
    const int nonlimber_lmax, // gg/gs correction through this ell; 0 disables
    const int nonlimber_nchi, // logarithmic radial samples, 2^n+1
    const double nonlimber_chi_min, // positive near distance in c/H0
    const bool include_oneloop, // add the one-loop b2 and bs2 terms
    const int nonlimber_lowrank_rank // 0: FKEM; 1..16: SVD nonlinear gg
  )
{
  // Check the inputs before any allocation or C call. Both routes stop
  // the process (critical + exit); checking here names the offending
  // argument before any partial C computation.
  //
  // Flat geometry is not tested here: radial_inputs_cov itself stops the
  // process for a curved cosmology.
  if (ell.n_elem < 1
      || a_edges.n_elem < 2) {
    critical("{}: covariance_limber_spectra needs 1D ell "
      "and a_edges arrays, with at least one multipole and two "
      "scale-factor edges", "covariance_limber_spectra_cpp");
    exit(1);
  }

  if (nwindow < 2) {
    critical("{}: nwindow must be at least 2",
      "covariance_limber_spectra_cpp");
    exit(1);
  }

  // set_cosmology fills the distance, growth and power tables; the
  // windows need at least one lens and one source bin.
  if (nullptr == cosmology.chi
      || nullptr == cosmology.G
      || nullptr == cosmology.lnPL
      || (!linear
          && nullptr == cosmology.lnP)
      || redshift.clustering_nbin < 1
      || redshift.shear_nbin < 1) {
    critical("{}: initialize lens/source samples and "
      "set_cosmology before spectra", "covariance_limber_spectra_cpp");
    exit(1);
  }

  // Only the NLA and TATT alignment models have covariance spectra.
  if (include_ia
      && nuisance.IA_MODEL != IA_MODEL_NLA
      && nuisance.IA_MODEL != IA_MODEL_TATT) {
    critical("{}: covariance_spectra supports NLA or "
      "TATT; initialize IA model 0 or 1", "covariance_limber_spectra_cpp");
    exit(1);
  }

  // Limber reads P at k=(ell+1/2)/f_K, and the shear spin factor
  // sqrt[(ell-1)ell(ell+1)(ell+2)] is real only for ell >= 1. The bound
  // ell < 1e77 keeps that product, of order ell^4, below the largest
  // double (about 1.8e308).
  for (arma::uword index=0; index<ell.n_elem; index++) {
    if (!std::isfinite(ell(index))
        || ell(index) < 1.0
        || ell(index) >= 1.e77) {
      critical("{}: ell must contain finite values >= 1",
        "covariance_limber_spectra_cpp");
      exit(1);
    }
  }

  // Each consecutive pair of edges is one Gauss-Legendre panel in scale
  // factor. Strictly increasing edges inside (0,1) give panels of positive
  // width between the far boundary and the observer at a=1.
  require_scale_edges_cov(a_edges.memptr(), a_edges.n_elem, limits.a_min,
    "covariance_limber_spectra_cpp");

  // radial_inputs_cov places nquad nodes in each of the npanel panels,
  // and the node count npanel*nquad must fit an int; nquad > 0 guards
  // the division. Then only the supported Gauss-Legendre sizes are
  // accepted (GSL stores the rules through 1024 nodes and generates
  // 2048-8192 when the descriptor is allocated).
  if (nquad > 0 && a_edges.n_elem-1 > INT_MAX/nquad) {
    critical("{}: radial node count exceeds int range", "radial_inputs_cov");
    exit(1);
  }
  require_quadrature_cov(nquad, "covariance_limber_spectra_cpp");

  // The hybrid non-Limber correction starts at ell=2, so lmax is either 0
  // (disabled) or at least 2.
  //
  // FFTLog needs a power-of-two number of log-distance intervals,
  // m = nchi-1 = 2^n >= 64. A power of two has a single set bit;
  // subtracting one clears it and sets every lower bit, so the bit test
  // m&(m-1) is zero exactly when m is a power of two.
  if (nonlimber_lmax < 0
      || 1 == nonlimber_lmax
      || nonlimber_lmax > INT_MAX-16
      || nonlimber_nchi < 65
      || nonlimber_nchi-1 > INT_MAX/4
      || 0 != ((nonlimber_nchi-1) & (nonlimber_nchi-2))
      || !std::isfinite(nonlimber_chi_min)
      || nonlimber_chi_min <= 0.0) {
    critical("{}: non-Limber requires lmax=0 or >=2, "
      "nchi=2^n+1 >=65, chi_min>0", "covariance_limber_spectra_cpp");
    exit(1);
  }
  if (nonlimber_lmax > 0) {
    // The separable field D(a) delta(k,1) does not describe the
    // scale-dependent growth that massive neutrinos introduce.
    if (0.0 != cosmology.Omega_nu) {
      critical("{}: non-Limber covariance currently requires mnu=0",
        "covariance_limber_spectra_cpp");
      exit(1);
    }

    // The correction is tabulated at integer multipoles 2..lmax and C
    // reads the entry (int) ell - 2. A fractional ell in that range would
    // silently receive the correction of a neighboring integer.
    for (arma::uword index=0; index<ell.n_elem; index++) {
      const double value = ell(index);
      if (value <= nonlimber_lmax
          && value >= 2.0
          && value != std::floor(value)) {
        critical("{}: non-Limber correction requires integer "
          "ell below its cutoff", "covariance_limber_spectra_cpp");
        exit(1);
      }
    }
  }

  // The TATT galaxy-alignment terms use only the lens density and
  // magnification windows, so they cannot be combined with lens RSD.
  if (include_ia
      && nuisance.IA_MODEL == IA_MODEL_TATT
      && include_rsd) {
    critical("{}: Gaussian TATT currently requires no RSD",
      "covariance_limber_spectra_cpp");
    exit(1);
  }

  // The one-loop bias terms complete the nonlinear galaxy spectrum; added
  // to linear power they would describe no consistent field.
  if (include_oneloop
      && linear) {
    critical("{}: include_oneloop requires linear = false",
      "covariance_limber_spectra_cpp");
    exit(1);
  }

  // Low-rank SVD gg: check the rank, then the setup that the SVD
  // projection supports (nonlinear power, the non-Limber range, no
  // one-loop terms, no RSD, zero lens magnification bias).
  if (nonlimber_lowrank_rank < 0 || nonlimber_lowrank_rank > 16) {
    critical("{}: nonlimber_lowrank_rank must be 0 or an integer from 1 to 16",
      "covariance_limber_spectra_cpp");
    exit(1);
  }
  if (nonlimber_lowrank_rank > 0) {
    if (linear ||
        0 == nonlimber_lmax ||
        include_oneloop ||
        include_rsd) {
      critical("{}: SVD gg requires linear=false, nonlimber_lmax>=2, "
        "include_oneloop=false and include_rsd=false",
        "covariance_limber_spectra_cpp");
      exit(1);
    }

    // nuisance.gb[4] holds the magnification bias of each lens bin.
    for (int lens=0; lens<redshift.clustering_nbin; lens++) {
      if (0.0 != nuisance.gb[4][lens]) {
        critical("{}: SVD gg requires zero lens magnification bias",
          "covariance_limber_spectra_cpp");
        exit(1);
      }
    }
  }

  // --- 1. ALLOCATE ONE SPECTRUM PER UNORDERED FIELD PAIR ---

  // The field and pair counts are formed in 64 bits and must fit an int
  // (checked_count_cov, covariances/dimensions_cov.hpp).
  const int nfield = checked_count_cov(
    std::uint64_t(redshift.clustering_nbin)+redshift.shear_nbin, "nfield");
  const int npair = checked_count_cov(
      std::uint64_t(nfield)*(std::uint64_t(nfield)+1)/2, "npair");
  const int nell = checked_count_cov(ell.n_elem, "ell");

  // The C batch returns one contiguous row per unordered field pair.
  // Keep this temporary C workspace separate from the public Armadillo
  // cube, whose axes are (multipole, first field, second field).
  arma::Cube<double> spectra(nell, nfield, nfield);

  // A default-constructed b_spectra is empty; without TATT it stays empty
  // and is returned as None below.
  arma::Cube<double> b_spectra;
  const bool has_b = include_ia && nuisance.IA_MODEL == IA_MODEL_TATT;
  if (has_b) {
    b_spectra.set_size(nell, nfield, nfield);
  }

  // triangular is that C workspace, one malloc2d block [npair,nell]: the
  // row pointers and the values together, so a single free releases it.
  double** triangular = (double**) malloc2d(npair, nell);

  // --- 2. BUILD THE RADIAL SNAPSHOT AND INTEGRATE ALL SPECTRA ---

  // unique_ptr is the sole owner of this temporary C snapshot. Its
  // specified cleanup function, free_radial_cov, runs when the owner
  // leaves scope, including if a later Python array allocation fails.
  // The deleter type, decltype(&free_radial_cov), is a function-pointer type.
  std::unique_ptr<radial_cov, decltype(&free_radial_cov)> radial(
      radial_inputs_cov(a_edges.n_elem-1, a_edges.memptr(), nquad,
                        nwindow, include_ia), &free_radial_cov);

  // radial_inputs_cov samples a, chi, f_K, the dchi weight and every field
  // window on npanel*nquad Gauss-Legendre nodes. limber_spectra_cov then
  // integrates C_AB for all pairs into triangular, in the i-major order
  // (0,0),(0,1),...,(1,1),... of the field indices.
  limber_spectra_cov(radial.get(), nell, ell.memptr(), linear, include_rsd,
                     triangular);

  // One-loop galaxy bias: add the b2 and bs2 terms of the core bias state
  // to every row with a lens field, in place, before the non-Limber step
  // below changes the linear part of those rows.
  if (include_oneloop) {
    oneloop_bias_spectra_cov(radial.get(), nell, ell.memptr(), triangular);
  }

  // TATT: add the E-mode terms beyond NLA to triangular in place, and fill
  // the B modes from zero. Parity gives B only to source-source pairs;
  // other rows stay zero. NLA has no B mode, so b_triangular stays null.
  double** b_triangular = nullptr;
  if (has_b) {
    b_triangular = (double**) malloc2d(npair, nell);
    tatt_spectra_cov(radial.get(), nell, ell.memptr(), triangular,
                     b_triangular);
  }

  // Non-Limber: add exact-minus-matched separable linear spectra to every
  // row containing a lens field, at integer ell in [2,lmax]. Source-source
  // rows stay Limber. a_edges(0) is the far radial boundary of FFTLog.
  if (nonlimber_lmax > 0) {
    apply_nonlimber_cov(radial.get(), a_edges(0), nwindow, include_ia,
        include_rsd ? 1 : 0,
        nonlimber_lmax, nonlimber_nchi, nonlimber_chi_min,
        nell, ell.memptr(), triangular);
    if (nonlimber_lowrank_rank > 0) {
      apply_svd_gg_cov(radial.get(), a_edges(0), nwindow,
          nonlimber_lmax, nonlimber_nchi, nonlimber_chi_min,
          nonlimber_lowrank_rank, nell, ell.memptr(), triangular);
    }
  }

  // --- 3. EXPAND THE FIELD-PAIR TRIANGLE FOR PYTHON ---

  // Store both triangles from the same computed number. This makes the
  // returned field matrix exactly symmetric, independent of thread count.
  int pair = 0;

  // Visit the field pairs in the same i-major order that C used, so
  // triangular[pair] holds the spectrum of (first,second). The innermost
  // loop copies each multipole to (first,second) and to its mirror.
  for (int first=0; first<nfield; first++) {
    for (int second=first; second<nfield; second++) {
      for (int node=0; node<nell; node++) {
        spectra(node, first, second) = triangular[pair][node];
        spectra(node, second, first) = triangular[pair][node];
        if (nullptr != b_triangular) {
          b_spectra(node, first, second) = b_triangular[pair][node];
          b_spectra(node, second, first) = b_triangular[pair][node];
        }
      }
      pair++;
    }
  }

  free(triangular);

  // Without TATT b_triangular is null, and free(nullptr) does nothing.
  free(b_triangular);

  // --- 4. COPY THE INTEGRATION INPUTS BEFORE RELEASING THE SNAPSHOT ---

  // Geometry uses roles a, chi, f_K, dchi weight. Windows use density,
  // lensing/magnification and signed NLA roles, then field and radial node.
  // Distances and the dchi weight are in c/H0; windows are in (c/H0)^-1.
  arma::Mat<double> geometry(4, radial->nnode);
  arma::Cube<double> windows(3, nfield, radial->nnode);

  for (int node=0; node<radial->nnode; node++) {
    for (int role=0; role<4; role++) {
      geometry(role, node) = radial->geometry[role][node];
    }
    for (int role=0; role<3; role++) {
      for (int field=0; field<nfield; field++) {
        windows(role, field, node) =
            radial->window[role][field][node];
      }
    }
  }

  // The results do not depend on the C state. These non-const Armadillo
  // objects let CARMA move their storage into a Python capsule without
  // copying the elements; Armadillo copies only an object small enough
  // to live inside itself (up to 16 matrix or 64 cube elements).
  //
  // A capsule is a small Python object that frees the C++ storage when the
  // last NumPy array using it is deleted; each array uses its capsule as
  // its base.
  py::dict result;
  result["spectra"] = carma::cube_to_arr(spectra);
  result["b_spectra"] = py::none();
  if (!b_spectra.is_empty()) {
    result["b_spectra"] = carma::cube_to_arr(b_spectra);
  }
  result["geometry"] = carma::mat_to_arr(geometry);
  result["windows"] = carma::cube_to_arr(windows);
  result["nlens"] = radial->nlens;
  result["nsource"] = radial->nsource;
  return result;
}

// --- Notebook registration ------------------------------------------------
// Copy NumPy values into Armadillo before calling the typed wrapper.
// CARMA hands each returned allocation to its NumPy array, which keeps it
// valid across later calls.
void bind_covariance_spectra_notebook(py::module_& module)
{
  // Notebook covariance_limber_spectra: the lambda converts the Python
  // objects and forwards every scalar unchanged. The docstring and the
  // defaults repeat those of the production function, and the second
  // name covariance_spectra refers to the same function object.
  //
  // The docstring is a raw string literal, R"doc( ... )doc": the text
  // between the delimiters is kept verbatim, line breaks and quotes included.
  module.def("covariance_limber_spectra", [](
          const py::object& ell,
          const py::object& a_edges,
          const int nquad,
          const int nwindow,
          const bool include_ia,
          const bool include_rsd,
          const bool linear,
          const int nonlimber_lmax,
          const int nonlimber_nchi,
          const double nonlimber_chi_min,
          const bool include_oneloop,
          const int nonlimber_lowrank_rank) {

        // Private Armadillo copies of the two arrays (notebook_input_cov).
        const arma::Col<double> ell_input =
            notebook_input_cov<arma::Col<double>>(ell, 1);
        const arma::Col<double> a_edges_input =
            notebook_input_cov<arma::Col<double>>(a_edges, 1);

        return covariance_limber_spectra_cpp(
            ell_input,
            a_edges_input, nquad, nwindow, include_ia, include_rsd, linear,
            nonlimber_lmax, nonlimber_nchi, nonlimber_chi_min,
            include_oneloop, nonlimber_lowrank_rank);
      },
      R"doc(Build all lens/source spectra, optionally correcting Gaussian gg/gs.

Arguments:
    ell: float64 1D multipoles >= 1; integer below a non-Limber cutoff.
    a_edges: float64 increasing panel edges inside (0,1). Include the
        full source/lens support and the foreground to a close to 1.
    nquad: nodes per panel from 64,96,128,256,512,1024,2048,4096,8192.
    nwindow: uniform-a nodes for covariance-owned lensing efficiencies.
    include_ia: include the intrinsic-alignment (IA) spectra of the
        configured model, NLA (nonlinear alignment) or TATT (tidal
        alignment and tidal torquing).
    include_rsd: use the same lens RSD window in every spectrum: the
        linear redshift-space (Kaiser) term, in which infall toward
        overdensities shifts observed redshifts. The core's alpha_2 k^2
        counterterm (galpha2, bias.c) is not part of these spectra.
    linear: use linear total-matter P instead of the current Pdelta mode.
    nonlimber_lmax: 0 keeps Limber; >=2 corrects all galaxy-galaxy (gg)
        and galaxy-shear (gs) pairs through that integer multipole.
        Shear-shear remains Limber.
    nonlimber_nchi: 2^n+1 log-distance samples, default 4097.
    nonlimber_chi_min: positive near distance in c/H0, default 1e-6.
        The far edge is a_edges[0]. Refine support and resolution separately.
        Non-Limber currently requires massless neutrinos; with
        include_rsd it also corrects the lens distortion transfer.
    include_oneloop: add the Limber one-loop galaxy-bias terms (b2, bs2;
        b3 and bK must be zero) to every pair with a lens field. Requires
        linear=False. The non-Limber correction stays linear.
    nonlimber_lowrank_rank: 0 keeps FKEM for gg, the non-Limber method of
        Fang et al. (2020), arXiv:1911.11947; 1..16 uses a rank-limited
        nonlinear SVD projection for every lens-lens pair at integer ell
        from 2 through nonlimber_lmax. Requires nonlinear power, positive
        nonlimber_lmax, and zero one-loop bias, RSD and lens magnification.
        Galaxy-shear and source-source spectra retain their existing models.

Returns a dict of new, self-contained NumPy arrays whose memory stays
valid across later calls:
    spectra [nell,nfield,nfield], dimensionless E, core C_ell convention;
    b_spectra: same axes for TATT B; None for NLA or disabled IA;
    geometry [4,nnode]: a, chi, f_K, positive dchi quadrature weights;
    windows [3,nfield,nnode]: density, lensing, signed NLA contributions;
    nlens, nsource: field counts. Lenses precede sources in nfield.
Distances use c/H0 and windows its inverse. Spectra contain no noise,
mask or pair exclusions. Bias is linear unless include_oneloop is true:
then every pair with a lens field adds the one-loop b2 and bs2 terms of
the core bias state, from the core C-FAST-PT tables. The radial panels
and node count belong to covariance and do not modify the data-vector
accuracy settings.
The non-Limber correction adds exact separable linear minus its matched
Limber approximation. Both use D(a)^2*P(k,1). Nonlinear residuals remain
Limber. covariance_spectra and covariance_limber_spectra name the same
function; covariance_spectra is preferred. This function does not compute
the super-sample (SSC) or connected non-Gaussian (cNG) covariance.
)doc",
      // Argument names and defaults, as in the production binding.
      py::arg("ell"),
      py::arg("a_edges"),
      py::arg("nquad"),
      py::arg("nwindow") = 4097,
      py::arg("include_ia") = true,
      py::arg("include_rsd") = true,
      py::arg("linear") = false,
      py::arg("nonlimber_lmax") = 0,
      py::arg("nonlimber_nchi") = 4097,
      py::arg("nonlimber_chi_min") = 1.e-6,
      py::arg("include_oneloop") = false,
      py::arg("nonlimber_lowrank_rank") = 0);

  // A second name for the same Python function object.
  module.attr("covariance_spectra") = module.attr("covariance_limber_spectra");
}

} // namespace cosmolike_interface
