#include "physics_grid_3pcf.h"
#include <climits>
#include <cfloat>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <pybind11/numpy.h>
#include <spdlog/spdlog.h>
#include "physics_interface.hpp"
#include "threepcf_interface.hpp"
#include "physics_wrapper.hpp"
#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;
namespace cosmolike_interface {

// ---------------------------------------------------------------------------
// physics_interface.cpp: the Python adapters of the 3PCF physics model.
// pybind11 is the C++ library that lets Python call C++ functions and
// hold C++ objects; this file registers the PhysicsModel and
// ProjectionGrid classes and their methods, while physics_3pcf.h and
// physics_grid_3pcf.h hold every piece of physics they reach.
//
// Two routes lead to the same C model:
//
//   1. Production methods borrow the caller's NumPy buffers: they read
//      the array's memory in place (a view: the same bytes, no copy),
//      so the array must already be contiguous float64.
//      - Every production argument carries .noconvert(), which tells
//        pybind11 to refuse an array of another dtype or layout; a
//        silent conversion would hide a copy and could truncate values.
//      - The borrow ends with the call: model creation copies the
//        physical values into immutable C tables before it returns.
//
//   2. Notebook factories and *_notebook methods accept sliced or
//      Fortran-order arrays, copy them element by element into
//      Armadillo storage, and call the twin routines in
//      physics_wrapper.cpp. This route trades the cost of a copy for
//      convenience in interactive work.
//
// Storage orders. NumPy arrays and the C tables are row-major: the
// last index runs fastest in memory. Armadillo is column-major: the
// first index runs fastest. The conversion preserves each physical
// index.
//
// Terms this file uses:
//   GIL   - Python's global interpreter lock: only the thread that
//           holds it may run Python code or touch a Python object.
//           Production calls keep it for the whole C call, because C
//           reads the caller's arrays in place and no other Python
//           thread may write to them meanwhile. A read-only view does
//           not prevent that: its parent array can still be writable.
//           The OpenMP workers inside C use only native pointers.
//   CARMA - the library that converts Armadillo containers into NumPy
//           arrays; the notebook route returns its results through it.
//   IA    - intrinsic alignment of galaxy shapes. TATT (tidal
//           alignment and tidal torquing) is the IA model of the C
//           code; NLA (nonlinear alignment) is its linear-alignment
//           baseline.
//   DMO   - dark-matter-only, the reference of a paired hydro/DMO
//           simulation.
//
// This file computes no interpolation, normalization, projection or
// cosmology; its routines check shapes, arrange storage and manage
// lifetime.
// ---------------------------------------------------------------------------

// Array types of the two routes. py::array_t<T, Flags> is a NumPy
// array of element type T; the flag c_style asks for C-contiguous
// (row-major, gap-free) memory. With .noconvert(), an array that is
// not already float64 and C-contiguous is refused, never copied.
//
// The notebook types set the flags to 0, no layout requirement:
// sliced and Fortran-order arrays arrive as they are, and the copy
// helpers below walk their strides. physics_array also turns each
// CARMA result into C order, so both routes return the same axes and
// strides even when Armadillo computed in column-major order.

using physics_array = py::array_t<double, py::array::c_style>;
using physics_int_array = py::array_t<int, py::array::c_style>;
using physics_notebook_array = py::array_t<double, 0>;
using physics_notebook_int = py::array;


// ---------------------------------------------------------------------------
// Check an array's rank and axis sizes before any allocation uses them.
// Each axis must be positive and fit a C int.
//
// The division guards protect against size_t wrap-around: unsigned
// arithmetic wraps at SIZE_MAX instead of failing, so a huge shape
// could silently produce a small product. Checking
//
//   length <= SIZE_MAX/product
//
// before each multiplication proves the running product stays
// representable; the last guard bounds the byte count (product times
// the element size) the same way.
//
// Parameters:
//   values - borrowed NumPy array of any dtype
//   rank   - required number of axes
// ---------------------------------------------------------------------------
static void shape_physics(
  const py::array& values, // input array whose rank and dimensions are checked
  const int rank // required number of array axes
)
{
  if (!(values.ndim() == rank)) {
    spdlog::critical("3pcf physics interface: wrong input rank");
    std::exit(1);
  }

  size_t product = 1;
  for (int axis=0; axis<rank; axis++) {
    if (!(0 < values.shape(axis)
          && INT_MAX >= values.shape(axis))) {
      spdlog::critical("3pcf physics interface: invalid input dimension");
      std::exit(1);
    }
    const size_t length = static_cast<size_t>(values.shape(axis));
    if (!(length <= SIZE_MAX/product)) {
      spdlog::critical("3pcf physics interface: input shape product overflows");
      std::exit(1);
    }
    product *= length;
  }

  if (!(product <= SIZE_MAX/values.itemsize())) {
    spdlog::critical("3pcf physics interface: input byte count overflows");
    std::exit(1);
  }
}


// ---------------------------------------------------------------------------
// C-contiguous describes strides, not pointer alignment. A NumPy buffer
// that starts at a one-byte offset into a larger allocation can be
// contiguous and still impossible to read through a C double*, which
// requires an address that is a multiple of the element alignment.
// Reject such a buffer before the first typed dereference.
//
// Parameters:
//   values    - borrowed array, before any typed data access
//   alignment - alignof the C element type
// ---------------------------------------------------------------------------
static void aligned_physics(
  const py::array& values,  // input buffer whose starting address must satisfy alignment
  const size_t alignment // required byte alignment for typed C reads
)
{
  const std::uintptr_t address =
      // uintptr_t holds a pointer address for the alignment remainder.
      reinterpret_cast<std::uintptr_t>(values.data());
  if (!(0 == address%alignment)) {
    spdlog::critical("3pcf physics interface: production input buffer is "
      "not aligned for its element type");
    std::exit(1);
  }
}


// ---------------------------------------------------------------------------
// Purpose of this check: keep NaN and Inf out of the immutable C
// tables, and out of Python. The adapter runs it on every borrowed
// input before the C side reads it, and again on every output after
// the C call returns, so a NaN produced inside C cannot reach Python
// silently.
//
// The alignment check comes first because this scan itself reads the
// data through a double pointer.
// ---------------------------------------------------------------------------
static void finite_physics(
  const physics_array& values  // double array scanned for NaN or infinite entries
)
{
  aligned_physics(values, alignof(double));

  for (py::ssize_t index=0; index<values.size(); index++) {
    if (!(std::isfinite(values.data()[index]))) {
      spdlog::critical("3pcf physics interface: input or result contains a "
        "nonfinite value");
      std::exit(1);
    }
  }
}


// ---------------------------------------------------------------------------
// Copy a one-dimensional NumPy array into a fresh Armadillo column the
// notebook adapter owns. The stride walk accepts sliced inputs, and
// every element must be finite.
//
// Returns:
//   owned arma::Col of length shape(0)
// ---------------------------------------------------------------------------
template <typename Number, int Flags>
static arma::Col<Number> copy_column_physics(
  // NumPy column copied into an independently owned Armadillo vector
  const py::array_t<Number, Flags>& values
)
{
  shape_physics(values, 1);

  arma::Col<Number> result(values.shape(0));

  // info holds the buffer request for the whole loop. The pointer of a
  // temporary request would belong to a view that is released at the
  // end of its statement.
  const auto info = values.request();
  const char* base = static_cast<const char*>(info.ptr);

  for (py::ssize_t index=0; index<values.shape(0); index++) {
    // std::memcpy copies the bytes of one element without forming a
    // misaligned typed pointer, so unaligned buffers and negative
    // slice strides both read correctly.
    Number value;
    std::memcpy(&value, base + index*values.strides(0), sizeof(Number));
    if (!(std::isfinite(static_cast<double>(value)))) {
      spdlog::critical("3pcf physics interface: notebook input contains a "
        "nonfinite value");
      std::exit(1);
    }
    result(index) = value;
  }

  return result;
}


// ---------------------------------------------------------------------------
// Copy a two-dimensional NumPy array into a fresh Armadillo matrix,
// with the same stride walk and finiteness rule as copy_column_physics.
// ---------------------------------------------------------------------------
template <typename Number, int Flags>
static arma::Mat<Number> copy_matrix_physics(
  // NumPy matrix copied into independently owned Armadillo storage
  const py::array_t<Number, Flags>& values
)
{
  shape_physics(values, 2);

  arma::Mat<Number> result(values.shape(0), values.shape(1));
  const auto info = values.request(); // held for the loop, as above
  const char* base = static_cast<const char*>(info.ptr);

  for (py::ssize_t row=0; row<values.shape(0); row++) {
    for (py::ssize_t column=0; column<values.shape(1); column++) {
      Number value;
      std::memcpy(&value, base + row*values.strides(0)
        + column*values.strides(1), sizeof(Number));
      if (!(std::isfinite(value))) {
        spdlog::critical("3pcf physics interface: notebook matrix contains "
          "a nonfinite value");
        std::exit(1);
      }
      result(row, column) = value;
    }
  }

  return result;
}


// ---------------------------------------------------------------------------
// Inspect source-bin labels before NumPy converts their dtype. A
// force-cast parameter type would already have truncated fractional
// values or wrapped wide integers by the time this function received
// them, so the function takes the raw array and checks it first.
//
// The labels must carry an integer dtype, may arrive sliced, and must
// fit in int32 before the copy into Armadillo storage. The aperture
// adapter in threepcf_interface.cpp applies the same rule.
//
// Returns:
//   the same data as an int32 array, ready for copy_column/matrix
// ---------------------------------------------------------------------------
static py::array_t<int, py::array::forcecast> integer_notebook_physics(
  const py::array& values,  // integer labels checked before conversion to C int
  const int rank // required number of array axes
)
{
  shape_physics(values, rank);

  const char kind = values.dtype().kind();
  if ('i' != kind && 'u' != kind) {
    spdlog::critical("3pcf physics interface: notebook source bins must "
      "have integer dtype");
    std::exit(1);
  }

  const double minimum = py::cast<double>(values.attr("min")());
  const double maximum = py::cast<double>(values.attr("max")());
  if (!(INT_MIN <= minimum && INT_MAX >= maximum)) {
    spdlog::critical("3pcf physics interface: notebook source bins exceed "
      "int32 range");
    std::exit(1);
  }

  return py::array_t<int, py::array::forcecast>(values);
}


// Integer overload: check the dtype first, then copy the column.
static arma::Col<int> copy_column_physics(
  const py::array& values // integer labels copied into an owned column
)
{
  const py::array_t<int, py::array::forcecast> integers =
      integer_notebook_physics(values, 1);
  return copy_column_physics<int>(integers);
}


// Integer overload: check the dtype first, then copy the matrix.
static arma::Mat<int> copy_matrix_physics(
  const py::array& values // integer labels copied into an owned matrix
)
{
  const py::array_t<int, py::array::forcecast> integers =
      integer_notebook_physics(values, 2);
  return copy_matrix_physics<int>(integers);
}


// ---------------------------------------------------------------------------
// Read the IA (intrinsic alignment) parameter dictionary into the C
// struct physics_ia_3pcf, starting from its defaults. The keys follow
// the TATT model (tidal alignment plus tidal torquing) of Blazek et
// al. (2019), arXiv:1708.09247, extended by the velocity-shear
// operator of Gomes et al. (2026), arXiv:2601.09133:
//
//   a1, eta1 - the tidal-alignment amplitude A_1 and the exponent of
//              its (1+z)/(1+z_pivot) redshift power law
//   a2, eta2 - the tidal-torquing amplitude A_2 and its exponent
//   bta      - the density-weighting bias b_TA
//   ct       - the velocity-shear amplitude C_t of Gomes et al.
//              (arXiv:2601.09133); ct_mode in physics_3pcf.h says how
//              it scales
//   zpivot   - the pivot redshift of both power laws
//   c1rho    - the normalization product C_1 rho_crit that converts an
//              alignment amplitude into a power-spectrum weight
//   fb       - the baryon-feedback amplitude of BiHalofit, the fitting
//              formula for the nonlinear matter bispectrum of
//              Takahashi et al. (arXiv:1911.07886)
//   feedback_amplitude - the shared log-response amplitude of the
//              paired hydro/DMO tables; zero keeps dark matter only
//
// physics_3pcf.h documents the integer modes (power_mode, ct_mode,
// suppress_only, operator_component, intrinsic_legs) field by field.
// An unknown key stops the program: a silently ignored typo would run
// the wrong physics.
//
// The values are checked after the loop, and each failure raises a
// Python ValueError: a nonfinite number, zpivot <= -1, c1rho <= 0, fb
// and feedback_amplitude both nonzero, a mode outside the range of
// physics_3pcf.h, or a Python bool given for an integer mode.
//
// Parameters:
//   values - Python dictionary; absent keys keep their defaults
//
// Returns:
//   the complete physics_ia_3pcf parameter struct, by value
// ---------------------------------------------------------------------------
physics_ia_3pcf parameters_physics(
  const py::dict& values // intrinsic-alignment and feedback settings
)
{
  physics_ia_3pcf parameters;
  physics_default_ia_3pcf(&parameters);

  // One branch per key. The real-valued keys come first, in the order
  // of the list above; the integer mode switches and the feedback
  // amplitude follow.
  for (const auto& item : values) {
    const std::string key = py::cast<std::string>(item.first);

    // A Python bool is an int, so py::cast<int> would read True as 1.
    // The integer mode switches refuse it: a YAML true or false must
    // not stand in for a mode number.
    if ((key == "power_mode" || key == "ct_mode"
         || key == "suppress_only" || key == "operator_component"
         || key == "intrinsic_legs")
        && py::isinstance<py::bool_>(item.second)) {
      throw py::value_error("IA integer switches cannot be Boolean.");
    }
    if (key == "a1") {
      parameters.a1 = py::cast<double>(item.second);
    } else if (key == "eta1") {
      parameters.eta1 = py::cast<double>(item.second);
    } else if (key == "a2") {
      parameters.a2 = py::cast<double>(item.second);
    } else if (key == "eta2") {
      parameters.eta2 = py::cast<double>(item.second);
    } else if (key == "bta") {
      parameters.bta = py::cast<double>(item.second);
    } else if (key == "ct") {
      parameters.ct = py::cast<double>(item.second);
    } else if (key == "zpivot") {
      parameters.zpivot = py::cast<double>(item.second);
    } else if (key == "c1rho") {
      parameters.c1rho = py::cast<double>(item.second);
    } else if (key == "fb") {
      parameters.fb = py::cast<double>(item.second);
    } else if (key == "power_mode") {
      // Integer mode switches; physics_3pcf.h documents each value.
      parameters.power_mode = py::cast<int>(item.second);
    } else if (key == "ct_mode") {
      parameters.ct_mode = py::cast<int>(item.second);
    } else if (key == "suppress_only") {
      parameters.suppress_only = py::cast<int>(item.second);
    } else if (key == "operator_component") {
      parameters.operator_component = py::cast<int>(item.second);
    } else if (key == "intrinsic_legs") {
      parameters.intrinsic_legs = py::cast<int>(item.second);
    } else if (key == "feedback_amplitude") {
      parameters.feedback_amplitude = py::cast<double>(item.second);
    } else {
      spdlog::critical("3pcf physics interface: unknown IA dictionary key");
      std::exit(1);
    }
  }

  // Physical values: every real parameter finite, 1 + z_pivot > 0 and a
  // positive normalization c1rho.
  if (!(std::isfinite(parameters.a1) && std::isfinite(parameters.eta1)
        && std::isfinite(parameters.a2) && std::isfinite(parameters.eta2)
        && std::isfinite(parameters.bta) && std::isfinite(parameters.ct)
        && std::isfinite(parameters.zpivot) && parameters.zpivot > -1.0
        && std::isfinite(parameters.c1rho) && parameters.c1rho > 0.0
        && std::isfinite(parameters.fb)
        && std::isfinite(parameters.feedback_amplitude))) {
    throw py::value_error("IA parameters must be finite and physical.");
  }
  // The two feedback models are exclusive: at most one of fb (the
  // BiHalofit amplitude) and feedback_amplitude (the paired tables) is
  // nonzero. Each mode switch lies in its documented range.
  if (!(0.0 == parameters.fb || 0.0 == parameters.feedback_amplitude)
      || !(parameters.power_mode >= 0 && parameters.power_mode <= 2
           && parameters.ct_mode >= 0 && parameters.ct_mode <= 1
           && parameters.suppress_only >= 0 && parameters.suppress_only <= 1
           && parameters.operator_component >= 0
           && parameters.operator_component <= 4
           && parameters.intrinsic_legs >= -1
           && parameters.intrinsic_legs <= 7)) {
    throw py::value_error("Invalid IA mode or paired feedback settings.");
  }
  return parameters;
}


// ---------------------------------------------------------------------------
// Read the projection-grid resolution dictionary into the C struct
// physics_grid_settings_3pcf, starting from its defaults. Every key
// names one field of that struct: the angular range ell_min/ell_max,
// the node counts of each table axis, the interpolation-chart choices
// and the Legendre cutoff lmax (physics_grid_3pcf.h documents them).
//
// - Real-valued settings must be finite.
// - Counts, boosts and other integer fields must arrive as Python
//   integers: accepting a float such as 64.5 would silently drop its
//   fraction, and a bool (True reads as 1) is refused too.
// - The four on/off switches reference_mode, prepare_multipoles,
//   signed_baseline and residual_scaling also accept True and False,
//   as YAML writes them.
// - An unknown key stops the program.
//
// Parameters:
//   values - Python dictionary; absent keys keep their defaults
//
// Returns:
//   the complete physics_grid_settings_3pcf struct, by value
// ---------------------------------------------------------------------------
physics_grid_settings_3pcf settings_physics_grid(
  const py::dict& values // grid bounds, node counts and angular cutoffs
)
{
  physics_grid_settings_3pcf settings;
  physics_grid_defaults_3pcf(&settings);

  // Two name tables map each key to the address of its struct field,
  // so the single loop below writes any field by name. Real-valued
  // settings first.
  const std::map<std::string, double*> real = {
    {"ell_min", &settings.ell_min},
    {"ell_max", &settings.ell_max},
    {"epmu", &settings.epmu},
    {"shape_stretch", &settings.shape_stretch},
    {"psi_scale", &settings.psi_scale}
  };

  // Node counts, boosts and integer switches.
  const std::map<std::string, int*> integer = {
    {"nr", &settings.nr},
    {"nu", &settings.nu},
    {"nv", &settings.nv},
    {"np", &settings.np},
    {"npu_log", &settings.npu_log},
    {"npu_linear", &settings.npu_linear},
    {"nell", &settings.nell},
    {"npsi_log", &settings.npsi_log},
    {"npsi_linear", &settings.npsi_linear},
    {"nmu_log", &settings.nmu_log},
    {"nmu_linear", &settings.nmu_linear},
    {"lmax", &settings.lmax},
    {"reference_mode", &settings.reference_mode},
    {"table_boost", &settings.table_boost},
    {"multipole_boost", &settings.multipole_boost},
    {"npsi", &settings.npsi},
    {"prepare_multipoles", &settings.prepare_multipoles},
    {"nshape", &settings.nshape},
    {"signed_baseline", &settings.signed_baseline},
    {"residual_scaling", &settings.residual_scaling}
  };

  for (const auto& item : values) {
    const std::string name = py::cast<std::string>(item.first);
    if (real.count(name)) {
      *real.at(name) = py::cast<double>(item.second);
      if (!(std::isfinite(*real.at(name)))) {
        spdlog::critical("3pcf physics interface: nonfinite interpolation "
          "setting");
        std::exit(1);
      }
    } else {
      // Not a real setting: the key must name an integer field, and the
      // value must be a Python int.
      if (!(0 != integer.count(name))) {
        spdlog::critical("3pcf physics interface: unknown interpolation "
          "setting");
        std::exit(1);
      }
      // YAML uses booleans for on/off options, including reference_mode.
      // Counts and refinement factors require actual integers.
      const bool toggle = name == "reference_mode" ||
          name == "prepare_multipoles" || name == "signed_baseline" ||
          name == "residual_scaling";
      if (!py::isinstance<py::int_>(item.second) ||
          (!toggle && py::isinstance<py::bool_>(item.second))) {
        spdlog::critical("3pcf physics interface: interpolation counts must "
          "be integers");
        std::exit(1);
      }
      *integer.at(name) = py::cast<int>(item.second);
    }
  }

  return settings;
}


// ---------------------------------------------------------------------------
// Production model factory. It borrows the caller's NumPy tables,
// validates them, and hands their pointers to physics_create_3pcf,
// which copies every physical value into an immutable C model.
// physics_3pcf.h defines the table contract and the units: k in h/Mpc,
// chi in Mpc/h, P in (Mpc/h)^3, a redshift grid that includes zero.
//
// The model carries no internal matter-bispectrum fit, so the
// baseline dictionary (the theory-supplied absolute bispectrum table
// of physics_3pcf.h) is mandatory, and an empty one is refused
// before any array is read.
//
// Compatibility inputs. The scalars omega_de, w0, wa and ns and the
// variance dictionary keep their place in every model signature, but
// the C model never reads them (physics_3pcf.h); sigma8 never rescales
// the supplied power.
//
// variance holds smoothing snapshots at anchor redshifts: R_NL, where
// the Gaussian-smoothed linear variance reaches one, the slope n_eff
// of the linear power there, and the rms amplitude sigma8.
//
// Parameters:
//   k, p_linear0      - wavenumbers and the z=0 linear power on them
//   z, p_nonlinear    - redshift grid and the [nz,nk] nonlinear power
//   chi, dz_dchi, growth - comoving distance, dz/dchi and the linear
//                       growth factor, all on the z grid
//   sources           - [nbin,nsource] source densities per unit z
//   omega_m           - matter density parameter today
//   omega_de..sigma8  - compatibility scalars (see above)
//   los_zmin, nlos    - lower redshift end and Gauss-Legendre order of
//                       the line-of-sight integral (physics_3pcf.h)
//   kernel_nz, source_readers, table_boost - preparation
//                       controls (physics_3pcf.h)
//   source_z          - optional separate source redshift axis
//   feedback          - optional paired hydro/DMO response dictionary
//   pixel_window      - optional W(ell) samples at integer ell
//   baseline          - theory-supplied absolute matter bispectrum
//                       dictionary (physics_3pcf.h); never empty
//   omega_m_z         - exact matter fraction Omega_m(z); required
//                       with the supplied bispectrum
//   variance          - compatibility snapshots; validated, never
//                       read by the C model
//   omega_m_redshift  - optional separate redshift axis of omega_m_z
//
// Returns:
//   shared owner of the C model; Python keeps it alive
// ---------------------------------------------------------------------------
static std::shared_ptr<physics_owner_3pcf> model_physics_common(
  const physics_array& k, // wavenumbers in h/Mpc
  const physics_array& p_linear0, // linear P(k,0), in (Mpc/h)^3
  const physics_array& z, // redshift coordinates of the supplied values
  const physics_array& p_nonlinear, // nonlinear P [z,k], in (Mpc/h)^3
  const physics_array& chi, // comoving distances at each z, in Mpc/h
  const physics_array& dz_dchi, // background Jacobian at each z, in h/Mpc
  const physics_array& growth, // linear growth D(z), normalized to D(0)=1
  const physics_array& sources,  // source densities per unit z, [bin,source node]
  const double omega_m, // matter density parameter today
  const double omega_de, // compatibility scalar; never read (the
                         // supplied flat background owns the expansion)
  const double w0, // compatibility scalar; never read
  const double wa, // compatibility scalar; never read
  const double ns, // compatibility scalar; never read
  const double sigma8, // compatibility scalar; does not rescale power
  const double los_zmin, // lower redshift end of the line of sight
  const int nlos, // Gauss-Legendre order of the line-of-sight integral
  const int kernel_nz, // number of radial-kernel preparation nodes
  const bool source_readers,  // retain cubic input readers for source comparisons
  const int table_boost,  // dense intervals per coarse interval; zero uses default
  const py::object& source_z, // optional redshift axis of the source densities
  const py::dict& feedback,  // optional paired hydro/DMO power and bispectrum responses
  const py::object& pixel_window,  // optional W(ell) samples at integer multipoles
  const py::dict& baseline, // required theory-supplied absolute B
  const py::object& omega_m_z, // required provider matter fraction
  const py::dict& variance, // compatibility snapshots; never read by C
  const py::object& omega_m_redshift = py::none() // optional fraction axis
)
{
  // Refuse a model without a supplied matter bispectrum before any
  // array is read (the header above states the reason).
  if (baseline.empty()) {
    throw py::value_error(
      "A theory-supplied matter bispectrum is required. Pass a nonempty "
    "baseline dictionary and omega_m_z.");
  }

  shape_physics(k, 1);
  shape_physics(p_linear0, 1);
  shape_physics(z, 1);
  shape_physics(p_nonlinear, 2);
  shape_physics(chi, 1);
  shape_physics(dz_dchi, 1);
  shape_physics(growth, 1);
  shape_physics(sources, 2);

  // The optional source axis obeys the same float64/contiguous rule as
  // the other production arrays, and the C constructor copies it before
  // returning. check_ asks whether the Python object already satisfies
  // the array type without converting it; reinterpret_borrow then wraps
  // that same object (a borrowed view, not a copy), so the adapter can
  // read it through the typed interface.
  physics_array source_axis;
  py::ssize_t nsource = z.size();
  if (!source_z.is_none()) {
    reject_masked_3pcf(source_z);
    if (!(physics_array::check_(source_z))) {
      spdlog::critical("3pcf physics interface: source_z must be a "
        "contiguous float64 NumPy array");
      std::exit(1);
    }
    source_axis = py::reinterpret_borrow<physics_array>(source_z);
    shape_physics(source_axis, 1);
    finite_physics(source_axis);
    nsource = source_axis.size();
  }

  // One chained cross-table check: the linear power lives on the k
  // axis; the nonlinear power is [nz,nk]; chi, dz/dchi and the growth
  // factor live on the z axis; each source row holds one density per
  // source-coordinate node.
  if (!(p_linear0.size() == k.size()
        && p_nonlinear.shape(0) == z.size()
        && p_nonlinear.shape(1) == k.size()
        && chi.size() == z.size() && dz_dchi.size() == z.size()
        && growth.size() == z.size() && sources.shape(1) == nsource)) {
    spdlog::critical("3pcf physics interface: model table shapes disagree");
    std::exit(1);
  }

  finite_physics(k);
  finite_physics(p_linear0);
  finite_physics(z);
  finite_physics(p_nonlinear);
  finite_physics(chi);
  finite_physics(dz_dchi);
  finite_physics(growth);
  finite_physics(sources);

  // Fill the C input struct: sizes and preparation controls first.
  physics_input_3pcf input = {};
  input.nk = static_cast<int>(k.size());
  input.nz = static_cast<int>(z.size());
  input.nbin = static_cast<int>(sources.shape(0));
  input.nlos = nlos;
  input.kernel_nz = kernel_nz;
  input.source_readers = source_readers ? 1 : 0;
  input.table_boost = table_boost;

  // Borrowed table pointers; physics_create_3pcf copies every table
  // before the constructor returns.
  input.k = k.data();
  input.p_linear0 = p_linear0.data();
  input.z = z.data();
  input.p_nonlinear = p_nonlinear.data();
  input.chi = chi.data();
  input.dz_dchi = dz_dchi.data();
  input.growth = growth.data();
  input.sources = sources.data();
  if (!source_z.is_none()) {
    input.nsource = static_cast<int>(nsource);
    input.source_z = source_axis.data();
  }

  // Scalars. omega_m sets the lensing-kernel and IA amplitudes; the
  // five compatibility scalars travel along unread (header above).
  input.los_zmin = los_zmin;
  input.omega_m = omega_m;
  input.omega_de = omega_de;
  input.w0 = w0;
  input.wa = wa;
  input.ns = ns;
  input.sigma8 = sigma8;

  // The optional paired hydro/DMO response arrives as a dictionary of
  // exactly eight entries: six arrays plus the two integers boost and
  // clamp (physics_3pcf.h documents each field). The borrowed arrays
  // stay alive in response_arrays until physics_create_3pcf has copied
  // them.
  feedback_input_3pcf response = {};
  std::vector<physics_array> response_arrays;
  if (!feedback.empty()) {
    const char* names[6] = {"z", "logk", "logu", "v",
      "log_power", "log_bispectrum"};
    if (!(8 == feedback.size()
          && feedback.contains("boost") && feedback.contains("clamp"))) {
      spdlog::critical("3pcf physics interface: feedback requires six "
        "arrays plus boost and clamp");
      std::exit(1);
    }

    for (int index=0; 6 > index; index++) {
      if (feedback.contains(names[index])) {
        reject_masked_3pcf(feedback[names[index]]);
      }
      if (!(feedback.contains(names[index])
            && physics_array::check_(feedback[names[index]]))) {
        spdlog::critical("3pcf physics interface: production feedback "
          "arrays must be contiguous float64 vectors");
        std::exit(1);
      }
      response_arrays.push_back(py::reinterpret_borrow<physics_array>(
        feedback[names[index]]));
      shape_physics(response_arrays.back(), 1);
      finite_physics(response_arrays.back());
    }

    const size_t nz = response_arrays[0].size();
    const size_t nk = response_arrays[1].size();
    const size_t nu = response_arrays[2].size();
    const size_t nv = response_arrays[3].size();

    // One chained check: each axis needs at least four nodes for cubic
    // preparation and must fit a C int; each division guard proves the
    // next multiplication cannot wrap around SIZE_MAX; the flattened
    // tables must then match their axis products exactly.
    if (!(4 <= nz && 4 <= nk && 4 <= nu && 4 <= nv
          && INT_MAX >= nz && INT_MAX >= nk && INT_MAX >= nu && INT_MAX >= nv
          && nz <= SIZE_MAX/nk && nz*nk <= SIZE_MAX/nu
          && nz*nk*nu <= SIZE_MAX/nv
          && static_cast<size_t>(response_arrays[4].size()) == nz*nk
          && static_cast<size_t>(response_arrays[5].size()) == nz*nk*nu*nv)) {
      spdlog::critical("3pcf physics interface: flattened paired feedback "
        "arrays disagree with their axes");
      std::exit(1);
    }

    response.nz = static_cast<int>(nz);
    response.nk = static_cast<int>(nk);
    response.nu = static_cast<int>(nu);
    response.nv = static_cast<int>(nv);
    response.z = response_arrays[0].data();
    response.logk = response_arrays[1].data();
    response.logu = response_arrays[2].data();
    response.v = response_arrays[3].data();
    response.log_power = response_arrays[4].data();
    response.log_bispectrum = response_arrays[5].data();
    response.boost = py::cast<int>(feedback["boost"]);
    response.clamp = py::cast<int>(feedback["clamp"]);
    input.feedback = &response;
  }

  // The optional pixel window borrows like source_z above. Its reader
  // interpolates linearly between integer multipoles, so it needs at
  // least two samples.
  physics_array window;
  if (!pixel_window.is_none()) {
    reject_masked_3pcf(pixel_window);
    if (!(physics_array::check_(pixel_window))) {
      spdlog::critical("3pcf physics interface: production pixel window "
        "must be a contiguous float64 vector");
      std::exit(1);
    }
    window = py::reinterpret_borrow<physics_array>(pixel_window);
    shape_physics(window, 1);
    if (!(2 <= window.size())) {
      spdlog::critical("3pcf physics interface: pixel window needs at least "
        "two integer-ell samples");
      std::exit(1);
    }
    finite_physics(window);
    input.nwindow = static_cast<int>(window.size());
    input.window = window.data();
  }

  // The supplied bispectrum and the matter fraction borrow Python
  // buffers the same way source_z does above, so their handles live
  // here, outside the if blocks, until the C constructor has copied
  // every table.
  baseline_input_3pcf supplied = {};
  std::vector<physics_array> baseline_arrays;
  physics_array matter_fraction;
  physics_array matter_axis;

  // omega_m_z is the exact matter fraction Omega_m(z) that the
  // halo-model covariance reads (physics_3pcf.h); the provider
  // computes it, because C reconstructs no expansion history.
  // - It lives on the background z grid unless omega_m_redshift
  //   supplies its own axis.
  // - An axis that arrives without its fraction is refused.
  if (!omega_m_redshift.is_none() && omega_m_z.is_none()) {
    throw py::value_error("omega_m_redshift requires omega_m_z");
  }

  if (!omega_m_z.is_none()) {
    reject_masked_3pcf(omega_m_z);
    if (!physics_array::check_(omega_m_z)) {
      throw py::value_error(
        "Omega_m(z) must be contiguous float64");
    }
    matter_fraction = py::reinterpret_borrow<physics_array>(omega_m_z);
    shape_physics(matter_fraction, 1);
    finite_physics(matter_fraction);

    // count is the length of the axis the fraction lives on: the
    // background z grid, or the separate axis when one is supplied.
    py::ssize_t count = z.size();
    if (!omega_m_redshift.is_none()) {
      reject_masked_3pcf(omega_m_redshift);
    if (!physics_array::check_(omega_m_redshift)) {
        throw py::value_error(
          "omega_m_redshift must be contiguous float64");
      }
      matter_axis = py::reinterpret_borrow<physics_array>(omega_m_redshift);
      shape_physics(matter_axis, 1);
      finite_physics(matter_axis);
      count = matter_axis.size();
      if (INT_MAX < count) {
        throw py::value_error(
          "omega_m_redshift exceeds C storage");
      }
      input.nomega = static_cast<int>(count);
      input.omega_m_redshift = matter_axis.data();
    }

    if (count != matter_fraction.size()) {
      throw py::value_error(
        "Omega_m(z) must match its redshift axis");
    }
    input.omega_m_z = matter_fraction.data();
  }

  // The supplied absolute matter bispectrum arrives as a dictionary
  // of exactly seven entries: the four uniform axes z, logk, logu and
  // v, the flattened table log_bispectrum, plus the two integers
  // boost and clamp (physics_3pcf.h documents each field).
  //
  // Natural cubic preparation needs at least four nodes per axis. The
  // running product of the axis counts is bounded by INT_MAX before
  // each multiplication, so the flattened size can neither wrap nor
  // overflow the C int fields.
  if (!baseline.empty()) {
    const char* names[5] = {"z", "logk", "logu", "v", "log_bispectrum"};
    if (7 != baseline.size()) {
      spdlog::critical(
        "3pcf: baseline requires five arrays, boost and clamp");
      std::exit(1);
    }
    if (!(baseline.contains("boost"))) {
      spdlog::critical(
        "3pcf: baseline boost is missing");
      std::exit(1);
    }
    if (!(baseline.contains("clamp"))) {
      spdlog::critical(
        "3pcf: baseline clamp is missing");
      std::exit(1);
    }

    // Borrow and check each array. size accumulates the product of the
    // four axis lengths for the table-size check after the loop.
    size_t size = 1;
    for (int axis=0; 5 > axis; axis++) {
      if (!(baseline.contains(names[axis]))) {
        spdlog::critical(
          "3pcf: baseline array is missing");
        std::exit(1);
      }
      reject_masked_3pcf(baseline[names[axis]]);
      if (!(physics_array::check_(baseline[names[axis]]))) {
        spdlog::critical(
          "3pcf: production baseline arrays must be contiguous float64");
        std::exit(1);
      }
      baseline_arrays.push_back(py::reinterpret_borrow<physics_array>(
        baseline[names[axis]]));
      shape_physics(baseline_arrays.back(), 1);
      finite_physics(baseline_arrays.back());

      // The first four entries are the axes; the fifth is the table.
      if (4 > axis) {
        const size_t count = baseline_arrays.back().size();
        if (!(4 <= count)) {
          spdlog::critical("3pcf: B axes need four nodes");
          std::exit(1);
        }
        if (!(count <= INT_MAX/size)) {
          spdlog::critical(
            "3pcf: B dimensions exceed C storage");
          std::exit(1);
        }
        size *= count;
      }
    }

    if (!(size == static_cast<size_t>(baseline_arrays[4].size()))) {
      spdlog::critical(
        "3pcf: B table size disagrees with axes");
      std::exit(1);
    }

    // Hand the borrowed axes and table to the C input; the arrays stay
    // alive in baseline_arrays until the constructor has copied them.
    supplied.nz = static_cast<int>(baseline_arrays[0].size());
    supplied.nk = static_cast<int>(baseline_arrays[1].size());
    supplied.nu = static_cast<int>(baseline_arrays[2].size());
    supplied.nv = static_cast<int>(baseline_arrays[3].size());
    supplied.z = baseline_arrays[0].data();
    supplied.logk = baseline_arrays[1].data();
    supplied.logu = baseline_arrays[2].data();
    supplied.v = baseline_arrays[3].data();
    supplied.log_bispectrum = baseline_arrays[4].data();
    supplied.boost = py::cast<int>(baseline["boost"]);
    supplied.clamp = py::cast<int>(baseline["clamp"]);
    input.baseline = &supplied;
  }

  // Validate the compatibility snapshots when a caller passes them. The
  // theory producer has already used its smoothing inputs to build the
  // supplied bispectrum, so the projection needs no pointers to those
  // arrays.
  if (!variance.empty()) {
    py::ssize_t anchors = 0;
    const char* names[4] = {"z", "rnl", "neff", "sigma8"};
    if (4 != variance.size()) {
      throw py::value_error("variance requires exactly z, rnl, neff, sigma8");
    }

    // Each snapshot is a finite float64 vector; all four share one
    // anchor count, which must reach four.
    for (const char* name : names) {
      if (variance.contains(name)) {
        reject_masked_3pcf(variance[name]);
      }
      if (!variance.contains(name)
          || !physics_array::check_(variance[name])) {
        throw py::value_error("variance requires contiguous float64 arrays");
      }
      const physics_array values =
          py::reinterpret_borrow<physics_array>(variance[name]);
      shape_physics(values, 1);
      finite_physics(values);
      if (0 == anchors) {
        anchors = values.size();
      } else if (anchors != values.size()) {
        throw py::value_error("variance array lengths disagree");
      }
    }
    if (4 > anchors) {
      throw py::value_error("variance requires at least four anchors");
    }
  }

  return std::make_shared<physics_owner_3pcf>(input);
}

static physics_array original_physics_array(const py::object& supplied)
{
  reject_masked_3pcf(supplied);
  if (!physics_array::check_(supplied)) {
    throw py::type_error("Production physics arrays need C-order float64");
  }
  return py::reinterpret_borrow<physics_array>(supplied);
}


static physics_int_array original_physics_int_array(
    const py::object& supplied)
{
  reject_masked_3pcf(supplied);
  if (!physics_int_array::check_(supplied)) {
    throw py::type_error("Production labels need C-order int32");
  }
  return py::reinterpret_borrow<physics_int_array>(supplied);
}


static physics_notebook_array notebook_physics_array(
    const py::handle supplied)
{
  reject_masked_3pcf(supplied);
  return py::cast<physics_notebook_array>(supplied);
}

static physics_notebook_int notebook_physics_int(
    const py::handle supplied)
{
  reject_masked_3pcf(supplied);
  return py::cast<physics_notebook_int>(supplied);
}


// ---------------------------------------------------------------------------
// Production constructor binding of PhysicsModel. The Python keyword
// order lists the optional dictionaries as the binding exposes them,
// while model_physics_common groups the supplied bispectrum with its
// matter fraction; this thin forwarder only reorders the arguments.
// ---------------------------------------------------------------------------
static std::shared_ptr<physics_owner_3pcf> model_physics(
  const py::object& raw_k, // wave numbers, h/Mpc
  const py::object& raw_p_linear0, // linear P(z=0), (Mpc/h)^3
  const py::object& raw_z, // background z, includes zero
  const py::object& raw_p_nonlinear, // P [nz,nk], (Mpc/h)^3
  const py::object& raw_chi, // distance, Mpc/h
  const py::object& raw_dz_dchi, // Jacobian, h/Mpc
  const py::object& raw_growth, // D(z), one today
  const py::object& raw_sources, // density [nbin,nsource] per z
  const double omega_m, // matter fraction today
  const double omega_de, // compatibility scalar; never read (the
                         // supplied flat background owns the expansion)
  const double w0, // compatibility scalar; never read
  const double wa, // compatibility scalar; never read
  const double ns, // compatibility scalar; never read
  const double sigma8, // compatibility scalar; does not rescale power
  const double los_zmin, // lower redshift end of the line of sight
  const int nlos, // Gauss-Legendre order of the line-of-sight integral
  const int kernel_nz, // radial-kernel sampling
  const bool source_readers, // cubic comparison mode
  const int table_boost, // dense-grid refinement
  const py::object& source_z, // optional source z axis
  const py::dict& feedback, // optional paired responses
  const py::object& pixel_window, // optional integer-ell window
  const py::dict& variance, // compatibility snapshots; never read by C
  const py::object& omega_m_z, // exact matter fraction (required)
  const py::object& omega_m_redshift, // optional fraction axis
  const py::dict& baseline // required theory-supplied matter bispectrum
)
{
  const physics_array k = original_physics_array(raw_k);
  const physics_array p_linear0 = original_physics_array(raw_p_linear0);
  const physics_array z = original_physics_array(raw_z);
  const physics_array p_nonlinear = original_physics_array(raw_p_nonlinear);
  const physics_array chi = original_physics_array(raw_chi);
  const physics_array dz_dchi = original_physics_array(raw_dz_dchi);
  const physics_array growth = original_physics_array(raw_growth);
  const physics_array sources = original_physics_array(raw_sources);
  return model_physics_common(k, p_linear0, z, p_nonlinear, chi, dz_dchi,
    growth,
    sources, omega_m, omega_de, w0, wa, ns, sigma8, los_zmin, nlos,
    kernel_nz,
    source_readers,
    table_boost, source_z, feedback, pixel_window,
    baseline, omega_m_z, variance, omega_m_redshift);
}


// ---------------------------------------------------------------------------
// Production factory behind PhysicsModelWithBispectrum: the explicit
// route for a model built from a supplied matter bispectrum. The
// caller provides the absolute B table and Omega_m(z).
//
// The signature drops the dark-energy and tilt scalars, because the
// supplied tables already carry the whole expansion history; the
// forwarder passes zeros into those compatibility fields. A missing
// baseline dictionary or a missing Omega_m(z) is refused before any
// array is read.
// ---------------------------------------------------------------------------
static std::shared_ptr<physics_owner_3pcf> model_physics_with_bispectrum(
  const py::object& raw_k, // wavenumbers, h/Mpc
  const py::object& raw_p_linear0, // linear P at z=0, (Mpc/h)^3
  const py::object& raw_z, // background redshift grid, includes zero
  const py::object& raw_p_nonlinear, // nonlinear P [nz,nk], (Mpc/h)^3
  const py::object& raw_chi, // comoving distance, Mpc/h
  const py::object& raw_dz_dchi, // background Jacobian, h/Mpc
  const py::object& raw_growth, // linear D(z), normalized to one today
  const py::object& raw_sources, // density [nbin,nsource] per z
  const double omega_m, // matter fraction today for lensing and IA
  const double sigma8, // compatibility scalar; does not rescale power
  const py::dict& baseline, // absolute ln B and its four uniform axes
  const py::object& omega_m_z, // matter fraction on background z [nz]
  const double los_zmin, // lower redshift end of the line of sight
  const int nlos, // Gauss-Legendre order of the line-of-sight integral
  const int kernel_nz, // radial-kernel sampling
  const bool source_readers, // original cubic-reader comparison mode
  const int table_boost, // dense power/background intervals per input interval
  const py::object& source_z, // optional independent source redshift axis
  const py::dict& feedback, // optional independent hydro/DMO ratios
  const py::object& pixel_window, // optional integer-ell angular window
  const py::dict& variance, // compatibility snapshots; never read by C
  const py::object& omega_m_redshift // optional fraction axis
)
{
  const physics_array k = original_physics_array(raw_k);
  const physics_array p_linear0 = original_physics_array(raw_p_linear0);
  const physics_array z = original_physics_array(raw_z);
  const physics_array p_nonlinear = original_physics_array(raw_p_nonlinear);
  const physics_array chi = original_physics_array(raw_chi);
  const physics_array dz_dchi = original_physics_array(raw_dz_dchi);
  const physics_array growth = original_physics_array(raw_growth);
  const physics_array sources = original_physics_array(raw_sources);
  // An empty baseline is refused: the C model has no bispectrum of its
  // own. The four zeros below fill compatibility fields that the C
  // model never reads; they are not a background.
  if (baseline.empty()) {
    throw py::value_error(
      "supplied B requires a nonempty baseline dictionary");
  }
  if (omega_m_z.is_none()) {
    throw py::value_error(
      "supplied B requires Omega_m(z) on the background grid");
  }
  return model_physics_common(k, p_linear0, z, p_nonlinear, chi, dz_dchi,
    growth,
    sources, omega_m, 0.0, 0.0, 0.0, 0.0, sigma8, los_zmin, nlos,
    kernel_nz,
    source_readers,
    table_boost, source_z, feedback, pixel_window,
    baseline, omega_m_z, variance, omega_m_redshift);
}



// ---------------------------------------------------------------------------
// Notebook model factory: the copying twin of model_physics. It copies
// every array, sliced and Fortran-order inputs included, into
// Armadillo storage and defers validation and repacking to
// physics_model_cpp_3pcf in physics_wrapper.cpp. The arguments match
// model_physics.
// ---------------------------------------------------------------------------
static std::shared_ptr<physics_owner_3pcf> model_notebook_physics_common(
  const physics_notebook_array& k, // wavenumbers in h/Mpc
  const physics_notebook_array& p_linear0, // linear P(k,0), in (Mpc/h)^3
  const physics_notebook_array& z,  // redshift coordinates of the supplied values
  const physics_notebook_array& p_nonlinear, // nonlinear P [z,k], in (Mpc/h)^3
  const physics_notebook_array& chi, // comoving distances at each z, in Mpc/h
  const physics_notebook_array& dz_dchi,  // background Jacobian at each z, in h/Mpc
  const physics_notebook_array& growth,  // linear growth D(z), normalized to D(0)=1
  const physics_notebook_array& sources,  // source densities per unit z, [bin,source node]
  const double omega_m, // matter density parameter today
  const double omega_de, // compatibility scalar; never read (the
                         // supplied flat background owns the expansion)
  const double w0, // compatibility scalar; never read
  const double wa, // compatibility scalar; never read
  const double ns, // compatibility scalar; never read
  const double sigma8, // compatibility scalar; does not rescale power
  const double los_zmin, // lower redshift end of the line of sight
  const int nlos, // Gauss-Legendre order of the line-of-sight integral
  const int kernel_nz, // number of radial-kernel preparation nodes
  const bool source_readers,  // retain cubic input readers for source comparisons
  const int table_boost,  // dense intervals per coarse interval; zero uses default
  const py::object& source_z, // optional redshift axis of the source densities
  const py::dict& feedback,  // optional paired hydro/DMO power and bispectrum responses
  const py::object& pixel_window,  // optional W(ell) samples at integer multipoles
  const py::dict& baseline, // required theory-supplied absolute B
  const py::object& omega_m_z, // required provider matter fraction
  const py::dict& variance, // compatibility snapshots; never read by C
  const py::object& omega_m_redshift = py::none() // optional fraction axis
)
{
  // Refuse a model without a supplied matter bispectrum before any
  // copy is made (model_physics_common states the reason).
  if (baseline.empty()) {
    throw py::value_error(
      "A theory-supplied matter bispectrum is required. Pass a nonempty "
    "baseline dictionary and omega_m_z.");
  }

  // Copy the required tables into owning Armadillo storage.
  const arma::Col<double> wave = copy_column_physics(k);
  const arma::Col<double> linear = copy_column_physics(p_linear0);
  const arma::Col<double> redshift = copy_column_physics(z);
  const arma::Mat<double> nonlinear = copy_matrix_physics(p_nonlinear);
  const arma::Col<double> distance = copy_column_physics(chi);
  const arma::Col<double> jacobian = copy_column_physics(dz_dchi);
  const arma::Col<double> normalized_growth = copy_column_physics(growth);
  const arma::Mat<double> density = copy_matrix_physics(sources);

  arma::Col<double> source_axis;
  if (!source_z.is_none()) {
    const physics_notebook_array supplied =
        notebook_physics_array(source_z);
    source_axis = copy_column_physics(supplied);
  }

  // The optional paired hydro/DMO response: the eight fields of
  // model_physics_common. physics_model_cpp_3pcf checks the axis sizes
  // after the copies.
  physics_feedback_tables_cpp_3pcf response;
  if (!feedback.empty()) {
    const char* names[8] = {"z", "logk", "logu", "v", "log_power",
      "log_bispectrum", "boost", "clamp"};
    if (!(8 == feedback.size())) {
      spdlog::critical("3pcf physics interface: feedback requires six "
        "arrays plus boost and clamp");
      std::exit(1);
    }

    for (const char* name : names) {
      if (!(feedback.contains(name))) {
        spdlog::critical("3pcf physics interface: missing notebook feedback "
          "field");
        std::exit(1);
      }
    }

    response.z = copy_column_physics(notebook_physics_array(
      feedback["z"]));
    response.logk = copy_column_physics(notebook_physics_array(
      feedback["logk"]));
    response.logu = copy_column_physics(notebook_physics_array(
      feedback["logu"]));
    response.v = copy_column_physics(notebook_physics_array(
      feedback["v"]));
    response.log_power = copy_column_physics(notebook_physics_array(
      feedback["log_power"]));
    response.log_bispectrum = copy_column_physics(
      notebook_physics_array(feedback["log_bispectrum"]));
    response.boost = py::cast<int>(feedback["boost"]);
    response.clamp = py::cast<int>(feedback["clamp"]);
  }

  arma::Col<double> window;
  if (!pixel_window.is_none()) {
    window = copy_column_physics(
      notebook_physics_array(pixel_window));
  }

  physics_baseline_table_cpp_3pcf supplied;
  arma::Col<double> matter_fraction;
  arma::Col<double> matter_axis;

  // Omega_m(z) and its optional axis copy like every other notebook
  // column; model_physics_common explains what the fraction feeds and
  // why an axis that arrives without its fraction is refused.
  if (!omega_m_redshift.is_none() && omega_m_z.is_none()) {
    throw py::value_error("omega_m_redshift requires omega_m_z");
  }
  if (!omega_m_z.is_none()) {
    matter_fraction = copy_column_physics(
      notebook_physics_array(omega_m_z));
  }
  if (!omega_m_redshift.is_none()) {
    matter_axis = copy_column_physics(
      notebook_physics_array(omega_m_redshift));
  }

  // The notebook baseline dictionary repeats the production contract:
  // exactly the five arrays plus boost and clamp. The axis-count and
  // size checks run after these copies, inside physics_model_cpp_3pcf.
  const char* names[7] = {"z", "logk", "logu", "v", "log_bispectrum",
    "boost", "clamp"};
  if (7 != baseline.size()) {
    spdlog::critical(
      "3pcf: baseline requires five arrays, boost and clamp");
    std::exit(1);
  }
  for (const char* name : names) {
    if (!baseline.contains(name)) {
      spdlog::critical(
        "3pcf: missing notebook baseline field");
      std::exit(1);
    }
  }

  supplied.z = copy_column_physics(
    notebook_physics_array(baseline["z"]));
  supplied.logk = copy_column_physics(
    notebook_physics_array(baseline["logk"]));
  supplied.logu = copy_column_physics(
    notebook_physics_array(baseline["logu"]));
  supplied.v = copy_column_physics(
    notebook_physics_array(baseline["v"]));
  supplied.log_bispectrum = copy_column_physics(
    notebook_physics_array(baseline["log_bispectrum"]));
  supplied.boost = py::cast<int>(baseline["boost"]);
  supplied.clamp = py::cast<int>(baseline["clamp"]);

  // The compatibility variance snapshots copy like every other
  // notebook column (model_physics_common defines them); the C model
  // never reads them.
  physics_variance_tables_cpp_3pcf fit;
  if (!variance.empty()) {
    const char* names[4] = {"z", "rnl", "neff", "sigma8"};
    if (4 != variance.size()) {
      throw py::value_error("variance requires exactly z, rnl, neff, sigma8");
    }
    for (const char* name : names) {
      if (!variance.contains(name)) {
        throw py::value_error("missing notebook variance field");
      }
    }

    fit.z = copy_column_physics(
      notebook_physics_array(variance["z"]));
    fit.rnl = copy_column_physics(
      notebook_physics_array(variance["rnl"]));
    fit.neff = copy_column_physics(
      notebook_physics_array(variance["neff"]));
    fit.sigma8 = copy_column_physics(
      notebook_physics_array(variance["sigma8"]));
  }

  return physics_model_cpp_3pcf(wave, linear, redshift, nonlinear, distance,
    jacobian, normalized_growth, density, omega_m, omega_de, w0, wa, ns,
    sigma8, los_zmin, nlos, kernel_nz, source_readers, table_boost,
    source_axis,
    feedback.empty() ? nullptr : &response,
    pixel_window.is_none() ? nullptr : &window,
    &supplied,
    omega_m_z.is_none() ? nullptr : &matter_fraction,
    variance.empty() ? nullptr : &fit,
    omega_m_redshift.is_none() ? nullptr : &matter_axis);
}

// ---------------------------------------------------------------------------
// Notebook constructor binding: the copying twin of model_physics,
// with the same Python keyword order; this thin forwarder only
// reorders the arguments for model_notebook_physics_common.
// ---------------------------------------------------------------------------
static std::shared_ptr<physics_owner_3pcf> model_notebook_physics(
  const py::object& raw_k, // wave numbers, h/Mpc
  const py::object& raw_p_linear0, // linear P(z=0), (Mpc/h)^3
  const py::object& raw_z, // background z, includes zero
  const py::object& raw_p_nonlinear, // P [nz,nk], (Mpc/h)^3
  const py::object& raw_chi, // distance, Mpc/h
  const py::object& raw_dz_dchi, // Jacobian, h/Mpc
  const py::object& raw_growth, // D(z), one today
  const py::object& raw_sources, // density [nbin,nsource] per z
  const double omega_m, // matter fraction today
  const double omega_de, // compatibility scalar; never read (the
                         // supplied flat background owns the expansion)
  const double w0, // compatibility scalar; never read
  const double wa, // compatibility scalar; never read
  const double ns, // compatibility scalar; never read
  const double sigma8, // compatibility scalar; does not rescale power
  const double los_zmin, // lower redshift end of the line of sight
  const int nlos, // Gauss-Legendre order of the line-of-sight integral
  const int kernel_nz, // radial-kernel sampling
  const bool source_readers, // cubic comparison mode
  const int table_boost, // dense-grid refinement
  const py::object& source_z, // optional source z axis
  const py::dict& feedback, // optional paired responses
  const py::object& pixel_window, // optional integer-ell window
  const py::dict& variance, // compatibility snapshots; never read by C
  const py::object& omega_m_z, // exact matter fraction (required)
  const py::object& omega_m_redshift, // optional fraction axis
  const py::dict& baseline // required theory-supplied matter bispectrum
)
{
  const physics_notebook_array k = notebook_physics_array(raw_k);
  const physics_notebook_array p_linear0 =
      notebook_physics_array(raw_p_linear0);
  const physics_notebook_array z = notebook_physics_array(raw_z);
  const physics_notebook_array p_nonlinear =
      notebook_physics_array(raw_p_nonlinear);
  const physics_notebook_array chi = notebook_physics_array(raw_chi);
  const physics_notebook_array dz_dchi = notebook_physics_array(raw_dz_dchi);
  const physics_notebook_array growth = notebook_physics_array(raw_growth);
  const physics_notebook_array sources = notebook_physics_array(raw_sources);
  return model_notebook_physics_common(k, p_linear0, z, p_nonlinear, chi,
    dz_dchi,
    growth, sources, omega_m, omega_de, w0, wa, ns, sigma8, los_zmin, nlos,
    kernel_nz,
    source_readers, table_boost, source_z, feedback, pixel_window,
    baseline, omega_m_z, variance, omega_m_redshift);
}


// ---------------------------------------------------------------------------
// Notebook factory behind the copying PhysicsModelWithBispectrum
// route: the twin of model_physics_with_bispectrum, with the same
// dropped scalars, the same zeros in the compatibility fields and the
// same refusals.
// ---------------------------------------------------------------------------
static std::shared_ptr<physics_owner_3pcf>
model_notebook_physics_with_bispectrum(
  const py::object& raw_k, // wavenumbers, h/Mpc
  const py::object& raw_p_linear0, // linear P at z=0, (Mpc/h)^3
  const py::object& raw_z, // background redshift grid, includes zero
  const py::object& raw_p_nonlinear, // nonlinear P [nz,nk], (Mpc/h)^3
  const py::object& raw_chi, // comoving distance, Mpc/h
  const py::object& raw_dz_dchi, // background Jacobian, h/Mpc
  const py::object& raw_growth, // linear D(z), normalized to one today
  const py::object& raw_sources, // density [nbin,nsource] per z
  const double omega_m, // matter fraction today for lensing and IA
  const double sigma8, // compatibility scalar; does not rescale power
  const py::dict& baseline, // absolute ln B and its four uniform axes
  const py::object& omega_m_z, // matter fraction on background z [nz]
  const double los_zmin, // lower redshift end of the line of sight
  const int nlos, // Gauss-Legendre order of the line-of-sight integral
  const int kernel_nz, // radial-kernel sampling
  const bool source_readers, // original cubic-reader comparison mode
  const int table_boost, // dense power/background intervals per input interval
  const py::object& source_z, // optional independent source redshift axis
  const py::dict& feedback, // optional independent hydro/DMO ratios
  const py::object& pixel_window, // optional integer-ell angular window
  const py::dict& variance, // compatibility snapshots; never read by C
  const py::object& omega_m_redshift // optional fraction axis
)
{
  const physics_notebook_array k = notebook_physics_array(raw_k);
  const physics_notebook_array p_linear0 =
      notebook_physics_array(raw_p_linear0);
  const physics_notebook_array z = notebook_physics_array(raw_z);
  const physics_notebook_array p_nonlinear =
      notebook_physics_array(raw_p_nonlinear);
  const physics_notebook_array chi = notebook_physics_array(raw_chi);
  const physics_notebook_array dz_dchi = notebook_physics_array(raw_dz_dchi);
  const physics_notebook_array growth = notebook_physics_array(raw_growth);
  const physics_notebook_array sources = notebook_physics_array(raw_sources);
  // Refusals and four compatibility zeros as in model_physics_with_bispectrum.
  if (baseline.empty()) {
    throw py::value_error(
      "supplied B requires a nonempty baseline dictionary");
  }
  if (omega_m_z.is_none()) {
    throw py::value_error(
      "supplied B requires Omega_m(z) on the background grid");
  }
  return model_notebook_physics_common(k, p_linear0, z, p_nonlinear, chi,
    dz_dchi,
    growth, sources, omega_m, 0.0, 0.0, 0.0, 0.0, sigma8, los_zmin, nlos,
    kernel_nz,
    source_readers, table_boost, source_z, feedback, pixel_window,
    baseline, omega_m_z, variance, omega_m_redshift);
}



// ---------------------------------------------------------------------------
// Production point evaluator shared by several methods. One integer
// selects the physical operation, and physics_3pcf.h holds each C
// function it reaches:
//
//   0 - matter bispectrum (physics_matter_3pcf)
//   1 - the nineteen IA bispectra (physics_ia_bispectra_3pcf)
//   2 - projected bispectrum through a shared projector; takes the
//       three source bins instead of redshifts
//   3 - the nineteen IA bispectra for triangles of one common shape
//       (physics_ia_same_shape_3pcf), evaluated in a single C call
//   4 - baryon-feedback bispectrum response
//       (physics_feedback_bispectrum_3pcf)
//
// Parameters:
//   owner      - the immutable model
//   sides      - [point,3] triangle sides: k in h/Mpc, or multipoles
//                ell for operation 2
//   redshifts  - [point] evaluation redshifts (operations 0, 1, 3, 4)
//   bins       - [3] ordered source bins (operation 2 only)
//   parameters - IA parameter choice (physics_ia_3pcf)
//   operation, component, remove_alignment - see above and
//                physics_3pcf.h
//
// Returns:
//   NumPy array [point] or [point,19], checked finite
//
// Refuses (ValueError): an unknown operation, a component outside the
// range of operations 0 and 2, sides that do not form a positive finite
// triangle, and a redshift outside [0, z_max] of the model.
// ---------------------------------------------------------------------------
static physics_array points_physics(
  const physics_owner_3pcf& owner, // owner of the immutable physical model
  const physics_array& sides,  // triangles [point,3], in h/Mpc or angular multipoles
  const physics_array& redshifts,  // redshift for each physical query; empty after projection
  const physics_int_array& bins,  // ordered source-bin labels for the requested correlation
  const physics_ia_3pcf& parameters,  // intrinsic-alignment and feedback parameters
  const int operation,  // 0=matter, 1=IA, 2=projected, 3=shared-shape IA, 4=response
  const int component, // matter term (0 supplied B, 1 tree) or
                       // projected split, selected by operation
  const bool remove_alignment  // omit the linear-alignment baseline from IA outputs
)
{
  shape_physics(sides, 2);
  finite_physics(sides);
  if (!(3 == sides.shape(1))) {
    spdlog::critical("3pcf physics interface: sides must have shape [point,3]");
    std::exit(1);
  }

  if (2 == operation) {
    shape_physics(bins, 1);
    aligned_physics(bins, alignof(int));
    if (!(3 == bins.size())) {
      spdlog::critical("3pcf physics interface: three bins are required");
      std::exit(1);
    }
  } else {
    shape_physics(redshifts, 1);
    finite_physics(redshifts);
    if (!(redshifts.size() == sides.shape(0))) {
      spdlog::critical("3pcf physics interface: redshift and triangle "
        "counts disagree");
      std::exit(1);
    }
  }

  // component selects a term only in operation 0 (0 supplied B, 1 tree)
  // and operation 2 (0 total, 1 NLA baseline, 2 residual IA); the other
  // operations ignore it.
  if (!(operation >= 0 && operation <= 4
        && ((0 == operation && component >= 0 && component <= 1)
            || (2 == operation && component >= 0 && component <= 2)
            || (0 != operation && 2 != operation)))) {
    throw py::value_error("Invalid 3pcf operation component.");
  }
  if ((0 == operation ||
      2 == operation) &&
      !std::isfinite(parameters.fb)) {
    throw py::value_error("Matter feedback amplitude must be finite.");
  }
  if (4 == operation && !std::isfinite(parameters.feedback_amplitude)) {
    throw py::value_error("Bispectrum response amplitude must be finite.");
  }
  // Each row must close as a triangle: three positive sides with a finite
  // sum, and the largest side no longer than the other two together,
  // written as 2*largest <= perimeter. The factor 1 + 32*DBL_EPSILON
  // keeps a flat triangle (largest = sum of the others) valid when
  // rounding makes its perimeter slightly short. Redshifts must lie in
  // [0, z_max], the redshift range of the model tables
  // (physics_model_zmax_3pcf).
  for (py::ssize_t row=0; row<sides.shape(0); row++) {
    const double first = *sides.data(row, 0);
    const double second = *sides.data(row, 1);
    const double third = *sides.data(row, 2);
    const double perimeter = first + second + third;
    const double largest = std::max(first, std::max(second, third));
    if (!(first > 0.0 && second > 0.0 && third > 0.0
          && std::isfinite(perimeter)
          && largest <= 0.5*perimeter*(1.0 + 32.0*DBL_EPSILON))) {
      throw py::value_error("3pcf sides must form a finite triangle.");
    }
    if (2 != operation && !(*redshifts.data(row) >= 0.0
          && *redshifts.data(row) <= physics_model_zmax_3pcf(owner.get()))) {
      throw py::value_error("3pcf redshifts must lie in [0, zmax].");
    }
  }

  const int count = static_cast<int>(sides.shape(0));

  // Operations 1 and 3 return the nineteen density/E/B leg combinations
  // that physics_ia_bispectra_3pcf lists in physics_3pcf.h; every other
  // operation returns one value per triangle.
  const int ncomponent = 1 == operation || 3 == operation ? 19 : 1;
  const py::ssize_t point_count = static_cast<py::ssize_t>(count);
  const py::ssize_t component_count = static_cast<py::ssize_t>(ncomponent);
  const bool by_component = 1 == operation || 3 == operation;
  physics_array output = by_component
      ? physics_array({point_count, component_count})
      : physics_array(point_count);

  const double* triangles = sides.data();
  const double* redshift_values = redshifts.data();
  double* result = output.mutable_data();

  if (3 == operation) {
    {
      // Keep the GIL while C reads borrowed arrays; workers use raw C pointers.
      physics_ia_same_shape_3pcf(owner.get(), &parameters, count, triangles,
        redshift_values, remove_alignment ? 1 : 0, result);
    }
    finite_physics(output);
    return output;
  }

  int first_parallel = 0;
  if (4 == operation && 0.0 != parameters.feedback_amplitude) {
    // A missing feedback table aborts in C. Evaluate the first row on
    // the calling thread before workers can reach that validation.
    result[0] = physics_feedback_bispectrum_3pcf(owner.get(),
      triangles, redshift_values[0], parameters.feedback_amplitude);
    first_parallel = 1;
  }

  // One projector serves the whole loop below: the adapter creates it
  // before the parallel region and destroys it after, and every worker
  // reads it without writing. physics_3pcf.h states this thread
  // contract: a projection and its model support simultaneous
  // read-only calls.
  //
  // std::unique_ptr with physics_projector_destroy_3pcf as its deleter
  // calls that function when projection leaves scope, on every exit
  // path; for operations other than 2 it holds nullptr.
  std::unique_ptr<physics_projection_3pcf,
    decltype(&physics_projector_destroy_3pcf)> projection(
      2 == operation
        ? physics_projector_create_3pcf(owner.get(), &parameters, bins.data())
        : nullptr,
      physics_projector_destroy_3pcf);
  {
    // Keep the GIL while C reads borrowed arrays; workers use raw C pointers.

    // Each iteration evaluates one physical triangle: three sides plus
    // its redshift, or the shared projector for operation 2. The
    // triangles are independent because the model and the projector
    // are read-only here, so the loop parallelizes over points.
    //
    // if(!omp_in_parallel()) keeps this loop serial when the caller
    // already runs inside an OpenMP region: nested parallel regions
    // would oversubscribe the cores.
    #pragma omp parallel for if(!omp_in_parallel()) schedule(static)
    for (int point=first_parallel; point<count; point++) {
      const double* triangle = triangles + static_cast<size_t>(point)*3;

      // Each branch writes only the output slot of its own point, so
      // the workers never write to shared memory.
      if (0 == operation) { // matter bispectrum
        result[point] = physics_matter_3pcf(owner.get(), triangle[0],
          triangle[1], triangle[2], redshift_values[point], component,
          parameters.fb);
      } else if (1 == operation) { // nineteen IA bispectra
        physics_ia_bispectra_3pcf(owner.get(), &parameters, triangle[0],
          triangle[1], triangle[2], redshift_values[point],
          remove_alignment ? 1 : 0,
          result + static_cast<size_t>(point)*ncomponent);
      } else if (4 == operation) { // feedback bispectrum response
        result[point] = physics_feedback_bispectrum_3pcf(owner.get(),
          triangle, redshift_values[point], parameters.feedback_amplitude);
      } else { // operation 2: projection through the shared projector
        result[point] = physics_projected_3pcf(projection.get(), triangle[0],
          triangle[1], triangle[2], component);
      }
    }
  }

  finite_physics(output);

  return output;
}


// ---------------------------------------------------------------------------
// Notebook point evaluator: copy the inputs into Armadillo, run the
// serial twin physics_points_cpp_3pcf (physics_wrapper.cpp), and copy
// its matrix back into a NumPy array. Operations and arguments match
// points_physics.
// ---------------------------------------------------------------------------
static physics_array points_notebook_physics(
  const physics_owner_3pcf& owner, // owner of the immutable physical model
  const physics_notebook_array& sides,  // triangles [point,3], in h/Mpc or angular multipoles
  const physics_notebook_array& redshifts,  // z per query, empty for projections
  const physics_notebook_int& bins,  // ordered source-bin labels for the requested correlation
  const physics_ia_3pcf& parameters,  // intrinsic-alignment and feedback parameters
  const int operation,  // 0=matter, 1=IA, 2=projected, 3=shared-shape IA, 4=response
  const int component, // matter term (0 supplied B, 1 tree) or
                       // projected split, selected by operation
  const bool remove_alignment  // omit the linear-alignment baseline from IA outputs
)
{
  const arma::Mat<double> triangles = copy_matrix_physics(sides);
  arma::Col<double> redshift;
  arma::Col<int> bin;

  if (2 == operation) {
    bin = copy_column_physics(bins);
  } else {
    redshift = copy_column_physics(redshifts);
  }

  arma::Mat<double> result = physics_points_cpp_3pcf(owner, triangles,
    redshift, bin, parameters, operation, component, remove_alignment);

  // std::move lets CARMA take ownership of the result. physics_array
  // copies the temporary array into C order when needed.
  physics_array output(
      carma::mat_to_arr(std::move(result)));
  // Only the IA decomposition carries a second axis of coefficients.
  if (1 != operation && 3 != operation) {
    output = output.reshape({output.size()});
  }
  finite_physics(output);

  return output;
}


// ---------------------------------------------------------------------------
// Direct Legendre multipoles b_L(ell1,ell2) of the projected
// bispectrum, through the mu quadrature of physics_multipoles_3pcf;
// physics_3pcf.h displays the defining integral.
//
// Parameters:
//   ell        - Fourier sides of the b_L output grid
//   bins       - [3] ordered source bins
//   parameters - IA parameter dictionary (see parameters_physics)
//   lmax, nmu  - Legendre cutoff and mu quadrature resolution
//   component  - total=0, NLA baseline=1, residual IA=2
//
// Returns:
//   NumPy array [lmax+1,nell,nell], checked finite
// ---------------------------------------------------------------------------
static physics_array multipoles_physics(
  const physics_owner_3pcf& owner, // owner of the immutable physical model
  const physics_array& ell, // angular-multipole nodes
  const physics_int_array& bins,  // ordered source-bin labels for the requested correlation
  const py::dict& parameters, // intrinsic-alignment and feedback parameters
  const int lmax, // largest retained Legendre degree L
  const int nmu, // angular quadrature nodes per Legendre integral
  const int component // 0=total, 1=NLA baseline, 2=residual IA
)
{
  shape_physics(ell, 1);
  shape_physics(bins, 1);
  finite_physics(ell);
  aligned_physics(bins, alignof(int));

  if (!(3 == bins.size() && 0 <= lmax && INT_MAX > lmax)) {
    spdlog::critical("3pcf physics interface: invalid multipole dimensions");
    std::exit(1);
  }

  if (component < 0 || component > 2) {
    throw py::value_error("Multipole component must be 0, 1 or 2.");
  }
  const size_t nell = static_cast<size_t>(ell.size());

  // Overflow guards before allocating [lmax+1,nell,nell]: first
  // nell*nell, then the full element count with lmax+1. The byte bound
  // uses PY_SSIZE_T_MAX because NumPy measures its allocations with
  // the signed ssize_t. (The notebook twin allocates an Armadillo
  // buffer and bounds the same count by SIZE_MAX instead.)
  if (!(nell <= SIZE_MAX/nell
        && static_cast<size_t>(lmax + 1) <= SIZE_MAX/(nell*nell)
        && static_cast<size_t>(lmax + 1)*nell*nell
        <= static_cast<size_t>(PY_SSIZE_T_MAX)/sizeof(double))) {
    spdlog::critical("3pcf physics interface: multipole allocation size "
      "overflows");
    std::exit(1);
  }

  physics_array result({static_cast<py::ssize_t>(lmax + 1),
    ell.size(), ell.size()});
  const physics_ia_3pcf ia = parameters_physics(parameters);
  const int* bin_values = bins.data();
  const double* ell_values = ell.data();
  double* result_values = result.mutable_data();
  const int ell_count = static_cast<int>(ell.size());
  {
    physics_multipoles_3pcf(owner.get(), &ia, bin_values,
      ell_count, ell_values, lmax, nmu, component, result_values);
  }

  finite_physics(result);

  return result;
}


// ---------------------------------------------------------------------------
// Notebook multipoles: copy the inputs into Armadillo, run the twin
// physics_multipoles_cpp_3pcf, and copy its cube back into a NumPy
// array. Arguments match multipoles_physics.
// ---------------------------------------------------------------------------
static physics_array multipoles_notebook_physics(
  const physics_owner_3pcf& owner, // owner of the immutable physical model
  const physics_notebook_array& ell, // angular-multipole nodes
  const physics_notebook_int& bins,  // ordered source-bin labels for the requested correlation
  const py::dict& parameters, // intrinsic-alignment and feedback parameters
  const int lmax, // largest retained Legendre degree L
  const int nmu, // angular quadrature nodes per Legendre integral
  const int component // 0=total, 1=NLA baseline, 2=residual IA
)
{
  if (component < 0 || component > 2) {
    throw py::value_error("Multipole component must be 0, 1 or 2.");
  }
  const arma::Col<double> multipole = copy_column_physics(ell);
  const arma::Col<int> bin = copy_column_physics(bins);
  const physics_ia_3pcf ia = parameters_physics(parameters);

  arma::Cube<double> result = physics_multipoles_cpp_3pcf(owner,
    multipole, bin, ia, lmax, nmu, component);

  physics_array output(
      carma::cube_to_arr(std::move(result)));
  finite_physics(output);

  return output;
}


// ---------------------------------------------------------------------------
// Full third-order aperture statistic by the direct (ell, phi)
// quadrature of physics_aperture_full_3pcf; physics_3pcf.h gives the
// compensated-Gaussian filter U. One value comes back per
// filter-radius triple.
//
// Parameters:
//   ell, dell  - Fourier quadrature nodes and weights
//   phi, dphi  - angular quadrature nodes and weights, radians
//   filters    - [nfilter,3] aperture radii in radians, one per
//                ordered leg
//   bins       - [3] ordered source bins
//   parameters - IA parameter dictionary
//
// Returns:
//   NumPy array [nfilter], checked finite
// ---------------------------------------------------------------------------
static physics_array aperture_full_physics(
  const physics_owner_3pcf& owner, // owner of the immutable physical model
  const physics_array& ell, // angular-multipole nodes
  const physics_array& dell, // weights for integration over ell
  const physics_array& phi, // triangle opening-angle nodes, in radians
  const physics_array& dphi, // opening-angle integration weights, in radians
  const physics_array& filters, // aperture radii [filter,3], in radians
  const physics_int_array& bins,  // ordered source-bin labels for the requested correlation
  const py::dict& parameters // intrinsic-alignment and feedback parameters
)
{
  shape_physics(ell, 1);
  shape_physics(dell, 1);
  shape_physics(phi, 1);
  shape_physics(dphi, 1);
  shape_physics(filters, 2);
  shape_physics(bins, 1);

  finite_physics(ell);
  finite_physics(dell);
  finite_physics(phi);
  finite_physics(dphi);
  finite_physics(filters);
  aligned_physics(bins, alignof(int));

  // One chained check: each weight array matches its node array; each
  // filter row holds three radii; exactly three source bins arrive.
  if (!(ell.size() == dell.size()
        && phi.size() == dphi.size() && 3 == filters.shape(1)
        && 3 == bins.size())) {
    spdlog::critical("3pcf physics interface: full-aperture input shapes "
      "disagree");
    std::exit(1);
  }

  const physics_ia_3pcf ia = parameters_physics(parameters);
  physics_array output(filters.shape(0));
  const int* bin_values = bins.data();
  const int ell_count = static_cast<int>(ell.size());
  const double* ell_values = ell.data();
  const double* dell_values = dell.data();
  const int phi_count = static_cast<int>(phi.size());
  const double* phi_values = phi.data();
  const double* dphi_values = dphi.data();
  const int filter_count = static_cast<int>(filters.shape(0));
  const double* filter_values = filters.data();
  double* output_values = output.mutable_data();
  {
    physics_aperture_full_3pcf(owner.get(), &ia, bin_values,
      ell_count, ell_values, dell_values, phi_count, phi_values, dphi_values,
      filter_count, filter_values, output_values);
  }

  finite_physics(output);

  return output;
}


// ---------------------------------------------------------------------------
// Notebook aperture statistic: copy the inputs into Armadillo, run the
// twin physics_aperture_full_cpp_3pcf, and copy the result vector into
// a NumPy array. Arguments match aperture_full_physics.
// ---------------------------------------------------------------------------
static physics_array aperture_full_notebook_physics(
  const physics_owner_3pcf& owner, // owner of the immutable physical model
  const physics_notebook_array& ell, // angular-multipole nodes
  const physics_notebook_array& dell, // weights for integration over ell
  const physics_notebook_array& phi, // triangle opening-angle nodes, in radians
  const physics_notebook_array& dphi,  // opening-angle integration weights, in radians
  const physics_notebook_array& filters,  // aperture radii [filter,3], in radians
  const physics_notebook_int& bins,  // ordered source-bin labels for the requested correlation
  const py::dict& parameters // intrinsic-alignment and feedback parameters
)
{
  const arma::Col<double> multipole = copy_column_physics(ell);
  const arma::Col<double> multipole_weights = copy_column_physics(dell);
  const arma::Col<double> angles = copy_column_physics(phi);
  const arma::Col<double> angle_weights = copy_column_physics(dphi);
  const arma::Mat<double> radii = copy_matrix_physics(filters);
  const arma::Col<int> source_bins = copy_column_physics(bins);
  const physics_ia_3pcf ia = parameters_physics(parameters);

  arma::Col<double> result = physics_aperture_full_cpp_3pcf(owner,
    multipole, multipole_weights, angles, angle_weights, radii,
    source_bins, ia);

  physics_array output(
      carma::col_to_arr(std::move(result)));
  output = output.reshape({output.size()});
  finite_physics(output);

  return output;
}


// ---------------------------------------------------------------------------
// Aperture statistic from a prepared projection-grid table: the same
// (ell, phi) quadrature as aperture_full_physics, reading interpolated
// values instead of line-of-sight projections. The table already fixed
// the source bins and IA parameters at its construction.
//
// Parameters:
//   ell, dell - Fourier quadrature nodes and weights
//   phi, dphi - angular quadrature nodes and weights, radians
//   filters   - [nfilter,3] aperture radii in radians
//
// Returns:
//   NumPy array [nfilter], checked finite
// ---------------------------------------------------------------------------
static physics_array aperture_grid_physics(
  const physics_grid_owner_3pcf& owner,  // owner of the immutable projected-bispectrum grid
  const py::object& raw_ell, // angular-multipole nodes
  const py::object& raw_dell, // weights for integration over ell
  const py::object& raw_phi, // triangle opening-angle nodes, in radians
  const py::object& raw_dphi, // opening-angle integration weights, in radians
  const py::object& raw_filters // aperture radii [filter,3], in radians
)
{
  const physics_array ell = original_physics_array(raw_ell);
  const physics_array dell = original_physics_array(raw_dell);
  const physics_array phi = original_physics_array(raw_phi);
  const physics_array dphi = original_physics_array(raw_dphi);
  const physics_array filters = original_physics_array(raw_filters);
  shape_physics(ell, 1);
  shape_physics(dell, 1);
  shape_physics(phi, 1);
  shape_physics(dphi, 1);
  shape_physics(filters, 2);

  finite_physics(ell);
  finite_physics(dell);
  finite_physics(phi);
  finite_physics(dphi);
  finite_physics(filters);

  // One chained check: each weight array matches its node array and
  // each filter row holds three radii.
  if (!(ell.size() == dell.size()
        && phi.size() == dphi.size() && 3 == filters.shape(1))) {
    spdlog::critical("3pcf physics interface: grid aperture input shapes "
      "disagree");
    std::exit(1);
  }

  physics_array output(filters.shape(0));
  const int ell_count = static_cast<int>(ell.size());
  const double* ell_values = ell.data();
  const double* dell_values = dell.data();
  const int phi_count = static_cast<int>(phi.size());
  const double* phi_values = phi.data();
  const double* dphi_values = dphi.data();
  const int filter_count = static_cast<int>(filters.shape(0));
  const double* filter_values = filters.data();
  double* output_values = output.mutable_data();
  {
    physics_grid_aperture_full_3pcf(owner.get(), ell_count, ell_values,
      dell_values, phi_count, phi_values, dphi_values, filter_count,
      filter_values, output_values);
  }

  finite_physics(output);

  return output;
}


// ---------------------------------------------------------------------------
// Interpolated projected bispectrum: one read of the prepared grid
// table (physics_grid_3pcf.h) per row of multipole triangles.
//
// Parameters:
//   sides     - [point,3] angular Fourier triangles
//   component - total=0, NLA baseline=1, residual IA=2
//
// Returns:
//   NumPy array [point], checked finite
// ---------------------------------------------------------------------------
static physics_array projected_grid_physics(
  const physics_grid_owner_3pcf& owner,  // owner of the immutable projected-bispectrum grid
  const py::object& raw_sides, // multipole triangles [point,3]
  const int component // 0=total, 1=NLA baseline, 2=residual IA
)
{
  const physics_array sides = original_physics_array(raw_sides);
  shape_physics(sides, 2);
  finite_physics(sides);
  if (!(3 == sides.shape(1))) {
    spdlog::critical("3pcf physics interface: projected grid sides must "
      "have shape [point,3]");
    std::exit(1);
  }

  // Same component range and triangle rule as points_physics.
  if (!(component >= 0 && component <= 2)) {
    throw py::value_error("Projected-grid component must be 0, 1 or 2.");
  }
  for (py::ssize_t row=0; row<sides.shape(0); row++) {
    const double first = *sides.data(row, 0);
    const double second = *sides.data(row, 1);
    const double third = *sides.data(row, 2);
    const double perimeter = first + second + third;
    const double largest = std::max(first, std::max(second, third));
    if (!(first > 0.0 && second > 0.0 && third > 0.0
          && std::isfinite(perimeter)
          && largest <= 0.5*perimeter*(1.0 + 32.0*DBL_EPSILON))) {
      throw py::value_error("Projected-grid sides must form a triangle.");
    }
  }
  const int count = static_cast<int>(sides.shape(0));
  physics_array output(count);
  const double* triangles = sides.data();
  double* values = output.mutable_data();
  values[0] = physics_grid_projected_3pcf(owner.get(), triangles[0],
    triangles[1], triangles[2], component);

  {
    // Keep the GIL while C reads borrowed arrays; workers use raw C pointers.

    // Each later iteration interpolates the prepared table at one triangle
    // of Fourier sides. The reads are independent because the table is
    // immutable, so the loop parallelizes over rows, and
    // if(!omp_in_parallel()) keeps it serial inside an enclosing
    // OpenMP region.
    #pragma omp parallel for if(!omp_in_parallel()) schedule(static)
    for (int row=1; row<count; row++) {
      const double* triangle = triangles + static_cast<size_t>(row)*3;
      values[row] = physics_grid_projected_3pcf(owner.get(), triangle[0],
        triangle[1], triangle[2], component);
    }
  }

  finite_physics(output);

  return output;
}


// ---------------------------------------------------------------------------
// Interpolated Legendre multipoles b_L from a prepared grid table; the
// owner carries the Legendre cutoff the table was built with.
//
// Parameters:
//   ell       - Fourier sides of the b_L output grid
//   component - total=0, NLA baseline=1, residual IA=2
//
// Returns:
//   NumPy array [lmax+1,nell,nell], checked finite
// ---------------------------------------------------------------------------
static physics_array multipoles_grid_physics(
  const physics_grid_owner_3pcf& owner,  // owner of the immutable projected-bispectrum grid
  const py::object& raw_ell, // angular-multipole nodes
  const int component // 0=total, 1=NLA baseline, 2=residual IA
)
{
  const physics_array ell = original_physics_array(raw_ell);
  shape_physics(ell, 1);
  finite_physics(ell);
  if (component < 0 || component > 2) {
    throw py::value_error("Multipole component must be 0, 1 or 2.");
  }
  const size_t nell = static_cast<size_t>(ell.size());
  const size_t norder = static_cast<size_t>(owner.lmax() + 1);

  // Overflow guards as in multipoles_physics; bytes fit NumPy's ssize_t.
  if (!(nell <= SIZE_MAX/nell
        && norder <= SIZE_MAX/(nell*nell)
        && norder*nell*nell
        <= static_cast<size_t>(PY_SSIZE_T_MAX)/sizeof(double))) {
    spdlog::critical("3pcf physics interface: interpolated-multipole output "
      "size overflows");
    std::exit(1);
  }

  physics_array output({static_cast<py::ssize_t>(norder),
    ell.size(), ell.size()});
  const double* ell_values = ell.data();
  double* output_values = output.mutable_data();
  {
    physics_grid_multipoles_3pcf(owner.get(), static_cast<int>(nell),
      ell_values, component, output_values);
  }

  finite_physics(output);

  return output;
}


// ---------------------------------------------------------------------------
// Borrow readers for the covariance and transform interfaces: they
// reach the C pointers that the Python-side owners hold. The Python
// owner must stay alive until the consumer finishes, because the
// pointer borrows tables the owner will release. py::cast throws when
// the Python object has the wrong type; reading the pointer changes no
// state and builds no second model.
// ---------------------------------------------------------------------------
const physics_model_3pcf* borrow_physics_model_3pcf(
  py::handle owner // Python owner of the immutable physical model
)
{
  return py::cast<const physics_owner_3pcf&>(owner).get();
}


// Same contract for a prepared projection-grid table.
const physics_grid_3pcf* borrow_physics_grid_3pcf(
  py::handle owner // Python owner of the immutable projected grid
)
{
  return py::cast<const physics_grid_owner_3pcf&>(owner).get();
}


// ---------------------------------------------------------------------------
// Register the 3PCF physics classes on the Python module. pybind11
// builds the Python classes from the functions above and the lambdas
// below; each def(...) call attaches one method together with its
// argument names, defaults and docstring.
//
// The function proceeds in bannered stages: projection-grid table
// bindings, model construction, point and angular queries,
// projection-grid factories, notebook point queries, power
// diagnostics, and the submodule aliases.
//
// Parameters:
//   module - the extension module under construction
// ---------------------------------------------------------------------------
static void bind_threepcf_physics_impl(py::module_& module, const bool include_production)
{
  // --- 1. PROJECTION-GRID TABLE BINDINGS ---------------------------------
  // ProjectionGrid wraps one prepared interpolation table: the stored
  // projected bispectrum and its Legendre multipoles for one ordered
  // source-bin triplet and one IA parameter choice, fixed at
  // construction. Python queries the table through a borrowing
  // production method or its copying notebook twin; the physics lives
  // in physics_grid_3pcf.h.
  //
  // The second template argument makes std::shared_ptr the holder: Python
  // and C++ code can share one owner, which dies with its last reference.
  py::class_<physics_grid_owner_3pcf,
    std::shared_ptr<physics_grid_owner_3pcf>> grid(module, "ProjectionGrid",
    py::module_local(!include_production),
    "Immutable projected-bispectrum tables for one ordered source-bin "
    "triplet. The NLA baseline lives on the sorted (r,u,v) triangle "
    "chart: r = middle side, u = smallest/middle, "
    "v = (largest-middle)/smallest. The TATT residual lives on the "
    "unsorted (p,u,v) chart: p = side sum, u = ell1/p, v = ell2/p. "
    "The Legendre multipoles b_L of the projected bispectrum come in "
    "two angular charts, one per ordering of the two free sides, so "
    "unequal source bins keep their ordered legs.");

  if (include_production) {
    grid.def("projected", &projected_grid_physics,
      py::arg("sides").noconvert(), py::arg("component") = 0,
      "Interpolated projected bispectrum B[point] without pixel "
      "smoothing; the model's pixel window enters the angular "
      "observables only.");

    grid.def("multipoles", &multipoles_grid_physics,
      py::arg("ell").noconvert(), py::arg("component") = 0,
      "Legendre multipoles b_L[L,ell1,ell2]; the model's pixel window "
      "multiplies all three legs.");
  }

  // The [](...) {...} argument is a lambda, an unnamed function; def makes
  // it a method, and its first parameter receives the Python object.
  grid.def("projected_notebook", [](
    const physics_grid_owner_3pcf& owner,  // owner of the immutable projected-bispectrum grid
    const physics_notebook_array& sides, // multipole triangles [point,3]
    int component // 0=total, 1=NLA baseline, 2=residual IA
  ) {
    const arma::Mat<double> triangles = copy_matrix_physics(sides);
    arma::Col<double> values = physics_grid_projected_cpp_3pcf(owner,
      triangles, component);
    physics_array output(
        carma::col_to_arr(std::move(values)));
    output = output.reshape({output.size()});
    finite_physics(output);
    return output;
  }, py::arg("sides"), py::arg("component") = 0,
    "Interpolated projected bispectrum B[point] without pixel "
    "smoothing, copied through the notebook adapter.");

  grid.def("multipoles_notebook", [](
    const physics_grid_owner_3pcf& owner,  // owner of the immutable projected-bispectrum grid
    const physics_notebook_array& ell, // angular-multipole nodes
    int component // 0=total, 1=NLA baseline, 2=residual IA
  ) {
    const arma::Col<double> nodes = copy_column_physics(ell);
    arma::Cube<double> values = physics_grid_multipoles_cpp_3pcf(owner,
      nodes, component);
    physics_array output(
        carma::cube_to_arr(std::move(values)));
    finite_physics(output);
    return output;
  }, py::arg("ell"), py::arg("component") = 0,
    "Legendre multipoles b_L[L,ell1,ell2] through the copying notebook "
    "adapter; the model's pixel window multiplies all three legs.");

  if (include_production) {
    grid.def("aperture_full", &aperture_grid_physics,
      py::arg("ell").noconvert(), py::arg("dell").noconvert(),
      py::arg("phi").noconvert(), py::arg("dphi").noconvert(),
      py::arg("filters").noconvert(),
      "Full-filter aperture mean from the prepared table: the complete "
      "aperture statistic at one center, not a finite side-angle-side "
      "triangle selection. The model's pixel window multiplies all "
      "three legs.");
  }

  grid.def("aperture_full_notebook", [](
    const physics_grid_owner_3pcf& owner,  // owner of the immutable projected-bispectrum grid
    const physics_notebook_array& ell, // angular-multipole nodes
    const physics_notebook_array& dell, // weights for integration over ell
    const physics_notebook_array& phi,  // triangle opening-angle nodes, in radians
    const physics_notebook_array& dphi,  // opening-angle integration weights, in radians
    const physics_notebook_array& filters  // aperture radii [filter,3], in radians
  ) {
    arma::Col<double> values = physics_grid_aperture_cpp_3pcf(owner,
      copy_column_physics(ell), copy_column_physics(dell),
      copy_column_physics(phi), copy_column_physics(dphi),
      copy_matrix_physics(filters));
    physics_array output(
        carma::col_to_arr(std::move(values)));
    output = output.reshape({output.size()});
    finite_physics(output);
    return output;
  }, py::arg("ell"), py::arg("dell"), py::arg("phi"), py::arg("dphi"),
    py::arg("filters"),
    "Full-filter aperture mean through the copying notebook adapter; "
    "the model's pixel window multiplies all three legs.");

  grid.def("axes", [](
    const physics_grid_owner_3pcf& owner  // owner of the immutable projected-bispectrum grid
  ) {
    py::dict result;
    // The eight axis codes follow physics_grid_axis_3pcf in
    // physics_grid_3pcf.h; the dictionary keys are the lowercase names
    // below (the header spells axes 5 and 6 log_ELL and log_small_PSI).
    const char* names[8] = {"log_r", "log_u", "v", "log_p", "pu",
      "log_ell", "log_psi", "mu"};
    for (int axis=0; 8 > axis; axis++) {
      int count;
      const double* values;
      physics_grid_axis_3pcf(owner.get(), axis, &count, &values);
      physics_array output(count);
      // each axis is one contiguous vector, so one memcpy copies it;
      // Python owns the copy and cannot dangle into the grid
      std::memcpy(output.mutable_data(), values,
        static_cast<size_t>(count)*sizeof(double));
      result[names[axis]] = output;
    }
    return result;
  }, "Owned copies of the actual interpolation coordinates, keyed by "
    "the lowercase axis names above, in the axis order of "
    "physics_grid_3pcf.h; the mu axis includes its endpoint nodes.");

  // --- 2. MODEL CONSTRUCTION ---------------------------------------------
  // PhysicsModel owns one immutable C model: the supplied matter
  // bispectrum, the TATT intrinsic-alignment vertices, radial kernels
  // and power tables that every later query reads. The production
  // constructor borrows NumPy arrays and the notebook factory copies
  // them; both end in physics_create_3pcf, which owns its data, so
  // Python may discard the inputs afterwards.
  py::class_<physics_owner_3pcf, std::shared_ptr<physics_owner_3pcf>> model(
    module, "PhysicsModel", py::module_local(!include_production),
    "One immutable matter and TATT intrinsic-alignment model, built "
    "from k in h/Mpc, P in (Mpc/h)^3 and chi in Mpc/h. Construction "
    "copies every physical array, so later changes to the inputs "
    "never reach the model: rebuild it instead.");

  // The production constructor. Its keywords come in three groups:
  // required tables, scalars, then preparation controls and optional
  // inputs (model_physics_common documents each argument).
  if (include_production) {
    model.def(py::init(&model_physics),
      // Required tables; .noconvert() refuses any array that is not
      // already contiguous float64, so the borrow never hides a copy.
      py::arg("k").noconvert(),
      py::arg("p_linear0").noconvert(),
      py::arg("z").noconvert(),
      py::arg("p_nonlinear").noconvert(),
      py::arg("chi").noconvert(),
      py::arg("dz_dchi").noconvert(),
      py::arg("growth").noconvert(),
      py::arg("sources").noconvert(),

      // omega_m, the five compatibility scalars, and the line of sight
      py::arg("omega_m"),
      py::arg("omega_de"),
      py::arg("w0"),
      py::arg("wa"),
      py::arg("ns"),
      py::arg("sigma8"),
      py::arg("los_zmin"),
      py::arg("nlos"),

      // Preparation controls and optional inputs. The empty baseline
      // default is refused at construction: the supplied bispectrum and
      // omega_m_z are required in practice.
      py::arg("kernel_nz") = 101,
      py::arg("source_readers") = false,
      py::arg("table_boost") = 8,
      py::arg("source_z") = py::none(), py::arg("feedback") = py::dict(),
      py::arg("pixel_window") = py::none(),
      py::arg("variance") = py::dict(),
      py::arg("omega_m_z") = py::none(),
      py::arg("omega_m_redshift") = py::none(),
      py::arg("baseline") = py::dict(),
      "Build an immutable physics model from contiguous physical tables.");
  }

  // The copying notebook factory: the same keywords and defaults,
  // without .noconvert(), because this route copies every input.
  module.def("physics_model_notebook", &model_notebook_physics,
    // required tables
    py::arg("k"),
    py::arg("p_linear0"),
    py::arg("z"),
    py::arg("p_nonlinear"),
    py::arg("chi"),
    py::arg("dz_dchi"),
    py::arg("growth"),
    py::arg("sources"),

    // omega_m, the five compatibility scalars, and the line of sight
    py::arg("omega_m"),
    py::arg("omega_de"),
    py::arg("w0"),
    py::arg("wa"),
    py::arg("ns"),
    py::arg("sigma8"),
    py::arg("los_zmin"),
    py::arg("nlos"),

    // preparation controls and optional inputs
    py::arg("kernel_nz") = 101,
    py::arg("source_readers") = false,
    py::arg("table_boost") = 8,
    py::arg("source_z") = py::none(), py::arg("feedback") = py::dict(),
    py::arg("pixel_window") = py::none(),
    py::arg("variance") = py::dict(),
    py::arg("omega_m_z") = py::none(),
    py::arg("omega_m_redshift") = py::none(),
    py::arg("baseline") = py::dict(),
    "Build the same model through the copying notebook adapter, "
    "which accepts sliced or Fortran-order arrays.");

  // The explicit supplied-bispectrum factories, production then
  // notebook. Their keyword order puts the required baseline and
  // omega_m_z right after the scalars and drops the dark-energy and
  // tilt scalars (model_physics_with_bispectrum).
  if (include_production) {
    module.def("physics_model_production_with_bispectrum",
      &model_physics_with_bispectrum,
      // required tables, borrowed without conversion
      py::arg("k").noconvert(),
      py::arg("p_linear0").noconvert(),
      py::arg("z").noconvert(),
      py::arg("p_nonlinear").noconvert(),
      py::arg("chi").noconvert(),
      py::arg("dz_dchi").noconvert(),
      py::arg("growth").noconvert(),
      py::arg("sources").noconvert(),

      // scalars, the supplied bispectrum, its matter fraction, the line of sight
      py::arg("omega_m"),
      py::arg("sigma8"),
      py::arg("baseline"),
      py::arg("omega_m_z"),
      py::arg("los_zmin"),
      py::arg("nlos"),

      // preparation controls and optional inputs
      py::arg("kernel_nz") = 101,
      py::arg("source_readers") = false,
      py::arg("table_boost") = 8,
      py::arg("source_z") = py::none(),
      py::arg("feedback") = py::dict(),
      py::arg("pixel_window") = py::none(),
      py::arg("variance") = py::dict(),
      py::arg("omega_m_redshift") = py::none(),
      "Build the model from a theory-supplied absolute matter "
      "bispectrum B and the exact matter fraction Omega_m(z); the "
      "adapter fits no bispectrum of its own. The caller supplies a "
      "flat background consistent with the power and bispectrum "
      "tables.");
  }

  module.def("physics_model_notebook_with_bispectrum",
    &model_notebook_physics_with_bispectrum,
    // required tables, copied
    py::arg("k"),
    py::arg("p_linear0"),
    py::arg("z"),
    py::arg("p_nonlinear"),
    py::arg("chi"),
    py::arg("dz_dchi"),
    py::arg("growth"),
    py::arg("sources"),

    // scalars, the supplied bispectrum, its matter fraction, the line of sight
    py::arg("omega_m"),
    py::arg("sigma8"),
    py::arg("baseline"),
    py::arg("omega_m_z"),
    py::arg("los_zmin"),
    py::arg("nlos"),

    // preparation controls and optional inputs
    py::arg("kernel_nz") = 101,
    py::arg("source_readers") = false,
    py::arg("table_boost") = 8,
    py::arg("source_z") = py::none(),
    py::arg("feedback") = py::dict(),
    py::arg("pixel_window") = py::none(),
    py::arg("variance") = py::dict(),
    py::arg("omega_m_redshift") = py::none(),
    "Build the same supplied-bispectrum model through the copying "
    "notebook adapter; physics_model_production_with_bispectrum "
    "documents the contract.");

  // Compare against the model's independent copy in C. A true result
  // proves byte identity for the flat ln B table at boost = 1; a boosted
  // dense table or any changed value returns false. Keep the GIL while
  // C reads the borrowed NumPy buffer.
  if (include_production) {
    model.def("matches_bispectrum", [](
        const physics_owner_3pcf& owner, // prepared model owning dense ln B
        const physics_array& values) {  // borrowed flat ln B double array
      if (1 != values.ndim() || values.size() > INT_MAX) {
        return false;
      }
      return 0 != physics_matches_logb_3pcf(
          owner.get(), values.data(), static_cast<int>(values.size()));
    }, py::arg("log_bispectrum").noconvert(),
       "Check the flat ln B values against the owned table before reuse.");
  }

  // --- 3. POINT AND ANGULAR QUERIES --------------------------------------
  // Direct evaluations of the model: bispectra at physical or angular
  // triangles, Legendre multipoles and full aperture means. The
  // production methods funnel into points_physics or the dedicated
  // evaluators above; physics_3pcf.h holds every integrand.
  if (include_production) {
    model.def("matter", [](
      const physics_owner_3pcf& owner, // owner of the immutable physical model
      const py::object& raw_sides, // Fourier triangles [point,3], in h/Mpc
      const py::object& raw_redshifts,  // redshift at which each physical query is evaluated
      int component, // 0 = supplied full B, 1 = tree level; 2, 3 abort
      double fb // bispectrum-only feedback amplitude
    ) {
      const physics_array sides = original_physics_array(raw_sides);
      const physics_array redshifts = original_physics_array(raw_redshifts);
      physics_ia_3pcf parameters;
      physics_default_ia_3pcf(&parameters);
      parameters.fb = fb;
      return points_physics(owner, sides, redshifts, physics_int_array(),
        parameters, 0, component, false);
    }, py::arg("sides").noconvert(), py::arg("redshifts").noconvert(),
      py::arg("component") = 0, py::arg("fb") = 0.0,
      "B_matter[point]: component 0 = the supplied full B, 1 = tree level. "
      "The model carries no internal one- or three-halo fits: components 2 "
      "and 3 abort. These are matter terms, not the "
      "halo integrals of the covariance module.");

    model.def("ia", [](
      const physics_owner_3pcf& owner, // owner of the immutable physical model
      const py::object& raw_sides, // Fourier triangles [point,3], in h/Mpc
      const py::object& raw_redshifts,  // redshift at which each physical query is evaluated
      const py::dict& parameters, // intrinsic-alignment and feedback parameters
      bool remove_alignment // omit the linear-alignment baseline from IA outputs
    ) {
      const physics_array sides = original_physics_array(raw_sides);
      const physics_array redshifts = original_physics_array(raw_redshifts);
      return points_physics(owner, sides, redshifts, physics_int_array(),
        parameters_physics(parameters), 1, 0, remove_alignment);
    }, py::arg("sides").noconvert(), py::arg("redshifts").noconvert(),
      py::arg("parameters") = py::dict(), py::arg("remove_alignment") = false,
      "[point,19] IA bispectra in the nineteen-entry leg order that "
      "physics_3pcf.h defines.");

    model.def("ia_same_shape", [](
      const physics_owner_3pcf& owner, // owner of the immutable physical model
      const py::object& raw_sides, // Fourier triangles [point,3], in h/Mpc
      const py::object& raw_redshifts,  // redshift at which each physical query is evaluated
      const py::dict& parameters, // intrinsic-alignment and feedback parameters
      bool remove_alignment // omit the linear-alignment baseline from IA outputs
    ) {
      const physics_array sides = original_physics_array(raw_sides);
      const physics_array redshifts = original_physics_array(raw_redshifts);
      return points_physics(owner, sides, redshifts, physics_int_array(),
        parameters_physics(parameters), 3, 0, remove_alignment);
    }, py::arg("sides").noconvert(), py::arg("redshifts").noconvert(),
      py::arg("parameters") = py::dict(), py::arg("remove_alignment") = false,
      "All nineteen IA terms sharing one geometry preparation: the "
      "triangles may differ only by a positive common scaling of all "
      "three sides.");
  }

  model.def("ia_same_shape_notebook", [](
    const physics_owner_3pcf& owner, // owner of the immutable physical model
    const py::object& raw_sides,  // Fourier triangles [point,3], in h/Mpc
    const py::object& raw_redshifts,  // redshift at which each physical query is evaluated
    const py::dict& parameters, // intrinsic-alignment and feedback parameters
    bool remove_alignment // omit the linear-alignment baseline from IA outputs
  ) {
    const physics_notebook_array sides = notebook_physics_array(raw_sides);
    const physics_notebook_array redshifts =
      notebook_physics_array(raw_redshifts);
    return points_notebook_physics(owner, sides, redshifts,
      physics_notebook_int(), parameters_physics(parameters), 3, 0,
      remove_alignment);
  }, py::arg("sides"), py::arg("redshifts"),
    py::arg("parameters") = py::dict(), py::arg("remove_alignment") = false,
    "Return nineteen IA terms for same-shape triangles copied from notebook "
    "arrays.");

  if (include_production) {
    model.def("projected", [](
      const physics_owner_3pcf& owner, // owner of the immutable physical model
      const py::object& raw_sides, // multipole triangles [point,3]
      const py::object& raw_bins,  // ordered source-bin labels for the requested correlation
      const py::dict& parameters, // intrinsic-alignment and feedback parameters
      int component // 0=total, 1=NLA baseline, 2=residual IA
    ) {
      const physics_array sides = original_physics_array(raw_sides);
      const physics_int_array bins = original_physics_int_array(raw_bins);
      return points_physics(owner, sides, physics_array(), bins,
        parameters_physics(parameters), 2, component, false);
    }, py::arg("sides").noconvert(), py::arg("bins").noconvert(),
      py::arg("parameters") = py::dict(), py::arg("component") = 0,
      "Projected E-mode bispectrum without pixel smoothing: 0=total, "
      "1=matter with NLA kernels, 2=TATT residual.");

    model.def("multipoles", &multipoles_physics,
      py::arg("ell").noconvert(), py::arg("bins").noconvert(),
      py::arg("parameters"), py::arg("lmax"), py::arg("nmu"),
      py::arg("component") = 0,
      "Direct b_L[L,ell1,ell2]; the model's pixel window multiplies all "
      "three legs. Convergence is the caller's duty: rerun with denser "
      "ell and mu nodes until the result stabilizes.");
  }

  model.def("multipoles_notebook", &multipoles_notebook_physics,
    py::arg("ell"), py::arg("bins"), py::arg("parameters"),
    py::arg("lmax"), py::arg("nmu"), py::arg("component") = 0,
    "Direct b_L through the copying notebook adapter; the model's "
    "pixel window multiplies all three legs.");

  if (include_production) {
    model.def("aperture_full", &aperture_full_physics,
      py::arg("ell").noconvert(), py::arg("dell").noconvert(),
      py::arg("phi").noconvert(), py::arg("dphi").noconvert(),
      py::arg("filters").noconvert(), py::arg("bins").noconvert(),
      py::arg("parameters") = py::dict(),
      "Full-filter third-order aperture mean with pixel smoothing on all "
      "three legs; phi and the aperture radii are in radians.");
  }

  model.def("aperture_full_notebook", &aperture_full_notebook_physics,
    py::arg("ell"), py::arg("dell"), py::arg("phi"), py::arg("dphi"),
    py::arg("filters"), py::arg("bins"), py::arg("parameters") = py::dict(),
    "Full-filter third-order aperture mean through the copying "
    "notebook adapter; phi and the aperture radii are in radians.");

  // --- 4. PROJECTION-GRID FACTORIES --------------------------------------
  // These methods build ProjectionGrid tables from the model: one table
  // per ordered source triplet, with the IA parameters and resolution
  // settings fixed at construction. The batch factory shares the
  // triangle and redshift preparation across all triplets.
  if (include_production) {
    model.def("projection_grid", [](
        const std::shared_ptr<physics_owner_3pcf>& owner,  // owner of the immutable physical model
        const py::object& raw_bins,  // ordered source-bin labels for the requested correlation
        const py::dict& parameters, // intrinsic-alignment and feedback parameters
        const py::dict& settings  // physical-grid bounds, node counts and angular cutoffs
    ) {
      const physics_int_array bins = original_physics_int_array(raw_bins);
      shape_physics(bins, 1);
      aligned_physics(bins, alignof(int));
      if (!(3 == bins.size())) {
        spdlog::critical("3pcf physics interface: three source bins are "
          "required");
        std::exit(1);
      }
      const physics_ia_3pcf ia = parameters_physics(parameters);
      const physics_grid_settings_3pcf configuration
        = settings_physics_grid(settings);
      const int* bin_values = bins.data();
      return std::make_shared<physics_grid_owner_3pcf>(owner, ia, bin_values,
        configuration);
    }, py::arg("bins").noconvert(), py::arg("parameters") = py::dict(),
      py::arg("settings") = py::dict(),
      "Prepare projected-B and b_L tables with explicit resolution settings.");

    model.def("projection_grids", [](
      const physics_owner_3pcf& owner, // owner of the immutable physical model
      const py::object& raw_bins,  // ordered source-bin labels for the requested correlation
      const py::dict& parameters, // intrinsic-alignment and feedback parameters
      const py::dict& settings  // physical-grid bounds, node counts and angular cutoffs
    ) {
      const physics_int_array bins = original_physics_int_array(raw_bins);
      // Validate the [ntriplet,3] bins and read both dictionaries while
      // the GIL is held. Pass only native data to OpenMP workers.
      shape_physics(bins, 2);
      aligned_physics(bins, alignof(int));
      if (!(3 == bins.shape(1))) {
        spdlog::critical("3pcf physics interface: batch bins must have shape "
          "[ntriplet,3]");
        std::exit(1);
      }
      const physics_ia_3pcf ia = parameters_physics(parameters);
      const physics_grid_settings_3pcf configuration
        = settings_physics_grid(settings);

      // One empty handle per triplet. A std::unique_ptr with
      // physics_grid_destroy_3pcf as its deleter frees the table it owns
      // when it leaves scope, so an exception before the hand-off below
      // leaks no table of the batch.
      std::vector<physics_grid_3pcf*> prepared(bins.shape(0), nullptr);
      using grid_handle = std::unique_ptr<physics_grid_3pcf,
        decltype(&physics_grid_destroy_3pcf)>;
      std::vector<grid_handle> owned;
      owned.reserve(prepared.size());
      for (size_t index=0; index<prepared.size(); index++) {
        // Reserve owners first: later reset cannot allocate or leak.
        owned.emplace_back(nullptr, physics_grid_destroy_3pcf);
      }

      // The batch C call shares the triangle and redshift preparation
      // across all triplets. It reads bins through the raw pointer below,
      // with the GIL still held.
      const int batch_count = static_cast<int>(bins.shape(0));
      const int* bin_values = bins.data();
      physics_grid_3pcf** prepared_values = prepared.data();
      physics_grid_create_many_3pcf(owner.get(), &ia,
        batch_count, bin_values, &configuration, prepared_values);
      for (size_t index=0; index<prepared.size(); index++) {
        owned[index].reset(prepared[index]);
      }

      // Hand each table to a Python-visible owner: the owner adopts the
      // pointer first, then release() drops the handle's claim without
      // destroying the table.
      py::list result;
      for (auto& table : owned) {
        std::shared_ptr<physics_grid_owner_3pcf> table_owner =
            std::make_shared<physics_grid_owner_3pcf>(table.get(),
          configuration.lmax);
        table.release();
        result.append(table_owner);
      }
      return result;
    }, py::arg("bins").noconvert(), py::arg("parameters") = py::dict(),
      py::arg("settings") = py::dict(),
      "Prepare ordered triplets while sharing all triangle/redshift physics.");
  }

  model.def("projection_grids_notebook", [](
    const physics_owner_3pcf& owner, // owner of the immutable physical model
    const py::object& raw_bins,  // ordered source-bin labels for the requested correlation
    const py::dict& parameters, // intrinsic-alignment and feedback parameters
    const py::dict& settings  // physical-grid bounds, node counts and angular cutoffs
  ) {
    const physics_notebook_int bins = notebook_physics_int(raw_bins);
    const arma::Mat<int> sources = copy_matrix_physics(bins);
    const std::vector<std::shared_ptr<physics_grid_owner_3pcf>> prepared =
        physics_grids_cpp_3pcf(owner, sources,
      parameters_physics(parameters), settings_physics_grid(settings));
    py::list result;
    for (const auto& table : prepared) {
      result.append(table);
    }
    return result;
  }, py::arg("bins"), py::arg("parameters") = py::dict(),
    py::arg("settings") = py::dict(),
    "Build ordered-triplet projection grids from copied notebook arrays.");

  model.def("projection_grid_notebook", [](
      const std::shared_ptr<physics_owner_3pcf>& owner,  // owner of the immutable physical model
      const py::object& raw_bins,  // ordered source-bin labels for the requested correlation
      const py::dict& parameters, // intrinsic-alignment and feedback parameters
      const py::dict& settings  // physical-grid bounds, node counts and angular cutoffs
  ) {
    const physics_notebook_int bins = notebook_physics_int(raw_bins);
    const arma::Col<int> source = copy_column_physics(bins);
    if (!(3 == source.n_elem)) {
      spdlog::critical("3pcf physics interface: three bins are required");
      std::exit(1);
    }
    const physics_ia_3pcf ia = parameters_physics(parameters);
    const physics_grid_settings_3pcf configuration
      = settings_physics_grid(settings);
    return std::make_shared<physics_grid_owner_3pcf>(owner, ia, source.memptr(),
      configuration);
  }, py::arg("bins"), py::arg("parameters") = py::dict(),
    py::arg("settings") = py::dict(),
    "Build one projection grid from copied notebook inputs.");

  // --- 5. NOTEBOOK POINT QUERIES -----------------------------------------
  // The copying twins of the stage 3 point queries: same physics, same
  // dispatch, routed through points_notebook_physics so sliced and
  // Fortran-order inputs work.
  model.def("matter_notebook", [](
    const physics_owner_3pcf& owner, // owner of the immutable physical model
    const py::object& raw_sides,  // Fourier triangles [point,3], in h/Mpc
    const py::object& raw_redshifts,  // redshift at which each physical query is evaluated
    int component, // 0 = supplied full B, 1 = tree level; 2, 3 abort
    double fb // bispectrum-only feedback amplitude
  ) {
    const physics_notebook_array sides = notebook_physics_array(raw_sides);
    const physics_notebook_array redshifts =
      notebook_physics_array(raw_redshifts);
    physics_ia_3pcf parameters;
    physics_default_ia_3pcf(&parameters);
    parameters.fb = fb;
    return points_notebook_physics(owner, sides, redshifts,
      physics_notebook_int(), parameters, 0, component, false);
  }, py::arg("sides"), py::arg("redshifts"), py::arg("component") = 0,
    py::arg("fb") = 0.0,
    "Return matter bispectra at copied triangle and redshift nodes.");

  model.def("ia_notebook", [](
    const physics_owner_3pcf& owner, // owner of the immutable physical model
    const py::object& raw_sides,  // Fourier triangles [point,3], in h/Mpc
    const py::object& raw_redshifts,  // redshift at which each physical query is evaluated
    const py::dict& parameters, // intrinsic-alignment and feedback parameters
    bool remove_alignment // omit the linear-alignment baseline from IA outputs
  ) {
    const physics_notebook_array sides = notebook_physics_array(raw_sides);
    const physics_notebook_array redshifts =
      notebook_physics_array(raw_redshifts);
    return points_notebook_physics(owner, sides, redshifts,
      physics_notebook_int(), parameters_physics(parameters), 1, 0,
      remove_alignment);
  }, py::arg("sides"), py::arg("redshifts"),
    py::arg("parameters") = py::dict(), py::arg("remove_alignment") = false,
    "Return nineteen IA bispectra for copied triangle and redshift nodes.");

  model.def("projected_notebook", [](
    const physics_owner_3pcf& owner, // owner of the immutable physical model
    const py::object& raw_sides, // multipole triangles [point,3]
    const py::object& raw_bins,  // ordered source-bin labels for the requested correlation
    const py::dict& parameters, // intrinsic-alignment and feedback parameters
    int component // 0=total, 1=NLA baseline, 2=residual IA
  ) {
    const physics_notebook_array sides = notebook_physics_array(raw_sides);
    const physics_notebook_int bins = notebook_physics_int(raw_bins);
    return points_notebook_physics(owner, sides, physics_notebook_array(),
      bins, parameters_physics(parameters), 2, component, false);
  }, py::arg("sides"), py::arg("bins"),
    py::arg("parameters") = py::dict(), py::arg("component") = 0,
    "Projected E-mode bispectrum without pixel smoothing, copied "
    "through the notebook adapter.");

  // --- 6. POWER DIAGNOSTICS ----------------------------------------------
  // Scalar power-spectrum readers and response diagnostics: cheap
  // cross-checks of the tables the model interpolates, plus the NLA
  // shear C_ell and the radial-kernel dump that the covariance route
  // reuses.
  if (include_production) {
    model.def("power", [](
      const physics_owner_3pcf& owner, // owner of the immutable physical model
      const py::object& raw_k, // wavenumbers in h/Mpc
      const py::object& raw_z, // evaluation redshift of each entry of k
      int mode // 0=linear(0)*D^2, 1=nonlinear(0)*D^2, 2=nonlinear(z)
    ) {
      const physics_array k = original_physics_array(raw_k);
      const physics_array z = original_physics_array(raw_z);
      shape_physics(k, 1);
      shape_physics(z, 1);
      finite_physics(k);
      finite_physics(z);
      if (!(k.size() == z.size())) {
        spdlog::critical("3pcf physics interface: power k and z arrays must "
          "have equal length");
        std::exit(1);
      }

      // One table read per (k,z) pair. These calls are cheap, so the
      // loop runs serially and keeps the GIL.
      physics_array result(k.size());
      for (py::ssize_t index=0; index<k.size(); index++) {
        result.mutable_data()[index] = physics_power_3pcf(owner.get(),
          k.data()[index], z.data()[index], mode);
      }
      finite_physics(result);
      return result;
    }, py::arg("k").noconvert(), py::arg("z").noconvert(),
      py::arg("mode") = 2,
      "P(k,z) modes: 0=linear times D^2, 1=nonlinear(z=0) times D^2, "
      "2=the tabulated nonlinear evolution. D is the linear growth "
      "factor, normalized to one today.");

    model.def("power_response", [](
      const physics_owner_3pcf& owner, // owner of the immutable physical model
      const py::object& raw_k, // wavenumbers in h/Mpc
      const py::object& raw_z, // evaluation redshift of each entry of k
      double amplitude // shared logarithmic feedback response; zero is DMO
    ) {
      const physics_array k = original_physics_array(raw_k);
      const physics_array z = original_physics_array(raw_z);
      shape_physics(k, 1);
      shape_physics(z, 1);
      finite_physics(k);
      finite_physics(z);
      if (!(k.size() == z.size())) {
        spdlog::critical("3pcf physics interface: power-response k and z "
          "arrays must have equal length");
        std::exit(1);
      }

      // One serial evaluation per (k,z) pair, as in power above.
      physics_array result(k.size());
      for (py::ssize_t index=0; index<k.size(); index++) {
        result.mutable_data()[index] = physics_feedback_power_3pcf(owner.get(),
          k.data()[index], z.data()[index], amplitude);
      }
      // A nonfinite response stops here, before the likelihood multiplies
      // the nonlinear power by it far from this call.
      finite_physics(result);
      return result;
    }, py::arg("k").noconvert(), py::arg("z").noconvert(),
      py::arg("amplitude"),
      "Return the multiplicative feedback response at paired k and z nodes.");
  }

  model.def("power_response_notebook", [](
    const physics_owner_3pcf& owner, // owner of the immutable physical model
    const py::object& raw_k, // wavenumbers in h/Mpc
    const py::object& raw_z,  // evaluation redshift of each entry of k
    double amplitude // shared logarithmic feedback response; zero is DMO
  ) {
    const physics_notebook_array k = notebook_physics_array(raw_k);
    const physics_notebook_array z = notebook_physics_array(raw_z);
    const arma::Col<double> values = physics_feedback_power_cpp_3pcf(owner,
      copy_column_physics(k), copy_column_physics(z), amplitude);
    physics_array result(values.n_elem);
    std::memcpy(result.mutable_data(), values.memptr(),
      static_cast<size_t>(values.n_elem)*sizeof(double));
    finite_physics(result);
    return result;
  }, py::arg("k"), py::arg("z"), py::arg("amplitude"),
    "Return the feedback power response for copied notebook inputs.");

  if (include_production) {
    model.def("bispectrum_response", [](
      const physics_owner_3pcf& owner, // owner of the immutable physical model
      const py::object& raw_sides, // Fourier triangles [point,3], in h/Mpc
      const py::object& raw_redshifts,  // redshift at which each physical query is evaluated
      double amplitude // shared logarithmic feedback response; zero is DMO
    ) {
      const physics_array sides = original_physics_array(raw_sides);
      const physics_array redshifts = original_physics_array(raw_redshifts);
      physics_ia_3pcf parameters;
      physics_default_ia_3pcf(&parameters);
      parameters.feedback_amplitude = amplitude;
      return points_physics(owner, sides, redshifts, physics_int_array(),
        parameters, 4, 0, false);
    }, py::arg("sides").noconvert(), py::arg("redshifts").noconvert(),
      py::arg("amplitude"),
      "Return the feedback bispectrum response for each triangle.");
  }

  model.def("bispectrum_response_notebook", [](
      const physics_owner_3pcf& owner, // owner of the immutable physical model
      const py::object& raw_sides,  // Fourier triangles [point,3], in h/Mpc
      const py::object& raw_redshifts,  // redshift at which each physical query is evaluated
      double amplitude // shared logarithmic feedback response; zero is DMO
  ) {
    const physics_notebook_array sides = notebook_physics_array(raw_sides);
    const physics_notebook_array redshifts =
      notebook_physics_array(raw_redshifts);
    physics_ia_3pcf parameters;
    physics_default_ia_3pcf(&parameters);
    parameters.feedback_amplitude = amplitude;
    return points_notebook_physics(owner, sides, redshifts,
      physics_notebook_int(), parameters, 4, 0, false);
  }, py::arg("sides"), py::arg("redshifts"), py::arg("amplitude"),
    "Return the feedback bispectrum response for copied triangles.");

  if (include_production) {
    model.def("nla_power", [](
      const physics_owner_3pcf& owner, // owner of the immutable physical model
      const py::object& raw_ell, // angular-multipole nodes
      const py::object& raw_bins,  // ordered source-bin labels for the requested correlation
      const py::dict& parameters // intrinsic-alignment and feedback parameters
    ) {
      const physics_array ell = original_physics_array(raw_ell);
      const physics_int_array bins = original_physics_int_array(raw_bins);
      shape_physics(ell, 1);
      shape_physics(bins, 1);
      finite_physics(ell);
      aligned_physics(bins, alignof(int));
      if (!(2 == bins.size())) {
        spdlog::critical("3pcf physics interface: two power bins are required");
        std::exit(1);
      }

      // Read the dictionary and every raw pointer before the C call; the
      // batch C call then fills result in place.
      const physics_ia_3pcf ia = parameters_physics(parameters);
      physics_array result(ell.size());
      const int* bin_values = bins.data();
      const double* ell_values = ell.data();
      double* result_values = result.mutable_data();
      const int nell = static_cast<int>(ell.size());
      {
        physics_nla_power_batch_3pcf(owner.get(), &ia, bin_values[0],
          bin_values[1], nell, ell_values, result_values);
      }
      finite_physics(result);
      return result;
    }, py::arg("ell").noconvert(), py::arg("bins").noconvert(),
      py::arg("parameters") = py::dict(),
      "Shear C_ell with NLA and optional paired feedback; no TATT loops.");
  }

  model.def("nla_power_notebook", [](
    const physics_owner_3pcf& owner, // owner of the immutable physical model
    const py::object& raw_ell, // angular-multipole nodes
    const py::object& raw_bins,  // ordered source-bin labels for the requested correlation
    const py::dict& parameters // intrinsic-alignment and feedback parameters
  ) {
    const physics_notebook_array ell = notebook_physics_array(raw_ell);
    const physics_notebook_int bins = notebook_physics_int(raw_bins);
    const arma::Col<double> values = physics_nla_power_cpp_3pcf(owner,
      copy_column_physics(ell), copy_column_physics(bins),
      parameters_physics(parameters));
    physics_array result(values.n_elem);
    std::memcpy(result.mutable_data(), values.memptr(),
      static_cast<size_t>(values.n_elem)*sizeof(double));
    finite_physics(result);
    return result;
  }, py::arg("ell"), py::arg("bins"), py::arg("parameters") = py::dict(),
    "Return the NLA shear angular power for copied notebook inputs.");

  if (include_production) {
    model.def("background_matter_fraction", [](
      const physics_owner_3pcf& owner, // owner of the immutable physical model
      const py::object& raw_redshifts  // redshift at which each physical query is evaluated
    ) {
      const physics_array redshifts = original_physics_array(raw_redshifts);
      shape_physics(redshifts, 1);
      finite_physics(redshifts);
      physics_array output(redshifts.size());
      for (py::ssize_t node=0; node<redshifts.size(); node++) {
        output.mutable_data()[node] = physics_omega_m_z_3pcf(owner.get(),
          redshifts.data()[node]);
      }
      return output;
    }, py::arg("redshifts").noconvert(),
      "Omega_m(z) used by halo covariance, read from the Omega_m(z) table "
      "the model constructor requires. Dimensionless.");
  }

  model.def("radial", [](
    const physics_owner_3pcf& owner // owner of the immutable physical model
  ) {
    int nbin;
    int nlos;
    const double* z;
    const double* chi;
    const double* dchi;
    const double* lens;
    const double* shape;
    physics_radial_3pcf(owner.get(), &nbin, &nlos, &z, &chi, &dchi,
      &lens, &shape);
    py::dict result;
    const char* names[5] = {"z", "chi", "dchi", "lens", "shape"};
    const double* arrays[5] = {z, chi, dchi, lens, shape};
    // The C side lends its row-major [nbin,nlos] kernel tables for the
    // model's lifetime; the loop copies each one into an owned NumPy
    // array of the same layout, so Python cannot dangle into the model.
    const py::ssize_t bin_count = static_cast<py::ssize_t>(nbin);
    const py::ssize_t los_count = static_cast<py::ssize_t>(nlos);
    for (int index=0; 5 > index; index++) {
      physics_array values = 3 > index
          ? physics_array(los_count)
          : physics_array({bin_count, los_count});
      std::memcpy(values.mutable_data(), arrays[index],
        static_cast<size_t>(values.size())*sizeof(double));
      finite_physics(values);
      result[names[index]] = values;
    }
    return result;
  }, "Owned copies of the radial tables, keyed z, chi, dchi, lens and "
    "shape: z and chi are the line-of-sight nodes, in increasing z, and "
    "their comoving distances, dchi the Gauss-Legendre weights of the "
    "distance integral, "
    "lens[nbin,nlos] the lensing efficiency kernel (fastnc's g), and "
    "shape[nbin,nlos] the radial weight of the intrinsic shapes "
    "(fastnc's W_g). Both kernels are stored divided by chi (1 + z), "
    "in (h/Mpc)^2; multiply by chi (1 + z) for the physical kernel.");

  // --- 7. SUBMODULE ALIASES ----------------------------------------------
  // threepcf_interface.cpp creates the production and notebook
  // submodules during its registration, which must run before this
  // function. The four lines below alias, onto those submodules, names
  // this function just defined on the module: production.PhysicsModel
  // is the same class as module.PhysicsModel, and notebook.PhysicsModel
  // is the copying factory physics_model_notebook.
  if (include_production) {
    module.attr("production").attr("PhysicsModelWithBispectrum")
      = module.attr("physics_model_production_with_bispectrum");
    module.attr("production").attr("PhysicsModel") = module.attr("PhysicsModel");
  }
  module.attr("notebook").attr("PhysicsModelWithBispectrum")
    = module.attr("physics_model_notebook_with_bispectrum");
  module.attr("notebook").attr("PhysicsModel")
    = module.attr("physics_model_notebook");
}

void bind_threepcf_physics(py::module_& module)
{
  bind_threepcf_physics_impl(module, true);
}

void bind_threepcf_physics_notebook(py::module_& module)
{
  bind_threepcf_physics_impl(module, false);
}

}
