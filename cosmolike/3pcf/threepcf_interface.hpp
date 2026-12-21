#ifndef COSMOLIKE_THREEPCF_INTERFACE_HPP
#define COSMOLIKE_THREEPCF_INTERFACE_HPP

#include <carma.h>
#include <armadillo>
#include <algorithm>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <initializer_list>
#include <type_traits>
#include <vector>
#include <spdlog/spdlog.h>

namespace py = pybind11;

namespace cosmolike_interface {

using array_3pcf = pybind11::array_t<double, pybind11::array::c_style>;
using int_array_3pcf = pybind11::array_t<int, pybind11::array::c_style>;

// ---------------------------------------------------------------------------
// Element count of an output buffer that C++ code sizes itself, such as
// an Armadillo column in a notebook wrapper.
//
// The product of the factors must fit size_t, and so must its byte
// count for double elements. A zero factor is allowed and gives an
// empty buffer. Unlike input_count_3pcf below, an overflow raises a
// Python ValueError instead of ending the process.
//
// Parameters:
//   factors - the dimensions, written as a brace list {a, b, c}
//
// Returns:
//   the product of the dimensions: the number of elements
// ---------------------------------------------------------------------------
inline size_t checked_product_3pcf(
  const std::initializer_list<size_t> factors
)
{
  size_t product = 1;
  for (const size_t factor : factors) {
    if (0 != factor && product > SIZE_MAX/factor) {
      throw pybind11::value_error("3pcf array element count overflows.");
    }
    product *= factor;
  }
  if (product > SIZE_MAX/sizeof(double)) {
    throw pybind11::value_error("3pcf array byte count overflows.");
  }
  return product;
}

// ---------------------------------------------------------------------------
// Element count of an input array shape, with overflow guards.
//
// Each dimension must be positive and fit an int, and the running
// product must fit size_t. The final bound divides PY_SSIZE_T_MAX by
// sizeof(double) because Python measures an array in bytes with the
// signed type ssize_t: an element count beyond that bound could never
// become a valid double array on the Python side, even when size_t
// itself could hold it.
//
// Parameters:
//   shape - the array dimensions, as NumPy reports them
//
// Returns:
//   the product of the dimensions: the number of array elements
// ---------------------------------------------------------------------------
inline size_t input_count_3pcf(
  // axis lengths of the requested C-order storage
  const std::vector<pybind11::ssize_t>& shape
)
{
  size_t product = 1;

  for (const auto length : shape) {
    if (!(0 < length && INT_MAX >= length)) {
      spdlog::critical("3pcf interface: invalid array dimension");
      std::exit(1);
    }
    if (!(static_cast<size_t>(length) <= SIZE_MAX/product)) {
      spdlog::critical("3pcf interface: array dimension product "
        "overflows");
      std::exit(1);
    }
    product *= static_cast<size_t>(length);
  }

  if (!(product <= static_cast<size_t>(PY_SSIZE_T_MAX)
        /sizeof(double))) {
    spdlog::critical("3pcf interface: array byte count overflows");
    std::exit(1);
  }

  return product;
}


// ---------------------------------------------------------------------------
// One validated input array, as a borrowed view or a private copy.
//
// The object must be a NumPy array of the dtype Number and the
// requested rank. In notebook mode an integer array of another width is
// range-checked and converted; production requires the exact dtype.
//
// - Production (notebook = false) returns a view, an array object that
//   shares the caller's memory. It checks that the buffer is contiguous
//   C order (row-major, the last index changing fastest) and aligned for
//   the element type. The returned object holds a Python reference that
//   keeps the caller's buffer alive while the adapter reads it.
// - Notebook mode returns a copy that owns its storage, so slices and
//   transposed views are welcome.
//
// The copy loop walks the flat output index and decodes it into one
// coordinate per axis, like reading a mixed-radix number: the remainder
// modulo the last dimension is the last coordinate, and the quotient
// continues with the next axis.
//
// Each coordinate then multiplies that axis's stride (NumPy strides
// count bytes, not elements) to find the source element wherever the
// view scattered it.
//
// Parameters:
//   object   - the Python object the dictionary supplied
//   rank     - the required number of dimensions
//   notebook - false borrows a contiguous buffer; true copies any view
//
// Returns:
//   a C-order array of the requested type: a view of the caller's
//   buffer in production, a private copy in notebook mode
// ---------------------------------------------------------------------------
// Check the original Python object before pybind11 can discard the
// MaskedArray subclass while casting to a typed NumPy array.
inline void reject_masked_3pcf(const pybind11::handle supplied)
{
  const pybind11::object masked =
      pybind11::module_::import("numpy.ma").attr("MaskedArray");
  if (pybind11::isinstance(supplied, masked)) {
    throw pybind11::value_error("3pcf inputs cannot be MaskedArray objects");
  }
}

// Keep the existing float caster for public mean helpers, but inspect
// the original object first so its mask cannot disappear in conversion.
inline array_3pcf checked_float_3pcf(const pybind11::object& supplied)
{
  reject_masked_3pcf(supplied);
  return pybind11::cast<array_3pcf>(supplied);
}

// Notebook real-valued inputs keep float and integer NumPy dtypes,
// including arrays made from lists, while refusing masks and non-real kinds.
inline pybind11::array real_notebook_array_3pcf(
    const pybind11::object& supplied)
{
  reject_masked_3pcf(supplied);
  const pybind11::array original = pybind11::array::ensure(supplied);
  if (!original) {
    throw pybind11::type_error("3pcf input must be a real numeric array");
  }
  const char kind = original.dtype().kind();
  if ('f' != kind && 'i' != kind && 'u' != kind) {
    throw pybind11::type_error("3pcf input must be a real numeric array");
  }
  return pybind11::array_t<double, pybind11::array::forcecast>::ensure(
      original);
}

template <typename Number>
pybind11::array_t<Number, pybind11::array::c_style> input_array_3pcf(
  const pybind11::handle object, // Python buffer to validate or copy
  const int rank, // required number of array axes
  // true copies notebook inputs; false borrows production arrays
  const bool notebook
)
{
  reject_masked_3pcf(object);
  pybind11::array input;
  if (notebook) {
    // Convert lists before copying, retaining the original dtype for
    // the range and type checks below.
    input = pybind11::array::ensure(object);
    if (!input) {
      throw pybind11::type_error("3pcf notebook input must be an array");
    }
  } else {
    if (!(pybind11::isinstance<pybind11::array>(object))) {
      spdlog::critical("3pcf interface: numerical inputs must be "
        "NumPy arrays");
      std::exit(1);
    }
    input = pybind11::reinterpret_borrow<pybind11::array>(object);
  }
  const pybind11::dtype expected = pybind11::dtype::of<Number>();
  if (!input.dtype().is(expected)) {
    // The notebook route copies its inputs anyway, so an integer array of
    // another width (NumPy's default int64, for example) is converted
    // after a range check, as the other notebook adapters do. Production
    // borrows the buffer and keeps requiring the exact dtype.
    //
    // if constexpr picks the branch at compile time: std::is_integral is
    // true only when Number is an integer type, so the double
    // instantiation of this template contains no conversion code at all.
    bool converted = false;
    if constexpr (std::is_integral<Number>::value) {
      const char kind = input.dtype().kind();
      if (notebook && ('i' == kind || 'u' == kind)) {
        // The range check guarantees that astype cannot wrap a value
        // when it narrows the array to the C integer type.
        if (input.size() > 0) {
          const double minimum = pybind11::cast<double>(input.attr("min")());
          const double maximum = pybind11::cast<double>(input.attr("max")());
          if (!(static_cast<double>(std::numeric_limits<Number>::min()) <=
                    minimum &&
                static_cast<double>(std::numeric_limits<Number>::max()) >=
                    maximum)) {
            spdlog::critical("3pcf interface: integer input exceeds the "
              "range of its C type");
            std::exit(1);
          }
        }
        input = pybind11::reinterpret_borrow<pybind11::array>(
          input.attr("astype")(pybind11::dtype::of<Number>()));
        converted = true;
      }
    }

    // Every other mismatch is fatal: a real array of another width, or
    // any dtype mismatch on the borrowing production route.
    if (!converted) {
      spdlog::critical("3pcf interface: array has the wrong dtype; "
        "require float64 or int32 as documented");
      std::exit(1);
    }
  }

  if (!(input.ndim() == rank)) {
    spdlog::critical("3pcf interface: array has the wrong rank");
    std::exit(1);
  }

  std::vector<pybind11::ssize_t> shape;
  for (int axis=0; axis<rank; axis++) {
    shape.push_back(input.shape(axis));
  }
  const size_t count = input_count_3pcf(shape);

  if (!notebook) {
    if (!(0 != (input.flags() & pybind11::array::c_style))) {
      spdlog::critical("3pcf interface: production requires "
        "contiguous C-order inputs");
      std::exit(1);
    }
    // uintptr_t holds a pointer address for the alignment remainder.
    const auto address = reinterpret_cast<std::uintptr_t>(input.data());
    if (!(0 == address%alignof(Number))) {
      spdlog::critical("3pcf interface: production input is not "
        "aligned for its C element type");
      std::exit(1);
    }
    return pybind11::reinterpret_borrow<
        pybind11::array_t<Number, pybind11::array::c_style>>(input);
  }

  pybind11::array_t<Number, pybind11::array::c_style> result(shape);
  const char* source = static_cast<const char*>(input.data());
  Number* destination = result.mutable_data();

  for (size_t index=0; index<count; index++) {
    size_t remainder = index;
    pybind11::ssize_t offset = 0;
    for (int axis=rank - 1; 0 <= axis; axis--) {
      const size_t coordinate = remainder%static_cast<size_t>(shape[axis]);
      remainder /= static_cast<size_t>(shape[axis]);
      offset += static_cast<pybind11::ssize_t>(coordinate)*input.strides(axis);
    }
    // A copy through bytes also accepts a valid but unaligned notebook
    // view: no typed dereference happens until the owned buffer exists.
    std::memcpy(destination + index, source + offset, sizeof(Number));
  }

  return result;
}




// Check the rank and axis lengths of a borrowed NumPy argument, naming
// the offending argument in the diagnostic.
inline void rank_3pcf(
    const py::array& values, // borrowed NumPy argument
    const int rank, // required number of physical axes
    const char* name // argument name for the diagnostic
  )
{
  if (values.ndim() != rank) {
    spdlog::critical("3pcf interface: {} has the wrong rank", name);
    std::exit(1);
  }

  for (int axis=0; axis<rank; axis++) {
    if (1 > values.shape(axis)
        || INT_MAX < values.shape(axis)) {
      spdlog::critical("3pcf interface: {} has an invalid axis", name);
      std::exit(1);
    }
  }
}


// C-contiguity describes strides, not pointer alignment. A NumPy
// buffer built with a one-byte offset can be contiguous, yet a typed
// read of a double through a misaligned pointer is undefined behavior
// in C. Reject such a buffer before the first typed dereference.
inline void aligned_3pcf(
    const py::array& values, // borrowed array before typed data access
    const std::size_t alignment, // alignof its C element type
    const char* name // argument name for the diagnostic
  )
{
  // uintptr_t holds a pointer address for the alignment remainder.
  const auto address = reinterpret_cast<std::uintptr_t>(values.data());
  if (0 != address%alignment) {
    spdlog::critical("3pcf interface: {} has an unaligned buffer", name);
    std::exit(1);
  }
}


// Abort when any element of a real array is NaN or infinite. The
// alignment check runs first, so the typed read below is defined.
inline void finite_3pcf(
    const array_3pcf& values, // real array in any physical units
    const char* name // argument name for the diagnostic
  )
{
  aligned_3pcf(values, alignof(double), name);

  for (py::ssize_t index=0; index<values.size(); index++) {
    if (!std::isfinite(values.data()[index])) {
      spdlog::critical("3pcf interface: {} must be finite", name);
      std::exit(1);
    }
  }
}


// Abort when a value is NaN or infinite, or falls below its physical
// lower bound; strict excludes zero as well, for quantities such as side
// lengths. The test is written as !(value >= bound) so that NaN fails.
inline void lower_bound_3pcf(
    const array_3pcf& values, // real array; NaN or infinity also aborts
    const bool strict, // true: >0, false: >=0
    const char* name // argument name for the diagnostic
  )
{
  for (py::ssize_t index=0; index<values.size(); index++) {
    if (!std::isfinite(values.data()[index])
        || !(strict ? values.data()[index] > 0.0
                    : values.data()[index] >= 0.0)) {
      spdlog::critical("3pcf interface: {} violates its lower bound", name);
      std::exit(1);
    }
  }
}


// Convert a notebook input into an owning Armadillo array.
//
// This converter insists on a NumPy array and rejects everything else:
// a long Python list that enters through a binding-level caster (the
// automatic Python-to-C++ conversion of a binding argument) can arrive
// zero-filled. A caller converts a list safely with numpy.asarray first.
//
// A private Fortran-order copy matches Armadillo's first-index-fastest
// storage, and a second explicit copy gives Armadillo ownership, also
// for small cubes whose elements would otherwise live inside the C++
// temporary. No input caster of CARMA, the NumPy-Armadillo bridge
// library, runs on this route.
template <typename Array>
Array notebook_input_3pcf(
    const py::object& input, // array-like; may be strided or read-only
    const int rank // physical rank: vector, matrix or cube
  )
{
  reject_masked_3pcf(input);
  const py::array values = py::array::ensure(input);
  if (!values) {
    throw py::type_error("3pcf notebook input must be a real numeric array");
  }
  rank_3pcf(values, rank, "notebook input");

  // Element is the scalar type the container stores. if constexpr picks
  // the dtype check at compile time: std::is_integral is true only for
  // the integer (triplet) instantiation, so each instantiation compiles
  // one branch. Integer triplets accept integer dtypes only; real
  // inputs also accept integer arrays and convert them.
  using Element = typename Array::elem_type;
  if constexpr (std::is_integral<Element>::value) {
    const char kind = values.dtype().kind();
    if ('i' != kind && 'u' != kind) {
      spdlog::critical("3pcf interface: triplets must have integer dtype");
      std::exit(1);
    }

    // The values must fit int32 before astype narrows them.
    const double minimum = py::cast<double>(values.attr("min")());
    const double maximum = py::cast<double>(values.attr("max")());
    if (!(INT_MIN <= minimum
          && INT_MAX >= maximum)) {
      spdlog::critical("3pcf interface: triplets exceed int32 range");
      std::exit(1);
    }
  } else {
    const char kind = values.dtype().kind();
    if ('f' != kind && 'i' != kind && 'u' != kind) {
      spdlog::critical("3pcf interface: physical inputs must have a real "
        "numeric dtype");
      std::exit(1);
    }
  }

  const py::object owned = values.attr("astype")(
      py::dtype::of<Element>(), py::arg("order") = "F",
      py::arg("copy") = true);
  const py::buffer_info buffer =
      py::reinterpret_borrow<py::buffer>(owned).request();

  // Size the owning container from the copy's shape. if constexpr keeps
  // only the set_size call valid for the container type: arma::is_Cube
  // and arma::is_Col are compile-time tests of the Armadillo class.
  Array output;
  if constexpr (arma::is_Cube<Array>::value) {
    output.set_size(buffer.shape[0], buffer.shape[1], buffer.shape[2]);
  } else if constexpr (arma::is_Col<Array>::value) {
    output.set_size(buffer.shape[0]);
  } else {
    output.set_size(buffer.shape[0], buffer.shape[1]);
  }

  std::copy_n(static_cast<const Element*>(buffer.ptr), buffer.size,
      output.memptr());

  return output;
}



// Clear the joint measurement singleton; the project calls this when
// it resets native state.
void reset_threepcf_joint_data();
// Full reset: drop the cached core-bridge model, clear the bridge state
// (reset_threepcf_core_bridge) and clear the joint measurement singleton.
void reset_threepcf_state();

// The native preparation stages share one refinement arithmetic:
// these helpers resolve the accuracy dictionaries that scale every
// sampling and integration count from its saved baseline
// (threepcf_interface.cpp documents the rules).
pybind11::dict init_accuracy_3pcf(
  const pybind11::object& value // None or explicit global/stage multipliers
);
int accuracy_count_3pcf(
  const pybind11::dict& accuracy, // validated refinement multipliers
  double baseline, // unboosted count; never pass an already refined count
  const std::string& stage, // individual stage name
  bool integration, // select integration rather than sampling global factor
  bool endpoints // refine N-1 intervals while retaining both endpoints
);
pybind11::dict accuracy_projection_3pcf(
  const pybind11::dict& accuracy, // global and individual multipliers
  const pybind11::dict& baseline // unboosted projection-grid controls
);
pybind11::dict accuracy_quadrature_3pcf(
  const pybind11::dict& accuracy, // global and individual multipliers
  const pybind11::dict& baseline, // bounds and unboosted quadrature count
  const std::string& stage // individual quadrature name
);

// Mean and covariance share these fixed integration rules. Their
// bindings remain available when covariance generation is disabled.
pybind11::tuple quadrature_3pcf(
  double lower, // integration lower endpoint
  double upper, // integration upper endpoint
  int count, // quadrature order
  bool logarithmic // integrate uniformly in ln(x)
);
pybind11::tuple xi_bin_weights_3pcf(
  const std::vector<std::string>& kind, // observable name per row
  const pybind11::array_t<double>& angles, // [row,3], angles in radians
  int count, // separation quadrature order
  const pybind11::object& pair_weight // uniform_area or explicit weights
);

// bind_threepcf registers top-level helpers on the module and three
// Python submodules whose entry points run the same C kernels:
//   - production borrows NumPy arrays without copying them;
//   - notebook copies every input through Armadillo first;
//   - core bridges the global Cosmolike structs (threepcf.h).
// The project extension calls this function once, during module import.
void bind_threepcf(
    pybind11::module_& module // owning Python extension module
  );

}
#endif
