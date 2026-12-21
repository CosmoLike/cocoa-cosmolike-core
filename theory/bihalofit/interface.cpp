#include <climits>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <initializer_list>
#include <string>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include "bihalofit_table.h"

namespace py = pybind11;
// c_style requires C-order storage. Check it and the dtype explicitly
// before borrowing the array, preserving the .noconvert() input contract.
using input_array = py::array_t<double, py::array::c_style>;

// A producer passes its resolved integer. A direct extension call can
// also request the first level of a nested OpenMP environment setting.
static int requested_workers(const py::object& count)
{
  const auto positive_int = [](py::handle value) {
    int overflow = 0;
    const long n = PyLong_AsLongAndOverflow(value.ptr(), &overflow);
    if (PyErr_Occurred()) throw py::error_already_set();
    if (overflow || n < 1 || n > INT_MAX) {
      throw py::value_error("Expected a positive OpenMP count fitting a C int");
    }
    return static_cast<int>(n);
  };

  if (!count.is_none()) {
    if (!PyLong_CheckExact(count.ptr())) {
      throw py::value_error("omp_threads must be a positive integer");
    }
    return positive_int(count);
  }

  const auto env = py::module_::import("os").attr("environ");
  const auto text = env.attr("get")("OMP_NUM_THREADS", "").attr("strip")();
  if (py::len(text) == 0) return 1;
  int first = 0;
  for (auto part : text.attr("split")(",")) {
    const auto token = part.attr("strip")();
    if (!token.attr("isascii")().cast<bool>() ||
        !token.attr("isdigit")().cast<bool>()) {
      throw py::value_error("OMP_NUM_THREADS needs positive integer counts");
    }
    const int n = positive_int(py::int_(token));
    if (first == 0) first = n;
  }
  return first;
}

static void bind_table(
    py::module_& module // Python module receiving the table builder
  )
{
  module.doc() = "Standalone native BiHalofit baseline table builder";
  // Input arrays are borrowed. Keep the GIL while the kernel's OpenMP
  // workers read them so a Python thread cannot mutate them in the call.
  module.def("bihalofit_fill_baseline_table", [](
      const py::object& middle_input, // [2,nk] middle side and P_lin(k,0)
      const py::object& small_input,  // [2,nk,nu] short side and its power
      const py::object& large_input,  // [2,nk,nu,nv] long side and its power
      const py::object& shape_input,  // [3 or 7,nz,nu,nv] triangle fit
      const py::object& coefficients_input, // [nz,BH_NCOEFF] fit at each z
      const py::object& omp_threads,       // local OpenMP team for this call
      bool return_team_size                // diagnostic for thread placement
    ) -> py::object {
    const int workers = requested_workers(omp_threads);
    // Reject masks on the original objects before NumPy can strip the
    // array subclass. Borrow validated arrays without copying their data.
    const py::object masked =
        py::module_::import("numpy.ma").attr("MaskedArray");
    const auto borrow = [&](
        const py::object& value, // original Python input
        const char* name         // name for error messages
      ) {
      if (py::isinstance(value, masked)) {
        throw py::value_error(std::string(name) + " cannot be a masked array");
      }
      if (!input_array::check_(value)) {
        throw py::type_error(std::string(name) +
                             " must be a C-contiguous float64 NumPy array");
      }
      return py::reinterpret_borrow<input_array>(value);
    };
    const auto middle = borrow(middle_input, "middle");
    const auto small = borrow(small_input, "small");
    const auto large = borrow(large_input, "large");
    const auto shape = borrow(shape_input, "shape");
    const auto coefficients = borrow(coefficients_input, "coefficients");
    if (middle.ndim() != 2 || middle.shape(0) != 2 ||
        small.ndim() != 3 || small.shape(0) != 2 ||
        large.ndim() != 4 || large.shape(0) != 2 ||
        shape.ndim() != 4 || (shape.shape(0) != 3 && shape.shape(0) != 7) ||
        coefficients.ndim() != 2 || coefficients.shape(1) != BH_NCOEFF) {
      throw py::value_error("BiHalofit input ranks or fixed axes disagree");
    }
    const py::ssize_t nz = coefficients.shape(0);
    const py::ssize_t nk = middle.shape(1);
    const py::ssize_t nu = small.shape(2);
    const py::ssize_t nv = large.shape(3);
    if (small.shape(1) != nk || large.shape(1) != nk ||
        large.shape(2) != nu || shape.shape(1) != nz ||
        shape.shape(2) != nu || shape.shape(3) != nv) {
      throw py::value_error("BiHalofit input dimensions disagree");
    }
    // C uses int dimensions and size_t flat offsets. Reject nonpositive
    // axes and cap the total element count at INT_MAX for each array.
    // Check before multiplying to avoid overflow, including Python byte sizes.
    const auto checked_count = [](
        std::initializer_list<py::ssize_t> axes // shape of one array
      ) {
      size_t count = 1;
      for (const py::ssize_t axis : axes) {
        if (axis <= 0 || axis > INT_MAX ||
            count > static_cast<size_t>(INT_MAX) / static_cast<size_t>(axis)) {
          throw py::value_error("BiHalofit dimensions exceed C int storage");
        }
        count *= static_cast<size_t>(axis);
      }
      if (count > static_cast<size_t>(PY_SSIZE_T_MAX) / sizeof(double)) {
        throw py::value_error("BiHalofit array byte count overflows");
      }
    };
    checked_count({nz, nk, nu, nv});
    checked_count({2, nk});
    checked_count({2, nk, nu});
    checked_count({2, nk, nu, nv});
    checked_count({shape.shape(0), nz, nu, nv});
    checked_count({nz, BH_NCOEFF});
    const auto aligned = [](
        const input_array& values, // validated NumPy array
        const char* name           // name for error messages
      ) {
      // alignof(double) is the alignment C needs for each typed read.
      if (reinterpret_cast<std::uintptr_t>(values.data()) % alignof(double)) {
        throw py::value_error(std::string(name) + " must be double-aligned");
      }
    };
    aligned(middle, "middle");
    aligned(small, "small");
    aligned(large, "large");
    aligned(shape, "shape");
    aligned(coefficients, "coefficients");
    py::array_t<double> output({nz, nk, nu, nv});
    int team_size = 0;
    const int status = bihalofit_fill_baseline_table(
        static_cast<int>(nz), static_cast<int>(nk),
        static_cast<int>(nu), static_cast<int>(nv),
        middle.data(), small.data(), large.data(), shape.data(),
        static_cast<int>(shape.shape(0)), coefficients.data(),
        workers, &team_size, output.mutable_data());
    if (status != 0) {
      throw py::value_error(
          "BiHalofit table kernel rejected invalid or nonfinite inputs");
    }
    if (return_team_size) {
      return py::make_tuple(std::move(output), team_size);
    }
    return output;
  }, py::arg("middle").noconvert(), py::arg("small").noconvert(),
     py::arg("large").noconvert(), py::arg("shape").noconvert(),
     py::arg("coefficients").noconvert(), py::kw_only(),
     py::arg("omp_threads") = py::none(), py::arg("return_team_size") = false,
     "Build a Python-owned C-order ln B table [nz,nk,nu,nv] "
     "without copying inputs. Set return_team_size to also return the "
     "worker count observed inside the fill (at most nk).");
}

// The same library is visible as theory.bihalofit._native and as
// cobaya.theories.bihalofit._native. With single-phase initialization
// pybind11 2.x reconstructs a shared module definition on the second
// import. Python still owns the first one and can abort at shutdown.
// PEP 489 lets Python create a module for each name and keeps the
// definition intact. No arrays or Python objects live in static storage.
static int initialize_table(
    PyObject* object // module created by Python for this import
  )
{
  try {
    // Python owns this module. Borrow a temporary reference for binding
    // and let Python keep its original reference when the function returns.
    auto module = py::reinterpret_borrow<py::module_>(object);
    bind_table(module);
    return 0;
  } catch (py::error_already_set& error) {
    // Return the original Python exception and traceback to the importer.
    error.restore();
  } catch (const std::exception& error) {
    PyErr_SetString(PyExc_ImportError, error.what());
  } catch (...) {
    PyErr_SetString(PyExc_ImportError, "Could not initialize BiHalofit");
  }
  return -1;
}

PyMODINIT_FUNC PyInit__native()
{
  // The slot table tells Python to call initialize_table after it has
  // created the module for this import name. The null entry ends the list.
  static PyModuleDef_Slot slots[] = {
    {Py_mod_exec, reinterpret_cast<void*>(initialize_table)},
    {0, nullptr}
  };
  static PyModuleDef definition = {
    PyModuleDef_HEAD_INIT, "_native", nullptr, 0, nullptr, slots,
    nullptr, nullptr, nullptr
  };
  return PyModuleDef_Init(&definition);
}
