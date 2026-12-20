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
using input_array = py::array_t<double, py::array::c_style>;

static void bind_table(py::module_& module)
{
  module.doc() = "Standalone native BiHalofit baseline table builder";
  // Input arrays are borrowed. Keep the GIL while the kernel's OpenMP
  // workers read them so a Python thread cannot mutate them in the call.
  module.def("bihalofit_fill_baseline_table", [](
      const input_array& middle, const input_array& small,
      const input_array& large, const input_array& shape,
      const input_array& coefficients) {
    if (middle.ndim() != 2 || middle.shape(0) != 2 ||
        small.ndim() != 3 || small.shape(0) != 2 ||
        large.ndim() != 4 || large.shape(0) != 2 ||
        shape.ndim() != 4 || shape.shape(0) != 3 ||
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
    // C takes int dimensions; check every flat offset and Python byte size
    // before asking NumPy to allocate the output.
    const auto checked_count = [](std::initializer_list<py::ssize_t> axes) {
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
    checked_count({3, nz, nu, nv});
    checked_count({nz, BH_NCOEFF});
    const auto aligned = [](const input_array& values, const char* name) {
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
    const int status = bihalofit_fill_baseline_table(
        static_cast<int>(nz), static_cast<int>(nk),
        static_cast<int>(nu), static_cast<int>(nv),
        middle.data(), small.data(), large.data(), shape.data(),
        coefficients.data(), output.mutable_data());
    if (status != 0) {
      throw py::value_error("BiHalofit table kernel rejected invalid or nonfinite inputs");
    }
    return output;
  }, py::arg("middle").noconvert(), py::arg("small").noconvert(),
     py::arg("large").noconvert(), py::arg("shape").noconvert(),
     py::arg("coefficients").noconvert(),
     "Build a Python-owned C-order ln B table [nz,nk,nu,nv] without copying inputs.");
}

// The same library is visible as theory.bihalofit._native and as
// cobaya.theories.bihalofit._native. With single-phase initialization
// pybind11 2.x reconstructs a shared module definition on the second
// import. Python still owns the first one and can abort at shutdown.
// PEP 489 lets Python create a module for each name and keeps the
// definition intact. No arrays or Python objects live in static storage.
static int initialize_table(PyObject* object)
{
  try {
    auto module = py::reinterpret_borrow<py::module_>(object);
    bind_table(module);
    return 0;
  } catch (py::error_already_set& error) {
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
