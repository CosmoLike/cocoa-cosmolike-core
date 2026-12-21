#ifndef COSMOLIKE_STANDALONE_PHYSICS_BINDINGS_HPP
#define COSMOLIKE_STANDALONE_PHYSICS_BINDINGS_HPP

#include <pybind11/pybind11.h>

namespace cosmolike_interface
{
void bind_standalone_physics(pybind11::module_& m);
}
#endif
