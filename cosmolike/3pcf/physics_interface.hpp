#ifndef COSMOLIKE_PHYSICS_INTERFACE_HPP
#define COSMOLIKE_PHYSICS_INTERFACE_HPP

#include <pybind11/pybind11.h>
#include "physics_3pcf.h"
#include "physics_grid_3pcf.h"

namespace cosmolike_interface {

// Dictionary readers shared with the transform and threepcf bindings.
// parameters_physics fills physics_ia_3pcf (physics_3pcf.h) and
// settings_physics_grid fills physics_grid_settings_3pcf
// (physics_grid_3pcf.h); absent keys keep the C defaults, and an
// unknown key stops the program.
physics_ia_3pcf parameters_physics(const pybind11::dict& values);
physics_grid_settings_3pcf settings_physics_grid(const pybind11::dict& values);

// Registers PhysicsModel, ProjectionGrid and the model factories on
// the module, then aliases the model constructors into the production
// and notebook submodules, which bind_threepcf must create first.
void bind_threepcf_physics(
  pybind11::module_& module // Python module receiving the bindings
);

// The covariance and transform interfaces call these readers to reach
// the C model and grid pointers that a Python-side owner object holds.
// The owner must stay alive until that consumer finishes, because the
// pointer borrows tables the owner will release. Reading the pointer
// changes no state and builds no second model. py::cast throws when the
// Python object has the wrong type.
const physics_model_3pcf* borrow_physics_model_3pcf(
  pybind11::handle owner // Python owner of the immutable physical model
);
const physics_grid_3pcf* borrow_physics_grid_3pcf(
  pybind11::handle owner // Python owner of the immutable projected grid
);

}
#endif
