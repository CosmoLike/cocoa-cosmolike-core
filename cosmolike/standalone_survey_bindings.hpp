#ifndef COSMOLIKE_STANDALONE_SURVEY_BINDINGS_HPP
#define COSMOLIKE_STANDALONE_SURVEY_BINDINGS_HPP
#include <pybind11/pybind11.h>

namespace cosmolike_interface
{
void bind_standalone_surveys(pybind11::module_& module);
}
#endif
