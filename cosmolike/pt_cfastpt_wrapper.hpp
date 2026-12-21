#ifndef COSMOLIKE_PT_CFASTPT_WRAPPER_HPP
#define COSMOLIKE_PT_CFASTPT_WRAPPER_HPP
#include <carma.h>
#include <armadillo>
#include <pybind11/pybind11.h>

namespace cosmolike_interface
{
// ---------------------------------------------------------------------------
// NATIVE FAST-PT TABLES
// ---------------------------------------------------------------------------

// Output tables at a = 1, with independent one-dimensional numpy arrays
// in h/Mpc and (Mpc/h)^3. The P_lin row is evaluated on the output grid N;
// it is the convolution input itself when N_int == N.
//
// Both calls can replace a previously installed Python table with the
// C-FAST-PT table. Call set_IA_PS or set_bias_PS again before reading
// that table with IA_code = 1.
pybind11::dict get_cfastpt_IA_table_cpp();

// P_d2d2, P_d2s2 and P_s2s2 are the raw quadratic spectra. The respective
// low-k plateau subtractions in the likelihood are 2*sigma4,
// (4/3)*sigma4 and (8/9)*sigma4. P_d1p3 is the fixed tab_d1d3 spectrum,
// whereas Python FAST-PT computes it for the current cosmology.
pybind11::dict get_cfastpt_bias_table_cpp();

// Nonlinear Kaiser velocity templates, in the same physical units.
pybind11::dict get_cfastpt_kaiser_table_cpp();

// Two raw IA P13 radial kernels on 2*Nk-1 offsets, before the FFT tilt.
// The grid must span at least |ln r| = 3 for the asymptotic cutoff.
pybind11::dict get_cfastpt_IA_kernels_cpp(
    const int Nk,
    const double dlnk
  );

// ---------------------------------------------------------------------------
// INTERPOLATED IA TEMPLATES
// ---------------------------------------------------------------------------

// The ten IA spectra from FPTIA.tab, with the same interpol1d convention
// as FPT_bias_templates_cpp. The installed backend (IA_code) selects
// the table. Inputs k in (c/H0)^-1, 0 < a <= 1; results in (c/H0)^3,
// scaled by D(a)^4. Each spectrum has the shape of an Armadillo column.
pybind11::dict FPT_IA_templates_cpp(
    const arma::Col<double> k,
    const double a
  );

// Shared Python registrations for all projects, including the existing
// FPT_bias_templates_cpp diagnostic in bias_wrapper.cpp.
void bind_pt_cfastpt(pybind11::module_& module, bool interactive = false);

}  // namespace cosmolike_interface
#endif
