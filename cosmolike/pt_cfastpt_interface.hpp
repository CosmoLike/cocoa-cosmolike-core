#pragma once

#include <carma.h>
#include <armadillo>

namespace cosmolike_interface
{
void init_fpt_internal_boost(
    const double internal_boost
  );

// Integer multiplier of the C FAST-PT output k grid intervals; 1 to 16,
// reset default 1.
void init_fastpt_refinement(
    const int refinement
  );

// FAST-PT output grid size, for tests. No side effects.
int get_fastpt_nodes();

void set_IA_PS(
    arma::Col<double> PS,
    const double kmin,
    const double kmax,
    const double cutoff,
    const int N
  );

void set_bias_PS(
    arma::Col<double> PS,
    const double kmin,
    const double kmax,
    const double cutoff,
    const double sigma4,
    const int N
  );

// Set the FAST-PT internal fraction and output grid boost.
void apply_pt_cfastpt_accuracy_boost(const double accuracy_boost);
void reset_pt_cfastpt_accuracy_baseline();

} // namespace cosmolike_interface
