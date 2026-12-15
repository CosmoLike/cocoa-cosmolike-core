#include "accuracy_pk.hpp"
#include "cosmolike/structs.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace cosmolike_interface {
namespace {

// Only the full-shape component owns these controls. Global sampling and
// integration controls remain in the existing Ntable and are read when a
// size is resolved. Setter order therefore cannot compound the boosts.
// Calls are serialized by the project interface, just like other setters.
struct PkAccuracy {
  double pk_input_accuracyboost = 1.0;
  double pk_smooth_accuracyboost = 1.0;
  double pk_norm_accuracyboost = 1.0;
  double pk_table_accuracyboost = 1.0;
  double pk_loop_accuracyboost = 1.0;
  double integration_accuracy_pk_mu = 1.0;
};

PkAccuracy pk_accuracy;

} // namespace

// The project initial_setup binding calls this together with the existing
// core reset and the two FFT workspace resets. No shared struct changes.
void reset_pk_accuracy()
{
  pk_accuracy = PkAccuracy{};
}

// The DESI loop grid includes both endpoints. Above unit boost, doubling
// intervals retains every coarse node: N = 1 + (4000-1)*2^ceil(log2(A*b)).
// Counts are resolved from the current global and local values, so their
// setters can be called in either order. The resource bounds apply only
// when the PK component is used; they do not constrain other projects.
static int resolve_pk_loop_size(double global_boost, double local_boost)
{
  const double factor = global_boost * local_boost;
  if (!std::isfinite(factor) || factor <= 0.0) {
    throw std::invalid_argument("PK loop sampling boost must be positive");
  }
  double nodes = std::ceil(4000.0 * factor);
  if (factor > 1.0) {
    nodes = 1.0 + 3999.0 * std::exp2(std::ceil(std::log2(factor)));
  }
  if (nodes < 64.0 || nodes > 16777216.0) {
    throw std::invalid_argument("PK loop grid needs 64 to 16777216 nodes");
  }
  return static_cast<int>(nodes);
}

// Eight full-range angular nodes reproduce the released REPT rule.
// Each unit of the global integration level doubles the order, with the
// level capped at 10 (base = 8 * 2^min(|level|, 10) <= 8192); the local
// multiplier then scales it, rounded up to an even count. An order
// outside [8, 8192] is rejected (std::invalid_argument), not capped.
// Even order permits hemisphere symmetry.
static int resolve_pk_mu_order(int level, double local_factor)
{
  if (level < -126 || level > 126 ||
      !std::isfinite(local_factor) || local_factor <= 0.0) {
    throw std::invalid_argument("PK angular accuracy controls are invalid");
  }
  const int capped_level = std::min(std::abs(level), 10);
  const int base = 8 * (1 << capped_level);
  const double order = 2.0 * std::ceil(0.5 * base * local_factor);
  if (order < 8.0 || order > 8192.0) {
    throw std::invalid_argument("PK angular rule needs 8 to 8192 nodes");
  }
  return static_cast<int>(order);
}

// Preparation grids have separate local multipliers: a study can refine
// the smooth envelope without also rebuilding larger loop transforms.
// Global accuracy multiplies each local factor. A combined factor above
// 1 is rounded up to a power of two: endpoint-inclusive grids multiply
// their baseline - 1 intervals by it, while the periodic normalization
// FFT rounds its whole sample count ceil(baseline * factor) up to a
// power of two at any factor. A factor at or below 1 keeps
// ceil(baseline * factor) nodes on endpoint-inclusive grids.
static int resolve_pk_grid_size(int baseline, double local_boost,
                                bool periodic)
{
  const double factor = Ntable.accuracy_boost * local_boost;
  if (!std::isfinite(factor) || factor <= 0.0) {
    throw std::invalid_argument("PK preparation boost must be positive");
  }
  double nodes = std::ceil(baseline * factor);
  if (periodic) {
    nodes = std::exp2(std::ceil(std::log2(nodes)));
  } else if (factor > 1.0) {
    nodes = 1.0 + (baseline - 1.0)
      * std::exp2(std::ceil(std::log2(factor)));
  }
  if (nodes < 64.0 || nodes > 16777216.0) {
    throw std::invalid_argument("PK preparation needs 64 to 16777216 nodes");
  }
  return static_cast<int>(nodes);
}

// Validate all controls before changing any: a rejected setup preserves
// the previous calculation. The project reset restores each factor to 1.
void init_pk_accuracy(double pk_loop_accuracyboost,
                      double integration_accuracy_pk_mu,
                      double pk_input_accuracyboost,
                      double pk_smooth_accuracyboost,
                      double pk_norm_accuracyboost,
                      double pk_table_accuracyboost)
{
  resolve_pk_loop_size(Ntable.accuracy_boost, pk_loop_accuracyboost);
  resolve_pk_mu_order(Ntable.high_def_integration,
                       integration_accuracy_pk_mu);
  resolve_pk_grid_size(500, pk_input_accuracyboost, false);
  resolve_pk_grid_size(1024, pk_smooth_accuracyboost, false);
  resolve_pk_grid_size(1024, pk_norm_accuracyboost, true);
  resolve_pk_grid_size(200, pk_table_accuracyboost, false);
  if (pk_accuracy.pk_loop_accuracyboost != pk_loop_accuracyboost ||
      pk_accuracy.integration_accuracy_pk_mu != integration_accuracy_pk_mu ||
      pk_accuracy.pk_input_accuracyboost != pk_input_accuracyboost ||
      pk_accuracy.pk_smooth_accuracyboost != pk_smooth_accuracyboost ||
      pk_accuracy.pk_norm_accuracyboost != pk_norm_accuracyboost ||
      pk_accuracy.pk_table_accuracyboost != pk_table_accuracyboost) {
    pk_accuracy.pk_loop_accuracyboost = pk_loop_accuracyboost;
    pk_accuracy.integration_accuracy_pk_mu = integration_accuracy_pk_mu;
    pk_accuracy.pk_input_accuracyboost = pk_input_accuracyboost;
    pk_accuracy.pk_smooth_accuracyboost = pk_smooth_accuracyboost;
    pk_accuracy.pk_norm_accuracyboost = pk_norm_accuracyboost;
    pk_accuracy.pk_table_accuracyboost = pk_table_accuracyboost;
  }
}

int get_pk_input_size()
{
  return resolve_pk_grid_size(500, pk_accuracy.pk_input_accuracyboost, false);
}

int get_pk_smooth_size()
{
  return resolve_pk_grid_size(1024, pk_accuracy.pk_smooth_accuracyboost, false);
}

int get_pk_norm_size()
{
  return resolve_pk_grid_size(1024, pk_accuracy.pk_norm_accuracyboost, true);
}

int get_pk_table_size()
{
  return resolve_pk_grid_size(200, pk_accuracy.pk_table_accuracyboost, false);
}

int get_pk_loop_size()
{
  return resolve_pk_loop_size(Ntable.accuracy_boost,
                              pk_accuracy.pk_loop_accuracyboost);
}

int get_pk_mu_order()
{
  return resolve_pk_mu_order(Ntable.high_def_integration,
                             pk_accuracy.integration_accuracy_pk_mu);
}

} // namespace cosmolike_interface
