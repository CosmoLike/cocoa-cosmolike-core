#include "cosmolike/basics_interface.hpp"
#include "cosmolike/cosmo3D_interface.hpp"

#include "cosmolike/basics.h"
#include "cosmolike/structs.h"
#include "cosmolike/cosmo3D.h"

#include <algorithm>
#include <span>
#include <climits>
#include <cmath>
#include <cstring>

// "..."sv (std::literals) makes a std::string_view of a string literal,
// with no copy or allocation. [[unlikely]] (C++20) marks an error branch
// as rare: an optimizer hint that changes no result.
using namespace std::literals;
using spdlog::debug;
using spdlog::critical;

namespace cosmolike_interface
{
// Relative spacing tolerance of detect_uniform_segments (basics.c): nodes
// whose spacings agree to 1e-9 belong to one uniform segment.
static constexpr double GRID_SEGMENT_TOLERANCE = 1e-9;

// ---------------------------------------------------------------------------
// Select the matter power spectrum consumed downstream:
// pdeltaparams.runmode = "linear" or "Halofit" (string parsed in cosmo3D.c).
//
// Cache invalidation:
// a changed run mode resets Pdelta's latch (reset_pdelta_dispatch) and
// bumps cosmology.random; the same mode again changes nothing.
//
// Parameters:
//   is_linear - true = "linear", false = "Halofit"
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_cosmo_runmode(const bool is_linear)
{
  static constexpr std::string_view fname = "init_cosmo_runmode"sv;
  debug("{}: {}", fname, errbegins);
  std::string mode = is_linear ? "linear" : "Halofit";
  const size_t size = mode.size();
  // a new run mode must reach Pdelta's latch and every P(k)-based table
  if (strcmp(pdeltaparams.runmode, mode.c_str()) != 0) {
    reset_pdelta_dispatch();
    cosmology.random = RandomNumber::get_instance().get();
  }
  // size + 1 also copies the terminating null byte; both mode strings fit
  // in pdeltaparams.runmode (CHAR_MAX_SIZE bytes, structs.h)
  memcpy(pdeltaparams.runmode, mode.c_str(), size + 1);
  debug(debugsel, fname, "runmode", mode);
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Update the background parameters Cosmolike keeps (Cobaya supplies P(k,z),
// distances and growth through the other set_ functions).
//
// When any input changed (fdiff), writes:
//   - cosmology.Omega_m and Omega_v = 1 - Omega_m (a flat universe);
//   - Omega_b, and Omega_nu = omega_nu_h2/h^2 (part of Omega_m; halo
//     statistics use Omega_m - Omega_nu);
//   - h0 = hubble/100 (input H0 in km/s/Mpc), and MGSigma = MGmu = 0.
//
// It then bumps cosmology.random so every table keyed on the cosmology
// rebuilds. Unchanged inputs leave the cache key alone.
//
// Validation, each failure critical() + exit(1): every input finite;
// hubble > 0, Omega_m > 0, Omega_b >= 0, omega_nu_h2 >= 0 and
// Omega_nu < Omega_m.
//
// Parameters:
//   omega_matter - Omega_m today, massive neutrinos included
//   omega_baryon - Omega_b today (0 = not provided)
//   hubble       - H0 (km/s/Mpc)
//   omega_nu_h2  - omega_nu h^2 = Omega_nu h^2 of the massive neutrinos
//                  today (CAMB's omnuh2; 0 = none; the default of the
//                  declaration in cosmo3D_interface.hpp)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_cosmological_parameters(
    const double omega_matter,
    const double omega_baryon,
    const double hubble,
    const double omega_nu_h2
  )
{
  static constexpr std::string_view fname = "set_cosmological_parameters"sv;
  debug("{}: {}", fname, errbegins);
  // the negated comparisons also reject NaN
  if (!std::isfinite(hubble) || !(hubble > 0.0)) [[unlikely]] {
    critical("{}: H0 = {} km/s/Mpc must be > 0", fname, hubble);
    exit(1);
  }
  if (!std::isfinite(omega_nu_h2) || !(omega_nu_h2 >= 0.0)) [[unlikely]] {
    critical("{}: omega_nu h^2 = {} must be >= 0", fname, omega_nu_h2);
    exit(1);
  }
  if (!std::isfinite(omega_baryon) || omega_baryon < 0.0) [[unlikely]] {
    critical("{}: omega_baryon = {} must be finite and >= 0",
             fname, omega_baryon);
    exit(1);
  }
  if (!std::isfinite(omega_matter) || !(omega_matter > 0.0)) [[unlikely]] {
    critical("{}: Omega_m = {} must be finite and > 0", fname, omega_matter);
    exit(1);
  }
  // Omega_nu from the physical density omega_nu h^2 and h = H0/100
  const double h = hubble/100.0;
  const double omega_nu = omega_nu_h2/(h*h);
  if (!(omega_nu < omega_matter)) [[unlikely]] {
    critical("{}: Omega_nu = omega_nu h^2/h^2 = {} must be < Omega_m = {} "
             "(Omega_m includes the massive neutrinos)",
             fname, omega_nu, omega_matter);
    exit(1);
  }
  // Cosmolike should not need parameters from inflation or dark energy.
  // Cobaya provides P(k,z), H(z), D(z), Chi(z)...
  // It may require H0 to set scales and \Omega_M to set the halo model
  int cache_update = 0;
  if (fdiff(cosmology.Omega_m, omega_matter) ||
      fdiff(cosmology.Omega_b, omega_baryon) ||
      fdiff(cosmology.Omega_nu, omega_nu) ||
      fdiff(cosmology.h0, hubble/100.0)) { // assuming H0 in km/s/Mpc
    cache_update = 1;
  }

  // write all parameters together (flat: Omega_v = 1 - Omega_m; GR:
  // MGSigma = MGmu = 0), then bump the cosmology key
  if (1 == cache_update || 1 == force_cache_update_test) {
    cosmology.Omega_m = omega_matter;
    cosmology.Omega_v = 1.0-omega_matter;
    cosmology.Omega_b = omega_baryon;
    cosmology.Omega_nu = omega_nu;
    cosmology.h0 = hubble/100.0;
    cosmology.MGSigma = 0.0;
    cosmology.MGmu = 0.0;
    cosmology.random = cosmolike_interface::RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Install the comoving-distance table chi(z) from Cobaya.
//
// When the size or any entry changed (fdiff scan): writes cosmology.chi
// (row 0 = z, row 1 = chi) and cosmology.chi_nz, and precomputes the
// direct-index segment metadata (detect_uniform_segments).
//
// It NaN-scans during the parallel fill, rebuilds a_chi's bucket index
// (set_chi_bucket_index), and bumps cosmology.random. Unchanged input
// leaves the cache key alone.
//
// Validation: equal input sizes and at least 5 points, else critical() +
// exit(1); NaN entries abort inside the fill.
//
// io_z and io_chi are std::span views (C++20) of the caller's arrays: a
// pointer and a length, read during the call and never stored.
//
// Parameters:
//   io_z   - redshift grid (>= 5 points)
//   io_chi - comoving distance at io_z in Mpc/h (same length); chi(a)
//            returns it in c/H0 units (cosmo3D.c)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_distances(
    std::span<const double> io_z,
    std::span<const double> io_chi
  )
{
  static constexpr std::string_view fname = "set_distances"sv;
  debug("{}: Begins", "set_distances");

  // Validation: the z and chi columns pair up node by node, and the
  // table needs at least five nodes.
  bool debug_fail = false;
  if (io_z.size() != io_chi.size()) [[unlikely]] {
    debug_fail = true;
  }
  else {
    if (io_z.size() == 0) [[unlikely]] {
      debug_fail = true;
    }
  }
  if (debug_fail) [[unlikely]] {
    critical("{}: {} = {:d} and chi.size = {:d}", fname, incompatible_size,
             io_z.size(), io_chi.size());
    exit(1);
  }
  if(io_z.size() < 5) [[unlikely]] {
    critical("{}: {} = {:d} and chi.size = {:d}", fname, incompatible_size,
             io_z.size(), io_chi.size());
    exit(1);
  }

  // Change detection: compare the size, then every entry (fdiff). An
  // unchanged table keeps cosmology.random, so no downstream cache rebuilds.
  int cache_update = 0;
  if (cosmology.chi_nz != static_cast<int>(io_z.size()) ||
      NULL == cosmology.chi) {
    cache_update = 1;
  }
  else {
    for (int i=0; i<cosmology.chi_nz; i++) {
      if (fdiff(cosmology.chi[0][i], io_z[i]) ||
          fdiff(cosmology.chi[1][i], io_chi[i])) {
        cache_update = 1;
        break;
      }
    }
  }
  if (1 == cache_update || 1 == force_cache_update_test) {
    // Allocation, then the uniform segments of the z axis that chi_all
    // uses for its direct-index lookup.
    cosmology.chi_nz = static_cast<int>(io_z.size());
    if (cosmology.chi != NULL) {
      free(cosmology.chi);
    }
    cosmology.chi = (double**) malloc2d(2, cosmology.chi_nz);

    cosmology.chi_z_nseg = detect_uniform_segments(
        io_z.data(), cosmology.chi_nz, GRID_SEGMENT_TOLERANCE,
        MAX_GRID_SEGMENTS,
        cosmology.chi_z_seg_start, cosmology.chi_z_seg_len,
        cosmology.chi_z_seg_xmin,  cosmology.chi_z_seg_inv_dx,
        "chi z");

    // Copy: the min reduction keeps the first NaN row for the message.
    int invalid_index = INT_MAX;
    #pragma omp parallel for schedule(static) reduction(min:invalid_index)
    for (int i=0; i<cosmology.chi_nz; i++) {
      if (std::isnan(io_z[i]) || std::isnan(io_chi[i])) {
        invalid_index = std::min(invalid_index, i);
      }
      cosmology.chi[0][i] = io_z[i];
      cosmology.chi[1][i] = io_chi[i];
    }
    if (invalid_index != INT_MAX) {
      critical("{}: {} at row {}", fname, interpolation_nonfinite, invalid_index);
      exit(1);
    }

    set_chi_bucket_index(); // a_chi's bracket lookup (cosmo3D.c)
    cosmology.random = RandomNumber::get_instance().get();
  }
  debug("{}: Ends", "set_distances");
}

// ---------------------------------------------------------------------------
// Install the growth table G(z) from Cobaya (D = G * a).
//
// When the size or any entry changed (fdiff scan): writes cosmology.G
// (row 0 = z, row 1 = G, row 2 = the growth rate f at each node, from a
// five-point stencil of G; see the fill below) and cosmology.G_nz.
//
// It precomputes the direct-index segment metadata (consumed by
// f_growth/growfac and friends), NaN-scans during the parallel fill, and
// bumps cosmology.random. Unchanged input leaves the cache key alone.
//
// Validation, each failure critical() + exit(1): equal input sizes; at
// least five nodes (the stencil's width); every z and G finite and every
// G > 0, checked before the change detection.
//
// Parameters:
//   io_z - redshift grid
//   io_G - growth G at io_z, with D = G * a (same length)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_growth(
    std::span<const double> io_z,
    std::span<const double> io_G
  )
{
  static constexpr std::string_view fname = "set_growth"sv;
  // number of nodes in the window of the five-point stencil that gives
  // the growth rate f (row 2 of cosmology.G, filled below)
  static constexpr int stencil_width = 5;
  debug("{}: {}", fname, errbegins);
  if (io_z.size() != io_G.size()) [[unlikely]] {
    critical(size_mismatch, fname, incompatible_size, io_z.size(), io_G.size());
    exit(1);
  }
  // the stencil needs stencil_width (= 5) nodes even at both table ends
  if (io_z.size() < static_cast<size_t>(stencil_width)) [[unlikely]] {
    critical("{}: the growth table has {} nodes; the five-point stencil "
             "of the growth rate f needs at least {}", fname, io_z.size(),
             stencil_width);
    exit(1);
  }

  for (size_t i=0; i<io_z.size(); i++) {
    if (!std::isfinite(io_z[i]) || !std::isfinite(io_G[i]) ||
        !(io_G[i] > 0.0)) [[unlikely]] {
      critical("{}: z and G must be finite and G > 0 at row {}", fname, i);
      exit(1);
    }
  }

  int cache_update = 0;
  if (cosmology.G_nz != static_cast<int>(io_z.size()) || NULL == cosmology.G) {
    cache_update = 1;
  }
  else {
    for (int i=0; i<cosmology.G_nz; i++) {
      if (fdiff(cosmology.G[0][i], io_z[i]) ||
          fdiff(cosmology.G[1][i], io_G[i])) {
        cache_update = 1;
        break;
      }
    }
  }
  if (1 == cache_update || 1 == force_cache_update_test)
  {
    cosmology.G_nz = static_cast<int>(io_z.size());

    // -----------------------------------------------------------------
    // Validate grid uniformity and precompute direct-index metadata.
    // f_growth, growfac, norm_growfac, norm_growfac_all use these
    // fields to skip the per-call binary search on z.
    // -----------------------------------------------------------------
    cosmology.G_z_nseg = detect_uniform_segments(
        io_z.data(), cosmology.G_nz, GRID_SEGMENT_TOLERANCE,
        MAX_GRID_SEGMENTS,
        cosmology.G_z_seg_start, cosmology.G_z_seg_len,
        cosmology.G_z_seg_xmin,  cosmology.G_z_seg_inv_dx,
        "G z");

    if (cosmology.G != NULL) {
      free(cosmology.G);
    }
    cosmology.G = (double**) malloc2d(3, cosmology.G_nz);

    int invalid_index = INT_MAX;
    #pragma omp parallel for schedule(static) reduction(min:invalid_index)
    for (int i=0; i<cosmology.G_nz; i++) {
      if (std::isnan(io_z[i]) || std::isnan(io_G[i])) {
        invalid_index = std::min(invalid_index, i);
      }
      cosmology.G[0][i] = io_z[i];
      cosmology.G[1][i] = io_G[i];
    }

    if (invalid_index != INT_MAX) {
      critical("{}: {} at row {}", fname, interpolation_nonfinite, invalid_index);
      exit(1);
    }
    // -----------------------------------------------------------------
    // Row 2: the growth rate f = dlnD/dlna at every node. With D = G*a
    // and a = 1/(1+z),
    //
    //   f = 1 - (1+z) (dG/dz) / G,
    //
    // and dG/dz comes from a five-point finite-difference stencil on the
    // nodes of the table. The readers (f_growth, norm_growfac_all)
    // interpolate this row linearly, exactly as they interpolate G.
    //
    // Why a stencil and not the slope of the interpolation bracket,
    // (G[j+1] - G[j])/dz: that slope is the derivative at the bracket's
    // midpoint, so elsewhere in the bracket it is wrong by G''*dz/2, an
    // error that shrinks only like the node spacing, not its square.
    //
    // The five-point stencil is exact for polynomials up to degree four,
    // so at the nodes its error shrinks like dz^4. What remains is the
    // linear read of f between nodes, f''*dz^2/8.
    //
    // Above z = 3 the remaining error comes from the G values
    // themselves (the likelihoods sample them from cobaya's spline
    // through CAMB's 35 transfer redshifts on [3, 50)), not from the
    // stencil.
    //
    // The stencil: node i uses the five nodes around it. Near the two
    // ends of the table the window slides inward (it starts at node 0
    // for i = 0, 1 and ends at the last node for the last two), so the
    // formula becomes one-sided there, as at z = 0.
    //
    // The weights are the derivative at z_i of the Lagrange polynomial
    // through the five nodes. On equally spaced nodes this is the textbook
    // stencil (G[i-2] - 8 G[i-1] + 8 G[i+1] - G[i+2]) / (12 dz).
    //
    // Unlike the textbook formula, it stays fourth order when the window
    // straddles the junction of two uniform blocks with different spacing
    // (z = 3 in the likelihoods' grids, where dz jumps from 0.003 to 0.094).
    //
    // Filled here, in the setter, and never lazily inside the readers:
    // the readers run inside OpenMP loops, where a fill triggered on
    // first use would race between threads.
    // -----------------------------------------------------------------
    // stencil_width (= 5, declared at the top of this function) is the
    // number of nodes in the stencil window.
    // The z and G rows filled just above (the previous loop's implicit
    // barrier guarantees every thread sees them complete)
    const double* zgrid = cosmology.G[0];
    const double* ggrid = cosmology.G[1];
    #pragma omp parallel for schedule(static)
    for (int i=0; i<cosmology.G_nz; i++) {
      // first node of the window: two nodes below i when possible,
      // slid inward at the two ends of the table
      int first = i - 2;
      if (first < 0) {
        first = 0;
      }
      if (first > cosmology.G_nz - stencil_width) {
        first = cosmology.G_nz - stencil_width;
      }
      const double zi = zgrid[i];

      // dG/dz at z_i = sum over the window of weight(node) * G(node),
      // where weight(node) is the derivative at z_i of the Lagrange
      // basis polynomial that equals 1 at that node and 0 at the other
      // four.
      //
      // Differentiating that product of four linear factors
      // (z - z_other)/(z_node - z_other) gives a sum of four terms,
      // each with one factor differentiated (1/(z_node - z_skip)) and
      // the other three evaluated at z_i.
      double dGdz = 0.0;
      for (int node=first; node<first+stencil_width; node++) {
        // weight(node): one term per differentiated factor (skip)
        double weight = 0.0;
        for (int skip=first; skip<first+stencil_width; skip++) {
          if (skip == node) {
            continue;
          }
          double term = 1.0/(zgrid[node] - zgrid[skip]);
          for (int other=first; other<first+stencil_width; other++) {
            if (other == node) {
              continue;
            }
            if (other == skip) {
              continue;
            }
            term *= (zi - zgrid[other])/(zgrid[node] - zgrid[other]);
          }
          weight += term;
        }
        dGdz += weight*ggrid[node];
      }

      // row 2: f = 1 - (1+z) (dG/dz)/G at node i
      cosmology.G[2][i] = 1.0 - (1.0 + zi)*dGdz/ggrid[i];
    }

    // publish the new cosmology key only after all three rows are filled
    cosmology.random = RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// Install ln P_lin(log10k, z) from Cobaya.
//
// Table layout (structs.h): (nk+1) x (nz+1), values in [i<nk][j<nz], the
// log10k axis in column nz and the z axis in row nk.
//
// When sizes, values or either axis changed (fdiff scans): reallocates
// cosmology.lnPL, writes lnPL_nk/lnPL_nz, NaN-scans during the parallel
// fill, and bumps cosmology.random.
//
// It also drops the P_cb table of the replaced P_lin (cosmology.lnPL_cb:
// it lives on lnPL's grid and belongs to that spectrum), which
// set_linear_power_spectrum_cb then installs again. Unchanged input
// leaves the cache key and the P_cb table alone.
//
// The log10k axis must be one uniform segment (critical() otherwise) and
// the z axis may be piecewise uniform; p_lin uses the stored metadata for
// direct indexing.
//
// Validation, each failure critical() + exit(1): both axes nonempty and
// shorter than INT_MAX; io_lnP size equal to nk * nz (the product
// checked for size_t overflow first); every axis node and value finite.
//
// Parameters:
//   io_log10k - log10 k grid, k in h/Mpc
//   io_z      - redshift grid
//   io_lnP    - flattened ln P_lin, io_lnP[i*nz + j] = ln P(k_i, z_j), P
//               in (Mpc/h)^3
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_linear_power_spectrum(
    std::span<const double> io_log10k,
    std::span<const double> io_z,
    std::span<const double> io_lnP
  )
{
  static constexpr std::string_view fname = "set_linear_power_spectrum"sv;
  debug("{}: {}", fname, errbegins);
  if (io_z.size() == 0 || io_log10k.size() == 0 ||
      io_z.size() > static_cast<size_t>(INT_MAX - 1) ||
      io_log10k.size() > static_cast<size_t>(INT_MAX - 1) ||
      io_log10k.size() > SIZE_MAX / io_z.size() ||
      io_z.size() * io_log10k.size() != io_lnP.size()) [[unlikely]] {
    critical("{}: invalid power grid dimensions or data length", fname);
    exit(1);
  }

  const auto is_finite = [](double value) {
    return std::isfinite(value);
  };
  const bool valid_grid =
      std::all_of(io_log10k.begin(), io_log10k.end(), is_finite) &&
      std::all_of(io_z.begin(), io_z.end(), is_finite);
  if (!valid_grid ||
      !std::all_of(io_lnP.begin(), io_lnP.end(), is_finite)) [[unlikely]] {
    critical("{}: power grid and values must be finite", fname);
    exit(1);
  }

  // Change detection: sizes, then the values (fdiff); the first
  // difference jumps past the remaining scans.
  int cache_update = 0;
  if (cosmology.lnPL_nk != static_cast<int>(io_log10k.size()) ||
      cosmology.lnPL_nz != static_cast<int>(io_z.size()) ||
      NULL == cosmology.lnPL) {
    cache_update = 1;
  }
  else {
    for (int i=0; i<cosmology.lnPL_nk; i++) {
      for (int j=0; j<cosmology.lnPL_nz; j++) {
        if (fdiff(cosmology.lnPL[i][j], io_lnP[static_cast<size_t>(i)*cosmology.lnPL_nz+j])) {
          cache_update = 1;
          goto jump;
        }
      }
    }

    // then the two axes: log10 k sits in column nz, z in row nk
    for (int i=0; i<cosmology.lnPL_nk; i++) {
      if (fdiff(cosmology.lnPL[i][cosmology.lnPL_nz], io_log10k[i])) {
        cache_update = 1;
        goto jump;
      }
    }
    for (int j=0; j<cosmology.lnPL_nz; j++) {
      if (fdiff(cosmology.lnPL[cosmology.lnPL_nk][j], io_z[j])) {
        cache_update = 1;
        goto jump;
      }
    }
  }

  jump:

  if (1 == cache_update || 1 == force_cache_update_test)
  {
    cosmology.lnPL_nk = static_cast<int>(io_log10k.size());
    cosmology.lnPL_nz = static_cast<int>(io_z.size());
    // -------------------------------------------------------------------------
    // Validate grid uniformity and precompute direct-index metadata.
    // p_lin uses these fields to skip the per-call binary search on log10k & z
    // -------------------------------------------------------------------------
    {
      // log10k axis: required to be a single uniform segment.
      int    s_start[MAX_GRID_SEGMENTS], s_len[MAX_GRID_SEGMENTS];
      double s_xmin[MAX_GRID_SEGMENTS],  s_inv_dx[MAX_GRID_SEGMENTS];
      int nseg = detect_uniform_segments(io_log10k.data(),
                                         cosmology.lnPL_nk,
                                         GRID_SEGMENT_TOLERANCE,
                                         MAX_GRID_SEGMENTS,
                                         s_start, s_len, s_xmin, s_inv_dx,
                                         "lnPL log10k");
      if (nseg != 1) [[unlikely]] {
        critical("{}: lnPL log10k expected single uniform segment, got {}",
                 fname, nseg);
        exit(1);
      }
      cosmology.lnPL_log10k_min    = s_xmin[0];
      cosmology.lnPL_log10k_inv_dx = s_inv_dx[0];
    }
    {
      // z axis: piecewise-uniform allowed (1..MAX_GRID_SEGMENTS segments).
      cosmology.lnPL_z_nseg = detect_uniform_segments(
          io_z.data(), cosmology.lnPL_nz, GRID_SEGMENT_TOLERANCE,
          MAX_GRID_SEGMENTS,
          cosmology.lnPL_z_seg_start, cosmology.lnPL_z_seg_len,
          cosmology.lnPL_z_seg_xmin,  cosmology.lnPL_z_seg_inv_dx,
          "lnPL z");
    }
    if (cosmology.lnPL != NULL) {
      free(cosmology.lnPL);
    }
    cosmology.lnPL = (double**) malloc2d(cosmology.lnPL_nk + 1,
                                        cosmology.lnPL_nz + 1);

    // Copy the two axes and the values in one parallel region. The three
    // loops write disjoint parts of the table, so nowait lets a thread
    // move on without a barrier; the min reduction keeps the first NaN
    // index for the message.
    int invalid_index = INT_MAX;
    #pragma omp parallel reduction(min:invalid_index)
    {
      #pragma omp for schedule(static) nowait
      for (int i = 0; i < cosmology.lnPL_nk; i++) {
        if (std::isnan(io_log10k[i])) {
          invalid_index = std::min(invalid_index, i);
        }
        cosmology.lnPL[i][cosmology.lnPL_nz] = io_log10k[i];
      }
      #pragma omp for schedule(static) nowait
      for (int j = 0; j < cosmology.lnPL_nz; j++) {
        if (std::isnan(io_z[j])) {
          invalid_index = std::min(invalid_index, j);
        }
        cosmology.lnPL[cosmology.lnPL_nk][j] = io_z[j];
      }

      // the values: io_lnP is flattened with the z index fastest
      #pragma omp for collapse(2) schedule(static) nowait
      for (int i = 0; i < cosmology.lnPL_nk; i++) {
        for (int j = 0; j < cosmology.lnPL_nz; j++) {
          if (std::isnan(io_lnP[static_cast<size_t>(i)*cosmology.lnPL_nz+j])) {
            invalid_index = std::min(invalid_index, i);
          }
          cosmology.lnPL[i][j] = io_lnP[static_cast<size_t>(i)*cosmology.lnPL_nz+j];
        }
      }
    }

    if (invalid_index != INT_MAX) {
      critical("{}: {} at row {}", fname, interpolation_nonfinite, invalid_index);
      exit(1);
    }
    // the P_cb table of the replaced spectrum (structs.h: installed as a
    // pair with lnPL, after it)
    if (cosmology.lnPL_cb != NULL) {
      free(cosmology.lnPL_cb);
      cosmology.lnPL_cb = NULL;
    }
    cosmology.random = RandomNumber::get_instance().get();
  }

  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// Install ln P_cb(log10k, z), the linear power spectrum of cold dark
// matter plus baryons (CAMB's delta_nonu), on the grid of the linear
// P_lin table. Its evolving variance supplies all halo statistics.
//
// Order: after set_linear_power_spectrum of the same cosmology, which
// drops the P_cb table of the previous spectrum. The table stores values
// only (structs.h); p_lin_cb reads lnPL's axes, so both axes must equal
// lnPL's.
//
// When cosmology.lnPL_cb is not installed or any value changed (fdiff
// scan): allocates it if needed, fills it (NaN scan) and bumps
// cosmology.random. Unchanged input leaves the cache key alone.
//
// An empty io_lnP removes the table: it frees an installed P_cb table
// and bumps cosmology.random, or does nothing when none is installed.
//
// Validation, each failure critical() + exit(1): the axis sizes and the
// finite values of set_linear_power_spectrum; io_lnP size = nk * nz;
// lnPL installed with nk = io_log10k size and nz = io_z size; each axis
// node equal to lnPL's (fdiff).
//
// Parameters:
//   io_log10k - log10 k grid (h/Mpc), lnPL's
//   io_z      - redshift grid, lnPL's
//   io_lnP    - flattened ln P_cb, io_lnP[i*nz + j] = ln P_cb(k_i, z_j),
//               in (Mpc/h)^3; empty to remove the table
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_linear_power_spectrum_cb(
    std::span<const double> io_log10k,
    std::span<const double> io_z,
    std::span<const double> io_lnP
  )
{
  static constexpr std::string_view fname = "set_linear_power_spectrum_cb"sv;
  debug("{}: {}", fname, errbegins);
  if (io_lnP.empty()) {
    if (cosmology.lnPL_cb != NULL) {
      free(cosmology.lnPL_cb);
      cosmology.lnPL_cb = NULL;
      cosmology.random = RandomNumber::get_instance().get();
    }
    return;
  }

  // --- 1. VALID INPUT ON THE GRID OF lnPL ---
  if (io_z.size() == 0 || io_log10k.size() == 0 ||
      io_z.size() > static_cast<size_t>(INT_MAX - 1) ||
      io_log10k.size() > static_cast<size_t>(INT_MAX - 1) ||
      io_log10k.size() > SIZE_MAX / io_z.size() ||
      io_z.size() * io_log10k.size() != io_lnP.size()) [[unlikely]] {
    critical("{}: invalid power grid dimensions or data length", fname);
    exit(1);
  }
  const auto is_finite = [](double value) {
    return std::isfinite(value);
  };
  const bool valid_grid =
      std::all_of(io_log10k.begin(), io_log10k.end(), is_finite) &&
      std::all_of(io_z.begin(), io_z.end(), is_finite);
  if (!valid_grid ||
      !std::all_of(io_lnP.begin(), io_lnP.end(), is_finite)) [[unlikely]] {
    critical("{}: power grid and values must be finite", fname);
    exit(1);
  }
  if (NULL == cosmology.lnPL) [[unlikely]] {
    critical("{}: no linear P(k) installed: call set_linear_power_spectrum "
             "first (the P_cb table lives on its grid)", fname);
    exit(1);
  }

  // the same sizes as lnPL, then the same nodes on each axis
  const int nk = cosmology.lnPL_nk;
  const int nz = cosmology.lnPL_nz;
  if (nk != static_cast<int>(io_log10k.size()) ||
      nz != static_cast<int>(io_z.size())) [[unlikely]] {
    critical("{}: P_cb grid {} x {} (log10k x z) differs from the linear "
             "P(k) grid {} x {}", fname, io_log10k.size(), io_z.size(), nk, nz);
    exit(1);
  }

  for (int i=0; i<nk; i++) {
    if (fdiff(cosmology.lnPL[i][nz], io_log10k[i])) [[unlikely]] {
      critical("{}: log10k node {} = {} differs from the linear P(k) "
               "node {}", fname, i, io_log10k[i], cosmology.lnPL[i][nz]);
      exit(1);
    }
  }
  for (int j=0; j<nz; j++) {
    if (fdiff(cosmology.lnPL[nk][j], io_z[j])) [[unlikely]] {
      critical("{}: z node {} = {} differs from the linear P(k) node {}",
               fname, j, io_z[j], cosmology.lnPL[nk][j]);
      exit(1);
    }
  }

  // --- 2. CHANGE DETECTION ---
  int cache_update = 0;
  if (NULL == cosmology.lnPL_cb) {
    cache_update = 1;
  }
  else {
    for (int i=0; i<nk; i++) {
      for (int j=0; j<nz; j++) {
        if (fdiff(cosmology.lnPL_cb[i][j], io_lnP[static_cast<size_t>(i)*nz+j])) {
          cache_update = 1;
          goto jump;
        }
      }
    }
  }

  jump:

  // --- 3. FILL ---
  if (1 == cache_update || 1 == force_cache_update_test) {
    if (NULL == cosmology.lnPL_cb) {
      cosmology.lnPL_cb = (double**) malloc2d(nk, nz);
    }

    // copy with a NaN scan: the min reduction keeps the first bad row
    int invalid_index = INT_MAX;
    #pragma omp parallel for collapse(2) schedule(static) \
        reduction(min:invalid_index)
    for (int i=0; i<nk; i++) {
      for (int j=0; j<nz; j++) {
        if (std::isnan(io_lnP[static_cast<size_t>(i)*nz+j])) {
          invalid_index = std::min(invalid_index, i);
        }
        cosmology.lnPL_cb[i][j] = io_lnP[static_cast<size_t>(i)*nz+j];
      }
    }

    if (invalid_index != INT_MAX) {
      critical("{}: {} at row {}", fname, interpolation_nonfinite, invalid_index);
      exit(1);
    }
    cosmology.random = RandomNumber::get_instance().get();
  }

  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// Install ln P_nonlin(log10k, z) from Cobaya.
//
// Same machinery as set_linear_power_spectrum, applied to cosmology.lnP /
// lnP_nk / lnP_nz: fdiff change scans, uniform-grid metadata for
// direct indexing (consumed by p_nonlin), NaN scan during
// the parallel fill, and a cosmology.random bump on update.
//
// Validation: the checks of set_linear_power_spectrum (nonempty axes
// shorter than INT_MAX, io_lnP size = nk * nz, finite nodes and values),
// else critical() + exit(1).
//
// Parameters:
//   io_log10k - log10 k grid, k in h/Mpc
//   io_z      - redshift grid
//   io_lnP    - flattened ln P_nonlin, io_lnP[i*nz + j] = ln P(k_i, z_j),
//               P in (Mpc/h)^3
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void set_non_linear_power_spectrum(
    std::span<const double> io_log10k,
    std::span<const double> io_z,
    std::span<const double> io_lnP
  )
{
  static constexpr std::string_view fname = "set_non_linear_power_spectrum"sv;
  debug("{}: {}", fname, errbegins);
  if (io_z.size() == 0 || io_log10k.size() == 0 ||
      io_z.size() > static_cast<size_t>(INT_MAX - 1) ||
      io_log10k.size() > static_cast<size_t>(INT_MAX - 1) ||
      io_log10k.size() > SIZE_MAX / io_z.size() ||
      io_z.size() * io_log10k.size() != io_lnP.size()) [[unlikely]] {
    critical("{}: invalid power grid dimensions or data length", fname);
    exit(1);
  }

  const auto is_finite = [](double value) {
    return std::isfinite(value);
  };
  const bool valid_grid =
      std::all_of(io_log10k.begin(), io_log10k.end(), is_finite) &&
      std::all_of(io_z.begin(), io_z.end(), is_finite);
  if (!valid_grid ||
      !std::all_of(io_lnP.begin(), io_lnP.end(), is_finite)) [[unlikely]] {
    critical("{}: power grid and values must be finite", fname);
    exit(1);
  }

  // Change detection, as in set_linear_power_spectrum: sizes, values,
  // then the two axes.
  int cache_update = 0;
  if (cosmology.lnP_nk != static_cast<int>(io_log10k.size()) ||
      cosmology.lnP_nz != static_cast<int>(io_z.size()) ||
      NULL == cosmology.lnP) {
    cache_update = 1;
  }
  else
  {
    for (int i=0; i<cosmology.lnP_nk; i++) {
      for (int j=0; j<cosmology.lnP_nz; j++) {
        if (fdiff(cosmology.lnP[i][j], io_lnP[static_cast<size_t>(i)*cosmology.lnP_nz+j])) {
          cache_update = 1;
          goto jump;
        }
      }
    }

    for (int i=0; i<cosmology.lnP_nk; i++) {
      if (fdiff(cosmology.lnP[i][cosmology.lnP_nz], io_log10k[i])) {
        cache_update = 1;
        goto jump;
      }
    }
    for (int j=0; j<cosmology.lnP_nz; j++) {
      if (fdiff(cosmology.lnP[cosmology.lnP_nk][j], io_z[j])) {
        cache_update = 1;
        goto jump;
      }
    }
  }

  jump:

  if (1 == cache_update || 1 == force_cache_update_test)
  {
    cosmology.lnP_nk = static_cast<int>(io_log10k.size());
    cosmology.lnP_nz = static_cast<int>(io_z.size());
    // -----------------------------------------------------------------------
    // Validate grid uniformity and precompute direct-index metadata.
    // p_nonlin reads these fields to skip a binary search on log10k and z
    // -----------------------------------------------------------------------
    {
      // log10k axis: required to be a single uniform segment.
      int    s_start[MAX_GRID_SEGMENTS], s_len[MAX_GRID_SEGMENTS];
      double s_xmin[MAX_GRID_SEGMENTS],  s_inv_dx[MAX_GRID_SEGMENTS];
      int nseg = detect_uniform_segments(io_log10k.data(),
                                         cosmology.lnP_nk,
                                         GRID_SEGMENT_TOLERANCE,
                                         MAX_GRID_SEGMENTS,
                                         s_start, s_len, s_xmin, s_inv_dx,
                                         "lnP log10k");
      if (nseg != 1) [[unlikely]] {
        critical("{}: lnP log10k expected single uniform segment, got {}",
                 fname, nseg);
        exit(1);
      }
      cosmology.lnP_log10k_min    = s_xmin[0];
      cosmology.lnP_log10k_inv_dx = s_inv_dx[0];
    }
    {
      // z axis: piecewise-uniform allowed (1..MAX_GRID_SEGMENTS segments).
      cosmology.lnP_z_nseg = detect_uniform_segments(
          io_z.data(), cosmology.lnP_nz, GRID_SEGMENT_TOLERANCE,
          MAX_GRID_SEGMENTS,
          cosmology.lnP_z_seg_start, cosmology.lnP_z_seg_len,
          cosmology.lnP_z_seg_xmin,  cosmology.lnP_z_seg_inv_dx,
          "lnP z");
    }
    if (cosmology.lnP != NULL) {
      free(cosmology.lnP);
    }
    cosmology.lnP = (double**) malloc2d(cosmology.lnP_nk+1,cosmology.lnP_nz+1);

    // Copy the axes and the values in one parallel region (the layout and
    // the nowait reasoning of set_linear_power_spectrum).
    int invalid_index = INT_MAX;
    #pragma omp parallel reduction(min:invalid_index)
    {
      #pragma omp for schedule(static) nowait
      for (int i = 0; i < cosmology.lnP_nk; i++) {
        if (std::isnan(io_log10k[i])) {
          invalid_index = std::min(invalid_index, i);
        }
        cosmology.lnP[i][cosmology.lnP_nz] = io_log10k[i];
      }
      #pragma omp for schedule(static) nowait
      for (int j = 0; j < cosmology.lnP_nz; j++) {
        if (std::isnan(io_z[j])) {
          invalid_index = std::min(invalid_index, j);
        }
        cosmology.lnP[cosmology.lnP_nk][j] = io_z[j];
      }

      #pragma omp for collapse(2) schedule(static) nowait
      for (int i = 0; i < cosmology.lnP_nk; i++) {
        for (int j = 0; j < cosmology.lnP_nz; j++) {
          if (std::isnan(io_lnP[static_cast<size_t>(i)*cosmology.lnP_nz+j])) {
            invalid_index = std::min(invalid_index, i);
          }
          cosmology.lnP[i][j] = io_lnP[static_cast<size_t>(i)*cosmology.lnP_nz+j];
        }
      }
    }

    if (invalid_index != INT_MAX) {
      critical("{}: {} at row {}", fname, interpolation_nonfinite, invalid_index);
      exit(1);
    }
    cosmology.random = RandomNumber::get_instance().get();
  }
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// Rescale the Gaussian variance and inverse-variance grids of cosmo3D.c
// (Ntable.sigma_gauss_nr, sigma_gauss_na and sigma_gauss_ninv).
//
// A boost above 1 multiplies the intervals of each grid by m, the boost
// rounded up to a power of two and capped at 16. A boost at or below 1
// sets each node count to ceil(baseline * boost). Every new count is at
// least 4 (checked_grid_nodes).
//
// Side effects: writes the three Ntable sizes. The baselines are the
// three sizes found at the first call after reset_Ntable_struct advances
// ntable_reset_epoch; later calls of the same setup scale those, so
// repeated boosts never compound.
//
// Validation: accuracy_boost finite and > 0, and every new size in
// [4, INT_MAX]; else critical() + exit(1).
//
// Cache invalidation:
// none here. The project's init_accuracy_boost binding updates
// Ntable.random after all grids are set. That rebuilds these tables.
//
// Parameters:
//   accuracy_boost - positive multiplier (checked here and by
//                    validate_accuracy_boost)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void apply_cosmo3D_accuracy_boost(const double accuracy_boost)
{
  if (!std::isfinite(accuracy_boost) || accuracy_boost <= 0.0) {
    critical("Invalid accuracy boost {}", accuracy_boost);
    exit(1);
  }

  // The Gaussian variance tables of cosmo3D.c are interpolation grids
  // with fixed endpoints (the lnR window, [a_min, 1], and each row's
  // ln sigma_G^2 span), so they refine with the N_a nested-doubling
  // scheme.
  //
  // Node counts (baseline - 1)*m + 1 keep every coarser grid's nodes a
  // subset of every finer grid's, so a boost comparison sees only added
  // resolution, never re-placed nodes.
  // A setup captures these sizes once, before scaling any of them: the
  // first call after reset_Ntable_struct finds a new ntable_reset_epoch.
  // Each of the three sizes keeps its own baseline.
  static uint64_t seen_epoch = 0;
  static int base_nr = 0;    // sigma_gauss_nr: ln R nodes
  static int base_na = 0;    // sigma_gauss_na: scale-factor rows
  static int base_ninv = 0;  // sigma_gauss_ninv: inverse nodes per row
  if (seen_epoch != ntable_reset_epoch) {
    base_nr = Ntable.sigma_gauss_nr;
    base_na = Ntable.sigma_gauss_na;
    base_ninv = Ntable.sigma_gauss_ninv;
    seen_epoch = ntable_reset_epoch;
  }

  // nested doubling above 1; plain scaling of the node counts below
  if (accuracy_boost > 1.0) {
    const int m = static_cast<int>(
      std::fmin(std::pow(2.0, std::ceil(std::log2(accuracy_boost))), 16.0));
    Ntable.sigma_gauss_nr =
        checked_grid_nodes((base_nr - 1.0)*m + 1.0, 4);
    Ntable.sigma_gauss_na =
        checked_grid_nodes((base_na - 1.0)*m + 1.0, 4);
    Ntable.sigma_gauss_ninv =
        checked_grid_nodes((base_ninv - 1.0)*m + 1.0, 4);
  }
  else {
    Ntable.sigma_gauss_nr =
        checked_grid_nodes(base_nr*accuracy_boost, 4);
    Ntable.sigma_gauss_na =
        checked_grid_nodes(base_na*accuracy_boost, 4);
    Ntable.sigma_gauss_ninv =
        checked_grid_nodes(base_ninv*accuracy_boost, 4);
  }
}

} // namespace cosmolike_interface
