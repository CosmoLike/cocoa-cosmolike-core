#include "physics_grid_3pcf.h"
#include <climits>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <vector>
#include <spdlog/spdlog.h>
#include "physics_wrapper.hpp"

namespace cosmolike_interface {

// ---------------------------------------------------------------------------
// physics_wrapper.cpp: the notebook route to the 3PCF physics model.
// The notebook adapter receives private Armadillo arrays. Armadillo is
// column-major: it stores each column contiguously, so the first (row)
// index runs fastest in memory. The C model reads row-major tables,
// where the last index runs fastest.
//
// The loops here copy between those layouts; they neither evaluate a
// physical kernel nor choose an integration rule. physics_3pcf.h and
// physics_grid_3pcf.h hold the physics these calls reach, and
// physics_wrapper.hpp defines the terms IA, TATT, NLA and DMO.
// ---------------------------------------------------------------------------


// The C model copies the tables it needs during construction.
physics_owner_3pcf::physics_owner_3pcf(
  // validated arrays and scalars copied into this owner
  const physics_input_3pcf& input
)
  : model(physics_create_3pcf(&input), physics_destroy_3pcf)
{
}


// Expose the borrowed C pointer; the owner must outlive every reader.
const physics_model_3pcf* physics_owner_3pcf::get() const
{
  return this->model.get();
}


// Build the table of one ordered source triplet through
// physics_grid_create_3pcf (physics_grid_3pcf.h); maximum_order keeps
// settings.lmax for the multipole readers. A missing model or bins
// pointer leaves grid empty, and the body then stops the process.
physics_grid_owner_3pcf::physics_grid_owner_3pcf(
  // physical model retained while the grid is prepared
  const std::shared_ptr<physics_owner_3pcf>& model,
  // intrinsic-alignment and feedback parameters
  const physics_ia_3pcf& parameters,
  const int* bins, // ordered source-bin labels for the requested correlation
  // physical-grid bounds, node counts and angular cutoffs
  const physics_grid_settings_3pcf& settings
) : grid(model && model->get() && bins
      ? physics_grid_create_3pcf(model->get(), &parameters, bins, &settings)
      : nullptr,
      physics_grid_destroy_3pcf), maximum_order(settings.lmax)
{
  if (!this->grid) {
    spdlog::critical("3pcf physics wrapper: invalid grid model or bins");
    std::exit(1);
  }
  // All physical projections are complete at construction. The table
  // owns its values and remains valid even after the model is released.
}


// Adopt a table the batch factory already built; physics_wrapper.hpp
// explains why lmax travels alongside it.
physics_grid_owner_3pcf::physics_grid_owner_3pcf(
  // prepared C grid whose ownership is transferred here
  physics_grid_3pcf* prepared,
  const int lmax // largest retained Legendre degree L
) : grid(prepared, physics_grid_destroy_3pcf), maximum_order(lmax)
{
}


// Borrow the completed grid while this owner remains alive.
const physics_grid_3pcf* physics_grid_owner_3pcf::get() const
{
  return this->grid.get();
}


// Return the largest Legendre degree stored by this grid.
int physics_grid_owner_3pcf::lmax() const
{
  return this->maximum_order;
}


// ---------------------------------------------------------------------------
// Notebook model factory. It validates the Armadillo tables, repacks
// the two matrices into row-major C storage, and hands the pointers to
// physics_create_3pcf, which copies every physical value into an
// immutable model. physics_3pcf.h defines the table contract and the
// units: k in h/Mpc, chi in Mpc/h, P in (Mpc/h)^3, a redshift grid
// that includes zero.
//
// Parameters:
//   documented argument by argument in physics_wrapper.hpp
//
// Returns:
//   shared owner of the C model; Python keeps it alive
// ---------------------------------------------------------------------------
std::shared_ptr<physics_owner_3pcf> physics_model_cpp_3pcf(
  const arma::Col<double>& k, // wavenumbers in h/Mpc
  const arma::Col<double>& p_linear0, // linear P(k,0), in (Mpc/h)^3
  const arma::Col<double>& z, // redshift coordinates of the supplied values
  const arma::Mat<double>& p_nonlinear, // nonlinear P [z,k], in (Mpc/h)^3
  const arma::Col<double>& chi, // comoving distances at each z, in Mpc/h
  const arma::Col<double>& dz_dchi, // background Jacobian at each z, in h/Mpc
  const arma::Col<double>& growth, // linear growth D(z), normalized to D(0)=1
  // source densities per unit z, [bin,source node]
  const arma::Mat<double>& sources,
  const double omega_m, // matter density parameter today
  const double omega_de, // compatibility scalar; never read (the
                         // supplied flat background owns the expansion)
  const double w0, // compatibility scalar; never read
  const double wa, // compatibility scalar; never read
  const double ns, // compatibility scalar; never read
  const double sigma8, // compatibility scalar; does not rescale power
  const double los_zmin, // lower redshift end of the line of sight
  const int nlos, // Gauss-Legendre order of the line-of-sight integral
  const int kernel_nz, // number of radial-kernel preparation nodes
  // retain cubic input readers for source comparisons
  const bool source_readers,
  // dense intervals per coarse interval; zero uses default
  const int table_boost,
  // optional redshift axis of the source densities
  const arma::Col<double>& source_z,
  // optional paired hydro/DMO power and bispectrum responses
  const physics_feedback_tables_cpp_3pcf* feedback,
  // optional W(ell) samples at integer multipoles
  const arma::Col<double>* pixel_window,
  // absolute matter-bispectrum table; required (nullptr aborts in C)
  const physics_baseline_table_cpp_3pcf* baseline,
  // exact matter fraction on z; required (nullptr aborts in C)
  const arma::Col<double>* omega_m_z,
  // compatibility snapshots; validated, never read by the C model
  const physics_variance_tables_cpp_3pcf* variance,
  const arma::Col<double>* omega_m_redshift // optional fraction axis
)
{
  const arma::uword nsource = source_z.n_elem ? source_z.n_elem : z.n_elem;

  // One chained size check: cubic preparation needs at least four k
  // nodes, four z nodes and four source-coordinate nodes; the line of
  // sight needs a rule of order at least two; at least one source bin
  // must exist; every count must fit the C int fields of
  // physics_input_3pcf.
  if (!(4 <= k.n_elem && INT_MAX >= k.n_elem
        && 4 <= z.n_elem && INT_MAX >= z.n_elem
        && 0 < sources.n_rows && INT_MAX >= sources.n_rows
        && 2 <= nlos
        && 4 <= nsource && INT_MAX >= nsource)) {
    spdlog::critical("3pcf physics wrapper: invalid model dimensions");
    std::exit(1);
  }

  // Cross-table shapes of physics_input_3pcf (physics_3pcf.h), in one
  // chained check:
  //   p_linear0 [nk], p_nonlinear [nz,nk];
  //   chi, dz_dchi and growth [nz];
  //   sources [nbin,nsource], one density per source-coordinate node.
  if (!(p_linear0.n_elem == k.n_elem
        && p_nonlinear.n_rows == z.n_elem && p_nonlinear.n_cols == k.n_elem
        && chi.n_elem == z.n_elem && dz_dchi.n_elem == z.n_elem
        && growth.n_elem == z.n_elem && sources.n_cols == nsource)) {
    spdlog::critical("3pcf physics wrapper: model table shapes disagree");
    std::exit(1);
  }

  // Repack both matrices for C. Armadillo stores them column-major
  // (row index fastest); the C model reads row-major tables (last
  // index fastest), so each loop writes one row at a time.
  arma::Col<double> nonlinear(p_nonlinear.n_elem);
  arma::Col<double> source(sources.n_elem);

  // nonlinear[row*nk + column] lays P(z,k) out with k running fastest
  for (arma::uword row=0; row<p_nonlinear.n_rows; row++) {
    for (arma::uword column=0; column<p_nonlinear.n_cols; column++) {
      nonlinear[row*p_nonlinear.n_cols + column] = p_nonlinear(row, column);
    }
  }

  // source[row*nsource + column] puts the source coordinate fastest
  for (arma::uword row=0; row<sources.n_rows; row++) {
    for (arma::uword column=0; column<sources.n_cols; column++) {
      source[row*sources.n_cols + column] = sources(row, column);
    }
  }

  // Fill the C input struct: sizes and preparation controls first.
  physics_input_3pcf input = {};
  input.nk = static_cast<int>(k.n_elem);
  input.nz = static_cast<int>(z.n_elem);
  input.nbin = static_cast<int>(sources.n_rows);
  input.nlos = nlos;
  input.kernel_nz = kernel_nz;
  input.source_readers = source_readers ? 1 : 0;
  input.table_boost = table_boost;

  // Table pointers: the vectors as they arrive, the two matrices as
  // their row-major repacks above. physics_create_3pcf copies every
  // table before it returns.
  input.k = k.memptr();
  input.p_linear0 = p_linear0.memptr();
  input.z = z.memptr();
  input.p_nonlinear = nonlinear.memptr();
  input.chi = chi.memptr();
  input.dz_dchi = dz_dchi.memptr();
  input.growth = growth.memptr();
  input.sources = source.memptr();
  if (source_z.n_elem) {
    input.nsource = static_cast<int>(source_z.n_elem);
    input.source_z = source_z.memptr();
  }

  // Scalars. omega_m sets the lensing-kernel and IA amplitudes; the
  // five compatibility scalars travel along unread.
  input.los_zmin = los_zmin;
  input.omega_m = omega_m;
  input.omega_de = omega_de;
  input.w0 = w0;
  input.wa = wa;
  input.ns = ns;
  input.sigma8 = sigma8;

  // Compatibility smoothing snapshots (physics_wrapper.hpp): the four
  // arrays must share one anchor count of at least four. The adapter
  // validates them; the C model never reads them.
  if (nullptr != variance) {
    const arma::uword count = variance->z.n_elem;
    if (4 > count
        || INT_MAX < count
        || count != variance->rnl.n_elem
        || count != variance->neff.n_elem
        || count != variance->sigma8.n_elem) {
      spdlog::critical("3pcf physics wrapper: variance arrays must have "
        "one common anchor count of at least four");
      std::exit(1);
    }
  }

  feedback_input_3pcf response = {};
  if (nullptr != feedback) {
    // The four axis counts must fit the C int fields before any size_t
    // arithmetic uses them.
    if (!(INT_MAX >= feedback->z.n_elem
          && INT_MAX >= feedback->logk.n_elem
          && INT_MAX >= feedback->logu.n_elem
          && INT_MAX >= feedback->v.n_elem)) {
      spdlog::critical("3pcf physics wrapper: feedback axis sizes exceed C "
        "integer storage");
      std::exit(1);
    }

    const size_t nz = feedback->z.n_elem;
    const size_t nk = feedback->logk.n_elem;
    const size_t nu = feedback->logu.n_elem;
    const size_t nv = feedback->v.n_elem;

    // Feedback table checks, in one chained condition:
    //   - at least four nodes per axis, for cubic preparation;
    //   - division guards: no product of axis counts wraps SIZE_MAX;
    //   - each flattened table matches its axis product exactly.
    if (!(4 <= nz && 4 <= nk && 4 <= nu && 4 <= nv
          && nz <= SIZE_MAX/nk && nz*nk <= SIZE_MAX/nu
          && nz*nk*nu <= SIZE_MAX/nv
          && feedback->log_power.n_elem == nz*nk
          && feedback->log_bispectrum.n_elem == nz*nk*nu*nv)) {
      spdlog::critical("3pcf physics wrapper: flattened paired feedback "
        "arrays disagree with their axes");
      std::exit(1);
    }

    response.nz = static_cast<int>(nz);
    response.nk = static_cast<int>(nk);
    response.nu = static_cast<int>(nu);
    response.nv = static_cast<int>(nv);
    response.z = feedback->z.memptr();
    response.logk = feedback->logk.memptr();
    response.logu = feedback->logu.memptr();
    response.v = feedback->v.memptr();
    response.log_power = feedback->log_power.memptr();
    response.log_bispectrum = feedback->log_bispectrum.memptr();
    response.boost = feedback->boost;
    response.clamp = feedback->clamp;
    input.feedback = &response;
  }

  if (nullptr != pixel_window) {
    // The window reader interpolates linearly between integer
    // multipoles, so it needs at least two samples.
    if (!(2 <= pixel_window->n_elem
          && INT_MAX >= pixel_window->n_elem && pixel_window->is_finite())) {
      spdlog::critical("3pcf physics wrapper: pixel window requires a "
        "finite vector with at least two samples");
      std::exit(1);
    }
    input.nwindow = static_cast<int>(pixel_window->n_elem);
    input.window = pixel_window->memptr();
  }

  // omega_m_z holds Omega_m(z) (physics_3pcf.h). It lives on the
  // background z grid unless omega_m_redshift supplies its own axis;
  // an axis that arrives without its fraction is refused.
  if (nullptr != omega_m_redshift && nullptr == omega_m_z) {
    throw std::invalid_argument("omega_m_redshift requires omega_m_z");
  }
  if (nullptr != omega_m_z) {
    const arma::uword count = omega_m_redshift
      ? omega_m_redshift->n_elem : z.n_elem;
    if (count != omega_m_z->n_elem || INT_MAX < count) {
      throw std::invalid_argument("Omega_m(z) must match its redshift axis");
    }
    input.omega_m_z = omega_m_z->memptr();
    if (nullptr != omega_m_redshift) {
      input.nomega = static_cast<int>(count);
      input.omega_m_redshift = omega_m_redshift->memptr();
    }
  }

  // The supplied absolute matter bispectrum (physics_3pcf.h defines
  // the table and its units) requires Omega_m(z), because the C side
  // reconstructs no background of its own. Its table checks:
  //   - at least four nodes per axis, for natural cubic preparation;
  //   - the running product of the axis counts stays within INT_MAX
  //     at each step, so the flattened size fits the C int fields.
  baseline_input_3pcf supplied = {};
  if (nullptr != baseline) {
    if (!(nullptr != omega_m_z)) {
      spdlog::critical(
        "3pcf: supplied B needs Omega_m(z)");
      std::exit(1);
    }

    // Axis checks, with the running product for the table-size check.
    const size_t counts[4] = {baseline->z.n_elem, baseline->logk.n_elem,
      baseline->logu.n_elem, baseline->v.n_elem};
    size_t size = 1;
    for (int axis=0; 4 > axis; axis++) {
      if (!(4 <= counts[axis])) {
        spdlog::critical(
          "3pcf: B axes need four nodes");
        std::exit(1);
      }
      if (!(counts[axis] <= INT_MAX/size)) {
        spdlog::critical(
          "3pcf: B dimensions exceed C storage");
        std::exit(1);
      }
      size *= counts[axis];
    }

    if (!(size == baseline->log_bispectrum.n_elem)) {
      spdlog::critical(
        "3pcf: B table size disagrees with axes");
      std::exit(1);
    }

    // Lend the Armadillo storage to the C input; physics_create_3pcf copies it.
    supplied.nz = static_cast<int>(counts[0]);
    supplied.nk = static_cast<int>(counts[1]);
    supplied.nu = static_cast<int>(counts[2]);
    supplied.nv = static_cast<int>(counts[3]);
    supplied.z = baseline->z.memptr();
    supplied.logk = baseline->logk.memptr();
    supplied.logu = baseline->logu.memptr();
    supplied.v = baseline->v.memptr();
    supplied.log_bispectrum = baseline->log_bispectrum.memptr();
    supplied.boost = baseline->boost;
    supplied.clamp = baseline->clamp;
    input.baseline = &supplied;
  }

  return std::make_shared<physics_owner_3pcf>(input);
}


// ---------------------------------------------------------------------------
// Notebook point evaluator: the Armadillo twin of the production
// dispatch points_physics in physics_interface.cpp. One integer
// selects the C function of physics_3pcf.h:
//
//   0 - matter bispectrum
//   1 - the nineteen IA bispectra
//   2 - projected bispectrum; three source bins replace the redshifts
//   3 - the nineteen IA bispectra for triangles of one common shape
//   4 - baryon-feedback bispectrum response
//
// This route stays serial on purpose, while the production route
// parallelizes over triangles: the notebook adapter serves interactive
// exploration, where a plain serial loop is worth more than speed.
//
// Parameters:
//   documented argument by argument in physics_wrapper.hpp
//
// Returns:
//   [point,ncomponent] matrix (ncomponent = 19 for operations 1 and 3,
//   else 1), checked finite
// ---------------------------------------------------------------------------
arma::Mat<double> physics_points_cpp_3pcf(
  const physics_owner_3pcf& owner, // owner of the immutable physical model
  // triangles [point,3], in h/Mpc or angular multipoles
  const arma::Mat<double>& sides,
  // redshift for each physical query; empty after projection
  const arma::Col<double>& redshifts,
  // ordered source-bin labels for the requested correlation
  const arma::Col<int>& bins,
  // intrinsic-alignment and feedback parameters
  const physics_ia_3pcf& parameters,
  // 0=matter, 1=IA, 2=projected, 3=shared-shape IA, 4=response
  const int operation,
  const int component, // matter term (0 supplied B, 1 tree) or
                       // projected split, selected by operation
  // omit the linear-alignment baseline from IA outputs
  const bool remove_alignment
)
{
  if (!(0 < sides.n_rows && INT_MAX >= sides.n_rows
        && 3 == sides.n_cols)) {
    spdlog::critical("3pcf physics wrapper: sides must have shape [point,3]");
    std::exit(1);
  }
  // NaN or infinity in a side or a redshift would reach every C reader.
  if (!sides.is_finite() || !redshifts.is_finite()) {
    spdlog::critical("3pcf physics wrapper: nonfinite point input");
    std::exit(1);
  }
  if (!(0 <= operation && 4 >= operation)) {
    spdlog::critical("3pcf physics wrapper: unknown point operation");
    std::exit(1);
  }
  if (!(2 == operation ? 3 == bins.n_elem
        : redshifts.n_elem == sides.n_rows)) {
    spdlog::critical("3pcf physics wrapper: point query shapes disagree");
    std::exit(1);
  }

  // Operations 1 and 3 fill nineteen columns, the density/E/B leg
  // order of physics_ia_bispectra_3pcf (physics_3pcf.h); the others
  // fill one.
  const int ncomponent = 1 == operation || 3 == operation ? 19 : 1;
  arma::Mat<double> result(sides.n_rows, ncomponent);

  if (3 == operation) {
    // physics_ia_same_shape_3pcf takes every triangle in one C call,
    // so the adapter packs the sides into C layout first and unpacks
    // the results after the call returns.
    arma::Col<double> triangles(sides.n_elem);
    arma::Col<double> values(sides.n_rows*19); // [point,19], row-major

    // pack: Armadillo [point,3] column-major (point index fastest) to
    // C row-major, where the leg index runs fastest
    for (arma::uword point=0; point<sides.n_rows; point++) {
      for (arma::uword leg=0; 3 > leg; leg++) {
        triangles[point*3 + leg] = sides(point, leg);
      }
    }

    physics_ia_same_shape_3pcf(owner.get(), &parameters,
      static_cast<int>(sides.n_rows), triangles.memptr(), redshifts.memptr(),
      remove_alignment ? 1 : 0, values.memptr());

    // unpack: C row-major [point,19] back into the Armadillo matrix
    for (arma::uword point=0; point<sides.n_rows; point++) {
      for (int term=0; term<19; term++) {
        result(point, term) = values[point*19 + term];
      }
    }

    if (!(result.is_finite())) {
      spdlog::critical("3pcf physics wrapper: nonfinite common-shape IA");
      std::exit(1);
    }

    return result;
  }

  // One shared projector for operation 2, nullptr otherwise. The
  // unique_ptr calls physics_projector_destroy_3pcf when projection
  // leaves scope, on every exit path.
  std::unique_ptr<physics_projection_3pcf,
    decltype(&physics_projector_destroy_3pcf)> projection(
      2 == operation
        ? physics_projector_create_3pcf(owner.get(), &parameters, bins.memptr())
        : nullptr, physics_projector_destroy_3pcf);

  // Each iteration evaluates one physical triangle through the C
  // function that operation selects and copies its components into one
  // result row. The loop stays serial by design (see the header above).
  for (arma::uword point=0; point<sides.n_rows; point++) {
    double values[19]; // scratch row: up to the nineteen IA entries
    if (0 == operation) { // matter bispectrum
      values[0] = physics_matter_3pcf(owner.get(), sides(point, 0),
        sides(point, 1), sides(point, 2), redshifts(point), component,
        parameters.fb);
    } else if (1 == operation) { // nineteen IA bispectra
      physics_ia_bispectra_3pcf(owner.get(), &parameters, sides(point, 0),
        sides(point, 1), sides(point, 2), redshifts(point),
        remove_alignment ? 1 : 0, values);
    } else if (4 == operation) { // feedback bispectrum response
      const double triangle[3] = {sides(point, 0), sides(point, 1),
        sides(point, 2)};
      values[0] = physics_feedback_bispectrum_3pcf(owner.get(), triangle,
        redshifts(point), parameters.feedback_amplitude);
    } else { // operation 2: projection through the shared projector
      values[0] = physics_projected_3pcf(projection.get(), sides(point, 0),
        sides(point, 1), sides(point, 2), component);
    }

    // Copy the components into the result row. A nonfinite value stops
    // the run here, next to the triangle that produced it.
    for (int index=0; index<ncomponent; index++) {
      if (!(std::isfinite(values[index]))) {
        spdlog::critical("3pcf physics wrapper: physical model returned a "
          "nonfinite value");
        std::exit(1);
      }
      result(point, index) = values[index];
    }
  }

  return result;
}


// ---------------------------------------------------------------------------
// Paired power response at each (k, z) pair, scaled by the shared
// amplitude; physics_feedback_power_3pcf in physics_3pcf.h holds the
// physics. The value is the dimensionless multiplicative ratio that
// takes the DMO (dark-matter-only) power to the feedback power, so an
// amplitude of zero returns 1, not the power spectrum itself.
//
// Parameters:
//   k, z      - equal-length wavenumber and redshift arrays
//   amplitude - shared log-response amplitude
//
// Returns:
//   [n] positive power-response ratios (multiply the DMO power by them)
// ---------------------------------------------------------------------------
arma::Col<double> physics_feedback_power_cpp_3pcf(
  const physics_owner_3pcf& owner, // owner of the immutable physical model
  const arma::Col<double>& k, // wavenumbers in h/Mpc
  const arma::Col<double>& z, // evaluation redshift of each entry of k
  const double amplitude // shared logarithmic feedback response; zero is DMO
)
{
  if (!(k.n_elem == z.n_elem && 0 < k.n_elem
        && k.is_finite() && z.is_finite())) {
    spdlog::critical("3pcf physics wrapper: power response axes disagree");
    std::exit(1);
  }

  arma::Col<double> result(k.n_elem);
  for (arma::uword index=0; index<k.n_elem; index++) {
    result[index] = physics_feedback_power_3pcf(owner.get(), k[index],
      z[index], amplitude);
  }
  if (!(result.is_finite())) {
    spdlog::critical("3pcf physics wrapper: power response is not finite");
    std::exit(1);
  }

  return result;
}


// ---------------------------------------------------------------------------
// Notebook twin of multipoles_physics: physics_multipoles_3pcf
// (physics_3pcf.h) evaluates the Legendre multipoles b_L(ell1,ell2)
// of the projected bispectrum; this wrapper sizes the C buffer and
// unpacks it into an Armadillo cube.
//
// Parameters:
//   documented argument by argument in physics_wrapper.hpp
//
// Returns:
//   cube [lmax+1,nell,nell], checked finite entry by entry
// ---------------------------------------------------------------------------
arma::Cube<double> physics_multipoles_cpp_3pcf(
  const physics_owner_3pcf& owner, // owner of the immutable physical model
  const arma::Col<double>& ell, // angular-multipole nodes
  // ordered source-bin labels for the requested correlation
  const arma::Col<int>& bins,
  // intrinsic-alignment and feedback parameters
  const physics_ia_3pcf& parameters,
  const int lmax, // largest retained Legendre degree L
  const int nmu, // angular quadrature nodes per Legendre integral
  const int component // 0=total, 1=NLA baseline, 2=residual IA
)
{
  if (!(0 < ell.n_elem && INT_MAX >= ell.n_elem
        && 3 == bins.n_elem && 0 <= lmax && INT_MAX > lmax)) {
    spdlog::critical("3pcf physics wrapper: invalid multipole dimensions");
    std::exit(1);
  }

  const size_t nell = ell.n_elem;

  // Guard each product before the [lmax+1,nell,nell] allocation:
  // nell*nell, then (lmax+1) times it, then the byte count against
  // SIZE_MAX/sizeof(double) for the Armadillo buffer. (The production
  // twin bounds the same count by NumPy's signed ssize_t instead.)
  if (!(nell <= SIZE_MAX/nell
        && static_cast<size_t>(lmax + 1) <= SIZE_MAX/(nell*nell)
        && static_cast<size_t>(lmax + 1)*nell*nell
        <= SIZE_MAX/sizeof(double))) {
    spdlog::critical("3pcf physics wrapper: multipole allocation size "
      "overflows");
    std::exit(1);
  }

  arma::Col<double> buffer(static_cast<size_t>(lmax + 1)*nell*nell);

  physics_multipoles_3pcf(owner.get(), &parameters, bins.memptr(),
                          static_cast<int>(nell), ell.memptr(), lmax, nmu,
                          component, buffer.memptr());

  // The C buffer is row-major [L,ell1,ell2] with ell2 running fastest;
  // the Armadillo cube is column-major inside each slice. The loop
  // places each value one at a time and checks it finite on the way.
  arma::Cube<double> result(lmax + 1, nell, nell);
  for (int order=0; order<=lmax; order++) {
    for (size_t first=0; first<nell; first++) {
      for (size_t second=0; second<nell; second++) {
        const double value = buffer[(static_cast<size_t>(order)*nell
          + first)*nell + second];
        if (!(std::isfinite(value))) {
          spdlog::critical("3pcf physics wrapper: multipole returned a "
            "nonfinite value");
          std::exit(1);
        }
        result(order, first, second) = value;
      }
    }
  }

  return result;
}


// ---------------------------------------------------------------------------
// Notebook twin of aperture_full_physics: physics_aperture_full_3pcf
// (physics_3pcf.h) evaluates the third-order aperture statistic by
// direct (ell, phi) quadrature. This wrapper packs the radii into C
// order and returns one value per filter-radius triple.
//
// Parameters:
//   documented argument by argument in physics_wrapper.hpp; phi, dphi
//   and the filter radii are in radians
//
// Returns:
//   [nfilter] aperture means, checked finite
// ---------------------------------------------------------------------------
arma::Col<double> physics_aperture_full_cpp_3pcf(
  const physics_owner_3pcf& owner, // owner of the immutable physical model
  const arma::Col<double>& ell, // angular-multipole nodes
  const arma::Col<double>& dell, // weights for integration over ell
  const arma::Col<double>& phi, // triangle opening-angle nodes, in radians
  // opening-angle integration weights, in radians
  const arma::Col<double>& dphi,
  const arma::Mat<double>& filters, // aperture radii [filter,3], in radians
  // ordered source-bin labels for the requested correlation
  const arma::Col<int>& bins,
  // intrinsic-alignment and feedback parameters
  const physics_ia_3pcf& parameters
)
{
  if (!(0 < ell.n_elem && INT_MAX >= ell.n_elem
        && 0 < phi.n_elem && INT_MAX >= phi.n_elem
        && 0 < filters.n_rows && INT_MAX >= filters.n_rows
        && 3 == filters.n_cols && 3 == bins.n_elem
        && dell.n_elem == ell.n_elem && dphi.n_elem == phi.n_elem)) {
    spdlog::critical("3pcf physics wrapper: full-aperture input shapes "
      "disagree");
    std::exit(1);
  }

  // pack the radii: Armadillo [nfilter,3] column-major to the C
  // row-major layout, where the leg index runs fastest
  arma::Col<double> radii(filters.n_elem);
  for (arma::uword filter=0; filter<filters.n_rows; filter++) {
    for (arma::uword leg=0; 3 > leg; leg++) {
      radii[filter*3 + leg] = filters(filter, leg);
    }
  }

  arma::Col<double> result(filters.n_rows);
  physics_aperture_full_3pcf(owner.get(), &parameters, bins.memptr(),
    static_cast<int>(ell.n_elem), ell.memptr(), dell.memptr(),
    static_cast<int>(phi.n_elem), phi.memptr(), dphi.memptr(),
    static_cast<int>(filters.n_rows), radii.memptr(), result.memptr());

  if (!(result.is_finite())) {
    spdlog::critical("3pcf physics wrapper: nonfinite full-aperture mean");
    std::exit(1);
  }

  return result;
}


// ---------------------------------------------------------------------------
// Notebook twin of projected_grid_physics: one serial read of the
// prepared table (physics_grid_projected_3pcf in physics_grid_3pcf.h)
// per row of multipole triangles.
//
// Parameters:
//   sides     - [point,3] angular Fourier triangles
//   component - total=0, NLA baseline=1, residual IA=2
//
// Returns:
//   [point] interpolated values, checked finite
// ---------------------------------------------------------------------------
arma::Col<double> physics_grid_projected_cpp_3pcf(
  // owner of the immutable projected-bispectrum grid
  const physics_grid_owner_3pcf& owner,
  const arma::Mat<double>& sides, // multipole triangles [point,3]
  const int component // 0=total, 1=NLA baseline, 2=residual IA
)
{
  if (!(0 < sides.n_rows && INT_MAX >= sides.n_rows
        && 3 == sides.n_cols && sides.is_finite())) {
    spdlog::critical("3pcf physics wrapper: invalid grid-query sides");
    std::exit(1);
  }

  arma::Col<double> result(sides.n_rows);
  for (arma::uword row=0; row<sides.n_rows; row++) {
    result(row) = physics_grid_projected_3pcf(owner.get(), sides(row, 0),
      sides(row, 1), sides(row, 2), component);
  }

  if (!(result.is_finite())) {
    spdlog::critical("3pcf physics wrapper: nonfinite interpolated bispectrum");
    std::exit(1);
  }

  return result;
}


// ---------------------------------------------------------------------------
// Interpolated Legendre multipoles b_L from the prepared grid table;
// the owner carries the Legendre cutoff the table was built with.
//
// Parameters:
//   ell       - Fourier sides of the b_L output grid
//   component - total=0, NLA baseline=1, residual IA=2
//
// Returns:
//   cube [lmax+1,nell,nell], checked finite
// ---------------------------------------------------------------------------
arma::Cube<double> physics_grid_multipoles_cpp_3pcf(
  // owner of the immutable projected-bispectrum grid
  const physics_grid_owner_3pcf& owner,
  const arma::Col<double>& ell, // angular-multipole nodes
  const int component // 0=total, 1=NLA baseline, 2=residual IA
)
{
  if (!(0 < ell.n_elem && INT_MAX >= ell.n_elem)) {
    spdlog::critical("3pcf physics wrapper: invalid interpolated-multipole "
      "dimensions");
    std::exit(1);
  }

  const size_t count = ell.n_elem;
  const size_t norder = static_cast<size_t>(owner.lmax() + 1);

  if (!(count <= SIZE_MAX/count
        && norder <= SIZE_MAX/(count*count)
        && norder*count*count <= SIZE_MAX/sizeof(double))) {
    spdlog::critical("3pcf physics wrapper: interpolated-multipole "
      "allocation overflows");
    std::exit(1);
  }

  arma::Col<double> packed(norder*count*count);

  physics_grid_multipoles_3pcf(owner.get(), static_cast<int>(count),
    ell.memptr(), component, packed.memptr());

  // The C buffer is row-major [L,ell1,ell2] with ell2 running fastest;
  // the loop places each value into the column-major Armadillo cube.
  arma::Cube<double> result(norder, count, count);
  for (size_t order=0; order<norder; order++) {
    for (size_t first=0; first<count; first++) {
      for (size_t second=0; second<count; second++) {
        result(order, first, second) = packed[(order*count + first)*count
          + second];
      }
    }
  }

  if (!(result.is_finite())) {
    spdlog::critical("3pcf physics wrapper: nonfinite interpolated multipole");
    std::exit(1);
  }

  return result;
}


// ---------------------------------------------------------------------------
// Batch projection-grid factory: one prepared table per ordered source
// triplet. physics_grid_create_many_3pcf shares the triangle and
// redshift preparation across the whole batch, which is why building
// many tables together beats building them one by one.
//
// Parameters:
//   bins - [ntriplet,3] ordered source triplets; parameters and
//          settings apply to every table
//
// Returns:
//   one shared owner per triplet, in the input row order
// ---------------------------------------------------------------------------
std::vector<std::shared_ptr<physics_grid_owner_3pcf>>
physics_grids_cpp_3pcf(
  const physics_owner_3pcf& owner, // owner of the immutable physical model
  // ordered source-bin labels for the requested correlation
  const arma::Mat<int>& bins,
  // intrinsic-alignment and feedback parameters
  const physics_ia_3pcf& parameters,
  // physical-grid bounds, node counts and angular cutoffs
  const physics_grid_settings_3pcf& settings
)
{
  if (!(0 < bins.n_rows && INT_MAX >= bins.n_rows
        && 3 == bins.n_cols)) {
    spdlog::critical("3pcf physics wrapper: batch bins must have shape "
      "[ntriplet,3]");
    std::exit(1);
  }

  // pack the triplets: Armadillo [ntriplet,3] column-major to the C
  // row-major layout, where the leg index runs fastest
  arma::Col<int> ordered(bins.n_elem);
  for (arma::uword row=0; row<bins.n_rows; row++) {
    for (arma::uword leg=0; 3 > leg; leg++) {
      ordered[row*3 + leg] = bins(row, leg);
    }
  }

  // owned holds one unique_ptr per table (deleter physics_grid_destroy_3pcf),
  // so a throw before the hand-off below frees every table of the batch.
  std::vector<physics_grid_3pcf*> prepared(bins.n_rows, nullptr);
  using grid_handle = std::unique_ptr<physics_grid_3pcf,
    decltype(&physics_grid_destroy_3pcf)>;
  std::vector<grid_handle> owned;
  owned.reserve(prepared.size());
  for (size_t index=0; index<prepared.size(); index++) {
    // Reserve owners first: later reset cannot allocate or leak.
    owned.emplace_back(nullptr, physics_grid_destroy_3pcf);
  }
  physics_grid_create_many_3pcf(owner.get(), &parameters,
    static_cast<int>(bins.n_rows), ordered.memptr(), &settings,
    prepared.data());
  for (size_t index=0; index<prepared.size(); index++) {
    owned[index].reset(prepared[index]);
  }

  // Each shared owner adopts its table first; release() then drops the
  // handle's claim without destroying the table.
  std::vector<std::shared_ptr<physics_grid_owner_3pcf>> result;
  result.reserve(bins.n_rows);
  for (auto& table : owned) {
    std::shared_ptr<physics_grid_owner_3pcf> table_owner =
        std::make_shared<physics_grid_owner_3pcf>(table.get(),
      settings.lmax);
    table.release();
    result.push_back(table_owner);
  }

  return result;
}


// ---------------------------------------------------------------------------
// Aperture statistic from the prepared grid table: the same (ell, phi)
// quadrature as the direct route, reading interpolated values instead
// of line-of-sight projections.
//
// Parameters:
//   documented argument by argument in physics_wrapper.hpp; phi, dphi
//   and the filter radii are in radians
//
// Returns:
//   [nfilter] aperture means, checked finite
// ---------------------------------------------------------------------------
arma::Col<double> physics_grid_aperture_cpp_3pcf(
  // owner of the immutable projected-bispectrum grid
  const physics_grid_owner_3pcf& owner,
  const arma::Col<double>& ell, // angular-multipole nodes
  const arma::Col<double>& dell, // weights for integration over ell
  const arma::Col<double>& phi, // triangle opening-angle nodes, in radians
  // opening-angle integration weights, in radians
  const arma::Col<double>& dphi,
  const arma::Mat<double>& filters // aperture radii [filter,3], in radians
)
{
  // One chained check: both quadrature node arrays must be nonempty and
  // fit the C int counts; each filter row holds three radii; each
  // weight array matches its node array.
  if (!(0 < ell.n_elem && INT_MAX >= ell.n_elem
        && 0 < phi.n_elem && INT_MAX >= phi.n_elem
        && 0 < filters.n_rows && INT_MAX >= filters.n_rows
        && 3 == filters.n_cols && dell.n_elem == ell.n_elem
        && dphi.n_elem == phi.n_elem)) {
    spdlog::critical("3pcf physics wrapper: grid aperture input shapes "
      "disagree");
    std::exit(1);
  }

  // pack the radii: Armadillo [nfilter,3] column-major to the C
  // row-major layout, where the leg index runs fastest
  arma::Col<double> radii(filters.n_elem);
  for (arma::uword filter=0; filter<filters.n_rows; filter++) {
    for (arma::uword leg=0; 3 > leg; leg++) {
      radii[filter*3 + leg] = filters(filter, leg);
    }
  }

  arma::Col<double> result(filters.n_rows);
  physics_grid_aperture_full_3pcf(owner.get(), static_cast<int>(ell.n_elem),
    ell.memptr(), dell.memptr(), static_cast<int>(phi.n_elem), phi.memptr(),
    dphi.memptr(), static_cast<int>(filters.n_rows), radii.memptr(),
    result.memptr());

  if (!(result.is_finite())) {
    spdlog::critical("3pcf physics wrapper: nonfinite grid aperture mean");
    std::exit(1);
  }

  return result;
}


// ---------------------------------------------------------------------------
// Shear power spectrum C_ell with NLA kernels for one source-bin pair,
// through physics_nla_power_batch_3pcf; no TATT loop integrals enter
// this diagnostic.
//
// Parameters:
//   ell  - output multipoles of the shear C_ell
//   bins - [2] source bins of the power spectrum
//
// Returns:
//   [nell] C_ell values, checked finite
// ---------------------------------------------------------------------------
arma::Col<double> physics_nla_power_cpp_3pcf(
  const physics_owner_3pcf& owner, // owner of the immutable physical model
  const arma::Col<double>& ell, // angular-multipole nodes
  // ordered source-bin labels for the requested correlation
  const arma::Col<int>& bins,
  // intrinsic-alignment and feedback parameters
  const physics_ia_3pcf& parameters
)
{
  if (!(0 < ell.n_elem && INT_MAX >= ell.n_elem
        && ell.is_finite() && 2 == bins.n_elem)) {
    spdlog::critical("3pcf physics wrapper: invalid NLA power arrays");
    std::exit(1);
  }

  arma::Col<double> result(ell.n_elem);
  physics_nla_power_batch_3pcf(owner.get(), &parameters, bins[0], bins[1],
    static_cast<int>(ell.n_elem), ell.memptr(), result.memptr());

  if (!(result.is_finite())) {
    spdlog::critical("3pcf physics wrapper: nonfinite NLA power result");
    std::exit(1);
  }

  return result;
}

}
