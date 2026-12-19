#include "cosmolike/generic_interface.hpp"
#include "likelihood_interface.hpp"
#include "cosmolike/pk_1loop/rept.h"
#include <cmath>
#include <stdexcept>
#include <utility>

namespace cosmolike_interface
{

void IPk::set_data(
    const arma::vec& data,       // observed power-spectrum data vector
    const arma::mat& window,     // survey window matrix mapping theory to data
    const arma::mat& covariance, // observed data covariance matrix
    const arma::vec& k,          // wavenumber [h/Mpc]
    unsigned int nbao            // number of BAO ratios appended to theory
  )
{
  // Window rows label the observed powers and BAO ratios. Its columns
  // label all k nodes for each of the three theory multipoles, then BAO.
  if (data.is_empty() || covariance.n_rows != data.n_elem ||
      covariance.n_cols != data.n_elem) {
    throw std::invalid_argument(
      "IPk: covariance must be square with one row per measurement");
  }
  if (window.n_rows != data.n_elem ||
      window.n_cols != 3 * k.n_elem + nbao ||
      nbao > data.n_elem ||
      (k.is_empty() != (nbao == data.n_elem))) {
    throw std::invalid_argument(
      "IPk: incompatible data, window, theory grid and BAO sizes");
  }

  // Values: finite inputs, an increasing positive k grid, and positive
  // variances (the correlation below divides by every sigma_i).
  if (!data.is_finite() || !window.is_finite() ||
      !covariance.is_finite()) {
    throw std::invalid_argument(
      "IPk: non-finite measurement, window or covariance");
  }
  if (!k.is_finite() || arma::any(k <= 0.0) ||
      !k.is_sorted("strictascend")) {
    throw std::invalid_argument(
      "IPk: k must be positive, finite and strictly increasing");
  }
  if (arma::any(covariance.diag() <= 0.0)) {
    throw std::invalid_argument(
      "IPk: every measured quantity needs a positive variance");
  }

  // P0 and P2 have power-spectrum units, and the BAO dilation parameters
  // are dimensionless. Factor their correlation matrix on a common scale:
  //
  //   corr_ij = C_ij / (sigma_i sigma_j),   sigma_i = sqrt(C_ii).
  //
  // In Armadillo, % is the elementwise (Hadamard) product, and the outer
  // product inv_sigma * inv_sigma^T holds 1/(sigma_i sigma_j).
  set_blas_single_threaded();

  // [[maybe_unused]] (C++17) silences the unused-variable warning: the
  // guard acts only through its constructor and destructor.
  [[maybe_unused]] const ScopedSerialAlgebra serial_algebra;
  IPk next;
  next.inv_sigma_ = 1.0 / arma::sqrt(covariance.diag());
  const arma::mat corr = covariance % (next.inv_sigma_ * next.inv_sigma_.t());
  constexpr double symmetry_tolerance = 1.0e-12;
  constexpr double factor_tolerance = 1.0e-8;
  if (!corr.is_finite()) {
    throw std::invalid_argument(
      "IPk: covariance must give a finite, symmetric correlation matrix");
  }
  const double max_asym = arma::abs(corr - corr.t()).max();
  if (max_asym > symmetry_tolerance) {
    throw std::invalid_argument(
      "IPk: covariance must give a finite, symmetric correlation matrix");
  }
  // Cholesky factor corr = L L^T with L lower triangular.
  if (!arma::chol(next.chol_corr_, corr, "lower")) {
    throw std::invalid_argument("IPk: covariance is not positive definite");
  }
  // Check the factor used in the likelihood before accepting a new block.
  const double residual =
    arma::abs(corr - next.chol_corr_ * next.chol_corr_.t()).max();
  if (!(residual < factor_tolerance)) {
    throw std::runtime_error(
      "IPk: correlation matrix Cholesky residual exceeds tolerance");
  }
  // Replacing the whole block discards any basis projected through the
  // previous window, including when both windows have identical sizes.
  next.data_ = data;
  next.window_ = window;
  next.k_ = k;
  next.nbao_ = nbao;

  // The implicit move assignment replaces every member in one statement;
  // Armadillo hands over large buffers instead of copying them. A throw
  // above leaves *this unchanged.
  *this = std::move(next);
}

void IPk::reset()
{
  *this = IPk();
}

arma::vec IPk::get_k() const
{
  if (this->data_.is_empty()) {
    throw std::logic_error(
      "IPk: call set_data before requesting the theory grid");
  }
  return this->k_;
}

arma::vec IPk::compute_data_vector(
    const arma::mat& poles, // P0, P2, P4 columns on the survey k grid
    const arma::vec& bao    // BAO ratios appended after the multipoles
  ) const
{
  if (this->data_.is_empty()) {
    throw std::logic_error(
      "IPk: call set_data before computing the windowed model");
  }
  if (poles.n_rows != this->k_.n_elem ||
      (!this->k_.is_empty() && 3 != poles.n_cols) ||
      bao.n_elem != this->nbao_) {
    throw std::invalid_argument(
      "IPk: expected P0, P2, P4 on the survey k grid and the installed "
      "BAO count");
  }
  if (!poles.is_finite() || !bao.is_finite()) {
    throw std::invalid_argument(
      "IPk: non-finite theoretical multipole or BAO ratio");
  }
  // Armadillo stores each column contiguously, matching the released window
  // order [P0(k), P2(k), P4(k), BAO]. The observed spectrum has only P0, P2.
  // arma::vectorise stacks the columns of poles end to end.
  arma::vec theory(this->window_.n_cols);
  if (!poles.is_empty()) {
    theory.head(poles.n_elem) = arma::vectorise(poles);
  }
  if (this->nbao_ > 0) {
    theory.tail(this->nbao_) = bao;
  }
  [[maybe_unused]] const ScopedSerialAlgebra serial_algebra;
  arma::vec result = this->window_ * theory;
  if (!result.is_finite()) {
    throw std::invalid_argument("IPk: non-finite windowed theory");
  }
  return result;
}

void IPk::set_basis(
    const arma::mat& raw_basis, // unwindowed power-spectrum basis columns
    const arma::vec& bao        // BAO ratios appended after the multipoles
  )
{
  if (this->data_.is_empty()) {
    throw std::logic_error(
      "IPk: call set_data before installing the power-spectrum basis");
  }
  const arma::uword npoles = 3 * this->k_.n_elem;
  if (raw_basis.n_rows != npoles ||
      raw_basis.n_cols != REPT_POWER_COLUMNS ||
      bao.n_elem != this->nbao_) {
    throw std::invalid_argument(
      "IPk: expected a (3*nk, 19) REPT basis and the installed BAO count");
  }
  if (!raw_basis.is_finite() || !bao.is_finite()) {
    throw std::invalid_argument("IPk: non-finite REPT basis or BAO ratio");
  }
  // The galaxy nuisance parameters multiply the power columns alone; the
  // BAO prediction stays constant during nuisance-only updates. Keep all
  // observed rows of both products so the full survey window acts once.
  [[maybe_unused]] const ScopedSerialAlgebra serial_algebra;
  arma::mat projected(this->data_.n_elem, REPT_POWER_COLUMNS,
                      arma::fill::zeros);
  arma::vec projected_bao(this->data_.n_elem, arma::fill::zeros);
  if (npoles > 0) {
    projected = this->window_.head_cols(npoles) * raw_basis;
  }
  if (this->nbao_ > 0) {
    projected_bao = this->window_.tail_cols(this->nbao_) * bao;
  }
  if (!projected.is_finite() || !projected_bao.is_finite()) {
    throw std::invalid_argument(
      "IPk: non-finite windowed basis or BAO prediction");
  }
  this->windowed_basis_ = std::move(projected);
  this->windowed_bao_ = std::move(projected_bao);
}

arma::vec IPk::compute_data_vector_from_coefficients(
  const arma::vec& coefficients) const
{
  if (this->windowed_basis_.is_empty()) {
    throw std::logic_error(
      "IPk: call set_basis after installing the measurement");
  }
  if (coefficients.n_elem != REPT_POWER_COLUMNS ||
      !coefficients.is_finite()) {
    throw std::invalid_argument("IPk: expected 19 finite REPT coefficients");
  }
  [[maybe_unused]] const ScopedSerialAlgebra serial_algebra;
  arma::vec result = this->windowed_basis_ * coefficients + this->windowed_bao_;
  if (!result.is_finite()) {
    throw std::invalid_argument("IPk: non-finite coefficient prediction");
  }
  return result;
}

double IPk::get_chi2(const arma::vec& model) const
{
  if (this->data_.is_empty()) {
    throw std::logic_error("IPk: call set_data before computing chi-squared");
  }
  if (model.n_elem != this->data_.n_elem || !model.is_finite()) {
    throw std::invalid_argument(
      "IPk: expected one finite model value per measurement");
  }
  // Write C = D L L^T D, with D = diag(sigma). Dividing by D puts all
  // residuals in the same units; solving L w = D^-1 (model - data)
  // removes their correlations. Then
  //
  //   chi^2 = (model - data)^T C^-1 (model - data) = w . w,
  //
  // without forming the inverse of C.
  [[maybe_unused]] const ScopedSerialAlgebra serial_algebra;

  // This conditional likelihood uses the sampled nuisance amplitudes in model
  const arma::vec residual = (model - this->data_) % this->inv_sigma_;

  // The covariance couples the full-shape (FS) power multipoles and the
  // BAO ratios; the joint solve keeps that FS-BAO cross covariance.
  //
  // arma::trimatl marks the factor as lower triangular, so Armadillo uses
  // forward substitution. solve_opts::fast skips the condition-number
  // estimate; solve_opts::no_approx forbids an approximate (least-squares)
  // answer, so a singular factor makes solve return false.
  arma::vec white;
  if (!arma::solve(white, arma::trimatl(this->chol_corr_), residual,
                   arma::solve_opts::fast + arma::solve_opts::no_approx)) {
    throw std::runtime_error(
      "IPk: triangular solve for the whitened residual failed");
  }
  const double chi2 = arma::dot(white, white);
  if (!std::isfinite(chi2)) {
    throw std::runtime_error("IPk: chi-squared is not finite");
  }
  return chi2;
}

} // namespace cosmolike_interface
