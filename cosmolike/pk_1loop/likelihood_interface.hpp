#ifndef COSMOLIKE_LIKELIHOOD_INTERFACE_PK_HPP
#define COSMOLIKE_LIKELIHOOD_INTERFACE_PK_HPP

// CARMA, the Armadillo-NumPy converter, must be included before
// Armadillo: it sets Armadillo's allocator to cnalloc (NumPy's allocator)
// so that Armadillo memory can be handed to NumPy arrays.
#include <carma.h>
#include <armadillo>

namespace cosmolike_interface
{

// Measurements for one tracer and redshift bin. Each block has its own
// survey window and a covariance joining its full-shape and BAO measurements.
// Full shape = the power multipoles P0, P2 (theory also P4) in (Mpc/h)^3;
// BAO = the dimensionless distance ratios of the same block.
class IPk
{
  public:
    // Install all inputs together. A failed replacement leaves the previous
    // measurement usable. k is the common theory grid in h/Mpc.
    void set_data(
    const arma::vec& data,       // observed power-spectrum data vector
    const arma::mat& window,     // survey window matrix mapping theory to data
    const arma::mat& covariance, // observed data covariance matrix
    const arma::vec& k,          // wavenumber [h/Mpc]
    unsigned int nbao            // number of BAO ratios appended to theory
  );
    void reset();
    arma::vec get_k() const;

    // Columns of poles are P0, P2 and P4 in (Mpc/h)^3 on get_k().
    // bao contains the distance ratios in the order of the measurement.
    // For a BAO-only block pass an empty matrix and the distance ratios.
    arma::vec compute_data_vector(
    const arma::mat& poles, // P0, P2, P4 columns on the survey k grid
    const arma::vec& bao    // BAO ratios appended after the multipoles
  ) const;
    // For a fixed cosmology, project each of the 19 REPT basis columns once.
    // Each column has the same [P0(k), P2(k), P4(k)] ordering as the window.
    // Reinstall the basis and BAO ratios whenever the cosmology changes.
    void set_basis(
    const arma::mat& raw_basis, // unwindowed power-spectrum basis columns
    const arma::vec& bao        // BAO ratios appended after the multipoles
  );
    arma::vec compute_data_vector_from_coefficients(
      const arma::vec& coefficients) const;
    double get_chi2(const arma::vec& model) const;

  private:
    // The survey has ndata measured values and nk input wavenumbers.
    arma::vec data_;       // [ndata] measured powers followed by BAO ratios
    arma::vec k_;          // [nk] theory wavenumbers in h/Mpc
    arma::mat window_;     // [ndata, 3*nk + nbao] maps theory to data
    arma::vec inv_sigma_;  // [ndata] inverse measurement standard deviations
    arma::mat chol_corr_;  // [ndata, ndata] lower factor of the correlation
    // At fixed cosmology the 19 columns carry all nuisance dependence
    // (column order in rept.h: biases, counterterms, stochastic terms).
    arma::mat windowed_basis_; // [ndata,19] projected power templates
    arma::vec windowed_bao_;   // [ndata] projected BAO contribution
    unsigned int nbao_ = 0;    // number of BAO ratios in the input
};

} // namespace cosmolike_interface

#endif
