#ifndef COSMOLIKE_NONGAUSSIAN_WRAPPER_COV_HPP
#define COSMOLIKE_NONGAUSSIAN_WRAPPER_COV_HPP

#include <pybind11/pybind11.h>

// Registration needs only the type names. The forward declarations below
// name the Armadillo types without their definitions, like a C
// "struct name;" line.
//
// The wrapper implementation includes CARMA before Armadillo to define
// the array conversions.
namespace arma {
template<typename eT> class Col;
template<typename eT> class Mat;
template<typename eT> class Cube;
}

namespace cosmolike_interface {

// Register the notebook functions on the project module.
void bind_covariance_nongaussian_notebook(pybind11::module_& module);

// Long-mode Limber background strength (ssc_mask_variance_cov)
//   sigma_b^2(chi) = sum_L (2L+1) C_L^W P_lin((L+1/2)/f_K) / (area^2 f_K^2):
// arma::Col [nnode], a length in c/H0, not a dimensionless variance.
arma::Col<double> covariance_ssc_mask_variance_cpp(
    const arma::Col<double>& mask_cl, // [nmask], raw footprint spectrum
    const double area_sr,    // footprint area in steradians
    const arma::Col<double>& distance,// positive transverse distances, c/H0
    const arma::Mat<double>& power   // [nnode,nmask], linear power, (c/H0)^3
  );

// Radial SSC response of each (field pair, multipole) row
// (ssc_shell_response_cov):
//   Phi = W_A W_B D((ell+1/2)/f_K)/f_K^2 - (U_A+U_B) C_AB,
// arma::Mat [nrow,nnode] in (c/H0)^-1.
arma::Mat<double> covariance_ssc_shell_response_cpp(
    const arma::Col<double>& distance,       // [nnode], f_K in c/H0
    const arma::Col<double>& signal, // [nrow], full projected spectra
    const arma::Mat<double>& pair_window,    // [nrow,nnode], W_A*W_B
    const arma::Mat<double>& mean_window,    // [nrow,nnode], U_A+U_B
    const arma::Mat<double>& power_response  // [nrow,nnode], dP/d(delta_b)
  );

// Halo moments of the cold-matter-plus-baryon (cb) field (halo_moments_cov).
//
// Tuple: I11 arma::Mat [na,nk], dimensionless, with the low-mass
// completion; then arma::Cube [5,na,nk(nk+1)/2] with roles I02(K,Q),
// I12(K,Q), I13(K,Q,Q), I13(K,K,Q), I04(K,K,Q,Q) in (c/H0)^3, ^3, ^6,
// ^6, ^9, or None.
pybind11::tuple covariance_halo_moments_cpp(
    const arma::Col<double>& a,         // [na], scale factors
    const arma::Mat<double>& k,         // [na,nk], inverse c/H0
    const arma::Col<double>& lnm_edges, // ln(M/[Msun/h]) mass-panel edges
    const int nquad,           // Gauss-Legendre mass nodes per panel
    const bool pair_moments    // also compute the five pair-moment roles
  );

// Matter power at one scale factor (power_rows_cov): arma::Mat with the
// shape of k, in (c/H0)^3. Rows are independent OpenMP batches.
arma::Mat<double> covariance_power_cpp(
    const double a,      // scale factor inside the initialized range
    const arma::Mat<double>& k,  // physical wavenumbers in inverse c/H0
    const bool linear   // linear total-matter P or the configured Pdelta
  );

// The same matter power for one k vector: arma::Col [nk], in (c/H0)^3.
arma::Col<double> covariance_power_vector_cpp(
    const double a,             // scale factor
    const arma::Col<double>& k, // wavenumbers in inverse c/H0
    const bool linear          // linear or configured nonlinear power
  );

// Linear power for base-10 log wavenumbers plus one scalar shift
// (linear_power_logk_rows_cov): arma::Mat with the shape of log10k, in
// (c/H0)^3. k = 10^(log10k+shift); not bitwise the physical-k reader.
arma::Mat<double> covariance_power_logk_cpp(
    const double a,                   // scale factor
    const arma::Mat<double>& log10k, // base-10 logs before the shift
    const double shift               // common addend to every sample
  );

// Tree-level averages with P(|K+Q|) evaluated pair by pair from the
// log table (tree_averages_logk_cov): arma::Mat [3,npair]; bit-for-bit
// the power_logk read followed by covariance_tree_averages_cpp.
arma::Mat<double> covariance_tree_averages_logk_cpp(
    const arma::Mat<double>& k,      // [2,npair], positive K and Q
    const arma::Mat<double>& pk,     // [2,npair], matching linear power
    const arma::Col<double>& corner, // [nangle], stable 1+cos(theta)
    const arma::Col<double>& weight, // [nangle], normalized weights
    const double a,                   // scale factor of the shell
    const arma::Mat<double>& log10s, // [npair,nangle], logs before shift
    const double shift               // common addend to every sample
  );

// Owning counterpart to the relative-log production binding. When
// use_geometry is true, ratios, coeff_a and coeff_sum carry the shared
// separation geometry and the grouped C kernel is used.
arma::Mat<double> covariance_tree_averages_ratio_cpp(
    const arma::Mat<double>& k,
    const arma::Mat<double>& pk,
    const arma::Col<double>& corner,
    const arma::Col<double>& weight,
    const double a,
    const arma::Mat<double>& log10s,
    const double shift,
    const bool use_geometry,
    const arma::Col<double>& ratios,
    const arma::Mat<double>& coeff_a,
    const arma::Mat<double>& coeff_sum
  );

// Planar tree-level averages <P>, <B_tree>, <T_tree> (tree_averages_cov):
// arma::Mat [3,npair] in (c/H0)^3, ^6, ^9.
arma::Mat<double> covariance_tree_averages_cpp(
    const arma::Mat<double>& k,      // [2,npair], K and Q, (c/H0)^-1
    const arma::Mat<double>& pk,     // [2,npair], P_lin(K), P_lin(Q)
    const arma::Col<double>& corner, // [nangle], stable 1+cos(theta)
    const arma::Col<double>& weight, // [nangle], normalized dtheta/pi weights
    const arma::Mat<double>& ps      // [npair,nangle], P_lin(|K+Q|)
  );

// The five separated halo trispectrum terms (halo_trispectrum_cov):
// arma::Mat [5,npoint], rows 1h, 2h(1+3), 2h(2+2), 3h, 4h, in (c/H0)^9.
arma::Mat<double> covariance_halo_trispectrum_cpp(
    const arma::Mat<double>& pk,      // [2,npoint], linear power at K,Q
    const arma::Mat<double>& i11,     // [2,npoint], I11(K), I11(Q)
    const arma::Mat<double>& moments, // [5,npoint], halo pair-moment roles
    const arma::Mat<double>& tree     // [3,npoint], angular P/B/T averages
  );

// Halo power and its background response (halo_response_cov). inputs rows:
// P_lin, P_target, I11, I02(k,k), I12(k,k), dlnP_X/dlnk. Returns arma::Mat
// [2,npoint]: P_halo = I11^2 P_lin + I02 and D = dP/d(delta_b), (c/H0)^3.
arma::Mat<double> covariance_halo_response_cpp(
    const arma::Mat<double>& inputs, // [6,npoint], the six rows above
    const double growth_coefficient,   // constant growth contribution
    const double dilation_coefficient, // coefficient of logarithmic slope
    const bool fractional              // transfer D_halo/P_halo to P_target
  );

// Connected non-Gaussian (cNG) matrix from angularly transformed matter
// trispectra T (connected_matrix_cov), with W_A W_B in (c/H0)^-2, T in
// (c/H0)^9 and the measure in (c/H0)^-5 per sr: arma::Mat
// [nobs*nbin,nobs*nbin], bin inside observable, dimensionless.
arma::Mat<double> covariance_project_connected_cpp(
    const arma::Col<int>& probes,        // [nobs], xi+,xi-,gamma_t,w = 0..3
    const arma::Mat<double>& pair_window,// [nobs,nnode], W_A W_B
    const arma::Cube<double>& projected, // [4*nbin,4*nbin,nnode], T
    const arma::Col<double>& measure     // [nnode], dchi/(area*f_K^6)
  );

}
#endif
