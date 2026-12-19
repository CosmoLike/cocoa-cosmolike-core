#ifndef COSMOLIKE_CLUSTER_INTERFACE_COV_HPP
#define COSMOLIKE_CLUSTER_INTERFACE_COV_HPP

#include <pybind11/pybind11.h>

// The Python docstring of covariance_cluster_nonlimber, shared by the
// notebook and the production bindings. It is a raw string literal,
// R"doc( ... )doc": the text between the delimiters is kept verbatim,
// line breaks and quotes included.
#define CLUSTER_NONLIMBER_DOC \
  R"doc(Non-Limber correction of every joint cluster-forecast spectrum.

Arguments:
    a_edges: float64 [npanel+1], the scale-factor panels of the Limber
        spectra it corrects, increasing inside (0,1); a_edges[0] is also
        the far end of the FFTLog distance grid.
    nquad, nwindow: Gauss-Legendre nodes per panel and uniform-a
        efficiency samples, as for those Limber spectra.
    include_rsd: add the linear redshift-space (Kaiser) term to every
        lens and cluster field. When enabled, every galaxy lens bin
        must have alpha_2 = 0 because this correction omits that term.
    nonlimber_lmax: last corrected multipole (>= 2).
    nonlimber_nchi, nonlimber_chi_min: FFTLog samples (2^n+1 >= 65,
        default 4097) and near distance in c/H0 (default 1e-6), the
        defaults of covariance_limber_spectra.
Returns:
    ell [nell] = 2..nonlimber_lmax and correction [nell,nfield,nfield],
    exact minus matched-Limber separable linear spectra of every pair of
    lenses, clusters (redshift bin major, richness minor) and sources,
    zero for source-source pairs; add it to the nonlinear Limber spectra
    of the same fields (Fang et al. arXiv:1911.11947). Dimensionless,
    exactly symmetric, in the core harmonic convention.
Requires:
    initialized lens, source and cluster samples, cluster magnification
    0, a flat cosmology with massless neutrinos. Invalid input stops the
    process. No global state changes.
)doc"

namespace cosmolike_interface {
// Register the cluster covariance bindings: production functions in the
// existing submodule module.covariance, notebook functions on module.
// Call bind_covariance(module) first; it creates that submodule.
void bind_covariance_cluster(pybind11::module_& module);

// The production half alone, called by bind_covariance_cluster.
void bind_production_cluster_cov(pybind11::module_& module);
}
#endif
