#pragma once

#include <carma.h>
#include <armadillo>
#include <string>
#include <tuple>
#include <map>

namespace cosmolike_interface
{
// Normalize the same set of simulation aliases for Cocoa and the notebook.
std::tuple<std::string,int> get_baryon_sim_name_and_tag(
    std::string sim, bool interactive = false
  );

// ---------------------------------------------------------------------------
// Class BaryonScenario
// ---------------------------------------------------------------------------
// Singleton registry for the baryon principal components (PCs): the
// baryon scenarios that enter the PCA, the HDF5 library file they come
// from, and the PCs that compute_baryon_pcas (generic_interface.cpp)
// computes from them.
//
// A scenario is stored as the label "name-tag" (e.g. "owls_AGN-1",
// "antilles-12"), normalized by get_baryon_sim_name_and_tag
// (baryons_interface.cpp), with an index 0 .. nscenarios() - 1.
//
// A getter whose field was never set stops the program
// (spdlog::critical + exit(1)); the is_*_set queries let a caller check
// first.
// ---------------------------------------------------------------------------
class BaryonScenario
{ // Singleton class that maps the baryon scenario (integer to name)
  public:
    // the single instance, created at the first call
    static BaryonScenario& get_instance();
    ~BaryonScenario() = default;

    // forget the scenarios and baryon PC eigenvectors (initial_setup)
    void reset();

    // number of registered scenarios; stops the program if none are set
    int nscenarios() const;

    // true after set_pcs
    bool is_pcs_set() const;

    // true after set_sims_file (or the two-argument set_scenarios)
    bool is_allsims_file_set() const;

    // true after either set_scenarios
    bool is_scenarios_set() const;

    // store the PCs (layout of eigenvectors_ below)
    void set_pcs(const arma::Mat<double>& eigenvectors);

    // record the path of the HDF5 scenario library
    void set_sims_file(const std::string& data_sims);

    // record the library file, then register the scenarios; a token
    // "root-a-b" expands to the tags min(a,b) .. max(a,b) - 1
    void set_scenarios(
        std::string data_sims, // HDF5 simulation library path
        std::string scenarios  // scenario labels to register
      );

    // register the scenarios of a list separated by "/", space or tab
    void set_scenarios(std::string scenarios);


    // label "name-tag" of scenario i; an index that was never registered
    // throws std::out_of_range (std::map::at)
    std::string get_scenario(const int i) const;

    // a copy of all PCs, [data-vector entry][PC]
    arma::Mat<double> get_pcs() const;

    // one entry: row = data-vector entry (full layout), col = PC index
    double get_pcs(
        const int row, // full data-vector row
        const int col  // baryon principal-component index
      ) const;

    // path recorded by set_sims_file
    std::string get_allsims_file() const;
  private:
    // which of the three set_* groups above have run since the last reset
    bool is_allsims_file_set_, is_pcs_set_, is_scenarios_set_;
    int nscenarios_;                       // number of entries of scenarios_
    std::string allsims_file_;             // HDF5 scenario library path
    std::map<int, std::string> scenarios_; // index -> label "name-tag"
    // PCs as columns, one row per entry of the full data-vector layout
    // (masked rows hold 0), in the units of the data vector
    arma::Mat<double> eigenvectors_;
    // Private, and copies are deleted: only get_instance builds the one
    // instance. Its static storage is zero-initialized first, so the
    // flags start false and nscenarios_ at 0.
    BaryonScenario() = default;
    BaryonScenario(BaryonScenario const&) = delete;
};

// reads the scenario from the given simulation library file
void init_baryons_contamination(
    std::string sim,           // simulation label or path
    std::string all_sims_file  // HDF5 simulation library path
  );

// resolves the scenario name against the built-in simulation list
void init_baryons_contamination(std::string sim);

} // namespace cosmolike_interface
