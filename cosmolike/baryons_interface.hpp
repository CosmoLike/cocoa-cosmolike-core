#pragma once

#include <carma.h>
#include <armadillo>
#include <string>
#include <map>

namespace cosmolike_interface
{
// Class BaryonScenario
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
class BaryonScenario
{ // Singleton class that maps the baryon scenario (integer to name)
  public:
    static BaryonScenario& get_instance();
    ~BaryonScenario() = default;

    // forget the scenarios and baryon PC eigenvectors (initial_setup)
    void reset();

    int nscenarios() const;

    bool is_pcs_set() const;

    bool is_allsims_file_set() const;

    bool is_scenarios_set() const;

    void set_pcs(arma::Mat<double> eigenvectors);

    void set_sims_file(std::string data_sims);

    void set_scenarios(std::string data_sims, std::string scenarios);

    void set_scenarios(std::string scenarios);


    std::string get_scenario(const int i) const;

    arma::Mat<double> get_pcs() const;

    double get_pcs(const int ci, const int cj) const;

    std::string get_allsims_file() const;
  private:
    bool is_allsims_file_set_, is_pcs_set_, is_scenarios_set_;
    int nscenarios_;
    std::string allsims_file_;
    std::map<int, std::string> scenarios_;
    arma::Mat<double> eigenvectors_;
    BaryonScenario() = default;
    BaryonScenario(BaryonScenario const&) = delete;
};

// reads the scenario from the given simulation library file
void init_baryons_contamination(std::string sim, std::string all_sims_file);

// resolves the scenario name against the built-in simulation list
void init_baryons_contamination(std::string sim);

} // namespace cosmolike_interface
