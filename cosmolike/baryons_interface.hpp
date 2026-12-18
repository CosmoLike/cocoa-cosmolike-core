#pragma once

#include <carma.h>
#include <armadillo>
#include <string>
#include <map>
#include <string_view>
#include <spdlog/spdlog.h>

namespace cosmolike_interface
{
// Class BaryonScenario
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
class BaryonScenario
{ // Singleton class that maps the baryon scenario (integer to name)
  public:
    static BaryonScenario& get_instance()
    {
      static BaryonScenario instance;
      return instance;
    }
    ~BaryonScenario() = default;

    // forget the scenarios and baryon PC eigenvectors (initial_setup)
    void reset();

    int nscenarios() const {
      static constexpr std::string_view fn = "BaryonScenario::nscenarios";
      if (!this->is_scenarios_set_) [[unlikely]] {
        spdlog::critical("{}: {} not set",fn,"Baryon Scenarios");
        exit(1);
      }
      return this->nscenarios_;
    }

    bool is_pcs_set() const {
      return this->is_pcs_set_;
    }

    bool is_allsims_file_set() const {
      return this->is_allsims_file_set_;
    }

    bool is_scenarios_set() const {
      return this->is_scenarios_set_;
    }

    void set_pcs(arma::Mat<double> eigenvectors) {
      this->eigenvectors_ = eigenvectors;
      this->is_pcs_set_ = true;
    }

    void set_sims_file(std::string data_sims) {
      this->allsims_file_ = data_sims;
      this->is_allsims_file_set_ = true;
    }

    void set_scenarios(std::string data_sims, std::string scenarios);

    void set_scenarios(std::string scenarios);


    std::string get_scenario(const int i) const {
      static constexpr std::string_view fn = "BaryonScenario::get_scenario";
      if (!this->is_scenarios_set_) [[unlikely]] {
        spdlog::critical("{}: {} not set", fn, "Baryon Scenarios");
        exit(1);
      }
      return this->scenarios_.at(i);
    }

    arma::Mat<double> get_pcs() const {
      static constexpr std::string_view fn = "BaryonScenario::get_pcs";
      if (!this->is_pcs_set_) [[unlikely]] {
        spdlog::critical("{}: {} not set",fn,"PC eigenvectors");
        exit(1);
      }
      return this->eigenvectors_;
    }

    double get_pcs(const int ci, const int cj) const {
      static constexpr std::string_view fn = "BaryonScenario::get_pcs";
      if (!this->is_pcs_set_) [[unlikely]] {
        spdlog::critical("{}: {} not set",fn,"PC eigenvectors");
        exit(1);
      }
      return this->eigenvectors_(ci, cj);
    }

    std::string get_allsims_file() const {
      static constexpr std::string_view fn = "BaryonScenario::get_allsims_file";
      if (!this->is_allsims_file_set_) [[unlikely]] {
        spdlog::critical("{}: {} not set", fn, "all sims HDF5 file");
        exit(1);
      }
      return this->allsims_file_;
    }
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
