#include "cosmolike/basics_interface.hpp"
#include "cosmolike/baryons_interface.hpp"
#include "cosmolike/generic_interface.hpp"

#include "cosmolike/structs.h"
#include "cosmolike/baryons.h"

#include <algorithm>
#include <cstdint>
#include <climits>
#include <stdexcept>
#include <boost/algorithm/string.hpp>
#include <boost/lexical_cast.hpp>
#include <string>
#include <vector>

// "..."sv (std::literals) makes a std::string_view into the literal, with
// no copy. [[unlikely]] (C++20) marks a branch as rare, a code-layout
// hint that never changes a result.
using namespace std::literals;
using spdlog::debug;
using spdlog::critical;

namespace cosmolike_interface
{
// ---------------------------------------------------------------------------
// Class BaryonScenario MEMBER FUNCTIONS
// ---------------------------------------------------------------------------
// baryons_interface.hpp says what each member stores. A getter whose field
// was never set stops the program (critical() + exit(1)).

// The single instance: a function-local static, constructed at the first
// call and destroyed at program exit.
BaryonScenario& BaryonScenario::get_instance()
{
  static BaryonScenario instance;
  return instance;
}

// Number of registered scenarios; exits if set_scenarios has not run.
int BaryonScenario::nscenarios() const
{
  static constexpr std::string_view fn = "BaryonScenario::nscenarios";
  if (!this->is_scenarios_set_) [[unlikely]] {
    spdlog::critical("{}: {} not set",fn,"Baryon Scenarios");
    exit(1);
  }
  return this->nscenarios_;
}

// Whether set_pcs has run since the last reset.
bool BaryonScenario::is_pcs_set() const
{
  return this->is_pcs_set_;
}

// Whether a library file was recorded since the last reset.
bool BaryonScenario::is_allsims_file_set() const
{
  return this->is_allsims_file_set_;
}

// Whether set_scenarios has run since the last reset.
bool BaryonScenario::is_scenarios_set() const
{
  return this->is_scenarios_set_;
}

// Store the PCs, one column per PC and one row per entry of the full
// data-vector layout, and mark them set.
void BaryonScenario::set_pcs(const arma::Mat<double>& eigenvectors)
{
  if (eigenvectors.is_empty() || !eigenvectors.is_finite()) {
    critical("BaryonScenario::set_pcs: PCs must be nonempty and finite");
    exit(1);
  }
  const IP& survey = IP::get_instance();
  if (survey.get_ndata_sqzd() > 0 &&
      eigenvectors.n_rows == static_cast<arma::uword>(survey.get_ndata())) {
    int missing = 0;
    for (int j=0; j<survey.get_ndata(); j++) {
      if (1 == survey.get_mask(j) && !arma::any(eigenvectors.row(j))) {
        missing++;
      }
    }
    if (missing > 0) {
      spdlog::warn("BaryonScenario::set_pcs: {} of {} retained rows are 0 in "
                   "every baryon PC and get no baryon correction. If these "
                   "rows depend on the matter power spectrum, the PC file "
                   "was made with another mask: make it again "
                   "(create_baryon_pca: True)",
                   missing, survey.get_ndata_sqzd());
    }
  }
  this->eigenvectors_ = eigenvectors;
  this->is_pcs_set_ = true;
}

// Record the path of the HDF5 scenario library and mark it set.
void BaryonScenario::set_sims_file(const std::string& data_sims)
{
  this->allsims_file_ = data_sims;
  this->is_allsims_file_set_ = true;
}

// Label "name-tag" of scenario i. Stops the program if no scenarios are
// set; an index that was never registered throws std::out_of_range
// (std::map::at).
std::string BaryonScenario::get_scenario(const int i) const
{
  static constexpr std::string_view fn = "BaryonScenario::get_scenario";
  if (!this->is_scenarios_set_) [[unlikely]] {
    spdlog::critical("{}: {} not set", fn, "Baryon Scenarios");
    exit(1);
  }
  return this->scenarios_.at(i);
}

// A copy of the whole PC matrix; exits if set_pcs has not run.
arma::Mat<double> BaryonScenario::get_pcs() const
{
  static constexpr std::string_view fn = "BaryonScenario::get_pcs";
  if (!this->is_pcs_set_) [[unlikely]] {
    spdlog::critical("{}: {} not set",fn,"PC eigenvectors");
    exit(1);
  }
  return this->eigenvectors_;
}

// One PC entry: row = data-vector entry, col = PC index.
double BaryonScenario::get_pcs(
    const int row, // full data-vector row
    const int col  // baryon principal-component index
  ) const
{
  static constexpr std::string_view fn = "BaryonScenario::get_pcs";
  if (!this->is_pcs_set_) [[unlikely]] {
    spdlog::critical("{}: {} not set",fn,"PC eigenvectors");
    exit(1);
  }
  return this->eigenvectors_(row, col);
}

// Path recorded by set_sims_file; stops the program if none was recorded.
std::string BaryonScenario::get_allsims_file() const
{
  static constexpr std::string_view fn = "BaryonScenario::get_allsims_file";
  if (!this->is_allsims_file_set_) [[unlikely]] {
    spdlog::critical("{}: {} not set", fn, "all sims HDF5 file");
    exit(1);
  }
  return this->allsims_file_;
}

// ---------------------------------------------------------------------------
// Normalize a user-facing baryon-simulation label into (name, tag).
//
// Stages: trim and lowercase; restore the canonical family spelling
// (owls_AGN, BAHAMAS, HzAGN, TNG) and translate the heating-temperature
// suffixes into numeric tags (owls_AGN: _t80/_t85/_t87 -> 1/2/3;
// BAHAMAS: _t78/_t76/_t80 -> 1/2/3); split at the last "-" into name and
// integer tag; a label without "-" gets tag = 1.
//
// Validation: more than one "-" is rejected with critical() + exit(1)
// (the two-dash range syntax is expanded earlier, by the two-argument
// BaryonScenario::set_scenarios only).
//
// Parameters:
//   sim - scenario label from python, case-insensitive (e.g. "owls_agn_t80")
//   interactive - report errors as Python exceptions in the standalone module
//
// Returns:
//   std::tuple(name, tag), e.g. ("owls_AGN", 1)
// ---------------------------------------------------------------------------
std::tuple<std::string,int> get_baryon_sim_name_and_tag(
    std::string sim, bool interactive
  )
{
  static constexpr std::string_view fname = "get_baryon_sim_name_and_tag"sv;
  // Desired Convention:
  // (1) Python input: not case sensitive
  // (2) simulation names only have "_" as delimiter, e.g., owls_AGN.
  // (3) simulation IDs are indicated by "-", e.g., antilles-1.

  boost::trim_if(sim, boost::is_any_of("\t "));
  sim = boost::algorithm::to_lower_copy(sim);

  // Restore the canonical spelling of each simulation family; the
  // heating-temperature suffixes of owls_AGN and BAHAMAS become the
  // numeric tags of the scenario table at the top of baryons.c
  if (sim.rfind("owls_agn") != std::string::npos) {
    boost::replace_all(sim, "owls_agn", "owls_AGN");
    boost::replace_all(sim, "_t80", "-1");
    boost::replace_all(sim, "_t85", "-2");
    boost::replace_all(sim, "_t87", "-3");
  }
  else if (sim.rfind("bahamas") != std::string::npos) {
    boost::replace_all(sim, "bahamas", "BAHAMAS");
    boost::replace_all(sim, "_t78", "-1");
    boost::replace_all(sim, "_t76", "-2");
    boost::replace_all(sim, "_t80", "-3");
  }
  else if (sim.rfind("hzagn") != std::string::npos) {
    boost::replace_all(sim, "hzagn", "HzAGN");
  }
  else if (sim.rfind("tng") != std::string::npos) {
    boost::replace_all(sim, "tng", "TNG");
  }

  if (std::count(sim.begin(), sim.end(), '-') > 1) {
    if (interactive) {
      throw std::invalid_argument("Expected one simulation name and optional integer tag");
    }
    critical("{}: Scenario {} not supported (too many dashes)", fname, sim);
    exit(1);
  }

  // Split at the last "-": the name is the part before it and the tag
  // the integer after it; a label without "-" gets tag 1.
  std::string name;
  int tag;
  if (sim.rfind('-') != std::string::npos) {
    const size_t pos = sim.rfind('-');
    name = sim.substr(0, pos);

    // parsed_chars rejects a tag with trailing characters ("1a"), which
    // std::stoi alone would read as 1
    try {
      const std::string tag_text = sim.substr(pos + 1);
      std::size_t parsed_chars = 0;
      tag = std::stoi(tag_text, &parsed_chars);
      if (parsed_chars != tag_text.size()) {
        throw std::invalid_argument("trailing characters in scenario tag");
      }
    }
    catch (const std::exception&) {
      if (interactive) {
        throw std::invalid_argument("Invalid baryon scenario tag");
      }
      critical("{}: invalid scenario tag in {}", fname, sim);
      exit(1);
    }
  }
  else {
    name = sim;
    tag = 1;
  }

  return std::make_tuple(name, tag);
}

// ---------------------------------------------------------------------------
// Contaminate the matter power spectrum with a fixed baryon scenario from
// the library compiled into baryons.c. Parses sim with
// get_baryon_sim_name_and_tag and forwards "name-tag" to init_baryons,
// which fills the bary struct 2D interpolator read by PkRatio_baryons.
//
// Parameters:
//   sim - scenario label, case-insensitive (see get_baryon_sim_name_and_tag)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_baryons_contamination(std::string sim)
{
  static constexpr std::string_view fname = "init_baryons_contamination"sv;
  debug("{}: {}", fname, errbegins);
  // Structured binding: name (std::string) and tag (int) are the two
  // elements of the returned std::tuple, kept in one hidden const object.
  const auto [name, tag] = get_baryon_sim_name_and_tag(sim);
  debug("{}: Baryon simulation w/ Name = {} & Tag = {} selected",
        fname, name, tag);
  std::string tmp = name + "-" + std::to_string(tag);
  init_baryons(tmp.c_str());
  // the scenario multiplies P(k): a new cosmology.random rebuilds its tables
  cosmology.random = RandomNumber::get_instance().get();
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Overload of the above that reads the scenario from an HDF5 library file:
// forwards (name, tag, all_sims_file) to init_baryons_from_hdf5_file.
//
// Parameters:
//   sim           - scenario label, case-insensitive
//   all_sims_file - HDF5 library with the scenario suppression tables
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void init_baryons_contamination(
    std::string sim,           // simulation label or path
    std::string all_sims_file  // HDF5 simulation library path
  )
{
  static constexpr std::string_view fname = "init_baryons_contamination"sv;
  debug("{}: {}", fname, errbegins);
  const auto [name, tag] = get_baryon_sim_name_and_tag(sim);
  debug("{}: Baryon simulation w/ Name = {} & Tag = {} selected",
        fname, name, tag);
  init_baryons_from_hdf5_file(name.c_str(), tag, all_sims_file.c_str());
  // the scenario multiplies P(k): a new cosmology.random rebuilds its tables
  cosmology.random = RandomNumber::get_instance().get();
  debug("{}: {}", fname, errends);
  return;
}

// ---------------------------------------------------------------------------
// Forget the baryon principal components (PCs): the simulation file name,
// the list of baryon scenarios and the PC eigenvectors that
// compute_add_baryons_pcs adds to the data vector. Every is_*_set_ flag
// returns to false, so a second model must load its own PCs before it
// can use them.
//
// Called by initial_setup, for the same reason as IP::reset: the
// singleton outlives the Cosmolike structs.
//
// Parameters:
//   (none)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void BaryonScenario::reset()
{
  this->is_allsims_file_set_ = false;
  this->is_pcs_set_ = false;
  this->is_scenarios_set_ = false;
  this->nscenarios_ = 0;
  this->allsims_file_.clear();
  this->scenarios_.clear();
  this->eigenvectors_.reset();
}

// ---------------------------------------------------------------------------
// Register the baryon scenarios entering the PCA from one delimited string
// (separators: "/", space, tab). Each token is normalized by
// get_baryon_sim_name_and_tag and stored as "name-tag"; writes nscenarios_
// and sets is_scenarios_set_.
//
// Validation: an empty string is critical() + exit(1).
//
// Parameters:
//   scenarios - delimited scenario list (separators "/", space, tab)
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void BaryonScenario::set_scenarios(std::string scenarios)
{
  static constexpr std::string_view fname = "BaryonScenario::set_scenarios"sv;
  debug("{}: {}", fname, errbegins);
  std::vector<std::string> lines;
  lines.reserve(50);
  boost::trim_if(scenarios, boost::is_any_of("/ \t\n"));
  if (scenarios.empty()) [[unlikely]] {
    critical("{}: invalid string input (empty)", fname);
    exit(1);
  }

  debug("{}: Selecting baryon scenarios for PCA", fname);

  boost::split(lines, scenarios, boost::is_any_of("/ \t"),
               boost::token_compress_on);
  this->scenarios_.clear();
  int nscenarios = 0;
  for (const std::string& scenario : lines) {
    if (scenario.empty()) {
      continue;
    }
    if (nscenarios == INT_MAX) {
      critical("{}: too many scenarios", fname);
      exit(1);
    }
    const auto [name, tag] = get_baryon_sim_name_and_tag(scenario);
    this->scenarios_[nscenarios++] = name + "-" + std::to_string(tag);
  }
  if (0 == nscenarios) {
    critical("{}: no scenarios selected", fname);
    exit(1);
  }
  this->nscenarios_ = nscenarios;
  this->is_scenarios_set_ = true;
  debug("{}: {} scenarios are registered", fname, this->nscenarios_);
  debug("{}: Registering baryon scenarios for PCA done!", fname);
  debug("{}: {}", fname, errends);
}

// ---------------------------------------------------------------------------
// Overload that also records the scenario library file (set_sims_file) and
// expands range tokens: "root-a-b" (two dashes) registers root-min(a,b)
// through root-(max(a,b) - 1), the upper tag exclusive. Single-tag tokens
// behave as in the one-argument overload.
//
// Parameters:
//   data_sims - scenario library file recorded via set_sims_file
//   scenarios - delimited scenario list; "root-a-b" expands a tag range
//
// Returns:
//   void
// ---------------------------------------------------------------------------
void BaryonScenario::set_scenarios(
    std::string data_sims, // HDF5 simulation library path
    std::string scenarios  // scenario labels to register
  )
{
  static constexpr std::string_view fname = "BaryonScenario::set_scenarios"sv;
  debug("{}: {}", fname, errbegins);
  this->set_sims_file(data_sims);
  std::vector<std::string> lines;
  lines.reserve(50);
  boost::trim_if(scenarios, boost::is_any_of("/ \t\n"));
  if (scenarios.empty()) [[unlikely]] {
    critical("{}: invalid string input (empty)", fname);
    exit(1);
  }

  debug("{}: Selecting baryon scenarios for PCA", fname);

  boost::split(lines, scenarios, boost::is_any_of("/ \t"),
               boost::token_compress_on);

  this->scenarios_.clear();
  int nscenarios = 0;
  for (const std::string& scenario : lines) {
    if (scenario.empty()) {
      continue;
    }
    // Read the integer after each "-", right to left: "root-a-b" gives
    // tags = {b, a}, count = 2 and root = "root". A text that is not an
    // integer after a "-" stops the program.
    std::vector<int> tags;
    std::string root = scenario;
    size_t count = 0;
    size_t pos = 0;
    // rfind searches backward; npos means no separator remains.
    while ((pos = root.rfind("-")) != std::string::npos) {
      int tag;
      try {
        // lexical_cast parses the suffix as an int or throws below.
        tag = boost::lexical_cast<int>(root.substr(pos+1));
      }
      catch (const boost::bad_lexical_cast&) {
        critical("{}: invalid scenario range tag in {}", fname, scenario);
        exit(1);
      }
      tags.push_back(tag);
      root = root.substr(0, pos);
      count++;
    }

    // Two dashes: a range of tags, root-min(a,b) .. root-(max(a,b) - 1).
    // Otherwise one scenario, normalized as in the one-argument overload.
    if (2 == count) {
      const int first = std::min(tags[0], tags[1]);
      const int end = std::max(tags[0], tags[1]);
      for (std::int64_t i = first; i < end; ++i) {
        std::string sim = root + "-" + std::to_string(i);
        const auto [name, tag] = get_baryon_sim_name_and_tag(sim);
        if (nscenarios == INT_MAX) {
          critical("{}: too many scenarios", fname);
          exit(1);
        }
        this->scenarios_[nscenarios++] = name + "-" + std::to_string(tag);
      }
    }
    else {
      const auto [name, tag] = get_baryon_sim_name_and_tag(scenario);
      if (nscenarios == INT_MAX) {
        critical("{}: too many scenarios", fname);
        exit(1);
      }
      this->scenarios_[nscenarios++] = name + "-" + std::to_string(tag);
    }
  }

  if (0 == nscenarios) {
    critical("{}: no scenarios selected", fname);
    exit(1);
  }
  this->nscenarios_ = nscenarios;
  this->is_scenarios_set_ = true;
  debug("{}: {} scenarios are registered", fname, this->nscenarios_);
  debug("{}: Registering baryon scenarios for PCA done!", fname);
  debug("{}: {}", fname, errends);
}

} // namespace cosmolike_interface
