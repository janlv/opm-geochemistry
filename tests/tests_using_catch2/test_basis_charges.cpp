// Test of CGeoChemIF::GetBasisSpeciesCharges(), returned by TransportCellChemistry::initialize() as
// "basis_charges" next to "basis_names".
//
// A transport caller (pyFlow) sums z_i * c_i over the basis species of an input water to report
// its net charge (electroneutrality is not imposed on the water as written). The charges must be the solver's own:
// those in the basis-species table SM_basis_ that the charge balance and the diffuse layer use, read
// in the order of basis_names. A species added by the user with BASIS_SPECIES (here SCN-) has no
// entry in the shipped database, so reading the table rather than a list of names is what covers it.
//
// TransportCellChemistry is built only into the Python module (its interface takes Python objects), so
// ChargeProbe below repeats the C++ steps of TransportCellChemistry::initialize() up to create_ICS_full(),
// the call that fixes basis_species_name_ and its order (the pattern of test_regular_mineral_basis).

#include <catch2/catch.hpp>

#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <opm/simulators/geochemistry/GeoChemIF.h>

namespace
{

// Basis order of the caller's species_order (its transport species), plus the user-added SCN-.
// A user species keeps its row name with the sign ("SCN-"): plain "SCN" is not found in SM_basis_.
const std::vector<std::string> SPECIES_ORDER = {"Ba", "Br", "Ca", "Cl", "H", "HCO3", "K", "Mg",
                                                "Na", "SO4", "Sr", "SCN-"};

/** CGeoChemIF set up as TransportCellChemistry::initialize() does it, without the Python types. */
class ChargeProbe final : public CGeoChemIF
{
  public:
    ChargeProbe()
    {
        // The injected brine "solution 1" of docs/tutorials/geochemx/rate/input_files/
        // swII_rate.dat (without its "pH 7 charge" line; H as total H), with Ba 0.005 of
        // reference_results_eqsolver/EquilibriumTestCases/Test_add_mineral_phase.hpp and
        // synthetic traces of Br, Sr and the user-defined thiocyanate tracer SCN- (its
        // BASIS_SPECIES row is that of RunGeoChem/cases_transport/
        // Test_rate_and_equilibrium_minerals.hpp). A species at 0 in every solution would be
        // left out of the basis, so every species of SPECIES_ORDER is given.
        const std::string text = R"(debug 0
BASIS_SPECIES
SCN- 5 58.08 / HKF 909090 9 /
/end
geochem
SOLUTION brine
Ba 0.005
Br 0.001
Ca 0.013
Cl 0.1251
H 1
HCO3 0.002
K 0.01
Mg 0.0445
Na 0.05
SO4 0.024
Sr 0.0001
SCN- 1e-6
/end
/end
)";
        std::istringstream input(text);
        ptrInputReader_->read(input);
        set_geochemical_database_modifications_from_user_input();
        geoChemPhases_.resetFromInputStream(input);
        create_ICS_full(SPECIES_ORDER);
    }

    [[nodiscard]] const std::vector<std::string>& basis_names() const
    {
        return ICS_full_->basis_species_name_;
    }
};

}  // namespace

TEST_CASE("Basis species charges come from the solver's basis table, in basis_names order")
{
    const ChargeProbe probe;
    const auto& names = probe.basis_names();
    const std::vector<double> charges = probe.GetBasisSpeciesCharges();
    REQUIRE(charges.size() == names.size());

    // Charge number z by the name the solver gives each basis species: upper case without the
    // charge suffix for database species, the row name as written for the user species.
    const std::map<std::string, double> expected = {
        {"BA", 2.0}, {"BR", -1.0}, {"CA", 2.0}, {"CL", -1.0}, {"H", 1.0}, {"HCO3", -1.0},
        {"K", 1.0},  {"MG", 2.0},  {"NA", 1.0}, {"SO4", -2.0}, {"SR", 2.0}, {"SCN-", -1.0}};

    std::size_t matched = 0;
    for (std::size_t i = 0; i < names.size(); ++i)
    {
        const auto it = expected.find(names[i]);
        if (it == expected.end()) continue;
        INFO("basis species " << names[i]);
        CHECK(charges[i] == it->second);  // integer charges, held exactly as doubles
        ++matched;
    }
    // Every expected species must be in the basis, or the loop above would check nothing for it.
    std::string listing;
    for (std::size_t i = 0; i < names.size(); ++i)
    {
        listing += names[i] + "=" + std::to_string(charges[i]) + " ";
    }
    INFO("basis: " << listing);
    CHECK(matched == expected.size());
}
