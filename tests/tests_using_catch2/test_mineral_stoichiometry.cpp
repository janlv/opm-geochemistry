// Test of CGeoChemIF::GetMineralStoichiometry(), returned by TransportCellChemistry::initialize() as
// "mineral_stoichiometry" next to "mineral_names" and "basis_names".
//
// pyFlow's inventory_frame: pore_volume limits dissolution by the inventory a cell holds: when a
// solve dissolves a rate mineral past its handed amount, pyFlow adds the whole handed amount to the
// water by the mineral's stoichiometry and solves again with the mineral absent. The coefficients
// must be the solver's own (the mineral table SM_mineral_ that its mass balance uses), in the order
// of mineral_names (rate minerals first, then buffers) and of basis_names (the order of the ctot
// vector solve() takes), or the water would receive another amount than the mineral loses.
//
// TransportCellChemistry is built only into the Python module (its interface takes Python objects), so
// StoichiometryProbe below repeats the C++ steps of TransportCellChemistry::initialize() up to
// create_ICS_full(), the call that fixes basis_species_name_, mineral_name_ and their index maps
// (the pattern of test_basis_charges).

#include <catch2/catch.hpp>

#include <cmath>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <opm/simulators/geochemistry/GeoChemIF.h>

namespace
{

// Basis order of the caller's species_order (pyFlow's transport species of its thermal test case,
// H not first, so a wrong column map shows).
const std::vector<std::string> SPECIES_ORDER = {"Na", "SO4", "K", "Cl", "Ca", "HCO3", "Mg", "H"};

/** CGeoChemIF set up as TransportCellChemistry::initialize() does it, without the Python types. */
class StoichiometryProbe final : public CGeoChemIF
{
  public:
    StoichiometryProbe()
    {
        // The fixture's reservoir water and minerals: calcite and anhydrite as rate minerals,
        // magnesite as an equilibrium phase, so both halves of the mineral order are covered.
        const std::string text = R"(debug 0
geochem
EQUILIBRIUM_PHASES
magnesite 0 0
/end
RATE
calcite 1 1 0 3.78e+04 3.96e-04 8.4e+03 0.0517 1 1
anhydrite 0 1 0 6.00e+04 1.98e-09 0.0 0.0 1 1
/end
SOLUTION reservoir
Na 0.048
SO4 0.024
K 0.024
Cl 0.024
Ca 1e-8
HCO3 1e-8
Mg 1e-8
H 1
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

TEST_CASE("Mineral stoichiometry comes from the solver's mineral table, in mineral and basis order")
{
    const StoichiometryProbe probe;
    const auto& basis = probe.basis_names();
    const std::vector<std::string> minerals = probe.GetMineralNames();
    const std::vector<std::vector<double>> M = probe.GetMineralStoichiometry();
    REQUIRE(M.size() == minerals.size());
    REQUIRE(minerals.size() == 3);
    for (const auto& row : M)
    {
        REQUIRE(row.size() == basis.size());
    }

    // Moles of each basis species released by dissolving one mole, by the names the solver
    // gives its basis species (upper case without charge). Carbonates take one H+ to give
    // HCO3- (CaCO3 + H+ = Ca+2 + HCO3-); anhydrite gives Ca+2 and SO4-2. Every other basis
    // species, Na, K, Cl and the water-forming H of anhydrite included, must be 0.
    const std::map<std::string, std::map<std::string, double>> expected = {
        {"CALCITE", {{"CA", 1.0}, {"HCO3", 1.0}, {"H", -1.0}}},
        {"ANHYDRITE", {{"CA", 1.0}, {"SO4", 1.0}}},
        {"MAGNESITE", {{"MG", 1.0}, {"HCO3", 1.0}, {"H", -1.0}}},
    };

    std::string listing;
    for (std::size_t i = 0; i < basis.size(); ++i) listing += basis[i] + " ";
    INFO("basis: " << listing);

    for (std::size_t j = 0; j < minerals.size(); ++j)
    {
        std::string name = minerals[j];
        for (auto& ch : name) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
        INFO("mineral " << minerals[j]);
        const auto it = expected.find(name);
        REQUIRE(it != expected.end());
        std::size_t matched = 0;
        for (std::size_t i = 0; i < basis.size(); ++i)
        {
            INFO("basis species " << basis[i]);
            const auto coeff = it->second.find(basis[i]);
            const double want = (coeff == it->second.end()) ? 0.0 : coeff->second;
            CHECK(M[j][i] == want);  // integer coefficients, held exactly as doubles
            if (coeff != it->second.end()) ++matched;
        }
        // Every expected species must be in the basis, or the loop above checked 0 against 0.
        CHECK(matched == it->second.size());
    }

    // Rate minerals come first in mineral_names, then the buffers (the order of pos_min_); the
    // order among the rate minerals is the solver's own, so only the buffer's place is checked.
    std::string last = minerals[2];
    for (auto& ch : last) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    CHECK(last == "MAGNESITE");
}
