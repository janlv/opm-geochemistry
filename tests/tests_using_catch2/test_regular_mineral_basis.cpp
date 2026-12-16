// Regression test for the regular mineral basis of the lookup-table path (BasVec constructor,
// select_regular_mineral_basis()).
//
// Chemistry: without charge balance H+ is a candidate basis species for a mineral. With sulphate in
// the water, anhydrite takes Ca+2, and calcite (Ca+2 + HCO3- - H+) and magnesite (Mg+2 + HCO3- - H+)
// were left with H+ and HCO3-, on which both read (-1, +1): the matrix behind sm_min_ was singular.
//
// The lookup-table path of CGeoChemIF::SolveChem_I (interpolate > 0) stores only the change of the
// water and gets the mineral change from it with BasVec::sm_min_ (update_ctot_and_ctot_mineral). With
// the singular matrix sm_min_ held entries of 1e20 and the mineral changes came out as +-1e3..1e4,
// equal and opposite for calcite and magnesite. The table-off path takes the mineral change from the
// solver directly and was never affected, so it is the reference here.
//
// A transport caller (pyFlow) drives this through TransportCellChemistry, which is built only into the
// Python module (its interface takes Python objects). SingleCellSolver below repeats the C++ steps of
// TransportCellChemistry::initialize(), then calls CGeoChemIF::SolveChem_I, the routine
// TransportCellChemistry::solve() hands every cell to.

#include <catch2/catch.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <opm/simulators/geochemistry/GeoChemIF.h>

namespace
{

// Basis order of the caller's species_order; ctot below follows it.
const std::vector<std::string> SPECIES_ORDER = {"Ca", "Cl", "H", "HCO3", "K", "Mg", "Na", "SO4"};

// Kinetic rate rows of docs/tutorials/geochemx/rate/input_files/swII_rate.dat:
// mineral  wt-frac Sg log_af Ea_1 k_1 Ea_2 k_2 n m
const std::string RATE_CALCITE   = "calcite 1 5220 0 37.8e3 1.54e-6 35.4e3 0.52 1 1";
const std::string RATE_MAGNESITE = "magnesite 0 1 0 60e3 5.48e-11 0.0 0.0 1 1";
const std::string RATE_ANHYDRITE = "anhydrite 0 1 0 0 5e-8 0.0 0.0 1 1";

/** The solver input with the given RATE rows and two waters of the repository's own inputs,
 *  both without their "pH 7 charge" line (no charge balance, H is total H): the formation water
 *  "solution 0" of RunGeoChem/cases_transport/Test_rate_and_equilibrium_minerals.hpp (no
 *  sulphate) and the injected brine "solution 1" of docs/tutorials/geochemx/rate/input_files/
 *  swII_rate.dat (sulphate 0.024). */
std::string solver_input(const std::vector<std::string>& rate_rows, int interpolate)
{
    std::string text = "debug 0\ninterpolate " + std::to_string(interpolate) + "\n";
    text += R"(CHEMTOL
1e-7 1e-8
/end
geochem
RATE
)";
    for (const auto& row : rate_rows) text += row + "\n";
    text += R"(/end
SOLUTION formation
Ca 0.013
Cl 0.623
H 1
HCO3 0.002
K 0.01
Mg 0.0445
Na 0.5
/end
SOLUTION injected
Ca 0.013
Cl 0.1251
H 1
HCO3 0.002
K 0.01
Mg 0.0445
Na 0.05
SO4 0.024
/end
/end
)";
    return text;
}

/** CGeoChemIF set up as TransportCellChemistry::initialize() does it, without the Python types. */
class SingleCellSolver final : public CGeoChemIF
{
  public:
    SingleCellSolver(const std::vector<std::string>& rate_rows, int interpolate)
    {
        const std::string text = solver_input(rate_rows, interpolate);
        std::istringstream input(text);
        ptrInputReader_->read(input);
        set_geochemical_database_modifications_from_user_input();
        geoChemPhases_.resetFromInputStream(input);
        create_ICS_full(SPECIES_ORDER);

        // The splay-tree resolution must be set before the solver and the trees are allocated.
        ICS_full_->INTERPOLATE_ = interpolate;
        ICS_full_->PRINT_DEBUG_CHEM_ = 0;
        logger_.setLogLevel(LogLevel::error);
        ICS_full_->possibly_change_inconsistent_options();
        allocate_memory_for_solver_and_splay_tree_etc();
        modify_selected_solver_options(*GCS_);

        // The formation water is the initial solution; the other solutions are injected.
        auto [reservoir_phases, injected] = geoChemPhases_.GetReservoirAndInjected("SOLUTION FORMATION");
        AddPhases(reservoir_phases, "RESERVOIR");
        for (const auto& name : injected) AddAqueousSolution(name);
        for (std::size_t i = 0; i < ICS_sol_.size(); ++i)
        {
            ICS_sol_[i]->Temp_ = ICS_full_->Temp_;
            ICS_sol_[i]->Pres_ = ICS_full_->Pres_;
            ICS_sol_[i]->charge_balance_ = (i == 0) ? ICS_full_->charge_balance_ : true;
        }
    }

    /** Minerals present in the BasVec the last SolveChem_I() ended on, i.e. the rows of the
     *  sm_min_ that turned the water change into the mineral change (table on). */
    [[nodiscard]] std::vector<std::string> minerals_of_last_solve() const
    {
        const BasVec& V = *GCS_->Vchem_;
        std::vector<std::string> names;
        for (std::size_t i = 0; i < static_cast<std::size_t>(V.size_min_); ++i)
        {
            names.push_back(V.ICS_->SM_mineral_->row_name_[static_cast<std::size_t>(V.pos_min_[i])]);
        }
        std::sort(names.begin(), names.end());
        return names;
    }
};

std::string lower(std::string s)
{
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

struct CallResult
{
    std::map<std::string, double> dm;      // mineral change by (lower-case) mineral name
    std::vector<double> dc;                // water change, ctot in - ctot out, per basis species
    std::vector<std::string> final_minerals;
};

/** Inputs of one TransportCellChemistry::solve() call. */
struct CellCall
{
    std::vector<double> ctot;                   // total basis concentrations, SPECIES_ORDER
    std::map<std::string, double> inventory;    // mineral inventory by lower-case name; others 0
    double temperature;                         // K
    double pressure;                            // Pa
    double dt;                                  // s
    double pH;
};

/** One SolveChem_I call on a fresh solver, table on (interpolate > 0) or off (0). */
CallResult solve_once(const CellCall& call, const std::vector<std::string>& rate_rows,
                      int interpolate)
{
    SingleCellSolver solver(rate_rows, interpolate);

    std::vector<double> ctot = call.ctot;
    REQUIRE(solver.numberOfBasisSpecies() == ctot.size());
    std::vector<double> ctot_ads(ctot.size(), 0.0);

    const auto names = solver.GetMineralNames();
    std::vector<double> ctot_min(names.size(), 0.0);  // in: inventory, out: change
    std::vector<double> log_a_min(names.size(), 0.0);
    for (std::size_t i = 0; i < names.size(); ++i)
    {
        const auto it = call.inventory.find(lower(names[i]));
        if (it != call.inventory.end()) ctot_min[i] = it->second;
    }

    const double porosity = 0.5;                    // not read by the solve
    const double surface_area = solver.GetSurfaceArea();
    const double frac_DL = 0.0;                     // no surface species, no diffuse layer
    double pH = call.pH;
    double sigma = 0.0;
    double psi = 0.0;

    solver.SolveChem_I(ctot.data(), ctot_ads.data(), ctot_min.data(), log_a_min.data(),
                       call.temperature, call.pressure, porosity, call.dt, surface_area, frac_DL,
                       {1.0, 1.0, 1.0}, pH, sigma, psi);

    CallResult result;
    for (std::size_t i = 0; i < names.size(); ++i) result.dm[lower(names[i])] = ctot_min[i];
    for (std::size_t i = 0; i < ctot.size(); ++i) result.dc.push_back(call.ctot[i] - ctot[i]);
    result.final_minerals = solver.minerals_of_last_solve();
    return result;
}

/** One cell of an injection of the brine into the formation water: 70 % brine, 30 % formation
 *  water (rounded to six digits), at 130 C and 290 bar, holding calcite only (27 mol per litre
 *  of water). The water holds sulphate (0.0168); magnesite and then anhydrite become
 *  supersaturated inside the call, which ends on all three. Before the fix this call returned
 *  anhydrite, calcite, magnesite = +3360, -3360, +3360 with the table on, against 2.2e-5,
 *  -4.2e-4, 7.4e-4 with it off.
 *
 *  The size of the blow-up is 1e20 times the rounding residual of dH + dHCO3, so it depends on
 *  the last bits of the inputs and can be exactly 0 for other ones. The check that fails
 *  without the fix is that the table-on result disagrees with the table-off one. */
const CellCall MIXED_CELL = {
    {0.013, 0.27447, 1.0, 0.002, 0.01, 0.0445, 0.185, 0.0168},
    {{"calcite", 27.0}},
    403.15, 2.9e7, 3000.0, 7.0};

double max_abs(const std::vector<double>& v)
{
    double m = 0.0;
    for (double x : v) m = std::max(m, std::fabs(x));
    return m;
}

/** The two properties the fix restores, for one mineral set. */
void check_table_path(const std::vector<std::string>& rate_rows,
                      const std::vector<std::string>& expected_final_minerals)
{
    const CallResult on = solve_once(MIXED_CELL, rate_rows, /*interpolate=*/ 100);
    const CallResult off = solve_once(MIXED_CELL, rate_rows, /*interpolate=*/ 0);

    // The call must end on the mineral set under test, or the test would pass without reaching it.
    REQUIRE(on.final_minerals == expected_final_minerals);
    REQUIRE(off.final_minerals == expected_final_minerals);

    // (1) Size. The table path computes dm = sm_min_ * dc over one basis species per mineral.
    // With a regular choice sm_min_ is the inverse of an at most 3x3 matrix of coefficients 0 and
    // +-1: its entries are cofactors (|.| <= 2) over a determinant (|.| >= 1), so each |dm| is
    // at most 3 * 2 * max|dc|. The singular choice gave 1e6 times the water change.
    const double dc_max = max_abs(on.dc);
    REQUIRE(dc_max > 0.0);
    const double bound = 6.0 * dc_max;

    // (2) Agreement with the table-off path, which reads the mineral change from the solver. Both
    // runs solve the same system to the mass-balance tolerance of chemtol (1e-7); the two mineral
    // changes then differ by that order, far below the water change itself (~1e-3 here).
    const double tol = 1.0e-3 * dc_max;

    for (const auto& [name, dm_on] : on.dm)
    {
        const double dm_off = off.dm.at(name);
        INFO("mineral " << name << ": table on " << dm_on << ", table off " << dm_off
                        << ", max water change " << dc_max);
        CHECK(std::isfinite(dm_on));
        CHECK(std::fabs(dm_on) <= bound);
        CHECK(std::fabs(dm_on - dm_off) <= tol);
    }
}

}  // namespace

TEST_CASE("Lookup-table path: mineral change from the water change with a regular mineral basis")
{
    SECTION("Sulphate water with anhydrite, calcite and magnesite (singular before the fix)")
    {
        check_table_path({RATE_CALCITE, RATE_MAGNESITE, RATE_ANHYDRITE},
                         {"ANHYDRITE", "CALCITE", "MAGNESITE"});
    }

    SECTION("Sulphate water with anhydrite and calcite only (always regular)")
    {
        check_table_path({RATE_CALCITE, RATE_ANHYDRITE}, {"ANHYDRITE", "CALCITE"});
    }
}
