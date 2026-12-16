// Regression test: a lookup-table hit dissolved a mineral the caller handed as 0 (pyFlow D-49).
//
// Physics. CGeoChemIF::SolveChem_I with the lookup table on (interpolate > 0) keeps one splay tree
// per mineral set (the minerals the caller holds, ctot_min > 0) and keys its nodes by the binned
// water (100 bins per decade of each basis total), dt, temperature and log activities. The mineral
// change is derived from the stored water change with the mineral basis (sm_min_) of the set the
// solve ended on. A cell holding no anhydrite whose solve finds anhydrite supersaturated seeds it
// (ZERO_THRESHOLD) and ends on {anhydrite, calcite}. Before the fix the call then searched the tree
// of {anhydrite, calcite} with the same water key, a tree shared with cells that HOLD anhydrite: a
// node stored by a cell that dissolved anhydrite (its water on the undersaturated side of the same
// bin) was replayed, and the cell holding none came back with -3.95e-6 mol/L of anhydrite (moles
// conserved by the water, inventory below zero). The table-off solve of the same inputs
// precipitates +1.03e-5.
//
// The three calls are recorded to the last bit from a pyFlow run of its thermal test case (the
// waters SOLUTION RESERVOIR and SOLUTION INJECTOR below, the table at 100 bins), steps 35 and 36:
//   STORE  holds anhydrite 6.8e-5 and calcite 51 and dissolves anhydrite (stores the node);
//   EVENT  holds calcite only, same table key, the first call of the run that went negative;
//   AGAIN  holds calcite only, same table key, the next such call (must hit EVENT's node).
//
// TransportCellChemistry is built only into the Python module, so SingleCellSolver repeats the C++ steps
// of TransportCellChemistry::initialize() (the pattern of test_regular_mineral_basis) and calls
// SolveChem_I, the routine TransportCellChemistry::solve() runs.

#include <catch2/catch.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <opm/simulators/geochemistry/GeoChemIF.h>

namespace
{

// Basis order pyFlow passes as species_order for the fixture; ctot below follows it.
const std::vector<std::string> SPECIES_ORDER = {"H", "Na", "SO4", "K", "Cl", "Ca", "HCO3", "Mg"};

// The solver input pyFlow sends for its thermal test case, blocks only (the
// keywords are added per solver below): the database blocks and CHEMTOL, then the phases
// (minerals, solutions) in the main block "geochem", closed by the last "/end".
const std::string FIXTURE_BLOCKS = R"(BASIS_SPECIES
SCN- 5 58.08 / HKF 909090 9 /
/end
CHEMTOL
1e-7 1e-8
/end
SECONDARY_SPECIES
GCaCO3- = GCa+ + HCO3- - H+ / ANA 7.01 /
GCaOH  = GCa+ - H+ / ANA 12.9 /
GCaHCO3 = GCa+ + HCO3- / ANA -1.04/
GCaSO4- = GCa+ + SO4-2 / ANA -2.1 /
GCO3H   = GCO3- + H+ / ANA -4.9 /
GCO3Ca+ = GCO3- + Ca+2 / ANA -1.741 /
GCO3Mg+ = GCO3- + Mg+2 / ANA -1.73 /
/end
geochem
RATE
calcite 1 1 0 3.78e+04 3.96e-04 8.4e+03 0.0517 1 1
magnesite 0 1 0 6.00e+04 2.72e-10 0.0     0.0    2 1
anhydrite 0 1 0 6.00e+04 1.98e-09 0.0     0.0    1 1
/end
SOLUTION INJECTOR
H 1
Na 0.12
SO4 0.03
K 0.001
Cl 0.13
Ca 0.05
HCO3 0.005
Mg 1e-08
/end
SOLUTION RESERVOIR
H 1
Na 0.048
SO4 0.024
K 0.024
Cl 0.024
Ca 1e-08
HCO3 1e-08
Mg 1e-08
/end
/end
)";

/** CGeoChemIF set up as TransportCellChemistry::initialize() does it, without the Python types. */
class SingleCellSolver final : public CGeoChemIF
{
  public:
    explicit SingleCellSolver(int interpolate)
    {
        const std::string text = "debug 0\nequilibrate 1\nnumericaljacobian 0\ninterpolate "
                                 + std::to_string(interpolate) + "\n" + FIXTURE_BLOCKS;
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

        auto [reservoir_phases, injected] = geoChemPhases_.GetReservoirAndInjected("SOLUTION RESERVOIR");
        AddPhases(reservoir_phases, "RESERVOIR");
        for (const auto& name : injected) AddAqueousSolution(name);
        for (std::size_t i = 0; i < ICS_sol_.size(); ++i)
        {
            ICS_sol_[i]->Temp_ = ICS_full_->Temp_;
            ICS_sol_[i]->Pres_ = ICS_full_->Pres_;
            ICS_sol_[i]->charge_balance_ = (i == 0) ? ICS_full_->charge_balance_ : true;
        }
    }

    [[nodiscard]] std::size_t solver_runs() const { return solve_chem_counters_.solver_runs; }
    [[nodiscard]] std::size_t tree_hits() const { return solve_chem_counters_.tree_hits; }
    /** TransportCellChemistry::solve()'s diffuse-layer fraction for the scale pyFlow passed. */
    [[nodiscard]] double frac_dl(double surface_area, double dl_scale) const
    {
        return (surface_area > 0.0 && ICS_full_->d_DL_ > 0.0 && dl_scale > 0.0)
               ? 1.0e-6 * surface_area * ICS_full_->d_DL_ * dl_scale : 0.0;
    }
};

/** Inputs of one TransportCellChemistry::solve() call as pyFlow made it. */
struct CellCall
{
    std::vector<double> ctot;   // total basis concentrations, SPECIES_ORDER, mol/L water
    std::vector<double> held;   // mineral inventory, solver order (anhydrite, calcite, magnesite)
    double pH;                  // pH handed in (surface_state[0])
    double pressure;            // Pa
    double dt;                  // s
    double dl_scale;            // adsorbed_to_solver_scale pyFlow passed
};

// pyFlow hands the temperature as float32(403.15) K; the solver receives this double.
constexpr double TEMPERATURE = 403.1499938964844;

const CellCall STORE = {
    {1.0001760814663567, 0.06602142537052672, 0.015825699637384807, 0.018253083146527047,
     0.05051976464486645, 0.0026492364800306, 0.0010745490471281603, 1.0002527089520012e-08},
    {6.78868406260373e-05, 50.85318382672072, 0.0},
    6.912594975427754, 16944494.0, 383911.11890203133, 0.5107805030054058};
const CellCall EVENT = {
    {1.000176498537065, 0.065978109584926, 0.015886828638460894, 0.018287173445750416,
     0.050431964829139836, 0.0026560155067280296, 0.001069407522162296, 1.000767624306306e-08},
    {0.0, 49.7301646195439, 0.0},
    6.944895092713131, 16948958.0, 379115.22271589364, 0.4995005984340661};
const CellCall AGAIN = {
    {1.0001763396023235, 0.06597710219391457, 0.015887398533137316, 0.0182870092638594,
     0.05043105832087125, 0.002656787674332794, 0.0010695376847051777, 1.00075526869283e-08},
    {0.0, 49.72996642947355, 0.0},
    6.944895092713131, 16948966.0, 379114.0083269961, 0.49949860776284166};

struct CallResult
{
    std::vector<double> dm;         // mineral change, after - before (positive = precipitated)
    std::vector<double> water;      // ctot after the call
    std::size_t solver_runs{0};     // solver runs of this call
    std::size_t tree_hits{0};       // table hits of this call
};

/** One SolveChem_I call on the given solver. */
CallResult solve(SingleCellSolver& solver, const CellCall& call)
{
    std::vector<double> ctot = call.ctot;
    REQUIRE(solver.numberOfBasisSpecies() == ctot.size());
    std::vector<double> ctot_ads(ctot.size(), 0.0);
    std::vector<double> ctot_min = call.held;  // in: inventory, out: change
    REQUIRE(solver.GetMineralNames().size() == ctot_min.size());
    std::vector<double> log_a_min(ctot_min.size(), 0.0);

    const double porosity = 0.5;
    const double surface_area = 1.0;  // what pyFlow passed
    double pH = call.pH;
    double sigma = 0.0;
    double psi = 0.0;

    const std::size_t runs0 = solver.solver_runs();
    const std::size_t hits0 = solver.tree_hits();
    solver.SolveChem_I(ctot.data(), ctot_ads.data(), ctot_min.data(), log_a_min.data(),
                       TEMPERATURE, call.pressure, porosity, call.dt, surface_area,
                       solver.frac_dl(surface_area, call.dl_scale), {1.0, 1.0, 1.0}, pH, sigma, psi);
    return {ctot_min, ctot, solver.solver_runs() - runs0, solver.tree_hits() - hits0};
}

/** The same call alone on a fresh solver with the table off: the reference. */
CallResult solve_table_off(const CellCall& call)
{
    SingleCellSolver off(/*interpolate=*/ 0);
    return solve(off, call);
}

}  // namespace

TEST_CASE("Lookup-table hit does not dissolve a mineral the caller does not hold (D-49)")
{
    REQUIRE(SingleCellSolver(0).GetMineralNames()
            == std::vector<std::string>{"anhydrite", "calcite", "magnesite"});
    constexpr std::size_t ANHYDRITE = 0;

    SingleCellSolver on(/*interpolate=*/ 100);

    // The node that used to be replayed: a cell holding anhydrite that dissolves it.
    const CallResult store = solve(on, STORE);
    REQUIRE(store.solver_runs == 1);
    REQUIRE(store.dm[ANHYDRITE] < 0.0);

    // EVENT misses the tree of {calcite} and must be solved as with the table off, over the
    // seeded mineral: the same water and, through sm_min_, the same mineral change to rounding.
    const CallResult event = solve(on, EVENT);
    const CallResult event_off = solve_table_off(EVENT);
    INFO("EVENT anhydrite: table on " << event.dm[ANHYDRITE] << ", off " << event_off.dm[ANHYDRITE]);
    CHECK(event.tree_hits == 0);
    CHECK(event_off.dm[ANHYDRITE] > 0.0);  // the solve precipitates anhydrite
    CHECK(event.dm[ANHYDRITE] >= 0.0);
    for (std::size_t i = 0; i < EVENT.ctot.size(); ++i)
    {
        INFO("basis species " << SPECIES_ORDER[i]);
        CHECK(event.water[i] == Approx(event_off.water[i]).epsilon(1e-12).margin(1e-18));
    }
    for (std::size_t j = 0; j < EVENT.held.size(); ++j)
    {
        CHECK(event.dm[j] == Approx(event_off.dm[j]).epsilon(1e-6).margin(1e-15));
    }

    // AGAIN is a hit on EVENT's node: no solver run, anhydrite not dissolved, and the water within
    // the table's binning of its own table-off solve (100 bins per decade: 2.3 % per total).
    const CallResult again = solve(on, AGAIN);
    const CallResult again_off = solve_table_off(AGAIN);
    INFO("AGAIN anhydrite: table on " << again.dm[ANHYDRITE] << ", off " << again_off.dm[ANHYDRITE]);
    CHECK(again.tree_hits == 1);
    CHECK(again.solver_runs == 0);
    CHECK(again.dm[ANHYDRITE] >= 0.0);
    const double bin_width = std::pow(10.0, 1.0 / 100.0) - 1.0;
    for (std::size_t i = 0; i < AGAIN.ctot.size(); ++i)
    {
        INFO("basis species " << SPECIES_ORDER[i]);
        CHECK(std::fabs(again.water[i] - again_off.water[i]) <= bin_width * AGAIN.ctot[i]);
    }
}
