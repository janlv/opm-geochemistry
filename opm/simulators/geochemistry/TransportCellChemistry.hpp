#ifndef TRANSPORT_CELL_CHEMISTRY_HPP
#define TRANSPORT_CELL_CHEMISTRY_HPP

#include <opm/simulators/geochemistry/GeoChemIF.h>

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <array>
#include <string>
#include <vector>

namespace py = pybind11;

// Status codes of pygeochem_solve_raw(). A non-converged solver run is not an error: it is
// handled inside SolveChem_I() (the cell's totals handed back with zero mineral change, counted
// in statistics()["not_converged"]) and the entry returns PYGEOCHEM_RAW_OK, as solve() returns
// normally in that case. A non-zero status names the Python exception that solve() raises for
// the same C++ exception (pybind11's translation); the message is in raw_error(). Example: a
// temperature outside the water model's range throws std::domain_error, a ValueError from
// solve(), status PYGEOCHEM_RAW_VALUE_ERROR from the entry.
constexpr int PYGEOCHEM_RAW_OK = 0;
constexpr int PYGEOCHEM_RAW_RUNTIME_ERROR = 1;   // other std::exception, or none: RuntimeError
constexpr int PYGEOCHEM_RAW_VALUE_ERROR = 3;     // domain_error, invalid_argument, length_error, range_error
constexpr int PYGEOCHEM_RAW_INDEX_ERROR = 4;     // out_of_range
constexpr int PYGEOCHEM_RAW_OVERFLOW_ERROR = 5;  // overflow_error
constexpr int PYGEOCHEM_RAW_MEMORY_ERROR = 6;    // bad_alloc

class TransportCellChemistry;

/**
 * C entry of one cell's solve, for callers that hold no Python objects per cell (pyFlow's
 * compiled transport kernels call it through a function pointer, D-14 in pyFlow).
 *
 * Does what TransportCellChemistry::solve() does for one cell, through the same body
 * (solve_cell()): the same SolveChem_I() call, the same counters behind statistics(),
 * mass_phase {1, 1, 1} (solve() with mass_phase None). The rows are raw float64 pointers,
 * contiguous: ctot and ctot_ads of the basis size, ctot_min and log_a_min of the mineral count
 * (not read when the model has no minerals), surface_state = (pH, sigma, psi). ctot_min is handed
 * absolute mineral amounts and overwritten with the mineral change, as in solve(). Temperature in
 * K, pressure in Pa, dt in seconds.
 *
 * Never lets an exception cross the C boundary: it is caught, its message stored on the solver
 * (TransportCellChemistry::raw_error()) and a non-zero status returned. Touches no Python
 * object, so it does not need the GIL; a caller must not call it on one solver from two threads at once (the
 * solver's scratch buffers and lookup table are shared).
 */
extern "C" int pygeochem_solve_raw(void* solver,
                                   double* ctot,
                                   double* ctot_ads,
                                   double* ctot_min,
                                   double* log_a_min,
                                   double* surface_state,
                                   double temperature,
                                   double pressure,
                                   double dt,
                                   double surface_area,
                                   double dl_scale) noexcept;

/**
 * The chemistry of one transport cell over one time step, for a caller that does the transport
 * itself and holds every cell's state (pyFlow). Contrast: EquilibriumSolver solves one water
 * without a time step, OneDimensionalTransportSolver does its own transport.
 *
 * initialize() reads the input once and returns a template per solution (the initial water with
 * the rock under "RESERVOIR", every other water under its input block name, e.g. "SOLUTION
 * INJECTOR"); solve() then takes one cell's rows, solves, and writes the result into the same
 * rows. The cells' state lives with
 * the caller.
 *
 * The input is the text of an input file in the solver's own format (the content, not a file
 * name), read through the same readers as EquilibriumSolver::solve(): keyword lines "key value"
 * (case-insensitive; the value is the first word after the key) and blocks, a block keyword
 * line followed by its lines and closed by a line "/end". The database blocks (BASIS_SPECIES,
 * SECONDARY_SPECIES, ...) and CHEMTOL stand at the top level; the phases (SOLUTION <name>,
 * RATE, EQUILIBRIUM_PHASES, IEXCHANGE, COMPLEX, GAS_PHASE) inside the main block "geochem",
 * closed by its own "/end". Blank lines and lines starting with '#', '*' or '-' are comments.
 * Keywords read by this class: interpolate (splay-tree bins per decade, 0 = table off),
 * interpolate_pressure_bin_bar, interpolate_max_nodes, temp (degrees Celsius), pres (Pa) and
 * debug; the solver core reads add_species, numericaljacobian and force_mbal. Between calls the class keeps the lookup table (interpolate > 0), whose answer for
 * a cell depends on what earlier calls stored, and the counters behind statistics().
 *
 * What a second caller would trip over:
 *  - ctot_min goes in as the cell's mineral amounts and comes back as their change over the
 *    step (new minus old), not as the new amounts. The caller books the change.
 *  - The input key "temp" of initialize() is in degrees Celsius; solve() takes the temperature
 *    in kelvin (and the pressure in Pa, dt in seconds).
 *  - The templates' pH, sigma and psi are always 7, 0 and 0 (InitChemData's start values),
 *    whatever the input says of the water; pyFlow equilibrates its cells with solve() at dt = 0
 *    before the first step.
 *  - A solve whose mass balance does not converge is not an error: solve() returns normally and
 *    the C entry returns status 0, with the totals handed back unchanged and a zero mineral
 *    change. It is counted in statistics()["not_converged"]; the caller has to read that.
 *  - porosity acts only in initialize(), where it converts the minerals' weight fractions into
 *    amounts per litre of pore volume (template "minerals_per_phi"). solve() takes none: the
 *    solver does not read one.
 *  - Cells solved in sequence on one solver give what one solver per cell gives: the solver
 *    starts the surface potential at 0 in every solve (GCSolver::SolveChem_ST()).
 *  - One solver, one thread: solve() and the C entry share the solver's scratch buffers.
 */
class TransportCellChemistry : public CGeoChemIF
{
public:
    TransportCellChemistry() = default;

    // Cell porosity as pybind11 hands it: C-contiguous float64, any other array or sequence
    // converted (a float32 INIT PORO becomes the same doubles), a float64 array taken as it is.
    using CellPorosity = py::array_t<double, py::array::c_style | py::array::forcecast>;

    // input: the solver input in its own file format, as text (a Python str); see the class
    // comment. Any other Python type raises TypeError.
    py::dict initialize(py::object input,
                        CellPorosity porosity,
                        py::object species_order,
                        const std::string& initial_solution);

    // ctot_min is passed in as absolute mineral amounts and overwritten with mineral deltas.
    void solve(py::array_t<double> ctot,
               py::array_t<double> ctot_ads,
               py::array_t<double> ctot_min,
               py::array_t<double> log_a_min,
               py::array_t<double> surface_state,
               double temperature,
               double pressure,
               double dt,
               double surface_area,
               double dl_scale,
               py::object mass_phase);

    // Counts of solve() calls, solver runs, non-converged runs and splay-tree use since
    // the last initialize(); see the definition for the meaning of each entry.
    py::dict statistics() const;

    // The message of the last exception pygeochem_solve_raw() caught (empty before the first).
    const std::string& raw_error() const { return raw_error_; }

private:
    friend int pygeochem_solve_raw(void*, double*, double*, double*, double*, double*,
                                   double, double, double, double, double) noexcept;

    // The body shared by solve() and pygeochem_solve_raw(): one cell on raw pointers, no Python
    // object touched. surface_state holds (pH, sigma, psi) in and out. May throw.
    void solve_cell(double* ctot,
                    double* ctot_ads,
                    double* ctot_min,
                    double* log_a_min,
                    double* surface_state,
                    double temperature,
                    double pressure,
                    double dt,
                    double surface_area,
                    double dl_scale,
                    const std::array<double, 3>& mass_phase);

    void ensure_solver_ready() const;
    std::array<double, 3> parse_mass_phase(py::object mass_phase_obj) const;

    py::dict build_templates(const double* porosity, std::size_t no_cells);

private:
    // solve() and pygeochem_solve_raw() calls since initialize(); the rest live in CGeoChemIF
    std::size_t calls_{0};
    std::string raw_error_;  // set by pygeochem_solve_raw() when it catches an exception
};

// Adds the class to the Python module (called from opm/simulators/GeochemPythonInterface.py.cxx).
// The class takes and returns Python objects, so it is compiled into the module only, not into
// the core library, which stays free of pybind11.
void export_TransportCellChemistry(py::module& m);

#endif
