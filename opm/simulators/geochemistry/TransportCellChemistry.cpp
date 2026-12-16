#include <opm/simulators/geochemistry/TransportCellChemistry.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <new>
#include <sstream>
#include <stdexcept>
#include <type_traits>

#include <opm/simulators/geochemistry/Common/Enums.hpp>
#include <opm/simulators/geochemistry/Utility/HelpfulStringMethods.hpp>

namespace {

void require_c_contig_vector(const py::array& arr, std::size_t expected, const char* label)
{
    if (arr.ndim() != 1 || static_cast<std::size_t>(arr.size()) != expected)
    {
        throw std::runtime_error(std::string("TransportCellChemistry: Unexpected size for ") + label);
    }
    const py::buffer_info info = arr.request();
    if (info.format != py::format_descriptor<double>::format())
    {
        throw std::runtime_error(std::string("TransportCellChemistry: ") + label + " must be float64");
    }
    if (!arr.flags() || !((arr.flags() & py::array::c_style) == py::array::c_style))
    {
        throw std::runtime_error(std::string("TransportCellChemistry: ") + label + " must be C-contiguous");
    }
}

/**
 * A new C-order float64 array of shape (rows, cols), zero-filled, with its strides given in
 * bytes. The strides are not left to pybind11: a pip build of this package compiles against
 * the system's pybind11 when CMake finds one (for example 2.11.1), and pybind11 before 2.12
 * reads the item size from NumPy 1's descriptor layout, so under NumPy 2 the strides it computes
 * itself are wrong and writes through them land in the wrong places (the list of per-porosity
 * mineral vectors this class returned before came back with wrong values).
 */
py::array_t<double> new_array(std::size_t rows, std::size_t cols)
{
    const auto r = static_cast<py::ssize_t>(rows);
    const auto c = static_cast<py::ssize_t>(cols);
    const auto item = static_cast<py::ssize_t>(sizeof(double));
    py::array_t<double> array({r, c}, {c * item, item});
    std::fill_n(array.mutable_data(), rows * cols, 0.0);
    return array;
}

/** A 1-D float64 copy of values (see new_array() for the strides). */
py::array_t<double> copy_to_array(const std::vector<double>& values)
{
    const auto n = static_cast<py::ssize_t>(values.size());
    py::array_t<double> array({n}, {static_cast<py::ssize_t>(sizeof(double))});
    std::copy(values.begin(), values.end(), array.mutable_data());
    return array;
}

std::vector<std::string> parse_species_order(py::object candidate)
{
    std::vector<std::string> result;
    if (py::isinstance<py::none>(candidate))
    {
        return result;
    }
    if (!py::isinstance<py::sequence>(candidate))
    {
        throw std::runtime_error("species_order must be a sequence or None.");
    }
    py::sequence seq = candidate.cast<py::sequence>();
    result.reserve(seq.size());
    for (auto entry : seq)
    {
        result.push_back(py::cast<std::string>(entry));
    }
    return result;
}

/**
 * A lookup-table option as read from the input text: the whole value must be a
 * number of the type, and not negative. A YAML value such as 1e6 reaches the solver as "1e6";
 * std::stoll alone would read it as 1 and clear the table at every call, and "-1" through an
 * unsigned parse would become no limit. Throws std::invalid_argument (ValueError in Python) once,
 * at initialize().
 */
template <typename T>
T parse_table_option(const char* name, const std::string& text)
{
    std::size_t used = 0;
    T value{};
    try
    {
        if constexpr (std::is_same_v<T, double>) value = std::stod(text, &used);
        else value = std::stoll(text, &used);
    }
    catch (const std::exception&)
    {
        used = 0;
    }
    if (used == 0 || used != text.size() || !(value >= 0))
    {
        throw std::invalid_argument(std::string("TransportCellChemistry::initialize(): ") + name
                                    + " must be a number >= 0"
                                    + (std::is_same_v<T, double> ? "" : ", written as a whole number")
                                    + ", got '" + text + "'.");
    }
    return value;
}

} // namespace

py::dict TransportCellChemistry::initialize(py::object input,
                                            CellPorosity porosity,
                                            py::object species_order,
                                            const std::string& initial_solution)
{
    // At least one cell: a template's water and mineral activities are read from the solution
    // data that the conversion of the first cell's porosity fills (build_templates()).
    if (porosity.ndim() != 1 || porosity.size() == 0)
    {
        throw std::invalid_argument("TransportCellChemistry::initialize(): porosity must be a 1-D "
                                    "array with one value per cell, at least one cell.");
    }

    // statistics() counts from here; the splay trees are rebuilt empty further down
    // (allocate_memory_for_solver_and_splay_tree_etc()), so their totals restart too.
    calls_ = 0;
    solve_chem_counters_ = SolveChemCounters{};

    // The input is the text of an input file, read as EquilibriumSolver::solve() reads one:
    // the keywords this class reads through a header reader, the solver's own keywords and
    // the database blocks through ptrInputReader_, the phases (solutions, minerals, exchanger,
    // surface) through geoChemPhases_. Each reader rewinds the stream when it is done.
    if (!py::isinstance<py::str>(input))
    {
        throw py::type_error("TransportCellChemistry::initialize(): input must be a str holding the "
                             "solver input in its file format (the text, not a file name), got "
                             + std::string(py::str(py::type::of(input).attr("__name__"))) + ".");
    }
    const std::string input_text = input.cast<std::string>();
    // The phase reader (GeoChemPhases) reads the phases inside the main block "geochem"; without
    // it the readers end the process (exit(1)), so a text without that line is refused here.
    {
        std::istringstream lines(input_text);
        bool has_main_block = false;
        for (std::string line; !has_main_block && std::getline(lines, line);)
        {
            const std::vector<std::string> words = split_string(line);
            has_main_block = !words.empty() && to_upper_case(words[0]) == "GEOCHEM";
        }
        if (!has_main_block)
        {
            throw std::invalid_argument("TransportCellChemistry::initialize(): the input has no "
                                        "main block \"geochem\" (a line \"geochem\", the phase "
                                        "blocks, a closing \"/end\").");
        }
    }
    std::istringstream input_stream(input_text);

    // The keywords this class reads, empty when the input does not give them.
    const std::map<std::string, std::string> class_keywords = {
        {"interpolate", ""}, {"interpolate_pressure_bin_bar", ""}, {"interpolate_max_nodes", ""},
        {"temp", ""}, {"pres", ""}, {"debug", ""}};
    InputReader header(class_keywords, /*case_sensitive=*/ false);
    header.read_key_value_pairs(input_stream);
    const auto keyword = [&header](const char* key) { return header.get_simple_keyword_value(key); };

    ptrInputReader_->read(input_stream);
    set_geochemical_database_modifications_from_user_input();
    geoChemPhases_.resetFromInputStream(input_stream);

    const std::vector<std::string> species_order_list = parse_species_order(species_order);
    create_ICS_full(species_order_list);
    if (!ICS_full_)
    {
        throw std::runtime_error("TransportCellChemistry::initialize(): Failed to create initial chemistry state.");
    }


    ICS_full_->INTERPOLATE_ = 0;
    if (const std::string value = keyword("interpolate"); !value.empty())
    {
        ICS_full_->INTERPOLATE_ = std::stoi(value);
    }

    // The lookup table's pressure entry and size limit (SplayTreeKeyCreator,
    // GeochemicalSolutionsManager::tableIsFull()); both act only with interpolate > 0 and are 0
    // (today's table) when absent.
    ICS_full_->TABLE_PRESSURE_BIN_BAR_ = 0.0;
    if (const std::string value = keyword("interpolate_pressure_bin_bar"); !value.empty())
    {
        ICS_full_->TABLE_PRESSURE_BIN_BAR_ = parse_table_option<double>("interpolate_pressure_bin_bar", value);
    }
    ICS_full_->TABLE_MAX_NODES_ = 0;
    if (const std::string value = keyword("interpolate_max_nodes"); !value.empty())
    {
        ICS_full_->TABLE_MAX_NODES_ = static_cast<std::size_t>(
            parse_table_option<long long>("interpolate_max_nodes", value));
    }

    if (const std::string value = keyword("temp"); !value.empty())
    {
        ICS_full_->Temp_ = 273.15 + std::stod(value);  // input in degrees Celsius
    }

    if (const std::string value = keyword("pres"); !value.empty())
    {
        ICS_full_->Pres_ = std::stod(value);  // Pa
    }

    ICS_full_->PRINT_DEBUG_CHEM_ = 0;
    if (const std::string value = keyword("debug"); !value.empty())
    {
        ICS_full_->PRINT_DEBUG_CHEM_ = std::stoi(value);
    }
    if (ICS_full_->PRINT_DEBUG_CHEM_ > 0)
    {
        logger_.setLogLevel(LogLevel::debug);
    }
    else
    {
        logger_.setLogLevel(LogLevel::error);
    }

    ICS_full_->possibly_change_inconsistent_options();

    allocate_memory_for_solver_and_splay_tree_etc();
    modify_selected_solver_options(*GCS_);

    ICS_sol_.clear();
    ICS_sol_data_.clear();

    // The initial water with the rock (minerals, exchanger, surface) is the template
    // "RESERVOIR"; every other aqueous solution of the input is a template of its own name.
    const std::string name_of_reservoir_solution = "SOLUTION " + to_upper_case(initial_solution);
    auto [reservoir_phases, names_of_injected_solutions] = geoChemPhases_.GetReservoirAndInjected(name_of_reservoir_solution);
    const auto& reservoir_types = reservoir_phases.second;
    if (std::find(reservoir_types.begin(), reservoir_types.end(), GeochemicalPhaseType::AQUEOUS_SOLUTION)
        == reservoir_types.end())
    {
        // Without this the reservoir template would hold the rock without a water, and every
        // input solution would be added as an injected one (the caller would have to notice).
        throw std::invalid_argument("TransportCellChemistry::initialize(): initial_solution '"
                                    + initial_solution + "' is not an aqueous solution of the "
                                    "input ('" + name_of_reservoir_solution + "').");
    }
    AddPhases(reservoir_phases, "RESERVOIR");
    for (const auto& solution_name : names_of_injected_solutions)
    {
        AddAqueousSolution(solution_name);
    }

    py::dict templates = build_templates(porosity.data(), static_cast<std::size_t>(porosity.size()));

    py::dict result;
    result["basis_names"] = py::cast(ICS_full_->basis_species_name_);
    result["basis_charges"] = py::cast(GetBasisSpeciesCharges());  // z per basis_names entry
    result["adsorbed_names"] = py::cast(GetAdsorbedSpeciesNames());
    result["mineral_names"] = py::cast(GetMineralNames());
    result["mineral_stoichiometry"] = py::cast(GetMineralStoichiometry());  // [mineral][basis_names]
    result["surface_area"] = py::float_(GetSurfaceArea());
    result["has_adsorbed"] = py::bool_(!GetAdsorbedSpeciesNames().empty());
    result["templates"] = templates;
    return result;
}

void TransportCellChemistry::solve(py::array_t<double> ctot,
                                   py::array_t<double> ctot_ads,
                                   py::array_t<double> ctot_min,
                                   py::array_t<double> log_a_min,
                                   py::array_t<double> surface_state,
                                   double temperature,
                                   double pressure,
                                   double dt,
                                   double surface_area,
                                   double dl_scale,
                                   py::object mass_phase_obj)
{
    ensure_solver_ready();

    // Every row is checked, so the shared body can work on the arrays' own memory: the rows
    // are written in place, as the C entry writes the caller's rows.
    require_c_contig_vector(ctot, no_basis_species_, "ctot");
    require_c_contig_vector(ctot_ads, no_basis_species_, "ctot_ads");
    require_c_contig_vector(log_a_min, no_minerals_, "log_a_min");
    if (no_minerals_ > 0)
    {
        require_c_contig_vector(ctot_min, no_minerals_, "ctot_min");
    }
    require_c_contig_vector(surface_state, 3, "surface_state");

    double* ctot_ptr = ctot.mutable_data();
    double* ctot_ads_ptr = ctot_ads.mutable_data();
    double* log_a_min_ptr = no_minerals_ > 0 ? log_a_min.mutable_data() : nullptr;
    double* ctot_min_ptr = no_minerals_ > 0 ? ctot_min.mutable_data() : nullptr;

    const std::array<double, 3> mass_phase = parse_mass_phase(mass_phase_obj);

    solve_cell(ctot_ptr,
               ctot_ads_ptr,
               ctot_min_ptr,
               log_a_min_ptr,
               surface_state.mutable_data(),
               temperature,
               pressure,
               dt,
               surface_area,
               dl_scale,
               mass_phase);
}

void TransportCellChemistry::solve_cell(double* ctot,
                                        double* ctot_ads,
                                        double* ctot_min,
                                        double* log_a_min,
                                        double* surface_state,
                                        double temperature,
                                        double pressure,
                                        double dt,
                                        double surface_area,
                                        double dl_scale,
                                        const std::array<double, 3>& mass_phase)
{
    // Without minerals SolveChem_I() reads neither row (solve() hands null pointers then too).
    if (no_minerals_ == 0)
    {
        ctot_min = nullptr;
        log_a_min = nullptr;
    }
    double pH = surface_state[0];
    double sigma = surface_state[1];
    double psi = surface_state[2];

    const double effective_frac_dl = (surface_area > 0.0 && ICS_full_->d_DL_ > 0.0 && dl_scale > 0.0)
                                     ? 1.0e-6 * surface_area * ICS_full_->d_DL_ * dl_scale
                                     : 0.0;

    ++calls_;

    // SolveChem_I() does not read its porosity argument (GeoChemIF.cpp, its TODO), so none is
    // taken from the caller: a cell's porosity acts once, in initialize(), where it turns the
    // minerals' weight fractions into amounts per litre of pore volume. Measured: solves handed
    // different porosities return the same bits (pyFlow D-80).
    static constexpr double unread_porosity = 1.0;

    // ctot_min is passed in as absolute mineral amounts but returns mineral deltas.
    SolveChem_I(ctot,
                ctot_ads,
                ctot_min,
                log_a_min,
                temperature,
                pressure,
                unread_porosity,
                dt,
                surface_area,
                effective_frac_dl,
                mass_phase,
                pH,
                sigma,
                psi);

    surface_state[0] = pH;
    surface_state[1] = sigma;
    surface_state[2] = psi;
}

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
                                   double dl_scale) noexcept
{
    // The handle is TransportCellChemistry.raw_handle, the address of the C++ object of a live
    // Python TransportCellChemistry; the caller keeps that object alive while it calls.
    auto* self = static_cast<TransportCellChemistry*>(solver);
    // mass_phase as solve() with mass_phase None.
    static constexpr std::array<double, 3> unit_mass_phase{1.0, 1.0, 1.0};
    // Keep the message; storing it may itself fail (allocation), the status still tells.
    auto keep = [self](const char* message) noexcept
    {
        try { self->raw_error_ = message; } catch (...) {}
    };
    // The status says which Python exception solve() raises for the same C++ exception
    // (pybind11's built-in translation, most derived class first), so that a caller can raise
    // the same type with the same message.
    try
    {
        self->ensure_solver_ready();
        self->solve_cell(ctot, ctot_ads, ctot_min, log_a_min, surface_state, temperature,
                         pressure, dt, surface_area, dl_scale, unit_mass_phase);
        return PYGEOCHEM_RAW_OK;
    }
    catch (const std::bad_alloc& error)        { keep(error.what()); return PYGEOCHEM_RAW_MEMORY_ERROR; }
    catch (const std::domain_error& error)     { keep(error.what()); return PYGEOCHEM_RAW_VALUE_ERROR; }
    catch (const std::invalid_argument& error) { keep(error.what()); return PYGEOCHEM_RAW_VALUE_ERROR; }
    catch (const std::length_error& error)     { keep(error.what()); return PYGEOCHEM_RAW_VALUE_ERROR; }
    catch (const std::out_of_range& error)     { keep(error.what()); return PYGEOCHEM_RAW_INDEX_ERROR; }
    catch (const std::range_error& error)      { keep(error.what()); return PYGEOCHEM_RAW_VALUE_ERROR; }
    catch (const std::overflow_error& error)   { keep(error.what()); return PYGEOCHEM_RAW_OVERFLOW_ERROR; }
    catch (const std::exception& error)        { keep(error.what()); return PYGEOCHEM_RAW_RUNTIME_ERROR; }
    catch (...)
    {
        keep("Caught an unknown exception!");  // pybind11's message for the same case
        return PYGEOCHEM_RAW_RUNTIME_ERROR;
    }
}

/**
 * Counters since the last initialize(), as Python ints:
 *
 *  - calls:         number of solve() calls.
 *  - solver_runs:   number of chemistry solver runs (GCSolver::SolveChem_ST) made by those
 *                   calls. Runs repeated inside the mineral-combination loop of SolveChem_I
 *                   (a new mineral becomes supersaturated) are each counted, so with
 *                   interpolate = 0 this is calls plus those repeats; with interpolate > 0
 *                   it counts only the runs of the calls that missed the splay tree (the
 *                   repeats included).
 *  - not_converged: solver runs whose mass balance did not converge, read right after each
 *                   run. A splay-tree hit runs no solver and is never counted here. With or
 *                   without the splay tree, such a call returns its input unchanged (zero
 *                   mineral change) and nothing is stored in the tree, so a later call with
 *                   the same key runs the solver again.
 *  - tree_nodes:    solutions stored, summed over all splay trees (0 when interpolate = 0);
 *                   since the last clearing when the table has a size limit.
 *  - tree_hits:     calls whose look-up found an existing key, at most one per call (0 when
 *                   interpolate = 0).
 *  - tree_clears:   times the table reached its size limit (interpolate_max_nodes) and every
 *                   tree was emptied (0 without a limit).
 *
 * Reading the counters costs one pass over the trees; solve() only increments integers.
 */
py::dict TransportCellChemistry::statistics() const
{
    const auto trees = solutions_manager_.tree_totals();

    py::dict result;
    result["calls"] = py::int_(calls_);
    result["solver_runs"] = py::int_(solve_chem_counters_.solver_runs);
    result["not_converged"] = py::int_(solve_chem_counters_.not_converged);
    result["tree_nodes"] = py::int_(trees.stored_solutions);
    result["tree_hits"] = py::int_(solve_chem_counters_.tree_hits);
    result["tree_clears"] = py::int_(solutions_manager_.tableClears());
    return result;
}

void TransportCellChemistry::ensure_solver_ready() const
{
    if (!GCS_ || !ICS_full_)
    {
        throw std::runtime_error("TransportCellChemistry has not been initialized.");
    }
}

/**
 * One template per solution of initialize(): the initial water with the rock ("RESERVOIR")
 * and every other aqueous solution of the input, under its own name. Every array is a copy
 * owned by Python; a later initialize() does not change it.
 *
 *  - aqueous:          basis totals of the water, in basis_names order.
 *  - adsorbed:         exchanger and surface-site totals per basis entry, per litre of water
 *                      (SetSurfaceConc() with a water amount of 1).
 *  - minerals_per_phi: (cells, minerals), the solution's minerals per litre of pore volume in
 *                      each cell, converted from the input's weight fractions with that cell's
 *                      porosity (set_data_for_solution(): (1 - phi) / phi times rock density over
 *                      molar weight; gas buffers without the porosity). Zero for a solution
 *                      without minerals.
 *  - log_a_minerals:   the input's mineral log activities.
 *  - pH, sigma, psi:   always 7, 0, 0 (InitChemData's start values; nothing here sets them).
 *
 * A cell's porosity is converted once per run of equal values, so a uniform porosity costs one
 * conversion. The conversion throws std::invalid_argument (ValueError in Python) from
 * compute_rock_density() when a cell has porosity 1 and the solution a mineral with a positive
 * weight fraction.
 */
py::dict TransportCellChemistry::build_templates(const double* porosity, std::size_t no_cells)
{
    py::dict templates;
    const std::size_t no_minerals = static_cast<std::size_t>(no_minerals_);
    for (std::size_t idx = 0; idx < ICS_sol_.size(); ++idx)
    {
        const int solution_index = static_cast<int>(idx);
        const std::string& solution_name = ICS_sol_[idx]->name();
        InitChemData* data = getDataForSolution(solution_name);
        if (!data)
        {
            throw std::runtime_error("TransportCellChemistry::build_templates(): Unknown solution '" + solution_name + "'.");
        }

        // Row by row; set_data_for_solution() writes this solution's C_minerals_ (and its
        // water and mineral activities, which do not depend on the porosity).
        py::array_t<double> minerals = new_array(no_cells, no_minerals);
        double* row = minerals.mutable_data();
        for (std::size_t cell = 0; cell < no_cells; ++cell, row += no_minerals)
        {
            // Bit pattern, not value: 0.0 and -0.0 would convert to +inf and -inf.
            if (cell == 0 || std::memcmp(&porosity[cell], &porosity[cell - 1], sizeof(double)) != 0)
            {
                set_data_for_solution(solution_index, porosity[cell]);
            }
            std::copy(data->C_minerals_.begin(), data->C_minerals_.end(), row);
        }

        std::vector<double> adsorbed(no_basis_species_, 0.0);
        double frac_dl_unused = 0.0;
        SetSurfaceConc(1.0, adsorbed, frac_dl_unused, ICS_sol_[idx].get());

        py::dict tpl;
        tpl["pH"] = py::float_(data->pH_);
        tpl["sigma"] = py::float_(data->sigma_);
        tpl["psi"] = py::float_(data->psi_);
        tpl["aqueous"] = copy_to_array(data->C_aq_);
        tpl["adsorbed"] = copy_to_array(adsorbed);
        tpl["minerals_per_phi"] = minerals;
        tpl["log_a_minerals"] = copy_to_array(data->Log_a_minerals_);
        templates[py::str(solution_name)] = tpl;
    }
    return templates;
}

std::array<double, 3> TransportCellChemistry::parse_mass_phase(py::object mass_phase_obj) const
{
    std::array<double, 3> mass_phase{1.0, 1.0, 1.0};
    if (py::isinstance<py::none>(mass_phase_obj))
    {
        return mass_phase;
    }

    py::array_t<double> mp_array = mass_phase_obj.cast<py::array_t<double>>();
    if (mp_array.size() != 3)
    {
        throw std::runtime_error("TransportCellChemistry::parse_mass_phase(): mass_phase must contain three entries.");
    }

    auto mp_buf = mp_array.unchecked<1>();
    for (py::ssize_t i = 0; i < 3; ++i)
    {
        mass_phase[static_cast<std::size_t>(i)] = mp_buf(i);
    }
    return mass_phase;
}

//// PYBIND
void export_TransportCellChemistry(py::module& m)
{
    py::class_<TransportCellChemistry>(m, "TransportCellChemistry")
        .def(py::init<>())
        .def("initialize",
             &TransportCellChemistry::initialize,
             py::arg("input"),
             py::arg("porosity"),
             py::arg("species_order"),
             py::arg("initial_solution"))
        .def("solve",
             &TransportCellChemistry::solve,
             py::arg("ctot"),
             py::arg("ctot_ads"),
             py::arg("ctot_min"),
             py::arg("log_a_min"),
             py::arg("surface_state"),
             py::arg("temperature"),
             py::arg("pressure"),
             py::arg("dt") = 0.0,
             py::arg("surface_area") = 0.0,
             py::arg("dl_scale") = 0.0,
             py::arg("mass_phase") = py::none())
        .def("statistics",
             &TransportCellChemistry::statistics,
             "Counts since initialize(): calls, solver_runs, not_converged, tree_nodes, "
             "tree_hits, tree_clears. solver_runs includes repeated runs inside the "
             "mineral-combination loop; not_converged never counts splay-tree hits.")
        // The C entry for compiled callers (pygeochem_solve_raw in TransportCellChemistry.hpp).
        // Both are plain integers so that a caller can keep them as run-time values (pyFlow's Numba
        // kernels are cached on disk, where a baked-in address would be wrong in the next
        // process) and call through any FFI: ctypes, cffi or a Numba intrinsic.
        .def_property_readonly(
             "raw_solve_address",
             [](const TransportCellChemistry&)
             {
                 return reinterpret_cast<std::uintptr_t>(&pygeochem_solve_raw);
             },
             "Address of the C function pygeochem_solve_raw: int(void* solver, double* ctot, "
             "double* ctot_ads, double* ctot_min, double* log_a_min, double* surface_state, "
             "double temperature, double pressure, double dt, double surface_area, double "
             "dl_scale). Same body and counters as solve() with mass_phase None. Returns 0, or "
             "after catching an exception the code of the exception solve() raises (1 "
             "RuntimeError, 3 ValueError, 4 IndexError, 5 OverflowError, 6 MemoryError; "
             "TransportCellChemistry.hpp) with the message in raw_error.")
        .def_property_readonly(
             "raw_handle",
             [](TransportCellChemistry& self) { return reinterpret_cast<std::uintptr_t>(&self); },
             "Address of this solver's C++ object, the first argument of pygeochem_solve_raw; "
             "valid while this Python object lives.")
        .def_property_readonly(
             "raw_error",
             &TransportCellChemistry::raw_error,
             "Message of the last exception pygeochem_solve_raw caught on this solver.");
}
