/*
 * MIT License
 *
 * Copyright (C) 2025 Aksel Hiorth
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
*/
#ifndef GEO_CHEMICAL_SOLUTIONS_MANAGER_HPP
#define GEO_CHEMICAL_SOLUTIONS_MANAGER_HPP

#include <limits>
#include <vector>

#include <opm/simulators/geochemistry/Common/ChemGlobal.h>
#include <opm/simulators/geochemistry/SplayTree/SplayTree.h>
#include <opm/simulators/geochemistry/SplayTree/SplayTreeKeyCreator.hpp>

class BasVec;
class InitChem;

class GeochemicalSolutionsManager
{
  public:

    GeochemicalSolutionsManager();
    ~GeochemicalSolutionsManager();

    /**
     * @return The number of values that the solver needs to store
     *         (regardless of whether the splay tree look-up is used or not).
     * */
    std::size_t init(int splay_tree_resolution,
                     const std::vector<std::string>& basis_species,
                     const std::vector<std::string>& minerals,
                     bool has_ion_exchange,
                     bool has_surface_complexes,
                     double pressure_bin_bar,
                     std::size_t max_nodes);

    int splayTreeResolution() const;

    // temperature in K, pressure in Pa.
    std::vector<int> createKey(const double* c_bas,
                               double dt,
                               double temperature,
                               double pressure,
                               const double* log_a_min) const;

    /**
     * Size limit of the lookup table (pyFlow D-51). CGeoChemIF::SolveChem_I() asks tableIsFull()
     * once per call, before it searches a tree, and calls clearTrees() when it is: every tree is
     * emptied, as init() builds them, and the call and the run go on with an empty table. A
     * cleared table costs only the solver runs that refill it; the stored solutions are a cache
     * of solves, not state of the run. One comparison per call: with no limit (max_nodes 0)
     * max_nodes_ is the largest size_t and the test is never true.
     */
    bool tableIsFull() const { return stored_solutions_ >= max_nodes_; }
    void clearTrees();
    // Called once per solution stored in any tree (SplayTree::insertValues()).
    void solutionStored() { ++stored_solutions_; }
    // Times clearTrees() emptied the table since init().
    std::size_t tableClears() const { return table_clears_; }

    void print_information() const;

    /** Totals over all splay trees (all zero when the splay-tree resolution is 0). */
    struct TreeTotals
    {
        std::size_t stored_solutions{0};  // Tree nodes holding a solution, summed over trees.
        std::size_t trees_used{0};        // Trees holding at least one solution.
    };
    TreeTotals tree_totals() const;

    SplayTree* get(int key);

    BasVec** get_vchem(const double* c_bas,
                       const double* c_min,
                       InitChem* ICS_full);

  private:

    std::vector<std::string> specie_names_;
    std::vector<std::string> mineral_names_;

    int no_basis_combinations_{0};
    int no_mineral_combinations_{0};

    // For retrieving the geochemical database and the set of basis species
    InitChem** ICS_key_{nullptr};
    BasVec*** Vchem_key_{nullptr};

    // Anonymous struct for workspace arrays
    struct
    {
        std::vector<int> local_binary_key_;
        std::vector<int> global_binary_key_;
    } workspace;

    SplayTreeKeyCreator sp_key_creator_{};
    std::vector<SplayTreeUniquePtr> sp_;  // Indexed by mineral combination

    // Size limit (see tableIsFull()): stored solutions summed over all trees since init() or the
    // last clearing, the limit, and the number of clearings.
    std::size_t stored_solutions_{0};
    std::size_t max_nodes_{std::numeric_limits<std::size_t>::max()};
    std::size_t table_clears_{0};

    void buildEmptyTrees();

  private:

    void construct_BasVec_objects_for_InitChem(int max_number_of_mineral_combinations,
                                               BasVec** Vchem_in,
                                               InitChem* ICS_in
    );
};

#endif // GEO_CHEMICAL_SOLUTIONS_MANAGER_HPP
