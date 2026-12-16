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
#ifndef SPLAY_TREE_KEY_CREATOR_IS_DEF_HPP
#define SPLAY_TREE_KEY_CREATOR_IS_DEF_HPP

#include <limits>
#include <vector>

/**
 * Builds the integer key of the lookup table (splay trees, interpolate > 0) from the state of
 * one solve, and calculates the number of values to store in each splay tree node.
 *
 * Key layout, in this order:
 *  - one entry per basis total, logarithmic bins (splay_tree_resolution bins per decade);
 *  - dt, the same logarithmic bins;
 *  - temperature, linear bins of 1 K centred on whole kelvins;
 *  - pressure, linear bins of pressure_bin_bar centred on its multiples, only when
 *    pressure_bin_bar > 0 (with 0 the key is the one before the entry existed, entry for entry);
 *  - one entry per mineral, its log activity in linear bins of 1 centred on whole numbers.
 *
 * A table hit replays the change stored by the first solve that made the node, so every
 * quantity the solve depends on and the key leaves out is an error of the table: the pressure
 * entry exists because mineral equilibria such as calcite's depend on pressure, so without it a
 * cell takes the answer stored for a cell at another pressure (pyFlow D-36).
 */
class SplayTreeKeyCreator
{
public:
    // The key entry of a basis total or dt that is exactly zero (a species absent from the
    // water, or dt = 0 for an equilibration), and of one that is negative or NaN. log10 of these
    // is -inf or NaN, whose cast to int is undefined (pyFlow D-50). The values are the ones the
    // x86-64 build gave before they were stated (cvttsd2si returns INT_MIN for -inf and NaN, and
    // the floor's "- 1" then wrapped -inf to INT_MAX), so trees and results are unchanged. No bin
    // of a positive double reaches them: the smallest, 4.9e-324, is bin -32,331 at 100 bins per
    // decade.
    static constexpr int ZERO_BIN = std::numeric_limits<int>::max();
    static constexpr int NEGATIVE_BIN = std::numeric_limits<int>::min();

    SplayTreeKeyCreator();
    SplayTreeKeyCreator(
        int splay_tree_resolution,
        int max_no_basis_species,
        int max_no_minerals,
        bool has_ion_exchange,
        bool has_surface_complexes,
        double pressure_bin_bar
    );

    int splayTreeResolution() const;
    int keySize() const;
    int numberOfValuesToStore() const;

    // temperature in K, pressure in Pa (as handed to CGeoChemIF::SolveChem_I).
    std::vector<int> createKey(const double* c_bas,
                               double dt,
                               double temperature,
                               double pressure,
                               const double* log_a_min) const;

private:
    int no_basis_species_{0};
    int no_minerals_{0};

    int no_stored_values_{0};

    int num_key_log_{0};    // Number of key values with logarithmic binning  == no_basis_species_ + 1
    int num_key_lin_{0};    // Number of key values with linear binning       == no_minerals_ + 1
    int num_key_{0};        // == num_key_log_ + num_key_lin_ (+ 1 with the pressure entry)

    int splay_tree_resolution_{0};  // == 0 means no interpolation
    double log_bin_width_{10.0};
    double inv_log10_of_log_bin_width_{1.0};
    double lin_interval_length_{1.0};

    // Pressure entry: present when the bin width is above 0; 1 / (width in Pa).
    bool has_pressure_entry_{false};
    double inv_pressure_bin_pa_{0.0};

    std::vector<double> val_scale_log_;  // Scaling factor logarithmically binned values (default: 1.0)
    std::vector<double> val_scale_log_inv_;
    std::vector<double> val_scale_lin_;  // Scaling factor for linearly binned values (default: 1.0)
    std::vector<double> val_scale_lin_inv_;

    int log_bin(double scaled_value) const;
};

#endif  // SPLAY_TREE_KEY_CREATOR_IS_DEF_HPP
