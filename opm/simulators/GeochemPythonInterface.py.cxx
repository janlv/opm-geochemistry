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
#include "pybind11.hxx"

#include <map>
#include <string>

#include <opm/simulators/geochemistry/StandaloneSolvers.hpp>
#include <opm/simulators/geochemistry/IO/InputFileHandler.hpp>
#include <opm/simulators/geochemistry/TransportCellChemistry.hpp>

void exportSolver(py::module& m)
{

    m.def("solve_equilibrium_problem",
        [](const std::string& inputString)
        {
            auto inp = InputFileHandler(inputString);
            EquilibriumSolver equilibriumSolver;
            equilibriumSolver.solve(inp.getName(), inp.getStream());
        }
    );
};

PYBIND11_MODULE(project4py, m)
{
    py::add_ostream_redirect(m, "ostream_redirect");
    exportSolver(m);
    export_TransportCellChemistry(m);
}
