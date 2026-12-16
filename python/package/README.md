# pygeochem

Python bindings for the opm-geochemistry solver, in the module `pygeochem.project4py`:

- `solve_equilibrium_problem(input)`: the standalone equilibrium solver on an input file.
- `TransportCellChemistry`: the chemistry of one transport cell over one time step, for a
  caller that does the transport itself and holds every cell's state
  (`opm/simulators/geochemistry/TransportCellChemistry.hpp`). `initialize` takes the solver
  input as text (a `str`) in the solver's own file format, the content of an input file:
  keyword lines such as `interpolate 10` or `temp 60` (degrees Celsius), and blocks such as
  `BASIS_SPECIES` at the top level and the phases (`SOLUTION INJECTOR`, `RATE`, ...) inside
  the main block `geochem`; every block is closed by a line `/end`.

Install with pip from this folder (builds the extension with CMake, standalone, without OPM):

    pip install <repository>/python/package

The tests in `tests/` run against an installed or built package:

    python -m pytest <repository>/python/package/tests -q
