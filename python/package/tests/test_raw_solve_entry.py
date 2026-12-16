"""The C entry pygeochem_solve_raw gives what TransportCellChemistry.solve gives, bit for bit.

The C entry (TransportCellChemistry.hpp) is for compiled callers that hold no Python object per cell:
pyFlow's Numba transport kernels call it through the address ``raw_solve_address`` with the
solver handle ``raw_handle``. It runs the same body as ``solve`` (``TransportCellChemistry::solve_cell``),
so on the same sequence of cells two solvers initialised alike must return the same bits in every
row the call writes (totals, adsorbed amounts, mineral change, mineral activities, pH/sigma/psi)
and the same counters in ``statistics()``, with the lookup table off and on. The table's answer
depends on what earlier calls stored, so the cells go through each solver in the same order and
the sequence repeats calls, so that the table answers some of them.

The cells are those of the D-49 regression test (tests/tests_using_catch2/
test_table_absent_mineral.cpp): three calls recorded from a pyFlow run of its thermal test case
(the waters RESERVOIR and INJECTOR below), with the solver input pyFlow sends for it. A second test checks the error path: an exception inside the entry
does not cross the C boundary but returns a non-zero status, with ``solve``'s message in
``raw_error``.

TransportCellChemistry is built only into the Python module, so this test is in Python and not in the
catch2 suite. Run it against a built package first on the path:

    PYTHONPATH=<build>/pkg python -m pytest python/package/tests -q

Runs on: any machine with the built project4py and NumPy; calls the entry through ctypes.
Reads:   nothing.
Writes:  nothing.
"""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

from pygeochem import TransportCellChemistry

# Basis order pyFlow passes as species_order for the fixture; the totals below follow it.
SPECIES_ORDER = ["H", "Na", "SO4", "K", "Cl", "Ca", "HCO3", "Mg"]

# The blocks of the solver input pyFlow sends for its thermal test case (a sodium-potassium
# sulphate-chloride water displaced by a calcium-rich water), block keyword line -> lines
# (written out as text by input_text()).
FIXTURE_BLOCKS = {
    "CHEMTOL": ["1e-7 1e-8"],
    "BASIS_SPECIES": ["SCN- 5 58.08 / HKF 909090 9 /"],
    "SECONDARY_SPECIES": [
        "GCaCO3- = GCa+ + HCO3- - H+ / ANA 7.01 /", "GCaOH  = GCa+ - H+ / ANA 12.9 /",
        "GCaHCO3 = GCa+ + HCO3- / ANA -1.04/", "GCaSO4- = GCa+ + SO4-2 / ANA -2.1 /",
        "GCO3H   = GCO3- + H+ / ANA -4.9 /", "GCO3Ca+ = GCO3- + Ca+2 / ANA -1.741 /",
        "GCO3Mg+ = GCO3- + Mg+2 / ANA -1.73 /",
    ],
    "SOLUTION RESERVOIR": [
        "H 1", "Na 0.048", "SO4 0.024", "K 0.024", "Cl 0.024", "Ca 1e-08", "HCO3 1e-08",
        "Mg 1e-08",
    ],
    "SOLUTION INJECTOR": [
        "H 1", "Na 0.12", "SO4 0.03", "K 0.001", "Cl 0.13", "Ca 0.05", "HCO3 0.005", "Mg 1e-08",
    ],
    "RATE": [
        "calcite 1 1 0 3.78e+04 3.96e-04 8.4e+03 0.0517 1 1",
        "magnesite 0 1 0 6.00e+04 2.72e-10 0.0     0.0    2 1",
        "anhydrite 0 1 0 6.00e+04 1.98e-09 0.0     0.0    1 1",
    ],
}

# pyFlow hands the temperature as float32(403.15) K; the solver receives this double.
TEMPERATURE = 403.1499938964844
POROSITY = 0.5
SURFACE_AREA = 1.0

# (ctot in SPECIES_ORDER, held minerals (anhydrite, calcite, magnesite), pH, pressure Pa, dt s,
# dl_scale), recorded from a pyFlow run of its thermal test case with the waters above
# (STORE, EVENT, AGAIN of the D-49 test).
STORE = ([1.0001760814663567, 0.06602142537052672, 0.015825699637384807, 0.018253083146527047,
          0.05051976464486645, 0.0026492364800306, 0.0010745490471281603, 1.0002527089520012e-08],
         [6.78868406260373e-05, 50.85318382672072, 0.0],
         6.912594975427754, 16944494.0, 383911.11890203133, 0.5107805030054058)
EVENT = ([1.000176498537065, 0.065978109584926, 0.015886828638460894, 0.018287173445750416,
          0.050431964829139836, 0.0026560155067280296, 0.001069407522162296,
          1.000767624306306e-08],
         [0.0, 49.7301646195439, 0.0],
         6.944895092713131, 16948958.0, 379115.22271589364, 0.4995005984340661)
AGAIN = ([1.0001763396023235, 0.06597710219391457, 0.015887398533137316, 0.0182870092638594,
          0.05043105832087125, 0.002656787674332794, 0.0010695376847051777,
          1.00075526869283e-08],
         [0.0, 49.72996642947355, 0.0],
         6.944895092713131, 16948966.0, 379114.0083269961, 0.49949860776284166)

# Repeats make the table answer (AGAIN hits EVENT's node; a repeat of STORE hits its own).
SEQUENCE = [STORE, EVENT, AGAIN, STORE, AGAIN, EVENT]

DOUBLE_P = ctypes.POINTER(ctypes.c_double)
# int pygeochem_solve_raw(void* solver, double* ctot, double* ctot_ads, double* ctot_min,
#                         double* log_a_min, double* tp, double temperature, double pressure,
#                         double dt, double surface_area, double dl_scale)
RAW_SOLVE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, DOUBLE_P, DOUBLE_P, DOUBLE_P,
                             DOUBLE_P, DOUBLE_P, ctypes.c_double, ctypes.c_double,
                             ctypes.c_double, ctypes.c_double, ctypes.c_double)


# Block keywords of the phases (GeoChemPhases), read only inside the main block "geochem".
PHASE_BLOCKS = ("SOLUTION", "COMPLEX", "IEXCHANGE", "EQUILIBRIUM_PHASES", "GAS_PHASE", "RATE")


def input_text(keywords: dict[str, str], blocks: dict[str, list[str]]) -> str:
    """The solver input in its file format: one "key value" line per keyword; the other blocks
    (database, CHEMTOL); then "geochem", the phase blocks and a closing "/end". A block is its
    keyword line, its lines and "/end"; blocks in sorted order of their keyword lines."""
    lines = [f"{key} {value}" for key, value in keywords.items()]
    phases = [name for name in sorted(blocks) if name.split()[0].upper() in PHASE_BLOCKS]
    for name in [name for name in sorted(blocks) if name not in phases]:
        lines += [name, *blocks[name], "/end"]
    lines.append("geochem")
    for name in phases:
        lines += [name, *blocks[name], "/end"]
    lines.append("/end")
    return "\n".join(lines) + "\n"


def fixture_input(interpolate: int, **table_options: str) -> str:
    """The fixture's solver input as pyFlow builds it, with the lookup table's options."""
    keywords = {"debug": "0", "equilibrate": "1", "numericaljacobian": "0",
                "interpolate": str(interpolate), **table_options}
    return input_text(keywords, FIXTURE_BLOCKS)


def make_solver(interpolate: int) -> TransportCellChemistry:
    """Return a solver initialised as pyFlow initialises it for the fixture's reservoir water."""
    solver = TransportCellChemistry()
    solver.initialize(fixture_input(interpolate), [POROSITY], SPECIES_ORDER, "RESERVOIR")
    return solver


def cell_rows(call) -> dict[str, np.ndarray]:
    """Return fresh contiguous float64 rows of one cell call, as pyFlow hands them."""
    ctot, held, ph = call[0], call[1], call[2]
    return {
        "ctot": np.array(ctot, dtype=np.float64),
        "ctot_ads": np.zeros(len(ctot), dtype=np.float64),
        "ctot_min": np.array(held, dtype=np.float64),  # in: inventory, out: change
        "log_a_min": np.zeros(len(held), dtype=np.float64),
        "tp": np.array([ph, 0.0, 0.0], dtype=np.float64),  # (pH, sigma, psi)
    }


def solve_python(solver: TransportCellChemistry, call) -> dict[str, np.ndarray]:
    """One cell through ``TransportCellChemistry.solve`` (mass_phase None, as pyFlow calls it)."""
    rows = cell_rows(call)
    solver.solve(rows["ctot"], rows["ctot_ads"], rows["ctot_min"], rows["log_a_min"], rows["tp"],
                 TEMPERATURE, call[3], call[4], SURFACE_AREA, call[5], None)
    return rows


def solve_raw(solver: TransportCellChemistry, call) -> dict[str, np.ndarray]:
    """One cell through the C entry at ``raw_solve_address``; asserts the status is 0."""
    rows = cell_rows(call)
    entry = RAW_SOLVE(solver.raw_solve_address)
    pointers = [rows[k].ctypes.data_as(DOUBLE_P)
                for k in ("ctot", "ctot_ads", "ctot_min", "log_a_min", "tp")]
    status = entry(solver.raw_handle, *pointers, TEMPERATURE, call[3], call[4], SURFACE_AREA,
                   call[5])
    assert status == 0, solver.raw_error
    return rows


@pytest.mark.parametrize("interpolate", [0, 100])
def test_raw_entry_equals_solve_bit_for_bit(interpolate: int) -> None:
    """The C entry and ``solve`` write the same bits and count the same, table off and on."""
    by_solve, by_raw = make_solver(interpolate), make_solver(interpolate)
    for n, call in enumerate(SEQUENCE):
        expected, got = solve_python(by_solve, call), solve_raw(by_raw, call)
        for key in expected:
            # Bit patterns, so that -0.0 against 0.0 or two different NaNs would show.
            assert expected[key].tobytes() == got[key].tobytes(), (n, key, expected[key], got[key])
    stats = by_raw.statistics()
    assert stats == by_solve.statistics()
    assert stats["calls"] == len(SEQUENCE)
    if interpolate:
        # The sequence exercises the table: some calls answered, some solved.
        assert 0 < stats["tree_hits"] < len(SEQUENCE)


def call_raw(solver: TransportCellChemistry, call, temperature: float) -> tuple[int, dict]:
    """One cell through the C entry; return the status and the rows (not asserting the status)."""
    rows = cell_rows(call)
    entry = RAW_SOLVE(solver.raw_solve_address)
    pointers = [rows[k].ctypes.data_as(DOUBLE_P)
                for k in ("ctot", "ctot_ads", "ctot_min", "log_a_min", "tp")]
    status = entry(solver.raw_handle, *pointers, temperature, call[3], call[4], SURFACE_AREA,
                   call[5])
    return status, rows


# (solver set-up, temperature K, exception solve() raises, status of the entry): an uninitialised
# solver throws std::runtime_error before touching anything; a temperature outside the water
# model's range (273.15 to 623 K) throws std::domain_error inside the solve.
ERROR_CASES = [
    ("uninitialised", TEMPERATURE, RuntimeError, 1),
    ("initialised", 5000.0, ValueError, 3),
]


@pytest.mark.parametrize("setup, temperature, error, status", ERROR_CASES)
def test_raw_entry_returns_a_status_instead_of_raising(setup, temperature, error, status) -> None:
    """An exception inside the entry becomes the status of ``solve``'s exception type, with
    ``solve``'s message in ``raw_error``; it does not cross the C boundary."""
    by_solve = TransportCellChemistry() if setup == "uninitialised" else make_solver(0)
    by_raw = TransportCellChemistry() if setup == "uninitialised" else make_solver(0)
    rows = cell_rows(STORE)
    with pytest.raises(error) as raised:
        by_solve.solve(rows["ctot"], rows["ctot_ads"], rows["ctot_min"], rows["log_a_min"],
                       rows["tp"], temperature, STORE[3], STORE[4], SURFACE_AREA,
                       STORE[5], None)
    assert by_raw.raw_error == ""
    got_status, got_rows = call_raw(by_raw, STORE, temperature)
    assert got_status == status
    assert by_raw.raw_error == str(raised.value)
    # Whatever the solve wrote before it threw, it wrote the same through both entries.
    assert all(rows[key].tobytes() == got_rows[key].tobytes() for key in rows)
