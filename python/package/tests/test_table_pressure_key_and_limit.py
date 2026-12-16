"""The lookup table's pressure entry and size limit, through the C entry pyFlow's kernels call.

Two options of ``TransportCellChemistry.initialize`` act on the lookup table (``interpolate`` > 0):

- ``interpolate_pressure_bin_bar``: width in bar of linear pressure bins in the table's key. A
  table hit replays the change stored by the first solve with the same key, so a key without
  pressure lets a cell take the answer of a cell at another pressure (pyFlow D-36: calcite, whose
  equilibrium depends on pressure). 0 or absent: no pressure entry, the key of before the option
  existed.
- ``interpolate_max_nodes``: when the stored solutions, summed over all trees, reach this number,
  every tree is emptied and the run goes on (pyFlow D-51). ``statistics()["tree_clears"]`` counts
  the clearings. 0 or absent: no limit.

The cells are the three recorded calls of the D-49 test (``test_raw_solve_entry.py``); EVENT and
AGAIN differ by 8 Pa in pressure, so they share every pressure bin. Run against a built package
first on the path:

    PYTHONPATH=<build>/pkg python -m pytest python/package/tests -q

Runs on: any machine with the built project4py and NumPy; calls the entry through ctypes.
Reads:   nothing.
Writes:  nothing.
"""

from __future__ import annotations

import pytest

from pygeochem import TransportCellChemistry
from test_raw_solve_entry import (AGAIN, EVENT, POROSITY, SEQUENCE, SPECIES_ORDER, STORE,
                                  fixture_input, solve_raw)


def make_solver(interpolate: int, **table_options: str) -> TransportCellChemistry:
    """Return a solver initialised as pyFlow does for the fixture, with extra table options."""
    solver = TransportCellChemistry()
    solver.initialize(fixture_input(interpolate, **table_options), [POROSITY], SPECIES_ORDER,
                      "RESERVOIR")
    return solver


def at_pressure(call, pressure_pa: float):
    """Return the recorded call with another pressure (Pa)."""
    return call[:3] + (pressure_pa,) + call[4:]


def run(solver: TransportCellChemistry, calls) -> list[dict]:
    """Every call through the C entry, in order; returns the rows each call wrote."""
    return [solve_raw(solver, call) for call in calls]


def same_bits(a: list[dict], b: list[dict]) -> bool:
    """True when two runs wrote the same bits in every row of every call."""
    return all(x[k].tobytes() == y[k].tobytes() for x, y in zip(a, b) for k in x)


@pytest.mark.parametrize("interpolate", [0, 100])
def test_zero_values_are_todays_table(interpolate: int) -> None:
    """Both options at 0 give the bits and the counters of a solver without them."""
    plain = make_solver(interpolate)
    zeros = make_solver(interpolate, interpolate_pressure_bin_bar="0",
                        interpolate_max_nodes="0")
    assert same_bits(run(plain, SEQUENCE), run(zeros, SEQUENCE))
    assert plain.statistics() == zeros.statistics()
    assert plain.statistics()["tree_clears"] == 0


def test_pressure_entry_separates_bins_and_keeps_hits_inside_one() -> None:
    """AGAIN hits EVENT's node within one pressure bin and misses it two bins away."""
    for width_bar, again_pa, hits in [(0.0, AGAIN[3] + 2.0e5, 1),   # no entry: any pressure
                                      (1.0, AGAIN[3], 1),           # 8 Pa away: same bin
                                      (1.0, AGAIN[3] + 2.0e5, 0)]:  # 2 bar away: other bin
        solver = make_solver(100, interpolate_pressure_bin_bar=str(width_bar))
        run(solver, [STORE, EVENT, at_pressure(AGAIN, again_pa)])
        assert solver.statistics()["tree_hits"] == hits, (width_bar, again_pa)


def test_limit_clears_every_tree_and_the_run_goes_on() -> None:
    """A limit of 2 stored solutions empties the table each time it is reached.

    STORE and EVENT fill the table (2 nodes); AGAIN finds it full, clears it, misses and stores
    1; STORE misses and stores the 2nd; AGAIN clears again and stores 1; EVENT hits AGAIN's node
    (same key). Without the limit only the first STORE and EVENT run the solver.
    """
    limited = make_solver(100, interpolate_max_nodes="2")
    run(limited, SEQUENCE)
    stats = limited.statistics()
    assert stats["tree_clears"] == 2
    assert stats["tree_hits"] == 1
    assert stats["tree_nodes"] == 1
    assert stats["calls"] == len(SEQUENCE)

    unlimited = make_solver(100)
    run(unlimited, SEQUENCE)
    assert unlimited.statistics()["tree_hits"] == 4
    assert unlimited.statistics()["tree_clears"] == 0


def test_a_call_after_a_clearing_is_a_call_on_an_empty_table() -> None:
    """With a limit of 1 every call after the first finds the table full, clears it and runs
    the solver: it answers as the same call on a fresh solver, whose table is empty too."""
    limited = make_solver(100, interpolate_max_nodes="1")
    got = run(limited, SEQUENCE)
    assert limited.statistics()["tree_clears"] == len(SEQUENCE) - 1
    assert limited.statistics()["solver_runs"] >= len(SEQUENCE)
    for n, (call, rows) in enumerate(zip(SEQUENCE, got)):
        assert same_bits([rows], run(make_solver(100), [call])), n


@pytest.mark.parametrize("key, text", [("interpolate_max_nodes", "-1"),
                                       ("interpolate_max_nodes", "1e6"),
                                       ("interpolate_max_nodes", "2000000.0"),
                                       ("interpolate_max_nodes", "many"),
                                       ("interpolate_pressure_bin_bar", "-5"),
                                       ("interpolate_pressure_bin_bar", "5bar")])
def test_malformed_values_are_refused_at_initialize(key: str, text: str) -> None:
    """A value that is not a whole number >= 0 (limit) or a number >= 0 (width) stops initialize."""
    with pytest.raises(ValueError, match=key):
        make_solver(100, **{key: text})
