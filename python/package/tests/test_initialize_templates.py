"""What TransportCellChemistry.initialize returns: per-cell mineral seeding, templates as copies.

``initialize`` takes one porosity per cell and returns, per solution, a template whose
``minerals_per_phi`` holds the solution's minerals per litre of pore volume in every cell: the
input's weight fractions converted with that cell's porosity (``set_data_for_solution``:
``(1 - phi) / phi`` times the rock density over the molar weight). Before, a scalar porosity
seeded a scalar template and a separate per-block list was optional; a caller that wanted per-cell
seeding still had to hand a scalar, and pyFlow's scalar 1.0 met ``compute_rock_density``'s stop
for a porosity of 1 with a seeded mineral (pyFlow D-86). A per-cell porosity below 1 now seeds
without that stop.

The arrays are copies: before, they were views of the solver's own vectors and changed with a
later ``initialize`` on the same solver.

The chemistry is the fixture of ``test_raw_solve_entry.py`` (calcite at weight fraction 1,
magnesite and anhydrite at 0). Run against a built package first on the path:

    PYTHONPATH=<build>/pkg python -m pytest python/package/tests -q

Runs on: any machine with the built project4py and NumPy.
Reads:   nothing.
Writes:  nothing.
"""

from __future__ import annotations

import numpy as np
import pytest

from pygeochem import TransportCellChemistry
from test_raw_solve_entry import SPECIES_ORDER, fixture_input

# Mineral order of the solver for the fixture (mineral_names): anhydrite, calcite, magnesite.
CALCITE = 1


def payload() -> str:
    """The fixture's solver input text, lookup table off."""
    return fixture_input(0)


def initialise(porosity, solver: TransportCellChemistry | None = None):
    """Return ``(solver, init)`` for the reservoir water with the given cell porosities."""
    solver = solver or TransportCellChemistry()
    return solver, solver.initialize(payload(), porosity, SPECIES_ORDER, "RESERVOIR")


def test_each_cell_is_seeded_with_its_own_porosity() -> None:
    """A row equals the one-cell seeding at that porosity; equal porosities give equal rows."""
    cells = np.array([0.2, 0.35, 0.35, 0.2, 0.5])
    _, init = initialise(cells)
    rows = init["templates"]["RESERVOIR"]["minerals_per_phi"]
    assert rows.shape == (cells.size, len(init["mineral_names"]))
    for cell, phi in enumerate(cells):
        _, single = initialise([phi])
        expected = single["templates"]["RESERVOIR"]["minerals_per_phi"][0]
        assert rows[cell].tobytes() == expected.tobytes(), (cell, phi)
    # Calcite only: (1 - phi) / phi with a porosity-independent rock density.
    ratio = rows[0, CALCITE] / rows[1, CALCITE]
    assert ratio == pytest.approx((0.8 / 0.2) / (0.65 / 0.35), rel=1e-14)
    assert np.all(rows[:, [0, 2]] == 0.0)
    # The injected water has no minerals of its own.
    assert not np.any(init["templates"]["SOLUTION INJECTOR"]["minerals_per_phi"])


def test_templates_are_copies() -> None:
    """A second initialize on the same solver leaves the first one's arrays as they were."""
    solver, first = initialise([0.2, 0.3])
    tpl = first["templates"]["RESERVOIR"]
    kept = {key: np.array(tpl[key], copy=True)
            for key in ("aqueous", "adsorbed", "minerals_per_phi", "log_a_minerals")}
    initialise([0.4], solver)
    for key, value in kept.items():
        assert np.asarray(tpl[key]).tobytes() == value.tobytes(), key


@pytest.mark.parametrize("porosity", [0.5, [], [[0.5]]])
def test_porosity_must_be_one_value_per_cell(porosity) -> None:
    """A scalar, an empty or a 2-D porosity is refused with a ValueError."""
    with pytest.raises(ValueError, match="one value per cell"):
        initialise(porosity)


def test_unknown_initial_solution_raises() -> None:
    """A name that is no aqueous solution of the input raises instead of seeding no water."""
    with pytest.raises(ValueError, match="not an aqueous solution"):
        TransportCellChemistry().initialize(payload(), [0.5], SPECIES_ORDER, "NO_SUCH_WATER")


def test_input_must_be_text() -> None:
    """The input is the text of an input file: a dictionary or bytes raises a TypeError."""
    as_dict = {"debug": "0", "SOLUTION RESERVOIR": ["Na 0.048"]}
    for wrong in (as_dict, payload().encode()):
        with pytest.raises(TypeError, match="input must be a str"):
            TransportCellChemistry().initialize(wrong, [0.5], SPECIES_ORDER, "RESERVOIR")


def test_input_without_the_geochem_block_raises() -> None:
    """Phase blocks outside the main block "geochem" are refused, not a process exit."""
    text = payload().replace("geochem\n", "")
    with pytest.raises(ValueError, match="geochem"):
        TransportCellChemistry().initialize(text, [0.5], SPECIES_ORDER, "RESERVOIR")


def test_porosity_one_with_a_seeded_mineral_raises() -> None:
    """A cell of porosity exactly 1 cannot hold the input's calcite: ValueError, not a process exit.

    The conversion of weight fractions to amounts divides by the rock volume ``1 - phi``;
    ``compute_rock_density`` refuses a porosity of 1 with a mineral of positive weight fraction.
    It used to end the process with ``std::exit(-1)``; it now throws, and the solver stays usable.
    """
    solver = TransportCellChemistry()
    with pytest.raises(ValueError, match="porosity is equal to unity"):
        initialise([0.3, 1.0], solver)
    _, init = initialise([0.3], solver)
    assert init["templates"]["RESERVOIR"]["minerals_per_phi"][0, CALCITE] > 0.0
