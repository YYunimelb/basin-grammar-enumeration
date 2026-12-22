import numpy as np
import pytest
pytest.importorskip("ase")
from basingrammar.generate import HIGH, LOW, max_displacement, spefs_start
from basingrammar.materials import hbn
from basingrammar.parents import honeycomb, pristine


@pytest.mark.parametrize("lattice,regime", [(honeycomb(), LOW), (honeycomb(), HIGH), (hbn.LATTICE, LOW)])
def test_spefs_start(lattice, regime):
    sheet = pristine(lattice, repeat=8)
    a = spefs_start(sheet, 6, regime=regime, seed=3)
    assert len(a) == len(sheet) - 6
    d = a.get_all_distances(mic=True)
    np.fill_diagonal(d, 9)
    assert d.min() > 0.95
    again = spefs_start(sheet, 6, regime=regime, seed=3)
    assert np.array_equal(a.positions, again.positions)
    assert not np.allclose(a.positions, spefs_start(sheet, 6, regime=regime, seed=4).positions)


def test_edge_temperature_scale():
    assert max_displacement(3446.98) == pytest.approx(0.2, abs=1e-3)
    assert max_displacement(55151.7) == pytest.approx(0.8, abs=1e-3)
