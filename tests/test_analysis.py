import numpy as np
import pytest
pytest.importorskip("ase")
pytest.importorskip("scipy")
from basingrammar.analysis import KB, aperture, free_energy, ladder, snap_to_lattice
from basingrammar.parents import carve, honeycomb


def test_hexagonal_vacancy_aperture():
    # removing one hexagon leaves a circle of radius 2 bonds around its centre
    angle = np.arange(6) * np.pi / 3 + np.pi / 6
    from basingrammar.parents import pristine
    a = pristine(honeycomb(), repeat=8)
    centre = None
    for p in a.positions[:, :2]:
        c = p + [0, 1.42]
        d = np.linalg.norm(a.positions[:, :2] - c, axis=1)
        if (np.abs(d - 1.42) < 1e-3).sum() == 6 and np.linalg.norm(c - a.cell.array[:2, :2].sum(0) / 2) < 3:
            centre = c
            break
    keep = np.linalg.norm(a.positions[:, :2] - centre, axis=1) > 1.5
    r = aperture(a[keep])
    assert keep.sum() == len(a) - 6
    assert r.nucleus_diameter == pytest.approx(4 * 1.42, abs=0.03)
    assert r.diameter == pytest.approx(4 * 1.42 - 3.4, abs=0.03)
    moved = a[keep]
    moved.positions += [7.0, 3.0, 0.0]
    assert aperture(moved).diameter == pytest.approx(r.diameter, abs=0.03)


def test_snap_undoes_small_shifts():
    a = carve(honeycomb(), [(0.0, 0.0)])
    b = a.copy()
    b.positions[:, :2] += np.random.default_rng(0).normal(0, 0.002, (len(a), 2))
    s, shift = snap_to_lattice(b)
    assert shift < 0.1 and np.abs(s.positions - a.positions).max() < 0.02


def test_free_energy_and_ladder():
    assert free_energy([1.0, 1.0], 300) == pytest.approx(1.0 - KB * 300 * np.log(2))
    assert free_energy([2.0, 1.0], 0) == 1.0
    r = ladder({1: [1.0], 2: [1.0], 3: [3.0], 5: [0.0]}, 0)
    assert [x.second_difference for x in r] == [None, 2.0, None, None]
