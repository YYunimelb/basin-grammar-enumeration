import sys
from pathlib import Path

import numpy as np
import pytest
pytest.importorskip("ase")
pytest.importorskip("scipy")
sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from carbon_tersoff import make_calculator
from basingrammar import baselines as B
from basingrammar.materials import graphene as g, hbn
from basingrammar.parents import honeycomb, pristine

SHEET = pristine(honeycomb(), repeat=5)
QUICK = B.Settings(md_steps=5, rounds=2, replicas=2, population=3, mh_md_max=10, max_steps=200, fmax=0.045, pad=2.0, md_pad=2.5)


def test_carved_starts_are_different_and_connected():
    a = B.carve_random(SHEET, 4, 20, seed=2)
    assert len({x.positions.tobytes() for x in a}) == 20 and {len(x) for x in a} == {len(SHEET) - 4}
    with pytest.raises(ValueError):
        B.carve_random(SHEET, 1, len(SHEET) + 1)


@pytest.mark.parametrize("method", sorted(B.METHODS))
def test_each_search_runs(method, tmp_path):
    starts = B.carve_random(SHEET, 3, 6, seed=1)
    r = B.run(method, starts, make_calculator(), 6, settings=QUICK, out=tmp_path)
    assert sum(not x.collapsed for x in r) == 6 and any(x.valid for x in r)
    assert all(len(x.atoms) == len(starts[0]) for x in r)
    assert len((tmp_path / f"{method}_000.jsonl").read_text().splitlines()) == len(r)
    from ase.io import read
    assert len(read(tmp_path / f"{method}_000.extxyz", ":")) == sum(x.valid for x in r)
    found = B.words_found(r, g.PROFILE, g.load_library())
    assert all(1 <= first <= 6 for first, _ in found.values())


def test_splice_keeps_the_composition():
    sheet = pristine(hbn.LATTICE, repeat=5)
    a, b = _pair(sheet)
    rng = np.random.default_rng(0)
    children = [B.splice(a, b, rng, 3.0) for _ in range(20)]
    children = [c for c in children if c is not None]
    assert len(children) >= 5
    for c in children:
        assert c.get_chemical_symbols() == a.get_chemical_symbols()
        d = c.get_all_distances(mic=True)
        np.fill_diagonal(d, 9)
        assert d.min() >= 0.9


def _pair(sheet):
    pool = B.carve_random(sheet, 4, 40, seed=3)
    formula = pool[0].get_chemical_formula()
    return [x for x in pool if x.get_chemical_formula() == formula][:2]
