import csv
import pytest
pytest.importorskip("ase")
pytest.importorskip("scipy")
from basingrammar import word as W
from basingrammar.cli import main
from basingrammar.materials import graphene as g, hbn
from basingrammar.motif import MotifLibrary
from basingrammar.parents import enumerate_parents, honeycomb
from basingrammar.enumerate import enumerate_words
from basingrammar.search import candidates, collect, rank, search, write

LIB = g.load_library()


class ByLength:
    """Stand-in estimator."""
    def predict(self, words):
        return [0.1 * len(w) for w in words]


def fake_relax(atoms):
    return atoms, -float(len(atoms))


def test_candidates_match_full_enumeration():
    parents = enumerate_parents(honeycomb(), g.PROFILE, 6)
    want = {e.word for e in enumerate_words(parents, LIB) if e.effective_v == 3}
    got = candidates(g.PROFILE, LIB, 3, max_parent_v=6)
    assert {c.word for c in got} == want and len(got) == len(want)


def test_rank_window_and_cap():
    pool = candidates(g.PROFILE, LIB, 3, max_parent_v=6)
    kept = rank(pool, ByLength(), window=0.15)
    low = min(len(c.word) for c in pool)
    assert len(kept) == sum(len(c.word) <= low + 1 for c in pool)
    assert len(rank(pool, ByLength(), max_words=4)) == 4
    with pytest.raises(ValueError):
        rank(pool, window=1.0)


def test_search_runs_and_writes(tmp_path):
    r = search(g.PROFILE, LIB, 3, max_parent_v=4, relax=fake_relax, estimator=ByLength(), max_words=6)
    assert r.summary()["relaxed"] == 6
    assert len({tuple(map(tuple, c.atoms.cell.round(6))) for c in r.candidates}) == 1
    assert len({len(c.atoms) for c in r.candidates}) == 1          # same size: energies comparable
    assert all(c.retained for c in r.candidates) and len(r.basins) == 6
    write(r, tmp_path, g.PROFILE)
    rows = list(csv.DictReader(open(tmp_path / "basins.csv")))
    assert [W.parse(x["word"]) for x in rows] == [b.word for b in r.basins]


def test_same_final_word_is_one_basin():
    r = search(g.PROFILE, LIB, 3, max_parent_v=4, relax=fake_relax, estimator=ByLength(), max_words=3)
    first, second = r.candidates[:2]
    second.atoms, second.energy = first.atoms.copy(), first.energy - 1.0
    basins = collect(r.candidates, g.PROFILE, LIB)
    assert len(basins) == 2
    merged = next(b for b in basins if b.word == first.word)
    assert merged.energy == second.energy and len(merged.starts) == 2 and merged.relative_energy == 0
    assert not second.retained


def test_failed_relaxation_is_recorded():
    def bad(atoms):
        raise RuntimeError("no")
    r = search(g.PROFILE, LIB, 1, max_parent_v=1, relax=bad)
    assert r.basins == [] and r.summary()["relax_failed"] == 1


def test_hbn_compares_equal_compositions_only():
    r = search(hbn.PROFILE, MotifLibrary("hBN", []), 1, lattice=hbn.LATTICE, max_parent_v=1, relax=fake_relax)
    assert len(r.basins) == 2 and all(b.relative_energy == 0 for b in r.basins)
    assert len({b.formula for b in r.basins}) == 2


def test_command_line_build_only(tmp_path):
    assert main(["-V", "1", "--max-parent", "1", "-o", str(tmp_path)]) == 0
    assert (tmp_path / "structures" / "c00001.vasp").exists()
