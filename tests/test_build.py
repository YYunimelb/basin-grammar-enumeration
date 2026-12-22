import pytest
pytest.importorskip("ase")
pytest.importorskip("scipy")
from basingrammar import word as W
from basingrammar.build import build, derivation
from basingrammar.materials import graphene as g, hbn
from basingrammar.motif import MotifLibrary
from basingrammar.parents import enumerate_parents

LIB = g.load_library()


def test_derivation_ends_at_word():
    w = W.parse("1 1 2 1 S06 S06 1 2")
    steps = derivation(w, LIB)
    assert [m.id for m, _ in steps] == ["S06", "S06"]
    assert steps[-1][1] == w


@pytest.mark.parametrize("text", [
    "1 1 1 2 1 1 1 2 1 1 1 2",                      # parent pore (V1)
    "1 1 1 2 1 2 1 1 -D23 1 2 1 2",
    "1 1 2 1 S06 S06 1 2",                          # adjacent motifs
    "1 1 1 2 1 2 1 1 2 S06 +D28 1 2 1 1 2 2",
    "1 1 1 2 1 S10 1 2",
])
def test_build_reads_back(text):
    res = build(text, g.PROFILE, LIB)
    assert res.status == "built", (res.read_back, res.info)
    assert res.read_back == W.parse(text)
    assert len(res.atoms) == res.info["atoms"]


def test_hbn_parent_builds():
    empty = MotifLibrary("hBN", [])
    for v, words in enumerate_parents(hbn.LATTICE, hbn.PROFILE, 3).items():
        for w in words:
            res = build(tuple((0, x, 0) for x in w), hbn.PROFILE, empty, hbn.LATTICE)
            assert res.status == "built"
