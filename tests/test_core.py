"""Tests that need no research data: words, libraries, parents, encoding of carved pores."""
import pytest
from basingrammar import word as W
from basingrammar.motif import MotifLibrary
from basingrammar.materials import graphene as g
from basingrammar.parents import enumerate_parents, honeycomb, carve
from basingrammar.enumerate import enumerate_words


def test_canonical_is_dihedral_invariant():
    w = W.parse("1 1 1 2 +D28 1 2 S04 2", canonicalise=False)
    c = W.canonical(w)
    assert W.canonical(W.mirror(w)) == c
    assert W.canonical(w[3:] + w[:3]) == c
    assert W.parse(W.display(c)) == c


def test_directed_sign_flips_on_mirror():
    w = W.parse("1 2 +D28", canonicalise=False)
    assert W.mirror(w)[0] == (W.DIRECTED, 28, -1)


def test_graphene_library_round_trip(tmp_path):
    lib = g.load_library()
    assert len(lib) == 74
    path = tmp_path / "lib.json"
    lib.save(path)
    again = MotifLibrary.load(path)
    assert [m.rule_key for m in again] == [m.rule_key for m in lib]


def test_graphene_parent_counts():
    parents = enumerate_parents(honeycomb(), g.PROFILE, 9)
    assert [len(parents[v]) for v in range(1, 10)] == [1, 1, 1, 3, 3, 9, 13, 29, 52]


def test_enumeration_counts():
    parents = enumerate_parents(honeycomb(), g.PROFILE, 7)
    counts = {}
    for e in enumerate_words(parents, g.load_library()):
        counts[e.parent_v] = counts.get(e.parent_v, 0) + 1
    assert [counts[v] for v in range(1, 8)] == [1, 2, 10, 66, 254, 1081, 4165]


def test_root_expansion_returns_parent():
    lib = g.load_library()
    parents = enumerate_parents(honeycomb(), g.PROFILE, 6)
    for e in enumerate_words(parents, lib):
        assert lib.expand_to_root(e.word) == e.parent


@pytest.mark.parametrize("v", [1, 4, 6, 8])
def test_encoder_reads_carved_parents(v):
    pytest.importorskip("ase")
    for word, removed, syms in enumerate_parents(honeycomb(), g.PROFILE, v, return_shapes=True)[v]:
        enc = g.encode(carve(honeycomb(), removed, syms, repeat=10))
        assert enc.status == "accepted"
        assert enc.word == W.canonical(tuple((0, x, 0) for x in word))
