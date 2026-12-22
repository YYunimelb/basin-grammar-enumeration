import pytest

pytest.importorskip("ase")
pytest.importorskip("scipy")

from basingrammar import word as W
from basingrammar.build import build
from basingrammar.build_library import build_library
from basingrammar.encode import encode
from basingrammar.materials import graphene as g, hbn
from basingrammar.motif import MotifLibrary
from basingrammar.parents import carve, enumerate_parents
from basingrammar.search import candidates


def _words(ids):
    """One low word for every motif in ``ids``, from the shipped library."""
    lib = g.load_library()
    out = {}
    for c in sorted(candidates(g.PROFILE, lib, 4, max_parent_v=8), key=lambda c: (len(c.word), c.word)):
        for t in W.motif_tokens(c.word):
            out.setdefault(lib.motif_of(t).id, c.word)
    return [out[i] for i in ids if i in out]


def test_library_learned_from_atoms_equals_the_shipped_motifs():
    shipped = g.load_library()
    words = _words(["S04", "S06", "D28", "D23", "S03", "D07"])
    assert len(words) >= 5
    built = [build(w, g.PROFILE, shipped) for w in words]
    assert all(b.status == "built" for b in built)
    rep = build_library([(b.atoms, i / 10, str(i)) for i, b in enumerate(built)], g.PROFILE)
    assert rep.unreadable == 0 and rep.skipped_runs == 0
    assert any(m.depth for m in rep.library)            # a motif grown on another motif
    for m in rep.library:
        ref = shipped.by_rule[m.rule_key]
        assert (m.added_atoms, m.depth) == (ref.added_atoms, ref.depth)
        assert len(m.base_word_forward) == len(ref.base_word_forward)
    for b in built:                                     # and it builds the same pores again
        own = build_library([(b.atoms, 0.0, "x")], g.PROFILE).library
        again = encode(b.atoms, g.PROFILE, own)
        assert again.status == "accepted"
        assert build(again.word, g.PROFILE, own).status == "built"


def test_library_survives_a_round_trip(tmp_path):
    b = build(_words(["S04"])[0], g.PROFILE, g.load_library())
    lib = build_library([(b.atoms, 0.0, "a")], g.PROFILE).library
    lib.save(tmp_path / "lib.json")
    back = MotifLibrary.load(tmp_path / "lib.json")
    assert [m.rule_key for m in back] == [m.rule_key for m in lib]
    assert build(b.word, g.PROFILE, g.load_library()).word == b.word


def test_hbn_library_keeps_the_elements_of_added_atoms():
    from test_hbn import _pentagon
    one = MotifLibrary("hBN", [_pentagon("N")])
    parent = next(p for p in enumerate_parents(hbn.LATTICE, hbn.PROFILE, 4)[4] if one.children(tuple((0, x, 0) for x in p)))
    word = min(one.children(tuple((0, x, 0) for x in parent)))
    lib = build_library([(build(word, hbn.PROFILE, one).atoms, 0.0, "n")], hbn.PROFILE).library
    assert [m.template["added_symbols"] for m in lib] == [["N"]]
    assert build(min(lib.children(tuple((0, x, 0) for x in parent))), hbn.PROFILE, lib).status == "built"


def test_unreconstructed_pores_give_an_empty_library():
    _, removed, syms = enumerate_parents(hbn.LATTICE, hbn.PROFILE, 5, return_shapes=True)[5][0]
    rep = build_library([(carve(hbn.LATTICE, removed, syms, repeat=10), 0.0, "p")], hbn.PROFILE)
    assert len(rep.library) == 0 and rep.structures == 1
