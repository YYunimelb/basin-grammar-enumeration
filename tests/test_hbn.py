import pytest
from basingrammar import word as W
from basingrammar.encode import encode
from basingrammar.motif import MotifLibrary
from basingrammar.materials import hbn
from basingrammar.parents import enumerate_parents, carve


def test_hbn_parents_distinguish_elements():
    p = enumerate_parents(hbn.LATTICE, hbn.PROFILE, 3)
    assert len(p[1]) == 2  # a missing B and a missing N are different pores


@pytest.mark.parametrize("v", [1, 2, 5])
def test_hbn_encoder_reads_carved_parents(v):
    pytest.importorskip("ase")
    empty = MotifLibrary("hBN", [])
    for word, removed, syms in enumerate_parents(hbn.LATTICE, hbn.PROFILE, v, return_shapes=True)[v]:
        enc = encode(carve(hbn.LATTICE, removed, syms, repeat=10), hbn.PROFILE, empty)
        assert enc.status == "accepted", enc.detail
        assert enc.word == W.canonical(tuple((0, x, 0) for x in word))


def _pentagon(element, index=1):
    """hBN motif that closes a pentagon with one added atom of ``element``."""
    from basingrammar.materials import graphene
    from basingrammar.motif import Motif
    t = graphene.load_library().by_id["S04"].template
    scaled = {k: [[1.45 / 1.42 * x for x in p] for p in t[k]] for k in ("base_xyz", "added_xyz")}
    base = (hbn.B2, hbn.N3, hbn.B3, hbn.N2)
    recon = (hbn.B3, 5, {"B": hbn.B2, "N": hbn.N2}[element], 5, hbn.N3)   # the rule names the added atom
    word = tuple((0, x, 0) for x in base)
    return Motif(f"D{index:02d}", W.DIRECTED, index, base, recon, word, word[::-1], ((2, index, 1),), ((2, index, -1),), added_atoms=1,
                 template={**t, **scaled, "added_symbols": [element]})


@pytest.mark.parametrize("element", ["B", "N"])
def test_hbn_reconstructed_pore_builds_with_the_right_elements(element):
    pytest.importorskip("ase")
    pytest.importorskip("scipy")
    from basingrammar.build import build
    lib = MotifLibrary("hBN", [_pentagon(element)])
    done = 0
    parents = enumerate_parents(hbn.LATTICE, hbn.PROFILE, 5)
    for letters in [*parents[4], *parents[5]]:
        parent = W.canonical(tuple((0, x, 0) for x in letters))
        for word in sorted(lib.children(parent))[:1]:
            bare = build(parent, hbn.PROFILE, lib).atoms.get_chemical_symbols()
            r = build(word, hbn.PROFILE, lib)
            assert r.status == "built" and r.read_back == word
            got = r.atoms.get_chemical_symbols()
            assert {e: got.count(e) - bare.count(e) for e in "BN"} == {"B": int(element == "B"), "N": int(element == "N")}
            done += 1
    assert done >= 3


def test_added_element_makes_a_different_motif():
    """Closing the same pentagon with B or with N must not share a word, and
    learning from both structures must give two motifs."""
    pytest.importorskip("ase")
    pytest.importorskip("scipy")
    from basingrammar.build import build
    from basingrammar.build_library import build_library
    lib = MotifLibrary("hBN", [_pentagon("B", 1), _pentagon("N", 2)])
    parent = next(p for p in enumerate_parents(hbn.LATTICE, hbn.PROFILE, 4)[4] if lib.children(tuple((0, x, 0) for x in p)))
    words = [w for w in lib.children(tuple((0, x, 0) for x in parent))]
    made = {w: build(w, hbn.PROFILE, lib) for w in words}
    assert {t[1] for w in words for t in w if t[0] == W.DIRECTED} == {1, 2}
    assert all(r.status == "built" and r.read_back == w for w, r in made.items())
    learned = build_library([(r.atoms, 0.0, str(i)) for i, r in enumerate(made.values())], hbn.PROFILE).library
    assert sorted(m.template["added_symbols"] for m in learned) == [["B"], ["N"]]


def test_template_without_elements_is_refused():
    pytest.importorskip("ase")
    pytest.importorskip("scipy")
    from dataclasses import replace
    from basingrammar.build import BuildError, build
    m = _pentagon("N")
    lib = MotifLibrary("hBN", [replace(m, template={k: v for k, v in m.template.items() if k != "added_symbols"})])
    parent = next(p for p in enumerate_parents(hbn.LATTICE, hbn.PROFILE, 4)[4] if lib.children(tuple((0, x, 0) for x in p)))
    word = min(lib.children(tuple((0, x, 0) for x in parent)))
    with pytest.raises(BuildError, match="added_symbols"):
        build(word, hbn.PROFILE, lib)


def test_default_lattice_uses_the_hbn_bond_length():
    pytest.importorskip("ase")
    from basingrammar.build import build
    letters = min(enumerate_parents(hbn.LATTICE, hbn.PROFILE, 1)[1])
    a = build(tuple((0, x, 0) for x in letters), hbn.PROFILE, MotifLibrary("hBN", []), tidy=False).atoms
    d = a.get_all_distances(mic=True)
    assert d[d > 0].min() == pytest.approx(1.45, abs=1e-3)
