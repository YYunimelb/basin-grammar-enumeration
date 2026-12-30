"""Letters come from the opening angle at each visit of the rim; 0 is a letter like the others."""
import math

import numpy as np
import pytest

pytest.importorskip("ase")
from basingrammar import word as W
from basingrammar.build import build
from basingrammar.encode import encode
from basingrammar.fastenum import turns
from basingrammar.learn import observe
from basingrammar.materials import graphene as g, hbn
from basingrammar.motif import MotifLibrary
from basingrammar.parents import Lattice, carve, enumerate_parents, honeycomb
from basingrammar.profile import MaterialProfile
from basingrammar.search import candidates

ALL = enumerate_parents(honeycomb(), g.PROFILE, 8, simple_rims=False, return_shapes=True)
SIMPLE = enumerate_parents(honeycomb(), g.PROFILE, 8)


def test_every_pore_has_its_own_word():
    # connected vacancies without islands = polyiamonds without holes (OEIS A070765)
    assert [len(ALL[v]) for v in range(1, 9)] == [1, 1, 1, 3, 4, 12, 24, 66]


def test_default_leaves_out_exactly_the_rims_with_zero():
    for v in ALL:
        assert SIMPLE[v] == [w for w, _, _ in ALL[v] if 0 not in w]


def test_words_close():
    turn = turns(g.PROFILE)
    assert all(sum(turn[x] for x in w) == 6 for v in ALL for w, _, _ in ALL[v])


@pytest.mark.parametrize("v", [4, 6, 7, 8])
def test_carved_pores_read_back(v):
    rng = np.random.default_rng(v)
    for word, removed, syms in ALL[v]:
        atoms = carve(honeycomb(), removed, syms, repeat=10)
        atoms.positions[:, :2] += rng.normal(0, 0.03, (len(atoms), 2))   # relaxed atoms are never exact
        enc = g.encode(atoms)
        assert enc.status == "accepted" and tuple(t[1] for t in enc.word) == word
        assert enc.simple_rim == (0 not in word)


def test_one_atom_two_letters():
    """A two-bonded atom under a dangling one is passed twice: once at 120, once at 240 degrees."""
    word = next(w for v in ALL for w, _, _ in ALL[v] if any((w[i - 1], w[(i + 1) % len(w)]) in ((1, 2), (2, 1)) for i, x in enumerate(w) if x == 0))
    built = build(tuple((W.PARENT, x, 0) for x in word), g.PROFILE, g.load_library(), tidy=False)
    assert built.status == "built" and tuple(t[1] for t in built.read_back) == word


@pytest.mark.parametrize("v", [4, 5, 6])
def test_words_with_zero_build(v):
    for word, _, _ in ALL[v]:
        if 0 in word:
            assert build(tuple((W.PARENT, x, 0) for x in word), g.PROFILE, g.load_library()).status == "built"


def test_enumeration_option():
    few = {c.word for c in candidates(g.PROFILE, g.load_library(), 3, max_parent_v=6)}
    more = {c.word for c in candidates(g.PROFILE, g.load_library(), 3, max_parent_v=6, simple_rims=False)}
    assert few < more
    assert all((W.PARENT, 0, 0) in g.load_library().expand_to_root(w) for w in more - few)


def test_learning_skips_rims_that_pass_an_atom_twice():
    word, removed, syms = next(x for x in ALL[6] if 0 in x[0])
    assert observe(carve(honeycomb(), removed, syms, repeat=10), g.PROFILE).status == "unreadable"


def test_hbn_zero_names_its_element():
    seen = set()
    for word, removed, syms in enumerate_parents(hbn.LATTICE, hbn.PROFILE, 5, simple_rims=False, return_shapes=True)[5]:
        enc = encode(carve(hbn.LATTICE, removed, syms, repeat=10), hbn.PROFILE, MotifLibrary("hBN", []))
        assert tuple(t[1] for t in enc.word) == word
        seen |= set(enc.display(hbn.PROFILE).split())
    assert {"0B", "0N"} <= seen


def test_another_lattice():
    """Kagome: counting bonds gives some different pores the same word; angles do not."""
    r = math.sqrt(3)
    kagome = Lattice(((2.0, 0.0), (1.0, r)), (("X", 0.0, 0.0), ("X", 1.0, 0.0), ("X", 0.5, r / 2)), 1.0)
    table = {a: 100 + a for a in (60, 120, 180, 240, 300, 360)}
    prof = MaterialProfile("kagome", ("X",), {("X", "X"): 1.2}, 6, (5, 7), table)
    words = enumerate_parents(kagome, prof, 6, simple_rims=False)
    assert all(len(set(w)) == len(w) for w in words.values()) and len(words[6]) > len(words[5]) > 1
