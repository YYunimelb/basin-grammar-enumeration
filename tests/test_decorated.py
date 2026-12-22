import numpy as np
import pytest

from basingrammar import word as W
from basingrammar.motif import OpenLibrary
from basingrammar.materials import graphene

ase = pytest.importorskip("ase")
from basingrammar.materials import decorated_graphene as DG  # noqa: E402
from basingrammar.parents import carve, enumerate_parents, honeycomb  # noqa: E402


def _pore(v=4):
    word, removed, syms = enumerate_parents(honeycomb(), graphene.PROFILE, v, return_shapes=True)[v][0]
    atoms = carve(honeycomb(), removed, syms, repeat=8)
    return atoms, W.canonical(tuple((0, x, 0) for x in word)), np.mean(removed, axis=0)


def _rim_two_bonded(atoms):
    from ase.neighborlist import neighbor_list
    i = neighbor_list("i", atoms, 1.85)
    deg = np.bincount(i, minlength=len(atoms))
    return [k for k in range(len(atoms)) if deg[k] == 2]


def test_bare_pore_reads_as_parent_word():
    atoms, parent, _ = _pore()
    enc = DG.encode(atoms)
    assert enc.status == "accepted"
    assert enc.core == parent and "o" not in enc.word.split()


def test_carbonyl_is_a_suffix_and_keeps_core_word():
    from ase.neighborlist import neighbor_list
    atoms, parent, _ = _pore(8)
    k = _rim_two_bonded(atoms)[0]
    i, j, D = neighbor_list("ijD", atoms, 1.85)
    out = -D[i == k].sum(axis=0)  # bisector away from the two neighbours: into the pore
    out[2] = 0
    atoms += ase.Atom("O", atoms.positions[k] + 1.22 * out / np.linalg.norm(out))
    enc = DG.encode(atoms)
    assert enc.status == "accepted", enc.detail
    assert enc.core == parent
    assert enc.word.split().count("2O") == 1
    assert enc.info["n_hanging"]["O"] == 1


def test_ether_oxygen_is_the_letter_o():
    atoms, parent, _ = _pore()
    k = _rim_two_bonded(atoms)[0]
    sym = atoms.get_chemical_symbols()
    sym[k] = "O"
    atoms.set_chemical_symbols(sym)
    enc = DG.encode(atoms)
    assert enc.status == "accepted", enc.detail
    assert enc.word.split().count("o") == 1
    assert enc.core == parent  # an ether O is a two-bonded rim site, like the carbon it replaced


def test_hanging_atom_away_from_the_rim_is_not_a_word():
    atoms, _, centre = _pore()
    far = int(np.argmax(np.linalg.norm(atoms.positions[:, :2] - atoms.cell.array.sum(axis=0)[:2] / 2, axis=1)))
    atoms += ase.Atom("H", atoms.positions[far] + [0, 0, 1.1])
    assert DG.encode(atoms).reason == "decoration_off_rim"


def test_open_library_registers_new_motifs():
    lib = OpenLibrary(graphene.load_library(), parent_letters=(1, 2))
    a = lib.lookup((2, 1, 1, 2, 1, 1, 2), (1, 9, 9, 9, 1))
    assert a.id == "N01" and a.token(1) == (W.NEW, 1, 0)  # palindromic: unsigned
    b = lib.lookup((2, 1, 2), (1, 5, 7, 2))
    assert b.id == "N02" and b.token(-1) == (W.NEW, 2, -1)
    assert lib.lookup((2, 1, 1, 2, 1, 1, 2), (1, 9, 9, 9, 1)) is a
    assert W.parse("1 2 +N02 2", canonicalise=False)[2] == (W.NEW, 2, 1)
    assert lib.expand_to_root(((0, 1, 0), (W.NEW, 1, 0))) == W.canonical(((0, 1, 0), (0, 2, 0), (0, 1, 0), (0, 1, 0), (0, 2, 0), (0, 1, 0), (0, 1, 0), (0, 2, 0)))


def _mos2(rx=6, ry=4):
    from ase import Atoms
    a, d, h = 3.18, 3.18 / np.sqrt(3), 1.56
    cell = np.diag([a * rx, a * np.sqrt(3) * ry, 25.0])
    pos, sym = [], []
    for i in range(rx):
        for j in range(ry):
            for ox, oy in ((0, 0), (a / 2, a * np.sqrt(3) / 2)):
                x, y = i * a + ox, j * a * np.sqrt(3) + oy
                pos.append((x, y, 12.5)); sym.append("Mo")
                pos += [(x, y + d, 12.5 + h), (x, y + d, 12.5 - h)]; sym += ["S", "S"]
    return Atoms(sym, positions=pos, cell=cell, pbc=True)


def test_mos2_projection_reads_a_pore_and_is_flip_invariant():
    from basingrammar.materials import mos2
    atoms = _mos2()
    centre = atoms.cell.array.sum(axis=0) / 2
    keep = [k for k, p in enumerate(atoms.positions) if np.linalg.norm(p[:2] - centre[:2]) > 3.0]
    pore = atoms[keep]
    enc = mos2.encode(pore)
    assert enc.status == "accepted", (enc.reason, enc.detail)
    assert {t[-1] if t[0].isdigit() else "" for t in enc.word.split()} <= {"M", "2", "t", "b", ""}
    flipped = pore.copy()
    flipped.positions[:, 2] = 25.0 - flipped.positions[:, 2]
    assert mos2.encode(flipped).word == enc.word
