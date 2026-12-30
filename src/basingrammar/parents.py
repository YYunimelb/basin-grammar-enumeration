"""Parent pores: carve vacancies out of the pristine lattice and read their rims.

A parent pore of size V is a connected set of V lattice sites removed from the
pristine sheet, with no relaxation.  Its rim is read with the profile's
letters (the opening angle at each visit), giving a parent word.  This module enumerates all
distinct parent words up to a given V for *any* lattice described by a
:class:`Lattice`.  It needs no structure relaxation and no motif library.

The search grows vacancy sets one site at a time (every connected set of size
V+1 contains a connected set of size V), keeping one representative per
distinct rim walk.  Sets that would leave an isolated atom or an enclosed
island are skipped.  Rims that pass an atom twice are kept as intermediates for
growth and reported only with ``simple_rims=False``.  They are the rims with a
dangling atom (letter ``0``) or with an island hanging on a chain.  They are
part of the grammar, but lie high in energy, so low-energy lists leave them out.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

import numpy as np

from .profile import MaterialProfile
from .word import canonical_cycle


@dataclass(frozen=True)
class Lattice:
    """A 2D crystal: in-plane primitive vectors (Å) and a basis of (element, x, y)."""

    vectors: tuple[tuple[float, float], tuple[float, float]]
    basis: tuple[tuple[str, float, float], ...]
    bond_length: float

    def patch(self, radius: int) -> tuple[np.ndarray, list[str], dict[int, list[int]]]:
        """A finite hexagonal patch of +-radius cells: positions, symbols, bond graph."""
        a = np.asarray(self.vectors, dtype=float)
        pos, sym = [], []
        for i in range(-radius, radius + 1):
            for j in range(-radius, radius + 1):
                if abs(i + j) > radius:
                    continue
                for el, x, y in self.basis:
                    pos.append(i * a[0] + j * a[1] + np.array([x, y]))
                    sym.append(el)
        pos = np.asarray(pos)
        cut = 1.15 * self.bond_length
        graph: dict[int, list[int]] = {k: [] for k in range(len(pos))}
        d = np.linalg.norm(pos[None] - pos[:, None], axis=-1)
        for p, q in zip(*np.nonzero(np.triu(d < cut, 1))):
            graph[int(p)].append(int(q))
            graph[int(q)].append(int(p))
        return pos, sym, graph


def _rim_walk(removed: frozenset[int], graph: dict[int, list[int]], pos: np.ndarray) -> tuple[int, ...] | None:
    """Ordered walk around the hole left by ``removed`` (the pore face).

    The pore face is the merged face of every ring that lost an atom, so it
    also contains fully coordinated atoms.  Returns None for an isolated atom,
    an enclosed island or a split hole.
    """
    touching = {b for a in removed for b in graph[a] if b not in removed}
    if not touching:
        return None
    region: set[int] = set(removed)
    shell = set(removed)
    for _ in range(4):
        shell = {b for a in shell for b in graph[a]} - region
        region |= shell
    kept = region - removed
    sub = {a: [b for b in graph[a] if b in kept] for a in kept}
    if any(sum(b not in removed for b in graph[a]) == 0 for a in touching):
        return None  # an atom left with no bonds
    ordered = {
        a: sorted(n, key=lambda b, a=a: math.atan2(pos[b, 1] - pos[a, 1], pos[b, 0] - pos[a, 0]))
        for a, n in sub.items()
    }
    seen: set[tuple[int, int]] = set()
    best = None
    for a in touching:
        for b in ordered[a]:
            if (a, b) in seen:
                continue
            face = []
            cur = (a, b)
            ok = False
            for _ in range(8 * len(kept) + 8):
                seen.add(cur)
                x, y = cur
                face.append(x)
                nb = ordered[y]
                if not nb:
                    break
                cur = (y, nb[(nb.index(x) - 1) % len(nb)])
                if cur == (a, b):
                    ok = True
                    break
            if not ok or not touching <= set(face):
                continue
            xy = pos[face]
            area = 0.5 * (np.dot(xy[:, 0], np.roll(xy[:, 1], -1)) - np.dot(xy[:, 1], np.roll(xy[:, 0], -1)))
            if best is None or abs(area) < abs(best[0]):
                best = (area, tuple(face))
    if best is None:
        return None
    return best[1]


def _point_ops(lattice: "Lattice") -> list[np.ndarray]:
    """2x2 orthogonal maps (rotations by k*30 deg and reflections) that map the
    lattice onto itself, element by element."""
    pos, sym, _ = lattice.patch(3)
    keys = {(round(float(x), 2), round(float(y), 2), e) for (x, y), e in zip(pos, sym)}
    ops = []
    for k in range(12):
        t = math.pi * k / 6
        rot = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
        for m in (np.eye(2), np.array([[1.0, 0.0], [0.0, -1.0]])):
            op = rot @ m
            centre = pos[int(np.argmin(np.linalg.norm(pos, axis=1)))]
            moved = (pos - centre) @ op.T
            # accept if some lattice site works as the image of the centre
            for anchor in pos:
                shifted = moved + anchor
                inner = np.linalg.norm(pos - centre, axis=1) < 2.5 * lattice.bond_length
                if all((round(float(x), 2), round(float(y), 2), e) in keys
                       for (x, y), e, ok in zip(shifted, sym, inner) if ok):
                    ops.append(op)
                    break
    uniq = []
    for op in ops:
        if not any(np.allclose(op, u) for u in uniq):
            uniq.append(op)
    return uniq


def _shape_key(removed: frozenset[int], pos: np.ndarray, sym: Sequence[str], ops: Sequence[np.ndarray]) -> tuple:
    idx = sorted(removed)
    xy = pos[idx]
    best = None
    for op in ops:
        q = xy @ op.T
        q = q - q.min(axis=0)
        key = tuple(sorted((round(float(x), 2), round(float(y), 2), sym[i]) for (x, y), i in zip(q, idx)))
        if best is None or key < best:
            best = key
    return best


def _letters(walk: Sequence[int], pos: np.ndarray, profile: MaterialProfile, sym: Sequence[str] | None = None) -> tuple[int, ...]:
    """Letter of every visit of a rim walk, from the angle on the pore side."""
    p = pos[list(walk)]
    back, ahead = np.roll(p, 1, axis=0) - p, np.roll(p, -1, axis=0) - p
    cross = ahead[:, 0] * back[:, 1] - ahead[:, 1] * back[:, 0]
    angles = np.degrees(np.arctan2(cross, (ahead * back).sum(1))) % 360
    out = []
    for a, x in zip(walk, angles):
        x = 360.0 if min(x, 360 - x) < 1 else float(x)
        near = min(profile.openings, key=lambda o: abs(o - x))
        if abs(near - x) > 1:
            raise ValueError(f"{profile.name} has no letter for an opening of {x:.0f} degrees")
        out.append(profile.letter(near, None if sym is None else sym[a]))
    return tuple(out)


def enumerate_parents(lattice: Lattice, profile: MaterialProfile, max_v: int, *, seed_site: int | None = None, return_shapes: bool = False,
                      simple_rims: bool = True):
    """All parent words (canonical letter cycles) for V = 1..max_v.

    With ``return_shapes=True`` each entry is ``(word, removed_xy, removed_symbols)``
    for one vacancy set giving that word (feed them to :func:`carve`).
    ``simple_rims=False`` adds the rims that pass an atom twice, which include
    every rim with a letter ``0``.
    """
    pos, sym, graph = lattice.patch(max_v + 3)
    ops = _point_ops(lattice)
    # seeds: one site per basis atom near the origin (inequivalent sites)
    if seed_site is None:
        nb = len(lattice.basis)
        order = np.argsort(np.linalg.norm(pos, axis=1))
        seeds = []
        for k in range(nb):
            seeds.append(int(next(i for i in order if i % nb == k)))
    else:
        seeds = [int(seed_site)]
    # one representative vacancy set per distinct shape (up to lattice symmetry)
    level: dict[tuple, frozenset[int]] = {}
    for site in seeds:
        level.setdefault(_shape_key(frozenset({site}), pos, sym, ops), frozenset({site}))
    out: dict[int, list[tuple[int, ...]]] = {}
    for v in range(1, max_v + 1):
        if v > 1:
            nxt: dict[tuple, frozenset[int]] = {}
            for removed in level.values():
                for site in {b for a in removed for b in graph[a] if b not in removed}:
                    grown = removed | {site}
                    key = _shape_key(grown, pos, sym, ops)
                    if key not in nxt:
                        nxt[key] = grown
            level = nxt
        words: dict[tuple[int, ...], tuple] = {}
        for removed in level.values():
            walk = _rim_walk(removed, graph, pos)
            if walk is None or (simple_rims and len(set(walk)) != len(walk)):
                continue  # isolated atom or island; or, unless asked for, an atom passed twice
            word = canonical_cycle(_letters(walk, pos, profile, sym))
            if word not in words:
                words[word] = (pos[sorted(removed)], tuple(sym[i] for i in sorted(removed)))
        out[v] = [(w, *words[w]) for w in sorted(words)] if return_shapes else sorted(words)
    return out


def honeycomb(bond_length: float = 1.42, elements: tuple[str, str] = ("C", "C")) -> Lattice:
    """Honeycomb lattice (graphene; hBN with two different elements)."""
    a = bond_length * math.sqrt(3)
    return Lattice(
        vectors=((a, 0.0), (a / 2, a * math.sqrt(3) / 2)),
        basis=((elements[0], 0.0, 0.0), (elements[1], a / 2, bond_length / 2)),
        bond_length=bond_length,
    )


def default_lattice(profile: MaterialProfile) -> Lattice:
    """The honeycomb sheet described by a profile with one or two elements."""
    if len(profile.elements) > 2 or profile.bond_length is None:
        raise ValueError(f"give the lattice explicitly for {profile.name}")
    return honeycomb(profile.bond_length, tuple(profile.elements) * (2 // len(profile.elements)))


def carve(lattice: Lattice, removed_xy, removed_symbols=None, *, repeat: int = 8, vacuum: float = 20.0):
    """Periodic sheet (ASE Atoms) of ``repeat x repeat`` cells with the sites at
    ``removed_xy`` removed, the pore placed near the cell centre."""
    from ase import Atoms
    a = np.asarray(lattice.vectors, dtype=float)
    pos, sym = [], []
    for i in range(repeat):
        for j in range(repeat):
            for el, x, y in lattice.basis:
                pos.append(i * a[0] + j * a[1] + np.array([x, y]))
                sym.append(el)
    pos = np.asarray(pos)
    removed_xy = np.asarray(removed_xy, dtype=float)
    centre = 0.5 * (repeat * a[0] + repeat * a[1])
    anchor = removed_xy[np.argmin(np.linalg.norm(removed_xy - removed_xy.mean(0), axis=1))]
    best = None
    for site in pos[np.argsort(np.linalg.norm(pos - centre, axis=1))[:4 * len(lattice.basis) + 4]]:
        shift = site - anchor
        hits = [int(np.argmin(np.linalg.norm(pos - (r + shift), axis=1))) for r in removed_xy]
        ok = all(np.linalg.norm(pos[h] - (r + shift)) < 0.1 * lattice.bond_length for h, r in zip(hits, removed_xy))
        if ok and removed_symbols is not None:
            ok = all(sym[h] == e for h, e in zip(hits, removed_symbols))
        if ok and len(set(hits)) == len(removed_xy):
            best = set(hits)
            break
    if best is None:
        raise ValueError("removed sites do not register on the lattice")
    keep = [k for k in range(len(pos)) if k not in best]
    cell = np.zeros((3, 3))
    cell[0, :2], cell[1, :2], cell[2, 2] = repeat * a[0], repeat * a[1], vacuum
    xyz = np.column_stack([pos[keep], np.full(len(keep), vacuum / 2)])
    return Atoms([sym[k] for k in keep], positions=xyz, cell=cell, pbc=True)


def pristine(lattice: Lattice, *, repeat: int = 8, vacuum: float = 20.0):
    """Pristine periodic sheet (ASE Atoms) of ``repeat x repeat`` cells."""
    from ase import Atoms
    a = np.asarray(lattice.vectors, dtype=float)
    pos, sym = [], []
    for i in range(repeat):
        for j in range(repeat):
            for el, x, y in lattice.basis:
                pos.append(i * a[0] + j * a[1] + np.array([x, y]))
                sym.append(el)
    cell = np.zeros((3, 3))
    cell[0, :2], cell[1, :2], cell[2, 2] = repeat * a[0], repeat * a[1], vacuum
    xyz = np.column_stack([np.asarray(pos), np.full(len(pos), vacuum / 2)])
    return Atoms(sym, positions=xyz, cell=cell, pbc=True)
