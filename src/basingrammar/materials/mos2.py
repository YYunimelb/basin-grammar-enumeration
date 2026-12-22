"""1H-MoS2 pores: a three-layer sheet read through a planar projection.

1. Projection.  S atoms within 1.2 Å of each other in the plane form one
   *column*: ``X2`` (one S above and one below the Mo plane), ``Xt`` (top
   only) or ``Xb`` (bottom only).  The sites are the Mo atoms (``M``) and the
   columns; together they form a honeycomb, the same topology as graphene.
2. Site bonds.  Mo-column if any S of the column is within 2.75 Å of the Mo;
   column-column if two of their S are within 2.40 Å; Mo-Mo within 2.90 Å
   unless a column already joins the two Mo (edge Mo pulling together across
   a shared column is relaxation, not a new bond).
3. A column bonded to one Mo only is a terminal S: it leaves the graph and is
   written as a suffix of that Mo (``2MXt``), like a hanging atom in
   :mod:`~basingrammar.materials.decorated_graphene`.
4. The site graph is read with the graphene walk, letters and motif names
   (new rewrites are registered as ``N01`` ...).  Every rim site carries its
   label: ``1M``, ``2X2``, ``S04[0:M,1:X2,2:Xt]``.
5. Canonical form: smallest over rotations, reversal, and the flip of the
   sheet (``Xt`` <-> ``Xb``).

Not a word: ``column_irregular`` (two S on one side of a column, or more
than two), ``detached_fragment``, ``topology_outside_profile``,
``cell_not_rectangular`` (the projection assumes a rectangular cell).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..decorate import DecoratedEncoding, canonical, connected, read_labelled, render
from ..encode import ABSTAINED
from ..graph import Sheet
from ..motif import MotifLibrary, OpenLibrary
from ..profile import MaterialProfile
from .. import word as W
from . import graphene

CUT_MS, CUT_MM, CUT_SS, COLUMN_XY = 2.75, 2.90, 2.40, 1.2
SCALE = 1.42 / 1.836  # projected Mo-column distance -> graphene C-C, for the planar walk

PROFILE = MaterialProfile(
    name="1H-MoS2 (projected)",
    elements=("Mo", "S"),
    bond_cutoffs={("Mo", "S"): CUT_MS, ("Mo", "Mo"): CUT_MM, ("S", "S"): CUT_SS},
    normal_ring_size=6,
    reconstructed_ring_sizes=(3, 4, 5, 7, 8, 9, 10),
    letter_by_coordination={3: 1, 2: 2, 1: 0},
    isolated_break_ring_size=5,
    min_pore_edges=5,
    forbidden_parent_letters=(0,),
)


def open_library() -> OpenLibrary:
    return OpenLibrary(graphene.load_library(), parent_letters=(1, 2))


def _mic(d, L):
    return d - np.round(d / L) * L


def project(atoms):
    """Sites of a 1H-MoS2 sheet: returns ``(sheet, graph, labels, info)`` or a
    reason string.  ``sheet`` holds one pseudo-atom per site in the plane."""
    if not np.allclose(atoms.cell.array, np.diag(atoms.cell.lengths()), atol=1e-6):
        return "cell_not_rectangular"
    s = np.array(atoms.get_chemical_symbols())
    P = atoms.positions
    Lc = atoms.cell.lengths()
    Lxy = Lc[:2]
    mo = np.where(s == "Mo")[0]
    S = np.where(s == "S")[0]
    zmid = P[mo, 2].mean()
    parent = {int(i): int(i) for i in S}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for ii, i in enumerate(S):
        for j in S[ii + 1:]:
            if np.linalg.norm(_mic(P[i, :2] - P[j, :2], Lxy)) < COLUMN_XY:
                parent[find(int(i))] = find(int(j))
    groups = defaultdict(list)
    for i in S:
        groups[find(int(i))].append(int(i))
    nodes = [("M", [int(i)]) for i in mo]
    for c in groups.values():
        up = sum(P[i, 2] > zmid for i in c)
        kind = {(1, 1): "X2", (1, 0): "Xt", (0, 1): "Xb"}.get((up, len(c) - up))
        if kind is None:
            return "column_irregular"
        nodes.append((kind, c))
    N = len(nodes)
    nb = [set() for _ in range(N)]

    def dmin(A, B):
        return min(np.linalg.norm(_mic(P[i] - P[j], Lc)) for i in A for j in B)

    for p in range(N):
        for q in range(p + 1, N):
            lp, lq = nodes[p][0], nodes[q][0]
            cut = CUT_MM if lp == lq == "M" else CUT_SS if lp != "M" and lq != "M" else CUT_MS
            if dmin(nodes[p][1], nodes[q][1]) < cut:
                nb[p].add(q)
                nb[q].add(p)
    for p in range(N):
        for q in list(nb[p]):
            if p < q and nodes[p][0] == nodes[q][0] == "M" and any(nodes[c][0] != "M" for c in nb[p] & nb[q]):
                nb[p].discard(q)
                nb[q].discard(p)
    info = {
        "n_MoMo": sum(1 for p in range(N) for q in nb[p] if p < q and nodes[p][0] == nodes[q][0] == "M"),
        "n_SS": sum(1 for p in range(N) for q in nb[p] if p < q and nodes[p][0] != "M" and nodes[q][0] != "M"),
    }
    if not connected({p: sorted(nb[p]) for p in range(N)}):
        return "detached_fragment"
    hang = {p: next(iter(nb[p])) for p in range(N)
            if nodes[p][0] != "M" and len(nb[p]) == 1 and nodes[next(iter(nb[p]))][0] == "M"}
    suffix = defaultdict(str)
    for p, q in hang.items():
        suffix[q] += nodes[p][0]
    keep = [p for p in range(N) if p not in hang]
    new = {p: k for k, p in enumerate(keep)}
    labels = {new[p]: [nodes[p][0] + suffix[p]] for p in keep}
    graph = {new[p]: sorted(new[q] for q in nb[p] if q in new) for p in keep}
    xy = []
    for p in keep:
        at = nodes[p][1]
        r0 = P[at[0], :2]
        xy.append(r0 + np.mean([_mic(P[i, :2] - r0, Lxy) for i in at], axis=0))
    cell = np.diag([Lxy[0] * SCALE, Lxy[1] * SCALE, Lc[2]])
    sheet = Sheet(cell=cell, positions=np.c_[np.asarray(xy) * SCALE, np.full(len(keep), Lc[2] / 2)],
                  symbols=tuple("Mo" if nodes[p][0] == "M" else "S" for p in keep))
    info["n_hanging"] = len(hang)
    return sheet, graph, labels, info


def _flip(label: str) -> str:
    return label.replace("Xt", "X#").replace("Xb", "Xt").replace("X#", "Xb")


def _letter(row) -> str:
    """A rim token with its site labels, independent of walking direction."""
    token, n, d, _ = row
    if token[0] == W.PARENT:
        return render(row)
    show = W.display((token,))
    a = show + "[" + ",".join(d[k][0] for k in range(n)) + "]"
    m = W.display((W.mirror_token(token),)) + "[" + ",".join(d[k][0] for k in reversed(range(n))) + "]"
    return min(a, m)


def encode(atoms, library: MotifLibrary | None = None) -> DecoratedEncoding:
    """Decorated word of one 1H-MoS2 pore (ASE Atoms)."""
    library = open_library() if library is None else library
    proj = project(atoms)
    if isinstance(proj, str):
        return DecoratedEncoding(ABSTAINED, reason=proj)
    sheet, graph, labels, info = proj
    out = read_labelled(sheet, graph, PROFILE, library, labels)
    out.info.update(info)
    if out.word is None:
        return out
    rows = out.info.pop("rows")
    flipped = [(t, n, {k: [_flip(v[0])] for k, v in d.items()}, r) for t, n, d, r in rows]
    out.word = min(canonical(rows), canonical(flipped))
    out.info["letters"] = sorted({min(_letter(a), _letter(b)) for a, b in zip(rows, flipped)})
    return out
