"""Periodic in-plane bond graphs and planar face tracing.

A sheet is described by a 3x3 cell (rows a, b, c; c is the out-of-plane
direction) and Cartesian positions.  Only the first two cell vectors are
periodic in the plane.  Everything here is element-agnostic: which atoms take
part, and which pairs count as bonded, is decided by the caller (normally a
:class:`basingrammar.profile.MaterialProfile`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Mapping, Sequence

import numpy as np

Graph = dict[int, list[int]]


@dataclass(frozen=True)
class Sheet:
    """Minimal periodic sheet: cell rows (a, b, c) in Å and Cartesian positions."""

    cell: np.ndarray
    positions: np.ndarray
    symbols: tuple[str, ...]

    @classmethod
    def from_ase(cls, atoms) -> "Sheet":
        return cls(
            cell=np.asarray(atoms.cell.array, dtype=float),
            positions=np.asarray(atoms.positions, dtype=float),
            symbols=tuple(atoms.get_chemical_symbols()),
        )

    @property
    def frac(self) -> np.ndarray:
        return self.positions @ np.linalg.inv(self.cell)

    def mic_vector(self, i: int, j: int) -> np.ndarray:
        """Minimum-image vector from atom ``i`` to atom ``j``."""
        frac = self.frac
        delta = frac[j] - frac[i]
        delta -= np.round(delta)
        return delta @ self.cell


@dataclass(frozen=True)
class Face:
    """A bounded face of the planar bond graph, as an ordered atom cycle."""

    atoms: tuple[int, ...]
    signed_area: float
    area: float
    centroid: tuple[float, float]

    @property
    def n_edges(self) -> int:
        return len(self.atoms)


def bond_graph(
    sheet: Sheet,
    is_bonded: Callable[[str, str, float], bool],
    *,
    elements: Sequence[str] | None = None,
) -> Graph:
    """Minimum-image bond graph over the selected elements.

    ``is_bonded(symbol_i, symbol_j, distance)`` decides each pair.
    """
    keep = None if elements is None else set(elements)
    indices = [i for i, s in enumerate(sheet.symbols) if keep is None or s in keep]
    graph: Graph = {i: [] for i in indices}
    if not indices:
        return graph
    frac = sheet.frac[indices]
    delta = frac[None, :, :] - frac[:, None, :]
    delta -= np.round(delta)
    distance = np.linalg.norm(delta @ sheet.cell, axis=-1)
    for a, i in enumerate(indices):
        for b in range(a + 1, len(indices)):
            j = indices[b]
            if is_bonded(sheet.symbols[i], sheet.symbols[j], float(distance[a, b])):
                graph[i].append(j)
                graph[j].append(i)
    return {i: sorted(n) for i, n in graph.items()}


def ordered_neighbours(graph: Mapping[int, Sequence[int]], sheet: Sheet) -> Graph:
    """Sort each atom's neighbours by in-plane polar angle (minimum image)."""
    out: Graph = {}
    for i, neighbours in graph.items():
        def angle(j: int, i: int = i) -> float:
            v = sheet.mic_vector(i, j)
            return math.atan2(float(v[1]), float(v[0]))
        out[i] = sorted(neighbours, key=angle)
    return out


def planar_faces(graph: Mapping[int, Sequence[int]], ordered: Mapping[int, Sequence[int]]) -> list[tuple[int, ...]]:
    """Trace directed half-edges of an embedded planar graph into faces."""
    visited: set[tuple[int, int]] = set()
    faces: list[tuple[int, ...]] = []
    max_steps = max(1000, 10 * sum(len(v) for v in graph.values()))
    for i in sorted(graph):
        for j in ordered[i]:
            start = (i, j)
            if start in visited:
                continue
            face: list[int] = []
            current = start
            ok = True
            for _ in range(max_steps):
                a, b = current
                if current in visited and current != start:
                    ok = False
                    break
                visited.add(current)
                face.append(a)
                neighbours = ordered.get(b, [])
                if a not in neighbours:
                    ok = False
                    break
                k = neighbours[(list(neighbours).index(a) - 1) % len(neighbours)]
                current = (b, k)
                if current == start:
                    break
            else:
                ok = False
            if ok and len(face) >= 3:
                faces.append(tuple(face))
    return faces


def _unwrap(face: Sequence[int], sheet: Sheet) -> np.ndarray:
    coords = [np.asarray(sheet.positions[face[0], :2], dtype=float)]
    for left, right in zip(face, face[1:]):
        coords.append(coords[-1] + sheet.mic_vector(left, right)[:2])
    return np.vstack(coords)


def _inplane(sheet: Sheet) -> np.ndarray:
    return np.asarray(sheet.cell[:2, :2], dtype=float)


def _wrap_xy(xy: np.ndarray, sheet: Sheet) -> np.ndarray:
    frac = np.asarray(xy, dtype=float) @ np.linalg.inv(_inplane(sheet))
    frac -= np.floor(frac)
    return frac @ _inplane(sheet)


def _periodic_xy_distance(a: np.ndarray, b: np.ndarray, sheet: Sheet) -> float:
    inv = np.linalg.inv(_inplane(sheet))
    d = np.asarray(a, dtype=float) @ inv - np.asarray(b, dtype=float) @ inv
    d -= np.round(d)
    return float(np.linalg.norm(d @ _inplane(sheet)))


def canonical_cycle(atoms: Sequence[int]) -> tuple[int, ...]:
    atoms = tuple(atoms)
    rev = atoms[::-1]
    return min(
        [atoms[k:] + atoms[:k] for k in range(len(atoms))]
        + [rev[k:] + rev[:k] for k in range(len(atoms))]
    )


def make_faces(face_atoms: Sequence[tuple[int, ...]], sheet: Sheet) -> list[Face]:
    """Deduplicate traced walks and attach area and centroid."""
    faces: list[Face] = []
    seen: set[tuple[int, ...]] = set()
    for atoms in face_atoms:
        key = canonical_cycle(atoms)
        if key in seen:
            continue
        seen.add(key)
        coords = _unwrap(atoms, sheet)
        x, y = coords[:, 0], coords[:, 1]
        signed = 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
        centre = _wrap_xy(coords.mean(axis=0), sheet)
        faces.append(Face(atoms, signed, abs(signed), (float(centre[0]), float(centre[1]))))
    return faces


def select_pore_face(faces: Sequence[Face], sheet: Sheet, *, min_edges: int) -> Face | None:
    """Pick the pore: the largest compact face; ties broken by distance to cell centre."""
    centre = 0.5 * (sheet.cell[0, :2] + sheet.cell[1, :2])
    cell_area = abs(float(np.linalg.det(_inplane(sheet))))
    candidates = [
        (_periodic_xy_distance(np.asarray(f.centroid), centre, sheet), f.area, f)
        for f in faces
        if f.n_edges >= min_edges
    ]
    compact = [c for c in candidates if c[2].area < 0.5 * cell_area]
    if compact:
        candidates = compact
    if not candidates:
        return None
    biggest = max(c[1] for c in candidates)
    largest = [c for c in candidates if math.isclose(c[1], biggest, rel_tol=1e-9, abs_tol=1e-9)]
    largest.sort(key=lambda c: (c[0], -c[1]))
    return largest[0][2]
