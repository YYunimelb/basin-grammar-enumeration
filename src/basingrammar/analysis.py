"""Pore size and isomer thermodynamics from relaxed structures.

* :func:`aperture`: diameter of the largest hard sphere that passes the pore.
* :func:`snap_to_lattice`: the same pore with every atom on its lattice site,
  to compare a relaxed aperture with the unrelaxed one.
* :func:`free_energy`, :func:`ladder`: free energy of all isomers of a pore
  size, and which sizes are unusually stable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np

from .generate import VDW

KB = 8.617333262145e-5  # eV / K


@dataclass
class Aperture:
    diameter: float            # A, largest sphere that passes (0 or less: closed)
    centre: np.ndarray         # in-plane position of its axis
    nucleus_diameter: float    # A, largest empty circle between nuclei


def aperture(atoms, radii: Mapping[str, float] = VDW, *, precision: float = 0.025) -> Aperture:
    """Largest circle in the sheet plane that touches no atom's van der Waals
    disc.  The cell's first two vectors must span the sheet."""
    from scipy.spatial import cKDTree

    cell = atoms.cell.array[:2, :2]
    xy = atoms.positions[:, :2]
    xy = (np.linalg.solve(cell.T, xy.T).T % 1.0) @ cell
    sym = np.array(atoms.get_chemical_symbols())
    shifts = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]) @ cell
    trees = {s: cKDTree((xy[sym == s][None] + shifts[:, None]).reshape(-1, 2)) for s in sorted(set(sym))}

    def gap(p):
        return np.min([t.query(p)[0] - radii[s] for s, t in trees.items()], axis=0)

    f = np.linspace(0, 1, int(np.linalg.norm(cell, axis=1).max() / 0.25), endpoint=False)
    pts = np.array(np.meshgrid(f, f)).reshape(2, -1).T @ cell
    best = pts[np.argmax(gap(pts))]
    for step in (0.1, precision):
        g = np.arange(-1.0, 1.0 + 1e-9, step)
        pts = best + np.array(np.meshgrid(g, g)).reshape(2, -1).T
        best = pts[np.argmax(gap(pts))]
    nearest = min(float(t.query(best)[0]) for t in trees.values())
    return Aperture(2 * float(gap(best[None])[0]), best, 2 * nearest)


def snap_to_lattice(atoms, *, bond_length: float = 1.42, tolerance: float = 0.08):
    """Move every atom of a honeycomb sheet to its nearest ideal lattice site.

    Returns (snapped atoms, largest shift in A).  Raises ValueError if two
    atoms claim the same site, as in a reconstructed pore.
    """
    from scipy.spatial import cKDTree

    xy = atoms.positions[:, :2]
    dist, near = cKDTree(xy).query(xy, k=4)
    bulk = np.all(np.abs(dist[:, 1:] - bond_length) < tolerance, axis=1)
    if not bulk.any():
        raise ValueError("no pristine region found to define the lattice")
    b = float(np.median(dist[bulk, 1:]))
    i = int(np.flatnonzero(bulk)[0])
    v = xy[near[i, 1:]] - xy[i]
    v = v / np.linalg.norm(v, axis=1)[:, None] * b
    a1, a2 = v[0] - v[1], v[0] - v[2]
    n = int(np.ceil(np.ptp(xy, axis=0).max() / b)) + 4
    ij = np.array([(p, q) for p in range(-n, n) for q in range(-n, n)], float)
    sites = ((ij @ np.vstack([a1, a2]))[:, None] + np.array([[0.0, 0.0], v[0]])[None]).reshape(-1, 2) + xy[i]
    sites = sites[np.all((sites > xy.min(0) - 3) & (sites < xy.max(0) + 3), axis=1)]
    for _ in range(3):
        _, k = cKDTree(sites).query(xy[bulk])
        sites = sites + (xy[bulk] - sites[k]).mean(0)
    shift, k = cKDTree(sites).query(xy)
    if len(set(k.tolist())) != len(k):
        raise ValueError("two atoms share a lattice site: the pore is reconstructed")
    out = atoms.copy()
    out.positions[:, :2] = sites[k]
    out.positions[:, 2] = atoms.positions[:, 2].mean()
    return out, float(shift.max())


def free_energy(energies: Iterable[float], temperature: float) -> float:
    """Free energy (eV) of a set of isomers: ``-kT ln sum exp(-E/kT)``."""
    e = np.asarray(list(energies), float)
    low = float(e.min())
    if temperature == 0:
        return low
    kt = KB * temperature
    return low - kt * float(np.log(np.exp(-(e - low) / kt).sum()))


@dataclass
class Rung:
    size: int
    isomers: int
    free_energy: float
    second_difference: float | None    # F(n+1) - 2F(n) + F(n-1); > 0: a stable size


def ladder(energies: Mapping[int, Iterable[float]], temperature: float) -> list[Rung]:
    """Free energy against pore size.

    The second difference cancels any reference energy linear in the number of
    atoms.  It is None where a neighbouring size is missing.
    """
    lists = {n: list(e) for n, e in energies.items()}
    f = {n: free_energy(e, temperature) for n, e in lists.items()}
    return [Rung(n, len(lists[n]), f[n], f[n + 1] - 2 * f[n] + f[n - 1] if n - 1 in f and n + 1 in f else None) for n in sorted(f)]
