"""SPEFS starts: random initial pores for learning the motif alphabet.

SPEFS makes an initial configuration in two stages:

1. **Grow.**  Remove a random connected cluster of ``n_remove`` atoms, one rim
   atom at a time, favouring atoms close to the pore centre.
2. **Scatter the rim.**  Take the rim shells out, displace the next two shells
   at random, then put the rim atoms back one by one (outermost first) at
   random positions near their old sites.

The size of both displacements is set by *edge temperatures*.  They are
sampling parameters, not physical temperatures.  Relaxing many such starts
reaches reconstructed rims without assuming what they look like.

Example::

    from basingrammar.generate import spefs_start
    from basingrammar.parents import honeycomb, pristine
    start = spefs_start(pristine(honeycomb(), repeat=9), n_remove=8, seed=1)

Any single-layer sheet works; elements need radii in ``COVALENT`` and ``VDW``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Radii in angstrom: covalent, Pyykko (Phys. Rev. B 85, 024115, 2012);
# van der Waals, Batsanov (Inorg. Mater. 37, 871, 2001).
COVALENT = {"H": 0.32, "B": 0.85, "C": 0.75, "N": 0.71, "O": 0.63, "Si": 1.16, "P": 1.11, "S": 1.03, "Se": 1.16, "Mo": 1.38, "W": 1.37}
VDW = {"H": 1.10, "B": 1.8, "C": 1.7, "N": 1.6, "O": 1.55, "Si": 2.1, "P": 1.95, "S": 1.8, "Se": 1.9, "Mo": 2.1, "W": 2.1}

KB = 8.617333262145e-5
STIFFNESS = 50.0                              # eV / A^2, in-plane bond stiffness
_CAPPED_EXP = 0.5 - 1.5 * float(np.exp(-2.0))  # <r^2> / r_max^2 of the capped exponential


@dataclass(frozen=True)
class Regime:
    """Edge temperatures (K) for the outer shells and for rim re-insertion."""

    secondary_K: float
    insertion_K: float


LOW = Regime(4000.0, 40000.0)
HIGH = Regime(6000.0, 50000.0)


def max_displacement(temperature_K: float, stiffness: float = STIFFNESS) -> float:
    """Largest displacement (A) sampled at an edge temperature."""
    if temperature_K < 0 or stiffness <= 0:
        raise ValueError("temperature must be >= 0 and stiffness > 0")
    return math.sqrt(2.0 * KB * temperature_K / (stiffness * _CAPPED_EXP))


def _pair_tables(symbols, bond_factor: float, min_factor: float):
    """Per-pair bonding cut-off and shortest allowed distance."""
    unknown = sorted(set(symbols) - set(COVALENT))
    if unknown:
        raise ValueError(f"no radii for {unknown}; add them to COVALENT and VDW")
    c = np.array([COVALENT[s] for s in symbols])
    w = np.array([VDW[s] for s in symbols])
    cov = c[:, None] + c[None]
    return (cov + (w[:, None] + w[None])) * 0.5 * bond_factor, cov * min_factor


def _distances(frac_a, frac_b, cell):
    d = frac_a[:, None] - frac_b[None]
    d -= np.round(d)
    return np.linalg.norm(d @ cell, axis=-1)


def _connected(adj, active) -> bool:
    todo = [int(np.flatnonzero(active)[0])]
    seen = np.zeros(len(active), bool)
    seen[todo[0]] = True
    while todo:
        for j in np.flatnonzero(adj[todo.pop()] & active & ~seen):
            seen[j] = True
            todo.append(int(j))
    return int(seen.sum()) == int(active.sum())


def grow(frac, cell, adj, centre: int, n_remove: int, rng, *, alpha: float = 0.1, min_coord: int = 1):
    """Grow a connected vacancy of ``n_remove`` atoms from ``centre``.

    Returns a boolean mask of removed atoms, or None if growth gets stuck."""
    cart = frac @ cell
    removed = np.zeros(len(frac), bool)
    removed[centre] = True
    for _ in range(n_remove - 1):
        active = ~removed
        allowed, weights = [], []
        for i in np.flatnonzero(active & (adj & removed).any(1)):
            if not (adj[i] & active).any():
                continue
            trial = active.copy()
            trial[i] = False
            around = np.flatnonzero(adj[i] & trial)
            if ((adj[around] & trial).sum(1) < min_coord).any() or not _connected(adj, trial):
                continue
            allowed.append(int(i))
            dist = np.linalg.norm(cart[i] - cart[centre])
            weights.append(math.exp(-alpha * dist * dist))
        if not allowed:
            return None
        w = np.array(weights)
        if (w == 0).all():
            w[:] = 1.0
        removed[allowed[rng.choice(len(allowed), p=w / w.sum())]] = True
    return removed


def _shells(adj, removed):
    """Rim (three shells) and the two shells behind it."""
    keep = ~removed
    e1 = keep & (adj & removed).any(1)
    e2 = keep & ~e1 & (adj & e1).any(1)
    e3 = keep & ~e1 & ~e2 & ((adj & e2).sum(1) >= 2)
    rim = e1 | e2 | e3
    s1 = keep & ~rim & (adj & rim).any(1)
    s2 = keep & ~rim & ~s1 & (adj & s1).any(1)
    return rim, s1 | s2


def _kick(rng, largest: float) -> np.ndarray:
    """Random in-plane displacement, capped-exponential length."""
    r = float(min(rng.exponential(1.0 / (2.0 / largest)), largest)) if largest > 0 else 0.0
    if r == 0.0:
        return np.zeros(3)
    t = rng.uniform(0.0, 2.0 * np.pi)
    return r * np.array([np.cos(t), np.sin(t), 0.0])


def scatter_rim(frac, symbols, cell, rim, outer, rng, *, outer_max: float, insert_max: float, bond_factor: float = 0.8,
                min_factor: float = 0.7, min_coord: int = 1, attempts: int = 5, outer_trials: int = 50, insert_trials: int = 2000):
    """Displace the outer shells and re-insert the rim atoms.

    Returns (frac, symbols), or None if no valid arrangement is found."""
    inv = np.linalg.inv(cell)
    symbols = np.asarray(symbols)
    rim = np.flatnonzero(rim)
    body = np.setdiff1d(np.arange(len(frac)), rim)
    order = np.concatenate([body, rim])
    bond, short = _pair_tables(symbols[order], bond_factor, min_factor)
    outer = np.flatnonzero(np.isin(body, np.flatnonzero(outer)))
    rim_cart = frac[rim] @ cell
    farthest_first = np.argsort(np.linalg.norm(rim_cart - rim_cart.mean(0), axis=1))[::-1]

    def valid(f, idx) -> bool:
        d = _distances(f, f, cell)
        np.fill_diagonal(d, np.inf)
        sub = np.ix_(idx, idx)
        return bool((d >= short[sub]).all() and ((d < bond[sub]).sum(1) >= min_coord).all())

    nb = len(body)
    for _ in range(attempts):
        for _ in range(outer_trials):
            f = frac[body].copy()
            for k in outer:
                f[k] += _kick(rng, outer_max) @ inv
            f %= 1.0
            if valid(f, np.arange(nb)):
                break
        else:
            continue
        idx = list(range(nb))
        for q in farthest_first:
            for _ in range(insert_trials):
                new = (frac[rim[q]] + _kick(rng, insert_max) @ inv) % 1.0
                d = _distances(new[None], f, cell)[0]
                if (d >= short[nb + q, idx]).all() and (d < bond[nb + q, idx]).sum() >= min_coord:
                    f = np.vstack([f, new])
                    idx.append(nb + int(q))
                    break
            else:
                break
        else:
            if valid(f, np.array(idx)):
                return f, [str(s) for s in symbols[order][idx]]
    return None


def spefs_start(sheet, n_remove: int, *, regime: Regime = LOW, seed=None, centre: int | None = None,
                cutoff: float | None = None, alpha: float = 0.1, max_tries: int = 200):
    """One SPEFS initial configuration (ASE Atoms) from a pristine periodic sheet.

    ``seed`` is anything ``numpy.random.default_rng`` accepts, including an
    existing generator.  ``cutoff`` is the bond cut-off of the pristine sheet
    (default: 1.25 times its shortest distance).  The sheet should be large enough to keep
    the pore away from its periodic images.
    """
    from ase import Atoms

    if n_remove < 1:
        raise ValueError("n_remove must be at least 1")
    rng = np.random.default_rng(seed)
    cell = sheet.cell.array
    symbols = list(sheet.get_chemical_symbols())
    frac = np.linalg.solve(cell.T, sheet.positions.T).T
    frac -= np.floor(frac)
    if centre is None:
        cart = frac @ cell
        centre = int(np.argmin(((cart - cart.mean(0)) ** 2).sum(1)))
    frac = (frac + (np.array([0.5, 0.5, frac[centre, 2]]) - frac[centre])) % 1.0
    d = _distances(frac, frac, cell)
    np.fill_diagonal(d, np.inf)
    adj = d < (1.25 * float(d.min()) if cutoff is None else cutoff)
    for _ in range(max_tries):
        removed = grow(frac, cell, adj, centre, n_remove, rng, alpha=alpha)
        if removed is None:
            continue
        rim, outer = _shells(adj, removed)
        keep = ~removed
        out = scatter_rim(frac[keep], [s for s, k in zip(symbols, keep) if k], cell, rim[keep], outer[keep], rng,
                          outer_max=max_displacement(regime.secondary_K), insert_max=max_displacement(regime.insertion_K))
        if out is not None:
            return Atoms(symbols=out[1], scaled_positions=out[0], cell=cell, pbc=True)
    raise RuntimeError("no valid start found; use a larger sheet or a smaller pore")
