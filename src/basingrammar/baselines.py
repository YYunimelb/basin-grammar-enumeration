"""Standard global searches on the same pores, to compare BGE with.

===========  ================================================================
``bh``       basin hopping (Wales and Doye 1997)
``mh``       minima hopping (Goedecker 2004)
``ga``       cut-and-splice genetic algorithm (Deaven and Ho 1995)
``rs``       random structure search for defects (AIRSS style)
``sa``       simulated annealing with periodic quenches (Kirkpatrick 1983)
``pt``       parallel tempering with periodic quenches (Swendsen and Wang 1986)
===========  ================================================================

All six start from randomly carved pores (:func:`carve_random`), move atoms only
by random displacement, splicing or molecular dynamics, and pay one unit of the
same budget for every local relaxation::

    starts  = carve_random(sheet, n_remove=6, n=100, seed=1)
    records = run("bh", starts, calculator, n_relax=500, chain=0, out="bh")
    found   = words_found(records, PROFILE, LIBRARY)   # word -> (relaxation, energy)

One call is one chain.  Run chains with different ``chain`` numbers in separate
processes; the number selects the random stream and, in turn, one of three
values of kT or temperature.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

import numpy as np

from .generate import COVALENT

BAD = 1e9        # energy and force given to a structure the potential could not handle


@dataclass
class Settings:
    fmax: float = 0.03                      # eV/A
    max_steps: int = 600
    pad: float = 3.0                        # A, width of the rim region that moves
    same_energy: float = 0.005              # eV, two minima closer than this are the same
    dr: float = 0.6                         # A, largest random displacement
    fraction: float = 0.5                   # share of rim atoms displaced per move
    kT: Sequence[float] = (0.25, 0.5, 1.0)  # eV, basin hopping; chain k uses entry k mod 3
    timestep: float = 1.0                   # fs
    mh_T: Sequence[float] = (1000.0, 2000.0, 4000.0)
    mh_threshold: float = 0.5               # eV, first acceptance threshold
    mh_md_minima: int = 2                   # potential-energy minima passed before quenching
    mh_md_max: int = 300
    population: int = 20
    mutation: float = 0.3
    friction: float = 0.01                  # 1/fs
    md_steps: int = 100                     # between quenches (sa, pt)
    md_pad: float = 4.5                     # A, rim region that moves in sa and pt
    rounds: int = 50                        # quench rounds per cycle (sa, pt)
    T_low: float = 1000.0
    sa_T_high: Sequence[float] = (3000.0, 4000.0, 5000.0)
    replicas: int = 8
    pt_T_high: float = 5000.0


@dataclass
class Record:
    """One local relaxation."""

    step: int
    atoms: Any
    energy: float
    fmax: float
    valid: bool
    collapsed: bool        # the potential left its physical range; not charged to the budget
    info: dict = field(default_factory=dict)


# --- geometry -------------------------------------------------------------------

def _wrap(d, cell):
    """In-plane minimum image of displacement vectors (rows, xy first)."""
    h = cell[:2, :2]
    d = np.array(d, float)
    d[..., :2] -= np.round(d[..., :2] @ np.linalg.inv(h)) @ h
    return d


def _pairs(atoms):
    d = atoms.get_all_distances(mic=True)
    np.fill_diagonal(d, 9.0)
    r = np.array([COVALENT[s] for s in atoms.get_chemical_symbols()])
    return d, d / (r[:, None] + r[None])


def pore_region(atoms, pad: float = 3.0, grid: float = 0.4):
    """Atoms within ``pad`` of the largest empty circle; its centre; its radius."""
    cell = atoms.cell.array
    n = np.linalg.norm(cell[:2, :2], axis=1)
    fx, fy = (np.arange(0, x, grid) / x for x in n)
    points = np.array([(x, y) for x in fx for y in fy]) @ cell[:2, :2]
    xy = atoms.positions[:, :2]
    nearest = np.linalg.norm(_wrap(points[:, None] - xy[None], cell), axis=-1).min(1)
    centre, radius = points[nearest.argmax()], float(nearest.max())
    return np.flatnonzero(np.linalg.norm(_wrap(xy - centre, cell), axis=1) < radius + pad), centre, radius


def valid_sheet(atoms, energy: float, fmax: float, reference: float) -> bool:
    """Converged, bonded, one connected sheet: 1-3 neighbours per atom and a
    sane energy.  Give :func:`run` another function for materials with more
    neighbours."""
    if not (np.isfinite(energy) and fmax < 0.05 and reference - 30.0 < energy < reference + 60.0):
        return False
    _, ratio = _pairs(atoms)
    bonded = ratio < 1.9 / 1.5
    count = bonded.sum(1)
    if ratio.min() < 1.1 / 1.5 or count.min() < 1 or count.max() > 3:
        return False
    z = atoms.positions[:, 2]
    if np.abs(z - np.median(z)).max() > 3.0:
        return False
    seen = np.zeros(len(atoms), bool)
    seen[0], stack = True, [0]
    while stack:
        for j in np.flatnonzero(bonded[stack.pop()] & ~seen):
            seen[j] = True
            stack.append(j)
    return bool(seen.all())


def carve_random(sheet, n_remove: int, n: int, *, seed: int = 0) -> list:
    """``n`` different connected vacancies grown atom by atom at random."""
    d = sheet.get_all_distances(mic=True)
    np.fill_diagonal(d, np.inf)
    near = [np.flatnonzero(row < 1.25 * d.min()) for row in d]
    rng = np.random.default_rng(seed)
    out, seen, tries = [], set(), 0
    while len(out) < n:
        tries += 1
        if tries > 1000 * n:
            raise ValueError(f"the sheet has only {len(out)} different vacancies of {n_remove} atoms")
        removed = {int(rng.integers(len(sheet)))}
        while len(removed) < n_remove:
            front = sorted({int(j) for i in removed for j in near[i]} - removed)
            removed.add(front[rng.integers(len(front))])
        if frozenset(removed) not in seen:
            seen.add(frozenset(removed))
            out.append(sheet[[i for i in range(len(sheet)) if i not in removed]])
    return out


# --- moves ----------------------------------------------------------------------

def _ruffle(atoms, rng, amp=0.05):
    """Small out-of-plane noise, so that a flat sheet can buckle."""
    p = atoms.positions.copy()
    p[:, 2] += rng.uniform(-amp, amp, len(p))
    atoms.positions = p
    return atoms


def displace(atoms, rng, dr: float, fraction: float, pad: float):
    """Displace a random subset of rim atoms, keeping them 0.9 A apart."""
    rim, _, _ = pore_region(atoms, pad)
    new, cell = atoms.copy(), atoms.cell.array
    p = new.positions.copy()
    for i in rim[rng.random(len(rim)) < fraction]:
        others = np.delete(np.arange(len(p)), i)
        for _ in range(20):
            step = rng.uniform(-dr, dr, 3)
            step[2] *= 0.3
            q = p[i] + step
            if np.linalg.norm(_wrap(p[others] - q, cell), axis=1).min() > 0.9:
                p[i] = q
                break
    new.positions = p
    return new


def randomise_rim(atoms, rng, amp: float, pad: float, min_distance: float = 1.0):
    """Move every rim atom to a random point within ``amp`` of its site."""
    rim, _, _ = pore_region(atoms, pad)
    new, cell = atoms.copy(), atoms.cell.array
    p = new.positions.copy()
    home = p.copy()
    for i in rng.permutation(rim):
        others = np.delete(np.arange(len(p)), i)
        for _ in range(50):
            v = rng.normal(size=3)
            v *= amp * rng.random() ** (1 / 3) / np.linalg.norm(v)
            v[2] *= 0.3
            q = home[i] + v
            if np.linalg.norm(_wrap(p[others] - q, cell), axis=1).min() > min_distance:
                p[i] = q
                break
    new.positions = p
    return new


def splice(a, b, rng, pad: float):
    """Child with ``a`` outside the pore region and, inside it, ``a`` and ``b``
    on either side of a random line.  Composition is kept.  None if it fails."""
    _, centre, radius = pore_region(a, pad)
    cell, reach = a.cell.array, radius + pad
    sa, sb = (np.array(x.get_chemical_symbols()) for x in (a, b))
    da, db = (_wrap(x.positions[:, :2] - centre, cell) for x in (a, b))
    ina, inb = np.linalg.norm(da, axis=1) < reach, np.linalg.norm(db, axis=1) < reach
    angle = rng.uniform(0, 2 * np.pi)
    normal = np.array([np.cos(angle), np.sin(angle)])
    ha, hb = da @ normal > 0, db @ normal > 0
    p = np.concatenate([a.positions[~ina], a.positions[ina & ha], b.positions[inb & ~hb]])
    s = np.concatenate([sa[~ina], sa[ina & ha], sb[inb & ~hb]])
    spare = np.concatenate([a.positions[ina & ~ha], b.positions[inb & hb]])
    spare_s = np.concatenate([sa[ina & ~ha], sb[inb & hb]])
    fixed = int((~ina).sum())
    target = {x: int((sa == x).sum()) for x in sorted(set(sa))}

    def distance(x, y):
        return np.linalg.norm(_wrap(x[:, None] - y[None], cell), axis=-1)

    while True:                                    # merge overlaps at the seam, drop surplus atoms
        d = distance(p, p)
        np.fill_diagonal(d, 9.0)
        d[:fixed, :fixed] = 9.0
        surplus = np.isin(s, [x for x in set(s) if (s == x).sum() > target.get(x, 0)])
        if d.min() < 0.9:
            i, j = np.unravel_index(d.argmin(), d.shape)
            free = [x for x in (i, j) if x >= fixed]
        elif surplus.any():
            i, j = np.unravel_index(np.where(surplus[:, None], d, 99.0).argmin(), d.shape)
            free = [x for x in (i, j) if x >= fixed and surplus[x]]
        else:
            break
        if not free:
            return None
        k = free[rng.integers(len(free))]
        p, s = np.delete(p, k, 0), np.delete(s, k)
    tries = 0
    while len(p) < len(a):                         # refill to the composition of a
        tries += 1
        if tries > 200:
            return None
        element = next(x for x in target if (s == x).sum() < target[x])
        pool = spare[spare_s == element]
        if len(pool) and rng.random() < 0.7:
            q = pool[rng.integers(len(pool))]
        else:
            t, r = rng.uniform(0, 2 * np.pi), rng.uniform(max(radius - 0.5, 0.5), reach)
            q = np.array([centre[0] + r * np.cos(t), centre[1] + r * np.sin(t), a.positions[:, 2].mean()])
        if distance(q[None], p).min() > 1.2:
            p, s = np.vstack([p, q]), np.append(s, element)
    child = a.copy()
    out = np.empty_like(p)
    for x in target:
        out[sa == x] = p[s == x]
    child.positions = out
    child.wrap()
    return child


# --- the searches ---------------------------------------------------------------

class _Chain:
    """What the six searches share: relaxation, validity, identity, dynamics."""

    def __init__(self, starts, calculator, settings: Settings, rng, chain: int, is_valid):
        self.starts, self.calc, self.s, self.rng, self.k, self.is_valid = starts, calculator, settings, rng, chain, is_valid

    def relax(self, atoms):
        """FIRE in place.  A fall of 1000 eV means the potential has broken down."""
        from ase.optimize import FIRE

        atoms.calc = self.calc
        opt = FIRE(atoms, logfile=None)
        try:
            first = None
            for _ in opt.irun(fmax=self.s.fmax, steps=self.s.max_steps):
                if opt.nsteps % 10 == 0:
                    e = float(atoms.get_potential_energy())
                    if first is None:
                        first = e
                    elif not np.isfinite(e) or e < first - 1000.0:
                        raise RuntimeError("collapse")
            return float(atoms.get_potential_energy()), float(np.linalg.norm(atoms.get_forces(), axis=1).max())
        except Exception:                          # calculators raise anything on broken structures
            return BAD, BAD

    def quench(self, atoms, reference=None, broken=False, **info):
        """Relax and return (record, valid)."""
        e, f = (BAD, BAD) if broken else self.relax(atoms)
        ok = bool(not broken and self.is_valid(atoms, e, f, e if reference is None else reference))
        collapsed = not ok and (not np.isfinite(e) or e > 1e8 or f > 100.0)
        done = atoms.copy()
        done.set_constraint()
        return Record(-1, done, e, f, ok, bool(collapsed), info), ok

    def first(self):
        """Relax starts in random order until one is valid."""
        for j in self.rng.permutation(len(self.starts)):
            r, ok = self.quench(_ruffle(self.starts[j].copy(), self.rng), kind="start", start=int(j))
            yield r
            if ok:
                return r.atoms, r.energy
        raise RuntimeError("no start relaxed to a valid sheet")

    def cycles(self):
        """Valid relaxed starts, for ever, each start used once per pass."""
        while True:
            for j in list(self.rng.permutation(len(self.starts)))[::-1]:
                r, ok = self.quench(_ruffle(self.starts[j].copy(), self.rng), kind="start", start=int(j))
                yield r, ok

    def identity(self, atoms, e):
        return e, int(((_pairs(atoms)[1] < 1.9 / 1.5).sum(1) == 2).sum())

    def same(self, x, y) -> bool:
        return abs(x[0] - y[0]) < self.s.same_energy and x[1] == y[1]

    def heat(self, atoms, T, fixed):
        from ase.constraints import FixAtoms
        from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

        md = atoms.copy()
        md.calc = self.calc
        md.set_constraint(FixAtoms(indices=fixed))
        MaxwellBoltzmannDistribution(md, temperature_K=T, rng=self.rng)
        return md

    def langevin(self, md, T, reference) -> tuple[float, bool]:
        """Run the rim; returns (potential energy, broken)."""
        from ase import units
        from ase.md.langevin import Langevin

        try:
            Langevin(md, timestep=self.s.timestep * units.fs, temperature_K=T, friction=self.s.friction / units.fs,
                     fixcm=False, rng=self.rng).run(self.s.md_steps)
            e = float(md.get_potential_energy())
        except Exception:
            return np.nan, True
        return e, bool(not np.isfinite(e) or e < reference - 30.0)

    def still(self, md):
        new = md.copy()
        new.set_constraint()
        new.set_momenta(np.zeros((len(new), 3)))
        return new


def _bh(c: _Chain) -> Iterator[Record]:
    s, rng = c.s, c.rng
    kT = s.kT[c.k % len(s.kT)]
    cur, e_cur = yield from c.first()
    reference, dr, recent = e_cur, s.dr, []
    while True:
        new = _ruffle(displace(cur, rng, dr, s.fraction, s.pad), rng)
        r, ok = c.quench(new, reference, kind="hop", dr=round(dr, 3), kT=kT)
        same = bool(ok and c.same(c.identity(r.atoms, r.energy), c.identity(cur, e_cur)))
        accepted = bool(ok and (r.energy < e_cur or rng.random() < np.exp(-(r.energy - e_cur) / kT)))
        r.info.update(same=same, accepted=accepted)
        yield r
        if accepted:
            cur, e_cur = r.atoms, r.energy
        recent.append((ok, same))
        if len(recent) == 20:       # larger steps when hops fall back, smaller when they break the sheet
            back, broken = np.mean([x for _, x in recent]), np.mean([not o for o, _ in recent])
            recent = []
            if broken > 0.5:
                dr = max(0.3, dr * 0.9)
            elif back > 0.5:
                dr = min(1.5, dr * 1.1)


def _mh(c: _Chain) -> Iterator[Record]:
    from ase import units
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    from ase.md.verlet import VelocityVerlet

    s = c.s
    cur, e_cur = yield from c.first()
    reference, here = e_cur, c.identity(cur, e_cur)
    visited, T, threshold = [here], s.mh_T[c.k % len(s.mh_T)], s.mh_threshold
    while True:
        md = cur.copy()
        md.calc = c.calc
        rim, _, _ = pore_region(md, s.pad)
        MaxwellBoltzmannDistribution(md, temperature_K=T, rng=c.rng)
        v = md.get_velocities()
        moving = np.zeros(len(md), bool)
        moving[rim] = True
        v[~moving] = 0.0
        v[moving] -= v[moving].mean(0)
        md.set_velocities(v)
        dyn = VelocityVerlet(md, timestep=s.timestep * units.fs)
        e, minima, broken = [], 0, False
        try:
            for _ in range(s.mh_md_max):
                dyn.run(1)
                e.append(float(md.get_potential_energy()))
                if not np.isfinite(e[-1]) or e[-1] < reference - 30.0:
                    broken = True
                    break
                if len(e) >= 3 and e[-2] < e[-3] and e[-2] < e[-1]:
                    minima += 1
                    if minima >= s.mh_md_minima:
                        break
        except Exception:
            broken = True
        r, ok = c.quench(c.still(md), reference, broken, kind="hop")
        there = c.identity(r.atoms, r.energy) if ok else None
        same = bool(ok and c.same(there, here))
        seen = bool(ok and any(c.same(there, x) for x in visited))
        accepted = False
        if not ok:
            T /= 1.1                # the escape was too violent
        elif same:
            T *= 1.1
        else:
            T *= 1.1 if seen else 1 / 1.1
            if not seen:
                visited.append(there)
            accepted = r.energy - e_cur < threshold
            threshold *= 0.98 if accepted else 1 / 0.98
        T, threshold = float(np.clip(T, 300.0, 8000.0)), float(np.clip(threshold, 0.05, 5.0))
        r.info.update(same=same, seen=seen, accepted=accepted, T=round(T, 1), threshold=round(threshold, 3))
        yield r
        if accepted:
            cur, e_cur, here = r.atoms, r.energy, there


def _ga(c: _Chain) -> Iterator[Record]:
    s, rng = c.s, c.rng
    pop: list[tuple] = []           # (energy, atoms, identity)
    order = list(rng.permutation(len(c.starts)))

    def newcomer():
        j = order.pop()
        r, ok = c.quench(_ruffle(c.starts[j].copy(), rng), kind="start", start=int(j))
        yield r
        x = c.identity(r.atoms, r.energy) if ok else None
        if ok and not any(c.same(x, y[2]) for y in pop):
            pop.append((r.energy, r.atoms, x))
            return True
        return False

    def mutate(atoms):
        return _ruffle(displace(atoms, rng, s.dr * 0.5, s.fraction, s.pad), rng)

    while len(pop) < s.population and order:
        yield from newcomer()
    if len(pop) < 2:
        raise RuntimeError("fewer than two different valid starts: give more starts")
    reference, stall = min(x[0] for x in pop), 0
    while True:
        pop.sort(key=lambda x: x[0])
        if stall >= 100 and order:  # stuck: a fresh start replaces the worst member
            stall, worst = 0, pop.pop()
            if not (yield from newcomer()):
                pop.append(worst)
            continue
        weight = np.exp(-np.arange(len(pop)) / (len(pop) / 3.0))
        i, j = rng.choice(len(pop), 2, replace=False, p=weight / weight.sum())
        if rng.random() < 0.15:
            child, op = mutate(pop[i][1]), "displace"
        else:
            child, op = None, "splice"
            for _ in range(20):
                child = splice(pop[i][1], pop[j][1], rng, s.pad)
                if child is not None:
                    break
            if child is None:
                child, op = mutate(pop[i][1]), "displace"
            elif rng.random() < s.mutation:
                child, op = mutate(child), "splice+displace"
            else:
                child = _ruffle(child, rng)
        r, ok = c.quench(child, reference, kind="child", op=op)
        x = c.identity(r.atoms, r.energy) if ok else None
        same = bool(ok and any(c.same(x, y[2]) for y in pop))
        accepted = bool(ok and not same and r.energy < pop[-1][0])
        r.info.update(same=same, accepted=accepted)
        yield r
        stall += 1
        if accepted:
            pop[-1], stall = (r.energy, r.atoms, x), 0


def _rs(c: _Chain) -> Iterator[Record]:
    i = 0
    while True:
        j = int(c.rng.integers(len(c.starts)))
        amp, pad = (0.5, 1.0, 1.5)[i % 3], (2.0, 3.0)[(i // 3) % 2]
        yield c.quench(randomise_rim(c.starts[j], c.rng, amp, pad), kind="sample", start=j, amp=amp, pad=pad)[0]
        i += 1


def _sa(c: _Chain) -> Iterator[Record]:
    s = c.s
    high = s.sa_T_high[c.k % len(s.sa_T_high)]
    for r, ok in c.cycles():
        yield r
        if not ok:
            continue
        cur, reference = r.atoms, r.energy
        fixed = np.setdiff1d(np.arange(len(cur)), pore_region(cur, s.md_pad)[0])
        md = c.heat(cur, high, fixed)
        for q in range(s.rounds):
            T = high * (s.T_low / high) ** (q / max(1, s.rounds - 1))
            _, broken = c.langevin(md, T, reference)
            r, ok = c.quench(c.still(md), reference, broken, kind="quench", round=q, T=round(T, 1))
            yield r
            if ok:
                cur = r.atoms
            else:
                md = c.heat(cur, T, fixed)


def _pt(c: _Chain) -> Iterator[Record]:
    from ase import units

    s = c.s
    n = s.replicas
    T = [s.T_low * (s.pt_T_high / s.T_low) ** (i / max(1, n - 1)) for i in range(n)]
    for r, ok in c.cycles():
        yield r
        if not ok:
            continue
        reference = r.energy
        fixed = np.setdiff1d(np.arange(len(r.atoms)), pore_region(r.atoms, s.md_pad)[0])
        md = [c.heat(r.atoms, t, fixed) for t in T]
        last = [r.atoms] * n
        for q in range(s.rounds):
            e, broken = map(list, zip(*(c.langevin(md[i], T[i], reference) for i in range(n))))
            for i in range(q % 2, n - 1, 2):       # swap neighbours, odd and even pairs in turn
                if broken[i] or broken[i + 1]:
                    continue
                d = (1 / (units.kB * T[i]) - 1 / (units.kB * T[i + 1])) * (e[i] - e[i + 1])
                if d >= 0 or c.rng.random() < np.exp(d):
                    x, y = md[i], md[i + 1]
                    px, py, vx, vy = x.get_positions(), y.get_positions(), x.get_velocities(), y.get_velocities()
                    f = np.sqrt(T[i] / T[i + 1])
                    x.set_positions(py), y.set_positions(px)
                    x.set_velocities(vy * f), y.set_velocities(vx / f)
                    e[i], e[i + 1] = e[i + 1], e[i]
            for i in range(n):
                r, ok = c.quench(c.still(md[i]), reference, broken[i], kind="quench", round=q, T=round(T[i], 1))
                yield r
                if ok:
                    last[i] = r.atoms
                else:
                    md[i] = c.heat(last[i], T[i], fixed)


METHODS: dict[str, Callable[[_Chain], Iterator[Record]]] = {"bh": _bh, "mh": _mh, "ga": _ga, "rs": _rs, "sa": _sa, "pt": _pt}


def run(method: str, starts: Sequence[Any], calculator, n_relax: int, *, chain: int = 0, seed: int = 0,
        settings: Settings | None = None, is_valid: Callable = valid_sheet, hours: float | None = None,
        out: str | Path | None = None) -> list[Record]:
    """Run one chain until it has used ``n_relax`` relaxations (or ``hours``).

    With ``out``, every relaxation is logged to ``out/<method>_<chain>.jsonl``
    and every valid minimum is written to the ``.extxyz`` file next to it.
    """
    search = METHODS[method](_Chain(list(starts), calculator, settings or Settings(), np.random.default_rng([seed, chain]), chain, is_valid))
    log = xyz = None
    if out is not None:
        Path(out).mkdir(parents=True, exist_ok=True)
        log, xyz = (Path(out) / f"{method}_{chain:03d}{x}" for x in (".jsonl", ".extxyz"))
        for p in (log, xyz):
            p.write_text("")
    t0, used, records = time.time(), 0, []
    while used < n_relax and (hours is None or time.time() - t0 < 3600 * hours):
        r = next(search)
        r.step = len(records)
        records.append(r)
        used += not r.collapsed
        if log is not None:
            row = dict(step=r.step, energy=r.energy, fmax=r.fmax, valid=r.valid, collapsed=r.collapsed, **r.info)
            with open(log, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            if r.valid:
                from ase.io import write
                a = r.atoms.copy()
                a.arrays.pop("momenta", None)
                a.info = {"step": r.step, "energy_eV": r.energy}
                write(xyz, a, format="extxyz", append=True)
    return records


def words_found(records: Iterable[Record], profile, library, *, simple_rims: bool = True) -> dict:
    """Word -> (relaxations used when it was first found, lowest energy).
    With ``simple_rims``, rims that pass an atom twice are not counted."""
    from .encode import encode

    out: dict = {}
    used = 0
    for r in records:
        used += not r.collapsed
        if not r.valid:
            continue
        enc = encode(r.atoms, profile, library)
        w = enc.word
        if w is not None and (enc.simple_rim or not simple_rims):
            first, e = out.get(w, (used, np.inf))
            out[w] = (first, min(e, r.energy))
    return out
