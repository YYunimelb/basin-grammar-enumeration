"""Sample relaxed pores with several potentials and learn the motif alphabet.

The first step of BGE for a new material::

    starts  = make_starts(sheet, sizes=range(4, 9), per_group=50)
    samples = relax_starts(starts, {"potential_a": relax_a, "potential_b": relax_b}, out="samples")
    result  = alphabet(samples, PROFILE, window=3.0)
    result.curve          # distinct rules after 1, 2, ... starts per group

Every potential relaxes the same starts, so one potential's blind spots are
covered by the others.  When the curve is flat, more sampling finds no new
motifs inside the energy window; if it still rises, add starts with
``first=`` and repeat.

``relax`` functions have the form ``relax(atoms) -> (relaxed_atoms, energy)``;
:func:`basingrammar.search.ase_relaxer` makes one from any ASE calculator.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from .generate import COVALENT, HIGH, LOW, Regime, spefs_start
from .learn import Rule, observe
from .profile import MaterialProfile

REGIMES: Mapping[str, Regime] = {"low": LOW, "high": HIGH}


@dataclass
class Start:
    tag: str
    size: int
    regime: str
    index: int                # start number within its (size, regime) group
    atoms: Any


@dataclass
class Sample:
    tag: str
    size: int
    regime: str
    index: int
    potential: str
    status: str               # "ok", "failed" or "unphysical"
    energy: float | None = None
    atoms: Any = None
    detail: str | None = None


def make_starts(sheet, sizes: Iterable[int], per_group: int, *, regimes: Mapping[str, Regime] = REGIMES, first: int = 0,
                seed: int = 0, decorate: Callable | None = None) -> list[Start]:
    """SPEFS starts for every size and regime.

    Start number ``k`` depends only on ``seed``, size, regime and ``k``, so a
    later call with ``first=per_group`` continues the same series.
    ``decorate(atoms, rng)`` may add atoms (for example O at the rim).
    """
    out = []
    for size in sizes:
        for r, (name, regime) in enumerate(regimes.items()):
            for k in range(first, first + per_group):
                rng = np.random.default_rng([seed, size, r, k])
                atoms = spefs_start(sheet, size, regime=regime, seed=rng)
                if decorate is not None:
                    atoms = decorate(atoms, rng)
                out.append(Start(f"V{size:02d}_{name}_{k:04d}", size, name, k, atoms))
    return out


def unphysical(atoms, *, shortest: float = 0.76, max_neighbours: int = 4) -> str | None:
    """Reason to discard a relaxed structure, or None.

    ``shortest`` is the smallest accepted distance as a fraction of the sum of
    covalent radii; neighbours are counted within 1.17 times that sum.
    """
    if not np.isfinite(atoms.positions).all():
        return "positions not finite"
    r = np.array([COVALENT[s] for s in atoms.get_chemical_symbols()])
    ratio = atoms.get_all_distances(mic=True) / (r[:, None] + r[None])
    np.fill_diagonal(ratio, np.inf)
    if ratio.min() < shortest:
        return "atoms too close"
    if int((ratio < 1.17).sum(1).max()) > max_neighbours:
        return "too many neighbours"
    return None


def relax_starts(starts: Sequence[Start], potentials: Mapping[str, Callable], *, out: str | Path | None = None) -> list[Sample]:
    """Relax every start with every potential.

    With ``out``, results are appended to ``out/<potential>.jsonl`` as they
    finish, and finished ones are not repeated when the call is run again.
    """
    samples = []
    for name, relax in potentials.items():
        path = None if out is None else Path(out) / f"{name}.jsonl"
        done: dict[str, Sample] = {}
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            done = {s.tag: s for s in load_samples(path)}
        for start in starts:
            if start.tag in done:
                samples.append(done[start.tag])
                continue
            s = Sample(start.tag, start.size, start.regime, start.index, name, "ok")
            try:
                s.atoms, energy = relax(start.atoms)
                s.energy = float(energy)
                s.detail = unphysical(s.atoms) if np.isfinite(s.energy) else "energy not finite"
                if s.detail:
                    s.status = "unphysical"
            except Exception as exc:  # calculators raise anything
                s.status, s.detail = "failed", f"{type(exc).__name__}: {exc}"
            samples.append(s)
            if path is not None:
                with open(path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(_to_json(s)) + "\n")
    return samples


def _to_json(s: Sample) -> dict:
    d = {k: getattr(s, k) for k in ("tag", "size", "regime", "index", "potential", "status", "energy", "detail")}
    if s.atoms is not None and s.status == "ok":
        d.update(symbols=s.atoms.get_chemical_symbols(), positions=s.atoms.positions.round(6).tolist(), cell=s.atoms.cell.array.tolist())
    return d


def load_samples(path: str | Path) -> list[Sample]:
    """Read one ``<potential>.jsonl`` file, or all of them in a folder."""
    from ase import Atoms

    path = Path(path)
    if path.is_dir():
        return [s for p in sorted(path.glob("*.jsonl")) for s in load_samples(p)]
    out = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                d = json.loads(line)
            except json.JSONDecodeError:      # a line cut off when a job was killed
                continue
            atoms = Atoms(d.pop("symbols"), positions=d.pop("positions"), cell=d.pop("cell"), pbc=True) if "symbols" in d else None
            out.append(Sample(**d, atoms=atoms))
    return out


@dataclass
class AlphabetResult:
    counts: Counter = field(default_factory=Counter)          # rule -> number of structures showing it
    first_index: dict[Rule, int] = field(default_factory=dict)  # rule -> smallest start index showing it
    lowest: dict[Rule, float] = field(default_factory=dict)   # rule -> lowest relative energy (eV) showing it
    curve: list[tuple[int, int]] = field(default_factory=list)  # (starts per group, distinct rules)
    used: int = 0
    unreadable: int = 0

    def new_after(self, n: int) -> int:
        """Rules first seen after ``n`` starts per group (0 = saturated by then)."""
        return sum(k >= n for k in self.first_index.values())


def alphabet(samples: Iterable[Sample], profile: MaterialProfile, *, window: float = 3.0) -> AlphabetResult:
    """Motif rules in all structures within ``window`` (eV) of their group's
    lowest energy.  A group is one composition relaxed with one potential."""
    good = [s for s in samples if s.status == "ok"]
    group = lambda s: (s.potential, s.atoms.get_chemical_formula(), tuple(np.round(s.atoms.cell.lengths(), 3)))
    keys = [group(s) for s in good]
    low: dict[tuple, float] = {}
    for s, k in zip(good, keys):
        low[k] = min(low.get(k, np.inf), s.energy)
    res = AlphabetResult()
    last = -1
    for s, k in zip(good, keys):
        last = max(last, s.index)
        de = s.energy - low[k]
        if de > window:
            continue
        seen = observe(s.atoms, profile)
        res.used += 1
        if seen.status != "ok":
            res.unreadable += 1
            continue
        for rule in set(seen.rules):
            res.counts[rule] += 1
            res.first_index[rule] = min(res.first_index.get(rule, s.index), s.index)
            res.lowest[rule] = min(res.lowest.get(rule, np.inf), de)
    res.curve = [(n, sum(k < n for k in res.first_index.values())) for n in range(1, last + 2)]
    return res
