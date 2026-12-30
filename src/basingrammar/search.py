"""BGE search: list every candidate, rank, build, relax, collect the basins.

Stochastic searches (basin hopping, genetic algorithms, ...) find low-energy
structures by repeated random trials.  BGE writes the whole candidate set down
first, as words, and spends relaxations only on the words that rank low::

    candidates()  every word of the requested pore size
    rank()        sequence estimator; keep the words inside an energy window
    build_all()   word -> unrelaxed structure, all in the same supercell
    relax_all()   your interatomic potential or DFT
    collect()     read every relaxed structure back; one basin per final word

:func:`search` runs the five stages in order.  Each stage can also be called on
its own, for example to relax the built structures on a cluster.

A *basin* is identified by the word read back after relaxation, so two
candidates that relax to the same pore count once.  Energies are compared only
between structures of the same composition.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from . import word as W
from .build import BuildError, build
from .encode import encode
from .enumerate import enumerate_words
from .fastenum import FastEnumerator, available
from .motif import MotifLibrary
from .parents import Lattice, default_lattice, enumerate_parents
from .profile import MaterialProfile

Relaxer = Callable[[Any], "tuple[Any, float]"]


@dataclass
class Candidate:
    """One word on its way through the search."""

    word: W.Word
    parent: W.Word
    parent_v: int
    effective_v: int
    estimate: float | None = None
    status: str = "listed"            # listed, built, build_failed, relaxed, relax_failed
    detail: str | None = None
    atoms: Any = None                 # latest structure (built, then relaxed)
    energy: float | None = None       # total energy after relaxation
    final_word: W.Word | None = None  # word read back after relaxation

    @property
    def retained(self) -> bool:
        """The relaxed structure still reads as the word it was built from."""
        return self.final_word is not None and self.final_word == self.word


@dataclass
class Basin:
    word: W.Word
    energy: float
    relative_energy: float            # above the lowest basin of the same composition
    formula: str
    atoms: Any
    starts: tuple[W.Word, ...]        # candidate words that relaxed into it


@dataclass
class SearchResult:
    basins: list[Basin]
    candidates: list[Candidate]       # the words that were selected for building
    n_enumerated: int                 # all words of this size
    info: dict = field(default_factory=dict)

    def summary(self) -> dict:
        n = lambda *s: sum(c.status in s for c in self.candidates)
        return {"enumerated": self.n_enumerated, "selected": len(self.candidates),
                "built": n("built", "relaxed", "relax_failed"), "build_failed": n("build_failed"),
                "relaxed": n("relaxed"), "relax_failed": n("relax_failed"),
                "unreadable_after_relaxation": sum(c.status == "relaxed" and c.final_word is None for c in self.candidates),
                "basins": len(self.basins), **self.info}


def candidates(profile: MaterialProfile, library: MotifLibrary, v: int, *, lattice: Lattice | None = None,
               max_parent_v: int | None = None, max_motifs: int = 3, simple_rims: bool = True) -> list[Candidate]:
    """Every word whose pore misses exactly ``v`` atoms, up to a parent size.

    Motifs put atoms back into the pore, so words of size ``v`` also come from
    larger parent pores.  Parents up to ``max_parent_v`` (default ``v + 6``)
    are used, so by default a word may add back at most six atoms; raise it to
    include more.  The number of words grows quickly with this limit.
    ``simple_rims=False`` adds parents whose rim passes an atom twice (dangling
    atoms, letter ``0``, and chains); they lie high in energy.
    """
    if v < 1:
        raise ValueError("v must be at least 1")
    top = v + 6 if max_parent_v is None else max_parent_v
    if top < v:
        raise ValueError("max_parent_v must be at least v")
    parents = enumerate_parents(lattice or default_lattice(profile), profile, top, simple_rims=simple_rims)
    wanted = {p: words for p, words in parents.items() if p >= v}
    if available():
        fast = FastEnumerator(library, sorted({int(x) for ps in wanted.values() for w in ps for x in w}), max_motifs=max_motifs)
        found: dict[W.Word, Candidate] = {}
        for pv in sorted(wanted):
            for letters in wanted[pv]:
                parent = W.canonical(tuple((W.PARENT, int(x), 0) for x in letters))
                block = fast(parent, pv - v)
                for w, added in zip(fast.words(block), block.added):
                    if pv - added == v:
                        found.setdefault(w, Candidate(w, parent, pv, v))
        return list(found.values())
    return [Candidate(e.word, e.parent, e.parent_v, e.effective_v)
            for e in enumerate_words(wanted, library, max_motifs=max_motifs,
                                     min_effective_v=v, effective_v=(v,))]


def rank(cands: Iterable[Candidate], estimator=None, *, window: float | None = None, max_words: int | None = None) -> list[Candidate]:
    """Sort by estimated energy; keep those within ``window`` (eV) of the lowest
    estimate, and at most ``max_words``.

    ``estimator`` is anything with ``predict(words) -> energies``, such as
    :class:`basingrammar.estimator.Estimator`.
    """
    out = list(cands)
    if estimator is None:
        if window is not None or max_words is not None:
            raise ValueError("window and max_words need an estimator to rank the words")
        return out
    if not out:
        return out
    values = np.asarray(estimator.predict([c.word for c in out]), dtype=float)
    if values.shape != (len(out),) or not np.isfinite(values).all():
        raise ValueError("the estimator must return one finite energy per word")
    for c, e in zip(out, values):
        c.estimate = float(e)
    out.sort(key=lambda c: (c.estimate, c.word))
    if window is not None:
        out = [c for c in out if c.estimate <= out[0].estimate + window]
    return out if max_words is None else out[:max_words]


def build_all(cands: Sequence[Candidate], profile: MaterialProfile, library: MotifLibrary, *,
              lattice: Lattice | None = None, repeat: int | None = None) -> int:
    """Build every candidate in one common supercell; returns its repeat.

    With ``repeat=None`` the smallest cell that suits every pore is used, so
    that total energies of equal composition can be compared directly.
    """
    lattice = lattice or default_lattice(profile)
    a = float(np.linalg.norm(lattice.vectors[0]))
    cells: dict[int, int] = {}

    def one(i: int, rep: int | None) -> None:
        c = cands[i]
        try:
            res = build(c.word, profile, library, lattice, repeat=rep)
        except BuildError as exc:
            c.status, c.detail = "build_failed", str(exc)
            return
        # a word that reads back only after relaxation is still worth relaxing
        c.status, c.atoms = "built", res.atoms
        c.detail = None if res.status == "built" else "reads differently before relaxation"
        cells[i] = int(round(float(np.linalg.norm(res.atoms.cell[0])) / a))

    for i in range(len(cands)):
        one(i, repeat)
    common = repeat or max(cells.values(), default=0)
    for i, rep in list(cells.items()):
        if rep != common:
            one(i, common)
    return common


def ase_relaxer(calculator, *, fmax: float = 0.05, steps: int = 500) -> Relaxer:
    """Fixed-cell FIRE relaxation with any ASE calculator."""

    def relax(atoms):
        from ase.optimize import FIRE
        atoms = atoms.copy()
        atoms.calc = calculator
        opt = FIRE(atoms, logfile=None)
        opt.run(fmax=fmax, steps=steps)
        energy = float(atoms.get_potential_energy())
        force = float(np.linalg.norm(atoms.get_forces(), axis=1).max())
        if not np.isfinite(energy) or not force <= fmax:
            raise RuntimeError(f"not converged after {steps} steps (max force {force:.3f} eV/A)")
        atoms.calc = None
        return atoms, energy

    return relax


def relax_all(cands: Iterable[Candidate], relax: Relaxer, *, progress: Callable[[Candidate], None] | None = None) -> None:
    """Relax every built candidate.  A failure is recorded and does not stop the run."""
    for c in cands:
        if c.status != "built":
            continue
        try:
            c.atoms, energy = relax(c.atoms)
            c.energy, c.status = float(energy), "relaxed"
        except Exception as exc:  # calculators raise anything
            c.status, c.detail = "relax_failed", f"{type(exc).__name__}: {exc}"
        if progress is not None:
            progress(c)


def collect(cands: Iterable[Candidate], profile: MaterialProfile, library: MotifLibrary, *, simple_rims: bool = True) -> list[Basin]:
    """Read relaxed structures back and keep the lowest energy of each word.
    With ``simple_rims`` a rim that passes an atom twice is not counted as a basin."""
    groups: dict[tuple[str, W.Word], list[Candidate]] = {}
    for c in cands:
        if c.status != "relaxed":
            continue
        enc = encode(c.atoms, profile, library)
        c.final_word = enc.word
        if enc.word is None:
            c.detail = f"unreadable after relaxation: {enc.reason}"
            continue
        if simple_rims and not enc.simple_rim:
            c.detail = "the relaxed rim passes an atom twice"
            continue
        groups.setdefault((c.atoms.get_chemical_formula(), enc.word), []).append(c)
    lowest: dict[str, float] = {}
    for (formula, _), group in groups.items():
        lowest[formula] = min([lowest.get(formula, np.inf), *(c.energy for c in group)])
    out = []
    for (formula, word), group in groups.items():
        best = min(group, key=lambda c: c.energy)
        out.append(Basin(word, best.energy, best.energy - lowest[formula], formula, best.atoms,
                         tuple(c.word for c in group)))
    return sorted(out, key=lambda b: (b.formula, b.relative_energy, b.word))


def search(profile: MaterialProfile, library: MotifLibrary, v: int, *, calculator=None, relax: Relaxer | None = None,
           estimator=None, window: float | None = None, max_words: int | None = None, lattice: Lattice | None = None,
           max_parent_v: int | None = None, max_motifs: int = 3, repeat: int | None = None,
           fmax: float = 0.05, steps: int = 500, simple_rims: bool = True,
           progress: Callable[[Candidate], None] | None = None) -> SearchResult:
    """Run the whole BGE search for pores missing ``v`` atoms.

    Give the energy model as an ASE ``calculator``, or as a function
    ``relax(atoms) -> (relaxed_atoms, energy)``.  With neither, the search
    stops after building and returns the structures.  Without an ``estimator``
    every enumerated word is built and relaxed.  ``simple_rims=False`` also
    searches rims with dangling atoms and chains (see :func:`candidates`).
    """
    if calculator is not None and relax is not None:
        raise ValueError("give either calculator or relax, not both")
    lattice = lattice or default_lattice(profile)
    pool = candidates(profile, library, v, lattice=lattice, max_parent_v=max_parent_v, max_motifs=max_motifs, simple_rims=simple_rims)
    chosen = rank(pool, estimator, window=window, max_words=max_words)
    common = build_all(chosen, profile, library, lattice=lattice, repeat=repeat)
    if calculator is not None:
        relax = ase_relaxer(calculator, fmax=fmax, steps=steps)
    basins: list[Basin] = []
    if relax is not None:
        relax_all(chosen, relax, progress=progress)
        basins = collect(chosen, profile, library, simple_rims=simple_rims)
    return SearchResult(basins, chosen, len(pool), {"v": v, "supercell_repeat": common})


def write(result: SearchResult, out: str | Path, profile: MaterialProfile) -> Path:
    """Write ``summary.json``, ``candidates.csv``, ``basins.csv`` and the structures."""
    out = Path(out)
    names = dict(profile.letter_display)
    show = lambda w: "" if w is None else W.display(w, names)
    (out / "structures").mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(result.summary(), indent=2) + "\n", encoding="utf-8")
    with open(out / "candidates.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "word", "parent", "parent_v", "effective_v", "estimate_eV", "status", "energy_eV", "final_word", "retained", "detail"])
        for i, c in enumerate(result.candidates, 1):
            w.writerow([f"c{i:05d}", show(c.word), show(c.parent), c.parent_v, c.effective_v, c.estimate, c.status,
                        c.energy, show(c.final_word), c.retained if c.status == "relaxed" else "", c.detail])
            if c.atoms is not None:
                c.atoms.write(out / "structures" / f"c{i:05d}.vasp", format="vasp", sort=True)
    with open(out / "basins.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["rank", "word", "relative_energy_eV", "energy_eV", "formula", "n_starts"])
        for i, b in enumerate(result.basins, 1):
            w.writerow([i, show(b.word), f"{b.relative_energy:.6f}", f"{b.energy:.6f}", b.formula, len(b.starts)])
            b.atoms.write(out / "structures" / f"basin{i:04d}.vasp", format="vasp", sort=True)
    return out
