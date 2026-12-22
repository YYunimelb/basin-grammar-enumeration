"""Relaxed structures -> a complete motif library.

:mod:`basingrammar.learn` lists the Base -> Recon rules of a material.  This
module turns the structures that show them into a
:class:`~basingrammar.motif.MotifLibrary` that can enumerate and build:

* the rim behind each reconstructed run is recovered from the atoms, and any
  older reconstruction on it is read the same way, so a motif that grew on
  another motif is written in terms of it;
* the local geometry (Base path, added atoms and their elements, bonds) is cut
  from the lowest-energy structure showing the motif.

A rule met only as an intermediate step (behind another motif, never on a final
rim) is kept as a private motif: words may pass through it but never show it.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from . import word as W
from .boundary import (PoreTopology, TopologyError, _newly_exposed_path, _path_rings, _prune_residue,
                       canonical_rule, framework_graph, path_tokens, pore_topology, reconstructed_runs)
from .graph import Sheet
from .motif import Motif, MotifLibrary
from .profile import MaterialProfile

Rule = tuple[tuple[int, ...], tuple[int, ...]]


@dataclass(frozen=True)
class Occurrence:
    """One motif seen on one structure, in the rule's canonical direction."""

    rule: Rule
    base: tuple                 # letters (int) and (rule, orientation) pairs, along the Base path
    added: int
    template: dict
    energy: float
    source: str
    final: bool                 # on the relaxed rim (False: only behind another motif)
    parts: tuple["Occurrence", ...] = ()

    @property
    def depth(self) -> int:
        return 1 + max(p.depth for p in self.parts) if self.parts else 0


def _run_atoms(topology: PoreTopology, edges: Sequence[int]) -> list[int]:
    b = topology.pore.atoms
    return [b[edges[0]], *(b[(i + 1) % len(b)] for i in edges)]


def _unwrap(sheet: Sheet, atoms: Sequence[int], bonds) -> np.ndarray:
    """Coordinates of a bonded set of atoms, unwrapped, first atom at the origin."""
    xyz = {atoms[0]: np.zeros(3)}
    todo = [atoms[0]]
    near: dict[int, list[int]] = {a: [] for a in atoms}
    for a, b in bonds:
        near[a].append(b)
        near[b].append(a)
    while todo:
        a = todo.pop()
        for b in near[a]:
            if b not in xyz:
                xyz[b] = xyz[a] + sheet.mic_vector(a, b)
                todo.append(b)
    if len(xyz) != len(atoms):
        raise TopologyError("motif atoms are not connected")
    return np.array([xyz[a] for a in atoms])


def _occurrence(sheet, topology: PoreTopology, edges, profile: MaterialProfile, energy, source, final) -> Occurrence:
    boundary = tuple(topology.pore.atoms)
    if len(edges) == len(boundary):
        raise TopologyError("entire pore boundary is reconstructed")
    run = _run_atoms(topology, edges)
    rings = tuple(topology.ring_sizes[i] for i in edges)
    if set(rings) - set(profile.reconstructed_ring_sizes):
        raise TopologyError("ring sizes outside profile")
    graph = topology.graph
    parent = {a: list(n) for a, n in graph.items()}
    for a, b in zip(run, run[1:]):
        parent[a].remove(b)
        parent[b].remove(a)
    parent, added = _prune_residue(parent, run)
    before = pore_topology(sheet, parent, profile)
    rim = tuple(before.pore.atoms)
    if not {run[0], run[-1]} <= set(rim):
        raise TopologyError("run end points vanished from the parent rim")
    path = _newly_exposed_path(rim, (run[0], run[-1]), frozenset(boundary))
    if not _path_rings(rim, before.ring_sizes, path):
        raise TopologyError("parent path has no bonds")
    sym = sheet.symbols
    base = path_tokens(before.graph, rim, before.ring_sizes, path, profile, sym)
    recon = (profile.letter(len(graph[run[0]]), sym[run[0]]), *rings, profile.letter(len(graph[run[-1]]), sym[run[-1]]))
    rule, orientation = canonical_rule(base, recon)
    if orientation < 0:
        path, run = path[::-1], run[::-1]

    # older reconstructions on the Base path
    at = {a: k for k, a in enumerate(path)}
    inner: dict[int, tuple[int, int, Occurrence]] = {}
    for old in reconstructed_runs(before.ring_sizes, profile):
        atoms = _run_atoms(before, old)
        inside = [at.get(a) for a in atoms]
        if all(k is None for k in inside[1:-1]) and (inside[0] is None or inside[-1] is None):
            continue
        step = -1 if inside[0] is None or (inside[-1] is not None and inside[-1] < inside[0]) else 1
        if inside != list(range(inside[0] or 0, (inside[0] or 0) + step * len(atoms), step)):
            raise TopologyError("Base path cuts through an older reconstruction")
        part = _occurrence(sheet, before, old, profile, energy, source, False)
        sign = 1 if part.template["_run"][0] == path[min(inside)] else -1
        inner[min(inside)] = (max(inside), sign, part)
    word, parts, k = [], [], 0
    while k < len(path):
        if k in inner:
            last, sign, part = inner[k]
            word.append((part.rule, sign))
            parts.append(part)
            k = last + 1
        else:
            word.append(profile.letter(len(before.graph[path[k]]), sym[path[k]]))
            k += 1

    atoms = [*path, *added]
    local = {a: i for i, a in enumerate(atoms)}
    bonds = sorted({tuple(sorted((a, b))) for a in atoms for b in graph[a] if b in local}, key=lambda p: sorted((local[p[0]], local[p[1]])))
    xyz = np.round(_unwrap(sheet, atoms, bonds), 4).tolist()
    template = {
        "base_xyz": xyz[: len(path)], "added_xyz": xyz[len(path):], "added_symbols": [sym[a] for a in added],
        "run": [local[a] for a in run], "bonds": sorted(sorted((local[a], local[b])) for a, b in bonds), "_run": run,
    }
    return Occurrence(rule, tuple(word), len(added), template, float(energy), source, final, tuple(parts))


def occurrences(structure, profile: MaterialProfile, *, energy: float = 0.0, source: str = "", graph=None) -> tuple[list[Occurrence], int]:
    """Every motif on the rim of one relaxed structure, with its history, and
    the number of reconstructed runs whose parent rim could not be recovered."""
    sheet = structure if isinstance(structure, Sheet) else Sheet.from_ase(structure)
    topology = pore_topology(sheet, framework_graph(sheet, profile) if graph is None else graph, profile)
    out, skipped = [], 0
    for run in reconstructed_runs(topology.ring_sizes, profile):
        try:
            out.append(_occurrence(sheet, topology, tuple(run), profile, energy, source, True))
        except TopologyError:             # for example two reconstructions grown into each other
            skipped += 1
    return out, skipped


@dataclass
class LibraryReport:
    library: MotifLibrary
    structures: int = 0
    unreadable: int = 0                  # no pore rim, or a rim atom outside the profile
    skipped_runs: int = 0                # reconstructed runs whose parent rim is unclear
    counts: Counter = None               # motif id -> structures showing it
    histories: dict = None               # motif id -> number of different histories met


def build_library(structures: Iterable, profile: MaterialProfile, *, metadata: dict | None = None) -> LibraryReport:
    """Motif library of ``structures``: items are ``(atoms, energy, name)``.

    ``energy`` only ranks the geometries (use the energy above the lowest
    structure of the same composition).  Ids run S01, S02 ... and D01, D02 ...
    in order of Base and Recon, so the same rules always get the same ids.
    """
    seen: dict[Rule, list[Occurrence]] = {}
    shown: Counter = Counter()
    n = bad = skipped = 0

    def collect(o: Occurrence):
        seen.setdefault(o.rule, []).append(o)
        for p in o.parts:
            collect(p)

    for atoms, energy, name in structures:
        n += 1
        try:
            found, lost = occurrences(atoms, profile, energy=energy, source=name)
        except (TopologyError, ValueError, KeyError):
            bad += 1
            continue
        skipped += lost
        for o in found:
            collect(o)
        shown.update({o.rule for o in found})

    # simplest history first, then the most common one, then the lowest energy
    chosen: dict[Rule, Occurrence] = {}
    histories = {}
    for rule, occ in seen.items():
        freq = Counter(o.base for o in occ)
        histories[rule] = len(freq)
        chosen[rule] = min(occ, key=lambda o: (o.depth, -freq[o.base], o.energy, o.source))
    needed: set[Rule] = set()

    def need(rule):
        if rule not in needed:
            needed.add(rule)
            for p in chosen[rule].base:
                if isinstance(p, tuple):
                    need(p[0])

    for rule in shown:
        need(rule)

    tokens: dict[Rule, W.Token] = {}
    index = Counter()
    for rule in sorted(needed):
        same = rule[0] == rule[0][::-1] and rule[1] == rule[1][::-1]
        kind = W.PRIVATE if rule not in shown else W.SYMMETRIC if same else W.DIRECTED
        index[kind] += 1
        tokens[rule] = (kind, index[kind], 1)

    # A rule that reads the same both ways has no sign, unless its history has one.
    def flat(rule):
        return rule[0] == rule[0][::-1] and rule[1] == rule[1][::-1]

    signed: set[Rule] = set()

    def token(rule, sign):
        return (*tokens[rule][:2], 0 if flat(rule) and rule not in signed else sign)

    while True:                           # a sign can be inherited through several levels
        words = {r: tuple(token(*p) if isinstance(p, tuple) else (W.PARENT, p, 0) for p in chosen[r].base) for r in needed}
        more = {r for r in needed if flat(r) and words[r] != W.mirror(words[r])}
        if more <= signed:
            break
        signed |= more

    motifs = []
    for rule in sorted(needed, key=lambda r: tokens[r]):
        kind, i, _ = tokens[rule]
        o = chosen[rule]
        out = token(rule, 1)
        motifs.append(Motif(
            id=f"{W._PREFIX[kind]}{i:02d}", kind=kind, index=i, base=rule[0], recon=rule[1],
            base_word_forward=words[rule], base_word_reverse=W.mirror(words[rule]),
            output_forward=(out,), output_reverse=(W.mirror_token(out),),
            added_atoms=o.added, depth=o.depth, public=kind != W.PRIVATE,
            template={k: v for k, v in o.template.items() if k != "_run"},
            metadata={"source": o.source, "energy": round(o.energy, 4), "structures": shown[rule]},
        ))
    lib = MotifLibrary(profile.name, motifs, signed_symmetric={tokens[r][1] for r in signed if tokens[r][0] == W.SYMMETRIC}, metadata=metadata)
    ids = {m.rule_key: m.id for m in motifs}
    return LibraryReport(lib, n, bad, skipped, Counter({ids[r]: c for r, c in shown.items()}), {ids[r]: histories[r] for r in needed})
