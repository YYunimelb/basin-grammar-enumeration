"""Pore boundary: trace the pore face, apply the isolated-ring rule, and read
the rim as tokens.

Terminology
-----------
* **pore face** - the face of the planar bond graph that is the pore.
* **material ring** of a boundary bond - the size of the face on the other
  side of that bond.
* **reconstructed run** - a maximal stretch of consecutive boundary bonds whose
  material rings are not normal rings.  Each run is one motif occurrence.
* **Base / Recon** - the token strings of a run before (parent rim) and after
  (reconstructed rim) the reconstruction.  A motif *is* a Base -> Recon rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from .graph import Face, Graph, Sheet, bond_graph, canonical_cycle, make_faces, ordered_neighbours, planar_faces, select_pore_face
from .profile import MaterialProfile


class TopologyError(ValueError):
    """The structure does not have a pore boundary readable under the profile."""


@dataclass(frozen=True)
class PoreTopology:
    graph: Graph
    symbols: tuple[str, ...]
    pore: Face
    ring_sizes: tuple[int, ...]
    broken_bonds: tuple[tuple[int, int], ...]


def framework_graph(sheet: Sheet, profile: MaterialProfile) -> Graph:
    return bond_graph(sheet, profile.is_bonded, elements=profile.elements)


def _trace(sheet: Sheet, graph: Graph, profile: MaterialProfile) -> tuple[Face, tuple[int, ...]]:
    raw = planar_faces(graph, ordered_neighbours(graph, sheet))
    pore = select_pore_face(make_faces(raw, sheet), sheet, min_edges=profile.min_pore_edges)
    if pore is None:
        raise TopologyError("no pore face found")
    half_edges: dict[tuple[int, int], tuple[int, ...]] = {}
    for face in raw:
        if len(face) < 3 or len(set(face)) != len(face):
            continue
        for a, b in zip(face, face[1:] + face[:1]):
            half_edges[(a, b)] = face
    rings = []
    for a, b in zip(pore.atoms, pore.atoms[1:] + pore.atoms[:1]):
        material = half_edges.get((b, a))
        if material is None:
            raise TopologyError(f"no material-side face for pore edge {a}->{b}")
        rings.append(len(material))
    return pore, tuple(rings)


def isolated_break_indices(rings: Sequence[int], profile: MaterialProfile) -> tuple[int, ...]:
    """Boundary bonds that the isolated-ring rule reads as broken."""
    target = profile.isolated_break_ring_size
    normal = profile.normal_ring_size
    if target is None or len(rings) < 3:
        return ()
    return tuple(
        i for i, r in enumerate(rings)
        if r == target and rings[i - 1] == normal and rings[(i + 1) % len(rings)] == normal
    )


def pore_topology(sheet: Sheet, graph: Graph, profile: MaterialProfile) -> PoreTopology:
    """Trace the pore, repeatedly breaking isolated-ring bonds and retracing."""
    working = {a: list(n) for a, n in graph.items()}
    broken: list[tuple[int, int]] = []
    for _ in range(max(1, sum(len(n) for n in working.values()) // 2)):
        pore, rings = _trace(sheet, working, profile)
        indices = isolated_break_indices(rings, profile)
        if not indices:
            return PoreTopology(working, sheet.symbols, pore, rings, tuple(broken))
        edges = {tuple(sorted((pore.atoms[i], pore.atoms[(i + 1) % len(pore.atoms)]))) for i in indices}
        for a, b in sorted(edges):
            working[a].remove(b)
            working[b].remove(a)
            broken.append((a, b))
    raise TopologyError("isolated-ring rule did not converge")


def reconstructed_runs(rings: Sequence[int], profile: MaterialProfile) -> tuple[tuple[int, ...], ...]:
    """Maximal cyclic runs of boundary bonds with non-normal material rings."""
    rings = tuple(int(r) for r in rings)
    skip = frozenset(isolated_break_indices(rings, profile))

    def recon(i: int) -> bool:
        return rings[i] != profile.normal_ring_size and i not in skip

    if not rings or not any(recon(i) for i in range(len(rings))):
        return ()
    if all(recon(i) for i in range(len(rings))):
        return (tuple(range(len(rings))),)
    seam = next(i for i in range(len(rings)) if not recon(i))
    runs: list[tuple[int, ...]] = []
    current: list[int] = []
    for i in ((seam + k) % len(rings) for k in range(1, len(rings) + 1)):
        if recon(i):
            current.append(i)
        elif current:
            runs.append(tuple(current))
            current = []
    if current:
        runs.append(tuple(current))
    return tuple(runs)


def _path_rings(boundary: Sequence[int], rings: Sequence[int], path: Sequence[int]) -> tuple[int, ...]:
    pos = {a: i for i, a in enumerate(boundary)}
    idx = tuple(pos[a] for a in path)
    if len(idx) < 2:
        return ()
    n = len(boundary)
    step = (idx[1] - idx[0]) % n
    if step == 1:
        return tuple(int(rings[i]) for i in idx[:-1])
    if step == n - 1:
        return tuple(int(rings[(i - 1) % n]) for i in idx[:-1])
    raise TopologyError("path is not contiguous on the boundary")


def path_tokens(graph: Graph, boundary: Sequence[int], rings: Sequence[int], path: Sequence[int], profile: MaterialProfile, symbols: Sequence[str] | None = None) -> tuple[int, ...]:
    """Mixed tokens along a rim path: atom letters on normal stretches, ring
    sizes on reconstructed stretches.  An atom between two consecutive
    reconstructed bonds is not emitted, so 5-7-7 stays one run; it is emitted
    when letters name elements (see ``letters_name_elements``)."""
    path = tuple(path)
    if not path:
        return ()
    prings = _path_rings(boundary, rings, path)
    normal = profile.normal_ring_size
    sym = (lambda a: None) if symbols is None else (lambda a: symbols[a])
    tokens = [profile.letter(len(graph[path[0]]), sym(path[0]))]
    for i, ring in enumerate(prings):
        nxt = path[i + 1]
        if ring == normal:
            tokens.append(profile.letter(len(graph[nxt]), sym(nxt)))
        else:
            tokens.append(int(ring))
            if i + 1 == len(prings) or prings[i + 1] == normal or profile.letters_name_elements:
                tokens.append(profile.letter(len(graph[nxt]), sym(nxt)))
    return tuple(tokens)


def boundary_tokens(topology: PoreTopology, profile: MaterialProfile) -> tuple[int, ...]:
    """The whole rim as one mixed token cycle (not yet canonicalised)."""
    rings = topology.ring_sizes
    atoms = tuple(topology.pore.atoms)
    normal = profile.normal_ring_size
    if normal not in rings:
        return tuple(rings)
    s = rings.index(normal)
    atoms = atoms[s:] + atoms[:s]
    rings = rings[s:] + rings[:s]
    return path_tokens(topology.graph, atoms, rings, atoms + (atoms[0],), profile, topology.symbols)[:-1]


def _prune_residue(graph: Graph, seeds: Iterable[int]) -> tuple[Graph, tuple[int, ...]]:
    pruned = {a: list(n) for a, n in graph.items()}
    removed: list[int] = []
    queue = [a for a in seeds if a in pruned and len(pruned[a]) < 2]
    queued = set(queue)
    while queue:
        a = queue.pop()
        if pruned[a] or a not in removed:
            removed.append(a)
        for b in list(pruned[a]):
            pruned[b].remove(a)
            if len(pruned[b]) < 2 and b not in queued:
                queue.append(b)
                queued.add(b)
        pruned[a] = []
    return pruned, tuple(sorted(set(removed)))


def _cyclic_path(start: int, stop: int, size: int) -> tuple[int, ...]:
    path = [start]
    while path[-1] != stop:
        path.append((path[-1] + 1) % size)
        if len(path) > size:
            raise TopologyError("cyclic path did not reach its end")
    return tuple(path)


def _newly_exposed_path(boundary: Sequence[int], ends: tuple[int, int], previous: frozenset[int]) -> tuple[int, ...]:
    p = (boundary.index(ends[0]), boundary.index(ends[1]))
    ranked = []
    for positions in (_cyclic_path(p[0], p[1], len(boundary)), tuple(reversed(_cyclic_path(p[1], p[0], len(boundary))))):
        atoms = tuple(boundary[i] for i in positions)
        inner = atoms[1:-1]
        new = sum(a not in previous for a in inner)
        ranked.append((-new / max(1, len(inner)), len(atoms), atoms))
    ranked.sort(key=lambda r: (r[0], r[1], r[2]))
    if ranked[0][:2] == ranked[1][:2]:
        raise TopologyError("parent path behind a reconstruction is ambiguous")
    return ranked[0][2]


@dataclass(frozen=True)
class RunRule:
    """One observed Base -> Recon rewrite, in canonical (reversal-minimal) form."""

    base: tuple[int, ...]
    recon: tuple[int, ...]
    orientation: int  # +1 if the physical walk already matched the canonical form, else -1
    edge_indices: tuple[int, ...]

    @property
    def key(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return (self.base, self.recon)


def recon_tokens(graph: Graph, run: Sequence[int], rings: Sequence[int], profile: MaterialProfile, symbols: Sequence[str]) -> tuple[int, ...]:
    """Recon side of a rule: end letters and ring sizes along a run, with the
    letters of the atoms in between when letters name elements."""
    letters = [profile.letter(len(graph[a]), symbols[a]) for a in (run if profile.letters_name_elements else (run[0], run[-1]))]
    if not profile.letters_name_elements:
        return (letters[0], *rings, letters[-1])
    return (letters[0], *(t for pair in zip(rings, letters[1:]) for t in pair))


def canonical_rule(base: Sequence[int], recon: Sequence[int]) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], int]:
    forward = (tuple(base), tuple(recon))
    reverse = (forward[0][::-1], forward[1][::-1])
    return (reverse, -1) if reverse < forward else (forward, 1)


def extract_run(sheet: Sheet, topology: PoreTopology, edges: tuple[int, ...], profile: MaterialProfile) -> RunRule:
    """Recover the parent rim behind one reconstructed run (its Base)."""
    graph = topology.graph
    boundary = tuple(topology.pore.atoms)
    rings = topology.ring_sizes
    if len(edges) == len(boundary):
        raise TopologyError("entire pore boundary is reconstructed")
    run_rings = tuple(rings[i] for i in edges)
    bad = sorted({r for r in run_rings if r not in profile.reconstructed_ring_sizes})
    if bad:
        raise TopologyError(f"ring sizes outside profile: {bad}")
    run_atoms = [boundary[edges[0]]]
    for i in edges:
        if boundary[i] != run_atoms[-1]:
            raise TopologyError("reconstructed run is discontinuous")
        run_atoms.append(boundary[(i + 1) % len(boundary)])
    ends = (run_atoms[0], run_atoms[-1])
    parent = {a: list(n) for a, n in graph.items()}
    for a, b in zip(run_atoms, run_atoms[1:]):
        parent[a].remove(b)
        parent[b].remove(a)
    parent, _ = _prune_residue(parent, run_atoms)
    parent_topology = pore_topology(sheet, parent, profile)
    parent_boundary = tuple(parent_topology.pore.atoms)
    if not set(ends) <= set(parent_boundary):
        raise TopologyError("run end points vanished from the parent rim")
    path = _newly_exposed_path(parent_boundary, ends, frozenset(boundary))
    if not _path_rings(parent_boundary, parent_topology.ring_sizes, path):
        raise TopologyError("parent path has no bonds")
    base = path_tokens(parent_topology.graph, parent_boundary, parent_topology.ring_sizes, path, profile, sheet.symbols)
    recon = recon_tokens(graph, run_atoms, run_rings, profile, sheet.symbols)
    (cbase, crecon), orientation = canonical_rule(base, recon)
    return RunRule(cbase, crecon, orientation, tuple(edges))
