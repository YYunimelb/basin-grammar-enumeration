"""Atomic structure -> canonical pore word.

The encoder reads only the atoms.  It never takes an intended word, so the
result describes the topology actually present (for example after
relaxation).  Structures it cannot read under the profile and motif library
come back with ``status="abstained"`` and a reason code rather than a guess.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import itertools
from typing import Any

from . import word as W
from .boundary import PoreTopology, TopologyError, boundary_tokens, extract_run, framework_graph, pore_topology, reconstructed_runs
from .graph import Sheet
from .motif import MotifLibrary, UnknownMotifError
from .profile import MaterialProfile

ACCEPTED, ABSTAINED, AMBIGUOUS = "accepted", "abstained", "ambiguous"


@dataclass
class Encoding:
    status: str
    word: W.Word | None = None
    root: W.Word | None = None
    reason: str | None = None
    candidates: tuple[W.Word, ...] = ()
    motifs: list[dict[str, Any]] = field(default_factory=list)
    detail: str | None = None

    @property
    def key(self) -> str | None:
        return None if self.word is None else W.key(self.word)

    def display(self, profile: MaterialProfile | None = None) -> str | None:
        if self.word is None:
            return None
        return W.display(self.word, None if profile is None else dict(profile.letter_display))


def _as_sheet(structure: Any) -> Sheet:
    return structure if isinstance(structure, Sheet) else Sheet.from_ase(structure)


def raw_tape(sheet: Sheet, topology: PoreTopology, profile: MaterialProfile, library: MotifLibrary) -> tuple[list[tuple[W.Token, tuple[int, ...]]], list[dict[str, Any]]]:
    """The rim in walking order as ``(token, rim atoms)`` pairs, plus motif
    records.  A letter owns its one atom; a motif owns the rim atoms of its
    run, end points included, in walking order."""
    boundary = tuple(topology.pore.atoms)
    n = len(boundary)
    covered: set[int] = set()
    at_start: dict[int, tuple[W.Token, tuple[int, ...]]] = {}
    records: list[dict[str, Any]] = []
    for edges in reconstructed_runs(topology.ring_sizes, profile):
        rule = extract_run(sheet, topology, tuple(edges), profile)
        motif = library.lookup(rule.base, rule.recon)
        token = motif.token(rule.orientation)
        start = int(edges[0])
        positions = [start] + [(int(i) + 1) % n for i in edges]
        if covered & set(positions):
            raise TopologyError("reconstructed runs overlap")
        covered |= set(positions)
        at_start[start] = (token, tuple(boundary[p] for p in positions))
        records.append({"id": motif.id, "token": token, "base": rule.base, "recon": rule.recon, "edge_indices": rule.edge_indices})
    tape: list[tuple[W.Token, tuple[int, ...]]] = []
    for pos, atom in enumerate(boundary):
        if pos in at_start:
            tape.append(at_start[pos])
        elif pos not in covered:
            letter = profile.letter(len(topology.graph[atom]), sheet.symbols[atom])
            if letter in profile.forbidden_parent_letters:
                raise _ForbiddenLetter(letter)
            tape.append(((W.PARENT, letter, 0), (atom,)))
    if not tape:
        raise TopologyError("word collapsed to nothing")
    return tape, records


def raw_word(sheet: Sheet, topology: PoreTopology, profile: MaterialProfile, library: MotifLibrary) -> tuple[W.Word, list[dict[str, Any]]]:
    """The rim word in walking order (not canonicalised), plus motif records."""
    tape, records = raw_tape(sheet, topology, profile, library)
    return tuple(t for t, _ in tape), records


class _ForbiddenLetter(ValueError):
    pass


def _resolve_signed_symmetric(word: W.Word, library: MotifLibrary) -> tuple[W.Word, ...]:
    """Motifs whose sign is a matter of history (e.g. graphene S14) cannot be
    read from final atoms.  Return every distinct canonical signed word."""
    idx = [i for i, t in enumerate(word) if t[0] == W.SYMMETRIC and t[1] in library.signed_symmetric]
    if not idx:
        return (W.canonical(word),)
    words = set()
    for signs in itertools.product((-1, 1), repeat=len(idx)):
        w = list(word)
        for i, s in zip(idx, signs):
            w[i] = (w[i][0], w[i][1], s)
        words.add(W.canonical(w))
    return tuple(sorted(words))


def read_tape(sheet: Sheet, profile: MaterialProfile, library: MotifLibrary, graph=None):
    """Trace the pore of ``sheet`` and return ``(topology, tape, records)``.

    ``graph`` (atom -> neighbours) replaces the distance graph of the profile;
    projections and decorated sheets pass their own.  Raises on failure."""
    graph = framework_graph(sheet, profile) if graph is None else {int(a): sorted(int(b) for b in n) for a, n in graph.items()}
    topology = pore_topology(sheet, graph, profile)
    bad = sorted(set(topology.ring_sizes) - profile.allowed_ring_sizes)
    if bad:
        raise TopologyError(f"ring sizes outside profile: {bad}")
    boundary_tokens(topology, profile)  # gate: every rim atom must have a mapped coordination
    tape, records = raw_tape(sheet, topology, profile, library)
    return topology, tape, records


def _root(word: W.Word, library: MotifLibrary) -> W.Word | None:
    try:
        return library.expand_to_root(word)
    except (W.WordError, KeyError):
        return None


def encode(structure: Any, profile: MaterialProfile, library: MotifLibrary, *, graph=None) -> Encoding:
    """Read one pore structure (ASE Atoms or :class:`Sheet`) as a canonical word.

    Pass an :class:`~basingrammar.motif.OpenLibrary` to register motifs that
    are not in the library (``N01`` ...) instead of abstaining."""
    try:
        sheet = _as_sheet(structure)
        if not any(s in profile.elements for s in sheet.symbols):
            return Encoding(ABSTAINED, reason="no_framework_atoms")
    except Exception as exc:  # malformed input
        return Encoding(ABSTAINED, reason="invalid_input", detail=str(exc))
    try:
        _, tape, records = read_tape(sheet, profile, library, graph)
        raw = tuple(t for t, _ in tape)
    except UnknownMotifError as exc:
        return Encoding(ABSTAINED, reason="motif_not_in_library", detail=str(exc))
    except _ForbiddenLetter as exc:
        return Encoding(ABSTAINED, reason="forbidden_parent_letter", detail=str(exc))
    except (TopologyError, ValueError, KeyError) as exc:
        return Encoding(ABSTAINED, reason="topology_outside_profile", detail=str(exc))
    words = _resolve_signed_symmetric(raw, library)
    if len(words) > 1:
        return Encoding(AMBIGUOUS, reason="motif_sign_not_observable", candidates=words, motifs=records)
    word = words[0]
    return Encoding(ACCEPTED, word=word, root=_root(word, library), motifs=records)


def letter_counts(word: W.Word) -> Counter:
    return Counter(W.display((t,)) for t in word)
