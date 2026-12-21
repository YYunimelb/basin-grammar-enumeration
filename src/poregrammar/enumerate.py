"""Enumerate every reconstructed word reachable from parent words.

Starting from each parent word (a carved, unreconstructed pore), motifs are
applied wherever their ``base_word`` matches, repeatedly, until no new word
appears (a closure, not a fixed depth).  Two limits keep the language finite
and physical:

* **effective size**: a motif may add atoms back into the pore
  (``Motif.added_atoms``); the pore must keep at least ``min_effective_v``
  missing atoms, i.e. ``parent_v - added >= min_effective_v``;
* **visible motifs**: at most ``max_motifs`` motif tokens in one word.

Private precursor tokens are followed during the closure but never reported.
For very large runs use :func:`closure` per parent and stream the results.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator, Sequence

from . import word as W
from .motif import MotifLibrary


@dataclass(frozen=True)
class Enumerated:
    word: W.Word
    parent: W.Word
    parent_v: int
    added_atoms: int
    depth: int

    @property
    def effective_v(self) -> int:
        return self.parent_v - self.added_atoms

    @property
    def n_motifs(self) -> int:
        return sum(t[0] != W.PARENT for t in self.word)


def _rules(library: MotifLibrary):
    out = []
    for m in library.motifs:
        for orientation, base, output in m.variants():
            out.append((m.added_atoms, base, output))
    return out


def children(word: W.Word, added: int, parent_v: int, rules, *, max_motifs: int, min_effective_v: int) -> set[tuple[W.Word, int]]:
    out: set[tuple[W.Word, int]] = set()
    n = len(word)
    for inc, base, output in rules:
        if parent_v - (added + inc) < min_effective_v or len(base) > n:
            continue
        for start in range(n):
            rotated = word[start:] + word[:start]
            if rotated[: len(base)] != base:
                continue
            child = W.canonical(output + rotated[len(base):])
            if sum(t[0] != W.PARENT for t in child) <= max_motifs:
                out.add((child, added + inc))
    return out


def closure(parent: Sequence[W.Token], parent_v: int, library: MotifLibrary, *, max_motifs: int = 3, min_effective_v: int = 1) -> Iterator[Enumerated]:
    """Every public word derived from one parent word (the parent included)."""
    root = W.canonical(parent)
    rules = _rules(library)
    seen: dict[W.Word, int] = {root: 0}
    frontier = [(root, 0, 0)]
    while frontier:
        nxt = []
        for word, added, depth in frontier:
            if not any(t[0] == W.PRIVATE for t in word):
                yield Enumerated(word, root, parent_v, added, depth)
            for child, child_added in children(word, added, parent_v, rules, max_motifs=max_motifs, min_effective_v=min_effective_v):
                prior = seen.get(child)
                if prior is None:
                    seen[child] = child_added
                    nxt.append((child, child_added, depth + 1))
                elif prior != child_added:
                    raise RuntimeError("one word reached with two different atom counts")
        frontier = nxt


def enumerate_words(parents: dict[int, Iterable[Sequence[int]]], library: MotifLibrary, *, max_motifs: int = 3, min_effective_v: int = 1, effective_v: Iterable[int] | None = None) -> Iterator[Enumerated]:
    """Enumerate the language from parent words given as ``{V: [letter cycles]}``.

    ``effective_v`` optionally keeps only words whose effective size is listed.
    A reconstructed word can be reached from only one parent (motif expansion
    is unique), so results from different parents never overlap.
    """
    keep = None if effective_v is None else set(effective_v)
    for v in sorted(parents):
        for letters in parents[v]:
            parent = tuple((W.PARENT, int(x), 0) for x in letters)
            for item in closure(parent, v, library, max_motifs=max_motifs, min_effective_v=min_effective_v):
                if keep is None or item.effective_v in keep:
                    yield item
