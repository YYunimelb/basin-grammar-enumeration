"""Decorated words: rim labels on top of the core word.

The core word (:mod:`basingrammar.encode`) records the topology of the pore
rim.  Many pores carry more than that: atoms of another element in the sheet
(an ether O in graphene), atoms hanging off the rim (C=O, C-H, a terminal S),
or site types of a projected multilayer sheet (MoS2 columns).  This module
writes them as *labels* on the rim atoms of each token:

* a parent letter shows its labels after the letter (``1M``, ``2O``), or, for
  a label listed as *replacing*, the label alone (``o`` for a rim ether O);
* a motif lists its labelled rim atoms by position, counting the run's rim
  atoms in walking order (``S04[1:o]``, ``S04[0:M,1:X2,2:Xt]``).

The decorated word is canonical under rotation and reversal, like the core
word: reversal mirrors motif signs and label positions.

Hanging atoms are found by :func:`peel`: atoms of the *pendant* elements with
one neighbour are removed, repeatedly, and written as a suffix on the sheet
atom they hang from (``2O``; two separate ones ``2OO``; a chain ``2O-H``).
They do not count towards the host's coordination.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from . import word as W
from .boundary import TopologyError
from .encode import ABSTAINED, ACCEPTED, _ForbiddenLetter, read_tape
from .graph import Graph, Sheet
from .motif import MotifLibrary, UnknownMotifError
from .profile import MaterialProfile

Row = tuple[W.Token, int, dict[int, list[str]], str]  # token, rim atoms, labels by position, replacing label


@dataclass
class DecoratedEncoding:
    status: str
    word: str | None = None             # decorated canonical word, e.g. "1 1 S04[1:o] 1 2O"
    core: W.Word | None = None          # canonical core word (labels dropped)
    reason: str | None = None
    detail: str | None = None
    tape: list[tuple[str, tuple[int, ...]]] = field(default_factory=list)  # token label and rim atoms, walking order
    info: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Peeled:
    keep: tuple[int, ...]               # sheet atoms (original indices)
    graph: Graph                        # bond graph over sheet atoms (original indices)
    suffix: dict[int, list[str]]        # sheet atom -> hanging chains on it
    hanging: tuple[int, ...]


def full_graph(sheet: Sheet, profile: MaterialProfile) -> Graph:
    from .graph import bond_graph
    return bond_graph(sheet, profile.is_bonded, elements=profile.elements)


def connected(graph: Graph) -> bool:
    nodes = list(graph)
    if not nodes:
        return False
    seen = {nodes[0]}
    stack = [nodes[0]]
    while stack:
        a = stack.pop()
        for b in graph[a]:
            if b not in seen:
                seen.add(b)
                stack.append(b)
    return len(seen) == len(nodes)


def peel(graph: Graph, symbols: Sequence[str], pendant_elements: Iterable[str]) -> Peeled:
    """Remove hanging atoms of the pendant elements and record them as suffixes."""
    pendant = set(pendant_elements)
    deg = {a: set(n) for a, n in graph.items()}
    hang: dict[int, int] = {}
    changed = True
    while changed:
        changed = False
        for a in sorted(deg):
            if a in hang or symbols[a] not in pendant or len(deg[a]) != 1:
                continue
            (b,) = deg[a]
            hang[a] = b
            deg[b].discard(a)
            deg[a] = set()
            changed = True
    kids: dict[int, list[int]] = defaultdict(list)
    for a, b in hang.items():
        kids[b].append(a)

    def chain(a: int) -> str:
        sub = sorted(chain(c) for c in kids[a])
        if not sub:
            return symbols[a]
        return symbols[a] + "-" + (sub[0] if len(sub) == 1 else "(" + ",".join(sub) + ")")

    suffix: dict[int, list[str]] = {}
    for a, b in hang.items():
        if b not in hang:
            suffix.setdefault(b, []).append(chain(a))
    keep = tuple(a for a in sorted(graph) if a not in hang)
    return Peeled(keep, {a: sorted(deg[a]) for a in keep}, suffix, tuple(sorted(hang)))


def _show(token: W.Token, replacing: str) -> str:
    if token[0] == W.PARENT and replacing:
        return replacing
    return W.display((token,))


def render(row: Row) -> str:
    token, n, labels, replacing = row
    if token[0] == W.PARENT:
        return _show(token, replacing) + "".join("".join(sorted(v)) for v in labels.values())
    inner = ",".join(f"{k}:{''.join(sorted(v))}" for k, v in sorted(labels.items()))
    return _show(token, replacing) + (f"[{inner}]" if inner else "")


def mirror_rows(rows: Sequence[Row]) -> list[Row]:
    return [(W.mirror_token(t), n, {n - 1 - k: v for k, v in d.items()}, r) for t, n, d, r in reversed(rows)]


def canonical(rows: Sequence[Row]) -> str:
    """Smallest rendering over rotations and reversal (tokens compared first)."""
    best = None
    for w in (list(rows), mirror_rows(rows)):
        for s in range(len(w)):
            ww = w[s:] + w[:s]
            out = tuple(render(r) for r in ww)
            key = (tuple((t[0], t[1], t[2], bool(r)) for t, _, _, r in ww), out)
            if best is None or key < best:
                best = key
    return " ".join(best[1])


def label_rows(tape: Sequence[tuple[W.Token, tuple[int, ...]]], labels: Mapping[int, Sequence[str]], replacing: Mapping[int, str]) -> list[Row]:
    """Attach labels to a raw tape.  ``labels``: rim atom -> label strings;
    ``replacing``: rim atom -> label that replaces a parent letter."""
    rows: list[Row] = []
    for token, atoms in tape:
        d: dict[int, list[str]] = {}
        single = token[0] == W.PARENT
        for k, a in enumerate(atoms):
            items = list(labels.get(a, ()))
            if not single and a in replacing:
                items.append(replacing[a])
            if items:
                d[k] = items
        rows.append((token, len(atoms), d, replacing.get(atoms[0], "") if single else ""))
    return rows


def read_labelled(
    sheet: Sheet,
    graph: Graph,
    profile: MaterialProfile,
    library: MotifLibrary,
    labels: Mapping[int, Sequence[str]],
    replacing: Mapping[int, str] = {},
    *,
    must_be_on_rim: Iterable[int] = (),
) -> DecoratedEncoding:
    """Read a sheet with an explicit graph and per-atom labels.

    ``must_be_on_rim``: atoms that make the structure unreadable unless they
    sit on the pore rim (hosts of hanging atoms, labelled sheet atoms)."""
    try:
        _, tape, records = read_tape(sheet, profile, library, graph)
    except UnknownMotifError as exc:
        return DecoratedEncoding(ABSTAINED, reason="motif_not_in_library", detail=str(exc))
    except _ForbiddenLetter as exc:
        return DecoratedEncoding(ABSTAINED, reason="forbidden_parent_letter", detail=str(exc))
    except (TopologyError, ValueError, KeyError) as exc:
        return DecoratedEncoding(ABSTAINED, reason="topology_outside_profile", detail=str(exc)[:200])
    on_rim = {a for _, atoms in tape for a in atoms}
    off = sorted(set(must_be_on_rim) - on_rim)
    if off:
        return DecoratedEncoding(ABSTAINED, reason="decoration_off_rim", detail=f"atoms {off[:5]}")
    rows = label_rows(tape, labels, replacing)
    out = DecoratedEncoding(
        ACCEPTED,
        word=canonical(rows),
        core=W.canonical([t for t, _ in tape]),
        tape=[(render(r), atoms) for r, (_, atoms) in zip(rows, tape)],
        info={"motifs": records, "rows": rows},
    )
    return out


def rim_letters(rows_or_word: str) -> list[str]:
    """Distinct decorated tokens of a decorated word (its letters)."""
    return sorted(set(rows_or_word.split()))
