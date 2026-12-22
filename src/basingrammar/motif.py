"""Motifs: local rewrites of the pore rim, and libraries of them.

A motif is defined by two token strings read along the rim:

* ``base``  - the rim before reconstruction (the parent stretch), and
* ``recon`` - the rim after reconstruction (end letters plus ring sizes).

The pair is stored in reversal-canonical form, so a motif is identified by
``(base, recon)`` alone.  For the grammar, each motif also records the same
rewrite at word level: the stretch of an existing *word* it replaces
(``base_word``, which may itself contain earlier motifs) and the token it
becomes (``output``).  Applying motifs to a parent word therefore generates
reconstructed words; expanding motifs back gives the parent ("root") word.

A motif may also carry an atomic *template* (local coordinates of its Base
path and of the atoms it adds), which :mod:`basingrammar.build` pastes onto a
rim to turn words into structures.

Libraries are plain JSON (see :meth:`MotifLibrary.to_json`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

from . import word as W
from .word import Token, Word


@dataclass(frozen=True)
class Motif:
    id: str                          # e.g. "S04", "D28", "N01", "P01"
    kind: int                        # word.SYMMETRIC / DIRECTED / NEW / PRIVATE
    index: int
    base: tuple[int, ...]            # canonical rim tokens before
    recon: tuple[int, ...]           # canonical rim tokens after
    base_word_forward: Word          # word-level stretch replaced (forward)
    base_word_reverse: Word          # same, walking the other way
    output_forward: Word             # token(s) written in its place
    output_reverse: Word
    added_atoms: int = 0
    depth: int = 0                   # 0: rewrites parent letters only
    public: bool = True              # False: internal precursor, never reported
    template: dict[str, Any] | None = field(default=None, compare=False, hash=False)  # atomic geometry, see build.py
    metadata: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)

    @property
    def rule_key(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return (self.base, self.recon)

    @property
    def palindromic(self) -> bool:
        """The rewrite reads the same in both walking directions."""
        return self.base == self.base[::-1] and self.recon == self.recon[::-1]

    def token(self, orientation: int) -> Token:
        if self.kind == W.SYMMETRIC or (self.kind == W.NEW and self.palindromic):
            return (self.kind, self.index, 0)
        return (self.kind, self.index, 1 if orientation > 0 else -1)

    def variants(self) -> tuple[tuple[int, Word, Word], ...]:
        """(orientation, base_word, output) for each distinct walking direction."""
        out = [(1, self.base_word_forward, self.output_forward)]
        if (self.base_word_reverse, self.output_reverse) != (self.base_word_forward, self.output_forward):
            out.append((-1, self.base_word_reverse, self.output_reverse))
        return tuple(out)


class UnknownMotifError(ValueError):
    def __init__(self, base: Sequence[int], recon: Sequence[int]):
        self.base, self.recon = tuple(base), tuple(recon)
        super().__init__("motif not in library: " + "-".join(map(str, base)) + " -> " + "-".join(map(str, recon)))


class MotifLibrary:
    """A set of motifs for one material profile."""

    def __init__(self, profile_name: str, motifs: Iterable[Motif], *, signed_symmetric: Iterable[int] = (), metadata: dict | None = None):
        self.profile_name = profile_name
        self.motifs: tuple[Motif, ...] = tuple(motifs)
        self.signed_symmetric = frozenset(int(i) for i in signed_symmetric)
        self.metadata = dict(metadata or {})
        self.by_id = {m.id: m for m in self.motifs}
        if len(self.by_id) != len(self.motifs):
            raise ValueError("duplicate motif id")
        self.by_rule: dict[tuple, Motif] = {}
        for m in self.motifs:
            if m.public:
                if m.rule_key in self.by_rule:
                    raise ValueError(f"duplicate motif rule {m.rule_key}")
                self.by_rule[m.rule_key] = m

    def __len__(self) -> int:
        return sum(m.public for m in self.motifs)

    def __iter__(self):
        return iter(self.motifs)

    def lookup(self, base: Sequence[int], recon: Sequence[int]) -> Motif:
        m = self.by_rule.get((tuple(base), tuple(recon)))
        if m is None:
            raise UnknownMotifError(base, recon)
        return m

    def motif_of(self, token: Token) -> Motif:
        kind, index, _ = token
        prefix = W._PREFIX[kind]
        return self.by_id[f"{prefix}{index:02d}"]

    # ---- word-level grammar -------------------------------------------------
    def token_base(self, token: Token) -> Word:
        m = self.motif_of(token)
        base = m.base_word_reverse if token[2] < 0 else m.base_word_forward
        if not base:
            raise W.WordError(f"{m.id} has no word-level base")
        return base

    def expand_to_root(self, word: Sequence[Token], *, max_passes: int = 64) -> Word:
        """Undo every motif, recursively, giving the parent word."""
        current = tuple(tuple(t) for t in word)
        seen: set[Word] = set()
        for _ in range(max_passes):
            if W.is_parent_word(current):
                return W.canonical(current)
            if current in seen:
                raise W.WordError("cycle in root expansion")
            seen.add(current)
            current = tuple(x for t in current for x in ((t,) if t[0] == W.PARENT else self.token_base(t)))
        raise W.WordError("root expansion exceeded pass limit")

    def apply(self, word: Sequence[Token], motif: Motif, *, start: int, orientation: int) -> Word:
        """Apply one motif at cyclic position ``start``; returns the canonical result."""
        w = tuple(word)
        matches = [(b, o) for s, b, o in motif.variants() if s == orientation]
        if len(matches) != 1 or not 0 <= start < len(w):
            raise W.WordError("invalid rewrite orientation or start")
        base, output = matches[0]
        rotated = w[start:] + w[:start]
        if rotated[: len(base)] != base:
            raise W.WordError("motif base does not match the word here")
        return W.canonical(output + rotated[len(base):])

    def children(self, word: Sequence[Token], *, public_only: bool = True) -> set[Word]:
        """All words reachable from ``word`` by one motif application."""
        w = tuple(word)
        out: set[Word] = set()
        for m in self.motifs:
            if public_only and not m.public and m.kind != W.PRIVATE:
                continue
            for orientation, base, output in m.variants():
                if len(base) > len(w):
                    continue
                for start in range(len(w)):
                    rotated = w[start:] + w[:start]
                    if rotated[: len(base)] == base:
                        out.add(W.canonical(output + rotated[len(base):]))
        return out

    # ---- JSON ---------------------------------------------------------------
    def to_json(self) -> dict:
        return {
            "format": "basingrammar-motif-library",
            "format_version": 1,
            "profile": self.profile_name,
            "signed_symmetric": sorted(self.signed_symmetric),
            "metadata": self.metadata,
            "motifs": [
                {
                    "id": m.id, "kind": m.kind, "index": m.index,
                    "base": list(m.base), "recon": list(m.recon),
                    "base_word_forward": [list(t) for t in m.base_word_forward],
                    "base_word_reverse": [list(t) for t in m.base_word_reverse],
                    "output_forward": [list(t) for t in m.output_forward],
                    "output_reverse": [list(t) for t in m.output_reverse],
                    "added_atoms": m.added_atoms, "depth": m.depth, "public": m.public,
                    **({"template": m.template} if m.template else {}),
                    **({"metadata": m.metadata} if m.metadata else {}),
                }
                for m in self.motifs
            ],
        }

    @classmethod
    def from_json(cls, data: dict) -> "MotifLibrary":
        if data.get("format") != "basingrammar-motif-library":
            raise ValueError("not a basingrammar motif library")
        tw = lambda xs: tuple(tuple(int(v) for v in t) for t in xs)  # noqa: E731
        motifs = [
            Motif(
                id=d["id"], kind=int(d["kind"]), index=int(d["index"]),
                base=tuple(d["base"]), recon=tuple(d["recon"]),
                base_word_forward=tw(d["base_word_forward"]), base_word_reverse=tw(d["base_word_reverse"]),
                output_forward=tw(d["output_forward"]), output_reverse=tw(d["output_reverse"]),
                added_atoms=int(d.get("added_atoms", 0)), depth=int(d.get("depth", 0)),
                public=bool(d.get("public", True)), template=d.get("template"),
                metadata=dict(d.get("metadata", {})),
            )
            for d in data["motifs"]
        ]
        return cls(data["profile"], motifs, signed_symmetric=data.get("signed_symmetric", ()), metadata=data.get("metadata"))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_json(), indent=1) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "MotifLibrary":
        return cls.from_json(json.loads(Path(path).read_text(encoding="utf-8")))


class OpenLibrary(MotifLibrary):
    """A library that registers unknown motifs instead of rejecting them.

    Every Base -> Recon rewrite met while reading that is not in ``base`` gets
    the next new-motif id (``N01``, ``N02`` ... in order of first appearance).
    Use it to read materials, or decorated sheets, whose alphabet is still
    being learned; :attr:`new` lists what was added.  Root expansion of a new
    motif is defined only when its Base is made of parent letters (pass the
    profile's ``parent_letters`` to enable it).
    """

    def __init__(self, base: MotifLibrary | None = None, *, profile_name: str | None = None, parent_letters: Iterable[int] | None = None):
        if base is None and profile_name is None:
            raise ValueError("give a base library or a profile name")
        motifs = () if base is None else base.motifs
        super().__init__(
            profile_name or base.profile_name, motifs,
            signed_symmetric=() if base is None else base.signed_symmetric,
            metadata=None if base is None else base.metadata,
        )
        self.new: list[Motif] = []
        self._letters = None if parent_letters is None else tuple(int(x) for x in parent_letters)

    def lookup(self, base: Sequence[int], recon: Sequence[int]) -> Motif:
        key = (tuple(int(x) for x in base), tuple(int(x) for x in recon))
        m = self.by_rule.get(key)
        if m is not None:
            return m
        index = len(self.new) + 1
        letters = set(self._letters) if self._letters is not None else None
        flat = letters is not None and all(x in letters for x in key[0])
        forward = tuple((W.PARENT, int(x), 0) for x in key[0]) if flat else ()
        m = Motif(
            id=f"N{index:02d}", kind=W.NEW, index=index, base=key[0], recon=key[1],
            base_word_forward=forward, base_word_reverse=W.mirror(forward),
            output_forward=(), output_reverse=(), depth=0 if flat else 1, public=True,
            metadata={"registered": True},
        )
        m = Motif(**{**m.__dict__, "output_forward": (m.token(1),), "output_reverse": (m.token(-1),)})
        self.motifs = self.motifs + (m,)
        self.by_id[m.id] = m
        self.by_rule[key] = m
        self.new.append(m)
        return m

    def rule_display(self, motif: Motif) -> str:
        return "-".join(map(str, motif.base)) + " > " + "-".join(map(str, motif.recon))
