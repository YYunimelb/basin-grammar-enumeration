"""Cyclic pore words.

A pore is written as a cyclic word of tokens.  Each token is an integer
triple ``(kind, index, sign)``:

=====  ==================  ============================================
kind   meaning             example (graphene display)
=====  ==================  ============================================
0      parent letter       ``(0, 2, 0)`` -> ``2`` (rim visit with a 240 degree opening)
1      symmetric motif     ``(1, 4, 0)`` -> ``S04``
2      directed motif      ``(2, 28, 1)`` -> ``+D28``
3      new motif           ``(3, 1, 0)`` -> ``N01``, ``(3, 2, 1)`` -> ``+N02``
4      private precursor   ``(4, 1, 1)`` -> ``+P01`` (internal only)
=====  ==================  ============================================

A directed motif reads differently in the two walking directions, so it carries
a sign that flips when the word is mirrored.  A symmetric motif may also carry
a sign if its *history* is directional (graphene ``S14``); such ids are listed
in ``signed_symmetric``.  A *new* motif is one met while reading structures
that is not in the library (see :class:`basingrammar.motif.OpenLibrary`); it is
unsigned if its rewrite reads the same both ways, otherwise signed.

Two words describe the same pore if they are related by rotation or by
reversal (with sign flip).  The canonical form is the lexicographic minimum
over all of these images, so canonical forms can be compared and hashed.
"""

from __future__ import annotations

import json
import re
from typing import Iterable, Mapping, Sequence

Token = tuple[int, int, int]
Word = tuple[Token, ...]

PARENT, SYMMETRIC, DIRECTED, NEW, PRIVATE = 0, 1, 2, 3, 4
_PREFIX = {SYMMETRIC: "S", DIRECTED: "D", NEW: "N", PRIVATE: "P"}
_KIND = {v: k for k, v in _PREFIX.items()}


class WordError(ValueError):
    pass


def check_token(token: Sequence[int], *, signed_symmetric: Iterable[int] = ()) -> Token:
    if len(token) != 3 or any(not isinstance(x, int) or isinstance(x, bool) for x in token):
        raise WordError(f"token must be three integers: {token!r}")
    kind, index, sign = token
    if kind == PARENT:
        if sign != 0:
            raise WordError("parent letters carry no sign")
    elif kind == SYMMETRIC:
        if index in set(signed_symmetric):
            if sign not in (-1, 1):
                raise WordError(f"S{index:02d} needs an explicit sign")
        elif sign != 0:
            raise WordError("symmetric motifs carry no sign")
    elif kind == NEW:
        if sign not in (-1, 0, 1):
            raise WordError("new motifs carry sign -1, 0 or +1")
    elif kind in (DIRECTED, PRIVATE):
        if sign not in (-1, 1):
            raise WordError("directed motifs need sign +1 or -1")
    else:
        raise WordError(f"unknown token kind {kind}")
    return (int(kind), int(index), int(sign))


def mirror_token(token: Token) -> Token:
    kind, index, sign = token
    return (kind, index, -sign)


def mirror(word: Sequence[Token]) -> Word:
    """Reverse the walking direction."""
    return tuple(mirror_token(t) for t in reversed(tuple(word)))


def dihedral_images(word: Sequence[Token]) -> tuple[Word, ...]:
    w = tuple(tuple(t) for t in word)
    if not w:
        raise WordError("empty word")
    r = mirror(w)
    n = len(w)
    return tuple(w[k:] + w[:k] for k in range(n)) + tuple(r[k:] + r[:k] for k in range(n))


def canonical(word: Sequence[Token]) -> Word:
    """Canonical representative under rotation and reversal."""
    return min(dihedral_images(word))


def canonical_cycle(values: Sequence[int]) -> tuple[int, ...]:
    """Canonical form of a plain integer cycle (no signs)."""
    v = tuple(int(x) for x in values)
    if not v:
        raise WordError("empty cycle")
    r = v[::-1]
    return min([v[k:] + v[:k] for k in range(len(v))] + [r[k:] + r[:k] for k in range(len(v))])


def key(word: Sequence[Token]) -> str:
    """Stable string key (compact JSON of the token triples)."""
    return json.dumps([list(t) for t in word], separators=(",", ":"))


def from_key(text: str) -> Word:
    return tuple(tuple(int(x) for x in t) for t in json.loads(text))


def display(word: Sequence[Token], letter_display: Mapping[int, str] | None = None) -> str:
    out = []
    for kind, index, sign in word:
        if kind == PARENT:
            out.append((letter_display or {}).get(index, str(index)))
        else:
            mark = "+" if sign > 0 else "-" if sign < 0 else ""
            out.append(f"{mark}{_PREFIX[kind]}{index:02d}")
    return " ".join(out)


def parse(text: str, letter_parse: Mapping[str, int] | None = None, *, canonicalise: bool = True) -> Word:
    """Parse a display string such as ``"1 1 1 2 +D28 2"``."""
    tokens: list[Token] = []
    for field in str(text).split():
        if letter_parse and field in letter_parse:
            tokens.append((PARENT, int(letter_parse[field]), 0))
            continue
        if field.isdigit():
            tokens.append((PARENT, int(field), 0))
            continue
        m = re.fullmatch(r"([+-]?)([SDNP])(\d+)", field)
        if not m:
            raise WordError(f"cannot parse token {field!r}")
        sign_text, prefix, index = m.groups()
        sign = 1 if sign_text == "+" else -1 if sign_text == "-" else 0
        tokens.append((_KIND[prefix], int(index), sign))
    return canonical(tokens) if canonicalise else tuple(tokens)


def motif_tokens(word: Sequence[Token]) -> tuple[Token, ...]:
    return tuple(t for t in word if t[0] != PARENT)


def is_parent_word(word: Sequence[Token]) -> bool:
    return all(t[0] == PARENT for t in word)
