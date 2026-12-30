"""Compiled word enumeration for large pores.

:class:`FastEnumerator` gives the same words as
:func:`basingrammar.enumerate.closure`, as integer arrays, several hundred
times faster.  The C source is compiled on first use with the system compiler
(``cc``, or ``$CC``) into ``$BASINGRAMMAR_CACHE`` or ``~/.cache/basingrammar``.
"""

from __future__ import annotations

import ctypes as C
import hashlib
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from . import word as W
from .motif import MotifLibrary
from .profile import MaterialProfile


class _Result(C.Structure):
    _fields_ = [("n", C.c_int64), ("ntok", C.c_int64), ("t", C.POINTER(C.c_int16)), ("len", C.POINTER(C.c_int32)),
                ("added", C.POINTER(C.c_int32)), ("rim_len", C.POINTER(C.c_int32)), ("area2", C.POINTER(C.c_int64))]


@lru_cache(maxsize=1)
def _library():
    source = Path(__file__).with_name("_enum.c")
    cache = Path(os.environ.get("BASINGRAMMAR_CACHE") or Path.home() / ".cache" / "basingrammar")
    machine = os.uname() if hasattr(os, "uname") else ("", "", "", "", "")
    tag = hashlib.sha256(source.read_bytes() + f"{machine[0]}-{machine[4]}".encode()).hexdigest()[:16]
    target = cache / f"enum_{tag}.so"
    if not target.exists():
        compiler = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")
        if not compiler:
            raise RuntimeError("fast enumeration needs a C compiler (cc)")
        cache.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(suffix=".so", dir=cache)
        os.close(fd)
        done = subprocess.run([*compiler.split(), "-O3", "-shared", "-fPIC", "-o", tmp, str(source)], capture_output=True, text=True)
        if done.returncode:
            os.unlink(tmp)
            raise RuntimeError(f"could not compile the enumerator: {done.stderr[-500:]}")
        os.replace(tmp, target)
    lib = C.CDLL(str(target))
    lib.ctx_new.restype = C.c_void_p
    lib.ctx_free.argtypes = [C.c_void_p]
    lib.closure.restype = C.POINTER(_Result)
    lib.closure.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.POINTER(C.c_int)]
    lib.result_free.argtypes = [C.POINTER(_Result)]
    return lib


def available() -> bool:
    """True if the C enumerator can be compiled and loaded here."""
    try:
        _library()
        return True
    except (RuntimeError, OSError):
        return False


@dataclass
class TokenInfo:
    """What a token stands for on the parent rim."""

    letters: tuple[int, ...]   # the stretch of parent letters it replaces
    added: int                 # atoms its rewrite rules put back


def token_info(library: MotifLibrary, letters: Sequence[int]) -> dict[W.Token, TokenInfo]:
    """Parent stretch and added atoms of every token of a library."""
    table = {(W.PARENT, int(x), 0): TokenInfo((int(x),), 0) for x in letters}
    rules = {output[0]: (m.added_atoms, base) for m in library for _, base, output in m.variants() if len(output) == 1}

    def info(t: W.Token) -> TokenInfo:
        if t not in table:
            added, base = rules[t]
            parts = [info(x) for x in base]
            table[t] = TokenInfo(tuple(x for p in parts for x in p.letters), added + sum(p.added for p in parts))
        return table[t]

    for t in rules:
        info(t)
    return table


def turns(profile: MaterialProfile) -> dict[int, int]:
    """Turn of the rim walk at each parent letter on a honeycomb lattice (units of 60 degrees)."""
    out = {}
    for k, letter in profile.letter_by_opening.items():
        opening = k[1] if isinstance(k, tuple) else k
        if opening in (120, 240, 360):
            out[int(letter)] = (180 - opening) // 60
    return out


@dataclass
class WordBlock:
    """Words of one parent.  ``tokens`` holds token ids, word after word."""

    tokens: np.ndarray
    length: np.ndarray
    added: np.ndarray
    rim_length: np.ndarray     # length of the parent rim
    area2: np.ndarray          # twice the area inside the parent rim walk (lattice units)

    def __len__(self) -> int:
        return len(self.length)

    def split(self) -> list[np.ndarray]:
        return np.split(self.tokens, np.cumsum(self.length)[:-1]) if len(self) else []


class FastEnumerator:
    """Compiled closure for one motif library.  ``tokens[i]`` is the token with id ``i``."""

    def __init__(self, library: MotifLibrary, letters: Sequence[int], *, max_motifs: int = 3, turn: Mapping[int, int] | None = None):
        self._lib = _library()
        info = token_info(library, letters)
        rules = [(m.added_atoms, base, output) for m in library.motifs for _, base, output in m.variants()]
        toks = {(W.PARENT, int(x), 0) for x in letters} | {t for _, b, o in rules for t in (*b, *o)}
        self.tokens = sorted(toks | {W.mirror_token(t) for t in toks})
        self.id = {t: i for i, t in enumerate(self.tokens)}
        turn = turn or {}
        ids = lambda words: np.array([self.id[t] for w in words for t in w] or [0], np.int16)
        starts = lambda words: (np.array([0, *np.cumsum([len(w) for w in words])][:-1] or [0], np.int32),
                                np.array([len(w) for w in words] or [0], np.int32))
        rims = [[turn.get(x, 0) for x in info[t].letters] if t in info else [0] for t in self.tokens]
        bases, outs = [b for _, b, _ in rules], [o for _, _, o in rules]
        self._keep = [np.array([self.id[W.mirror_token(t)] for t in self.tokens], np.int16),
                      np.array([t[0] != W.PARENT for t in self.tokens], np.uint8),
                      np.array([t[0] == W.PRIVATE for t in self.tokens], np.uint8),
                      *starts(rims), np.array([x for r in rims for x in r] or [0], np.int8),
                      *starts(bases), ids(bases), *starts(outs), ids(outs), np.array([a for a, _, _ in rules] or [0], np.int32)]
        self._ctx = self._lib.ctx_new(C.c_int(len(self.tokens)), C.c_int(len(rules)), C.c_int(max_motifs),
                                      *[a.ctypes.data_as(C.c_void_p) for a in self._keep])

    def __del__(self):
        if getattr(self, "_ctx", None):
            self._lib.ctx_free(self._ctx)
            self._ctx = None

    def __call__(self, parent: Sequence[W.Token], max_added: int) -> WordBlock:
        """Every word of ``parent`` that puts back at most ``max_added`` atoms."""
        ids = np.array([self.id[tuple(t)] for t in parent], np.int16)
        err = C.c_int(0)
        ptr = self._lib.closure(self._ctx, ids.ctypes.data_as(C.c_void_p), len(ids), int(max_added), C.byref(err))
        if err.value:
            raise RuntimeError({1: "word longer than 512 tokens", 2: "one word reached with two different atom counts"}[err.value])
        r = ptr.contents
        take = lambda p, n, dt: np.ctypeslib.as_array(p, (n,)).astype(dt) if n else np.empty(0, dt)
        out = WordBlock(take(r.t, r.ntok, np.int16), take(r.len, r.n, np.int32), take(r.added, r.n, np.int32),
                        take(r.rim_len, r.n, np.int32), take(r.area2, r.n, np.int64))
        self._lib.result_free(ptr)
        return out

    def words(self, block: WordBlock) -> list[W.Word]:
        return [tuple(self.tokens[i] for i in w) for w in block.split()]
