"""Screen every word of large pores: compiled enumeration plus GPU scoring.

Words are enumerated on CPU workers, scored in batches by the sequence
estimator, and only those inside the energy window are kept, so memory use
stays small however many words there are::

    result = screen(parents, library, PROFILE, estimator, window=1.0, workers=7, device="cuda")
    result.kept[15]         # Candidates of effective size 15, lowest estimate first

``parents`` maps parent size to letter cycles, as returned by
:func:`basingrammar.parents.enumerate_parents`.  To split a run over several
GPUs, give each process its own ``part=(i, n)`` and join the results with
:func:`merge`.  With ``workers > 0``, call it under ``if __name__ == "__main__":``.
"""

from __future__ import annotations

import multiprocessing as mp
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import numpy as np

from . import word as W
from .fastenum import FastEnumerator, turns
from .motif import MotifLibrary
from .profile import MaterialProfile
from .search import Candidate


@dataclass
class ScreenResult:
    window: float
    kept: dict[int, list[Candidate]] = field(default_factory=dict)   # effective size -> candidates
    lowest: dict[int, float] = field(default_factory=dict)           # effective size -> lowest estimate
    counts: dict[int, int] = field(default_factory=dict)             # effective size -> words scored
    unknown: int = 0          # words skipped: they hold a token the estimator never saw
    left_out: tuple[str, ...] = ()   # motifs the estimator never saw; their words are not enumerated

    @property
    def scored(self) -> int:
        return sum(self.counts.values())


def usable_motifs(library: MotifLibrary, tokens) -> MotifLibrary:
    """The motifs that can lead to a word made of ``tokens`` only: those whose
    token is listed, and those another usable motif is built on."""
    tokens = {tuple(t) for t in tokens}
    use = {m.id for m in library if any(tuple(t) in tokens for _, _, out in m.variants() for t in out)}
    while True:
        needed = {t[:2] for m in library if m.id in use for _, base, _ in m.variants() for t in base if t[0] != W.PARENT}
        more = {m.id for m in library if m.id not in use and any(t[:2] in needed for _, _, out in m.variants() for t in out)}
        if not more:
            return MotifLibrary(library.profile_name, [m for m in library if m.id in use],
                                signed_symmetric=library.signed_symmetric, metadata=library.metadata)
        use |= more


_worker: dict = {}


def _start(library, profile, max_motifs, vocabulary, sizes) -> None:
    turn = turns(profile)
    fast = FastEnumerator(library, sorted(turn), max_motifs=max_motifs, turn=turn)
    ids = np.array([vocabulary.get(t, 0) for t in fast.tokens], np.int16)
    _worker.update(fast=fast, ids=ids, sizes=sizes)


def _work(task):
    """Words of one parent, grouped by length: (parent number, groups, skipped)."""
    number, v, letters = task
    fast, ids, sizes = _worker["fast"], _worker["ids"], _worker["sizes"]
    low = 1 if sizes is None else max(1, min(sizes))
    block = fast(tuple((W.PARENT, int(x), 0) for x in letters), v - low)
    size = v - block.added
    known = np.minimum.reduceat(ids[block.tokens], np.cumsum(block.length) - block.length) > 0
    wanted = np.ones(len(block), bool) if sizes is None else np.isin(size, list(sizes))
    start = np.cumsum(block.length, dtype=np.int64) - block.length
    groups = {}
    for n in np.unique(block.length[known & wanted]):
        rows = np.flatnonzero(known & wanted & (block.length == n))
        tokens = ids[block.tokens[start[rows][:, None] + np.arange(n)]]
        raw = np.stack((block.rim_length[rows], block.added[rows], block.area2[rows]), 1)
        groups[int(n)] = (tokens, raw, size[rows].astype(np.int32))
    return number, groups, int((wanted & ~known).sum())


def screen(parents: Mapping[int, Iterable[Sequence[int]]], library: MotifLibrary, profile: MaterialProfile, estimator, *,
           window: float = 1.0, effective_v: Iterable[int] | None = None, max_motifs: int = 3, workers: int = 0,
           device: str | None = None, batch_size: int = 32768, part: tuple[int, int] = (0, 1), progress=None) -> ScreenResult:
    """Score every word of the given parents and keep the low ones.

    A word is kept if its estimate is within ``window`` (eV) of the lowest
    estimate of its effective size.  A size is complete only if ``parents``
    reaches far enough: motifs add atoms, so size V also draws on parents
    larger than V (see :func:`basingrammar.search.candidates`).  Motifs the
    estimator has not been trained on are left out and listed in the result.
    """
    import torch

    from .estimator import global_features

    sizes = None if effective_v is None else frozenset(int(v) for v in effective_v)
    tasks = [(v, tuple(p)) for v in sorted(parents) for p in parents[v] if sizes is None or v >= min(sizes)]
    tasks = [(i, *t) for i, t in enumerate(tasks)][part[0]::part[1]]
    where = {i: (v, p) for i, v, p in tasks}
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = estimator.model.to(device).eval()
    names = [None, *estimator.vocab.tokens]
    usable = usable_motifs(library, estimator.vocab.tokens)
    res = ScreenResult(window, left_out=tuple(m.id for m in library if m.id not in usable.by_id))
    waiting: dict[int, list] = defaultdict(list)
    n_waiting: dict[int, int] = defaultdict(int)
    kept: dict[int, list] = defaultdict(list)      # word length -> [(tokens, energy, size, parent)]
    n_kept = 0

    def prune() -> int:
        total = 0
        for n, parts in kept.items():
            tok, e, v, p = (np.concatenate(x) for x in zip(*parts))
            ok = e <= np.array([res.lowest[i] for i in v.tolist()]) + window
            kept[n] = [(tok[ok], e[ok], v[ok], p[ok])]
            total += int(ok.sum())
        return total

    def score(n: int) -> int:
        tok, raw, v, p = (np.concatenate(x) for x in zip(*waiting.pop(n)))
        new = 0
        for s in range(0, len(tok), batch_size):
            cut = slice(s, s + batch_size)
            extra = ()
            if estimator.word_globals is not None:
                extra = estimator._extra(global_features(raw[cut, 0], raw[cut, 1], raw[cut, 2]), slice(None), device)
            with torch.inference_mode():
                e = model(torch.from_numpy(tok[cut].astype(np.int64)).to(device), *extra).double().cpu().numpy()
            e = e * estimator.std + estimator.mean
            vs = v[cut]
            for size in np.unique(vs).tolist():
                here = e[vs == size]
                res.lowest[size] = min(res.lowest.get(size, np.inf), float(here.min()))
                res.counts[size] = res.counts.get(size, 0) + len(here)
            ok = e <= np.array([res.lowest[i] for i in vs.tolist()]) + window
            if ok.any():
                kept[n].append((tok[cut][ok], e[ok], vs[ok], p[cut][ok]))
                new += int(ok.sum())
        return new

    setup = (usable, profile, max_motifs, dict(estimator.vocab.index), sizes)
    pool = mp.get_context("spawn").Pool(workers, initializer=_start, initargs=setup) if workers else None
    try:
        if pool is None:
            _start(*setup)
        stream = map(_work, tasks) if pool is None else pool.imap_unordered(_work, tasks, chunksize=4)
        for done, (number, groups, skipped) in enumerate(stream, 1):
            res.unknown += skipped
            for n, (tok, raw, v) in groups.items():
                waiting[n].append((tok, raw, v, np.full(len(tok), number, np.int64)))
                n_waiting[n] += len(tok)
                if n_waiting[n] >= batch_size:
                    n_waiting[n] = 0
                    n_kept += score(n)
            if n_kept > 2_000_000:
                n_kept = prune()
            if progress is not None:
                progress(done, len(tasks), res)
        for n in list(waiting):
            score(n)
        prune()
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()
    for parts in kept.values():
        for tok, e, v, p in parts:
            for t, energy, size, number in zip(tok.tolist(), e.tolist(), v.tolist(), p.tolist()):
                pv, letters = where[number]
                parent = W.canonical(tuple((W.PARENT, int(x), 0) for x in letters))
                res.kept.setdefault(size, []).append(Candidate(tuple(names[i] for i in t), parent, pv, size, float(energy)))
    for c in res.kept.values():
        c.sort(key=lambda x: (x.estimate, x.word))
    return res


def merge(results: Iterable[ScreenResult]) -> ScreenResult:
    """Join the parts of a split run and apply the window to the whole."""
    results = list(results)
    out = ScreenResult(results[0].window, left_out=results[0].left_out)
    if any(r.window != out.window for r in results):
        raise ValueError("the parts used different windows")
    for r in results:
        out.unknown += r.unknown
        for v, n in r.counts.items():
            out.counts[v] = out.counts.get(v, 0) + n
            out.lowest[v] = min(out.lowest.get(v, np.inf), r.lowest[v])
    for v, low in out.lowest.items():
        out.kept[v] = sorted((c for r in results for c in r.kept.get(v, []) if c.estimate <= low + out.window),
                             key=lambda x: (x.estimate, x.word))
    return out
