"""Sequence energy estimator: a circular, mirror-symmetric dilated 1D CNN.

The network reads a cyclic word directly.  Convolutions wrap around the ring
(no padding, no start position), and the output is averaged over the word and
its mirror image, so the estimate is invariant under rotation and reversal by
construction.  Any token alphabet works; nothing here is material-specific.

Given a motif library, the network also sees three numbers for the whole word:
the length of its parent rim, the atoms its motifs put back, and the area of
the pore.  They help it extrapolate across pore sizes.

Typical use::

    est = Estimator.fit(words, energies, val_words, val_energies, library=lib, profile=PROFILE)
    est.predict(new_words)
    est.save("model.pt"); Estimator.load("model.pt")

Requires PyTorch (the ``torch`` extra).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

from . import word as W
from .fastenum import token_info, turns

try:
    import torch
    from torch import nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None
    nn = None

DILATIONS = (1, 2, 4, 8, 16, 32)


def _need_torch() -> None:
    if torch is None:
        raise ImportError("the estimator needs PyTorch (install the torch extra)")


@dataclass
class Vocabulary:
    """Token <-> integer id, plus the id of each token's mirror image."""

    tokens: list[W.Token]

    def __post_init__(self) -> None:
        self.index = {t: i + 1 for i, t in enumerate(self.tokens)}  # 0 = unknown

    @classmethod
    def from_words(cls, words: Sequence[Sequence[W.Token]]) -> "Vocabulary":
        seen = set()
        for w in words:
            for t in w:
                seen.add(tuple(t))
                seen.add(W.mirror_token(tuple(t)))
        return cls(sorted(seen))

    def encode(self, word: Sequence[W.Token]) -> np.ndarray:
        return np.asarray([self.index.get(tuple(t), 0) for t in word], dtype=np.int64)

    def mirror_map(self) -> np.ndarray:
        m = np.zeros(len(self.tokens) + 1, dtype=np.int64)
        for t, i in self.index.items():
            m[i] = self.index.get(W.mirror_token(t), 0)
        return m


_STEP = np.array(((1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)))


def pore_area2(turn: Sequence[int]) -> int:
    """Twice the area inside a closed rim walk on a honeycomb (lattice units)."""
    t = np.asarray(turn)
    heading = np.concatenate(([0], np.cumsum(np.roll(t, -1))[:-1])) % 6
    p = np.concatenate((np.zeros((1, 2), int), np.cumsum(_STEP[heading], axis=0)))
    if p[-1].any():
        raise ValueError("the parent rim of this word does not close")
    return int((p[:-1, 0] * p[1:, 1] - p[1:, 0] * p[:-1, 1]).sum())


def global_features(rim_length, added, area2) -> np.ndarray:
    """The three whole-word inputs, from arrays of the raw quantities."""
    a = np.asarray(added, float)
    return np.stack((np.log1p(np.asarray(rim_length, float)), np.log1p(a), np.arcsinh(np.asarray(area2, float) - 3 * a)), axis=1)


class WordGlobals:
    """Raw whole-word quantities from a per-token table ``token -> (turns, added atoms)``."""

    def __init__(self, table: dict):
        self.table = table

    @classmethod
    def from_library(cls, library, profile) -> "WordGlobals":
        turn = turns(profile)
        return cls({t: (tuple(turn[x] for x in i.letters), i.added) for t, i in token_info(library, sorted(turn)).items()})

    def __call__(self, words) -> np.ndarray:
        rows = []
        for w in words:
            parts = [self.table[tuple(t)] for t in w]
            rim = [x for p in parts for x in p[0]]
            rows.append((len(rim), sum(p[1] for p in parts), pore_area2(rim)))
        r = np.asarray(rows, float).reshape(-1, 3)
        return global_features(r[:, 0], r[:, 1], r[:, 2])


if nn is not None:

    class CircularDilatedBlock(nn.Module):
        """Three-tap convolution over a ring, with residual update."""

        def __init__(self, channels: int, dilation: int) -> None:
            super().__init__()
            self.dilation = dilation
            self.spatial = nn.Linear(channels * 3, channels)
            self.normalization = nn.LayerNorm(channels)
            self.pointwise = nn.Linear(channels, channels)

        def forward(self, x):                       # x: [batch, position, channel]
            d = self.dilation % x.shape[1]
            h = torch.cat((x.roll(d, dims=1), x, x.roll(-d, dims=1)), dim=2)
            return x + 0.5 * self.pointwise(F.silu(self.normalization(self.spatial(h))))

    class CircularCNN(nn.Module):
        def __init__(self, vocab_size: int, mirror_map, channels: int = 64, n_globals: int = 0) -> None:
            super().__init__()
            self.register_buffer("mirror_map", torch.as_tensor(mirror_map, dtype=torch.long))
            self.embedding = nn.Embedding(vocab_size + 1, channels)
            self.blocks = nn.ModuleList(CircularDilatedBlock(channels, d) for d in DILATIONS)
            self.head = nn.Sequential(nn.Linear(channels * 3 + 1 + n_globals, 128), nn.SiLU(), nn.Linear(128, 1))

        def _one(self, words, extra):
            x = self.embedding(words)
            for block in self.blocks:
                x = block(x)
            n = words.shape[1]
            pooled = torch.cat((x.sum(1), x.mean(1), x.amax(1), x.new_full((len(words), 1), float(n)).log1p(), *extra), dim=1)
            return self.head(pooled).squeeze(-1)

        def forward(self, words, *extra):
            return 0.5 * (self._one(words, extra) + self._one(self.mirror_map[words.flip(dims=(-1,))], extra))


def _batches(encoded: list[np.ndarray], idx: np.ndarray, size: int, rng) -> Iterator[tuple[np.ndarray, "torch.Tensor"]]:
    """Batches of equal-length words only (no padding on a ring)."""
    groups: dict[int, list[int]] = defaultdict(list)
    for i in idx:
        groups[len(encoded[int(i)])].append(int(i))
    batches = []
    for n in sorted(groups):
        g = np.asarray(groups[n])
        if rng is not None:
            rng.shuffle(g)
        batches += [g[s:s + size] for s in range(0, len(g), size)]
    if rng is not None:
        rng.shuffle(batches)
    for b in batches:
        yield b, torch.from_numpy(np.stack([encoded[int(i)] for i in b]))


class Estimator:
    def __init__(self, vocab: Vocabulary, model, mean: float, std: float, info: dict | None = None,
                 word_globals: WordGlobals | None = None, center=None, scale=None):
        self.vocab, self.model, self.mean, self.std = vocab, model, mean, std
        self.word_globals = word_globals
        self.center, self.scale = (None if x is None else np.asarray(x, np.float32) for x in (center, scale))
        self.info = dict(info or {})

    @classmethod
    def fit(cls, words, energies, val_words=None, val_energies=None, *, channels: int = 64, epochs: int = 120,
            patience: int = 12, batch_size: int = 512, lr: float = 1e-3, weight_decay: float = 1e-4,
            seed: int = 0, device: str | None = None, verbose: bool = False, library=None, profile=None) -> "Estimator":
        """Train on (word, energy) pairs.  Early stopping on validation MAE if given.

        Split train/validation by parent word (root) to avoid leakage between
        a pore and its close relatives.  Give ``library`` and ``profile`` to
        add the whole-word inputs (honeycomb lattices).
        """
        _need_torch()
        torch.manual_seed(seed)
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        all_words = list(words) + list(val_words or [])
        vocab = Vocabulary.from_words(all_words)
        enc = [vocab.encode(w) for w in words]
        y = np.asarray(energies, dtype=np.float64)
        mean, std = float(y.mean()), float(y.std() or 1.0)
        ys = torch.as_tensor((y - mean) / std, dtype=torch.float32)
        venc = [vocab.encode(w) for w in (val_words or [])]
        vy = np.asarray(val_energies if val_energies is not None else [], dtype=np.float64)
        if (library is None) != (profile is None):
            raise ValueError("give library and profile together")
        wg = None if library is None else WordGlobals.from_library(library, profile)
        g = vg = center = scale = None
        if wg is not None:
            g, vg = wg(words), wg(val_words or [])
            center, scale = g.mean(0), g.std(0)
            scale[scale == 0] = 1.0
        model = CircularCNN(len(vocab.tokens), vocab.mirror_map(), channels, 0 if wg is None else 3).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        est = cls(vocab, model, mean, std, None, wg, center, scale)
        best = (np.inf, 0, None)
        for epoch in range(1, epochs + 1):
            model.train()
            rng = np.random.default_rng(seed + epoch)
            for b, x in _batches(enc, np.arange(len(enc)), batch_size, rng):
                opt.zero_grad(set_to_none=True)
                loss = F.huber_loss(model(x.to(dev), *est._extra(g, b, dev)), ys[b].to(dev), delta=0.5)
                loss.backward()
                opt.step()
            if venc:
                mae = float(np.mean(np.abs(est._predict_encoded(venc, vg, dev) - vy)))
                if verbose:
                    print(f"epoch {epoch} val MAE {mae:.4f} eV")
                if mae < best[0]:
                    best = (mae, epoch, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
                elif epoch - best[1] >= patience:
                    break
        if best[2] is not None:
            model.load_state_dict(best[2])
            est.info.update(best_epoch=best[1], val_mae_eV=best[0])
        model.cpu()
        return est

    def _extra(self, g, index, dev):
        """Standardised whole-word inputs of a batch, as extra model arguments."""
        if self.word_globals is None:
            return ()
        z = (np.asarray(g[index], np.float32) - self.center) / self.scale
        return (torch.from_numpy(z).to(dev),)

    def _predict_encoded(self, enc, g=None, dev=None, batch_size: int = 4096) -> np.ndarray:
        dev = dev or next(self.model.parameters()).device
        self.model.eval()
        out = np.full(len(enc), np.nan)
        with torch.inference_mode():
            for b, x in _batches(enc, np.arange(len(enc)), batch_size, None):
                out[b] = self.model(x.to(dev), *self._extra(g, b, dev)).double().cpu().numpy() * self.std + self.mean
        return out

    def predict(self, words: Sequence[Sequence[W.Token]]) -> np.ndarray:
        _need_torch()
        g = None if self.word_globals is None else self.word_globals(words)
        return self._predict_encoded([self.vocab.encode(w) for w in words], g)

    def save(self, path: str | Path) -> None:
        torch.save({"format": "basingrammar-estimator", "version": 2, "tokens": self.vocab.tokens,
                    "mean": self.mean, "std": self.std, "info": self.info,
                    "channels": self.model.embedding.embedding_dim, "state": self.model.state_dict(),
                    "globals": None if self.word_globals is None else self.word_globals.table,
                    "center": None if self.center is None else self.center.tolist(),
                    "scale": None if self.scale is None else self.scale.tolist()}, path)

    @classmethod
    def load(cls, path: str | Path) -> "Estimator":
        _need_torch()
        d = torch.load(path, map_location="cpu", weights_only=True)
        vocab = Vocabulary([tuple(t) for t in d["tokens"]])
        if d.get("format") != "basingrammar-estimator" or d.get("version") != 2:
            raise ValueError("not an estimator file of this version")
        wg = None if d["globals"] is None else WordGlobals(d["globals"])
        model = CircularCNN(len(vocab.tokens), vocab.mirror_map(), d["channels"], 0 if wg is None else 3)
        model.load_state_dict(d["state"])
        return cls(vocab, model, d["mean"], d["std"], d["info"], wg, d["center"], d["scale"])
