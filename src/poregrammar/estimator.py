"""Sequence energy estimator: a circular, mirror-symmetric dilated 1D CNN.

The network reads a cyclic word directly.  Convolutions wrap around the ring
(no padding, no start position), and the output is averaged over the word and
its mirror image, so the estimate is invariant under rotation and reversal by
construction.  Any token alphabet works; nothing here is material-specific.

Typical use::

    est = Estimator.fit(words, energies, val_words, val_energies)
    est.predict(new_words)
    est.save("model.pt"); Estimator.load("model.pt")

Requires PyTorch (``pip install poregrammar[torch]``).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

from . import word as W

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
        raise ImportError("the estimator needs PyTorch: pip install poregrammar[torch]")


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


if nn is not None:

    class CircularDilatedBlock(nn.Module):
        """Three-tap convolution over a ring, with residual update."""

        def __init__(self, channels: int, dilation: int) -> None:
            super().__init__()
            self.dilation = dilation
            self.spatial = nn.Conv1d(channels * 3, channels, kernel_size=1)
            self.normalization = nn.LayerNorm(channels)
            self.pointwise = nn.Conv1d(channels, channels, kernel_size=1)

        def forward(self, x):
            d = self.dilation % x.shape[-1]
            h = torch.cat((x.roll(d, dims=-1), x, x.roll(-d, dims=-1)), dim=1)
            h = self.spatial(h)
            h = self.normalization(h.transpose(1, 2)).transpose(1, 2)
            return x + 0.5 * self.pointwise(F.silu(h))

    class CircularCNN(nn.Module):
        def __init__(self, vocab_size: int, mirror_map, channels: int = 64) -> None:
            super().__init__()
            self.register_buffer("mirror_map", torch.as_tensor(mirror_map, dtype=torch.long))
            self.embedding = nn.Embedding(vocab_size + 1, channels)
            self.blocks = nn.ModuleList(CircularDilatedBlock(channels, d) for d in DILATIONS)
            self.head = nn.Sequential(nn.Linear(channels * 3 + 1, 128), nn.SiLU(), nn.Linear(128, 1))

        def _one(self, words):
            x = self.embedding(words).transpose(1, 2)
            for block in self.blocks:
                x = block(x)
            n = words.shape[1]
            pooled = torch.cat((x.sum(-1), x.mean(-1), x.amax(-1), x.new_full((len(words), 1), float(n)).log1p()), dim=1)
            return self.head(pooled).squeeze(-1)

        def forward(self, words):
            return 0.5 * (self._one(words) + self._one(self.mirror_map[words.flip(dims=(-1,))]))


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
    def __init__(self, vocab: Vocabulary, model, mean: float, std: float, info: dict | None = None):
        self.vocab, self.model, self.mean, self.std = vocab, model, mean, std
        self.info = dict(info or {})

    @classmethod
    def fit(cls, words, energies, val_words=None, val_energies=None, *, channels: int = 64, epochs: int = 120,
            patience: int = 12, batch_size: int = 512, lr: float = 1e-3, weight_decay: float = 1e-4,
            seed: int = 0, device: str | None = None, verbose: bool = False) -> "Estimator":
        """Train on (word, energy) pairs.  Early stopping on validation MAE if given.

        Split train/validation by parent word (root) to avoid leakage between
        a pore and its close relatives.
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
        model = CircularCNN(len(vocab.tokens), vocab.mirror_map(), channels).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        est = cls(vocab, model, mean, std)
        best = (np.inf, 0, None)
        for epoch in range(1, epochs + 1):
            model.train()
            rng = np.random.default_rng(seed + epoch)
            for b, x in _batches(enc, np.arange(len(enc)), batch_size, rng):
                opt.zero_grad(set_to_none=True)
                loss = F.huber_loss(model(x.to(dev)), ys[b].to(dev), delta=0.5)
                loss.backward()
                opt.step()
            if venc:
                mae = float(np.mean(np.abs(est._predict_encoded(venc, dev) - vy)))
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

    def _predict_encoded(self, enc, dev=None, batch_size: int = 4096) -> np.ndarray:
        dev = dev or next(self.model.parameters()).device
        self.model.eval()
        out = np.full(len(enc), np.nan)
        with torch.inference_mode():
            for b, x in _batches(enc, np.arange(len(enc)), batch_size, None):
                out[b] = self.model(x.to(dev)).cpu().numpy() * self.std + self.mean
        return out

    def predict(self, words: Sequence[Sequence[W.Token]]) -> np.ndarray:
        _need_torch()
        return self._predict_encoded([self.vocab.encode(w) for w in words])

    def save(self, path: str | Path) -> None:
        torch.save({"format": "poregrammar-estimator", "version": 1, "tokens": self.vocab.tokens,
                    "mean": self.mean, "std": self.std, "info": self.info,
                    "channels": self.model.embedding.embedding_dim, "state": self.model.state_dict()}, path)

    @classmethod
    def load(cls, path: str | Path) -> "Estimator":
        _need_torch()
        d = torch.load(path, map_location="cpu", weights_only=False)
        vocab = Vocabulary([tuple(t) for t in d["tokens"]])
        model = CircularCNN(len(vocab.tokens), vocab.mirror_map(), d["channels"])
        model.load_state_dict(d["state"])
        return cls(vocab, model, d["mean"], d["std"], d["info"])
