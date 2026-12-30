"""Graphene: the reference case.

* framework: carbon, bonded below 1.85 Å;
* pristine ring: hexagon; reconstructed rings: 3, 4, 5, 7, 8, 9, 10;
* isolated-ring rule: a rim pentagon flanked by two hexagons is read as an
  unreconstructed (parent) rim;
* parent letters, from the opening at each visit of the rim walk: ``1`` (120
  degrees), ``2`` (240) and ``0`` (360, a dangling carbon).  Low-energy pores
  have no ``0``, so enumeration leaves those rims out unless asked;
* motif library: 74 motifs (S01-S21 symmetric, D01-D53 directed).
"""
from __future__ import annotations

from functools import lru_cache
from importlib import resources

from ..motif import MotifLibrary
from ..profile import MaterialProfile

PROFILE = MaterialProfile(
    name="graphene",
    elements=("C",),
    bond_cutoffs={("C", "C"): 1.85},
    normal_ring_size=6,
    reconstructed_ring_sizes=(3, 4, 5, 7, 8, 9, 10),
    letter_by_opening={120: 1, 240: 2, 360: 0},
    isolated_break_ring_size=5,
    min_pore_edges=5,
    bond_length=1.42,
)


@lru_cache(maxsize=1)
def load_library() -> MotifLibrary:
    text = resources.files("basingrammar.materials").joinpath("data/graphene_motifs.json").read_text(encoding="utf-8")
    import json
    return MotifLibrary.from_json(json.loads(text))


def encode(structure):
    """Shortcut: encode a graphene pore with the packaged 74-motif library."""
    from ..encode import encode as _encode
    return _encode(structure, PROFILE, load_library())
