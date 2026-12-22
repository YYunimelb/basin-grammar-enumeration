"""Graphene: the reference case.

* framework: carbon, bonded below 1.85 Å;
* pristine ring: hexagon; reconstructed rings: 3, 4, 5, 7, 8, 9, 10;
* isolated-ring rule: a rim pentagon flanked by two hexagons is read as an
  unreconstructed (parent) rim;
* parent letters: a rim carbon with three bonds is ``1``, with two bonds ``2``
  (a one-bonded carbon, letter ``0``, is outside the public grammar);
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
    letter_by_coordination={3: 1, 2: 2, 1: 0},
    isolated_break_ring_size=5,
    min_pore_edges=5,
    forbidden_parent_letters=(0,),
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
