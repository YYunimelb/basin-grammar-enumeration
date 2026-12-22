"""Graphene pores with O and H: the decorated-word case.

The reading has two kinds of non-carbon atom:

* a *hanging* atom (one neighbour after peeling, e.g. C=O, C-H, C-O-H) is a
  suffix on the rim atom it hangs from: ``2O``, ``S04[1:O]``, ``1H``,
  ``2O-H``; it does not count towards the host's coordination;
* any other atom (an ether O bridging two carbons) is part of the sheet.  The
  rim is read on the C+O sheet with the graphene walk and letters, and a rim
  ether O is written ``o``: as a letter on its own, or ``S06[2:o]`` inside a
  motif.

Motifs keep their graphene names (S01-S21, D01-D53); a rewrite outside the
74 is registered as a new motif ``N01``, ``N02`` ... (pass an
:class:`~basingrammar.motif.OpenLibrary` to keep the numbering across calls).

Not a word: ``detached_fragment``, ``decoration_off_rim`` (a hanging atom or a
sheet O away from the pore rim), ``topology_outside_profile``.
"""
from __future__ import annotations

from ..decorate import DecoratedEncoding, connected, full_graph, peel, read_labelled
from ..encode import ABSTAINED
from ..graph import Sheet
from ..motif import MotifLibrary, OpenLibrary
from ..profile import MaterialProfile
from . import graphene

PENDANT = ("O", "H")
SHEET_LABELS = {"O": "o"}  # sheet atoms written in place of their letter

PROFILE = MaterialProfile(
    name="graphene+O/H",
    elements=("C", "O", "H"),
    bond_cutoffs={("C", "C"): 1.85, ("C", "O"): 1.75, ("O", "O"): 1.70, ("C", "H"): 1.3, ("H", "O"): 1.2, ("H", "H"): 1.0},
    normal_ring_size=6,
    reconstructed_ring_sizes=(3, 4, 5, 7, 8, 9, 10),
    letter_by_coordination={3: 1, 2: 2, 1: 0},
    isolated_break_ring_size=5,
    min_pore_edges=5,
    forbidden_parent_letters=(0,),
)


def open_library() -> OpenLibrary:
    """The graphene 74 plus registration of new motifs."""
    return OpenLibrary(graphene.load_library(), parent_letters=(1, 2))


def encode(structure, library: MotifLibrary | None = None) -> DecoratedEncoding:
    """Decorated word of one O/H-decorated graphene pore (ASE Atoms or Sheet)."""
    library = open_library() if library is None else library
    sheet = structure if isinstance(structure, Sheet) else Sheet.from_ase(structure)
    graph = full_graph(sheet, PROFILE)
    if not connected(graph):
        return DecoratedEncoding(ABSTAINED, reason="detached_fragment")
    peeled = peel(graph, sheet.symbols, PENDANT)
    labels = {a: ["".join(sorted(chains))] for a, chains in peeled.suffix.items()}
    replacing = {a: SHEET_LABELS[sheet.symbols[a]] for a in peeled.keep if sheet.symbols[a] in SHEET_LABELS}
    out = read_labelled(sheet, peeled.graph, PROFILE, library, labels, replacing,
                        must_be_on_rim=set(peeled.suffix) | set(replacing))
    out.info.pop("rows", None)
    sym = sheet.symbols
    out.info.update(
        n_hanging={e: sum(sym[a] == e for a in peeled.hanging) for e in PENDANT},
        n_sheet_O=len(replacing),
    )
    return out
