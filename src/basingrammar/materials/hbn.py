"""Hexagonal boron nitride: an example profile (no motif library shipped yet).

Same honeycomb topology as graphene, but the two sublattices are different
elements, so a rim letter records the element as well as the opening angle:
``1B``/``2B``/``0B`` for boron at 120/240/360 degrees, ``1N``/``2N``/``0N`` for
nitrogen.
Homonuclear B-B and N-N bonds, which can form in reconstructions, are allowed
with their own cut-offs.

Use :mod:`basingrammar.learn` on relaxed hBN pores to build its motif alphabet.
"""
from ..parents import default_lattice
from ..profile import MaterialProfile

B3, B2, N3, N2, B1, N1 = 1, 2, 11, 12, 0, 13   # by element and bonds kept in a simple rim

PROFILE = MaterialProfile(
    name="hBN",
    elements=("B", "N"),
    bond_cutoffs={("B", "N"): 1.85, ("B", "B"): 2.05, ("N", "N"): 1.75},
    normal_ring_size=6,
    reconstructed_ring_sizes=(3, 4, 5, 7, 8, 9, 10),
    letter_by_opening={("B", 120): B3, ("B", 240): B2, ("B", 360): B1, ("N", 120): N3, ("N", 240): N2, ("N", 360): N1},
    isolated_break_ring_size=5,
    min_pore_edges=5,
    letter_display={B3: "1B", B2: "2B", N3: "1N", N2: "2N", B1: "0B", N1: "0N"},
    bond_length=1.45,
)

LATTICE = default_lattice(PROFILE)
