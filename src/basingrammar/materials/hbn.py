"""Hexagonal boron nitride: an example profile (no motif library shipped yet).

Same honeycomb topology as graphene, but the two sublattices are different
elements, so a rim letter records the element as well as the coordination:
``1B``/``2B`` for boron with three/two bonds, ``1N``/``2N`` for nitrogen.
Homonuclear B-B and N-N bonds, which can form in reconstructions, are allowed
with their own cut-offs.

Use :mod:`basingrammar.learn` on relaxed hBN pores to build its motif alphabet.
"""
from ..parents import default_lattice
from ..profile import MaterialProfile

B3, B2, N3, N2 = 1, 2, 11, 12

PROFILE = MaterialProfile(
    name="hBN",
    elements=("B", "N"),
    bond_cutoffs={("B", "N"): 1.85, ("B", "B"): 2.05, ("N", "N"): 1.75},
    normal_ring_size=6,
    reconstructed_ring_sizes=(3, 4, 5, 7, 8, 9, 10),
    letter_by_coordination={("B", 3): B3, ("B", 2): B2, ("N", 3): N3, ("N", 2): N2, 1: 0},
    isolated_break_ring_size=5,
    min_pore_edges=5,
    forbidden_parent_letters=(0,),
    letter_display={B3: "1B", B2: "2B", N3: "1N", N2: "2N"},
    bond_length=1.45,
)

LATTICE = default_lattice(PROFILE)
