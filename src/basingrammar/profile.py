"""Material profiles: every material-specific assumption in one object.

The grammar itself (pore-edge walk, cyclic words, motif rewrites, enumeration)
never hard-codes a material.  A profile states:

* which elements form the sheet and when two of them are bonded;
* the ring size of the pristine lattice ("normal" ring);
* which other ring sizes may appear in a reconstruction;
* an optional "isolated ring" rule: a boundary bond whose material-side ring
  has this size, flanked on both sides by normal rings, is read as broken;
* how the opening angle at an unreconstructed rim atom maps to a parent letter.

The *opening* is the angle on the pore side at one visit of the rim walk.  On a
honeycomb it is 120 degrees (the atom keeps three bonds), 240 (two bonds) or
360 (one bond, the walk turns back).  It belongs to the visit, not to the atom:
a two-bonded atom inside a chain is passed twice, once at 120 and once at 240
degrees, and gives two different letters.

Graphene is the reference case (:mod:`basingrammar.materials.graphene`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True)
class MaterialProfile:
    name: str
    elements: tuple[str, ...]
    bond_cutoffs: Mapping[tuple[str, str], float]
    normal_ring_size: int
    reconstructed_ring_sizes: tuple[int, ...]
    letter_by_opening: Mapping[int | tuple[str, int], int]   # degrees, or (element, degrees) -> letter
    isolated_break_ring_size: int | None = None
    min_pore_edges: int = 5
    letter_display: Mapping[int, str] = field(default_factory=dict)
    bond_length: float | None = None     # pristine sheet (A); sets the default honeycomb lattice

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("profile name is empty")
        if not self.elements:
            raise ValueError("profile needs at least one element")
        if self.normal_ring_size < 3:
            raise ValueError("normal ring size must be at least three")
        if self.normal_ring_size in self.reconstructed_ring_sizes:
            raise ValueError("the normal ring cannot also be a reconstructed ring")
        if (
            self.isolated_break_ring_size is not None
            and self.isolated_break_ring_size not in self.reconstructed_ring_sizes
        ):
            raise ValueError("isolated break ring must be an allowed reconstructed ring")
        if self.bond_length is not None and self.bond_length <= 0:
            raise ValueError("bond length must be positive")
        if self.min_pore_edges < 3:
            raise ValueError("min_pore_edges must be at least three")
        clash = {int(v) for v in self.letter_by_opening.values()} & self.allowed_ring_sizes
        if clash:
            raise ValueError(f"parent letters {sorted(clash)} collide with ring sizes; use other integers")
        for (a, b), cut in self.bond_cutoffs.items():
            if cut <= 0:
                raise ValueError(f"bond cutoff {a}-{b} must be positive")

    def cutoff(self, a: str, b: str) -> float | None:
        return self.bond_cutoffs.get((a, b), self.bond_cutoffs.get((b, a)))

    def is_bonded(self, a: str, b: str, distance: float) -> bool:
        cut = self.cutoff(a, b)
        return cut is not None and distance < cut

    def letter(self, opening: int | None, symbol: str | None = None) -> int:
        """Parent letter of one visit of a rim atom.  Keys may be an opening
        angle, or ``(element, angle)`` when the element matters (e.g. hBN)."""
        table = self.letter_by_opening
        if opening is not None:
            for key in ((symbol, int(opening)), int(opening)):
                if key in table:
                    return int(table[key])
        raise ValueError(f"unsupported rim atom {symbol or ''} (opening {opening}) for {self.name}")

    @property
    def openings(self) -> tuple[int, ...]:
        """Opening angles (degrees) that have a letter."""
        return tuple(sorted({int(k[1] if isinstance(k, tuple) else k) for k in self.letter_by_opening}))

    @property
    def letters_name_elements(self) -> bool:
        """Letters depend on the element (hBN), so a rule must name the atoms
        inside a reconstructed run too: closing a pentagon with B or with N are
        two motifs, with different atoms and a different composition."""
        return any(isinstance(k, tuple) for k in self.letter_by_opening)

    def display_letter(self, letter: int) -> str:
        return self.letter_display.get(int(letter), str(int(letter)))

    @property
    def allowed_ring_sizes(self) -> frozenset[int]:
        return frozenset({self.normal_ring_size, *self.reconstructed_ring_sizes})
