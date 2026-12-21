# The framework in brief

## Objects

* **Sheet.** A periodic 2D crystal. Atoms of the framework elements are joined
  by bonds (pair cut-offs from the profile). The bond graph is drawn in the
  plane, and its faces are rings.
* **Pore.** The largest compact face of the bond graph. Its *rim* is the
  closed walk around that face.
* **Material ring of a rim bond.** The face on the other side of the bond.
  In a pristine region it is the normal ring (a hexagon for honeycomb
  lattices).
* **Parent pore.** A connected set of V lattice sites removed from the
  pristine sheet, with no relaxation. Its rim contains only normal material
  rings.

## Reading a rim (atoms → word)

1. Trace the pore. Optionally apply the *isolated-ring rule*: a rim bond whose
   material ring is the isolated-break size (a pentagon in graphene), flanked
   by two normal rings, is read as broken. Retrace and repeat until no such
   bond remains.
2. Split the rim into maximal *reconstructed runs*: consecutive rim bonds whose
   material ring is not normal.
3. For each run, remove its bonds, prune any dangling residue and retrace. The
   newly exposed rim path is the run's **Base**. The run itself (end letters
   plus ring sizes) is its **Recon**. The pair (Base, Recon), taken in
   reversal-canonical form, identifies the **motif**.
4. Write the word. Each rim atom outside a run gives its parent letter (from
   its coordination, and the element if the profile says so). Each run gives
   one motif token. A directed motif carries a sign for its orientation along
   the walk.
5. Canonicalise: take the minimum over all rotations and reversals, flipping
   motif signs on reversal.

The encoder abstains instead of guessing when it meets an unknown motif, a
ring size outside the profile, or a forbidden letter.

## Generating words

Each motif also has a word-level form: the stretch of a word it replaces
(`base_word`, which may itself contain earlier motifs) and what it writes in
its place (`output`). Applying motifs to parent words, and repeating until
nothing new appears, gives the full language. Two caps keep it finite:

* the effective size V − (added atoms) stays ≥ 1;
* a word has at most three motifs.

Expanding every motif back (`MotifLibrary.expand_to_root`) recovers the unique
parent word. As a result, different parents never generate the same word.

## Building structures from words

1. Expand the word to its parent word. Walk the parent rim on the lattice: an
   atom that keeps three bonds turns the walk by +60°, one that keeps two
   bonds turns it by −60°. Remove the atoms inside the closed walk.
2. Find one derivation, parent → … → word, and replay it on the atoms. Each
   motif template is fitted rigidly onto its Base atoms, which then take the
   template positions, and the template's added atoms are inserted. A
   palindromic Base can be read in either direction; the direction with the
   better fit is used.
3. Clean up (least squares, in-plane only). Intended bonds are the lattice
   bonds plus the template bonds; they are pulled to 1.42 Å or to their
   template length. Angles at three-bonded atoms are pulled towards 120°, and
   non-bonded pairs are pushed beyond 1.9 Å.
4. Read the structure back. It counts as built only if it encodes as the same
   word.

## Learning the alphabet

Sample relaxed pores (for example SPEFS starts relaxed with several
interatomic potentials). Collect every (Base, Recon) rule. Then plot the
number of distinct rules against the number of structures
(`learn.saturation`). A flat curve within the chosen energy window means the
alphabet is complete for that sampling.

## Material profiles shipped

| Material | Lattice | Letters | Motif library |
|---|---|---|---|
| graphene | honeycomb, C | `1`, `2` (3 or 2 bonds) | 74 motifs |
| hBN | honeycomb, B/N | `1B`, `2B`, `1N`, `2N` | to be learned |
