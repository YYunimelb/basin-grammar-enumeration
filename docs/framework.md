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
   the opening angle at that visit, and the element if the profile says so). Each run gives
   one motif token. A directed motif carries a sign for its orientation along
   the walk.
   The opening is the angle on the pore side: on a honeycomb 120° is `1`, 240°
   is `2` and 360° is `0`. It belongs to the visit, not to the atom: a
   two-bonded atom in a chain is passed twice, once at 120° and once at 240°.
   In a relaxed rim the bonds settle the letter (three bonds 120°, one bond
   360°, two bonds passed once 240°). Only a two-bonded atom passed twice needs
   the geometry: its wider side is 240°.
5. Canonicalise: take the minimum over all rotations and reversals, flipping
   motif signs on reversal.

The encoder abstains instead of guessing when it meets an unknown motif, a
ring size outside the profile, or a reconstruction that ends on an atom the
parent rim passes twice. With an `OpenLibrary`
an unknown motif is registered instead, as `N01`, `N02` ... in order of first
appearance (unsigned if its rewrite reads the same both ways round).

## Decorated rims (labels on the word)

Some rims carry more than topology. `basingrammar.decorate` writes it as labels
on the rim atoms of each token, on top of the core word:

* **Hanging atoms** (`decorate.peel`): atoms of the profile's pendant elements
  with one neighbour, removed repeatedly, become a suffix of the sheet atom
  they hang from (`2O`; two on one host `2OO`; a chain `2O-H`). They do not
  count towards the host's coordination.
* **Sheet atoms of another element** keep their place in the walk; their label
  either follows the letter (`1M`) or replaces it (`o` for a rim ether O).
* Inside a motif, labelled rim atoms are listed by position, counting the
  run's rim atoms in walking order: `S04[1:o]`, `S04[0:M,1:X2,2:Xt]`.
* The decorated word is canonical under rotation and reversal (reversal
  mirrors signs and positions). The core word is kept alongside it.

A hanging atom or a labelled sheet atom away from the pore rim makes the
structure unreadable (`decoration_off_rim`).

**Projection.** A multilayer sheet is read through a planar *site* graph
supplied by the material module. For 1H-MoS2 the sites are Mo atoms and S
columns (`X2`, `Xt`, `Xb`: S above and below, top only, bottom only); a column
bonded to one Mo is a terminal S, written as a suffix of that Mo. The site
graph is a honeycomb, so the graphene walk, letters and motif names apply. The
canonical form also minimises over flipping the sheet (`Xt` <-> `Xb`).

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

1. Expand the word to its parent word. Walk the parent rim on the lattice: a
   `1` turns the walk by +60°, a `2` by −60° and a `0` by −180°. Remove the atoms inside the closed walk.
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
| graphene | honeycomb, C | `1`, `2`, `0` (120°, 240°, 360°) | 74 motifs |
| hBN | honeycomb, B/N | `1B`, `2B`, `0B`, `1N`, `2N`, `0N` | to be learned |
| graphene + O/H (`decorated_graphene`) | honeycomb, C with ether O | `1`, `2`, `o`; suffixes `O`, `H`, `O-H` | graphene 74 + new motifs registered |
| 1H-MoS2 (`mos2`) | projected honeycomb of Mo and S columns | `1M`, `2M`, `1X2`, `2X2`, `2Xt` ... | graphene names + new motifs registered |
