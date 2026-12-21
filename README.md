# poregrammar

A generative grammar for reconstructed pores in two-dimensional materials.

A pore in a 2D sheet is read as a **cyclic word**: walk once around the rim and
write one token per rim atom (its coordination) or per reconstructed stretch
(a *motif*).  Reconstruction is then a **local rewrite** of the word, and the set
of motifs is a finite **alphabet** that can be learned from sampled structures.
With the alphabet in hand, every candidate pore of a given size can be
**enumerated** exactly, ranked with a sequence **energy estimator**, and passed
to relaxation and DFT.

The framework is material-independent.  A material enters only through a
`MaterialProfile` (elements, bond cut-offs, pristine ring size, allowed
reconstructed rings, rim letters) and, once learned, its motif library.
Graphene is the reference case and ships with its 74-motif library.

## The five steps

| Step | What it does | Module |
|---|---|---|
| 1. Parent pores | Carve connected vacancies from the pristine lattice and read their rims | `poregrammar.parents` |
| 2. Rim words | Read any (relaxed) structure as a canonical cyclic word | `poregrammar.encode` |
| 3. Reconstruction = rewrite | A motif replaces a stretch of the rim (Base -> Recon) | `poregrammar.motif` |
| 4. Learn the alphabet | Collect Base -> Recon rules from sampled structures; check saturation | `poregrammar.learn`, `poregrammar.generate` |
| 5. Enumerate and rank | Close the parent words under all motifs; estimate energies | `poregrammar.enumerate`, `poregrammar.estimator` |
| 6. Build | Turn a word into an unrelaxed periodic structure for relaxation | `poregrammar.build` |

What changes from one material to another: the lattice, the rim letters, the
motif alphabet and the energy model.  Nothing else.

## Install

```bash
pip install -e .            # core (numpy only)
pip install -e ".[ase]"     # reading structures
pip install -e ".[torch]"   # energy estimator
pip install -e ".[build]"   # word -> structure
```

## Quick start (graphene)

```python
from ase.io import read
from poregrammar.materials import graphene as g
from poregrammar.parents import enumerate_parents, honeycomb
from poregrammar.enumerate import enumerate_words

# read a relaxed pore
enc = g.encode(read("CONTCAR"))
print(enc.status, enc.display())        # accepted  1 1 1 2 1 2 1 +D28 2 1 1 1 2 -D28 1 2 1 1 2 2

# all parent pores up to V = 8
parents = enumerate_parents(honeycomb(), g.PROFILE, 8)

# every reconstructed word they generate (at most three motifs)
words = list(enumerate_words(parents, g.load_library()))

# a word back to atoms (unrelaxed; relax with your potential or DFT)
from poregrammar.build import build
res = build("1 1 2 1 S06 S06 1 2", g.PROFILE, g.load_library())
res.atoms.write("POSCAR", format="vasp")   # res.status == "built": reads back as the same word
```

## Another material

```python
from poregrammar.materials import hbn
from poregrammar.parents import enumerate_parents
from poregrammar.learn import saturation

parents = enumerate_parents(hbn.LATTICE, hbn.PROFILE, 6)   # B and N vacancies are distinct
alphabet = saturation(relaxed_structures, hbn.PROFILE)     # motif rules seen, and when
```

A new material needs a `MaterialProfile` (see `poregrammar/profile.py` and the
examples in `poregrammar/materials/`).

Rims with extra atoms are read as decorated words (labels on the core word):

```python
from poregrammar.materials import decorated_graphene, mos2

decorated_graphene.encode(atoms).word   # e.g. "1 1 S04[1:o] 1 1 2O 1 2"  (ether O, C=O)
mos2.encode(atoms).word                 # e.g. "1M 1X2 1M 2X2 ... 2M 2Xt" (Mo sites, S columns)
```

## Word notation

| Token | Meaning |
|---|---|
| `1`, `2` | rim atom with three / two bonds (graphene) |
| `S04` | symmetric motif 4 (reads the same both ways round) |
| `+D28`, `-D28` | directed motif 28 and its mirror image |
| `N01`, `+N02` | a motif not in the library, registered while reading |
| `o`, `2O`, `S04[1:o]` | labels: rim ether O; C=O on a two-bonded rim atom; O at position 1 of a motif |

Words are compared in canonical form: the smallest over all rotations and
reversals (reversal flips the sign of directed motifs).

## Status

* Core grammar, encoder, parent enumeration, word enumeration, rule learning:
  done and tested.  For graphene the encoder reproduces the reference
  research encoder on 1,353 DFT and MACE structures, and the enumeration
  reproduces the reference word counts for parent pores V1-V9.
* Parent pores: shapes whose rim passes an atom twice (an island hanging on a
  chain of atoms) are not counted as pores.
* Word -> structure builder: honeycomb lattices (graphene, and hBN parent
  pores).  Each motif carries an atomic template; templates are pasted onto
  the parent rim and a short clean-up fixes bond lengths and clashes.  For
  graphene, 514 of 517 low-energy words (V3-V15) and 199 of 200 random words
  (V <= 8) read back as the requested word before any relaxation.  Words with
  S14 are built but only read correctly after relaxation.
* Decorated words: graphene with O/H (ether O in the sheet, hanging C=O, C-H,
  C-O-H) and 1H-MoS2 (projection to Mo sites and S columns).  On 1,516 local
  O-decorated test structures the reader gives the same word as the reference
  pilot reader in every case; on 5,975 relaxed MoS2 pores, 5,951 are identical
  and the other 24 differ only in the sign of a directed new motif (the pilot
  reader did not record the walking direction for new motifs; a mirror-image
  test confirms the sign given here).
* SPEFS sampling uses the companion package `nanoporekit`.

## Licence

MIT.
