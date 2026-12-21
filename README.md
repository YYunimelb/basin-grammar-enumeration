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

What changes from one material to another: the lattice, the rim letters, the
motif alphabet and the energy model.  Nothing else.

## Install

```bash
pip install -e .            # core (numpy only)
pip install -e ".[ase]"     # reading structures
pip install -e ".[torch]"   # energy estimator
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

## Word notation

| Token | Meaning |
|---|---|
| `1`, `2` | rim atom with three / two bonds (graphene) |
| `S04` | symmetric motif 4 (reads the same both ways round) |
| `+D28`, `-D28` | directed motif 28 and its mirror image |

Words are compared in canonical form: the smallest over all rotations and
reversals (reversal flips the sign of directed motifs).

## Status

* Core grammar, encoder, parent enumeration, word enumeration, rule learning:
  done and tested.  For graphene the encoder reproduces the reference
  research encoder on 1,353 DFT and MACE structures, and the enumeration
  reproduces the reference word counts for parent pores V1-V9.
* Parent pores: shapes whose rim passes an atom twice (an island hanging on a
  chain of atoms) are not counted as pores.
* Word -> 3D structure builder: graphene only, to be added.
* SPEFS sampling uses the companion package `nanoporekit`.

## Licence

MIT.
