# BGE: Basin Grammar Enumeration

A search algorithm for low-energy pore structures in two-dimensional materials.

**Input:** a 2D material, a pore size, an energy model.
**Output:** a ranked list of distinct low-energy pores (basins), with structures.

Basin hopping, genetic algorithms and random search look for low-energy
structures by repeated trials. BGE turns the order around. It first writes down
**every candidate** of the requested size, then spends relaxations only on the
ones that rank low.

This works because the rim of a pore can be written as a short **cyclic word**:
one token per rim atom (its coordination) or per reconstructed stretch (a
*motif*). A reconstruction is then a local rewrite of the word, and the motifs
form a finite alphabet that can be learned from a modest set of samples.

```
 sample a few pores -> learn the motif alphabet          (once per material)
 parent pores -> all words -> estimate -> build -> relax -> basins   (per size)
```

Graphene is the first worked case and ships with its 74-motif alphabet. Boron
nitride, oxygen/hydrogen-terminated graphene and 1H-MoS2 use the same grammar
through their own material modules.

## Install

From a copy of this repository:

```bash
pip install -e ".[build]"         # search, building and reading structures
pip install -e ".[build,torch]"   # plus the sequence energy estimator
```

## Run a search

In Python, with any ASE calculator:

```python
from basingrammar.materials import graphene as g
from basingrammar.search import search, write

result = search(g.PROFILE, g.load_library(), v=4,
                calculator=my_calculator,        # MACE, a classical potential, DFT ...
                estimator=my_estimator,          # optional: ranks words before relaxation
                window=1.0)                      # keep words within 1 eV of the lowest estimate
for b in result.basins:
    print(b.relative_energy, b.word)
write(result, "v4", g.PROFILE)                   # CSV tables and structures
```

From the command line (graphene):

```bash
bge -V 4 --calculator mymodule:make_calculator --estimator model.pt --window 1.0 -o v4
```

`examples/graphene_search.py` runs a complete small search in under a minute
with a Tersoff potential that comes with ASE:

```bash
python examples/graphene_search.py
```

Things to know:

* **Energy model.** You supply it: an ASE `calculator`, or a function
  `relax(atoms) -> (relaxed_atoms, energy)`. With neither, the search stops
  after building, and the structures can be relaxed elsewhere.
* **Estimator.** Anything with `predict(words) -> energies`. Train the built-in
  one with `Estimator.fit(words, energies)`. No trained weights are included.
  Without an estimator every word is relaxed, which is practical only for small
  pores.
* **Parent size.** Motifs put atoms back into the pore, so words of size V also
  come from larger parents. `max_parent_v` sets the limit (default V + 6). A
  higher limit covers more words and takes longer to enumerate. V = 4 with the
  default limit gives 46,783 words in about 25 s on a laptop; the enumerator is
  plain Python, and the count climbs steeply with size.
* **Basins.** Each relaxed structure is read back as a word. Structures that end
  on the same word count as one basin. Energies are compared only between
  structures of equal composition.

## The stages

| Stage | What it does | Module |
|---|---|---|
| Learn the alphabet | Collect the rewrite rules seen in sampled structures; check saturation | `basingrammar.learn`, `basingrammar.generate` |
| Parent pores | Carve connected vacancies from the pristine lattice and read their rims | `basingrammar.parents` |
| Enumerate | Apply the motifs to the parent words until nothing new appears | `basingrammar.enumerate`, `basingrammar.motif` |
| Rank | Circular, mirror-symmetric 1D CNN on words | `basingrammar.estimator` |
| Build | Turn a word into an unrelaxed periodic structure | `basingrammar.build` |
| Relax and collect | Relax, read back, merge equal words into basins | `basingrammar.search`, `basingrammar.encode` |

What changes between materials: the lattice, the rim letters, the motif
alphabet and the energy model. `docs/framework.md` describes the grammar.

Each stage can be used alone:

```python
from ase.io import read
from basingrammar.build import build
from basingrammar.search import candidates

g.encode(read("CONTCAR")).display()                      # structure -> word
candidates(g.PROFILE, g.load_library(), 4)               # all words of one size
build("1 1 2 1 S06 S06 1 2", g.PROFILE, g.load_library()).atoms   # word -> structure
```

## Another material

```python
from basingrammar.materials import hbn
from basingrammar.parents import enumerate_parents
from basingrammar.learn import saturation

parents = enumerate_parents(hbn.LATTICE, hbn.PROFILE, 6)   # B and N vacancies are distinct
alphabet = saturation(relaxed_structures, hbn.PROFILE)     # motif rules seen, and when
```

This gives the parent pores and the rewrite rules. A full search also needs the
rules written as a motif library with atomic templates (`basingrammar.motif`).
A new material needs a `MaterialProfile` (see `basingrammar/profile.py` and the
examples in `basingrammar/materials/`).

Rims with extra atoms are read as decorated words (labels on the core word):

```python
from basingrammar.materials import decorated_graphene, mos2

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

## Tested so far

| Part | Check |
|---|---|
| Graphene reader | same word as the reference research encoder on 1,353 DFT and MACE structures |
| Enumeration | reproduces the reference word counts for parent pores V1-V9 |
| Graphene builder | 514 of 517 low-energy words (V3-V15) and 199 of 200 random words (V <= 8) read back correctly before relaxation |
| O-decorated graphene reader | same word as the pilot reader on 1,516 structures |
| 1H-MoS2 reader | same word on 5,951 of 5,975 relaxed pores; the others differ in the sign of a directed new motif, which a mirror-image test settles in favour of this reader |

What each material supports today:

| Material | Read | Enumerate | Build | Full search |
|---|---|---|---|---|
| Graphene | yes | yes | yes | yes |
| hBN | yes | parent pores; motifs once an alphabet is learned | parent pores | parent pores |
| Graphene + O/H | yes | - | - | - |
| 1H-MoS2 | yes | - | - | - |

Shapes whose rim passes an atom twice (an island hanging on a chain of atoms)
are not counted as pores. Words with the motif S14 read correctly only after
relaxation. `basingrammar.generate` (SPEFS sampling) needs the companion package
`nanoporekit`, which is not part of this repository.

## Licence

MIT.
