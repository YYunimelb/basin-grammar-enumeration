# BGE: Basin Grammar Enumeration

A search algorithm for low-energy pore structures in two-dimensional materials.

**Input:** a 2D material, a pore size, an energy model.
**Output:** a ranked list of distinct low-energy pores (basins), with structures.

Basin hopping, genetic algorithms and random search look for low-energy
structures by repeated trials. BGE turns the order around. It first writes down
**every candidate** of the requested size, then spends relaxations only on the
ones that rank low.

This works because the rim of a pore can be written as a short **cyclic word**:
one token per rim atom (the opening angle there) or per reconstructed stretch (a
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

Enumeration runs in C. The code is compiled once, on first use, with the
system's `cc`; without a compiler a slower Python version gives the same words.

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
  one with `Estimator.fit(words, energies)`; `examples/train_estimator.py` shows
  how. No trained weights are included.
  Without an estimator every word is relaxed, which is practical only for small
  pores.
* **Parent size.** Motifs put atoms back into the pore, so words of size V also
  come from larger parents. `max_parent_v` sets the limit (default V + 6). A
  higher limit covers more words. V = 4 with the default limit gives 46,783
  words in about a second. For millions of words use `basingrammar.screen`.
* **Rims with `0`.** `0` (a dangling atom) is a letter like the others, but
  pores with one lie high in energy. The search therefore lists only rims that
  pass every atom once. `simple_rims=False` (command line: `--all-rims`) adds
  the rest: dangling atoms and islands hanging on a chain.
* **Basins.** Each relaxed structure is read back as a word. Structures that end
  on the same word count as one basin. Energies are compared only between
  structures of equal composition.

## The stages

| Stage | What it does | Module |
|---|---|---|
| Sample | SPEFS starts: grow a vacancy, scatter its rim by an edge temperature; relax with several potentials | `generate`, `sample` |
| Learn the alphabet | Collect the rewrite rules seen in low-energy samples; check saturation | `sample`, `learn` |
| Parent pores | Carve connected vacancies from the pristine lattice and read their rims | `parents` |
| Enumerate | Apply the motifs to the parent words until nothing new appears | `enumerate`, `fastenum`, `motif` |
| Rank | Circular, mirror-symmetric 1D CNN on words | `estimator` |
| Screen | Enumerate on CPU workers, score on a GPU, keep the low words | `screen` |
| Build | Turn a word into an unrelaxed periodic structure | `build` |
| Relax and collect | Relax, read back, merge equal words into basins | `search`, `encode` |
| Fine-tune MACE | Split DFT trajectories, train a relaxation and an energy model | `finetune` |
| Analyse | Aperture, isomer free energy, stable sizes | `analysis` |
| Compare | Basin hopping, minima hopping, GA, random search, annealing, parallel tempering | `baselines` |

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

## Learn a motif alphabet

```python
from basingrammar.finetune import mace_relaxer
from basingrammar.parents import honeycomb, pristine
from basingrammar.sample import alphabet, make_starts, relax_starts

starts = make_starts(pristine(honeycomb()), sizes=range(4, 9), per_group=50)
samples = relax_starts(starts, {"mace-a": mace_relaxer("a.model"), "mace-b": mace_relaxer("b.model")}, out="samples")
result = alphabet(samples, g.PROFILE, window=3.0)
result.curve             # distinct motifs against starts per group; flat = saturated
```

Every potential relaxes the same starts. Results are written as they finish, so
an interrupted run continues where it stopped.

## Large pores

```python
from basingrammar.estimator import Estimator
from basingrammar.parents import enumerate_parents
from basingrammar.screen import screen

if __name__ == "__main__":
    parents = enumerate_parents(honeycomb(), g.PROFILE, 14)
    result = screen(parents, g.load_library(), g.PROFILE, Estimator.load("estimator.pt"),
                    effective_v=[8], window=1.0, workers=7, device="cuda")
```

To use several GPUs, give each process `part=(i, n)` and join the results with
`merge`. Motifs the estimator was not trained on are left out and listed in
`result.left_out`.

## Compare with standard searches

```python
from basingrammar.baselines import carve_random, run, words_found

starts = carve_random(pristine(honeycomb()), n_remove=6, n=100, seed=1)
records = run("bh", starts, my_calculator, n_relax=500, chain=0, out="bh")   # also mh, ga, rs, sa, pt
words_found(records, g.PROFILE, g.load_library())       # word -> (relaxation number, energy)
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
| `1`, `2`, `0` | opening of 120 / 240 / 360 degrees at a rim atom (graphene). An atom the rim passes twice gives one letter per visit |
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
| Enumeration | reproduces the reference word counts for parent pores V1-V9; C and Python versions agree word for word |
| SPEFS starts | same coordinates as the reference generator for the same random seeds, C and hBN sheets |
| Screening | same number of words (239,764,394) and same lowest energy as the reference GPU run |
| Automatic motif library | from the 74 graphene source structures: 73 motifs and the one private motif with the same ids, rules, histories and bond graphs as the hand-checked library; in the structure of D46 two reconstructions have grown into each other. Both libraries build and read back 514 of 517 low-energy words |
| Alphabet analysis | same structures, abstentions and motifs as the hBN pilot: 4,000 relaxed pores, four potentials |
| Letters | with `0` included, every parent pore has its own word: 8,785 pores and words at V13, the known number of polyiamonds without holes (OEIS A070765); also on the kagome and biphenylene nets up to V8 |
| Estimator | reproduces the reference model's energies on 8,104 words within 0.00001 eV |
| Fine-tuning split | same assignment as the reference for 6,037 DFT trajectories |
| Aperture, free energy | same values as the reference analysis for 1,417 DFT structures |
| Baseline searches | same energies, step by step, as the reference scripts for all six methods |
| Graphene builder | 514 of 517 low-energy words (V3-V15) and 199 of 200 random words (V <= 8) read back correctly before relaxation |
| O-decorated graphene reader | same word as the pilot reader on 1,516 structures |
| 1H-MoS2 reader | same word on 5,951 of 5,975 relaxed pores; the others differ in the sign of a directed new motif, which a mirror-image test settles in favour of this reader |

What each material supports today:

| Material | Read | Enumerate | Build | Full search |
|---|---|---|---|---|
| Graphene | yes | yes | yes | yes |
| hBN | yes | parent pores; motifs once an alphabet is learned | parent pores; motifs that have a template | parent pores |
| Graphene + O/H | yes | - | - | - |
| 1H-MoS2 | yes | - | - | - |

Rims that pass an atom twice are read, but the search and the motif learning
leave them out by default. Words with the motif S14 read correctly only after
relaxation.

## Licence

MIT.
