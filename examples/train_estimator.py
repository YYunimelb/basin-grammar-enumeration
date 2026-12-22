"""Train the sequence estimator and use it to screen all words of one pore size.

Energies here come from a made-up rule, so the script needs no data.  For real
work read your own table: one word and one relaxed energy per line.  About a
minute on a laptop.  Needs torch and a C compiler.
"""
import numpy as np

from basingrammar.enumerate import enumerate_words
from basingrammar.estimator import Estimator
from basingrammar.materials import graphene as g
from basingrammar.parents import enumerate_parents, honeycomb
from basingrammar.screen import screen


def toy_energy(word):
    """Formation energy (eV): 2 per dangling bond, plus a cost for each motif."""
    return sum({0: 2.0 if t[1] == 2 else 0.0}.get(t[0], 1.0 + 0.05 * t[1]) for t in word)


if __name__ == "__main__":
    library = g.load_library()
    parents = enumerate_parents(honeycomb(), g.PROFILE, 8)
    pool = [e.word for e in enumerate_words({v: p for v, p in parents.items() if v <= 7}, library)]
    pick = np.random.default_rng(0).permutation(len(pool))[:5000]
    words = [pool[i] for i in pick]
    energy = np.array([toy_energy(w) for w in words])

    # With real data, keep each pore and its close relatives on one side of the split.
    est = Estimator.fit(words[:4000], energy[:4000], words[4000:], energy[4000:],
                        channels=32, epochs=20, library=library, profile=g.PROFILE)
    print(f"validation error: {np.abs(est.predict(words[4000:]) - energy[4000:]).mean():.3f} eV")
    est.save("estimator.pt")

    result = screen(parents, library, g.PROFILE, est, effective_v=[5], window=1.0)
    print(f"{result.scored} words scored, {len(result.kept[5])} within 1 eV; lowest:")
    for c in result.kept[5][:5]:
        print(f"  {c.estimate:6.2f} eV  {" ".join(map(str, c.word))}")
