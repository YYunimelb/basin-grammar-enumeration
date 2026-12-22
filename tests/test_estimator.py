import numpy as np
import pytest
torch = pytest.importorskip("torch")
from basingrammar import word as W
from basingrammar.enumerate import enumerate_words
from basingrammar.estimator import Estimator, WordGlobals, pore_area2
from basingrammar.fastenum import FastEnumerator, available, turns
from basingrammar.materials import graphene as g
from basingrammar.parents import enumerate_parents, honeycomb

LIB = g.load_library()
WORDS = [e.word for e in enumerate_words(enumerate_parents(honeycomb(), g.PROFILE, 6), LIB)]
ENERGY = np.array([len(w) + 2.0 * sum(t[0] != 0 for t in w) for w in WORDS], float)


@pytest.mark.parametrize("extra", [{}, {"library": LIB, "profile": g.PROFILE}])
def test_fit_predict_save(tmp_path, extra):
    torch.set_num_threads(2)
    est = Estimator.fit(WORDS[:900], ENERGY[:900], WORDS[900:1200], ENERGY[900:1200], channels=16, epochs=25, batch_size=64, **extra)
    p = est.predict(WORDS[1200:])
    assert np.abs(p - ENERGY[1200:]).mean() < 0.5 * np.abs(ENERGY[1200:] - ENERGY[:900].mean()).mean()
    turned = [W.mirror(w)[2:] + W.mirror(w)[:2] for w in WORDS[1200:]]
    assert np.allclose(est.predict(turned), p, atol=1e-3)
    est.save(tmp_path / "m.pt")
    assert np.allclose(Estimator.load(tmp_path / "m.pt").predict(WORDS[1200:]), p, atol=1e-5)


@pytest.mark.skipif(not available(), reason="no C compiler")
def test_whole_word_inputs_match_the_c_enumerator():
    from basingrammar.estimator import global_features
    fast = FastEnumerator(LIB, (1, 2), turn=turns(g.PROFILE))
    glob = WordGlobals.from_library(LIB, g.PROFILE)
    parent = next(iter(enumerate_parents(honeycomb(), g.PROFILE, 7)[7]))
    b = fast(tuple((0, x, 0) for x in parent), 6)
    assert np.allclose(glob(fast.words(b)), global_features(b.rim_length, b.added, b.area2))
