import numpy as np
import pytest
torch = pytest.importorskip("torch")
from basingrammar.enumerate import enumerate_words
from basingrammar.estimator import CircularCNN, Estimator, Vocabulary, WordGlobals
from basingrammar.fastenum import available
from basingrammar.materials import graphene as g
from basingrammar.parents import enumerate_parents, honeycomb
from basingrammar.screen import merge, screen

pytestmark = pytest.mark.skipif(not available(), reason="no C compiler")
LIB = g.load_library()
PARENTS = enumerate_parents(honeycomb(), g.PROFILE, 7)
ALL = list(enumerate_words(PARENTS, LIB))


def estimator(words, with_globals):
    torch.manual_seed(1)
    v = Vocabulary.from_words(words)
    glob = WordGlobals.from_library(LIB, g.PROFILE) if with_globals else None
    m = CircularCNN(len(v.tokens), v.mirror_map(), 16, 3 if with_globals else 0)
    return Estimator(v, m, 1.0, 5.0, {}, glob, *((np.zeros(3), np.ones(3)) if with_globals else (None, None)))


@pytest.mark.parametrize("with_globals,workers", [(True, 0), (False, 0), (True, 2)])
def test_matches_scoring_word_by_word(with_globals, workers):
    est = estimator([e.word for e in ALL], with_globals)
    r = screen(PARENTS, LIB, g.PROFILE, est, window=0.5, effective_v=(3, 4), device="cpu", batch_size=500, workers=workers)
    for v in (3, 4):
        words = [e for e in ALL if e.effective_v == v]
        p = est.predict([e.word for e in words])
        assert r.counts[v] == len(words) and r.lowest[v] == pytest.approx(p.min(), abs=1e-5)
        margin = np.abs(p - p.min() - 0.5) > 1e-4
        got = {c.word: c for c in r.kept[v]}
        for e, x, sure in zip(words, p, margin):
            if sure:
                assert (e.word in got) == (x <= p.min() + 0.5)
            if e.word in got:
                assert got[e.word].estimate == pytest.approx(x, abs=1e-4)
                assert got[e.word].parent == e.parent and got[e.word].parent_v == e.parent_v
    assert r.unknown == 0


def test_parts_merge_to_the_whole():
    est = estimator([e.word for e in ALL], True)
    whole = screen(PARENTS, LIB, g.PROFILE, est, device="cpu")
    parts = merge(screen(PARENTS, LIB, g.PROFILE, est, device="cpu", part=(i, 3)) for i in range(3))
    assert parts.counts == whole.counts
    assert {v: [c.word for c in x] for v, x in parts.kept.items()} == {v: [c.word for c in x] for v, x in whole.kept.items()}


def test_motifs_the_estimator_never_saw_are_left_out():
    r = screen({4: PARENTS[4]}, LIB, g.PROFILE, estimator([e.word for e in ALL if e.n_motifs == 0], True), device="cpu")
    assert r.scored == 3 and r.unknown == 0 and set(r.left_out) == {m.id for m in LIB}


def test_leaving_motifs_out_loses_no_scorable_word():
    known = [e.word for e in ALL if e.n_motifs and len({t[:2] for t in e.word}) <= 3][::7][:12]
    est = estimator(known, True)
    tokens = set(est.vocab.tokens)
    r = screen(PARENTS, LIB, g.PROFILE, est, window=1e9, device="cpu")
    assert r.left_out
    want = {e.word for e in ALL if all(t in tokens for t in e.word)}
    assert {c.word for x in r.kept.values() for c in x} == want
