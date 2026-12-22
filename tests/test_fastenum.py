import pytest
from basingrammar import word as W
from basingrammar.enumerate import closure
from basingrammar.fastenum import FastEnumerator, available, token_info, turns
from basingrammar.materials import graphene as g
from basingrammar.parents import enumerate_parents, honeycomb

pytestmark = pytest.mark.skipif(not available(), reason="no C compiler")
LIB = g.load_library()
PARENTS = enumerate_parents(honeycomb(), g.PROFILE, 7)


def tokens(letters):
    return tuple((W.PARENT, x, 0) for x in letters)


@pytest.mark.parametrize("max_motifs,keep", [(3, 1), (2, 1), (3, 4)])
def test_same_words_as_python(max_motifs, keep):
    fast = FastEnumerator(LIB, (1, 2), max_motifs=max_motifs)
    for v, words in PARENTS.items():
        if v < keep:
            continue
        for p in words:
            want = {(e.word, e.added_atoms) for e in closure(tokens(p), v, LIB, max_motifs=max_motifs, min_effective_v=keep)}
            block = fast(tokens(p), v - keep)
            got = list(zip(fast.words(block), block.added.tolist()))
            assert len(got) == len(want) and set(got) == want


def test_rim_length_added_atoms_and_area():
    fast, info = FastEnumerator(LIB, (1, 2), turn=turns(g.PROFILE)), token_info(LIB, (1, 2))
    for v in (1, 5, 7):
        for p in PARENTS[v]:
            block = fast(tokens(p), v - 1)
            assert set(block.rim_length.tolist()) == {len(p)}
            assert len(set(block.area2.tolist())) == 1 and block.area2[0] > 0
            for w, added in zip(fast.words(block), block.added):
                assert sum(info[t].added for t in w) == added
