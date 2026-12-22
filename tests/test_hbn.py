import pytest
from basingrammar import word as W
from basingrammar.encode import encode
from basingrammar.motif import MotifLibrary
from basingrammar.materials import hbn
from basingrammar.parents import enumerate_parents, carve


def test_hbn_parents_distinguish_elements():
    p = enumerate_parents(hbn.LATTICE, hbn.PROFILE, 3)
    assert len(p[1]) == 2  # a missing B and a missing N are different pores


@pytest.mark.parametrize("v", [1, 2, 5])
def test_hbn_encoder_reads_carved_parents(v):
    pytest.importorskip("ase")
    empty = MotifLibrary("hBN", [])
    for word, removed, syms in enumerate_parents(hbn.LATTICE, hbn.PROFILE, v, return_shapes=True)[v]:
        enc = encode(carve(hbn.LATTICE, removed, syms, repeat=10), hbn.PROFILE, empty)
        assert enc.status == "accepted", enc.detail
        assert enc.word == W.canonical(tuple((0, x, 0) for x in word))
