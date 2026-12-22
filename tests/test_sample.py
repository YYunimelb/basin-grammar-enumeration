import numpy as np
import pytest
pytest.importorskip("ase")
pytest.importorskip("scipy")
from basingrammar.build import build
from basingrammar.materials import graphene as g
from basingrammar.parents import honeycomb, pristine
from basingrammar.sample import Sample, alphabet, load_samples, make_starts, relax_starts, unphysical

LIB = g.load_library()


def pore(text):
    return build(text, g.PROFILE, LIB, repeat=9).atoms


def test_starts_continue_a_series():
    sheet = pristine(honeycomb(), repeat=8)
    a = make_starts(sheet, [4], 3)
    b = make_starts(sheet, [4], 1, first=2)
    assert len(a) == 6 and len({s.tag for s in a}) == 6
    same = next(s for s in a if s.tag == b[0].tag)
    assert np.array_equal(same.atoms.positions, b[0].atoms.positions)


def test_relax_resumes_and_records_failures(tmp_path):
    starts = make_starts(pristine(honeycomb(), repeat=8), [4], 1)
    calls = []

    def relax(atoms):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("diverged")
        return pore("1 1 1 2 1 1 2 1 1 2 1 1 1 2 1 2"), -1.0

    first = relax_starts(starts, {"p": relax}, out=tmp_path)
    assert [s.status for s in first] == ["ok", "failed"]
    again = relax_starts(starts, {"p": relax}, out=tmp_path)
    assert len(calls) == 2 and [s.status for s in again] == ["ok", "failed"]
    assert len(load_samples(tmp_path)) == 2


def test_alphabet_window_and_curve():
    texts = ["1 1 1 2 1 1 2 1 2 1 1 1 S04 1 2", "1 1 2 1 1 2 1 1 S06", "1 1 1 2 1 1 -D19 1 2"]
    s = [Sample(f"s{i}", 3, "low", i, "p", "ok", e, pore(t)) for i, (t, e) in enumerate(zip(texts, (0.0, 1.0, 9.0)))]
    r = alphabet(s, g.PROFILE, window=3.0)
    assert set(r.counts) == {m.rule_key for m in LIB if m.id in ("S04", "S06")}
    assert r.curve == [(1, 1), (2, 2), (3, 2)] and r.new_after(2) == 0


def test_unphysical():
    a = pristine(honeycomb(), repeat=5)
    assert unphysical(a) is None
    a.positions[0] = a.positions[1] + [0.5, 0, 0]
    assert unphysical(a) == "atoms too close"
