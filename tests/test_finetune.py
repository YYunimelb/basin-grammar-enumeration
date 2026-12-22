import pytest
pytest.importorskip("ase")
from ase import Atoms
from ase.io import read, write
from basingrammar.finetune import split_files, split_trajectories, train_command


def test_split_keeps_trajectories_whole(tmp_path):
    frames = []
    for v in (3, 4):
        for t in range(20):
            for k in range(3):
                a = Atoms("C2", [(0, 0, 0), (1.4, 0, 0.01 * k)])
                a.info.update(case_id=f"V{v}_{t}", vacancy_number=v, source="a" if t % 2 else "b", REF_energy=-1.0 * t)
                frames.append(a)
    write(tmp_path / "all.xyz", frames, format="extxyz")
    n = split_files([tmp_path / "all.xyz"], tmp_path / "d", strata=("vacancy_number", "source"), fraction=0.1, seed=7)
    assert n == {"train": 96, "valid": 12, "test": 12}
    parts = {k: {a.info["case_id"] for a in read(tmp_path / "d" / f"{k}.xyz", ":")} for k in n}
    assert not (parts["train"] & parts["valid"] or parts["train"] & parts["test"] or parts["valid"] & parts["test"])
    assert all(sum(x.startswith(f"V{v}_") for x in parts["test"]) == 2 for v in (3, 4))


def test_split_is_reproducible_and_checked():
    g = {f"t{i}": (1,) for i in range(40)}
    assert split_trajectories(g, seed=1) == split_trajectories(dict(reversed(g.items())), seed=1) != split_trajectories(g, seed=2)
    with pytest.raises(ValueError):
        split_trajectories({"a": (1,), "b": (1,)})


def test_train_command():
    c = train_command("d", "o", purpose="energy", seed=3, extra=["--lr", "0.01"])
    assert c[c.index("--energy_weight") + 1] == "5.0" and c[c.index("--forces_weight") + 1] == "1.0"
    assert c[c.index("--train_file") + 1] == "d/train.xyz" and c[-2:] == ["--lr", "0.01"]
