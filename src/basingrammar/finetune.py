"""Fine-tune a MACE foundation model on DFT relaxation trajectories.

Neighbouring frames of one relaxation are nearly identical, so whole
trajectories, not frames, are divided between training, validation and test::

    split_files(["dft.xyz"], "data", trajectory="case_id", strata=("vacancy_number", "source"))
    subprocess.run(train_command("data", "run_relax", purpose="relax", seed=1), check=True)
    subprocess.run(train_command("data", "run_energy", purpose="energy", seed=1), check=True)
    relax = mace_relaxer("run_relax/models/bge_relax_seed1.model")

Two models are trained from the same data.  The ``relax`` model weights forces
10:1 and is used to relax structures; the ``energy`` model weights energies 5:1
and is used to rank the relaxed ones.

Input files are extended XYZ with energies in ``REF_energy`` and forces in
``REF_forces``.  Training and :func:`mace_relaxer` need the package
``mace-torch``; splitting needs only ASE.
"""

from __future__ import annotations

import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence

WEIGHTS = {"relax": (1.0, 10.0), "energy": (5.0, 1.0)}     # energy weight, force weight


def _frames(path: Path) -> Iterator[list[str]]:
    with open(path, encoding="utf-8") as fh:
        for first in fh:
            if not first.strip():
                continue
            lines = [first] + [fh.readline() for _ in range(int(first) + 1)]
            if not lines[-1]:
                raise ValueError(f"{path} ends in the middle of a frame")
            yield lines


def _quotas(counts: Mapping, target: int) -> dict:
    """Divide ``target`` over groups in proportion to their size (largest remainder)."""
    total = sum(counts.values())
    raw = {k: target * n / total for k, n in counts.items()}
    out = {k: min(counts[k], int(raw[k])) for k in counts}
    for k in sorted(counts, key=lambda k: (raw[k] - int(raw[k]), counts[k], k), reverse=True):
        if sum(out.values()) < target and out[k] < counts[k]:
            out[k] += 1
    return out


def split_trajectories(groups: Mapping[str, Sequence], *, fraction: float = 0.05, seed: int = 0) -> dict[str, str]:
    """``trajectory -> "train" | "valid" | "test"``.

    ``groups`` maps each trajectory to its strata, for example (pore size, data
    source).  Every value of the first stratum gives ``fraction`` of its
    trajectories (at least one) to test and to validation, shared over the
    remaining strata in proportion.  The result depends only on the names and
    the seed.
    """
    def order(label, name):
        return hashlib.sha256(f"{seed}:{label}:{name}".encode()).hexdigest()

    by_first: dict = defaultdict(lambda: defaultdict(list))
    for name, strata in groups.items():
        strata = tuple(strata) or ("",)
        by_first[strata[0]][strata[1:]].append(name)
    out = {name: "train" for name in groups}
    for first, members in by_first.items():
        n = sum(map(len, members.values()))
        if n < 3:
            raise ValueError(f"group {first!r} has {n} trajectories; at least 3 are needed for a split")
        target = max(1, round(n * fraction))
        for label in ("test", "valid"):
            left = {k: sorted((x for x in v if out[x] == "train"), key=lambda x: order(label, x)) for k, v in members.items()}
            for k, q in _quotas({k: len(v) for k, v in left.items()}, target).items():
                for x in left[k][:q]:
                    out[x] = label
    return out


def split_files(files: Iterable[str | Path], out: str | Path, *, trajectory: str = "case_id", strata: Sequence[str] = (),
                fraction: float = 0.05, seed: int = 0) -> Counter:
    """Write ``train.xyz``, ``valid.xyz`` and ``test.xyz``; frames are copied
    unchanged.  ``trajectory`` and ``strata`` name keys of the frame headers.
    Returns the number of frames in each file."""
    from ase.io.extxyz import key_val_str_to_dict

    files, out = [Path(f) for f in files], Path(out)
    groups: dict[str, tuple] = {}
    for f in files:
        for lines in _frames(f):
            info = key_val_str_to_dict(lines[1])
            name, key = str(info[trajectory]), tuple(info[s] for s in strata)
            if groups.setdefault(name, key) != key:
                raise ValueError(f"trajectory {name} has frames with different {tuple(strata)}")
    part = split_trajectories(groups, fraction=fraction, seed=seed)
    out.mkdir(parents=True, exist_ok=True)
    count: Counter = Counter()
    handles = {k: open(out / f"{k}.xyz", "w", encoding="utf-8") for k in ("train", "valid", "test")}
    try:
        for f in files:
            for lines in _frames(f):
                k = part[str(key_val_str_to_dict(lines[1])[trajectory])]
                handles[k].writelines(lines)
                count[k] += 1
    finally:
        for h in handles.values():
            h.close()
    return count


def train_command(data: str | Path, out: str | Path, *, purpose: str = "relax", seed: int = 0, foundation: str = "small",
                  device: str = "cuda", epochs: int = 60, batch_size: int = 16, lr: float = 0.001, extra: Sequence[str] = ()) -> list[str]:
    """Command line that fine-tunes ``foundation`` on the files of :func:`split_files`.

    The first interaction layers stay frozen (``--freeze 4``) and a single
    output head is trained.  ``extra`` is appended, so it can override any option.
    """
    energy, forces = WEIGHTS[purpose]
    data, out = Path(data), Path(out)
    options = {
        "name": f"bge_{purpose}_seed{seed}", "work_dir": out, "log_dir": out / "logs", "model_dir": out / "models",
        "checkpoints_dir": out / "checkpoints", "results_dir": out / "results",
        "foundation_model": foundation, "foundation_model_elements": True, "multiheads_finetuning": False, "freeze": 4,
        "train_file": data / "train.xyz", "valid_file": data / "valid.xyz", "test_file": data / "test.xyz",
        "energy_key": "REF_energy", "forces_key": "REF_forces", "E0s": "estimated",
        "device": device, "default_dtype": "float32", "loss": "weighted", "energy_weight": energy, "forces_weight": forces,
        "lr": lr, "batch_size": batch_size, "valid_batch_size": batch_size, "max_num_epochs": epochs, "patience": 80,
        "eval_interval": 1, "num_workers": 0, "pin_memory": False, "plot": False, "seed": seed,
    }
    return [sys.executable, "-m", "mace.cli.run_train", *(str(x) for k, v in options.items() for x in (f"--{k}", v)), "--save_cpu", *extra]


def mace_relaxer(model: str | Path, *, energy_model: str | Path | None = None, device: str = "cuda", fmax: float = 0.03, steps: int = 500):
    """``relax(atoms) -> (relaxed_atoms, energy)`` for :mod:`basingrammar.search`
    and :mod:`basingrammar.sample`.  With ``energy_model`` the energy of the
    relaxed structure comes from that second model."""
    from mace.calculators import MACECalculator

    from .search import ase_relaxer

    relax = ase_relaxer(MACECalculator(model_paths=str(model), device=device, default_dtype="float32"), fmax=fmax, steps=steps)
    if energy_model is None:
        return relax
    second = MACECalculator(model_paths=str(energy_model), device=device, default_dtype="float32")

    def both(atoms):
        done, _ = relax(atoms)
        rated = done.copy()
        rated.calc = second
        return done, float(rated.get_potential_energy())

    return both
