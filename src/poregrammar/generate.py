"""SPEFS random initial pores (to sample structures for learning the alphabet).

SPEFS grows a random connected vacancy from a centre atom, then perturbs the
second shell of rim atoms and re-inserts rim atoms at an "edge temperature",
so that relaxation can reach reconstructed rims.  The algorithm is
element-agnostic; it is implemented in the companion package ``nanoporekit``
(``pip install poregrammar[spefs]``), and this module is a thin ASE-facing
wrapper.

Example::

    from ase.io import read
    from poregrammar.generate import spefs_start
    start = spefs_start(read("pristine_sheet.vasp"), n_remove=8, seed=1)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _nk():
    try:
        from nanoporekit.config import PoreGenerationConfig
        from nanoporekit.pore.generator import grow_pore, pick_center_atom_and_shift
        from nanoporekit.pore.perturb import reconstruct_edges_with_insertion
        from nanoporekit.utils.structure import structure_from_cart
    except ImportError as exc:  # pragma: no cover
        raise ImportError("SPEFS generation needs nanoporekit: pip install poregrammar[spefs]") from exc
    return PoreGenerationConfig, grow_pore, pick_center_atom_and_shift, reconstruct_edges_with_insertion, structure_from_cart


@dataclass(frozen=True)
class Regime:
    """Edge temperatures (K): perturbation of the second shell, and re-insertion."""

    secondary_K: float
    insertion_K: float


LOW = Regime(4000.0, 40000.0)
HIGH = Regime(6000.0, 50000.0)


def spefs_start(pristine, n_remove: int, *, regime: Regime = LOW, seed: int | None = None, centre: int | None = None,
                cutoff: float = 1.8, alpha: float = 0.1, max_tries: int = 200):
    """One SPEFS initial structure (ASE Atoms) from a pristine periodic sheet."""
    Config, grow_pore, pick_centre, reconstruct, from_cart = _nk()
    from ase import Atoms

    rng = np.random.default_rng(seed)
    symbols = list(pristine.get_chemical_symbols())
    species = list(dict.fromkeys(symbols))
    struct = from_cart(lattice=pristine.cell.array, cart=pristine.positions, symbols=symbols, species=species,
                       counts=[symbols.count(s) for s in species])
    shifted, default_centre = pick_centre(struct)
    centre = default_centre if centre is None else centre
    cfg = Config(n_remove=n_remove, secondary_edge_temperature_K=regime.secondary_K,
                 insert_edge_temperature_K=regime.insertion_K, n_structures=1)
    for _ in range(max_tries):
        pore = grow_pore(shifted, center_idx=centre, n_remove=n_remove, cutoff=cutoff, alpha=alpha, min_coord=1, rng=rng)
        if len(pore.removed_indices) != n_remove:
            continue
        try:
            r = reconstruct(pore, secondary_max_disp=cfg.secondary_max_disp_effective, insert_max_disp=cfg.insert_max_disp_effective,
                            directions="xy", decay_mode="exp", cutoff_factor=0.8, min_cutoff_factor=0.7, min_coord=1, rng=rng)
        except RuntimeError:
            continue
        return Atoms(symbols=r.symbols, scaled_positions=r.frac, cell=r.lattice, pbc=True)
    raise RuntimeError("no valid SPEFS start after max_tries")
