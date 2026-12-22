"""Add atomic templates to the packaged graphene motif library (run once, from the research repo).

A template holds only the local geometry of one motif, taken from a relaxed
structure in which the motif occurs: the Base-path atoms and the added atoms,
in Angstrom relative to the first Base atom, plus their bonds.  No source
paths, energies or other provenance are written.

Usage (research repository root on PYTHONPATH):
    python add_graphene_templates.py LIBRARY.json
"""
import sys
import numpy as np
from basingrammar.motif import MotifLibrary
from scripts.reconstruct_hierarchical_ds_structures import load_hierarchical_atomic_patches

path = sys.argv[1]
lib = MotifLibrary.load(path)
patches = load_hierarchical_atomic_patches()
motifs = []
for m in lib.motifs:
    p = patches[m.id]
    assert (tuple(p.base_tokens), tuple(p.recon_tokens)) == (m.base, m.recon), m.id
    base_ids, patch_ids = list(p.source_base_path_atom_ids), list(p.source_patch_atom_ids)
    assert p.source_endpoint_atom_ids == (base_ids[0], base_ids[-1])
    run_src = [p.source_run_bonds[0][0]] + [b for _, b in p.source_run_bonds]
    local = {a: i for i, a in enumerate(base_ids)}
    local.update({a: len(base_ids) + i for i, a in enumerate(patch_ids)})
    xyz = np.vstack([np.asarray(p.source_base_path_coords), np.asarray(p.source_patch_coords).reshape(-1, 3)])
    bonds = {tuple(sorted((local[a], local[b]))) for a, b in p.source_patch_bonds}
    d = np.linalg.norm(xyz[:, None] - xyz[None], axis=2)
    bonds |= {(i, j) for i in range(len(xyz)) for j in range(i + 1, len(xyz)) if d[i, j] < 1.85}
    template = {
        "base_xyz": np.round(xyz[: len(base_ids)], 4).tolist(),
        "added_xyz": np.round(xyz[len(base_ids):], 4).tolist(),
        "run": [local[a] for a in run_src],
        "bonds": sorted(map(list, bonds)),
    }
    assert len(template["added_xyz"]) == m.added_atoms or not m.public, (m.id, len(template["added_xyz"]), m.added_atoms)
    motifs.append(m.__class__(**{**m.__dict__, "template": template}))
out = MotifLibrary(lib.profile_name, motifs, signed_symmetric=lib.signed_symmetric, metadata=lib.metadata)
out.save(path)
print("templates added:", sum(x.template is not None for x in out.motifs))
