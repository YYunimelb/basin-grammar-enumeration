"""Build the packaged graphene motif library from the frozen research dictionaries.

Only rewrite rules are kept (Base/Recon tokens, word-level rewrites, added atoms,
dependency depth).  Source-structure paths, energies and calculation provenance
are dropped.

Usage: python convert_graphene_library.py FROZEN.json HIERARCHICAL.json OUT.json
"""
import json, sys
from basingrammar.motif import Motif, MotifLibrary
from basingrammar import word as W

frozen, hier, out = map(str, sys.argv[1:4])
F = json.load(open(frozen)); H = json.load(open(hier))
assert F["status"] == "FROZEN" and F["motif_count"] == 74
assert H["source_frozen_vocabulary_sha256"] == F["frozen_vocabulary_sha256"]
fz = {e["frozen_id"]: e for e in F["entries"]}
tw = lambda xs: tuple(tuple(int(v) for v in t) for t in xs)
motifs = []
for h in H["entries"] + H.get("auxiliary_entries", []):
    fid = h["frozen_id"]; prefix, index = fid[0], int(fid[1:])
    kind = {"S": W.SYMMETRIC, "D": W.DIRECTED, "P": W.PRIVATE}[prefix]
    out_f = tw(h["output_forward"])
    if fid == "S14":  # directional history: sign is part of the token (language v2)
        out_f = ((W.SYMMETRIC, 14, 1),)
    out_r = W.mirror(out_f)
    if fid in fz:
        e = fz[fid]; base, recon = tuple(e["forward"]["base_tokens"]), tuple(e["forward"]["recon_tokens"])
        rb, rr = base[::-1], recon[::-1]
        if (rb, rr) < (base, recon): base, recon = rb, rr
    else:
        base, recon = tuple(h["raw_base_tokens"]), tuple(h["raw_recon_tokens"])
    motifs.append(Motif(fid, kind, index, base, recon, tw(h["base_ds_forward"]), tw(h["base_ds_reverse"]),
                        out_f, out_r, int(h["added_atom_count"]), int(h["dependency_depth"]),
                        public=bool(h.get("reportable", True)) and not bool(h.get("auxiliary", False))))
lib = MotifLibrary("graphene", motifs, signed_symmetric=[14], metadata={
    "description": "74 reconstruction motifs of graphene pores (S01-S21 symmetric, D01-D53 directed) plus one private precursor P01",
    "vocabulary_sha256_of_source": F["frozen_vocabulary_sha256"]})
assert len(lib) == 74
lib.save(out); print("wrote", out, len(lib.motifs), "motifs")
