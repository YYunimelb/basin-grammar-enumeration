"""Words -> 3D structures (honeycomb lattices).

A word is built in three steps:

1. **Parent.**  Expand the word to its parent word and walk the parent rim on
   the lattice (each rim atom turns the walk by +60 deg if it keeps three
   bonds, -60 deg if it keeps two).  Atoms inside the closed walk are removed
   from a pristine periodic sheet.
2. **Motifs.**  Find a derivation parent -> ... -> word and replay it on the
   atoms: for each motif, its template Base path is aligned onto the matching
   rim atoms (rigid fit), those rim atoms take the template positions, and the
   template's added atoms are inserted.
3. **Tidy (optional).**  A short bond-length / clash clean-up moves atoms near
   the pore.  This is not a relaxation; relax with an interatomic potential
   or DFT afterwards.

The result is read back with :func:`basingrammar.encode.encode`; ``status`` is
``"built"`` only if the structure reads as the requested word.

Example::

    from basingrammar.materials import graphene as g
    from basingrammar.build import build
    res = build("1 1 2 +D28 1 1 2 1 2 1 2", g.PROFILE, g.load_library())
    res.atoms.write("POSCAR")
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Sequence

import numpy as np

from . import word as W
from .motif import Motif, MotifLibrary
from .parents import Lattice, pristine
from .profile import MaterialProfile

Anchor = tuple  # ("A", atom) or ("B", atom, atom)


class BuildError(ValueError):
    pass


@dataclass
class Built:
    status: str                      # "built" or "mismatch"
    atoms: object                    # ase.Atoms
    word: W.Word
    parent: W.Word
    derivation: tuple[str, ...]      # motif ids in application order
    read_back: W.Word | None = None
    info: dict = field(default_factory=dict)


# --------------------------------------------------------------------- words
def derivation(word: Sequence[W.Token], library: MotifLibrary) -> list[tuple[Motif, W.Word]]:
    """One sequence of motif applications from the parent word to ``word``.

    Returns ``[(motif, word_after), ...]``; empty for a parent word.
    """
    target = W.canonical(tuple(tuple(t) for t in word))

    @lru_cache(maxsize=None)
    def search(child: W.Word):
        if W.is_parent_word(child):
            return ()
        options = set()
        for image in W.dihedral_images(child):
            for i, t in enumerate(image):
                if t[0] == W.PARENT:
                    continue
                parent = W.canonical(image[:i] + library.token_base(t) + image[i + 1:])
                options.add((sum(x[0] != W.PARENT for x in parent), parent, library.motif_of(t).id))
        for _, parent, mid in sorted(options):
            prior = search(parent)
            if prior is not None:
                return prior + ((library.by_id[mid], child),)
        return None

    path = search(target)
    if path is None:
        raise BuildError("word has no derivation from a parent word")
    return list(path)


# --------------------------------------------------------------------- tape
@dataclass(frozen=True)
class _Unit:
    token: W.Token
    raw: tuple[int, ...]
    anchors: tuple[Anchor, ...]


def _rev_anchor(a: Anchor) -> Anchor:
    return a if a[0] == "A" else ("B", a[2], a[1])


def _reflect(units: Sequence[_Unit]) -> tuple[_Unit, ...]:
    return tuple(_Unit(W.mirror_token(u.token), u.raw[::-1], tuple(_rev_anchor(a) for a in reversed(u.anchors)))
                 for u in reversed(units))


def _path_anchors(atoms: Sequence[int], tokens: Sequence[int], letters: frozenset[int]) -> tuple[Anchor, ...]:
    """Anchor each path token: a letter on an atom, a ring size on a bond."""
    if tokens[0] not in letters:
        raise BuildError("a path must start with a letter")
    i, out, prev = 0, [("A", atoms[0])], tokens[0]
    for t in tokens[1:]:
        if t not in letters:
            out.append(("B", atoms[i], atoms[i + 1]))
            i += 1
        else:
            if prev in letters:
                i += 1
            out.append(("A", atoms[i]))
        prev = t
    if i != len(atoms) - 1:
        raise BuildError("path tokens do not cover the path atoms")
    return tuple(out)


def _rim_atoms(units: Sequence[_Unit]) -> list[int]:
    out: list[int] = []
    for u in units:
        for a in u.anchors:
            for x in a[1:]:
                if not out or out[-1] != x:
                    out.append(x)
    if len(out) > 1 and out[0] == out[-1]:
        out.pop()
    return out


# --------------------------------------------------------------------- geometry
def _kabsch(src: np.ndarray, dst: np.ndarray):
    sc, dc = src.mean(0), dst.mean(0)
    u, _, vt = np.linalg.svd((src - sc).T @ (dst - dc))
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    return lambda p: (np.asarray(p) - sc) @ r + dc


def _frame(e0, e1, side):
    x = e1 - e0
    x /= np.linalg.norm(x)
    y = side - 0.5 * (e0 + e1)
    y -= y.dot(x) * x
    if np.linalg.norm(y) < 1e-8:
        raise BuildError("cannot tell the pore side of a two-atom Base")
    y /= np.linalg.norm(y)
    return e0, np.column_stack([x, y, np.cross(x, y)])


def _endpoint_fit(src_e, src_side, dst_e, dst_side):
    so, sb = _frame(src_e[0], src_e[1], src_side)
    do, db = _frame(dst_e[0], dst_e[1], dst_side)
    scale = np.linalg.norm(dst_e[1] - dst_e[0]) / np.linalg.norm(src_e[1] - src_e[0])
    rot = db @ sb.T
    return lambda p: do + scale * ((np.asarray(p) - so) @ rot.T)


def _inside(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    x, y = points[:, 0], points[:, 1]
    inside = np.zeros(len(points), bool)
    for (x1, y1), (x2, y2) in zip(polygon, np.roll(polygon, -1, axis=0)):
        cross = (y1 > y) != (y2 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xc = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        inside ^= cross & (x < xc)
    return inside


# --------------------------------------------------------------------- parent
def _coordination_of_letter(profile: MaterialProfile) -> dict[int, tuple[int, str | None]]:
    out = {}
    for key, letter in profile.letter_by_coordination.items():
        if isinstance(key, tuple):
            out[int(letter)] = (int(key[1]), key[0])
        else:
            out.setdefault(int(letter), (int(key), None))
    return out


def _parent_sheet(parent: W.Word, lattice: Lattice, profile: MaterialProfile, repeat: int | None):
    """Pristine sheet with the parent pore carved; rim atom ids in walk order."""
    info = _coordination_of_letter(profile)
    letters = [t[1] for t in parent]
    turns = {3: 1, 2: -1, 1: -3}
    if sum(turns[info[x][0]] for x in letters) != 6:
        raise BuildError("parent rim does not close on a honeycomb lattice")
    dirs = [(np.cos(k * np.pi / 3), np.sin(k * np.pi / 3)) for k in range(6)]
    b = lattice.bond_length
    pts, p, heading = [], np.zeros(2), 0
    for i in range(len(letters)):
        pts.append(p.copy())
        p = p + b * np.asarray(dirs[heading % 6])
        heading += turns[info[letters[(i + 1) % len(letters)]][0]]
    walk = np.asarray(pts)
    if np.linalg.norm(p) > 1e-6:
        raise BuildError("parent rim walk does not close")
    size = float(np.ptp(walk, axis=0).max())
    a = float(np.linalg.norm(lattice.vectors[0]))
    if repeat is None:
        repeat = max(8, int(np.ceil((size + 18.0) / (a * np.sqrt(3) / 2))))
    sheet = pristine(lattice, repeat=repeat)
    pos = sheet.positions[:, :2]
    sym = sheet.get_chemical_symbols()
    centre = 0.5 * (sheet.cell[0, :2] + sheet.cell[1, :2])
    unique, first = np.unique(np.round(walk, 6), axis=0, return_index=True)
    walk_u = walk[np.sort(first)]
    order = {tuple(np.round(w, 6)): k for k, w in enumerate(walk_u)}
    walk_ids_local = [order[tuple(np.round(w, 6))] for w in walk]
    for anchor in np.argsort(np.linalg.norm(pos - centre, axis=1))[:12]:
        for nb in np.flatnonzero(np.abs(np.linalg.norm(pos - pos[anchor], axis=1) - b) < 1e-3):
            bond = pos[nb] - pos[anchor]
            th = np.arctan2(bond[1], bond[0]) - np.arctan2(*(walk[1] - walk[0])[::-1])
            rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            placed = walk_u @ rot.T + pos[anchor]
            d = np.linalg.norm(placed[:, None] - pos[None], axis=2)
            ids = d.argmin(1)
            if d[np.arange(len(ids)), ids].max() > 1e-3:
                continue
            want = [info[letters[k]][1] for k in range(len(letters))]
            if any(w is not None and sym[ids[walk_ids_local[k]]] != w for k, w in enumerate(want)):
                continue
            rim = [int(ids[k]) for k in walk_ids_local]
            removed = np.flatnonzero(_inside(pos, placed[walk_ids_local]) & ~np.isin(np.arange(len(pos)), rim))
            if len(removed) == 0:
                continue
            return sheet, rim, removed
    raise BuildError("parent rim does not register on the lattice")


def _added_symbols(motif: Motif, profile: MaterialProfile) -> list[str]:
    """Elements of the atoms a motif puts back (template key ``added_symbols``)."""
    n = len(motif.template["added_xyz"])
    given = motif.template.get("added_symbols")
    if given is None:
        if n and len(profile.elements) > 1:
            raise BuildError(f"template of {motif.id} must list added_symbols: {profile.name} has several elements")
        return [profile.elements[0]] * n
    if len(given) != n or not set(given) <= set(profile.elements):
        raise BuildError(f"template of {motif.id} has wrong added_symbols")
    return list(given)


# --------------------------------------------------------------------- main
def build(word, profile: MaterialProfile, library: MotifLibrary, lattice: Lattice | None = None, *,
          repeat: int | None = None, tidy: bool = True, check: bool = True) -> Built:
    """Build an unrelaxed periodic structure for ``word`` (text or tokens)."""
    from ase import Atoms
    from .parents import default_lattice

    target = W.parse(word) if isinstance(word, str) else W.canonical(tuple(tuple(t) for t in word))
    lattice = lattice or default_lattice(profile)
    letters = frozenset(int(v) for v in profile.letter_by_coordination.values())
    parent = library.expand_to_root(target)
    steps = derivation(target, library)

    sheet, rim, removed = _parent_sheet(parent, lattice, profile, repeat)
    pos = sheet.positions.copy()
    sym = list(sheet.get_chemical_symbols())
    units = tuple(_Unit(t, (t[1],), (("A", a),)) for t, a in zip(parent, rim))
    if W.canonical(tuple(u.token for u in units)) != parent:
        raise BuildError("parent tape mismatch")
    extra_bonds: set[tuple[int, int]] = set()
    moved: set[int] = set(rim)

    for motif, child in steps:
        t = motif.template
        if t is None:
            raise BuildError(f"motif {motif.id} has no atomic template")
        done = False
        for tape in (units, _reflect(units)):
            for orientation, base_w, out_w in motif.variants():
                for s in range(len(tape)):
                    rot = tape[s:] + tape[:s]
                    if tuple(u.token for u in rot[: len(base_w)]) != base_w:
                        continue
                    rest = rot[len(base_w):]
                    if W.canonical(out_w + tuple(u.token for u in rest)) != child:
                        continue
                    consumed = rot[: len(base_w)]
                    raw = tuple(x for u in consumed for x in u.raw)
                    anchors = tuple(a for u in consumed for a in u.anchors)
                    rev = orientation < 0
                    want = motif.base[::-1] if rev else motif.base
                    if raw != want:
                        if raw == (motif.base if rev else motif.base[::-1]):
                            rev = not rev
                        else:
                            continue
                    # a palindromic Base can be read either way: keep the better fit
                    revs = (rev, not rev) if motif.base == motif.base[::-1] else (rev,)
                    nb = len(t["base_xyz"])
                    src = np.asarray(t["base_xyz"], float)
                    add = np.asarray(t["added_xyz"], float).reshape(-1, 3)
                    src_anchors = _path_anchors(list(range(nb)), motif.base, letters)
                    best = None
                    for r_ in revs:
                        anc = tuple(_rev_anchor(a) for a in reversed(anchors)) if r_ else anchors
                        mapping: dict[int, int] = {}
                        for sa, ta in zip(src_anchors, anc):
                            if sa[0] != ta[0]:
                                raise BuildError("anchor kinds differ")
                            for x, y in zip(sa[1:], ta[1:]):
                                if mapping.setdefault(x, y) != y:
                                    raise BuildError("inconsistent Base mapping")
                        path_ = [mapping[i] for i in range(nb)]
                        if nb >= 3:
                            f_ = _kabsch(src, pos[path_])
                        else:
                            f_ = _endpoint_fit(src, add.mean(0), pos[path_], pos[_rim_atoms(units)].mean(0))
                        err = float(np.sum((f_(src) - pos[path_]) ** 2))
                        if best is None or err < best[0] - 1e-9:
                            best = (err, r_, path_, f_)
                    _, rev, path, f = best
                    pos[path] = f(src)
                    new_ids = list(range(len(pos), len(pos) + len(add)))
                    if len(add):
                        pos = np.vstack([pos, f(add)])
                        sym += _added_symbols(motif, profile)
                    local = {i: path[i] for i in range(nb)}
                    local.update({nb + k: new_ids[k] for k in range(len(add))})
                    extra_bonds |= {tuple(sorted((local[i], local[j]))) for i, j in t["bonds"]}
                    moved |= set(path) | set(new_ids)
                    run = [local[i] for i in t["run"]]
                    rec_anchors = _path_anchors(run, motif.recon, letters)
                    rec_raw = motif.recon
                    if rev:
                        rec_anchors = tuple(_rev_anchor(a) for a in reversed(rec_anchors))
                        rec_raw = rec_raw[::-1]
                    units = (_Unit(out_w[0], rec_raw, rec_anchors),) + rest
                    done = True
                    break
                if done:
                    break
            if done:
                break
        if not done:
            raise BuildError(f"could not place motif {motif.id}")
    if W.canonical(tuple(u.token for u in units)) != target:
        raise BuildError("replay did not reach the word")

    keep = np.setdiff1d(np.arange(len(pos)), removed)

    def make(p):
        a = Atoms([sym[i] for i in keep], positions=p[keep], cell=sheet.cell, pbc=True)
        a.wrap()
        return a

    p0 = sheet.positions
    region = np.flatnonzero(np.linalg.norm(p0[:, :2] - pos[sorted(moved), :2].mean(0), axis=1) < 30.0)
    dd = np.linalg.norm(p0[region][:, None] - p0[region][None], axis=2)
    ii, jj = np.nonzero(np.triu(dd < 1.1 * lattice.bond_length, 1))
    lattice_bonds = {(int(region[i]), int(region[j])) for i, j in zip(ii, jj)}
    candidates = [("tidy", _tidy(pos, removed, moved, extra_bonds | lattice_bonds, bond_length=lattice.bond_length)), ("assembled", pos)] if tidy else [("assembled", pos)]
    res = None
    for label, p in candidates:
        atoms = make(p)
        res = Built("built", atoms, target, parent, tuple(m.id for m, _ in steps),
                    info={"parent_vacancies": int(len(removed)), "atoms": len(atoms), "geometry": label})
        if not check:
            return res
        from .encode import encode
        enc = encode(atoms, profile, library)
        res.read_back = enc.word
        if enc.word == target:
            return res
        res.status = "mismatch"
        res.info["read_back_status"] = enc.status
    return res


def _tidy(pos, removed, moved, template_bonds=(), *, bond_length=1.42, radius=5.0, shift=2.0):
    """Least-squares clean-up near the pore (xy only).

    The intended bond graph is the lattice bonds of the kept atoms plus every
    bond of the pasted templates (short contacts are not taken as bonds): bonds are pulled towards ``bond_length`` (template
    bonds keep their length within 0.92-1.09 times it), non-bonded pairs are
    pushed beyond 1.34 times it, bond angles at three-bonded atoms are pulled towards
    120 deg (others kept within 100-150 deg), and no atom moves more than
    ``shift`` in x or y.
    """
    from scipy.optimize import least_squares

    scale = bond_length / 1.42                 # the limits below were set on graphene
    min_nonbond = 1.90 * scale
    removed = set(int(i) for i in removed)
    alive = np.asarray([i for i in range(len(pos)) if i not in removed])
    mv = np.asarray(sorted(set(moved) - removed))
    centre = pos[mv, :2].mean(0)
    span = np.linalg.norm(pos[mv, :2] - centre, axis=1).max() + radius
    region = alive[np.linalg.norm(pos[alive, :2] - centre, axis=1) < span + 3.0]
    free = region[np.linalg.norm(pos[region, :2] - centre, axis=1) < span]
    d = np.linalg.norm(pos[region][:, None] - pos[region][None], axis=2)
    iu = np.triu_indices(len(region), 1)
    pairs = np.column_stack([region[iu[0]], region[iu[1]]])
    dist = d[iu]
    isfree = np.isin(pairs, free).any(1)
    tb = {tuple(sorted(b)) for b in template_bonds}
    is_t = np.asarray([tuple(p) in tb for p in pairs.tolist()], bool) if len(pairs) else np.zeros(0, bool)
    bonded = is_t & isfree
    bl = pairs[bonded]
    target = np.where(np.isin(bl, mv).any(1), np.clip(dist[bonded], 1.30 * scale, 1.55 * scale), bond_length)
    nb = pairs[~is_t & (dist < 3.0 * scale) & isfree]
    neigh: dict[int, list[int]] = {}
    for i, j in pairs[is_t].tolist():
        neigh.setdefault(i, []).append(j)
        neigh.setdefault(j, []).append(i)
    fset = set(free.tolist())
    ang, ang_t = [], []
    for c, adj in neigh.items():
        if c not in fset and not any(a in fset for a in adj):
            continue
        for x in range(len(adj)):
            for y in range(x + 1, len(adj)):
                u, v = pos[adj[x]] - pos[c], pos[adj[y]] - pos[c]
                cur = np.degrees(np.arccos(np.clip(u.dot(v) / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))
                ang.append((adj[x], c, adj[y]))
                ang_t.append(np.cos(np.radians(120.0 if len(adj) == 3 else np.clip(cur, 100.0, 150.0))))
    ang = np.asarray(ang, int).reshape(-1, 3)
    ang_t = np.asarray(ang_t)
    ref = pos[free, :2].copy()

    def coords(x):
        q = pos.copy()
        q[free, :2] = x.reshape(-1, 2)
        return q

    def resid(x):
        q = coords(x)
        r_b = 5.0 * (np.linalg.norm(q[bl[:, 0]] - q[bl[:, 1]], axis=1) - target)
        r_n = 5.0 * np.maximum(0.0, min_nonbond - np.linalg.norm(q[nb[:, 0]] - q[nb[:, 1]], axis=1))
        u, v = q[ang[:, 0]] - q[ang[:, 1]], q[ang[:, 2]] - q[ang[:, 1]]
        cos = np.einsum("ij,ij->i", u, v) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-12)
        return np.concatenate([r_b, r_n, 0.35 * (cos - ang_t), 0.05 * (x - ref.ravel())])

    x0 = ref.ravel()
    fit = least_squares(resid, x0, bounds=(x0 - shift, x0 + shift), max_nfev=200)
    return coords(fit.x)
