"""Command line: ``bge -V 6 --calculator mymodule:make_calculator -o out``."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys

from .search import search, write


def _factory(text: str):
    """``module:function`` (called without arguments) -> ASE calculator."""
    module, _, name = text.partition(":")
    if not module or not name:
        raise SystemExit("--calculator must look like module:function")
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    return getattr(importlib.import_module(module), name)()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="bge", description="Basin Grammar Enumeration: search low-energy graphene pores of one size.")
    p.add_argument("-V", "--size", type=int, required=True, help="number of missing atoms")
    p.add_argument("-o", "--out", required=True, help="output directory")
    p.add_argument("--calculator", help="module:function returning an ASE calculator; without it, structures are only built")
    p.add_argument("--estimator", help="trained estimator file (.pt)")
    p.add_argument("--window", type=float, help="keep words within this many eV of the lowest estimate")
    p.add_argument("--max-words", type=int, help="relax at most this many words")
    p.add_argument("--max-parent", type=int, help="largest parent pore (default: size + 6)")
    p.add_argument("--max-motifs", type=int, default=3)
    p.add_argument("--all-rims", action="store_true", help="also search rims with dangling atoms (letter 0) and chains")
    p.add_argument("--repeat", type=int, help="supercell repeat (default: chosen from the pores)")
    p.add_argument("--fmax", type=float, default=0.05)
    p.add_argument("--steps", type=int, default=500)
    a = p.parse_args(argv)
    if a.estimator is None and (a.window is not None or a.max_words is not None):
        p.error("--window and --max-words need --estimator")

    from .materials import graphene
    est = None
    if a.estimator:
        from .estimator import Estimator
        est = Estimator.load(a.estimator)
    result = search(graphene.PROFILE, graphene.load_library(), a.size,
                    calculator=_factory(a.calculator) if a.calculator else None, estimator=est,
                    window=a.window, max_words=a.max_words, max_parent_v=a.max_parent, max_motifs=a.max_motifs,
                    repeat=a.repeat, simple_rims=not a.all_rims, fmax=a.fmax, steps=a.steps,
                    progress=lambda c: print(c.status, "" if c.energy is None else f"{c.energy:.4f}", flush=True))
    write(result, a.out, graphene.PROFILE)
    print(json.dumps(result.summary(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
