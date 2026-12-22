"""BGE from start to finish on a small graphene pore: python examples/graphene_search.py"""
from carbon_tersoff import make_calculator

from basingrammar import word as W
from basingrammar.materials import graphene as g
from basingrammar.search import search, write

result = search(g.PROFILE, g.load_library(), v=3, max_parent_v=4, repeat=8, calculator=make_calculator())
print(result.summary())
for b in result.basins:
    print(f"{b.relative_energy:7.3f} eV   {W.display(b.word)}")
write(result, "bge_graphene_v3", g.PROFILE)
