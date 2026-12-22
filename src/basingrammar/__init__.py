"""BGE (Basin Grammar Enumeration): search low-energy pores in 2D materials.

The whole search: ``basingrammar.search`` (command line: ``bge``).

Core (material-independent):
  profile   - MaterialProfile: every material-specific assumption
  graph     - periodic bond graph and planar faces
  boundary  - pore rim, isolated-ring rule, Base -> Recon extraction
  word      - cyclic words and their canonical form
  motif     - motifs (rim rewrites) and motif libraries
  encode    - atomic structure -> canonical word

Material cases live in ``basingrammar.materials`` (graphene is the reference).
"""
from .profile import MaterialProfile
from .motif import Motif, MotifLibrary
from .encode import encode, Encoding
from . import word

__version__ = "0.1.0.dev0"
__all__ = ["MaterialProfile", "Motif", "MotifLibrary", "encode", "Encoding", "word"]
