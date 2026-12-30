"""Learn the motif alphabet from sampled structures.

Every reconstructed run on a pore rim is one observed Base -> Recon rule.
Collecting these rules over a set of relaxed structures (for example from a
random-start search with several interatomic potentials) gives the motif
alphabet of a material.  :func:`saturation` reports how the number of distinct
rules grows with the number of structures; a flat curve means the alphabet is
complete for that sampling and energy window.

This module only lists *rules*.  :mod:`basingrammar.build_library` turns the
same structures into a full :class:`~basingrammar.motif.MotifLibrary` that can
enumerate and build.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from .boundary import TopologyError, extract_run, framework_graph, pore_topology, reconstructed_runs
from .graph import Sheet
from .profile import MaterialProfile

Rule = tuple[tuple[int, ...], tuple[int, ...]]


@dataclass
class RuleObservation:
    rules: tuple[Rule, ...] = ()
    status: str = "ok"
    detail: str | None = None


def observe(structure: Any, profile: MaterialProfile) -> RuleObservation:
    """All Base -> Recon rules on one structure's pore rim.  Rims that pass an
    atom twice (dangling atoms, chains) are not used for learning."""
    try:
        sheet = structure if isinstance(structure, Sheet) else Sheet.from_ase(structure)
        topo = pore_topology(sheet, framework_graph(sheet, profile), profile, simple_rim=True)
        rules = tuple(extract_run(sheet, topo, tuple(r), profile).key for r in reconstructed_runs(topo.ring_sizes, profile))
        return RuleObservation(rules)
    except (TopologyError, ValueError, KeyError) as exc:
        return RuleObservation(status="unreadable", detail=str(exc))


@dataclass
class Alphabet:
    counts: Counter = field(default_factory=Counter)
    first_seen: dict[Rule, int] = field(default_factory=dict)
    n_structures: int = 0
    n_unreadable: int = 0

    def add(self, obs: RuleObservation) -> None:
        self.n_structures += 1
        if obs.status != "ok":
            self.n_unreadable += 1
            return
        for rule in obs.rules:
            self.counts[rule] += 1
            self.first_seen.setdefault(rule, self.n_structures)

    def curve(self) -> list[tuple[int, int]]:
        """(structures seen, distinct rules) at every point the count grew."""
        steps = sorted(self.first_seen.values())
        return [(n, i + 1) for i, n in enumerate(steps)]


def saturation(structures: Iterable[Any], profile: MaterialProfile) -> Alphabet:
    """Accumulate the rule alphabet over structures in the given order."""
    alphabet = Alphabet()
    for s in structures:
        alphabet.add(observe(s, profile))
    return alphabet


def rule_display(rule: Rule) -> str:
    base, recon = rule
    return "-".join(map(str, base)) + " -> " + "-".join(map(str, recon))
