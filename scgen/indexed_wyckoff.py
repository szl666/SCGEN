"""Exact random access to large quick-mode Wyckoff lists in primitive settings.

The public enumerator still produces fully materialized lists by default. Here
we retain its per-species rows and count compatible suffixes for each occupancy
of the fixed positions. No candidate sampling or extra cutoff is introduced.
"""

import copy
import operator
from collections import Counter

import numpy as np

from .initial_sco_candidate import _assignment_key, _orbit_key, initial_assignment_and_frame
from .wyckoff import (
    MAX_UNCAPPED_CANDIDATES,
    Group,
    _bounded_weighted_solutions,
    _get_sco_symmetry_settings,
    count_wyckoff_combinations,
)


class OrbitAssignments:
    """Picklable, integer-indexed view of the original Cartesian product order."""

    def __init__(self, group, counts):
        basis, free, self.positions = [], [], []
        for i, wp in enumerate(group):
            m = int(wp.multiplicity)
            f = bool(np.trace(wp.ops[0].rotation_matrix) > 0)
            if m > max(counts) or (f and m in basis):
                continue
            basis.append(m)
            free.append(f)
            self.positions.append(str(group.get_wyckoff_position(i)).split("\n")[1:])
        fixed = np.flatnonzero(np.logical_not(free))
        if len(fixed) >= 63:
            raise ValueError("Too many distinct fixed sites for the occupancy mask")
        self.species, self.masks, self.weights = [], [], []
        for n in counts:
            # Reproduce the legacy raw-product cap used above the uncapped limit.
            limits, product = [], 1
            for m, f in zip(basis, free):
                cap = (n // m if f else 1) if product <= 10_000_000 else 0
                limits.append(cap)
                product *= cap + 1
            rows = _bounded_weighted_solutions(
                np.asarray(basis, dtype=np.int64), np.asarray(limits, dtype=np.int64), int(n)
            )
            masks = rows[:, fixed] @ (1 << np.arange(len(fixed), dtype=np.int64))
            self.species.append(rows)
            self.masks.append(masks)
            self.weights.append(Counter(map(int, masks)))
        self.suffixes = {}
        self.total = self._count(0, 0)
        if self.total >= 2**63:
            raise ValueError("Candidate index outside int64")
        self.extra = None

    def _count(self, depth, used):
        if depth == len(self.species):
            return 1
        key = depth, used
        if key not in self.suffixes:
            self.suffixes[key] = sum(
                n * self._count(depth + 1, used | mask)
                for mask, n in self.weights[depth].items()
                if not mask & used
            )
        return self.suffixes[key]

    def _prefix(self, depth, used):
        sizes = {m: 0 if m & used else self._count(depth + 1, m | used) for m in self.weights[depth]}
        return np.cumsum(np.fromiter((sizes[m] for m in self.masks[depth]), dtype=np.int64))

    def __len__(self):
        return self.total + int(self.extra is not None)

    def __getitem__(self, index):
        index = operator.index(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        if index == self.total:
            return copy.deepcopy(self.extra)
        used, assignment = 0, []
        for d, rows in enumerate(self.species):
            prefix = self._prefix(d, used)
            j = int(prefix.searchsorted(index, side="right"))
            if j:
                index -= int(prefix[j - 1])
            used |= int(self.masks[d][j])
            assignment.append(
                [orbit.copy() for orbit, n in zip(self.positions, rows[j]) for _ in range(n)]
            )
        return assignment

    def initial_index(self, initial):
        wanted = _assignment_key(initial)
        if self.extra is not None and wanted == _assignment_key(self.extra):
            return self.total
        if len(wanted) != len(self.species):
            return None
        keys = [_orbit_key(tuple(p)) for p in self.positions]
        if len(keys) != len(set(keys)):
            raise ValueError("Non-unique orbit keys")
        used, index = 0, 0
        for d, orbits in enumerate(wanted):
            counts = Counter(orbits)
            if not counts.keys() <= set(keys):
                return None
            matches = np.flatnonzero(np.all(self.species[d] == [counts[k] for k in keys], axis=1))
            if not len(matches):
                return None
            j = matches[0]
            mask = int(self.masks[d][j])
            if used & mask:
                return None
            if j:
                index += int(self._prefix(d, used)[j - 1])
            used |= mask
        return index

    def include(self, initial):
        if self.initial_index(initial) is None:
            self.extra = copy.deepcopy(initial)


def indexed_case(spec):
    """Use only for large primitive quick sets. None delegates to normal enumeration."""
    from .crystal_geometry import pyxtal_setting_cells

    if spec.get("geometry_policy") != "atomic":
        return None
    structure = spec["structure"]
    if isinstance(structure, dict):
        from pymatgen.core import Structure

        structure = Structure.from_dict(structure)
    conv, prim, meta = pyxtal_setting_cells(structure, *_get_sco_symmetry_settings("atomic"))
    if len(prim) != len(conv):
        return None
    group = Group(meta["spacegroup"])
    counts = list(Counter(conv.atomic_numbers).values())
    n = count_wyckoff_combinations(group, counts, quick=True)
    if n <= MAX_UNCAPPED_CANDIDATES:
        return None
    assignments = OrbitAssignments(group, counts)
    if len(assignments) != n:
        # A cap that changes the count needs full handling of the empty recovery path.
        return None
    _, initial = initial_assignment_and_frame(prim)
    assignments.include(initial)
    return dict(
        status="enumerated",
        assignments=assignments,
        assignment_count=len(assignments),
        enumeration_recovery=dict(method="indexed-quick", count=n),
    )
