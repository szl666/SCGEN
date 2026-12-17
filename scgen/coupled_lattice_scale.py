import math

import numpy as np
from ase.cell import Cell

from .lattice_scale import periodic_min_distance


def coverage_upper_scale(structure, *, cutoff, step=0.001, max_scale=2.0):
    """Largest grid scale with a strict-cutoff neighbor for every atom.

    Nonzero periodic self images count. Connectivity rank is deliberately not
    restricted, so this is not a three-dimensional-bonding/density filter.
    """
    if not all(np.isfinite(v) and v > 0 for v in (cutoff, step, max_scale)):
        raise ValueError("Positive finite cutoff, grid step and scale cap required")
    periodic_min_distance(structure)  # Shared periodic-input validation.
    reduced, _ = Cell(structure.lattice.matrix).minkowski_reduce()
    distances = structure.distance_matrix.copy()
    np.fill_diagonal(distances, min(reduced.lengths()))
    farthest = float(distances.min(axis=1).max())
    upper = max_scale if farthest == 0 else min(max_scale, cutoff / farthest)
    tick = math.floor(np.nextafter(upper / step, np.inf))
    while tick > 0 and (tick * step > max_scale or tick * step * farthest >= cutoff):
        tick -= 1
    return tick * step
