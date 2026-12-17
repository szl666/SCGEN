import math

import numpy as np
from ase.cell import Cell


def scale_bounds(distance, min_distance=0.7, step=0.001, upper=2.0):
    """Integer grid bounds satisfying distance * scale > min_distance."""
    if not all(np.isfinite(v) and v > 0 for v in [min_distance, step, upper]):
        raise ValueError("Positive finite distance threshold, step and upper scale required")
    if not np.isfinite(distance) or distance <= 0:
        return None
    lo = max(1, math.floor(min_distance / distance / step) + 1)
    hi = math.floor(np.nextafter(upper / step, np.inf))
    # Guard exact threshold cases against division/multiplication roundoff.
    while lo * step * distance <= np.nextafter(min_distance, np.inf):
        lo += 1
    while hi * step > upper:
        hi -= 1
    if lo > hi:
        return None
    return dict(lower_tick=lo, upper_tick=hi, lower_scale=lo * step, upper_scale=hi * step)


def periodic_min_distance(structure):
    """Shortest distinct-site or nonzero self-image distance in a 3D crystal.

    Reduced vectors are used only for measuring self-image distances; the input
    basis is never changed. Pair distances use pymatgen's periodic minimum image.
    """
    if (
        not len(structure)
        or not all(structure.pbc)
        or not np.isfinite(structure.volume)
        or structure.volume <= 0
    ):
        raise ValueError("A nonempty finite three-dimensional periodic crystal is required")
    reduced, _ = Cell(structure.lattice.matrix).minkowski_reduce()
    shortest = float(min(reduced.lengths()))
    if len(structure) > 1:
        distances = structure.distance_matrix.copy()
        np.fill_diagonal(distances, np.inf)
        shortest = min(shortest, float(distances.min()))
    if not np.isfinite(shortest):
        raise ValueError("Nonfinite periodic distance")
    return shortest
