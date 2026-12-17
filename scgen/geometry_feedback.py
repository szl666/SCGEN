"""Default-off ranking of already-rejected geometries, never a valid energy.

Only trusted structured evidence from existing SCO rejection sites is used.
Unknown/spacegroup/numerical errors are not interpreted from message text.
"""

import math

BASE_PENALTY = 1e6
PENALTY_SPAN = 1000.0
POLICY = "graded_geometry_v1"


def feedback_for(error):
    """Return a bounded ranking record or None to retain the original path."""
    from .crystal_geometry import InvalidCrystalGeometry

    if not isinstance(error, InvalidCrystalGeometry):
        return None
    kind = getattr(error, "geometry_kind", None)
    if kind == "collision":
        ratio = float(error.required_actual_ratio)
        if math.isnan(ratio) or ratio < 1:
            raise ValueError("Invalid structured collision evidence")
        violation = 1.0 if math.isinf(ratio) else 1.0 - 1.0 / ratio
    elif kind == "isolation":
        import numpy as np
        from ase.cell import Cell

        structure, cutoff = error.structure, float(error.interaction_cutoff)
        if (
            not math.isfinite(cutoff)
            or cutoff <= 0
            or not len(structure)
            or not all(structure.pbc)
            or structure.volume <= 0
            or not np.isfinite(structure.lattice.matrix).all()
            or not np.isfinite(structure.frac_coords).all()
        ):
            raise ValueError("Invalid structured isolation evidence")
        distances = structure.distance_matrix.copy()
        reduced, _ = Cell(structure.lattice.matrix).minkowski_reduce()
        np.fill_diagonal(distances, min(reduced.lengths()))
        nearest = distances.min(axis=1)
        if not np.isfinite(nearest).all() or np.any(nearest <= 0):
            raise ValueError("Invalid nearest periodic distances for isolation feedback")
        violation = float(np.maximum(0.0, 1.0 - cutoff / nearest).mean())
    elif kind == "dimensionality":
        # Atom-weighted missing periodic rank of the cutoff interaction network, in [0, 1)
        # for a non-3D structure (2D layers 1/3, chains 2/3); used only to rank rejected trials.
        coverage = error.coverage
        atoms = sum(c["atoms"] for c in coverage["components"])
        if not atoms or coverage["all_components_3d"]:
            raise ValueError("Invalid structured dimensionality evidence")
        violation = float(
            sum(c["atoms"] * (3 - c["periodic_rank"]) for c in coverage["components"]) / (3 * atoms)
        )
    else:
        return None
    if not math.isfinite(violation) or not 0 <= violation <= 1:
        raise ValueError("Geometry feedback must be finite and bounded")
    return dict(
        policy=POLICY,
        kind=kind,
        normalized_violation=violation,
        objective=BASE_PENALTY + PENALTY_SPAN * violation,
        eligible_best=False,
    )
