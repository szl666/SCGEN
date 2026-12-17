"""Read-only coverage of a periodic structure by an explicit MLIP cutoff.

This is not bond perception or a thermodynamic/density filter. Disconnected
fragments and isolated atoms can have zero force merely because the potential
does not represent their interactions. Nonzero periodic self-images count.
"""

import numpy as np


def interaction_coverage(structure, cutoff):
    if (
        not np.isfinite(cutoff)
        or cutoff <= 0
        or not len(structure)
        or not all(structure.pbc)
        or structure.volume <= 0
        or not np.isfinite(structure.lattice.matrix).all()
        or not np.isfinite(structure.frac_coords).all()
    ):
        raise ValueError("Finite nonempty periodic structure and explicit positive cutoff required")
    centers, neighbors, images, distances = structure.get_neighbor_list(cutoff, numerical_tol=0.0)
    # Exclude the exact same site/image by identity, not rounded Cartesian
    # distance (pymatgen can return a ~1e-15 self distance with numerical_tol=0).
    mask = (distances < cutoff) & ((centers != neighbors) | np.any(images != 0, axis=1))
    centers, neighbors, images = centers[mask], neighbors[mask], images[mask]
    shifts = np.rint(images).astype(np.int64)
    if not np.allclose(shifts, images, rtol=0, atol=1e-8):
        raise ValueError("Neighbor list contains noninteger periodic images")
    counts = np.bincount(centers, minlength=len(structure))
    adjacency = [[] for _ in structure]
    for i, j, shift in zip(centers, neighbors, shifts):
        adjacency[i].append((int(j), shift))
    visited, components = set(), []
    for root in range(len(structure)):
        if root in visited:
            continue
        offsets = {root: np.zeros(3, dtype=np.int64)}
        pending, cycles = [root], []
        visited.add(root)
        while pending:
            i = pending.pop()
            for j, shift in adjacency[i]:
                target = offsets[i] + shift
                if j not in offsets:
                    offsets[j] = target
                    pending.append(j)
                    visited.add(j)
                else:
                    cycle = target - offsets[j]
                    if np.any(cycle):
                        cycles.append(cycle)
        rank = int(np.linalg.matrix_rank(np.asarray(cycles))) if cycles else 0
        components.append(dict(indices=sorted(offsets), atoms=len(offsets), periodic_rank=rank))
    isolated = np.flatnonzero(counts == 0).tolist()
    return dict(
        cutoff_A=float(cutoff),
        atoms=len(structure),
        neighbor_counts=counts.tolist(),
        isolated_indices=isolated,
        isolated_force_convergence_risk=bool(isolated),
        components=components,
        all_components_3d=all(c["periodic_rank"] == 3 for c in components),
        thermodynamic_stability_established=False,
        note="Cutoff interaction topology, not chemical bond topology; ranks0/1/2/3 describe periodic span",
    )
