"""Recover affine Wyckoff image branches without changing a saved crystal.

ASE updates a scaled parametric constraint's constant shift when wrapping.
A fresh copy of the original constraint is therefore not a restart state.
Only integer image offsets are recovered here; coordinates and Jacobians are
never fitted, reordered, clipped, or relaxed.
"""

import copy
import itertools
import re

import numpy as np


def _periodic_prediction(atoms, constraint):
    from scipy.linalg import qr

    jacobian = np.asarray(constraint.Jacobian)
    shift = np.asarray(constraint.const_shift)
    observed = atoms.get_scaled_positions(wrap=True)[constraint.indices].ravel()
    if not all(np.isfinite(v).all() for v in (jacobian, shift, observed)):
        raise ValueError("Nonfinite periodic constraint data")
    predicted = shift.copy()
    groups = {}
    for index, name in enumerate(constraint.params):
        match = re.search(r"\d+$", name)
        groups.setdefault(match.group() if match else "", []).append(index)
    occupied = np.zeros(len(shift), dtype=bool)
    for columns in groups.values():
        if len(columns) > 3:
            raise ValueError("Expected at most three parameters per Wyckoff constraint orbit")
        matrix = jacobian[:, columns]
        affected = np.any(matrix != 0, axis=1)
        if np.any(occupied & affected):
            raise ValueError("Periodic constraint orbit parameter groups overlap")
        occupied |= affected
        _, _, pivots = qr(matrix.T, pivoting=True, mode="economic")
        pivots = pivots[: len(columns)]
        basis = matrix[pivots]
        if np.linalg.matrix_rank(basis) != len(columns):
            raise ValueError("Wyckoff constraint parameter basis is rank deficient")
        lower = shift[pivots] + np.minimum(basis, 0).sum(axis=1)
        upper = shift[pivots] + np.maximum(basis, 0).sum(axis=1)
        lifts = [
            range(int(np.ceil(lo - v - 1e-9)), int(np.floor(hi - v + 1e-9)) + 1)
            for lo, hi, v in zip(lower, upper, observed[pivots])
        ]
        best, best_score = None, float("inf")
        for lift in itertools.product(*lifts):
            params = np.linalg.solve(basis, observed[pivots] + lift - shift[pivots])
            if np.any(params < -1e-8) or np.any(params > 1 + 1e-8):
                continue
            candidate = matrix @ params + shift
            delta = (candidate - observed)[affected]
            score = np.sum((delta - np.round(delta)) ** 2)
            if score < best_score:
                best, best_score = candidate, score
        if best is None:
            raise ValueError("No periodic constraint image branch matches the crystal")
        predicted[affected] = best[affected]
    return observed, predicted


def periodic_constraint_residual(atoms, constraint):
    """Maximum Cartesian minimum-image membership residual, in Angstrom."""
    if constraint is None:
        return 0.0
    from ase.geometry import find_mic

    try:
        observed, predicted = _periodic_prediction(atoms, constraint)
    except ValueError:
        return float("inf")
    cartesian_delta = (predicted - observed).reshape(-1, 3) @ atoms.cell.array
    return float(np.max(find_mic(cartesian_delta, atoms.cell, atoms.pbc)[1]))


def align_periodic_constraint(atoms, constraint, *, tolerance=1e-7):
    """Return an owned restart constraint with the same force projection.

    Accept only existing periodic members. A geometric mismatch is an error,
    not permission to snap a structure into a different Wyckoff orbit.
    Parameters use SCGEN's per-orbit xN/yN/zN convention (or one x/y/z orbit).
    """
    if constraint is None:
        return None
    from ase.constraints import FixScaledParametricRelations
    from ase.geometry import find_mic

    if (
        type(constraint) is not FixScaledParametricRelations
        or constraint.use_cell
        or not np.all(atoms.pbc)
        or not np.isfinite(tolerance)
        or tolerance <= 0
    ):
        raise ValueError("Expected a periodic atomic scaled parametric constraint")
    observed, predicted = _periodic_prediction(atoms, constraint)
    delta = (predicted - observed).reshape(-1, 3) @ atoms.cell.array
    residual = float(np.max(find_mic(delta, atoms.cell, atoms.pbc)[1]))
    if not np.isfinite(residual) or residual > tolerance:
        raise ValueError(f"Saved crystal violates its periodic constraint: {residual:g} A")
    aligned = copy.deepcopy(constraint)
    # Match the actual stored (possibly unwrapped) coordinates, not an image
    # chosen for display. This changes only whole lattice translations.
    actual = atoms.get_scaled_positions(wrap=False)[constraint.indices].ravel()
    aligned.const_shift += np.round(actual - predicted)
    proposal = atoms.positions.copy()
    copy.deepcopy(aligned).adjust_positions(atoms, proposal)
    jump = np.max(find_mic(proposal - atoms.positions, atoms.cell, atoms.pbc)[1])
    if not np.isfinite(jump) or jump > tolerance:
        raise ValueError(f"Periodic constraint restart would move the crystal: {jump:g} A")
    return aligned
