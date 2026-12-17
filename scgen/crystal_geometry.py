"""Crystallographic input geometry, before isotropic scaling or fixed-cell SCO."""

from functools import lru_cache

import numpy as np


class InvalidCrystalGeometry(ValueError):
    """An inadmissible candidate, not a failed structure-generation study."""


@lru_cache(maxsize=1)
def _atomic_tolerances():
    from pyxtal.tolerance import Tol_matrix

    # Immutable cache of the same atomic collision tolerances used by PyXtal.
    return tuple(tuple(row) for row in Tol_matrix(prototype="atomic").matrix)


def collision_scale_ratio(structure, min_distance=0.7):
    """Largest required/actual separation, including periodic self-images.

    A structure is admissible only when this ratio is strictly below one.
    Under isotropic scale s, the ratio becomes ratio/s, so this is also the
    exclusive lower scale bound. Exact overlapping sites return infinity.
    This conservative PyXtal collision rule is not a stability certificate.
    """
    from ase.cell import Cell

    if (
        not np.isfinite(min_distance)
        or min_distance <= 0
        or not len(structure)
        or not all(structure.pbc)
        or not structure.is_ordered
        or not np.isfinite(structure.lattice.matrix).all()
        or not np.isfinite(structure.frac_coords).all()
        or structure.volume <= 0
    ):
        raise ValueError("Finite ordered 3D crystal and positive distance floor required")
    table = _atomic_tolerances()
    numbers = structure.atomic_numbers
    required = np.asarray([[table[i][j] for j in numbers] for i in numbers], dtype=float)
    if not np.isfinite(required).all() or np.any(required <= 0):
        raise ValueError("Atomic collision tolerances unavailable for this composition")
    required = np.maximum(required, min_distance)
    distances = structure.distance_matrix.copy()
    reduced, _ = Cell(structure.lattice.matrix).minkowski_reduce()
    np.fill_diagonal(distances, min(reduced.lengths()))
    if not np.isfinite(distances).all() or np.any(distances < 0):
        raise ValueError("Invalid periodic distances")
    if np.any(distances == 0):
        return float("inf")
    return float(np.max(required / distances))


def symmetry_consistent_lattice(lengths, angles, space_group):
    """Project a decoded metric onto its chosen space group's point symmetry.

    Fractional point operations act as x' = R x. Averaging R.T G R over the
    group preserves positive definiteness and makes G invariant. This works
    for the PyXtal setting, including hexagonal/trigonal nonorthogonal bases;
    no space-group-number-specific angle substitutions are used.

    This is a correction of mutually inconsistent decoder outputs, not an
    isotropic relaxation. Call only when constructing the initial crystal.
    """
    from pyxtal.lattice import Lattice
    from pyxtal.symmetry import Group

    lengths, angles = np.asarray(lengths, dtype=float), np.asarray(angles, dtype=float)
    if (
        lengths.shape != (3,)
        or angles.shape != (3,)
        or not np.isfinite(lengths).all()
        or not np.isfinite(angles).all()
        or np.any(lengths <= 0)
        or np.any(angles <= 0)
        or np.any(angles >= 180)
    ):
        raise ValueError("Finite positive lengths and valid lattice angles required")
    a, b, c = lengths
    ca, cb, cg = np.cos(np.deg2rad(angles))
    metric = np.array(
        [
            [a * a, a * b * cg, a * c * cb],
            [a * b * cg, b * b, b * c * ca],
            [a * c * cb, b * c * ca, c * c],
        ]
    )
    if np.linalg.eigvalsh(metric).min() <= 0:
        raise ValueError("Decoded lattice metric must be positive definite")
    group = Group(space_group)
    rotations = np.asarray([op.rotation_matrix for op in group[0].ops])
    projected = np.mean(rotations.transpose(0, 2, 1) @ metric @ rotations, axis=0)
    if np.allclose(projected, metric, rtol=1e-13, atol=1e-13):
        parameters = [*lengths, *angles]
    else:
        corrected = np.sqrt(np.diag(projected))
        pairs = [(1, 2), (0, 2), (0, 1)]
        corrected_angles = [
            np.rad2deg(np.arccos(np.clip(projected[i, j] / (corrected[i] * corrected[j]), -1.0, 1.0)))
            for i, j in pairs
        ]
        parameters = [*corrected, *corrected_angles]
    # Older installed PyXtal versions do not enforce symmetry from ltype alone.
    return Lattice.from_para(*parameters, ltype=group.lattice_type)


@lru_cache(maxsize=230)
def _centering_transform(space_group):
    """Exact primitive translation lattice from the group's centering subgroup."""
    import math
    from fractions import Fraction

    import sympy as sp
    from pyxtal.symmetry import Group
    from sympy.matrices.normalforms import hermite_normal_form

    group = Group(space_group)
    translations = [
        [Fraction(float(x)).limit_denominator(12) for x in op.translation_vector]
        for op in group[0].ops
        if np.array_equal(op.rotation_matrix, np.eye(3))
    ]
    denominator = math.lcm(*(x.denominator for row in translations for x in row))
    vectors = [[denominator if i == j else 0 for j in range(3)] for i in range(3)]
    vectors.extend([[int(x * denominator) for x in row] for row in translations])
    # Columns generate all conventional and centering translations. HNF gives
    # a three-vector lattice basis without group-number-specific formulas.
    transform = np.asarray(hermite_normal_form(sp.Matrix(vectors).T).T, dtype=float) / denominator
    if not np.isclose(np.linalg.det(transform), 1 / group.cellsize(), rtol=0, atol=1e-12):
        raise ValueError("Primitive centering determinant does not match Wyckoff multiplicities")
    return tuple(tuple(row) for row in transform)


def pyxtal_setting_cells(structure, symprec=0.001, angle_tolerance=0.1):
    """Equivalent conventional/primitive cells in the actual PyXtal Hall setting.

    An SG number alone does not identify its axes/origin. In particular,
    pymatgen's length-sorted orthorhombic convention is not always the setting
    of PyXtal's coordinate expressions. No metric repair is allowed here.
    """
    import spglib
    from pymatgen.core import Lattice, Structure
    from pyxtal.symmetry import Group

    if (
        not len(structure)
        or not all(structure.pbc)
        or not structure.is_ordered
        or not np.isfinite(structure.lattice.matrix).all()
        or not np.isfinite(structure.frac_coords).all()
        or structure.volume <= 0
    ):
        raise ValueError("Finite ordered 3D crystal required before Hall standardization")
    cell = (structure.lattice.matrix, structure.frac_coords, structure.atomic_numbers)
    initial = spglib.get_symmetry_dataset(cell, symprec=symprec, angle_tolerance=angle_tolerance)
    if initial is None:
        raise ValueError("Cannot determine a finite crystallographic setting")
    group = Group(initial.number)
    data = spglib.get_symmetry_dataset(
        cell, symprec=symprec, angle_tolerance=angle_tolerance, hall_number=group.hall_number
    )
    if data is None:
        raise ValueError("Cannot express crystal in the PyXtal Hall setting")
    conventional = Structure(data.std_lattice, data.std_types, data.std_positions).get_sorted_structure()
    if not np.isclose(
        conventional.volume / len(conventional), structure.volume / len(structure), rtol=1e-6, atol=1e-10
    ):
        raise ValueError(
            "Hall standardization would change the physical lattice; correct initial metric before scaling"
        )
    transform = np.asarray(_centering_transform(group.number))
    lattice = Lattice(transform @ conventional.lattice.matrix)
    fractional = np.mod(conventional.frac_coords @ np.linalg.inv(transform), 1.0)
    selected, labels = [], []
    for label, point in zip(conventional.species, fractional):
        prior = [p for p, s in zip(selected, labels) if s == label]
        if not prior or np.min(lattice.get_all_distances([point], prior)) > symprec:
            selected.append(point)
            labels.append(label)
    primitive = Structure(lattice, labels, selected)
    if len(conventional) != len(primitive) * group.cellsize():
        raise ValueError("Hall primitive reduction changed atom multiplicities")
    if conventional.composition.reduced_composition != primitive.composition.reduced_composition:
        raise ValueError("Hall primitive reduction changed composition")
    return (
        conventional,
        primitive,
        dict(
            spacegroup=int(group.number),
            hall_number=int(group.hall_number),
            conventional_to_primitive=transform.tolist(),
        ),
    )
