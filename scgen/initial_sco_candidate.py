"""Recover the valid starting crystal as parameters of an existing SCO trial.

Only a missing assignment of the actual input is appended to enumeration.
No geometry repair, potential call or fallback final is made here. The
recovered point is enqueued as one of the original budgeted trials.
"""

import itertools
import time
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np


def _match_orbit(matrix, shift, observed, lattice, tolerance):
    """Fit one affine orbit to a subset of same-species sites modulo integers."""
    from scipy.linalg import qr
    from scipy.optimize import linear_sum_assignment

    dimensions = matrix.shape[1]
    if dimensions > 3:
        raise ValueError("A Wyckoff orbit has at most three independent parameters")
    if dimensions:
        first = matrix[:3]
        _, _, pivots = qr(first.T, pivoting=True, mode="economic")
        pivots = pivots[:dimensions]
        basis = first[pivots]
        if np.linalg.matrix_rank(basis) != dimensions:
            return None
        lower = shift[pivots] + np.minimum(basis, 0).sum(axis=1)
        upper = shift[pivots] + np.maximum(basis, 0).sum(axis=1)

        def parameters():
            for point in observed:
                lifts = [
                    range(int(np.ceil(lo - v - 1e-9)), int(np.floor(hi - v + 1e-9)) + 1)
                    for lo, hi, v in zip(lower, upper, point[pivots])
                ]
                for lift in itertools.product(*lifts):
                    value = np.linalg.solve(basis, point[pivots] + lift - shift[pivots])
                    if np.all(value >= -1e-9) and np.all(value <= 1 + 1e-9):
                        yield np.clip(value, 0.0, 1.0)

        candidates = parameters()
    else:
        candidates = [np.empty(0)]
    for params in candidates:
        positions = (matrix @ params + shift).reshape(-1, 3)
        distances = lattice.get_all_distances(positions, observed)
        rows, columns = linear_sum_assignment(distances)
        if len(rows) == len(positions) and np.max(distances[rows, columns]) < tolerance:
            return params, columns
    return None


def initial_trial_parameters(
    optimizer, index, tolerance=1e-6, observed_structure=None, candidate_indices=None
):
    """Return an exact existing assignment/parameter point, or explicitly None.

    Filter by actual symmetry-orbit multiplicities before constructing affine
    relations. Match interchangeable atoms only within the same species. Input
    positions, assignment ordering and optimizer state are never changed.
    """
    from ase.constraints import FixScaledParametricRelations
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    structure = optimizer.structs[index]
    observed_structure = structure if observed_structure is None else observed_structure
    if observed_structure.species != structure.species or not np.allclose(
        observed_structure.lattice.matrix, structure.lattice.matrix, atol=1e-8, rtol=0
    ):
        raise ValueError("Initial trial matching requires the same species ordering and lattice frame")
    species = np.asarray([str(s) for s in structure.species])
    coordinates = np.mod(observed_structure.frac_coords, 1.0)
    dataset = SpacegroupAnalyzer(
        observed_structure, symprec=optimizer.symprec_cfg, angle_tolerance=optimizer.angle_cfg
    ).get_symmetry_dataset()
    equivalent = np.asarray(dataset.equivalent_atoms)
    signature = {s: sorted(Counter(equivalent[species == s]).values()) for s in set(species)}
    choices = range(len(optimizer.wp_lists[index])) if candidate_indices is None else candidate_indices
    for choice in choices:
        assignment = optimizer.wp_lists[index][choice]
        segments, counts, offset = [], defaultdict(list), 0
        for species_orbits in assignment:
            for orbit in species_orbits:
                count = len(orbit)
                site_species = species[offset : offset + count]
                if count == 0 or len(site_species) != count or len(set(site_species)) != 1:
                    break
                label = site_species[0]
                counts[label].append(count)
                segments.append((offset, count, label))
                offset += count
        if offset != len(structure) or {s: sorted(v) for s, v in counts.items()} != signature:
            continue
        expressions, names = optimizer.get_opt_params(choice, index)
        relation = FixScaledParametricRelations.from_expressions(
            list(range(len(structure))), names, expressions
        )
        remaining = {s: np.flatnonzero(species == s) for s in set(species)}
        values = {}
        matched = True
        for offset, count, label in segments:
            subset = slice(3 * offset, 3 * (offset + count))
            matrix = relation.Jacobian[subset]
            columns = np.flatnonzero(np.any(matrix != 0, axis=0))
            found = _match_orbit(
                matrix[:, columns],
                relation.const_shift[subset],
                coordinates[remaining[label]],
                structure.lattice,
                tolerance,
            )
            if found is None:
                matched = False
                break
            params, consumed = found
            values.update({names[col]: float(value) for col, value in zip(columns, params)})
            remaining[label] = np.delete(remaining[label], consumed)
        if matched and set(values) == set(names) and all(len(v) == 0 for v in remaining.values()):
            return dict(wp=choice, **values)
    return None


def initial_assignment_and_frame(structure, symprec=None, angle_tolerance=None):
    """Recover the actual input's orbit labels in the common PyXtal setting.

    Quick enumeration intentionally merges some free positions. This supplies
    exactly the existing input assignment when that reduced list omits it.
    """
    import spglib
    from pymatgen.core.operations import SymmOp
    from pyxtal.symmetry import Group

    from .crystal_geometry import pyxtal_setting_cells
    from .wyckoff import _get_sco_symmetry_settings, extract_primitive_wp

    configured_symprec, configured_angle = _get_sco_symmetry_settings("atomic")
    symprec = configured_symprec if symprec is None else symprec
    angle_tolerance = configured_angle if angle_tolerance is None else angle_tolerance
    conventional, primitive, metadata = pyxtal_setting_cells(structure, symprec, angle_tolerance)
    group = Group(metadata["spacegroup"])
    data = spglib.get_symmetry_dataset(
        (primitive.lattice.matrix, primitive.frac_coords, primitive.atomic_numbers),
        symprec=symprec,
        angle_tolerance=angle_tolerance,
        hall_number=group.hall_number,
    )
    if data is None:
        raise ValueError("Cannot label the initial Wyckoff orbits")
    # Wyckoff letters describe THIS dataset's standardized setting, not
    # necessarily the setting produced by the preceding spglib call. Equivalent
    # axis/origin choices may swap fixed sites (e.g. 4c/4d in SG216). Transport
    # each affine orbit back to the unchanged observed primitive frame using
    # x_standard = P @ x_observed + origin_shift. This is a representation map,
    # never a displacement, metric repair, new symmetry tangent or tolerance.
    inverse = np.linalg.inv(np.asarray(data.transformation_matrix))
    origin = np.asarray(data.origin_shift)
    positions = {wp.letter: wp for wp in group}
    assignment = []
    for species in dict.fromkeys(primitive.species):
        seen, orbits = set(), []
        for i, site in enumerate(primitive):
            if site.specie != species or data.equivalent_atoms[i] in seen:
                continue
            seen.add(data.equivalent_atoms[i])
            wp = positions[data.wyckoffs[i]]
            orbits.append(
                [
                    SymmOp.from_rotation_and_translation(
                        np.round(inverse @ op.rotation_matrix, 12),
                        np.round(inverse @ (op.translation_vector - origin), 12),
                    ).as_xyz_str()
                    for op in wp.ops
                ]
            )
        assignment.append(orbits)
    if group.cellsize() > 1:
        assignment = extract_primitive_wp(assignment, group.cellsize())
    if sum(len(orbit) for species in assignment for orbit in species) != len(primitive):
        raise ValueError("Initial assignment does not preserve input atom multiplicities")
    return primitive, assignment


@lru_cache(maxsize=4096)
def _orbit_key(orbit):
    """Canonical affine coefficients; 0.5 and 1/2 denote the same position."""
    import sympy as sp

    from .expressions import explicit_multiplication

    variables = sp.symbols("x y z")
    rows = []
    for position in orbit:
        components = []
        for text in explicit_multiplication(position).split(","):
            expression = sp.nsimplify(sp.sympify(text), tolerance=1e-10, rational=True)
            components.extend(str(sp.diff(expression, v)) for v in variables)
            components.append(str(sp.Mod(expression.subs(dict.fromkeys(variables, 0)), 1)))
        rows.append(tuple(components))
    return tuple(sorted(rows))


def _assignment_key(assignment):
    return tuple(tuple(sorted(_orbit_key(tuple(orbit)) for orbit in species)) for species in assignment)


def _initial_assignment_index(assignments, initial):
    if hasattr(assignments, "initial_index"):
        return assignments.initial_index(initial)
    wanted = _assignment_key(initial)
    for index, candidate in enumerate(assignments):
        if _assignment_key(candidate) == wanted:
            return index
    return None


def include_initial_assignment(structure, assignments):
    """Keep the existing ordered enumeration and add only a missing input orbit."""
    _, initial = initial_assignment_and_frame(structure)
    if _initial_assignment_index(assignments, initial) is not None:
        return assignments
    return [*assignments, initial]


def enqueue_initial_trial(optimizer, study, index):
    """Evaluate/relax the input as trial zero, never as an unvalidated fallback."""
    tick = time.perf_counter()
    frame, initial = initial_assignment_and_frame(
        optimizer.structs[index], optimizer.symprec_cfg, optimizer.angle_cfg
    )
    choice = _initial_assignment_index(optimizer.wp_lists[index], initial)
    if choice is None:
        return dict(
            enqueued=False,
            reason="Initial assignment absent from supplied enumeration",
            seconds=time.perf_counter() - tick,
        )
    params = initial_trial_parameters(
        optimizer, index, observed_structure=frame, candidate_indices=[choice]
    )
    if params is None:
        raise ValueError("Existing initial assignment cannot reconstruct the physical starting crystal")
    study.enqueue_trial(params)
    return dict(
        enqueued=True,
        assignment_index=choice,
        counts_toward_budget=True,
        unrelaxed_fallback=False,
        seconds=time.perf_counter() - tick,
    )
