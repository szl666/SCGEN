"""Propose initial trial parameters using the same Wyckoff relations as SCO."""

import os
import re
import time
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=8192)
def _component(text):
    """Common orbit expressions: a signed parameter or a fixed fractional offset."""
    m = re.fullmatch(r"(-?)([xyz]\d+)(?:\s*([+-])\s*(\d+)(?:/([1-9]\d*))?)?", text.strip())
    if m:
        sign, name, direction, num, den = m.groups()
        offset = int(num or 0) / int(den or 1)
        return name, -1 if sign else 1, -offset if direction == "-" else offset
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)(?:/([1-9]\d*))?", text.strip())
    if m:
        return None, 0, float(m[1]) / int(m[2] or 1)
    return None


def _screen_positions(optimizer, expressions, names, values):
    """Evaluate only simple coordinates. Delegate all other forms to SCO."""
    flat = []
    for text in expressions:
        term = _component(text)
        if term is None:
            return optimizer.get_coordinates(expressions, names, values)
        param, sign, offset = term
        flat.append(offset if param is None else sign * values[param] + offset)
    return np.asarray(flat).reshape(-1, 3)


def _collision_screen(structure, min_distance):
    """Prove a collision using one periodic image. All other cases use the full test.

    Rounding each fractional difference need not find the closest image of a
    skew cell. Any image strictly inside the forbidden radius suffices. Leave
    near-boundary distances, self images and questionable inputs to the
    original collision_scale_ratio.
    """
    from .crystal_geometry import _atomic_tolerances

    lattice = structure.lattice.matrix
    if (
        not structure.is_ordered
        or not all(structure.pbc)
        or structure.volume <= 0
        or not np.isfinite(min_distance)
        or min_distance <= 0
    ):
        return lambda _: False
    a, b = np.triu_indices(len(structure), 1)
    z = structure.atomic_numbers
    table = _atomic_tolerances()
    limit = np.array([table[z[i]][z[j]] for i, j in zip(a, b)], dtype=float)
    if not np.isfinite(limit).all() or np.any(limit <= 0):
        return lambda _: False
    margin = 1e-8 * max(1.0, np.abs(lattice).max())
    bound = np.maximum(0.0, np.maximum(limit, min_distance) - margin) ** 2

    def collides(positions):
        q = np.asarray(positions, dtype=float)
        if q.shape != (len(structure), 3) or not np.isfinite(q).all():
            return False
        q = np.mod(q, 1.0)
        delta = q[a] - q[b]
        cart = (delta - np.rint(delta)) @ lattice
        return bool(np.any(np.einsum("ij,ij->i", cart, cart) < bound))

    return collides


def _assignment_order(rng, n, max_attempts):
    """Use a sparse Fisher–Yates shuffle for very large assignment spaces.

    At most max_attempts indices can be consumed. Store only entries moved
    into the unvisited part, keeping startup memory independent of n.
    """
    from .wyckoff import MAX_UNCAPPED_CANDIDATES

    if n <= MAX_UNCAPPED_CANDIDATES:
        return rng.permutation(n).tolist()
    moved = {}
    order = []
    for i in range(min(n, max_attempts)):
        j = int(rng.integers(i, n))
        order.append(moved.get(j, j))
        front = moved.pop(i, i)
        if i != j:
            moved[j] = front
    return order


def feasible_parameter_pool(
    optimizer,
    index=0,
    *,
    seed,
    count,
    max_attempts=512,
    cutoff=None,
    allow_scaling=False,
    max_scale=2.0,
    scale_step=0.001,
    exclude_params=(),
    require_3d=False,
):
    """Return diverse feasible FixedTrial points, with a separate CPU budget.

    For pre-SCO initialization, ``allow_scaling`` requires that at least one
    grid scale can satisfy both the unchanged collision rule and coverage.
    Returned structures stay in the ORIGINAL primitive template cell. No
    potential is called. Continuous orbits can be retried; zero-DOF ones cannot.
    """
    import optuna

    from .coupled_lattice_scale import coverage_upper_scale
    from .crystal_geometry import collision_scale_ratio
    from .interaction_coverage import interaction_coverage
    from .lattice_scale import scale_bounds

    if (
        type(count) is not int
        or count < 0
        or type(max_attempts) is not int
        or max_attempts < 0
        or optimizer.geometry_policy != "atomic"
        or type(allow_scaling) is not bool
        or not np.isfinite(max_scale)
        or max_scale <= 0
        or not np.isfinite(scale_step)
        or scale_step <= 0
        or cutoff is not None
        and (not np.isfinite(cutoff) or cutoff <= 0)
    ):
        raise ValueError("Bounded nonnegative pool sizes and finite atomic geometry settings required")
    started = time.perf_counter()
    metrics = dict(
        attempted=0,
        accepted=0,
        collision_rejected=0,
        coverage_rejected=0,
        group_rejected=0,
        duplicate_rejected=0,
        exhausted=False,
    )
    candidates = []
    n = len(optimizer.wp_lists[index])
    rng = np.random.default_rng(seed)
    order = _assignment_order(rng, n, max_attempts)
    seen_params = {tuple(sorted(p.items())) for p in exclude_params}
    seen_structures = set()
    completed_fixed = set()
    names_cache = {}
    screen = None
    if not allow_scaling and os.environ.get("SCGEN_POOL_PREFILTER") == "1":
        from .sco import WyckoffOptimizer

        if type(optimizer) is WyckoffOptimizer and "propose_parameters" not in vars(optimizer):
            screen = _collision_screen(optimizer.structs[index], optimizer.min_distance)
    previous = optimizer._current_wp_choice, optimizer._current_struct_index
    cursor = 0
    try:
        while len(candidates) < count and metrics["attempted"] < max_attempts and order:
            if cursor >= len(order):
                order = [i for i in _assignment_order(rng, n, max_attempts) if i not in completed_fixed]
                cursor = 0
                if not order:
                    break
            choice = order[cursor]
            cursor += 1
            if choice not in names_cache:
                expr, names = optimizer.get_opt_params(choice, index)
                if screen and len(names_cache) >= 256:
                    names_cache.pop(next(iter(names_cache)))
                names_cache[choice] = (expr if screen else None, names)
            expr, names = names_cache[choice]
            if not names:
                completed_fixed.add(choice)
            parameters = dict(wp=int(choice), **{name: float(rng.random()) for name in names})
            metrics["attempted"] += 1
            key = tuple(sorted(parameters.items()))
            if key in seen_params:
                metrics["duplicate_rejected"] += 1
                continue
            seen_params.add(key)
            # FixedTrial returns exactly these draws. Avoid building its ASE
            # constraints and a full Structure for obviously colliding draws.
            if screen is not None and screen(_screen_positions(optimizer, expr, names, parameters)):
                metrics["collision_rejected"] += 1
                continue
            positions, _ = optimizer.propose_parameters(optuna.trial.FixedTrial(parameters), index)
            candidate = optimizer.structs[index].copy()
            for site, q in zip(candidate, np.mod(positions, 1.0)):
                site.frac_coords = q
            ratio = collision_scale_ratio(candidate, optimizer.min_distance)
            bounds = None
            if allow_scaling:
                if not np.isfinite(ratio) or ratio >= max_scale:
                    metrics["collision_rejected"] += 1
                    continue
                upper = (
                    max_scale
                    if cutoff is None
                    else coverage_upper_scale(
                        candidate, cutoff=cutoff, step=scale_step, max_scale=max_scale
                    )
                )
                bounds = (
                    scale_bounds(
                        optimizer.min_distance / max(ratio, 1e-300),
                        optimizer.min_distance,
                        scale_step,
                        upper,
                    )
                    if upper > 0
                    else None
                )
                if bounds is None:
                    metrics["coverage_rejected"] += 1
                    continue
            elif not np.isfinite(ratio) or ratio >= 1.0:
                metrics["collision_rejected"] += 1
                continue
            elif cutoff is not None:
                coverage = interaction_coverage(candidate, cutoff)
                if coverage["isolated_indices"]:
                    metrics["coverage_rejected"] += 1
                    continue
                if require_3d and not coverage["all_components_3d"]:
                    metrics["dimensionality_rejected"] = metrics.get("dimensionality_rejected", 0) + 1
                    continue
            from .crystal_geometry import InvalidCrystalGeometry

            try:
                optimizer.check_trial_spacegroup(candidate, index)
            except InvalidCrystalGeometry:
                metrics["group_rejected"] += 1
                continue
            # Exact-template, same-species permutation deduplication only.
            # Quantization here controls an initial pool, not global exclusion.
            shape_key = tuple(
                sorted(
                    (int(z), *np.round(q, 12))
                    for z, q in zip(candidate.atomic_numbers, candidate.frac_coords)
                )
            )
            if shape_key in seen_structures:
                metrics["duplicate_rejected"] += 1
                continue
            seen_structures.add(shape_key)
            candidates.append(dict(params=parameters, structure=candidate, scale_bounds=bounds))
            metrics["accepted"] += 1
    finally:
        optimizer._current_wp_choice, optimizer._current_struct_index = previous
    metrics.update(
        exhausted=len(candidates) < count,
        seconds=time.perf_counter() - started,
        requested=count,
        max_attempts=max_attempts,
        potential_calls=0,
    )
    return dict(candidates=candidates, metrics=metrics)


def candidate_in_input_cell(original, primitive, *, symprec=0.001, angle_tolerance=0.1):
    """Lift a SCO Hall-primitive point into the exact original basis/order.

    Match the input's Hall transform, expand an explicit integer supercell,
    restore its origin, and reorder only interchangeable same-species sites.
    No lattice projection, composition repair, or coordinate snapping occurs.
    """
    import spglib
    from pymatgen.core import Lattice, Structure
    from pyxtal.symmetry import Group

    from .crystal_geometry import _centering_transform

    cell = (original.lattice.matrix, original.frac_coords, original.atomic_numbers)
    initial = spglib.get_symmetry_dataset(cell, symprec=symprec, angle_tolerance=angle_tolerance)
    if initial is None:
        raise ValueError("Original space group cannot be determined")
    group = Group(int(initial.number))
    data = spglib.get_symmetry_dataset(
        cell, symprec=symprec, angle_tolerance=angle_tolerance, hall_number=group.hall_number
    )
    if data is None:
        raise ValueError("Original cell cannot be placed in the SCO Hall setting")
    inverse = np.linalg.inv(np.asarray(data.transformation_matrix).T)
    transform = np.asarray(_centering_transform(int(initial.number))) @ inverse
    matrix = np.linalg.inv(transform)
    integer = np.rint(matrix).astype(np.int64)
    if not np.allclose(matrix, integer, atol=1e-8, rtol=0) or abs(np.linalg.det(integer)) < 0.5:
        raise ValueError("Input is not an integer supercell of the selected primitive basis")
    lifted_cell = transform @ original.lattice.matrix
    if not np.allclose(
        lifted_cell @ lifted_cell.T,
        primitive.lattice.matrix @ primitive.lattice.matrix.T,
        atol=1e-8,
        rtol=1e-8,
    ):
        raise ValueError("Primitive metric does not match the unchanged original cell")
    mapped = Structure(Lattice(lifted_cell), primitive.species, primitive.frac_coords)
    mapped.make_supercell(integer)
    if mapped.composition != original.composition or len(mapped) != len(original):
        raise ValueError("Primitive candidate does not preserve the exact original composition")
    offset = -np.asarray(data.origin_shift) @ inverse
    positions = np.mod(mapped.frac_coords + offset, 1.0)
    species = {}
    for label, q in zip(mapped.species, positions):
        species.setdefault(label, []).append(q)
    result = original.copy()
    for site in result:
        site.frac_coords = species[site.specie].pop(0)
    # Exact input cell is retained by the copy, not reconstructed from lengths.
    observed = spglib.get_symmetry_dataset(
        (result.lattice.matrix, result.frac_coords, result.atomic_numbers),
        symprec=symprec,
        angle_tolerance=angle_tolerance,
    )
    if observed is None or int(observed.number) != int(initial.number):
        raise ValueError("Primitive candidate changes the exact input space group")
    return result
