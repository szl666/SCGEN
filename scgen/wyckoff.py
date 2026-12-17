# scgen/wyckoff.py
"""
Wyckoff position enumeration and handling
Complete implementation based on original get_wps.py
"""

import math
import os
from collections import Counter
from typing import List

import numpy as np
import sympy as sp
from numba import njit

from .expressions import explicit_multiplication


def _get_sco_symmetry_settings(geometry_policy="legacy"):
    """Shared symmetry tolerance for SCO-related workflows."""
    symprec = float(
        os.environ.get("SCGEN_SCO_SYMPREC", "0.001" if geometry_policy == "atomic" else "0.5")
    )
    angle_tol = float(
        os.environ.get("SCGEN_SCO_ANGLE_TOL", "0.1" if geometry_policy == "atomic" else "10")
    )
    return symprec, angle_tol


from pyxtal.symmetry import Group


@njit(cache=True)
def process_solutions(solutions, numIons, basis, freedoms, ids):
    num_solutions = solutions.shape[0]
    num_basis = len(basis)
    num_ions = len(numIons)
    # Each nonnegative entry is the number of orbit indices we may write.
    # Include invalid rows too: their prefixes can be written before rejection.
    max_ids_length = int(solutions.sum())
    ids_flat = np.zeros((max_ids_length,), dtype=np.int64)
    start_indices = np.zeros((num_solutions, num_ions), dtype=np.int64)
    end_indices = np.zeros((num_solutions, num_ions), dtype=np.int64)
    valid_solutions = np.zeros((num_solutions,), dtype=np.int64)
    idx = 0
    for s in range(num_solutions):
        solution = solutions[s].reshape(num_ions, num_basis)
        valid_solution = True
        for i in range(num_ions):
            start_indices[s, i] = idx
            for j in range(num_basis):
                if (not freedoms[j]) and solution[:, j].sum() > 1:
                    valid_solution = False
                    break
                elif solution[i, j] > 0:
                    count = solution[i, j]
                    ids_flat[idx : idx + count] = ids[j]
                    idx += count
            end_indices[s, i] = idx
            if not valid_solution:
                break
        valid_solutions[s] = valid_solution
    return ids_flat, start_indices, end_indices, valid_solutions


@njit(cache=True)
def cartesian_product(arr1, arr2):
    """Numba-accelerated Cartesian product for 2D arrays"""
    result = np.empty((arr1.shape[0] * arr2.shape[0], arr1.shape[1] + arr2.shape[1]), dtype=arr1.dtype)
    for i in range(arr1.shape[0]):
        for j in range(arr2.shape[0]):
            result[i * arr2.shape[0] + j, :] = np.concatenate((arr1[i, :], arr2[j, :]))
    return result


def compute_cartesian_product(list_solutions):
    """Compute Cartesian product of solution lists"""
    arrays = [np.array(lst) for lst in list_solutions]
    product = arrays[0]

    for next_array in arrays[1:]:
        product = cartesian_product(product, next_array)

    return product


@njit(cache=True)
def _fixed_occupancy_blocks(arrays, freedoms, max_rows):
    """DFS product order, rejecting only already-conflicting fixed positions."""
    species = len(arrays)
    columns = len(freedoms)
    next_rows = np.zeros(species, dtype=np.int64)
    selected = np.zeros(species, dtype=np.int64)
    occupied = np.zeros(columns, dtype=np.int64)
    current = np.zeros(species * columns, dtype=np.int64)
    block = np.empty((max_rows, species * columns), dtype=np.int64)
    depth, filled = 0, 0
    while depth >= 0:
        if depth == species:
            block[filled] = current
            filled += 1
            if filled == max_rows:
                yield block
                block = np.empty((max_rows, species * columns), dtype=np.int64)
                filled = 0
            depth -= 1
            for j in range(columns):
                if not freedoms[j]:
                    occupied[j] -= arrays[depth][selected[depth], j]
            continue
        if next_rows[depth] == len(arrays[depth]):
            next_rows[depth] = 0
            depth -= 1
            if depth >= 0:
                for j in range(columns):
                    if not freedoms[j]:
                        occupied[j] -= arrays[depth][selected[depth], j]
            continue
        row = next_rows[depth]
        next_rows[depth] += 1
        valid = True
        for j in range(columns):
            if not freedoms[j] and occupied[j] + arrays[depth][row, j] > 1:
                valid = False
                break
        if not valid:
            continue
        selected[depth] = row
        for j in range(columns):
            value = arrays[depth][row, j]
            current[depth * columns + j] = value
            if not freedoms[j]:
                occupied[j] += value
        depth += 1
        if depth < species:
            next_rows[depth] = 0
    if filled:
        yield block[:filled]


def _iter_solution_blocks(list_solutions, max_rows=8192, freedoms=None):
    """Yield the existing Cartesian order without materializing the full product.

    Small products still use the original native kernel. Mixed-radix indices
    recover exactly the same row order for larger products; no candidates are
    pruned or sampled in the default path. When freedoms are explicitly supplied,
    omit exactly the fixed-site conflicts that process_solutions rejects anyway.
    Nonnegative later occupancy cannot repair such an invalid prefix.
    """
    if max_rows < 1:
        raise ValueError("max_rows must be positive")
    arrays = [np.asarray(values) for values in list_solutions]
    total = math.prod(len(array) for array in arrays)
    if not total:
        return
    if freedoms is not None and not np.all(freedoms):
        from numba.typed import List as NumbaList

        freedom_array = np.asarray(freedoms, dtype=np.bool_)
        if any(array.ndim != 2 or array.shape[1] != len(freedom_array) for array in arrays):
            raise ValueError("Fixed-occupancy filtering needs equal-width species solutions")
        yield from _fixed_occupancy_blocks(NumbaList(arrays), freedom_array, max_rows)
        return
    if total <= max_rows:
        yield compute_cartesian_product(list_solutions)
        return
    strides = [math.prod(len(a) for a in arrays[i + 1 :]) for i in range(len(arrays))]
    for start in range(0, total, max_rows):
        rows = np.arange(start, min(start + max_rows, total), dtype=np.int64)
        yield np.concatenate(
            [array[(rows // stride) % len(array)] for array, stride in zip(arrays, strides)], axis=1
        )


@njit(cache=True)
def _bounded_weighted_solutions(basis, caps, target):
    """Only weighted-sum matches, in filtered itertools.product row order.

    The caller has already applied the legacy freedom and Nmax rules to caps.
    Integer suffix counts both size the exact output and prune impossible DFS
    branches. No full Cartesian-product array or Python tuple list is built.
    """
    columns = len(basis)
    ways = np.zeros((columns + 1, target + 1), dtype=np.int64)
    ways[columns, 0] = 1
    for column in range(columns - 1, -1, -1):
        weight = basis[column]
        for remainder in range(target + 1):
            count = 0
            for value in range(min(caps[column], remainder // weight) + 1):
                count += ways[column + 1, remainder - value * weight]
            ways[column, remainder] = count
    result = np.empty((ways[0, target], columns), dtype=np.int64)
    if not len(result) or not columns:
        return result
    chosen = np.zeros(columns, dtype=np.int64)
    next_value = np.zeros(columns, dtype=np.int64)
    remainder = np.zeros(columns + 1, dtype=np.int64)
    remainder[0] = target
    depth, row = 0, 0
    while depth >= 0:
        if depth == columns:
            result[row] = chosen
            row += 1
            depth -= 1
            continue
        value = next_value[depth]
        if value > min(caps[depth], remainder[depth] // basis[depth]):
            next_value[depth] = 0
            depth -= 1
            continue
        next_value[depth] += 1
        remaining = remainder[depth] - value * basis[depth]
        if not ways[depth + 1, remaining]:
            continue
        chosen[depth] = value
        remainder[depth + 1] = remaining
        depth += 1
        if depth < columns:
            next_value[depth] = 0
    return result


def list_wyckoff_combinations(
    group, numIons, quick=False, max_wp=None, min_wp=None, Nmax=10000000, _stop_after=None
):
    """
    List all possible Wyckoff position combinations

    Args:
        group: PyXTAL Group object
        numIons: List of atom counts for each element
        quick: Use quick enumeration for large search spaces
        max_wp: Maximum number of Wyckoff positions
        min_wp: Minimum number of Wyckoff positions
        Nmax: Maximum number of configurations
        _stop_after: Internal valid-prefix limit; None keeps the public uncapped result.

    Returns:
        List of Wyckoff position combinations
    """
    if _stop_after is not None and _stop_after < 1:
        raise ValueError("_stop_after must be positive or None")
    numIons = np.array(numIons)

    # Early feasibility checks
    if numIons.min() < group[-1].multiplicity:
        return []
    elif max_wp is not None and sum(numIons) > group[0].multiplicity * max_wp:
        return []

    # Build basis from Wyckoff positions
    basis = []
    letters = []
    freedoms = []
    ids = []

    for i, wp in enumerate(group):
        mul = wp.multiplicity
        letter = wp.letter
        freedom = np.trace(wp.ops[0].rotation_matrix) > 0

        if mul <= max(numIons):
            if quick:
                if mul in basis and freedom:
                    pass
                else:
                    basis.append(mul)
                    letters.append(letter)
                    freedoms.append(freedom)
                    ids.append(i)
            else:
                basis.append(mul)
                letters.append(letter)
                freedoms.append(freedom)
                ids.append(i)

    basis = np.array(basis)

    # Additional feasibility checks
    if np.min(numIons) < np.min(basis):
        return []
    elif np.mod(numIons, 2).sum() > 0 and np.mod(basis, 2).sum() == 0:
        return []

    # Calculate maximum solutions
    max_solutions = np.floor(numIons[:, None] / basis)
    for i in range(len(freedoms)):
        if not freedoms[i]:
            max_solutions[:, i] = 1

    if max_wp is not None:
        N_max = max_wp - (len(numIons) - 1)
        max_solutions[max_solutions > N_max] = N_max

    # Generate solution lists for each element
    list_solutions = []
    for i, numIon in enumerate(numIons):
        caps = []
        prod = 1
        for a in max_solutions[i]:
            if prod <= Nmax:
                d = int(a) + 1
                caps.append(d - 1)
                prod *= d
            else:
                caps.append(0)

        if any(cap < 0 for cap in caps):
            # A too-small max_wp historically makes range(d) empty. Its empty
            # product becomes shape (0,), and dot raises a shape error. Retain
            # that public exception behavior without materializing any product.
            np.empty((0,)).dot(basis)
        # Integer sums cannot equal a fractional ion count (legacy dot filter).
        if numIon != int(numIon):
            return []
        sub_solutions = _bounded_weighted_solutions(basis, np.asarray(caps, dtype=np.int64), int(numIon))
        list_solutions.append(sub_solutions.tolist())

        if len(sub_solutions) == 0:
            return []

    # Retain the native validation kernel, but bound its working set. This is
    # especially important for the kernel's conservative ids_flat allocation.
    numIons_int = np.array([int(x) for x in numIons], dtype=np.int32)
    freedom_array = np.array(freedoms, dtype=np.bool_)
    id_array = np.array(ids, dtype=np.int64)
    indices = []
    for solutions in _iter_solution_blocks(list_solutions, freedoms=freedom_array):
        if max_wp is not None:
            solutions = solutions[solutions.sum(axis=1) <= max_wp]
        if min_wp is not None:
            solutions = solutions[solutions.sum(axis=1) >= min_wp]
        if not len(solutions):
            continue
        ids_flat, start_indices, end_indices, valid_solutions = process_solutions(
            solutions, numIons_int, basis, freedom_array, id_array
        )
        for s in range(len(solutions)):
            if valid_solutions[s]:
                solution_indices = []
                for i in range(len(numIons_int)):
                    start_idx = start_indices[s, i]
                    end_idx = end_indices[s, i]
                    solution_indices.append(ids_flat[start_idx:end_idx].tolist())
                indices.append(solution_indices)
                if _stop_after is not None and len(indices) >= _stop_after:
                    break
        if _stop_after is not None and len(indices) >= _stop_after:
            break

    # Convert Wyckoff indices to position strings (matching original get_wps.py behavior)
    wp_list_index = indices
    # A group has few distinct positions, but they recur in thousands of
    # assignments. Render once; copy the list to preserve independent ownership.
    rendered_positions = {}
    for i, sublist in enumerate(wp_list_index):
        for j, item in enumerate(sublist):
            for k, index in enumerate(item):
                if index not in rendered_positions:
                    rendered_positions[index] = str(group.get_wyckoff_position(index)).split("\n")[1:]
                wp_list_index[i][j][k] = rendered_positions[index].copy()

    return wp_list_index


# Full enumeration switches to quick at this exact candidate count (legacy rule).
QUICK_THRESHOLD = 20000
# Memory guard for the uncapped pipeline path only. Above it the legacy Nmax
# cap is applied, with an explicit warning instead of a silent truncation.
MAX_UNCAPPED_CANDIDATES = 2000000


def count_wyckoff_combinations(group, numIons, quick=False):
    """Exact length of ``list_wyckoff_combinations(..., Nmax=inf)``; nothing is rendered.

    Same basis as the enumerator: positions with multiplicity <= max(count);
    quick drops a free position whose multiplicity is already in the basis.
    A fixed position contributes (1 + sum_i x_i**m): at most one species, once.
    A free position contributes prod_i 1/(1 - x_i**m). The coefficient at the
    element counts is the candidate count. Python integers cannot overflow.
    Not valid for the max_wp/min_wp filters, which the pipeline does not use.
    """
    from collections import defaultdict

    counts = [int(n) for n in numIons]
    if not counts or any(n <= 0 for n in counts):
        raise ValueError("Element counts must be a nonempty list of positive integers")
    positions, multiplicities = [], []
    for wp in group:
        multiplicity = int(wp.multiplicity)
        free = bool(np.trace(wp.ops[0].rotation_matrix) > 0)
        if multiplicity <= max(counts):
            if quick and free and multiplicity in multiplicities:
                continue
            multiplicities.append(multiplicity)
            positions.append((multiplicity, free))
    free_ways = []
    for target in counts:
        ways = [1] + [0] * target
        for multiplicity, free in positions:
            if free:
                for n in range(multiplicity, target + 1):
                    ways[n] += ways[n - multiplicity]
        free_ways.append(ways)
    occupied = {tuple(0 for _ in counts): 1}
    for multiplicity, free in positions:
        if free:
            continue
        following = defaultdict(int, occupied)
        for current, weight in occupied.items():
            for i, target in enumerate(counts):
                if current[i] + multiplicity <= target:
                    key = list(current)
                    key[i] += multiplicity
                    following[tuple(key)] += weight
        occupied = following
    return sum(
        weight * math.prod(free_ways[i][n - current[i]] for i, n in enumerate(counts))
        for current, weight in occupied.items()
    )


def _transform_coordinate(k, conventional_matrix, primitive_inverse):
    """Cache exact existing symbolic operations, including their evaluation order."""

    def truncate_small_numbers(expr, tol=1e-3):
        if expr.is_Number and abs(expr) < tol:
            return 0
        elif expr.is_Atom:
            return expr
        else:
            return expr.func(*[truncate_small_numbers(arg, tol) for arg in expr.args])

    def adjust_expression(expr, tol=1e-3):
        symbols_in_expr = expr.free_symbols
        constant_part, symbolic_part = expr.as_independent(*symbols_in_expr, as_Add=True)
        if symbolic_part != 0:
            adjusted_constant = sp.Mod(constant_part, 1)
            return symbolic_part + truncate_small_numbers(adjusted_constant, tol)
        else:
            return truncate_small_numbers(sp.Mod(constant_part, 1), tol)

    k = explicit_multiplication(k)
    expr_pri = sp.nsimplify(
        sp.Matrix([k.split(", ")]) * sp.Matrix(conventional_matrix) * sp.Matrix(primitive_inverse),
        tolerance=1e-4,
    )
    res_str = sp.Matrix([[adjust_expression(i) for i in expr_pri]])
    return str(res_str).replace("Matrix([", "").replace("])", "").replace("[", "").replace("]", "")


def process_wp(wp, conv, latt):
    """Process Wyckoff positions; preserve nested list ownership and exact strings."""
    conventional_matrix = tuple(tuple(row) for row in conv.lattice._matrix.tolist())
    primitive_inverse = tuple(tuple(row) for row in latt.inv_matrix.tolist())
    return [
        [
            [_transform_coordinate(k, conventional_matrix, primitive_inverse) for k in orbit]
            for orbit in species
        ]
        for species in wp
    ]


def extract_primitive_wp(original_list, reduce_factor):
    """Extract primitive Wyckoff positions"""
    output_list = []
    for sublist in original_list:
        new_sublist = []
        for item in sublist:
            half_length = len(item) // reduce_factor
            new_sublist.append(item[:half_length])
        output_list.append(new_sublist)
    return output_list


def get_possible_wyckoff_combination(
    ele_num: List[int], space_group: int, quick_enumerate: bool = False
) -> List:
    """Enumerate conventional-cell counts; return rendered candidates or [].

    Retains the legacy 20,000-candidate switch to quick enumeration. Quick mode
    merges free positions of equal multiplicity; it is not full enumeration.

    The switch is decided from the exact full count, and the selected mode is
    enumerated without the legacy raw-product Nmax cap, which used to drop
    candidates silently (and could hide a >= 20,000 full count). Only if the
    selected mode exceeds MAX_UNCAPPED_CANDIDATES is the cap applied, with a
    warning. Candidate, species and orbit order are unchanged.
    """
    if Group is None:
        raise ImportError("PyXtal is required for Wyckoff enumeration")
    counts = np.asarray(ele_num)
    if (
        counts.ndim != 1
        or not len(counts)
        or np.any(counts <= 0)
        or np.any(counts != counts.astype(int))
    ):
        raise ValueError("Element counts must be a nonempty list of positive integers")
    g = Group(space_group)
    expected = None
    try:
        # This helper already renders positions, including P1. Do not interpret
        # its strings a second time as PyXtal indices.
        quick = bool(quick_enumerate) or count_wyckoff_combinations(g, ele_num) >= QUICK_THRESHOLD
        expected = count_wyckoff_combinations(g, ele_num, quick=quick)
        if expected <= MAX_UNCAPPED_CANDIDATES:
            candidates = list_wyckoff_combinations(g, ele_num, quick=quick, Nmax=math.inf)
        else:
            import warnings

            warnings.warn(
                f"{expected} {'quick' if quick else 'full'} Wyckoff candidates for SG "
                f"{space_group} {list(ele_num)} exceed {MAX_UNCAPPED_CANDIDATES}; "
                "applying the legacy Nmax cap",
                RuntimeWarning,
            )
            expected = None
            candidates = list_wyckoff_combinations(g, ele_num, quick=quick)
    except Exception as error:
        # Keep the independent PyXtal fallback, with the same return contract.
        # An empty mathematical result is not an exception and is never replaced
        # by fabricated x/y/z coordinates.
        import warnings

        warnings.warn(f"Custom enumeration failed; using PyXtal: {error}", RuntimeWarning)
        indices = g.list_wyckoff_combinations(ele_num, quick=quick_enumerate)[2]
        if len(indices) >= 20000 and not quick_enumerate:
            indices = g.list_wyckoff_combinations(ele_num, quick=True)[2]
        return [
            [[str(g.get_wyckoff_position(i)).split("\n")[1:] for i in species] for species in candidate]
            for candidate in indices
        ]
    if expected is not None and len(candidates) != expected:
        raise RuntimeError(
            f"Wyckoff enumeration returned {len(candidates)} candidates; exact count is {expected}"
        )
    return candidates


def get_primitive_wps(struct, quick_enumerate=False, geometry_policy="atomic"):
    """Count standardized conventional sites and return primitive coordinates."""
    symprec, angle_tol = _get_sco_symmetry_settings(geometry_policy)
    from .crystal_geometry import pyxtal_setting_cells

    conventional, primitive, metadata = pyxtal_setting_cells(struct, symprec, angle_tol)
    counts = list(Counter(conventional.atomic_numbers).values())
    candidates = get_possible_wyckoff_combination(counts, metadata["spacegroup"], quick_enumerate)
    if not candidates:
        return candidates
    if len(conventional) != len(primitive):
        factor = Group(metadata["spacegroup"]).cellsize()
        candidates = [
            extract_primitive_wp(process_wp(candidate, conventional, primitive.lattice), factor)
            for candidate in candidates
        ]
    from .initial_sco_candidate import include_initial_assignment

    return include_initial_assignment(primitive, candidates)
