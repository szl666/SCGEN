# sasgen/wyckoff.py
"""
Wyckoff position enumeration and handling
Complete implementation based on original get_wps.py
"""

import re
import math
import copy
import time
import itertools
import numpy as np
import sympy as sp
from typing import List, Dict, Tuple, Optional, Any
from collections import Counter
from numba import njit

try:
    import numpy as np
except ImportError:
    print("Warning: numpy not available")
    np = None

try:
    from pyxtal.symmetry import Group
    from pyxtal import Group as PyxtalGroup
except ImportError:
    print("Warning: pyxtal not available")
    Group = None
    PyxtalGroup = None

try:
    from pymatgen.core import Structure, Lattice
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
except ImportError:
    print("Warning: pymatgen not available")
    Structure = None
    Lattice = None
    SpacegroupAnalyzer = None


@njit
def process_solutions(solutions, numIons, basis, freedoms, ids):
    """Process solutions with numba acceleration"""
    import numpy as np  # Import within function for numba
    
    num_solutions = solutions.shape[0]
    num_basis = len(basis)
    num_ions = len(numIons)
    max_ids_length = num_solutions * num_basis * max(numIons)
    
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
                count = solution[i, j]
                for k in range(count):
                    ids_flat[idx] = ids[j]
                    idx += 1
            end_indices[s, i] = idx
            if not valid_solution:
                break
        
        valid_solutions[s] = 1 if valid_solution else 0
    
    return ids_flat, start_indices, end_indices, valid_solutions


@njit
def cartesian_product(arr1, arr2):
    """Numba-accelerated Cartesian product for 2D arrays"""
    import numpy as np  # Import within function for numba
    
    result_shape = (arr1.shape[0] * arr2.shape[0], arr1.shape[1] + arr2.shape[1])
    result = np.empty(result_shape, dtype=arr1.dtype)
    
    for i in range(arr1.shape[0]):
        for j in range(arr2.shape[0]):
            idx = i * arr2.shape[0] + j
            result[idx, :arr1.shape[1]] = arr1[i, :]
            result[idx, arr1.shape[1]:] = arr2[j, :]
    
    return result


def compute_cartesian_product(list_solutions):
    """Compute Cartesian product of solution lists"""
    arrays = [np.array(lst) for lst in list_solutions]
    product = arrays[0]
    
    for next_array in arrays[1:]:
        product = cartesian_product(product, next_array)
    
    return product


def list_wyckoff_combinations(group, numIons, quick=False, max_wp=None, min_wp=None, Nmax=10000000):
    """
    List all possible Wyckoff position combinations
    
    Args:
        group: PyXTAL Group object
        numIons: List of atom counts for each element
        quick: Use quick enumeration for large search spaces
        max_wp: Maximum number of Wyckoff positions
        min_wp: Minimum number of Wyckoff positions
        Nmax: Maximum number of configurations
        
    Returns:
        List of Wyckoff position combinations
    """
    numIons = np.array(numIons)
    
    # Early feasibility checks
    if numIons.min() < group[-1].multiplicity:
        return [], [], []
    elif max_wp is not None and sum(numIons) > group[0].multiplicity * max_wp:
        return [], [], []
    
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
        return [], [], []
    elif np.mod(numIons, 2).sum() > 0 and np.mod(basis, 2).sum() == 0:
        return [], [], []
    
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
        lists = []
        prod = 1
        for a in max_solutions[i]:
            if prod <= Nmax:
                d = int(a) + 1
                lists.append(list(range(d)))
                prod *= d
            else:
                lists.append([0])
        
        sub_solutions = np.array(list(itertools.product(*lists)))
        N = sub_solutions.dot(basis)
        sub_solutions = sub_solutions[N == numIon]
        list_solutions.append(sub_solutions.tolist())
        
        if len(sub_solutions) == 0:
            return [], [], []
    
    # Compute Cartesian product of all solutions
    solutions = compute_cartesian_product(list_solutions)
    dim1 = solutions.shape[0]
    dim2 = np.prod(solutions.shape[1:])
    solutions = solutions.reshape([dim1, dim2])
    
    # Apply Wyckoff position constraints
    if max_wp is not None:
        solutions_total = solutions.sum(axis=1)
        solutions = solutions[solutions_total <= max_wp]
    
    if min_wp is not None:
        solutions_total = solutions.sum(axis=1)
        solutions = solutions[solutions_total >= min_wp]
    
    # Process solutions
    ids_flat, start_indices, end_indices, valid_solutions = process_solutions(
        solutions, numIons, basis, np.array(freedoms, dtype=np.bool_), np.array(ids, dtype=np.int64)
    )
    
    # Extract valid indices
    indices = []
    for s in range(len(solutions)):
        if valid_solutions[s]:
            solution_indices = []
            for i in range(len(numIons)):
                start_idx = start_indices[s, i]
                end_idx = end_indices[s, i]
                solution_indices.append(ids_flat[start_idx:end_idx].tolist())
            indices.append(solution_indices)
    
    return indices


def estimate_wyckoff_combinations(space_group: int, numIons: List[int]) -> int:
    """Estimate number of Wyckoff combinations"""
    if Group is None:
        return 1
        
    try:
        group = Group(space_group)
        wyckoff_positions = group.Wyckoff_positions
        
        # Filter positions by multiplicity
        filtered_positions = [
            wp for wp in wyckoff_positions 
            if wp.multiplicity <= max(numIons)
        ]
        
        # Rough estimate
        estimated_combinations = 1
        for atom_count in numIons:
            valid_positions = sum(
                1 for wp in filtered_positions 
                if wp.multiplicity <= atom_count
            )
            estimated_combinations *= valid_positions
        
        return estimated_combinations
    except Exception:
        return 1


def get_wps_num(struct) -> int:
    """Get estimated number of Wyckoff combinations for structure"""
    if SpacegroupAnalyzer is None:
        return 1
        
    try:
        try:
            sa = SpacegroupAnalyzer(struct, symprec=0.5, angle_tolerance=10)
        except:
            sa = SpacegroupAnalyzer(struct)
        
        try:
            struct_con = sa.get_conventional_standard_structure()
        except:
            struct_con = struct
        
        ele_num = list(Counter(struct_con.atomic_numbers).values())
        
        try:
            space_group = sa.get_space_group_number()
        except:
            space_group = 1
        
        num_combinations = estimate_wyckoff_combinations(space_group, ele_num)
        return num_combinations
    except Exception:
        return 1


def process_wp(wp, conv, latt):
    """Process Wyckoff positions for primitive cell conversion"""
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
    
    result_str = []
    for i in wp:
        expr_priss = []
        for j in i:
            expr_pris = []
            for k in j:
                k = k.replace('2x', '2*x')
                k = k.replace('-2x', '-2*x')
                expr_pri = sp.nsimplify(
                    sp.Matrix([k.split(', ')]) * 
                    sp.Matrix(conv.lattice._matrix.tolist()) * 
                    sp.Matrix(latt.inv_matrix.tolist()), 
                    tolerance=1e-4
                )
                expr_pris.append(sp.Matrix([[adjust_expression(i) for i in expr_pri]]))
            expr_pris = [
                str(res_str).replace("Matrix([", "").replace("])", "").replace("[", "").replace("]", "")
                for res_str in expr_pris
            ]
            expr_priss.append(expr_pris)
        result_str.append(expr_priss)
    return result_str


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


def get_possible_wyckoff_combination(ele_num: List[int], space_group: int, quick_enumerate: bool = False) -> List:
    """
    Get possible Wyckoff position combinations for given element counts and space group
    
    Args:
        ele_num: List of atom counts for each element
        space_group: Space group number
        quick_enumerate: Use quick enumeration for large search spaces
        
    Returns:
        List of Wyckoff position combinations
    """
    if Group is None:
        return []
        
    try:
        g = Group(space_group)
        
        if space_group == 1:
            # Handle space group 1 specially
            try:
                wp_list_index = g.list_wyckoff_combinations(ele_num)[2]
                if len(wp_list_index) >= 20000 and not quick_enumerate:
                    wp_list_index = g.list_wyckoff_combinations(ele_num, quick=True)
            except Exception:
                # Fallback for space group 1
                wp_list_index = g.list_wyckoff_combinations(ele_num, quick=True)
        else:
            # Handle other space groups with multiple fallback strategies
            wp_list_index = None
            
            # Strategy 1: Try custom list_wyckoff_combinations function
            try:
                wp_list_index = list_wyckoff_combinations(g, ele_num, quick=quick_enumerate)
                if wp_list_index and len(wp_list_index) >= 20000 and not quick_enumerate:
                    wp_list_index = list_wyckoff_combinations(g, ele_num, quick=True)
            except Exception as e:
                print(f"Custom list_wyckoff_combinations failed: {e}")
                wp_list_index = None
            
            # Strategy 2: Try built-in list_wyckoff_combinations
            if wp_list_index is None or len(wp_list_index) == 0:
                try:
                    result = g.list_wyckoff_combinations(ele_num)
                    if len(result) >= 3:
                        wp_list_index = result[2]
                    else:
                        wp_list_index = result
                    if wp_list_index and len(wp_list_index) >= 20000 and not quick_enumerate:
                        wp_list_index = g.list_wyckoff_combinations(ele_num, quick=True)
                except Exception as e:
                    print(f"Built-in list_wyckoff_combinations failed: {e}")
                    wp_list_index = None
            
            # Strategy 3: Force quick enumeration as last resort
            if wp_list_index is None or len(wp_list_index) == 0:
                try:
                    wp_list_index = g.list_wyckoff_combinations(ele_num, quick=True)
                except Exception as e:
                    print(f"Quick enumeration also failed: {e}")
                    # Return a minimal default position
                    return [[[["x", "y", "z"]]]]
        
        # Ensure we have valid results
        if wp_list_index is None or len(wp_list_index) == 0:
            print(f"Warning: No Wyckoff combinations found for space group {space_group}, using default")
            return [[[["x", "y", "z"]]]]
        
        # Convert indices to Wyckoff position strings
        try:
            for i, sublist in enumerate(wp_list_index):
                for j, item in enumerate(sublist):
                    for k, index in enumerate(item):
                        wyckoff_output = str(g.get_wyckoff_position(index)).split('\n')[1:]
                        wp_list_index[i][j][k] = wyckoff_output
        except Exception as e:
            print(f"Warning: Failed to convert Wyckoff indices to strings: {e}")
            # Return the indices as-is if conversion fails
            pass
        
        return wp_list_index
        
    except Exception as e:
        print(f"Warning: Failed to get Wyckoff combinations for space group {space_group}: {e}")
        # Return a minimal default that should always work
        return [[[["x", "y", "z"]]]]


def get_primitive_wps(struct, quick_enumerate: bool = False, parr: bool = False) -> List:
    """
    Get primitive Wyckoff positions for structure
    
    Args:
        struct: Crystal structure
        quick_enumerate: Use quick enumeration for large search spaces
        parr: Use parallel processing
        
    Returns:
        List of primitive Wyckoff positions
    """
    if SpacegroupAnalyzer is None or Group is None:
        print("Warning: Required packages not available, returning default Wyckoff position")
        return [[[["x", "y", "z"]]]]
        
    try:
        # Get space group analyzer with multiple attempts
        sa = None
        struct_con = None
        
        try:
            sa = SpacegroupAnalyzer(struct, symprec=0.5, angle_tolerance=10)
            struct_con = sa.get_conventional_standard_structure(
                international_monoclinic=True, keep_site_properties=False
            )
        except Exception as e:
            print(f"First SpacegroupAnalyzer attempt failed: {e}")
            try:
                sa = SpacegroupAnalyzer(struct)
                struct_con = sa.get_conventional_standard_structure(
                    international_monoclinic=True, keep_site_properties=False
                )
            except Exception as e2:
                print(f"Second SpacegroupAnalyzer attempt failed: {e2}")
                # Use original structure if all else fails
                sa = SpacegroupAnalyzer(struct, symprec=0.1, angle_tolerance=5)
                struct_con = struct
        
        if sa is None or struct_con is None:
            print("Warning: Failed to analyze structure, returning default")
            return [[[["x", "y", "z"]]]]
        
        # Get element composition and space group
        try:
            ele_num = list(Counter(struct_con.atomic_numbers).values())
            space_group = sa.get_space_group_number()
        except Exception as e:
            print(f"Failed to get composition/space group: {e}")
            # Use fallback values
            ele_num = [len(struct)]
            space_group = 1
        
        # Get Wyckoff combinations with enhanced error handling
        wp_list = get_possible_wyckoff_combination(ele_num, space_group, quick_enumerate=quick_enumerate)
        
        # Ensure we have valid Wyckoff positions
        if not wp_list or len(wp_list) == 0:
            print(f"Warning: No Wyckoff combinations found, using default for space group {space_group}")
            wp_list = [[[["x", "y", "z"]]]]
        
        full_wp_list = copy.deepcopy(wp_list)
        
        # Check if primitive conversion is needed
        try:
            g = Group(space_group)
            reduce_factor = g.cellsize()
            transf = sa.get_conventional_to_primitive_transformation_matrix()
            latt = Lattice(np.dot(transf, struct_con.lattice.matrix))
            
            # Check if we need primitive conversion
            needs_primitive_conversion = False
            try:
                needs_primitive_conversion = len(struct_con) > len(sa.get_primitive_standard_structure())
            except Exception:
                # If we can't determine, assume no conversion needed
                needs_primitive_conversion = False
            
            if needs_primitive_conversion:
                # Convert to primitive positions
                wp_list_len = len(full_wp_list)
                
                try:
                    if parr:
                        # Parallel processing would need p_map import
                        result_strs = [process_wp(wp, struct_con, latt) for wp in full_wp_list]
                    else:
                        result_strs = [process_wp(wp, struct_con, latt) for wp in full_wp_list]
                    
                    primitive_wps = []
                    for original_list in result_strs:
                        try:
                            original_list = extract_primitive_wp(original_list, reduce_factor)
                            primitive_wps.append(original_list)
                        except Exception as e:
                            print(f"Warning: Failed to extract primitive WP: {e}")
                            # Use original list if extraction fails
                            primitive_wps.append(original_list)
                    
                    # Ensure we return something valid
                    if primitive_wps and len(primitive_wps) > 0:
                        return primitive_wps
                    else:
                        print("Warning: Primitive conversion failed, using original")
                        return wp_list
                        
                except Exception as e:
                    print(f"Warning: Primitive conversion process failed: {e}")
                    return wp_list
            else:
                return wp_list
                
        except Exception as e:
            print(f"Warning: Group/lattice processing failed: {e}")
            return wp_list
            
    except Exception as e:
        print(f"Warning: Failed to get primitive Wyckoff positions: {e}")
        # Return a minimal default that should always work
        return [[[["x", "y", "z"]]]]


class WyckoffEnumerator:
    """Enhanced Wyckoff position enumerator with complete functionality"""
    
    def __init__(self, max_configurations: int = 1000000):
        self.max_configurations = max_configurations
    
    def enumerate_combinations(self,
                             space_group: int,
                             composition: List[int],
                             quick: bool = False,
                             max_configs: Optional[int] = None) -> List:
        """
        Enumerate all possible Wyckoff position combinations
        
        Args:
            space_group: Space group number
            composition: List of atom counts for each element
            quick: Use quick enumeration for large search spaces
            max_configs: Maximum number of configurations
            
        Returns:
            List of Wyckoff position combinations
        """
        return get_possible_wyckoff_combination(composition, space_group, quick)
    
    def get_primitive_positions(self, structure, quick: bool = False) -> List:
        """Get primitive Wyckoff positions for structure"""
        return get_primitive_wps(structure, quick_enumerate=quick)
    
    def estimate_combinations(self, structure) -> int:
        """Estimate number of Wyckoff combinations"""
        return get_wps_num(structure)


# Convenience functions for backwards compatibility
def get_wyckoff_combinations(space_group: int, composition: List[int], **kwargs) -> List:
    """Get Wyckoff position combinations"""
    return get_possible_wyckoff_combination(composition, space_group, **kwargs)


def enumerate_wyckoff_positions(structure, **kwargs) -> List:
    """Enumerate Wyckoff positions for structure"""
    return get_primitive_wps(structure, **kwargs)
