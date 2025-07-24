import re
import math
import torch
import pickle
import json
import time
import copy
import random
import argparse
import torch.nn as nn
import sympy as sp
import numpy as np
from pyxtal import pyxtal
from pyxtal.symmetry import Group
import warnings
from p_tqdm import p_map, p_umap
from pymatgen.io.ase import AseAtomsAdaptor
from torch.utils.data import Dataset, DataLoader
from pymatgen.core import Structure, Lattice
from torch.nn import CrossEntropyLoss
from torch.optim import Adam
from collections import Counter
from pymatgen.io.vasp.sets import *
from sklearn.model_selection import train_test_split
from ase.constraints import FixAtoms, FixedLine, FixedPlane,FixScaledParametricRelations
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from pyxtal import Group
from collections import Counter
from numba import njit

@njit
def process_solutions(solutions, numIons, basis, freedoms, ids):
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
                elif solution[i, j] > 0:
                    count = solution[i, j]
                    ids_flat[idx:idx+count] = ids[j]
                    idx += count
            end_indices[s, i] = idx
            if not valid_solution:
                break
        valid_solutions[s] = valid_solution
    return ids_flat, start_indices, end_indices, valid_solutions

@njit
def cartesian_product(arr1, arr2):
    result = np.empty((arr1.shape[0] * arr2.shape[0], arr1.shape[1] + arr2.shape[1]), dtype=arr1.dtype)
    for i in range(arr1.shape[0]):
        for j in range(arr2.shape[0]):
            result[i * arr2.shape[0] + j, :] = np.concatenate((arr1[i, :], arr2[j, :]))
    return result

def compute_cartesian_product(list_solutions):
    arrays = [np.array(lst) for lst in list_solutions]
    product = arrays[0]
    for next_array in arrays[1:]:
        product = cartesian_product(product, next_array)
    return product

def list_wyckoff_combinations(group, numIons, quick=False, max_wp=None, min_wp=None, Nmax=10000000):
    numIons = np.array(numIons)
    if numIons.min() < group[-1].multiplicity:
        return [], [], []
    elif max_wp is not None and sum(numIons) > group[0].multiplicity*max_wp:
        return [], [], []
    basis = [] # [8, 4, 4]
    letters = [] # ['c', 'b', 'a']
    freedoms = [] # [False, False, False]
    ids = [] # [2, 3, 4]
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
    if np.min(numIons) < np.min(basis):
        return [], []
    elif np.mod(numIons, 2).sum()>0 and np.mod(basis, 2).sum()==0:
        return [], [], []
    start_time = time.time()
    max_solutions = np.floor(numIons[:, None]/basis)
    for i in range(len(freedoms)):
        if not freedoms[i]:
            max_solutions[:, i] = 1
    if max_wp is not None:
        N_max = max_wp - (len(numIons) - 1)
        max_solutions[max_solutions > N_max] = N_max 
    list_solutions = []
    for i, numIon in enumerate(numIons):
        lists = []
        prod = 1
        for a in max_solutions[i]:
            if prod <= Nmax: #10000000:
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
    start_time = time.time()
    solutions = compute_cartesian_product(list_solutions)
    dim1 = solutions.shape[0]
    dim2 = np.prod(solutions.shape[1:])
    solutions = solutions.reshape([dim1, dim2])
    if max_wp is not None:
        solutions_total = solutions.sum(axis=1)
        solutions = solutions[solutions_total <= max_wp]
    if min_wp is not None:
        solutions_total = solutions.sum(axis=1)
        solutions = solutions[solutions_total >= min_wp]
    ids_flat, start_indices, end_indices, valid_solutions = process_solutions(solutions, numIons, basis, np.array(freedoms, dtype=np.bool_), np.array(ids, dtype=np.int64))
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

def estimate_wyckoff_combinations(space_group, numIons):
    group = Group(space_group)
    wyckoff_positions = group.Wyckoff_positions
    filtered_positions = [wp for wp in wyckoff_positions if wp.multiplicity <= max(numIons)]
    estimated_combinations = 1
    for n in numIons:
        count = sum([1 for wp in filtered_positions if wp.multiplicity <= n])
        estimated_combinations *= count
    return estimated_combinations

def get_wps_num(struct):
    sa = SpacegroupAnalyzer(struct, symprec=0.5, angle_tolerance=10)
    struct_con = sa.get_conventional_standard_structure()
    ele_num = list(Counter(struct_con.atomic_numbers).values())
    space_group = sa.get_space_group_number()
    num_combinations = estimate_wyckoff_combinations(space_group, ele_num)
    return num_combinations

def process_wp(wp, conv, latt):
    def truncate_small_numbers(expr, tol=1e-3):
        if expr.is_Number and abs(expr) < tol:
            return 0
        elif expr.is_Atom:
            return expr
        else:
            return expr.func(*[truncate_small_numbers(arg, tol) for arg in expr.args])
    def adjust_expression(expr,tol=1e-3):
        symbols_in_expr = expr.free_symbols
        constant_part, symbolic_part = expr.as_independent(*symbols_in_expr, as_Add=True)
        if symbolic_part != 0:
            adjusted_constant = sp.Mod(constant_part, 1)
            return symbolic_part + truncate_small_numbers(adjusted_constant,tol)
        else:
            return truncate_small_numbers(sp.Mod(constant_part, 1),tol)
        
    result_str = []
    for i in wp:
        expr_priss = []
        for j in i:
            expr_pris = []
            for k in j:
                k = k.replace('2x','2*x')
                k = k.replace('-2x','-2*x')
                expr_pri = sp.nsimplify(sp.Matrix([k.split(', ')]) * sp.Matrix(conv.lattice._matrix.tolist()) * sp.Matrix(latt.inv_matrix.tolist()), tolerance=1e-4)
                expr_pris.append(sp.Matrix([[adjust_expression(i) for i in expr_pri]]))
            expr_pris = [str(res_str).replace("Matrix([", "").replace("])", "").replace("[", "").replace("]", "") for res_str in expr_pris]
            expr_priss.append(expr_pris)
        result_str.append(expr_priss)
    return result_str

def extract_primitive_wp(original_list, reduce_factor):
        output_list = []
        for sublist in original_list:
            new_sublist = []
            for item in sublist:
                half_length = len(item) // reduce_factor  # 计算每个列表长度的一半
                new_sublist.append(item[:half_length])  # 取前半部分元素
            output_list.append(new_sublist)
        return output_list

def get_possible_wyckoff_combination(ele_num,space_group,quick_enumerate=False):
    g = Group(space_group)
    if space_group == 1:
        wp_list_index = g.list_wyckoff_combinations(ele_num)[2]
        if len(wp_list_index) >= 20000 and not quick_enumerate:
            wp_list_index = g.list_wyckoff_combinations(ele_num,quick=True)
    else:
        wp_list_index = list_wyckoff_combinations(g,ele_num,quick=quick_enumerate)
        if len(wp_list_index) >= 20000 and not quick_enumerate:
            wp_list_index = list_wyckoff_combinations(g,ele_num,quick=True)
    for i, sublist in enumerate(wp_list_index):
        for j, item in enumerate(sublist):
            for k, index in enumerate(item):
                wyckoff_output = str(g.get_wyckoff_position(index)).split('\n')[1:]
                wp_list_index[i][j][k] = wyckoff_output
    return wp_list_index

def get_primitive_wps(struct,quick_enumerate=False,parr=False):
    sa = SpacegroupAnalyzer(struct, symprec=0.5, angle_tolerance=10)
    struct_con = sa.get_conventional_standard_structure(
    international_monoclinic=True, keep_site_properties=False
    )
    ele_num = list(Counter(struct_con.atomic_numbers).values())
    space_group = sa.get_space_group_number()
    wp_list = get_possible_wyckoff_combination(ele_num, space_group,quick_enumerate=quick_enumerate)
    full_wp_list = copy.deepcopy(wp_list)
    g = Group(space_group)
    reduce_factor = g.cellsize()
    transf = sa.get_conventional_to_primitive_transformation_matrix()
    latt = Lattice(np.dot(transf, struct_con.lattice.matrix))
    x = sp.symbols('x')
    y = sp.symbols('y')
    z = sp.symbols('z')
    wp_list_len = len(full_wp_list)
    if len(struct_con) > len(sa.get_primitive_standard_structure()):
        if parr:
            result_strs = p_map(process_wp, full_wp_list, [struct_con]*wp_list_len, [latt]*wp_list_len)
        else:
            result_strs = [process_wp(wp, con, lat) for wp, con, lat in zip(full_wp_list, [struct_con]*wp_list_len, [latt]*wp_list_len)]
        primitive_wps = []
        for original_list in result_strs:
            original_list = extract_primitive_wp(original_list, reduce_factor)
            primitive_wps.append(original_list)
        return primitive_wps
    else:
        return wp_list

# with open('mp_val.pkl', 'rb') as file:
# # with open('structs.pkl', 'rb') as file:
#     structures = pickle.load(file)
# wps_num_res = p_map(get_wps_num, structures[0:1000])
# quick_enumerate = [True if num_combinations >= 500 else False for num_combinations in wps_num_res]
# # get_primitive_wps(struct)
# # primitive_wps_res_small = p_umap(get_primitive_wps, struct_small,orders_small,[False]*len(struct_small), [False]*len(struct_small))
# index = 0
# primitive_wps_res = []
# for struct,quick in zip(structures[0:1000],quick_enumerate):
#     primitive_wps_res.append(get_primitive_wps(struct,quick_enumerate=quick, parr=True))
#     index += 1
#     with open('primitive_wps_res.pkl', 'wb') as f:
#         pickle.dump(primitive_wps_res, f)
    # if index%10 == 0:
    #     np.save('primitive_wps_res.npy', primitive_wps_res)
# primitive_wps_res = [get_primitive_wps(struct,quick_enumerate=quick, parr=True) for struct,quick in zip(structures[0:10],quick_enumerate)]
# primitive_wps_res = p_umap(get_primitive_wps, structures[:10],list(range(len(structures[:10]))),quick_enumerate)
        
def main(start, end, indexs):
    with open('mp_val.pkl', 'rb') as file:
        structures = pickle.load(file)
    wps_num_res = p_map(get_wps_num, structures[start:end])
    quick_enumerate = [True if num_combinations >= 500 else False for num_combinations in wps_num_res]
    index = 0
    primitive_wps_res = []
    for struct,quick in zip(structures[start:end],quick_enumerate):
        primitive_wps_res.append(get_primitive_wps(struct,quick_enumerate=quick, parr=True))
        index += 1
        with open(f'primitive_wps_res{indexs}.pkl', 'wb') as f:
            pickle.dump(primitive_wps_res, f)
    # 处理 search_structs 的结果

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Process some integers.')
    parser.add_argument('start', type=int, help='Start index for structures and primitive_wps_res')
    parser.add_argument('end', type=int, help='End index for structures and primitive_wps_res')
    parser.add_argument('indexs', type=int, help='Number of maximum steps for bat_search')

    args = parser.parse_args()

    main(args.start, args.end, args.indexs)