import re
import os
import pickle
import json
import argparse
import time
import optuna
import numpy as np
from pyxtal import pyxtal
import warnings
from functools import partial
from p_tqdm import p_map, p_umap
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.core import Structure, Lattice
from NN_model.orig_megnet import OrigMEGNet
from ase.constraints import FixAtoms, FixedLine, FixedPlane,FixScaledParametricRelations
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from symgen_relaxer import Relaxer        
import multiprocessing

class coordinates_opt_batch:
    def __init__(self, structs,wps_lists,save_traj=False,traj_path = ''):
        self.model_path = '/data/home/jlwang/workspace/zlsong/symgen/val_mae_00012_0.016122.hdf5'
        self.nn_model = OrigMEGNet.from_file(self.model_path)
        self.relaxer = Relaxer(relax_cell=False)
        try:
            self.structs = [SpacegroupAnalyzer(struct, symprec=0.5, angle_tolerance=10).get_conventional_standard_structure() for struct in structs]
        except:
            self.structs = [SpacegroupAnalyzer(struct).get_conventional_standard_structure() for struct in structs]
        try:
            self.primitive_search = [False if len(SpacegroupAnalyzer(struct, symprec=0.5, angle_tolerance=10).get_primitive_standard_structure()) == len(struct) else True for struct in structs]
            self.structs = [struct if not primitive_search else SpacegroupAnalyzer(struct, symprec=0.5, angle_tolerance=10).get_primitive_standard_structure() for struct,primitive_search in zip(structs,self.primitive_search)]
        except:
            self.primitive_search = [False if len(SpacegroupAnalyzer(struct).get_primitive_standard_structure()) == len(struct) else True for struct in structs]
            self.structs = [struct if not primitive_search else SpacegroupAnalyzer(struct).get_primitive_standard_structure() for struct,primitive_search in zip(structs,self.primitive_search)]
        self.atom_nums = [len(struct) for struct in self.structs]
        self.atom_nums_lists = [list(range(atom_num)) for atom_num in self.atom_nums]
        self.save_traj=save_traj
        self.traj_path = traj_path
        self.step = 0
        self.current_path = os.getcwd()
        self.wp_lists = wps_lists
        self.max_wyckoffs_counts = [len(wp_list) for wp_list in self.wp_lists]
        # print('max_wyckoffs_counts: ',self.max_wyckoffs_counts)
        # print(len(self.max_wyckoffs_counts))
        # print(len(self.structs))

    @staticmethod
    def check_substring_in_list(substring, string_list):
        pattern = re.compile(r'\b' + re.escape(substring) + r'\b')
        return any(pattern.search(string) for string in string_list)
            
    def save_POSCAR(self,name):
        os.chdir(self.traj_path)
        poscar = Poscar(self.struct)
        poscar.write_file(name)
        os.chdir(self.current_path)

    def get_relax_struct(self,struct,constraints,verbose=False):
        atoms = self.relaxer.ase_adaptor.get_atoms(struct)
        atoms.set_constraint(constraints)
        result = self.relaxer.relax(atoms, verbose=verbose)
        return result['final_structure']
    
    def get_energy_forces(self,struct):
        atoms = AseAtomsAdaptor.get_atoms(struct)
        graph = self.relaxer.potential.graph_converter(atoms)
        graph_list = graph.as_tf().as_list()
        results = self.relaxer.potential.get_efs_tensor(graph_list, include_stresses=True)
        energy = results[0].numpy().ravel()[0]
        forces = results[1].numpy()
        return energy, forces

    def predict_target(self,atom_pos,constraints,index):
        for site, pos in zip(self.structs[index], atom_pos):
                site.frac_coords = pos
        self.structs[index] = self.get_relax_struct(self.structs[index],constraints)
        penalty = self.calculate_penalty(self.structs[index])
        _, forces = self.get_energy_forces(self.structs[index])
        if self.save_traj:
            self.save_POSCAR('POSCAR_'+str(self.step))
        self.step += 1 
        return abs(np.max(forces))+abs(np.min(forces))+self.nn_model.predict_structure(self.structs[index]).reshape(-1)[0]+penalty
        # return abs(np.max(forces))+abs(np.min(forces))

    def calculate_penalty(self,struct):
        penalty = 0
        min_distance = 1  # Minimum allowed distance in Ångströms
        # Iterate over all pairs of atoms and calculate distances
        for i in range(len(struct)):
            for j in range(i+1, len(struct)):
                distance = struct.get_distance(i, j)
                if distance < min_distance:
                    penalty = 100
                    break
        # You can also incorporate force-based penalties here
        return penalty

    def get_opt_params(self,wp,index):
        Wyckoff_pos  = self.wp_lists[index][int(wp)]
        expressions = [];params=set()
        count_conventional = 0; count_primitive = 0
        for i, wp_i in enumerate(Wyckoff_pos):
            for wp_i_j in wp_i:
                count_conventional += 1
                for ex_i_j_k in wp_i_j:
                    count_primitive += 1
                    ex_i_j_k = ex_i_j_k.replace('2x','2*x')
                    ex_i_j_k = ex_i_j_k.replace('-2x','-2*x')
                    for pos_atr in ['x','y','z']:
                        if pos_atr in ex_i_j_k:
                            if self.primitive_search[index]:
                                params.add(pos_atr + str(count_primitive))
                                ex_i_j_k = ex_i_j_k.replace(pos_atr, pos_atr + str(count_primitive))
                            else: 
                                params.add(pos_atr + str(count_conventional))
                                ex_i_j_k = ex_i_j_k.replace(pos_atr, pos_atr + str(count_conventional))
                    expressions.extend(ex_i_j_k.split(', '))
        return expressions,sorted(list(params))
    
    def get_coordinates(self,expressions, params, param_values=None, best_params=None):
        expressions_new = np.array(expressions).reshape(int(len(expressions)/3), 3)
        coordinates = []
        for coordinate in expressions_new:
            coordinate_str = ', '.join(coordinate)
            for param in params:
                if self.check_substring_in_list(param, coordinate):
                    if not best_params:
                        coordinate_str = coordinate_str.replace(param, str(param_values[param]))
                    else:
                        coordinate_str = coordinate_str.replace(param, str(best_params[param]))
            coordinates.append(list(eval(coordinate_str)))
        return coordinates

    def objective(self, trial,struct_index):
        wp = trial.suggest_int('wp', 0, self.max_wyckoffs_counts[struct_index]-1)
        expressions, params = self.get_opt_params(wp,struct_index)
        param_values = {}
        for param_str in params:
            param_values[param_str] = trial.suggest_float(param_str, 0, 1)
        atom_pos = self.get_coordinates(expressions, params, param_values)
        constraints = FixScaledParametricRelations.from_expressions(self.atom_nums_lists[struct_index], params, expressions)
        target = self.predict_target(atom_pos, constraints,struct_index)
        return target

    def search(self,max_step, struct_index):        
        try:
            sampler = optuna.samplers.TPESampler(n_startup_trials=50)
            study = optuna.create_study(sampler=sampler, direction='minimize')
            objective_fun = partial(self.objective, struct_index=struct_index)
            study.optimize(objective_fun, n_trials=max_step,show_progress_bar=False)
            best_params = study.best_params
            expressions, params = self.get_opt_params(best_params['wp'],struct_index)
            atom_pos = self.get_coordinates(expressions,params,best_params=best_params)
            constraints = FixScaledParametricRelations.from_expressions(self.atom_nums_lists[struct_index],params, expressions)
            for site, pos in zip(self.structs[struct_index], atom_pos):
                    site.frac_coords = pos
            self.structs[struct_index] = self.get_relax_struct(self.structs[struct_index],constraints)
        except:
            pass
        return self.structs[struct_index]

    def bat_search(self,max_step,indexs):
        # for struct_index in range(len(self.structs)):
        # search_structs = p_map(self.search, [max_step]*len(self.structs), list(range(len(self.structs))))
        search_structs = []
        for struct_index in range(len(self.structs)):
            try:
                search_structs.append(self.search(max_step,struct_index))
            except:
                print('struct_index: ',struct_index,' failed')
                search_structs.append(self.structs[struct_index])
            # if struct_index%5 == 0:
            structures_dict = [s.as_dict() for s in search_structs]
            structures_json = json.dumps(structures_dict)
            with open(f'search_structs{indexs}.json', 'w') as file:
                file.write(structures_json)
        return search_structs

def main(struct_file,start, end, indexs):
    with open(struct_file, 'rb') as file:
        structures = pickle.load(file)
    with open(f'primitive_wps_res{indexs}.pkl', 'rb') as file:
        primitive_wps_res = pickle.load(file)
    hp = coordinates_opt_batch(structures[start:end+1], primitive_wps_res)
    search_structs = hp.bat_search(100,indexs)
    # 处理 search_structs 的结果

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Process some integers.')
    parser.add_argument('struct_file', type=str, help='Path to the structures')
    parser.add_argument('start', type=int, help='Start index for structures and primitive_wps_res')
    parser.add_argument('end', type=int, help='End index for structures and primitive_wps_res')
    parser.add_argument('indexs', type=int, help='Number of maximum steps for bat_search')

    args = parser.parse_args()

    main(args.struct_file,args.start, args.end, args.indexs)
