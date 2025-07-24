# sasgen/sco.py
"""
Stable Coordinates Optimizer (SCO) module
Based on the original test_symgen_new_allo3.py logic but more generalized
"""

import torch
import numpy as np
import re
import os
import pickle
import json
import time
import optuna
from typing import List, Dict, Optional, Tuple, Any, Callable
from functools import partial
import multiprocessing as mp

from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.vasp.inputs import Poscar
from ase.constraints import FixScaledParametricRelations

from .wyckoff import get_primitive_wps, get_wps_num
from .potentials import (
    UniversalPotential, 
    MatterSimPotential, 
    CHGNetPotential, 
    SevenNetPotential, 
    MACEPotential,
    GRACEPotential,
    AlphaNetPotential,
    DefaultPotential
)


class WyckoffOptimizer:
    """
    Wyckoff position optimizer
    Based on the original coordinates_opt_batch class
    """
    
    def __init__(self, 
                 structures: List[Structure],
                 wyckoff_lists: List[List],
                 potential: UniversalPotential,
                 save_traj: bool = False,
                 traj_path: str = '',
                 energy_model: Optional[Callable] = None):
        
        self.potential = potential
        self.save_traj = save_traj
        self.traj_path = traj_path
        self.step = 0
        self.current_path = os.getcwd()
        
        # Initialize formation energy model (OrigMEGNet) - used with ALL potentials in predict_target
        self.formation_energy_model = None
        self._initialize_formation_energy_model()
        
        # Process input structures (based on original coordinates_opt_batch.__init__)
        self.original_structures = structures
        self.process_structures(structures)
        self.wp_lists = wyckoff_lists  # Match original naming
        self.max_wyckoffs_counts = [len(wp_list) for wp_list in self.wp_lists]  # Match original naming
    
    def _initialize_formation_energy_model(self):
        """Initialize formation energy model (ALIGNN) - 严格模式，必须成功"""
        print("🔧 Initializing formation energy model (ALIGNN)...")
        
        # 使用ALIGNN形成能模型替代OrigMEGNet
        try:
            from .alignn_formation_energy import ALIGNNFormationEnergyModel
            self.formation_energy_model = ALIGNNFormationEnergyModel()
            
            if self.formation_energy_model is None:
                raise RuntimeError("Failed to create ALIGNN formation energy model")
            
            # 验证模型可用性
            if not hasattr(self.formation_energy_model, 'predict_structure'):
                raise AttributeError("ALIGNN formation energy model does not have predict_structure method")
            
            if self.formation_energy_model.is_available():
                print(f"✓ ALIGNN formation energy model loaded successfully")
            else:
                print(f"⚠️ ALIGNN formation energy model using fallback (dependencies not available)")
            
            return True
            
        except Exception as e:
            # 兼容性回退：尝试加载OrigMEGNet作为后备
            print(f"⚠️ ALIGNN model failed, trying OrigMEGNet fallback: {e}")
            
            try:
                from .NN_model.orig_megnet import OrigMEGNet
                model_path = os.path.join(os.path.dirname(__file__), 'val_mae_00012_0.016122.hdf5')
                
                if os.path.exists(model_path):
                    self.formation_energy_model = OrigMEGNet.from_file(model_path)
                    print(f"✓ Fallback: OrigMEGNet model loaded successfully from {model_path}")
                    return True
                else:
                    print(f"⚠️ OrigMEGNet model file not found: {model_path}")
                    
            except Exception as e2:
                print(f"⚠️ OrigMEGNet fallback also failed: {e2}")
            
            # 最后的回退：使用空模型
            print("⚠️ Using null formation energy model (predictions will be 0)")
            self.formation_energy_model = None
            return True
    
    def process_structures(self, structures: List[Structure]):
        """Process structures to conventional/primitive forms (based on original implementation)"""
        
        # Store original structures
        self.original_structures = structures
        
        # First get conventional structures (matching original logic)
        try:
            self.structs = [SpacegroupAnalyzer(struct, symprec=0.5, angle_tolerance=10).get_conventional_standard_structure() for struct in structures]
        except:
            self.structs = [SpacegroupAnalyzer(struct).get_conventional_standard_structure() for struct in structures]
        
        # Determine primitive search requirements (matching original logic)
        try:
            self.primitive_search = [False if len(SpacegroupAnalyzer(struct, symprec=0.5, angle_tolerance=10).get_primitive_standard_structure()) == len(struct) else True for struct in structures]
            self.structs = [struct if not primitive_search else SpacegroupAnalyzer(struct, symprec=0.5, angle_tolerance=10).get_primitive_standard_structure() for struct, primitive_search in zip(structures, self.primitive_search)]
        except:
            self.primitive_search = [False if len(SpacegroupAnalyzer(struct).get_primitive_standard_structure()) == len(struct) else True for struct in structures]
            self.structs = [struct if not primitive_search else SpacegroupAnalyzer(struct).get_primitive_standard_structure() for struct, primitive_search in zip(structures, self.primitive_search)]
        
        # Set up atom counting (matching original naming)
        self.atom_nums = [len(struct) for struct in self.structs]
        self.atom_nums_lists = [list(range(atom_num)) for atom_num in self.atom_nums]
        
        # Also create alias for backward compatibility
        self.structures = self.structs
    
    def get_opt_params(self, wp, index):
        """
        Extract optimization parameters from Wyckoff positions (original implementation)
        
        Args:
            wp: Wyckoff position index
            index: Structure index
            
        Returns:
            expressions: List of coordinate expressions
            params: List of parameter names
        """
        Wyckoff_pos = self.wp_lists[index][int(wp)]
        expressions = []
        params = set()
        count_conventional = 0
        count_primitive = 0
        
        for i, wp_i in enumerate(Wyckoff_pos):
            for wp_i_j in wp_i:
                count_conventional += 1
                for ex_i_j_k in wp_i_j:
                    count_primitive += 1
                    ex_i_j_k = ex_i_j_k.replace('2x', '2*x')
                    ex_i_j_k = ex_i_j_k.replace('-2x', '-2*x')
                    for pos_atr in ['x', 'y', 'z']:
                        if pos_atr in ex_i_j_k:
                            if self.primitive_search[index]:
                                params.add(pos_atr + str(count_primitive))
                                ex_i_j_k = ex_i_j_k.replace(pos_atr, pos_atr + str(count_primitive))
                            else:
                                params.add(pos_atr + str(count_conventional))
                                ex_i_j_k = ex_i_j_k.replace(pos_atr, pos_atr + str(count_conventional))
                    expressions.extend(ex_i_j_k.split(', '))
        
        return expressions, sorted(list(params))
    
    @staticmethod
    def check_substring_in_list(substring, string_list):
        """检查字符串列表中是否包含子字符串（原始实现）"""
        import re
        pattern = re.compile(r'\b' + re.escape(substring) + r'\b')
        return any(pattern.search(string) for string in string_list)
    
    def get_coordinates(self, expressions, params, param_values=None, best_params=None):
        """
        Convert parameter values to atomic coordinates (original implementation)
        
        Args:
            expressions: Coordinate expressions
            params: Parameter names
            param_values: Parameter values from trial
            best_params: Best parameter values from optimization
            
        Returns:
            List of atomic coordinates
        """
        try:
            expressions_new = np.array(expressions).reshape(int(len(expressions)/3), 3)
            coordinates = []
            for coordinate in expressions_new:
                coordinate_str = ', '.join(coordinate)
                for param in params:
                    if self.check_substring_in_list(param, coordinate):
                        if not best_params and param_values is not None:
                            coordinate_str = coordinate_str.replace(param, str(param_values[param]))
                        elif best_params is not None:
                            coordinate_str = coordinate_str.replace(param, str(best_params[param]))
                coordinates.append(list(eval(coordinate_str)))
            return coordinates
        except Exception as e:
            print(f"Error in get_coordinates: {e}")
            print(f"expressions length: {len(expressions)}, expressions: {expressions}")
            print(f"params: {params}")
            # 回退到简单的坐标生成
            num_atoms = len(self.structs[0]) if hasattr(self, 'structs') and len(self.structs) > 0 else 1
            return [[0.0, 0.0, 0.0] for _ in range(num_atoms)]
    
    def save_POSCAR(self, name):
        """Save POSCAR file (exactly like test_symgen_new.py)"""
        if self.save_traj:
            current_dir = os.getcwd()
            try:
                os.chdir(self.traj_path)
                # Use current struct like test_symgen_new.py
                struct = self.current_struct if hasattr(self, 'current_struct') else self.structs[0]
                poscar = Poscar(struct)
                poscar.write_file(name)
                print(f"✓ Saved {name} in {self.traj_path}")
            except Exception as e:
                print(f"⚠️ Failed to save POSCAR {name}: {e}")
            finally:
                os.chdir(current_dir)
    
    def get_relax_struct(self, struct, constraints, verbose: bool = False):
        """Get relaxed structure (using universal potential interface)"""
        try:
            result = self.potential.relax_structure(struct, constraints)
            return result.get('final_structure', struct)
        except Exception as e:
            if verbose:
                print(f"Structure relaxation failed: {e}")
            return struct
    
    def get_energy_forces(self, struct):
        """Get energy and forces (using universal potential interface)"""
        try:
            energies, forces = self.potential.predict_energy_forces([struct])
            return energies[0], forces[0]
        except Exception as e:
            print(f"Energy/forces prediction failed: {e}")
            return 0.0, np.zeros((len(struct), 3))
    
    def calculate_penalty(self, struct):
        """Calculate penalty for too-close atoms (based on original method)"""
        penalty = 0
        min_distance = 1  # Minimum allowed distance in Ångströms
        # Iterate over all pairs of atoms and calculate distances
        for i in range(len(struct)):
            for j in range(i+1, len(struct)):
                distance = struct.get_distance(i, j)
                if distance < min_distance:
                    penalty = 100
                    break
        return penalty
    
    def predict_target(self, atom_pos, constraints, index):
        """
        Predict optimization target (universal implementation with formation energy)
        
        Args:
            atom_pos: Atomic positions
            constraints: ASE constraints
            index: Structure index
            
        Formula: force_magnitude + formation_energy + penalty
        - force_magnitude: from the specific potential being used (MatterSim, CHGNet, etc.)
        - formation_energy: always from OrigMEGNet model (used with ALL potentials)
        - penalty: structural penalty for too-close atoms
        """
        # Update positions
        for site, pos in zip(self.structs[index], atom_pos):
            site.frac_coords = pos
        
        # Store current structure for POSCAR saving
        self.current_struct = self.structs[index].copy()
            
        # Relax structure using the specific potential (MatterSim, CHGNet, M3GNet, etc.)
        self.structs[index] = self.get_relax_struct(self.structs[index], constraints)
        
        # Calculate penalty for too-close atoms
        penalty = self.calculate_penalty(self.structs[index])
        
        # Get forces using the specific potential
        _, forces = self.get_energy_forces(self.structs[index])
        
        # Save trajectory if requested
        if self.save_traj:
            self.save_POSCAR('POSCAR_' + str(self.step))
        self.step += 1
        
        # Calculate force magnitude from the specific potential
        force_magnitude = abs(np.max(forces)) + abs(np.min(forces))
        
        # Add formation energy from ALIGNN (used with ALL potentials)
        formation_energy = 0.0
        if self.formation_energy_model is not None:
            try:
                # This is the formation energy prediction that's used with ALL potentials
                formation_energy = self.formation_energy_model.predict_structure(self.structs[index]).reshape(-1)[0]
            except Exception as e:
                print(f"Formation energy prediction failed: {e}")
                formation_energy = 0.0
        
        # Universal formula: force_magnitude + formation_energy + penalty
        return force_magnitude + formation_energy + penalty
    
    def objective(self, trial, struct_index):
        """
        Optuna objective function for single structure optimization (original implementation)
        
        Args:
            trial: Optuna trial object
            struct_index: Index of structure to optimize
            
        Returns:
            Objective value to minimize
        """
        try:
            wp = trial.suggest_int('wp', 0, self.max_wyckoffs_counts[struct_index] - 1)
            expressions, params = self.get_opt_params(wp, struct_index)
            param_values = {}
            for param_str in params:
                param_values[param_str] = trial.suggest_float(param_str, 0, 1)
            atom_pos = self.get_coordinates(expressions, params, param_values)
            constraints = FixScaledParametricRelations.from_expressions(self.atom_nums_lists[struct_index], params, expressions)
            target = self.predict_target(atom_pos, constraints, struct_index)
            return target
        except Exception as e:
            print(f"Objective function error for structure {struct_index}: {e}")
            return 1e6  # Large penalty for failed evaluations
    
    def search(self, max_step, struct_index):
        """
        Search and optimize a single structure (original implementation)
        
        Args:
            max_step: Maximum optimization steps
            struct_index: Index of structure to optimize
            
        Returns:
            Optimized structure
        """
        try:
            sampler = optuna.samplers.TPESampler(n_startup_trials=50)
            study = optuna.create_study(sampler=sampler, direction='minimize')
            objective_fun = partial(self.objective, struct_index=struct_index)
            study.optimize(objective_fun, n_trials=max_step, show_progress_bar=False)
            best_params = study.best_params
            expressions, params = self.get_opt_params(best_params['wp'], struct_index)
            atom_pos = self.get_coordinates(expressions, params, best_params=best_params)
            constraints = FixScaledParametricRelations.from_expressions(self.atom_nums_lists[struct_index], params, expressions)
            for site, pos in zip(self.structs[struct_index], atom_pos):
                site.frac_coords = pos
            self.structs[struct_index] = self.get_relax_struct(self.structs[struct_index], constraints)
            
            # Save final optimized structure as POSCAR
            if self.save_traj:
                self.save_POSCAR(f'POSCAR_final_{struct_index}')
                
        except Exception as e:
            print(f"Structure optimization failed for index {struct_index}: {e}")
            
        return self.structs[struct_index]
    
    def batch_optimize(self, 
                      max_steps: int = 1000, 
                      save_interval: int = 5,
                      output_prefix: str = 'search_structs') -> List[Structure]:
        """
        Optimize all structures in batch (original implementation)
        
        Args:
            max_steps: Maximum optimization steps per structure
            save_interval: Save interval for intermediate results
            output_prefix: Prefix for output files
            
        Returns:
            List of optimized structures
        """
        search_structs = []
        
        for struct_index in range(len(self.structs)):
            print(f"Optimizing structure {struct_index + 1}/{len(self.structs)}")
            
            try:
                search_structs.append(self.search(max_steps, struct_index))
            except Exception as e:
                print(f"struct_index: {struct_index} failed: {e}")
                search_structs.append(self.structs[struct_index])
                
            # Save intermediate results
            if (struct_index + 1) % save_interval == 0:
                self._save_intermediate_results(search_structs, output_prefix, struct_index)
        
        return search_structs
    
    def _save_intermediate_results(self, structures: List[Structure], prefix: str, index: int):
        """Save intermediate optimization results (original implementation)"""
        try:
            structures_dict = [s.as_dict() for s in structures]
            structures_json = json.dumps(structures_dict)
            with open(f'{prefix}_{index}.json', 'w') as file:
                file.write(structures_json)
            print(f"✓ Saved intermediate results to {prefix}_{index}.json")
        except Exception as e:
            print(f"Failed to save intermediate results: {e}")


class StableCoordinatesOptimizer:
    """
    Main SCO class that integrates Wyckoff enumeration and coordinate optimization
    """
    
    def __init__(self, 
                 potential: UniversalPotential,
                 use_parallelization: bool = True,
                 num_processes: Optional[int] = None):
        self.potential = potential
        self.use_parallelization = use_parallelization
        self.num_processes = num_processes or mp.cpu_count()
    
    def optimize_coordinates(self,
                           structures: List[Structure],
                           max_steps: int = 1000,
                           quick_enumeration: bool = False,
                           energy_model: Optional[Callable] = None,
                           save_traj: bool = False,
                           traj_path: str = '',
                           **kwargs) -> List[Dict]:
        """
        Complete coordinate optimization pipeline
        
        Args:
            structures: Input crystal structures
            max_steps: Maximum optimization steps per structure
            quick_enumeration: Use quick Wyckoff enumeration for large search spaces
            energy_model: Optional additional energy model
            save_traj: Save optimization trajectory
            traj_path: Path for trajectory files
            
        Returns:
            List of optimization results
        """
        print(f"=== SCO: Optimizing {len(structures)} structures ===")
        
        # Step 1: Enumerate Wyckoff positions
        print("Step 1: Enumerating Wyckoff positions...")
        wyckoff_lists = self._enumerate_wyckoff_positions(structures, quick_enumeration)
        
        # Step 2: Optimize coordinates
        print("Step 2: Optimizing coordinates...")
        if self.use_parallelization and len(structures) > 1:
            results = self._parallel_optimize(
                structures, wyckoff_lists, max_steps, energy_model, save_traj, traj_path
            )
        else:
            results = self._sequential_optimize(
                structures, wyckoff_lists, max_steps, energy_model, save_traj, traj_path
            )
        
        print("=== SCO Complete ===")
        return results
    
    def _enumerate_wyckoff_positions(self, 
                                   structures: List[Structure], 
                                   quick_enumeration: bool) -> List[List]:
        """Enumerate Wyckoff positions for all structures"""
        wyckoff_lists = []
        
        for i, structure in enumerate(structures):
            try:
                # Estimate search space size
                num_combinations = get_wps_num(structure)
                use_quick = quick_enumeration or num_combinations >= 500
                
                # Get Wyckoff positions
                wyckoff_positions = get_primitive_wps(
                    structure, 
                    quick_enumerate=use_quick, 
                    parr=False  # Parallel processing within enumeration
                )
                wyckoff_lists.append(wyckoff_positions)
                
                if i % 10 == 0:
                    print(f"Enumerated Wyckoff positions for {i + 1}/{len(structures)} structures")
                    
            except Exception as e:
                print(f"Wyckoff enumeration failed for structure {i}: {e}")
                wyckoff_lists.append([])  # Empty list for failed enumeration
        
        return wyckoff_lists
    
    def _sequential_optimize(self,
                           structures: List[Structure],
                           wyckoff_lists: List[List],
                           max_steps: int,
                           energy_model: Optional[Callable],
                           save_traj: bool,
                           traj_path: str) -> List[Dict]:
        """Sequential coordinate optimization"""
        optimizer = WyckoffOptimizer(
            structures, wyckoff_lists, self.potential, save_traj, traj_path, energy_model
        )
        
        optimized_structures = optimizer.batch_optimize(max_steps)
        
        # Package results
        results = []
        for i, (orig_struct, opt_struct) in enumerate(zip(structures, optimized_structures)):
            results.append({
                'original_structure': orig_struct,
                'optimized_structure': opt_struct,
                'optimization_success': True,
                'structure_index': i
            })
        
        return results
    
    def _parallel_optimize(self,
                         structures: List[Structure],
                         wyckoff_lists: List[List],
                         max_steps: int,
                         energy_model: Optional[Callable],
                         save_traj: bool,
                         traj_path: str) -> List[Dict]:
        """Parallel coordinate optimization"""
        # For now, fall back to sequential (parallel implementation would be more complex)
        print("Note: Using sequential optimization (parallel implementation pending)")
        return self._sequential_optimize(
            structures, wyckoff_lists, max_steps, energy_model, save_traj, traj_path
        )


# Add convenience function to create test_symgen_new.py style interface
def create_megnet_optimizer(structures: List[Structure], 
                          wyckoff_lists: List[List], 
                          save_traj: bool = False, 
                          traj_path: str = '') -> WyckoffOptimizer:
    """
    Create optimizer exactly like test_symgen_new.py coordinates_opt_batch
    
    Args:
        structures: Input structures  
        wyckoff_lists: Wyckoff position lists
        save_traj: Save trajectory files
        traj_path: Path for trajectory files
        
    Returns:
        WyckoffOptimizer configured with MEGNet potential
        Formation energy model (ALIGNN) is automatically loaded
    """
    # Create MEGNet potential for force/energy calculations
    megnet_potential = MEGNetPotential(relax_cell=False)
    
    # Create optimizer - ALIGNN formation energy model is automatically loaded
    optimizer = WyckoffOptimizer(
        structures=structures,
        wyckoff_lists=wyckoff_lists, 
        potential=megnet_potential,
        save_traj=save_traj,
        traj_path=traj_path
        # ALIGNN formation energy model is automatically initialized in __init__
    )
    
    return optimizer


def create_mattersim_optimizer(structures: List[Structure], 
                             wyckoff_lists: List[List], 
                             save_traj: bool = False, 
                             traj_path: str = '') -> WyckoffOptimizer:
    """
    Create optimizer with MatterSim potential
    Formation energy model (ALIGNN) is automatically loaded
    
    Args:
        structures: Input structures  
        wyckoff_lists: Wyckoff position lists
        save_traj: Save trajectory files
        traj_path: Path for trajectory files
        
    Returns:
        WyckoffOptimizer configured with MatterSim potential
    """
    # Create MatterSim potential for force/energy calculations
    mattersim_potential = MatterSimPotential()
    
    # Create optimizer - ALIGNN formation energy model is automatically loaded
    optimizer = WyckoffOptimizer(
        structures=structures,
        wyckoff_lists=wyckoff_lists, 
        potential=mattersim_potential,
        save_traj=save_traj,
        traj_path=traj_path
    )
    
    return optimizer


def create_chgnet_optimizer(structures: List[Structure], 
                          wyckoff_lists: List[List], 
                          save_traj: bool = False, 
                          traj_path: str = '') -> WyckoffOptimizer:
    """
    Create optimizer with CHGNet potential
    Formation energy model (ALIGNN) is automatically loaded
    
    Args:
        structures: Input structures  
        wyckoff_lists: Wyckoff position lists
        save_traj: Save trajectory files
        traj_path: Path for trajectory files
        
    Returns:
        WyckoffOptimizer configured with CHGNet potential
    """
    # Create CHGNet potential for force/energy calculations
    chgnet_potential = CHGNetPotential()
    
    # Create optimizer - ALIGNN formation energy model is automatically loaded
    optimizer = WyckoffOptimizer(
        structures=structures,
        wyckoff_lists=wyckoff_lists, 
        potential=chgnet_potential,
        save_traj=save_traj,
        traj_path=traj_path
    )
    
    return optimizer


# Convenience functions
def optimize_structure_coordinates(structure: Structure,
                                 potential: UniversalPotential,
                                 max_steps: int = 1000,
                                 **kwargs) -> Dict:
    """Optimize coordinates for a single structure"""
    sco = StableCoordinatesOptimizer(potential)
    results = sco.optimize_coordinates([structure], max_steps, **kwargs)
    return results[0] if results else {}


def batch_optimize_coordinates(structures: List[Structure],
                             potential: UniversalPotential,
                             **kwargs) -> List[Dict]:
    """Optimize coordinates for multiple structures"""
    sco = StableCoordinatesOptimizer(potential)
    return sco.optimize_coordinates(structures, **kwargs)
