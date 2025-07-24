# sasgen/generators.py
"""
Structure generation models for SASGEN
"""

import os
import torch
import numpy as np
from typing import List, Dict, Tuple, Optional, Any
from pymatgen.core import Structure, Lattice
from pymatgen.io.vasp.inputs import Poscar
from pyxtal import pyxtal
from pyxtal.symmetry import Group
from pyxtal.lattice import Lattice as PyxtalLattice
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from torch.nn import functional as F
from mendeleev import element

try:
    from sasgen.civae.pl_modules.symgen_new import CIVAE
    from sasgen.civae.common.data_utils import EPSILON
except ImportError:
    print("Warning: CIVAE not available. Install required packages to use CIVAEGenerator.")
    CIVAE = None

try:
    from train_oqmd import MaterialModel
except ImportError:
    print("Warning: MaterialModel not available")
    MaterialModel = None


def build_init_struct(atom_species: List[str], 
                     atom_types: List[int], 
                     atom_counts: List[int], 
                     space_group: int, 
                     length: List[float], 
                     angle: List[float]) -> Structure:
    """
    Build initial structure using pyxtal (improved version from bird_swarm_opt_symgen1.py)
    
    Args:
        atom_species: List of element symbols
        atom_types: List of atomic numbers
        atom_counts: List of atom counts for each element
        space_group: Space group number
        length: Lattice parameters [a, b, c]
        angle: Lattice angles [alpha, beta, gamma]
        
    Returns:
        Generated pymatgen Structure
    """
    try:
        a, b, c = length
        alpha, beta, gamma = angle
        lattice = PyxtalLattice.from_para(a, b, c, alpha, beta, gamma)
        my_structure = pyxtal()
        success = False
        
        # Try original space group first
        if Group(space_group).check_compatible(atom_counts)[0]:
            my_structure.from_random(3, space_group, atom_types, atom_counts, lattice=lattice)
            success = True
        else:
            # Try other space groups in descending order
            for sp in range(230, 2, -1):
                if Group(sp).check_compatible(atom_counts)[0]:
                    my_structure.from_random(3, sp, atom_types, atom_counts, lattice=lattice)
                    success = True
                    break
        
        if success:
            struct = my_structure.to_pymatgen()
        else:
            # Fallback: random structure
            frac_coords = np.random.rand(len(atom_species), 3)
            lattice = Lattice.from_parameters(length[0], length[1], length[2], 
                                            angle[0], angle[1], angle[2])
            struct = Structure(lattice=lattice,
                             species=atom_species,
                             coords=frac_coords,
                             coords_are_cartesian=False)
        
        return struct
        
    except Exception as e:
        print(f"Warning: build_init_struct failed: {e}")
        # Final fallback
        frac_coords = np.random.rand(len(atom_species), 3)
        lattice = Lattice.from_parameters(length[0], length[1], length[2], 
                                        angle[0], angle[1], angle[2])
        return Structure(lattice=lattice,
                        species=atom_species,
                        coords=frac_coords,
                        coords_are_cartesian=False)


class CIVAEGenerator:
    """
    CIVAE (Conditional Inverse Variational Autoencoder) structure generator
    """
    
    def __init__(self, model_path: str = None):
        """
        Initialize CIVAE generator
        
        Args:
            model_path: Path to CIVAE model checkpoint (optional, will use load_default_model if None)
        """
        self.model_path = model_path  # 保留以便兼容性
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Create elements dictionary for atomic number to symbol mapping
        self.elements_dict = {i: element(i).symbol for i in range(1, 119)}
        self.elements_dict_inv = {element(i).symbol: i for i in range(1, 119)}
        
        # Load model
        self._load_model()
    
    def _load_model(self):
        """Load CIVAE model from checkpoint using load_default_model"""
        # 导入load_default_model函数
        from .eval_utils import load_default_model
        
        try:
            # 使用load_default_model函数加载模型
            self.model = load_default_model(device=self.device)
            if self.model is None:
                raise RuntimeError("load_default_model returned None")
            
            self.model.to(self.device)
            self.model.eval()
            print(f"✓ CIVAE model loaded using load_default_model")
        except Exception as e:
            raise RuntimeError(f"Failed to load CIVAE model: {e}")
    
    def get_specie_and_count(self, atom_type):
        """
        Convert atomic numbers to element symbols and counts (from bird_swarm_opt_symgen.py)
        
        Args:
            atom_type: Array of atomic numbers
            
        Returns:
            Tuple of (element symbols, counts)
        """
        elements = [self.elements_dict[num] for num in atom_type]
        count_dict = {}
        for element in elements:
            if element in count_dict:
                count_dict[element] += 1
            else:
                count_dict[element] = 1
        elements_list, counts_list = zip(*count_dict.items())
        return list(elements_list), list(counts_list)
    
    def get_atom_type(self, atom_specie, atom_count):
        """
        Get atom type list from species and counts (from bird_swarm_opt_symgen.py)
        
        Args:
            atom_specie: List of atomic species
            atom_count: List of atom counts
            
        Returns:
            List of atom types
        """
        atom_type = []
        for i, j in zip(atom_specie, atom_count):
            atom_type += [i] * j
        return atom_type
    
    def get_struct_info(self, pred_atom_type, pred_atom_count, pred_space_group):
        """
        Extract structure information from predictions (from bird_swarm_opt_symgen.py)
        
        Args:
            pred_atom_type: Predicted atomic types tensor
            pred_atom_count: Predicted atom counts tensor
            pred_space_group: Predicted space groups tensor
            
        Returns:
            Tuple of (atom_types, atom_counts, space_groups)
        """
        atom_counts = pred_atom_count.squeeze(2)
        atom_types = torch.argmax(pred_atom_type, dim=2)
        space_group = torch.argmax(pred_space_group, dim=1)
        return atom_types, atom_counts, space_group
    
    def build_init_struct(self, atom_species, atom_types, atom_counts, space_group, length, angle):
        """
        Build initial structure using pyxtal (from bird_swarm_opt_symgen.py)
        
        Args:
            atom_species: List of element symbols
            atom_types: List of atomic numbers
            atom_counts: List of atom counts for each element
            space_group: Space group number
            length: Lattice parameters [a, b, c]
            angle: Lattice angles [alpha, beta, gamma]
            
        Returns:
            Generated pymatgen Structure
        """
        try:
            from pyxtal import pyxtal
            from pyxtal.symmetry import Group
            from pyxtal.lattice import Lattice as PyxtalLattice
            from pymatgen.core import Lattice as pymatgen_Lattice
            
            a, b, c = length
            alpha, beta, gamma = angle
            lattice = PyxtalLattice.from_para(a, b, c, alpha, beta, gamma)
            my_structure = pyxtal()
            success = False
            
            if Group(space_group).check_compatible(atom_counts)[0]:
                try:
                    my_structure.from_random(3, space_group, atom_types, atom_counts, lattice=lattice)
                    success = True
                except:
                    pass
            else:
                print(space_group, atom_types, atom_counts)
                for i in range(1000):
                    sp = np.random.randint(1, 231)
                    if Group(sp).check_compatible(atom_counts)[0]:
                        try:
                            my_structure.from_random(3, sp, atom_types, atom_counts, lattice=lattice)
                            success = True
                        except:
                            pass
                        break
            
            if success:
                struct = my_structure.to_pymatgen()
            else:
                frac_coords = np.random.rand(len(atom_species), 3)
                lattice = pymatgen_Lattice.from_parameters(length[0], length[1], length[2], angle[0], angle[1], angle[2])
                struct = Structure(lattice=lattice,
                                 species=atom_species,
                                 coords=frac_coords,
                                 coords_are_cartesian=False)
            return struct
            
        except Exception as e:
            print(f"Warning: build_init_struct failed: {e}")
            # Final fallback
            from pymatgen.core import Lattice as pymatgen_Lattice
            frac_coords = np.random.rand(len(atom_species), 3)
            lattice = pymatgen_Lattice.from_parameters(length[0], length[1], length[2], 
                                            angle[0], angle[1], angle[2])
            return Structure(lattice=lattice,
                           species=atom_species,
                           coords=frac_coords,
                           coords_are_cartesian=False)
    
    def get_structures(self, atom_types, atom_counts, space_group_infos, lengths, angles):
        """
        Generate structures from decoded parameters (from bird_swarm_opt_symgen.py)
        
        Args:
            atom_types: List of atomic types for each structure
            atom_counts: List of atom counts for each structure
            space_group_infos: List of space group numbers
            lengths: List of lattice parameters
            angles: List of lattice angles
            
        Returns:
            List of generated structures
        """
        structures = []
        for atom_specie, atom_count, space_group, length, angle in zip(atom_types, atom_counts, space_group_infos, lengths, angles):
            atom_count = [int(round(float(i))) for i in atom_count if int(i) != 0]
            atom_specie = [int(i) for i in atom_specie if int(i) != 0]
            space_group = int(space_group)
            
            if len(atom_count) != len(atom_specie):
                atom_count = atom_count[:len(atom_specie)]
            
            atom_type = self.get_atom_type(atom_specie, atom_count)
            structure = self.build_init_struct(atom_type, atom_specie, atom_count, space_group, length, angle)
            
            try:
                structure = structure.get_reduced_structure()
            except:
                print(structure)
            
            structures.append(structure)
        
        return structures
    
    def get_struct_from_z(self, z: torch.Tensor) -> List[Structure]:
        """
        Generate structures from latent vector z (from bird_swarm_opt_symgen.py)
        
        Args:
            z: Latent vector tensor
            
        Returns:
            List of generated structures
        """
        try:
            with torch.no_grad():
                # Decode latent vector to get structure properties (7 values like original)
                num_atoms, lengths_and_angles, lengths, angles, pred_atom_types, pred_atom_counts, pred_space_group_info = self.model.decode_stats(z)
        
                # Extract structure info from predictions
                atom_types, atom_counts, space_group_infos = self.get_struct_info(pred_atom_types, pred_atom_counts, pred_space_group_info)
                
                # Convert tensors to CPU and numpy for processing
                if self.device.type == 'cuda':
                    atom_types = atom_types.detach().cpu().numpy()
                    atom_counts = atom_counts.detach().cpu().numpy()
                    space_group_infos = space_group_infos.detach().cpu().numpy()
                    lengths = lengths.detach().cpu().numpy()
                    angles = angles.detach().cpu().numpy()
                else:
                    atom_types = atom_types.detach().numpy()
                    atom_counts = atom_counts.detach().numpy()
                    space_group_infos = space_group_infos.detach().numpy()
                    lengths = lengths.detach().numpy()
                    angles = angles.detach().numpy()
                
                # Generate structures
                structs = self.get_structures(atom_types, atom_counts, space_group_infos, lengths, angles)
                
                return structs
                
        except Exception as e:
            print(f"Error in get_struct_from_z: {e}")
            return []
    
    def generate_structures(self, 
                          num_structures: int = 1,
                          composition: Optional[Dict[str, int]] = None,
                          lattice_system: Optional[str] = None,
                          max_atoms: int = 50,
                          **kwargs) -> List[Structure]:
        """
        Generate crystal structures using CIVAE model
        
        Args:
            num_structures: Number of structures to generate
            composition: Target composition (optional)
            lattice_system: Target lattice system (optional)
            max_atoms: Maximum number of atoms
            
        Returns:
            List of generated structures
        """
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        generated_structures = []
        
        try:
            with torch.no_grad():
                # Get hidden dimension more safely
                if hasattr(self.model, 'hparams') and hasattr(self.model.hparams, 'hidden_dim'):
                    hidden_dim = self.model.hparams.hidden_dim
                elif hasattr(self.model, 'hparams') and hasattr(self.model.hparams, 'latent_dim'):
                    hidden_dim = self.model.hparams.latent_dim
                else:
                    hidden_dim = 256  # Default fallback
                    print(f"Warning: Using default hidden_dim = {hidden_dim}")
                
                print(f"Debug: Using hidden_dim = {hidden_dim}")
                
                # Sample from latent space
                z = torch.randn(num_structures, hidden_dim, device=self.device)
                
                # Generate structures from latent vectors
                for i in range(num_structures):
                    z_single = z[i:i+1]  # Single structure
                    structures = self.get_struct_from_z(z_single)
                    generated_structures.extend(structures)
                    
                    if len(generated_structures) >= num_structures:
                        break
                
                # Filter by constraints if provided
                if composition is not None:
                    generated_structures = self._filter_by_composition(generated_structures, composition)
                
                if max_atoms is not None:
                    generated_structures = [s for s in generated_structures if len(s) <= max_atoms]
                
                return generated_structures[:num_structures]
                
        except Exception as e:
            print(f"Error in generate_structures: {e}")
            return []
    
    def _filter_by_composition(self, structures: List[Structure], target_composition: Dict[str, int]) -> List[Structure]:
        """Filter structures by target composition"""
        filtered = []
        for struct in structures:
            composition = struct.composition.element_composition
            if self._matches_composition(composition, target_composition):
                filtered.append(struct)
        return filtered
    
    def _matches_composition(self, actual: Dict, target: Dict[str, int]) -> bool:
        """Check if actual composition matches target"""
        if set(actual.keys()) != set(target.keys()):
            return False
        
        for element, count in target.items():
            if actual.get(element, 0) != count:
                return False
        
        return True
    
    def save_structures(self, structures: List[Structure], output_dir: str = "generated_structures"):
        """Save generated structures to files"""
        os.makedirs(output_dir, exist_ok=True)
        
        for i, struct in enumerate(structures):
            # Save as POSCAR
            poscar = Poscar(struct)
            poscar.write_file(os.path.join(output_dir, f"POSCAR_{i+1}"))
            
            # Save as CIF
            struct.to(filename=os.path.join(output_dir, f"structure_{i+1}.cif"))
        
        print(f"✓ Saved {len(structures)} structures to {output_dir}")
    
    def get_struct_from_z_with_constraints(self, 
                                         z: torch.Tensor,
                                         composition: Optional[Dict[str, int]] = None,
                                         space_group: Optional[int] = None,
                                         lattice_params: Optional[Dict] = None) -> List[Structure]:
        """
        Generate structures from latent vector with user constraints applied during generation
        
        Args:
            z: Latent vector tensor
            composition: Target composition {"Ca": 1, "Ti": 1, "O": 3}
            space_group: Target space group (1-230)
            lattice_params: Target lattice parameters {"a": 5.0, "b": 5.0, "c": 5.0, "alpha": 90, "beta": 90, "gamma": 90}
            
        Returns:
            List of generated structures with constraints applied
        """
        try:
            with torch.no_grad():
                # Use CIVAE model to decode latent vector
                num_atoms, lengths_and_angles, lengths, angles, pred_atom_types, pred_atom_counts, pred_space_group_info = self.model.decode_stats(z)
                
                # Extract structure information
                atom_types, atom_counts, space_group_infos = self.get_struct_info(pred_atom_types, pred_atom_counts, pred_space_group_info)
                
                # Convert to numpy arrays
                if self.device.type == 'cuda':
                    atom_types = atom_types.detach().cpu().numpy()
                    atom_counts = atom_counts.detach().cpu().numpy()
                    space_group_infos = space_group_infos.detach().cpu().numpy()
                    lengths = lengths.detach().cpu().numpy()
                    angles = angles.detach().cpu().numpy()
                else:
                    atom_types = atom_types.detach().numpy()
                    atom_counts = atom_counts.detach().numpy()
                    space_group_infos = space_group_infos.detach().numpy()
                    lengths = lengths.detach().numpy()
                    angles = angles.detach().numpy()
                
                # Apply user constraints by modifying CIVAE outputs
                modified_atom_types = atom_types
                modified_atom_counts = atom_counts
                modified_space_groups = space_group_infos
                modified_lengths = lengths
                modified_angles = angles
                
                # Modify space group
                if space_group is not None:
                    modified_space_groups = np.full_like(space_group_infos, space_group)
                
                # Modify lattice parameters
                if lattice_params is not None:
                    for i in range(len(modified_lengths)):
                        if 'a' in lattice_params:
                            modified_lengths[i][0] = lattice_params['a']
                        if 'b' in lattice_params:
                            modified_lengths[i][1] = lattice_params['b']
                        if 'c' in lattice_params:
                            modified_lengths[i][2] = lattice_params['c']
                    
                    for i in range(len(modified_angles)):
                        if 'alpha' in lattice_params:
                            modified_angles[i][0] = lattice_params['alpha']
                        if 'beta' in lattice_params:
                            modified_angles[i][1] = lattice_params['beta']
                        if 'gamma' in lattice_params:
                            modified_angles[i][2] = lattice_params['gamma']
                
                # Modify composition (more complex, requires remapping atom types and counts)
                if composition is not None:
                    # Convert composition to atom types and counts
                    new_atom_species = []
                    new_atom_counts = []
                    for elem, count in composition.items():
                        if elem in self.elements_dict_inv:
                            new_atom_species.append(self.elements_dict_inv[elem])
                            new_atom_counts.append(count)
                    
                    # Update composition for all structures
                    for i in range(len(modified_atom_types)):
                        # Reset atom types and counts
                        padded_species = new_atom_species + [0] * (len(modified_atom_types[i]) - len(new_atom_species))
                        padded_counts = new_atom_counts + [0] * (len(modified_atom_counts[i]) - len(new_atom_counts))
                        
                        modified_atom_types[i] = np.array(padded_species[:len(modified_atom_types[i])])
                        modified_atom_counts[i] = np.array(padded_counts[:len(modified_atom_counts[i])])
                
                # Generate structures using modified parameters
                structures = self.get_structures(
                    modified_atom_types, modified_atom_counts, modified_space_groups, 
                    modified_lengths, modified_angles
                )
                
                return structures
        
        except Exception as e:
            print(f"Error in get_struct_from_z_with_constraints: {e}")
            # Fallback: return structures without constraints
            return self.get_struct_from_z(z)


# Convenience function for loading default models
def load_default_civae_model(model_name: str = "catalyst_oqmd") -> CIVAEGenerator:
    """Load default CIVAE model"""
    model_path = f"sasgen/civae/prop_models/{model_name}/epoch=969-step=453959.ckpt"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Default model not found: {model_path}")
    
    return CIVAEGenerator(model_path=model_path)
