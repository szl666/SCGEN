#!/usr/bin/env python3
"""
Formation Energy Optimization using Enhanced SASGEN Framework
Complete implementation using EnhancedLatentVectorBSAOptimizer
Based on old_file/bird_swarm_opt_symgen.py, objective_function.py, evaluate_guangcui_symgen.py
"""

import os
import sys
import torch
import numpy as np
import argparse
from pathlib import Path
from typing import Dict, List, Optional
from pymatgen.core import Structure
from pymatgen.io.vasp.inputs import Poscar

# 添加当前目录到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from sasgen.generators import CIVAEGenerator
from sasgen.optimizers import EnhancedLatentVectorBSAOptimizer, UniversalPropertyOptimizer
from sasgen.wyckoff import get_primitive_wps
from sasgen.sco import WyckoffOptimizer
from sasgen.potentials import MatterSimPotential
from sasgen.alignn_formation_energy import ALIGNNFormationEnergyModel


class FormationEnergyOptimizer:
    """
    Formation Energy Optimization Framework
    Complete implementation based on old_file functionality
    """
    
    def __init__(self, 
                 output_dir: str = "./formation_energy_optimization",
                 device: str = 'auto',
                 population_size: int = 30,
                 save_trajectories: bool = True):
        """
        Initialize formation energy optimizer
        
        Args:
            output_dir: Output directory for results
            device: Device to use ('auto', 'cuda', 'cpu')
            population_size: BSA population size
            save_trajectories: Whether to save optimization trajectories
        """
        
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Device setup
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"🔧 Initializing Formation Energy Optimizer...")
        print(f"   Device: {self.device}")
        print(f"   Output directory: {self.output_dir}")
        print(f"   Population size: {population_size}")
        
        # Initialize components
        self.civae_generator = CIVAEGenerator()
        self.potential = MatterSimPotential()
        
        # Get latent dimension
        self.latent_dim = self._get_latent_dimension()
        
        # Initialize enhanced BSA optimizer
        self.bsa_optimizer = EnhancedLatentVectorBSAOptimizer(
            civae_generator=self.civae_generator,
            latent_dim=self.latent_dim,
            device=self.device,
            population_size=population_size,
            save_trajectories=save_trajectories,
            trajectory_path=str(self.output_dir / "bsa_trajectories"),
            # BSA parameters optimized for formation energy
            c1=0.15,
            c2=0.15,
            a1=1.0,
            a2=1.0,
            FQ=10
        )
        
        # Initialize formation energy model
        self.formation_energy_model = ALIGNNFormationEnergyModel()
        
        # Initialize property optimizer for analysis
        self.property_optimizer = UniversalPropertyOptimizer(
            property_list=['formation_energy', 'band_gap', 'density'],
            poscar_output_path=str(self.output_dir / "analysis_poscars")
        )
        
        print("✓ Formation Energy Optimizer initialized successfully")
    
    def _get_latent_dimension(self) -> int:
        """Get latent space dimension from CIVAE model"""
        try:
            if hasattr(self.civae_generator.model, 'hparams'):
                if hasattr(self.civae_generator.model.hparams, 'latent_dim'):
                    return self.civae_generator.model.hparams.latent_dim
                elif hasattr(self.civae_generator.model.hparams, 'hidden_dim'):
                    return self.civae_generator.model.hparams.hidden_dim
            return 256  # Default
        except:
            return 256
    
    def optimize_for_low_formation_energy(self,
                                        target_formation_energy: float = -3.0,
                                        num_structures: int = 5,
                                        bsa_steps: int = 200,
                                        sco_steps: int = 30,
                                        composition: Optional[Dict[str, int]] = None,
                                        space_group: Optional[int] = None,
                                        lattice_params: Optional[Dict] = None,
                                        max_atoms: int = 50,
                                        continue_optimization: bool = False,
                                        continue_step: Optional[int] = None) -> List[Structure]:
        """
        Optimize structures for low formation energy
        Complete implementation based on old_file/bird_swarm_opt_symgen.py
        
        Args:
            target_formation_energy: Target formation energy (eV/atom)
            num_structures: Number of structures to optimize
            bsa_steps: BSA optimization steps
            sco_steps: SCO optimization steps
            composition: Target composition constraints
            space_group: Target space group constraints
            lattice_params: Target lattice parameter constraints
            max_atoms: Maximum number of atoms
            continue_optimization: Whether to continue from saved state
            continue_step: Step to continue from
            
        Returns:
            List of optimized structures
        """
        
        print(f"🎯 Formation Energy Optimization")
        print("=" * 60)
        print(f"Target formation energy: {target_formation_energy} eV/atom")
        print(f"Number of structures: {num_structures}")
        print(f"BSA steps: {bsa_steps}, SCO steps: {sco_steps}")
        print(f"Composition: {composition}")
        print(f"Space group: {space_group}")
        print(f"Lattice params: {lattice_params}")
        print(f"Continue optimization: {continue_optimization}")
        print("=" * 60)
        
        optimized_structures = []
        best_structures_info = []
        has_constraints = composition is not None or space_group is not None or lattice_params is not None
        
        try:
            for struct_idx in range(num_structures):
                print(f"\n📍 Optimizing structure {struct_idx+1}/{num_structures}...")
                
                # Step 1: BSA optimization for formation energy
                print(f"   🐦 BSA optimization (target: {target_formation_energy} eV/atom)...")
                
                best_struct = self.bsa_optimizer.optimize_for_target_properties(
                    target_properties={"formation_energy": target_formation_energy},
                    max_steps=bsa_steps,
                    composition=composition,
                    space_group=space_group,
                    lattice_params=lattice_params,
                    max_atoms=max_atoms,
                    has_constraints=has_constraints,
                    property_weights=[1.0]  # Focus only on formation energy
                )
                
                if best_struct is None:
                    print(f"   ❌ BSA optimization failed for structure {struct_idx+1}")
                    continue
                
                # Predict formation energy of BSA result
                try:
                    formation_energy = self.formation_energy_model.predict_structure(best_struct)
                    if isinstance(formation_energy, np.ndarray):
                        formation_energy = formation_energy[0]
                    formation_energy = float(formation_energy)
                    
                    print(f"   ✓ BSA completed: {best_struct.formula}")
                    print(f"   📊 Formation energy (BSA): {formation_energy:.4f} eV/atom")
                    
                except Exception as e:
                    print(f"   ⚠️ Could not predict formation energy: {e}")
                    formation_energy = 0.0
                
                # Step 2: SCO coordinate optimization
                print(f"   ⚙️ SCO coordinate optimization...")
                
                try:
                    # Enumerate Wyckoff positions
                    wyckoff_list = get_primitive_wps(best_struct, quick_enumerate=True)
                    
                    if wyckoff_list:
                        # Create SCO optimizer
                        sco_optimizer = WyckoffOptimizer(
                            structures=[best_struct],
                            wyckoff_lists=[wyckoff_list],
                            potential=self.potential,
                            save_traj=True,
                            traj_path=str(self.output_dir / f"sco_traj_struct_{struct_idx}")
                        )
                        
                        # Run SCO optimization
                        sco_results = sco_optimizer.batch_optimize(
                            max_steps=sco_steps,
                            save_interval=5,
                            output_prefix=f'formation_energy_optimized_{struct_idx}'
                        )
                        
                        if sco_results and sco_results[0] is not None:
                            final_struct = sco_results[0]
                            
                            # Predict final formation energy
                            try:
                                final_formation_energy = self.formation_energy_model.predict_structure(final_struct)
                                if isinstance(final_formation_energy, np.ndarray):
                                    final_formation_energy = final_formation_energy[0]
                                final_formation_energy = float(final_formation_energy)
                                
                                print(f"   ✓ SCO completed: {final_struct.formula}")
                                print(f"   📊 Formation energy (final): {final_formation_energy:.4f} eV/atom")
                                print(f"   📈 Improvement: {formation_energy - final_formation_energy:.4f} eV/atom")
                                
                                optimized_structures.append(final_struct)
                                best_structures_info.append({
                                    'structure_index': struct_idx,
                                    'formula': final_struct.formula,
                                    'bsa_formation_energy': formation_energy,
                                    'final_formation_energy': final_formation_energy,
                                    'improvement': formation_energy - final_formation_energy,
                                    'num_atoms': len(final_struct),
                                    'density': final_struct.density
                                })
                                
                            except Exception as e:
                                print(f"   ⚠️ Could not predict final formation energy: {e}")
                                optimized_structures.append(final_struct)
                                best_structures_info.append({
                                    'structure_index': struct_idx,
                                    'formula': final_struct.formula,
                                    'bsa_formation_energy': formation_energy,
                                    'final_formation_energy': 0.0,
                                    'improvement': 0.0,
                                    'num_atoms': len(final_struct),
                                    'density': final_struct.density
                                })
                        else:
                            print(f"   ⚠️ SCO failed, using BSA result")
                            optimized_structures.append(best_struct)
                            best_structures_info.append({
                                'structure_index': struct_idx,
                                'formula': best_struct.formula,
                                'bsa_formation_energy': formation_energy,
                                'final_formation_energy': formation_energy,
                                'improvement': 0.0,
                                'num_atoms': len(best_struct),
                                'density': best_struct.density
                            })
                    else:
                        print(f"   ⚠️ Wyckoff enumeration failed, using BSA result")
                        optimized_structures.append(best_struct)
                        best_structures_info.append({
                            'structure_index': struct_idx,
                            'formula': best_struct.formula,
                            'bsa_formation_energy': formation_energy,
                            'final_formation_energy': formation_energy,
                            'improvement': 0.0,
                            'num_atoms': len(best_struct),
                            'density': best_struct.density
                        })
                
                except Exception as e:
                    print(f"   ❌ SCO optimization failed: {e}")
                    optimized_structures.append(best_struct)
                    best_structures_info.append({
                        'structure_index': struct_idx,
                        'formula': best_struct.formula,
                        'bsa_formation_energy': formation_energy,
                        'final_formation_energy': formation_energy,
                        'improvement': 0.0,
                        'num_atoms': len(best_struct),
                        'density': best_struct.density
                    })
            
            # Save optimized structures
            self._save_optimized_structures(optimized_structures, best_structures_info)
            
            # Analyze and rank results
            self._analyze_and_rank_results(optimized_structures, best_structures_info, target_formation_energy)
            
            print(f"\n🎉 Formation energy optimization completed!")
            print(f"✓ Total optimized structures: {len(optimized_structures)}")
            print(f"📁 Results saved to: {self.output_dir}")
            
            return optimized_structures
            
        except Exception as e:
            print(f"❌ Formation energy optimization failed: {e}")
            import traceback
            traceback.print_exc()
            return optimized_structures
    
    def optimize_for_photocatalysis_with_stability(self,
                                                 num_structures: int = 3,
                                                 bsa_steps: int = 200,
                                                 sco_steps: int = 30,
                                                 band_gap_range: tuple = (1.3, 3.3),
                                                 max_formation_energy: float = 0.0,
                                                 composition: Optional[Dict[str, int]] = None,
                                                 space_group: Optional[int] = None) -> List[Structure]:
        """
        Optimize for photocatalytic materials with stability constraints
        Based on old_file/bird_swarm_opt_symgen.py cal_objective_function
        """
        
        print(f"🌞 Photocatalytic Material Optimization (with stability)")
        print("=" * 60)
        print(f"Band gap range: {band_gap_range} eV")
        print(f"Max formation energy: {max_formation_energy} eV/atom")
        print(f"BSA steps: {bsa_steps}, SCO steps: {sco_steps}")
        print("=" * 60)
        
        optimized_structures = []
        has_constraints = composition is not None or space_group is not None
        
        try:
            for struct_idx in range(num_structures):
                print(f"\n📍 Optimizing photocatalyst {struct_idx+1}/{num_structures}...")
                
                # Configure photocatalytic objective
                self.bsa_optimizer.photocatalytic_objective.min_band_gap = band_gap_range[0]
                self.bsa_optimizer.photocatalytic_objective.max_band_gap = band_gap_range[1]
                
                # Use photocatalytic optimization
                best_struct = self.bsa_optimizer.optimize_for_photocatalysis(
                    max_steps=bsa_steps,
                    composition=composition,
                    space_group=space_group,
                    lattice_params=None,
                    max_atoms=50,
                    has_constraints=has_constraints
                )
                
                if best_struct is None:
                    print(f"   ❌ Photocatalytic optimization failed")
                    continue
                
                # Check formation energy constraint
                try:
                    formation_energy = self.formation_energy_model.predict_structure(best_struct)
                    if isinstance(formation_energy, np.ndarray):
                        formation_energy = formation_energy[0]
                    formation_energy = float(formation_energy)
                    
                    if formation_energy > max_formation_energy:
                        print(f"   ⚠️ Formation energy too high: {formation_energy:.4f} > {max_formation_energy}")
                        print(f"   🔄 Retrying with stricter formation energy constraint...")
                        
                        # Retry with explicit formation energy constraint
                        best_struct = self.bsa_optimizer.optimize_for_target_properties(
                            target_properties={"formation_energy": max_formation_energy - 0.5},
                            max_steps=bsa_steps,
                            composition=composition,
                            space_group=space_group,
                            lattice_params=None,
                            max_atoms=50,
                            has_constraints=has_constraints
                        )
                        
                        if best_struct is None:
                            print(f"   ❌ Retry failed")
                            continue
                
                except Exception as e:
                    print(f"   ⚠️ Could not check formation energy: {e}")
                
                print(f"   ✓ Photocatalytic optimization completed: {best_struct.formula}")
                
                # SCO optimization
                try:
                    wyckoff_list = get_primitive_wps(best_struct, quick_enumerate=True)
                    
                    if wyckoff_list:
                        sco_optimizer = WyckoffOptimizer(
                            structures=[best_struct],
                            wyckoff_lists=[wyckoff_list],
                            potential=self.potential,
                            save_traj=True,
                            traj_path=str(self.output_dir / f"photocatalyst_sco_{struct_idx}")
                        )
                        
                        sco_results = sco_optimizer.batch_optimize(
                            max_steps=sco_steps,
                            save_interval=5,
                            output_prefix=f'photocatalyst_{struct_idx}'
                        )
                        
                        if sco_results and sco_results[0] is not None:
                            optimized_structures.append(sco_results[0])
                        else:
                            optimized_structures.append(best_struct)
                    else:
                        optimized_structures.append(best_struct)
                
                except Exception as e:
                    print(f"   ❌ SCO failed: {e}")
                    optimized_structures.append(best_struct)
            
            # Save and analyze results
            self._save_structures(optimized_structures, "photocatalyst")
            
            print(f"\n🌞 Photocatalytic optimization completed!")
            print(f"✓ Total optimized structures: {len(optimized_structures)}")
            
            return optimized_structures
            
        except Exception as e:
            print(f"❌ Photocatalytic optimization failed: {e}")
            return optimized_structures
    
    def _save_optimized_structures(self, structures: List[Structure], info_list: List[Dict]):
        """Save optimized structures with formation energy information"""
        
        # Sort by formation energy
        if info_list:
            sorted_indices = sorted(range(len(info_list)), 
                                  key=lambda i: info_list[i]['final_formation_energy'])
        else:
            sorted_indices = list(range(len(structures)))
        
        # Save structures in order of increasing formation energy
        for rank, idx in enumerate(sorted_indices):
            if idx < len(structures):
                struct = structures[idx]
                info = info_list[idx] if idx < len(info_list) else {}
                
                try:
                    poscar = Poscar(structure=struct)
                    
                    # Create detailed filename
                    formula = struct.formula.replace(' ', '')
                    fe = info.get('final_formation_energy', 0.0)
                    density = info.get('density', struct.density)
                    
                    filename = f"POSCAR_rank{rank+1}_FE{fe:.4f}_density{density:.2f}_{formula}"
                    filepath = self.output_dir / filename
                    
                    poscar.write_file(str(filepath))
                    print(f"   💾 Saved rank {rank+1}: {filepath}")
                    
                except Exception as e:
                    print(f"   ⚠️ Could not save structure {idx}: {e}")
    
    def _save_structures(self, structures: List[Structure], prefix: str):
        """Save structures with simple naming"""
        for i, struct in enumerate(structures):
            try:
                poscar = Poscar(structure=struct)
                formula = struct.formula.replace(' ', '')
                filename = f"POSCAR_{prefix}_{i+1}_{formula}"
                filepath = self.output_dir / filename
                poscar.write_file(str(filepath))
                print(f"   💾 Saved: {filepath}")
            except Exception as e:
                print(f"   ⚠️ Could not save structure {i}: {e}")
    
    def _analyze_and_rank_results(self, structures: List[Structure], 
                                info_list: List[Dict], target_formation_energy: float):
        """Analyze and rank optimization results"""
        
        if not structures:
            return
        
        print(f"\n📊 Results Analysis")
        print("=" * 60)
        
        # Sort by formation energy
        if info_list:
            sorted_info = sorted(info_list, key=lambda x: x['final_formation_energy'])
            
            print(f"🏆 Best Structures (ranked by formation energy):")
            print("   Rank | Formula         | FE (eV/atom) | Improvement | Atoms | Density")
            print("   " + "-" * 75)
            
            for rank, info in enumerate(sorted_info[:10]):  # Top 10
                rank_num = rank + 1
                formula = info['formula'][:15]  # Truncate long formulas
                fe = info['final_formation_energy']
                improvement = info['improvement']
                atoms = info['num_atoms']
                density = info['density']
                
                # Highlight best results
                star = "🌟" if fe < target_formation_energy else "  "
                
                print(f"   {rank_num:4d} | {formula:15s} | {fe:10.4f} | {improvement:9.4f} | {atoms:5d} | {density:7.2f} {star}")
            
            # Statistics
            formation_energies = [info['final_formation_energy'] for info in info_list]
            improvements = [info['improvement'] for info in info_list]
            
            print(f"\n📈 Statistics:")
            print(f"   Best formation energy: {min(formation_energies):.4f} eV/atom")
            print(f"   Average formation energy: {np.mean(formation_energies):.4f} eV/atom")
            print(f"   Total improvement: {sum(improvements):.4f} eV/atom")
            print(f"   Average improvement: {np.mean(improvements):.4f} eV/atom")
            print(f"   Structures below target ({target_formation_energy}): {sum(1 for fe in formation_energies if fe < target_formation_energy)}")
        
        # Property analysis
        print(f"\n🔬 Property Analysis:")
        try:
            normalized_props, raw_props = self.property_optimizer.predict_properties(
                structures, write_poscar=False
            )
            
            if len(raw_props) >= 3:
                fe_values = raw_props[0]
                bg_values = raw_props[1] 
                density_values = raw_props[2]
                
                print(f"   Formation Energy: {np.mean(fe_values):.4f} ± {np.std(fe_values):.4f} eV/atom")
                print(f"   Band Gap: {np.mean(bg_values):.4f} ± {np.std(bg_values):.4f} eV")
                print(f"   Density: {np.mean(density_values):.2f} ± {np.std(density_values):.2f} g/cm³")
        
        except Exception as e:
            print(f"   ⚠️ Property analysis failed: {e}")
        
        # Save analysis report
        self._save_analysis_report(info_list, target_formation_energy)
    
    def _save_analysis_report(self, info_list: List[Dict], target_formation_energy: float):
        """Save detailed analysis report"""
        
        report_path = self.output_dir / "formation_energy_optimization_report.txt"
        
        try:
            with open(report_path, 'w') as f:
                f.write("SASGEN Formation Energy Optimization Report\n")
                f.write("=" * 60 + "\n\n")
                
                f.write(f"Target formation energy: {target_formation_energy} eV/atom\n")
                f.write(f"Total structures optimized: {len(info_list)}\n\n")
                
                if info_list:
                    sorted_info = sorted(info_list, key=lambda x: x['final_formation_energy'])
                    
                    f.write("Ranking by Formation Energy:\n")
                    f.write("-" * 60 + "\n")
                    f.write(f"{'Rank':>4} | {'Formula':>15} | {'FE (eV/atom)':>12} | {'Improvement':>12} | {'Atoms':>6} | {'Density':>8}\n")
                    f.write("-" * 60 + "\n")
                    
                    for rank, info in enumerate(sorted_info):
                        f.write(f"{rank+1:4d} | {info['formula']:>15} | {info['final_formation_energy']:12.4f} | {info['improvement']:12.4f} | {info['num_atoms']:6d} | {info['density']:8.2f}\n")
                    
                    # Statistics
                    formation_energies = [info['final_formation_energy'] for info in info_list]
                    improvements = [info['improvement'] for info in info_list]
                    
                    f.write(f"\nStatistics:\n")
                    f.write(f"Best formation energy: {min(formation_energies):.4f} eV/atom\n")
                    f.write(f"Average formation energy: {np.mean(formation_energies):.4f} eV/atom\n")
                    f.write(f"Standard deviation: {np.std(formation_energies):.4f} eV/atom\n")
                    f.write(f"Total improvement: {sum(improvements):.4f} eV/atom\n")
                    f.write(f"Average improvement: {np.mean(improvements):.4f} eV/atom\n")
                    f.write(f"Structures below target: {sum(1 for fe in formation_energies if fe < target_formation_energy)}\n")
            
            print(f"📄 Analysis report saved: {report_path}")
            
        except Exception as e:
            print(f"⚠️ Could not save analysis report: {e}")


def main():
    """Main function for formation energy optimization"""
    
    parser = argparse.ArgumentParser(description="Formation Energy Optimization using Enhanced SASGEN")
    parser.add_argument('--target_fe', type=float, default=-3.0, help='Target formation energy (eV/atom)')
    parser.add_argument('--num_structures', type=int, default=5, help='Number of structures to optimize')
    parser.add_argument('--bsa_steps', type=int, default=200, help='BSA optimization steps')
    parser.add_argument('--sco_steps', type=int, default=30, help='SCO optimization steps')
    parser.add_argument('--population_size', type=int, default=30, help='BSA population size')
    parser.add_argument('--composition', type=str, default=None, help='Target composition (e.g., "Li:1,Fe:1,O:4")')
    parser.add_argument('--space_group', type=int, default=None, help='Target space group (1-230)')
    parser.add_argument('--max_atoms', type=int, default=50, help='Maximum number of atoms')
    parser.add_argument('--output_dir', type=str, default="./formation_energy_optimization", help='Output directory')
    parser.add_argument('--mode', type=str, choices=['formation_energy', 'photocatalysis'], 
                       default='formation_energy', help='Optimization mode')
    parser.add_argument('--device', type=str, choices=['auto', 'cuda', 'cpu'], default='auto', help='Device to use')
    
    args = parser.parse_args()
    
    # Parse composition
    composition = None
    if args.composition:
        try:
            comp_parts = args.composition.split(',')
            composition = {}
            for part in comp_parts:
                element, count = part.split(':')
                composition[element.strip()] = int(count.strip())
        except:
            print(f"⚠️ Invalid composition format: {args.composition}")
            composition = None
    
    print("🚀 Starting Formation Energy Optimization")
    print("=" * 80)
    
    # Initialize optimizer
    optimizer = FormationEnergyOptimizer(
        output_dir=args.output_dir,
        device=args.device,
        population_size=args.population_size
    )
    
    # Run optimization
    if args.mode == 'formation_energy':
        results = optimizer.optimize_for_low_formation_energy(
            target_formation_energy=args.target_fe,
            num_structures=args.num_structures,
            bsa_steps=args.bsa_steps,
            sco_steps=args.sco_steps,
            composition=composition,
            space_group=args.space_group,
            max_atoms=args.max_atoms
        )
    
    elif args.mode == 'photocatalysis':
        results = optimizer.optimize_for_photocatalysis_with_stability(
            num_structures=args.num_structures,
            bsa_steps=args.bsa_steps,
            sco_steps=args.sco_steps,
            max_formation_energy=args.target_fe,
            composition=composition,
            space_group=args.space_group
        )
    
    print(f"\n🎉 Optimization completed! Found {len(results)} structures.")
    print(f"📁 Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main() 