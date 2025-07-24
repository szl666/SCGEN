#!/usr/bin/env python3
"""
SASGEN主程序：整合CIVAE、BSA和SCO的完整材料设计框架
基于现有的generators.py和optimizers.py功能
Enhanced with universal multi-property optimization capabilities
"""

import os
import torch
import numpy as np
from typing import List, Dict, Optional, Tuple, Any, Union, Callable
from pathlib import Path
from pymatgen.core import Structure
from pymatgen.io.vasp.inputs import Poscar

# 导入SASGEN现有组件
from sasgen.generators import CIVAEGenerator
from sasgen.optimizers import (EnhancedLatentVectorBSAOptimizer,
                              UniversalPropertyOptimizer,
                              UniversalObjectiveFunction,
                              create_photocatalytic_objective)
from sasgen.wyckoff import get_primitive_wps
from sasgen.sco import WyckoffOptimizer
from sasgen.potentials import MatterSimPotential


class SASGEN:
    """
    SASGEN主类：整合CIVAE、BSA和SCO的完整材料设计框架
    Enhanced with universal multi-property optimization capabilities
    """
    
    def __init__(self, output_dir: str = "./sasgen_output"):
        """
        初始化SASGEN类
        
        Args:
            output_dir: 输出目录
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 初始化现有组件
        print("🔧 Initializing SASGEN components...")
        self.civae_generator = CIVAEGenerator()
        self.potential = MatterSimPotential()
        
        # 初始化增强的优化器
        self._initialize_enhanced_optimizers()
        
        print(f"✓ SASGEN initialized with device: {self.device}")
    
    def _initialize_enhanced_optimizers(self):
        """初始化增强的优化器组件"""
        try:
            # 获取latent space维度
            if hasattr(self.civae_generator.model, 'hparams'):
                if hasattr(self.civae_generator.model.hparams, 'latent_dim'):
                    latent_dim = self.civae_generator.model.hparams.latent_dim
                elif hasattr(self.civae_generator.model.hparams, 'hidden_dim'):
                    latent_dim = self.civae_generator.model.hparams.hidden_dim
                else:
                    latent_dim = 256
            else:
                latent_dim = 256
            
            # 初始化增强的BSA优化器
            self.enhanced_bsa = EnhancedLatentVectorBSAOptimizer(
                civae_generator=self.civae_generator,
                latent_dim=latent_dim,
                device=self.device,
                save_trajectories=True,
                trajectory_path=str(self.output_dir / "bsa_trajectories")
            )
            
            print("✓ Enhanced BSA optimizer initialized")
            
        except Exception as e:
            print(f"⚠️ Warning: Enhanced optimizer initialization failed: {e}")
            self.enhanced_bsa = None
    
    def generate_random_structures(self,
                                 num_structures: int = 5,
                                 composition: Optional[Dict[str, int]] = None,
                                 space_group: Optional[int] = None,
                                 lattice_params: Optional[Dict] = None,
                                 max_atoms: int = 50) -> List[Structure]:
        """
        随机结构生成功能：通过随机输入CIVAE的latent vector实现
        在get_struct_from_z过程中根据用户需求修改空间群、组分和晶格
        
        Args:
            num_structures: 生成结构数量
            composition: 指定组分 {"Ca": 1, "Ti": 1, "O": 3}
            space_group: 指定空间群编号 (1-230)
            lattice_params: 指定晶格参数 {"a": 5.0, "b": 5.0, "c": 5.0, "alpha": 90, "beta": 90, "gamma": 90}
            max_atoms: 最大原子数
            
        Returns:
            生成的结构列表
        """
        
        print(f"🎲 Generating {num_structures} random structures...")
        print(f"   Composition: {composition}")
        print(f"   Space group: {space_group}")
        print(f"   Lattice params: {lattice_params}")
        
        try:
            # 获取latent space维度
            if hasattr(self.civae_generator.model, 'hparams'):
                if hasattr(self.civae_generator.model.hparams, 'latent_dim'):
                    latent_dim = self.civae_generator.model.hparams.latent_dim
                elif hasattr(self.civae_generator.model.hparams, 'hidden_dim'):
                    latent_dim = self.civae_generator.model.hparams.hidden_dim
                else:
                    latent_dim = 256
            else:
                latent_dim = 256
            
            final_structures = []
            attempts = 0
            max_attempts = num_structures * 5  # 最多尝试5倍的次数
            
            # 判断用户是否指定了任何约束条件
            has_constraints = composition is not None or space_group is not None or lattice_params is not None
            
            while len(final_structures) < num_structures and attempts < max_attempts:
                # 随机采样latent vector
                z = torch.randn(1, latent_dim, device=self.device)
                
                if has_constraints:
                    # 用户指定了约束条件，使用约束生成方法
                    structures = self.civae_generator.get_struct_from_z_with_constraints(
                        z, composition, space_group, lattice_params
                    )
                else:
                    # 用户没有指定约束，使用原始CIVAE生成方法
                    structures = self.civae_generator.get_struct_from_z(z)
                
                # 检查生成的结构
                for struct in structures:
                    if len(struct) <= max_atoms:
                        final_structures.append(struct)
                        if len(final_structures) >= num_structures:
                            break
                
                attempts += 1
            
            # 取前num_structures个结构
            final_structures = final_structures[:num_structures]
            
            # 保存结构
            self._save_structures(final_structures, prefix="random_gen")
            
            print(f"✓ Generated {len(final_structures)} structures successfully")
            return final_structures
            
        except Exception as e:
            print(f"❌ Error in generate_random_structures: {e}")
            return []
    
    def optimize_structures(self,
                          property_targets: Dict[str, Union[float, Tuple[float, float], None]],
                          num_structures: int = 3,
                          composition: Optional[Dict[str, int]] = None,
                          space_group: Optional[int] = None,
                          lattice_params: Optional[Dict] = None,
                          bsa_steps: int = 150,
                          sco_steps: int = 20,
                          max_atoms: int = 50,
                          property_weights: Optional[Dict[str, float]] = None,
                          property_models_dir: str = "prop_models",
                          custom_objective: Optional[Callable] = None) -> List[Structure]:
        """
        通用结构生成与性质优化功能：支持任意材料性质优化
        Auto-discovery of property models from property_models directory
        
        Args:
            property_targets: 性质目标字典
                - 最小化: {"formation_energy": None}
                - 目标值: {"band_gap": 2.5}
                - 范围: {"band_gap": (1.3, 3.3)}
            num_structures: 优化结构数量
            composition: 指定组分
            space_group: 指定空间群
            lattice_params: 指定晶格参数
            bsa_steps: BSA优化步数
            sco_steps: SCO优化步数
            max_atoms: 最大原子数
            property_weights: 性质权重字典
            property_models_dir: 性质模型目录
            custom_objective: 定制目标函数（如光催化）
            
        Returns:
            优化后的结构列表
        """
        
        print(f"⚙️ Optimizing {num_structures} structures for properties...")
        print(f"   Property targets: {property_targets}")
        print(f"   Property weights: {property_weights}")
        print(f"   Custom objective: {'Yes' if custom_objective else 'No'}")
        print(f"   BSA steps: {bsa_steps}, SCO steps: {sco_steps}")
        print(f"   Property models dir: {property_models_dir}")
        
        if self.enhanced_bsa is None:
            print("❌ Enhanced BSA optimizer not available")
            return []
        
        optimized_structures = []
        has_constraints = composition is not None or space_group is not None or lattice_params is not None
        
        try:
            # 创建通用性质优化器
            property_optimizer = UniversalPropertyOptimizer(
                property_targets=property_targets,
                property_weights=property_weights,
                property_models_dir=property_models_dir,
                custom_objective=custom_objective,
                poscar_output_path=str(self.output_dir / "optimization_poscars")
            )
            
            for struct_idx in range(num_structures):
                print(f"   📍 Optimizing structure {struct_idx+1}/{num_structures}...")
                
                # 使用通用BSA优化
                best_struct = self._run_universal_bsa_optimization(
                    property_optimizer=property_optimizer,
                    max_steps=bsa_steps,
                    composition=composition,
                    space_group=space_group,
                    lattice_params=lattice_params,
                    max_atoms=max_atoms,
                    has_constraints=has_constraints
                )
                
                if best_struct is None:
                    print(f"      ❌ Property optimization failed for structure {struct_idx+1}")
                    continue
                
                print(f"      ✓ Property optimization completed: {best_struct.formula}")
                
                # Step 2: 使用SCO优化坐标
                print(f"      ⚙️ SCO optimization (steps={sco_steps})...")
                
                try:
                    # 枚举Wyckoff位置
                    wyckoff_list = get_primitive_wps(best_struct, quick_enumerate=True)
                    
                    if not wyckoff_list:
                        print(f"      ⚠️ Wyckoff enumeration failed, using structure as-is")
                        optimized_structures.append(best_struct)
                        continue
                    
                    # 创建SCO优化器
                    sco_optimizer = WyckoffOptimizer(
                        structures=[best_struct],
                        wyckoff_lists=[wyckoff_list],
                        potential=self.potential,
                        save_traj=True,
                        traj_path=str(self.output_dir)
                    )
                    
                    # 运行SCO优化
                    sco_results = sco_optimizer.batch_optimize(
                        max_steps=sco_steps,
                        save_interval=1,
                        output_prefix=f'optimized_struct_{struct_idx}'
                    )
                    
                    if sco_results and sco_results[0] is not None:
                        optimized_struct = sco_results[0]
                        print(f"      ✓ SCO completed: {optimized_struct.formula}")
                        optimized_structures.append(optimized_struct)
                    else:
                        print(f"      ⚠️ SCO failed, using generated structure")
                        optimized_structures.append(best_struct)
                
                except Exception as e:
                    print(f"      ⚠️ Structure {struct_idx+1} optimization failed: {e}")
                    optimized_structures.append(best_struct)
            
            # 保存优化结果并分析性质
            self._save_structures_with_analysis(optimized_structures, property_optimizer, prefix="optimized")
            
            print(f"\n✓ Optimization completed: {len(optimized_structures)} structures")
            return optimized_structures
            
        except Exception as e:
            print(f"❌ Error in optimize_structures: {e}")
            return optimized_structures
    
    def optimize_for_photocatalysis(self,
                                  num_structures: int = 3,
                                  composition: Optional[Dict[str, int]] = None,
                                  space_group: Optional[int] = None,
                                  lattice_params: Optional[Dict] = None,
                                  bsa_steps: int = 150,
                                  sco_steps: int = 20,
                                  max_atoms: int = 50,
                                  band_gap_range: Tuple[float, float] = (1.3, 3.3)) -> List[Structure]:
        """
        光催化材料优化 - 基于通用优化框架的便利方法
        
        Args:
            num_structures: 优化结构数量
            composition: 指定组分
            space_group: 指定空间群
            lattice_params: 指定晶格参数
            bsa_steps: BSA优化步数
            sco_steps: SCO优化步数
            max_atoms: 最大原子数
            band_gap_range: 带隙范围 (eV)
            
        Returns:
            优化的光催化材料结构列表
        """
        
        print(f"🌞 Optimizing {num_structures} photocatalytic materials...")
        print(f"   Band gap range: {band_gap_range} eV")
        
        # 设置光催化性质目标
        property_targets = {
            'band_gap': band_gap_range,
            'ehull': None,  # 最小化形成能
            'Gpbx': None   # 最小化Gibbs自由能
        }
        
        property_weights = {
            'band_gap': 1.0,
            'ehull': 1.0,
            'Gpbx': 1.0
        }
        
        # 使用光催化定制目标函数
        custom_objective = create_photocatalytic_objective()
        
        return self.optimize_structures(
            property_targets=property_targets,
            num_structures=num_structures,
            composition=composition,
            space_group=space_group,
            lattice_params=lattice_params,
            bsa_steps=bsa_steps,
            sco_steps=sco_steps,
            max_atoms=max_atoms,
            property_weights=property_weights,
            custom_objective=custom_objective
        )
    
    def _run_universal_bsa_optimization(self,
                                      property_optimizer: UniversalPropertyOptimizer,
                                      max_steps: int,
                                      composition: Optional[Dict[str, int]],
                                      space_group: Optional[int],
                                      lattice_params: Optional[Dict],
                                      max_atoms: int,
                                      has_constraints: bool) -> Optional[Structure]:
        """运行通用BSA优化"""
        try:
            if hasattr(self.civae_generator.model, 'hparams'):
                if hasattr(self.civae_generator.model.hparams, 'latent_dim'):
                    latent_dim = self.civae_generator.model.hparams.latent_dim
                elif hasattr(self.civae_generator.model.hparams, 'hidden_dim'):
                    latent_dim = self.civae_generator.model.hparams.hidden_dim
                else:
                    latent_dim = 256
            else:
                latent_dim = 256
            
            # BSA参数
            population_size = 20
            population = torch.randn(population_size, latent_dim, device=self.device)
            
            best_fitness = float('inf')
            best_structure = None
            
            # BSA优化循环
            for step in range(max_steps):
                fitness_values = []
                structures = []
                
                for i, z in enumerate(population):
                    try:
                        # 生成结构
                        if has_constraints:
                            struct_list = self.civae_generator.get_struct_from_z_with_constraints(
                                z.unsqueeze(0), composition, space_group, lattice_params
                            )
                        else:
                            struct_list = self.civae_generator.get_struct_from_z(z.unsqueeze(0))
                        
                        if struct_list and len(struct_list[0]) <= max_atoms:
                            structure = struct_list[0]
                            structures.append(structure)
                            
                            # 评估适应度
                            fitness = property_optimizer.evaluate_structure(structure)
                            fitness_values.append(fitness)
                            
                            # 更新最佳结构
                            if fitness < best_fitness:
                                best_fitness = fitness
                                best_structure = structure
                        else:
                            fitness_values.append(1000.0)
                            structures.append(None)
                    
                    except Exception as e:
                        fitness_values.append(1000.0)
                        structures.append(None)
                
                # BSA更新（简化版）
                if step % 20 == 0 and step > 0:
                    print(f"        Step {step}: Best fitness = {best_fitness:.4f}")
                
                # 简化的种群更新
                fitness_array = np.array(fitness_values)
                best_indices = np.argsort(fitness_array)[:population_size//2]
                
                new_population = torch.zeros_like(population)
                for i in range(population_size):
                    if i < len(best_indices):
                        new_population[i] = population[best_indices[i]]
                    else:
                        # 变异
                        parent_idx = np.random.choice(best_indices)
                        new_population[i] = population[parent_idx] + 0.1 * torch.randn_like(population[parent_idx])
                
                population = new_population
            
            return best_structure
            
        except Exception as e:
            print(f"      ❌ BSA optimization failed: {e}")
            return None
    
    def analyze_properties(self,
                          structures: List[Structure],
                          property_list: List[str] = None,
                          output_file: str = "property_analysis.txt") -> Dict:
        """
        分析结构的材料性质
        
        Args:
            structures: 结构列表
            property_list: 要分析的性质列表
            output_file: 输出文件名
            
        Returns:
            性质分析结果字典
        """
        
        if property_list is None:
            property_list = ['formation_energy', 'band_gap', 'density', 'volume']
        
        print(f"📊 Analyzing {len(structures)} structures for properties: {property_list}")
        
        try:
            # 创建性质目标字典（用于分析）
            property_targets = {prop: None for prop in property_list}
            
            # 初始化性质优化器
            property_optimizer = UniversalPropertyOptimizer(
                property_targets=property_targets,
                poscar_output_path=str(self.output_dir / "analysis_poscars")
            )
            
            # 预测性质
            predictions = property_optimizer.get_property_predictions(structures)
            
            # 整理结果
            results = {
                'structures': len(structures),
                'properties': {}
            }
            
            for prop_name, values in predictions.items():
                if values:
                    results['properties'][prop_name] = {
                        'values': values,
                        'mean': float(np.mean(values)),
                        'std': float(np.std(values)),
                        'min': float(np.min(values)),
                        'max': float(np.max(values))
                    }
            
            # 保存分析结果
            output_path = self.output_dir / output_file
            with open(output_path, 'w') as f:
                f.write("SASGEN Property Analysis Results\n")
                f.write("=" * 50 + "\n\n")
                
                f.write(f"Number of structures analyzed: {len(structures)}\n")
                f.write(f"Properties analyzed: {', '.join(property_list)}\n\n")
                
                for prop_name, prop_data in results['properties'].items():
                    f.write(f"{prop_name.upper()}:\n")
                    f.write(f"  Mean: {prop_data['mean']:.4f}\n")
                    f.write(f"  Std:  {prop_data['std']:.4f}\n")
                    f.write(f"  Min:  {prop_data['min']:.4f}\n")
                    f.write(f"  Max:  {prop_data['max']:.4f}\n")
                    f.write(f"  Values: {prop_data['values']}\n\n")
            
            print(f"✓ Property analysis saved to: {output_path}")
            return results
            
        except Exception as e:
            print(f"❌ Property analysis failed: {e}")
            return {}
    
    def _save_structures_with_analysis(self, 
                                     structures: List[Structure], 
                                     property_optimizer: UniversalPropertyOptimizer,
                                     prefix: str = "struct"):
        """保存结构并进行性质分析"""
        if not structures:
            return
        
        try:
            # 保存结构并分析性质
            property_optimizer.save_structures_with_properties(
                structures=structures,
                step=0,
                prefix=prefix
            )
            
            # 获取性质预测
            predictions = property_optimizer.get_property_predictions(structures)
            
            # 保存分析报告
            analysis_file = self.output_dir / f"{prefix}_analysis.txt"
            with open(analysis_file, 'w') as f:
                f.write(f"Property Analysis for {prefix} structures\n")
                f.write("=" * 50 + "\n\n")
                f.write(f"Number of structures: {len(structures)}\n\n")
                
                for prop, values in predictions.items():
                    if values:
                        f.write(f"{prop.upper()}:\n")
                        f.write(f"  Mean: {np.mean(values):.4f}\n")
                        f.write(f"  Std:  {np.std(values):.4f}\n")
                        f.write(f"  Min:  {np.min(values):.4f}\n")
                        f.write(f"  Max:  {np.max(values):.4f}\n")
                        f.write(f"  Values: {[f'{v:.4f}' for v in values]}\n\n")
                
                # 按性质值排序结构
                for prop, values in predictions.items():
                    f.write(f"Structures ranked by {prop}:\n")
                    sorted_indices = np.argsort(values)
                    for i, idx in enumerate(sorted_indices):
                        f.write(f"  {i+1}. {structures[idx].formula}: {values[idx]:.4f}\n")
                    f.write("\n")
            
            print(f"✓ Structures and analysis saved to {self.output_dir}")
            
        except Exception as e:
            print(f"⚠️ Could not save structures with analysis: {e}")
            # 回退到简单保存
            self._save_structures(structures, prefix)
    
    def _save_structures(self, structures: List[Structure], prefix: str = "struct"):
        """保存结构到POSCAR文件"""
        
        for i, struct in enumerate(structures):
            try:
                poscar = Poscar(structure=struct)
                filename = self.output_dir / f"POSCAR_{prefix}_{i+1}_{struct.formula.replace(' ', '')}"
                poscar.write_file(str(filename))
                print(f"   💾 Saved: {filename}")
                
            except Exception as e:
                print(f"Warning: Could not save structure {i+1}: {e}")


def demo_universal_optimization():
    """演示通用性质优化功能"""
    
    print("\n" + "="*60)
    print("🎯 DEMO: Universal Property Optimization")
    print("="*60)
    
    sasgen = SASGEN(output_dir="./demo_universal_optimization")
    
    # 示例1：形成能最小化
    print("\n1. Formation energy minimization:")
    formation_energy_structs = sasgen.optimize_structures(
        property_targets={"formation_energy": None},  # None表示最小化
        num_structures=2,
        bsa_steps=50,
        sco_steps=10
    )
    
    # 示例2：带隙目标优化
    print("\n2. Band gap target optimization:")
    bandgap_target_structs = sasgen.optimize_structures(
        property_targets={"band_gap": 2.5},  # 目标值2.5 eV
        num_structures=2,
        bsa_steps=50,
        sco_steps=10
    )
    
    # 示例3：带隙范围优化
    print("\n3. Band gap range optimization:")
    bandgap_range_structs = sasgen.optimize_structures(
        property_targets={"band_gap": (1.5, 3.0)},  # 范围1.5-3.0 eV
        num_structures=2,
        bsa_steps=50,
        sco_steps=10
    )
    
    # 示例4：多性质优化
    print("\n4. Multi-property optimization:")
    multi_prop_structs = sasgen.optimize_structures(
        property_targets={
            "formation_energy": None,  # 最小化
            "band_gap": (1.3, 3.3)   # 范围
        },
        property_weights={"formation_energy": 1.0, "band_gap": 0.5},
        num_structures=2,
        bsa_steps=50,
        sco_steps=10
    )
    
    # 示例5：光催化优化（使用定制目标函数）
    print("\n5. Photocatalytic optimization:")
    photocatalyst_structs = sasgen.optimize_for_photocatalysis(
        num_structures=2,
        bsa_steps=50,
        sco_steps=10,
        band_gap_range=(1.5, 3.0)
    )
    
    return (formation_energy_structs + bandgap_target_structs + 
            bandgap_range_structs + multi_prop_structs + photocatalyst_structs)


def demo_random_generation():
    """演示随机结构生成功能"""
    
    print("\n" + "="*60)
    print("🎲 DEMO: Random Structure Generation")
    print("="*60)
    
    sasgen = SASGEN(output_dir="./demo_random_output")
    
    # 示例1：完全随机生成
    print("\n1. Completely random generation:")
    random_structs = sasgen.generate_random_structures(num_structures=3)
    
    # 示例2：指定组分
    print("\n2. Generation with specified composition:")
    comp_structs = sasgen.generate_random_structures(
        num_structures=2,
        composition={"Ca": 1, "Ti": 1, "O": 3}
    )
    
    return random_structs + comp_structs


def demo_property_analysis():
    """演示性质分析功能"""
    
    print("\n" + "="*60)
    print("📊 DEMO: Property Analysis")
    print("="*60)
    
    sasgen = SASGEN(output_dir="./demo_analysis")
    
    # 生成一些结构用于分析
    structures = sasgen.generate_random_structures(num_structures=5)
    
    if structures:
        # 分析性质
        results = sasgen.analyze_properties(
            structures=structures,
            property_list=['formation_energy', 'band_gap'],
            output_file="demo_property_analysis.txt"
        )
        
        print(f"Analysis results: {results}")
    else:
        print("No structures generated for analysis")


if __name__ == "__main__":
    print("🔬 SASGEN: Enhanced Universal Structure Optimization Framework")
    print("=" * 80)
    
    # 检查CUDA可用性
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✓ CUDA available: {torch.cuda.get_device_name()}")
        else:
            print("⚠️ CUDA not available, using CPU")
    except ImportError:
        print("⚠️ PyTorch not available")
    
    # 运行演示
    try:
        # 演示随机结构生成
        demo_random_generation()
        
        # 演示通用性质优化
        demo_universal_optimization()
        
        # 演示性质分析
        demo_property_analysis()
        
        print("\n🎉 All universal optimization demos completed successfully!")
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc() 