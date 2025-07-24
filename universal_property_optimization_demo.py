#!/usr/bin/env python3
"""
Universal Property Optimization Demo for SASGEN
Demonstrates the new universal framework for arbitrary material property optimization
"""

import argparse
import os
from typing import Dict, Union, Tuple, Optional, Callable
from pathlib import Path

from main import SASGEN
from sasgen.optimizers import create_photocatalytic_objective


def optimize_formation_energy(output_dir: str = "./formation_energy_optimization",
                            num_structures: int = 3,
                            max_steps: int = 100):
    """
    示例1：形成能最小化
    演示如何优化材料的形成能（目标：最小化）
    """
    print("\n" + "="*60)
    print("📉 Formation Energy Minimization")
    print("="*60)
    
    sasgen = SASGEN(output_dir=output_dir)
    
    # 设置性质目标：形成能最小化
    property_targets = {
        "formation_energy": None  # None表示最小化
    }
    
    # 运行优化
    structures = sasgen.optimize_structures(
        property_targets=property_targets,
        num_structures=num_structures,
        bsa_steps=max_steps,
        sco_steps=20
    )
    
    print(f"✓ Optimized {len(structures)} structures for low formation energy")
    return structures


def optimize_band_gap_target(target_band_gap: float = 2.5,
                           output_dir: str = "./band_gap_target_optimization",
                           num_structures: int = 3,
                           max_steps: int = 100):
    """
    示例2：带隙目标值优化
    演示如何优化材料的带隙到特定值
    """
    print("\n" + "="*60)
    print(f"🎯 Band Gap Target Optimization (Target: {target_band_gap} eV)")
    print("="*60)
    
    sasgen = SASGEN(output_dir=output_dir)
    
    # 设置性质目标：带隙目标值
    property_targets = {
        "band_gap": target_band_gap  # 目标特定值
    }
    
    # 运行优化
    structures = sasgen.optimize_structures(
        property_targets=property_targets,
        num_structures=num_structures,
        bsa_steps=max_steps,
        sco_steps=20
    )
    
    print(f"✓ Optimized {len(structures)} structures for band gap = {target_band_gap} eV")
    return structures


def optimize_band_gap_range(band_gap_range: Tuple[float, float] = (1.5, 3.0),
                          output_dir: str = "./band_gap_range_optimization",
                          num_structures: int = 3,
                          max_steps: int = 100):
    """
    示例3：带隙范围优化
    演示如何优化材料的带隙在特定范围内
    """
    print("\n" + "="*60)
    print(f"📊 Band Gap Range Optimization (Range: {band_gap_range[0]}-{band_gap_range[1]} eV)")
    print("="*60)
    
    sasgen = SASGEN(output_dir=output_dir)
    
    # 设置性质目标：带隙范围
    property_targets = {
        "band_gap": band_gap_range  # 范围 (min, max)
    }
    
    # 运行优化
    structures = sasgen.optimize_structures(
        property_targets=property_targets,
        num_structures=num_structures,
        bsa_steps=max_steps,
        sco_steps=20
    )
    
    print(f"✓ Optimized {len(structures)} structures for band gap in range {band_gap_range} eV")
    return structures


def optimize_multi_properties(output_dir: str = "./multi_property_optimization",
                            num_structures: int = 3,
                            max_steps: int = 150):
    """
    示例4：多性质优化
    演示如何同时优化多个材料性质
    """
    print("\n" + "="*60)
    print("🎯 Multi-Property Optimization")
    print("="*60)
    
    sasgen = SASGEN(output_dir=output_dir)
    
    # 设置多个性质目标
    property_targets = {
        "formation_energy": None,     # 最小化形成能
        "band_gap": (1.3, 3.3),     # 带隙在范围内
        "ehull": None                # 最小化稳定性
    }
    
    # 设置性质权重
    property_weights = {
        "formation_energy": 1.0,     # 形成能权重
        "band_gap": 0.5,             # 带隙权重
        "ehull": 1.0                 # 稳定性权重
    }
    
    # 运行优化
    structures = sasgen.optimize_structures(
        property_targets=property_targets,
        property_weights=property_weights,
        num_structures=num_structures,
        bsa_steps=max_steps,
        sco_steps=20
    )
    
    print(f"✓ Optimized {len(structures)} structures for multiple properties")
    return structures


def optimize_photocatalysts(output_dir: str = "./photocatalyst_optimization",
                          num_structures: int = 3,
                          max_steps: int = 150,
                          band_gap_range: Tuple[float, float] = (1.3, 3.3)):
    """
    示例5：光催化材料优化（使用定制目标函数）
    演示如何使用定制的光催化目标函数
    """
    print("\n" + "="*60)
    print(f"🌞 Photocatalytic Material Optimization (Custom Objective)")
    print("="*60)
    
    sasgen = SASGEN(output_dir=output_dir)
    
    # 使用便利方法
    structures = sasgen.optimize_for_photocatalysis(
        num_structures=num_structures,
        bsa_steps=max_steps,
        sco_steps=20,
        band_gap_range=band_gap_range
    )
    
    print(f"✓ Optimized {len(structures)} photocatalytic materials")
    return structures


def optimize_with_custom_objective(output_dir: str = "./custom_objective_optimization",
                                 num_structures: int = 2,
                                 max_steps: int = 100):
    """
    示例6：使用完全定制的目标函数
    演示如何创建和使用自定义目标函数
    """
    print("\n" + "="*60)
    print("🔧 Custom Objective Function Optimization")
    print("="*60)
    
    sasgen = SASGEN(output_dir=output_dir)
    
    # 定义定制目标函数
    def custom_objective(structure, property_models):
        """
        定制目标函数：优化低形成能和中等带隙的组合
        """
        try:
            formation_energy_model = property_models.get('formation_energy')
            band_gap_model = property_models.get('band_gap')
            
            if formation_energy_model and band_gap_model:
                fe = formation_energy_model.predict_structure(structure)
                bg = band_gap_model.predict_structure(structure)
                
                if hasattr(fe, '__iter__'):
                    fe = fe[0]
                if hasattr(bg, '__iter__'):
                    bg = bg[0]
                
                # 定制评分：低形成能 + 中等带隙奖励
                fe_score = float(fe)  # 最小化形成能
                bg_penalty = abs(float(bg) - 2.0)  # 倾向于2.0 eV带隙
                
                return fe_score + 0.5 * bg_penalty
            else:
                return 100.0  # 惩罚
                
        except Exception as e:
            print(f"Custom objective failed: {e}")
            return 100.0
    
    # 设置性质目标（这些将被用于模型加载，但评分由定制函数决定）
    property_targets = {
        "formation_energy": None,
        "band_gap": None
    }
    
    # 运行优化
    structures = sasgen.optimize_structures(
        property_targets=property_targets,
        num_structures=num_structures,
        bsa_steps=max_steps,
        sco_steps=20,
        custom_objective=custom_objective
    )
    
    print(f"✓ Optimized {len(structures)} structures with custom objective")
    return structures


def optimize_with_constraints(output_dir: str = "./constrained_optimization",
                            num_structures: int = 2,
                            max_steps: int = 100):
    """
    示例7：带约束的性质优化
    演示如何在指定组分、空间群的约束下进行优化
    """
    print("\n" + "="*60)
    print("🔒 Constrained Property Optimization")
    print("="*60)
    
    sasgen = SASGEN(output_dir=output_dir)
    
    # 设置约束
    composition = {"Li": 1, "Fe": 1, "O": 4}  # 锂铁氧化物
    space_group = 63  # Cmcm空间群
    
    # 设置性质目标
    property_targets = {
        "formation_energy": None,  # 最小化形成能
        "band_gap": (1.0, 4.0)    # 带隙范围
    }
    
    # 运行约束优化
    structures = sasgen.optimize_structures(
        property_targets=property_targets,
        num_structures=num_structures,
        composition=composition,
        space_group=space_group,
        bsa_steps=max_steps,
        sco_steps=20
    )
    
    print(f"✓ Optimized {len(structures)} structures with composition and space group constraints")
    return structures


def property_auto_discovery_demo(property_name: str = "formation_energy",
                               models_dir: str = "prop_models"):
    """
    示例8：性质模型自动发现演示
    演示系统如何自动发现和加载性质模型
    """
    print("\n" + "="*60)
    print(f"🔍 Property Model Auto-Discovery Demo")
    print("="*60)
    
    from sasgen.optimizers import UniversalObjectiveFunction
    
    # 测试性质模型自动发现
    property_targets = {property_name: None}
    
    try:
        objective_function = UniversalObjectiveFunction(
            property_targets=property_targets,
            property_models_dir=models_dir
        )
        
        print(f"✓ Successfully discovered and loaded model for: {property_name}")
        print(f"   Models directory: {models_dir}")
        print(f"   Available models: {list(objective_function.property_models.keys())}")
        
        return True
        
    except Exception as e:
        print(f"❌ Model discovery failed for {property_name}: {e}")
        return False


def main():
    """主演示函数"""
    parser = argparse.ArgumentParser(description="Universal Property Optimization Demo")
    parser.add_argument("--mode", choices=[
        "formation_energy", "band_gap_target", "band_gap_range", 
        "multi_property", "photocatalyst", "custom_objective", 
        "constrained", "auto_discovery", "all"
    ], default="all", help="Optimization mode to run")
    parser.add_argument("--num_structures", type=int, default=2, help="Number of structures to optimize")
    parser.add_argument("--max_steps", type=int, default=50, help="Maximum BSA optimization steps")
    parser.add_argument("--output_dir", type=str, default="./universal_optimization_demo", help="Output directory")
    
    args = parser.parse_args()
    
    print("🔬 SASGEN Universal Property Optimization Demo")
    print("=" * 80)
    print(f"Mode: {args.mode}")
    print(f"Structures per optimization: {args.num_structures}")
    print(f"Max optimization steps: {args.max_steps}")
    print(f"Output directory: {args.output_dir}")
    
    # 创建总输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    try:
        if args.mode == "formation_energy" or args.mode == "all":
            optimize_formation_energy(
                output_dir=os.path.join(args.output_dir, "formation_energy"),
                num_structures=args.num_structures,
                max_steps=args.max_steps
            )
        
        if args.mode == "band_gap_target" or args.mode == "all":
            optimize_band_gap_target(
                target_band_gap=2.5,
                output_dir=os.path.join(args.output_dir, "band_gap_target"),
                num_structures=args.num_structures,
                max_steps=args.max_steps
            )
        
        if args.mode == "band_gap_range" or args.mode == "all":
            optimize_band_gap_range(
                band_gap_range=(1.5, 3.0),
                output_dir=os.path.join(args.output_dir, "band_gap_range"),
                num_structures=args.num_structures,
                max_steps=args.max_steps
            )
        
        if args.mode == "multi_property" or args.mode == "all":
            optimize_multi_properties(
                output_dir=os.path.join(args.output_dir, "multi_property"),
                num_structures=args.num_structures,
                max_steps=args.max_steps
            )
        
        if args.mode == "photocatalyst" or args.mode == "all":
            optimize_photocatalysts(
                output_dir=os.path.join(args.output_dir, "photocatalyst"),
                num_structures=args.num_structures,
                max_steps=args.max_steps
            )
        
        if args.mode == "custom_objective" or args.mode == "all":
            optimize_with_custom_objective(
                output_dir=os.path.join(args.output_dir, "custom_objective"),
                num_structures=args.num_structures,
                max_steps=args.max_steps
            )
        
        if args.mode == "constrained" or args.mode == "all":
            optimize_with_constraints(
                output_dir=os.path.join(args.output_dir, "constrained"),
                num_structures=args.num_structures,
                max_steps=args.max_steps
            )
        
        if args.mode == "auto_discovery" or args.mode == "all":
            property_auto_discovery_demo()
        
        print("\n🎉 Universal optimization demo completed successfully!")
        print(f"📁 Results saved to: {args.output_dir}")
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main() 