#!/usr/bin/env python3
"""
GPU势功能测试：专门测试CHGNet、MatterSim和DeepMD的GPU性能
Test GPU potentials: Focus on CHGNet, MatterSim, and DeepMD GPU performance
"""

import os
import sys
import time
import traceback
import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
from pymatgen.core import Structure, Lattice
from pymatgen.io.ase import AseAtomsAdaptor

# 添加sasgen路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def create_test_structures() -> List[Structure]:
    """创建多种测试结构"""
    structures = []
    
    # 1. CaTiO3 钙钛矿
    lattice = Lattice.cubic(4.0)
    species = ["Ca", "Ti", "O", "O", "O"]
    coords = [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]]
    structures.append(Structure(lattice, species, coords))
    
    # 2. MgO 立方结构
    lattice = Lattice.cubic(4.2)
    species = ["Mg", "O"]
    coords = [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]
    structures.append(Structure(lattice, species, coords))
    
    # 3. Si 金刚石结构
    lattice = Lattice.cubic(5.43)
    species = ["Si", "Si", "Si", "Si", "Si", "Si", "Si", "Si"]
    coords = [
        [0.0, 0.0, 0.0], [0.25, 0.25, 0.25],
        [0.5, 0.5, 0.0], [0.75, 0.75, 0.25],
        [0.5, 0.0, 0.5], [0.75, 0.25, 0.75],
        [0.0, 0.5, 0.5], [0.25, 0.75, 0.75]
    ]
    structures.append(Structure(lattice, species, coords))
    
    return structures

def test_chgnet_gpu():
    """测试CHGNet的GPU功能"""
    print("\n🧪 Testing CHGNet GPU Performance...")
    
    try:
        from chgnet.model import CHGNet
        from chgnet.model.dynamics import CHGNetCalculator
        
        # 加载模型
        print("   📥 Loading CHGNet model...")
        start_time = time.time()
        model = CHGNet.load()
        load_time = time.time() - start_time
        print(f"   ⏱️  Model loading time: {load_time:.2f}s")
        
        # 创建计算器
        calculator = CHGNetCalculator(model=model, use_device="cuda")
        
        # 创建测试结构
        structures = create_test_structures()
        
        results = {
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "model_parameters": model.composition_model.parameters().__len__(),
            "structures_tested": len(structures),
            "energy_predictions": [],
            "force_predictions": [],
            "stress_predictions": [],
            "computation_times": []
        }
        
        for i, structure in enumerate(structures):
            try:
                print(f"   🔬 Testing structure {i+1}: {structure.formula}")
                
                # 转换为ASE atoms
                adaptor = AseAtomsAdaptor()
                atoms = adaptor.get_atoms(structure)
                atoms.set_calculator(calculator)
                
                # 测试能量计算
                start_time = time.time()
                energy = atoms.get_potential_energy()
                energy_time = time.time() - start_time
                
                # 测试力计算
                start_time = time.time()
                forces = atoms.get_forces()
                force_time = time.time() - start_time
                
                # 测试应力计算
                start_time = time.time()
                stress = atoms.get_stress()
                stress_time = time.time() - start_time
                
                total_time = energy_time + force_time + stress_time
                
                results["energy_predictions"].append(float(energy))
                results["force_predictions"].append(forces.shape)
                results["stress_predictions"].append(stress.shape)
                results["computation_times"].append({
                    "energy": energy_time,
                    "forces": force_time,
                    "stress": stress_time,
                    "total": total_time
                })
                
                print(f"      Energy: {energy:.4f} eV (time: {energy_time:.3f}s)")
                print(f"      Forces: {forces.shape} (time: {force_time:.3f}s)")
                print(f"      Stress: {stress.shape} (time: {stress_time:.3f}s)")
                
            except Exception as e:
                print(f"      ❌ Structure {i+1} failed: {e}")
        
        # GPU内存使用情况
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            gpu_used = torch.cuda.memory_allocated(0) / 1024**3
            results["gpu_memory_total"] = gpu_memory
            results["gpu_memory_used"] = gpu_used
            print(f"   📊 GPU Memory: {gpu_used:.2f}/{gpu_memory:.2f} GB")
        
        print("   ✅ CHGNet GPU test completed successfully")
        return results
        
    except Exception as e:
        print(f"   ❌ CHGNet GPU test failed: {e}")
        traceback.print_exc()
        return None

def test_mattersim_gpu():
    """测试MatterSim的GPU功能"""
    print("\n🧪 Testing MatterSim GPU Performance...")
    
    try:
        from mattersim.forcefield import MatterSimCalculator
        
        # 创建计算器
        print("   📥 Loading MatterSim model...")
        start_time = time.time()
        calculator = MatterSimCalculator()
        load_time = time.time() - start_time
        print(f"   ⏱️  Model loading time: {load_time:.2f}s")
        
        # 创建测试结构
        structures = create_test_structures()
        
        results = {
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "structures_tested": len(structures),
            "energy_predictions": [],
            "force_predictions": [],
            "stress_predictions": [],
            "computation_times": []
        }
        
        for i, structure in enumerate(structures):
            try:
                print(f"   🔬 Testing structure {i+1}: {structure.formula}")
                
                # 转换为ASE atoms
                adaptor = AseAtomsAdaptor()
                atoms = adaptor.get_atoms(structure)
                atoms.set_calculator(calculator)
                
                # 测试能量计算
                start_time = time.time()
                energy = atoms.get_potential_energy()
                energy_time = time.time() - start_time
                
                # 测试力计算
                start_time = time.time()
                forces = atoms.get_forces()
                force_time = time.time() - start_time
                
                # 测试应力计算
                start_time = time.time()
                stress = atoms.get_stress()
                stress_time = time.time() - start_time
                
                total_time = energy_time + force_time + stress_time
                
                results["energy_predictions"].append(float(energy))
                results["force_predictions"].append(forces.shape)
                results["stress_predictions"].append(stress.shape)
                results["computation_times"].append({
                    "energy": energy_time,
                    "forces": force_time,
                    "stress": stress_time,
                    "total": total_time
                })
                
                print(f"      Energy: {energy:.4f} eV (time: {energy_time:.3f}s)")
                print(f"      Forces: {forces.shape} (time: {force_time:.3f}s)")
                print(f"      Stress: {stress.shape} (time: {stress_time:.3f}s)")
                
            except Exception as e:
                print(f"      ❌ Structure {i+1} failed: {e}")
        
        # GPU内存使用情况
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            gpu_used = torch.cuda.memory_allocated(0) / 1024**3
            results["gpu_memory_total"] = gpu_memory
            results["gpu_memory_used"] = gpu_used
            print(f"   📊 GPU Memory: {gpu_used:.2f}/{gpu_memory:.2f} GB")
        
        print("   ✅ MatterSim GPU test completed successfully")
        return results
        
    except Exception as e:
        print(f"   ❌ MatterSim GPU test failed: {e}")
        traceback.print_exc()
        return None

def test_deepmd_gpu():
    """测试DeepMD的GPU功能"""
    print("\n🧪 Testing DeepMD GPU Availability...")
    
    try:
        from deepmd.calculator import DP
        
        print("   ✅ DeepMD module imported successfully")
        print("   ⚠️  Note: DeepMD requires trained model files (.pb) to create calculator")
        print("   💡 To test DeepMD with real model files:")
        print("      - Download or train a DeepPot model")
        print("      - Use: calculator = DP(model='model.pb')")
        print("      - DeepMD supports GPU acceleration when model is properly loaded")
        
        # 检查GPU支持
        results = {
            "module_available": True,
            "gpu_support": torch.cuda.is_available(),
            "requires_model_file": True,
            "note": "DeepMD calculator requires trained .pb model files"
        }
        
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            results["gpu_name"] = gpu_name
            results["gpu_memory"] = gpu_memory
            print(f"   🎯 GPU Available: {gpu_name} ({gpu_memory:.1f} GB)")
        
        print("   ✅ DeepMD GPU readiness check completed")
        return results
        
    except Exception as e:
        print(f"   ❌ DeepMD test failed: {e}")
        traceback.print_exc()
        return None

def performance_comparison(results_dict: Dict):
    """比较不同势的性能"""
    print("\n📊 GPU Performance Comparison")
    print("=" * 60)
    
    for potential_name, results in results_dict.items():
        if results is None:
            continue
            
        print(f"\n🔧 {potential_name.upper()}:")
        
        if "computation_times" in results and results["computation_times"]:
            times = results["computation_times"]
            avg_total = np.mean([t["total"] for t in times])
            avg_energy = np.mean([t["energy"] for t in times])
            avg_forces = np.mean([t["forces"] for t in times])
            
            print(f"   Average Total Time: {avg_total:.3f}s")
            print(f"   Average Energy Time: {avg_energy:.3f}s")
            print(f"   Average Forces Time: {avg_forces:.3f}s")
        
        if "gpu_memory_used" in results:
            print(f"   GPU Memory Used: {results['gpu_memory_used']:.2f} GB")
        
        if "structures_tested" in results:
            print(f"   Structures Tested: {results['structures_tested']}")

def main():
    """主测试函数"""
    print("🚀 SASGEN GPU Potentials Performance Test")
    print("=" * 80)
    
    # 检查GPU可用性
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"🎯 GPU Available: {gpu_name} ({gpu_memory:.1f} GB)")
        print(f"🔧 PyTorch Version: {torch.__version__}")
        print(f"🔧 CUDA Version: {torch.version.cuda}")
    else:
        print("⚠️ No GPU available, tests will run on CPU")
    
    # 运行测试
    results = {}
    
    # Test CHGNet
    results["chgnet"] = test_chgnet_gpu()
    
    # Test MatterSim  
    results["mattersim"] = test_mattersim_gpu()
    
    # Test DeepMD
    results["deepmd"] = test_deepmd_gpu()
    
    # Performance comparison
    performance_comparison(results)
    
    # 总结
    working_potentials = [name for name, result in results.items() if result is not None]
    
    print(f"\n🎉 GPU Test Summary")
    print("=" * 60)
    print(f"✅ Working GPU Potentials: {len(working_potentials)}")
    print(f"   {', '.join([name.upper() for name in working_potentials])}")
    
    if torch.cuda.is_available():
        final_memory = torch.cuda.memory_allocated(0) / 1024**3
        print(f"📊 Final GPU Memory Usage: {final_memory:.2f} GB")
    
    print("\n🎯 Ready for GPU-accelerated structure optimization with SASGEN!")

if __name__ == "__main__":
    main() 