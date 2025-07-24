#!/usr/bin/env python3
"""
测试已安装势的可用性
Test availability of all installed potentials
"""

import os
import sys
import traceback
from pymatgen.core import Structure, Lattice

# 添加sasgen路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def create_test_structure():
    """创建测试结构"""
    lattice = Lattice.cubic(4.0)
    species = ["Ca", "Ti", "O", "O", "O"]
    coords = [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]]
    return Structure(lattice, species, coords)

def test_dependencies():
    """测试依赖包的可用性"""
    print("🔧 Testing installed dependencies...")
    
    dependencies = [
        ("chgnet", "CHGNet"),
        ("m3gnet", "M3GNet"),  
        ("megnet", "MEGNet"),
        ("mattersim", "MatterSim"),
        ("orb_models", "ORB"),
        ("fairchem", "UMA/FAIR"),
        ("deepmd", "DeepMD/DPA-3"),
        ("calorine", "NEP89 (via calorine)")
    ]
    
    available_deps = []
    
    for module_name, display_name in dependencies:
        try:
            __import__(module_name)
            print(f"   ✅ {display_name}: Available")
            available_deps.append(module_name)
        except ImportError as e:
            print(f"   ❌ {display_name}: Not available ({e})")
    
    return available_deps

def test_chgnet():
    """测试CHGNet"""
    print("\n🧪 Testing CHGNet...")
    try:
        from chgnet.model import CHGNet
        from chgnet.model.dynamics import CHGNetCalculator
        
        model = CHGNet.load()
        calculator = CHGNetCalculator(model=model)
        
        print("   ✅ CHGNet model loaded successfully")
        return True
    except Exception as e:
        print(f"   ❌ CHGNet failed: {e}")
        return False

def test_m3gnet():
    """测试M3GNet"""
    print("\n🧪 Testing M3GNet...")
    try:
        import m3gnet
        from m3gnet.models import M3GNet
        
        # 尝试加载预训练模型
        model = M3GNet.load()
        print("   ✅ M3GNet model loaded successfully")
        return True
    except Exception as e:
        print(f"   ❌ M3GNet failed: {e}")
        return False

def test_megnet():
    """测试MEGNet"""
    print("\n🧪 Testing MEGNet...")
    try:
        from megnet.models import MEGNetModel
        from megnet.utils.models import load_model
        
        # 尝试加载预训练模型
        model = load_model("MEGNet_MP_2019")
        print("   ✅ MEGNet model loaded successfully")
        return True
    except Exception as e:
        print(f"   ❌ MEGNet failed: {e}")
        return False

def test_mattersim():
    """测试MatterSim"""
    print("\n🧪 Testing MatterSim...")
    try:
        import mattersim
        from mattersim.forcefield import MatterSimCalculator
        
        calculator = MatterSimCalculator()
        print("   ✅ MatterSim calculator created successfully")
        return True
    except Exception as e:
        print(f"   ❌ MatterSim failed: {e}")
        return False

def test_orb():
    """测试ORB"""
    print("\n🧪 Testing ORB...")
    try:
        import orb_models
        from orb_models.forcefield import ORBCalculator
        
        # 尝试创建计算器
        calculator = ORBCalculator(model_name="orb-v2", device="cpu")
        print("   ✅ ORB calculator created successfully")
        return True
    except Exception as e:
        print(f"   ❌ ORB failed: {e}")
        return False

def test_uma_fairchem():
    """测试UMA/FAIR"""
    print("\n🧪 Testing UMA/FAIR...")
    try:
        from fairchem.core.models.model_registry import model_name_to_local_file
        from fairchem.core.common.relaxation.ase_utils import OCPCalculator
        
        # 尝试获取模型
        calculator = OCPCalculator(model_name="EquiformerV2-31M-S2EF-OC20-All+MD")
        print("   ✅ UMA/FAIR calculator created successfully")
        return True
    except Exception as e:
        print(f"   ❌ UMA/FAIR failed: {e}")
        return False

def test_deepmd():
    """测试DeepMD"""
    print("\n🧪 Testing DeepMD...")
    try:
        from deepmd.calculator import DP
        
        print("   ✅ DeepMD module imported successfully")
        print("   ⚠️  Note: DeepMD requires trained model files to create calculator")
        return True
    except Exception as e:
        print(f"   ❌ DeepMD failed: {e}")
        return False

def test_calorine_nep():
    """测试Calorine (NEP89)"""
    print("\n🧪 Testing Calorine (NEP89)...")
    try:
        from calorine.calculators.cpunep import CPUNEPCalculator
        
        print("   ✅ Calorine NEP module imported successfully")
        print("   ⚠️  Note: Calorine requires NEP model files to create calculator")
        return True
    except Exception as e:
        print(f"   ❌ Calorine failed: {e}")
        return False

def main():
    """主测试函数"""
    print("🔬 SASGEN Potentials Dependency Test")
    print("=" * 60)
    
    # 测试依赖可用性
    available_deps = test_dependencies()
    
    # 测试具体功能
    working_potentials = []
    
    if "chgnet" in available_deps:
        if test_chgnet():
            working_potentials.append("CHGNet")
    
    if "m3gnet" in available_deps:
        if test_m3gnet():
            working_potentials.append("M3GNet")
    
    if "megnet" in available_deps:
        if test_megnet():
            working_potentials.append("MEGNet")
    
    if "mattersim" in available_deps:
        if test_mattersim():
            working_potentials.append("MatterSim")
    
    if "orb_models" in available_deps:
        if test_orb():
            working_potentials.append("ORB")
    
    if "fairchem" in available_deps:
        if test_uma_fairchem():
            working_potentials.append("UMA/FAIR")
    
    if "deepmd" in available_deps:
        if test_deepmd():
            working_potentials.append("DeepMD")
    
    if "calorine" in available_deps:
        if test_calorine_nep():
            working_potentials.append("NEP89")
    
    # 总结
    print("\n" + "=" * 60)
    print("🎉 SUMMARY")
    print("=" * 60)
    print(f"📦 Available dependencies: {len(available_deps)}")
    print(f"✅ Working potentials: {len(working_potentials)}")
    print(f"   {', '.join(working_potentials)}")
    
    if len(working_potentials) > 0:
        print("\n🎯 Ready to test SASGEN potentials with working dependencies!")
    else:
        print("\n⚠️  No potentials are fully working. Check installations.")

if __name__ == "__main__":
    main() 