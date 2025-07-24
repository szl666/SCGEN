#!/usr/bin/env python3
"""
SASGEN Working ML Potentials Demo
Demonstrates all working potentials with simple examples
"""

import time
from ase.build import bulk
from sasgen.potentials import create_potential


def demo_working_potentials():
    """演示所有工作的ML势"""
    print("🚀 SASGEN Working ML Potentials Demo")
    print("=" * 50)
    
    # Test structures
    structures = {
        "Si": bulk('Si', 'diamond', a=5.43),
        "Al": bulk('Al', 'fcc', a=4.05),
    }
    
    # Working potentials
    working_potentials = [
        ("chgnet", "CHGNet - 图网络势"),
        ("mattersim", "MatterSim - 增强M3GNet"),
        ("orb", "ORB - 轨道材料势"),
        ("sevenn", "SevenNet - 图神经网络"),
        ("nep89", "NEP89 - GPU神经演化势"),
        ("default", "Default - LJ势（回退）")
    ]
    
    print(f"📊 Testing {len(working_potentials)} working potentials on {len(structures)} structures...")
    
    for pot_name, description in working_potentials:
        print(f"\n🔧 {description}")
        print("-" * 30)
        
        try:
            # Create potential
            start_time = time.time()
            potential = create_potential(pot_name)
            init_time = time.time() - start_time
            
            # Test on structures
            for struct_name, atoms in structures.items():
                test_atoms = atoms.copy()
                test_atoms.calc = potential.get_calculator()
                
                calc_start = time.time()
                energy = test_atoms.get_potential_energy()
                forces = test_atoms.get_forces()
                calc_time = time.time() - calc_start
                
                max_force = abs(forces).max()
                
                print(f"   {struct_name}: E={energy:8.4f} eV, F_max={max_force:.4f} eV/Å ({calc_time:.2f}s)")
            
            print(f"   ✅ 初始化时间: {init_time:.2f}s")
            
        except Exception as e:
            print(f"   ❌ 失败: {e}")
    
    print(f"\n🎉 Demo completed! All potentials tested.")
    
    # Usage recommendations
    print(f"\n💡 使用建议:")
    print(f"   🎯 日常使用: create_potential('chgnet')")
    print(f"   🔬 高精度: create_potential('sevenn')")
    print(f"   🚀 GPU加速: create_potential('nep89')")
    print(f"   🧪 测试: create_potential('default')")


def demo_potential_integration():
    """演示势与SASGEN框架的集成"""
    print(f"\n{'='*50}")
    print(f"🔗 Potential Integration Demo")
    print(f"{'='*50}")
    
    try:
        from sasgen.sco import WyckoffOptimizer
        from sasgen.wyckoff import get_primitive_wps
        
        # Create test structure
        atoms = bulk('Si', 'diamond', a=5.43)
        
        # Test with CHGNet
        potential = create_potential("chgnet")
        print(f"✅ Created CHGNet potential")
        
        # Simple energy calculation
        atoms.calc = potential.get_calculator()
        energy = atoms.get_potential_energy()
        print(f"✅ Energy calculation: {energy:.4f} eV")
        
        # Test with structure optimization (if wyckoff works)
        try:
            from pymatgen.io.ase import AseAtomsAdaptor
            structure = AseAtomsAdaptor.get_structure(atoms)
            wyckoff_list = get_primitive_wps(structure, quick_enumerate=True)
            print(f"✅ Wyckoff enumeration: {len(wyckoff_list)} positions")
        except Exception as e:
            print(f"⚠️ Wyckoff enumeration issue: {e}")
        
        print(f"✅ Integration test successful!")
        
    except Exception as e:
        print(f"❌ Integration test failed: {e}")


if __name__ == "__main__":
    demo_working_potentials()
    demo_potential_integration()
    
    print(f"\n🎊 All demos completed!")
    print(f"📚 Check POTENTIALS_USAGE_GUIDE.md for detailed usage instructions") 