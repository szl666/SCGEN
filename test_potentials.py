#!/usr/bin/env python3
"""
Test script for Universal Machine Learning Potentials in SASGEN
This script tests all available ML potentials to ensure they work correctly
"""

import numpy as np
from pymatgen.core import Structure, Lattice
from sasgen.potentials import (
    create_potential, get_available_potentials, recommend_potential,
    print_potential_status, CHGNetPotential, SevenNetPotential, 
    MACEPotential, GRACEPotential, AlphaNetPotential, MatterSimPotential, DefaultPotential,
    ORBPotential, UMAPotential, DPA3Potential, NEP89Potential
)

def create_test_structure():
    """Create a simple test structure for testing"""
    # Create a simple cubic Si structure
    lattice = Lattice.cubic(5.4)
    species = ["Si", "Si"]
    coords = [[0, 0, 0], [0.5, 0.5, 0.5]]
    structure = Structure(lattice, species, coords)
    return structure

def test_potential_initialization(potential_class, name):
    """Test if a potential can be initialized"""
    print(f"\n🧪 Testing {name} initialization...")
    try:
        # Special handling for potentials that require model files
        if name in ["NEP89", "DPA-3"]:
            print(f"⚠️ {name} requires model files - testing initialization only")
            try:
                potential = potential_class()
                calculator = potential.get_calculator()
                print(f"✅ {name} initialized successfully")
                print(f"   Calculator type: {type(calculator).__name__}")
                return True, potential
            except (FileNotFoundError, RuntimeError) as e:
                if "model file" in str(e).lower() or "not found" in str(e).lower():
                    print(f"⚠️ {name} needs model file: {e}")
                    return False, None
                else:
                    raise
        else:
            potential = potential_class()
            calculator = potential.get_calculator()
            print(f"✅ {name} initialized successfully")
            print(f"   Calculator type: {type(calculator).__name__}")
            return True, potential
    except Exception as e:
        print(f"❌ {name} initialization failed: {e}")
        return False, None

def test_structure_relaxation(potential, structure, name):
    """Test structure relaxation with a potential"""
    print(f"\n🔄 Testing {name} relaxation...")
    try:
        relaxed_structure = potential.relax(structure)
        print(f"✅ {name} relaxation completed")
        print(f"   Original volume: {structure.volume:.2f} Å³")
        print(f"   Relaxed volume: {relaxed_structure.volume:.2f} Å³")
        return True
    except Exception as e:
        print(f"❌ {name} relaxation failed: {e}")
        return False

def test_energy_calculation(potential, structure, name):
    """Test energy calculation with a potential"""
    print(f"\n⚡ Testing {name} energy calculation...")
    try:
        from pymatgen.io.ase import AseAtomsAdaptor
        atoms = AseAtomsAdaptor.get_atoms(structure)
        atoms.calc = potential.get_calculator()
        energy = atoms.get_potential_energy()
        print(f"✅ {name} energy calculation completed")
        print(f"   Energy: {energy:.4f} eV")
        return True
    except Exception as e:
        print(f"❌ {name} energy calculation failed: {e}")
        return False

def run_comprehensive_test():
    """Run comprehensive tests for all potentials"""
    print("🚀 Starting Universal ML Potential Test Suite")
    print("=" * 60)
    
    # Print potential status first
    print_potential_status()
    
    # Create test structure
    test_structure = create_test_structure()
    print(f"\n📋 Test structure: {test_structure.composition}")
    
    # Define all potential classes to test
    potential_tests = [
        (CHGNetPotential, "CHGNet"),
        (SevenNetPotential, "SevenNet"),
        (MACEPotential, "MACE"),
        (GRACEPotential, "GRACE"),
        (AlphaNetPotential, "AlphaNet"),
        (MatterSimPotential, "MatterSim"),
        (ORBPotential, "ORB"),
        (UMAPotential, "UMA"),
        (DPA3Potential, "DPA-3"),
        (NEP89Potential, "NEP89"),
        (DefaultPotential, "Default"),
    ]
    
    results = {}
    working_potentials = []
    
    # Test each potential
    for potential_class, name in potential_tests:
        print(f"\n" + "="*30)
        print(f"Testing {name}")
        print("="*30)
        
        # Test initialization
        init_success, potential = test_potential_initialization(potential_class, name)
        results[name] = {"init": init_success}
        
        if init_success and potential is not None:
            # Test energy calculation
            energy_success = test_energy_calculation(potential, test_structure, name)
            results[name]["energy"] = energy_success
            
            # Test relaxation (for all potentials with force support)
            relax_success = test_structure_relaxation(potential, test_structure, name)
            results[name]["relax"] = relax_success
                
            # Add to working potentials if basic functionality works
            if energy_success:
                working_potentials.append(name)
        else:
            results[name]["energy"] = False
            results[name]["relax"] = False
    
    # Test factory function
    print(f"\n" + "="*30)
    print("Testing Factory Function")
    print("="*30)
    
    for potential_type in ["chgnet", "m3gnet", "megnet", "mattersim", "default"]:
        print(f"\n🏭 Testing create_potential('{potential_type}')...")
        try:
            potential = create_potential(potential_type)
            print(f"✅ Factory created {potential_type} successfully")
        except Exception as e:
            print(f"❌ Factory failed for {potential_type}: {e}")
    
    # Test recommendation system
    print(f"\n" + "="*30)
    print("Testing Recommendation System")
    print("="*30)
    
    test_cases = [
        {"system_size": 100, "elements": ["Si"], "task_type": "optimization"},
        {"system_size": 1500, "elements": ["Fe", "Ni"], "task_type": "md"},
        {"elements": ["Li", "Co", "O"], "task_type": "property_prediction"},
    ]
    
    for i, case in enumerate(test_cases):
        recommended = recommend_potential(**case)
        print(f"🎯 Test case {i+1}: {case}")
        print(f"   Recommended: {recommended}")
    
    # Print final summary
    print(f"\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    print(f"\n📊 Results Summary:")
    for name, result in results.items():
        init_status = "✅" if result["init"] else "❌"
        energy_status = "✅" if result["energy"] else "❌" if isinstance(result["energy"], bool) else "⏭️"
        relax_status = "✅" if result["relax"] else "❌" if isinstance(result["relax"], bool) else "⏭️"
        
        print(f"{name:12} | Init: {init_status} | Energy: {energy_status} | Relax: {relax_status}")
    
    print(f"\n🎉 Working potentials: {', '.join(working_potentials) if working_potentials else 'None'}")
    print(f"📈 Success rate: {len(working_potentials)}/{len(potential_tests)} ({len(working_potentials)/len(potential_tests)*100:.1f}%)")
    
    if working_potentials:
        print(f"\n✨ Recommended for production use: {working_potentials[0]}")
    else:
        print(f"\n⚠️  No fully working potentials found. Check dependencies.")
    
    return results, working_potentials

def test_specific_potential(potential_name):
    """Test a specific potential by name"""
    print(f"🔍 Testing specific potential: {potential_name}")
    
    test_structure = create_test_structure()
    
    try:
        potential = create_potential(potential_name)
        print(f"✅ {potential_name} created successfully")
        
        # Test energy calculation
        success = test_energy_calculation(potential, test_structure, potential_name)
        return success
        
    except Exception as e:
        print(f"❌ {potential_name} test failed: {e}")
        return False

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        # Test specific potential
        potential_name = sys.argv[1]
        test_specific_potential(potential_name)
    else:
        # Run comprehensive test
        run_comprehensive_test() 