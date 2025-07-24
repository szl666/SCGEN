#!/usr/bin/env python3
"""
Test script for fixed Matbench Discovery potentials
NO FALLBACK MECHANISM - All potentials must succeed
"""

import torch
import traceback
from ase.build import bulk
from sasgen.potentials import create_potential


def test_matbench_potentials():
    """Test Matbench Discovery ranked potentials"""
    print("🏆 Testing Matbench Discovery Ranked Potentials")
    print("=" * 60)
    print("Source: https://matbench-discovery.materialsproject.org/models")
    print("NO FALLBACK MECHANISM - All potentials must succeed!")
    print()
    
    # Test structure
    atoms = bulk('Si', 'diamond', a=5.43)
    print(f"🧪 Test structure: {atoms.get_chemical_formula()} ({len(atoms)} atoms)")
    
    # Matbench Discovery ranked potentials
    matbench_potentials = [
        {
            "name": "AlphaNet-v1-OMA", 
            "type": "alphanet",
            "rank": 5,
            "params": "4.65M",
            "config": {}
        },
        {
            "name": "DPA-3.1-3M-FT",
            "type": "dpa3", 
            "rank": 6,
            "params": "3.27M",
            "config": {}
        },
        {
            "name": "MACE-MPA-0",
            "type": "mace",
            "rank": 8, 
            "params": "9.06M",
            "config": {"model_type": "mpa", "model": "medium"}
        }
    ]
    
    results = {}
    
    for pot_info in matbench_potentials:
        name = pot_info["name"]
        pot_type = pot_info["type"]
        rank = pot_info["rank"]
        params = pot_info["params"]
        config = pot_info["config"]
        
        print(f"\n{'='*60}")
        print(f"🎯 Testing {name} (Rank #{rank})")
        print(f"📊 Parameters: {params}")
        print(f"🔧 Type: {pot_type}")
        print(f"{'='*60}")
        
        try:
            print(f"1️⃣ Creating potential...")
            potential = create_potential(pot_type, **config)
            print(f"   ✓ Potential created: {type(potential).__name__}")
            
            print(f"2️⃣ Getting calculator...")
            calculator = potential.get_calculator()
            print(f"   ✓ Calculator obtained: {type(calculator).__name__}")
            
            print(f"3️⃣ Testing energy calculation...")
            test_atoms = atoms.copy()
            test_atoms.calc = calculator
            
            energy = test_atoms.get_potential_energy()
            forces = test_atoms.get_forces()
            max_force = abs(forces).max()
            
            print(f"   ✓ Energy: {energy:.4f} eV")
            print(f"   ✓ Max force: {max_force:.4f} eV/Å")
            
            results[name] = {
                'status': 'SUCCESS',
                'rank': rank,
                'params': params,
                'energy': energy,
                'max_force': max_force,
                'calculator': type(calculator).__name__
            }
            
            print(f"🎉 {name} WORKING SUCCESSFULLY!")
            
        except Exception as e:
            error_msg = str(e)
            print(f"❌ {name} FAILED: {error_msg}")
            
            # Print detailed traceback for debugging
            print(f"\n📋 Detailed error for {name}:")
            traceback.print_exc()
            
            results[name] = {
                'status': 'FAILED',
                'rank': rank,
                'params': params,
                'error': error_msg
            }
    
    # Generate report
    print(f"\n{'='*80}")
    print(f"📊 MATBENCH DISCOVERY POTENTIALS TEST REPORT")
    print(f"{'='*80}")
    
    working_count = len([r for r in results.values() if r['status'] == 'SUCCESS'])
    total_count = len(results)
    
    print(f"\n📈 Summary:")
    print(f"   Total tested: {total_count}")
    print(f"   Working: {working_count}")
    print(f"   Failed: {total_count - working_count}")
    print(f"   Success rate: {working_count/total_count*100:.1f}%")
    
    # Working potentials
    working_potentials = {name: result for name, result in results.items() 
                         if result['status'] == 'SUCCESS'}
    
    if working_potentials:
        print(f"\n✅ WORKING MATBENCH POTENTIALS ({len(working_potentials)}):")
        print(f"{'Potential':<20} {'Rank':<6} {'Params':<8} {'Energy (eV)':<12} {'Calculator':<20}")
        print("-" * 80)
        
        for name, result in working_potentials.items():
            print(f"{name:<20} #{result['rank']:<5} {result['params']:<8} {result['energy']:<12.4f} {result['calculator']:<20}")
    
    # Failed potentials
    failed_potentials = {name: result for name, result in results.items() 
                        if result['status'] == 'FAILED'}
    
    if failed_potentials:
        print(f"\n❌ FAILED POTENTIALS ({len(failed_potentials)}):")
        for name, result in failed_potentials.items():
            print(f"   • {name} (Rank #{result['rank']}): {result['error']}")
    
    # Instructions based on results
    print(f"\n💡 NEXT STEPS:")
    if working_count == total_count:
        print(f"   🎉 ALL MATBENCH POTENTIALS WORKING!")
        print(f"   ✓ No fallback mechanism needed")
        print(f"   ✓ Ready for production use")
    elif working_count > 0:
        print(f"   ✓ {working_count}/{total_count} potentials working")
        print(f"   🔧 Fix remaining issues for complete success")
    else:
        print(f"   ❌ No potentials working - check dependencies")
        print(f"   📚 Refer to installation instructions")
    
    return results


def test_working_reference_potentials():
    """Test reference potentials that should always work"""
    print(f"\n{'='*60}")
    print(f"🔧 Testing Reference Potentials")
    print(f"{'='*60}")
    
    reference_potentials = [
        ("chgnet", "CHGNet - Graph network"),
        ("mattersim", "MatterSim - Enhanced M3GNet"),
        ("orb", "ORB - Orbital Materials"),
        ("sevenn", "SevenNet - Graph neural network"),
        ("default", "DefaultPotential - LJ fallback")
    ]
    
    atoms = bulk('Si', 'diamond', a=5.43)
    working_count = 0
    
    for pot_type, description in reference_potentials:
        try:
            potential = create_potential(pot_type)
            atoms.calc = potential.get_calculator()
            energy = atoms.get_potential_energy()
            print(f"   ✓ {description}: {energy:.4f} eV")
            working_count += 1
        except Exception as e:
            print(f"   ❌ {description}: {e}")
    
    print(f"\n📊 Reference potentials working: {working_count}/{len(reference_potentials)}")
    
    return working_count == len(reference_potentials)


if __name__ == "__main__":
    print("🚀 SASGEN Matbench Discovery Potentials Test")
    print("No fallback mechanism - all potentials must succeed!")
    print()
    
    # Test Matbench Discovery potentials  
    matbench_results = test_matbench_potentials()
    
    # Test reference potentials
    reference_working = test_working_reference_potentials()
    
    # Final status
    matbench_working = len([r for r in matbench_results.values() if r['status'] == 'SUCCESS'])
    matbench_total = len(matbench_results)
    
    print(f"\n{'='*80}")
    print(f"🏁 FINAL STATUS")
    print(f"{'='*80}")
    print(f"🏆 Matbench potentials: {matbench_working}/{matbench_total} working")
    print(f"🔧 Reference potentials: {'✓' if reference_working else '❌'}")
    print(f"🎯 Overall success: {matbench_working + (5 if reference_working else 0)}/{matbench_total + 5} potentials")
    
    if matbench_working == matbench_total and reference_working:
        print(f"🎉 ALL POTENTIALS WORKING - NO FALLBACK NEEDED!")
    else:
        print(f"⚠️ Some potentials failed - check installation and dependencies")
    
    print(f"{'='*80}") 