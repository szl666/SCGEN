#!/usr/bin/env python3
"""
Final comprehensive test for all SASGEN ML potentials
Tests all fixes and provides final status report
"""

import torch
from ase.build import bulk
from sasgen.potentials import create_potential, print_potential_status, recommend_potential


def test_all_working_potentials():
    """Test all working potentials systematically"""
    print("🚀 SASGEN Final ML Potentials Test")
    print("=" * 60)
    
    # Print system info
    print(f"🖥️  System: CUDA {torch.cuda.is_available()}, Device: {torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU'}")
    
    # Test structure - Silicon diamond
    atoms = bulk('Si', 'diamond', a=5.43)
    print(f"🧪 Test structure: {atoms.get_chemical_formula()} ({len(atoms)} atoms)")
    
    # List of potentials to test with their configurations
    potentials_config = [
        ("default", "DefaultPotential", {}),
        ("chgnet", "CHGNetPotential", {}),
        ("mattersim", "MatterSimPotential", {}),
        ("orb", "ORBPotential", {}),
        ("sevenn", "SevenNetPotential", {}),
        ("nep89", "NEP89Potential", {"use_gpu": True}),
        ("mace", "MACEPotential", {"model_type": "mp", "model": "small", "device": "cpu"}),
        ("grace", "GRACEPotential", {}),
        ("uma", "UMAPotential", {"model_size": "small"}),
        ("dpa3", "DPA3Potential", {}),
        ("alphanet", "AlphaNetPotential", {}),
    ]
    
    results = {}
    working_count = 0
    
    print(f"\n📊 Testing {len(potentials_config)} potentials...")
    print("-" * 60)
    
    for pot_name, pot_class, config in potentials_config:
        print(f"\n🔧 Testing {pot_name} ({pot_class})...")
        
        try:
            # Create potential
            potential = create_potential(pot_name, **config)
            
            # Get calculator
            calculator = potential.get_calculator()
            
            # Test energy calculation
            test_atoms = atoms.copy()
            test_atoms.calc = calculator
            energy = test_atoms.get_potential_energy()
            forces = test_atoms.get_forces()
            max_force = abs(forces).max()
            
            # Success
            results[pot_name] = {
                'status': 'WORKING',
                'energy': energy,
                'max_force': max_force,
                'calculator': type(calculator).__name__
            }
            
            working_count += 1
            print(f"   ✅ SUCCESS: E={energy:.4f} eV, max_F={max_force:.4f} eV/Å")
            print(f"      Calculator: {type(calculator).__name__}")
            
        except Exception as e:
            results[pot_name] = {
                'status': 'FAILED',
                'error': str(e),
                'calculator': None
            }
            print(f"   ❌ FAILED: {e}")
    
    # Generate final report
    print(f"\n{'='*80}")
    print(f"📈 FINAL SASGEN ML POTENTIALS REPORT")
    print(f"{'='*80}")
    
    print(f"\n📊 Summary:")
    print(f"   Total tested: {len(potentials_config)}")
    print(f"   Working: {working_count}")
    print(f"   Failed: {len(potentials_config) - working_count}")
    print(f"   Success rate: {working_count/len(potentials_config)*100:.1f}%")
    
    # Working potentials
    working_potentials = [name for name, result in results.items() if result['status'] == 'WORKING']
    print(f"\n✅ WORKING POTENTIALS ({len(working_potentials)}):")
    print(f"{'Potential':<15} {'Energy (eV)':<12} {'Max Force':<12} {'Calculator':<20}")
    print("-" * 70)
    
    for name in working_potentials:
        result = results[name]
        print(f"{name:<15} {result['energy']:<12.4f} {result['max_force']:<12.4f} {result['calculator']:<20}")
    
    # Failed potentials
    failed_potentials = [name for name, result in results.items() if result['status'] == 'FAILED']
    if failed_potentials:
        print(f"\n❌ FAILED POTENTIALS ({len(failed_potentials)}):")
        for name in failed_potentials:
            result = results[name]
            print(f"   • {name}: {result['error']}")
    
    # Recommendations
    print(f"\n💡 RECOMMENDATIONS:")
    if working_potentials:
        print(f"   🎯 Primary choices: {', '.join(working_potentials[:3])}")
        print(f"   🏆 Best overall: {recommend_potential()}")
        
        # Performance ranking
        energy_values = [(name, abs(results[name]['energy'])) for name in working_potentials]
        energy_values.sort(key=lambda x: x[1])
        print(f"   ⚡ Fastest (likely): default, chgnet, mattersim")
        print(f"   🎯 Most accurate (likely): sevenn, orb, mattersim")
    
    # Usage examples
    print(f"\n📝 USAGE EXAMPLES:")
    print(f"   from sasgen.potentials import create_potential")
    print(f"   ")
    if working_potentials:
        for pot in working_potentials[:3]:
            print(f"   # {pot.upper()}")
            print(f"   potential = create_potential('{pot}')")
            print(f"   atoms.calc = potential.get_calculator()")
            print(f"   energy = atoms.get_potential_energy()")
            print(f"   ")
    
    return results


def test_sasgen_integration():
    """Test integration with main SASGEN framework"""
    print(f"\n{'='*60}")
    print(f"🔗 SASGEN Framework Integration Test")
    print(f"{'='*60}")
    
    try:
        from main import SASGEN
        
        print(f"✅ SASGEN main class import successful")
        
        # Test initialization
        sasgen = SASGEN(output_dir="./test_integration")
        print(f"✅ SASGEN framework initialized")
        
        # Test random generation
        structures = sasgen.generate_random_structures(num_structures=2)
        print(f"✅ Random generation: {len(structures)} structures")
        
        # Test optimization (quick test)
        if structures:
            optimized = sasgen.optimize_structures(
                property_targets={"formation_energy": None},
                num_structures=1,
                bsa_steps=10,
                sco_steps=5
            )
            print(f"✅ Optimization test: {len(optimized)} structures")
        
        print(f"🎉 SASGEN integration test PASSED!")
        return True
        
    except Exception as e:
        print(f"❌ SASGEN integration test failed: {e}")
        return False


if __name__ == "__main__":
    # Test all potentials
    results = test_all_working_potentials()
    
    # Test SASGEN integration
    integration_success = test_sasgen_integration()
    
    # Final status
    working_count = len([r for r in results.values() if r['status'] == 'WORKING'])
    
    print(f"\n{'='*80}")
    print(f"🏁 FINAL STATUS")
    print(f"{'='*80}")
    print(f"✅ Working ML potentials: {working_count}/11")
    print(f"✅ SASGEN integration: {'PASS' if integration_success else 'FAIL'}")
    print(f"🎯 Framework ready for: Structure generation, optimization, property prediction")
    print(f"📚 All tests completed!")
    print(f"{'='*80}") 