#!/usr/bin/env python3
"""
Comprehensive test for all universal ML potentials in SASGEN
Tests each potential's availability, initialization, and basic functionality
"""

import os
import sys
import torch
import traceback
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path

from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from ase import Atoms
from ase.build import bulk

# Import SASGEN potentials
from sasgen.potentials import (
    create_potential, get_available_potentials, recommend_potential, print_potential_status,
    CHGNetPotential, SevenNetPotential, MACEPotential, DefaultPotential,
    ORBPotential, UMAPotential, DPA3Potential, NEP89Potential, 
    MatterSimPotential, GRACEPotential, AlphaNetPotential
)


class PotentialTester:
    """Comprehensive tester for all ML potentials"""
    
    def __init__(self):
        self.results = {}
        self.test_structures = self._create_test_structures()
        
    def _create_test_structures(self) -> List[Atoms]:
        """Create simple test structures for potential testing"""
        test_structures = []
        
        # Simple cubic structures
        try:
            # Silicon (covalent)
            si = bulk('Si', 'diamond', a=5.43)
            test_structures.append(si)
            
            # Aluminum (metallic)
            al = bulk('Al', 'fcc', a=4.05)
            test_structures.append(al)
            
            # NaCl (ionic)
            nacl = bulk('NaCl', 'rocksalt', a=5.64)
            test_structures.append(nacl)
            
            print(f"✓ Created {len(test_structures)} test structures")
            
        except Exception as e:
            print(f"⚠️ Warning: Could not create all test structures: {e}")
            # Fallback to simple structure
            si = bulk('Si', 'diamond', a=5.43)
            test_structures.append(si)
        
        return test_structures
    
    def test_potential_class(self, potential_class, potential_name: str, **kwargs) -> Dict[str, Any]:
        """Test a specific potential class"""
        result = {
            'name': potential_name,
            'available': False,
            'initialized': False,
            'calculator_created': False,
            'energy_calculated': False,
            'forces_calculated': False,
            'error': None,
            'energy_values': [],
            'max_force_values': []
        }
        
        print(f"\n{'='*60}")
        print(f"🧪 Testing {potential_name}")
        print(f"{'='*60}")
        
        try:
            # Step 1: Check availability
            print(f"1️⃣ Checking availability...")
            result['available'] = True
            print(f"   ✓ {potential_name} class is available")
            
            # Step 2: Initialize potential
            print(f"2️⃣ Initializing potential...")
            potential = potential_class(**kwargs)
            result['initialized'] = True
            print(f"   ✓ {potential_name} initialized successfully")
            
            # Step 3: Get calculator
            print(f"3️⃣ Creating calculator...")
            calculator = potential.get_calculator()
            result['calculator_created'] = True
            print(f"   ✓ Calculator created: {type(calculator).__name__}")
            
            # Step 4: Test energy and forces calculation
            print(f"4️⃣ Testing energy and forces calculation...")
            for i, atoms in enumerate(self.test_structures):
                try:
                    # Set calculator
                    atoms_copy = atoms.copy()
                    atoms_copy.calc = calculator
                    
                    # Calculate energy
                    energy = atoms_copy.get_potential_energy()
                    result['energy_values'].append(energy)
                    
                    # Calculate forces
                    forces = atoms_copy.get_forces()
                    max_force = abs(forces).max()
                    result['max_force_values'].append(max_force)
                    
                    print(f"   ✓ Structure {i+1}: E={energy:.4f} eV, max_F={max_force:.4f} eV/Å")
                    
                except Exception as calc_error:
                    print(f"   ⚠️ Structure {i+1} calculation failed: {calc_error}")
                    continue
            
            if result['energy_values']:
                result['energy_calculated'] = True
                result['forces_calculated'] = True
                print(f"   ✓ Energy/forces calculated for {len(result['energy_values'])} structures")
            
        except ImportError as e:
            result['error'] = f"Import error: {e}"
            print(f"   ❌ Import failed: {e}")
        except RuntimeError as e:
            result['error'] = f"Runtime error: {e}"
            print(f"   ❌ Runtime error: {e}")
        except Exception as e:
            result['error'] = f"Unexpected error: {e}"
            print(f"   ❌ Unexpected error: {e}")
            print(f"   📋 Traceback:")
            traceback.print_exc()
        
        return result
    
    def test_all_potentials(self) -> Dict[str, Dict[str, Any]]:
        """Test all available potentials"""
        print("🚀 SASGEN Universal ML Potentials Comprehensive Test")
        print("=" * 80)
        
        # Print system info
        print(f"🖥️  System Info:")
        print(f"   Python: {sys.version.split()[0]}")
        print(f"   PyTorch: {torch.__version__}")
        print(f"   CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"   CUDA device: {torch.cuda.get_device_name()}")
        
        # Print potential status overview
        print_potential_status()
        
        # Test each potential
        potentials_to_test = [
            # Traditional ML potentials (more likely to work)
            (DefaultPotential, "DefaultPotential", {}),
            (CHGNetPotential, "CHGNetPotential", {}),
            (MatterSimPotential, "MatterSimPotential", {}),
            
            # Advanced graph-based potentials
            (SevenNetPotential, "SevenNetPotential", {}),
            (MACEPotential, "MACEPotential", {'model_type': 'mp', 'model': 'small'}),
            
            # Specialized potentials
            (ORBPotential, "ORBPotential", {}),
            (UMAPotential, "UMAPotential", {'model_size': 'small'}),
            (DPA3Potential, "DPA3Potential", {}),
            (NEP89Potential, "NEP89Potential", {'use_gpu': False}),  # Start with CPU
            (GRACEPotential, "GRACEPotential", {}),
            (AlphaNetPotential, "AlphaNetPotential", {}),
        ]
        
        results = {}
        
        for potential_class, name, kwargs in potentials_to_test:
            result = self.test_potential_class(potential_class, name, **kwargs)
            results[name] = result
            self.results[name] = result
        
        return results
    
    def test_factory_function(self):
        """Test the create_potential factory function"""
        print(f"\n{'='*60}")
        print(f"🏭 Testing Factory Function")
        print(f"{'='*60}")
        
        # Get available potentials
        available = get_available_potentials()
        available_names = [name for name, status in available.items() if status]
        
        print(f"📋 Available potentials: {available_names}")
        
        # Test factory with different inputs
        factory_tests = [
            "default",
            "chgnet", 
            "mattersim",
            "auto",  # Should pick best available
        ]
        
        for pot_name in factory_tests:
            try:
                print(f"\n🔧 Testing create_potential('{pot_name}')...")
                potential = create_potential(pot_name)
                calc = potential.get_calculator()
                print(f"   ✓ Created {type(potential).__name__} with {type(calc).__name__}")
                
                # Quick energy test
                atoms = self.test_structures[0].copy()
                atoms.calc = calc
                energy = atoms.get_potential_energy()
                print(f"   ✓ Energy calculation: {energy:.4f} eV")
                
            except Exception as e:
                print(f"   ❌ Factory test failed for '{pot_name}': {e}")
    
    def test_recommendation_system(self):
        """Test the potential recommendation system"""
        print(f"\n{'='*60}")
        print(f"🎯 Testing Recommendation System")
        print(f"{'='*60}")
        
        test_cases = [
            {"system_size": 10, "elements": ["Si"], "task_type": "optimization"},
            {"system_size": 1000, "elements": ["Al", "O"], "task_type": "md"},
            {"system_size": 50, "elements": ["C", "H", "O", "N"], "task_type": "property_prediction"},
            {"system_size": None, "elements": None, "task_type": "general"},
        ]
        
        for i, case in enumerate(test_cases):
            print(f"\n🔍 Test case {i+1}: {case}")
            recommended = recommend_potential(**case)
            print(f"   💡 Recommended: {recommended}")
    
    def generate_report(self):
        """Generate a comprehensive test report"""
        print(f"\n{'='*80}")
        print(f"📊 COMPREHENSIVE TEST REPORT")
        print(f"{'='*80}")
        
        # Summary statistics
        total_potentials = len(self.results)
        available_count = sum(1 for r in self.results.values() if r['available'])
        initialized_count = sum(1 for r in self.results.values() if r['initialized'])
        working_count = sum(1 for r in self.results.values() if r['energy_calculated'])
        
        print(f"\n📈 Summary:")
        print(f"   Total potentials tested: {total_potentials}")
        print(f"   Available (classes found): {available_count}")
        print(f"   Successfully initialized: {initialized_count}")
        print(f"   Fully working (energy calc): {working_count}")
        print(f"   Success rate: {working_count/total_potentials*100:.1f}%")
        
        # Detailed results
        print(f"\n📋 Detailed Results:")
        print(f"{'Potential':<20} {'Available':<10} {'Init':<6} {'Calc':<6} {'Status':<15}")
        print("-" * 70)
        
        for name, result in self.results.items():
            available = "✓" if result['available'] else "❌"
            initialized = "✓" if result['initialized'] else "❌"
            calculated = "✓" if result['energy_calculated'] else "❌"
            
            if result['energy_calculated']:
                status = "WORKING"
            elif result['initialized']:
                status = "INIT_ONLY"
            elif result['available']:
                status = "IMPORT_FAIL"
            else:
                status = "NOT_AVAILABLE"
            
            print(f"{name:<20} {available:<10} {initialized:<6} {calculated:<6} {status:<15}")
        
        # Working potentials
        working_potentials = [name for name, result in self.results.items() 
                            if result['energy_calculated']]
        
        print(f"\n✅ Working Potentials ({len(working_potentials)}):")
        for name in working_potentials:
            result = self.results[name]
            avg_energy = sum(result['energy_values']) / len(result['energy_values'])
            avg_force = sum(result['max_force_values']) / len(result['max_force_values'])
            print(f"   • {name}: avg_E={avg_energy:.3f} eV, avg_max_F={avg_force:.3f} eV/Å")
        
        # Failed potentials
        failed_potentials = [name for name, result in self.results.items() 
                           if not result['energy_calculated']]
        
        if failed_potentials:
            print(f"\n❌ Failed Potentials ({len(failed_potentials)}):")
            for name in failed_potentials:
                result = self.results[name]
                error = result.get('error', 'Unknown error')
                print(f"   • {name}: {error}")
        
        # Recommendations
        print(f"\n💡 Recommendations:")
        if working_potentials:
            print(f"   ✓ Use these working potentials: {', '.join(working_potentials[:3])}")
        
        available = get_available_potentials()
        missing_deps = [name for name, status in available.items() if not status]
        if missing_deps:
            print(f"   📦 Install missing dependencies for: {', '.join(missing_deps[:3])}")
        
        print(f"\n🎯 Recommended potential: {recommend_potential()}")


def main():
    """Main test function"""
    print("🧪 Starting comprehensive ML potentials test...")
    
    tester = PotentialTester()
    
    # Run all tests
    tester.test_all_potentials()
    tester.test_factory_function()
    tester.test_recommendation_system()
    
    # Generate report
    tester.generate_report()
    
    print(f"\n🎉 Comprehensive test completed!")
    print(f"📄 Results available in tester.results")


if __name__ == "__main__":
    main() 