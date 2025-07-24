#!/usr/bin/env python3
"""
Quick test for fixed ML potentials
"""

import torch
from ase.build import bulk
from sasgen.potentials import create_potential


def test_fixed_potentials():
    """Test the fixed potentials"""
    print("🔧 Testing Fixed ML Potentials")
    print("=" * 50)
    
    # Test structure
    atoms = bulk('Si', 'diamond', a=5.43)
    
    # Test MACE with CPU fallback
    print("\n1️⃣ Testing fixed MACE...")
    try:
        mace_pot = create_potential("mace", model_type="mp", model="small", device="cpu")
        atoms.calc = mace_pot.get_calculator()
        energy = atoms.get_potential_energy()
        print(f"   ✓ MACE energy: {energy:.4f} eV")
    except Exception as e:
        print(f"   ❌ MACE still failed: {e}")
    
    # Test GRACE with fixed config
    print("\n2️⃣ Testing fixed GRACE...")
    try:
        grace_pot = create_potential("grace")
        atoms.calc = grace_pot.get_calculator()
        energy = atoms.get_potential_energy()
        print(f"   ✓ GRACE energy: {energy:.4f} eV")
    except Exception as e:
        print(f"   ❌ GRACE still failed: {e}")
    
    # Test working potentials as reference
    print("\n3️⃣ Testing reference potentials...")
    working_potentials = ["chgnet", "mattersim", "orb", "sevenn", "nep89"]
    
    for pot_name in working_potentials:
        try:
            potential = create_potential(pot_name)
            atoms.calc = potential.get_calculator()
            energy = atoms.get_potential_energy()
            print(f"   ✓ {pot_name}: {energy:.4f} eV")
        except Exception as e:
            print(f"   ⚠️ {pot_name} failed: {e}")
    
    print("\n🎉 Fixed potentials test completed!")


if __name__ == "__main__":
    test_fixed_potentials() 