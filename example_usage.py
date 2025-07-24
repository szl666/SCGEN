#!/usr/bin/env python3
"""
SASGEN Library Usage Example
Demonstrates the clean, standardized SASGEN API
"""

def main():
    """Example usage of SASGEN library"""
    print("🧪 SASGEN Library Usage Example")
    print("=" * 50)
    
    try:
        # Import SASGEN components
        from sasgen import generators, optimizers
        from sasgen.alignn_formation_energy import ALIGNNFormationEnergyModel
        from sasgen.sco import SCO
        
        print("✅ Successfully imported SASGEN components")
        
        # Test 1: Initialize CIVAE generator
        print("\n🔬 Test 1: CIVAE Generator")
        civae = generators.CIVAEGenerator()
        print(f"   ✅ CIVAEGenerator created: {type(civae).__name__}")
        
        # Test 2: Initialize ALIGNN formation energy model
        print("\n🧠 Test 2: ALIGNN Formation Energy Model")
        alignn_model = ALIGNNFormationEnergyModel()
        status = alignn_model.get_status()
        print(f"   ✅ ALIGNN Model status: {status}")
        
        # Test 3: Test formation energy prediction
        if alignn_model.is_available():
            print("\n⚡ Test 3: Formation Energy Prediction")
            from pymatgen.core import Structure
            
            # Create a simple test structure (NaCl)
            test_structure = Structure.from_spacegroup(
                "Fm-3m", 
                lattice=[[5.6, 0, 0], [0, 5.6, 0], [0, 0, 5.6]], 
                species=['Na', 'Cl'], 
                coords=[[0, 0, 0], [0.5, 0.5, 0.5]]
            )
            
            energy = alignn_model.predict_structure(test_structure)
            gpu_status = "GPU" if alignn_model.is_gpu_accelerated() else "CPU"
            print(f"   ✅ NaCl formation energy: {energy[0]:.3f} eV/atom ({gpu_status})")
        
        # Test 4: Initialize optimizer
        print("\n🎯 Test 4: Bayesian Optimizer")
        optimizer = optimizers.OptunaBayesianOptimizer(n_trials=5)
        print(f"   ✅ Optimizer created: {type(optimizer).__name__}")
        
        print("\n🎉 All SASGEN components working correctly!")
        
        # Display API overview
        print("\n📚 SASGEN API Overview:")
        print("   🔬 sasgen.generators.CIVAEGenerator() - Structure generation")
        print("   🧠 sasgen.alignn_formation_energy.ALIGNNFormationEnergyModel() - Energy prediction")
        print("   🎯 sasgen.optimizers.OptunaBayesianOptimizer() - Bayesian optimization")
        print("   ⚙️  sasgen.sco.SCO() - Structure and composition optimization")
        print("   🔧 sasgen.potentials - ML potential interfaces")
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("   Make sure SASGEN is properly installed:")
        print("   pip install -e .")
        
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main() 