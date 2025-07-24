# sasgen/utils.py
"""
Utility functions for SASGEN
"""

import os
import numpy as np
from typing import List, Dict, Any, Optional

try:
    from pymatgen.core import Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    from pymatgen.io.vasp.inputs import Poscar
    from pymatgen.io.cif import CifWriter
    PYMATGEN_AVAILABLE = True
except ImportError:
    print("Warning: PyMatGen not available. Some functions will be limited.")
    PYMATGEN_AVAILABLE = False
    Structure = None
    SpacegroupAnalyzer = None
    Poscar = None
    CifWriter = None


def analyze_structure(structure) -> Dict[str, Any]:
    """
    Analyze crystal structure and return key properties
    
    Args:
        structure: Crystal structure to analyze
        
    Returns:
        Dictionary containing structure properties
    """
    if not PYMATGEN_AVAILABLE:
        return {'error': 'PyMatGen not available'}
    
    analysis = {}
    
    try:
        # Basic properties
        analysis['formula'] = structure.composition.reduced_formula
        analysis['volume'] = structure.volume
        analysis['density'] = structure.density
        analysis['num_atoms'] = len(structure)
        
        # Space group analysis
        try:
            sa = SpacegroupAnalyzer(structure, symprec=0.1)
            analysis['space_group'] = sa.get_space_group_number()
            analysis['space_group_symbol'] = sa.get_space_group_symbol()
            analysis['crystal_system'] = sa.get_crystal_system()
            analysis['point_group'] = sa.get_point_group_symbol()
        except Exception as e:
            analysis['space_group'] = 'Unknown'
            analysis['space_group_symbol'] = 'Unknown'
            analysis['crystal_system'] = 'Unknown'
            analysis['point_group'] = 'Unknown'
            
        # Lattice parameters
        lattice = structure.lattice
        analysis['lattice_parameters'] = {
            'a': lattice.a,
            'b': lattice.b,
            'c': lattice.c,
            'alpha': lattice.alpha,
            'beta': lattice.beta,
            'gamma': lattice.gamma
        }
        
        # Composition analysis
        comp = structure.composition
        analysis['composition'] = {
            'formula': comp.formula,
            'reduced_formula': comp.reduced_formula,
            'elements': list(comp.element_composition.keys()),
            'element_counts': dict(comp.element_composition)
        }
        
        # Distance analysis
        distances = structure.distance_matrix
        np.fill_diagonal(distances, np.inf)  # Ignore self-distances
        analysis['min_distance'] = np.min(distances)
        analysis['max_distance'] = np.max(distances)
        
    except Exception as e:
        print(f"Warning: Structure analysis failed: {e}")
        analysis['error'] = str(e)
    
    return analysis


def save_structures_to_files(structures: List, 
                           output_dir: str, 
                           prefix: str = "structure") -> None:
    """
    Save structures to various file formats
    
    Args:
        structures: List of structures to save
        output_dir: Output directory
        prefix: Filename prefix
    """
    if not PYMATGEN_AVAILABLE:
        print("❌ PyMatGen not available - cannot save structures")
        return
        
    os.makedirs(output_dir, exist_ok=True)
    
    saved_files = []
    
    for i, struct in enumerate(structures):
        base_name = f"{prefix}_{i+1}"
        
        try:
            # Save as POSCAR
            poscar_path = os.path.join(output_dir, f"{base_name}.vasp")
            poscar = Poscar(struct)
            poscar.write_file(poscar_path)
            saved_files.append(poscar_path)
            
            # Save as CIF
            cif_path = os.path.join(output_dir, f"{base_name}.cif")
            cif_writer = CifWriter(struct)
            cif_writer.write_file(cif_path)
            saved_files.append(cif_path)
            
            # Save structure information as text
            info_path = os.path.join(output_dir, f"{base_name}_info.txt")
            with open(info_path, 'w') as f:
                analysis = analyze_structure(struct)
                f.write(f"Structure Analysis: {base_name}\n")
                f.write("=" * 40 + "\n\n")
                
                f.write(f"Formula: {analysis.get('formula', 'Unknown')}\n")
                f.write(f"Space Group: {analysis.get('space_group', 'Unknown')} ({analysis.get('space_group_symbol', 'Unknown')})\n")
                f.write(f"Crystal System: {analysis.get('crystal_system', 'Unknown')}\n")
                f.write(f"Volume: {analysis.get('volume', 0):.3f} Ų\n")
                f.write(f"Density: {analysis.get('density', 0):.3f} g/cm³\n")
                f.write(f"Number of Atoms: {analysis.get('num_atoms', 0)}\n")
                
                if 'lattice_parameters' in analysis:
                    lp = analysis['lattice_parameters']
                    f.write(f"\nLattice Parameters:\n")
                    f.write(f"  a = {lp['a']:.3f} Å\n")
                    f.write(f"  b = {lp['b']:.3f} Å\n")
                    f.write(f"  c = {lp['c']:.3f} Å\n")
                    f.write(f"  α = {lp['alpha']:.2f}°\n")
                    f.write(f"  β = {lp['beta']:.2f}°\n")
                    f.write(f"  γ = {lp['gamma']:.2f}°\n")
                
                if 'composition' in analysis:
                    comp = analysis['composition']
                    f.write(f"\nComposition:\n")
                    f.write(f"  Formula: {comp['formula']}\n")
                    f.write(f"  Reduced Formula: {comp['reduced_formula']}\n")
                    f.write(f"  Elements: {', '.join(str(e) for e in comp['elements'])}\n")
                    
                f.write(f"\nDistance Range:\n")
                f.write(f"  Min Distance: {analysis.get('min_distance', 0):.3f} Å\n")
                f.write(f"  Max Distance: {analysis.get('max_distance', 0):.3f} Å\n")
                
            saved_files.append(info_path)
            
        except Exception as e:
            print(f"Warning: Failed to save structure {i+1}: {e}")
    
    if saved_files:
        print(f"✅ Saved {len(structures)} structures to {output_dir}/")
        print(f"   Generated {len(saved_files)} files:")
        for file_path in saved_files[:5]:  # Show first 5 files
            print(f"   - {os.path.basename(file_path)}")
        if len(saved_files) > 5:
            print(f"   - ... and {len(saved_files) - 5} more files")
    else:
        print(f"❌ No files were saved")


def validate_structure(structure) -> Dict[str, Any]:
    """
    Validate structure and return validation results
    
    Args:
        structure: Structure to validate
        
    Returns:
        Dictionary containing validation results
    """
    if not PYMATGEN_AVAILABLE:
        return {'valid': False, 'errors': ['PyMatGen not available']}
    
    validation = {
        'valid': True,
        'warnings': [],
        'errors': []
    }
    
    try:
        # Check for reasonable volume
        if structure.volume < 10:
            validation['warnings'].append(f"Very small volume: {structure.volume:.2f} Ų")
        elif structure.volume > 10000:
            validation['warnings'].append(f"Very large volume: {structure.volume:.2f} Ų")
        
        # Check for reasonable density
        if structure.density < 0.1:
            validation['warnings'].append(f"Very low density: {structure.density:.2f} g/cm³")
        elif structure.density > 20:
            validation['warnings'].append(f"Very high density: {structure.density:.2f} g/cm³")
        
        # Check for too-close atoms
        distances = structure.distance_matrix
        np.fill_diagonal(distances, np.inf)
        min_distance = np.min(distances)
        
        if min_distance < 0.5:
            validation['errors'].append(f"Atoms too close: {min_distance:.3f} Å")
            validation['valid'] = False
        elif min_distance < 1.0:
            validation['warnings'].append(f"Some atoms quite close: {min_distance:.3f} Å")
        
        # Check lattice parameters
        lattice = structure.lattice
        if lattice.a < 1.0 or lattice.b < 1.0 or lattice.c < 1.0:
            validation['errors'].append("Lattice parameters too small")
            validation['valid'] = False
        elif lattice.a > 50.0 or lattice.b > 50.0 or lattice.c > 50.0:
            validation['warnings'].append("Large lattice parameters")
            
        # Check for reasonable angles
        angles = [lattice.alpha, lattice.beta, lattice.gamma]
        for angle in angles:
            if angle < 30 or angle > 150:
                validation['warnings'].append(f"Unusual lattice angle: {angle:.1f}°")
                
    except Exception as e:
        validation['valid'] = False
        validation['errors'].append(f"Validation failed: {e}")
    
    return validation


def compare_structures(struct1, struct2) -> Dict[str, Any]:
    """
    Compare two structures and return differences
    
    Args:
        struct1: First structure
        struct2: Second structure
        
    Returns:
        Dictionary containing comparison results
    """
    if not PYMATGEN_AVAILABLE:
        return {'error': 'PyMatGen not available'}
    
    comparison = {}
    
    try:
        # Volume comparison
        volume_diff = struct2.volume - struct1.volume
        volume_pct = (volume_diff / struct1.volume) * 100
        comparison['volume_change'] = {
            'absolute': volume_diff,
            'percent': volume_pct,
            'initial': struct1.volume,
            'final': struct2.volume
        }
        
        # Density comparison
        density_diff = struct2.density - struct1.density
        density_pct = (density_diff / struct1.density) * 100
        comparison['density_change'] = {
            'absolute': density_diff,
            'percent': density_pct,
            'initial': struct1.density,
            'final': struct2.density
        }
        
        # Lattice parameter comparison
        lp1 = struct1.lattice
        lp2 = struct2.lattice
        
        comparison['lattice_changes'] = {
            'a': {'initial': lp1.a, 'final': lp2.a, 'change': lp2.a - lp1.a},
            'b': {'initial': lp1.b, 'final': lp2.b, 'change': lp2.b - lp1.b},
            'c': {'initial': lp1.c, 'final': lp2.c, 'change': lp2.c - lp1.c},
            'alpha': {'initial': lp1.alpha, 'final': lp2.alpha, 'change': lp2.alpha - lp1.alpha},
            'beta': {'initial': lp1.beta, 'final': lp2.beta, 'change': lp2.beta - lp1.beta},
            'gamma': {'initial': lp1.gamma, 'final': lp2.gamma, 'change': lp2.gamma - lp1.gamma}
        }
        
        # Check if composition changed
        comparison['composition_same'] = struct1.composition.reduced_formula == struct2.composition.reduced_formula
        
    except Exception as e:
        comparison['error'] = str(e)
    
    return comparison


def create_summary_report(structures: List, 
                         output_path: str = "structure_summary.txt") -> None:
    """
    Create a summary report of multiple structures
    
    Args:
        structures: List of structures to analyze
        output_path: Path to save the report
    """
    if not PYMATGEN_AVAILABLE:
        print("❌ PyMatGen not available - cannot create summary report")
        return
        
    try:
        with open(output_path, 'w') as f:
            f.write("SASGEN Structure Summary Report\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Total Structures Analyzed: {len(structures)}\n\n")
            
            # Collect statistics
            formulas = []
            volumes = []
            densities = []
            space_groups = []
            
            for i, struct in enumerate(structures):
                analysis = analyze_structure(struct)
                formulas.append(analysis.get('formula', 'Unknown'))
                volumes.append(analysis.get('volume', 0))
                densities.append(analysis.get('density', 0))
                space_groups.append(analysis.get('space_group', 'Unknown'))
                
                f.write(f"Structure {i+1}:\n")
                f.write(f"  Formula: {analysis.get('formula', 'Unknown')}\n")
                f.write(f"  Space Group: {analysis.get('space_group', 'Unknown')}\n")
                f.write(f"  Volume: {analysis.get('volume', 0):.2f} Ų\n")
                f.write(f"  Density: {analysis.get('density', 0):.2f} g/cm³\n")
                f.write(f"  Atoms: {analysis.get('num_atoms', 0)}\n\n")
            
            # Summary statistics
            f.write("Summary Statistics:\n")
            f.write("-" * 20 + "\n")
            
            if volumes:
                f.write(f"Volume Range: {min(volumes):.2f} - {max(volumes):.2f} Ų\n")
                f.write(f"Average Volume: {np.mean(volumes):.2f} Ų\n")
                
            if densities:
                f.write(f"Density Range: {min(densities):.2f} - {max(densities):.2f} g/cm³\n")
                f.write(f"Average Density: {np.mean(densities):.2f} g/cm³\n")
                
            # Unique formulas
            unique_formulas = list(set(formulas))
            f.write(f"Unique Formulas: {len(unique_formulas)}\n")
            for formula in unique_formulas:
                count = formulas.count(formula)
                f.write(f"  {formula}: {count} structure(s)\n")
                
            # Unique space groups
            unique_sgs = list(set(space_groups))
            f.write(f"Unique Space Groups: {len(unique_sgs)}\n")
            for sg in unique_sgs:
                if sg != 'Unknown':
                    count = space_groups.count(sg)
                    f.write(f"  {sg}: {count} structure(s)\n")
        
        print(f"✅ Summary report saved to {output_path}")
        
    except Exception as e:
        print(f"❌ Failed to create summary report: {e}")


# Convenience functions
def quick_analysis(structure) -> str:
    """Quick one-line analysis of a structure"""
    if not PYMATGEN_AVAILABLE:
        return "PyMatGen not available"
    
    analysis = analyze_structure(structure)
    return f"{analysis.get('formula', 'Unknown')} | SG: {analysis.get('space_group', '?')} | Vol: {analysis.get('volume', 0):.1f} Ų | ρ: {analysis.get('density', 0):.1f} g/cm³"


def is_valid_structure(structure) -> bool:
    """Quick validation check"""
    if not PYMATGEN_AVAILABLE:
        return False
    
    validation = validate_structure(structure)
    return validation['valid']
