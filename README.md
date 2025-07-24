# SASGEN: Structure and Symmetry-Aware Graph Enhanced Network

A comprehensive framework for materials discovery that combines:

- **CIVAE**: Crystal structure generation using conditional VAE
- **ALIGNN**: Formation energy prediction using graph neural networks  
- **SCO**: Structure and composition optimization using Bayesian methods

## Features

🔬 **Materials Generation**: Generate novel crystal structures with desired properties
🧠 **AI-Powered Prediction**: GPU-accelerated formation energy prediction using ALIGNN
⚡ **Intelligent Optimization**: Bayesian optimization for structure refinement
🎯 **Universal Design**: Compatible with multiple ML potentials (MatterSim, CHGNet, M3GNet)

## Installation

### Prerequisites
- Python 3.8+
- CUDA-compatible GPU (recommended)
- PyTorch with CUDA support

### Install from source
```bash
git clone <repository-url>
cd SASGEN
pip install -e .
```

### GPU Support
For GPU acceleration:
```bash
pip install -e .[gpu]
```

## Quick Start

```python
from sasgen import generators, optimizers
from sasgen.alignn_formation_energy import ALIGNNFormationEnergyModel

# Initialize components
civae = generators.CIVAEGenerator()
alignn_model = ALIGNNFormationEnergyModel()
optimizer = optimizers.OptunaBayesianOptimizer()

# Generate structures
structures = civae.generate(
    num_batches_to_sample=1,
    batch_size=3,
    formation_energy_per_atom=-1.5,
    num_atoms=8
)

# Predict formation energies
for structure in structures:
    energy = alignn_model.predict_structure(structure)
    print(f"Formation energy: {energy[0]:.3f} eV/atom")
```

## Advanced Usage

### Structure and Composition Optimization (SCO)

```python
from sasgen.sco import SCO

# Setup SCO optimization
sco = SCO(
    structure=initial_structure,
    formation_energy_model=alignn_model,
    target_properties={'formation_energy_per_atom': -2.0},
    ml_potential='mattersim',
    max_iterations=50
)

# Run optimization
results = optimizer.optimize(sco)
```

## API Reference

### Core Modules

- `sasgen.generators`: Structure generation (CIVAE)
- `sasgen.alignn_formation_energy`: Formation energy prediction (ALIGNN)
- `sasgen.sco`: Structure and composition optimization
- `sasgen.optimizers`: Bayesian optimization algorithms
- `sasgen.potentials`: ML potential interfaces

### Supported ML Potentials

- MatterSim
- CHGNet  
- M3GNet
- Custom potentials via universal interface

## Requirements

See `requirements.txt` for complete dependencies.

## License

MIT License

## Citation

If you use SASGEN in your research, please cite:

```bibtex
@software{sasgen2024,
  title={SASGEN: Structure and Symmetry-Aware Graph Enhanced Network},
  year={2024},
  url={<repository-url>}
}
```

## Contributing

Contributions are welcome! Please see our contributing guidelines.

## Support

For questions and support, please open an issue or contact the development team.
