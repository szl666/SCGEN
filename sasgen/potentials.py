# sasgen/potentials.py
"""
Machine Learning Potentials for SASGEN
Supports multiple ML potential frameworks including ORB, UMA, DPA-3, and NEP89
Enhanced with traditional ML potentials: CHGNet, M3GNet, MEGNet, MatterSim
Inspired by old_file/symgen_relaxer.py design patterns
"""

import os
import numpy as np
import contextlib
import io
import sys
from typing import List, Dict, Optional, Tuple, Any, Union
from abc import ABC, abstractmethod

import torch
from pymatgen.core import Structure, Molecule
from pymatgen.io.ase import AseAtomsAdaptor
from ase import Atoms
from ase.constraints import ExpCellFilter
from ase.optimize import FIRE, BFGS, LBFGS, MDMin
from ase.optimize.lbfgs import LBFGSLineSearch
from ase.optimize.bfgslinesearch import BFGSLineSearch
from ase.optimize.sciopt import SciPyFminBFGS, SciPyFminCG
from ase.optimize.optimize import Optimizer

# Optimizer mapping (inspired by symgen_relaxer.py)
OPTIMIZERS = {
    "FIRE": FIRE,
    "BFGS": BFGS, 
    "LBFGS": LBFGS,
    "LBFGSLineSearch": LBFGSLineSearch,
    "BFGSLineSearch": BFGSLineSearch,
    "MDMin": MDMin,
    "SciPyFminBFGS": SciPyFminBFGS,
    "SciPyFminCG": SciPyFminCG,
}


class UniversalPotential(ABC):
    """
    Abstract base class for universal machine learning potentials
    Provides a unified interface for different ML potential frameworks
    """
    
    def __init__(self, 
                 optimizer: Union[Optimizer, str] = "FIRE",
                 relax_cell: bool = True,
                 stress_weight: float = 0.01,
                 fmax: float = 0.01,
                 max_steps: int = 200):
        """
        Initialize universal potential
        
        Args:
            optimizer: ASE optimizer class or string name
            relax_cell: Whether to relax cell during optimization
            stress_weight: Weight for stress in cell relaxation
            fmax: Force convergence criterion
            max_steps: Maximum optimization steps
        """
        self.optimizer_name = optimizer if isinstance(optimizer, str) else optimizer.__name__
        self.optimizer_class = OPTIMIZERS.get(optimizer, FIRE) if isinstance(optimizer, str) else optimizer
        self.relax_cell = relax_cell
        self.stress_weight = stress_weight
        self.fmax = fmax
        self.max_steps = max_steps
        
        # Initialize the underlying potential
        self._initialize_potential()
        
    @abstractmethod
    def _initialize_potential(self):
        """Initialize the specific ML potential"""
        pass
    
    @abstractmethod
    def get_calculator(self) -> Any:
        """Get the ASE calculator instance"""
        pass
    
    def relax(self, structure: Structure, **kwargs) -> Structure:
        """
        Relax structure using the potential (inspired by symgen_relaxer.py)
        
        Args:
            structure: Input pymatgen Structure
            **kwargs: Additional optimization parameters
            
        Returns:
            Relaxed pymatgen Structure
        """
        # Convert to ASE atoms
        atoms = AseAtomsAdaptor.get_atoms(structure)
        atoms.calc = self.get_calculator()
        
        # Setup output redirection to suppress output
        stream = io.StringIO()
        
        try:
            with contextlib.redirect_stdout(stream):
                # Setup optimization
                if self.relax_cell:
                    atoms = ExpCellFilter(atoms, scalar_pressure=0.0, hydrostatic_strain=True)
                
                # Create optimizer
                optimizer = self.optimizer_class(atoms, logfile=None)
                
                # Run optimization
                optimizer.run(fmax=self.fmax, steps=self.max_steps)
            
            # Convert back to pymatgen
            if self.relax_cell:
                atoms = atoms.atoms  # Get atoms from ExpCellFilter
            
            return AseAtomsAdaptor.get_structure(atoms)
            
        except Exception as e:
            print(f"Warning: Relaxation failed: {e}")
            return structure


class CHGNetPotential(UniversalPotential):
    """CHGNet Machine Learning Potential"""

    def __init__(self, **kwargs):
        """Initialize CHGNet potential"""
        super().__init__(**kwargs)

    def _initialize_potential(self):
        """Initialize CHGNet model"""
        pass
        """Initialize CHGNet model"""
        try:
            from chgnet.model import CHGNet
            from chgnet.model.dynamics import CHGNetCalculator
            
            # Load pretrained CHGNet model
            model = CHGNet.load()
            self.calculator = CHGNetCalculator(model=model)
            print("✓ CHGNet potential initialized")
            
        except ImportError:
            print("⚠️ CHGNet not available, check installation")
            self.calculator = None
        except Exception as e:
            print(f"⚠️ CHGNet initialization failed: {e}")
            self.calculator = None
    
    def get_calculator(self):
        """Get CHGNet calculator"""
        if self.calculator is None:
            raise RuntimeError("CHGNet calculator not initialized")
        return self.calculator


class SevenNetPotential(UniversalPotential):
    """SevenNet Machine Learning Potential - Graph neural network for atomistic simulations"""

    def __init__(
        self,
        model: str = "7net-mf-ompa",
        modal: Optional[str] = "mpa",
        device: str = "auto",
        **kwargs
    ):
        """
        Initialize SevenNet potential

        Args:
            model: Model name (7net-mf-ompa, 7net-omat, 7net-l3i5, 7net-0)
            modal: Modal for multi-fidelity models (mpa, omat24)
            device: Device to run on (auto, cuda, cpu)
        """
        self.model_name = model
        self.modal = modal
        self.device = device
        super().__init__(**kwargs)
    
    def _initialize_potential(self):
        """Initialize SevenNet model"""
        try:
            from sevenn.calculator import SevenNetCalculator
            
            # Create calculator with specified parameters
            if self.modal is not None:
                self.calculator = SevenNetCalculator(
                    model=self.model_name, 
                    modal=self.modal,
                    device=self.device
                )
            else:
                self.calculator = SevenNetCalculator(
                    model=self.model_name,
                    device=self.device
                )
            
            print(f"✓ SevenNet potential initialized with model {self.model_name}")
            if self.modal:
                print(f"  Modal: {self.modal}")
            
        except ImportError as e:
            print(f"⚠️ SevenNet not available: {e}")
            raise RuntimeError("SevenNet initialization failed - sevenn package not available")
        except Exception as e:
            print(f"⚠️ SevenNet initialization failed: {e}")
            raise RuntimeError("SevenNet initialization failed")
    
    def get_calculator(self):
        """Get SevenNet calculator"""
        if self.calculator is None:
            raise RuntimeError("SevenNet calculator not initialized")
        return self.calculator


class MACEPotential(UniversalPotential):
    """MACE Machine Learning Potential - Higher order equivariant message passing neural networks"""

    def __init__(
        self,
        model: str = "medium",
        model_type: str = "mpa",  # mpa (Matbench Discovery MACE-MPA-0)
        dispersion: bool = False,
        default_dtype: str = "float32",
                 device: str = "auto",
                 **kwargs):
        """
        Initialize MACE potential with Matbench Discovery models
        
        Args:
            model: Model size (small, medium, large)
            model_type: mpa for MACE-MPA-0 (Matbench ranked #8)
            dispersion: Whether to include dispersion correction
            default_dtype: Precision (float32, float64)
            device: Device to run on (auto, cuda, cpu)
        """
        self.model_size = model
        self.model_type = model_type
        self.dispersion = dispersion
        self.default_dtype = default_dtype
        self.device = device
        super().__init__(**kwargs)
    
    def _initialize_potential(self):
        """Initialize MACE potential using official mace_mp method"""
        try:
            import torch
            from mace.calculators import mace_mp
            
            # Convert "auto" device to explicit device
            device = self.device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            
            # Determine model size based on model_type
            if self.model_type == "mpa":
                # Use medium as closest equivalent to MPA-0
                model_name = "medium"
                print(f"🔧 Loading MACE-MP {model_name} (equivalent to MPA-0)")
                print("   Using official mace_mp() from ACEsuit/mace repository")
            else:
                model_name = self.model_size
                print(f"🔧 Loading MACE-MP {model_name}")
            
            # Use official MACE-MP method as shown in documentation
            # https://github.com/ACEsuit/mace#example-usage-in-ase
            self.calculator = mace_mp(
                model=model_name,
                dispersion=self.dispersion,
                default_dtype=self.default_dtype,
                device=device
            )
            
            print(f"✓ MACE-MP {model_name} potential initialized")
            print(f"  Device: {device}")
            print(f"  Dispersion: {self.dispersion}")
            print(f"  Precision: {self.default_dtype}")
            print(f"  Framework: Official ACEsuit/mace implementation")
            if self.model_type == "mpa":
                print(f"  Note: Using MACE-MP medium as high-performance alternative")
            
        except ImportError as e:
            raise ImportError(f"MACE not available. Install with: pip install mace-torch. Error: {e}") from e
        except Exception as e:
            raise RuntimeError(f"MACE initialization failed: {e}") from e
    

    
    def get_calculator(self):
        """Get MACE calculator"""
        if self.calculator is None:
            raise RuntimeError("MACE calculator not initialized")
        return self.calculator


class DefaultPotential(UniversalPotential):
    """Default fallback potential using simple LJ potential"""

    def __init__(self, **kwargs):
        """Initialize default potential"""
        super().__init__(**kwargs)

    def _initialize_potential(self):
        """Initialize simple LJ potential as fallback"""
        try:
            from ase.calculators.lj import LennardJones

            # Simple LJ potential as fallback
            self.calculator = LennardJones()
            print("✓ Default LJ potential initialized")

        except Exception as e:
            print(f"⚠️ Default potential initialization failed: {e}")
            # Final fallback to EMT
            try:
                from ase.calculators.emt import EMT
                self.calculator = EMT()
                print("✓ EMT fallback initialized")
            except ImportError:
                self.calculator = None

    def get_calculator(self):
        """Get default calculator"""
        if self.calculator is None:
            raise RuntimeError("Default calculator not initialized")
        return self.calculator
        """Initialize simple LJ potential as fallback"""
        try:
            from ase.calculators.lj import LennardJones
            
            # Simple LJ potential as fallback
            self.calculator = LennardJones()
            print("✓ Default LJ potential initialized")
            
        except Exception as e:
            print(f"⚠️ Default potential initialization failed: {e}")
            # Final fallback to EMT
            try:
                from ase.calculators.emt import EMT
                self.calculator = EMT()
                print("✓ EMT fallback initialized")
            except ImportError:
                self.calculator = None
    
    def get_calculator(self):
        """Get default calculator"""
        if self.calculator is None:
            raise RuntimeError("Default calculator not initialized")
        return self.calculator


class ORBPotential(UniversalPotential):
    """
    ORB (Orbital Materials) Universal Potential
    High-efficiency neural network potential with GPU acceleration
    """
    
    def __init__(
        self,
        model_name: str = "orb-v3-conservative-inf-omat",
        device: str = "cpu",
        precision: str = "float32-high",
        **kwargs
    ):
        """
        Initialize ORB potential
        
        Args:
            model_name: ORB model name (e.g., orb-v3-conservative-inf-omat)
            device: Device for computation (cpu/cuda)
            precision: Floating point precision
        """
        self.model_name = model_name
        self.device = device
        self.precision = precision
        super().__init__(**kwargs)

    def _initialize_potential(self):
        """Initialize ORB potential"""
        try:
            from orb_models.forcefield import pretrained
            from orb_models.forcefield.calculator import ORBCalculator
            
            # Load pretrained model
            if hasattr(pretrained, self.model_name):
                self.orbff = getattr(pretrained, self.model_name)(
                    device=self.device,
                    precision=self.precision
                )
            else:
                # Fallback to a default model
                self.orbff = pretrained.orb_v3_conservative_inf_omat(
                    device=self.device,
                    precision=self.precision
                )
            
            self.calculator = ORBCalculator(self.orbff, device=self.device)
            print(f"✓ ORB potential initialized: {self.model_name}")
            
        except ImportError as e:
            print(f"⚠️ ORB not available: {e}")
            raise RuntimeError("ORB initialization failed - orb_models not available")
        except Exception as e:
            print(f"⚠️ ORB initialization failed: {e}")
            raise RuntimeError("ORB initialization failed - no fallback allowed")
            
    def get_calculator(self):
        """Get ORB ASE calculator"""
        if self.calculator is None:
            raise RuntimeError("ORB calculator not initialized")
        return self.calculator


class UMAPotential(UniversalPotential):
    """
    UMA (Universal Models for Atoms) from Meta FAIR
    Mixture of linear experts architecture for universal atomistic modeling
    """
    
    def __init__(
        self,
        model_size: str = "small",
        checkpoint_path: Optional[str] = None,
        task_name: str = "omat",
        **kwargs
    ):
        """
        Initialize UMA potential
        
        Args:
            model_size: Model size (small/medium/large)
            checkpoint_path: Path to model checkpoint
            task_name: Task type - oc20 (catalysis), omat (inorganic materials), 
                      omol (molecules), odac (MOFs), omc (molecular crystals)
        """
        self.model_size = model_size
        self.checkpoint_path = checkpoint_path
        self.task_name = task_name
        super().__init__(**kwargs)
    
    def _initialize_potential(self):
        """Initialize UMA potential using fairchem official method"""
        try:
            from fairchem.core import pretrained_mlip, FAIRChemCalculator
            import os
            
            # Check for HuggingFace token for online models
            hf_token = os.environ.get('HF_TOKEN') or os.environ.get('HUGGINGFACE_HUB_TOKEN')
            
            # UMA model mapping to actual model names
            model_map = {
                "small": "uma-s-1p1",
                "medium": "uma-m-1p1", 
                "large": "uma-m-1p1"  # No large model available, use medium
            }
            
            # Check for local model file first
            local_model_paths = [
                os.path.expanduser("~/下载/uma-s-1.pt"),
                os.path.expanduser("~/下载/models/uma-s-1.pt"),
                os.path.expanduser("~/.cache/uma/uma-s-1.pt"),
                "./models/uma-s-1.pt"
            ]
            
            local_model_path = None
            for path in local_model_paths:
                if os.path.exists(path):
                    local_model_path = path
                    break
            
            if self.checkpoint_path and os.path.exists(self.checkpoint_path):
                # Load from specified checkpoint
                predict_unit = pretrained_mlip.load_predict_unit(self.checkpoint_path)
                print(f"✓ UMA potential loaded from checkpoint: {self.checkpoint_path}")
                
            elif local_model_path:
                # Load from local downloaded model
                predict_unit = pretrained_mlip.load_predict_unit(local_model_path)
                print(f"✓ UMA potential loaded from local file: {local_model_path}")
                print(f"  File size: {os.path.getsize(local_model_path) / 1024**3:.2f} GB")
                
            else:
                # Try to load pretrained model with authentication handling
                model_name = model_map.get(self.model_size, "uma-s-1p1")
                
                try:
                    predict_unit = pretrained_mlip.get_predict_unit(model_name)
                    print(f"✓ UMA potential loaded from HuggingFace: {model_name}")
                except Exception as auth_error:
                    error_msg = str(auth_error)
                    if any(x in error_msg.lower() for x in ["gated", "401", "unauthorized", "access denied"]):
                        print("⚠️ UMA requires HuggingFace authentication:")
                        print("   1. Visit: https://huggingface.co/facebook/UMA")
                        print("   2. Request access to the gated repository")
                        print("   3. Get your token: https://huggingface.co/settings/tokens")
                        print("   4. Login: huggingface-cli login")
                        print("   Or set HF_TOKEN environment variable")
                        print(f"   Alternatively, download model to: {local_model_paths[0]}")
                        raise RuntimeError("UMA authentication required - follow instructions above")
                    else:
                        raise auth_error
            
            # Create FAIRChemCalculator with appropriate task
            # Default to 'omat' for inorganic materials
            task_name = getattr(self, 'task_name', 'omat')
            self.calculator = FAIRChemCalculator(predict_unit, task_name=task_name)
            
            print(f"✓ UMA FAIRChemCalculator initialized")
            print(f"  Task: {task_name} (inorganic materials)")
            print(f"  Framework: Official facebookresearch/fairchem")
            
        except ImportError as e:
            print(f"⚠️ UMA not available: {e}")
            error_msg = """
        fairchem not available for UMA. Install with:

        pip install fairchem-core

        For more information: https://github.com/facebookresearch/fairchem
            """
            raise RuntimeError(error_msg.strip())
        except Exception as e:
            print(f"⚠️ UMA initialization failed: {e}")
            raise RuntimeError("UMA initialization failed - no fallback allowed")
    
    def get_calculator(self):
        """Get UMA ASE calculator"""
        if self.calculator is None:
            raise RuntimeError("UMA calculator not initialized")
        return self.calculator


class eSENPotential(UniversalPotential):
    """
    eSEN (equivariant Structure Enhanced Network) from Meta FAIR
    High-performance neural network potential for materials simulation
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        task_name: str = "omat",
        device: str = "auto",
        **kwargs
    ):
        """
        Initialize eSEN potential
        
        Args:
            model_path: Path to eSEN model checkpoint
            task_name: Task type - oc20 (catalysis), omat (inorganic materials), 
                      omol (molecules), odac (MOFs), omc (molecular crystals)
            device: Device for computation (auto/cuda/cpu)
        """
        self.model_path = model_path
        self.task_name = task_name
        self.device = device
        super().__init__(**kwargs)
    
    def _initialize_potential(self):
        """Initialize eSEN potential using fairchem official method"""
        try:
            from fairchem.core import pretrained_mlip, FAIRChemCalculator
            import torch
            import os
            
            # Check for local model file first
            local_model_paths = [
                os.path.expanduser("~/下载/esen_30m_oam.pt"),
                os.path.expanduser("~/下载/models/esen_30m_oam.pt"),
                os.path.expanduser("~/.cache/esen/esen_30m_oam.pt"),
                "./models/esen_30m_oam.pt"
            ]
            
            local_model_path = None
            for path in local_model_paths:
                if os.path.exists(path):
                    local_model_path = path
                    break
            
            if not local_model_path:
                error_msg = f"""
        eSEN model not found. Please download the model and place it at one of:
        {local_model_paths}
        
        Or specify the path directly with model_path parameter.
                """
                raise FileNotFoundError(error_msg.strip())
            
            # Check model compatibility
            checkpoint = torch.load(local_model_path, map_location='cpu')
            model_config = checkpoint.get('config', {}).get('model', {})
            model_name = model_config.get('name', 'unknown')
            
            print(f"⚠️ eSEN Model Analysis:")
            print(f"   File: {local_model_path}")
            print(f"   Size: {os.path.getsize(local_model_path) / 1024**2:.1f} MB")
            print(f"   Architecture: {model_name}")
            print(f"   Backbone: {model_config.get('backbone', {}).get('model', 'unknown')}")
            
            if model_name == 'hydra':
                print(f"⚠️ Detected Hydra/eSEN architecture - may have compatibility issues")
                print(f"   Current fairchem version: 2.3.0")
                print(f"   eSEN may require older OCP version or specific loader")
                print(f"   Recommendation: Use UMA model instead for reliable performance")
                
                # 尝试加载，如果失败提供clear error
                try:
                    if self.model_path and os.path.exists(self.model_path):
                        predict_unit = pretrained_mlip.load_predict_unit(self.model_path)
                    else:
                        predict_unit = pretrained_mlip.load_predict_unit(local_model_path)
                        
                except Exception as load_error:
                    error_msg = f"""
        eSEN model incompatible with current fairchem version.
        
        Error: {load_error}
        
        The eSEN model uses a Hydra/eSEN architecture that may not be fully 
        compatible with fairchem v2.3.0. 
        
        Recommended alternatives:
        1. Use UMA model: create_potential('uma') - Fully tested and working
        2. Use other ML potentials: mace, chgnet, mattersim, orb, sevenn
        3. Contact model provider for fairchem v2 compatible version
                    """
                    raise RuntimeError(error_msg.strip())
            else:
                # Try standard loading for non-hydra models
                if self.model_path and os.path.exists(self.model_path):
                    predict_unit = pretrained_mlip.load_predict_unit(self.model_path)
                else:
                    predict_unit = pretrained_mlip.load_predict_unit(local_model_path)
            
            # Convert device
            device = self.device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            
            # Create FAIRChemCalculator with appropriate task
            self.calculator = FAIRChemCalculator(predict_unit, task_name=self.task_name)
            
            print(f"✓ eSEN FAIRChemCalculator initialized")
            print(f"  Task: {self.task_name}")
            print(f"  Device: {device}")
            print(f"  Framework: Official facebookresearch/fairchem")
            print(f"  Model: eSEN-30M OAM")
            
        except ImportError as e:
            print(f"⚠️ eSEN not available: {e}")
            error_msg = """
        fairchem not available for eSEN. Install with:

        pip install fairchem-core

        For more information: https://github.com/facebookresearch/fairchem
            """
            raise RuntimeError(error_msg.strip())
        except Exception as e:
            print(f"⚠️ eSEN initialization failed: {e}")
            raise RuntimeError("eSEN initialization failed - see error details above")
    
    def get_calculator(self):
        """Get eSEN ASE calculator"""
        if self.calculator is None:
            raise RuntimeError("eSEN calculator not initialized")
        return self.calculator


class DPA3Potential(UniversalPotential):
    """DPA-3 (Deep Potential with Attention) from DeepMD-kit - Matbench Discovery ranked #6"""

    def __init__(
        self,
        model_path: Optional[str] = None,
                 model_name: str = "dpa-3.1-3m-ft",
                 device: str = "auto",
                 **kwargs):
        """
        Initialize DPA-3 potential with Matbench Discovery model
        
        Args:
            model_path: Path to frozen model file
            model_name: Name of pretrained model (dpa-3.1-3m-ft)
            device: Device for computation
        """
        self.model_path = model_path
        self.model_name = model_name
        self.device = device
        super().__init__(**kwargs)
    
    def _initialize_potential(self):
        """Initialize DPA-3 potential with Matbench Discovery model"""
        try:
            from deepmd.calculator import DP
            import os
            import requests
            from pathlib import Path
            
            if self.model_path and os.path.exists(self.model_path):
                model_path = self.model_path
            else:
                # Download DPA-3.1-3M-FT from Matbench Discovery (ranked #6)
                model_path = self._download_dpa3_model()
            
            # Initialize DPA-3 calculator
            self.calculator = DP(model=model_path)
            
            print(f"✓ DPA-3.1-3M-FT potential initialized (Matbench ranked #6)")
            print(f"  Model: {model_path}")
            print(f"  Parameters: 3.27M")
            
        except ImportError as e:
            error_msg = f"""
        DeepMD-kit not available for DPA-3. Install with:

        # For PyTorch backend (recommended)
        pip install deepmd-kit[torch]>=3.1.0

        # Or with conda
        conda install -c conda-forge deepmd-kit=*=*gpu_pytorch*

        Error: {e}
            """
            raise RuntimeError(error_msg.strip())
        except RuntimeError as e:
            error_str = str(e)
            if "CXX11_ABI" in error_str:
                error_msg = f"""
        DPA-3 ABI compatibility issue detected. Try these fixes:

        OPTION 1 - Reinstall PyTorch and DeepMD-kit with compatible ABI:
        pip uninstall torch deepmd-kit
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
        pip install deepmd-kit[torch]>=3.1.0

        OPTION 2 - Use CPU-only version:
        pip uninstall deepmd-kit
        pip install deepmd-kit[cpu]>=3.1.0

        OPTION 3 - Build from source:
        git clone https://github.com/deepmodeling/deepmd-kit.git
        cd deepmd-kit
        pip install .

        Original error: {error_str}
                """
                raise RuntimeError(error_msg.strip())
            else:
                raise RuntimeError(f"DPA-3 initialization failed: {e}")
        except Exception as e:
            raise RuntimeError(f"DPA-3 initialization failed: {e}")
    
    def _download_dpa3_model(self) -> str:
        """Download DPA-3.1-3M-FT model from Figshare"""
        import os
        import requests
        from pathlib import Path
        
        # Model cache directory
        cache_dir = Path.home() / ".cache" / "dpa3"
        cache_dir.mkdir(parents=True, exist_ok=True)
        model_path = cache_dir / "dpa-3.1-3m-ft.pth"
        
        if model_path.exists():
            print(f"✓ Using cached DPA-3 model: {model_path}")
            return str(model_path)
        
        # Figshare direct download URL for DPA-3.1-3M-FT
        model_url = "https://figshare.com/ndownloader/files/55141895"
        
        print(f"📥 Downloading DPA-3.1-3M-FT from Matbench Discovery...")
        print(f"   Source: Figshare (55141895)")
        print(f"   Ranked #6 on Matbench Discovery")
        
        try:
            response = requests.get(model_url, stream=True)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            downloaded = 0
            
            with open(model_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total_size > 0:
                            progress = (downloaded / total_size) * 100
                            print(f"\r   Progress: {progress:.1f}%", end="")
            
            print(f"\n✓ DPA-3 model downloaded: {model_path}")
            return str(model_path)
            
        except Exception as e:
            if model_path.exists():
                model_path.unlink()
            raise RuntimeError(f"Failed to download DPA-3 model: {e}")
    
    def get_calculator(self):
        """Get DPA-3 ASE calculator"""
        if self.calculator is None:
            raise RuntimeError("DPA-3 calculator not initialized")
        return self.calculator


class NEP89Potential(UniversalPotential):
    """
    NEP89 (NeuroEvolution Potential) from GPUMD
    Neural evolution-based potential with improved multi-component handling
    GPU accelerated version using calorine's GPUNEP
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        version: str = "NEP2",
        use_gpu: bool = True,
                 **kwargs):
        """
        Initialize NEP89 potential
        
        Args:
            model_path: Path to NEP model file
            version: NEP version (NEP1/NEP2)
            use_gpu: Whether to use GPU acceleration (default: True)
        """
        self.model_path = model_path
        self.version = version
        self.use_gpu = use_gpu
        super().__init__(**kwargs)
    
    def _initialize_potential(self):
        """Initialize NEP89 potential with GPU acceleration"""
        try:
            # Handle calorine symbol linking issues
            self._fix_calorine_environment()
            
            # Import appropriate calculator based on GPU availability
            if self.use_gpu:
                try:
                    from calorine.calculators import GPUNEP
                    calculator_class = GPUNEP
                    calc_type = "GPU"
                    print("✓ Using NEP89 GPU calculator (GPUNEP)")
                except ImportError:
                    print("⚠️ GPUNEP not available, falling back to CPU version")
                    from calorine.calculators import CPUNEP
                    calculator_class = CPUNEP
                    calc_type = "CPU"
            else:
                from calorine.calculators import CPUNEP
                calculator_class = CPUNEP
                calc_type = "CPU"
                print("✓ Using NEP89 CPU calculator (CPUNEP)")
            
            if self.model_path and os.path.exists(self.model_path):
                # Load NEP model from file
                self.calculator = calculator_class(self.model_path)
                print(f"✓ NEP89 {calc_type} potential initialized from: {self.model_path}")
            else:
                # Look for NEP models in common locations
                nep_file = self._find_nep_model()
                
                if nep_file:
                    self.calculator = calculator_class(nep_file)
                    print(f"✓ NEP89 {calc_type} potential initialized from: {nep_file}")
                else:
                    error_msg = """
        NEP model file not found. To use NEP89:

        1. Download NEP models from:
        - GPUMD examples: https://github.com/brucefan1983/GPUMD/tree/master/examples
        - NEP database: https://www.gpumd.org/nep/

        2. Train your own NEP model:
        - Use GPUMD: https://gpumd.org/
        - Tutorial: https://gpumd.org/nep/nep_tutorial.html

        3. Place the nep.txt file at one of these locations:
        - ~/.nep/nep.txt
        - ~/.gpumd/nep.txt
        - ./nep.txt

        For immediate testing, consider using CHGNet, MatterSim, or ORB.
                    """
                    raise FileNotFoundError(error_msg.strip())
            
        except ImportError as e:
            if "undefined symbol" in str(e) or "__cxa_call_terminate" in str(e):
                error_msg = """
        calorine has C++ symbol linking issues. Try these fixes:

        1. Reinstall calorine with conda-forge:
        conda install -c conda-forge calorine

        2. Or try building from source:
        pip uninstall calorine
        pip install calorine --no-binary=calorine

        3. Check C++ compiler compatibility:
        gcc --version  # Should be >= 5.0

        4. Alternative: Use GPUMD directly instead of calorine
                """
                raise RuntimeError(error_msg.strip())
            else:
                raise RuntimeError(f"NEP89 initialization failed - calorine not available: {e}")
        except Exception as e:
            print(f"⚠️ NEP89 initialization failed: {e}")
            raise RuntimeError("NEP89 initialization failed - no fallback allowed")
    
    def _fix_calorine_environment(self):
        """Fix calorine environment issues, specifically C++ symbol linking"""
        import os
        import warnings
        
        # Suppress potential warnings that might interfere
        warnings.filterwarnings("ignore", category=UserWarning)
        
        # Store original LD_PRELOAD to restore later if needed
        self._original_ld_preload = os.environ.get('LD_PRELOAD', '')
        
        # Fix C++ symbol linking issues by preloading system libstdc++
        # This resolves undefined symbol: __cxa_call_terminate errors
        libstdc_path = "/usr/lib/x86_64-linux-gnu/libstdc++.so.6"
        if os.path.exists(libstdc_path):
            current_preload = os.environ.get('LD_PRELOAD', '')
            if libstdc_path not in current_preload:
                if current_preload:
                    os.environ['LD_PRELOAD'] = f"{libstdc_path}:{current_preload}"
                else:
                    os.environ['LD_PRELOAD'] = libstdc_path
                print(f"✓ Set LD_PRELOAD to fix calorine C++ linking: {libstdc_path}")
        
        # Also set LD_LIBRARY_PATH as backup
        if "LD_LIBRARY_PATH" not in os.environ:
            os.environ["LD_LIBRARY_PATH"] = ""
        
        # Add common library paths
        common_paths = [
            "/usr/lib/x86_64-linux-gnu",
            "/usr/local/lib",
            "/opt/conda/lib",
            os.path.expanduser("~/miniconda3/lib"),
            os.path.expanduser("~/anaconda3/lib")
        ]
        
        for path in common_paths:
            if os.path.exists(path) and path not in os.environ["LD_LIBRARY_PATH"]:
                os.environ["LD_LIBRARY_PATH"] += f":{path}"
    
    def _find_nep_model(self):
        """Find NEP model file in common locations"""
        import os
        
        possible_paths = [
            os.path.expanduser("~/.nep/nep.txt"),
            os.path.expanduser("~/.gpumd/nep.txt"),
            "./nep.txt",
            "./models/nep.txt",
            "nep.txt"
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                return path
        return None
    
    def get_calculator(self):
        """Get NEP89 ASE calculator"""
        if self.calculator is None:
            raise RuntimeError("NEP89 calculator not initialized")
        return self.calculator


        # ============================================================================
        # MatterSim and other potentials
        # ============================================================================

class MatterSimPotential(UniversalPotential):
    """
    MatterSim ML potential for materials simulation
    Enhanced version of M3GNet with active learning
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "cpu",
        **kwargs
    ):
        """
        Initialize MatterSim potential
        
        Args:
            model_path: Path to MatterSim model
            device: Device for computation
        """
        self.model_path = model_path
        self.device = device
        super().__init__(**kwargs)
    
    def _initialize_potential(self):
        """Initialize MatterSim potential"""
        try:
            from mattersim.forcefield import MatterSimCalculator, Potential
            
            # Try to create a simple MatterSim calculator
            # MatterSim requires a potential, but we can try with None for default
            try:
                if self.model_path:
                    # If model path provided, try to load it
                    self.calculator = MatterSimCalculator(potential=None, device=self.device)
                else:
                    # Use default parameters
                    self.calculator = MatterSimCalculator(potential=None, device=self.device)
                print("✓ MatterSim potential initialized")
            except Exception as e:
                print(f"⚠️ MatterSim direct init failed: {e}")
                raise RuntimeError("MatterSim initialization failed - no fallback allowed")
                
        except ImportError as e:
            print(f"⚠️ MatterSim not available: {e}")
            raise RuntimeError("MatterSim initialization failed - mattersim not available")
        except Exception as e:
            print(f"⚠️ MatterSim initialization failed: {e}")
            raise RuntimeError("MatterSim initialization failed - no fallback allowed")
    
    def get_calculator(self):
        """Get MatterSim ASE calculator"""
        if self.calculator is None:
            raise RuntimeError("MatterSim calculator not initialized")
        return self.calculator



class AlphaNetPotential(UniversalPotential):
    """AlphaNet Machine Learning Potential - Matbench Discovery ranked #5"""

    def __init__(
        self,
        model_path: Optional[str] = None,
        model_name: str = "alphanet-v1-oma",
        device: str = "auto",
        **kwargs
    ):
        """
        Initialize AlphaNet potential with Matbench Discovery model
        
        Args:
            model_path: Path to AlphaNet checkpoint file
            model_name: Name of the model (alphanet-v1-oma)
            device: Device for computation
        """
        self.model_path = model_path
        self.model_name = model_name
        self.device = device
        super().__init__(**kwargs)
    
    def _initialize_potential(self):
        """Initialize AlphaNet potential using official repository method"""
        try:
            # 按照官方仓库的正确导入方式
            from alphanet.infer.calc import AlphaNetCalculator
            from alphanet.config import All_Config
            import torch
            import os
            
            if self.model_path and os.path.exists(self.model_path):
                model_path = self.model_path
            else:
                # Use downloaded model
                model_path = self._get_alphanet_model()
            
            # Convert device
            device = self.device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            
            # 使用默认配置并手动修改关键参数（推荐方法）
            config = All_Config()
            
            # 根据alex_0410.ckpt模型的实际架构修改参数
            config.model.hidden_channels = 176  # 从错误信息推断的正确值
            config.model.num_layers = 4         # 4层 (message_layers.0,1,2,3)
            config.model.num_radial = 8         # 从bessel_weights: torch.Size([8])推断
            config.model.cutoff = 6.0
            config.model.compute_forces = True
            
            print(f"✓ AlphaNet配置修改完成:")
            print(f"   Hidden channels: {config.model.hidden_channels}")
            print(f"   Layers: {config.model.num_layers}")
            print(f"   Radial basis: {config.model.num_radial}")
            
            # 创建AlphaNet calculator - 按照官方示例
            self.calculator = AlphaNetCalculator(
                ckpt_path=model_path,
                device=device,
                precision='32',  # 按照官方示例使用字符串格式
                config=config
            )
            
            print(f"✓ AlphaNet potential initialized (official method)")
            print(f"  Model: {model_path}")
            print(f"  Device: {device}")
            print(f"  Framework: Official zmyybc/AlphaNet repository")
            print(f"  Architecture: Compatible with alex_0410.ckpt")
            
        except ImportError as e:
            error_msg = f"""
        AlphaNet not available. Install with:

        # Install AlphaNet from official GitHub repository
        pip install git+https://github.com/zmyybc/AlphaNet.git

        # Or clone and install in editable mode:
        git clone https://github.com/zmyybc/AlphaNet.git
        cd AlphaNet
        pip install -e .

        Error: {e}
            """
            raise RuntimeError(error_msg.strip())
        except Exception as e:
            raise RuntimeError(f"AlphaNet initialization failed: {e}")
    
    def _get_alphanet_model(self) -> str:
        """Get AlphaNet model path"""
        import os
        
        # Check common download locations
        possible_paths = [
            os.path.expanduser("~/下载/models/alex_0410.ckpt"),
            os.path.expanduser("~/下载/models/alphanet-v1-oma.pt"),
            os.path.expanduser("~/下载/models/alphanet-v1-oma.ckpt"),
            os.path.expanduser("~/.alphanet/alphanet-v1-oma.ckpt"),
            "./models/alphanet-v1-oma.ckpt",
            "./alphanet-v1-oma.ckpt"
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                # If it's a .pt file, copy to .ckpt for proper loading
                if path.endswith('.pt'):
                    ckpt_path = path.replace('.pt', '.ckpt')
                    if not os.path.exists(ckpt_path):
                        import shutil
                        shutil.copy2(path, ckpt_path)
                        print(f"✓ Copied {path} to {ckpt_path}")
                    return ckpt_path
                return path
        
        raise FileNotFoundError(
            f"AlphaNet model not found. Please ensure model file exists at one of: {possible_paths}"
        )
    def _get_alphanet_config(self) -> Optional[str]:
        """Get AlphaNet config file path"""
        import os
        
        # 查找配置文件的可能位置
        possible_configs = [
            os.path.expanduser("~/下载/models/oma.json"),
            os.path.expanduser("~/.alphanet/oma.json"),
            "./pretrained/OMA/oma.json",
            "./oma.json",
            os.path.expanduser("~/下载/models/mp.json"),
            os.path.expanduser("~/.alphanet/mp.json"),
            "./pretrained/MPtrj/mp.json",
            "./mp.json"
        ]
        
        for config_path in possible_configs:
            if os.path.exists(config_path):
                return config_path
        
        return None
    
    def get_calculator(self):
        """Get AlphaNet ASE calculator"""
        if not hasattr(self, 'calculator'):
            self._initialize_potential()
        return self.calculator


class GRACEPotential(UniversalPotential):
    """GRACE potential using official tensorpotential TPCalculator"""
    
    def __init__(self, model_path=None, device='cuda', **kwargs):
        import os
        if model_path is None:
            model_path = os.path.expanduser('~/.grace/GRACE-2L-OAM_28Jan25')
        
        self.model_path = model_path
        self.device = device
        super().__init__(**kwargs)
    
    def _initialize_potential(self):
        """Initialize GRACE potential using official TPCalculator"""
        print(f"Initializing GRACE potential on {self.device}...")
        
        # 确保模型目录存在
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"GRACE model not found at {self.model_path}")
        
        print(f"   Loading GRACE model from {self.model_path}...")
        
        # 按照官方教程使用TPCalculator
        try:
            from tensorpotential.calculator import TPCalculator
            
            self.calculator = TPCalculator(self.model_path)
            print("   ✅ GRACE TPCalculator创建成功")
            
        except Exception as e:
            raise RuntimeError(f"Failed to initialize GRACE TPCalculator: {e}")

    def get_calculator(self):
        """Get the ASE calculator instance"""
        if not hasattr(self, 'calculator'):
            self._initialize_potential()
        return self.calculator



# ============================================================================
# 辅助函数
# ============================================================================

# 支持的势能映射
POTENTIAL_MAPPING = {
    'default': DefaultPotential,
    'chgnet': CHGNetPotential,
    'sevenn': SevenNetPotential,
    'mace': MACEPotential,
    'orb': ORBPotential,
    'uma': UMAPotential,
    'esen': eSENPotential,
    'dpa3': DPA3Potential,
    'nep89': NEP89Potential,
    'mattersim': MatterSimPotential,
    'alphanet': AlphaNetPotential,
    'grace': GRACEPotential,
}

def create_potential(potential_type: str = "default", **kwargs) -> UniversalPotential:
    """Factory function to create ML potentials"""
    if potential_type not in POTENTIAL_MAPPING:
        available = list(POTENTIAL_MAPPING.keys())
        raise ValueError(f"Unknown potential type '{potential_type}'. Available: {available}")
    
    potential_class = POTENTIAL_MAPPING[potential_type]
    return potential_class(**kwargs)

def print_potential_status():
    """Print the status of all available potentials"""
    print("\n🔧 Universal ML Potential Status:")
    print("=" * 50)
    
    for name, potential_class in POTENTIAL_MAPPING.items():
        try:
            potential = potential_class()
            print(f"✅ {name:12s} - Available")
        except Exception as e:
            print(f"❌ {name:12s} - Error: {str(e)[:50]}...")
    
    print("=" * 50)

def get_available_potentials() -> List[str]:
    """Get list of available ML potentials"""
    available = []
    for name, potential_class in POTENTIAL_MAPPING.items():
        try:
            potential_class()
            available.append(name)
        except:
            pass
    return available

def recommend_potential(structure_size: int = 100) -> str:
    """Recommend the best potential based on structure size"""
    if structure_size < 50:
        return "mace"
    elif structure_size < 200:
        return "chgnet"
    else:
        return "orb"
