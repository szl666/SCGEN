#!/usr/bin/env python3
"""
Evaluation utilities for loading CDVAE models
Based on the original evaluation framework and updated to work with symgen_new.py
"""

import os
import sys
import torch
import warnings
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any, Tuple

# NumPy compatibility fix for torch_geometric
# Fix for newer numpy versions where numpy.math was removed
import math
if not hasattr(np, 'math'):
    np.math = math

# Suppress warnings
warnings.filterwarnings('ignore')

# Create temporary module aliases for old checkpoint compatibility
try:
    import sasgen.civae as civae_module
    sys.modules['cdvae'] = civae_module
    
    import sasgen.civae.pl_modules
    sys.modules['cdvae.pl_modules'] = sasgen.civae.pl_modules
    
    import sasgen.civae.pl_modules.gnn
    sys.modules['cdvae.pl_modules.gnn'] = sasgen.civae.pl_modules.gnn
    
    import sasgen.civae.pl_modules.symgen_new
    sys.modules['cdvae.pl_modules.symgen_new'] = sasgen.civae.pl_modules.symgen_new
    
    import sasgen.civae.common
    sys.modules['cdvae.common'] = sasgen.civae.common
    
    import sasgen.civae.pl_data
    sys.modules['cdvae.pl_data'] = sasgen.civae.pl_data
    
    print("✓ Created cdvae module aliases for checkpoint compatibility")
except ImportError as e:
    print(f"Warning: Could not create cdvae aliases: {e}")

try:
    import hydra
    from hydra.experimental import compose
    from hydra import initialize_config_dir
    from omegaconf import OmegaConf
    HYDRA_AVAILABLE = True
except ImportError:
    print("Warning: Hydra not available, using fallback loading")
    HYDRA_AVAILABLE = False

try:
    import pytorch_lightning as pl
    PL_AVAILABLE = True
except ImportError:
    print("Warning: PyTorch Lightning not available")
    PL_AVAILABLE = False


def load_model(model_path, load_data=True, device='auto', testing=True):
    """
    Load CDVAE model from checkpoint using the original method
    
    Args:
        model_path: Path to model directory
        load_data: Whether to load test data loader
        device: Device to load model on ('auto', 'cuda', 'cpu')
        testing: Whether to load test or validation data
        
    Returns:
        model: Loaded CDVAE model
        test_loader: Test data loader (if load_data=True)
        cfg: Model configuration
    """
    model_path = Path(model_path)
    
    if not HYDRA_AVAILABLE:
        raise ImportError("Hydra is required for model loading")
    
    print(f"Loading model from: {model_path}")
    
    # Determine device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    try:
        # Use absolute path to avoid hydra path issues
        if model_path.is_absolute():
            model_path_abs = model_path
        else:
            # Convert to absolute path based on current working directory
            model_path_abs = Path("/home/zhilong-song/workspace/SASGEN") / model_path
        
        print(f"Using absolute model path: {model_path_abs}")
        
        # Clear any existing hydra instance
        try:
            from hydra.core.global_hydra import GlobalHydra
            GlobalHydra.instance().clear()
        except:
            pass
        
        with initialize_config_dir(config_dir=str(model_path_abs)):
            cfg = compose(config_name='hparams')
            
            # Find the checkpoint file first
            ckpts = list(model_path_abs.glob('*.ckpt'))
            if len(ckpts) > 0:
                ckpt_epochs = np.array([
                    int(ckpt.parts[-1].split('-')[0].split('=')[1])
                    for ckpt in ckpts
                ])
                ckpt = str(ckpts[ckpt_epochs.argsort()[-1]])
                print(f"Loading checkpoint: {ckpt}")
            else:
                raise FileNotFoundError(f"No checkpoint files found in {model_path_abs}")
            
            # Get model class from hydra config
            model_class = hydra.utils.get_class(cfg.model._target_)
            
            # Load model from checkpoint (cdvae aliases should handle old paths)
            model = model_class.load_from_checkpoint(ckpt, map_location=device, weights_only=False)
            
            # Load scalers
            lattice_scaler_path = model_path_abs / 'lattice_scaler.pt'
            prop_scaler_path = model_path_abs / 'prop_scaler.pt'
            
            if lattice_scaler_path.exists():
                model.lattice_scaler = torch.load(lattice_scaler_path, map_location=device, weights_only=False)
                print("✓ Loaded lattice scaler")
            else:
                print("⚠ Lattice scaler not found")
                
            if prop_scaler_path.exists():
                model.scaler = torch.load(prop_scaler_path, map_location=device, weights_only=False)
                print("✓ Loaded property scaler")
            else:
                print("⚠ Property scaler not found")
            
            # Set model to evaluation mode
            model.eval()
            model.to(device)
            print(f"✓ Model loaded successfully on {device}")
            
            # Load data if requested
            test_loader = None
            if load_data:
                try:
                    datamodule = hydra.utils.instantiate(
                        cfg.data.datamodule,
                        _recursive_=False,
                        scaler_path=model_path_abs
                    )
                    if testing:
                        datamodule.setup('test')
                        test_loader = datamodule.test_dataloader()[0]
                    else:
                        datamodule.setup()
                        test_loader = datamodule.val_dataloader()[0]
                    print("✓ Data loader created")
                except Exception as e:
                    print(f"⚠ Failed to create data loader: {e}")
                    test_loader = None
            
            return model, test_loader, cfg
            
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None


def load_model_simple(model_path, device='auto'):
    """
    Simple model loading function without data loader
    
    Args:
        model_path: Path to model directory
        device: Device to load model on
        
    Returns:
        model: Loaded model (or None if failed)
        config: Model configuration
    """
    try:
        model, _, cfg = load_model(model_path, load_data=False, device=device)
        return model, cfg
    except Exception as e:
        print(f"Failed to load model: {e}")
        return None, None


def get_model_info(model_path):
    """
    Get information about a model without loading it
    
    Args:
        model_path: Path to model directory
        
    Returns:
        dict: Model information
    """
    model_path = Path(model_path)
    info = {
        'path': str(model_path),
        'exists': model_path.exists(),
        'config_exists': (model_path / 'hparams.yaml').exists(),
        'checkpoints': list(model_path.glob('*.ckpt')),
        'scalers': {
            'lattice': (model_path / 'lattice_scaler.pt').exists(),
            'prop': (model_path / 'prop_scaler.pt').exists(),
        }
    }
    
    if info['config_exists']:
        try:
            if HYDRA_AVAILABLE:
                model_path_abs = model_path.resolve()  # Convert to absolute path
                with initialize_config_dir(str(model_path_abs)):
                    cfg = compose(config_name='hparams')
                    info['latent_dim'] = getattr(cfg.model, 'latent_dim', None)
                    info['max_atoms'] = getattr(cfg.data, 'max_atoms', None)
                    info['prop'] = getattr(cfg.data, 'prop', None)
                    info['model_target'] = getattr(cfg.model, '_target_', None)
            else:
                # Fallback to OmegaConf
                cfg = OmegaConf.load(model_path / 'hparams.yaml')
                info['latent_dim'] = getattr(cfg.model, 'latent_dim', None)
                info['max_atoms'] = getattr(cfg.data, 'max_atoms', None)
                info['prop'] = getattr(cfg.data, 'prop', None)
                info['model_target'] = getattr(cfg.model, '_target_', None)
        except Exception as e:
            info['config_error'] = str(e)
    
    return info


class MockCDVAE:
    """
    Mock CDVAE model for testing when the real model cannot be loaded
    """
    
    def __init__(self, latent_dim=256, device='cpu'):
        self.latent_dim = latent_dim
        self.device = device
        self.hparams = type('hparams', (), {'latent_dim': latent_dim})()
        # Add scalers
        self.lattice_scaler = None
        self.scaler = None
    
    def encode(self, batch):
        """Mock encode method"""
        batch_size = getattr(batch, 'batch_size', 1)
        mu = torch.randn(batch_size, self.latent_dim, device=self.device)
        logvar = torch.randn(batch_size, self.latent_dim, device=self.device)
        z = torch.randn(batch_size, self.latent_dim, device=self.device)
        return mu, logvar, z
    
    def decode_stats(self, z, **kwargs):
        """Mock decode_stats method"""
        batch_size = z.shape[0]
        return {
            'num_atoms': torch.randint(1, 20, (batch_size,), device=self.device),
            'lengths': torch.rand(batch_size, 3, device=self.device) * 10 + 5,
            'angles': torch.rand(batch_size, 3, device=self.device) * 30 + 90,
            'frac_coords': torch.rand(batch_size, 20, 3, device=self.device),
            'atom_types': torch.randint(1, 10, (batch_size, 20), device=self.device)
        }
    
    def sample(self, num_samples, ld_kwargs=None):
        """Mock sample method"""
        z = torch.randn(num_samples, self.latent_dim, device=self.device)
        return self.decode_stats(z)
    
    def freeze(self):
        """Mock freeze method"""
        pass
    
    def to(self, device):
        """Mock to method"""
        self.device = device
        return self
    
    def eval(self):
        """Mock eval method"""
        pass


def create_mock_model(model_path=None, device='auto'):
    """
    Create a mock CDVAE model for testing
    
    Args:
        model_path: Path to model (used to try loading config)
        device: Device to create model on
        
    Returns:
        MockCDVAE instance
    """
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    latent_dim = 256  # Default
    
    if model_path:
        info = get_model_info(model_path)
        if 'latent_dim' in info and info['latent_dim'] is not None:
            latent_dim = info['latent_dim']
    
    model = MockCDVAE(latent_dim=latent_dim, device=device)
    print(f"Created mock CDVAE model with latent_dim={latent_dim} on {device}")
    
    return model


def load_default_model(device='auto'):
    """
    Load default CDVAE model (with fallback to mock if needed)
    
    Args:
        device: Device to load on
        
    Returns:
        model: Loaded model
    """
    # Try multiple default model paths (using absolute paths)
    base_path = "/home/zhilong-song/workspace/SASGEN"
    default_paths = [
        f"{base_path}/sasgen/2024-03-04/catalyst_oqmd"
    ]
    
    print("🔍 Trying to load CIVAE model from absolute paths...")
    for model_path in default_paths:
        try:
            print(f"   Checking path: {model_path}")
            if Path(model_path).exists():
                print(f"   ✓ Path exists, attempting to load...")
                model, is_real, cfg = load_model_with_fallback(model_path, device)
                if is_real:
                    print(f"   ✅ Successfully loaded real CIVAE model from {model_path}")
                    return model
                else:
                    print(f"   ⚠️ Loaded mock model instead of real model")
            else:
                print(f"   ✗ Path does not exist")
        except Exception as e:
            print(f"   ✗ Error loading from {model_path}: {e}")
            continue
    
    # If all fail, create mock model
    print("⚠️ All model loading attempts failed, using mock model")
    return create_mock_model(device=device)

def load_model_with_fallback(model_path, device='auto'):
    """
    Load model with graceful fallback to mock model
    
    Args:
        model_path: Path to model directory
        device: Device to load on
        
    Returns:
        model: Loaded or mock model
        is_real: Whether the model is real (True) or mock (False)
        config: Model configuration (if available)
    """
    print(f"Attempting to load model from {model_path}")
    
    # Try to load real model
    try:
        model, cfg = load_model_simple(model_path, device)
        if model is not None:
            print("✓ Successfully loaded real CDVAE model")
            return model, True, cfg
    except Exception as e:
        print(f"✗ Real model loading failed: {e}")
    
    # Fallback to mock model
    print("Creating mock model as fallback...")
    mock_model = create_mock_model(model_path, device)
    
    # Try to get config separately
    cfg = None
    try:
        info = get_model_info(model_path)
        if 'config_error' not in info:
            # Create a minimal config object
            cfg = type('Config', (), {
                'model': type('Model', (), {
                    'latent_dim': info.get('latent_dim', 256),
                    '_target_': info.get('model_target', 'civae.pl_modules.symgen_new.CIVAE')
                })(),
                'data': type('Data', (), {
                    'max_atoms': info.get('max_atoms', 40),
                    'prop': info.get('prop', 'unknown')
                })()
            })()
    except Exception as e:
        print(f"Could not load config: {e}")
    
    return mock_model, False, cfg


if __name__ == "__main__":
    # Test the utilities
    import sys
    
    if len(sys.argv) > 1:
        model_path = sys.argv[1]
        
        print("=== Model Info ===")
        info = get_model_info(model_path)
        for key, value in info.items():
            print(f"{key}: {value}")
        
        print("\n=== Loading Model ===")
        model, is_real, cfg = load_model_with_fallback(model_path)
        
        if model is not None:
            print(f"Model type: {type(model).__name__}")
            print(f"Is real model: {is_real}")
            if hasattr(model, 'hparams'):
                print(f"Latent dim: {getattr(model.hparams, 'latent_dim', 'unknown')}")
        
    else:
        print("Usage: python eval_utils.py <model_path>")
        print("Example: python eval_utils.py sasgen/2024-03-04/catalyst_oqmd/") 