# sasgen/python313_compat.py
"""
Python 3.13 Compatibility Fixes for ALIGNN/DGL
Fixes collections module compatibility issues
"""

def apply_python313_fixes():
    """Apply all necessary Python 3.13 compatibility fixes"""
    
    # Fix collections module compatibility
    try:
        from collections.abc import Mapping, Iterable, MutableMapping, Sequence, Callable
        import collections
        
        # Add all missing attributes that were moved to collections.abc in Python 3.9+
        missing_attrs = {
            'Mapping': Mapping,
            'Iterable': Iterable,
            'MutableMapping': MutableMapping,
            'Sequence': Sequence,
            'Callable': Callable,
        }
        
        for attr_name, attr_class in missing_attrs.items():
            if not hasattr(collections, attr_name):
                setattr(collections, attr_name, attr_class)
        
        print("✅ Python 3.13 collections compatibility applied")
        return True
        
    except Exception as e:
        print(f"⚠️ Failed to apply Python 3.13 fixes: {e}")
        return False

# Apply fixes immediately when module is imported
apply_python313_fixes() 