#!/usr/bin/env python3
"""
SASGEN: Structure and Symmetry-Aware Graph Enhanced Network
A comprehensive framework for materials discovery combining CIVAE generation, 
ALIGNN formation energy prediction, and SCO optimization.
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="sasgen",
    version="1.0.0",
    author="SASGEN Team",
    description="Structure and Symmetry-Aware Graph Enhanced Network for Materials Discovery",
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Chemistry",
        "Topic :: Scientific/Engineering :: Materials Science",
    ],
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.20.0",
        "scipy>=1.7.0",
        "matplotlib>=3.5.0",
        "pandas>=1.3.0",
        "torch>=2.0.0",
        "dgl>=1.0.0",
        "pymatgen>=2023.1.0",
        "ase>=3.22.0",
        "optuna>=3.0.0",
        "pytorch-lightning>=2.0.0",
        "torchmetrics>=0.11.0",
        "jarvis-tools>=2023.1.0",
        "pyxtal>=0.5.0",
        "hydra-core>=1.3.0",
        "mendeleev>=0.9.0",
        "p_tqdm>=1.4.0",
        "numba>=0.56.0",
    ],
    extras_require={
        "dev": [
            "pytest>=6.0",
            "pytest-cov>=2.0",
            "black>=22.0",
            "flake8>=4.0",
            "mypy>=0.991",
        ],
        "gpu": [
            "torch-scatter>=2.1.0",
            "torch-sparse>=0.6.0",
            "torch-geometric>=2.3.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "sasgen=sasgen.cli:main",
        ],
    },
    include_package_data=True,
    package_data={
        "sasgen": ["civae/prop_models/**/*", "*.json", "*.yaml"],
    },
)
