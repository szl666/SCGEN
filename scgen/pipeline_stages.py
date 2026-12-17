import hashlib
import io
import json
import random
import time
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from typing import List

import numpy as np
from pymatgen.core import Structure
from pymatgen.core.periodic_table import Element as PmgElement
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from pyxtal import pyxtal
from pyxtal.symmetry import Group

from .crystal_geometry import symmetry_consistent_lattice


def _sha256(value):
    from monty.json import MontyEncoder

    encoded = json.dumps(value, cls=MontyEncoder, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def build_decoded_case(spec):
    """Run the strict single-case builder with independent CPU RNG state.

    PyXtal 0.6.7 uses NumPy's global RNG and Python ``random`` for its atomic
    crystal path. Both are seeded for each job, independent of worker scheduling.
    This function is process-safe, not thread-safe, because those RNGs are global.
    CUDA RNG/state is never accessed. The builder rejects invalid conventional
    counts and wrong-group outputs; it cannot substitute a different CI.
    """
    start = time.perf_counter()
    result = dict(spec)
    result["timings"] = dict(spec.get("timings", {}))
    output = io.StringIO()
    try:
        import torch

        seed = int(spec["seed"])
        np_state, py_state, torch_state = np.random.get_state(), random.getstate(), torch.get_rng_state()
        try:
            np.random.seed(seed)
            random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            decoded = spec["decoded"]
            with redirect_stdout(output), redirect_stderr(output):
                atoms = [
                    z
                    for z, n in zip(decoded["atom_types"], decoded["atom_counts"], strict=True)
                    for _ in range(n)
                ]
                structure = build_init_struct(
                    atoms,
                    decoded["atom_types"],
                    decoded["atom_counts"],
                    decoded["spacegroup"],
                    decoded["lengths"],
                    decoded["angles"],
                ).get_reduced_structure()
            if structure is None or len(structure) == 0:
                raise ValueError("CI builder returned an empty structure")
            result.update(
                status="built",
                structure=structure,
                atoms=len(structure),
                elements=len(set(structure.atomic_numbers)),
                formula=structure.composition.formula,
                structure_sha256=_sha256(structure.as_dict()),
            )
        finally:
            np.random.set_state(np_state)
            random.setstate(py_state)
            torch.set_rng_state(torch_state)
    except Exception as error:
        result.update(status="build_failed", error=f"{type(error).__name__}: {error}")
        result.pop("structure", None)
    finally:
        result["timings"]["build_seconds"] = time.perf_counter() - start
        if output.getvalue():
            result["builder_output"] = output.getvalue()
    return result


def enumerate_case(spec):
    """Enumerate conventional-cell orbits, indexing very large quick-mode sets lazily."""
    from .indexed_wyckoff import indexed_case
    from .wyckoff import get_primitive_wps

    indexed = indexed_case(spec)
    if indexed is not None:
        return indexed
    assignments = get_primitive_wps(spec["structure"], geometry_policy="atomic")
    return dict(assignments=assignments, status="enumerated" if assignments else "enumeration_empty")


def parse_decoded_composition(atom_types, atom_counts):
    """Round paired count predictions, removing only their own padding slots.

    This does not select a cell convention or repair incompatible stoichiometry.
    Repeated element tokens are combined without changing the composition.
    """
    types = np.asarray(atom_types, dtype=float)
    counts = np.asarray(atom_counts, dtype=float)
    if types.ndim != 1 or counts.ndim != 1 or types.shape != counts.shape:
        raise ValueError("Element and count vectors must have the same length")
    if not np.isfinite(types).all() or not np.isfinite(counts).all():
        raise ValueError("Element and count predictions must be finite")
    if np.any(types != np.floor(types)) or np.any(types < 0) or np.any(types > 118):
        raise ValueError("Invalid atomic number; expected integers 1..118 or padding 0")
    rounded = [int(round(float(n))) for n in counts]
    if any(n < 0 for n in rounded):
        raise ValueError("Rounded atom counts cannot be negative")
    paired = Counter()
    for z, n in zip(types, rounded):
        if z != 0 and n != 0:
            paired[int(z)] += n
    if not paired:
        raise ValueError("Decoded composition is empty")
    return list(paired), list(paired.values())


def build_init_struct(
    atom_species: List[str],
    atom_types: List[int],
    atom_counts: List[int],
    space_group: int,
    length: List[float],
    angle: List[float],
) -> Structure:
    """Build the requested CI using explicit CONVENTIONAL-cell atom counts.

    ``atom_species`` is the expanded composition (symbols or atomic numbers).
    Metric projection is confined to this initial construction stage. A failed
    build never changes the target group or returns random unconstrained atoms.
    Primitive/Niggli inputs require a separately established cell conversion;
    no representation is inferred from an incompatible atom count.
    """
    if (
        not np.isfinite(space_group)
        or int(space_group) != space_group
        or not 1 <= int(space_group) <= 230
    ):
        raise ValueError("Invalid space group; expected an integer in 1..230")
    space_group = int(space_group)
    types, counts = parse_decoded_composition(atom_types, atom_counts)
    if any(float(n) != int(n) for n in atom_counts):
        raise ValueError("Builder requires integer conventional atom counts")
    expected = {PmgElement.from_Z(z).symbol: n for z, n in zip(types, counts)}
    expanded = Counter(
        PmgElement(z).symbol if isinstance(z, str) else PmgElement.from_Z(int(z)).symbol
        for z in atom_species
    )
    if expanded != expected:
        raise ValueError("Expanded composition does not match conventional atom counts")
    if not Group(space_group).check_compatible(counts)[0]:
        raise ValueError(
            f"PyXtal conventional-count compatibility check rejected "
            f"space group {space_group} and counts {counts}"
        )
    lattice = symmetry_consistent_lattice(length, angle, space_group)
    try:
        my_structure = pyxtal()
        my_structure.from_random(3, space_group, types, counts, lattice=lattice)
        if not my_structure.valid:
            raise ValueError("PyXtal did not produce a valid crystal")
        struct = my_structure.to_pymatgen()
    except Exception as e:
        raise ValueError(f"PyXtal construction failure for space group {space_group}: {e}") from e
    if (
        not len(struct)
        or not np.isfinite(struct.frac_coords).all()
        or not np.isfinite(struct.lattice.matrix).all()
        or struct.volume <= 0
        or struct.composition.get_el_amt_dict() != expected
    ):
        raise ValueError("Constructed crystal does not preserve the finite CI composition")
    actual_group = SpacegroupAnalyzer(
        struct, symprec=0.001, angle_tolerance=0.1
    ).get_space_group_number()
    if actual_group != space_group:
        raise ValueError(
            f"Constructed space group differs: requested {space_group}, actual {actual_group}"
        )
    return struct
