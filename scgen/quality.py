"""Model predictions, crystal descriptors and atomic JSON writes."""

import json
from pathlib import Path

import numpy as np


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "as_dict"):
        return plain(value.as_dict())
    return value


def write_json(path, value, *, compact=False):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            plain(value),
            indent=None if compact else 2,
            separators=(",", ":") if compact else None,
            allow_nan=False,
        )
        + "\n"
    )
    temporary.replace(path)


def quality_record(structure, value, fmax, cutoff=5.0):
    from ase.stress import voigt_6_to_full_3x3_stress
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    from scgen.interaction_coverage import interaction_coverage

    if "error" in value:
        return dict(evaluation_error=value["error"])
    if not all(np.isfinite(np.asarray(value[k])).all() for k in ("energy", "forces", "stress")):
        return dict(evaluation_error="Nonfinite raw potential prediction", raw_prediction=plain(value))
    stress = np.asarray(value["stress"])
    stress = voigt_6_to_full_3x3_stress(stress) if stress.shape == (6,) else stress
    pressure = -float(np.trace(stress)) / 3
    principal = np.linalg.eigvalsh(stress)
    dev = principal - principal.mean()
    force = float(np.linalg.norm(value["forces"], axis=1).max())
    return dict(
        energy=float(value["energy"]),
        energy_per_atom=float(value["energy"]) / len(structure),
        raw_forces=np.asarray(value["forces"]),
        raw_fmax=force,
        force_converged=force < fmax,
        stress_eV_A3=stress,
        pressure_GPa=pressure * 160.21766208,
        max_abs_principal_GPa=float(abs(principal).max()) * 160.21766208,
        max_abs_deviatoric_principal_GPa=float(abs(dev).max()) * 160.21766208,
        space_group=SpacegroupAnalyzer(
            structure, symprec=0.001, angle_tolerance=0.1
        ).get_space_group_number(),
        formula=structure.composition.formula,
        atoms=len(structure),
        volume_per_atom=structure.volume / len(structure),
        coverage=interaction_coverage(structure, cutoff),
        thermodynamic_stability_established=False,
    )
