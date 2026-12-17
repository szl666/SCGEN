import numpy as np


def same_spacegroup(atoms, reference):
    """Check against the trusted initial group at its unchanged tolerance.

    Higher symmetry is a change too. This is validation only, never a request
    to refine/standardize the initial structure or to snap a candidate.
    """
    import spglib

    if (
        not len(atoms)
        or not np.all(atoms.pbc)
        or atoms.cell.volume <= 0
        or not np.isfinite(atoms.positions).all()
        or not np.isfinite(atoms.cell.array).all()
    ):
        return False
    data = spglib.get_symmetry_dataset(
        (atoms.cell.array, atoms.get_scaled_positions(), atoms.numbers),
        symprec=reference["symprec_A"],
        angle_tolerance=reference.get("angle_tolerance", -1.0),
    )
    return bool(data is not None and int(data.number) == reference["spacegroup"])
