"""Verify crystal identity after isotropic volume relaxation."""

import numpy as np


def isotropic_ratio(reference, cell):
    reference, cell = np.asarray(reference), np.asarray(cell)
    if cell.shape != (3, 3) or not np.isfinite(cell).all():
        raise ValueError("Finite 3x3 isotropic cell required")
    scale = float(np.sum(reference * cell) / np.sum(reference * reference))
    if (
        not np.isfinite(scale)
        or scale <= 0
        or not np.allclose(cell, reference * scale, atol=1e-10, rtol=1e-12)
    ):
        raise ValueError("Isotropic relaxation changed cell shape, angles or orientation")
    return scale


def verify_isotropic_ci(before, after):
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    from scgen.crystal_geometry import pyxtal_setting_cells

    template = pyxtal_setting_cells(before, 0.001, 0.1)[1]
    scale = isotropic_ratio(template.lattice.matrix, after.lattice.matrix)
    if after.composition != template.composition:
        raise AssertionError("SCO changed primitive composition")
    groups = [
        SpacegroupAnalyzer(s, symprec=0.001, angle_tolerance=0.1).get_space_group_number()
        for s in (before, after)
    ]
    if groups[0] != groups[1]:
        raise AssertionError("Isotropic SCO changed target SG: " + str(groups))
    return scale
