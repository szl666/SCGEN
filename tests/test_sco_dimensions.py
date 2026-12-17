"""The HoScOs4 example in the architecture diagram, without model weights."""

from collections import Counter

import numpy as np
from optuna.trial import FixedTrial
from pymatgen.core import Lattice, Structure
from pyxtal.symmetry import Group

from scgen.pipeline_stages import enumerate_case
from scgen.sco import WyckoffOptimizer
from scgen.wyckoff import count_wyckoff_combinations


def test_wyckoff_assignments_set_the_primitive_search_dimension():
    # Two fixed metal sites and two independently parameterized Os orbits.
    crystal = Structure.from_spacegroup(
        122,
        Lattice.tetragonal(6.89, 11.25),
        ["Ho", "Sc", "Os", "Os"],
        [[0, 0, 0.5], [0, 0, 0], [0, 0, 0.18], [0.31, 0.25, 0.125]],
    )
    assert len(crystal) == 24
    n = count_wyckoff_combinations(Group(122), [4, 4, 16])
    assert n == 8
    choices = enumerate_case(dict(structure=crystal, geometry_policy="atomic"))["assignments"]
    # A transformed representation of the input can be appended for trial zero.
    assert len(choices) in (n, n + 1)
    optimizer = WyckoffOptimizer([crystal], [choices], None)
    primitive = optimizer.structs[0]
    assert len(primitive) == 12
    assert primitive.composition.reduced_composition == crystal.composition.reduced_composition

    dimensions = []
    for wp in range(len(choices)):
        _, names = optimizer.get_opt_params(wp, 0)
        trial = FixedTrial({"wp": wp, **{name: 0.15 + 0.17 * i for i, name in enumerate(names)}})
        coords, constraint = optimizer.propose_parameters(trial, 0)
        assert len(coords) == len(primitive)
        assert constraint.Jacobian.shape == (36, len(names))
        assert np.linalg.matrix_rank(constraint.Jacobian) == len(names)
        dimensions.append(len(names))
    assert Counter(dimensions[:n]) == {2: 6, 3: 2}
