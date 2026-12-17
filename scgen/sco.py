import copy
from collections import OrderedDict
from typing import Any, List, Optional

import numpy as np
from ase.constraints import FixScaledParametricRelations
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from .crystal_geometry import InvalidCrystalGeometry, collision_scale_ratio
from .expressions import evaluate_component, explicit_multiplication
from .wyckoff import _get_sco_symmetry_settings


class WyckoffOptimizer:
    """Map trial parameters to symmetry-constrained coordinates and retain the best objective."""

    def __init__(
        self,
        structures: List[Structure],
        wyckoff_lists: List[List],
        potential: Any,
        seed: Optional[int] = None,
        geometry_policy: str = "atomic",
        min_distance: float = 0.7,
        interaction_cutoff: Optional[float] = None,
        require_3d_coverage: bool = False,
    ):

        self.potential = potential
        self.seed = seed
        if geometry_policy != "atomic" or not np.isfinite(min_distance) or min_distance <= 0:
            raise ValueError("Known geometry policy and positive distance floor required")
        self.geometry_policy, self.min_distance = geometry_policy, min_distance
        if interaction_cutoff is not None:
            interaction_cutoff = float(interaction_cutoff)
            if not np.isfinite(interaction_cutoff) or interaction_cutoff <= 0:
                raise ValueError("An explicit finite positive model interaction cutoff is required")
        self.interaction_cutoff = interaction_cutoff
        if type(require_3d_coverage) is not bool or (require_3d_coverage and interaction_cutoff is None):
            raise ValueError("3D coverage requires an explicit boolean and the model interaction cutoff")
        # Reject trials whose cutoff interaction network is not 3D (layers or chains separated by
        # empty space wider than the cutoff feel no force and cannot close later; low-dim audit).
        self.require_3d_coverage = require_3d_coverage
        self._constraint_cache = OrderedDict()

        # Shared symmetry tolerance
        self.symprec_cfg, self.angle_cfg = _get_sco_symmetry_settings(geometry_policy)

        self.best_structures = {}
        self.best_energies = {}
        # Best trial rejected only by the 3D gate, kept so a structure whose every
        # trial is non-3D still reaches the final cell relaxation (flagged).
        self.fallback_structures = {}
        self.fallback_energies = {}
        self.optimization_errors = {}
        self.initial_trials = {}
        self._current_wp_choice = None
        self._current_struct_index = None
        self.original_sg_numbers = []
        for struct in structures:
            try:
                sga = SpacegroupAnalyzer(
                    struct, symprec=self.symprec_cfg, angle_tolerance=self.angle_cfg
                )
                self.original_sg_numbers.append(sga.get_space_group_number())
            except Exception:
                self.original_sg_numbers.append(None)

        self.original_structures = structures
        self.process_structures(structures)
        self.wp_lists = wyckoff_lists
        self.max_wyckoffs_counts = [len(wp_list) for wp_list in self.wp_lists]

    def process_structures(self, structures: List[Structure]):
        """Process structures to conventional/primitive forms"""

        # Store original structures
        self.original_structures = structures

        if self.geometry_policy == "atomic":
            # Enumeration expresses positions in the standard conventional or
            # standard primitive basis, not an arbitrary reduced input basis.
            # This conversion is done once before any trial; FIRE keeps it fixed.
            from .crystal_geometry import pyxtal_setting_cells

            self.structs, self.primitive_search = [], []
            for struct in structures:
                conventional, primitive, _ = pyxtal_setting_cells(
                    struct, self.symprec_cfg, self.angle_cfg
                )
                if not np.isclose(
                    primitive.volume / len(primitive), struct.volume / len(struct), rtol=1e-6, atol=1e-10
                ):
                    raise ValueError(
                        "SCO standardization would change the physical lattice; correct the initial metric before scaling"
                    )
                self.structs.append(primitive)
                self.primitive_search.append(len(primitive) != len(conventional))
            self.atom_nums = [len(struct) for struct in self.structs]
            self.atom_nums_lists = [list(range(n)) for n in self.atom_nums]
            self.structures = self.structs
            return

        raise ValueError("SCO requires atomic geometry")

    def get_opt_params(self, wp, index):
        """
        Extract optimization parameters from Wyckoff positions

        Args:
            wp: Wyckoff position index
            index: Structure index

        Returns:
            expressions: List of coordinate expressions
            params: List of parameter names
        """
        Wyckoff_pos = self.wp_lists[index][int(wp)]
        expressions = []
        params = set()
        count_conventional = 0

        for i, wp_i in enumerate(Wyckoff_pos):
            for wp_i_j in wp_i:
                count_conventional += 1
                for ex_i_j_k in wp_i_j:
                    ex_i_j_k = explicit_multiplication(ex_i_j_k)
                    for pos_atr in ["x", "y", "z"]:
                        if pos_atr in ex_i_j_k:
                            # Primitive conversion removes translated images,
                            # not the parameter coupling of a Wyckoff orbit.
                            params.add(pos_atr + str(count_conventional))
                            ex_i_j_k = ex_i_j_k.replace(pos_atr, pos_atr + str(count_conventional))
                    expressions.extend(ex_i_j_k.split(", "))

        return expressions, sorted(list(params))

    def get_coordinates(self, expressions, params, param_values=None, best_params=None):
        """Evaluate the fractional coordinates in the order of the chosen orbits."""
        values = best_params or param_values or {}
        if len(expressions) % 3:
            raise ValueError("Expected three coordinate expressions per atom")
        try:
            xyz = [evaluate_component(text, values) for text in expressions]
        except (SyntaxError, KeyError, ArithmeticError, TypeError) as exc:
            raise ValueError("Invalid Wyckoff coordinate expression or parameter values") from exc
        return [xyz[i : i + 3] for i in range(0, len(xyz), 3)]

    @staticmethod
    def _validate_energy_forces(struct, energy, forces):
        if np.ndim(energy) != 0 or not np.isfinite(energy):
            raise ValueError("Predicted energy must be a finite scalar")
        if np.shape(forces) != (len(struct), 3) or not np.isfinite(forces).all():
            raise ValueError("Predicted forces must be finite and match every atom")

    def calculate_penalty(self, struct):
        """Calculate penalty for too-close atoms"""
        penalty = 0
        min_distance = 1.0  # Minimum allowed distance in Ångströms
        # Iterate over all pairs of atoms and calculate distances
        for i in range(len(struct)):
            for j in range(i + 1, len(struct)):
                distance = struct.get_distance(i, j)
                if distance < min_distance:
                    penalty += 1000 * (min_distance - distance)
        return penalty

    def build_trial_structure(self, atom_pos, index):
        """Construct the trial structure and check its geometry."""
        test_struct = self.structs[index].copy()
        positions = np.asarray(atom_pos, dtype=float)
        if positions.shape != (len(test_struct), 3) or not np.isfinite(positions).all():
            raise ValueError("Candidate coordinates must be finite and match every atom")
        for site, pos in zip(test_struct, positions):
            site.frac_coords = pos
        self.check_trial_geometry(test_struct)
        return test_struct

    def finish_trial(self, relaxed_struct, index, energy_forces):
        """Original objective/best-structure update; optional already-evaluated E/F."""
        self.check_trial_geometry(relaxed_struct)
        self.check_trial_spacegroup(relaxed_struct, index)
        if self.interaction_cutoff is not None:
            from .interaction_coverage import interaction_coverage

            coverage = interaction_coverage(relaxed_struct, self.interaction_cutoff)
            isolated = coverage["isolated_indices"]
            if isolated:
                error = InvalidCrystalGeometry(
                    f"Final structure has isolated atoms outside model cutoff "
                    f"{self.interaction_cutoff:g} Angstrom: {isolated}"
                )
                error.geometry_kind = "isolation"
                error.structure = relaxed_struct
                error.interaction_cutoff = self.interaction_cutoff
                raise error
            if self.require_3d_coverage and not coverage["all_components_3d"]:
                ranks = [c["periodic_rank"] for c in coverage["components"]]
                error = InvalidCrystalGeometry(
                    f"Final structure is not 3D-connected within model cutoff "
                    f"{self.interaction_cutoff:g} Angstrom: component ranks {ranks}"
                )
                error.geometry_kind = "dimensionality"
                error.structure = relaxed_struct
                error.interaction_cutoff = self.interaction_cutoff
                error.coverage = coverage
                self._keep_dimensionality_fallback(relaxed_struct, index, energy_forces)
                raise error
        penalty = self.calculate_penalty(relaxed_struct)
        energy, forces = energy_forces
        self._validate_energy_forces(relaxed_struct, energy, forces)
        total_objective = energy + penalty
        if index not in self.best_energies or total_objective < self.best_energies[index]:
            self.best_energies[index] = total_objective
            self.best_structures[index] = relaxed_struct.copy()
        return total_objective

    def _keep_dimensionality_fallback(self, structure, index, energy_forces):
        """Remember the lowest-objective trial rejected only for not being 3D.

        Never enters best_structures, so the search itself is unchanged; it is
        returned only when no trial passed the gate.
        """
        try:
            penalty = self.calculate_penalty(structure)
            energy, forces = energy_forces
            self._validate_energy_forces(structure, energy, forces)
        except Exception:
            return
        objective = float(energy + penalty)
        if index not in self.fallback_energies or objective < self.fallback_energies[index]:
            self.fallback_energies[index] = objective
            self.fallback_structures[index] = structure.copy()

    def best_or_fallback(self, index=0):
        """(structure, objective, used_fallback) or None."""
        if index in self.best_structures:
            return self.best_structures[index].copy(), float(self.best_energies[index]), False
        if index in self.fallback_structures:
            return self.fallback_structures[index].copy(), self.fallback_energies[index], True
        return None

    def lower_non3d_alternative(self, index=0):
        """The best non-3D trial when a 3D incumbent exists but has a higher objective.

        The 3D gate keeps such a trial out of the search result; stage 5b may
        still relax it into a 3D structure lower in energy than the incumbent.
        """
        if (
            index in self.best_structures
            and index in self.fallback_structures
            and self.fallback_energies[index] < self.best_energies[index]
        ):
            return dict(
                structure=self.fallback_structures[index].copy(), objective=self.fallback_energies[index]
            )
        return None

    def check_trial_spacegroup(self, structure, index):
        """Atomic-policy acceptance; reuse constraints, reject changed groups.

        Staying in the selected affine Wyckoff relation does not exclude
        additional symmetry at special parameter values. Do not snap positions
        or relax the original symmetry tolerance to accept such an endpoint.
        """
        if self.geometry_policy != "atomic":
            return
        expected = self.original_sg_numbers[index]
        try:
            observed = SpacegroupAnalyzer(
                structure, symprec=self.symprec_cfg, angle_tolerance=self.angle_cfg
            ).get_space_group_number()
        except Exception as error:
            raise InvalidCrystalGeometry("Final space group could not be verified") from error
        if expected is None or observed != expected:
            raise InvalidCrystalGeometry(
                f"Final space group changed: expected #{expected}, observed #{observed}"
            )

    def check_trial_geometry(self, structure):
        """A low MLIP energy or zero projected force cannot admit a collision."""
        if self.geometry_policy == "atomic":
            ratio = collision_scale_ratio(structure, self.min_distance)
            if ratio >= 1:
                error = InvalidCrystalGeometry(
                    f"Atomic collision: required/actual separation ratio={ratio:.9g}"
                )
                error.geometry_kind = "collision"
                error.required_actual_ratio = ratio
                raise error

    def propose_parameters(self, trial, struct_index):
        """Keep the original suggest order and per-orbit parameter semantics."""
        wp = trial.suggest_int("wp", 0, self.max_wyckoffs_counts[struct_index] - 1)
        self._current_wp_choice = wp
        self._current_struct_index = struct_index
        expressions, params = self.get_opt_params(wp, struct_index)
        param_values = {}
        for param_str in params:
            param_values[param_str] = trial.suggest_float(param_str, 0, 1)
        atom_pos = self.get_coordinates(expressions, params, param_values)
        constraints = self._constraint_for(struct_index, expressions, params)
        return atom_pos, constraints

    def _constraint_for(self, struct_index, expressions, params):
        """Reuse immutable construction work, never mutable ASE trial state."""
        key = (tuple(self.atom_nums_lists[struct_index]), tuple(params), tuple(expressions))
        template = self._constraint_cache.get(key)
        if template is None:
            template = FixScaledParametricRelations.from_expressions(
                self.atom_nums_lists[struct_index], params, expressions
            )
            self._constraint_cache[key] = template
            if len(self._constraint_cache) > 256:
                self._constraint_cache.popitem(last=False)
        else:
            self._constraint_cache.move_to_end(key)
        return copy.deepcopy(template)
