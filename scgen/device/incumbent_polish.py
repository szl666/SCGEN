"""Preserve the winning symmetry constraint during isotropic volume relaxation."""

import copy
import time

import numpy as np
from ase.constraints import dict2constraint
from pymatgen.io.ase import AseAtomsAdaptor

from scgen.device.safe_device_sco import SafeDeviceSCOActor
from scgen.periodic_constraints import periodic_constraint_residual


class IncumbentDeviceSCOActor(SafeDeviceSCOActor):
    def finish(self, value):
        previous = self.optimizer.best_energies.get(0, float("inf"))
        result = super().finish(value)
        if self.optimizer.best_energies.get(0, float("inf")) < previous:
            saved = AseAtomsAdaptor.get_atoms(self.optimizer.best_structures[0])
            if (
                not np.array_equal(saved.numbers, self.atoms.numbers)
                or not np.allclose(saved.cell, self.atoms.cell, rtol=0, atol=1e-11)
                or not np.allclose(saved.positions, self.atoms.positions, rtol=0, atol=1e-10)
            ):
                raise ValueError("Winning constraint snapshot geometry differs from saved best")
            constraint = self._constraint()
            if periodic_constraint_residual(self.atoms, constraint) >= 1e-8:
                raise ValueError("Winning affine constraint residual exceeds original tolerance")
            self._best_constraint = copy.deepcopy(constraint.todict())
            self._best_constraint_trial = self.trial.number
        return result

    def best(self, value):
        result = super().best(value)
        if result:
            result.update(
                best_constraint=copy.deepcopy(self._best_constraint),
                best_constraint_trial=self._best_constraint_trial,
            )
        return result


def selection_reasons(incumbent, candidate, fmax=0.01, pressure_tolerance=0.1):
    """Keep energy nonincreasing, raw convergence and cutoff coverage unweakened.

    Already converged forces may vary within the unchanged convergence bound;
    an unconverged raw force must not increase. No clipped forces are used.
    """
    reasons = []
    fields = ("energy_per_atom", "raw_fmax", "pressure_GPa")
    if "evaluation_error" in candidate or not all(np.isfinite(candidate.get(k, np.nan)) for k in fields):
        return ["nonfinite_prediction"]
    if not all(np.isfinite(incumbent[k]) for k in fields):
        raise ValueError("Nonfinite incumbent is not an admissible fallback")
    if candidate["energy_per_atom"] > incumbent["energy_per_atom"]:
        reasons.append("energy_increased")
    if incumbent["raw_fmax"] < fmax and candidate["raw_fmax"] >= fmax:
        reasons.append("force_convergence_regressed")
    elif incumbent["raw_fmax"] >= fmax and candidate["raw_fmax"] > incumbent["raw_fmax"]:
        reasons.append("raw_force_increased")
    if abs(candidate["pressure_GPa"]) > max(abs(incumbent["pressure_GPa"]), pressure_tolerance):
        reasons.append("pressure_regressed")
    if candidate["coverage"]["isolated_indices"]:
        reasons.append("isolated_atoms")
    if incumbent["coverage"]["all_components_3d"] and not candidate["coverage"]["all_components_3d"]:
        reasons.append("periodic_topology_regressed")
    return reasons


def polish_incumbents(
    results,
    backend,
    *,
    max_steps=200,
    blocks=4,
    fmax=0.01,
    pressure_tolerance=0.1,
    on_block=None,
    candidate_guard=None,
):
    from scgen.crystal_geometry import collision_scale_ratio
    from scgen.device.isotropic_device_relax import relax_isotropic_device_atoms
    from scgen.device.isotropic_device_sco import isotropic_ratio
    from scgen.prescale_constraints import same_spacegroup
    from scgen.quality import quality_record

    start = time.perf_counter()
    if type(blocks) is not int or blocks < 1:
        raise ValueError("Positive explicit polishing block budget required")
    found = copy.deepcopy(results)
    indices = [i for i, r in enumerate(found) if "structure" in r]
    work, best_quality = {}, {}
    values = backend.evaluate_many([AseAtomsAdaptor.get_atoms(found[i]["structure"]) for i in indices])
    for i, value in zip(indices, values):
        row = found[i]
        a = AseAtomsAdaptor.get_atoms(row["structure"])
        a.set_constraint(dict2constraint(copy.deepcopy(row["best_constraint"])))
        if periodic_constraint_residual(a, a.constraints[0]) >= 1e-8:
            raise ValueError("Saved winning affine constraint did not survive transport")
        q = quality_record(row["structure"], value, fmax, backend.model.two_body_cutoff)
        if "evaluation_error" in q:
            raise ValueError("Cannot polish a nonfinite SCO incumbent")
        best_quality[i] = q
        work[i] = a
        row["polish"] = dict(
            original_structure=row["structure"].copy(),
            original_quality=q,
            original_constraint=copy.deepcopy(row["best_constraint"]),
            blocks=[],
            accepted_blocks=[],
        )
        row["sco_best_objective"] = row["best_objective"]
    metrics = dict(
        blocks=[],
        denominator=len(results),
        eligible=len(indices),
        max_steps_per_block=max_steps,
        max_blocks=blocks,
        fixed_sco_trials_unchanged=True,
        policy="retain incumbent; energy, raw convergence, isotropic CI, collision and cutoff-topology gates",
        thermodynamic_stability_established=False,
    )
    for block in range(blocks):
        if not work:
            break
        ids = list(work)
        packets, timing = relax_isotropic_device_atoms(
            [work[i] for i in ids],
            ids,
            backend,
            max_steps=max_steps,
            fmax=fmax,
            pressure_tolerance_GPa=pressure_tolerance,
        )
        if len(packets) != len(ids) or [p["id"] for p in packets] != ids:
            raise ValueError("Polishing packet identity/cardinality mismatch")
        for i, packet in zip(ids, packets):
            row = found[i]
            record = dict(block=block, local_steps=packet["local_steps"], accepted=False)
            if "error" in packet:
                record.update(error=packet["error"], reasons=["numerical_candidate_failed"])
                del work[i]
            else:
                a = work[i].copy()
                a.set_cell(packet["cell"], scale_atoms=False, apply_constraint=False)
                a.arrays["positions"] = packet["positions"].copy()
                a.constraints[0].const_shift = packet["const_shift"].copy()
                s = AseAtomsAdaptor.get_structure(a)
                original = row["polish"]["original_structure"]
                isotropic_ratio(original.lattice.matrix, s.lattice.matrix)
                if not np.array_equal(a.numbers, original.atomic_numbers):
                    raise ValueError("Polishing changed ordered composition")
                if periodic_constraint_residual(a, a.constraints[0]) >= 1e-8:
                    raise ValueError("Polishing broke original affine Wyckoff constraints")
                q = quality_record(s, packet["last_evaluation"], fmax, backend.model.two_body_cutoff)
                reasons = selection_reasons(best_quality[i], q, fmax, pressure_tolerance)
                geometry_reasons = []
                if not same_spacegroup(
                    a,
                    dict(
                        spacegroup=row["polish"]["original_quality"]["space_group"],
                        symprec_A=0.001,
                        angle_tolerance=0.1,
                    ),
                ):
                    geometry_reasons.append("space_group_changed")
                if collision_scale_ratio(s, 0.7) >= 1.0:
                    geometry_reasons.append("atomic_collision")
                reasons.extend(geometry_reasons)
                if candidate_guard is not None and not geometry_reasons:
                    guarded = candidate_guard(original, s)
                    if not isinstance(guarded, list) or any(type(x) is not str for x in guarded):
                        raise ValueError("Explicit candidate geometry guard must return named reasons")
                    reasons.extend(guarded)
                record.update(
                    reasons=reasons,
                    quality=q,
                    structure=s,
                    constraint=copy.deepcopy(a.constraints[0].todict()),
                )
                if not reasons:
                    row.update(
                        structure=s,
                        best_objective=q["energy"],
                        best_constraint=copy.deepcopy(a.constraints[0].todict()),
                    )
                    best_quality[i] = q
                    row["polish"]["accepted_blocks"].append(block)
                    record["accepted"] = True
                # A finite, symmetry/geometry-valid but not-yet-converged candidate
                # may continue; it NEVER replaces the incumbent before acceptance.
                if geometry_reasons or packet["converged"]:
                    del work[i]
                else:
                    work[i] = a
            row["polish"]["blocks"].append(record)
        metrics["blocks"].append(timing)
        if on_block:
            on_block(
                dict(
                    block=block,
                    attempted=len(ids),
                    remaining=len(work),
                    elapsed_seconds=time.perf_counter() - start,
                )
            )
    metrics.update(
        wall_seconds=time.perf_counter() - start,
        accepted=sum(bool(found[i]["polish"]["accepted_blocks"]) for i in indices),
        retained_unchanged=sum(not found[i]["polish"]["accepted_blocks"] for i in indices),
        extra_local_steps=sum(r["local_steps"] for i in indices for r in found[i]["polish"]["blocks"]),
    )
    return found, metrics
